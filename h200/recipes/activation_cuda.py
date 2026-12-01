"""Fused BF16 activation operators that preserve PyTorch's rounding."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


# Preserve FP32 subnormals on both architectures. The default Triton
# lowering can select instructions with flush-to-zero behavior.
@triton.jit
def _mul_exact(x, y):
    return tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [x, y],
                                     dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _div_exact(x, y):
    return tl.inline_asm_elementwise("div.rn.f32 $0, $1, $2;", "=f,f,f", [x, y],
                                     dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _add_exact(x, y):
    return tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=f,f,f", [x, y],
                                     dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _rms_row_stat(X, Weight, Grad, Out, N_ROWS, WIDTH: tl.constexpr,
                  BACKWARD: tl.constexpr, ROWS: tl.constexpr):
    # Match the 2.8 CUDA reduction of contiguous FP32 rows. Each of the 32
    # lanes accumulates four consecutive elements in separate streams.
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    lane = tl.arange(0, 128)
    values = tl.full((ROWS, 128), 0., tl.float32)
    for tile in tl.range(WIDTH // 128, loop_unroll_factor=4):
        col = tile * 128 + lane
        offset = row[:, None] * WIDTH + col[None, :]
        x = tl.load(X + offset, row[:, None] < N_ROWS, 0.).to(tl.float32)
        if BACKWARD:
            grad = tl.load(Grad + offset, row[:, None] < N_ROWS, 0.).to(tl.float32)
            weight = tl.load(Weight + col)
            term = _mul_exact(_mul_exact(grad, weight[None, :]), x)
        else:
            term = _mul_exact(x, x)
        values = _add_exact(values, term)
    even, odd = tl.split(tl.reshape(values, (ROWS, 32, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    value = _add_exact(_add_exact(_add_exact(a, b), c), d)
    # The native warp shuffle offsets are 1, 2, 4, 8, 16.
    for level in tl.static_range(5):
        even, odd = tl.split(tl.reshape(value, (ROWS, 16 >> level, 2)))
        value = _add_exact(even, odd)
    result = tl.reshape(value, (ROWS,))
    if not BACKWARD:
        result = _mul_exact(result, 1. / WIDTH)
    tl.store(Out + row, result, row < N_ROWS)


def _rms_native_layout(x):
    # With at least sixteen rows the native layout uses 32 lanes per row and
    # does not split these widths across warps. Keep native reductions when a
    # different PyTorch version or 64-bit TensorIterator may select another tree.
    return (torch.version.cuda is not None and torch.__version__.split(".")[:2] == ["2", "8"]
            and x.size(-1) in (2048, 4096) and x.numel() // x.size(-1) >= 16
            and x.numel() * 4 <= 2**31 - 1)


@triton.jit
def _rms_products(X, Weight, Inverse, Grad, ScaleGrad, Out, N,
                  WIDTH: tl.constexpr, STAGE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    x = tl.load(X + i, mask, 0.).to(tl.float32)
    if STAGE == "square":
        result = _mul_exact(x, x)
    elif STAGE == "normalize" or STAGE == "weight_grad":
        inverse = tl.load(Inverse + i // WIDTH, mask, 0.)
        normalized = _mul_exact(x, inverse)
        if STAGE == "normalize":
            factor = tl.load(Weight + i % WIDTH)
        else:
            factor = tl.load(Grad + i, mask, 0.).to(tl.float32)
        result = _mul_exact(normalized, factor)
    else:
        weight = tl.load(Weight + i % WIDTH)
        grad = tl.load(Grad + i, mask, 0.).to(tl.float32)
        normalized_grad = _mul_exact(grad, weight)
        if STAGE == "inverse_grad":
            result = _mul_exact(normalized_grad, x)
        else:
            inverse = tl.load(Inverse + i // WIDTH, mask, 0.)
            scale_grad = tl.load(ScaleGrad + i // WIDTH, mask, 0.)
            direct = _mul_exact(normalized_grad, inverse)
            indirect = _mul_exact(scale_grad, _mul_exact(2., x))
            result = _add_exact(direct, indirect)
    tl.store(Out + i, result, mask)


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        y = torch.empty_like(x)
        grid = (triton.cdiv(x.numel(), 1024),)
        width = x.size(-1)
        rows = x.numel() // width
        fused_reduction = _rms_native_layout(x)
        with torch.cuda.device(x.device):
            if fused_reduction:
                mean_square = torch.empty((*x.shape[:-1], 1), device=x.device, dtype=torch.float32)
                _rms_row_stat[(triton.cdiv(rows, 8),)](x, weight, x, mean_square, rows, width, False, 8,
                                                       enable_fp_fusion=False)
            else:
                scratch = torch.empty_like(x, dtype=torch.float32)
                _rms_products[grid](x, weight, x, x, x, scratch, x.numel(), width, "square", 1024,
                                    enable_fp_fusion=False)
                mean_square = scratch.mean(dim=-1, keepdim=True)
            inverse = torch.rsqrt(mean_square.add_(eps))
            _rms_products[grid](x, weight, inverse, x, x, y, x.numel(), width, "normalize", 1024,
                                enable_fp_fusion=False)
        ctx.save_for_backward(x, weight, inverse)
        ctx.eps = eps
        ctx.fused_reduction = fused_reduction
        return y

    @staticmethod
    def backward(ctx, grad):
        x, weight, inverse = ctx.saved_tensors
        want_input, want_weight, _ = ctx.needs_input_grad
        higher_order = torch.is_grad_enabled()
        if higher_order or not grad.is_contiguous():
            # Native autograd preserves the reduction order for strided upstream gradients.
            with torch.enable_grad():
                if not higher_order:
                    x = x.detach().requires_grad_(want_input)
                    weight = weight.detach().requires_grad_(want_weight)
                y = torch.nn.functional.rms_norm(x, weight.shape, weight, ctx.eps)
                inputs = [t for t, needed in ((x, want_input), (weight, want_weight)) if needed]
                derivatives = iter(torch.autograd.grad(y, inputs, grad, create_graph=higher_order))
            return next(derivatives) if want_input else None, next(derivatives) if want_weight else None, None
        scratch = torch.empty_like(x, dtype=torch.float32) if want_weight or not ctx.fused_reduction else None
        width = x.size(-1)
        grid = (triton.cdiv(x.numel(), 1024),)
        input_grad = weight_grad = None
        with torch.cuda.device(x.device):
            if want_weight:
                _rms_products[grid](x, weight, inverse, grad, inverse, scratch, x.numel(), width, "weight_grad",
                                    1024, enable_fp_fusion=False)
                weight_grad = scratch.sum(dim=(0, 1))
            if want_input:
                if ctx.fused_reduction:
                    rows = x.numel() // width
                    inverse_grad = torch.empty_like(inverse)
                    _rms_row_stat[(triton.cdiv(rows, 8),)](x, weight, grad, inverse_grad, rows, width, True, 8,
                                                           enable_fp_fusion=False)
                else:
                    _rms_products[grid](x, weight, inverse, grad, inverse, scratch, x.numel(), width,
                                        "inverse_grad", 1024, enable_fp_fusion=False)
                    inverse_grad = scratch.sum(dim=-1, keepdim=True)
                # Match rsqrt, mean and square backward in the native RMSNorm.
                scale_grad = (-0.5 * inverse_grad) * inverse.pow(3) / width
                input_grad = torch.empty_like(x)
                _rms_products[grid](x, weight, inverse, grad, scale_grad, input_grad, x.numel(), width, "input_grad",
                                    1024, enable_fp_fusion=False)
        return input_grad, weight_grad, None


def rms_norm(x, weight, eps):
    return _RMSNorm.apply(x, weight, eps)


@triton.jit
def _silu(x, exp):
    return _div_exact(x, 1. + exp)


@triton.jit
def _swiglu_kernel(X, G, Y, N, WIDTH: tl.constexpr, BACKWARD: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    offset = (i // WIDTH).to(tl.int64) * (2 * WIDTH) + i % WIDTH
    gate = tl.load(X + offset, i < N, 0.).to(tl.float32)
    val = tl.load(X + offset + WIDTH, i < N, 0.).to(tl.float32)
    exp = libdevice.exp(-gate)
    silu = _silu(gate, exp).to(tl.bfloat16).to(tl.float32)
    if BACKWARD:
        g = tl.load(G + i, i < N, 0.).to(tl.float32)
        d_silu = _mul_exact(g, val).to(tl.bfloat16).to(tl.float32)
        sigmoid = _div_exact(tl.full((), 1., tl.float32), 1. + exp)
        factor = tl.fma(gate, 1. - sigmoid, 1.)
        tl.store(Y + offset, _mul_exact(_mul_exact(d_silu, sigmoid), factor), i < N)
        tl.store(Y + offset + WIDTH, _mul_exact(g, silu), i < N)
    else:
        tl.store(Y + i, _mul_exact(silu, val), i < N)


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        width = x.size(-1) // 2
        y = torch.empty((*x.shape[:-1], width), dtype=x.dtype, device=x.device)
        with torch.cuda.device(x.device):
            _swiglu_kernel[(triton.cdiv(y.numel(), 1024),)](
                x, y, y, y.numel(), width, False, 1024, enable_fp_fusion=False)
        ctx.save_for_backward(x)
        return y

    @staticmethod
    def backward(ctx, grad):
        x, = ctx.saved_tensors
        grad = grad.contiguous()
        result = torch.empty_like(x)
        with torch.cuda.device(x.device):
            _swiglu_kernel[(triton.cdiv(grad.numel(), 1024),)](
                x, grad, result, grad.numel(), x.size(-1) // 2, True, 1024, enable_fp_fusion=False)
        return result


def swiglu(x):
    return _SwiGLU.apply(x)


@triton.jit
def _rotary_lane(X, Cos, Sin, idx, mask,
                 S: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                 SB: tl.constexpr, SS: tl.constexpr, SH: tl.constexpr, SD: tl.constexpr,
                 BACKWARD: tl.constexpr):
    d = idx % D
    h = idx // D % H
    s = idx // (H * D) % S
    batch = idx // (S * H * D)
    mate = d ^ (D // 2)
    base = batch.to(tl.int64) * SB + s * SS + h * SH
    a = tl.load(X + base + d * SD, mask, 0.).to(tl.float32)
    b = tl.load(X + base + mate * SD, mask, 0.).to(tl.float32)
    cos = tl.load(Cos + s * D + d, mask, 0.).to(tl.float32)
    if BACKWARD:
        sin = tl.load(Sin + s * D + mate, mask, 0.).to(tl.float32)
        rotated = tl.where(d < D // 2, b, -b) * sin
    else:
        sin = tl.load(Sin + s * D + d, mask, 0.).to(tl.float32)
        rotated = tl.where(d < D // 2, -b, b) * sin
    direct = (a * cos).to(tl.bfloat16).to(tl.float32)
    rotated = rotated.to(tl.bfloat16).to(tl.float32)
    return direct + rotated


@triton.jit
def _rotary_kernel(Q, K, Cos, Sin, Yq, Yk, N, S: tl.constexpr,
                   H: tl.constexpr, D: tl.constexpr,
                   QB: tl.constexpr, QS: tl.constexpr, QH: tl.constexpr, QD: tl.constexpr,
                   KB: tl.constexpr, KS: tl.constexpr, KH: tl.constexpr, KD: tl.constexpr,
                   BACKWARD: tl.constexpr, B: tl.constexpr):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    if tl.program_id(1) == 0:
        q = _rotary_lane(Q, Cos, Sin, idx, idx < N, S, H, D, QB, QS, QH, QD, BACKWARD)
        tl.store(Yq + idx, q, idx < N)
    else:
        k = _rotary_lane(K, Cos, Sin, idx, idx < N, S, H, D, KB, KS, KH, KD, BACKWARD)
        tl.store(Yk + idx, k, idx < N)


@triton.jit
def _rotary_qkv_gradient(Q, K, V, Cos, Sin, Out, N, S: tl.constexpr,
                         H: tl.constexpr, D: tl.constexpr,
                         QB: tl.constexpr, QS: tl.constexpr, QH: tl.constexpr, QD: tl.constexpr,
                         KB: tl.constexpr, KS: tl.constexpr, KH: tl.constexpr, KD: tl.constexpr,
                         VB: tl.constexpr, VS: tl.constexpr, VH: tl.constexpr, VD: tl.constexpr,
                         B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    col = i % D
    out = (i // D).to(tl.int64) * (3 * D) + col
    dq = _rotary_lane(Q, Cos, Sin, i, i < N, S, H, D, QB, QS, QH, QD, True)
    dk = _rotary_lane(K, Cos, Sin, i, i < N, S, H, D, KB, KS, KH, KD, True)
    batch = i // (S * H * D)
    seq = i // (H * D) % S
    head = i // D % H
    value = tl.load(V + batch.to(tl.int64) * VB + seq * VS + head * VH + col * VD, i < N, 0.)
    tl.store(Out + out, dq, i < N)
    tl.store(Out + out + D, dk, i < N)
    tl.store(Out + out + 2 * D, value, i < N)


def _rotate(q, k, cos, sin, backward):
    out_q = torch.empty_like(q, memory_format=torch.contiguous_format)
    out_k = torch.empty_like(k, memory_format=torch.contiguous_format)
    with torch.cuda.device(q.device):
        _rotary_kernel[(triton.cdiv(q.numel(), 1024), 2)](
            q, k, cos, sin, out_q, out_k, q.numel(), *q.shape[1:], *q.stride(), *k.stride(),
            backward, 1024, enable_fp_fusion=False)
    return out_q, out_k


class _Rotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin):
        ctx.save_for_backward(cos, sin)
        return _rotate(q, k, cos, sin, False)

    @staticmethod
    def backward(ctx, grad_q, grad_k):
        cos, sin = ctx.saved_tensors
        q, k = _rotate(grad_q, grad_k, cos, sin, True)
        return q, k, None, None


def rotary_qk(q, k, cos, sin):
    return _Rotary.apply(q, k, cos, sin)


class _RotaryQKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, cos, sin):
        q, k, v = qkv.unbind(3)
        ctx.save_for_backward(cos, sin)
        q, k = _rotate(q, k, cos, sin, False)
        return q, k, v

    @staticmethod
    def backward(ctx, grad_q, grad_k, grad_v):
        cos, sin = ctx.saved_tensors
        batch, seq, heads, dim = grad_q.shape
        packed = torch.empty((batch, seq, heads, 3, dim), device=grad_q.device, dtype=grad_q.dtype)
        # Write directly into the interleaved gradient of the QKV projection.
        with torch.cuda.device(grad_q.device):
            _rotary_qkv_gradient[(triton.cdiv(grad_q.numel(), 1024),)](
                grad_q, grad_k, grad_v, cos, sin, packed, grad_q.numel(), seq, heads, dim,
                *grad_q.stride(), *grad_k.stride(), *grad_v.stride(), 1024, enable_fp_fusion=False)
        return packed, None, None


def rotary_qkv(qkv, cos, sin):
    return _RotaryQKV.apply(qkv, cos, sin)
