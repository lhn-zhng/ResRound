"""Portable numerical implementation of the server's TetraJet-v2 mixed-channel recipe."""
import math
import os
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from ascend910b import ops as ascend
from .acceleration import enabled
from .weight_cache import (active_weight_cache, capture_checkpoint_output, defers_backward_weights, replays_terminal_projection,
                           take_checkpoint_output)


_REPLAY = ContextVar("tetrajet_replay", default=False)
_LEVELS = (0., .5, 1., 1.5, 2., 3., 4., 6.)


@contextmanager
def baseline_recompute():
    token = _REPLAY.set(True)
    try:
        yield
    finally:
        _REPLAY.reset(token)


def _pad_columns(x, width):
    padding = (-x.size(1)) % width
    return F.pad(x, (0, padding)) if padding else x


def _round_e2m1(z):
    levels = z.new_tensor(_LEVELS)
    magnitude = z.abs()
    hi = torch.bucketize(magnitude.contiguous(), levels).clamp_max(7)
    lo = (hi - 1).clamp_min(0)
    left = magnitude - levels[lo]
    right = levels[hi] - magnitude
    upper = (left > right) | ((left == right) & ((hi & 1) == 0))
    index = torch.where(upper, hi, lo)
    return levels[index].copysign(z), index


def _noise(z, seed):
    # The CUDA implementation hashes the offset of each consecutive four values.
    offset = torch.arange(0, z.numel(), 4, device=z.device, dtype=torch.int64)
    state = ((seed + offset * 0x9E3779B1) * 747796405 + 2891336453) & 0xffffffff
    samples = []
    for _ in range(4):
        state = (1664525 * state + 1013904223) & 0xffffffff
        samples.append((state >> 9).float() * (2.0 ** -23) - .5)
    return torch.stack(samples, dim=-1).reshape_as(z)


def _qdq(matrix, seed=None, *, detail=False):
    """FP32 outer scale per 128, E4M3 inner scale per 16, E2M1 payload."""
    if enabled(matrix) and not (torch.is_grad_enabled() and matrix.requires_grad):
        from .tetra_cuda import quantize
        return quantize(matrix, seed, detail=detail)
    n = matrix.size(1)
    result, scale_result, code_result = [], [], []
    # A 7B projection can have over 45M elements; bound int64 index temporaries.
    rows = max(1, 1048576 // max(128, math.ceil(n / 128) * 128))
    store = (matrix.new_empty(matrix.shape, dtype=torch.float32)
             if not detail and matrix.size(0) > rows and ascend.replay_optimized(matrix) else None)
    for start in range(0, matrix.size(0), rows):
        v = _pad_columns(matrix[start:start + rows].float(), 128)
        groups = v.reshape(v.size(0), -1, 8, 16)
        if matrix.device.type == "npu" or store is not None:
            noise = None if seed is None else ascend.tetra_noise(groups, seed + start * v.size(1) * 0x9E3779B1)
            value, scale, index = ascend.chunk_operator(ascend.tetra_chunk, matrix)(groups, noise)
            if store is None:
                result.append(value.reshape_as(v)[:, :n])
            else:
                store[start:start+rows] = value.reshape_as(v)[:, :n]
            if detail:
                scale_result.append(scale.expand_as(groups).reshape_as(v)[:, :n])
                code_result.append(index.reshape_as(v)[:, :n])
            continue
        amax = groups.abs().amax(dim=-1, keepdim=True)
        outer = amax.amax(dim=-2, keepdim=True) / (448 * 6)
        outer = torch.where(outer == 0, 1., outer)
        inner = amax / outer / 6
        inner = torch.where(inner == 0, 2.0 ** -9, inner)
        inner = inner.clamp_max(448).to(torch.float8_e4m3fn).float()
        scale = outer * inner
        z = groups / torch.where(scale != 0, scale, 1.)
        if seed is not None:
            # Chunk offsets are expressed in scalar elements of the padded matrix.
            random = _noise(z, seed + start * v.size(1) * 0x9E3779B1)
            a = z.abs()
            jittered = torch.where(a <= 2, (a + .5 * random).clamp(0, 2),
                       torch.where(a <= 4, (a + random).clamp(2, 4), (a + 2 * random).clamp(4, 6)))
            z = jittered.copysign(z)
        code, code_index = _round_e2m1(z)
        result.append((code * scale).reshape_as(v)[:, :n])
        if detail:
            scale_result.append(scale.expand_as(groups).reshape_as(v)[:, :n])
            code_result.append(code_index.reshape_as(v)[:, :n].to(torch.uint8))
    if store is not None:
        return store
    value = result[0] if len(result) == 1 else torch.cat(result, dim=0)
    if detail:
        return value, torch.cat(scale_result), torch.cat(code_result)
    return value


def _mxfp8(matrix):
    if enabled(matrix) and not (torch.is_grad_enabled() and matrix.requires_grad):
        from .tetra_cuda import quantize
        return quantize(matrix, mx=True)
    n = matrix.size(1)
    groups = _pad_columns(matrix.float(), 32).reshape(matrix.size(0), -1, 32)
    amax = groups.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 448).clamp_min(2.0 ** -126).log2().ceil().exp2()
    z = groups / scale
    q = (ascend.e4m3(z) if matrix.device.type == "npu" else z.clamp(-448, 448).to(torch.float8_e4m3fn).float()) * scale
    return q.flatten(1)[:, :n]


def _rotate(matrix, seed):
    padded = _pad_columns(matrix.float(), 16)
    grouped = padded.reshape(-1, 16)
    lanes = torch.arange(4, device=matrix.device, dtype=torch.int64)
    hashes = ((seed ^ (lanes * 7919)) * 2654435761) & 0xffffffff
    hashes = hashes ^ (hashes >> 16)
    signs = ((hashes[:, None] >> lanes) & 1).reshape(16)
    work = grouped * (1. - 2. * signs.float())
    for width in (1, 2, 4, 8):
        pairs = work.reshape(-1, 2, width)
        a, b = pairs.unbind(1)
        work = torch.stack((a + b, a - b), dim=1).reshape_as(grouped)
    return work.reshape_as(padded) * .25


def _bf16_mm(a, b):
    return torch.mm(a.bfloat16(), b.bfloat16().T)


def _mm(a, b):
    # Native kernels accumulate into FP32. Hopper uses BF16 GEMM for speed.
    return _bf16_mm(a, b).float()


def _tetra_weights(weight, dtype, low, high, layout, *, backward_only=False):
    cache = active_weight_cache()
    key = ("tetrajet_v2", dtype, layout)
    if cache is not None:
        cached = cache.get(weight, key)
        if cached is not None:
            return cached
    mixed = high.numel() != 0
    w8 = None
    fused = weight.dtype in (torch.bfloat16, torch.float32) and dtype == torch.bfloat16 and enabled(weight)
    if (mixed and backward_only and weight.numel() > 2**20 and ascend.step_optimized(weight)):
        # Build only the layout consumed by dX, without gathering both full channel matrices.
        rows, cols = weight.shape
        transposed = weight.new_empty((cols, rows), dtype=torch.float32)
        step = max(1, 2**20 // cols)
        for start in range(0, rows, step):
            block = slice(start, start + step)
            source = weight[block].to(dtype)
            transposed[low, block] = _qdq(source.index_select(1, low)).T
            transposed[high, block] = _mxfp8(source.index_select(1, high)).T
        return None, None, transposed.T
    if fused:
        from .tetra_cuda import quantize
        w4 = quantize(weight, order=low if mixed else None, weight=True)
        if mixed:
            w8 = quantize(weight, order=high, mx=True, weight=True)
    else:
        source = weight.to(dtype)
        w4 = _qdq(source[:, low] if mixed else source)
        if mixed:
            w8 = _mxfp8(source[:, high])
    if mixed and defers_backward_weights() and (cache is None or not cache.fits(weight, 6 * weight.numel())):
        placeholder = weight.new_empty((), dtype=torch.float32).expand_as(weight)
        return w4.bfloat16(), w8.bfloat16(), placeholder
    if mixed:
        # Backward rotates each input channel across output channels.
        # Assemble that layout directly so the rotation can read it in place.
        wq_t = torch.empty(weight.shape[::-1], device=weight.device, dtype=torch.float32)
        wq_t[low] = w4.T
        wq_t[high] = w8.T
        wq = wq_t.T
    else:
        wq = w4
    # The decoded forward operands enter BF16 GEMMs. The decoded weights
    # retained for the backward rotation still need the original FP32 values.
    if backward_only:
        return None, None, wq
    result = w4.bfloat16(), None if w8 is None else w8.bfloat16(), wq
    if cache is not None:
        cache.put(weight, key, result)
    return result


class _TetraFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, low, high, layout, omit_output, replayed_output):
        flat = x.reshape(-1, x.size(-1))
        mixed = high.numel() != 0
        if enabled(flat) and mixed:
            from .tetra_cuda import quantize
            x4 = quantize(flat, order=low)
            x8 = quantize(flat, order=high, mx=True)
        else:
            x4 = _qdq(flat[:, low] if mixed else flat)
            x8 = _mxfp8(flat[:, high]) if mixed else x.new_empty(0)
        w4, w8, wq = _tetra_weights(weight, x.dtype, low, high, layout, backward_only=(
            (omit_output or replayed_output is not None) and ascend.replay_optimized(weight)))
        ctx.save_for_backward(x4, wq, x8, low, high)
        # Match source draw order: seed_dw first, seed_dx second.
        ctx.seeds = torch.randint(0, 2**32, (2,), dtype=torch.int64, device="cpu").tolist()
        ctx.input_shape, ctx.bias, ctx.input_dtype = x.shape, bias is not None, x.dtype
        ctx.weight_dtype = weight.dtype
        if replayed_output is not None:
            return replayed_output
        if omit_output:
            return flat.new_zeros((), dtype=torch.bfloat16).expand(*x.shape[:-1], weight.size(0))
        out = _mm(x4, w4)
        if mixed:
            out += _mm(x8, w8)
        if bias is not None:
            out += bias
        return out.reshape(*x.shape[:-1], -1).bfloat16()

    @staticmethod
    def backward(ctx, grad):
        x4, wq, x8, low, high = ctx.saved_tensors
        g = grad.reshape(-1, grad.size(-1))
        sw, sx = ctx.seeds
        if enabled(g) and not (torch.is_grad_enabled() and g.requires_grad):
            from .tetra_cuda import quantize
            # In backward the decoded operands feed a BF16 GEMM directly. Forward's
            # FP32 payloads stay at full precision for the incoming random rotation.
            def rotated(v, seed):
                return quantize(v, seed, rotate=True, dtype=torch.bfloat16)
            def mx(v):
                return quantize(v, mx=True, dtype=torch.bfloat16)
        elif ascend.accelerated(g):
            rotated = ascend.tetra_rotated_bf16
            mx = ascend.tetra_mx_bf16 if ascend.replay_optimized(g) else _mxfp8
        else:
            def rotated(v, seed):
                return _qdq(_rotate(v, seed), seed)
            mx = _mxfp8
        product = _bf16_mm if ascend.accelerated(g) else _mm

        dx = product(rotated(g, sx), rotated(wq.T, sx))
        dw4 = product(rotated(g.T, sw), rotated(x4.T, sw))
        if high.numel():
            dw = wq.new_empty(wq.shape, dtype=dw4.dtype)
            dw[:, low] = dw4
            dw[:, high] = product(mx(g.T), mx(x8.T))
        else:
            dw = dw4
        db = g.float().sum(0) if ctx.bias else None
        # Preserve the gradient cast made by the original BF16 weight
        # conversion before it accumulated into the master parameter.
        dw = dw.to(ctx.input_dtype).to(ctx.weight_dtype)
        return dx.reshape(ctx.input_shape).to(ctx.input_dtype), dw, db, None, None, None, None, None


class TetraLinear(nn.Linear):
    def __init__(self, inputs, outputs, bias=True, *, role=None):
        super().__init__(inputs, outputs, bias=bias)
        self.role = role
        self.record_start = 501
        self.record_steps = 50
        self.reset_start = int(os.environ.get("H200_TETRA_RESET_START", "11000"))
        if self.reset_start < 0:
            raise ValueError("H200_TETRA_RESET_START must be nonnegative (0 disables OsciReset)")
        self.reset_period, self.reset_window = 200, 50
        width = self.in_features
        # A toy smoke layer with only 128 channels cannot allocate an aligned split.
        self.high_count = min(math.ceil(width * .10 / 128) * 128, max(0, ((width - 1) // 128) * 128))
        self.register_buffer("calibration_sum", torch.zeros(width))
        self.register_buffer("calibration_batch", torch.zeros(width), persistent=False)
        self.register_buffer("channel_order", torch.arange(width))
        self.register_buffer("phase", torch.tensor(0))  # 0 ordinary, 1 calibrating, 2 frozen
        self._ranking_phase = 0
        self.track_buffers = ("indices", "previous", "previous_q", "path", "path_q")
        for key in self.track_buffers:
            self.register_buffer(key, torch.empty(0, dtype=torch.long if key == "indices" else torch.float32))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # OsciReset snapshots exist only during a tracking window.
        for key in self.track_buffers:
            if prefix + key in state_dict:
                current = getattr(self, key)
                setattr(self, key, current.new_empty(state_dict[prefix + key].shape))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        self._ranking_phase = int(self.phase.item())

    def channel_indices(self):
        if self._ranking_phase == 2 and self.high_count:
            return self.channel_order[self.high_count:], self.channel_order[:self.high_count]
        return self.channel_order, self.channel_order[:0]

    def forward(self, x):
        if self.training and self._ranking_phase == 1 and not _REPLAY.get():
            with torch.no_grad():
                self.calibration_batch.add_(x.detach().reshape(-1, x.size(-1)).float().norm(dim=0))
        low, high = self.channel_indices()
        dtype = torch.bfloat16 if torch.is_autocast_enabled(x.device.type) else x.dtype
        layout = (self.channel_order, self.channel_order._version, self._ranking_phase, self.high_count)
        replayed = take_checkpoint_output(self.role) if self.role in ("fc1", "qkv") else None
        out = _TetraFunction.apply(x.to(dtype), self.weight,
                                   self.bias.to(dtype) if self.bias is not None else None, low, high, layout,
                                   replays_terminal_projection(self.role), replayed)
        if self.role in ("fc1", "qkv") and replayed is None:
            capture_checkpoint_output(self.role, out)
        return out

    @torch.no_grad()
    def after_step(self, step, *, calibration_updated=False):
        if self._ranking_phase == 1 and not calibration_updated:
            if dist.is_initialized():
                dist.all_reduce(self.calibration_batch)
            self.calibration_sum.add_(self.calibration_batch)
            self.calibration_batch.zero_()
        if step == self.record_start:
            self._ranking_phase = 1
            self.phase.fill_(1)
        if step == self.record_start + self.record_steps:
            self.channel_order.copy_(self.calibration_sum.argsort(descending=True))
            self._ranking_phase = 2
            self.phase.fill_(2)
        if not self.reset_start or step < self.reset_start:
            return
        tick = step % self.reset_period
        if tick > self.reset_window + 1 or (tick and self.indices.numel() == 0):
            return
        low, high = self.channel_indices()
        if enabled(self.weight):
            from .tetra_cuda import track
            track(self, low if high.numel() else None, tick)
            return
        weight = self.weight[:, low] if high.numel() else self.weight
        if tick == 0:
            q, scale, code = _qdq(weight.bfloat16(), detail=True)
            bin_width = q.new_tensor((.5, .5, .5, .5, .75, 1., 1.5, 2.))[code.long()]
            score = (weight - q).abs() / (scale * bin_width).clamp_min(1.e-30)
            count = max(1, math.ceil(score.numel() * .1))
            self.indices = score.flatten().topk(count, sorted=False).indices
            self.previous = weight.flatten()[self.indices].float()
            self.previous_q = q.flatten()[self.indices]
            self.path = torch.zeros_like(self.previous)
            self.path_q = torch.zeros_like(self.previous)
            return
        q = _qdq(weight.bfloat16()).flatten()[self.indices]
        if tick <= self.reset_window:
            values = weight.flatten()[self.indices].float()
            self.path.add_((values - self.previous).abs())
            self.path_q.add_((q - self.previous_q).abs())
            self.previous, self.previous_q = values, q
            return
        chosen = (self.path > 0) & (self.path_q >= 8. * self.path)
        idx = self.indices[chosen]
        row = idx // weight.size(1)
        col = idx % weight.size(1)
        self.weight[row, low[col] if high.numel() else col] = q[chosen].to(self.weight.dtype)
        for key in self.track_buffers:
            setattr(self, key, getattr(self, key).new_empty(0))


@torch.no_grad()
def after_tetra_steps(layers, step):
    """Group calibration updates while preserving per-layer reduction inputs."""
    active = [layer for layer in layers if layer._ranking_phase == 1 and enabled(layer.weight)]
    if active:
        batches = [layer.calibration_batch for layer in active]
        sums = [layer.calibration_sum for layer in active]
        if dist.is_initialized():
            # Keep each all-reduce's original shape and order across all ranks.
            # Queue them before waiting so that bookkeeping does not serialize NCCL.
            handles = [dist.all_reduce(batch, async_op=True) for batch in batches]
            for handle in handles:
                handle.wait()
        torch._foreach_add_(sums, batches)
        torch._foreach_zero_(batches)
    updated = set(active)
    for layer in layers:
        layer.after_step(step, calibration_updated=layer in updated)
