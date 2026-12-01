"""Read each BF16 tile in its original layout for the signed Hadamard transform."""
import torch
import triton
import triton.language as tl

from .eden_cuda import _estimate_values, finish_eden


@triton.jit
def _transform(X, Basis, rows, width, row, col,
               ROWS: tl.constexpr, SIZE: tl.constexpr, TRANSPOSE: tl.constexpr):
    if TRANSPOSE:
        tile = tl.trans(tl.load(X + col[:, None] * rows + row[None, :],
                                (col[:, None] < width) & (row[None, :] < rows), other=0))
    else:
        tile = tl.load(X + row[:, None] * width + col[None, :],
                       (row[:, None] < rows) & (col[None, :] < width), other=0)
    k = tl.arange(0, SIZE)
    basis = tl.load(Basis + k[:, None] * SIZE + k[None, :])
    return tl.dot(tile, basis)


@triton.jit
def _rotate_kernel(X, Basis, Out, Scales, rows, width, ROWS: tl.constexpr,
                   SIZE: tl.constexpr, TRANSPOSE: tl.constexpr, EDEN: tl.constexpr):
    row = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    col = tl.program_id(0) * SIZE + tl.arange(0, SIZE)
    out_width = tl.cdiv(width, SIZE) * SIZE
    rotated = _transform(X, Basis, rows, width, row, col, ROWS, SIZE, TRANSPOSE)
    if EDEN:
        groups: tl.constexpr = ROWS * SIZE // 16
        code, scale = _estimate_values(rotated.reshape(groups, 16), groups)
        group_col = tl.program_id(0) * (SIZE // 16) + tl.arange(0, SIZE // 16)
        tl.store(Scales + row[:, None] * (out_width // 16) + group_col[None, :],
                 scale.reshape(ROWS, SIZE // 16), mask=row[:, None] < rows)
        tl.store(Out + row[:, None] * out_width + col[None, :],
                 code.reshape(ROWS, SIZE), mask=row[:, None] < rows)
    else:
        tl.store(Out + row[:, None] * out_width + col[None, :], rotated, mask=row[:, None] < rows)


def supported(x, size):
    return (x.is_cuda and x.ndim == 2 and x.dtype == torch.bfloat16 and size in (16, 128)
            and not (torch.is_grad_enabled() and x.requires_grad)
            and 0 < x.shape[0] <= 32 * 65535 and x.shape[1] > 0
            and x.shape[0] * triton.cdiv(x.shape[1], size) * size <= 2**31 - 1
            and (x.is_contiguous() or x.T.is_contiguous()))


def rotate(x, matrix, dtype=torch.float32, eden_seed=None):
    rows, width = x.shape
    size = matrix.shape[0]
    blocks = triton.cdiv(width, size)
    eden = eden_seed is not None
    out = torch.empty((rows, blocks * size), device=x.device, dtype=torch.int8 if eden else dtype)
    scales = torch.empty(out.numel() // 16, device=x.device, dtype=torch.bfloat16) if eden else out
    batch_rows = 32
    with torch.cuda.device(x.device):
        _rotate_kernel[(blocks, triton.cdiv(rows, batch_rows))](
            x, matrix, out, scales, rows, width, batch_rows, size, not x.is_contiguous(),
            eden, enable_fp_fusion=False)
        return finish_eden(out, scales, eden_seed) if eden else out
