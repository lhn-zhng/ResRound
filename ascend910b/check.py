"""Run numerical checks on CPU (portable kernels) or the target NPU (hardware and gradients)."""
import argparse

import torch

from . import ops
from h200.recipes import core, tetrajet


def portable(device):
    # Exhaust every adjacent E4M3 midpoint, both neighbors and both signs.
    levels = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    mid = (levels[1:] + levels[:-1]) * .5
    values = torch.cat((levels, mid, mid.nextafter(torch.zeros_like(mid)),
                        mid.nextafter(torch.full_like(mid, 449)), torch.tensor([449.])))
    values = torch.cat((values, -values))
    expected = values.clamp(-448, 448).to(torch.float8_e4m3fn).float()
    torch.testing.assert_close(ops.e4m3(values.to(device)).cpu(), expected, rtol=0, atol=0)

    g = torch.Generator().manual_seed(1124)
    w = torch.randn(64, 256, generator=g).bfloat16()
    q = core.quantize(w, radius=3)
    peak = w.abs().amax().float()
    rows = w.to(device).float().reshape(64, -1, 16)
    for radius, protect in ((1, True), (3, False)):
        ref = core.quantize(w, radius=radius, protect_zero=protect)
        code, scale = ops.chunk_operator(ops.row_search, rows)(
            rows, ref.global_scale.to(device), (peak * (1. / 2688.)).to(device), radius, protect)
        torch.testing.assert_close(code.cpu().reshape_as(w), ref.codes, rtol=0, atol=0)
        torch.testing.assert_close(scale.cpu(), ref.scale, rtol=0, atol=0)
    for tile, sr in ((1, False), (1, True), (16, False)):
        torch.manual_seed(492)
        ref = core.quantize(w, tile=tile, stochastic=sr)
        torch.manual_seed(492)
        sample = torch.rand_like(rows.cpu()).to(device) if sr else None
        code, scale = ops.chunk_operator(ops.block_quantize, rows)(
            rows, ref.global_scale.to(device), tile, False, sample)
        torch.testing.assert_close(code.cpu().reshape_as(w), ref.codes, rtol=0, atol=0)
        torch.testing.assert_close(scale.cpu(), ref.scale, rtol=0, atol=0)
    for size in (16, 128):
        signs = torch.randint(0, 2, (size,), generator=g)*2-1
        matrix = core._signed_rotation(signs)
        basis = matrix[:, 0].contiguous().to(device)
        rotated = ops.chunk_operator(ops.butterfly, rows)(
            w.to(device), basis, ops.hadamard_order(size, device))
        torch.testing.assert_close(rotated.cpu(), core._apply_rotation(w, matrix), atol=2e-6, rtol=2e-6)
    expected_main, expected_tail, _ = core.shared_weights(w, q)
    scale = (q.scale / q.global_scale).to(torch.float8_e4m3fn).float() * (peak * (1. / 2688.))
    main, offset = ops.chunk_operator(ops.fit_chunk, rows)(w.to(device), q.codes.to(device), scale.to(device))
    torch.testing.assert_close(main.bfloat16().cpu(), expected_main, rtol=0, atol=0)
    tail = core.quantize(offset.bfloat16().cpu()*2, global_scale=peak*(1./2688.)).value
    torch.testing.assert_close(tail, expected_tail, rtol=0, atol=0)
    for seed in (0, 2**32 - 1, 49392342 * 0x9e3779b1):
        torch.testing.assert_close(ops.tetra_noise(rows, seed).cpu(),
                                   tetrajet._noise(rows.cpu(), seed), rtol=0, atol=0)

    groups = rows.reshape(64, -1, 8, 16)
    for seed in (None, 123):
        noise = None if seed is None else ops.tetra_noise(groups, seed)
        value, micro, code = ops.chunk_operator(ops.tetra_chunk, rows)(groups, noise)
        expected = tetrajet._qdq(w.float(), seed, detail=True)
        for observed, ref in zip((value, micro.expand_as(groups), code), expected):
            torch.testing.assert_close(observed.cpu().reshape_as(w), ref, rtol=0, atol=0)
    seed = 1041
    group = w.float().reshape(64, -1, 16)
    code, scales = ops.chunk_operator(ops.eden_estimate, rows)(group.to(device))
    noise = core._scale_thresholds(seed, 16, device)
    noise = noise[(torch.arange(64, device=device) // 32) % 2].unsqueeze(-1)
    value = ops.chunk_operator(ops.eden_decode, rows)(code, scales, scales.amax()/256, noise)
    torch.testing.assert_close(value.cpu().reshape_as(w), core._eden(w.float(), seed), rtol=0, atol=0)


def hardware(device):
    import torch_npu
    from torch.nn import functional as F
    from h200.tests.test_core import assert_close_native, compare_native
    assert_close_native(compare_native(device))
    x = torch.randn(256, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
    u, v = x.float().chunk(2, -1)
    ref = F.silu(u) * v
    got = torch_npu.npu_swiglu(x, dim=-1)
    grad = torch.randn_like(got)
    dx, = torch.autograd.grad(got, x, grad)
    expected_dx, = torch.autograd.grad(ref, x, grad.float())
    for a, b in ((got, ref), (dx, expected_dx)):
        if ((a.float()-b).norm() / b.float().norm()).item() > .02:
            raise AssertionError("fused SwiGLU relative L2 exceeds .02")
    x = torch.randn(2, 128, 4, 32, device=device, dtype=torch.bfloat16)
    q, k, v = [x.detach().clone().requires_grad_() for _ in range(3)]
    upstream = torch.randn_like(x)
    out = ops.attention(q, k, v, 0.)
    fast = torch.autograd.grad(out, (q, k, v), upstream)
    ref_inputs = [tensor.detach().float().requires_grad_() for tensor in (q, k, v)]
    r, s, t = [tensor.transpose(1, 2) for tensor in ref_inputs]
    score = r @ s.transpose(-1, -2) * (32 ** -.5)
    mask = torch.ones((128, 128), dtype=torch.bool, device=device).triu_(1)
    ref = (score.masked_fill(mask, -torch.inf).softmax(-1) @ t).transpose(1, 2)
    grads = torch.autograd.grad(ref, ref_inputs, upstream.float())
    for a, b in zip((out, *fast), (ref, *grads)):
        error = (a.float()-b).norm() / b.norm().clamp_min(1e-12)
        if error.item() > .02:
            raise AssertionError(f"fused causal attention relative L2 {error.item()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "npu"), default="npu")
    args = parser.parse_args()
    if args.device == "npu":
        import torch_npu
        print(torch.__version__, torch_npu.__version__, torch.npu.get_device_name(), flush=True)
        torch.npu.matmul.allow_hf32 = False
    portable(args.device)
    if args.device == "npu":
        hardware(args.device)
    print(f"PASS {args.device}", flush=True)
