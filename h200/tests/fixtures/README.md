# Blackwell reference for the shared-residual projection

`blackwell_pair.pt` is a CPU tensor dictionary containing synthetic inputs and outputs from the deployed training machine. Its SHA-256 is `8501bd2d92884f8fe0f9f59ce3bac06a87f5ebe0f343e78031143ff336bc6911`. The generator is [export_native_fixture.py](../export_native_fixture.py). It used a 128 × 256 input, 128 × 256 weight, 128 × 128 output gradient, CPU seed 711 and the source run's first rank-0 private rounding seed. The tensors contain no training examples or learned weights.

The export runs the actual r207 threshold selector, TE rowwise producer, fitted main and half-width residual kernel, native FP4 matrix product, and the source's Quartet-II backward kernels. It uses BF16 dense addition for the isolated protected-activation correction. The checkpoint, optimizer, distributed transport and model-level training loop are outside the scope of this projection test.

## Replay on the target machine

From the repository root run `python -m h200.tests.test_core --device cuda`. Use `--device cpu` for a CPU comparison. Run the test in a single process with rank 0. The command prints per-tensor relative L2 error, number of differing BF16 elements and total elements.

On the original RTX PRO 6000 Blackwell, the H200 PyTorch reference matched the dense SAR activation, wide input and weight, effective DGRAD weight and all four independently decoded MS-EDEN operands element for element. The respective end-to-end relative L2 errors for the projection output, input gradient and weight gradient were 0.002722, 0.003284 and 0.002994. The CPU replay produced 0.002724, 0.003284 and 0.002994. BF16 matmuls consume rounded decoded values, whereas native FP4 GEMMs apply the micro- and tensor-scale factors to their low-precision products. The test tolerances allow for this accumulation difference and backend rounding. Full H200 training quality needs a matched trajectory.

Separately, the archived 345M scale-refit capture `sar_qii_weighted_scale_screen_20261118/capture_00.pt` (SHA-256 `b4fc26ebc01c16b3419f1ce0a39b3c9c7eb6278b22ec1ec5e5fbf68f33503484`) records 128 sampled rows of width 1,024 for each operand. Using its full-tensor amax, the reference matched all 131,072 decoded weight values and all 131,072 decoded dense activation values on CPU. That capture is held separately from the synthetic fixture.

## Source identifiers

The primary fitter and runtime are recorded in [source-manifest.json](../../native_reference/source-manifest.json). Additional files used in the original experiment are listed below.

| Source relative to experiment root | SHA-256 |
|---|---|
| `qii_grad_clean_sar10000_20261108/qii_ops.py` | `0dc206f7550270045ac09c8cec4dc07f872113717bbeeb0194c07c8a71ada184` |
| `qii_grad_clean_sar10000_20261108/vendor/quartet2/_quartet2.abi3.so` | `909c4f9bc4f04e56f35a1c27dcf030ee5549a9bc3f3bfdcff9d1f497ef6b4a95` |
| `sar_qii_no_backward_correction_20261119/long/direct_qii.py` | `dc5dd51a51c044a2e2ed377d0506c0ecfd9a6fcd4946fe5b54c4abbfbea06498` |
| `qii_grad_clean_sar10000_20261108/quartet_backward.py` (early corrected ablations) | `2269bf9c24712ebc09a639ed8850282a88c9526f211d07902813a845ce9a41fe` |

The Quartet-II transform, FP4 rounding, E4M3 stochastic scale rounding and swizzle follow the upstream numerical implementation. Copyright (c) 2026 IST Austria, developed by Erik Schultheis. Upstream kernel sources identify Apache-2.0. [Quartet-II upstream](https://github.com/IST-DASLab/Quartet-II/tree/5f2a47e8f464b17ef4b1cac78db8d14edd1f3f7d/kernels)
