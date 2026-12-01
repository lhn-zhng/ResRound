"""The rebuttal's frozen-block comparisons using the portable NVFP4 numeric backend."""
import argparse
import json

import torch

from .mechanisms import QuantizedLinear, block_forward, error_stats

@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    data = p.add_mutually_exclusive_group(required=True)
    data.add_argument("--sample", help="torch tensor dictionary with weights, x, calibration")
    data.add_argument("--synthetic", action="store_true", help="diagnostic data only")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    device = torch.device(args.device)
    if args.synthetic:
        gen = torch.Generator().manual_seed(42)
        def rand(*shape):
            return (.05 * torch.randn(*shape, generator=gen)).bfloat16().to(device)
        x, calib = rand(1, 128, 128), rand(1, 128, 128)
        w = {k: rand(*shape) for k, shape in dict(qkv=(384,128), proj=(128,128), fc1=(512,128), fc2=(128,256)).items()}
        for k in ("norm1", "norm2"):
            w[k] = torch.ones(128, device=device, dtype=torch.bfloat16)
    else:
        result = torch.load(args.sample, map_location=device, weights_only=True)
        x, calib, w = result["x"], result["calibration"], result["weights"]
    ref, _ = block_forward(x, w)
    ref = ref.float()
    ref_norm = ref.norm().clamp_min(1e-20)
    _, acts = block_forward(calib, w, capture=True, capture_device=device)
    modules = {k: QuantizedLinear(w[k], fixed_weights=True) for k in acts}
    for name, module in modules.items():
        module.calibrate(acts[name])
    del acts
    for method in ("te", "sar", "occ", "hcp_full_cached", "hcp_full_dynamic", "chon_style"):
        def apply(name, value):
            arm = method
            if method == "chon_style":
                arm = "hcp_full_cached"
            return modules[name].run(value, arm, metadata=False)[0]
        out, extras = block_forward(x, w, apply, protect_v=method=="chon_style", bf16_fc2=method=="te")
        if method == "te":
            fc2_stats = error_stats(extras["bf16_fc2_output"], ref, reference_norm=ref_norm)
        print(json.dumps({"method": method, **error_stats(out, ref, reference_norm=ref_norm)}))
    print(json.dumps({"method": "bf16_fc2", **fc2_stats}))

if __name__ == "__main__":
    main()
