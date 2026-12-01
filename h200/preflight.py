"""Run locally or via torchrun to check runtime, GPU visibility and the actual collective path."""
import json
import os
import platform
import socket
import shutil
from pathlib import Path

from .recipes.acceleration import enabled

import torch
import torch.distributed as dist

def main():
    rank = int(os.getenv("RANK", 0))
    local = int(os.getenv("LOCAL_RANK", 0))
    world = int(os.getenv("WORLD_SIZE", 1))
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device unavailable. Check the scheduler allocation and container GPU passthrough.")
    torch.cuda.set_device(local)
    info = dict(host=socket.gethostname(), rank=rank, local_rank=local, torch=str(torch.__version__),
                cuda=torch.version.cuda, cpu=platform.machine(), gpu=torch.cuda.get_device_name(local),
                capability=torch.cuda.get_device_capability(local), world=world, free_GiB=round(torch.cuda.mem_get_info()[0]/2**30, 1),
                disk_free_GiB=round(shutil.disk_usage(Path.cwd()).free/2**30, 1))
    probe = torch.zeros((2, 128), device=torch.device("cuda", local), dtype=torch.bfloat16)
    info["quantization_kernels"] = "triton" if enabled(probe) else "torch"
    if info["quantization_kernels"] == "triton":
        from .recipes.core import quantize, shared_weights, _eden
        q = quantize(probe, radius=3)
        _, _, effective = shared_weights(probe, q)
        if torch.count_nonzero(_eden(effective.float(), 42)).item() != 0:
            raise RuntimeError("Fused quantization preflight failed")
    if world > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda", local))
        try:
            values = torch.full((1048576,), rank + 1, device="cuda", dtype=torch.float32)
            dist.all_reduce(values)
            if not (values == world * (world + 1) / 2).all().item():
                raise RuntimeError("Collective checksum failed")
            info["all_reduce"] = "passed"
        finally:
            dist.destroy_process_group()
    print(json.dumps(info), flush=True)

if __name__ == "__main__":
    main()
