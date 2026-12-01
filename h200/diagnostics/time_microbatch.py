"""Time a full training forward and backward on one GPU, including activation recomputation."""
import argparse
import json
import statistics
import time

import torch

from ..model import CONFIGS, RECIPES, LanguageModel
from ..train import token_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=CONFIGS, default="7b")
    parser.add_argument("--recipe", choices=RECIPES, default="shared_residual")
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3, help="timed microbatches after one warmup")
    args = parser.parse_args()
    if min(args.micro_batch, args.repeats) < 1:
        parser.error("micro-batch and repeats must be positive")

    torch.manual_seed(1234)
    config = CONFIGS[args.model]
    with torch.device("cuda"):
        model = LanguageModel(config, args.recipe, recompute=True)
        tokens = torch.randint(config.vocab, (args.micro_batch, config.context + 1))
    times = []
    for i in range(1 + args.repeats):
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        start = time.monotonic()
        with torch.autocast("cuda", torch.bfloat16):
            loss = token_loss(model(tokens[:, :-1]), tokens[:, 1:])
        loss.backward()
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        if i == 0:
            warmup = elapsed
        else:
            times.append(elapsed)
    print(json.dumps(dict(model=args.model, recipe=args.recipe, gpu=torch.cuda.get_device_name(),
                          micro_batch=args.micro_batch, sequence_length=config.context,
                          warmup_s=warmup, samples_s=times, median_s=statistics.median(times),
                          peak_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30)))


if __name__ == "__main__":
    main()
