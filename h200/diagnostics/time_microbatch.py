"""Time full-model forward and backward on one GPU, including configured checkpoint replay."""
import argparse
import json
import statistics
import time

import torch

from ..model import CONFIGS, RECIPES, LanguageModel
from ..train import token_loss
from ..recipes.weight_cache import weight_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=CONFIGS, default="7b")
    parser.add_argument("--recipe", choices=RECIPES, default="shared_residual")
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3, help="timed groups after one warmup group")
    parser.add_argument("--recompute-layers", type=int, help="checkpoint the first N blocks (default: all)")
    parser.add_argument("--accumulation", type=int, default=1, help="microbatches in each timed group")
    parser.add_argument("--tetra-phase", choices=("initial", "mixed"), default="initial",
                        help="use a seeded frozen channel order to time the post-calibration mixed path")
    parser.add_argument("--weight-cache-mib", type=int, default=0)
    parser.add_argument("--recompute-attention-layers", type=int)
    parser.add_argument("--replay-output-cache-mib", type=int, default=0)
    parser.add_argument("--replay-qkv-cache-mib", type=int, default=0)
    args = parser.parse_args()
    if min(args.replay_output_cache_mib, args.replay_qkv_cache_mib) < 0:
        parser.error("checkpoint output cache budgets must be nonnegative")
    if args.weight_cache_mib < 0:
        parser.error("weight-cache-mib must be nonnegative")
    if min(args.micro_batch, args.repeats, args.accumulation) < 1:
        parser.error("micro-batch, repeats and accumulation must be positive")
    if args.tetra_phase == "mixed" and args.recipe != "tetrajet_v2":
        parser.error("--tetra-phase mixed requires --recipe tetrajet_v2")

    torch.manual_seed(1234)
    config = CONFIGS[args.model]
    with torch.device("cuda"):
        model = LanguageModel(config, args.recipe, recompute_layers=args.recompute_layers,
                              recompute_attention_layers=args.recompute_attention_layers,
                              replay_output_cache_mib=args.replay_output_cache_mib,
                              replay_qkv_cache_mib=args.replay_qkv_cache_mib)
        if args.tetra_phase == "mixed":
            from ..recipes.tetrajet import TetraLinear
            for layer in model.modules():
                if isinstance(layer, TetraLinear):
                    layer.channel_order.copy_(torch.randperm(layer.in_features))
                    layer.phase.fill_(2)
                    layer._ranking_phase = 2
        tokens = torch.randint(config.vocab, (args.accumulation, args.micro_batch, config.context + 1))
    times, micro_times = [], []
    for i in range(1 + args.repeats):
        model.zero_grad(set_to_none=True)
        if args.recipe in ("awr", "sar_awr"):
            from ..recipes.baselines import after_optimizer_step
            after_optimizer_step(model, None, i)
        events = ([torch.cuda.Event(enable_timing=True) for _ in range(args.accumulation + 1)]
                  if args.accumulation > 1 else [])
        torch.cuda.synchronize()
        start = time.monotonic()
        if events:
            events[0].record()
        with weight_cache(args.weight_cache_mib):
            for j, micro in enumerate(tokens, 1):
                with torch.autocast("cuda", torch.bfloat16, cache_enabled=args.recipe != "bf16"):
                    loss = token_loss(model(micro[:, :-1]), micro[:, 1:])
                (loss if args.accumulation == 1 else loss / args.accumulation).backward()
                if events:
                    events[j].record()
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        if i == 0:
            warmup = elapsed
        else:
            times.append(elapsed)
            if events:
                micro_times.append([a.elapsed_time(b) / 1000 for a, b in zip(events, events[1:])])
    print(json.dumps(dict(model=args.model, recipe=args.recipe, gpu=torch.cuda.get_device_name(),
                          micro_batch=args.micro_batch, sequence_length=config.context,
                          accumulation=args.accumulation, recompute_layers=model.recompute_layers,
                          weight_cache_mib=args.weight_cache_mib,
                          replay_output_cache_mib=args.replay_output_cache_mib,
                          replay_qkv_cache_mib=args.replay_qkv_cache_mib,
                          recompute_attention_layers=model.recompute_attention_layers,
                          tetra_phase=args.tetra_phase if args.recipe == "tetrajet_v2" else None,
                          warmup_s=warmup, samples_s=times, median_s=statistics.median(times),
                          microbatch_samples_s=micro_times,
                          peak_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30)))


if __name__ == "__main__":
    main()
