"""Run the original Megatron GPT entry with Hopper-emulated training projections."""
import argparse
from collections import Counter
from functools import wraps
import os
from pathlib import Path
import runpy
import sys
import types

from .recipes.core import _ABLATION, linear, set_rounding_counter

ROLES = {"linear_qkv": "qkv", "linear_proj": "proj", "linear_fc1": "fc1", "linear_fc2": "fc2"}
RECIPES = ("bf16", "nvfp4", "sar", "strong_no_residual", "shared_residual", "dense_residual",
           "quartet_ii", *_ABLATION)


def _counter_from_progress(consumed, micro_batch, dp_size, layers, origin):
    if min(micro_batch, dp_size, layers) < 1 or origin < 0 or origin > consumed:
        raise ValueError("Invalid Megatron progress or H200 counter origin")
    microbatches, remainder = divmod(consumed - origin, micro_batch * dp_size)
    if remainder:
        raise ValueError("Consumed samples since the H200 counter origin are not divisible by DP × microbatch")
    return microbatches * layers * len(ROLES)


def _resume_rounding(recipe, layers):
    # The model builder runs BEFORE Megatron restores consumed_train_samples.
    # Arm one callback shared by all projections and read progress on the first training forward.
    pending = recipe not in {"bf16", "nvfp4", "sar"}

    def initialize():
        nonlocal pending
        if not pending:
            return
        from megatron.core import parallel_state
        from megatron.training import get_args
        args = get_args()
        consumed = int(args.consumed_train_samples)
        dp_size = parallel_state.get_data_parallel_world_size()
        origin = int(os.environ.get("H200_MEGATRON_COUNTER_ORIGIN_SAMPLES", "0"))
        position = _counter_from_progress(consumed, args.micro_batch_size, dp_size, layers, origin)
        set_rounding_counter(position)
        if os.environ.get("RANK", "0") == "0":
            print(f"[h200] private rounding counter={position} at consumed samples={consumed}, "
                  f"origin={origin}, dp={dp_size}, micro={args.micro_batch_size}", flush=True)
        pending = False
    return initialize


def _backend(recipe, role, original, initialize):
    def forward(layer, input, weight, bias=None, **flags):
        if not layer.training or recipe == "bf16":
            return original(input=input, weight=weight, bias=bias, **flags)
        if any(flags.get(k) for k in ("sequence_parallel", "allreduce_dgrad",
                                       "gradient_accumulation_fusion")):
            raise RuntimeError("H200 bridge requires TP=1 and unfused gradient accumulation")
        if flags.get("grad_output_buffer") is not None:
            raise RuntimeError("H200 bridge does not implement deferred embedding gradients")
        initialize()
        return linear(input, weight, bias, recipe, role)
    return forward


def bind_model(model, recipe):
    """Retain each original Parameter, optimizer hook, outer parallel forward and state key."""
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear

    if recipe not in RECIPES:
        raise ValueError(f"Unknown H200 recipe {recipe!r}")
    config = model.config
    if (config.tensor_model_parallel_size != 1 or config.pipeline_model_parallel_size != 1
            or config.context_parallel_size != 1 or config.sequence_parallel
            or config.gradient_accumulation_fusion or config.transformer_impl != "local"
            or not config.bf16 or getattr(config, "num_moe_experts", None)
            or getattr(config, "fp8", None) or getattr(config, "fp4", None)):
        raise ValueError("Use a dense BF16 local transformer, TP=PP=CP=1, no native quantization, "
                         "no sequence parallelism and no gradient-accumulation fusion")
    assigned = Counter()
    initialize = _resume_rounding(recipe, config.num_layers)
    for name, layer in model.named_modules():
        role = ROLES.get(name.rsplit(".", 1)[-1])
        if role is None:
            continue
        expected = ColumnParallelLinear if role in ("qkv", "fc1") else RowParallelLinear
        if not isinstance(layer, expected) or not callable(getattr(layer, "_forward_impl", None)):
            raise TypeError(f"Expected a local {expected.__name__} with _forward_impl at {name}")
        if getattr(layer, "_h200_recipe", None):
            raise RuntimeError(f"Projection {name} already has an H200 backend")
        original = layer._forward_impl
        layer._forward_impl = types.MethodType(_backend(recipe, role, original, initialize), layer)
        layer._h200_recipe = recipe
        assigned[role] += 1
    expected_counts = Counter({r: config.num_layers for r in ROLES.values()})
    if assigned != expected_counts:
        raise RuntimeError(f"Unexpected projection coverage: {dict(assigned)}, expected {dict(expected_counts)}")
    if os.environ.get("RANK", "0") == "0":
        print(f"[h200] installed recipe={recipe} projections={dict(assigned)} eval=original_bf16",
              flush=True)
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Megatron checkout containing pretrain_gpt.py")
    parser.add_argument("--recipe", choices=RECIPES, required=True)
    parser.add_argument("megatron_args", nargs=argparse.REMAINDER, help="-- followed by normal Megatron arguments")
    args = parser.parse_args(argv)
    source = args.source.resolve()
    entry = source / "pretrain_gpt.py"
    if not entry.is_file() or not (source / "gpt_builders.py").is_file():
        parser.error("Source checkout must contain pretrain_gpt.py and gpt_builders.py")
    if not args.megatron_args or args.megatron_args[0] != "--":
        parser.error("Pass original Megatron arguments after --")
    sys.path.insert(0, str(source))
    import gpt_builders

    builder = gpt_builders.gpt_builder

    @wraps(builder)
    def build(*args_, **kwargs):
        return bind_model(builder(*args_, **kwargs), args.recipe)

    gpt_builders.gpt_builder = build
    sys.argv = [str(entry), *args.megatron_args[1:]]
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
