"""Checkpoint replay and bounded retention of projection tensors."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar

from ascend910b.ops import accelerated

_active = ContextVar("projection_weight_cache", default=None)
_terminal_replay = ContextVar("terminal_projection_replay", default=False)
_defer_backward_weights = ContextVar("defer_backward_weights", default=False)
_capture_output = ContextVar("capture_projection_output", default=None)
_replay_output = ContextVar("replay_projection_output", default=None)


class WeightCache:
    def __init__(self, max_mib):
        self.budget = max_mib * 2**20
        self.used = 0
        self.entries = {}

    def get(self, weight, recipe):
        if not (weight.is_cuda or accelerated(weight)):
            return None
        key = weight, recipe
        entry = self.entries.get(key)
        if entry is not None:
            version, size, operands = entry
            if version == weight._version:
                return operands
            self.used -= size
            del self.entries[key]
        return None

    def fits(self, weight, size):
        return (weight.is_cuda or accelerated(weight)) and size <= self.budget - self.used

    def put(self, weight, recipe, operands):
        if not (weight.is_cuda or accelerated(weight)):
            return
        # Callers deduplicate fields that refer to the same tensor.
        size = sum(tensor.numel() * tensor.element_size() for tensor in operands if tensor is not None)
        if self.fits(weight, size):
            self.entries[weight, recipe] = weight._version, size, operands
            self.used += size


def active_weight_cache():
    return _active.get()


@contextmanager
def _activate(cache):
    token = _active.set(cache)
    try:
        yield
    finally:
        _active.reset(token)


@contextmanager
def _weight_cache(max_mib):
    cache = WeightCache(max_mib)
    with _activate(cache):
        try:
            yield
        finally:
            # Checkpoint replay closures can keep the cache object alive.
            cache.entries.clear()
            cache.used = 0


def weight_cache(max_mib):
    return _weight_cache(max_mib) if max_mib else nullcontext()


def defers_backward_weights():
    return _defer_backward_weights.get()


def replays_terminal_projection(role="fc2"):
    return _terminal_replay.get() == role and role is not None


class ProjectionReplayBudget:
    def __init__(self, max_mib):
        self.remaining = max_mib * 2**20


class _ProjectionOutput:
    def __init__(self, budget):
        self.budget = budget
        self.value = None


def captures_checkpoint_output(role):
    slots = _capture_output.get()
    return slots is not None and role in slots


def capture_checkpoint_output(role, output):
    slots = _capture_output.get()
    slot = slots.get(role) if slots is not None else None
    if slot is not None and slot.value is None:
        size = output.numel() * output.element_size()
        if output.is_contiguous() and size <= slot.budget.remaining:
            slot.value = output.detach()
            slot.budget.remaining -= size


def take_checkpoint_output(role):
    slots = _replay_output.get()
    slot = slots.get(role) if slots is not None else None
    if slot is not None:
        output = slot.value
        slot.value = None
        return output
    return None


def checkpoint_context(recompute_context, *, omit_terminal_output=False, output_budgets=None, terminal_role="fc2",
                       defer_backward_weights=False):
    cache = _active.get()
    if cache is None and not omit_terminal_output and not output_budgets and not defer_backward_weights:
        return nullcontext(), recompute_context()
    slots = {role: _ProjectionOutput(budget) for role, budget in output_budgets.items()} if output_budgets else None

    @contextmanager
    def capture():
        token = _capture_output.set(slots)
        weight_token = _defer_backward_weights.set(defer_backward_weights)
        try:
            yield
        finally:
            _capture_output.reset(token)
            _defer_backward_weights.reset(weight_token)

    @contextmanager
    def replay():
        token = _terminal_replay.set(terminal_role if omit_terminal_output else False)
        output_token = _replay_output.set(slots)
        try:
            with _activate(cache), recompute_context():
                yield
        finally:
            _replay_output.reset(output_token)
            _terminal_replay.reset(token)

    return capture() if slots is not None or defer_backward_weights else nullcontext(), replay()
