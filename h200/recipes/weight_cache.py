"""Checkpoint replay and bounded retention of projection tensors."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import lru_cache

import torch

from ascend910b.ops import accelerated

_active = ContextVar("projection_weight_cache", default=None)
_terminal_replay = ContextVar("terminal_projection_replay", default=False)
_defer_backward_weights = ContextVar("defer_backward_weights", default=False)
_capture_output = ContextVar("capture_projection_output", default=None)
_replay_output = ContextVar("replay_projection_output", default=None)


class WeightCache:
    def __init__(self, max_mib, *, host=False):
        self.host = host
        self.budget = max_mib * 2**20
        self.used = 0
        self.entries = {}
        self.pairs = None
        self.host_pairs = None

    def get(self, weight, recipe):
        if not (weight.is_cuda or accelerated(weight)):
            return None
        key = weight, recipe
        entry = self.entries.get(key)
        if entry is not None:
            version, size, operands = entry
            if version == weight._version:
                return tuple(x.load() for x in operands) if self.host else operands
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
            saved = tuple(_HostTensor(x) for x in operands) if self.host else operands
            self.entries[weight, recipe] = weight._version, size, saved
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
def _weight_cache(max_mib, pair_bytes, host_pair_mib):
    cache = WeightCache(max_mib)
    if pair_bytes:
        if not 0 <= pair_bytes <= cache.budget:
            raise ValueError("pair cache exceeds the step budget")
        cache.budget -= pair_bytes
        cache.pairs = WeightCache(0)
        cache.pairs.budget = pair_bytes
    if host_pair_mib:
        cache.host_pairs = WeightCache(host_pair_mib, host=True)
    with _activate(cache):
        try:
            yield
        finally:
            # Checkpoint replay closures can keep the cache object alive.
            cache.entries.clear()
            cache.used = 0
            cache.pairs = cache.host_pairs = None


def weight_cache(max_mib, *, pair_bytes=0, host_pair_mib=0):
    return _weight_cache(max_mib, pair_bytes, host_pair_mib) if max_mib else nullcontext()


def defers_backward_weights():
    return _defer_backward_weights.get()


def replays_terminal_projection(role="fc2"):
    return _terminal_replay.get() == role and role is not None


class ProjectionReplayBudget:
    def __init__(self, max_mib, *, host=False):
        self.remaining = max_mib * 2**20
        self.host = host


@lru_cache(maxsize=16)
def _transfer_stream(device):
    return torch.npu.Stream(device=device)


class _HostTensor:
    def __init__(self, source):
        self.device = source.device
        self.prefetched = None
        self.ready = None
        if self.device.type == "cpu":
            self.value = source.detach().clone()
            return
        self.value = torch.empty_like(source, device="cpu", pin_memory=True)
        stream = _transfer_stream(self.device)
        stream.wait_stream(torch.npu.current_stream(self.device))
        with torch.npu.stream(stream):
            self.value.copy_(source.detach(), non_blocking=True)
            source.record_stream(stream)

    def prefetch(self):
        if self.device.type == "cpu" or self.prefetched is not None:
            return
        # D2H and H2D are ordered on the same transfer stream.
        stream = _transfer_stream(self.device)
        with torch.npu.stream(stream):
            self.prefetched = self.value.to(self.device, non_blocking=True)
            self.ready = torch.npu.Event()
            self.ready.record(stream)

    def load(self):
        if self.device.type == "cpu":
            return self.value
        self.prefetch()
        consumer = torch.npu.current_stream(self.device)
        consumer.wait_event(self.ready)
        value = self.prefetched
        value.record_stream(consumer)
        self.prefetched = self.ready = None
        return value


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
            slot.value = _HostTensor(output) if slot.budget.host else output.detach()
            slot.budget.remaining -= size


def take_checkpoint_output(role):
    slots = _replay_output.get()
    slot = slots.get(role) if slots is not None else None
    if slot is not None:
        output = slot.value
        slot.value = None
        return output.load() if isinstance(output, _HostTensor) else output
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
            if slots:
                for slot in slots.values():
                    if isinstance(slot.value, _HostTensor):
                        slot.value.prefetch()
            with _activate(cache), recompute_context():
                yield
        finally:
            if slots:
                for slot in slots.values():
                    if isinstance(slot.value, _HostTensor):
                        slot.value.prefetched = slot.value.ready = None
            _replay_output.reset(output_token)
            _terminal_replay.reset(token)

    return capture() if slots is not None or defer_backward_weights else nullcontext(), replay()
