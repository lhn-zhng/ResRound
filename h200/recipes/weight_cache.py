"""Optional per-step reuse of deterministic projection operands."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar

_active = ContextVar("projection_weight_cache", default=None)
_terminal_replay = ContextVar("terminal_projection_replay", default=False)


class WeightCache:
    def __init__(self, max_mib):
        self.budget = max_mib * 2**20
        self.used = 0
        self.entries = {}

    def get(self, weight, recipe):
        if not weight.is_cuda:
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
        return weight.is_cuda and size <= self.budget - self.used

    def put(self, weight, recipe, operands):
        if not weight.is_cuda:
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


def replays_terminal_projection():
    return _terminal_replay.get()


def checkpoint_context(recompute_context, *, omit_terminal_output=False):
    cache = _active.get()
    if cache is None and not omit_terminal_output:
        return nullcontext(), recompute_context()

    @contextmanager
    def replay():
        token = _terminal_replay.set(omit_terminal_output)
        try:
            with _activate(cache), recompute_context():
                yield
        finally:
            _terminal_replay.reset(token)

    return nullcontext(), replay()
