"""Keep a bounded subset of a ZeRO rank's FP32 AdamW moments on the host between updates."""
import torch


class StagedAdamW(torch.optim.AdamW):
    def configure_staging(self, stage_mib):
        budget = stage_mib * 2**20
        self.staged = {}
        self.staged_bytes = 0
        params = [p for group in self.param_groups for p in group["params"]]
        for p in sorted(params, key=lambda p: p.numel(), reverse=True):
            size = 2 * p.numel() * p.element_size()
            if size <= budget - self.staged_bytes:
                self.staged[p] = {}
                self.staged_bytes += size

    def _park(self, p):
        buffers = self.staged[p]
        for name in ("exp_avg", "exp_avg_sq"):
            value = self.state[p].get(name)
            if value is None:
                continue
            if name not in buffers:
                buffers[name] = torch.empty_like(value, device="cpu", pin_memory=p.device.type != "cpu")
            # Blocking D2H lets the allocator reuse this parameter's device storage immediately.
            buffers[name].copy_(value)
            self.state[p][name] = buffers[name]

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        for p in self.staged:
            self._park(p)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        original = self.param_groups
        try:
            for group in original:
                # Bound the extra tensor lists created by the native foreach update.
                batch, size = [], 0
                for p in group["params"]:
                    if p.grad is None or p in self.staged:
                        continue
                    nbytes = p.numel() * p.element_size()
                    if batch and size + nbytes > 128 * 2**20:
                        self.param_groups = [dict(group, params=batch)]
                        super().step()
                        batch, size = [], 0
                    batch.append(p)
                    size += nbytes
                if batch:
                    self.param_groups = [dict(group, params=batch)]
                    super().step()
                for p in group["params"]:
                    if p.grad is None or p not in self.staged:
                        continue
                    for name, buffer in self.staged[p].items():
                        self.state[p][name] = buffer.to(p.device, copy=True)
                    self.param_groups = [dict(group, params=[p])]
                    super().step()
                    self._park(p)
        finally:
            self.param_groups = original
        return loss
