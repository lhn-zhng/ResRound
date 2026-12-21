"""Data-parallel FP32 accumulation with sharded AdamW and BF16 weight gathering."""
import math
import torch
import torch.distributed as dist
from torch import nn


class Bucket:
    def __init__(self, params, rank, world):
        size = sum(p.numel() for p in params)
        shard = math.ceil(size / world)
        self.weights = params[0].new_zeros(shard * world)
        self.grad = torch.zeros_like(self.weights, dtype=torch.float32)
        self.views = {}
        offset = 0
        with torch.no_grad():
            for p in params:
                view = slice(offset, offset + p.numel())
                flat = self.weights[view].view_as(p)
                flat.copy_(p)
                p.data = flat
                self.views[p] = self.grad[view].view_as(p)
                offset += p.numel()
            if world > 1:
                dist.broadcast(self.weights, 0)
        self.master = nn.Parameter(self.weights.narrow(0, rank * shard, shard).float().clone())
        self.master.grad = torch.empty_like(self.master) if world > 1 else self.grad
        self.size = len(params)
        self.pending = 0
        self.work = None


class ShardedAdam:
    """Reduce finished buckets in a fixed order during the final backward."""
    def __init__(self, net, world, rank, *, limit=64*1024**2, overlap=True):
        self.world, self.overlap = world, overlap
        self.buckets = []
        self.owner = {}
        groups = []
        # Keep the tied output embedding last: it receives its final gradient
        # only at the embedding lookup. Norm vectors form one no-decay bucket.
        for decay in (.1, 0.):
            buckets = []
            buf, size = [], 0
            for p in reversed(list(net.parameters())):
                if (p.ndim > 1) != bool(decay):
                    continue
                if buf and size + p.numel() > limit:
                    buckets.append(Bucket(buf, rank, world))
                    buf, size = [], 0
                buf.append(p)
                size += p.numel()
            if buf:
                buckets.append(Bucket(buf, rank, world))
            if buckets:
                self.buckets.extend(buckets)
                groups.append(dict(params=[b.master for b in buckets], weight_decay=decay))
        for b in self.buckets:
            for p in b.views:
                self.owner[p] = b
                p.register_post_accumulate_grad_hook(self._accumulate)
        self.opt = torch.optim.AdamW(groups, lr=3e-4, betas=(.9, .95), eps=1.e-8,
                                     fused=self.buckets[0].master.is_cuda)
        self.last = False

    def begin(self):
        self.first = True
        self.next = 0
        for b in self.buckets:
            b.pending = b.size

    @torch.no_grad()
    def _accumulate(self, param):
        b = self.owner[param]
        if self.first:
            b.views[param].copy_(param.grad)
        else:
            b.views[param].add_(param.grad)
        param.grad = None
        if self.last:
            b.pending -= 1
            if self.overlap:
                self._launch()

    def _launch(self):
        while self.next < len(self.buckets) and self.buckets[self.next].pending == 0:
            b = self.buckets[self.next]
            if self.world > 1:
                b.work = dist.reduce_scatter_tensor(b.master.grad, b.grad, async_op=True)
            self.next += 1

    def backward(self, loss, micro, accum):
        self.first = micro == 0
        self.last = micro + 1 == accum
        (loss / accum).backward()

    @torch.no_grad()
    def gather(self):
        works = []
        for b in self.buckets:
            shard = b.master.to(b.weights.dtype)
            if self.world > 1:
                works.append((shard, dist.all_gather_into_tensor(b.weights, shard, async_op=True)))
            else:
                b.weights.copy_(shard)
        for _, work in works:
            work.wait()

    @torch.no_grad()
    def step(self, lr):
        self._launch()
        if self.next != len(self.buckets) or any(b.pending for b in self.buckets):
            raise RuntimeError("Incomplete or repeated gradient in last microbatch")
        grads = []
        for b in self.buckets:
            if b.work is not None:
                b.work.wait()
                b.work = None
            grads.append(b.master.grad)
        if self.world > 1:
            torch._foreach_mul_(grads, 1. / self.world)
        norm2 = torch.stack(torch._foreach_norm(grads)).square().sum()
        if self.world > 1:
            dist.all_reduce(norm2)
        norm = norm2.sqrt()
        if not torch.isfinite(norm).item():
            raise FloatingPointError("Nonfinite gradient norm")
        torch._foreach_mul_(grads, torch.clamp(1. / (norm + 1e-6), max=1.))
        for group in self.opt.param_groups:
            group["lr"] = lr
        self.opt.step()
        self.gather()
        return norm

    def state(self):
        return {"masters": [b.master.detach() for b in self.buckets], "optimizer": self.opt.state_dict()}

    @torch.no_grad()
    def restore(self, payload):
        for b, shard in zip(self.buckets, payload["masters"], strict=True):
            b.master.copy_(shard)
        self.opt.load_state_dict(payload["optimizer"])
        self.gather()
