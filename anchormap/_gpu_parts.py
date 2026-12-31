"""GPU engine pieces: FFT grid planner, correlation gradient, Adam, batched cluster heads."""
import math

import torch

from anchormap._gpu_kernels import FFTRepulsionFast
from anchormap._gpu_heads import heads_loss, heads_grads


class _Planner:
    """FFT repulsion on a grid that is re-planned only every ``every`` iterations: the grid covers the map with a
    margin, so points stay inside between plans (any that leave count as points on its border). After a jump of the map set plan to
    None and call replan."""

    def __init__(self, alpha, margin=0.15, cell=0.25, max_n=2048, ab=None, quad=False, dim=2, exact_n=0, split=None):
        from anchormap._gpu_kernels import FFTRepulsionQuad, FFTRepulsionQuad3D
        self.quad = quad; self.dim = dim
        if dim == 3:
            self.quad = True
            self.f = FFTRepulsionQuad3D(cell=cell, max_n=max_n, split=split)
            if exact_n and exact_n > 0:
                from anchormap._gpu_kernels import ExactRepulsion3D
                self.f = ExactRepulsion3D()
        else:
            self.f = FFTRepulsionQuad(cell=cell, max_n=max_n, split=split) if quad else FFTRepulsionFast(cell=cell, max_n=max_n, alpha=alpha, ab=ab)
        self.margin, self.cell, self.max_n = margin, cell, max_n
        self.plan = None; self.outl = self.isout = None; self._lag = None
        self.robust = False      # robust box off on the GPU (slower and mixed on EMNIST, 2026-12-05)

    def replan(self, y):
        self._lag = None         # replan_lagged must not go back to an extent from before this plan
        lo = y.min(0).values; hi = y.max(0).values
        n = y.shape[0]
        if self.dim == 3:
            lo, hi = lo.tolist(), hi.tolist()                          # the one host sync of a plan
            ext = max(h_ - l_ for h_, l_ in zip(hi, lo)) + 1e-6
            pad = self.margin * ext
            self.plan = ([l_ - pad for l_ in lo], ext + 2 * pad)
            return
        robust = self.robust and n >= 1000 and not self.quad and self.f.ab is None
        if robust:
            # robust box: 0.5-99.5% quantiles of a strided sample (+25% margin); points outside it are handled
            # exactly (FFTRepulsionFast outl), so a few far points cannot stretch the grid
            sub = y[torch.arange(0, n, max(1, n // 8192), device=y.device)]
            q = torch.quantile(sub, torch.tensor([0.005, 0.995], device=y.device), dim=0)    # [2, 2]
            vals = torch.cat([lo, hi, q.reshape(-1)]).tolist()                              # the one host sync
            lo, hi = vals[0:2], vals[2:4]; ql, qh = vals[4:6], vals[6:8]
        else:
            v = torch.cat([lo, hi]).tolist(); lo, hi = v[:2], v[2:]    # the one host sync of a plan
        ext = max(hi[0] - lo[0], hi[1] - lo[1]) + 1e-6
        self.outl = self.isout = None
        if robust:
            er = max(qh[0] - ql[0], qh[1] - ql[1]); mg = 0.25 * er
            rb = (ql[0] - mg, ql[1] - mg); re = (qh[0] + mg, qh[1] + mg)
            if ext > 1.5 * max(re[0] - rb[0], re[1] - rb[1]):
                out = (y[:, 0] < rb[0]) | (y[:, 0] > re[0]) | (y[:, 1] < rb[1]) | (y[:, 1] > re[1])
                idx = torch.nonzero(out).squeeze(1)
                if 0 < idx.numel() <= n // 50:
                    self.outl, self.isout = idx.contiguous(), out.to(torch.uint8).contiguous()
                    lo, hi = list(rb), list(re); ext = max(re[0] - rb[0], re[1] - rb[1]) + 1e-6
        pad = self.margin * ext
        self.plan = (lo[0] - pad, lo[1] - pad, ext + 2 * pad)

    def replan_lagged(self, y):
        """replan for the settled map (2-D): the box comes from the extent of the map at the previous call, whose copy to the host has
        long finished, and the copy of the current extent is started. The host does not wait for the GPU, whose queue would run dry
        otherwise. The box is a few iterations older; the margin covers that."""
        first = not self._lag
        if first:
            self._lag = [(torch.empty(4, pin_memory=True), torch.cuda.Event()) for _ in range(2)]
        (buf, done), old = self._lag
        buf.copy_(torch.cat([y.min(0).values, y.max(0).values]), non_blocking=True); done.record()
        box, ready = self._lag[0] if first else old
        ready.synchronize()
        lo0, lo1, hi0, hi1 = box.tolist()
        self._lag.reverse()
        ext = max(hi0 - lo0, hi1 - lo1) + 1e-6; pad = self.margin * ext
        self.plan = (lo0 - pad, lo1 - pad, ext + 2 * pad)

    def __call__(self, y):
        lo0, lo1, ext = self.plan
        return self.f.call_planned(y, lo0, lo1, ext, outl=self.outl, isout=self.isout)


def _corr_grad(a, b):
    """1 - corr(a, b) gradient w.r.t. a (b fixed), plus the centred parts; all on the device."""
    ac = a - a.mean(); bc = b - b.mean()
    na = ac.norm() + 1e-12; nb = bc.norm() + 1e-12
    r = (ac * bc).sum() / (na * nb)
    return -(bc / nb - r * ac / na) / na, r


class _Adam:
    """torch.optim.Adam (defaults: betas .9/.999, eps 1e-8, no weight decay) with the same update formula, written
    out: constructing torch.optim.Adam imports torch._dynamo (~1.2 s per process, most of a small run's start-up)."""

    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8):
        self.params = list(params); self.lr = lr; self.b1, self.b2 = betas; self.eps = eps; self.t = 0
        self.m = [torch.zeros_like(p) for p in self.params]; self.v = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.t += 1
        bc1 = 1 - self.b1 ** self.t; bc2 = 1 - self.b2 ** self.t
        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            m.lerp_(p.grad, 1 - self.b1)
            v.mul_(self.b2).addcmul_(p.grad, p.grad, value=1 - self.b2)
            p.addcdiv_(m, (v.sqrt() / math.sqrt(bc2)).add_(self.eps), value=-self.lr / bc1)


class _Heads:
    """MiCS heads as in anchor.core (one learned linear 2 -> k classifier per pool clustering, Adam, temperature,
    warm start), batched: all heads in one [H, kmax, 2] weight tensor with masked padding classes, so a step is one
    einsum + one cross-entropy instead of a Python loop over heads (same per-element Adam updates)."""

    def __init__(self, pool, dev, lr, temp, seed, fused=True):
        H = len(pool); kmax = max(p_[1] for p_ in pool)
        g = torch.Generator(device='cpu').manual_seed(seed)
        b = 1 / math.sqrt(2.0)                                          # torch.nn.Linear(2, k) default init bound
        self.W = ((torch.rand(H, kmax, 2, generator=g) * 2 - 1) * b).to(dev).requires_grad_(True)
        self.b = ((torch.rand(H, kmax, generator=g) * 2 - 1) * b).to(dev).requires_grad_(True)
        mask = torch.full((H, kmax), -1e9)
        for h, p_ in enumerate(pool):
            mask[h, :p_[1]] = 0
        self.mask = mask.to(dev)
        self.labs = torch.stack([p_[0] for p_ in pool], 1)            # [n, H]
        self.ks = [int(p_[1]) for p_ in pool]
        self._idx_cache = {}
        self.opt = _Adam([self.W, self.b], lr=lr)
        self.temp = temp
        self.fused = fused and dev.type == 'cuda'

    def step_grad(self, yn, pts, sel, scale=1.0):
        """One head update (Adam; zero gradient for unselected heads, as autograd gives) and the gradient of
        scale x (mean cross-entropy over points and the selected heads) w.r.t. yn, without autograd. sel: host list.
        Heads are grouped by class count (power-of-two buckets), each group computed at its own width."""
        gy = None
        gW = torch.zeros_like(self.W); gb = torch.zeros_like(self.b)
        den = yn.shape[0] * len(sel) / scale
        groups = {}
        for h in sel:
            groups.setdefault(max(16, 1 << (self.ks[h] - 1).bit_length()), []).append(h)
        for kp, hs in groups.items():
            kb = min(kp, self.W.shape[1], max(self.ks[h] for h in hs))
            key = tuple(hs)
            idx = self._idx_cache.get(key)
            if idx is None:                       # cached: a fresh host->device index copy per step forces a sync
                idx = self._idx_cache[key] = torch.tensor(hs, device=yn.device)
            _, g_, gw_, gb_ = heads_grads(yn, self.W[idx, :kb], self.b[idx, :kb], self.mask[idx, :kb],
                                          self.labs[pts][:, idx], self.temp, denom=den)
            gy = g_ if gy is None else gy + g_
            gW[idx, :kb] = gw_; gb[idx, :kb] = gb_
        self.W.grad = gW; self.b.grad = gb
        self.opt.step()
        return gy

    def loss(self, yn, pts, sel):
        lab = self.labs[pts][:, sel]
        if self.fused:      # fused Triton kernel (anchor.heads_kernel): same loss, no [m, heads, k] logits
            return heads_loss(yn, self.W[sel], self.b[sel], self.mask[sel], lab, self.temp)
        logits = (torch.einsum('mi,hki->mhk', yn, self.W[sel]) + self.b[sel] + self.mask[sel]) / self.temp
        # = cross_entropy(logits, lab) (mean), written as logsumexp - picked logit: torch's nll_loss reduction kernel
        # took ~60 % of the whole MNIST run (10 of 17 s GPU time) at m x heads = 262k rows.
        return (torch.logsumexp(logits, -1) - logits.gather(-1, lab[..., None]).squeeze(-1)).mean()
