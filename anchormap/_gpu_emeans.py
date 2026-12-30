"""Mini-batch k-means with running statistics (e-means style), a few kernel launches per batch.

No mass-based revival: a small, distant cluster keeps its centre. Empty centres (never assigned) are reseeded at the
worst-fit points instead. Nearest centres come from one matrix product: rows (x, 1) times columns (c, -|c|^2 / 2)."""
import math

import torch
import triton
import triton.language as tl

from anchormap._gpu_launch import fast


@fast
@triton.jit
def _accumulate_kernel(g, xb, xD, sm, cnt, lab, m, K, D, DS, KB: tl.constexpr, DB: tl.constexpr, ACC: tl.constexpr, LAB: tl.constexpr):
    # row i of g [m, K] = x_i . c_k - |c_k|^2 / 2: its largest entry is the nearest centre; adds x_i to that centre's sum
    i = tl.program_id(0).to(tl.int64)
    best = tl.full([KB], float('-inf'), tl.float32); arg = tl.zeros([KB], dtype=tl.int32)
    ar = tl.arange(0, KB)
    for k0 in range(0, K, KB):
        k = k0 + ar
        v = tl.load(g + i * K + k, mask=k < K, other=float('-inf'))
        t = v > best
        arg = tl.where(t, k, arg); best = tl.where(t, v, best)
    bm = tl.max(best, 0)
    a = tl.min(tl.where(best == bm, arg, K), 0)
    if LAB:
        tl.store(lab + i, a.to(tl.int64))
    if ACC:
        tl.atomic_add(cnt + a, 1.0, sem='relaxed')
        for d0 in range(0, D, DB):
            d = d0 + tl.arange(0, DB); md = d < D
            tl.atomic_add(sm + a * D + d, tl.load(xb + i * DS + d, mask=md, other=0.0), mask=md, sem='relaxed')


@fast
@triton.jit
def _update_kernel(N, S, C, sm, cnt, alpha, D, DB: tl.constexpr):
    # running statistics of centre k, its position (columns 0 .. D - 1 of C) and -|c|^2 / 2 (column D); clears the sums
    k = tl.program_id(0)
    nk = (1.0 - alpha) * tl.load(N + k) + alpha * tl.load(cnt + k)
    tl.store(N + k, nk); tl.store(cnt + k, 0.0)
    q = tl.zeros([DB], dtype=tl.float32)
    for d0 in range(0, D, DB):
        d = d0 + tl.arange(0, DB); md = d < D
        s = (1.0 - alpha) * tl.load(S + k * D + d, mask=md, other=0.0) + alpha * tl.load(sm + k * D + d, mask=md, other=0.0)
        c = s / tl.maximum(nk, 1e-10)
        tl.store(S + k * D + d, s, mask=md); tl.store(C + k * (D + 1) + d, c, mask=md); tl.store(sm + k * D + d, 0.0, mask=md)
        q += c * c
    tl.store(C + k * (D + 1) + D, -0.5 * tl.sum(q, 0))


def _with_norms(c):
    return torch.cat([c, -0.5 * (c * c).sum(1, keepdim=True)], 1).contiguous()


def _lanes(k):
    return max(16, triton.next_power_of_2(min(k, 128)))


def _assign(xa, C, sm, cnt):
    """Nearest centre of every row; adds the rows and the counts of every centre to sm and cnt."""
    n = xa.shape[0]; K = C.shape[0]; D = xa.shape[1] - 1
    a = torch.empty(n, dtype=torch.long, device=xa.device)
    for s in range(0, n, 16384):
        xb = xa[s:s + 16384]
        _accumulate_kernel[(xb.shape[0],)](xb @ C.T, xb, xb, sm, cnt, a[s:s + 16384], xb.shape[0], K, D, D + 1,
                                           KB=_lanes(K), DB=32, ACC=True, LAB=True, num_warps=1)
    return a


def emeans(x, k, epochs=3, batch=4096, seed=0):
    """(centres [k, D], centre of every point, points per centre): running statistics over `epochs` passes in batches, then an
    exact assignment and the means of the assigned points."""
    dev = x.device; g = torch.Generator(device=dev).manual_seed(seed); n, D = x.shape
    x = x.float(); xm = x.mean(0, keepdim=True)                        # centred: |x|^2 does not swamp the product
    xa = torch.cat([x - xm, torch.ones(n, 1, device=dev)], 1)
    c = (x[torch.randperm(n, device=dev, generator=g)[:k]] - xm).contiguous()
    N = torch.full((k,), 1e-10, device=dev); S = c * 1e-10; C = _with_norms(c)
    sm = torch.zeros(k, D, device=dev); cnt = torch.zeros(k, device=dev)
    batches = max(1, n // batch); steps = epochs * batches; t = 0
    for _ in range(epochs):
        xp = xa[torch.randperm(n, device=dev, generator=g)[:batches * batch]]
        for s in range(0, xp.shape[0], batch):
            xb = xp[s:s + batch]; m = xb.shape[0]
            _accumulate_kernel[(m,)](xb @ C.T, xb, xb, sm, cnt, xb, m, k, D, D + 1, KB=_lanes(k), DB=32, ACC=True, LAB=False,
                                     num_warps=1)
            alpha = 0.5 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t / steps))); t += 1
            _update_kernel[(k,)](N, S, C, sm, cnt, float(alpha), D, DB=32, num_warps=1)
    a = _assign(xa, C, sm, cnt)
    if bool((cnt == 0).any()):
        c = C[:, :D].clone(); err = (xa[:, :D] - c[a]).square().sum(1)
        empty = torch.nonzero(cnt == 0).squeeze(1); c[empty] = xa[err.topk(len(empty)).indices, :D]
        sm.zero_(); cnt.zero_(); a = _assign(xa, _with_norms(c), sm, cnt)
    return sm / cnt.clamp_min(1)[:, None] + xm * (cnt > 0)[:, None], a, cnt.long()
