"""Cluster-level global term in two Triton kernels (replaces ~35 small torch ops per iteration).

For one clustering (labels lab, k clusters): the map means g_a of the clusters, the correlation r between
s_ab^(1/2) = |g_a - g_b|^(1/2) (A) and the data's sqrt distances between the cluster means (dh) over all pairs of
non-empty clusters, and the gradient of 1 - r with respect to each map mean, spread over the cluster's points
(divided by its size). Same formulas as the torch reference (`reference` below, tests_pkg).
"""
import math

import torch

from anchormap._gpu_launch import fast
import triton
import triton.language as tl


@fast
@triton.jit
def _means_kernel(y, perm, starts, cnt, g2, BLOCK: tl.constexpr, DIM: tl.constexpr = 2):
    a = tl.program_id(0)
    s0 = tl.load(starts + a); c = tl.load(cnt + a)
    acc0 = tl.zeros([BLOCK], dtype=tl.float32); acc1 = tl.zeros([BLOCK], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK], dtype=tl.float32)
    for k in range(0, c, BLOCK):
        o = k + tl.arange(0, BLOCK)
        mk = o < c
        i = tl.load(perm + s0 + o, mask=mk, other=0).to(tl.int64)
        acc0 += tl.load(y + DIM * i, mask=mk, other=0.0)
        acc1 += tl.load(y + DIM * i + 1, mask=mk, other=0.0)
        if DIM == 3:
            acc2 += tl.load(y + DIM * i + 2, mask=mk, other=0.0)
    inv = 1.0 / tl.maximum(c, 1).to(tl.float32)
    tl.store(g2 + DIM * a, tl.sum(acc0, 0) * inv)
    tl.store(g2 + DIM * a + 1, tl.sum(acc1, 0) * inv)
    if DIM == 3:
        tl.store(g2 + DIM * a + 2, tl.sum(acc2, 0) * inv)


@fast
@triton.jit
def _moments_kernel(g2, cnt, bcm, k, sums, KB: tl.constexpr, DIM: tl.constexpr = 2):
    # program a: moments of A over the pairs (a, b), b > a, both clusters non-empty
    a = tl.program_id(0)
    ca = tl.load(cnt + a)
    ga0 = tl.load(g2 + DIM * a); ga1 = tl.load(g2 + DIM * a + 1)
    if DIM == 3:
        ga2 = tl.load(g2 + DIM * a + 2)
    sA = tl.zeros([KB], dtype=tl.float32); sAA = tl.zeros([KB], dtype=tl.float32); sAB = tl.zeros([KB], dtype=tl.float32)
    for b0 in range(0, k, KB):
        b = b0 + tl.arange(0, KB)
        mk = (b > a) & (b < k) & (tl.load(cnt + b, mask=b < k, other=0) > 0) & (ca > 0)
        d0 = ga0 - tl.load(g2 + DIM * b, mask=mk, other=0.0); d1 = ga1 - tl.load(g2 + DIM * b + 1, mask=mk, other=0.0)
        if DIM == 3:
            d2 = ga2 - tl.load(g2 + DIM * b + 2, mask=mk, other=0.0)
            A = tl.where(mk, tl.sqrt(tl.sqrt(d0 * d0 + d1 * d1 + d2 * d2 + 1e-8)), 0.0)
        else:
            A = tl.where(mk, tl.sqrt(tl.sqrt(d0 * d0 + d1 * d1 + 1e-8)), 0.0)
        sA += A; sAA += A * A; sAB += A * tl.load(bcm + a * k + b, mask=mk, other=0.0)
    tl.atomic_add(sums + 0, tl.sum(sA, 0)); tl.atomic_add(sums + 1, tl.sum(sAA, 0)); tl.atomic_add(sums + 2, tl.sum(sAB, 0))


@fast
@triton.jit
def _grad_kernel(g2, cnt, bcm, k, sums, npairs, nb, tab, coef, KB: tl.constexpr, DIM: tl.constexpr = 2):
    # program a: d(1 - r)/d g_a = sum over b != a of f_ab (g_a - g_b), written as coef x that / |a|
    a = tl.program_id(0)
    ca = tl.load(cnt + a)
    P = npairs                                          # float (a count of 1 would be specialised to a constant)
    mA = tl.load(sums + 0) / P
    na = tl.sqrt(tl.maximum(tl.load(sums + 1) - P * mA * mA, 0.0)) + 1e-12
    r = tl.load(sums + 2) / (na * nb)                 # sum(bc) = 0: sum((A - mA) bc) = sum(A bc)
    ga0 = tl.load(g2 + DIM * a); ga1 = tl.load(g2 + DIM * a + 1)
    if DIM == 3:
        ga2 = tl.load(g2 + DIM * a + 2)
    acc0 = tl.zeros([KB], dtype=tl.float32); acc1 = tl.zeros([KB], dtype=tl.float32)
    acc2 = tl.zeros([KB], dtype=tl.float32)
    for b0 in range(0, k, KB):
        b = b0 + tl.arange(0, KB)
        mk = (b != a) & (b < k) & (tl.load(cnt + b, mask=b < k, other=0) > 0) & (ca > 0)
        d0 = ga0 - tl.load(g2 + DIM * b, mask=mk, other=0.0); d1 = ga1 - tl.load(g2 + DIM * b + 1, mask=mk, other=0.0)
        if DIM == 3:
            d2 = ga2 - tl.load(g2 + DIM * b + 2, mask=mk, other=0.0)
            rs = tl.sqrt(d0 * d0 + d1 * d1 + d2 * d2 + 1e-8)
        else:
            rs = tl.sqrt(d0 * d0 + d1 * d1 + 1e-8)
        A = tl.sqrt(rs)
        gdl = -(tl.load(bcm + a * k + b, mask=mk, other=0.0) / nb - r * (A - mA) / na) / na
        f = tl.where(mk, gdl * 0.5 / (rs * A), 0.0)     # 0.5 s2^(-3/4)
        acc0 += f * d0; acc1 += f * d1
        if DIM == 3:
            acc2 += f * d2
    inv = coef / tl.maximum(ca, 1).to(tl.float32)
    tl.store(tab + DIM * a, tl.sum(acc0, 0) * inv)
    tl.store(tab + DIM * a + 1, tl.sum(acc1, 0) * inv)
    if DIM == 3:
        tl.store(tab + DIM * a + 2, tl.sum(acc2, 0) * inv)


class ClusterTerm:
    """Static per-clustering data (sorted members, pairs of non-empty clusters as cluster ids, centred targets)."""

    def __init__(self, lab, kl, cntl, okidx, iu, dh, dim=2):
        dev = lab.device
        self.lab = lab.to(torch.int32).contiguous(); self.kl = int(kl)
        self.perm = torch.argsort(lab, stable=True).to(torch.int32).contiguous()
        cnt = torch.bincount(lab, minlength=kl)
        self.cnt = cnt.to(torch.int32).contiguous(); self.cntf = cnt.float().contiguous()
        self.starts = (torch.cumsum(cnt, 0) - cnt).to(torch.int32).contiguous()
        # centred data targets as a symmetric k x k matrix (pairs of non-empty clusters)
        bc = (dh - dh.mean()).float()
        a_, b_ = okidx[iu[0]], okidx[iu[1]]
        bcm = torch.zeros(kl, kl, device=dev)
        bcm[a_, b_] = bc; bcm[b_, a_] = bc
        self.bcm = bcm.contiguous(); self.nb = float(bc.norm()) + 1e-12
        self.np = int(iu.shape[1])
        self.dim = int(dim)
        self.g2 = torch.empty(kl, dim, device=dev); self.sums = torch.zeros(3, device=dev)
        self.tab = torch.empty(kl, dim, device=dev)
        self.KB = max(16, triton.next_power_of_2(min(kl, 256)))

    def table(self, y, coef):
        """Per-cluster gradient table [kl, 2] (coef x d(1 - r)/d g_a / |a|); the gradient of point i is tab[lab[i]]."""
        self.sums.zero_()
        _means_kernel[(self.kl,)](y, self.perm, self.starts, self.cnt, self.g2, BLOCK=128, DIM=self.dim, num_warps=4)
        _moments_kernel[(self.kl,)](self.g2, self.cnt, self.bcm, self.kl, self.sums, KB=self.KB, DIM=self.dim, num_warps=4)
        _grad_kernel[(self.kl,)](self.g2, self.cnt, self.bcm, self.kl, self.sums, float(self.np), self.nb, self.tab,
                                 float(coef), KB=self.KB, DIM=self.dim, num_warps=4)
        return self.tab


def reference(y, lab, kl, cntl, okidx, iu, dh, coef):
    """The torch formulation (as the research engine): per-point gradient [n, 2]."""
    from anchormap._gpu_parts import _corr_grad
    g2 = (torch.zeros(kl, y.shape[1], device=y.device).index_add_(0, lab, y) / cntl.clamp_min(1)[:, None])[okidx]
    dv = g2[iu[0]] - g2[iu[1]]
    s2 = (dv * dv).sum(1) + 1e-8
    gdl, _ = _corr_grad(s2 ** 0.25, dh)
    cf = (gdl * 0.5 * s2 ** -0.75)[:, None] * dv
    gg = torch.zeros_like(g2).index_add_(0, iu[0], cf).index_add_(0, iu[1], -cf)
    gk = torch.zeros(kl, y.shape[1], device=y.device); gk[okidx] = gg
    return coef * (gk / cntl.clamp_min(1)[:, None])[lab]


class Clusterings:
    """e-means-style clusterings of the micro-centres c with k log-uniform in [pool_kmin, pool_kmax], stacked for the fused loop
    (the clusterings of _gpu._pool): batched weighted Lloyd k-means on the micro-centres (weights = their point counts) without
    host synchronisation; every point takes its micro-centre's cluster.

    J clusterings of at most K clusters: kl [J] clusters, lab [J, n], perm [J, n] the points in cluster order, starts and cnt
    [J, K], target [J, K, K] the centred sqrt distances between the cluster means (0 for empty clusters), pairs and norm [J]."""

    def __init__(self, x, c, assign, p, seed):
        dev = x.device; n = len(assign); k, D = c.shape
        gen = torch.Generator(device='cpu').manual_seed(seed + 90)
        kmin = p['pool_kmin']; kmax = max(kmin, min(p['pool_kmax'], k // 2))
        draw = [math.exp(math.log(kmin) + torch.rand(1, generator=gen).item() * (math.log(kmax) - math.log(kmin))) for _ in range(p['pool_size'])]
        kls = [max(2, min(int(round(v)), k)) for v in draw]
        J = len(kls); K = self.K = max(kls)
        w = torch.bincount(assign, minlength=k).float(); g = torch.Generator(device=dev).manual_seed(seed + 100)
        start = torch.multinomial(w[None].expand(J, k).contiguous(), K, replacement=int((w > 0).sum()) < K, generator=g)     # prob ~ count
        C = c[start]                                                                        # [J, K, D]
        self.kl = torch.tensor(kls, dtype=torch.int32, device=dev)
        pad = torch.where(torch.arange(K, device=dev)[None, :] < self.kl[:, None], 0.0, float('inf'))[:, None, :]
        off = (torch.arange(J, device=dev) * K)[:, None]
        cw = (c * w[:, None]).repeat(J, 1); wr = w.repeat(J); cb = c[None].expand(J, k, D)
        for _ in range(p['pool_iters'] + 1):
            a = (torch.cdist(cb, C) + pad).argmin(2); fa = (a + off).reshape(-1)            # [J, k]
            S = torch.zeros(J * K, D, device=dev).index_add_(0, fa, cw)
            W = torch.zeros(J * K, device=dev).index_add_(0, fa, wr)
            C = torch.where((W > 0).view(J, K, 1), (S / W.clamp_min(1e-30)[:, None]).view(J, K, D), C)
        W = W.view(J, K); ok = W > 0
        self.cnt = W.round().int().contiguous()
        self.lab = a[:, assign].int().contiguous()
        order = (self.lab + off.int()).reshape(-1).sort(stable=True).indices.view(J, n)
        self.perm = (order - torch.arange(J, device=dev)[:, None] * n).int().contiguous()
        self.starts = (self.cnt.cumsum(1) - self.cnt).int().contiguous()
        d = torch.cdist(C, C).sqrt()
        m = ok[:, :, None] & ok[:, None, :]; m.diagonal(dim1=1, dim2=2).fill_(False)
        self.pairs = (m.sum((1, 2)).float() * 0.5).contiguous()
        mean = (d * m).double().sum((1, 2)) * 0.5 / self.pairs.clamp_min(1)
        self.target = torch.where(m, d - mean.float()[:, None, None], 0.0).contiguous()
        self.norm = ((self.target.double().square().sum((1, 2)) * 0.5).sqrt().float() + 1e-12).contiguous()
