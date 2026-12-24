"""Fused Triton kernels for the lean loop (anchor.lean), each replacing a chain of small torch ops (the loop is
launch-bound on the host: ~170 kernel launches per iteration before fusion).

  lmc_grad:  the joint sqrt-distance LMC gradient (map vs data distances of m sampled points to L landmarks,
             optional ID-gated geodesic targets, Pearson correlation, hand-written gradient), plus the per-centre
             sums for micro-centre coherence. Two kernels: pairs + moments, then gradient.
  step:      the openTSNE-style update (t-SNE gradient from attraction and FFT-interpolated repulsion, global and
             extra gradients, gains, momentum, step clipping) in one pass; returns the sum of the new positions.

References (plain torch, the code these replace) are in tests/test_lean_kernels.py.
"""
import torch

from anchormap._gpu_launch import fast
import triton
import triton.language as tl


@fast
@triton.jit
def _lmc_pairs_kernel(y, x, pts, lm, assign, G, A_out, B_out, sums, m, D, kc, geo_w, lut, lut_lo, lut_inv,
                      HAS_GEO: tl.constexpr, BM: tl.constexpr, L: tl.constexpr, RANK: tl.constexpr,
                      NL: tl.constexpr, DIM: tl.constexpr = 2):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rm = rows < m
    ls = tl.arange(0, L)
    p = tl.load(pts + rows, mask=rm, other=0)
    q = tl.load(lm + ls)
    yp0 = tl.load(y + DIM * p, mask=rm, other=0.0); yp1 = tl.load(y + DIM * p + 1, mask=rm, other=0.0)
    yl0 = tl.load(y + DIM * q); yl1 = tl.load(y + DIM * q + 1)
    d0 = yp0[:, None] - yl0[None, :]; d1 = yp1[:, None] - yl1[None, :]
    if DIM == 3:
        d2 = tl.load(y + DIM * p + 2, mask=rm, other=0.0)[:, None] - tl.load(y + DIM * q + 2)[None, :]
        rr = tl.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
    else:
        rr = tl.sqrt(d0 * d0 + d1 * d1)
    A = tl.sqrt(rr + 1e-6)
    # data distances |x_p - x_l| (direct sum of squared differences; torch.cdist uses |a|^2 + |b|^2 - 2 a.b)
    acc = tl.zeros([BM, L], dtype=tl.float32)
    pb = p.to(tl.int64) * D; qb = q.to(tl.int64) * D
    for k in range(0, D):
        xp = tl.load(x + pb + k, mask=rm, other=0.0)
        xl = tl.load(x + qb + k)
        df = xp[:, None] - xl[None, :]
        acc += df * df
    dhi = tl.sqrt(acc) + 1e-6
    if HAS_GEO:
        ap = tl.load(assign + p, mask=rm, other=0); al = tl.load(assign + q)
        g = tl.load(G + ap[:, None].to(tl.int64) * kc + al[None, :], mask=rm[:, None], other=0.0)
        dhi = (1.0 - geo_w) * dhi + geo_w * tl.maximum(dhi, g)
    B = tl.sqrt(dhi)
    if RANK:        # global rank = empirical CDF of the sampled values (lookup table, linear within a bin)
        u = tl.minimum(tl.maximum((B - lut_lo) * lut_inv, 0.0), NL - 1 - 1e-3)
        j = u.to(tl.int32)
        f = u - j.to(tl.float32)
        l0 = tl.load(lut + j, mask=rm[:, None], other=0.0)
        l1 = tl.load(lut + j + 1, mask=rm[:, None], other=0.0)
        B = l0 + f * (l1 - l0)
    off = rows[:, None] * L + ls[None, :]
    tl.store(A_out + off, A, mask=rm[:, None])
    tl.store(B_out + off, B, mask=rm[:, None])
    A = tl.where(rm[:, None], A, 0.0); B = tl.where(rm[:, None], B, 0.0)
    tl.atomic_add(sums + 0, tl.sum(tl.sum(A, 1), 0).to(tl.float64))
    tl.atomic_add(sums + 1, tl.sum(tl.sum(B, 1), 0).to(tl.float64))
    tl.atomic_add(sums + 2, tl.sum(tl.sum(A * A, 1), 0).to(tl.float64))
    tl.atomic_add(sums + 3, tl.sum(tl.sum(B * B, 1), 0).to(tl.float64))
    tl.atomic_add(sums + 4, tl.sum(tl.sum(A * B, 1), 0).to(tl.float64))


@fast
@triton.jit
def _lmc_reuse_kernel(y, pts, lm, A_out, B_in, sums, m, BM: tl.constexpr, L: tl.constexpr, DIM: tl.constexpr = 2):
    # reused sample: the data side B (and its sums) is cached; only the map side A and sum A, A^2, AB change
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rm = rows < m
    ls = tl.arange(0, L)
    p = tl.load(pts + rows, mask=rm, other=0)
    q = tl.load(lm + ls)
    d0 = tl.load(y + DIM * p, mask=rm, other=0.0)[:, None] - tl.load(y + DIM * q)[None, :]
    d1 = tl.load(y + DIM * p + 1, mask=rm, other=0.0)[:, None] - tl.load(y + DIM * q + 1)[None, :]
    if DIM == 3:
        d2 = tl.load(y + DIM * p + 2, mask=rm, other=0.0)[:, None] - tl.load(y + DIM * q + 2)[None, :]
        rr = tl.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
    else:
        rr = tl.sqrt(d0 * d0 + d1 * d1)
    A = tl.sqrt(rr + 1e-6)
    off = rows[:, None] * L + ls[None, :]
    tl.store(A_out + off, A, mask=rm[:, None])
    B = tl.load(B_in + off, mask=rm[:, None], other=0.0)
    A = tl.where(rm[:, None], A, 0.0)
    tl.atomic_add(sums + 0, tl.sum(tl.sum(A, 1), 0).to(tl.float64))
    tl.atomic_add(sums + 2, tl.sum(tl.sum(A * A, 1), 0).to(tl.float64))
    tl.atomic_add(sums + 4, tl.sum(tl.sum(A * B, 1), 0).to(tl.float64))


@fast
@triton.jit
def _lmc_grad_kernel(y, pts, lm, assign, A_in, B_in, sums, gl, gc, rw, m, N,
                     COH: tl.constexpr, BM: tl.constexpr, L: tl.constexpr, ADAPT: tl.constexpr, ROWW: tl.constexpr,
                     DIM: tl.constexpr = 2):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rm = rows < m
    ls = tl.arange(0, L)
    sa = tl.load(sums + 0); sb = tl.load(sums + 1); saa = tl.load(sums + 2); sbb = tl.load(sums + 3)
    sab = tl.load(sums + 4)
    ma = sa / N; mb = sb / N
    na = (tl.sqrt(tl.maximum(saa - sa * ma, 0.0)) + 1e-12).to(tl.float32)
    nb = (tl.sqrt(tl.maximum(sbb - sb * mb, 0.0)) + 1e-12).to(tl.float32)
    r = ((sab - sa * mb) / (na.to(tl.float64) * nb.to(tl.float64))).to(tl.float32)
    ma = ma.to(tl.float32); mb = mb.to(tl.float32)
    off = rows[:, None] * L + ls[None, :]
    A = tl.load(A_in + off, mask=rm[:, None], other=1.0)
    B = tl.load(B_in + off, mask=rm[:, None], other=0.0)
    gA = -((B - mb) / nb - r * (A - ma) / na) / na
    if ADAPT:       # owner's MiCS+LMC weighting: loss x beta / (current correlation), r detached
        gA = gA / tl.maximum(r, 1e-3)
    p = tl.load(pts + rows, mask=rm, other=0)
    q = tl.load(lm + ls)
    yp0 = tl.load(y + DIM * p, mask=rm, other=0.0); yp1 = tl.load(y + DIM * p + 1, mask=rm, other=0.0)
    yl0 = tl.load(y + DIM * q); yl1 = tl.load(y + DIM * q + 1)
    d0 = yp0[:, None] - yl0[None, :]; d1 = yp1[:, None] - yl1[None, :]
    if DIM == 3:
        d2 = tl.load(y + DIM * p + 2, mask=rm, other=0.0)[:, None] - tl.load(y + DIM * q + 2)[None, :]
        rr = tl.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
    else:
        rr = tl.sqrt(d0 * d0 + d1 * d1)
    coef = tl.where(rr > 1e-12, gA / (2.0 * A) / tl.maximum(rr, 1e-12), 0.0)
    coef = tl.where(rm[:, None], coef, 0.0)
    g0 = tl.sum(coef * d0, 1); g1 = tl.sum(coef * d1, 1)
    if DIM == 3:
        g2 = tl.sum(coef * d2, 1)
    if ROWW:        # per-row (sampled point) weights
        w_ = tl.load(rw + rows, mask=rm, other=0.0)
        g0 = g0 * w_; g1 = g1 * w_
        if DIM == 3:
            g2 = g2 * w_
    tl.atomic_add(gl + DIM * p, g0, mask=rm); tl.atomic_add(gl + DIM * p + 1, g1, mask=rm)
    if DIM == 3:
        tl.atomic_add(gl + DIM * p + 2, g2, mask=rm)
    if COH:
        a = tl.load(assign + p, mask=rm, other=0)
        tl.atomic_add(gc + DIM * a, g0, mask=rm); tl.atomic_add(gc + DIM * a + 1, g1, mask=rm)
        if DIM == 3:
            tl.atomic_add(gc + DIM * a + 2, g2, mask=rm)


def _row_ranks(v, m, L):
    return v.view(m, L).argsort(1).argsort(1).float().reshape(-1)


NL = 16385       # bins of the rank lookup table


def rank_lut(B):
    """Empirical CDF of the sampled data-side values on NL uniform bins (as the CPU engine): random point /
    landmark pairs follow a fixed distribution, so their global rank is its CDF. Built once per target."""
    sv = torch.sort(B).values
    nb = sv.numel()
    lo = float(sv[0]); hi = float(sv[int(0.9999 * (nb - 1))])        # far tail -> clamped (CDF ~1)
    inv = (NL - 1) / (hi - lo) if hi > lo else 0.0
    grid = lo + (hi - lo) * torch.arange(NL, device=B.device, dtype=torch.float32) / (NL - 1)
    lut = (torch.searchsorted(sv, grid, right=True).double() / nb).float().contiguous()
    return lut, lo, inv


def _apply_lut(B, lut, lo, inv):
    u = ((B - lo) * inv).clamp(0.0, NL - 1 - 1e-3)
    j = u.long(); f = u - j.float()
    return lut[j] + f * (lut[j + 1] - lut[j])


def lmc_grad(y, x, pts, lm, assign, G, geo_w, kc, coherent, bufs=None, rank=None, adapt=False, rw=None,
             return_ab=False, lut=None, cache=None, fresh=True, geo_assign=None):
    """Returns (g_l [n, 2] point gradient of 1 - corr, gc [kc, 2] its per-centre sums or None).
    rank: data-side target as per-row ranks (each sampled point's ranking of the L landmarks), as in the owner's
    parametric MiCS+LMC: 'row' = ranks of the (geodesic-gated) Euclidean distances; 'row_cc' = mean of the ranks
    of cosine and Chebyshev distances (here in the PCA space the engine works in); 'global' = ranks of all
    sampled distances (m x L). adapt: gradient divided by the current correlation (beta / r weighting)."""
    m = pts.numel(); L = lm.numel(); n, D = x.shape
    assert L & (L - 1) == 0 and L >= 16, 'landmark count must be a power of two >= 16'
    dev = y.device
    if cache is not None and not fresh:
        # reuse the cached sample (pts, lm, data side B and its sums): only the map side is recomputed
        dim = y.shape[1]
        A, B, sb, sbb = cache['A'], cache['B'], cache['sb'], cache['sbb']
        sums = torch.zeros(5, device=dev, dtype=torch.float64); sums[1] = sb; sums[3] = sbb
        gl = torch.zeros(n, dim, device=dev)
        gc = torch.zeros(kc, dim, device=dev) if coherent else gl
        BM = 32; grid = (triton.cdiv(m, BM),)
        _lmc_reuse_kernel[grid](y, pts, lm, A, B, sums, m, BM=BM, L=L, DIM=dim, num_warps=4)
        _lmc_grad_kernel[grid](y, pts, lm, assign, A, B, sums, gl, gc, A, m, float(m * L),
                               COH=coherent, BM=BM, L=L, ADAPT=False, ROWW=False, DIM=dim, num_warps=4)
        return gl, (gc if coherent else None)
    A = torch.empty(m * L, device=dev); B = torch.empty(m * L, device=dev)
    sums = torch.zeros(5, device=dev, dtype=torch.float64)
    dim = y.shape[1]
    gl = torch.zeros(n, dim, device=dev)
    gc = torch.zeros(kc, dim, device=dev) if coherent else gl
    BM = 32
    grid = (triton.cdiv(m, BM),)
    has_geo = G is not None and geo_w > 0
    inline = rank == 'global' and lut is not None
    ga, gk = geo_assign if (has_geo and geo_assign is not None) else (assign, kc)       # G may have centres of its own
    _lmc_pairs_kernel[grid](y, x, pts, lm, ga, G if has_geo else y, A, B, sums, m, D, gk, float(geo_w),
                            lut[0] if inline else y, float(lut[1]) if inline else 0.0, float(lut[2]) if inline else 0.0,
                            HAS_GEO=has_geo, BM=BM, L=L, RANK=inline, NL=NL, DIM=dim, num_warps=4)
    if rank == 'global' and lut is None and bufs == 'lut':
        # first step for this target: build the lookup table from this sample, then map it the same way
        lut_new = rank_lut(B)
        B = _apply_lut(B, *lut_new)
        Ad = A.double(); Bd = B.double()
        sums = torch.stack([Ad.sum(), Bd.sum(), (Ad * Ad).sum(), (Bd * Bd).sum(), (Ad * Bd).sum()])
        _lmc_grad_kernel[grid](y, pts, lm, assign, A, B, sums, gl, gc, A, m, float(m * L),
                               COH=coherent, BM=BM, L=L, ADAPT=False, ROWW=False, DIM=dim, num_warps=4)
        return gl, (gc if coherent else None), lut_new
    if rank is not None and not inline:
        if rank == 'row':
            B = _row_ranks(B, m, L)
        elif rank == 'global':
            B = B.argsort().argsort().float() / B.numel()
        else:
            xl = x[lm]; xln = torch.nn.functional.normalize(xl, dim=1)
            cos = torch.empty(m, L, device=dev); cheb = torch.empty(m, L, device=dev)
            for s0 in range(0, m, 8192):
                xp = x[pts[s0:s0 + 8192]]
                cos[s0:s0 + 8192] = 1 - torch.nn.functional.normalize(xp, dim=1) @ xln.T
                cheb[s0:s0 + 8192] = (xp[:, None, :] - xl[None, :, :]).abs().amax(2)
            B = 0.5 * (_row_ranks(cos.reshape(-1), m, L) + _row_ranks(cheb.reshape(-1), m, L))
        Ad = A.double(); Bd = B.double()
        sums = torch.stack([Ad.sum(), Bd.sum(), (Ad * Ad).sum(), (Bd * Bd).sum(), (Ad * Bd).sum()])
    _lmc_grad_kernel[grid](y, pts, lm, assign, A, B, sums, gl, gc, rw if rw is not None else A, m, float(m * L),
                           COH=coherent, BM=BM, L=L, ADAPT=bool(adapt), ROWW=rw is not None, DIM=dim,
                           num_warps=4)
    if cache is not None:
        cache.update(A=A, B=B, sb=sums[1].clone(), sbb=sums[3].clone())
    if return_ab:
        return gl, (gc if coherent else None), A.view(m, L), B.view(m, L)
    return gl, (gc if coherent else None)


def row_corr(A, B):
    """Pearson correlation of each row of A [m, L] with the same row of B."""
    a = A - A.mean(1, keepdim=True); b = B - B.mean(1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-12)


@fast
@triton.jit
def _step_kernel(y, upd, gains, att, out, Zp, gl, gc, cnt, assign, extra, ysum, n,
                 exag, lam, mix, lr, mom, far, cl_lab, cl_tab,
                 HAS_LMC: tl.constexpr, COH: tl.constexpr, HAS_EXTRA: tl.constexpr, HAS_CL: tl.constexpr,
                 BLOCK: tl.constexpr, DIM: tl.constexpr = 2):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    mk = i < n
    Z = tl.load(Zp)
    y0 = tl.load(y + DIM * i, mask=mk, other=0.0); y1 = tl.load(y + DIM * i + 1, mask=mk, other=0.0)
    w2 = tl.load(out + n + i, mask=mk, other=0.0)
    r0 = (y0 * w2 - tl.load(out + 2 * n + i, mask=mk, other=0.0)) / Z
    r1 = (y1 * w2 - tl.load(out + 3 * n + i, mask=mk, other=0.0)) / Z
    g0 = 4.0 * (exag * tl.load(att + DIM * i, mask=mk, other=0.0) - r0)
    g1 = 4.0 * (exag * tl.load(att + DIM * i + 1, mask=mk, other=0.0) - r1)
    if DIM == 3:
        y2 = tl.load(y + DIM * i + 2, mask=mk, other=0.0)
        r2 = (y2 * w2 - tl.load(out + 4 * n + i, mask=mk, other=0.0)) / Z
        g2 = 4.0 * (exag * tl.load(att + DIM * i + 2, mask=mk, other=0.0) - r2)
    q2 = y0 * y0 + y1 * y1
    if DIM == 3:
        q2 += y2 * y2
    bulk = tl.minimum(tl.maximum((4.0 - tl.sqrt(q2 * far)) / 1.5, 0.0), 1.0)      # 1 in the bulk of the map, 0 far out; far = 0: 1
    if HAS_LMC:
        l0 = tl.load(gl + DIM * i, mask=mk, other=0.0); l1 = tl.load(gl + DIM * i + 1, mask=mk, other=0.0)
        if DIM == 3:
            l2 = tl.load(gl + DIM * i + 2, mask=mk, other=0.0)
        if COH:
            a = tl.load(assign + i, mask=mk, other=0)
            c = tl.load(cnt + a, mask=mk, other=1.0)
            mi = mix * bulk
            l0 = (1.0 - mi) * l0 + mi * tl.load(gc + DIM * a, mask=mk, other=0.0) / c
            l1 = (1.0 - mi) * l1 + mi * tl.load(gc + DIM * a + 1, mask=mk, other=0.0) / c
            if DIM == 3:
                l2 = (1.0 - mi) * l2 + mi * tl.load(gc + DIM * a + 2, mask=mk, other=0.0) / c
        g0 += lam * l0; g1 += lam * l1
        if DIM == 3:
            g2 += lam * l2
    if HAS_EXTRA:
        g0 += tl.load(extra + DIM * i, mask=mk, other=0.0); g1 += tl.load(extra + DIM * i + 1, mask=mk, other=0.0)
        if DIM == 3:
            g2 += tl.load(extra + DIM * i + 2, mask=mk, other=0.0)
    if HAS_CL:      # cluster-level term: per-cluster table, gathered by the point's label
        cb = tl.load(cl_lab + i, mask=mk, other=0)
        g0 += bulk * tl.load(cl_tab + DIM * cb, mask=mk, other=0.0); g1 += bulk * tl.load(cl_tab + DIM * cb + 1, mask=mk, other=0.0)
        if DIM == 3:
            g2 += bulk * tl.load(cl_tab + DIM * cb + 2, mask=mk, other=0.0)
    u0 = tl.load(upd + DIM * i, mask=mk, other=0.0); u1 = tl.load(upd + DIM * i + 1, mask=mk, other=0.0)
    k0 = tl.load(gains + DIM * i, mask=mk, other=1.0); k1 = tl.load(gains + DIM * i + 1, mask=mk, other=1.0)
    s0 = tl.where(g0 > 0, 1.0, tl.where(g0 < 0, -1.0, 0.0)) == tl.where(u0 > 0, 1.0, tl.where(u0 < 0, -1.0, 0.0))
    s1 = tl.where(g1 > 0, 1.0, tl.where(g1 < 0, -1.0, 0.0)) == tl.where(u1 > 0, 1.0, tl.where(u1 < 0, -1.0, 0.0))
    k0 = tl.maximum(tl.where(s0, k0 * 0.8, k0 + 0.2), 0.01)
    k1 = tl.maximum(tl.where(s1, k1 * 0.8, k1 + 0.2), 0.01)
    u0 = mom * u0 - lr * k0 * g0; u1 = mom * u1 - lr * k1 * g1
    if DIM == 3:
        u2 = tl.load(upd + DIM * i + 2, mask=mk, other=0.0)
        k2 = tl.load(gains + DIM * i + 2, mask=mk, other=1.0)
        s2 = tl.where(g2 > 0, 1.0, tl.where(g2 < 0, -1.0, 0.0)) == tl.where(u2 > 0, 1.0, tl.where(u2 < 0, -1.0, 0.0))
        k2 = tl.maximum(tl.where(s2, k2 * 0.8, k2 + 0.2), 0.01)
        u2 = mom * u2 - lr * k2 * g2
        nr = tl.sqrt(u0 * u0 + u1 * u1 + u2 * u2)
    else:
        nr = tl.sqrt(u0 * u0 + u1 * u1)
    sc = tl.where(nr > 5.0, 5.0 / tl.maximum(nr, 1e-12), 1.0)
    u0 = u0 * sc; u1 = u1 * sc
    y0 = y0 + u0; y1 = y1 + u1
    tl.store(gains + DIM * i, k0, mask=mk); tl.store(gains + DIM * i + 1, k1, mask=mk)
    tl.store(upd + DIM * i, u0, mask=mk); tl.store(upd + DIM * i + 1, u1, mask=mk)
    tl.store(y + DIM * i, y0, mask=mk); tl.store(y + DIM * i + 1, y1, mask=mk)
    tl.atomic_add(ysum + 0, tl.sum(tl.where(mk, y0, 0.0), 0).to(tl.float64))
    tl.atomic_add(ysum + 1, tl.sum(tl.where(mk, y1, 0.0), 0).to(tl.float64))
    if DIM == 3:
        u2 = u2 * sc
        y2 = y2 + u2
        tl.store(gains + DIM * i + 2, k2, mask=mk); tl.store(upd + DIM * i + 2, u2, mask=mk)
        tl.store(y + DIM * i + 2, y2, mask=mk)
        tl.atomic_add(ysum + 2, tl.sum(tl.where(mk, y2, 0.0), 0).to(tl.float64))


@fast
@triton.jit
def _step_kernel_d(y, upd, gains, att, out, Zp, gl, gc, cnt, assign, extra, ysum, n,
                 row, cl_lab, cl_tab,
                 HAS_LMC: tl.constexpr, COH: tl.constexpr, HAS_EXTRA: tl.constexpr, HAS_CL: tl.constexpr,
                 BLOCK: tl.constexpr, DIM: tl.constexpr = 2):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    mk = i < n
    Z = tl.load(Zp)
    exag = tl.load(row); lam = tl.load(row + 1); mix = tl.load(row + 2); lr = tl.load(row + 3); mom = tl.load(row + 4); far = tl.load(row + 7)
    y0 = tl.load(y + DIM * i, mask=mk, other=0.0); y1 = tl.load(y + DIM * i + 1, mask=mk, other=0.0)
    w2 = tl.load(out + n + i, mask=mk, other=0.0)
    r0 = (y0 * w2 - tl.load(out + 2 * n + i, mask=mk, other=0.0)) / Z
    r1 = (y1 * w2 - tl.load(out + 3 * n + i, mask=mk, other=0.0)) / Z
    g0 = 4.0 * (exag * tl.load(att + DIM * i, mask=mk, other=0.0) - r0)
    g1 = 4.0 * (exag * tl.load(att + DIM * i + 1, mask=mk, other=0.0) - r1)
    if DIM == 3:
        y2 = tl.load(y + DIM * i + 2, mask=mk, other=0.0)
        r2 = (y2 * w2 - tl.load(out + 4 * n + i, mask=mk, other=0.0)) / Z
        g2 = 4.0 * (exag * tl.load(att + DIM * i + 2, mask=mk, other=0.0) - r2)
    q2 = y0 * y0 + y1 * y1
    if DIM == 3:
        q2 += y2 * y2
    bulk = tl.minimum(tl.maximum((4.0 - tl.sqrt(q2 * far)) / 1.5, 0.0), 1.0)      # 1 in the bulk of the map, 0 far out; far = 0: 1
    if HAS_LMC:
        l0 = tl.load(gl + DIM * i, mask=mk, other=0.0); l1 = tl.load(gl + DIM * i + 1, mask=mk, other=0.0)
        if DIM == 3:
            l2 = tl.load(gl + DIM * i + 2, mask=mk, other=0.0)
        if COH:
            a = tl.load(assign + i, mask=mk, other=0)
            c = tl.load(cnt + a, mask=mk, other=1.0)
            mi = mix * bulk
            l0 = (1.0 - mi) * l0 + mi * tl.load(gc + DIM * a, mask=mk, other=0.0) / c
            l1 = (1.0 - mi) * l1 + mi * tl.load(gc + DIM * a + 1, mask=mk, other=0.0) / c
            if DIM == 3:
                l2 = (1.0 - mi) * l2 + mi * tl.load(gc + DIM * a + 2, mask=mk, other=0.0) / c
        g0 += lam * l0; g1 += lam * l1
        if DIM == 3:
            g2 += lam * l2
    if HAS_EXTRA:
        g0 += tl.load(extra + DIM * i, mask=mk, other=0.0); g1 += tl.load(extra + DIM * i + 1, mask=mk, other=0.0)
        if DIM == 3:
            g2 += tl.load(extra + DIM * i + 2, mask=mk, other=0.0)
    if HAS_CL:      # cluster-level term: per-cluster table, gathered by the point's label
        cb = tl.load(cl_lab + i, mask=mk, other=0)
        g0 += bulk * tl.load(cl_tab + DIM * cb, mask=mk, other=0.0); g1 += bulk * tl.load(cl_tab + DIM * cb + 1, mask=mk, other=0.0)
        if DIM == 3:
            g2 += bulk * tl.load(cl_tab + DIM * cb + 2, mask=mk, other=0.0)
    u0 = tl.load(upd + DIM * i, mask=mk, other=0.0); u1 = tl.load(upd + DIM * i + 1, mask=mk, other=0.0)
    k0 = tl.load(gains + DIM * i, mask=mk, other=1.0); k1 = tl.load(gains + DIM * i + 1, mask=mk, other=1.0)
    s0 = tl.where(g0 > 0, 1.0, tl.where(g0 < 0, -1.0, 0.0)) == tl.where(u0 > 0, 1.0, tl.where(u0 < 0, -1.0, 0.0))
    s1 = tl.where(g1 > 0, 1.0, tl.where(g1 < 0, -1.0, 0.0)) == tl.where(u1 > 0, 1.0, tl.where(u1 < 0, -1.0, 0.0))
    k0 = tl.maximum(tl.where(s0, k0 * 0.8, k0 + 0.2), 0.01)
    k1 = tl.maximum(tl.where(s1, k1 * 0.8, k1 + 0.2), 0.01)
    u0 = mom * u0 - lr * k0 * g0; u1 = mom * u1 - lr * k1 * g1
    if DIM == 3:
        u2 = tl.load(upd + DIM * i + 2, mask=mk, other=0.0)
        k2 = tl.load(gains + DIM * i + 2, mask=mk, other=1.0)
        s2 = tl.where(g2 > 0, 1.0, tl.where(g2 < 0, -1.0, 0.0)) == tl.where(u2 > 0, 1.0, tl.where(u2 < 0, -1.0, 0.0))
        k2 = tl.maximum(tl.where(s2, k2 * 0.8, k2 + 0.2), 0.01)
        u2 = mom * u2 - lr * k2 * g2
        nr = tl.sqrt(u0 * u0 + u1 * u1 + u2 * u2)
    else:
        nr = tl.sqrt(u0 * u0 + u1 * u1)
    sc = tl.where(nr > 5.0, 5.0 / tl.maximum(nr, 1e-12), 1.0)
    u0 = u0 * sc; u1 = u1 * sc
    y0 = y0 + u0; y1 = y1 + u1
    tl.store(gains + DIM * i, k0, mask=mk); tl.store(gains + DIM * i + 1, k1, mask=mk)
    tl.store(upd + DIM * i, u0, mask=mk); tl.store(upd + DIM * i + 1, u1, mask=mk)
    tl.store(y + DIM * i, y0, mask=mk); tl.store(y + DIM * i + 1, y1, mask=mk)
    tl.atomic_add(ysum + 0, tl.sum(tl.where(mk, y0, 0.0), 0).to(tl.float64))
    tl.atomic_add(ysum + 1, tl.sum(tl.where(mk, y1, 0.0), 0).to(tl.float64))
    if DIM == 3:
        u2 = u2 * sc
        y2 = y2 + u2
        tl.store(gains + DIM * i + 2, k2, mask=mk); tl.store(upd + DIM * i + 2, u2, mask=mk)
        tl.store(y + DIM * i + 2, y2, mask=mk)
        tl.atomic_add(ysum + 2, tl.sum(tl.where(mk, y2, 0.0), 0).to(tl.float64))



def step_d(y, upd, gains, att, out, Z, gl, gc, cnt, assign, row, cl_lab=None, cl_tab=None):
    """step() with (exag, lam, mix, lr, mom) = row[0:5] and far = row[7] (1 / mean squared radius, or 0) on the device (CUDA-graph friendly); y is centred in place."""
    n = y.shape[0]
    ysum = torch.zeros(y.shape[1], device=y.device, dtype=torch.float64)
    BLOCK = 512
    has_lmc = gl is not None; coh = has_lmc and gc is not None
    _step_kernel_d[(triton.cdiv(n, BLOCK),)](y, upd, gains, att, out, Z.reshape(1), gl if has_lmc else y,
                                            gc if coh else y, cnt if coh else y, assign, y, ysum, n, row,
                                            cl_lab if cl_lab is not None else assign, cl_tab if cl_tab is not None else y,
                                            HAS_LMC=has_lmc, COH=coh, HAS_EXTRA=False, HAS_CL=cl_lab is not None,
                                            BLOCK=BLOCK, DIM=y.shape[1], num_warps=4)
    y -= (ysum / n).to(y.dtype)
    return y

def step(y, upd, gains, att, out, Z, gl, gc, cnt, assign, extra, exag, lam, mix, lr, mom, cl=None, far=0.0):
    """In place on y, upd, gains (all [n, dim] contiguous, dim 2 or 3); then y is centred. gl/gc/extra may be None."""
    n = y.shape[0]
    ysum = torch.zeros(y.shape[1], device=y.device, dtype=torch.float64)
    BLOCK = 512
    has_lmc = gl is not None; coh = has_lmc and gc is not None; has_extra = extra is not None
    _step_kernel[(triton.cdiv(n, BLOCK),)](y, upd, gains, att, out, Z.reshape(1), gl if has_lmc else y,
                                          gc if coh else y, cnt if coh else y, assign, extra if has_extra else y,
                                          ysum, n, float(exag), float(lam), float(mix), float(lr), float(mom), float(far),
                                          cl[0] if cl is not None else assign, cl[1] if cl is not None else y,
                                          HAS_LMC=has_lmc, COH=coh, HAS_EXTRA=has_extra, HAS_CL=cl is not None,
                                          BLOCK=BLOCK, DIM=y.shape[1], num_warps=4)
    y -= (ysum / n).to(y.dtype)
    return y
