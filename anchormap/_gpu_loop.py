"""One iteration of the default 2-D optimisation as one CUDA graph of few kernels.

On small and medium inputs the time of an iteration is set by the number of launches (2 to 4 us each, whatever the kernel does),
so the bookkeeping between the parts of an iteration is folded into the kernels:

  _attract         attraction over the neighbour edges, with the long-range pull
  _spread, _spec   points -> grid; Z and the product with the kernel spectrum (or one all-pairs kernel on small inputs)
  _global_*        the global term on a sample of points and landmarks
  _cluster_*       the cluster-level global term
  _step            reads the repulsion off the grid and takes the optimiser step
  _finish          centring, copies of the map, the scalars of the next iteration, zeros

The clusterings of the cluster term and the groupings of the shared pull are stacked in tables and picked by the row of the
iteration, so that one graph serves them all. Atomic adds use relaxed order (nothing else in a kernel depends on their order).

Long-range pull. The force along an edge at map distance d is p d [1 / (1 + d^2) + w g h / (1 + d^2 / dof)]. The first part is the
t-SNE attraction, which has faded for a neighbour that stands far away on the map; the second still acts there. g spares isolated
points (it falls with the ratio of a point's neighbour distance to that of its neighbours, the smaller one of an edge's ends
counts), and h is 1 for a target whose own neighbourhood is in place on the map and 0 for one whose neighbourhood is not, so
points are pulled only to neighbours that are themselves well placed.
"""
import torch
import triton
import triton.language as tl

from anchormap import _gpu_lmc as LK
from anchormap._gpu_kernels import _exact4_kernel, _lag3_w, _offset, edge_share
from anchormap._gpu_launch import fast

ROW = 16                                            # width of a row of the iteration table; its columns:
# 0 exaggeration, 1 weight of the global term, 2 share of the group in it, 3 learning rate, 4 momentum, 5 weight of the cluster term,
# 6 clustering, 7 grouping, 8 > 0 asks for n / (sum of squared radii) of the map in its place
MAX_POINTS = 1 << 24                                        # packed edges: at most 24 of 32 bits for the column


def pack_edges(col, w, n):
    """Edges as one 32-bit word each: (words, column bits CB, largest weight). The low CB bits hold the column, the others the
    logarithm of the weight in steps of 24 / 2^(32 - CB) octaves below the largest one."""
    CB = max(12, int(n - 1).bit_length()); Q = 1 << (32 - CB)
    top = float(w.max())
    out = torch.empty_like(col)
    for a in range(0, len(col), 1 << 24):          # in blocks: 64-bit numbers in between
        q = torch.round(-torch.log2(w[a:a + (1 << 24)].double() / top) * (Q / 24.0)).clamp_(0, Q - 1).long()
        e = (q << CB) | col[a:a + (1 << 24)].long()
        out[a:a + (1 << 24)] = torch.where(e >= 2 ** 31, e - 2 ** 32, e)
    return out, CB, top


@fast
@triton.jit
def _attract(rowptr, ep, y4, out, ysum, ka, kb, sc, CB: tl.constexpr, PULL: tl.constexpr, B: tl.constexpr):
    # attraction over the packed edges of point i (see pack_edges); y4 [n, 4] = (y0, y1, g, h). PULL: plus the long-range pull,
    # weight ka p min(g_i, g_j) h_j, kernel 1 / (1 + kb d^2). Program 0 also clears the sums that _step adds to.
    i = tl.program_id(0)
    if i == 0:
        tl.store(ysum + tl.arange(0, 4), tl.zeros([4], dtype=tl.float64))
    start = tl.load(rowptr + i); end = tl.load(rowptr + i + 1)
    yi0 = tl.load(y4 + 4 * i); yi1 = tl.load(y4 + 4 * i + 1); gi = tl.load(y4 + 4 * i + 2)
    a0 = tl.zeros([B], dtype=tl.float32); a1 = tl.zeros([B], dtype=tl.float32)
    ar = tl.arange(0, B)
    st = 24.0 / (1 << (32 - CB)) * 0.6931471805599453
    for s in range(start, end, B):
        m = s + ar < end
        e = tl.load(ep + s + ar, mask=m, other=0)
        j = e & ((1 << CB) - 1)
        lq = ((e >> CB) & ((1 << (32 - CB)) - 1)).to(tl.float32)
        pj = tl.where(m, sc * tl.exp(-st * lq), 0.0)
        d0 = yi0 - tl.load(y4 + 4 * j); d1 = yi1 - tl.load(y4 + 4 * j + 1)
        s2 = d0 * d0 + d1 * d1
        f = pj / (1.0 + s2)
        if PULL:
            f += pj * tl.minimum(gi, tl.load(y4 + 4 * j + 2)) * tl.load(y4 + 4 * j + 3) * ka / (1.0 + s2 * kb)
        a0 += f * d0; a1 += f * d1
    tl.store(out + 2 * i, tl.sum(a0, 0)); tl.store(out + 2 * i + 1, tl.sum(a1, 0))


@triton.jit
def _cell(y0, y1, lo0, lo1, inv_h, G):
    g0 = (y0 - lo0) * inv_h; g1 = (y1 - lo1) * inv_h
    c0 = tl.minimum(tl.maximum(tl.floor(g0 + 0.5), 1.0), G - 2.0); c1 = tl.minimum(tl.maximum(tl.floor(g1 + 0.5), 1.0), G - 2.0)
    return c0, c1, _offset(g0, c0), _offset(g1, c1)


@fast
@triton.jit
def _spread(y, grid, Zp, n, prm, G, N, BLOCK: tl.constexpr, STRIDE: tl.constexpr):
    # STRIDE: a program takes points n / BLOCK apart: neighbours on the map (consecutive after the renumbering) do not queue for one cell
    if STRIDE:
        i = tl.program_id(0) + ((n + BLOCK - 1) // BLOCK) * tl.arange(0, BLOCK)
    else:
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    y0 = tl.load(y + 2 * i, mask=m, other=0.0); y1 = tl.load(y + 2 * i + 1, mask=m, other=0.0)
    c0, c1, t0, t1 = _cell(y0, y1, tl.load(prm), tl.load(prm + 1), tl.load(prm + 2), G)
    base = (c0.to(tl.int32) - 1) * N + (c1.to(tl.int32) - 1); NN = N * N
    wx0 = _lag3_w(t0, 0); wx1 = _lag3_w(t0, 1); wx2 = _lag3_w(t0, 2)
    wy0 = _lag3_w(t1, 0); wy1 = _lag3_w(t1, 1); wy2 = _lag3_w(t1, 2)
    for aa in tl.static_range(3):
        wx = wx0 if aa == 0 else (wx1 if aa == 1 else wx2)
        for cc in tl.static_range(3):
            wt = wx * (wy0 if cc == 0 else (wy1 if cc == 1 else wy2)); k = base + aa * N + cc
            tl.atomic_add(grid + k, wt, mask=m, sem='relaxed'); tl.atomic_add(grid + NN + k, wt * y0, mask=m, sem='relaxed')
            tl.atomic_add(grid + 2 * NN + k, wt * y1, mask=m, sem='relaxed')
    k00 = tl.load(prm + 3); k01 = tl.load(prm + 4); k02 = tl.load(prm + 5); k11 = tl.load(prm + 6); k12 = tl.load(prm + 7); k22 = tl.load(prm + 8)
    sx0 = wx0 * wx0 + wx1 * wx1 + wx2 * wx2; sx1 = 2.0 * (wx0 * wx1 + wx1 * wx2); sx2 = 2.0 * wx0 * wx2
    sy0 = wy0 * wy0 + wy1 * wy1 + wy2 * wy2; sy1 = 2.0 * (wy0 * wy1 + wy1 * wy2); sy2 = 2.0 * wy0 * wy2
    s = (sx0 * sy0 * k00 + (sx0 * sy1 + sx1 * sy0) * k01 + (sx0 * sy2 + sx2 * sy0) * k02 + sx1 * sy1 * k11 + (sx1 * sy2 + sx2 * sy1) * k12 + sx2 * sy2 * k22)
    tl.atomic_add(Zp, -tl.sum(tl.where(m, s, 0.0), 0), sem='relaxed')


@fast
@triton.jit
def _spec(F, K1, K2, Zp, FC, NF, inv, BC: tl.constexpr):
    # Z by Parseval's identity and the product with the kernel spectrum in one pass. F [3, N, FC] complex:
    # Z += sum_k |F0|^2 K1 w_k / N^2 (w = 1 on the first and last column, else 2); F <- F K2
    r = tl.program_id(0).to(tl.int64); c = tl.program_id(1) * BC + tl.arange(0, BC); m = c < FC
    o = r * FC + c
    kr = tl.load(K2 + 2 * o, mask=m, other=0.0); ki = tl.load(K2 + 2 * o + 1, mask=m, other=0.0)
    for ch in tl.static_range(3):
        p = 2 * (ch * NF + o)
        re = tl.load(F + p, mask=m, other=0.0); im = tl.load(F + p + 1, mask=m, other=0.0)
        if ch == 0:
            k = tl.load(K1 + 2 * o, mask=m, other=0.0)
            tl.atomic_add(Zp, tl.sum((re * re + im * im) * k * tl.where((c == 0) | (c == FC - 1), 1.0, 2.0), axis=0) * inv, sem='relaxed')
        tl.store(F + p, re * kr - im * ki, mask=m); tl.store(F + p + 1, re * ki + im * kr, mask=m)


@fast
@triton.jit
def _global_pairs(y, pts, lm, A_out, B_in, sums, m, BM: tl.constexpr, L: tl.constexpr):
    # the map side of a reused sample of points and landmarks (as _gpu_lmc._lmc_reuse_kernel)
    rows = tl.program_id(0) * BM + tl.arange(0, BM); rm = rows < m; ls = tl.arange(0, L)
    p = tl.load(pts + rows, mask=rm, other=0); q = tl.load(lm + ls)
    d0 = tl.load(y + 2 * p, mask=rm, other=0.0)[:, None] - tl.load(y + 2 * q)[None, :]
    d1 = tl.load(y + 2 * p + 1, mask=rm, other=0.0)[:, None] - tl.load(y + 2 * q + 1)[None, :]
    A = tl.sqrt(tl.sqrt(d0 * d0 + d1 * d1) + 1e-6)
    off = rows[:, None] * L + ls[None, :]
    tl.store(A_out + off, A, mask=rm[:, None])
    B = tl.load(B_in + off, mask=rm[:, None], other=0.0)
    A = tl.where(rm[:, None], A, 0.0)
    tl.atomic_add(sums + 0, tl.sum(tl.sum(A, 1), 0).to(tl.float64), sem='relaxed')
    tl.atomic_add(sums + 2, tl.sum(tl.sum(A * A, 1), 0).to(tl.float64), sem='relaxed')
    tl.atomic_add(sums + 4, tl.sum(tl.sum(A * B, 1), 0).to(tl.float64), sem='relaxed')


@fast
@triton.jit
def _global_grad(y, pts, lm, asg, row, A_in, B_in, sums, gl, gc, m, N, n, BM: tl.constexpr, L: tl.constexpr):
    # gradient of the global term and its sums per group (as _gpu_lmc._lmc_grad_kernel); the grouping is row [7] of the stack asg
    rows = tl.program_id(0) * BM + tl.arange(0, BM); rm = rows < m; ls = tl.arange(0, L)
    sa = tl.load(sums + 0); sb = tl.load(sums + 1); saa = tl.load(sums + 2); sbb = tl.load(sums + 3); sab = tl.load(sums + 4)
    ma = sa / N; mb = sb / N
    na = (tl.sqrt(tl.maximum(saa - sa * ma, 0.0)) + 1e-12).to(tl.float32); nb = (tl.sqrt(tl.maximum(sbb - sb * mb, 0.0)) + 1e-12).to(tl.float32)
    r = ((sab - sa * mb) / (na.to(tl.float64) * nb.to(tl.float64))).to(tl.float32)
    ma = ma.to(tl.float32); mb = mb.to(tl.float32)
    off = rows[:, None] * L + ls[None, :]
    A = tl.load(A_in + off, mask=rm[:, None], other=1.0); B = tl.load(B_in + off, mask=rm[:, None], other=0.0)
    gA = -((B - mb) / nb - r * (A - ma) / na) / na
    p = tl.load(pts + rows, mask=rm, other=0); q = tl.load(lm + ls)
    d0 = tl.load(y + 2 * p, mask=rm, other=0.0)[:, None] - tl.load(y + 2 * q)[None, :]
    d1 = tl.load(y + 2 * p + 1, mask=rm, other=0.0)[:, None] - tl.load(y + 2 * q + 1)[None, :]
    rr = tl.sqrt(d0 * d0 + d1 * d1)
    coef = tl.where(rm[:, None], tl.where(rr > 1e-12, gA / (2.0 * A) / tl.maximum(rr, 1e-12), 0.0), 0.0)
    g0 = tl.sum(coef * d0, 1); g1 = tl.sum(coef * d1, 1)
    tl.atomic_add(gl + 2 * p, g0, mask=rm, sem='relaxed'); tl.atomic_add(gl + 2 * p + 1, g1, mask=rm, sem='relaxed')
    gi = tl.load(row + 7).to(tl.int64)
    a = tl.load(asg + gi * n + p, mask=rm, other=0)
    tl.atomic_add(gc + 2 * a, g0, mask=rm, sem='relaxed'); tl.atomic_add(gc + 2 * a + 1, g1, mask=rm, sem='relaxed')


@fast
@triton.jit
def _cluster_means(y, row, perm, starts, cnt, kls, g2, sums, n, K, BLOCK: tl.constexpr):
    # the cluster term (as _gpu_cluster) for clustering row [6] of the stacks, in three kernels; program 0 clears the sums
    a = tl.program_id(0); ci = tl.load(row + 6).to(tl.int64)
    if a == 0:
        tl.store(sums + tl.arange(0, 4), tl.zeros([4], dtype=tl.float32))
    if a < tl.load(kls + ci):
        s0 = tl.load(starts + ci * K + a); c = tl.load(cnt + ci * K + a)
        acc0 = tl.zeros([BLOCK], dtype=tl.float32); acc1 = tl.zeros([BLOCK], dtype=tl.float32)
        for k in range(0, c, BLOCK):
            o = k + tl.arange(0, BLOCK); mk = o < c
            i = tl.load(perm + ci * n + s0 + o, mask=mk, other=0).to(tl.int64)
            acc0 += tl.load(y + 2 * i, mask=mk, other=0.0); acc1 += tl.load(y + 2 * i + 1, mask=mk, other=0.0)
        inv = 1.0 / tl.maximum(c, 1).to(tl.float32)
        tl.store(g2 + 2 * a, tl.sum(acc0, 0) * inv); tl.store(g2 + 2 * a + 1, tl.sum(acc1, 0) * inv)


@fast
@triton.jit
def _cluster_moments(row, g2, cnt, bcm, kls, sums, K, KB: tl.constexpr):
    a = tl.program_id(0); ci = tl.load(row + 6).to(tl.int64); k = tl.load(kls + ci); bc = bcm + ci * K * K + a * K
    if a < k:
        ca = tl.load(cnt + ci * K + a); ga0 = tl.load(g2 + 2 * a); ga1 = tl.load(g2 + 2 * a + 1)
        sA = tl.zeros([KB], dtype=tl.float32); sAA = tl.zeros([KB], dtype=tl.float32); sAB = tl.zeros([KB], dtype=tl.float32)
        for b0 in range(0, k, KB):
            b = b0 + tl.arange(0, KB)
            mk = (b > a) & (b < k) & (tl.load(cnt + ci * K + b, mask=b < k, other=0) > 0) & (ca > 0)
            d0 = ga0 - tl.load(g2 + 2 * b, mask=mk, other=0.0); d1 = ga1 - tl.load(g2 + 2 * b + 1, mask=mk, other=0.0)
            A = tl.where(mk, tl.sqrt(tl.sqrt(d0 * d0 + d1 * d1 + 1e-8)), 0.0)
            sA += A; sAA += A * A; sAB += A * tl.load(bc + b, mask=mk, other=0.0)
        tl.atomic_add(sums + 0, tl.sum(sA, 0), sem='relaxed'); tl.atomic_add(sums + 1, tl.sum(sAA, 0), sem='relaxed'); tl.atomic_add(sums + 2, tl.sum(sAB, 0), sem='relaxed')


@fast
@triton.jit
def _cluster_grad(row, g2, cnt, bcm, kls, npv, nbv, sums, tab, K, KB: tl.constexpr):
    a = tl.program_id(0); ci = tl.load(row + 6).to(tl.int64); k = tl.load(kls + ci); bc = bcm + ci * K * K + a * K
    if a < k:
        ca = tl.load(cnt + ci * K + a); P = tl.load(npv + ci); nb = tl.load(nbv + ci); coef = tl.load(row + 5)
        mA = tl.load(sums + 0) / P
        na = tl.sqrt(tl.maximum(tl.load(sums + 1) - P * mA * mA, 0.0)) + 1e-12
        r = tl.load(sums + 2) / (na * nb)
        ga0 = tl.load(g2 + 2 * a); ga1 = tl.load(g2 + 2 * a + 1)
        acc0 = tl.zeros([KB], dtype=tl.float32); acc1 = tl.zeros([KB], dtype=tl.float32)
        for b0 in range(0, k, KB):
            b = b0 + tl.arange(0, KB)
            mk = (b != a) & (b < k) & (tl.load(cnt + ci * K + b, mask=b < k, other=0) > 0) & (ca > 0)
            d0 = ga0 - tl.load(g2 + 2 * b, mask=mk, other=0.0); d1 = ga1 - tl.load(g2 + 2 * b + 1, mask=mk, other=0.0)
            rs = tl.sqrt(d0 * d0 + d1 * d1 + 1e-8); A = tl.sqrt(rs)
            gdl = -(tl.load(bc + b, mask=mk, other=0.0) / nb - r * (A - mA) / na) / na
            f = tl.where(mk, gdl * 0.5 / (rs * A), 0.0)
            acc0 += f * d0; acc1 += f * d1
        inv = coef / tl.maximum(ca, 1).to(tl.float32)
        tl.store(tab + 2 * a, tl.sum(acc0, 0) * inv); tl.store(tab + 2 * a + 1, tl.sum(acc1, 0) * inv)


@fast
@triton.jit
def _step(y, upd, gains, att, src, near, prm, Zp, gl, gc, cnt, asg, row, lab, tab, ysum, n, kc, G, N,
          GRID: tl.constexpr, NEAR: tl.constexpr, GLOBAL: tl.constexpr, CLUSTER: tl.constexpr, BLOCK: tl.constexpr):
    # the optimiser step (as _gpu_lmc._step_kernel) with the interpolation of the repulsion in front of it. GRID: src = the potentials
    # [3, N, N], else the rows [4, n] of the all-pairs kernel; NEAR: near [4, n], the near field on very wide maps, is added.
    # Also sums the new positions and their squares for _finish.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK); mk = i < n
    Z = tl.maximum(tl.load(Zp), 1e-12)
    exag = tl.load(row); lam = tl.load(row + 1); mix = tl.load(row + 2); lr = tl.load(row + 3); mom = tl.load(row + 4); far = tl.load(row + 8)
    y0 = tl.load(y + 2 * i, mask=mk, other=0.0); y1 = tl.load(y + 2 * i + 1, mask=mk, other=0.0)
    if GRID:
        c0, c1, t0, t1 = _cell(y0, y1, tl.load(prm), tl.load(prm + 1), tl.load(prm + 2), G)
        base = (c0.to(tl.int32) - 1) * N + (c1.to(tl.int32) - 1); NN = N * N
        w2 = tl.zeros([BLOCK], dtype=tl.float32); v0 = tl.zeros([BLOCK], dtype=tl.float32); v1 = tl.zeros([BLOCK], dtype=tl.float32)
        for aa in tl.static_range(3):
            wx = _lag3_w(t0, aa)
            for cc in tl.static_range(3):
                wt = wx * _lag3_w(t1, cc); k = base + aa * N + cc
                w2 += wt * tl.load(src + k, mask=mk, other=0.0)
                v0 += wt * tl.load(src + NN + k, mask=mk, other=0.0); v1 += wt * tl.load(src + 2 * NN + k, mask=mk, other=0.0)
    else:
        w2 = tl.load(src + n + i, mask=mk, other=0.0); v0 = tl.load(src + 2 * n + i, mask=mk, other=0.0); v1 = tl.load(src + 3 * n + i, mask=mk, other=0.0)
    if NEAR:
        w2 += tl.load(near + n + i, mask=mk, other=0.0); v0 += tl.load(near + 2 * n + i, mask=mk, other=0.0); v1 += tl.load(near + 3 * n + i, mask=mk, other=0.0)
    g0 = 4.0 * (exag * tl.load(att + 2 * i, mask=mk, other=0.0) - (y0 * w2 - v0) / Z)
    g1 = 4.0 * (exag * tl.load(att + 2 * i + 1, mask=mk, other=0.0) - (y1 * w2 - v1) / Z)
    # 1 in the bulk of the map, falling to 0 between 2.5 and 4 root-mean-square radii (far = 0: 1 everywhere)
    bulk = tl.minimum(tl.maximum((4.0 - tl.sqrt((y0 * y0 + y1 * y1) * far)) / 1.5, 0.0), 1.0)
    if GLOBAL:
        l0 = tl.load(gl + 2 * i, mask=mk, other=0.0); l1 = tl.load(gl + 2 * i + 1, mask=mk, other=0.0)
        gi = tl.load(row + 7).to(tl.int64)
        a = tl.load(asg + gi * n + i, mask=mk, other=0); c = tl.load(cnt + gi * kc + a, mask=mk, other=1.0); mi = mix * bulk
        l0 = (1.0 - mi) * l0 + mi * tl.load(gc + 2 * a, mask=mk, other=0.0) / c
        l1 = (1.0 - mi) * l1 + mi * tl.load(gc + 2 * a + 1, mask=mk, other=0.0) / c
        g0 += lam * l0; g1 += lam * l1
    if CLUSTER:
        cb = tl.load(lab + tl.load(row + 6).to(tl.int64) * n + i, mask=mk, other=0)
        g0 += bulk * tl.load(tab + 2 * cb, mask=mk, other=0.0); g1 += bulk * tl.load(tab + 2 * cb + 1, mask=mk, other=0.0)
    u0 = tl.load(upd + 2 * i, mask=mk, other=0.0); u1 = tl.load(upd + 2 * i + 1, mask=mk, other=0.0)
    k0 = tl.load(gains + 2 * i, mask=mk, other=1.0); k1 = tl.load(gains + 2 * i + 1, mask=mk, other=1.0)
    s0 = tl.where(g0 > 0, 1.0, tl.where(g0 < 0, -1.0, 0.0)) == tl.where(u0 > 0, 1.0, tl.where(u0 < 0, -1.0, 0.0))
    s1 = tl.where(g1 > 0, 1.0, tl.where(g1 < 0, -1.0, 0.0)) == tl.where(u1 > 0, 1.0, tl.where(u1 < 0, -1.0, 0.0))
    k0 = tl.maximum(tl.where(s0, k0 * 0.8, k0 + 0.2), 0.01); k1 = tl.maximum(tl.where(s1, k1 * 0.8, k1 + 0.2), 0.01)
    u0 = mom * u0 - lr * k0 * g0; u1 = mom * u1 - lr * k1 * g1
    nr = tl.sqrt(u0 * u0 + u1 * u1); sc = tl.where(nr > 5.0, 5.0 / tl.maximum(nr, 1e-12), 1.0)
    u0 = u0 * sc; u1 = u1 * sc; y0 = y0 + u0; y1 = y1 + u1
    tl.store(gains + 2 * i, k0, mask=mk); tl.store(gains + 2 * i + 1, k1, mask=mk)
    tl.store(upd + 2 * i, u0, mask=mk); tl.store(upd + 2 * i + 1, u1, mask=mk)
    tl.store(y + 2 * i, y0, mask=mk); tl.store(y + 2 * i + 1, y1, mask=mk)
    y0 = tl.where(mk, y0, 0.0); y1 = tl.where(mk, y1, 0.0)
    tl.atomic_add(ysum + 0, tl.sum(y0, 0).to(tl.float64), sem='relaxed'); tl.atomic_add(ysum + 1, tl.sum(y1, 0).to(tl.float64), sem='relaxed')
    tl.atomic_add(ysum + 2, tl.sum(y0 * y0 + y1 * y1, 0).to(tl.float64), sem='relaxed')


@fast
@triton.jit
def _finish(y, y4, yp, ysum, table, it, row, gl, gc, sums, Zp, n, nf, kc, W: tl.constexpr, EXACT: tl.constexpr, GLOBAL: tl.constexpr, BLOCK: tl.constexpr):
    # the end of an iteration: centring, the copies of the map in the layouts of _attract and of the all-pairs kernel, and, in program 0,
    # the row of the next iteration and zeros
    b = tl.program_id(0)
    i = b * BLOCK + tl.arange(0, BLOCK); m = i < n
    m0 = tl.load(ysum) / nf; m1 = tl.load(ysum + 1) / nf
    y0 = tl.load(y + 2 * i, mask=m, other=0.0) - m0.to(tl.float32); y1 = tl.load(y + 2 * i + 1, mask=m, other=0.0) - m1.to(tl.float32)
    tl.store(y + 2 * i, y0, mask=m); tl.store(y + 2 * i + 1, y1, mask=m)
    tl.store(y4 + 4 * i, y0, mask=m); tl.store(y4 + 4 * i + 1, y1, mask=m)
    if EXACT:
        tl.store(yp + 2 * i, y0, mask=m); tl.store(yp + 2 * i + 1, y1, mask=m)
    if GLOBAL:
        tl.store(gl + 2 * i, 0.0, mask=m); tl.store(gl + 2 * i + 1, 0.0, mask=m)
        tl.store(gc + 2 * i, 0.0, mask=i < kc); tl.store(gc + 2 * i + 1, 0.0, mask=i < kc)
    if b == 0:
        t = tl.load(it) + 1; tl.store(it, t)
        c = tl.arange(0, W); r = tl.load(table + t * W + c)
        yy = tl.maximum((tl.load(ysum + 2) - nf * (m0 * m0 + m1 * m1)).to(tl.float32), 1e-12)
        tl.store(row + c, tl.where((c == 8) & (r > 0), nf.to(tl.float32) / yy, r))
        tl.store(Zp, 0.0)
        tl.store(sums + 0, 0.0); tl.store(sums + 2, 0.0); tl.store(sums + 4, 0.0)


def pull_target(rowptr, col, w, y, pull):
    """h of every point (see above): from the share of its edge weight within the map radius r of it, 0 up to pull['lo'] and 1 from
    pull['hi']. r: the radius of a disc that holds pull['frac'] of the points at the map's mean density."""
    r2 = pull['frac'] * 2.0 * float((y - y.mean(0, keepdim=True)).pow(2).sum(1).median())
    return ((edge_share(rowptr, col, w, y, r2) - pull['lo']) / (pull['hi'] - pull['lo'])).clamp_(0.0, 1.0)


class FusedLoop:
    """The buffers of the iteration. loop(it) runs iteration `it`; refresh(it) after anything else has moved the points.

    y, upd, gains [n, 2]: updated in place. edges: (rowptr, col, weights). table [iterations + 1, ROW], flags: per iteration, whether
    the global and the cluster term are on. pull: parameters of the long-range pull or None, spare [n]: g above. rep: RepulsionDev.
    groups: [(group of every point, points per group)], clusters: the stacked clusterings (_gpu_cluster.Clusterings) or None."""

    def __init__(self, runner, y, upd, gains, edges, table, flags, pull, spare, rep, x, G, geo_w, geo_assign, groups, clusters, m, L, reuse):
        n, dev = len(y), y.device
        self.runner, self.n, self.dev, self.y, self.upd, self.gains = runner, n, dev, y, upd, gains
        self.edges, self.table, self.flags, self.pull, self.rep = edges, table, flags, pull, rep
        self.x, self.G, self.geo_w, self.geo_assign, self.m, self.L, self.reuse = x, G, geo_w, geo_assign, m, L, reuse
        z = lambda *s, **k: torch.zeros(*s, device=dev, **k)
        self.packed, self.bits, self.top = pack_edges(edges[1], edges[2], n)
        self.y4 = torch.ones(n, 4, device=dev)
        if spare is not None:
            self.y4[:, 2] = spare
        self.pull_at = None                     # iteration of the last refresh of h
        self.row = z(ROW); self.it = z(1, dtype=torch.long); self.att = z(n, 2); self.Z = z(1); self.ysum = z(4, dtype=torch.float64)
        self.kc = groups[0][1].numel()
        self.gl = z(n, 2); self.gc = z(self.kc, 2); self.sums = z(5, dtype=torch.float64)
        self.pts = z(m, dtype=torch.long); self.lm = z(L, dtype=torch.long); self.A = z(m * L); self.B = z(m * L)
        self.asg = torch.stack([a for a, _ in groups]).contiguous(); self.cnt = torch.stack([c for _, c in groups]).contiguous()
        self.lut = None; self.age = reuse
        self.grid = {}; self.near = None; self.yp = self.y4
        if rep.exact:
            self.np = -(-n // rep.BJ) * rep.BJ; self.yp = torch.full((self.np, 2), 1e15, device=dev); self.rows = z(4, n)
        self.cl = clusters
        if clusters is not None:
            K = clusters.K; self.means = z(K, 2); self.moments = z(4); self.ctab = z(K, 2)
            self.KB = max(16, triton.next_power_of_2(min(K, 256)))

    def refresh(self, it):
        y = self.y
        self.it.fill_(it); self.row.copy_(self.table[it]); self.y4[:, :2].copy_(y); self.Z.zero_(); self.gl.zero_(); self.gc.zero_()
        self.sums[0::2] = 0
        if self.rep.exact:
            self.yp[:self.n].copy_(y)
        if self.flags[it][0]:
            self.row[8] = self.n / (y * y).sum().clamp_min(1e-12)

    def _sample(self):
        """A new sample of points and landmarks: both sides of the global term and all its sums."""
        n, m, L = self.n, self.m, self.L
        torch.randint(0, n, (m,), device=self.dev, out=self.pts); torch.randint(0, n, (L,), device=self.dev, out=self.lm)
        self.sums.zero_()
        geo = self.G is not None and self.geo_w > 0
        ga, gk = self.geo_assign if self.geo_assign is not None else (self.asg[0], self.kc)
        LK._lmc_pairs_kernel[((m + 31) // 32,)](
            self.y, self.x, self.pts, self.lm, ga if geo else self.pts, self.G if geo else self.y, self.A, self.B, self.sums, m,
            self.x.shape[1], gk if geo else self.kc, float(self.geo_w), self.lut[0], float(self.lut[1]), float(self.lut[2]),
            HAS_GEO=geo, BM=32, L=L, RANK=True, NL=LK.NL, DIM=2, num_warps=4)

    def _iterate(self, pull, near, sample, glob, clus, glob_next):
        n, y, rep, kc = self.n, self.y, self.rep, self.kc
        blocks = ((n + 255) // 256,)
        _attract[(n,)](self.edges[0], self.packed, self.y4, self.att, self.ysum, float(self.pull['w']) if pull else 0.0,
                       1.0 / self.pull['dof'] if pull else 1.0, self.top, CB=self.bits, PULL=pull, B=128, num_warps=1)
        if rep.exact:
            _exact4_kernel[((n + rep.BI - 1) // rep.BI,)](self.yp, self.rows, self.Z, n, self.np, BI=rep.BI, BJ=rep.BJ, num_warps=1)
            src, prm, G, N = self.rows, self.Z, 0.0, 0
        else:
            N = rep.N; G = float(N // 2 - 2); f1, f2 = rep.spec[N]; prm = rep.prm[N]
            if N not in self.grid:
                self.grid[N] = torch.empty(3, N, N, device=self.dev)
            grid = self.grid[N]; grid.zero_()
            _spread[blocks](y, grid, self.Z, n, prm, G, N, BLOCK=256, STRIDE=4 * n > N * N, num_warps=4)
            F = torch.fft.rfft2(grid); FC = N // 2 + 1
            _spec[(N, (FC + 127) // 128)](torch.view_as_real(F), torch.view_as_real(f1), torch.view_as_real(f2), self.Z, FC, N * FC,
                                          1.0 / (N * N), BC=128, num_warps=1)
            src = torch.fft.irfft2(F, s=(N, N))
        rows = ((self.m + 31) // 32,)
        if sample == 'new':
            self._sample()
        elif sample == 'reuse':
            _global_pairs[rows](y, self.pts, self.lm, self.A, self.B, self.sums, self.m, BM=32, L=self.L, num_warps=4)
        if sample:
            _global_grad[rows](y, self.pts, self.lm, self.asg, self.row, self.A, self.B, self.sums, self.gl, self.gc, self.m,
                               float(self.m * self.L), n, BM=32, L=self.L, num_warps=4)
        c = self.cl
        if clus:
            K = c.K
            _cluster_means[(K,)](y, self.row, c.perm, c.starts, c.cnt, c.kl, self.means, self.moments, n, K, BLOCK=128, num_warps=4)
            _cluster_moments[(K,)](self.row, self.means, c.cnt, c.target, c.kl, self.moments, K, KB=self.KB, num_warps=4)
            _cluster_grad[(K,)](self.row, self.means, c.cnt, c.target, c.kl, c.pairs, c.norm, self.moments, self.ctab, K, KB=self.KB,
                                num_warps=4)
        _step[blocks](y, self.upd, self.gains, self.att, src, self.near if near else self.Z, prm, self.Z, self.gl, self.gc, self.cnt,
                      self.asg, self.row, c.lab if clus else self.asg, self.ctab if clus else y, self.ysum, n, kc, G, N,
                      GRID=not rep.exact, NEAR=near, GLOBAL=glob, CLUSTER=clus, BLOCK=256, num_warps=2)
        _finish[blocks](y, self.y4, self.yp, self.ysum, self.table, self.it, self.row, self.gl, self.gc, self.sums, self.Z, n, float(n),
                        kc, W=ROW, EXACT=rep.exact, GLOBAL=glob_next, BLOCK=256, num_warps=2)

    def __call__(self, it):
        glob, clus, pull = self.flags[it]
        glob_next = glob or (it + 1 < len(self.flags) and self.flags[it + 1][0])
        if pull and (self.pull_at is None or it - self.pull_at >= self.pull['every']):
            self.y4[:, 3].copy_(pull_target(*self.edges, self.y, self.pull)); self.pull_at = it
        near = self.rep.split is not None and not self.rep.exact
        if near:                                # very wide maps: outside the graph (its cell list is rebuilt on every call)
            if self.near is None:
                self.near = torch.empty(4, self.n, device=self.dev)
            self.rep.near(self.y, self.Z, self.near.zero_())
        sample = None
        if glob and self.lut is None:           # the first global step builds the rank table from its sample, outside the graphs
            pts = torch.randint(0, self.n, (self.m,), device=self.dev); lm = torch.randint(0, self.n, (self.L,), device=self.dev)
            gl, gc, self.lut = LK.lmc_grad(self.y, self.x, pts, lm, self.asg[int(self.table[it, 7])], self.G, self.geo_w,
                                           self.kc, True, geo_assign=self.geo_assign, rank='global', bufs='lut')
            self.gl.copy_(gl); self.gc.copy_(gc); self.age = self.reuse
        elif glob:
            sample = 'new' if self.age >= self.reuse else 'reuse'
            self.age = 1 if sample == 'new' else self.age + 1
        args = (pull, near, sample, glob, clus, glob_next)
        self.runner((self.rep.N,) + args, lambda: self._iterate(*args))
