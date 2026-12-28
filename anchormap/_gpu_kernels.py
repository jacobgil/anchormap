"""Fused GPU kernels (Triton) for the fast engine. Each has a plain-torch reference with the same signature
(``*_ref``); tests/test_kernels.py checks them against each other.

attraction(rowptr, col, p, y, dof): t-SNE attractive force per point over its CSR row (edges sorted by source),
    a_i = sum_j p_ij * w_ij * (y_i - y_j),  w_ij = (1 + |y_i - y_j|^2 / dof)^-1.
    One program per row block, registers only (no atomics): reads col, p and y_j once per edge.
"""
import math

import torch

from anchormap._gpu_launch import fast

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:  # CPU-only environments
    HAVE_TRITON = False


def ab_g(s, a, b):
    """-d log w / d s for the UMAP-family map kernel w = 1 / (1 + a s^b), s = squared distance (s floored at 1e-4
    for b < 1, where the derivative diverges at 0). a = b = 1 is t-SNE's Cauchy kernel (g = w)."""
    s = s.clamp_min(1e-4)
    sb = s ** b
    return a * b * sb / s / (1.0 + a * sb)


def attraction_ref(rowptr, col, p, y, dof=1.0, ab=None):
    n = y.shape[0]
    deg = rowptr[1:] - rowptr[:-1]
    row = torch.repeat_interleave(torch.arange(n, device=y.device), deg)
    d = y[row] - y[col.long()]
    s2 = (d * d).sum(1)
    w = ab_g(s2, *ab) if ab is not None else 1.0 / (1.0 + s2 / dof)
    return torch.zeros_like(y).index_add_(0, row, (p * w)[:, None] * d)


if HAVE_TRITON:
    @fast
    @triton.jit
    def _attr_kernel(rowptr, col, p, y, out, n, inv_dof, ka, kb, BLOCK: tl.constexpr, AB: tl.constexpr,
                     DIM: tl.constexpr = 2):
        i = tl.program_id(0)
        start = tl.load(rowptr + i)
        end = tl.load(rowptr + i + 1)
        yi0 = tl.load(y + DIM * i)
        yi1 = tl.load(y + DIM * i + 1)
        if DIM == 3:
            yi2 = tl.load(y + DIM * i + 2)
        acc0 = tl.zeros([BLOCK], dtype=tl.float32)
        acc1 = tl.zeros([BLOCK], dtype=tl.float32)
        acc2 = tl.zeros([BLOCK], dtype=tl.float32)
        for s in range(start, end, BLOCK):
            offs = s + tl.arange(0, BLOCK)
            m = offs < end
            j = tl.load(col + offs, mask=m, other=0)
            pj = tl.load(p + offs, mask=m, other=0.0)
            d0 = yi0 - tl.load(y + DIM * j, mask=m, other=0.0)
            d1 = yi1 - tl.load(y + DIM * j + 1, mask=m, other=0.0)
            s2 = d0 * d0 + d1 * d1
            if DIM == 3:
                d2 = yi2 - tl.load(y + DIM * j + 2, mask=m, other=0.0)
                s2 = s2 + d2 * d2
            if AB:
                s2 = tl.maximum(s2, 1e-4)
                sb = tl.exp(kb * tl.log(s2))
                f = pj * ka * kb * sb / s2 / (1.0 + ka * sb)
            else:
                f = pj / (1.0 + s2 * inv_dof)
            acc0 += f * d0
            acc1 += f * d1
            if DIM == 3:
                acc2 += f * d2
        tl.store(out + DIM * i, tl.sum(acc0, 0))
        tl.store(out + DIM * i + 1, tl.sum(acc1, 0))
        if DIM == 3:
            tl.store(out + DIM * i + 2, tl.sum(acc2, 0))


def attraction(rowptr, col, p, y, dof=1.0, ab=None):
    if not (HAVE_TRITON and y.is_cuda):
        return attraction_ref(rowptr, col, p, y, dof, ab)
    y = y.contiguous()
    out = torch.empty_like(y)
    n = y.shape[0]
    ka, kb = ab if ab is not None else (1.0, 1.0)
    _attr_kernel[(n,)](rowptr, col, p, y, out, n, 1.0 / dof, float(ka), float(kb), BLOCK=64, AB=ab is not None,
                       DIM=y.shape[1])
    return out


def to_csr(ei, ej, w, n):
    """Edges sorted by source (as symmetric_edges returns them) -> (rowptr int64 [n+1], col int32, w)."""
    order = torch.argsort(ei, stable=True)
    ei, ej, w = ei[order], ej[order], w[order]
    cnt = torch.bincount(ei, minlength=n)
    rowptr = torch.zeros(n + 1, dtype=torch.int64, device=ei.device)
    rowptr[1:] = torch.cumsum(cnt, 0)
    return rowptr, ej.to(torch.int32), w.contiguous()


# ---- FFT repulsion with fused spreading / interpolation (bilinear, as anchor.fft) ----
if HAVE_TRITON:
    @fast
    @triton.jit
    def _spread_kernel(y, grid, n, lo0, lo1, inv_h, G, N, skip, BLOCK: tl.constexpr, SKIP: tl.constexpr = False):
        pid = tl.program_id(0)
        i = pid * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        if SKIP:     # points handled exactly (outside the robust grid) are not spread
            m = m & (tl.load(skip + i, mask=m, other=1) == 0)
        y0 = tl.load(y + 2 * i, mask=m, other=0.0)
        y1 = tl.load(y + 2 * i + 1, mask=m, other=0.0)
        g0 = (y0 - lo0) * inv_h
        g1 = (y1 - lo1) * inv_h
        i0 = tl.minimum(tl.maximum(tl.floor(g0), 0.0), G - 1.0)
        i1 = tl.minimum(tl.maximum(tl.floor(g1), 0.0), G - 1.0)
        t0 = tl.minimum(tl.maximum(g0 - i0, 0.0), 1.0)
        t1 = tl.minimum(tl.maximum(g1 - i1, 0.0), 1.0)
        base = i0.to(tl.int32) * N + i1.to(tl.int32)
        NN = N * N
        for c in tl.static_range(4):
            dx = c % 2
            dy = c // 2
            wx = t0 if dx == 1 else 1.0 - t0
            wy = t1 if dy == 1 else 1.0 - t1
            wt = wx * wy
            k = base + dx * N + dy
            tl.atomic_add(grid + k, wt, mask=m)
            tl.atomic_add(grid + NN + k, wt * y0, mask=m)
            tl.atomic_add(grid + 2 * NN + k, wt * y1, mask=m)

    @fast
    @triton.jit
    def _interp_kernel(y, phi, out, n, lo0, lo1, inv_h, G, N, BLOCK: tl.constexpr):
        # phi: [4, N*N] = (w*rho, w2*rho, w2*rho*y0, w2*rho*y1); out: [4, n] interpolated + self term in col 4
        pid = tl.program_id(0)
        i = pid * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        y0 = tl.load(y + 2 * i, mask=m, other=0.0)
        y1 = tl.load(y + 2 * i + 1, mask=m, other=0.0)
        g0 = (y0 - lo0) * inv_h
        g1 = (y1 - lo1) * inv_h
        i0 = tl.minimum(tl.maximum(tl.floor(g0), 0.0), G - 1.0)
        i1 = tl.minimum(tl.maximum(tl.floor(g1), 0.0), G - 1.0)
        t0 = tl.minimum(tl.maximum(g0 - i0, 0.0), 1.0)
        t1 = tl.minimum(tl.maximum(g1 - i1, 0.0), 1.0)
        base = i0.to(tl.int32) * N + i1.to(tl.int32)
        NN = N * N
        a0 = tl.zeros([BLOCK], dtype=tl.float32); a1 = tl.zeros([BLOCK], dtype=tl.float32)
        a2 = tl.zeros([BLOCK], dtype=tl.float32); a3 = tl.zeros([BLOCK], dtype=tl.float32)
        for c in tl.static_range(4):
            dx = c % 2
            dy = c // 2
            wx = t0 if dx == 1 else 1.0 - t0
            wy = t1 if dy == 1 else 1.0 - t1
            wt = wx * wy
            k = base + dx * N + dy
            a0 += wt * tl.load(phi + k, mask=m, other=0.0)
            a1 += wt * tl.load(phi + NN + k, mask=m, other=0.0)
            a2 += wt * tl.load(phi + 2 * NN + k, mask=m, other=0.0)
            a3 += wt * tl.load(phi + 3 * NN + k, mask=m, other=0.0)
        tl.store(out + i, a0, mask=m)
        tl.store(out + n + i, a1, mask=m)
        tl.store(out + 2 * n + i, a2, mask=m)
        tl.store(out + 3 * n + i, a3, mask=m)
        # self-interaction through the grid smoothing: sum_ab wt_a wt_b k1(r_ab), r_ab in {0, h, h*sqrt2}
        wa0 = (1.0 - t0) * (1.0 - t1); wa1 = t0 * (1.0 - t1); wa2 = (1.0 - t0) * t1; wa3 = t0 * t1
        tl.store(out + 4 * n + i, (wa0 * wa0 + wa1 * wa1 + wa2 * wa2 + wa3 * wa3), mask=m)
        tl.store(out + 5 * n + i, 2.0 * (wa0 * wa1 + wa0 * wa2 + wa1 * wa3 + wa2 * wa3), mask=m)
        tl.store(out + 6 * n + i, 2.0 * (wa0 * wa3 + wa1 * wa2), mask=m)


_FAST_N = sorted({2 ** a * 3 ** b * 5 ** c for a in range(1, 12) for b in range(3) for c in range(2)
                  if 64 <= 2 ** a * 3 ** b * 5 ** c <= 4096})


if HAVE_TRITON:
    @fast
    @triton.jit
    def _pair_sums_kernel(y, rows, nr, cols, nc, out, inv_a, a_exp, BI: tl.constexpr, BJ: tl.constexpr,
                          CAUCHY: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr):
        # out[4, nr]: (sum_j k, sum_j kk, sum_j kk y_j0, sum_j kk y_j1) over the column set, j != i
        pid = tl.program_id(0)
        r = pid * BI + tl.arange(0, BI)
        mr = r < nr
        i = tl.load(rows + r, mask=mr, other=0) if ROWS else r
        yi0 = tl.load(y + 2 * i, mask=mr, other=0.0)
        yi1 = tl.load(y + 2 * i + 1, mask=mr, other=0.0)
        z = tl.zeros([BI], dtype=tl.float32); s1 = tl.zeros([BI], dtype=tl.float32)
        s2 = tl.zeros([BI], dtype=tl.float32); s3 = tl.zeros([BI], dtype=tl.float32)
        for s in range(0, nc, BJ):
            c = s + tl.arange(0, BJ)
            mc = c < nc
            j = tl.load(cols + c, mask=mc, other=0) if COLS else c
            yj0 = tl.load(y + 2 * j, mask=mc, other=0.0)
            yj1 = tl.load(y + 2 * j + 1, mask=mc, other=0.0)
            d0 = yi0[:, None] - yj0[None, :]
            d1 = yi1[:, None] - yj1[None, :]
            q = 1.0 + (d0 * d0 + d1 * d1) * inv_a
            if CAUCHY:
                k = 1.0 / q
                k2 = k * k
            else:
                k = tl.exp(-a_exp * tl.log(q))
                k2 = k * tl.exp(-tl.log(q))
            valid = mc[None, :] & (i[:, None] != j[None, :])
            k = tl.where(valid, k, 0.0); k2 = tl.where(valid, k2, 0.0)
            z += tl.sum(k, 1); s1 += tl.sum(k2, 1)
            s2 += tl.sum(k2 * yj0[None, :], 1); s3 += tl.sum(k2 * yj1[None, :], 1)
        tl.store(out + r, z, mask=mr); tl.store(out + nr + r, s1, mask=mr)
        tl.store(out + 2 * nr + r, s2, mask=mr); tl.store(out + 3 * nr + r, s3, mask=mr)


def pair_sums(y, rows, cols, alpha):
    """[4, len(rows)] sums over cols (None = all points) of k, kk, kk y0, kk y1 (Cauchy-family t-SNE kernel)."""
    n = y.shape[0]
    nr = n if rows is None else rows.numel(); nc = n if cols is None else cols.numel()
    out = torch.empty(4, nr, device=y.device)
    BI = 64
    dummy = torch.zeros(1, dtype=torch.int64, device=y.device)
    _pair_sums_kernel[((nr + BI - 1) // BI,)](y, rows if rows is not None else dummy, nr, cols if cols is not None else dummy,
                                              nc, out, 1.0 / alpha, float(alpha), BI=BI, BJ=128, CAUCHY=alpha == 1.0,
                                              ROWS=rows is not None, COLS=cols is not None)
    return out


if HAVE_TRITON:
    @fast
    @triton.jit
    def _rerank_kernel(x, cand, out, row0, D, KC, stride, BK: tl.constexpr, BD: tl.constexpr):
        # one query row per program: exact fp32 sum of squared differences to its KC candidate rows
        i = tl.program_id(0)
        ks = tl.arange(0, BK); km = ks < KC
        c = tl.load(cand + i * KC + ks, mask=km, other=0).to(tl.int64)
        q = (row0 + i).to(tl.int64)
        acc = tl.zeros([BK], dtype=tl.float32)
        for d0 in range(0, D, BD):
            ds = d0 + tl.arange(0, BD); dm = ds < D
            xi = tl.load(x + q * stride + ds, mask=dm, other=0.0)
            xj = tl.load(x + c[:, None] * stride + ds[None, :], mask=km[:, None] & dm[None, :], other=0.0)
            df = xj - xi[None, :]
            acc += tl.sum(df * df, 1)
        tl.store(out + i * KC + ks, acc, mask=km)


def rerank(x, cand, row0):
    """Exact squared distances [m, kc] from rows row0..row0+m of x (fp32, contiguous) to their candidate rows."""
    m, kc = cand.shape
    out = torch.empty(m, kc, device=x.device)
    BK = max(16, triton.next_power_of_2(kc))
    _rerank_kernel[(m,)](x, cand.contiguous(), out, row0, x.shape[1], kc, x.stride(0), BK=BK,
                         BD=32 if BK >= 256 else 64, num_warps=4)
    return out


if HAVE_TRITON:
    @fast
    @triton.jit
    def _smacof_by_kernel(y, wd, out, n, floor, BJ: tl.constexpr):
        # (B y)_i = sum_{j != i} wd_ij (y_i - y_j) / max(|y_i - y_j|, floor)   (fp32, one row per program)
        i = tl.program_id(0)
        yi0 = tl.load(y + 2 * i); yi1 = tl.load(y + 2 * i + 1)
        a0 = tl.zeros([BJ], dtype=tl.float32); a1 = tl.zeros([BJ], dtype=tl.float32)
        for j0 in range(0, n, BJ):
            js = j0 + tl.arange(0, BJ); m = js < n
            dx = yi0 - tl.load(y + 2 * js, mask=m, other=0.0)
            dz = yi1 - tl.load(y + 2 * js + 1, mask=m, other=0.0)
            r = tl.maximum(tl.sqrt(dx * dx + dz * dz), floor)
            w = tl.load(wd + i.to(tl.int64) * n + js, mask=m, other=0.0)
            b = tl.where(m & (js != i), w / r, 0.0)
            a0 += b * dx; a1 += b * dz
        tl.store(out + 2 * i, tl.sum(a0, 0)); tl.store(out + 2 * i + 1, tl.sum(a1, 0))

    @fast
    @triton.jit
    def _matvec2_kernel(A, z, out, n, BJ: tl.constexpr):
        i = tl.program_id(0)
        a0 = tl.zeros([BJ], dtype=tl.float32); a1 = tl.zeros([BJ], dtype=tl.float32)
        for j0 in range(0, n, BJ):
            js = j0 + tl.arange(0, BJ); m = js < n
            a = tl.load(A + i.to(tl.int64) * n + js, mask=m, other=0.0)
            a0 += a * tl.load(z + 2 * js, mask=m, other=0.0); a1 += a * tl.load(z + 2 * js + 1, mask=m, other=0.0)
        tl.store(out + 2 * i, tl.sum(a0, 0)); tl.store(out + 2 * i + 1, tl.sum(a1, 0))


def smacof_loop_gpu(wd, Vp, y, floor, iters):
    """SMACOF (Guttman transform) iterations y <- Vp (B(y) y) for 2-D y, wd = W * d (zero diagonal). Runs in float32
    (fp64 is slow on consumer GPUs; the start layout is the same) and returns float64 positions."""
    n = y.shape[0]
    y = y.float().contiguous().clone(); z = torch.empty_like(y)
    wd = wd.float().contiguous(); Vp = Vp.float().contiguous()
    BJ = 256
    for _ in range(iters):
        _smacof_by_kernel[(n,)](y, wd, z, n, float(floor), BJ=BJ, num_warps=2)
        _matvec2_kernel[(n,)](Vp, z, y, n, BJ=BJ, num_warps=2)
    return y.double()


# Coarse ladder (powers of two and 3 x powers of two): fewer distinct grid sizes over a run, so fewer cuFFT plans
# (plan creation dominates the first run on a new dataset); ANCHOR_FFT_COARSE=0 restores the dense ladder.
_COARSE_N = sorted({b * 2 ** a for a in range(5, 12) for b in (2, 3) if 64 <= b * 2 ** a <= 4096})
import os as _os
_SIZES_LOG = []


class FFTRepulsionFast:
    """Same estimator as anchor.fft.FFTRepulsion (bilinear spreading on a regular grid, FFT convolution with
    k and k^(1+1/alpha)), with fused Triton spreading/interpolation, cuFFT-friendly sizes (2^a 3^b 5^c) and the
    grid as fine as the padded FFT size allows (G = N/2 - 2), capped at max_n. Returns (Z, rep) as FFTRepulsion."""

    def __init__(self, cell=0.25, max_n=2048, alpha=1.0, ab=None):
        self.cell, self.max_n, self.alpha, self.ab = cell, max_n, alpha, ab
        self._kern = {}

    def _w(self, r2):
        if self.ab is not None:
            a_, b_ = self.ab
            return 1.0 / (1.0 + a_ * r2 ** b_)
        a = self.alpha
        return (1.0 + r2 / a) ** (-a)

    def _kernels(self, N, h, dev):
        key = (N, round(h, 7))
        self.stats_ = getattr(self, 'stats_', {'calls': 0, 'misses': 0, 'N': {}})
        self.stats_['calls'] += 1; self.stats_['N'][N] = self.stats_['N'].get(N, 0) + 1
        if key not in self._kern:
            self.stats_['misses'] += 1
            if len(self._kern) > 16:
                self._kern.clear()
            off = torch.arange(N, device=dev)
            off = torch.where(off <= N // 2, off, off - N).float() * h
            r2 = off[:, None] ** 2 + off[None, :] ** 2
            a = self.alpha
            if self.ab is not None:
                # UMAP-family kernel: Z uses w, the repulsion w * g (g = -d log w / ds), the r = 0 cell floored
                w1 = self._w(r2)
                w2 = w1 * ab_g(r2.clamp_min(h * h / 4), *self.ab)
            else:
                w1 = (1.0 + r2 / a) ** (-a)
                w2 = w1 ** (1 + 1 / a)
            K = torch.fft.rfft2(torch.stack([w1, w2, w2]))     # batch 3: the same cuFFT plan as the grid transform
            self._kern[key] = (K[0], K[1])
        return self._kern[key]

    def __call__(self, y, extent=None):
        lo = y.min(0).values
        if extent is None:
            extent = float((y.max(0).values - lo).max()) + 1e-6
        lo0, lo1 = lo.tolist()
        return self.call_planned(y, lo0, lo1, extent)

    def call_planned(self, y, lo0, lo1, extent, raw=False, outl=None, isout=None):
        """Repulsion on a grid with the given origin and extent (no host synchronisation). outl / isout: points
        outside a robust grid (planner): not spread, and their interactions with every point computed exactly."""
        n = y.shape[0]
        need = 2 * (min(self.max_n // 2 - 2, max(30, int(extent / self.cell) + 1)) + 2)
        fixed = int(_os.environ.get('ANCHOR_FFT_FIXED', '0'))
        if fixed:
            # one grid size per run (cuFFT plans cost ~50-150 ms per new size; a cached 1024^2 transform ~0.1 ms):
            # the cell may be up to 1.6x the target before the grid doubles
            N = fixed if extent / (fixed // 2 - 5) <= 1.6 * self.cell else 2 * fixed
        else:
            # default: grow-only on the coarse ladder (2^a, 3*2^a). The grid never shrinks (finer than needed when
            # the map contracts) and is never coarser than the dense ladder, so a run touches ~10 sizes instead of
            # ~20 with ~100 switches: each new size costs a cuFFT plan (50-150 ms). First run -0.5..0.8 s, same
            # quality. ANCHOR_FFT_GROW=0 restores the dense per-step ladder.
            grow = _os.environ.get('ANCHOR_FFT_GROW', '1') == '1'
            coarse = _os.environ.get('ANCHOR_FFT_COARSE', '1' if grow else '0') == '1'
            ladder = _COARSE_N if coarse else _FAST_N
            N = next(v for v in ladder if v >= need) if need <= ladder[-1] else ladder[-1]
            if grow:
                N = max(N, getattr(self, '_n_grow', 0)); self._n_grow = N
        N = min(N, self.max_n)
        if _os.environ.get('ANCHOR_FFT_LOG') == '1':
            _SIZES_LOG.append(N)
        G = N // 2 - 2
        # Grid spacing rounded up to a geometric ladder (5% steps): the kernel FFTs are cached per rung instead
        # of being recomputed every iteration as the map's extent changes; the grid may be up to 5% coarser.
        rung = math.ceil(math.log(extent / G) / math.log(1.05))
        h = 1.05 ** rung
        f1, f2 = self._kernels(N, h, y.device)
        y = y.contiguous()
        grid = torch.zeros(3, N * N, device=y.device)
        BLOCK = 256
        nb = (n + BLOCK - 1) // BLOCK
        rob = outl is not None and outl.numel() > 0 and self.ab is None
        _spread_kernel[(nb,)](y, grid, n, lo0, lo1, 1.0 / h, float(G), N, isout if rob else grid, BLOCK=BLOCK, SKIP=rob)
        F = torch.fft.rfft2(grid.view(3, N, N))
        T = torch.empty(4, N, N // 2 + 1, dtype=F.dtype, device=y.device)
        T[0] = F[0] * f1; T[1:] = F * f2
        phi = torch.fft.irfft2(T, s=(N, N))                   # one batch-4 inverse (one cuFFT plan)
        out = torch.empty(7, n, device=y.device)
        _interp_kernel[(nb,)](y, phi, out, n, lo0, lo1, 1.0 / h, float(G), N, BLOCK=BLOCK)
        if rob:
            # inliers: + exact interaction with the outliers; outlier rows: exact sums over all points (grid and
            # self terms zeroed for them, so the Z formula below stays the same)
            sb = pair_sums(y, None, outl, self.alpha)                     # all rows vs outlier columns
            inl = (isout == 0).float()
            out[0] += sb[0] * inl; out[1] += sb[1] * inl; out[2] += sb[2] * inl; out[3] += sb[3] * inl
            so = pair_sums(y, outl, None, self.alpha)                     # outlier rows vs all
            out[0, outl] = so[0]; out[1, outl] = so[1]; out[2, outl] = so[2]; out[3, outl] = so[3]
            out[4:7, outl] = 0.0
        k_h = self._w(h * h); k_d = self._w(2 * h * h)      # python floats (no device work)
        if raw:     # (Z, out): the caller forms rep = (y * out[1] - out[2:4].T) / Z (fused into its update kernel)
            Z = (out[0].sum() - out[4].sum() - k_h * out[5].sum() - k_d * out[6].sum()).clamp_min(1e-12)
            return Z, out
        self1 = out[4] + k_h * out[5] + k_d * out[6]
        Z = (out[0].sum() - self1.sum()).clamp_min(1e-12)
        rep = (y * out[1][:, None] - out[2:4].T) / Z
        return Z, rep


# ---- exact O(n^2) repulsion (tiled), cheaper than a 2048^2 FFT grid for n up to a few 10^4 ----
if HAVE_TRITON:
    @fast
    @triton.jit
    def _exact_rep_kernel(y, out, zrow, n, inv_a, a_exp, BI: tl.constexpr, BJ: tl.constexpr, CAUCHY: tl.constexpr):
        pid = tl.program_id(0)
        i = pid * BI + tl.arange(0, BI)
        mi = i < n
        yi0 = tl.load(y + 2 * i, mask=mi, other=0.0)
        yi1 = tl.load(y + 2 * i + 1, mask=mi, other=0.0)
        a0 = tl.zeros([BI], dtype=tl.float32); a1 = tl.zeros([BI], dtype=tl.float32); z = tl.zeros([BI], dtype=tl.float32)
        for s in range(0, n, BJ):
            j = s + tl.arange(0, BJ)
            mj = j < n
            yj0 = tl.load(y + 2 * j, mask=mj, other=0.0)
            yj1 = tl.load(y + 2 * j + 1, mask=mj, other=0.0)
            d0 = yi0[:, None] - yj0[None, :]
            d1 = yi1[:, None] - yj1[None, :]
            q = 1.0 + (d0 * d0 + d1 * d1) * inv_a
            if CAUCHY:
                k = 1.0 / q
                k2 = k * k
            else:
                k = tl.exp(-a_exp * tl.log(q))                 # (1 + r^2/a)^-a
                k2 = k * tl.exp(-tl.log(q))                    # k^(1 + 1/a) = k * q^-1
            valid = mj[None, :] & (i[:, None] != j[None, :])
            k = tl.where(valid, k, 0.0); k2 = tl.where(valid, k2, 0.0)
            z += tl.sum(k, 1)
            a0 += tl.sum(k2 * d0, 1)
            a1 += tl.sum(k2 * d1, 1)
        tl.store(out + 2 * i, a0, mask=mi)
        tl.store(out + 2 * i + 1, a1, mask=mi)
        tl.store(zrow + i, z, mask=mi)


class ExactRepulsionGPU:
    """Exact t-SNE repulsion (all pairs, tiled in registers). Returns (Z, rep) as FFTRepulsion."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def __call__(self, y, extent=None):
        y = y.contiguous(); n = y.shape[0]
        out = torch.empty_like(y); zr = torch.empty(n, device=y.device)
        BI = 64
        _exact_rep_kernel[((n + BI - 1) // BI,)](y, out, zr, n, 1.0 / self.alpha, float(self.alpha), BI=BI, BJ=128,
                                                  CAUCHY=self.alpha == 1.0)
        Z = zr.sum().clamp_min(1e-12)
        return Z, out / Z


# ---- FFT repulsion with quadratic (3-node Lagrange) spreading / interpolation, as the CPU engine: the same accuracy
# on a ~3x coarser grid (~9x fewer cells) than bilinear. The interpolation kernel also forms the self-interaction
# term and accumulates Z, so the caller gets (Z [1] on the device, out [4, n]) for the fused update step.
if HAVE_TRITON:
    @triton.jit
    def _lag3_w(t, k: tl.constexpr):
        if k == 0:
            r = 0.5 * t * (t - 1.0)
        elif k == 1:
            r = 1.0 - t * t
        else:
            r = 0.5 * t * (t + 1.0)
        return r

    @fast
    @triton.jit
    def _spread3_kernel(y, grid, n, lo0, lo1, inv_h, G, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        i = pid * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        y0 = tl.load(y + 2 * i, mask=m, other=0.0)
        y1 = tl.load(y + 2 * i + 1, mask=m, other=0.0)
        g0 = (y0 - lo0) * inv_h
        g1 = (y1 - lo1) * inv_h
        c0 = tl.minimum(tl.maximum(tl.floor(g0 + 0.5), 1.0), G - 2.0)
        c1 = tl.minimum(tl.maximum(tl.floor(g1 + 0.5), 1.0), G - 2.0)
        t0 = g0 - c0; t1 = g1 - c1
        base = (c0.to(tl.int32) - 1) * N + (c1.to(tl.int32) - 1)
        NN = N * N
        for aa in tl.static_range(3):
            wx = _lag3_w(t0, aa)
            for cc in tl.static_range(3):
                wt = wx * _lag3_w(t1, cc)
                k = base + aa * N + cc
                tl.atomic_add(grid + k, wt, mask=m)
                tl.atomic_add(grid + NN + k, wt * y0, mask=m)
                tl.atomic_add(grid + 2 * NN + k, wt * y1, mask=m)

    @fast
    @triton.jit
    def _interp3_kernel(y, phi, out, Zp, n, lo0, lo1, inv_h, G, N, k00, k01, k02, k11, k12, k22,
                        BLOCK: tl.constexpr):
        # out [4, n]: interpolated (w rho, w2 rho, w2 rho y0, w2 rho y1); Zp += sum_i (out0_i - self_i)
        pid = tl.program_id(0)
        i = pid * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        y0 = tl.load(y + 2 * i, mask=m, other=0.0)
        y1 = tl.load(y + 2 * i + 1, mask=m, other=0.0)
        g0 = (y0 - lo0) * inv_h
        g1 = (y1 - lo1) * inv_h
        c0 = tl.minimum(tl.maximum(tl.floor(g0 + 0.5), 1.0), G - 2.0)
        c1 = tl.minimum(tl.maximum(tl.floor(g1 + 0.5), 1.0), G - 2.0)
        t0 = g0 - c0; t1 = g1 - c1
        base = (c0.to(tl.int32) - 1) * N + (c1.to(tl.int32) - 1)
        NN = N * N
        wx0 = _lag3_w(t0, 0); wx1 = _lag3_w(t0, 1); wx2 = _lag3_w(t0, 2)
        wy0 = _lag3_w(t1, 0); wy1 = _lag3_w(t1, 1); wy2 = _lag3_w(t1, 2)
        a0 = tl.zeros([BLOCK], dtype=tl.float32); a1 = tl.zeros([BLOCK], dtype=tl.float32)
        a2 = tl.zeros([BLOCK], dtype=tl.float32); a3 = tl.zeros([BLOCK], dtype=tl.float32)
        for aa in tl.static_range(3):
            wx = wx0 if aa == 0 else (wx1 if aa == 1 else wx2)
            for cc in tl.static_range(3):
                wt = wx * (wy0 if cc == 0 else (wy1 if cc == 1 else wy2))
                k = base + aa * N + cc
                a0 += wt * tl.load(phi + k, mask=m, other=0.0)
                a1 += wt * tl.load(phi + NN + k, mask=m, other=0.0)
                a2 += wt * tl.load(phi + 2 * NN + k, mask=m, other=0.0)
                a3 += wt * tl.load(phi + 3 * NN + k, mask=m, other=0.0)
        tl.store(out + i, a0, mask=m)
        tl.store(out + n + i, a1, mask=m)
        tl.store(out + 2 * n + i, a2, mask=m)
        tl.store(out + 3 * n + i, a3, mask=m)
        # self term: sum over node pairs of w_p w_q k(|p - q| h); separable offsets |da|, |dc| in {0, 1, 2}
        # Sx[d] = sum over x-node pairs at distance d of wx_p wx_q (d = 0, 1, 2), likewise Sy; s = sum Sx[dx] Sy[dy] k(dx, dy)
        sx0 = wx0 * wx0 + wx1 * wx1 + wx2 * wx2; sx1 = 2.0 * (wx0 * wx1 + wx1 * wx2); sx2 = 2.0 * wx0 * wx2
        sy0 = wy0 * wy0 + wy1 * wy1 + wy2 * wy2; sy1 = 2.0 * (wy0 * wy1 + wy1 * wy2); sy2 = 2.0 * wy0 * wy2
        s = (sx0 * sy0 * k00 + (sx0 * sy1 + sx1 * sy0) * k01 + (sx0 * sy2 + sx2 * sy0) * k02 + sx1 * sy1 * k11
             + (sx1 * sy2 + sx2 * sy1) * k12 + sx2 * sy2 * k22)
        tl.atomic_add(Zp, tl.sum(tl.where(m, a0 - s, 0.0), 0))


if HAVE_TRITON:
    @fast
    @triton.jit
    def _near2_kernel(ys, cid, order, start, out, Zp, n, SZ, r0sq, idr, r1sq, BI: tl.constexpr, BJ: tl.constexpr):
        # the 2-D near field of the near/far split (as _near3_kernel): ys [n, 2] the points in cell order, cid [n] their
        # cells, order [n] their rows, start [cells + 1]. The 5 x 5 cells around a point are 5 contiguous runs of 5 cells.
        # Adds to out [4, n] (rows in the original order) the sums over pairs closer than r1 of k (1 - S), k^2 (1 - S)
        # and k^2 (1 - S) y_j; Zp += sum of the first.
        pid = tl.program_id(0)
        i = pid * BI + tl.arange(0, BI)
        mi = i < n
        yi0 = tl.load(ys + 2 * i, mask=mi, other=0.0)
        yi1 = tl.load(ys + 2 * i + 1, mask=mi, other=0.0)
        c = tl.load(cid + i, mask=mi, other=0)
        z = tl.zeros([BI], dtype=tl.float32); s1 = tl.zeros([BI], dtype=tl.float32)
        s2 = tl.zeros([BI], dtype=tl.float32); s3 = tl.zeros([BI], dtype=tl.float32)
        for dx in tl.static_range(5):
            cc = c + (dx - 2) * SZ
            rs = tl.load(start + cc - 2, mask=mi, other=0)
            re = tl.load(start + cc + 3, mask=mi, other=0)
            longest = tl.max(re - rs, 0)
            for s in range(0, longest, BJ):
                j = rs[:, None] + s + tl.arange(0, BJ)[None, :]
                mj = j < re[:, None]
                yj0 = tl.load(ys + 2 * j, mask=mj, other=0.0)
                yj1 = tl.load(ys + 2 * j + 1, mask=mj, other=0.0)
                d0 = yi0[:, None] - yj0; d1 = yi1[:, None] - yj1
                r2 = d0 * d0 + d1 * d1
                k = 1.0 / (1.0 + r2)
                u = tl.minimum(tl.maximum((r2 - r0sq) * idr, 0.0), 1.0)
                kw = k * (1.0 - u * u * u * (u * (6.0 * u - 15.0) + 10.0))
                kw = tl.where(mj & (r2 < r1sq) & (j != i[:, None]), kw, 0.0)
                kk = kw * k
                z += tl.sum(kw, 1); s1 += tl.sum(kk, 1)
                s2 += tl.sum(kk * yj0, 1); s3 += tl.sum(kk * yj1, 1)
        o = tl.load(order + i, mask=mi, other=0)
        tl.store(out + o, tl.load(out + o, mask=mi, other=0.0) + z, mask=mi)
        tl.store(out + n + o, tl.load(out + n + o, mask=mi, other=0.0) + s1, mask=mi)
        tl.store(out + 2 * n + o, tl.load(out + 2 * n + o, mask=mi, other=0.0) + s2, mask=mi)
        tl.store(out + 3 * n + o, tl.load(out + 3 * n + o, mask=mi, other=0.0) + s3, mask=mi)
        tl.atomic_add(Zp, tl.sum(tl.where(mi, z, 0.0), 0))


def _smoothstep(d2, r0, r1):
    """0 below r0, 1 above r1, quintic in d^2 between (the near/far split weight, as the CPU engine's p3m_S)."""
    t = ((d2 - r0 * r0) / (r1 * r1 - r0 * r0)).clamp(0.0, 1.0)
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


class FFTRepulsionQuad:
    """FFT t-SNE repulsion (Cauchy kernel) with quadratic spreading / interpolation (anchormap CPU engine's
    estimator on the GPU). call_planned(y, lo0, lo1, extent) -> (Z [1] device tensor, out [4, n]).

    The grid has at most max_n nodes per axis (half of them padding): on a map wider than about cell * max_n / 2 its
    cell is larger than `cell` and approaches the kernel's width (1 map unit). `split=(a, b)` (in grid cells) keeps
    the sums accurate then, as in FFTRepulsionQuad3D: the grid carries the kernels times the smoothstep S from a to b
    cells, and kernels times (1 - S) are summed exactly over the pairs closer than b cells. It is used only when the
    cell is larger than `cell`; maps the grid resolves are computed as without it."""

    def __init__(self, cell=0.75, max_n=2048, split=None):
        self.cell, self.max_n = cell, max_n
        self.split = None if split is None else (float(split[0]), float(split[1]))
        self._kern = {}
        self._n_grow = 0

    def _kernels(self, N, h, dev, split=False):
        """(spectrum of k, spectrum of k^2, k at the node offsets (0,0) (0,1) (0,2) (1,1) (1,2) (2,2) for the self term)."""
        key = (N, round(h, 9), split)
        if key not in self._kern:
            if len(self._kern) > 16:
                self._kern.clear()
            off = torch.arange(N, device=dev)
            off = torch.where(off <= N // 2, off, off - N).double() * h
            o2 = off * off
            ks = [1.0 / (1.0 + d2 * h * h) for d2 in (0, 1, 4, 2, 5, 8)]
            if split:
                r2 = o2[:, None] + o2[None, :]
                far = _smoothstep(r2, self.split[0] * h, self.split[1] * h)
                w1 = (far / (1.0 + r2)).float()
                w2 = (far / (1.0 + r2) ** 2).float()
                ks = [k_ * float(_smoothstep(torch.tensor(d2 * h * h, dtype=torch.float64), self.split[0] * h, self.split[1] * h))
                      for k_, d2 in zip(ks, (0, 1, 4, 2, 5, 8))]
            else:
                w1 = (1.0 / (1.0 + (o2[:, None] + o2[None, :]))).float()   # two transforms, float32 after the division
                w2 = w1 * w1
            K = torch.fft.rfft2(torch.stack([w1, w2]))
            self._kern[key] = (K[0], K[1], ks)
        return self._kern[key]

    def grid(self, extent):
        """(nodes per axis N, cells that hold points G, cell h, split in use) for a box of this extent."""
        need = 2 * (min(self.max_n // 2 - 3, max(30, int(extent / self.cell) + 2)) + 3)
        ladder = _COARSE_N
        N = next(v for v in ladder if v >= need) if need <= ladder[-1] else ladder[-1]
        N = max(min(N, self.max_n), self._n_grow); self._n_grow = N          # grow-only (cuFFT plans per size)
        G = N // 2 - 2
        h_need = extent / (G - 3)
        rung = math.ceil(math.log(h_need / 1e-4) / math.log(1.05))
        h = 1e-4 * 1.05 ** rung                                    # >= h_need: the grid still covers the box
        # the split only when the grid is coarser than asked for (a grid at `cell` is accurate without the near field)
        return N, G, h, self.split is not None and h > 1.06 * self.cell

    def near(self, y, lo0, lo1, extent, h, out, Z):
        """Adds the near field (pairs closer than split[1] cells) to out and Z."""
        n = y.shape[0]
        r0, r1 = self.split[0] * h, self.split[1] * h
        cs = 0.5 * r1                                   # list cells of r1 / 2: the pairs of a point lie in 5 x 5 cells
        nc = int(extent / cs) + 2
        SZ = nc + 4                                     # two empty cells on every side: no bounds tests in the kernel
        ci = ((y - torch.tensor([lo0, lo1], device=y.device, dtype=y.dtype)) / cs).floor().clamp_(0, nc - 1).to(torch.int64) + 2
        cid = ci[:, 0] * SZ + ci[:, 1]
        cid, order = torch.sort(cid)
        start = torch.zeros(SZ * SZ + 1, dtype=torch.int32, device=y.device)
        start[1:] = torch.cumsum(torch.bincount(cid, minlength=SZ * SZ), 0)
        ys = y[order].contiguous()
        BI = 32
        _near2_kernel[((n + BI - 1) // BI,)](ys, cid.to(torch.int32), order.to(torch.int32), start, out, Z, n, SZ,
                                              r0 * r0, 1.0 / (r1 * r1 - r0 * r0), r1 * r1, BI=BI, BJ=32, num_warps=4)

    def call_planned(self, y, lo0, lo1, extent):
        n = y.shape[0]
        N, G, h, split = self.grid(extent)
        L0, L1 = lo0 - h, lo1 - h
        f1, f2, ks = self._kernels(N, h, y.device, split)
        y = y.contiguous()
        grid = torch.zeros(3, N * N, device=y.device)
        BLOCK = 256
        nb = (n + BLOCK - 1) // BLOCK
        _spread3_kernel[(nb,)](y, grid, n, L0, L1, 1.0 / h, float(G), N, BLOCK=BLOCK)
        F = torch.fft.rfft2(grid.view(3, N, N))
        T = torch.empty(4, N, N // 2 + 1, dtype=F.dtype, device=y.device)
        torch.mul(F[0], f1, out=T[0]); torch.mul(F, f2, out=T[1:])
        phi = torch.fft.irfft2(T, s=(N, N))
        out = torch.empty(4, n, device=y.device)
        Z = torch.zeros(1, device=y.device)
        _interp3_kernel[(nb,)](y, phi, out, Z, n, L0, L1, 1.0 / h, float(G), N, *ks, BLOCK=BLOCK)
        if split:
            del phi
            self.near(y, lo0, lo1, extent, h, out, Z)
        return Z, out


# ---- 3-D FFT repulsion (quadratic Lagrange spreading / interpolation on 3 x 3 x 3 nodes), as FFTRepulsionQuad ----
if HAVE_TRITON:
    @fast
    @triton.jit
    def _spread3d_kernel(y, grid, n, lo0, lo1, lo2, inv_h, G, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        i = pid * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        y0 = tl.load(y + 3 * i, mask=m, other=0.0)
        y1 = tl.load(y + 3 * i + 1, mask=m, other=0.0)
        y2 = tl.load(y + 3 * i + 2, mask=m, other=0.0)
        g0 = (y0 - lo0) * inv_h; g1 = (y1 - lo1) * inv_h; g2 = (y2 - lo2) * inv_h
        c0 = tl.minimum(tl.maximum(tl.floor(g0 + 0.5), 1.0), G - 2.0)
        c1 = tl.minimum(tl.maximum(tl.floor(g1 + 0.5), 1.0), G - 2.0)
        c2 = tl.minimum(tl.maximum(tl.floor(g2 + 0.5), 1.0), G - 2.0)
        t0 = g0 - c0; t1 = g1 - c1; t2 = g2 - c2
        NN = N * N
        base = (c0.to(tl.int32) - 1) * NN + (c1.to(tl.int32) - 1) * N + (c2.to(tl.int32) - 1)
        NNN = NN * N
        for aa in tl.static_range(3):
            wx = _lag3_w(t0, aa)
            for bb in tl.static_range(3):
                wxy = wx * _lag3_w(t1, bb)
                for cc in tl.static_range(3):
                    wt = wxy * _lag3_w(t2, cc)
                    k = base + aa * NN + bb * N + cc
                    tl.atomic_add(grid + k, wt, mask=m)
                    tl.atomic_add(grid + NNN + k, wt * y0, mask=m)
                    tl.atomic_add(grid + 2 * NNN + k, wt * y1, mask=m)
                    tl.atomic_add(grid + 3 * NNN + k, wt * y2, mask=m)

    @fast
    @triton.jit
    def _interp3d_kernel(y, phi, out, Zp, n, lo0, lo1, lo2, inv_h, ks, G, N, BLOCK: tl.constexpr):
        # out [5, n]: interpolated (w rho, w2 rho, w2 rho y0, w2 rho y1, w2 rho y2); Zp += sum_i (out0_i - self_i)
        pid = tl.program_id(0)
        i = pid * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        y0 = tl.load(y + 3 * i, mask=m, other=0.0)
        y1 = tl.load(y + 3 * i + 1, mask=m, other=0.0)
        y2 = tl.load(y + 3 * i + 2, mask=m, other=0.0)
        g0 = (y0 - lo0) * inv_h; g1 = (y1 - lo1) * inv_h; g2 = (y2 - lo2) * inv_h
        c0 = tl.minimum(tl.maximum(tl.floor(g0 + 0.5), 1.0), G - 2.0)
        c1 = tl.minimum(tl.maximum(tl.floor(g1 + 0.5), 1.0), G - 2.0)
        c2 = tl.minimum(tl.maximum(tl.floor(g2 + 0.5), 1.0), G - 2.0)
        t0 = g0 - c0; t1 = g1 - c1; t2 = g2 - c2
        NN = N * N
        NNN = NN * N
        base = (c0.to(tl.int32) - 1) * NN + (c1.to(tl.int32) - 1) * N + (c2.to(tl.int32) - 1)
        a0 = tl.zeros([BLOCK], dtype=tl.float32); a1 = tl.zeros([BLOCK], dtype=tl.float32)
        a2 = tl.zeros([BLOCK], dtype=tl.float32); a3 = tl.zeros([BLOCK], dtype=tl.float32)
        a4 = tl.zeros([BLOCK], dtype=tl.float32)
        for aa in tl.static_range(3):
            wx = _lag3_w(t0, aa)
            for bb in tl.static_range(3):
                wxy = wx * _lag3_w(t1, bb)
                for cc in tl.static_range(3):
                    wt = wxy * _lag3_w(t2, cc)
                    k = base + aa * NN + bb * N + cc
                    a0 += wt * tl.load(phi + k, mask=m, other=0.0)
                    a1 += wt * tl.load(phi + NNN + k, mask=m, other=0.0)
                    a2 += wt * tl.load(phi + 2 * NNN + k, mask=m, other=0.0)
                    a3 += wt * tl.load(phi + 3 * NNN + k, mask=m, other=0.0)
                    a4 += wt * tl.load(phi + 4 * NNN + k, mask=m, other=0.0)
        tl.store(out + i, a0, mask=m)
        tl.store(out + n + i, a1, mask=m)
        tl.store(out + 2 * n + i, a2, mask=m)
        tl.store(out + 3 * n + i, a3, mask=m)
        tl.store(out + 4 * n + i, a4, mask=m)
        # self term: sum over node pairs of w_p w_q k(|p - q| h); per axis S[d] = sum of weight products at offset d;
        # ks [27]: the grid kernel at node offsets (a, b, c), a, b, c in 0..2
        wx0 = _lag3_w(t0, 0); wx1 = _lag3_w(t0, 1); wx2 = _lag3_w(t0, 2)
        wy0 = _lag3_w(t1, 0); wy1 = _lag3_w(t1, 1); wy2 = _lag3_w(t1, 2)
        wz0 = _lag3_w(t2, 0); wz1 = _lag3_w(t2, 1); wz2 = _lag3_w(t2, 2)
        sx0 = wx0 * wx0 + wx1 * wx1 + wx2 * wx2; sx1 = 2.0 * (wx0 * wx1 + wx1 * wx2); sx2 = 2.0 * wx0 * wx2
        sy0 = wy0 * wy0 + wy1 * wy1 + wy2 * wy2; sy1 = 2.0 * (wy0 * wy1 + wy1 * wy2); sy2 = 2.0 * wy0 * wy2
        sz0 = wz0 * wz0 + wz1 * wz1 + wz2 * wz2; sz1 = 2.0 * (wz0 * wz1 + wz1 * wz2); sz2 = 2.0 * wz0 * wz2
        s = tl.zeros([BLOCK], dtype=tl.float32)
        for aa in tl.static_range(3):
            sx = sx0 if aa == 0 else (sx1 if aa == 1 else sx2)
            for bb in tl.static_range(3):
                sy = sy0 if bb == 0 else (sy1 if bb == 1 else sy2)
                for cc in tl.static_range(3):
                    sz = sz0 if cc == 0 else (sz1 if cc == 1 else sz2)
                    s += sx * sy * sz * tl.load(ks + (aa * 9 + bb * 3 + cc))
        tl.atomic_add(Zp, tl.sum(tl.where(m, a0 - s, 0.0), 0))


_COARSE_N3 = sorted({b * 2 ** a for a in range(4, 10) for b in (2, 3) if 32 <= b * 2 ** a <= 512})


# ---- near field of the 3-D near/far split: exact pairs within r1 over a cell list (cells of r1 / 2) ----
if HAVE_TRITON:
    @fast
    @triton.jit
    def _near3_kernel(ys, cid, order, start, out, Zp, n, SY, SZ, r0sq, idr, r1sq, BI: tl.constexpr, BJ: tl.constexpr):
        # ys [n, 3]: the points in cell order; cid [n]: their cells; order [n]: their rows; start [cells + 1]: first
        # point of every cell. The 5 x 5 x 5 cells around a point are 25 contiguous runs of 5 cells (last axis).
        # Adds to out [5, n] (rows in the original order) the sums over pairs closer than r1 of k (1 - S), k^2 (1 - S)
        # and k^2 (1 - S) y_j, k = 1 / (1 + d^2), S the smoothstep in d^2 from r0 to r1; Zp += sum of the first.
        pid = tl.program_id(0)
        i = pid * BI + tl.arange(0, BI)
        mi = i < n
        yi0 = tl.load(ys + 3 * i, mask=mi, other=0.0)
        yi1 = tl.load(ys + 3 * i + 1, mask=mi, other=0.0)
        yi2 = tl.load(ys + 3 * i + 2, mask=mi, other=0.0)
        c = tl.load(cid + i, mask=mi, other=0)
        z = tl.zeros([BI], dtype=tl.float32); s1 = tl.zeros([BI], dtype=tl.float32)
        s2 = tl.zeros([BI], dtype=tl.float32); s3 = tl.zeros([BI], dtype=tl.float32); s4 = tl.zeros([BI], dtype=tl.float32)
        for dx in tl.static_range(5):
            for dy in tl.static_range(5):
                cc = c + (dx - 2) * SY + (dy - 2) * SZ
                rs = tl.load(start + cc - 2, mask=mi, other=0)
                re = tl.load(start + cc + 3, mask=mi, other=0)
                longest = tl.max(re - rs, 0)
                for s in range(0, longest, BJ):
                    j = rs[:, None] + s + tl.arange(0, BJ)[None, :]
                    mj = j < re[:, None]
                    yj0 = tl.load(ys + 3 * j, mask=mj, other=0.0)
                    yj1 = tl.load(ys + 3 * j + 1, mask=mj, other=0.0)
                    yj2 = tl.load(ys + 3 * j + 2, mask=mj, other=0.0)
                    d0 = yi0[:, None] - yj0; d1 = yi1[:, None] - yj1; d2 = yi2[:, None] - yj2
                    r2 = d0 * d0 + d1 * d1 + d2 * d2
                    k = 1.0 / (1.0 + r2)
                    u = tl.minimum(tl.maximum((r2 - r0sq) * idr, 0.0), 1.0)
                    kw = k * (1.0 - u * u * u * (u * (6.0 * u - 15.0) + 10.0))
                    kw = tl.where(mj & (r2 < r1sq) & (j != i[:, None]), kw, 0.0)
                    kk = kw * k
                    z += tl.sum(kw, 1); s1 += tl.sum(kk, 1)
                    s2 += tl.sum(kk * yj0, 1); s3 += tl.sum(kk * yj1, 1); s4 += tl.sum(kk * yj2, 1)
        o = tl.load(order + i, mask=mi, other=0)
        tl.store(out + o, tl.load(out + o, mask=mi, other=0.0) + z, mask=mi)
        tl.store(out + n + o, tl.load(out + n + o, mask=mi, other=0.0) + s1, mask=mi)
        tl.store(out + 2 * n + o, tl.load(out + 2 * n + o, mask=mi, other=0.0) + s2, mask=mi)
        tl.store(out + 3 * n + o, tl.load(out + 3 * n + o, mask=mi, other=0.0) + s3, mask=mi)
        tl.store(out + 4 * n + o, tl.load(out + 4 * n + o, mask=mi, other=0.0) + s4, mask=mi)
        tl.atomic_add(Zp, tl.sum(tl.where(mi, z, 0.0), 0))


class FFTRepulsionQuad3D:
    """3-D FFT t-SNE repulsion (Cauchy kernel), quadratic spreading / interpolation. call_planned(y, lo, extent) ->
    (Z [1] device tensor, out [5, n]): out = (w rho, w2 rho, w2 rho y0, w2 rho y1, w2 rho y2) at each point.

    The grid has at most max_n nodes per axis (half of them padding), so on a map wider than about max_n / 2 cells
    its cell is larger than `cell` and can exceed the kernel's width (1 map unit); the grid alone then cannot
    resolve the repulsion between map neighbours. `split=(a, b)` (in grid cells) makes the sums accurate then (it is
    used whenever the cell is larger than `cell`): the grid carries the kernels times S, S the smoothstep from a to b cells (smooth at the grid's scale), and
    the rest, kernels times (1 - S), is summed exactly over the pairs closer than b cells (cell list)."""

    def __init__(self, cell=0.75, max_n=256, split=None):
        self.cell, self.max_n = cell, max_n
        self.split = None if split is None else (float(split[0]), float(split[1]))
        self._kern = {}
        self._n_grow = 0

    def _kernels(self, N, h, dev, split=False):
        key = (N, round(h, 9), split)
        if key not in self._kern:
            if len(self._kern) > 8:
                self._kern.clear()
            off = torch.arange(N, device=dev)
            off = torch.where(off <= N // 2, off, off - N).double() * h
            r2 = off[:, None, None] ** 2 + off[None, :, None] ** 2 + off[None, None, :] ** 2
            w1 = 1.0 / (1.0 + r2)
            a = torch.arange(3, device=dev).double() * h
            s2 = (a[:, None, None] ** 2 + a[None, :, None] ** 2 + a[None, None, :] ** 2).reshape(-1)
            ks = 1.0 / (1.0 + s2)                       # the grid kernel at the node offsets of the self term
            if split:
                w1 = w1 * _smoothstep(r2, self.split[0] * h, self.split[1] * h)
                ks = ks * _smoothstep(s2, self.split[0] * h, self.split[1] * h)
                w2 = w1 / (1.0 + r2)
            else:
                w2 = w1 * w1
            self._kern[key] = (torch.fft.rfftn(w1.float(), dim=(-3, -2, -1)),
                               torch.fft.rfftn(w2.float(), dim=(-3, -2, -1)), ks.float().contiguous())
            del r2, w1, w2
        return self._kern[key]

    def grid(self, extent):
        """(nodes per axis N, cells that hold points G, cell h) for a box of this extent."""
        need = 2 * (min(self.max_n // 2 - 3, max(16, int(extent / self.cell) + 2)) + 3)
        ladder = _COARSE_N3
        N = next(v for v in ladder if v >= need) if need <= ladder[-1] else ladder[-1]
        N = max(min(N, self.max_n), self._n_grow); self._n_grow = N
        G = N // 2 - 2
        h_need = extent / (G - 3)
        rung = math.ceil(math.log(h_need / 1e-4) / math.log(1.05))
        return N, G, 1e-4 * 1.05 ** rung

    def call_planned(self, y, lo, extent):
        n = y.shape[0]
        N, G, h = self.grid(extent)
        L0, L1, L2 = lo[0] - h, lo[1] - h, lo[2] - h
        # the split only when the grid is coarser than asked for: a grid at `cell` is accurate without the near field
        split = self.split is not None and h > 1.06 * self.cell
        f1, f2, ks = self._kernels(N, h, y.device, split)
        y = y.contiguous()
        grid = torch.zeros(4, N * N * N, device=y.device)
        BLOCK = 256
        nb = (n + BLOCK - 1) // BLOCK
        _spread3d_kernel[(nb,)](y, grid, n, L0, L1, L2, 1.0 / h, float(G), N, BLOCK=BLOCK)
        F = torch.fft.rfftn(grid.view(4, N, N, N), dim=(-3, -2, -1))
        del grid
        T = torch.empty(5, N, N, N // 2 + 1, dtype=F.dtype, device=y.device)
        torch.mul(F[0], f1, out=T[0]); torch.mul(F, f2, out=T[1:])
        del F
        phi = torch.fft.irfftn(T, s=(N, N, N), dim=(-3, -2, -1))
        del T
        out = torch.empty(5, n, device=y.device)
        Z = torch.zeros(1, device=y.device)
        _interp3d_kernel[(nb,)](y, phi, out, Z, n, L0, L1, L2, 1.0 / h, ks, float(G), N, BLOCK=BLOCK)
        if split:
            del phi
            self.near(y, lo, extent, h, out, Z)
        return Z, out

    def near(self, y, lo, extent, h, out, Z):
        """Adds the near field (pairs closer than split[1] cells) to out and Z."""
        n = y.shape[0]
        r0, r1 = self.split[0] * h, self.split[1] * h
        cs = 0.5 * r1                                   # list cells of r1 / 2: the pairs of a point lie in 5 x 5 x 5 cells
        nc = int(extent / cs) + 2
        SZ = nc + 4; SY = SZ * SZ                       # two empty cells on every side: no bounds tests in the kernel
        ci = ((y - torch.tensor(lo, device=y.device, dtype=y.dtype)) / cs).floor().clamp_(0, nc - 1).to(torch.int64) + 2
        cid = (ci[:, 0] * SZ + ci[:, 1]) * SZ + ci[:, 2]
        cid, order = torch.sort(cid)
        start = torch.zeros(SZ * SY + 1, dtype=torch.int32, device=y.device)
        start[1:] = torch.cumsum(torch.bincount(cid, minlength=SZ * SY), 0)
        ys = y[order].contiguous()
        BI = 32
        _near3_kernel[((n + BI - 1) // BI,)](ys, cid.to(torch.int32), order.to(torch.int32), start, out, Z, n, SY, SZ,
                                              r0 * r0, 1.0 / (r1 * r1 - r0 * r0), r1 * r1, BI=BI, BJ=32, num_warps=4)


def exact_repulsion_ref(y, chunk=4096):
    """Exact t-SNE repulsion in any dimension (tests): (Z, rep [n, d]) with rep_i = sum_j w_ij^2 (y_i - y_j) / Z."""
    n = y.shape[0]
    Z = torch.zeros((), dtype=torch.float64, device=y.device); rep = torch.zeros_like(y, dtype=torch.float64)
    for s in range(0, n, chunk):
        d = y[s:s + chunk, None, :].double() - y[None, :, :].double()
        w = 1.0 / (1.0 + (d * d).sum(-1))
        idx = torch.arange(s, min(n, s + chunk), device=y.device)
        w[idx - s, idx] = 0.0
        Z += w.sum(); rep[s:s + chunk] = ((w * w)[:, :, None] * d).sum(1)
    return Z, rep / Z


# ---- exact 3-D repulsion for small n (all pairs, tiled in registers); same output layout as FFTRepulsionQuad3D ----
if HAVE_TRITON:
    @fast
    @triton.jit
    def _exact3_kernel(y, out, Zp, n, BI: tl.constexpr, BJ: tl.constexpr):
        pid = tl.program_id(0)
        i = pid * BI + tl.arange(0, BI)
        mi = i < n
        yi0 = tl.load(y + 3 * i, mask=mi, other=0.0)
        yi1 = tl.load(y + 3 * i + 1, mask=mi, other=0.0)
        yi2 = tl.load(y + 3 * i + 2, mask=mi, other=0.0)
        z = tl.zeros([BI], dtype=tl.float32); s1 = tl.zeros([BI], dtype=tl.float32)
        s2 = tl.zeros([BI], dtype=tl.float32); s3 = tl.zeros([BI], dtype=tl.float32); s4 = tl.zeros([BI], dtype=tl.float32)
        for s in range(0, n, BJ):
            j = s + tl.arange(0, BJ)
            mj = j < n
            yj0 = tl.load(y + 3 * j, mask=mj, other=0.0)
            yj1 = tl.load(y + 3 * j + 1, mask=mj, other=0.0)
            yj2 = tl.load(y + 3 * j + 2, mask=mj, other=0.0)
            d0 = yi0[:, None] - yj0[None, :]; d1 = yi1[:, None] - yj1[None, :]; d2 = yi2[:, None] - yj2[None, :]
            k = 1.0 / (1.0 + d0 * d0 + d1 * d1 + d2 * d2)
            k = tl.where(mj[None, :] & (i[:, None] != j[None, :]), k, 0.0)
            k2 = k * k
            z += tl.sum(k, 1); s1 += tl.sum(k2, 1)
            s2 += tl.sum(k2 * yj0[None, :], 1); s3 += tl.sum(k2 * yj1[None, :], 1); s4 += tl.sum(k2 * yj2[None, :], 1)
        tl.store(out + i, z, mask=mi); tl.store(out + n + i, s1, mask=mi)
        tl.store(out + 2 * n + i, s2, mask=mi); tl.store(out + 3 * n + i, s3, mask=mi); tl.store(out + 4 * n + i, s4, mask=mi)
        tl.atomic_add(Zp, tl.sum(tl.where(mi, z, 0.0), 0))


class ExactRepulsion3D:
    """Exact 3-D t-SNE repulsion: call_planned(y, lo, extent) -> (Z [1], out [5, n]) as FFTRepulsionQuad3D."""

    def call_planned(self, y, lo=None, extent=None):
        y = y.contiguous(); n = y.shape[0]
        out = torch.empty(5, n, device=y.device); Z = torch.zeros(1, device=y.device)
        BI = 64
        _exact3_kernel[((n + BI - 1) // BI,)](y, out, Z, n, BI=BI, BJ=64, num_warps=4)
        return Z, out


# ---- graph-capturable variants (the CUDA-graph main loop): plan scalars read from a device tensor, so a CUDA graph
# captured once per grid size stays valid when the box moves. prm = [lo0, lo1, inv_h, k00, k01, k02, k11, k12, k22].
if HAVE_TRITON:
    @fast
    @triton.jit
    def _spread3p_kernel(y, grid, n, prm, G, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        i = pid * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        lo0 = tl.load(prm); lo1 = tl.load(prm + 1); inv_h = tl.load(prm + 2)
        y0 = tl.load(y + 2 * i, mask=m, other=0.0)
        y1 = tl.load(y + 2 * i + 1, mask=m, other=0.0)
        g0 = (y0 - lo0) * inv_h
        g1 = (y1 - lo1) * inv_h
        c0 = tl.minimum(tl.maximum(tl.floor(g0 + 0.5), 1.0), G - 2.0)
        c1 = tl.minimum(tl.maximum(tl.floor(g1 + 0.5), 1.0), G - 2.0)
        t0 = g0 - c0; t1 = g1 - c1
        base = (c0.to(tl.int32) - 1) * N + (c1.to(tl.int32) - 1)
        NN = N * N
        for aa in tl.static_range(3):
            wx = _lag3_w(t0, aa)
            for cc in tl.static_range(3):
                wt = wx * _lag3_w(t1, cc)
                k = base + aa * N + cc
                tl.atomic_add(grid + k, wt, mask=m)
                tl.atomic_add(grid + NN + k, wt * y0, mask=m)
                tl.atomic_add(grid + 2 * NN + k, wt * y1, mask=m)

    @fast
    @triton.jit
    def _interp3pz_kernel(y, phi, out, Zp, n, prm, G, N, BLOCK: tl.constexpr):
        # phi [3, N, N] = (w2 rho, w2 rho y0, w2 rho y1) -> out[1:4] (sum k^2, sum k^2 y_j0, sum k^2 y_j1); Zp += -sum of
        # the self terms (Z itself comes from Parseval's identity, see RepulsionDev)
        pid = tl.program_id(0)
        i = pid * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        lo0 = tl.load(prm); lo1 = tl.load(prm + 1); inv_h = tl.load(prm + 2)
        k00 = tl.load(prm + 3); k01 = tl.load(prm + 4); k02 = tl.load(prm + 5)
        k11 = tl.load(prm + 6); k12 = tl.load(prm + 7); k22 = tl.load(prm + 8)
        y0 = tl.load(y + 2 * i, mask=m, other=0.0)
        y1 = tl.load(y + 2 * i + 1, mask=m, other=0.0)
        g0 = (y0 - lo0) * inv_h
        g1 = (y1 - lo1) * inv_h
        c0 = tl.minimum(tl.maximum(tl.floor(g0 + 0.5), 1.0), G - 2.0)
        c1 = tl.minimum(tl.maximum(tl.floor(g1 + 0.5), 1.0), G - 2.0)
        t0 = g0 - c0; t1 = g1 - c1
        base = (c0.to(tl.int32) - 1) * N + (c1.to(tl.int32) - 1)
        NN = N * N
        wx0 = _lag3_w(t0, 0); wx1 = _lag3_w(t0, 1); wx2 = _lag3_w(t0, 2)
        wy0 = _lag3_w(t1, 0); wy1 = _lag3_w(t1, 1); wy2 = _lag3_w(t1, 2)
        a1 = tl.zeros([BLOCK], dtype=tl.float32); a2 = tl.zeros([BLOCK], dtype=tl.float32)
        a3 = tl.zeros([BLOCK], dtype=tl.float32)
        for aa in tl.static_range(3):
            wx = wx0 if aa == 0 else (wx1 if aa == 1 else wx2)
            for cc in tl.static_range(3):
                wt = wx * (wy0 if cc == 0 else (wy1 if cc == 1 else wy2))
                k = base + aa * N + cc
                a1 += wt * tl.load(phi + k, mask=m, other=0.0)
                a2 += wt * tl.load(phi + NN + k, mask=m, other=0.0)
                a3 += wt * tl.load(phi + 2 * NN + k, mask=m, other=0.0)
        tl.store(out + n + i, a1, mask=m)
        tl.store(out + 2 * n + i, a2, mask=m)
        tl.store(out + 3 * n + i, a3, mask=m)
        sx0 = wx0 * wx0 + wx1 * wx1 + wx2 * wx2; sx1 = 2.0 * (wx0 * wx1 + wx1 * wx2); sx2 = 2.0 * wx0 * wx2
        sy0 = wy0 * wy0 + wy1 * wy1 + wy2 * wy2; sy1 = 2.0 * (wy0 * wy1 + wy1 * wy2); sy2 = 2.0 * wy0 * wy2
        s = (sx0 * sy0 * k00 + (sx0 * sy1 + sx1 * sy0) * k01 + (sx0 * sy2 + sx2 * sy0) * k02 + sx1 * sy1 * k11
             + (sx1 * sy2 + sx2 * sy1) * k12 + sx2 * sy2 * k22)
        tl.atomic_add(Zp, -tl.sum(tl.where(m, s, 0.0), 0))

    @fast
    @triton.jit
    def _exact4_kernel(y, out, Zp, n, BI: tl.constexpr, BJ: tl.constexpr):
        # exact Cauchy sums in the FFT path's layout: out [4, n] = (sum k, sum k^2, sum k^2 y_j0, sum k^2 y_j1), Z += sum k
        pid = tl.program_id(0)
        i = pid * BI + tl.arange(0, BI)
        mi = i < n
        yi0 = tl.load(y + 2 * i, mask=mi, other=0.0)
        yi1 = tl.load(y + 2 * i + 1, mask=mi, other=0.0)
        z = tl.zeros([BI], dtype=tl.float32); w2 = tl.zeros([BI], dtype=tl.float32)
        b0 = tl.zeros([BI], dtype=tl.float32); b1 = tl.zeros([BI], dtype=tl.float32)
        for s in range(0, n, BJ):
            j = s + tl.arange(0, BJ)
            mj = j < n
            yj0 = tl.load(y + 2 * j, mask=mj, other=0.0)
            yj1 = tl.load(y + 2 * j + 1, mask=mj, other=0.0)
            d0 = yi0[:, None] - yj0[None, :]
            d1 = yi1[:, None] - yj1[None, :]
            k = 1.0 / (1.0 + d0 * d0 + d1 * d1)
            k = tl.where(mj[None, :] & (i[:, None] != j[None, :]), k, 0.0)
            k2 = k * k
            z += tl.sum(k, 1); w2 += tl.sum(k2, 1)
            b0 += tl.sum(k2 * yj0[None, :], 1); b1 += tl.sum(k2 * yj1[None, :], 1)
        tl.store(out + i, z, mask=mi)
        tl.store(out + n + i, w2, mask=mi)
        tl.store(out + 2 * n + i, b0, mask=mi)
        tl.store(out + 3 * n + i, b1, mask=mi)
        tl.atomic_add(Zp, tl.sum(tl.where(mi, z, 0.0), 0))


class RepulsionDev:
    """FFTRepulsionQuad with its plan on the device (CUDA-graph friendly). plan(lo0, lo1, extent) on the host picks the
    grid size N (grow-only, as FFTRepulsionQuad) and writes the box and kernel spectra into static per-N buffers;
    __call__(y) -> (Z [1], out [4, n]) uses only those buffers (out[0] is not filled: the step does not read it).
    exact=True: all pairs (no plan)."""

    def __init__(self, quad, n, dev, exact=False):
        self.q, self.n, self.dev, self.exact = quad, n, dev, exact
        self.wcol = {}
        self.prm, self.spec, self.h = {}, {}, {}
        self.N = None; self.split = None

    def plan(self, lo0, lo1, extent):
        q = self.q
        N, G, h, split = q.grid(extent)
        f1, f2, ks = q._kernels(N, h, self.dev, split)
        vals = torch.tensor([lo0 - h, lo1 - h, 1.0 / h, *ks], dtype=torch.float32)
        if N not in self.prm:
            self.prm[N] = torch.empty(9, device=self.dev)
        self.prm[N].copy_(vals)
        if self.h.get(N) != (h, split):
            if N not in self.spec:
                self.spec[N] = (f1.clone(), f2.clone())
            else:
                self.spec[N][0].copy_(f1); self.spec[N][1].copy_(f2)
            self.h[N] = (h, split)
        self.N = N
        # a grid coarser than asked for (very wide maps): the near field of the split is added after the graph (near)
        self.split = (lo0, lo1, extent, h) if split else None
        return N

    def near(self, y, Z, out):
        """The near field of the split, added to Z and out in place (outside the CUDA graph: its cell list is rebuilt
        from the positions on every call). Nothing to do on a grid that resolves the map."""
        if self.split is not None:
            self.q.near(y, *self.split, out, Z)

    def __call__(self, y):
        n = self.n
        BLOCK = 256; nb = (n + BLOCK - 1) // BLOCK
        Z = torch.zeros(1, device=self.dev)
        out = torch.empty(4, n, device=self.dev)
        if self.exact:
            BI = 4          # tuned on an RTX 5070 Ti: 4 x 256 tiles, one warp (3-8x faster than 64 x 128 for n >= 1000)
            _exact4_kernel[((n + BI - 1) // BI,)](y, out, Z, n, BI=BI, BJ=256, num_warps=1)
            return Z, out
        N = self.N; G = N // 2 - 2
        f1, f2 = self.spec[N]; prm = self.prm[N]
        grid = torch.zeros(3, N * N, device=self.dev)
        _spread3p_kernel[(nb,)](y, grid, n, prm, float(G), N, BLOCK=BLOCK)
        F = torch.fft.rfft2(grid.view(3, N, N))
        # Z without channel 0's inverse FFT: sum_i interp(phi0)_i = <grid0, phi0> = sum_k |F0|^2 K1 / N^2
        # (spreading and interpolation use the same weights); rfft half-spectrum columns 1..N/2-1 count twice
        if N not in self.wcol:
            wc = torch.full((N // 2 + 1,), 2.0, dtype=torch.float64, device=self.dev); wc[0] = 1.0; wc[-1] = 1.0
            self.wcol[N] = wc
        zr = ((F[0].real.double() ** 2 + F[0].imag.double() ** 2) * f1.real.double() * self.wcol[N]).sum() / (N * N)
        T = torch.mul(F, f2)
        phi = torch.fft.irfft2(T, s=(N, N))
        _interp3pz_kernel[(nb,)](y, phi, out, Z, n, prm, float(G), N, BLOCK=BLOCK)
        Z = Z + zr.float()
        return Z, out
