"""Faster setup pieces for anchor.cpu (same results as the reference functions, or exact versions of approximations).

symmetric_edges_mean  CSR symmetrisation P_ij = (w_ij + w_ji) / 2 by counting sort + per-row sorts (O(nk) instead of a
                      global argsort of 2nk keys); identical output to cpu.symmetric_edges(..., 'mean').
pca_eigh              exact PCA through the D x D covariance (one BLAS syrk-like product + eigh) instead of a
                      randomized SVD; for n >> D this is a few times faster and exact.
"""
import math

import numpy as np
from numba import njit, prange


@njit(cache=True)
def _sym_fill(idx, w, n, rowptr, col, val):
    k = idx.shape[1]
    pos = rowptr[:-1].copy()
    for i in range(n):
        for t in range(k):
            j = idx[i, t]
            col[pos[i]] = j; val[pos[i]] = w[i, t]; pos[i] += 1
            col[pos[j]] = i; val[pos[j]] = w[i, t]; pos[j] += 1


@njit(parallel=True, cache=True)
def _sym_merge(n, rowptr, col, val, outcnt):
    for i in prange(n):
        a = rowptr[i]; b = rowptr[i + 1]
        if b <= a:
            outcnt[i] = 0
            continue
        order = np.argsort(col[a:b], kind='mergesort')
        c = col[a:b][order].copy(); v = val[a:b][order].copy()
        m = 0
        for t in range(b - a):
            if m > 0 and c[t] == col[a + m - 1]:
                val[a + m - 1] += v[t]
            else:
                col[a + m] = c[t]; val[a + m] = v[t]; m += 1
        outcnt[i] = m


@njit(cache=True)
def _sym_compact(n, rowptr, col, val, outcnt, thr, rp2, col2, val2, ei):
    rp2[0] = 0
    for i in range(n):
        a = rowptr[i]; kept = 0
        for t in range(outcnt[i]):
            if val[a + t] * 0.5 > thr:
                kept += 1
        rp2[i + 1] = rp2[i] + kept
    for i in range(n):
        a = rowptr[i]; p = rp2[i]
        for t in range(outcnt[i]):
            v = val[a + t] * 0.5
            if v > thr:
                col2[p] = col[a + t]; val2[p] = v; ei[p] = i; p += 1


def symmetric_edges_mean(idx, w, n):
    idx = np.ascontiguousarray(idx, np.int64); w = np.ascontiguousarray(w, np.float64)
    k = idx.shape[1]
    deg = np.full(n, k, np.int64) + np.bincount(idx.reshape(-1), minlength=n)
    rowptr = np.zeros(n + 1, np.int64); rowptr[1:] = np.cumsum(deg)
    col = np.empty(rowptr[-1], np.int64); val = np.empty(rowptr[-1], np.float64)
    _sym_fill(idx, w, n, rowptr, col, val)
    outcnt = np.empty(n, np.int64)
    _sym_merge(n, rowptr, col, val, outcnt)
    tot = 0.0; cnt = int(outcnt.sum())
    # mean of the merged values (x 0.5), as the reference's val.mean()
    tot = _seg_sum(n, rowptr, val, outcnt) * 0.5
    thr = 1e-3 * (tot / max(cnt, 1))
    rp2 = np.empty(n + 1, np.int64)
    col2 = np.empty(cnt, np.int32); val2 = np.empty(cnt, np.float32); ei = np.empty(cnt, np.int64)
    _sym_compact(n, rowptr, col, val, outcnt, thr, rp2, col2, val2, ei)
    m = rp2[-1]
    return rp2, col2[:m], val2[:m], ei[:m]


@njit(parallel=True, cache=True)
def _sym_merge2(n, rowptr, col, val, sq, outcnt):
    """_sym_merge that also sums the squares of the merged values (sq holds w^2 per entry)."""
    for i in prange(n):
        a = rowptr[i]; b = rowptr[i + 1]
        if b <= a:
            outcnt[i] = 0
            continue
        order = np.argsort(col[a:b], kind='mergesort')
        c = col[a:b][order].copy(); v = val[a:b][order].copy(); q = sq[a:b][order].copy()
        m = 0
        for t in range(b - a):
            if m > 0 and c[t] == col[a + m - 1]:
                val[a + m - 1] += v[t]; sq[a + m - 1] += q[t]
            else:
                col[a + m] = c[t]; val[a + m] = v[t]; sq[a + m] = q[t]; m += 1
        outcnt[i] = m


@njit(cache=True)
def _blend_vals(n, rowptr, val, sq, outcnt, b):
    """In place: val <- 2 * ((1 - b) s / 2 + b sqrt((s^2 - q) / 2)) (doubled: _sym_compact halves), returns the sum."""
    tot = 0.0
    for i in range(n):
        a = rowptr[i]
        for t in range(outcnt[i]):
            s_ = val[a + t]; g = max((s_ * s_ - sq[a + t]) * 0.5, 0.0) ** 0.5
            v = (1.0 - b) * s_ * 0.5 + b * g
            val[a + t] = 2.0 * v; tot += v
    return tot


def symmetric_edges_blend(idx, w, n, b):
    """GPU aff_geo symmetrisation: p_ij = (1 - b) (w_ij + w_ji) / 2 + b sqrt(w_ij w_ji) (0 for one-sided edges), edges
    below 1e-3 x the mean dropped (core._symmetric_edges_sort 'mean' / 'geo' blend). Returns as symmetric_edges_mean."""
    idx = np.ascontiguousarray(idx, np.int64); w = np.ascontiguousarray(w, np.float64)
    k = idx.shape[1]
    deg = np.full(n, k, np.int64) + np.bincount(idx.reshape(-1), minlength=n)
    rowptr = np.zeros(n + 1, np.int64); rowptr[1:] = np.cumsum(deg)
    col = np.empty(rowptr[-1], np.int64); val = np.empty(rowptr[-1], np.float64)
    _sym_fill(idx, w, n, rowptr, col, val)
    col_ = np.empty_like(col); sq = np.empty(rowptr[-1], np.float64)
    _sym_fill(idx, w * w, n, rowptr, col_, sq)
    outcnt = np.empty(n, np.int64)
    _sym_merge2(n, rowptr, col, val, sq, outcnt)
    cnt = int(outcnt.sum())
    tot = _blend_vals(n, rowptr, val, sq, outcnt, float(b))
    thr = 1e-3 * (tot / max(cnt, 1))
    rp2 = np.empty(n + 1, np.int64)
    col2 = np.empty(cnt, np.int32); val2 = np.empty(cnt, np.float32); ei = np.empty(cnt, np.int64)
    _sym_compact(n, rowptr, col, val, outcnt, thr, rp2, col2, val2, ei)
    m = rp2[-1]
    return rp2, col2[:m], val2[:m], ei[:m]


@njit(cache=True)
def _seg_sum(n, rowptr, val, outcnt):
    s = 0.0
    for i in range(n):
        a = rowptr[i]
        for t in range(outcnt[i]):
            s += val[a + t]
    return s


def pca_eigh(x, dim):
    """Exact top-dim PCA scores through the covariance matrix (float64 accumulation)."""
    x = np.asarray(x, np.float32)
    mu = x.mean(0, dtype=np.float64).astype(np.float32)
    xc = x - mu
    if xc.shape[1] <= dim:
        return xc
    C = np.zeros((xc.shape[1], xc.shape[1]), np.float64)
    for s in range(0, len(xc), 16384):           # float32 GEMM per block, float64 accumulation across blocks
        b = xc[s:s + 16384]
        C += (b.T @ b).astype(np.float64)
    val, vec = np.linalg.eigh(C)
    V = vec[:, ::-1][:, :dim].astype(np.float32)
    # sign convention: largest-magnitude loading positive (deterministic)
    sgn = np.sign(V[np.abs(V).argmax(0), np.arange(dim)]); V *= sgn
    return np.ascontiguousarray(xc @ V)


@njit(parallel=True, fastmath=True, cache=True)
def smacof_loop(W, d, y, Vp, floor, iters):
    """iters Guttman updates y <- Vp B(y) y in one numba call (no BLAS between iterations: alternating numba and
    BLAS thread pools cost milliseconds per switch)."""
    k = y.shape[0]
    by = np.empty((k, 2)); yn = y.copy()
    wd = np.empty((k, k))
    for i in prange(k):
        for j in range(k):
            wd[i, j] = 0.0 if j == i else W[i, j] * d[i, j]      # diagonal 0: the j == i term vanishes (branch-free loop)
    y0 = np.empty(k); y1 = np.empty(k)
    for _ in range(iters):
        for j in range(k):
            y0[j] = yn[j, 0]; y1[j] = yn[j, 1]
        for i in prange(k):
            s0 = 0.0; s1 = 0.0
            a0 = y0[i]; a1 = y1[i]
            for j in range(k):
                e0 = a0 - y0[j]; e1 = a1 - y1[j]
                w = wd[i, j] / max(np.sqrt(e0 * e0 + e1 * e1), floor)
                s0 += w * e0; s1 += w * e1
            by[i, 0] = s0; by[i, 1] = s1
        for i in prange(k):
            s0 = 0.0; s1 = 0.0
            for j in range(k):
                s0 += Vp[i, j] * by[j, 0]; s1 += Vp[i, j] * by[j, 1]
            yn[i, 0] = s0; yn[i, 1] = s1
    return yn


@njit(parallel=True, cache=True)
def _cross_count(lab, rowptr, col, nth):
    n = lab.shape[0]
    chunk = (n + nth - 1) // nth
    cnt = np.zeros(nth, np.int64)
    for t in prange(nth):
        c = 0
        for i in range(t * chunk, min(n, (t + 1) * chunk)):
            a = lab[i]
            for e in range(rowptr[i], rowptr[i + 1]):
                if lab[col[e]] != a:
                    c += 1
        cnt[t] = c
    return cnt


@njit(parallel=True, cache=True)
def _cross_fill(lab, rowptr, col, P, kl, nth, off, ce, cj, cp, pid):
    n = lab.shape[0]
    chunk = (n + nth - 1) // nth
    for t in prange(nth):
        p = off[t]
        for i in range(t * chunk, min(n, (t + 1) * chunk)):
            a = lab[i]
            for e in range(rowptr[i], rowptr[i + 1]):
                b = lab[col[e]]
                if b != a:
                    ce[p] = i; cj[p] = col[e]; cp[p] = P[e]; pid[p] = a * kl + b; p += 1


def cross_edges(lab, rowptr, col, P, kl, nth=8):
    """kNN edges whose ends lie in different clusters of lab: (ce, cj, cp, pid = lab_i * kl + lab_j), int32/float32,
    in CSR order (= the order of the reference's boolean mask over (ei, ej))."""
    lab = np.ascontiguousarray(lab, np.int64)
    cnt = _cross_count(lab, rowptr, col, nth)
    off = np.zeros(nth, np.int64); off[1:] = np.cumsum(cnt)[:-1]
    m = int(cnt.sum())
    ce = np.empty(m, np.int32); cj = np.empty(m, np.int32); cp = np.empty(m, np.float32); pid = np.empty(m, np.int32)
    _cross_fill(lab, rowptr, col, P, kl, nth, off, ce, cj, cp, pid)
    return ce, cj, cp, pid


@njit(parallel=True, fastmath=True, cache=True)
def _assign(x, c, out):
    """out[i] = argmin_k |x_i - c_k|^2 via |c|^2 - 2 x.c (as the reference's GEMM form); blocks of 32 points,
    centres as the vector dimension."""
    n, D = x.shape; k = c.shape[0]
    cT = np.ascontiguousarray(c.T)
    cn = np.empty(k, np.float32)
    for j in range(k):
        s = np.float32(0.0)
        for t in range(D):
            s += c[j, t] * c[j, t]
        cn[j] = s
    nb = (n + 31) // 32
    for b in prange(nb):
        i0 = b * 32; i1 = min(n, i0 + 32)
        acc = np.zeros((i1 - i0, k), np.float32)
        for ii in range(i1 - i0):
            for t in range(D):
                xv = x[i0 + ii, t]
                for j in range(k):
                    acc[ii, j] += xv * cT[t, j]
            best = np.inf; bj = 0
            for j in range(k):
                v = cn[j] - 2 * acc[ii, j]
                if v < best:
                    best = v; bj = j
            out[i0 + ii] = bj


@njit(fastmath=True, cache=True, nogil=True)
def _assign_s(x, c, out):
    """Serial, GIL-free _assign (for running several e-means in threads). out[i] = argmin_k |x_i - c_k|^2 via |c|^2 - 2 x.c (as the reference's GEMM form); blocks of 32 points,
    centres as the vector dimension."""
    n, D = x.shape; k = c.shape[0]
    cT = np.ascontiguousarray(c.T)
    cn = np.empty(k, np.float32)
    for j in range(k):
        s = np.float32(0.0)
        for t in range(D):
            s += c[j, t] * c[j, t]
        cn[j] = s
    nb = (n + 31) // 32
    for b in range(nb):
        i0 = b * 32; i1 = min(n, i0 + 32)
        acc = np.zeros((i1 - i0, k), np.float32)
        for ii in range(i1 - i0):
            for t in range(D):
                xv = x[i0 + ii, t]
                for j in range(k):
                    acc[ii, j] += xv * cT[t, j]
            best = np.inf; bj = 0
            for j in range(k):
                v = cn[j] - 2 * acc[ii, j]
                if v < best:
                    best = v; bj = j
            out[i0 + ii] = bj


@njit(cache=True)
def _csums(x, a, k, cnt, sm):
    for j in range(k):
        cnt[j] = 0.0
        for t in range(x.shape[1]):
            sm[j, t] = 0.0
    for i in range(x.shape[0]):
        j = a[i]; cnt[j] += 1.0
        for t in range(x.shape[1]):
            sm[j, t] += x[i, t]


@njit(cache=True)
def _emeans_epoch(x, perm, c, N, S, t, steps, batch, ab, cnt, sm):
    n = x.shape[0]
    stop = n - batch + 1 if n >= batch else 1
    for s in range(0, stop, batch):
        b = x[perm[s:s + batch]]
        _assign(b, c, ab[:b.shape[0]])
        _csums(b, ab[:b.shape[0]], c.shape[0], cnt, sm)
        alpha = 0.5 * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * t / steps))); t += 1
        for j in range(c.shape[0]):
            N[j] = (1 - alpha) * N[j] + alpha * cnt[j]
            for u in range(x.shape[1]):
                S[j, u] = (1 - alpha) * S[j, u] + alpha * sm[j, u]
                c[j, u] = S[j, u] / max(N[j], 1e-10)
    return t


def emeans_fast(x, k, epochs=3, batch=4096, seed=0):
    """anchor.cpu.emeans in numba (same random draws, EMA schedule and empty-cluster fix; no BLAS calls)."""
    rng = np.random.default_rng(seed)
    x = np.ascontiguousarray(x, np.float32)
    n, D = x.shape
    c = x[rng.permutation(n)[:k]].astype(np.float32).copy()
    N = np.full(k, 1e-10, np.float32); S = (c * N[:, None]).astype(np.float32)
    steps = epochs * max(1, n // batch); t = 0
    ab = np.empty(min(batch, n), np.int64); cnt = np.empty(k, np.float32); sm = np.empty((k, D), np.float32)
    for _ in range(epochs):
        perm = rng.permutation(n)
        t = _emeans_epoch(x, perm, c, N, S, t, steps, batch, ab, cnt, sm)
    a = np.empty(n, np.int64); _assign(x, c, a)
    cntk = np.bincount(a, minlength=k)
    if (cntk == 0).any():
        err = ((x - c[a]) ** 2).sum(1)
        empty = np.flatnonzero(cntk == 0)
        c[empty] = x[np.argsort(-err)[:len(empty)]]
        _assign(x, c, a); cntk = np.bincount(a, minlength=k)
    cf = np.empty(k, np.float32); sm2 = np.empty((k, D), np.float32)
    _csums(x, a, k, cf, sm2)
    return (sm2 / np.maximum(cntk, 1)[:, None]).astype(np.float32), a, cntk


@njit(cache=True, nogil=True)
def _csums_rows(base, rows, a, k, cnt, sm):
    for j in range(k):
        cnt[j] = 0.0
        for t in range(base.shape[1]):
            sm[j, t] = 0.0
    for q in range(rows.shape[0]):
        j = a[q]; cnt[j] += 1.0; r = rows[q]
        for t in range(base.shape[1]):
            sm[j, t] += base[r, t]


@njit(cache=True)
def _emeans_epoch_rows(base, rows, perm, c, N, S, t, steps, batch, abase, cnt, sm):
    n = rows.shape[0]
    stop = n - batch + 1 if n >= batch else 1
    for s in range(0, stop, batch):
        rb = rows[perm[s:s + batch]]
        _assign(base, c, abase)                 # every distinct row once (rows repeat base rows)
        ab = abase[rb]
        _csums_rows(base, rb, ab, c.shape[0], cnt, sm)
        alpha = 0.5 * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * t / steps))); t += 1
        for j in range(c.shape[0]):
            N[j] = (1 - alpha) * N[j] + alpha * cnt[j]
            for u in range(base.shape[1]):
                S[j, u] = (1 - alpha) * S[j, u] + alpha * sm[j, u]
                c[j, u] = S[j, u] / max(N[j], 1e-10)
    return t


@njit(cache=True, nogil=True)
def _emeans_epoch_rows_s(base, rows, perm, c, N, S, t, steps, batch, abase, cnt, sm):
    n = rows.shape[0]
    stop = n - batch + 1 if n >= batch else 1
    for s in range(0, stop, batch):
        rb = rows[perm[s:s + batch]]
        _assign_s(base, c, abase)                 # every distinct row once (rows repeat base rows)
        ab = abase[rb]
        _csums_rows(base, rb, ab, c.shape[0], cnt, sm)
        alpha = 0.5 * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * t / steps))); t += 1
        for j in range(c.shape[0]):
            N[j] = (1 - alpha) * N[j] + alpha * cnt[j]
            for u in range(base.shape[1]):
                S[j, u] = (1 - alpha) * S[j, u] + alpha * sm[j, u]
                c[j, u] = S[j, u] / max(N[j], 1e-10)
    return t


def emeans_rows(base, rows, k, epochs=3, batch=4096, seed=0, serial=False):
    """emeans_fast(base[rows], ...) without materialising the repeated rows: identical result when rows repeat
    a small base (the pool clusters micro-centres drawn with their counts)."""
    rng = np.random.default_rng(seed)
    base = np.ascontiguousarray(base, np.float32); rows = np.ascontiguousarray(rows, np.int64)
    n = len(rows); D = base.shape[1]
    c = base[rows[rng.permutation(n)[:k]]].astype(np.float32).copy()
    N = np.full(k, 1e-10, np.float32); S = (c * N[:, None]).astype(np.float32)
    steps = epochs * max(1, n // batch); t = 0
    abase = np.empty(len(base), np.int64); cnt = np.empty(k, np.float32); sm = np.empty((k, D), np.float32)
    for _ in range(epochs):
        perm = rng.permutation(n)
        t = (_emeans_epoch_rows_s if serial else _emeans_epoch_rows)(base, rows, perm, c, N, S, t, steps, batch, abase, cnt, sm)
    asg = _assign_s if serial else _assign
    asg(base, c, abase); a = abase[rows]
    cntk = np.bincount(a, minlength=k)
    if (cntk == 0).any():
        X = base[rows]
        err = ((X - c[a]) ** 2).sum(1)
        empty = np.flatnonzero(cntk == 0)
        c[empty] = X[np.argsort(-err)[:len(empty)]]
        asg(base, c, abase); a = abase[rows]; cntk = np.bincount(a, minlength=k)
    cf = np.empty(k, np.float32); sm2 = np.empty((k, D), np.float32)
    _csums_rows(base, rows, a, k, cf, sm2)
    return (sm2 / np.maximum(cntk, 1)[:, None]).astype(np.float32), a, cntk



@njit(cache=True, nogil=True)
def group_means(x, lab, k):
    """Per-label means of x rows (float64 sums, as np.bincount with weights) and counts."""
    n, D = x.shape
    sm = np.zeros((k, D), np.float64); cnt = np.zeros(k, np.float64)
    for i in range(n):
        j = lab[i]; cnt[j] += 1.0
        for t in range(D):
            sm[j, t] += x[i, t]
    for j in range(k):
        d = max(cnt[j], 1.0)
        for t in range(D):
            sm[j, t] /= d
    return sm, cnt



@njit(parallel=True, fastmath=True, cache=True)
def knn_rerank(X, I, k):
    """Exact re-rank of kNN candidates I [n, kc] (from an approximate search in a reduced space) with full-space
    distances; self and -1 entries dropped. Returns indices [n, k] and distances [n, k] (sorted ascending)."""
    n, kc = I.shape; D = X.shape[1]
    out = np.empty((n, k), np.int64); od = np.empty((n, k), np.float32)
    for i in prange(n):
        d = np.empty(kc, np.float32)
        for j in range(kc):
            c = I[i, j]
            if c < 0 or c == i:
                d[j] = np.inf
                continue
            s = np.float32(0.0)
            for t in range(D):
                e = X[i, t] - X[c, t]
                s += e * e
            d[j] = s
        o = np.argsort(d)[:k]
        for j in range(k):
            out[i, j] = I[i, o[j]]
            od[i, j] = np.sqrt(d[o[j]])
    return out, od


@njit(parallel=True, fastmath=True)
def perplexity_rows(dist, perplexity, out):
    """t-SNE affinities per row (binary search on the precision), rows sum to k (as perplexity_weights)."""
    n, k = dist.shape
    target = math.log(perplexity)
    for i in prange(n):
        d0 = dist[i, 0] * dist[i, 0]
        lo = 1e-20; hi = 1e20; beta = 1.0
        for _ in range(64):
            z = 0.0; hs = 0.0
            for j in range(k):
                e = math.exp(-(dist[i, j] * dist[i, j] - d0) * beta)
                z += e; hs += e * (dist[i, j] * dist[i, j] - d0)
            z = max(z, 1e-20)
            h = math.log(z) + beta * hs / z          # entropy of p = e / z
            if h > target:
                lo = beta
            else:
                hi = beta
            beta = beta * 2 if hi >= 1e19 else (lo + hi) / 2
        z = 0.0
        for j in range(k):
            out[i, j] = math.exp(-(dist[i, j] * dist[i, j] - d0) * beta); z += out[i, j]
        for j in range(k):
            out[i, j] = out[i, j] / max(z, 1e-20) * k


@njit(parallel=True, fastmath=True)
def fuzzy_rows(dist, kk, out):
    """UMAP membership strengths on the first kk columns: exp(-(d - rho)/sigma), sum = log2(kk)."""
    n = dist.shape[0]
    target = math.log2(kk)
    for i in prange(n):
        rho = dist[i, 0]
        lo = 0.0; hi = -1.0; sig = 1.0          # hi < 0: no upper bound yet (fastmath: no inf tests)
        for _ in range(64):
            s = 0.0
            for j in range(kk):
                s += math.exp(-max(dist[i, j] - rho, 0.0) / sig)
            if s > target:
                hi = sig
            else:
                lo = sig
            sig = sig * 2 if hi < 0 else (lo + hi) / 2
        for j in range(kk):
            out[i, j] = math.exp(-max(dist[i, j] - rho, 0.0) / sig)
