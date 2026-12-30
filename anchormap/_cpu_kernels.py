"""CPU setup kernels: thin numpy / ctypes wrappers around the native library (no JIT). Random draws stay in numpy,
with the same order as the earlier numba versions (tests_pkg compares them)."""
import os

import numpy as np

from anchormap._native import lib, ptr


def default_threads():
    """OMP_NUM_THREADS if set, else the CPUs this process may run on."""
    env = os.environ.get('OMP_NUM_THREADS')
    if env and env.isdigit() and int(env) > 0:
        return int(env)
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def _c(a, dt):
    return np.ascontiguousarray(a, dtype=dt)


def perplexity_rows(dist, perplexity, threads):
    dist = _c(dist, np.float32); n, k = dist.shape
    out = np.empty_like(dist)
    lib().an_perplexity_rows(n, k, ptr(dist), float(perplexity), ptr(out), int(threads))
    return out


def fuzzy_rows(dist, kk, threads):
    dist = _c(dist, np.float32); n, k = dist.shape
    out = np.empty_like(dist)
    lib().an_fuzzy_rows(n, k, ptr(dist), int(kk), ptr(out), int(threads))
    return out


def symmetric_edges_blend(idx, w, n, b, threads):
    """p_ij = (1 - b) (w_ij + w_ji) / 2 + b sqrt(w_ij w_ji), edges below 1e-3 x the mean dropped.
    Returns CSR (rowptr int64, col int32, val float32, ei int64 = row of each edge)."""
    idx = _c(idx, np.int64); w = _c(w, np.float64); k = idx.shape[1]
    cap = 2 * n * k
    rp = np.empty(n + 1, np.int64); col = np.empty(cap, np.int32); val = np.empty(cap, np.float32); ei = np.empty(cap, np.int32)
    m = lib().an_sym_blend(n, k, ptr(idx), ptr(w), float(b), ptr(rp), ptr(col), ptr(val), ptr(ei), int(threads))
    return rp, col[:m].copy(), val[:m].copy(), ei[:m].astype(np.int64)


def smacof_loop(W, d, y, Vp, floor, iters, threads):
    """iters Guttman updates y <- Vp B(y) y (float32 iterations for 2-D, float64 for 3-D; y is float64)."""
    W = _c(W, np.float64); d = _c(d, np.float64); Vp = _c(Vp, np.float64); y = np.array(y, dtype=np.float64, order='C')
    (lib().an_smacof3 if y.shape[1] == 3 else lib().an_smacof)(len(y), ptr(W), ptr(d), ptr(y), ptr(Vp), float(floor),
                                                                  int(iters), int(threads))
    return y


def assign(x, c, threads):
    x = _c(x, np.float32); c = _c(c, np.float32)
    out = np.empty(len(x), np.int64)
    lib().an_assign(ptr(x), len(x), x.shape[1], ptr(c), len(c), ptr(out), int(threads))
    return out


def group_sums(x, lab, k, rows=None):
    """Per-label sums (float64) and counts; rows: of x[rows]."""
    x = _c(x, np.float32); lab = _c(lab, np.int64)
    sm = np.empty((k, x.shape[1]), np.float64); cnt = np.empty(k, np.float64)
    r = _c(rows, np.int64) if rows is not None else None
    lib().an_group_sums(ptr(x), len(lab), x.shape[1], ptr(r) if r is not None else None, ptr(lab), int(k), ptr(sm), ptr(cnt))
    return sm, cnt


def group_means(x, lab, k):
    """Per-label means (float64 sums) and counts."""
    sm, cnt = group_sums(x, lab, k)
    return sm / np.maximum(cnt, 1.0)[:, None], cnt


def emeans(x, k, epochs=3, batch=4096, seed=0, threads=1, rows=None):
    """Mini-batch k-means with EMA statistics (e-means): EMA of per-batch counts and sums with a cosine step size,
    then one exact assignment, empty clusters reseeded at the worst-fit points, and exact means.
    rows: cluster base[rows] (repeated rows of a small base) without materialising them."""
    rng = np.random.default_rng(seed)
    base = _c(x, np.float32); D = base.shape[1]
    r = _c(rows, np.int64) if rows is not None else None
    n = len(r) if r is not None else len(base)
    first = rng.permutation(n)[:k]
    c = (base[r[first]] if r is not None else base[first]).astype(np.float32).copy()
    N = np.full(k, 1e-10, np.float32); S = (c * N[:, None]).astype(np.float32)
    perms = np.stack([rng.permutation(n) for _ in range(epochs)]).astype(np.int64)
    lib().an_emeans_epochs(ptr(base), len(base), D, ptr(r) if r is not None else None, n, ptr(perms), int(epochs),
                           int(batch), ptr(c), ptr(N), ptr(S), int(k), int(threads))

    def labels(c_):
        ab = assign(base, c_, threads)
        return (ab[r] if r is not None else ab), ab
    a, ab = labels(c)
    cntk = np.bincount(a, minlength=k)
    if (cntk == 0).any():
        X = base[r] if r is not None else base
        err = ((X - c[a]) ** 2).sum(1)
        empty = np.flatnonzero(cntk == 0)
        c[empty] = X[np.argsort(-err)[:len(empty)]]
        a, ab = labels(c); cntk = np.bincount(a, minlength=k)
    if r is not None:           # (each distinct row once, times its number of repeats)
        sm = np.zeros((k, D)); np.add.at(sm, ab, np.bincount(r, minlength=len(base))[:, None] * base.astype(np.float64))
    else:
        sm, _ = group_sums(base, a, k)
    return (sm / np.maximum(cntk, 1)[:, None]).astype(np.float32), a, cntk


def cross_edges(lab, rowptr, col, P, kl, threads):
    """kNN edges whose ends lie in different clusters: (ce, cj, cp, pid = lab_i * kl + lab_j), CSR order."""
    lab = _c(lab, np.int64); rowptr = _c(rowptr, np.int64); col = _c(col, np.int32); P = _c(P, np.float32)
    m = len(col)
    ce = np.empty(m, np.int32); cj = np.empty(m, np.int32); cp = np.empty(m, np.float32); pid = np.empty(m, np.int32)
    t = int(threads)
    cnt = lib().an_cross_edges(len(lab), ptr(lab), ptr(rowptr), ptr(col), ptr(P), int(kl), ptr(ce), ptr(cj), ptr(cp), ptr(pid), t)
    return ce[:cnt].copy(), cj[:cnt].copy(), cp[:cnt].copy(), pid[:cnt].copy()


def edge_share(rowptr, col, P, y, r2, out, threads):
    """out [n] float32: share of every point's edge weight within the map radius sqrt(r2) of it."""
    lib().an_edge_share(len(out), ptr(rowptr), ptr(col), ptr(P), ptr(y), float(r2), ptr(out), int(threads))


def knn_rerank(X, I, k, threads):
    """Exact re-rank of kNN candidates I [n, kc]: indices [n, k] and distances [n, k], ascending."""
    X = _c(X, np.float32); I = _c(I, np.int64); n, kc = I.shape
    out = np.empty((n, k), np.int64); od = np.empty((n, k), np.float32)
    lib().an_knn_rerank(ptr(X), n, X.shape[1], ptr(I), kc, int(k), ptr(out), ptr(od), int(threads))
    return out, od


def knn_exact(x, k, threads, tree=False):
    """The k nearest neighbours of every row of x [n, d] among the others, n > k: indices and distances [n, k], ascending. By comparing all
    pairs, or with a k-d tree (few features). None when some row has no k others at a finite distance."""
    x = _c(x, np.float32); n, d = x.shape
    I = np.empty((n, k), np.int64); D = np.empty((n, k), np.float32)
    lacking = (lib().an_knn_tree if tree else lib().an_knn_flat)(ptr(x), n, d, int(k), ptr(I), ptr(D), int(threads))
    return None if lacking else (I, D)


def hnsw_search(index, x, k, threads):
    """The k nearest neighbours of every point of a FAISS HNSW index (L2) among the others, by the search FAISS does, with x [n, d] the indexed
    points: indices and distances [n, k], ascending. None when the graph did not lead every point to k others, or when this version of FAISS
    does not show it."""
    import faiss
    n, d = x.shape
    try:
        h = index.hnsw
        links, off = faiss.vector_to_array(h.neighbors), _c(faiss.vector_to_array(h.offsets), np.uint64)
        entry, top, ef = int(h.entry_point), int(h.max_level), int(h.efSearch); cum = np.array([h.cum_nb_neighbors(l) for l in range(top + 2)], np.int32)
    except Exception:
        return None
    if links.dtype != np.int32 or len(off) != n + 1 or int(off[-1]) != len(links) or not 0 <= entry < n or links.max(initial=-1) >= n:
        return None
    I = np.empty((n, k), np.int64); D = np.empty((n, k), np.float32)
    lacking = lib().an_hnsw_search(ptr(x), n, d, ptr(links), ptr(off), ptr(cum), entry, top, ef, int(k), ptr(I), ptr(D), int(threads))
    return None if lacking else (I, D)
