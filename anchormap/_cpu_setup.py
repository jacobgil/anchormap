"""CPU engine setup pieces (NumPy / FAISS / native kernels): PCA, kNN, affinities, centres-first start layout."""
import math
import warnings

import numpy as np

from anchormap import _cpu_kernels as CK


def _top_eigh(C, k):
    """The k largest eigenvalues of a symmetric matrix (descending) and their vectors. May overwrite C. Large matrices with
    few components: Lanczos iterations on C as it is; up to a quarter of the spectrum: a partial decomposition; otherwise
    the full one (the last two in float64). They agree to rounding; the choice is about time and memory."""
    m = len(C)
    if m >= 4096 and k <= m // 20:
        from scipy.sparse.linalg import ArpackNoConvergence, eigsh
        try:
            val, vec = eigsh(C, k=k, which='LA', tol=1e-6, v0=np.random.default_rng(0).normal(size=m).astype(C.dtype))
            o = np.argsort(-val)
            return val[o], vec[:, o]
        except ArpackNoConvergence:
            pass
    C = C.astype(np.float64, copy=False)
    if m < 512 or k > m // 4:
        val, vec = np.linalg.eigh(C)
        return val[::-1][:k], vec[:, ::-1][:, :k]
    from scipy.linalg import eigh
    val, vec = eigh(C, subset_by_index=(m - k, m - 1), driver='evr', overwrite_a=True, check_finite=False)
    return val[::-1], vec[:, ::-1]


def pca_eigh(x, dim, basis=False):
    """Exact top-dim PCA scores through the covariance matrix (float64 accumulation). basis: also (mean, V) with
    scores = (x - mean) @ V (V None: no rotation), to project new rows."""
    x = np.asarray(x, np.float32)
    mu = x.mean(0, dtype=np.float64).astype(np.float32)
    xc = x - mu
    if xc.shape[1] <= dim:
        return (xc, mu, None) if basis else xc
    C = np.zeros((xc.shape[1], xc.shape[1]), np.float64)
    for s in range(0, len(xc), 16384):           # float32 GEMM per block, float64 accumulation across blocks
        b = xc[s:s + 16384]
        C += (b.T @ b).astype(np.float64)
    V = _top_eigh(C, dim)[1].astype(np.float32)
    # sign convention: largest-magnitude loading positive (deterministic)
    sgn = np.sign(V[np.abs(V).argmax(0), np.arange(dim)]); V *= sgn
    z = np.ascontiguousarray(xc @ V)
    return (z, mu, V) if basis else z


def pca_adaptive(x, dmin, dmax, var=0.9, rows=0, seed=0, basis=False):
    """PCA scores with as many components as reach `var` of the variance, clipped to [dmin, dmax] (covariance
    eigh, float64). Returns (scores, n_components). rows > 0: covariance from that many random rows (large inputs)."""
    x = np.asarray(x, np.float32)
    mu = x.mean(0, dtype=np.float64).astype(np.float32)
    xc = x - mu
    C = np.zeros((xc.shape[1], xc.shape[1]), np.float64)
    src = xc
    if rows and len(xc) > rows:
        src = xc[np.sort(np.random.default_rng(seed + 5).choice(len(xc), rows, replace=False))]
    for s0 in range(0, len(src), 16384):
        b = src[s0:s0 + 16384]
        C += (b.T @ b).astype(np.float64)
    total = float(np.trace(C))               # = the sum of all eigenvalues
    val, vec = _top_eigh(C, min(int(dmax), len(C)))
    cum = np.cumsum(np.maximum(val, 0)) / max(total, 1e-30)
    dim = int(min(dmax, max(dmin, np.searchsorted(cum, var) + 1)))
    V = vec[:, :dim].astype(np.float32)
    V *= np.sign(V[np.abs(V).argmax(0), np.arange(dim)])
    z = np.ascontiguousarray(xc @ V)
    return (z, dim, mu, V) if basis else (z, dim)


def emeans(x, k, epochs=3, batch=4096, seed=0, threads=1):
    """Mini-batch k-means with EMA statistics (native)."""
    return CK.emeans(x, k, epochs, batch, seed, threads)


def _pca(x, dim, seed=0, basis=False):
    """Exact PCA scores: D x D covariance + eigh when n >= D, n x n Gram + eigh otherwise (both BLAS; the
    randomized SVD this replaces was 4x slower on MNIST and captured 99.97% of the variance). basis: also (mean, V)
    with scores = (x - mean) @ V (V None: no rotation), to project new rows."""
    x = np.asarray(x, np.float32)
    if x.shape[1] <= dim:
        mu = x.mean(0, keepdims=True)
        z = (x - mu).astype(np.float32)
        return (z, mu[0], None) if basis else z
    if x.shape[0] >= x.shape[1]:
        return pca_eigh(x, dim, basis)
    mu = x.mean(0, keepdims=True)
    xc = (x - mu).astype(np.float32)
    K = xc @ xc.T
    if not basis:
        del xc
    val, vec = _top_eigh(K, min(dim, len(K)))
    sgn = np.sign(vec[np.abs(vec).argmax(0), np.arange(vec.shape[1])])
    z = np.ascontiguousarray(vec * sgn * np.sqrt(np.maximum(val, 0)), dtype=np.float32)
    if not basis:
        return z
    # scores = xc @ V with V = xc' u / sqrt(val) (directions without variance: no contribution)
    sv = np.sqrt(np.maximum(val, 0)); ok = sv > 1e-6 * max(float(sv.max()), 1e-30)
    V = (xc.T @ (vec * sgn)) * np.where(ok, 1.0 / np.where(ok, sv, 1.0), 0.0)
    return z, mu[0], V.astype(np.float32)


KD_MAX_DIM = 10      # exact kNN by k-d tree up to this many features


def knn(x, k, seed=0, exact_max=60000, M=32, efc=100, efs=None, threads=1):
    """kNN (excluding self): exact up to exact_max points, HNSW above."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    n, d = x.shape
    if n <= exact_max and n > k + 1:
        # few features: a k-d tree is exact and several times faster than comparing all pairs (3 features: 10x)
        r = CK.knn_exact(x, k, threads, tree=d <= KD_MAX_DIM)
        if r is not None:
            return r
    import faiss
    faiss.omp_set_num_threads(int(threads))
    if n <= exact_max:
        index = faiss.IndexFlatL2(d)
    else:
        index = faiss.IndexHNSWFlat(d, M)
        index.hnsw.efConstruction = efc
        index.hnsw.efSearch = efs or max(2 * k, 128)
    index.add(x)
    if n > exact_max:
        r = CK.hnsw_search(index, x, k, threads)
        if r is not None:
            return r
    D, I = index.search(x, k + 1)
    # HNSW can return fewer than k + 1 hits (many duplicates, small efSearch); faiss pads with id -1. Search those
    # rows exactly. Rows HNSW filled are unchanged.
    bad = np.flatnonzero((I < 0).any(1))
    if len(bad):
        flat = faiss.IndexFlatL2(d)
        flat.add(x)
        D[bad], I[bad] = flat.search(x[bad], k + 1)
        del flat
    if (I < 0).any():
        raise ValueError(f'kNN: fewer than {k + 1} neighbours found (n = {n})')
    # drop self (normally column 0; duplicates may put another point first)
    self_mask = I == np.arange(n)[:, None]
    has = self_mask.any(1)
    keep = ~self_mask
    keep[~has, -1] = False
    I = I[keep].reshape(n, k); D = D[keep].reshape(n, k)
    return I.astype(np.int64), np.sqrt(np.maximum(D, 0)).astype(np.float32)


def cdist(a, b):
    d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
    return np.sqrt(np.maximum(d, 0))


def classical_mds(d, dim):
    n = d.shape[0]
    d2 = d.astype(np.float64) ** 2
    # double centring without the n x n centring matrix products
    b = -0.5 * (d2 - d2.mean(0, keepdims=True) - d2.mean(1, keepdims=True) + d2.mean())
    if n > 64:
        # Lanczos for the leading eigenpairs (same values; ~10x faster than a dense solver at 1024 centres)
        from scipy.sparse.linalg import eigsh
        val, vec = eigsh(b, k=dim, which='LA', tol=1e-10, v0=np.ones(n))
        o = np.argsort(val); val, vec = val[o], vec[:, o]
    else:
        from scipy.linalg import eigh
        val, vec = eigh(b, subset_by_index=[n - dim, n - 1])          # only the leading eigenpairs
    val, vec = val[::-1], vec[:, ::-1]
    return (vec * np.sqrt(np.maximum(val, 0))).astype(np.float32)


def smacof(d, y, weights=None, iters=300, _W=None, threads=1, memo=None):
    """Stress majorisation (as anchor.core.smacof), Guttman transform native. Pair weights = products of the
    point weights, normalised to mean 1 over all pairs (_W: weights already normalised on a larger set). memo: a dict that keeps
    the matrices of the weights for further calls with the same ones."""
    start = y
    d = np.ascontiguousarray(d, dtype=np.float64); y = np.ascontiguousarray(y, dtype=np.float64)
    floor = 1e-6 * float(d.mean())
    key = np.asarray(weights).tobytes() if memo is not None and weights is not None and _W is None else None
    if key is not None and key in memo:
        W, Vp = memo[key]
    else:
        if _W is not None:
            W = np.ascontiguousarray(_W)
        else:
            W = np.ones_like(d) if weights is None else np.outer(weights, weights).astype(np.float64)
            W = W / W.mean(); np.fill_diagonal(W, 0)
        live = W.sum(1) > 0
        if not live.all() and live.sum() > 2:
            # zero-weight points (empty centres) do not interact: solve on the others, the empty ones end at 0 (as the
            # GPU engine; a pseudo-inverse of the full matrix costs ~0.4 s at 1024 centres)
            idx = np.flatnonzero(live)
            out = np.zeros_like(y)
            out[idx] = smacof(d[np.ix_(idx, idx)], y[idx], np.asarray(weights, np.float64)[idx], iters, _W=W[np.ix_(idx, idx)], threads=threads)
            return out.astype(np.float32) if np.isfinite(out).all() else start
        V = -W.copy(); np.fill_diagonal(V, W.sum(1))
        J = np.full_like(V, 1.0 / len(V))
        Vp = None
        if live.all():
            # inverse of the SPD V + J from its Cholesky factor (~2x faster than LU)
            from scipy.linalg import lapack
            L_, inf_ = lapack.dpotrf(V + J, lower=1)
            if inf_ == 0:
                Vi_, inf_ = lapack.dpotri(L_, lower=1)
                if inf_ == 0:
                    Vp = np.tril(Vi_) + np.tril(Vi_, -1).T - J
        if Vp is None:
            Vp = (np.linalg.inv(V + J) if live.all() else np.linalg.pinv(V + J)) - J
        if key is not None:
            memo[key] = W, Vp
    y = CK.smacof_loop(W, d, y, Vp, floor, iters, threads)     # = iters x (Guttman; y = Vp @ by)
    y = y.astype(np.float32)
    return y if np.isfinite(y).all() else start


def local_offsets(x, c, cy, assign, m, ridge=1e-2):
    # NumPy on Apple silicon can report invalid values in a matrix product of finite numbers; the result is checked instead
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        out = _local_offsets(x, c, cy, assign, m, ridge)
    if not np.isfinite(out).all():
        warnings.warn('values that are not finite in the placement of points around their centres', RuntimeWarning, stacklevel=2)
    return out


def _local_offsets(x, c, cy, assign, m, ridge):
    k = c.shape[0]
    nb = np.argsort(cdist(c, c), 1)[:, :min(m, k)]
    dx = c[nb] - c[:, None]; dy = cy[nb] - cy[:, None]
    dxt = dx.transpose(0, 2, 1)
    # ridge solve (dx^T dx + lam I_d)^-1 dx^T dy in its m x m form dx^T (dx dx^T + lam I_m)^-1 dy (identical; m = 16
    # neighbours instead of d = 256 dimensions per centre)
    K = dx @ dxt
    lam = ridge * np.trace(K, axis1=1, axis2=2)[:, None, None] / x.shape[1] + 1e-6
    A = dxt @ np.linalg.solve(K + lam * np.eye(K.shape[1])[None], dy)
    # per centre (x - c_j) @ A_j over its members: no [n, d, 2] temporaries (several GB at 512k x 256)
    out = np.empty((len(x), A.shape[2]), np.float32)
    order = np.argsort(assign, kind='stable'); cnt = np.bincount(assign, minlength=k); st = np.concatenate([[0], np.cumsum(cnt)])
    for j in np.flatnonzero(cnt):
        r = order[st[j]:st[j + 1]]
        out[r] = (x[r] - c[j]) @ A[j]
    return out


def centre_geodesic(c, geo_k=10, threads=1):
    """Shortest paths between the centres along their kNN graph; centres in other components: the straight-line
    distance times the median path / straight-line ratio."""
    from anchormap._native import lib, ptr
    dcc = cdist(c, c).astype(np.float64)
    k = len(c); kg = min(geo_k, k - 1)
    nbr = np.argpartition(dcc, kg, 1)[:, :kg + 1]                # the centre itself and its kg nearest
    G = np.full_like(dcc, np.inf); r_ = np.arange(k)[:, None]
    G[r_, nbr] = dcc[r_, nbr]
    G = np.minimum(G, G.T); np.fill_diagonal(G, np.inf)
    i, j = np.nonzero(np.isfinite(G)); w = np.ascontiguousarray(G[i, j]); j = j.astype(np.int32)
    rp = np.concatenate([[0], np.cumsum(np.bincount(i, minlength=k))]).astype(np.int32); G = np.empty((k, k))
    lib().an_paths(k, ptr(rp), ptr(j), ptr(w), ptr(G), int(threads))
    bad = ~np.isfinite(G); off = ~bad & (dcc > 0)
    if bad.any():
        G[bad] = dcc[bad] * (np.median(G[off] / dcc[off]) if off.any() else 1.0)
    return G.astype(np.float32)


def _scatter2(idx, v, n):
    return np.stack([np.bincount(idx, weights=v[:, d], minlength=n) for d in range(v.shape[1])], 1)

