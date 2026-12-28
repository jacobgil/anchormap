"""Input preparation without PyTorch (see _prep.py)."""
import numpy as np


def dedupe_np(X, min_frac=0.01, min_rows=50):
    """CPU version of dedupe: (distinct rows in order of first occurrence, inverse index) or (X, None)."""
    X = np.ascontiguousarray(X, np.float32) + 0.0           # -0.0 and 0.0 are the same value
    n, d = X.shape
    if d > 128:             # equal rows agree on any columns: if the 64 most variable ones differ nearly everywhere, stop here
        j = np.argsort(-X[np.linspace(0, n - 1, min(n, 1024)).astype(np.int64)].var(0))[:64]
        q = np.random.default_rng(1).integers(1, 2**63, 64, dtype=np.uint64) | np.uint64(1)
        if n - len(np.unique((np.ascontiguousarray(X[:, j]).view(np.uint32).astype(np.uint64) * q).sum(1, dtype=np.uint64))) < min_frac * n:
            return X, None
    r = np.random.default_rng(0).integers(1, 2**63, d, dtype=np.uint64) | np.uint64(1)
    h = np.zeros(n, np.uint64)
    for s in range(0, n, 65536):                            # unsigned sums wrap, which is fine for a hash
        h[s:s + 65536] = (X[s:s + 65536].view(np.uint32).astype(np.uint64) * r).sum(1, dtype=np.uint64)
    _, first, inv = np.unique(h, return_index=True, return_inverse=True)
    if n - len(first) < min_frac * n or len(first) < min_rows:
        return X, None
    order = np.argsort(first); rank = np.empty_like(order); rank[order] = np.arange(len(order))
    first, inv = first[order], rank[inv.reshape(-1)]
    for s in range(0, n, 65536):
        if not np.array_equal(X[s:s + 65536], X[first[inv[s:s + 65536]]]):
            return X, None                                  # hash collision: leave the data alone
    return X[first], inv


M = 2500                                                    # subsample for the hub and noise estimates


def _subsample(x):
    a = x if len(x) <= M else x[np.random.default_rng(0).permutation(len(x))[:M]]
    return a - a.mean(0, keepdims=True)


def hubness(x, k=10):
    """Largest number of times one point is among the k nearest of the others, over its expectation k."""
    a = _subsample(x); q = (a * a).sum(1)
    D = q[:, None] + q[None] - 2 * a @ a.T
    np.fill_diagonal(D, np.inf)
    return float(np.bincount(np.argpartition(D, k - 1, axis=1)[:, :k].ravel(), minlength=len(a)).max()) / k


def noise_rank(x, min_rank=5):
    """Principal components above the Marchenko-Pastur edge, the noise level taken from the median eigenvalue."""
    a = _subsample(x.astype(np.float64)); n, d = a.shape
    w = np.maximum(np.linalg.eigvalsh(a @ a.T if d > n else a.T @ a)[::-1], 0)[:min(n - 1, d)] / n
    r = d / n
    lo, hi = (1 - r**.5)**2, (1 + r**.5)**2
    t = np.linspace(lo + 1e-9, hi, 4000)
    c = np.cumsum(np.sqrt(np.maximum((hi - t) * (t - lo), 0)) / t)
    med = t[np.searchsorted(c, c[-1] / 2)]
    return max(min_rank, int((w > np.median(w[w > w[0] * 1e-9]) / med * hi).sum()))


def denoise_np(x, mode='auto', hub_max=20.0, min_dim=50, basis=None):
    """CPU version of _prep.denoise."""
    n, d = x.shape
    h = None
    if mode == 'auto':
        if d <= min_dim:
            return x, None, None
        h = hubness(x)
        if h <= hub_max:
            return x, h, None
    r = noise_rank(x)
    if r >= min(n - 1, d):
        return x, h, None
    mu = x.mean(0, dtype=np.float64)
    c = x - mu
    if d <= n:
        V = np.linalg.eigh(c.T @ c)[1][:, ::-1][:, :r]
        z = c @ V
    else:
        w, U = np.linalg.eigh(c @ c.T)
        sv = np.sqrt(np.maximum(w[::-1][:r], 0))
        z = U[:, ::-1][:, :r] * sv
        if basis is not None:   # scores = c @ V with V = c' u / sqrt(w)
            V = (c.T @ U[:, ::-1][:, :r]) * np.where(sv > 1e-6 * sv.max(), 1.0 / np.maximum(sv, 1e-30), 0.0)
    if basis is not None:
        basis.update(mean=mu.astype(np.float32), V=np.asarray(V, np.float32))
    return np.ascontiguousarray(z, np.float32), h, r
