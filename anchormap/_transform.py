"""Placing new rows on a fitted map (AnchorMap.transform). The fitted map does not move.

What fit keeps (`reference`): the fitted points in the space where fit searched their neighbours, the map of the input
features onto that space (the preparation and PCA of fit, composed into one matrix), the fitted positions, and every
fitted point's mean distance to its close neighbours.

A new row
 1. is taken to that space and gets its k nearest fitted points (k and the affinity weights as in fit: UMAP-style
    weights over the close neighbours mixed with perplexity weights over all k; the weights of a row sum to 1);
 2. starts at the affinity-weighted mean of its neighbours' positions;
 3. is then moved by the forces of the fit's local (t-SNE) objective against the fitted points, which stay where they
    are: attraction to its neighbours, repulsion from all fitted points (read from a grid that is computed once from
    the fitted map, so no n x m matrix is built), with the normalisation of the fitted map.
New rows do not act on each other, so the position of a row does not depend on what else is in the batch. A row that
equals a fitted row (to rounding) takes that row's position. Nothing is random.

The novelty score of a row is its mean distance to its close neighbours over the mean of the same quantity for those
neighbours within the fitted data: about 1 for a row like the fitted data, larger the less the row resembles them.

This file is NumPy / SciPy / FAISS; _transform_gpu.py has the PyTorch versions of the search and of the iterations.
"""
import itertools

import numpy as np

N_ITER = 100           # iterations of the placement
LR = 0.5               # step on the gradient of a row whose affinities sum to 1
MOMENTUM = 0.8
MAX_STEP = 1.0         # largest move per iteration (map units)
SAME_ROW = 1e-3        # a row closer to a fitted row than this share of that row's neighbour distance takes its place
FLAT_MAX = 100_000     # CPU search: exact up to this many fitted points, inverted lists above
CHUNK = 4096           # rows placed together (memory only: rows do not interact)
GRID = {2: (0.25, 1024), 3: (0.5, 128)}        # dim: (smallest cell in map units, most nodes per axis)


def compose(steps):
    """Affine steps z -> (z - mean) @ V (mean or V None: left out), applied in order, as one map z = x @ W - b.
    Returns (W or None, b or None)."""
    W = b = None
    for mean, V in steps:
        if mean is not None:
            mean = np.asarray(mean, np.float64)
            b = mean if b is None else b + mean
        if V is not None:
            V = np.asarray(V, np.float64)
            W = V if W is None else W @ V
            b = None if b is None else b @ V
    return (None if W is None else np.ascontiguousarray(W, np.float32),
            None if b is None else np.ascontiguousarray(b, np.float32))


def make_reference(engine_ref, prep_basis, Y, p, exaggeration, n_features):
    """The dict AnchorMap keeps for transform (NumPy arrays and numbers only: it pickles)."""
    steps = ([(prep_basis['mean'], prep_basis['V'])] if prep_basis else []) + [(engine_ref['mean'], engine_ref['V'])]
    W, b = compose(steps)
    k = int(min(p['n_neighbors'], len(Y) - 1))
    return dict(X=np.ascontiguousarray(engine_ref['X'], np.float32), Y=np.ascontiguousarray(Y, np.float32),
                scale=np.ascontiguousarray(engine_ref['scale'], np.float32), W=W, b=b, k=k,
                close=int(min(p['local_neighbors'], k)), perplexity=float(p['perplexity']),
                local_mix=float(p['local_mix']), top=int(p['aff_top'] or 0), exaggeration=float(exaggeration),
                n_features=int(n_features))


def project(X, ref):
    """New rows in the neighbour space of the fit."""
    Z = X if ref['W'] is None else X @ ref['W']
    if ref['b'] is not None:
        Z = Z - ref['b']
    return np.ascontiguousarray(Z, np.float32)


# ---- repulsion field of the fitted map ----

class Field:
    """sum_j 1 / (1 + |y - y_j|^2) and sum_j (y - y_j) / (1 + |y - y_j|^2)^2 over the fitted positions y_j, on a regular
    grid over the map (points spread onto the grid nodes, kernels applied by FFT), read by linear interpolation.
    `z` is the mean over the fitted points of the first sum without the point itself: the normalisation of the
    repulsion in the fitted map."""

    def __init__(self, Y):
        from scipy import fft
        Y = np.asarray(Y, np.float64)
        n, dim = Y.shape
        h0, gmax = GRID[dim]
        lo, hi = Y.min(0), Y.max(0)
        pad = 2.0 + 0.05 * float((hi - lo).max())
        lo, hi = lo - pad, hi + pad
        h = max(h0, float((hi - lo).max()) / (gmax - 1))
        G = np.minimum(np.ceil((hi - lo) / h).astype(np.int64) + 1, gmax)
        G = np.maximum(G, 2)
        self.lo, self.h, self.G, self.dim = lo, h, G, dim
        self.corners = np.array(list(itertools.product((0, 1), repeat=dim)), np.int64)        # [2^dim, dim]
        self.strides = np.array([int(np.prod(G[a + 1:])) for a in range(dim)], np.int64)
        i0, wts = self._cell(Y)
        flat = (i0 @ self.strides)[:, None] + (self.corners @ self.strides)[None, :]
        rho = np.bincount(flat.ravel(), weights=wts.ravel(), minlength=int(np.prod(G))).reshape(G)
        S = [fft.next_fast_len(int(2 * g - 1), real=True) for g in G]
        ax = [np.where(np.arange(s) <= s // 2, np.arange(s), np.arange(s) - s) * h for s in S]
        r = np.meshgrid(*ax, indexing='ij')
        q = 1.0 / (1.0 + sum(a * a for a in r))
        fr = fft.rfftn(rho, S)
        # spreading a point over the corners of its cell and reading between nodes each smooth the kernels (a
        # triangle of one cell per axis); dividing by the transform of both takes most of that out again
        for a_, s_ in enumerate(S):
            m_ = np.fft.rfftfreq(s_) if a_ == dim - 1 else np.fft.fftfreq(s_)
            fr = fr / (np.sinc(m_) ** 4).reshape([-1 if b_ == a_ else 1 for b_ in range(dim)])
        crop = tuple(slice(0, int(g)) for g in G)
        out = [fft.irfftn(fr * fft.rfftn(q), S)[crop]]
        q2 = q * q
        for a in range(dim):
            out.append(fft.irfftn(fr * fft.rfftn(r[a] * q2), S)[crop])
        self.values = np.stack([o.ravel() for o in out], 1).astype(np.float32)                  # [nodes, 1 + dim]
        # a point's own share in the first sum (it was spread over the corners of its cell)
        dc = self.corners[:, None, :] - self.corners[None, :, :]
        kc = 1.0 / (1.0 + (dc * dc).sum(2) * h * h)
        own = np.einsum('nc,cd,nd->n', wts, kc, wts)
        self.z = float(max((self.read(Y)[:, 0].astype(np.float64) - own).mean(), 1e-12))

    def _cell(self, Y):
        """Lower corner of every point's cell [m, dim] and its weights on the cell's corners [m, 2^dim]."""
        u = (Y - self.lo) / self.h
        u = np.minimum(np.maximum(u, 0.0), self.G - 1.0)
        i0 = np.minimum(u.astype(np.int64), self.G - 2)
        f = u - i0
        w = np.ones((len(Y), len(self.corners)), Y.dtype)
        for a in range(self.dim):
            w *= np.where(self.corners[None, :, a] == 1, f[:, a:a + 1], 1.0 - f[:, a:a + 1])
        return i0, w

    def read(self, Y):
        """[m, 1 + dim]: the two sums at the positions Y (positions outside the grid read its edge)."""
        i0, w = self._cell(Y)
        base = i0 @ self.strides
        out = np.zeros((len(Y), self.values.shape[1]), Y.dtype)
        for c, off in enumerate(self.corners @ self.strides):
            out += w[:, c:c + 1] * self.values[base + off]
        return out

    def clamp(self, Y):
        return np.minimum(np.maximum(Y, self.lo), self.lo + (self.G - 1) * self.h)


# ---- CPU search and iterations ----

def _index(ref, cache, threads):
    """Search structure over the fitted points (built on first use, kept in `cache`)."""
    if 'index' in cache:
        return cache['index']
    X = ref['X']
    n, d = X.shape
    if d <= 10:
        from scipy.spatial import cKDTree
        idx = ('tree', cKDTree(X, leafsize=24))
    else:
        import faiss
        faiss.omp_set_num_threads(int(threads))
        if n <= FLAT_MAX:
            ix = faiss.IndexFlatL2(d)
        else:
            nlist = int(round(n ** 0.5))
            ix = faiss.IndexIVFFlat(faiss.IndexFlatL2(d), d, nlist)
            ix.cp.seed = 0; ix.cp.niter = 10; ix.cp.max_points_per_centroid = 64
            ix.train(X)
            ix.nprobe = max(8, nlist // 20)
        ix.add(X)
        idx = ('faiss', ix)
    cache['index'] = idx
    return idx


def neighbours_np(Z, ref, cache, threads):
    """(indices [m, k], distances [m, k]) of the k nearest fitted points, nearest first. The distances are recomputed
    from the coordinate differences (the search's own lose precision near zero)."""
    X, k = ref['X'], ref['k']
    kind, ix = _index(ref, cache, threads)
    m = len(Z)
    I = np.empty((m, k), np.int64); D = np.empty((m, k), np.float32)
    if kind == 'faiss':
        import faiss
        faiss.omp_set_num_threads(int(threads))
    for s in range(0, m, CHUNK):
        z = Z[s:s + CHUNK]
        if kind == 'tree':
            i = ix.query(z, k, workers=int(threads))[1].reshape(len(z), k)
        else:
            i = ix.search(z, k)[1]
            bad = np.flatnonzero((i < 0).any(1))
            if len(bad):                 # inverted lists with too few points near a row: search that row exactly
                import faiss
                flat = cache.get('flat')
                if flat is None:
                    flat = cache['flat'] = faiss.IndexFlatL2(X.shape[1]); flat.add(X)
                i[bad] = flat.search(z[bad], k)[1]
        d = np.empty(i.shape, np.float32)
        for t in range(0, len(z), 256):
            d[t:t + 256] = np.sqrt(((z[t:t + 256, None, :] - X[i[t:t + 256]]) ** 2).sum(2))
        o = np.argsort(d, axis=1, kind='stable')
        I[s:s + CHUNK] = np.take_along_axis(i, o, 1); D[s:s + CHUNK] = np.take_along_axis(d, o, 1)
    return I, D


def affinities_np(D, ref, threads):
    """Rows of affinities to the neighbours (sum 1), with fit's weights."""
    from anchormap import _cpu_kernels as CK
    ws = CK.fuzzy_rows(D, ref['close'], threads).astype(np.float64)
    wb = CK.perplexity_rows(D, ref['perplexity'], threads).astype(np.float64)
    mix = ref['local_mix']
    w = mix * ws / ws.sum(1, keepdims=True) + (1 - mix) * wb / wb.sum(1, keepdims=True)
    if ref['top'] and ref['top'] < w.shape[1]:
        w = w[:, :ref['top']]
        w = w / w.sum(1, keepdims=True)
    return w.astype(np.float32)


def novelty(I, D, ref):
    c = ref['close']
    own = D[:, :c].astype(np.float64).mean(1)
    typical = ref['scale'][I[:, :c]].astype(np.float64).mean(1)
    return (own / np.maximum(typical, 1e-30)).astype(np.float32)


def place_np(I, P, ref, field, n_iter=N_ITER):
    """Positions of the rows with neighbours I and affinities P."""
    Yr = ref['Y']
    m, dim = len(I), Yr.shape[1]
    kp = P.shape[1]
    ex, z = np.float32(ref['exaggeration']), np.float32(field.z)
    out = np.empty((m, dim), np.float32)
    for s in range(0, m, CHUNK):
        ny = Yr[I[s:s + CHUNK, :kp]]                          # [c, k, dim]
        p = P[s:s + CHUNK]
        y = (p[:, :, None] * ny).sum(1)
        v = np.zeros_like(y); gains = np.ones_like(y)
        for _ in range(n_iter):
            diff = y[:, None, :] - ny
            pw = p / (1.0 + (diff * diff).sum(2))
            f = field.read(y)
            g = ex * (pw[:, :, None] * diff).sum(1) - f[:, 1:] / z
            gains = np.where((g > 0) != (v > 0), gains + 0.2, gains * 0.8)
            np.maximum(gains, 0.01, out=gains)
            v = MOMENTUM * v - LR * gains * g
            nv = np.sqrt((v * v).sum(1, keepdims=True))
            v *= np.minimum(1.0, MAX_STEP / np.maximum(nv, 1e-12))
            y = field.clamp(y + v).astype(np.float32)
        out[s:s + CHUNK] = y
    return out


def transform(X, ref, device, cache, threads=None, n_iter=N_ITER):
    """(positions [m, dim] float32, novelty [m] float32) of the rows X (validated, float32)."""
    Z = project(X, ref)
    field = cache.get('field')
    if field is None:
        field = cache['field'] = Field(ref['Y'])
    if device == 'cuda':
        from anchormap import _transform_gpu as TG
        I, D, Y = TG.place(Z, ref, field, cache, n_iter)
    else:
        from anchormap import _cpu_kernels as CK
        threads = int(threads or CK.default_threads())
        I, D = neighbours_np(Z, ref, cache, threads)
        Y = place_np(I, affinities_np(D, ref, threads), ref, field, n_iter)
    same = D[:, 0] <= SAME_ROW * ref['scale'][I[:, 0]]
    Y[same] = ref['Y'][I[same, 0]]
    return Y, novelty(I, D, ref)
