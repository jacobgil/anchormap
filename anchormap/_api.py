"""AnchorMap: scikit-learn style estimator."""
import os
import sys
import time
import warnings

import numpy as np

from anchormap import _coldstart, _cuda
from anchormap._params import PRESETS, PUBLIC_DEFAULTS, internal, fit_to_n, adapt_to_n

# Settings the CUDA library (_cuda) has no part in; any other setting must be at its default for a fit to run there.
_ANY_VALUE = ('preset', 'device', 'n_components', 'n_jobs', 'random_state', 'verbose')
_BY_SIZE = ('perplexity', 'n_neighbors', 'local_mix')       # 2-D: a given value is kept at every size, the default is not: only None is the default
_GLOBAL_KEYS = ('global_weight', 'global_fade', 'global_target', 'cluster_weight', 'rigid', 'heads', 'snap_threshold')


def _gpu_problem():
    """Why the GPU engine cannot run here: None (it can), 'absent' (no CUDA device, PyTorch or Triton), or the error
    of a GPU that is there but unusable. Triton compiles a small driver module the first time it is used, which needs
    a C compiler; minimal containers often have none."""
    try:
        import torch
        if not torch.cuda.is_available():
            return 'absent'
        from triton.runtime.driver import driver
    except Exception:
        return 'absent'
    try:
        getattr(driver.active.utils, 'load_binary', None)      # builds the module, or loads the cached one
    except Exception as exc:
        return f'{type(exc).__name__}: {exc}'
    return None


class NotFittedError(ValueError, AttributeError):
    """transform was called before fit (same base classes as scikit-learn's NotFittedError)."""


def _cuda_available():
    return _gpu_problem() is None


class AnchorMap:
    """2-D or 3-D embedding that keeps local neighbourhoods (t-SNE quality) and the global layout of the data.

    Parameters (None = the preset's value)
    ----------
    preset : 'default' | 'global' | 'local'
        'default': local neighbourhoods and the global layout together (global weight 12). 'global': stronger
        global structure for some local detail (global weight 21). 'local': plain t-SNE objective from the
        centres-first start layout (global terms off).
    device : 'auto' | 'cuda' | 'cpu'
        'auto' uses the GPU when there is one, else the CPU engine. On the GPU, fits at default settings run on the package's
        own CUDA library (Linux on x86-64; it needs the NVIDIA driver only), everything else on the PyTorch + Triton engine.
    perplexity : float, default 30 to 60
        Wide neighbourhood scale (t-SNE perplexity over n_neighbors nearest neighbours). When neither it nor
        n_neighbors is given, 2-D maps with global terms use 30 up to 5,000 points, 60 from 20,000 and values in
        between for sizes in between; a given value is used as it is.
    n_neighbors : int, default 90 to 180
        Neighbours per point in the affinity graph (3 x perplexity).
    local_neighbors : int, default 15
        Close neighbourhood (UMAP-style weights) mixed into the affinities.
    local_mix : float, default 0.5
        Share of the close-neighbourhood weights in the affinities (2-D maps with global terms: 0.44 from 20,000 points).
    early_iters, n_iter : int, default 25, 350
        Early exaggeration iterations and main iterations.
    early_exaggeration : float, default 12
    late_exaggeration : 'auto' or float, default 1.1
        Attraction factor in the main phase ('auto': from the intrinsic dimension, 1 to 3).
    global_weight : float
        Weight of the point-level global term (correlation of map and data distances to random landmarks). The
        global terms ramp in over the first 50 main iterations, then stay at full weight.
    global_fade : float
        Fraction of the run at the end over which the global terms fade to zero (0 = off).
    global_target : 'sheet' | 'test' | 'auto' | 'euclidean' | 'geodesic'
        Data distances the global term follows. 'sheet' (default): straight-line distances with a share of geodesic
        distances, larger when the data look like a folded sheet. 'test': straight-line distances unless a short measured test shows
        geodesic (kNN-graph) distances give better local quality; 'auto': blend by intrinsic dimension.
    cluster_weight : float
        Weight of the cluster-level global term (distances between cluster means, 16 e-means clusterings).
    rigid : float
        Rigid cluster moves toward the data's cluster layout (0 = off).
    heads : float
        Cluster heads (GPU engine only): small classifiers that keep clusters separable early in the main phase.
    snap_threshold : float
        Points farther than this many neighbourhood spreads from their neighbours' mean jump back (0 = off).
    n_centers : int, default 1024
        Micro-centres for the start layout and the cluster terms.
    pca_dim : int, default 256
        PCA dimensions for the global terms and centres.
    denoise : bool or 'auto', default False
        Keep only the principal components above the Marchenko-Pastur noise edge before embedding. For data with many
        noisy features (e.g. few samples, thousands of features). 'auto': only when a few points are near neighbours
        of most others (hubs), a sign that noise dominates the distances.
    polish : bool, default True
        Local refinement of the finished 2-D map: in small overlapping windows, then a step that raises neighbour recall
        at sizes from 1 to 120 neighbours.
    n_jobs : int or None
        CPU threads (None = all available).
    n_components : 2 or 3, default 2
    random_state : int, default 0
        The CPU engine repeats a map exactly for a given seed and thread count. On the GPU the same seed can give a slightly
        different map, which may also come out mirrored or rotated.
    verbose : bool

    Attributes after fit
    --------------------
    embedding_ : (n, n_components) array
    device_ : 'cuda' or 'cpu'
    info_ : dict (intrinsic dimension, chosen global target, timing; 'engine': 'cuda' library, 'triton' or 'cpu')
    n_features_in_ : int

    Methods
    -------
    fit(X), fit_transform(X) : embed X.
    transform(X_new, return_novelty=False) : place new rows on the fitted map, which stays as it is. A fitted model
        keeps its data in the space of the neighbour search (at most 256 numbers per row on the GPU engine) for this.
    """

    def __init__(self, preset='default', device='auto', perplexity=None, n_neighbors=None, local_neighbors=None,
                 local_mix=None, early_iters=None, n_iter=None, early_exaggeration=None, late_exaggeration=None,
                 global_weight=None, global_fade=None, global_target=None, cluster_weight=None, rigid=None, heads=None,
                 snap_threshold=None, n_centers=None, pca_dim=None, denoise=None, polish=None, n_components=2, n_jobs=None, random_state=0,
                 verbose=False):
        self.preset = preset; self.device = device
        self.perplexity = perplexity; self.n_neighbors = n_neighbors; self.local_neighbors = local_neighbors
        self.local_mix = local_mix; self.early_iters = early_iters; self.n_iter = n_iter
        self.early_exaggeration = early_exaggeration; self.late_exaggeration = late_exaggeration
        self.global_weight = global_weight; self.global_fade = global_fade; self.global_target = global_target
        self.cluster_weight = cluster_weight; self.rigid = rigid; self.heads = heads
        self.snap_threshold = snap_threshold; self.n_centers = n_centers; self.pca_dim = pca_dim
        self.denoise = denoise; self.polish = polish
        self.n_components = n_components; self.n_jobs = n_jobs; self.random_state = random_state
        self.verbose = verbose

    # scikit-learn compatible parameter access (no scikit-learn dependency)
    def get_params(self, deep=True):
        import inspect
        return {k: getattr(self, k) for k in inspect.signature(type(self).__init__).parameters if k != 'self'}

    def set_params(self, **params):
        for k, v in params.items():
            if k not in self.get_params():
                raise ValueError(f'unknown parameter {k!r}')
            setattr(self, k, v)
        return self

    def __repr__(self):
        changed = {k: v for k, v in self.get_params().items()
                   if v is not None and not (k, v) in (('preset', 'default'), ('device', 'auto'), ('n_components', 2),
                                                        ('random_state', 0), ('verbose', False))}
        return f"AnchorMap({', '.join(f'{k}={v!r}' for k, v in changed.items())})"

    def resolved_params(self):
        """The public parameters after applying the preset."""
        if self.preset not in PRESETS:
            raise ValueError(f'preset must be one of {tuple(PRESETS)}, got {self.preset!r}')
        pub = dict(PUBLIC_DEFAULTS, **PRESETS[self.preset])
        for k in pub:
            v = getattr(self, k)
            if v is not None:
                pub[k] = v
        pub['random_state'] = 0 if self.random_state is None else int(self.random_state)
        return pub

    def _library(self, X):
        """Whether the CUDA library makes this fit: a map at default settings, on a machine it runs on, inside its limits."""
        if self.device not in ('auto', 'cuda') or self.preset != 'default' or self.n_components not in (2, 3):
            return False
        default = dict(PUBLIC_DEFAULTS, **PRESETS['default'])
        for k, v in self.get_params().items():
            if k not in _ANY_VALUE and v is not None and ((k in _BY_SIZE and self.n_components == 2) or isinstance(v, str) != isinstance(default[k], str) or v != default[k]):
                return False
        return _cuda.takes(np.shape(X)) and _cuda.problem() is None

    def _why_not_library(self, shape):
        """What keeps this fit off the CUDA library on a machine where the library works."""
        if len(shape) == 2 and shape[0] > _cuda.MAX_ROWS:
            return f'it has {shape[0]:,} rows, and the built-in CUDA library takes at most {_cuda.MAX_ROWS:,}'
        if len(shape) == 2 and shape[1] > _cuda.MAX_COLUMNS:
            return f'it has {shape[1]:,} columns, and the built-in CUDA library takes at most {_cuda.MAX_COLUMNS:,}'
        return 'the built-in CUDA library only runs fits at default settings'

    def _device(self, shape=()):
        if self.device == 'auto':
            problem = _gpu_problem()
            if problem == 'absent' and _cuda.problem() is None:
                warnings.warn(f'This fit runs on the CPU although there is a usable GPU: {self._why_not_library(shape)}. '
                              "The other GPU engine needs PyTorch with CUDA and Triton; install both to use the GPU here, or pass "
                              "device='cpu' to silence this warning.", RuntimeWarning, stacklevel=3)
            if problem not in (None, 'absent'):
                warnings.warn(f'AnchorMap runs on the CPU: the GPU engine could not start ({problem}). Installing a C '
                              'compiler (for example gcc) usually fixes this.', RuntimeWarning, stacklevel=3)
            return 'cpu' if problem else 'cuda'
        if self.device not in ('cuda', 'cpu'):
            raise ValueError(f"device must be 'auto', 'cuda' or 'cpu', got {self.device!r}")
        if self.device == 'cuda':
            problem = _gpu_problem()
            if problem == 'absent':
                own = _cuda.problem()
                raise RuntimeError("device='cuda' needs PyTorch with CUDA and Triton for this fit ("
                                   + (f"the package's own CUDA library cannot be used: {own})" if own else f'{self._why_not_library(shape)})'))
            if problem:
                raise RuntimeError(f"device='cuda': the GPU engine could not start ({problem}). Installing a C compiler "
                                   '(for example gcc) usually fixes this.')
        return self.device

    def fit_transform(self, X, y=None):
        if self.n_components not in (2, 3):
            raise ValueError(f'n_components must be 2 or 3, got {self.n_components!r}')
        pub = self.resolved_params()
        t0 = time.perf_counter()
        log = (lambda s: print(s, file=sys.stderr, flush=True)) if self.verbose else None
        if not hasattr(X, 'toarray') and not hasattr(X, 'shape'):
            X = np.asarray(X)
        if self._library(X):
            try:
                Y, info, ref = _cuda.fit(X if hasattr(X, 'toarray') else np.asarray(X), pub['random_state'] % 2**64, log, int(self.n_components))
            except RuntimeError as exc:
                if _out_of_memory(exc):
                    raise
                warnings.warn(f'the CUDA library failed ({exc}); this fit runs on another engine', RuntimeWarning, stacklevel=2)
            else:
                self._ref, self._cache = ref, {}
                self.embedding_, self.device_, self.n_features_in_ = Y, 'cuda', ref['n_features']
                self.info_ = dict(info, engine='cuda', seconds=time.perf_counter() - t0)
                return Y
        dev = self._device(np.shape(X))
        if dev == 'cuda':
            _coldstart.start()
        X, centre, scale = _check_array(X, _to_gpu if dev == 'cuda' else lambda a: a)
        p = internal(pub, dev)
        prep, inv, basis = {}, None, {}
        n_features = X.shape[1]
        if dev == 'cuda':
            import torch
            from anchormap._prep import dedupe, denoise
            with torch.no_grad():
                X, inv = dedupe(X)
                if p['denoise']:
                    X, prep['hubness'], prep['noise_rank'] = denoise(X, p['denoise'], basis=basis)
                prep['distinct'] = len(X)
        else:
            from anchormap._prep_cpu import dedupe_np, denoise_np
            X, inv = dedupe_np(X); prep['distinct'] = len(X)
            if p['denoise']:
                X, prep['hubness'], prep['noise_rank'] = denoise_np(X, p['denoise'], basis=basis)
        p = fit_to_n(p, len(X))
        p['dim'] = int(self.n_components)
        if p['dim'] == 2 and p['global_weight'] > 0:
            p = adapt_to_n(p, len(X), [k for k in ('perplexity', 'n_neighbors', 'local_mix') if getattr(self, k) is not None])
        if dev == 'cuda':
            from anchormap._gpu import fit_gpu
            Y, info = fit_gpu(X, p, threads=self.n_jobs, log=log)
            if inv is not None:
                inv = inv.cpu().numpy()
        else:
            from anchormap._cpu import fit_cpu
            Y, info = fit_cpu(X, p, threads=self.n_jobs, log=log)
        from anchormap._transform import make_reference
        Y = np.asarray(Y, dtype=np.float32)
        # for transform: the distinct rows in the space of the neighbour search, their positions, the map onto that space
        self._ref = make_reference(info.pop('_ref'), basis, Y, p, info['late_exaggeration'], n_features)
        self._ref.update(centre=centre, scale_in=scale)
        self._cache = {}
        if inv is not None:
            Y = Y[inv]
        info.update(prep)
        info.update(engine='triton' if dev == 'cuda' else 'cpu', seconds=time.perf_counter() - t0)
        self.embedding_ = Y
        self.device_ = dev
        self.info_ = info
        self.n_features_in_ = n_features
        return self.embedding_

    def fit(self, X, y=None):
        self.fit_transform(X)
        return self

    def transform(self, X, return_novelty=False):
        """Positions of new rows on the fitted map. The fitted map does not move.

        Each row gets its nearest fitted points (same preparation, PCA and neighbour weights as in fit), starts at
        their weighted mean position and is then moved by the attraction to them and the repulsion from the fitted
        points. On 2-D maps it is finally placed at the densest spot of its closest neighbours' positions and refined
        as fit's polish refines a fitted point. On 3-D maps (which fit does not polish) it starts at that densest
        spot instead, and is placed there again at the end only where the map is denser than the forces resolve.
        Rows do not act on each other: the position of a row is the same whatever else is in X. Rows that equal a
        fitted row (to rounding) get that row's position, so `transform` of the fitted data returns `embedding_`.
        Nothing is random.

        X must have the columns of the fitted data, prepared in the same way (scaling, normalisation).

        return_novelty : bool, default False
            Also return, per row, its mean distance to its `local_neighbors` nearest fitted points divided by the mean
            of that same distance for those points within the fitted data. About 1 for rows like the fitted data;
            large values mark rows that resemble nothing in the fit. Such rows are still placed beside their nearest
            fitted points, so check this score before reading their position.

        Returns (m, n_components) float32 positions, or (positions, novelty) with novelty an (m,) float32 array.
        """
        ref = getattr(self, '_ref', None)
        if ref is None:
            raise NotFittedError('this AnchorMap is not fitted yet: call fit or fit_transform before transform')
        if hasattr(X, 'toarray'):
            raise TypeError('sparse input: convert to a dense array, prepared like the fitted data')
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError(f'X must be 2-D (n_samples, n_features), got shape {X.shape}')
        if X.shape[1] != ref['n_features']:
            raise ValueError(f'X has {X.shape[1]} features, the fitted data had {ref["n_features"]}')
        X = _to_float32(X, ref.get('centre'), ref.get('scale_in', 1.0))
        if not np.isfinite(X).all():
            raise ValueError('X contains NaN or infinite values')
        from anchormap import _transform as T
        if len(X) == 0:
            Y, nov = np.empty((0, ref['Y'].shape[1]), np.float32), np.empty(0, np.float32)
        else:
            if getattr(self, '_cache', None) is None:
                self._cache = {}
            Y, nov = self._place_library(X, ref) or T.transform(X, ref, self._transform_device(), self._cache, threads=self.n_jobs)
        return (Y, nov) if return_novelty else Y

    def _place_library(self, X, ref):
        """transform by the CUDA library; None where it does not serve this model or this machine."""
        if self.device_ != 'cuda' or not _cuda.places(ref) or _cuda.problem() is not None:
            return None
        from anchormap import _transform as T
        try:
            return _cuda.place(T.project(X, ref), ref, self._cache)
        except RuntimeError as exc:
            if _out_of_memory(exc):
                raise
            warnings.warn(f'the CUDA library failed ({exc}); transform runs on another engine', RuntimeWarning, stacklevel=3)
            return None

    def _transform_device(self):
        """The engine of the fit, or the CPU when the model was fitted on a GPU and none is available now."""
        if self.device_ != 'cuda':
            return 'cpu'
        try:
            import torch
            return 'cuda' if torch.cuda.is_available() else 'cpu'
        except Exception:
            return 'cpu'

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop('_cache', None)          # search structure and repulsion grid: rebuilt on the first transform
        return state


def _out_of_memory(exc):
    return type(exc).__name__ == 'OutOfMemoryError'


def _to_gpu(a):
    import torch
    return torch.as_tensor(a, device='cuda')


def _column_means(X, rows=65536):
    """Column means of X in float64, summed after a shift by the first row (row blocks: no float64 copy of the input)."""
    first = np.asarray(X[0], np.float64); s = np.zeros(X.shape[1])
    for a in range(0, len(X), rows):
        s += (np.asarray(X[a:a + rows], np.float64) - first).sum(0)
    return first + s / len(X)


def _to_float32(X, centre=None, scale=1.0, rows=65536):
    """(X - centre) * scale as float32, computed in float64 when there is anything to compute."""
    if centre is None and scale == 1.0:
        return np.ascontiguousarray(X, np.float32)
    out = np.empty(X.shape, np.float32); centre = 0.0 if centre is None else centre
    with np.errstate(over='ignore', invalid='ignore'):          # the caller checks for values that are not finite
        for a in range(0, len(X), rows):
            out[a:a + rows] = (np.asarray(X[a:a + rows], np.float64) - centre) * scale
    return out


def _largest(a):
    """Largest absolute value of an array or tensor; not finite when one of the values is not."""
    lo, hi = float(a.min()), float(a.max())
    return abs(lo) + abs(hi) if not (np.isfinite(lo) and np.isfinite(hi)) else max(abs(lo), abs(hi))


RANGE = 1e9              # data whose largest value lies outside [1 / RANGE, RANGE] is rescaled: products of its distances leave float32


def _check_array(X, put=lambda a: a):
    """(X as float32, centre or None, scale): the first is put((X - centre) * scale), put: the copy to the GPU or nothing. Input that
    float32 does not hold exactly (float64, wide integers) is centred in float64 before the conversion: float32 would round away the
    differences between values far from zero."""
    if hasattr(X, 'toarray'):
        raise TypeError('sparse input: convert to a dense array (or reduce it, e.g. TruncatedSVD to 100 dimensions)')
    X = np.asarray(X)
    if X.dtype.kind not in 'fiub':
        X = np.asarray(X, np.float64)           # lists of mixed numbers, objects; raises when a value is not a number
    if X.ndim != 2:
        raise ValueError(f'X must be 2-D (n_samples, n_features), got shape {X.shape}')
    if len(X) < 16:
        raise ValueError(f'AnchorMap needs at least 16 samples, got {len(X)}')
    if X.shape[1] == 0:
        raise ValueError('X has no features')
    with np.errstate(over='ignore', invalid='ignore'):
        centre = None if np.can_cast(X.dtype, np.float32) else _column_means(X)
        out = put(_to_float32(X, centre)); top = _largest(out)
        if not np.isfinite(top):            # NaN, infinite, or finite in float64 and too large for float32
            top = _largest(X.astype(np.float64) - (0.0 if centre is None else centre))
    if not np.isfinite(top):
        raise ValueError('X contains NaN or infinite values')
    scale = 1.0 if top == 0 or 1 / RANGE <= top <= RANGE else 2.0 ** -round(np.log2(top))
    if scale != 1.0:
        out = put(_to_float32(X, centre, scale))
    if bool((out[0] == out[1]).all()) and bool((out == out[0]).all()):
        raise ValueError('all rows of X are identical')
    return out, centre, scale
