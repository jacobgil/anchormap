"""AnchorMap: scikit-learn style estimator."""
import os
import sys
import time
import warnings

import numpy as np

from anchormap._params import PRESETS, PUBLIC_DEFAULTS, internal, fit_to_n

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


def _cuda_available():
    return _gpu_problem() is None


class AnchorMap:
    """2-D embedding that keeps local neighbourhoods (t-SNE quality) and the global layout of the data.

    Parameters (None = the preset's value)
    ----------
    preset : 'default' | 'global' | 'local'
        'default': local neighbourhoods and the global layout together (global weight 15). 'global': stronger
        global structure for some local detail (global weight 21). 'local': plain t-SNE objective from the
        centres-first start layout (global terms off).
    device : 'auto' | 'cuda' | 'cpu'
        'auto' uses the GPU engine when CUDA (PyTorch + Triton) is available, else the CPU engine.
    perplexity : float, default 30
        Wide neighbourhood scale (t-SNE perplexity over n_neighbors nearest neighbours).
    n_neighbors : int, default 90
        Neighbours per point in the affinity graph.
    local_neighbors : int, default 15
        Close neighbourhood (UMAP-style weights) mixed into the affinities.
    local_mix : float, default 0.5
        Share of the close-neighbourhood weights in the affinities.
    early_iters, n_iter : int, default 25, 350
        Early exaggeration iterations and main iterations.
    early_exaggeration : float, default 12
    late_exaggeration : 'auto' or float, default 1
        Attraction factor in the first half of the main phase ('auto': from the intrinsic dimension, 1 to 3).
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
        Short local refinement of the finished 2-D map in small overlapping windows.
    n_jobs : int or None
        CPU threads (None = all available).
    random_state : int, default 0
    verbose : bool

    Attributes after fit
    --------------------
    embedding_ : (n, 2) array
    device_ : 'cuda' or 'cpu'
    info_ : dict (intrinsic dimension, chosen global target, timing)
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

    def _device(self):
        if self.device == 'auto':
            problem = _gpu_problem()
            if problem not in (None, 'absent'):
                warnings.warn(f'AnchorMap runs on the CPU: the GPU engine could not start ({problem}). Installing a C '
                              'compiler (for example gcc) usually fixes this.', RuntimeWarning, stacklevel=3)
            return 'cpu' if problem else 'cuda'
        if self.device not in ('cuda', 'cpu'):
            raise ValueError(f"device must be 'auto', 'cuda' or 'cpu', got {self.device!r}")
        if self.device == 'cuda':
            problem = _gpu_problem()
            if problem == 'absent':
                raise RuntimeError("device='cuda' needs PyTorch with CUDA and Triton")
            if problem:
                raise RuntimeError(f"device='cuda': the GPU engine could not start ({problem}). Installing a C compiler "
                                   '(for example gcc) usually fixes this.')
        return self.device

    def fit_transform(self, X, y=None):
        if self.n_components not in (2, 3):
            raise ValueError(f'n_components must be 2 or 3, got {self.n_components!r}')
        X = _check_array(X)
        dev = self._device()
        pub = self.resolved_params()
        t0 = time.perf_counter()
        p = internal(pub, dev)
        prep, inv = {}, None
        if dev == 'cuda':
            import torch
            from anchormap._prep import dedupe, denoise
            with torch.no_grad():
                X = torch.as_tensor(X, device='cuda')
                X, inv = dedupe(X)
                if p['denoise']:
                    X, prep['hubness'], prep['noise_rank'] = denoise(X, p['denoise'])
                prep['distinct'] = len(X)
        else:
            from anchormap._prep_cpu import dedupe_np, denoise_np
            X, inv = dedupe_np(X); prep['distinct'] = len(X)
            if p['denoise']:
                X, prep['hubness'], prep['noise_rank'] = denoise_np(X, p['denoise'])
        p = fit_to_n(p, len(X))
        p['dim'] = int(self.n_components)
        log = (lambda s: print(s, file=sys.stderr, flush=True)) if self.verbose else None
        if dev == 'cuda':
            from anchormap._gpu import fit_gpu
            Y, info = fit_gpu(X, p, threads=self.n_jobs, log=log)
            if p.get('polish') and p['dim'] == 2:
                import torch
                from anchormap._wpolish import wpolish
                with torch.no_grad():
                    Y = wpolish(torch.as_tensor(X, device='cuda'), torch.as_tensor(np.asarray(Y, np.float32), device='cuda'), **p['polish']).cpu().numpy()
            if inv is not None:
                Y = np.asarray(Y)[inv.cpu().numpy()]
        else:
            from anchormap._cpu import fit_cpu
            Y, info = fit_cpu(X, p, threads=self.n_jobs, log=log)
            if inv is not None:
                Y = np.asarray(Y)[inv]
        info.update(prep)
        info['seconds'] = time.perf_counter() - t0
        self.embedding_ = np.asarray(Y, dtype=np.float32)
        self.device_ = dev
        self.info_ = info
        return self.embedding_

    def fit(self, X, y=None):
        self.fit_transform(X)
        return self


def _check_array(X):
    if hasattr(X, 'toarray'):
        raise TypeError('sparse input: convert to a dense array (or reduce it, e.g. TruncatedSVD to 100 dimensions)')
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError(f'X must be 2-D (n_samples, n_features), got shape {X.shape}')
    if len(X) < 16:
        raise ValueError(f'AnchorMap needs at least 16 samples, got {len(X)}')
    if not np.isfinite(X).all():
        raise ValueError('X contains NaN or infinite values')
    return np.ascontiguousarray(X)
