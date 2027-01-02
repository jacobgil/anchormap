"""The CUDA library: 2-D and 3-D fits with the global terms and `transform`, on the GPU without PyTorch or Triton.

A shared library with its own kernels (sources in cuda/ of the repository). It looks up the functions of the installed NVIDIA driver at run
time and is called with NumPy arrays through ctypes. `_api.py` asks here first; whatever the library does not do, or a machine it cannot run
on, goes to the PyTorch / Triton engine as before. Wheels for Linux on x86-64 carry the library; no other platform has it.

    problem()        None, or why the library cannot run here
    takes(shape)     whether an input of this shape is inside its limits
    misses(pub)      the setting it does not take, or None
    places(ref)      whether it can place new rows on this fitted map
    fit, place       the work
"""
import glob
import hashlib
import os
import platform
import subprocess
import sys
import threading

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'cuda')       # in a source checkout only
MAX_ROWS = 1 << 24             # an edge keeps the number of its point and its weight in 32 bits; GPU memory (about 2.7 GB per million rows in 2-D) ends most fits earlier
MAX_COLUMNS = 16384            # column sums pass through a buffer of this size
MAX_NEIGHBOURS = 240           # per row, in fit and transform
MAX_CLOSE = 32                 # local_neighbors: one lane of a warp each
MAX_CENTRES = 1024
KEEP = 256 << 20               # bytes of GPU memory kept for the next call; what a call took beyond that goes back to the driver
FLAGS = ['-std=c++17', '-O3', '-march=x86-64-v2', '-fPIC', '-shared']

_lock = threading.RLock()      # the library has one stream of work and one error text: one fit or transform at a time
_state = {}                    # 'problem' and the process that started the library


def _library():
    """Path of the library, compiled in a source checkout on first use; raises when there is none."""
    if not (sys.platform == 'linux' and platform.machine().lower() in ('x86_64', 'amd64')):
        raise RuntimeError('no build for this platform')
    built = sorted(glob.glob(os.path.join(HERE, '_library*.so')))
    if built:
        return built[0]
    code = os.path.join(SOURCES, 'kernels.fatbin'); src = [os.path.join(SOURCES, 'src', f) for f in ('rt.h', 'engine.cpp', 'fit.inc', 'rt.cpp', 'loop3.inc')]
    if os.environ.get('ANCHORMAP_NO_BUILD') == '1' or not all(map(os.path.isfile, [code] + src)):
        raise RuntimeError('the package was installed without it')
    tag = hashlib.sha1(b''.join(open(f, 'rb').read() for f in [code] + src) + ' '.join(FLAGS).encode()).hexdigest()[:12]
    folder = os.environ.get('ANCHORMAP_NATIVE_BUILD', os.path.join(os.path.dirname(HERE), '_native', '_build'))
    so = os.path.join(folder, f'libanchor_cuda_{tag}.so')
    if not os.path.exists(so):
        os.makedirs(folder, exist_ok=True); tmp = f'{so}.{os.getpid()}.tmp'
        subprocess.run([os.environ.get('CXX', 'g++'), *FLAGS, '-I' + os.path.join(SOURCES, 'include'), f'-DFATBIN="{code}"', src[3], src[1], '-o', tmp, '-ldl'],
                       check=True, capture_output=True)
        os.replace(tmp, so)
    return so


def problem():
    """Why the library cannot run here (None: it can). Loads it and starts the driver on the first call."""
    if os.environ.get('ANCHORMAP_CUDA_LIBRARY') == '0':
        return 'switched off (ANCHORMAP_CUDA_LIBRARY=0)'
    if _state.get('pid', os.getpid()) != os.getpid():
        return 'the process was forked after the library had started'
    torch = sys.modules.get('torch')
    if torch is not None:
        try:
            if torch.cuda.is_initialized() and torch.cuda.current_device() != 0:
                return 'PyTorch works on another GPU than the first'         # the library takes the first; the other engine follows PyTorch
        except Exception:
            pass
    with _lock:
        if 'problem' not in _state:
            try:
                from anchormap._cuda import _fit, _lib
                _lib.lib(_library()); _fit.L(); _lib.start()
                _state.update(problem=None, pid=os.getpid())
            except MemoryError:
                return None                    # a full GPU: the fit reports it, and the next call tries again
            except Exception as exc:
                _state['problem'] = f'{type(exc).__name__}: {exc}'
        return _state['problem']


def takes(shape):
    return len(shape) != 2 or (shape[0] <= MAX_ROWS and shape[1] <= MAX_COLUMNS)         # other shapes: the input check says what is wrong


def misses(pub):
    """The setting, as text, that the library has no part in (None: it makes this fit). pub: the public parameters after the preset."""
    def number(v, lo, hi):
        return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) and lo <= v <= hi
    fixed = dict(global_target='sheet', rigid=0, heads=0, snap_threshold=0, denoise=False, pca_dim=256)
    limits = dict(perplexity=(1.5, 1e4), n_neighbors=(2, MAX_NEIGHBOURS), local_neighbors=(2, MAX_CLOSE), local_mix=(0, 1), early_iters=(1, 1e5), n_iter=(100, 1e6),
                  early_exaggeration=(1, 1e3), late_exaggeration=(0.1, 1e3), global_weight=(1e-3, 1e4), global_fade=(0, 1), cluster_weight=(0, 1e4), n_centers=(16, MAX_CENTRES))
    for k, (lo, hi) in limits.items():
        if not number(pub[k], lo, hi):
            return f'{k}={pub[k]!r}'
    for k, v in fixed.items():
        if type(v) is not type(pub[k]) and (isinstance(v, (str, bool)) or isinstance(pub[k], (str, bool))) or pub[k] != v:
            return f'{k}={pub[k]!r}'
    return None if isinstance(pub['polish'], (bool, np.bool_)) else f"polish={pub['polish']!r}"


def places(ref):
    return ref['k'] <= MAX_NEIGHBOURS


def _full(exc):
    return type(exc) is MemoryError and str(exc).startswith('the GPU is out of memory')


def _run(work):
    """work(), once more after PyTorch has given back the memory it holds but does not use. A full GPU raises what the other engine raises."""
    from anchormap._cuda import _fit, _lib
    with _lock:
        for last in (False, True):
            try:
                return work()
            except MemoryError as exc:
                if not _full(exc):
                    raise
                message = str(exc)
            torch = sys.modules.get('torch')
            _fit.L().am_free_all()
            if last or torch is None or not torch.cuda.is_initialized():
                break
            torch.cuda.empty_cache()
        try:
            from torch import OutOfMemoryError as Full
        except Exception:
            try:
                from torch.cuda import OutOfMemoryError as Full
            except Exception:
                Full = MemoryError
        raise Full(message)


def _tidy():
    from anchormap._cuda import _fit, _lib
    if _lib.lib().am_mem(0) > KEEP:
        _fit.L().am_free_all()


def fit(X, seed=0, log=None, dim=2, given=None, fixed=()):
    """(map [n, dim], info, what transform needs of the fit), dim 2 or 3. given: public parameters that replace the defaults; fixed: names of those the
    caller has set (they do not move with the number of points)."""
    if dim == 2:
        from anchormap._cuda import _fit as engine
    else:
        from anchormap._cuda import _fit3 as engine

    def work():
        info, laps, ref = {}, {}, {}
        Y = engine.fit(X, seed, info, log=laps, keep=ref, given=given, fixed=fixed)
        return Y, info, laps, ref
    with _lock:
        try:
            Y, info, laps, ref = _run(work)
        finally:
            _tidy()
    if not np.isfinite(Y).all():
        raise RuntimeError('the map has values that are not finite')
    laps.pop('mem', None)                        # bytes per stage, for checks of the engine
    if log:
        for name, seconds in laps.items():
            log(f'[{seconds:7.3f}s] {name}')
    if np.may_share_memory(ref['X'], X):
        ref['X'] = ref['X'].copy()               # not the caller's own array, which may change later
    n = len(ref['X'])
    for k in ('grid', 'cell', 'split', 'snap'):  # of the 3-D repulsion, for checks of the engine
        info.pop(k, None)
    info.update(distinct=n, late_exaggeration=ref['exaggeration'], geodesic_weight=max(info['sheet'], engine.settings(n)['geo_base']))
    return Y, info, ref


def place(Z, ref, cache):
    """(positions, novelty) of new rows, given in the neighbour space of the fit."""
    def work():
        if 'cuda' not in cache:
            if ref['Y'].shape[1] == 2:
                from anchormap._cuda._place import Placer
            else:
                from anchormap._cuda._place3 import Placer3 as Placer
            cache['cuda'] = Placer(ref)
        return cache['cuda'](Z)
    with _lock:
        try:
            Y, novelty = _run(work)
        except BaseException:
            cache.pop('cuda', None)
            raise
        finally:
            _tidy()
    if not np.isfinite(Y).all():
        raise RuntimeError('positions that are not finite')
    return Y, novelty
