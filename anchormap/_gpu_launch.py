"""Cheaper Triton launches for the iteration loop.

`kernel[grid](...)` in Triton 3.3 spends ~40 us of host time per call (argument binding, specialisation key as a
string, launch metadata) before the CUDA launch itself; the GPU loop makes ~15 such launches per iteration, so on
small inputs the host, not the GPU, sets the run time. `fast(kernel)` keeps the compiled kernel that Triton's own
path returned for a call signature and launches it directly the next time the same signature comes up. The
signature key is a superset of what Triton specialises on: tensors by dtype and 16-byte alignment of the data
pointer, ints / bools / None / strings by value, floats by type only (always passed as fp32), keyword arguments
(constexprs, num_warps) by value. Anything else, or a first call, goes through Triton's normal path; the launched
binary and arguments are the same either way (pure host-side change). ANCHORMAP_FAST_LAUNCH=0 turns it off.
"""
import os

import torch

from anchormap import _kernel_pack

try:
    import triton
    from triton.runtime import driver
except ImportError:          # pragma: no cover - the GPU engine needs Triton anyway
    triton = None

_ENABLED = os.environ.get('ANCHORMAP_FAST_LAUNCH', '1') != '0'
_MISS = object()
_T = torch.Tensor


def _key(v):
    """Slow path of the key (subclasses, numpy scalars, ...)."""
    if isinstance(v, torch.Tensor):
        return (v.dtype, (v.data_ptr() & 15) == 0)
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return (type(v), v)
    if isinstance(v, int):
        return (int, int(v))
    if isinstance(v, float):
        return float
    return _MISS


class _Fast:
    def __init__(self, fn):
        self.fn = fn
        self.cache = {}
        self.names = [p.name for p in fn.params]
        self.defaults = {p.name: p.default for p in fn.params}

    def __getattr__(self, name):          # warmup, fn, ... -> the JITFunction
        return getattr(self.fn, name)

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.launch(grid, args, kwargs)

    def launch(self, grid, args, kwargs):
        key = []
        ap = key.append
        for v in args:
            t = type(v)
            if t is _T:
                ap((v.dtype, (v.data_ptr() & 15) == 0))
            elif t is float:
                ap(float)
            elif t is int:
                ap((int, v))
            else:
                k = _key(v)
                if k is _MISS:
                    return self.fn[grid](*args, **kwargs)
                ap(k)
        for nm, v in kwargs.items():
            t = type(v)
            if t is int:
                ap((nm, int, v))
            else:
                k = _key(v)
                if k is _MISS:
                    return self.fn[grid](*args, **kwargs)
                ap((nm, k))
        key = tuple(key)
        ent = self.cache.get(key)
        if ent is None:
            kern = self.fn[grid](*args, **kwargs)
            rest = tuple((nm, self.defaults[nm]) for nm in self.names[len(args):])
            if kern is not None:
                kern.run                  # initialises the module handles (CompiledKernel.__getattribute__)
                self.cache[key] = (kern, rest, kern.run, kern.function, kern.packed_metadata)
            return kern
        kern, rest, run, function, packed = ent
        vals = args + tuple([kwargs.get(nm, d) for nm, d in rest]) if rest else args
        g0 = grid[0]; g1 = grid[1] if len(grid) > 1 else 1; g2 = grid[2] if len(grid) > 2 else 1
        stream = _stream()
        H = _HOOKS
        enter = H.launch_enter_hook
        meta = kern.launch_metadata(grid, stream, *vals) if enter is not None else None
        run(g0, g1, g2, stream, function, packed, meta, enter, H.launch_exit_hook, *vals)
        return kern


_DRV = []


def _stream():
    if not _DRV:                          # resolve Triton's lazy driver proxy once
        _DRV.extend([driver.active.get_current_device, driver.active.get_current_stream])
    return _DRV[1](_DRV[0]())


def _hooks():
    return _HOOKS


try:                                     # Triton 3.4: launch hooks live in triton.knobs.runtime
    from triton import knobs as _knobs
    _HOOKS = _knobs.runtime
except Exception:                        # Triton 3.3: on CompiledKernel
    try:
        from triton.compiler import CompiledKernel as _HOOKS
    except Exception:
        _HOOKS = None


def _compatible():
    if triton is None or _HOOKS is None or not hasattr(_HOOKS, 'launch_enter_hook'):
        return False
    try:
        import inspect
        from triton.runtime.jit import JITFunction
        src = inspect.getsource(JITFunction.run)
        # the direct launch below mirrors this call in JITFunction.run (Triton 3.3 / 3.4)
        return 'kernel.run(grid_0, grid_1, grid_2, stream, kernel.function, kernel.packed_metadata' in src
    except Exception:
        return False


_OK = _ENABLED and _compatible()


def fast(fn):
    """Wrap a @triton.jit kernel (no-op when disabled or on an unknown Triton launch API)."""
    if hasattr(fn, 'device_caches'):
        _kernel_pack.attach(fn)
    return _Fast(fn) if _OK else fn
