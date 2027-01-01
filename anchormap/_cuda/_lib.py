"""Binding of the CUDA library (ctypes) and the per-iteration settings of the main loop."""
import ctypes as C

import numpy as np

_L = None
P = C.c_void_p; I = C.c_int64; Db = C.c_double
class LoopIn(C.Structure):
    _fields_ = [(k, I) for k in 'n D ne m L total early reuse kc ngroup J Kp geo_k exact seed every tele_at tele_k tele_win tele_group restart max_n dev'.split()] + \
               [(k, Db) for k in 'geo_w lp_w lp_dof lp_frac lp_lo lp_hi tele_frac margin cell0 cell1 cell_at'.split()] + \
               [(k, P) for k in 'rowptr col ew y0 x lp_g G geo_assign asg cnt T lab perm starts pcnt kls bcm npv nbv flags out mu'.split()]
def lib(path=None):
    global _L
    if _L is None:
        _L = C.CDLL(path); _L.am_error.restype = C.c_char_p; _L.am_mem.restype = I
        _L.am_knn.argtypes = [P, I, C.c_int, C.c_int, P, P, P]; _L.am_loop.argtypes = [P, P]; _L.am_start.argtypes = [P]; _L.am_mem.argtypes = [C.c_int]; _L.am_buf.argtypes = [I, P]; _L.am_unbuf.argtypes = [C.c_uint64]
        _L.am_put.argtypes = [C.c_uint64, P, I]; _L.am_get.argtypes = [P, C.c_uint64, I]; _L.am_run.argtypes = [C.c_char_p, C.c_int, C.c_uint, C.c_uint, P, C.c_int, P]; _L.am_triton.argtypes = [C.c_char_p, C.c_char_p, C.c_char_p, C.c_int, C.c_int, C.c_int]
    return _L
def ck(r):
    if r: raise {1: RuntimeError, 2: RuntimeError, 3: MemoryError}.get(r, RuntimeError)(_L.am_error().decode())
def start():
    t = np.zeros(4); ck(lib().am_start(t.ctypes.data)); return t
def knn(x, k, info=None):
    n, d = x.shape; i = np.empty((n, k), np.int32); v = np.empty((n, k), np.float32); info = np.zeros(4) if info is None else info; ck(lib().am_knn(x.ctypes.data, n, d, k, i.ctypes.data, v.ctypes.data, info.ctypes.data)); return i, v
def schedule(n, p, late, J, ng):
    """Rows and flags of every iteration: what _gpu.py's main loop computes per iteration."""
    early, total = p['early_iters'], p['early_iters'] + p['n_iter']; lam, gm, cm = p['global_weight'], p['cluster_weight'], float(p['coherent_mix']); st = [float(a) for a, _ in p['schedule']]; sw = [float(b) for _, b in p['schedule']]
    soft = early + (25 if p.get('ph_reset', 0) else 0); late_end = early + p['late_until'] * p['n_iter']; lp = p.get('long_pull'); T = np.zeros((total + 1, 16), np.float32); F = np.zeros((total + 1, 2), np.uint8); assert p.get('cmix_end') is None
    for i in range(total):
        if i < early: ex = float(p['early_exaggeration']); r = (ex, 0., cm, max(n / max(ex, 1.), 50.), .5, 0., 0.); need = cl = False
        else:
            ex = late if i < late_end else 1.
            if p.get('ex_anneal'):
                f = (i - early + 1) / float(p['ex_anneal'])
                if f < 1: e0 = float(p.get('ex_anneal_from', p['early_exaggeration'])); ex = max(ex, e0 * (max(ex, 1e-6) / e0) ** f)
            gs = float(np.interp(i / max(1, total - 1), st, sw)); mom = float(p['momentum'][i - early]) if p.get('momentum') is not None else .8; need = gs > 0; cl = J > 0 and gm > 0 and gs > 0
            r = (ex, lam * gs, cm, max(n / max(ex, p['lr_div']), 50.), .5 if i < soft else mom, 0., gm * gs)
        w = 0.
        if lp and i >= early:
            f = (i - early) / max(1, p['n_iter']); assert int(lp.get('every', 1)) == 1
            if float(lp.get('from', .3)) <= f < float(lp.get('to', 1.)): w = float(lp['w'])
        T[i, :7] = r; T[i, 9] = w; T[i, 10] = i % J if J else 0; T[i, 11] = (i // p['rot_every']) % ng if ng > 1 and i >= early else 0; T[i, 12] = need; F[i] = need, cl
    return T, F
