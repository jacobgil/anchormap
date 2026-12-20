"""CPU version of the window polish (_wpolish.py; native code in _native/polish.inc)."""
import math

import numpy as np

from anchormap._native import lib, ptr


def _rotate(x):
    """x in its principal axes, all components kept (distances unchanged), largest variance first."""
    x = x - x.mean(0, dtype=np.float64).astype(np.float32)
    C = np.zeros((x.shape[1],) * 2)
    for s in range(0, len(x), 16384):
        b = x[s:s + 16384]; C += b.T @ b
    return np.ascontiguousarray(x @ np.linalg.eigh(C)[1][:, ::-1].astype(np.float32))


def wpolish_cpu(x, y, threads, k=15, steps=8, size=512, passes=4, tether=0.7, lr=0.08, rep_w=2.0, seed=0, cal_it=8, far=0.0):
    """x [n, D] data, y [n, 2] map -> the polished map (a new array)."""
    n = len(y)
    if steps <= 0 or n < 2 * k + 2:
        return y
    x = np.ascontiguousarray(x, np.float32); out = np.array(y, dtype=np.float32, order='C')
    if x.shape[1] > 32:         # the native code shortlists neighbours on the leading 32 components
        x = _rotate(x)
    r = np.random.default_rng(seed)
    angles = np.array([math.pi * p / (2 * passes) + (r.random() * 0.2 if p else 0.0) for p in range(passes)], np.float32)
    lib().an_wpolish(ptr(x), n, x.shape[1], ptr(out), int(k), int(size), int(steps), int(passes), ptr(angles), float(tether),
                     float(lr), float(rep_w), int(cal_it), int(threads), float(far))
    return out
