"""CPU version of the rank step (_rankpolish.py describes it; native code in _native/rank.inc). The map neighbours are searched exactly at
every size."""
import numpy as np

from anchormap import _rank_sizes as S
from anchormap._native import lib, ptr


def rankpolish_cpu(y, nb, threads, hold=S.HOLD):
    """y [n, 2] the map, nb [n, k] the data neighbours of every point, nearest first (S.NEIGHBOURS of them, or all there are).
    Returns the refined map (a new array) and the weight of the early pull; fewer than 64 points: y unchanged."""
    n = len(y)
    if n < 64:
        return y, 0.0
    y = np.array(y, dtype=np.float32, order='C'); nb = np.ascontiguousarray(nb, np.int32)
    a, w = S.levels(nb.shape[1], n)
    sizes, lo, hi = (np.array([row[i] for row in a.discs + w.discs], np.int32) for i in range(3))
    coef = np.array([d[3] for d in a.discs] + [S.WIDE_EVERY * d[3] for d in w.discs], np.float32)      # its force counts for the steps between
    C = S.candidates(a, w, n)
    weight = lib().an_rankpolish(ptr(y), n, ptr(nb), nb.shape[1], ptr(sizes), ptr(lo), ptr(hi), ptr(coef), len(a.discs), len(w.discs), a.ranks, w.ranks,
                        *a.room, S.STRIDE, C, S.STEPS, S.RERANK, S.WIDE_EVERY, S.RATE, S.CAP * float(y.std()), S.ENTROPY, S.STRANGE, S.PUSH,
                        float(hold), *S.early(a, n), S.EARLY_WEIGHT, S.EARLY_FAR, int(threads))
    return y, float(weight)
