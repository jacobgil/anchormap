"""New rows on a fitted 3-D map with the CUDA library: the 3-D path of _transform.py, which describes the steps. Search, affinities and novelty are those of _place.py (2-D)."""
import ctypes as C, numpy as np

from anchormap._cuda import _fit as F, _place as T2
from anchormap._cuda._place import N_ITER, LR, MOMENTUM, MAX_STEP, WINDOW, LOCAL_K, SHIFT, SCALE_SAMPLE, CHUNK, Z_SAMPLE, _fast_len, _step, blocks
CELL, NODES, SPLIT, SPLIT_CELL, DENSE = .5, 128, (1., 3.), 1., .5
class TField3(C.Structure): _fields_ = [(k, C.c_uint64) for k in ('v', 'src', 'start')] + [(k, C.c_float * 3) for k in ('lo', 'hi', 'clo')] + [(k, C.c_float) for k in 'h z ics r0sq idr r1sq'.split()] + [('G', C.c_int * 3), ('nc', C.c_int * 3), ('n', C.c_int)]
class Field3:
    """The repulsion field of the fitted map: _transform.Field with dim 3 (always split into a far part on the grid and exact near sums)."""
    def __init__(s, Y32):
        Y = Y32.astype(np.float64); n = len(Y); lo, hi = Y.min(0), Y.max(0); pad = 2. + .05 * float((hi - lo).max()); lo, hi = lo - pad, hi + pad; h = max(CELL, float((hi - lo).max()) / (NODES - 1)); G = np.maximum(np.minimum(np.ceil((hi - lo) / h).astype(np.int64) + 1, NODES), 2)
        cn = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)]); st = np.array([G[1] * G[2], G[2], 1]); u = np.minimum(np.maximum((Y - lo) / h, 0.), G - 1.); i0 = np.minimum(u.astype(np.int64), G - 2); f = u - i0; w = np.ones((n, 8))
        for a in range(3): w *= np.where(cn[None, :, a] == 1, f[:, a:a + 1], 1. - f[:, a:a + 1])
        rho = np.bincount(((i0 @ st)[:, None] + cn @ st).ravel(), weights=w.ravel(), minlength=int(G.prod())).reshape(G); S = [_fast_len(int(2 * g - 1)) for g in G]; ax = [np.where(np.arange(m) <= m // 2, np.arange(m), np.arange(m) - m) * h for m in S]; ax = [a.reshape([-1 if b == e else 1 for b in range(3)]) for e, a in enumerate(ax)]; r2 = ax[0] ** 2 + ax[1] ** 2 + ax[2] ** 2
        sp = s.split = SPLIT[0] * max(h, SPLIT_CELL), SPLIT[1] * max(h, SPLIT_CELL); far = _step(r2, *sp); q = 1. / (1. + r2); q2 = q * q * far; q = q * far; del r2, far; fr = np.fft.rfftn(rho, S)
        for a, m in enumerate(S): e = np.fft.rfftfreq(m) if a == 2 else np.fft.fftfreq(m); fr = fr / (np.sinc(e) ** 4).reshape([-1 if b == a else 1 for b in range(3)])
        v = np.empty((int(G.prod()), 4), np.float32)
        for c, k in enumerate((q, ax[0] * q2, ax[1] * q2, ax[2] * q2)): v[:, c] = np.fft.irfftn(fr * np.fft.rfftn(k), S)[:G[0], :G[1], :G[2]].ravel()
        d2 = ((cn[:, None] - cn[None]) ** 2).sum(2) * h * h; kc = _step(d2, *sp) / (1. + d2); own = ((w @ kc) * w).sum(1); s.v = F.up(v)
        cs = .5 * sp[1]; l0 = Y32.min(0).astype(np.float64); nc = np.floor((Y32.max(0) - l0) / cs).astype(np.int64) + 1; ci = np.minimum(np.floor((Y32 - l0) / cs).astype(np.int64), nc - 1); cid = (ci[:, 0] * nc[1] + ci[:, 1]) * nc[2] + ci[:, 2]; start = np.zeros(int(nc.prod()) + 1, np.int32); np.cumsum(np.bincount(cid, minlength=len(start) - 1), out=start[1:])
        s.src, s.start = F.up(np.c_[Y32, np.zeros(n, np.float32)][np.argsort(cid, kind='stable')].astype(np.float32)), F.up(start); V = s.V = TField3(); V.v, V.src, V.start = s.v.p, s.src.p, s.start.p; f3 = lambda a: (C.c_float * 3)(*map(float, a)); i3 = lambda a: (C.c_int * 3)(*map(int, a))
        V.lo, V.hi, V.clo, V.h, V.ics, V.r0sq, V.r1sq, V.idr, V.G, V.nc, V.n = f3(lo), f3(np.float32(lo) + (G - 1) * np.float64(h)), f3(l0), h, 1 / cs, sp[0] ** 2, sp[1] ** 2, 1 / (sp[1] ** 2 - sp[0] ** 2), i3(G), i3(nc), n; V.z = 1.; s.h = h
        g = np.zeros(n)
        for c in range(8): g += w[:, c] * v[(i0 @ st) + cn[c] @ st, 0]
        t = slice(None, None, max(1, n // Z_SAMPLE)); s.z = V.z = max(float((g - own).mean() + (s.read(Y32[t])[:, 0].astype(np.float64) - g[t] - 1.).mean()), 1e-12)
    def read(s, Y): o = F.G((len(Y), 4)); F.rows('tfread3_', len(Y), F.up(Y, np.float32), o, len(Y), s.V); return o.np()
class Window3:
    """_place.Windows in 3-D, the one unrotated pass that step 4 uses there"""
    def __init__(s, Y, yr):
        n = len(Y); s.lev = 0 if n < 2 * WINDOW else int(np.ceil(np.log2(n / WINDOW))); L = 2 ** s.lev; node = np.zeros(n, np.int64); rank = []
        for b in range(3 if s.lev else 0): r = np.empty(n, np.int64); r[np.argsort(Y[:, b], kind='stable')] = np.arange(n); rank.append(r)
        for e in range(s.lev): o = np.argsort(node * n + rank[e % 3]); cnt = np.bincount(node, minlength=2 ** e); st = np.cumsum(cnt) - cnt; half = (cnt + 1) // 2; so = node[o]; node[o] = 2 * so + (np.arange(n) - st[so] >= half[so])
        cnt = np.bincount(node, minlength=L); st = np.cumsum(cnt) - cnt; o = np.argsort(node, kind='stable'); mem = np.full((L, int(cnt.max())), -1, np.int32); mem[node[o], np.arange(n) - st[node[o]]] = o; s.mem = mem; s.leaf, s.h = F.up(node, np.int32), F.G(L); blocks('tfscale3', L, yr, F.up(mem), s.h, L, mem.shape[1], SCALE_SAMPLE, C.c_double(LOCAL_K))
class Placer3(T2.Placer):
    def __init__(s, ref): s.ref = ref; F.L(); s.x = F.up(ref['X'], np.float32); s.sq = F.G(len(ref['X'])); F.items('rowsq2', len(ref['X']), s.x, s.sq, len(ref['X']), ref['X'].shape[1]); s.yr = F.up(ref['Y'], np.float32); s.field = Field3(np.ascontiguousarray(ref['Y'], np.float32)); s.win = Window3(ref['Y'], s.yr)
    def place(s, Z):
        r = s.ref; k = r['k']; kk = min(LOCAL_K, k); out = []
        for a in range(0, len(Z), CHUNK):
            z = F.up(Z[a:a + CHUNK]); m = z.shape[0]; I, Q = T2.neighbours(z, s.x, s.sq, k); w = F.affinities(Q, k, r['close'], r['perplexity'], r['local_mix']); y = F.G((m, 3))
            if r['top'] and r['top'] < k: F.rows('tftop', m, w, m, k, r['top'])
            F.items('tfstart3', m, I, w, s.yr, y, m, k); dense = lambda below: F.items('tfdense3', m, I, Q, s.yr, s.win.leaf, s.win.h, y, m, k, kk, SHIFT, C.c_double(below)); dense(1e300)
            F.rows('tfplace3', m, I, w, s.yr, y, m, k, N_ITER, float(r['exaggeration']), MOMENTUM, LR, MAX_STEP, s.field.V); dense(DENSE); out.append((I.np(), Q.np(), y.np()))
        return [np.concatenate(v) for v in zip(*out)]
