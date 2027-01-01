"""New rows on a fitted 2-D map with the CUDA library. After _transform.py, which describes the steps; the fitted map does not move, rows do not act on each other, nothing is random.
Prepared once per model, on the host: the repulsion field of the map (FFT) and its windows; everything per row runs on the GPU (src/tf.cuh)."""
import ctypes as C, math, numpy as np

from anchormap import _rank_sizes as RS
from anchormap._cuda import _fit as F

N_ITER, LR, MOMENTUM, MAX_STEP, SAME_ROW = 100, .5, .8, 1., 1e-3
CELL, NODES, SPLIT, SPLIT_CELL, SPLIT_ABOVE, Z_SAMPLE = .25, 1024, (2., 5.), .5, .35, 20_000
WINDOW, PASSES, LOCAL_K, SHIFT, SCALE_SAMPLE, EXTRA = 512, 4, 15, 5, 64, 16
CHUNK = 65536
class TField(C.Structure): _fields_ = [(k, C.c_uint64) for k in 'v src start'.split()] + [(k, C.c_float) for k in 'lo0 lo1 h hi0 hi1 z clo0 clo1 ics r0sq idr r1sq'.split()] + [(k, C.c_int) for k in 'G0 G1 nc0 nc1 split n'.split()]
class TRank(C.Structure): _fields_ = [(k, C.c_int) for k in 'ns ranks r0 r1 near early steps'.split()] + [(k, C.c_float) for k in 'ent push rate unit weight half share'.split()] + [(k, C.c_int * 40) for k in 's lo hi'.split()] + [('c', C.c_float * 40)]
def blocks(nm, n, *a): h, A = F._args(a); F.ck(F.L().am_blocks(nm.encode(), n, A))
def _fast_len(n):
    """Smallest 2^a 3^b 5^c >= n."""
    best = 1 << (n - 1).bit_length(); p5 = 1
    while p5 < best:
        p = p5
        while p < best:
            q = p
            while q < n: q *= 2
            best = min(best, q); p *= 3
        p5 *= 5
    return best
def _step(d2, r0, r1): t = np.clip((d2 - r0 * r0) / (r1 * r1 - r0 * r0), 0., 1.); return t * t * t * (t * (6. * t - 15.) + 10.)
def _cell(Y, lo, h, G): u = np.minimum(np.maximum((Y - lo) / h, 0.), G - 1.); i0 = np.minimum(u.astype(np.int64), G - 2); f = u - i0; return i0, np.stack([(1 - f[:, 0]) * (1 - f[:, 1]), (1 - f[:, 0]) * f[:, 1], f[:, 0] * (1 - f[:, 1]), f[:, 0] * f[:, 1]], 1)
class Field:
    """_transform.Field for 2-D maps: the kernel sums of the fitted map on a grid (FFT, float64); on wide maps the near part is summed exactly from a cell list."""
    def __init__(s, Y32):
        Y = Y32.astype(np.float64); n = len(Y); lo, hi = Y.min(0), Y.max(0); pad = 2. + .05 * float((hi - lo).max()); lo, hi = lo - pad, hi + pad; h = max(CELL, float((hi - lo).max()) / (NODES - 1)); G = np.maximum(np.minimum(np.ceil((hi - lo) / h).astype(np.int64) + 1, NODES), 2); i0, w = _cell(Y, lo, h, G)
        off = np.array([0, 1, G[1], G[1] + 1]); rho = np.bincount(((i0[:, 0] * G[1] + i0[:, 1])[:, None] + off).ravel(), weights=w.ravel(), minlength=int(G.prod())).reshape(G); S = [_fast_len(int(2 * g - 1)) for g in G]; ax = [np.where(np.arange(m) <= m // 2, np.arange(m), np.arange(m) - m) * h for m in S]; r = np.meshgrid(*ax, indexing='ij'); r2 = r[0] ** 2 + r[1] ** 2; q = 1. / (1. + r2); sp = None; V = TField(); V.split = 0; cells = None
        if h > SPLIT_ABOVE:
            sp = SPLIT[0] * max(h, SPLIT_CELL), SPLIT[1] * max(h, SPLIT_CELL); far = _step(r2, *sp); cs = .5 * sp[1]; l0 = Y32.min(0).astype(np.float64); nc = np.floor((Y32.max(0) - l0) / cs).astype(np.int64) + 1; ci = np.minimum(np.floor((Y32 - l0) / cs).astype(np.int64), nc - 1); cid = ci[:, 0] * nc[1] + ci[:, 1]; start = np.zeros(int(nc.prod()) + 1, np.int32); np.cumsum(np.bincount(cid, minlength=len(start) - 1), out=start[1:])
            s.src, s.start = F.up(Y32[np.argsort(cid, kind='stable')]), F.up(start); V.split = 1; V.src, V.start = s.src.p, s.start.p; V.clo0, V.clo1, V.ics, V.r0sq, V.r1sq, V.idr, V.nc0, V.nc1, V.n = l0[0], l0[1], 1 / cs, sp[0] ** 2, sp[1] ** 2, 1 / (sp[1] ** 2 - sp[0] ** 2), nc[0], nc[1], n
        else: far = 1.
        q2 = q * q * far; q = q * far; fr = np.fft.rfftn(rho, S)
        for a, m in enumerate(S): e = np.fft.rfftfreq(m) if a else np.fft.fftfreq(m); fr = fr / (np.sinc(e) ** 4).reshape([1, -1] if a else [-1, 1])
        v = np.stack([np.fft.irfftn(fr * np.fft.rfftn(k), S)[:G[0], :G[1]].ravel() for k in (q, r[0] * q2, r[1] * q2)], 1).astype(np.float32); cn = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]); d2 = ((cn[:, None] - cn[None]) ** 2).sum(2) * h * h; kc = 1. / (1. + d2)
        if sp: kc = kc * _step(d2, *sp)
        s.v = F.up(v); V.v = s.v.p; V.lo0, V.lo1, V.h, V.G0, V.G1 = lo[0], lo[1], h, G[0], G[1]; hi = np.float32(lo) + (G - 1) * np.float64(h); V.hi0, V.hi1 = hi; V.z = 1.; s.V = V; s.h = h; s.split = sp
        z = ((v[:, 0][(i0[:, 0] * G[1] + i0[:, 1])[:, None] + off] * w).sum(1) - np.einsum('nc,cd,nd->n', w, kc, w)).mean()
        if sp: t = Y32[::max(1, n // Z_SAMPLE)]; a = s.read(t)[:, 0].astype(np.float64); V.split = 0; b = s.read(t)[:, 0]; V.split = 1; z += (a - b - 1.).mean()
        V.z = max(float(z), 1e-12)
    def read(s, Y): o = F.G((len(Y), 3)); F.rows('tfread_', len(Y), F.up(Y, np.float32), o, len(Y), s.V); return o.np()
class Windows:
    """_transform.Windows: the leaves of a balanced k-d split of the map into at most WINDOW points, for `passes` rotations; scales of all windows at once on the GPU."""
    def __init__(s, Y, yr, passes):
        n = len(Y); s.lev = 0 if n < 2 * WINDOW else int(np.ceil(np.log2(n / WINDOW))); L = 2 ** s.lev; s.P = []
        for p in range(passes):
            a = np.pi * p / (2 * PASSES if passes > 1 else 2); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32); Yp = Y @ R; thr = np.zeros(max(L - 1, 1), np.float32); node = np.zeros(n, np.int64); rank = []
            for b in range(2 if s.lev else 0): r = np.empty(n, np.int64); r[np.argsort(Yp[:, b], kind='stable')] = np.arange(n); rank.append(r)
            for e in range(s.lev): v = Yp[:, e % 2]; o = np.argsort(node * n + rank[e % 2]); cnt = np.bincount(node, minlength=2 ** e); st = np.cumsum(cnt) - cnt; half = (cnt + 1) // 2; so = node[o]; pos = np.arange(n) - st[so]; thr[2 ** e - 1:2 ** (e + 1) - 1] = v[o[np.minimum(st + half - 1, n - 1)]]; node[o] = 2 * so + (pos >= half[so])
            cnt = np.bincount(node, minlength=L); st = np.cumsum(cnt) - cnt; o = np.argsort(node, kind='stable'); mem = np.full((L, int(cnt.max())), -1, np.int32); mem[node[o], np.arange(n) - st[node[o]]] = o; M = F.up(mem); h = F.G(L); blocks('tfscale', L, yr, M, h, L, mem.shape[1], SCALE_SAMPLE, C.c_double(LOCAL_K)); s.P.append((R[0, 0], R[1, 0], F.up(thr), F.up(node, np.int32), M, mem.shape[1], h))
def neighbours(z, x, sq, k):
    m, n, D = z.shape[0], x.shape[0], x.shape[1]; kc = min(n, k + EXTRA); I, Q = F.G((m, k), np.int32), F.G((m, k)); step = max(1, min(4096, (1 << 27) // n))
    if kc > 256: raise NotImplementedError('more than 240 neighbours per row')
    for s in range(0, m, step): c = min(step, m - s); zz = z.p + 4 * s * D; g = F.G((c, n)); F.ck(F.L().am_gemm(zz, 0, 0, D, c, x.p, D, n, D, g.p, n)); blocks('tfknn', c, g, sq, C.c_uint64(zz), x, c, n, D, kc, k, C.c_uint64(I.p + 4 * s * k), C.c_uint64(Q.p + 4 * s * k))
    return I, Q
class Placer:
    """transform for a reference dict (made by _transform.make_reference or by _fit.fit: X, Y, scale, W, b, k, close, perplexity, local_mix, top, exaggeration, polish, rank, early)."""
    def __init__(s, ref): s.ref = ref; F.L(); s.x = F.up(ref['X'], np.float32); s.sq = F.G(len(ref['X'])); F.items('rowsq2', len(ref['X']), s.x, s.sq, len(ref['X']), ref['X'].shape[1]); s.yr = F.up(ref['Y'], np.float32); s.field = Field(np.ascontiguousarray(ref['Y'], np.float32)); s.win = Windows(ref['Y'], s.yr, PASSES if ref.get('polish') else 1)
    def place(s, Z):
        r = s.ref; n = len(r['Y']); k = r['k']; out = []
        for a in range(0, len(Z), CHUNK):
            z = F.up(Z[a:a + CHUNK]); m = z.shape[0]; I, Q = neighbours(z, s.x, s.sq, k); w = F.affinities(Q, k, r['close'], r['perplexity'], r['local_mix']); y = F.G((m, 2))
            if r['top'] and r['top'] < k: F.rows('tftop', m, w, m, k, r['top'])
            F.rows('tfplace', m, I, w, s.yr, y, m, k, N_ITER, float(r['exaggeration']), MOMENTUM, LR, MAX_STEP, s.field.V); kk = min(LOCAL_K, k); P = s.win.P; F.items('tfdense', m, I, Q, s.yr, P[0][3], P[0][6], y, m, k, kk, SHIFT); q = r.get('polish')
            if q:
                for co, si, thr, leaf, mem, W, h in P: F.rows('tfrefine', m, I, Q, s.yr, y, m, k, kk, float(co), float(si), thr, s.win.lev, leaf, mem, W, h, int(q['steps']), float(q['lr']), float(q['tether']), float(q['rep_w']) / LOCAL_K)
                if r.get('rank') and n >= 64: s.rank(I, y, m, k, n)
            out.append((I.np(), Q.np(), y.np()))
        return [np.concatenate(v) for v in zip(*out)]
    def rank(s, I, y, m, k, n):
        a, _ = RS.levels(k, n); Cn = min(n, a.ranks + RS.SLACK); sd = float(s.ref['Y'].std(dtype=np.float64, ddof=1)); T = TRank(); T.ns, T.ranks, (T.r0, T.r1), T.steps = len(a.discs), a.ranks, a.room, RS.STEPS; sm = a.discs[-1][0]; kr = min(RS.K, sm); T.near, T.early, T.half, T.share, T.weight = min(RS.EARLY_K, sm), math.ceil(RS.EARLY_SHARE * RS.STEPS), RS.EARLY_RANK / kr, kr / n, s.ref['early']; T.ent, T.push, T.rate, T.unit = RS.ENTROPY, RS.PUSH, RS.RATE, RS.CAP * sd
        for j, (z, lo, hi, c) in enumerate(a.discs): T.s[j], T.lo[j], T.hi[j], T.c[j] = z, lo, hi, c
        F.items('tfround', 2 * m, y, C.c_int64(2 * m), 2. ** (math.floor(math.log2(max(sd, 1e-30))) - 10)); cand = F.G((m, Cn), np.int32); blocks('tfmap', m, y, s.yr, m, n, Cn, cand); F.rows('tfrank', m, I, cand, s.yr, y, m, k, Cn, T)
    def __call__(s, Z):
        """(positions, novelty) of rows in the neighbour space of the fit."""
        r = s.ref; I, Q, Y = s.place(Z); c = r['close']; same = Q[:, 0] <= SAME_ROW * r['scale'][I[:, 0]]; Y[same] = r['Y'][I[same, 0]]
        return Y, (Q[:, :c].astype(np.float64).mean(1) / np.maximum(r['scale'][I[:, :c]].astype(np.float64).mean(1), 1e-30)).astype(np.float32)
