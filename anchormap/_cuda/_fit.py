"""A complete 2-D fit on the CUDA library: NumPy in, NumPy out. fit(X, seed) -> map.
The stages are those of the PyTorch / Triton engine (_api.fit_transform, _gpu._fit, _wpolish, _rankpolish), "the reference" below.
Random streams (Philox, key = (seed, stream)): 0, 1 samples of the loop; 16 fine centres, 17 coarse centres, 18.. further groupings; NumPy's generator (seed) for the clusterings."""
import ctypes as C, math, os, time, numpy as np

from anchormap import _params as PA, _rank_sizes as RS
from anchormap._cuda import _lib as am

P = C.c_void_p; U = C.c_uint64; I64 = C.c_int64; Db = C.c_double; it = C.c_int
ANGLE = {0: [0.0, 0.49625658988952637], 1: [0.0, 0.7576315999031067, 0.27931088209152222, 0.40306925773620605]}       # torch.rand(1) of CPU generators with seeds 0 and 1, as _wpolish draws them (drawn from pass 1 on)
_S = {}
def L():
    l = am.lib()
    if not _S:
        for k, a in dict(am_sort=[U, U, it, it, it], am_hash=[U, it, it, U, P], am_knnd=[U, I64, it, it, U, U, P, it, it], am_items=[C.c_char_p, I64, P], am_rows=[C.c_char_p, I64, P], am_means=[U, I64, it, P], am_idim=[U, it, it, it, P], am_morton=[U, it, U],
                         am_emeans=[U, it, it, it, C.c_uint, C.c_uint, U, U, U], am_geodesic=[U, it, it, U, P], am_graph=[U, U, U, it, it, it, it, it, P, P, P, P], am_gemm=[U, U, U, I64, it, U, I64, it, it, U, I64], am_covar=[U, U, it, it, P], am_smacof=[U, P, it, P, it, Db], am_fit2=[U, P, P, it, P],
                         am_mds=[U, it, U, U, U, P], am_offsets=[U, it, it, U, P, U, it, it, U, U], am_pool=[U, P, U, it, it, it, it, it, P, P, it, U, U, U, P, P, P, P], am_wpolish=[U, U, U, U, P, U], am_kd=[U, it, it, Db, U], am_rank=[U, U, P, U], am_glranks=[U, U, it, it, P, it, U], am_blocks=[C.c_char_p, I64, P], am_pull=[P], am_sync=[], am_eigtop=[U, it, it, P, P], am_covard=[U, U, it, it, U], am_absmax=[U, I64, P], am_zero=[U, I64], am_copy=[U, U, I64]).items(): getattr(l, k).argtypes = a
        _S['ok'] = 1
    return l
ck = am.ck
class G:
    """A buffer of the GPU; freed with the object."""
    def __init__(s, shape, dt=np.float32, ptr=None):
        s.shape = tuple(np.atleast_1d(shape).tolist()); s.dt = np.dtype(dt); s.nb = int(np.prod(s.shape, dtype=np.int64)) * s.dt.itemsize
        if ptr is None: q = U(); ck(L().am_buf(max(s.nb, 4), C.byref(q))); ptr = q.value
        s.p = ptr
    def __del__(s):
        if getattr(s, 'p', 0) and am is not None and am._L is not None: am._L.am_unbuf(s.p); s.p = 0
    def np(s): a = np.empty(s.shape, s.dt); ck(L().am_get(a.ctypes.data, s.p, s.nb)); return a
def up(a, dt=None): a = np.ascontiguousarray(a, dt); g = G(a.shape, a.dtype); ck(L().am_put(g.p, a.ctypes.data, a.nbytes)); return g
def _args(a):
    h = [U(v.p) if isinstance(v, G) else U(0) if v is None else v if isinstance(v, (C._SimpleCData, C.Structure)) else it(v) if isinstance(v, (int, np.integer)) else C.c_float(v) for v in a] + [U(0)]
    return h, (P * len(h))(*[C.cast(C.pointer(q), P) for q in h])
def items(nm, n, *a): h, A = _args(a); ck(L().am_items(nm.encode(), n, A))
def rows(nm, n, *a): h, A = _args(a); ck(L().am_rows(nm.encode(), n, A))
def gemm(A, B, D, ma, mb, sa=None, sb=None, mu=None, idx=None): o = G((ma, mb)); ck(L().am_gemm(A.p, idx.p if idx else 0, mu.p if mu else 0, sa or D, ma, B.p, sb or D, mb, D, o.p, mb)); return o
def take(a, o, w=1, k=4): b = G(a.shape, a.dt); items(f'take{k}', a.shape[0] * w, a, o, b, w, a.shape[0]); return b

def settings(n, seed=0, given=None, fixed=()):
    """Resolved parameters of a 2-D fit of n (distinct) points, with the names the main loop uses. given: public parameters that are not at the default; fixed: those that do not move with n."""
    pub = dict(PA.PUBLIC_DEFAULTS, **dict(PA.PRESETS['default'], **(given or {})), random_state=seed); p = PA.adapt_to_n(dict(PA.fit_to_n(PA.internal(pub, 'cuda'), n), dim=2), n, fixed); p['ex_anneal'] = p.pop('anneal'); q = p.pop('pull', None)
    if q: p['long_pull'] = dict(w=q['w'], dof=q['dof'], spare=q['spare'], intact={k: q[k] for k in ('lo', 'hi', 'every', 'frac')}); p['long_pull']['from'] = q['start']
    return p

# ---------------------------------------------------------------- stages
def knn(x, k, info=None, kd=None, ki=None):
    """Kept: the distances of the first kd neighbours, the indices of the first ki."""
    n, D = x.shape; kd, ki = min(kd or k, k), min(ki or k, k); i, d = G((n, ki), np.int32), G((n, kd)); ck(L().am_knnd(x.p, n, D, k, i.p, d.p, info.ctypes.data if info is not None else None, kd, ki)); return i, d
def affinities(d, k_nb, ms, perp, mix, inplace=False):
    n = d.shape[0]; w = d if inplace else G((n, k_nb)); rows('affin', n, d, w, n, k_nb, ms, float(perp), float(mix)); return w
def cut(a, m):
    if m == a.shape[1]: return a
    b = G((a.shape[0], m), a.dt); items('cut4', a.shape[0] * m, a, b, a.shape[0], a.shape[1], m); return b
def pack(a, m):
    """The first m columns of an index list in as many bits as the number of rows needs; lossless."""
    n, k = a.shape; b = max(1, int(n - 1).bit_length()); W = (m * b + 31) // 32; p = G((n, W), np.uint32); items('nbpack', n * W, a, p, n, k, m, b, W); p.m = m, b; return p
def unpack(p): n, W = p.shape; m, b = p.m; a = G((n, m), np.int32); items('nbunpack', n * m, p, a, n, m, b, W); return a
def idim(d, ms): v = np.zeros(1); ck(L().am_idim(d.p, d.shape[0], d.shape[1], ms, v.ctypes.data)); return float(v[0])
def morton(y): o = G(y.shape[0], np.uint32); ck(L().am_morton(y.p, y.shape[0], o.p)); return o
def graph(idx, w, order, k=None, own=False):
    """The first k columns of both lists (default: those of w). Uses w up, and idx with own."""
    n, kw = w.shape; k = k or kw; r, c, e = U(), U(), U(); ne = I64(); wp, w.p = w.p, 0; ip = idx.p; idx.p = 0 if own else ip; ck(L().am_graph(ip, wp, order.p, n, k, idx.shape[1], kw, int(own), C.byref(r), C.byref(c), C.byref(e), C.byref(ne))); return G(n + 9, np.int64, r.value), G(ne.value, np.int32, c.value), G(ne.value, np.float32, e.value)
def emeans(x, k, seed, stream): n, D = x.shape; c, a, m = G((k, D)), G(n, np.int64), G(k); ck(L().am_emeans(x.p, n, D, k, seed & 0xFFFFFFFF, stream, c.p, a.p, m.p)); return c, a, m
def cdist(c): k, D = c.shape; d = G((k, k), np.float64); rows('cdist2', k, c, k, D, d); f = G((k, k)); items('d2f', k * k, d, f, I64(k * k)); return d, f
def _eig2(B): w, V = np.linalg.eigh(B); return V[:, ::-1][:, :2] * np.sqrt(np.maximum(w[::-1][:2], 0))
def mds(d, seed=7):
    """classical_mds: the two leading coordinates; from 128 centres on by block power iteration, below by the full decomposition (float64)."""
    k = d.shape[0]
    if k >= 128:
        b, b2, b8 = G((k, k)), G((k, k)), G((k, k)); tr = np.zeros(1); ck(L().am_mds(d.p, k, b.p, b2.p, b8.p, tr.ctypes.data)); Q = np.random.default_rng(seed).standard_normal((k, 16)).astype(np.float32)
        mul = lambda A, Q: gemm(A, up(Q.T), k, k, 16).np()
        def orth(Q): w, V = np.linalg.eigh((Q.T @ Q).astype(np.float64)); return Q @ (V / np.sqrt(np.maximum(w, 1e-12 * w[-1] + 1e-300))).astype(np.float32)
        def step(A, Q): Q = mul(A, Q); return orth(Q / np.linalg.norm(Q))
        for A in (b8, b8, b2, b2): Q = step(A, Q)
        for more in range(4):
            if more:
                for _ in range(3): Q = step(b8, Q)
            Q = orth(Q); BQ = mul(b, Q); w, V = np.linalg.eigh((Q.T @ BQ).astype(np.float64)); w, V = w[::-1][:2].copy(), V[:, ::-1][:, :2].astype(np.float32); Z = Q @ V
            if w[-1] > 0 and np.sqrt((((BQ @ V).astype(np.float64) - Z * w) ** 2).sum()) < 1e-2 * w[-1]: return (Z * np.sqrt(w * tr[0])).astype(np.float32)
    a = d.np().astype(np.float64) ** 2; r = a.mean(1, keepdims=True); return _eig2(-.5 * (a - r - r.T + a.mean())).astype(np.float32)
def smacof(d, y, m, dmean, iters=300):
    if (m > 0).sum() <= 2: return y
    z = np.ascontiguousarray(y, np.float32).copy(); ck(L().am_smacof(d.p, m.ctypes.data, len(m), z.ctypes.data, iters, dmean)); return z if np.isfinite(z).all() else y
def dmean(d): k = d.shape[0]; r = G(k, np.float64); rows('rowmean', k, d, k, r); return float(r.np().mean())
def fit_2d(d, m):
    m = np.ascontiguousarray(m, np.float32); y = smacof(d, mds(d), m, dmean(d)); s = np.zeros(6); ck(L().am_fit2(d.p, m.ctypes.data, y.ctypes.data, len(m), s.ctypes.data)); w, a, b, aa, bb, ab = s; a /= w; b /= w
    return float((ab / w - a * b) ** 2 / max((aa / w - a * a) * (bb / w - b * b), 1e-300)), y
def clusterings(c, cnt, assign, p, seed):
    """_gpu_cluster.Clusterings: J weighted k-means of the centres, sizes log-uniform, starts drawn without replacement with probability ~ count."""
    n = assign.shape[0]; k, D = c.shape; g = np.random.default_rng([seed, 90]); J = p['pool_size']; lo = p['pool_kmin']; hi = max(lo, min(p['pool_kmax'], k // 2)); kls = np.array([max(2, min(int(round(math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))))), k)) for u in g.random(J)], np.int32); K = int(kls.max())
    if (cnt > 0).sum() >= K: e = np.where(cnt > 0, g.standard_exponential((J, k)) / np.maximum(cnt, 1e-30), np.inf); init = np.argsort(e, 1, kind='stable')[:, :K]
    else: init = g.choice(k, (J, K), p=cnt.astype(np.float64) / cnt.sum(dtype=np.float64))
    init = np.ascontiguousarray(init, np.int32); lab, perm, T = G((J, n), np.int32), G((J, n), np.int32), G((J, K, K)); st, pc = np.empty((J, K), np.int32), np.empty((J, K), np.int32); npv, nbv = np.empty(J, np.float32), np.empty(J, np.float32); cnt = np.ascontiguousarray(cnt, np.float32)
    ck(L().am_pool(c.p, cnt.ctypes.data, assign.p, n, k, D, J, K, kls.ctypes.data, init.ctypes.data, p['pool_iters'], lab.p, perm.p, T.p, st.ctypes.data, pc.ctypes.data, npv.ctypes.data, nbv.ctypes.data)); return dict(kls=kls, lab=lab, perm=perm, starts=st, cnt=pc, bcm=T, npv=npv, nbv=nbv)
def loop(x, rowptr, col, ew, y0, groups, kc, cnt, Gg, ga, gk, geo_w, pool, late, spare, p, seed, info=None, mu=None):
    """The main loop on buffers of the GPU. groups [ng, n] int64, cnt [ng, kc]."""
    n, D = x.shape; ng = groups.shape[0]; J = len(pool['kls']); T, F = am.schedule(n, p, late, J, ng); lp = p.get('long_pull') or {}; ia = lp.get('intact') or {}; cs = p['cell_sched']; out = G((n, 2)); h = lambda a: a.ctypes.data; g = lambda b: b.p if b is not None else None
    V = am.LoopIn(n=n, D=D, ne=col.shape[0], m=min(n, max(p['lmc_points'], n // 2)), L=p['lmc_landmarks'], total=len(T) - 1, early=p['early_iters'], reuse=p['lmc_reuse'], kc=kc, ngroup=ng, J=J, Kp=pool['cnt'].shape[1], geo_k=gk if geo_w > 0 else 0, exact=int(n <= p['exact_n']), seed=seed & 0xFFFFFFFF,
                  every=int(ia.get('every', 25)), tele_at=int(p['teleport_at'][0]), tele_k=int(p['teleport']), tele_win=int(p['teleport_win']), tele_group=int(p['teleport_group']) % ng, restart=1, max_n=2048, dev=1,
                  geo_w=geo_w, lp_w=float(lp.get('w', 0.)), lp_dof=float(lp.get('dof', 400.)), lp_frac=float(ia.get('frac', .01)), lp_lo=float(ia.get('lo', .5)), lp_hi=float(ia.get('hi', .8)), tele_frac=float(p['teleport_frac']), margin=.15, cell0=cs[0][1], cell1=cs[1][1], cell_at=cs[1][0],
                  rowptr=g(rowptr), col=g(col), ew=g(ew), y0=g(y0), x=g(x), lp_g=g(spare), G=g(Gg), geo_assign=g(ga), asg=g(groups), cnt=h(cnt), T=h(T), lab=g(pool['lab']), perm=g(pool['perm']), starts=h(pool['starts']), pcnt=h(pool['cnt']), kls=h(pool['kls']), bcm=g(pool['bcm']), npv=h(pool['npv']), nbv=h(pool['nbv']), flags=h(F), out=g(out), mu=g(mu))
    q = np.zeros(8); ck(L().am_loop(C.addressof(V), q.ctypes.data))
    if info is not None: info.update(teleported=int(q[0]))
    return out
class PolishIn(C.Structure): _fields_ = [(k, I64) for k in 'n D k steps size passes cal'.split()] + [(k, Db) for k in 'tether lr repw far'.split()] + [('angles', P)]
class RankIn(C.Structure): _fields_ = [(k, I64) for k in 'n k C ns mb r0 r1 nw mbw stride steps rerank every pull_k gl_L gl_every'.split()] + [(k, Db) for k in 'hold entropy push strange rate cap pull_w pull_c pull_edge pull_until gl_w'.split()] + [(k, P) for k in 'sizes wsizes coef wcoef gl_lm'.split()] + [('gl_A', U), ('own', I64)]
def wpolish(x, y, p, mu=None, at=None):
    """Both stages of the window polish, in place. at: point i is in row at[i] of x."""
    n, D = x.shape; mu = mu or means(x); s2 = G(n); rows('nrm2', n, x, mu, n, D, s2)
    for q in (p['polish'], p.get('polish_fine')):
        if not q or not q.get('passes'): continue
        N = q['passes']; r = ANGLE[q.get('seed', 0)]; a = np.array([math.pi * i / (2 * N) + r[i] * .2 for i in range(N)]); V = PolishIn(n, D, q['k'], q['steps'], q.get('size', 512), N, q['cal_it'], q['tether'], q['lr'], q['rep_w'], q['far'], a.ctypes.data); ck(L().am_wpolish(x.p, mu.p, s2.p, y.p, C.addressof(V), at.p if at is not None else 0))
    return y
def glranks(x, seed, lm=None, at=None):
    """(fixed points, ranks of the data distances to them) for the global term of the rank step, point i in row at[i] of x (default: i); None below its smallest size. The rank step reorders the ranks in place."""
    n, D = x.shape; m = RS.LANDMARKS
    if n < 2 * m: return None
    lm = np.ascontiguousarray(np.random.default_rng([seed, 92]).choice(n, m, replace=False) if lm is None else lm, np.int32); A = G((m, n)); ck(L().am_glranks(x.p, at.p if at is not None else 0, n, D, lm.ctypes.data, m, A.p)); return lm, A
def rankstep(y, nb, hold, cand=None, gl=None, own=False):
    """own: uses nb up."""
    n, k = nb.shape
    if n < 64: return y
    a, b = RS.levels(k, n); Cn = RS.candidates(a, b, n); f = lambda d, t, j: np.array([q[j] for q in d.discs], t); s, co, ws, wc = f(a, np.int32, 0), f(a, np.float32, 3), f(b, np.int32, 0), f(b, np.float32, 3)
    if cand is not None: cand.append(G((n, Cn), np.int32))
    V = RankIn(n, k, Cn, len(s), a.ranks, a.room[0], a.room[1], len(ws), b.ranks, RS.STRIDE, RS.STEPS, RS.RERANK, RS.WIDE_EVERY, RS.EARLY_K, len(gl[0]) if gl else 0, RS.GLOBAL_EVERY, float(hold), RS.ENTROPY, RS.PUSH, RS.STRANGE, RS.RATE, RS.CAP, RS.EARLY_WEIGHT, RS.EARLY_FAR, RS.EARLY_RANK, RS.EARLY_SHARE, RS.global_weight(n), s.ctypes.data, ws.ctypes.data, co.ctypes.data, wc.ctypes.data, gl[0].ctypes.data if gl else None, gl[1].p if gl else 0, int(own)); bp = nb.p; nb.p = 0 if own else bp; ck(L().am_rank(y.p, bp, C.addressof(V), cand[-1].p if cand is not None else 0)); return y
# ---------------------------------------------------------------- input
RANGE = 1e9; MAX_N = 1 << 24
def _means64(X, rows=65536):
    f = np.asarray(X[0], np.float64); s = np.zeros(X.shape[1])
    for a in range(0, len(X), rows): s += (np.asarray(X[a:a + rows], np.float64) - f).sum(0)
    return f + s / len(X)
def _f32(X, c=None, scale=1., rows=65536):
    if c is None and scale == 1.: return np.ascontiguousarray(X, np.float32)
    o = np.empty(X.shape, np.float32); c = 0. if c is None else c
    for a in range(0, len(X), rows): o[a:a + rows] = (np.asarray(X[a:a + rows], np.float64) - c) * scale
    return o
def _top(a): return max(abs(float(a.max())), abs(float(a.min())))
def check(X, keep=None):
    """As _api._check_array: float32 rows, centred in float64 first when float32 does not hold the input exactly; clear errors."""
    if hasattr(X, 'toarray'): raise TypeError('sparse input: convert to a dense array (or reduce it, e.g. TruncatedSVD to 100 dimensions)')
    X = np.asarray(X)
    if X.dtype.kind not in 'fiub': X = np.asarray(X, np.float64)
    if X.ndim != 2: raise ValueError(f'X must be 2-D (n_samples, n_features), got shape {X.shape}')
    if len(X) < 16: raise ValueError(f'AnchorMap needs at least 16 samples, got {len(X)}')
    if X.shape[1] == 0: raise ValueError('X has no features')
    if len(X) > MAX_N: raise NotImplementedError(f'this engine takes at most {MAX_N} points, got {len(X)}')
    with np.errstate(over='ignore', invalid='ignore'):
        c = None if np.can_cast(X.dtype, np.float32) else _means64(X); o = _f32(X, c); top = _top(o)
        if not np.isfinite(top): top = _top(X.astype(np.float64) - (0. if c is None else c))
    if not np.isfinite(top): raise ValueError('X contains NaN or infinite values')
    s = 1. if top == 0 or 1 / RANGE <= top <= RANGE else 2. ** -round(np.log2(top))
    if keep is not None: keep.update(centre=c, scale_in=s)
    return o if s == 1. else _f32(X, c, s)
def dedupe(X, x):
    """(distinct rows, their buffer, inverse index or None)."""
    n, D = X.shape; s = G(n, np.uint32); c = np.zeros(3, np.int32); ck(L().am_hash(x.p, n, D, s.p, c.ctypes.data)); m = int(c[0])
    if int(c[1]) == n and (X == X[0]).all(): raise ValueError('all rows of X are identical')
    if n - m < .01 * n or m < 50: return X, x, None
    rep = s.np(); u, inv = np.unique(rep, return_inverse=True); Z = X[u]
    if not np.array_equal(Z[inv], X): return X, x, None         # two rows with one hash
    return Z, up(Z), inv
# ---------------------------------------------------------------- PCA
def means(x): m = np.empty(x.shape[1], np.float32); ck(L().am_means(x.p, x.shape[0], x.shape[1], m.ctypes.data)); return up(m)
def _orth(q, k, times=2):
    """Orthonormal columns of q [m, k] (stored by row), through the Cholesky factor of q' q; twice for a basis orthonormal to rounding (inside the power iterations only the subspace matters: once)."""
    m = q.shape[0]
    for _ in range(times):
        t = G((k, m)); items('transp', m * k, q, t, m, k, 0, 1, k); g = gemm(t, t, m, k, k).np().astype(np.float64); g = (g + g.T) / 2
        try: l = np.linalg.cholesky(g + np.eye(k) * 1e-7 * np.trace(g) / k)
        except np.linalg.LinAlgError: w, V = np.linalg.eigh(g); l = V * np.sqrt(np.maximum(w, 1e-7 * w[-1]))
        i = np.linalg.inv(l); q = gemm(q, up(i, np.float32), k, m, k)          # row r of q times (l^-T): columns = rows of l^-1
    return q
def eigtop(C_, m):
    """Rows: orthonormal basis of the m leading eigenvectors of the symmetric matrix whose upper triangle is in the buffer C_ (float64), largest first. On the GPU; NumPy's eigh when a check fails or the matrix is small."""
    D = C_.shape[0]; f = lambda: C_.np()
    if D > 300:
        A = G((D, D), np.float32); U_ = G((D, D), np.float64); ck(L().am_copy(U_.p, C_.p, 8 * D * D)); w = np.empty(m); Z = np.empty((m, D)); ck(L().am_eigtop(U_.p, D, m, w.ctypes.data, Z.ctypes.data)); ok = np.isfinite(Z).all()
        for _ in range(2):
            if ok:
                try: Z = np.linalg.solve(np.linalg.cholesky(Z @ Z.T), Z)
                except np.linalg.LinAlgError: ok = False
        if ok:      # C Z' = Z' w up to the mixing inside groups of close eigenvalues: the variance caught must be the sum of the eigenvalues
            items('symf32', D * D, C_, A, D); z = up(Z, np.float32); r = (gemm(A, z, D, D, m).np().T.astype(np.float64) * Z).sum(1); ok = abs(r.sum() - w.sum()) <= 1e-5 * max(abs(w.sum()), 1e-300); eigtop.last = float(r.sum() / w.sum() - 1)
        if ok: return Z
        eigtop.fell += 1
    return np.linalg.eigh(f(), 'U')[1].T[::-1][:m]
eigtop.fell = 0
def pca(x, dim, seed, keep=None):
    """keep: gets the map of the input onto the scores, (x - mean) @ V. Scores on the leading `dim` components (all of them, i.e. a rotation, when there are no more than `dim` rows)."""
    n, D = x.shape; mu = means(x); k = min(dim, n)
    if n > D and D <= 4096: C_ = G((D, D), np.float64); ck(L().am_covard(x.p, mu.p, n, D, C_.p)); V = eigtop(C_, k); _basis(keep, mu, lambda: V.T); return gemm(x, up(V, np.float32), D, n, k, mu=mu)       # covariance, float64
    a = G((n, D)); items('submean', n * D, x, mu, a, n, D)
    if n <= dim:
        w, U_ = np.linalg.eigh(gemm(a, a, D, n, n).np().astype(np.float64)); _basis(keep, mu, lambda: (a.np().astype(np.float64).T @ U_ / np.sqrt(np.maximum(w, 1e-12 * w[-1])) * (w > 1e-9 * w[-1]))[:, ::-1]); return up((U_ * np.sqrt(np.maximum(w, 0)))[:, ::-1], np.float32)
    at = G((D, n)); items('transp', n * D, a, at, n, D, 0, 1, D); q = up(np.random.default_rng([seed, 91]).standard_normal((k, D)), np.float32); q = _orth(gemm(a, q, D, n, k), k, 1)         # randomised: 4 power iterations with 256 columns, as torch.pca_lowrank
    f = lambda A, q, m, r: gemm(A, _tr(q), r, m, k)
    for j in range(4): q = _orth(f(at, q, D, n), k, 1); q = _orth(f(a, q, n, D), k, 1 + (j == 3))
    b = f(at, q, D, n); t = _tr(b); w, V = np.linalg.eigh(gemm(t, t, D, k, k).np().astype(np.float64)); w, V = w[::-1], V[:, ::-1]; V = V / np.sqrt(np.maximum(w, 1e-12 * w[0])); v = gemm(b, up(V.T, np.float32), k, D, k); _basis(keep, mu, v.np); return gemm(a, _tr(v), D, n, k)
def _basis(keep, mu, V):
    if keep is not None: keep.update(mean=mu.np(), V=V())
def _tr(q): m, k = q.shape; t = G((k, m)); items('transp', m * k, q, t, m, k, 0, 1, k); return t
# ---------------------------------------------------------------- the fit
def _counts(m): return m.np()
def _hstd(y): return float(y.astype(np.float64).std(ddof=1))
def fit(X, seed=0, info=None, log=None, keep=None, given=None, fixed=()):
    """X [n, D] -> map [n, 2] float32, both NumPy. keep: a dict that gets what transform.py needs of the fit."""
    t0 = time.perf_counter(); T = [t0]; nf = X.shape[1] if getattr(X, 'ndim', 0) == 2 else 0; info = {} if info is None else info
    def lap(k):
        if log is not None: ck(L().am_sync()); t = time.perf_counter(); log[k] = log.get(k, 0) + t - T[0]; T[0] = t; q = np.zeros(4, np.int64); L().am_stage(P(q.ctypes.data)); log.setdefault('mem', {})[k] = q.tolist()
    xr = None
    if isinstance(X, np.ndarray) and X.dtype == np.float32 and X.ndim == 2 and X.flags.c_contiguous and X.flags.aligned and 16 <= len(X) <= MAX_N and X.shape[1]:       # plain float32: the scan for NaN and range on the GPU
        L(); xr = up(X); b = np.zeros(1, np.uint32); ck(L().am_absmax(xr.p, X.size, b.ctypes.data)); top = float(b.view(np.float32)[0])
        if not (b[0] < 0x7F800000 and (top == 0 or 1 / RANGE <= top <= RANGE)): xr = None
    if xr is None: X = check(X, keep); L(); xr = up(X)
    lap('check'); X, xr, inv = dedupe(X, xr); lap('input'); n, D = X.shape; p = settings(n, seed, given, fixed); rank = bool(p.get('rank'))
    x = pca(xr, p['pca_dim'], seed, keep) if D > p['pca_dim'] else None; lap('pca')
    k_nb = min(p['n_neighbors'], n - 1); k_all = min(max(k_nb, RS.NEIGHBOURS), n - 1) if rank else k_nb; top = int(p.get('aff_top') or 0); top = top if top < k_nb else 0; k_id = (max(RS.NEIGHBOURS, top) if rank else top) if top else k_all        # above 400,000 points the graph takes the nearest `top` only
    idx, dist = knn(xr if x is None else x, k_all, kd=k_nb, ki=k_id); lap('knn')
    if keep is not None:
        m_, V_ = keep.pop('mean', None), keep.pop('V', None); c_ = min(p['local_neighbors'], k_nb); V_ = None if V_ is None else V_.astype(np.float64); keep.setdefault('centre', None); keep.setdefault('scale_in', 1.)
        keep.update(X=(X if x is None else x.np()), scale=cut(dist, c_).np().mean(1), W=None if V_ is None else np.ascontiguousarray(V_, np.float32), b=None if V_ is None else (m_.astype(np.float64) @ V_).astype(np.float32), k=k_nb, close=c_, perplexity=float(p['perplexity']), local_mix=float(p['local_mix']), top=int(p.get('aff_top') or 0), exaggeration=float(p['late_exaggeration']), polish=dict(p['polish']) if p.get('polish') else None, rank=rank, early=0., n_features=nf)
    red = x is not None
    if not red: mu = means(xr); x = G((n, D)); items('submean', n * D, xr, mu, x, n, D)
    ms = min(p['local_neighbors'], k_nb); spare = None
    if p.get('long_pull'): spare = G(n); items('spare', n, dist, idx, k_nb, idx.shape[1], float(p['long_pull']['spare']), spare, n)
    info['intrinsic_dim'] = idim(dist, ms) if log is not None else None; w = affinities(dist, k_nb, ms, p['perplexity'], p['local_mix'], inplace=True); del dist       # the weights take the place of the distances
    if top: rows('tftop', n, w, n, k_nb, top); w = cut(w, top)
    lap('affinities')
    # start layout
    k = kf = max(2, min(p['n_centers'], n // 4)); kc_ = max(2, min(k, int(round(p['nc_sqrt'] * n ** .5)))); c, asg, m = emeans(x, k, seed, 16); cf, af = c, asg; cnt = m.np(); dd, dc = cdist(c); lap('centres'); Gg = geodesic_(dd, p['geo_k']); ga = asg; lap('paths'); flat = None
    if k > 256: s = np.linspace(0, k - 1, 256, dtype=np.float32).astype(np.int32); s = np.minimum(s, k - 1); si = up(s); g = G((256, 256)); items('submat', 256 * 256, Gg, I64(k), si, 256, g); fg = fit_2d(g, np.maximum(cnt[s], 1))[0]
    else: fg = fit_2d(Gg, np.maximum(cnt, 1))[0]
    if fg > .97: fg = fit_2d(Gg, cnt)[0]
    sheet = min(1., max(0., (fg - .99) / .009))
    if sheet > 0:
        f, flat = fit_2d(dc, cnt)
        if fg <= f: sheet = 0.
    info.update(fit_geodesic=fg, sheet=sheet); gs = p['global_target'] = max(sheet, float(p['geo_base'])); lap('sheet test')
    if sheet > 0: p['global_weight'] = float(p['global_weight']) * (1 + 3 * sheet); dci = G((k, k)); items('blendg', k * k, dc, Gg, float(1 - gs), float(gs * dmean(dc) / max(dmean(Gg), 1e-12)), dci, I64(k * k)); flat = None
    else:
        if kc_ < k: k = kc_; c, asg, m = emeans(x, k, seed, 17); cnt = m.np(); dd, dc = cdist(c); flat = None
        dci = dc
    cy = flat if flat is not None else smacof(dci, mds(dci), cnt, dmean(dci)); cy = np.ascontiguousarray(cy / _hstd(cy) * (p['init_scale'] / 3), np.float32); y0 = G((n, 2)); ck(L().am_offsets(x.p, n, x.shape[1], c.p, cy.ctypes.data, dd.p, k, min(p['init_neighbours'], k), asg.p, y0.p)); lap('start layout')
    o = morton(y0); at = G(n, np.uint32); items('invert', n, o, at, n)       # point i is in row at[i] of the reordered data
    if red: x = take(x, o, x.shape[1]); mu = None
    else: x = None; x = take(xr, o, D); xr = None
    same = ga is asg; asg = take(asg, o, k=8); ga = asg if same else take(ga, o, k=8); af = ga; y0 = take(y0, o, 2)
    if spare is not None: spare = take(spare, o)
    m_ = min(RS.NEIGHBOURS, k_all); wrap = n >= 50000; nb = None if not rank else pack(idx, m_) if wrap else cut(idx, m_); own = nb is not idx; rp, col, ew = graph(idx, w, o, top or k_nb, own=own); del w, idx; lap('graph')
    pool = clusterings(c, cnt, asg, p, seed); lap('clusterings'); gr = [asg]
    if p.get('rot_sizes') and not sheet > 0:
        for j, q in enumerate(p['rot_sizes']):
            kj = max(2, int(round(q * n ** .5)))
            if kj >= .9 * cf.shape[0]: gr.append(af)
            else: a = emeans(cf, kj, seed, 18 + j)[1]; b = G(n, np.int64); items('labof', n, a, af, b, n); gr.append(b)
    ng = len(gr); K = max(kf, k, *[max(2, int(round(q * n ** .5))) for q in p['rot_sizes']]); C_ = []
    for a in gr: b = G(K); ck(L().am_zero(b.p, 4 * K)); items('bincnt', n, a, b, n); C_.append(b.np())
    C_ = np.stack(C_); kc = int(np.nonzero(C_.any(0))[0][-1]) + 1; C_ = np.ascontiguousarray(np.maximum(C_[:, :kc], 1), np.float32); A = G((ng, n), np.int64)
    for j, a in enumerate(gr): ck(L().am_copy(A.p + 8 * n * j, a.p, 8 * n))
    del gr, af; lap('groupings')
    y = loop(x, rp, col, ew, y0, A, kc, C_, Gg, ga, Gg.shape[0], gs, pool, p['late_exaggeration'], spare, p, seed, info, mu); del rp, col, ew, A, pool, ga, asg, Gg, y0, spare
    lap('main loop')
    z = G((n, 2)); items('put4', 2 * n, y, o, z, 2, n)
    if rank: wpolish(*((xr, z, p) if red else (x, z, p, mu, at))); xr = None; lap('polish')
    gl = glranks(x, seed, at=at) if rank else None; del x, at, y, o, mu; lap('global ranks'); 
    if rank: nb = unpack(nb) if wrap else nb; rankstep(z, nb, RS.HOLD, gl=gl, own=True)
    del gl; lap('rank step'); Y = z.np()
    if keep is not None:
        q = np.zeros(1)
        if rank: L().am_pull(q.ctypes.data)
        keep.update(Y=Y.copy(), early=float(q[0]))
    Y = Y if inv is None else Y[inv]; info['seconds'] = time.perf_counter() - t0; return Y
def geodesic_(dd, kg):
    k = dd.shape[0]; g = G((k, k)); bad = it(); ck(L().am_geodesic(dd.p, k, min(kg, k - 1), g.p, C.byref(bad)))
    if bad.value: a = g.np().astype(np.float64); d = dd.np(); b = ~np.isfinite(a); off = ~b & (d > 0); r = np.quantile(a[off] / d[off], .5) if off.any() else 1.; a[b] = d[b] * r; g = up(a, np.float32)
    return g
