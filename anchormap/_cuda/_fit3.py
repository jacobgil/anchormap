"""A complete 3-D fit on the CUDA library: NumPy in, NumPy out. fit(X, seed) -> map [n, 3].
The stages are those of _fit.py. Different in 3-D, as in the PyTorch / Triton engine ("the reference"): perplexity 30 at every size, no annealed exaggeration, no long-range
pull, no teleport, a 3-D start layout, the loop of cuda/src/loop3.inc, and no polish or rank step."""
import ctypes as C, time, numpy as np

from anchormap import _params as PA
from anchormap._cuda import _fit as F, _lib as am
from anchormap._cuda._fit import G, up, take, items, rows, gemm, ck

P = C.c_void_p; U = C.c_uint64; I64 = C.c_int64; Db = C.c_double; it = C.c_int; _S = {}
def L():
    l = F.L()
    if not _S:
        for k, a in dict(am_pack3=[U, U, I64, it, P, P], am_loop3=[P, C.c_float, it, P, P, P, P, it], am_rep3=[P, it, P, Db, P, P, it, P, P], am_smacof3=[U, P, it, P, it, Db], am_offsets3=[U, it, it, U, P, U, it, it, U, U], am_morton3=[U, it, U]).items(): getattr(l, k).argtypes = a
        _S['ok'] = 1
    return l
EXACT_N = 50000                  # up to this size the repulsion runs over all pairs (the reference: 30,000, rep_exact_n3); the grid is not faster below it
CELL = .375                      # grids without a split into near and far part only while the cells are at most this wide (the reference: .75, rep_cell3)
def grid_nodes(n): return 192 if n <= 100000 else 256 if n <= 400000 else 384      # largest grid, nodes per axis (the reference: 192, rep_max_n3); finer grids leave less to the sum over near pairs

def settings(n, seed=0, given=None, fixed=()):
    pub = dict(PA.PUBLIC_DEFAULTS, **dict(PA.PRESETS['default'], **(given or {})), random_state=seed); return dict(PA.fit_to_n(PA.internal(pub, 'cuda'), n), dim=3)
def mds(d, seed=7):
    """classical MDS, three leading coordinates (fit.mds has two)"""
    k = d.shape[0]; top = lambda w, V: (V[:, ::-1][:, :3] * np.sqrt(np.maximum(w[::-1][:3], 0))).astype(np.float32)
    if k >= 128:
        b, b2, b8 = G((k, k)), G((k, k)), G((k, k)); tr = np.zeros(1); ck(L().am_mds(d.p, k, b.p, b2.p, b8.p, tr.ctypes.data)); Q = np.random.default_rng(seed).standard_normal((k, 16)).astype(np.float32); mul = lambda A, Q: gemm(A, up(Q.T), k, k, 16).np()
        def orth(Q): w, V = np.linalg.eigh((Q.T @ Q).astype(np.float64)); return Q @ (V / np.sqrt(np.maximum(w, 1e-12 * w[-1] + 1e-300))).astype(np.float32)
        def step(A, Q): Q = mul(A, Q); return orth(Q / np.linalg.norm(Q))
        for A in (b8, b8, b2, b2): Q = step(A, Q)
        for more in range(4):
            if more:
                for _ in range(3): Q = step(b8, Q)
            Q = orth(Q); BQ = mul(b, Q); w, V = np.linalg.eigh((Q.T @ BQ).astype(np.float64)); w, V = w[::-1][:3].copy(), V[:, ::-1][:, :3].astype(np.float32); Z = Q @ V
            if w[-1] > 0 and np.sqrt((((BQ @ V).astype(np.float64) - Z * w) ** 2).sum()) < 1e-2 * w[-1]: return (Z * np.sqrt(w * tr[0])).astype(np.float32)
    a = d.np().astype(np.float64) ** 2; r = a.mean(1, keepdims=True); y = top(*np.linalg.eigh(-.5 * (a - r - r.T + a.mean()))); return y if y.shape[1] == 3 else np.pad(y, ((0, 0), (0, 3 - y.shape[1])))
def smacof(d, y, m, iters=300):
    if (m > 0).sum() <= 2: return y
    z = np.ascontiguousarray(y, np.float32).copy(); ck(L().am_smacof3(d.p, m.ctypes.data, len(m), z.ctypes.data, iters, F.dmean(d))); return z if np.isfinite(z).all() else y
def pack(ew, col, n): sc, cb = C.c_float(), C.c_int(); ck(L().am_pack3(ew.p, col.p, ew.shape[0], n, C.byref(sc), C.byref(cb))); return sc, cb
def loop(x, rowptr, col, sc, cb, y0, groups, cnt, Gg, ga, gk, geo_w, pool, p, seed, info=None, rep=None, snap=None):
    """The main loop (loop3.inc). col: packed edges. rep: (exact, largest grid, cell, split r0, r1). snap: list of iterations whose maps go to info['snap']"""
    n, D = x.shape; ng = groups.shape[0]; J = len(pool['kls']); T, fl = am.schedule(n, p, p['late_exaggeration'], J, ng); out = G((n, 3)); h = lambda a: a.ctypes.data; r = np.array(rep or (n <= EXACT_N, grid_nodes(n), CELL, *p['rep_split3']), np.float64)
    V = am.LoopIn(n=n, D=D, ne=col.shape[0], m=min(n, max(p['lmc_points'], n // 2)), L=p['lmc_landmarks'], total=len(T) - 1, early=p['early_iters'], reuse=p['lmc_reuse'], kc=cnt.shape[1], ngroup=ng, J=J, Kp=pool['cnt'].shape[1], geo_k=gk if geo_w > 0 else 0, seed=seed & 0xFFFFFFFF, restart=1, dev=1, geo_w=geo_w, margin=.15,
                  rowptr=rowptr.p, col=col.p, y0=y0.p, x=x.p, G=Gg.p, geo_assign=ga.p, asg=groups.p, cnt=h(cnt), T=h(T), lab=pool['lab'].p, perm=pool['perm'].p, starts=h(pool['starts']), pcnt=h(pool['cnt']), kls=h(pool['kls']), bcm=pool['bcm'].p, npv=h(pool['npv']), nbv=h(pool['nbv']), flags=h(fl), out=out.p)
    q = np.zeros(8); at = np.array(snap or [], np.int64); S = np.empty((len(at), n, 4), np.float32); ck(L().am_loop3(C.addressof(V), sc, cb, h(r), h(q), h(S) if len(at) else None, h(at), len(at)))
    if info is not None: info.update(grid=int(q[1]), cell=float(q[2]), split=bool(q[3]), snap=S[:, :, :3])
    return out
def fit(X, seed=0, info=None, log=None, rep=None, snap=None, keep=None, given=None, fixed=()):
    """X [n, D] -> map [n, 3] float32, both NumPy. keep: a dict that gets what _place3.py needs of the fit."""
    t0 = time.perf_counter(); T = [t0]; nf = X.shape[1] if getattr(X, 'ndim', 0) == 2 else 0; info = {} if info is None else info
    def lap(k):
        if log is not None: ck(L().am_sync()); t = time.perf_counter(); log[k] = log.get(k, 0) + t - T[0]; T[0] = t; q = np.zeros(4, np.int64); L().am_stage(C.c_void_p(q.ctypes.data)); log.setdefault('mem', {})[k] = q.tolist()
    xr = None
    if isinstance(X, np.ndarray) and X.dtype == np.float32 and X.ndim == 2 and X.flags.c_contiguous and X.flags.aligned and 16 <= len(X) <= F.MAX_N and X.shape[1]:
        L(); xr = up(X); b = np.zeros(1, np.uint32); ck(L().am_absmax(xr.p, X.size, b.ctypes.data)); top = float(b.view(np.float32)[0])
        if not (b[0] < 0x7F800000 and (top == 0 or 1 / F.RANGE <= top <= F.RANGE)): xr = None
    if xr is None: X = F.check(X, keep); L(); xr = up(X)
    lap('input'); X, xr, inv = F.dedupe(X, xr); n, D = X.shape; p = settings(n, seed, given); x = F.pca(xr, p['pca_dim'], seed, keep) if D > p['pca_dim'] else None; lap('input')
    k_nb = min(p['n_neighbors'], n - 1); top = int(p.get('aff_top') or 0); top = top if top < k_nb else 0; idx, dist = F.knn(xr if x is None else x, k_nb, ki=top or k_nb); lap('knn')
    if keep is not None:        # as in _fit.py; no polish and no rank step in 3-D
        m_, V_ = keep.pop('mean', None), keep.pop('V', None); c_ = min(p['local_neighbors'], k_nb); V_ = None if V_ is None else V_.astype(np.float64); keep.setdefault('centre', None); keep.setdefault('scale_in', 1.)
        keep.update(X=(X if x is None else x.np()), scale=F.cut(dist, c_).np().mean(1), W=None if V_ is None else np.ascontiguousarray(V_, np.float32), b=None if V_ is None else (m_.astype(np.float64) @ V_).astype(np.float32), k=k_nb, close=c_, perplexity=float(p['perplexity']), local_mix=float(p['local_mix']), top=int(p.get('aff_top') or 0), exaggeration=float(p['late_exaggeration']), polish=None, rank=False, early=0., n_features=nf)
    if x is None: mu = F.means(xr); x = xr; items('submean', n * D, xr, mu, x, n, D)        # in place
    del xr; ms = min(p['local_neighbors'], k_nb); info['intrinsic_dim'] = F.idim(dist, ms) if log is not None else None; w = F.affinities(dist, k_nb, ms, p['perplexity'], p['local_mix'], inplace=True); del dist       # the weights take the place of the distances
    if top: rows('tftop', n, w, n, k_nb, top); w = F.cut(w, top)
    lap('affinities')
    # start layout: as in _fit.py, the sheet test on 2-D layouts of the centres, the layout itself in 3-D
    k = kf = max(2, min(p['n_centers'], n // 4)); kc_ = max(2, min(k, int(round(p['nc_sqrt'] * n ** .5)))); c, asg, m = F.emeans(x, k, seed, 16); cf, af = c, asg; cnt = m.np(); dd, dc = F.cdist(c); Gg = F.geodesic_(dd, p['geo_k']); ga = asg
    if k > 256: s = np.minimum(np.linspace(0, k - 1, 256, dtype=np.float32).astype(np.int32), k - 1); si = up(s); g = G((256, 256)); items('submat', 256 * 256, Gg, C.c_int64(k), si, 256, g); fg = F.fit_2d(g, np.maximum(cnt[s], 1))[0]
    else: fg = F.fit_2d(Gg, np.maximum(cnt, 1))[0]
    if fg > .97: fg = F.fit_2d(Gg, cnt)[0]
    sheet = min(1., max(0., (fg - .99) / .009))
    if sheet > 0 and fg <= F.fit_2d(dc, cnt)[0]: sheet = 0.
    info.update(fit_geodesic=fg, sheet=sheet); gs = p['global_target'] = max(sheet, float(p['geo_base']))
    if sheet > 0: p['global_weight'] = float(p['global_weight']) * (1 + 3 * sheet); dci = G((k, k)); items('blendg', k * k, dc, Gg, float(1 - gs), float(gs * F.dmean(dc) / max(F.dmean(Gg), 1e-12)), dci, C.c_int64(k * k))
    else:
        if kc_ < k: k = kc_; c, asg, m = F.emeans(x, k, seed, 17); cnt = m.np(); dd, dc = F.cdist(c)
        dci = dc
    cy = smacof(dci, mds(dci), cnt); cy = np.ascontiguousarray(cy / F._hstd(cy) * (p['init_scale'] / 3), np.float32); y0 = G((n, 3)); ck(L().am_offsets3(x.p, n, x.shape[1], c.p, cy.ctypes.data, dd.p, k, min(p['init_neighbours'], k), asg.p, y0.p)); lap('start layout')
    o = G(n, np.uint32); ck(L().am_morton3(y0.p, n, o.p)); x = take(x, o, x.shape[1]); same = ga is asg; asg = take(asg, o, k=8); ga = asg if same else take(ga, o, k=8); af = ga; y0 = take(y0, o, 3)
    rp, col, ew = F.graph(idx, w, o, own=True); del idx, w; sc, cb = pack(ew, col, n); del ew; lap('graph')
    pool = F.clusterings(c, cnt, asg, p, seed); gr = [asg]
    if not sheet > 0:
        for j, q in enumerate(p['rot_sizes']):
            kj = max(2, int(round(q * n ** .5)))
            if kj >= .9 * cf.shape[0]: gr.append(af)
            else: a = F.emeans(cf, kj, seed, 18 + j)[1]; b = G(n, np.int64); items('labof', n, a, af, b, n); gr.append(b)
    ng = len(gr); K = max(kf, k, *[max(2, int(round(q * n ** .5))) for q in p['rot_sizes']]); C_ = []
    for a in gr: b = G(K); ck(L().am_zero(b.p, 4 * K)); items('bincnt', n, a, b, n); C_.append(b.np())
    C_ = np.stack(C_); kc = int(np.nonzero(C_.any(0))[0][-1]) + 1; C_ = np.ascontiguousarray(np.maximum(C_[:, :kc], 1), np.float32); A = G((ng, n), np.int64)
    for j, a in enumerate(gr): ck(L().am_copy(A.p + 8 * n * j, a.p, 8 * n))
    del gr, af, a, asg; lap('groupings'); y = loop(x, rp, col, sc, cb, y0, A, C_, Gg, ga, Gg.shape[0], gs, pool, p, seed, info, rep, snap); lap('main loop')
    z = G((n, 3)); items('put4', 3 * n, y, o, z, 3, n); Y = z.np(); lap('output')
    if keep is not None: keep.update(Y=Y.copy())
    Y = Y if inv is None else Y[inv]; info['seconds'] = time.perf_counter() - t0; return Y
