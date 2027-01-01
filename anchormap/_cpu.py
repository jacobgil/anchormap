"""CPU engine: NumPy / Numba / FAISS setup and the iteration loop in C++ (anchormap._native, OpenMP).

Same algorithm as the GPU engine without the cluster heads: multiscale affinities, centres-first SMACOF start,
FFT t-SNE, point LMC (global ranks, measured global target), cluster LMC on an e-means pool, rigid cluster moves,
snapping, automatic late exaggeration; 2-D maps are finished by the window polish and the rank step.
"""
import math
import os
import time

import numpy as np

from anchormap._cpu_setup import (_pca, knn, cdist, classical_mds, smacof, local_offsets, centre_geodesic, _scatter2,
                                  emeans)
from anchormap import _cpu_kernels as CK
from anchormap._params import exaggeration
from anchormap._rank_sizes import NEIGHBOURS
from anchormap._rankpolish_cpu import landmark_ranks_cpu, rankpolish_cpu


def fit_cpu(X, p, threads=None, log=None):
    """2-D embedding of X with resolved parameters p (anchormap._params.internal). Returns (Y, info)."""
    run = _CPURun(p, threads, log)
    Y = run.fit(X)
    return Y, run.info


def teleport(x, y, assign, k, upd=None, frac=0.0, win=1):
    """CPU version of _gpu._teleport: groups placed away from their data neighbours move as a whole (in place).
    Returns the number of groups moved."""
    from scipy.sparse import csr_matrix
    a = np.asarray(assign, np.int64); n = len(a); G = int(a.max()) + 1
    if G < max(2 * k, win * k) + 2:
        return 0
    cnt = np.maximum(np.bincount(a, minlength=G), 1).astype(np.float64)
    M = csr_matrix((np.ones(n, np.float32), (a, np.arange(n))), shape=(G, n))
    cx = (M @ x) / cnt[:, None]; cy = (M @ y) / cnt[:, None]

    def dist(c):
        q = (c * c).sum(1); D = np.maximum(q[:, None] + q[None] - 2 * (c @ c.T), 0); np.fill_diagonal(D, np.inf); return D
    dx, dy = dist(cx.astype(np.float64)), dist(cy.astype(np.float64))
    nx = np.argpartition(dx, k, 1)[:, :k]; ny = np.argpartition(dy, win * k if frac > 0 else k, 1)[:, :win * k if frac > 0 else k]
    inmap = np.zeros((G, G), bool); np.put_along_axis(inmap, ny, True, 1)
    hits = np.take_along_axis(inmap, nx, 1)
    hit = hits.mean(1) >= frac if frac > 0 else hits.any(1)
    bad = ~hit & (cnt >= 5)
    if not bad.any():
        return 0
    tgt = cy[nx].mean(1)
    r = np.bincount(a, weights=((y - cy[a]) ** 2).sum(1), minlength=G) / cnt
    away = tgt - cy.mean(0); away /= np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-12)
    shift = np.where(bad[:, None], tgt + away * np.sqrt(r)[:, None] * 2 - cy, 0.0)
    y += shift[a].astype(y.dtype)
    if upd is not None:
        upd[bad[a]] = 0
    return int(bad.sum())


class _CPURun:
    def __init__(self, p, threads, log):
        self.p = p
        self.threads = threads
        self._logf = log
        self.info = {}

    def _log(self, *a):
        if self._logf:
            self._logf(f'[{time.perf_counter() - self._t0:7.2f}s] ' + ' '.join(str(v) for v in a))

    def fit(self, X):
        self.threads = int(self.threads or CK.default_threads())
        return self._fit(X)

    def _fit(self, X):
        p = self.p
        self._t0 = time.perf_counter(); self._memo = {}
        seed = int(p['random_state'])
        rng = np.random.default_rng(seed)
        X = np.asarray(X, dtype=np.float32)
        n = len(X)
        X_in = X if n < X.shape[1] else None      # see the reference for transform() below
        flat = int(p.get('dim', 2)) == 2
        # the rank step takes more neighbours than the affinities
        k_nb = p['n_neighbors']; k_all = min(max(k_nb, NEIGHBOURS), n - 1) if p.get('rank') and flat else k_nb
        dk = min(X.shape[1], p['knn_dim'])
        exact = float(n) * n * dk <= p['knn_exact_flops']
        Xfull = None
        mu_k = V_k = None            # the neighbour space as a map of the input: xk = (X - mu_k) @ V_k (V_k None: no rotation)
        if not exact:
            # one PCA serves both: kNN on the leading knn_approx_dim components, LMC/centres on pca_dim
            dk = min(X.shape[1], p['knn_approx_dim'])
            if p.get('knn_cand', 0):
                Xfull = X            # candidates re-ranked by exact distances in the full space
            if X.shape[1] > dk and len(X) >= X.shape[1] and p.get('knn_approx_max', dk) > dk:
                # as many components as reach 90 % of the variance, in [knn_approx_dim, knn_approx_max]: 100 keeps
                # image pixels denoised (MNIST), text / image-model embeddings need more (LLM features: 256)
                from anchormap._cpu_setup import pca_adaptive
                X, dk, mu_k, V_k = pca_adaptive(X, dk, p['knn_approx_max'], rows=p['pca_rows'], seed=seed, basis=True)
                self.info['knn_dims'] = dk
            elif X.shape[1] > dk:
                X, mu_k, V_k = _pca(X, dk, seed, basis=True)
            else:
                mu_k = X.mean(0); X = X - mu_k
            if Xfull is not None:    # the neighbours are re-ranked in the full space
                mu_k, V_k = Xfull.mean(0), None
        once = exact and X.shape[1] > dk >= p['pca_dim']
        if once:                     # one PCA for the neighbours (dk components) and the global terms (the first pca_dim)
            X, mu_k, V_k = _pca(X, dk, seed, basis=True)
        x = (X[:, :p['pca_dim']].copy() if once or not exact else _pca(X, p['pca_dim'], seed)) if X.shape[1] > p['pca_dim'] \
            else (X - X.mean(0)).astype(np.float32)
        # Micro-centres first; points are then reordered by centre so that kNN neighbours (mostly in the same or
        # nearby centres) are close in memory.
        k = max(2, min(p['n_centers'], n // 4))
        if n <= p['centres_small_n']:            # small inputs: fewer micro-centres
            k = max(2, min(k, p['centres_small_k']))
        k_coarse = max(2, min(k, int(round(float(p['nc_sqrt']) * n ** 0.5)))) if p.get('nc_sqrt', 0) else k
        if p['global_target'] != 'sheet':        # fine centres only serve the distances along the data
            k = k_coarse
        cd_ = p['centres_dim']

        def centres(x, k, epochs=3):
            if not (cd_ and cd_ < x.shape[1]):
                return emeans(x, k, epochs=p['em_epochs'], seed=seed, threads=self.threads)
            # micro-centres from the leading cd_ components; their means are then taken in the full x
            _, assign, cnt = emeans(np.ascontiguousarray(x[:, :cd_]), k, epochs=epochs, seed=seed, threads=self.threads)
            return CK.group_means(np.ascontiguousarray(x, np.float32), assign, k)[0].astype(np.float32), assign, cnt
        c, assign, cnt = centres(x, k, 1 if n > 32768 else 3)       # (the groups below take all epochs)
        perm = np.argsort(assign, kind='stable'); inv = np.empty_like(perm); inv[perm] = np.arange(n)
        X = X[perm]; x = np.ascontiguousarray(x[perm]); assign = assign[perm]
        cf, af = c, assign           # the finest centres: the groupings of other sizes are nested in them
        if exact:
            if once:
                xk = X
            elif X.shape[1] > dk:
                xk, mu_k, V_k = _pca(X, dk, seed, basis=True)
            else:
                mu_k = X.mean(0); xk = X - mu_k
            idx, dist = knn(xk, k_all, seed, exact_max=n, threads=self.threads)
            ref_x = xk[inv]
            del xk
        elif Xfull is not None:
            # HNSW candidates (knn_cand x k) on PCA-100, then exact full-space distances (recall ~.99)
            kc_ = int(round(p['knn_cand'] * k_all))
            cand, _ = knn(X, kc_, seed, exact_max=0, M=16, efc=64, efs=kc_ + 20, threads=self.threads)
            Xf = np.ascontiguousarray(Xfull[perm] - Xfull.mean(0), np.float32)
            idx, dist = CK.knn_rerank(Xf, cand, k_all, self.threads)
            ref_x = Xf[inv]
            del Xf, cand, Xfull
        else:
            # HNSW (M 16, efConstruction 64) on PCA-100
            idx, dist = knn(X, k_all, seed, exact_max=0, M=16, efc=64, efs=max(128, k_all + 8), threads=self.threads)
            ref_x = X[inv]
        # what transform() needs of the neighbour space, in the order of the input rows: the points, the map of the
        # input onto it, and the mean distance of every point to its close neighbours
        if X_in is not None and V_k is not None:
            # fewer rows than features: the scores came from the eigenvectors of the Gram matrix, and in float32 the
            # stored basis reproduces their smallest components only roughly. transform() must find the fitted rows
            # exactly where the basis puts them, so the reference is the projection itself (input order).
            ref_x = (X_in - mu_k) @ V_k
        del X_in
        self.info['_ref'] = dict(X=np.ascontiguousarray(ref_x, np.float32), mean=mu_k, V=V_k,
                                 scale=dist[:, :p['local_neighbors']].mean(1)[inv].astype(np.float32))
        del ref_x
        nb = np.ascontiguousarray(idx[:, :NEIGHBOURS], np.int32) if p.get('rank') and flat else None
        if k_all > k_nb:
            idx = np.ascontiguousarray(idx[:, :k_nb]); dist = np.ascontiguousarray(dist[:, :k_nb])
        knn10 = np.ascontiguousarray(idx[:, :10]) if p['global_target'] == 'test' else None
        self._log('centres + knn')
        ms = p['local_neighbors']
        dd = np.maximum(dist[:, :ms], 1e-12)
        okr = dd[:, 0] > 1e-9 * np.median(dd[:, -1])
        dd = dd[okr] if okr.sum() > 100 else dd
        self.info['intrinsic_dim'] = idim = float(1.0 / max(np.log(dd[:, -1:] / dd[:, :-1]).mean(1).mean(), 1e-6))
        ws = CK.fuzzy_rows(dist, ms, self.threads)
        wb = CK.perplexity_rows(dist, p['perplexity'], self.threads)
        for w_, part in ((ws, p['local_mix']), (wb, 1 - p['local_mix'])):        # rows sum to their part; in place
            total_ = w_.sum(1, keepdims=True); w_ *= part; w_ /= total_
        w = ws; w += wb
        self._spare = None
        if p.get('pull'):       # the long-range pull of a point falls with its local outlier ratio (as _gpu.py)
            far = np.maximum(dist[:, min(15, dist.shape[1]) - 1].astype(np.float64), 1e-30)
            self._spare = (np.maximum(far / np.median(far[idx[:, :15]], 1), 1.0) ** -p['pull']['spare']).astype(np.float32)
        if p['aff_top'] and p['aff_top'] < idx.shape[1]:
            # each row keeps its aff_top strongest (nearest) neighbour weights, renormalised
            t_ = int(p['aff_top']); idx = np.ascontiguousarray(idx[:, :t_]); w = np.ascontiguousarray(w[:, :t_])
            w /= w.sum(1, keepdims=True)
        # (1 - b) (w_ij + w_ji) / 2 + b sqrt(w_ij w_ji): one-sided (hub) edges lose weight (b = 0: t-SNE's mean)
        if idx.min() < 0 or idx.max() >= n:       # the native kernels index with these: fail loudly, never corrupt memory
            raise RuntimeError('kNN graph has out-of-range neighbour ids')
        rowptr, col, ew, ei = CK.symmetric_edges_blend(idx, w, n, float(p['aff_geo']), self.threads)
        ej = None                 # (the native path uses the CSR arrays; no int64 copy of the columns)
        P = (ew / ew.sum()).astype(np.float32)
        del idx, dist, w, ws, wb
        self._log('affinities', len(col), 'edges; ID', round(idim, 2))
        dc = cdist(c, c)
        dim = int(p.get('dim', 2))
        dci = dc; geo = None
        if p['global_target'] == 'sheet':        # same rule as the GPU engine (_gpu.py)
            G = centre_geodesic(c, p['geo_k'], self.threads); geo = (assign, G)
            sub = np.linspace(0, k - 1, min(k, 256)).astype(np.int64)
            fg = self._fit_2d(G[np.ix_(sub, sub)], np.maximum(cnt[sub], 1))
            if fg > 0.97:
                fg = self._fit_2d(G, cnt)
            sheet = min(1.0, max(0.0, (fg - 0.99) / 0.009))
            if sheet > 0 and fg <= self._fit_2d(dc, cnt):
                sheet = 0.0
            self.info.update(fit_geodesic=fg, sheet=sheet)
            gs = p['global_target'] = max(sheet, float(p['geo_base']))
            if sheet > 0:
                p['global_weight'] = float(p['global_weight']) * (1.0 + 3.0 * sheet)
                dci = (1.0 - gs) * dc + gs * G * (dc.mean() / max(G.mean(), 1e-12))
            elif k_coarse < k:
                k = k_coarse; c, assign, cnt = centres(x, k); dci = dc = cdist(c, c)
        cy = smacof(dci, classical_mds(dci, dim), cnt.astype(np.float64), iters=p['smacof_iters'], threads=self.threads, memo=self._memo)
        self._memo = {}
        cy = cy / cy.std() * p['init_scale'] / 3
        y0 = cy[assign] + local_offsets(x, c, cy, assign, p['init_neighbours'])
        y = np.ascontiguousarray(y0 / y0[:, 0].std() * 1e-2, dtype=np.float32)
        gt = p['global_target']
        lo_, hi_ = p['geo_id']
        geo_w = (min(1.0, max(0.0, (hi_ - idim) / (hi_ - lo_))) if gt in ('auto', 'test')
                 else {'euclidean': 0.0, 'geodesic': 1.0}.get(gt, gt))
        geo_w = float(geo_w)
        self.info['geodesic_weight'] = geo_w
        if geo_w > 0 and geo is None:
            geo = (assign, centre_geodesic(c, p['geo_k'], self.threads))
        Ggeo = np.zeros((1, 1), np.float32)
        self._geo = geo if geo_w > 0 else None
        self._log('start layout')
        self._rot = []
        if p.get('rot_sizes') and not self.info.get('sheet', 0) > 0 and p['global_weight'] > 0:
            self._rot = [(assign, k)]
            for j, q in enumerate(p['rot_sizes']):
                kj = max(2, int(round(q * n ** 0.5)))
                self._rot.append((af, len(cf)) if kj >= 0.9 * len(cf) else
                                 (emeans(cf, kj, seed=seed + 1000 * (j + 1), threads=self.threads)[1][af], kj))
        pool = []
        if p['cluster_weight'] > 0 or p['rigid'] > 0:
            rows_ = assign[rng.integers(0, n, min(n, 65536))]
            kmax = max(2, min(p['pool_kmax'], k // 2))
            kmin = min(p['pool_kmin'], kmax)
            kls = [int(round(math.exp(math.log(kmin) + rng.random() * (math.log(kmax) - math.log(kmin)))))
                   for _ in range(p['pool_size'])]
            csum, ccnt = CK.group_sums(x, assign, k)          # a cluster of centres: the sums of its centres

            def _entry(j):      # independent clusterings (own seeds), built in threads (native kernels release the GIL)
                kl = kls[j]
                cl, _, _ = CK.emeans(c, kl, seed=seed + 100 + j, threads=1, rows=rows_)
                lc = cdist(c, cl).argmin(1); lab = lc[assign]
                cn_ = np.bincount(lc, weights=ccnt, minlength=kl); mx = np.zeros((kl, csum.shape[1])); np.add.at(mx, lc, csum)
                mx /= np.maximum(cn_, 1.0)[:, None]
                cntl = cn_.astype(np.float32)
                ok = cntl > 0
                D = cdist(mx[ok], mx[ok])
                iu = np.triu_indices(int(ok.sum()), 1)
                return dict(lab=lab, kl=kl, cntl=cntl, ok=ok, iu=iu, dh=np.sqrt(D[iu]), D=D)
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max(1, int(self.threads or os.cpu_count() or 1))) as ex_:
                pool = list(ex_.map(_entry, range(p['pool_size'])))
            self._log('pool')
        late = p['late_exaggeration']
        late = (1 + min(2.0, max(0.0, (5 - idim) / 1.5))) if late == 'auto' else float(late)
        self.info['late_exaggeration'] = late
        upd = np.zeros_like(y); gains = np.ones_like(y)
        total = p['early_iters'] + p['n_iter']
        cntc = np.maximum(np.bincount(assign, minlength=k), 1).astype(np.float64)
        pw = np.maximum(np.bincount(ei, weights=P, minlength=n), 1e-12).astype(np.float32)
        m = min(n, max(p['lmc_points'], n // 2)); L = p['lmc_landmarks']     # global-term sample: half the points, >= lmc_points
        y = self._loop(y, upd, gains, x, rowptr, col, P, assign, k, Ggeo, geo_w, cntc, pw, pool, ei, ej, late,
                       total, n, m, L, knn10)
        if p.get('polish') and dim == 2:
            from anchormap._wpolish_cpu import rotated, wpolish_cpu
            axes = rotated(x); y = wpolish_cpu(x, y, self.threads, axes=axes, **p['polish'])
            if p.get('polish_fine', {}).get('passes'):
                y = wpolish_cpu(x, y, self.threads, axes=axes, **p['polish_fine'])
            self._log('polish')
            if nb is not None:
                ranks = landmark_ranks_cpu(self.info['_ref']['X'], seed, self.threads)      # in the order of the input rows; here: by centre
                if ranks is not None:
                    ranks = inv[ranks[0]], ranks[1][perm]
                y, self.info['_ref']['early'] = rankpolish_cpu(y, nb, self.threads, ranks)
                self._log('rank step')
        self._log('done')
        return y[inv]

    def _fit_2d(self, D, mass):
        """How well a 2-D layout can hold the centre distances D (as the GPU engine's _fit_2d)."""
        m = np.asarray(mass, np.float64)
        L = smacof(D, classical_mds(D, 2), m, iters=self.p['smacof_iters'], threads=self.threads, memo=self._memo)
        D = D.astype(np.float64); dm = cdist(L, L).astype(np.float64)
        w = np.outer(m, m); np.fill_diagonal(w, 0); w /= w.sum()
        a = D - (w * D).sum(); b = dm - (w * dm).sum()
        return float((w * a * b).sum() ** 2 / max((w * a * a).sum() * (w * b * b).sum(), 1e-12))

    def _loop(self, y, upd, gains, x, rowptr, col, P, assign, k, Ggeo, geo_w, cntc, pw, pool, ei, ej, late, total,
              n, m, L, knn10):
        """Iterations in C++: segments of rigid_every iterations; snapping and rigid moves run between segments."""
        from anchormap._native import NativeLoop
        p = self.p
        threads = self.threads
        self._csr = (rowptr, col)
        nl = NativeLoop(x, rowptr, col, P, assign, k, Ggeo, geo_w, cntc, L, m, True, p['coherent_mix'],
                        p['global_weight'], p['cluster_weight'] if pool else 0.0, p['fft_cell'], 2048, 1.0,
                        threads, int(p['random_state']) + 7)
        if y.shape[1] == 2:
            nl.set(11, int(p['exact_n2']))  # exact pairwise repulsion for small maps when cheaper than the grid
            r0_, r1_, c_ = p['p3m']         # near (exact, d < r1) / far (coarse grid, cell c_) split when cheaper
            nl.set(15, r0_); nl.set(16, r1_); nl.set(17, c_)
            nl.set(19, int(min(p['lmc_bank'], max(L, int(p['lmc_bank_mem'] // n)))))   # landmark bank (data distances once)
        nl.set(24, int(p.get('far_own', 0)))
        for a_, k_ in self._rot:
            nl.grouping(a_, k_, p.get('rot_every', 2))
        if p.get('momentum') is not None:
            nl.momentum(p['momentum'])
        restart = bool(p.get('ph_reset', 0)); nl.set(22, 25 if restart else 0)
        if self._geo is not None:
            nl.geodesics(*self._geo)
        nl.set(23, 1)                       # AVX2 reciprocal + one Newton step in the pair loops
        if y.shape[1] == 3:
            # all pairs up to exact_n3 points: exact, and faster than the grid with its near sums on 1 and on 2 threads
            # up to 10,000 (mnist, 3-D fit: 41 s against 55 s on 1 thread, 21 s against 30 s on 2; equal at 12,000 on 1)
            nl.set(6, 3); nl.set(7, p.get('fft_cell3', 0.75)); nl.set(8, p.get('fft_max_n3', 128)); nl.set(9, p.get('exact_n3', 10000))
            r0_, r1_ = p['split3']       # near (exact pairs) / far (grid) split, in grid cells
            nl.set(12, r0_); nl.set(13, r1_)
        nl.set(0, 1); nl.set(1, 1)          # tiled LMC pass, robust FFT box
        nl.set(2, 1)                        # point-LMC data side = global ranks
        if p['lmc_reuse'] > 1:
            nl.set(3, int(p['lmc_reuse']))  # point-LMC sample (and its data-side distances) reused for lmc_reuse steps
        ts = [float(t_) for t_, _ in p['schedule']]; ws_ = [float(w_) for _, w_ in p['schedule']]
        nl.sched(np.interp(np.arange(total) / max(1, total - 1), ts, ws_))
        for q in pool:
            nl.add_pool(q['lab'], q['kl'], q['cntl'], np.flatnonzero(q['ok']), q['iu'][0], q['iu'][1], q['dh'])
        early_iters = p['early_iters']
        late_end = early_iters + int(math.ceil(p['late_until'] * p['n_iter']))
        anneal = int(p.get('anneal', 0)); ex = exaggeration(p['early_exaggeration'], late, early_iters, p['n_iter'], late_end, anneal)
        pull = p.get('pull'); pull_its = []
        if pull:                # the long-range pull (_gpu_loop.py); its weights h are refreshed between segments
            h = np.zeros(n, np.float32); start = early_iters + int(math.ceil(pull['start'] * p['n_iter']))
            pull_its = list(range(start, total, pull['every'])); nl.pull(self._spare, h, pull['w'], pull['dof'], start)
        snap_every = p['snap_every'] if p['snap_threshold'] else 0
        rigid_every = p['rigid_every']
        seg = max(1, min(rigid_every, snap_every or rigid_every))
        csched = list(p['cell_sched']) if y.shape[1] == 2 else []; ccell = [p['fft_cell']]   # 2-D grid cell schedule
        it = 0
        # global_target='test': after the early phase run test_iters iterations with the Euclidean target, rewind,
        # run them with the ID-gated geodesic blend, keep the geodesic branch only when its sampled 10-NN overlap
        # (data vs map) is higher by more than test_eps, else restore the Euclidean branch.
        gT = int(p['test_iters'])
        gtest = p['global_target'] == 'test' and geo_w > 0 and knn10 is not None and 0 < gT <= p['n_iter']
        gphase = 0; gsnap = gE = qE = None
        if gtest:
            nl.set(4, 0.0); self.info['geodesic_weight'] = 0.0
            gpts = np.random.default_rng(int(p['random_state']) + 31).permutation(n)[:min(4096, n)]

            def glocal(y_):
                from scipy.spatial import cKDTree
                _, e_ = cKDTree(y_).query(y_[gpts], k=11, workers=threads)
                e_ = np.where(e_[:, :1] == gpts[:, None], e_[:, 1:], e_[:, :10])     # drop the point itself
                t_ = knn10[gpts]
                return float((t_[:, :, None] == e_[:, None, :]).any(2).mean())
            gsave = lambda: (y.copy(), upd.copy(), gains.copy(), nl.save_state())

            def gload(st):
                y[:] = st[0]; upd[:] = st[1]; gains[:] = st[2]; nl.load_state(st[3])
        tp_its = [early_iters + int(t_) for t_ in p.get('teleport_at', ())] if p.get('teleport', 0) and y.shape[1] == 2 else []
        while True:
            if gtest and gphase < 2:
                if gphase == 0 and it == early_iters and gsnap is None:
                    gsnap = gsave()
                elif gphase == 0 and it == early_iters + gT:
                    qE = glocal(y); gE = gsave(); gload(gsnap); gsnap = None
                    nl.set(4, geo_w); gphase = 1; it = early_iters
                elif gphase == 1 and it == early_iters + gT:
                    qG = glocal(y); use = qG - qE > float(p['test_eps'])
                    if not use:
                        gload(gE); nl.set(4, 0.0)
                    gE = None; gphase = 2
                    self.info['global_test'] = dict(local_euclidean=qE, local_geodesic=qG, gate=geo_w,
                                                     chose='geodesic' if use else 'euclidean')
                    self.info['geodesic_weight'] = geo_w if use else 0.0
            if it >= total:
                break
            early = it < early_iters
            if restart and it == early_iters:
                upd[:] = 0; gains[:] = 1
            if tp_its and it in tp_its:
                a_tp = self._rot[int(p['teleport_group']) % len(self._rot)][0] if self._rot and p.get('teleport_group') is not None else assign
                self.info['teleported'] = self.info.get('teleported', 0) + teleport(
                    x, y, a_tp, int(p['teleport']), upd, float(p.get('teleport_frac', 0)), int(p.get('teleport_win', 1)))
            if snap_every and not early and it % snap_every == 0:
                nl.snap(y, upd, gains, pw, p['snap_threshold'])
            if pool and p['rigid'] > 0 and not early and it < p['rigid_until'] * total and it % rigid_every == 0:
                y[:] = self._rigid(y, pool[(it // rigid_every) % len(pool)], ei, ej, P)
            nxt = min(total, (it // seg + 1) * seg)
            if it < early_iters < nxt:
                nxt = early_iters
            for t_ in tp_its:
                if it < t_ < nxt: nxt = t_
            if gtest and gphase < 2 and it < early_iters + gT < nxt:
                nxt = early_iters + gT
            if csched:
                cur = p['fft_cell']
                for f_, c_ in csched:
                    b_ = int(f_ * total)
                    if it >= b_: cur = c_
                    elif b_ < nxt: nxt = b_
                if cur != ccell[0]: nl.set(20, float(cur)); ccell[0] = cur
            if it in pull_its:
                r2 = pull['frac'] * 2.0 * float(np.median(((y - y.mean(0)) ** 2).sum(1)))
                CK.edge_share(rowptr, col, P, y, r2, h, threads)
                h[:] = np.clip((h - pull['lo']) / (pull['hi'] - pull['lo']), 0.0, 1.0)
            for t_ in pull_its:
                if it < t_ < nxt: nxt = t_
            if early_iters <= it < early_iters + anneal:        # the exaggeration changes every iteration
                nxt = it + 1
            nl.run(y, upd, gains, it, nxt, early_iters, total, p['early_exaggeration'], float(ex[it]), late_end, float(p['lr_div']))
            it = nxt
            if it == early_iters:
                self._log('early phase')
        self.info['timing'] = {k_: round(float(v_), 3) for k_, v_ in zip(['attraction', 'repulsion', 'point_lmc', 'cluster+step'], nl.timing)}
        self.info['timing'].update({f'lmc_{k_}': round(nl.L.an_last(nl.h, 3 + j), 3) for j, k_ in enumerate(['setup', 'pass1', 'pass2', 'scatter'])})
        return y

    def _rigid(self, y, item, ei, ej, P):
        """Rigid cluster moves: SMACOF of the clusters' map means toward the data's cluster-mean distances, applied
        as a translation per cluster (halved, then dropped, where it would stretch the kNN edges leaving it)."""
        p = self.p
        lab, kl, cntl, ok, D = item['lab'], item['kl'], item['cntl'], item['ok'], item['D']
        idx = np.flatnonzero(ok)
        gm = (_scatter2(lab, y, kl) / np.maximum(cntl, 1)[:, None])[idx]
        dl = cdist(gm, gm)
        Dp = D * (dl.sum() / max(D.sum(), 1e-12))
        w = cntl[idx]
        if 'smacof' not in item:      # weights are fixed per clustering: build W and the pseudo-inverse once
            W_ = np.outer(w, w).astype(np.float64); W_ = W_ / W_.mean(); np.fill_diagonal(W_, 0)
            V_ = -W_.copy(); np.fill_diagonal(V_, W_.sum(1))
            J_ = np.full_like(V_, 1.0 / len(V_))
            Vp_ = (np.linalg.inv(V_ + J_) if (W_.sum(1) > 0).all() else np.linalg.pinv(V_ + J_)) - J_
            item['smacof'] = (W_, Vp_)
        W_, Vp_ = item['smacof']
        Dp64 = np.ascontiguousarray(Dp, dtype=np.float64); ys = np.ascontiguousarray(gm, dtype=np.float64)
        floor = 1e-6 * float(Dp64.mean())
        ys = CK.smacof_loop(W_, Dp64, ys, Vp_, floor, 30, 1)
        tgt = ys.astype(np.float32) if np.isfinite(ys).all() else gm.astype(np.float32)
        wn = (w / w.sum())[:, None]
        mu_t = (wn * tgt).sum(0); mu_g = (wn * gm).sum(0)
        H = ((tgt - mu_t) * wn).T @ (gm - mu_g)
        U, _, Vt = np.linalg.svd(H)
        R = U @ np.diag([1.0] * (gm.shape[1] - 1) + [np.sign(np.linalg.det(U @ Vt))]) @ Vt
        tgt = (tgt - mu_t) @ R + mu_g
        delta = np.zeros((kl, y.shape[1]), np.float32); delta[idx] = p['rigid'] * (tgt - gm)
        if 'cross' not in item:      # kNN edges leaving each cluster (fixed per clustering): pair id a*kl+b
            item['cross'] = item['cross32'] = CK.cross_edges(lab, self._csr[0], self._csr[1], P, kl, self.threads)
        ce, cj, cp, pid = item['cross']
        # seam(delta)[a] = sum over a's leaving edges of p |(y_i - y_j) + (delta_a - delta_b)|^2
        #               = S0[a] + 2 sum_b V[a,b].(delta_a - delta_b) + sum_b W[a,b] |delta_a - delta_b|^2
        kk = kl * kl
        if 'seamW' not in item:
            item['seamW'] = np.bincount(pid, weights=cp, minlength=kk).reshape(kl, kl)
        W = item['seamW']
        from anchormap._native import seam as _seam
        V, S0 = _seam(item, y, kl, self.threads)

        def seam(d_):
            dd = d_[:, None, :] - d_[None, :, :]                       # [a, b, dim]
            return S0 + 2 * (V * dd).sum((1, 2)) + (W * (dd * dd).sum(2)).sum(1)
        before = np.maximum(S0, 1e-12)
        for _ in range(3):
            bad = seam(delta) > p['rigid_seam'] * before
            if not bad.any():
                break
            delta[bad] *= 0.5
        delta[seam(delta) > p['rigid_seam'] * before] = 0
        return (y + delta[lab]).astype(np.float32)
