"""GPU engine (PyTorch + Triton): setup on the GPU and a fused iteration loop with few kernel launches and no host
synchronisation inside an iteration (FFT grid re-planned every few iterations).

t-SNE core (multiscale affinities, FFT repulsion, openTSNE's optimiser) started from a centres-first SMACOF layout;
global terms: point LMC (correlation of map and data distances to random landmarks, data side as global ranks,
measured global target), cluster LMC over an e-means pool, rigid cluster moves, cluster heads, snapping.
"""
import math
import os
import time

import numpy as np
import torch

from anchormap._gpu_setup import (_pca, knn, knn_ivf, knn_refine, fuzzy_weights, perplexity_weights,
                                  _symmetric_edges_sort, symmetric_blend, emeans, _centre_geodesic, smacof,
                                  classical_mds, local_offsets)
from anchormap._gpu_kernels import attraction
from anchormap._gpu_parts import _Planner
from anchormap import _gpu_lmc as LK


def fit_gpu(X, p, threads=None, log=None):
    t0 = time.perf_counter()
    info = {}
    def _log(*a):
        if log:
            torch.cuda.synchronize()          # timings of the stages (verbose only)
            log(f'[{time.perf_counter() - t0:7.2f}s] [peak {torch.cuda.max_memory_allocated() / 2**30:5.2f} GiB] ' + ' '.join(str(v) for v in a))
    if threads:
        torch.set_num_threads(int(threads))
    with torch.no_grad():
        y = _fit(np.asarray(X, np.float32), p, info, _log)
    return y.cpu().numpy(), info


def _fit(X, p, info, _log):
    seed = int(p['random_state'])
    torch.manual_seed(seed)
    dev = 'cuda'
    x = torch.as_tensor(X, device=dev)
    n = x.shape[0]
    # Neighbours in the original space (PCA above knn_dim); centres and global terms in PCA space.
    V_eig = None
    if n > x.shape[1] and min(p['knn_dim'], p['pca_dim']) < x.shape[1] <= 4096:
        # one covariance eigendecomposition gives both projections (kNN space and global space) exactly, instead of
        # two randomised PCAs
        x = x - x.mean(0, keepdim=True)
        _, V_eig = torch.linalg.eigh((x.T @ x).double())
        V_eig = V_eig.flip(1).float()
    if V_eig is not None:
        xk = x @ V_eig[:, :p['knn_dim']] if x.shape[1] > p['knn_dim'] else x
    else:
        xk = _pca(x, p['knn_dim']) if x.shape[1] > p['knn_dim'] else x
    k_nb = min(p['n_neighbors'], n - 1)
    if n > p['exact_knn_max']:
        idx, dist = knn_ivf(xk, k_nb, nprobe=16, seed=seed)
        idx, dist = knn_refine(xk, idx, dist, rounds=2, fan=32)
    else:
        idx, dist = knn(xk, k_nb)
    del xk
    knn10 = idx[:, :10].contiguous()
    ms = min(p['local_neighbors'], k_nb)
    # Intrinsic dimension (Levina-Bickel MLE on the close-neighbour distances); duplicates (zero distances) excluded.
    dd = dist[:, :ms].clamp_min(1e-12)
    okr = dd[:, 0] > 1e-9 * dd[:, -1].median()
    dd = dd[okr] if okr.sum() > 100 else dd
    idim = float(1.0 / torch.log(dd[:, -1:] / dd[:, :-1]).mean(1).mean().clamp_min(1e-6))
    info['intrinsic_dim'] = idim
    if V_eig is not None:
        x = x @ V_eig[:, :p['pca_dim']] if x.shape[1] > p['pca_dim'] else x
        del V_eig
    else:
        x = _pca(x, p['pca_dim'])
    _log('knn + PCA')
    # Multiscale affinities: close neighbourhood (UMAP weights, ms nearest) + wide one (perplexity over all k).
    from anchormap._gpu_kernels import HAVE_TRITON
    if HAVE_TRITON:     # the bisections fused into one Triton kernel each (same arithmetic as the PyTorch versions)
        from anchormap._gpu_affk import fuzzy_weights_k as fuzzy_w, perplexity_weights_k as perplexity_w
    else:
        fuzzy_w, perplexity_w = fuzzy_weights, perplexity_weights
    ws, _ = fuzzy_w(dist[:, :ms], ms)
    ws = torch.cat([ws, torch.zeros(n, dist.shape[1] - ms, device=dev)], 1)
    wb = perplexity_w(dist, p['perplexity'])
    w = p['local_mix'] * ws / ws.sum(1, keepdim=True) + (1 - p['local_mix']) * wb / wb.sum(1, keepdim=True)
    del ws, wb, dist
    if p['aff_top'] and p['aff_top'] < idx.shape[1]:
        # each row keeps its aff_top strongest (nearest) neighbour weights, renormalised
        t_ = int(p['aff_top']); idx = idx[:, :t_].contiguous(); w = w[:, :t_]; w = w / w.sum(1, keepdim=True)
    # Symmetrisation: (1 - b) (w_ij + w_ji) / 2 + b sqrt(w_ij w_ji): one-sided (hub) edges lose weight.
    ei, ej, ew = symmetric_blend(idx, w, n, float(p['aff_geo']))
    del idx, w
    _log('affinities', ei.numel(), 'edges; ID', round(idim, 2))
    # Centres first: e-means micro-centres, SMACOF of their distances (classical MDS start).
    k = max(2, min(p['n_centers'], n // 4))
    c, assign, cnt = emeans(x, k, seed=seed)
    dc = torch.cdist(c, c)
    dim = int(p.get('dim', 2))
    cy = smacof(dc, classical_mds(dc, dim), cnt.float(), fast=True)
    cy = cy / cy.std() * p['init_scale'] / 3
    init = p.get('init', 'centres')
    if init == 'pca':          # ablation: top-2 principal components, same overall scale
        xc = x - x.mean(0, keepdim=True)
        _, ev = torch.linalg.eigh(xc.T.double() @ xc.double())
        y0 = (xc @ ev[:, -dim:].flip(1).float())
        y0 = y0 / y0.std() * p['init_scale'] / 3
    elif init == 'random':
        g = torch.Generator(device=dev).manual_seed(seed)
        y0 = torch.randn(n, dim, device=dev, generator=g) * p['init_scale'] / 3
    else:
        y0 = cy[assign] + local_offsets(x, c, cy, assign, p['init_neighbours'])
    del dc
    _log('start layout')
    gt = p['global_target']
    lo_, hi_ = p['geo_id']
    geo_w = (min(1.0, max(0.0, (hi_ - idim) / (hi_ - lo_))) if gt in ('auto', 'test')
             else float({'euclidean': 0.0, 'geodesic': 1.0}.get(gt, gt)))
    if p['global_weight'] <= 0:
        geo_w = 0.0
    Ggeo = _centre_geodesic(c, p['geo_k']) if geo_w > 0 else None
    late = p['late_exaggeration']
    late = (1 + min(2.0, max(0.0, (5 - idim) / 1.5))) if late == 'auto' else float(late)
    info['late_exaggeration'] = late
    pool = []
    if p['cluster_weight'] > 0 or p['rigid'] > 0 or p['heads'] > 0:
        pool = _pool(x, c, assign, n, p, seed)
        _log('pool')
    y = _loop(x, ei, ej, ew, y0, n, assign, Ggeo, geo_w, pool, late, knn10, p, info, _log)
    _log('done')
    return y


def _pool(x, c, assign, n, p, seed):
    """e-means-style clusterings of the micro-centres with k log-uniform in [pool_kmin, pool_kmax]: batched weighted
    Lloyd k-means on the micro-centres (weights = their point counts), all clusterings at once and without host
    synchronisation in the iterations; every point takes its micro-centre's cluster, and the cluster means are the
    centres' weighted means (= the means of their points)."""
    dev = x.device
    gen = torch.Generator(device='cpu').manual_seed(seed + 90)
    kmin = p['pool_kmin']
    kmax = max(kmin, min(p['pool_kmax'], c.shape[0] // 2))
    kls = [int(round(math.exp(math.log(kmin) + torch.rand(1, generator=gen).item() * (math.log(kmax) - math.log(kmin)))))
           for _ in range(p['pool_size'])]
    kls = [max(2, min(kl, c.shape[0])) for kl in kls]
    k, D = c.shape; J = len(kls); K = max(kls)
    wc = torch.bincount(assign, minlength=k).float()
    g = torch.Generator(device=dev).manual_seed(seed + 100)
    W = wc[None].expand(J, k).contiguous()
    nz = int((wc > 0).sum())
    init = torch.multinomial(W, K, replacement=nz < K, generator=g)                 # [J, K] centres, prob ~ count
    C = c[init]                                                                      # [J, K, D]
    valid = torch.arange(K, device=dev)[None, :] < torch.as_tensor(kls, device=dev)[:, None]
    pad = torch.where(valid, 0.0, float('inf'))[:, None, :]
    off = (torch.arange(J, device=dev) * K)[:, None]
    cw = (c * wc[:, None]).repeat(J, 1); wr = wc.repeat(J)
    cb = c[None].expand(J, k, D)
    for _ in range(p['pool_iters'] + 1):
        a = (torch.cdist(cb, C) + pad).argmin(2)                                     # [J, k]
        fa = (a + off).reshape(-1)
        S = torch.zeros(J * K, D, device=dev).index_add_(0, fa, cw)
        Ws = torch.zeros(J * K, device=dev).index_add_(0, fa, wr)
        Cn = (S / Ws.clamp_min(1e-30)[:, None]).view(J, K, D)
        C = torch.where((Ws > 0).view(J, K, 1), Cn, C)
    Ws = Ws.view(J, K); ok_all = Ws > 0
    nos = ok_all.sum(1).tolist()                                                     # the one host sync
    pool = []
    for j, kl in enumerate(kls):
        lab = a[j][assign]
        cntl = Ws[j, :kl].clone(); ok = ok_all[j, :kl]
        mx = C[j, :kl]
        no = nos[j]
        iu = torch.triu_indices(no, no, 1, device=dev)
        Dm = torch.cdist(mx[ok], mx[ok])
        pool.append(dict(lab=lab, kl=kl, cntl=cntl, ok=ok, okidx=torch.nonzero(ok).squeeze(1), iu=iu,
                         dh=Dm[iu[0], iu[1]].sqrt(), D=Dm))
    return pool


_SNAP_CHUNK = 1 << 24      # edges per chunk: bounds the temporaries at ~16M x 2 floats for million-point maps


def _snap_stats(y, ei, ej, P, pw):
    """Neighbour mean (P-weighted) of every point and the weighted spread around it, edge chunk by edge chunk."""
    mu = torch.zeros_like(y)
    for a in range(0, ei.numel(), _SNAP_CHUNK):
        b = a + _SNAP_CHUNK
        mu.index_add_(0, ei[a:b], P[a:b, None] * y[ej[a:b]])
    mu /= pw[:, None]
    sp = torch.zeros(y.shape[0], device=y.device, dtype=y.dtype)
    for a in range(0, ei.numel(), _SNAP_CHUNK):
        b = a + _SNAP_CHUNK
        e = ei[a:b]
        sp.index_add_(0, e, P[a:b] * ((y[ej[a:b]] - mu[e]) ** 2).sum(1))
    return mu, sp / pw


def _rigid_step(y, item, ei, ej, P, rigid, seam_thr):
    """Rigid cluster moves: SMACOF of one clustering's map means toward the data's distances between the cluster
    means (scaled to the map), Procrustes-aligned to the current means; each cluster moves a fraction `rigid` of
    the way. A move that stretches the kNN edges leaving the cluster by more than seam_thr is halved (twice), then
    dropped."""
    lab, kl, cntl, D, idx = item['lab'], item['kl'], item['cntl'], item['D'], item['okidx']
    dev = y.device
    dim = y.shape[1]
    gm = (torch.zeros(kl, dim, device=dev).index_add_(0, lab, y) / cntl.clamp_min(1)[:, None])[idx]
    dl = torch.cdist(gm, gm)
    Dp = D * (dl.sum() / D.sum().clamp_min(1e-12))
    w = cntl[idx]
    tgt = smacof(Dp, gm, w, iters=30, fast=True)
    wn = (w / w.sum())[:, None]
    mu_t = (wn * tgt).sum(0); mu_g = (wn * gm).sum(0)
    H = ((tgt - mu_t) * wn).T @ (gm - mu_g)
    U, _, Vt = np.linalg.svd(H.double().cpu().numpy())            # dim x dim: on the CPU
    R = torch.as_tensor(U @ np.diag([1.0] * (dim - 1) + [np.sign(np.linalg.det(U @ Vt))]) @ Vt, device=dev, dtype=y.dtype)
    tgt = (tgt - mu_t) @ R + mu_g
    delta = torch.zeros(kl, dim, device=dev); delta[idx] = rigid * (tgt - gm)
    if 'cross' not in item:          # kNN edges leaving each cluster (fixed per clustering): pair id a*kl+b
        cr = lab[ei] != lab[ej]
        ce, cj, cp = ei[cr], ej[cr], P[cr]
        pid = lab[ce] * kl + lab[cj]
        item['cross'] = (ce, cj, cp, pid, torch.zeros(kl * kl, device=dev).index_add_(0, pid, cp).view(kl, kl))
    ce, cj, cp, pid, Wab = item['cross']
    # seam(delta)[a] = sum over a's leaving edges of p |(y_i - y_j) + (delta_a - delta_b)|^2
    #               = S0[a] + 2 sum_b V[a,b].(delta_a - delta_b) + sum_b W[a,b] |delta_a - delta_b|^2   (one edge pass)
    e_ = y[ce] - y[cj]
    V = torch.zeros(kl * kl, dim, device=dev).index_add_(0, pid, cp[:, None] * e_).view(kl, kl, dim)
    S0 = torch.zeros(kl, device=dev).index_add_(0, lab[ce], cp * (e_ * e_).sum(1))
    del e_

    def seam(dl_):
        dd = dl_[:, None, :] - dl_[None, :, :]
        return S0 + 2 * (V * dd).sum((1, 2)) + (Wab * (dd * dd).sum(2)).sum(1)
    before = S0.clamp_min(1e-12)
    for _ in range(3):
        bad = seam(delta) > seam_thr * before
        if not bad.any():
            break
        delta[bad] *= 0.5
    delta[seam(delta) > seam_thr * before] = 0
    return y + delta[lab]


def _loop(x, ei, ej, ew, y0, n, assign, Ggeo, geo_w, pool, late, knn_idx, p, info, _log):
    dev = x.device
    seed = int(p['random_state'])
    P = (ew / ew.sum()).contiguous()
    rowptr = torch.zeros(n + 1, dtype=torch.int64, device=dev)
    rowptr[1:] = torch.cumsum(torch.bincount(ei, minlength=n), 0)
    col32 = ej.to(torch.int32).contiguous()
    y = (y0 / y0[:, 0].std() * 1e-2).contiguous()
    upd = torch.zeros_like(y); gains = torch.ones_like(y)
    early_iters, n_iter = p['early_iters'], p['n_iter']
    total = early_iters + n_iter
    dim = y.shape[1]
    if dim == 3:
        rep = _Planner(1.0, cell=p.get('rep_cell3', 0.75), max_n=p.get('rep_max_n3', 256), quad=True, dim=3,
                       exact_n=int(n <= p.get('rep_exact_n3', 0)))
    else:
        rep = _Planner(1.0, cell=p['rep_cell'], quad=p['rep_interp'] == 'quad')
    kc = int(assign.max()) + 1
    cntc = torch.bincount(assign, minlength=kc).float().clamp_min(1)[:, None]
    cnt1 = cntc[:, 0].contiguous()
    pw = torch.zeros(n, device=dev).index_add_(0, ei, P).clamp_min(1e-12)
    m = min(n, max(p['lmc_points'], n // 2)); L = p['lmc_landmarks']     # global-term sample: half the points, >= lmc_points
    lam = p['global_weight']; gmics = p['cluster_weight']
    xc = x.contiguous(); Gc = Ggeo.contiguous() if Ggeo is not None else None
    hgen = torch.Generator().manual_seed(seed + 8)        # head selection on the host (no sync)
    heads = None; ysc = 1.0; nh = len(pool)
    sched_t = [float(t_) for t_, _ in p['schedule']]; sched_w = [float(w_) for _, w_ in p['schedule']]
    snap_every = p['snap_every']
    heads_until = p['heads_until'] * total
    rigid_until = p['rigid_until'] * total
    late_end = early_iters + p['late_until'] * n_iter
    # global_target='test': after the early phase run test_iters iterations with the Euclidean target, rewind, run
    # them with the ID-gated geodesic blend, keep the geodesic branch only when its sampled 10-NN overlap (data vs
    # map) is higher by more than test_eps; otherwise restore the Euclidean branch's state.
    gtest = p['global_target'] == 'test' and geo_w > 0 and lam > 0 and 0 < p['test_iters'] <= n_iter
    info['geodesic_weight'] = geo_w
    gt_phase = 0; gt_snap = gt_E = gt_qE = None
    if gtest:
        gt_T = int(p['test_iters']); gt_eps = float(p['test_eps'])
        gt_g = geo_w; geo_w = 0.0
        gt_pts = torch.randperm(n, generator=torch.Generator().manual_seed(seed + 31))[:min(4096, n)].to(dev)
        gt_k = min(10, knn_idx.shape[1])

        def gt_local(y_):
            d_ = torch.cdist(y_[gt_pts], y_)
            d_[torch.arange(len(gt_pts), device=dev), gt_pts] = float('inf')
            e_ = d_.topk(gt_k, largest=False).indices; t_ = knn_idx[gt_pts, :gt_k]
            return float((t_[:, :, None] == e_[:, None, :]).any(2).float().mean())

        def gt_save(y_, upd_, gains_, heads_, nh_, ysc_):
            return (y_.clone(), upd_.clone(), gains_.clone(), heads_, nh_, ysc_,
                    torch.cuda.get_rng_state(dev), torch.get_rng_state(), hgen.get_state())

        def gt_load(st):
            torch.cuda.set_rng_state(st[6], dev); torch.set_rng_state(st[7]); hgen.set_state(st[8])
            rep.plan = None
            lmc_cache.clear()
            return st[0].clone(), st[1].clone(), st[2].clone(), st[3], st[4], st[5]
    from anchormap._gpu_cluster import ClusterTerm
    cterms = [ClusterTerm(q['lab'], q['kl'], q['cntl'], q['okidx'], q['iu'], q['dh'], dim=dim) for q in pool] if gmics > 0 else []
    luts = {}       # rank lookup table per global target (geo weight)
    lmc_reuse = int(p.get('lmc_reuse', 1)); lmc_cache = {}
    exact_rank = bool(p.get('exact_rank')) or os.environ.get('ANCHORMAP_EXACT_RANK') == '1'      # diagnostics: sort-based ranks
    prof = {} if os.environ.get('ANCHORMAP_PROFILE') == '1' else None
    tprev = [0.0]

    def tick(label):            # ANCHORMAP_PROFILE=1: synchronising per-section timer (diagnostics only)
        if prof is not None:
            torch.cuda.synchronize(); t_ = time.perf_counter()
            if tprev[0]:
                prof[label] = prof.get(label, 0.0) + t_ - tprev[0]
            tprev[0] = t_

    def cell_of(it_):           # grid cell size (map units) of the 2-D repulsion at iteration it_
        cur_ = p['rep_cell']
        for f_, c_ in p['cell_sched']:
            if it_ >= int(f_ * total):
                cur_ = c_
        return cur_
    rp_every = 5                # the FFT grid box is re-planned every rp_every iterations (every one at first)
    # The plain recipe (2-D, no heads / rigid moves / snapping / geodesic target) runs as CUDA graphs: attraction +
    # repulsion per grid size, the global term (fresh / reused sample), the cluster table per clustering, and the
    # step; the per-iteration scalars come from a device table, so no host synchronisation inside an iteration.
    use_graph = (dim == 2 and rep.quad and not (pool and p['heads'] > 0) and p['rigid'] <= 0 and not snap_every
                 and not gtest and not exact_rank and lam > 0 and geo_w == 0 and lmc_reuse > 1)
    info['graph'] = use_graph
    if use_graph:
        from anchormap._gpu_kernels import RepulsionDev
        from anchormap._gpu_graph import GraphRunner
        GR = GraphRunner()
        rdev = RepulsionDev(rep.f, n, dev, exact=n <= p['exact_n'])
        cmix = float(p['coherent_mix'])
        rows, flags = [], []
        for it_ in range(total):
            if it_ < early_iters:
                ex_ = float(p['early_exaggeration'])
                rows.append([ex_, 0.0, cmix, max(n / max(ex_, 1.0), 50.0), 0.5, 0.0, 0.0, 0.0])
                flags.append((False, False))
                continue
            ex_ = late if it_ < late_end else 1.0
            gs_ = float(np.interp(it_ / max(1, total - 1), sched_t, sched_w))
            lr_ = max(n / max(ex_, p['lr_div']), 50.0)
            hascl_ = bool(pool) and gmics > 0 and gs_ > 0
            rows.append([ex_, lam * gs_, cmix, lr_, 0.8, gs_, gmics * gs_, 0.0]); flags.append((gs_ > 0, hascl_))
        S_tab = torch.tensor(rows, dtype=torch.float32, device=dev)
        row_s = torch.zeros(8, device=dev)
        a_s = torch.zeros_like(y); Z_s = torch.zeros(1, device=dev); rout_s = torch.zeros(4, n, device=dev)
        gl_s = torch.zeros_like(y); gc_s = torch.zeros(kc, dim, device=dev)
        klmax = max([ct.kl for ct in cterms] or [1])
        tab_s = torch.zeros(klmax, dim, device=dev); lab_s = torch.zeros(n, dtype=torch.int32, device=dev)
        L_st = {}
        gst = dict(lut=None, age=lmc_reuse)
        itd = torch.zeros(1, dtype=torch.long, device=dev)      # device iteration counter (row of S_tab)

        def g_rep():
            row_s.copy_(S_tab.index_select(0, itd).view(-1))
            a_s.copy_(attraction(rowptr, col32, P, y, 1.0))
            Z_, o_ = rdev(y)
            Z_s.copy_(Z_.clamp_min(1e-12)); rout_s.copy_(o_)

        def g_fresh():
            pts_ = torch.randint(0, n, (m,), device=dev); lm_ = torch.randint(0, n, (L,), device=dev)
            c_ = {}
            r_ = LK.lmc_grad(y, xc, pts_, lm_, assign, Gc, 0.0, kc, True, rank='global', bufs='lut', lut=gst['lut'],
                             cache=c_, fresh=True)
            gl_s.copy_(r_[0]); gc_s.copy_(r_[1])
            if not L_st:
                L_st.update(pts=pts_.clone(), lm=lm_.clone(), A=c_['A'].clone(), B=c_['B'].clone(),
                            sb=c_['sb'].clone(), sbb=c_['sbb'].clone())
            else:
                for k_ in ('A', 'B', 'sb', 'sbb'):
                    L_st[k_].copy_(c_[k_])
                L_st['pts'].copy_(pts_); L_st['lm'].copy_(lm_)

        def g_reuse():
            r_ = LK.lmc_grad(y, xc, L_st['pts'], L_st['lm'], assign, Gc, 0.0, kc, True, rank='global', bufs='lut',
                             lut=gst['lut'], cache=dict(A=L_st['A'], B=L_st['B'], sb=L_st['sb'], sbb=L_st['sbb']),
                             fresh=False)
            gl_s.copy_(r_[0]); gc_s.copy_(r_[1])

        def g_cl(ci):
            ct_ = cterms[ci]
            t_ = ct_.table(y, 1.0)
            tab_s[:ct_.kl].copy_(t_ * row_s[6]); lab_s.copy_(ct_.lab)

        def g_step(need_, hascl_):
            LK.step_d(y, upd, gains, a_s, rout_s, Z_s, gl_s if need_ else None, gc_s if need_ else None, cnt1, assign,
                      row_s, lab_s if hascl_ else None, tab_s if hascl_ else None)
            itd.add_(1)

        def gstep(it_):
            need_, hascl_ = flags[it_]
            if it_ == 0:
                itd.fill_(0)
            if rep.f.cell != cell_of(it_):
                rep.f.cell = cell_of(it_); rep.plan = None
            if not rdev.exact and (rep.plan is None or it_ % (2 if it_ < early_iters else rp_every) == 0
                                   or early_iters <= it_ < early_iters + 10):
                rep.replan(y); rdev.plan(*rep.plan)
            GR(('rep', rdev.N), g_rep)
            if need_:
                if gst['lut'] is None:            # first global step: rank table from this sample (eager)
                    pts_ = torch.randint(0, n, (m,), device=dev); lm_ = torch.randint(0, n, (L,), device=dev)
                    r_ = LK.lmc_grad(y, xc, pts_, lm_, assign, Gc, 0.0, kc, True, rank='global', bufs='lut', lut=None)
                    gst['lut'] = r_[2]; gl_s.copy_(r_[0]); gc_s.copy_(r_[1]); gst['age'] = lmc_reuse
                elif gst['age'] >= lmc_reuse:
                    GR('fresh', g_fresh); gst['age'] = 1
                else:
                    GR('reuse', g_reuse); gst['age'] += 1
            if hascl_:
                ci_ = it_ % len(cterms)
                GR(('cl', ci_), lambda: g_cl(ci_))
            GR(('step', need_, hascl_), lambda: g_step(need_, hascl_))

    it = -1
    while True:
        it += 1
        tick('other')
        if gtest and gt_phase < 2:
            if gt_phase == 0 and it == early_iters and gt_snap is None:
                gt_snap = gt_save(y, upd, gains, heads, nh, ysc)
            elif gt_phase == 0 and it == early_iters + gt_T:
                gt_qE = gt_local(y); gt_E = gt_save(y, upd, gains, heads, nh, ysc)
                y, upd, gains, heads, nh, ysc = gt_load(gt_snap); gt_snap = None
                geo_w = gt_g; gt_phase = 1; it = early_iters
            elif gt_phase == 1 and it == early_iters + gt_T:
                gt_qG = gt_local(y); use_geo = gt_qG - gt_qE > gt_eps
                if not use_geo:
                    y, upd, gains, heads, nh, ysc = gt_load(gt_E); geo_w = 0.0
                gt_E = None; gt_phase = 2
                info['global_test'] = dict(local_euclidean=gt_qE, local_geodesic=gt_qG, gate=gt_g,
                                           chose='geodesic' if use_geo else 'euclidean')
                info['geodesic_weight'] = geo_w
        if it >= total:
            break
        early = it < early_iters
        if use_graph:
            gstep(it)
            if it == total - 1:
                _log('iteration', it + 1, 'graph captures', GR.n_capt)
                info['graph_captures'] = GR.n_capt; info['graph_capture_s'] = round(GR.t_capt, 3)
            continue
        exag = p['early_exaggeration'] if early else late
        if not early and it >= late_end:
            exag = 1.0      # late exaggeration only for the first part of the main phase
        mom = 0.5 if early else 0.8
        gsched = float(np.interp(it / max(1, total - 1), sched_t, sched_w))
        lr = max(n / max(exag, 1.0 if early else p['lr_div']), 50.0)
        if dim == 2 and rep.quad and rep.f.cell != cell_of(it):
            rep.f.cell = cell_of(it); rep.plan = None
        if rep.plan is None or it % (int(os.environ.get('ANCHORMAP_RE_EARLY', '1')) if it < early_iters + 10 else rp_every) == 0:
            rep.replan(y)
        tick('test+plan')
        a = attraction(rowptr, col32, P, y, 1.0)
        tick('attraction')
        if dim == 3:
            Z, rout = rep.f.call_planned(y, rep.plan[0], rep.plan[1])
        elif rep.quad:
            lo0_, lo1_, ext_ = rep.plan
            Z, rout = rep.f.call_planned(y, lo0_, lo1_, ext_)
        else:
            lo0_, lo1_, ext_ = rep.plan
            Z, rout = rep.f.call_planned(y, lo0_, lo1_, ext_, raw=True, outl=rep.outl, isout=rep.isout)
        tick('repulsion')
        gl_f = gc_f = None; extra = None
        if lam > 0 and gsched > 0:
            lut_ = luts.get(geo_w)
            # sample reuse (as the CPU engine's lmc_reuse): the points, landmarks and data side stay for `reuse`
            # steps; a new global target (geo_w) or a fresh rank table starts a new sample
            fresh = (lmc_reuse <= 1 or exact_rank or lut_ is None or lmc_cache.get('geo') != geo_w
                     or lmc_cache.get('age', lmc_reuse) >= lmc_reuse)
            if fresh:
                pts = torch.randint(0, n, (m,), device=dev)
                lm = torch.randint(0, n, (L,), device=dev)
                lmc_cache.clear(); lmc_cache.update(pts=pts, lm=lm, geo=geo_w, age=0)
            else:
                pts, lm = lmc_cache['pts'], lmc_cache['lm']
            res_ = LK.lmc_grad(y, xc, pts, lm, assign, Gc, geo_w, kc, True, rank='global',
                               bufs=None if exact_rank else 'lut', lut=lut_,
                               cache=lmc_cache if (lmc_reuse > 1 and lut_ is not None and not exact_rank) else None,
                               fresh=fresh)
            gl_f, gc_f = res_[0], res_[1]
            lmc_cache['age'] = lmc_cache.get('age', 0) + 1
            if lut_ is None and not exact_rank:
                luts[geo_w] = res_[2]
                lmc_cache['age'] = lmc_reuse          # no cached data side yet: next step draws a fresh sample
        tick('point_lmc')
        if pool and p['heads'] > 0 and not early and it < heads_until:
            if heads is None:
                from anchormap._gpu_heads_fused import HeadsFused
                heads = HeadsFused([(q['lab'], q['kl']) for q in pool], dev, p['heads_lr'], p['heads_temp'], seed + 7, dim=dim)
                nh = len(pool)
                ysc = float(y.std())
                mw = min(n, int(p.get('heads_warm_points', m)))
                for _ in range(int(p['heads_warm'])):    # warm start on the current map
                    pts_ = torch.randint(0, n, (mw,), device=dev)
                    heads.step(y, pts_, ysc, list(range(nh)), scale=nh)
            pts = torch.randint(0, n, (m,), device=dev)
            sel = torch.randperm(nh, generator=hgen)[:p['heads_k']].tolist()
            w_ = p['heads'] * (1.0 - it / max(1.0, heads_until))           # linear decay
            extra = torch.zeros_like(y)
            heads.step(y, pts, ysc, sel, gy=extra, gy_alpha=w_ / ysc)
        tick('heads')
        cl_ = None
        if pool and gmics > 0 and not early and gsched > 0:
            ct = cterms[it % len(cterms)]
            cl_ = (ct.lab, ct.table(y, gmics * gsched))
        tick('cluster_lmc')
        if snap_every and not early and it % snap_every == 0:
            mu, sp = _snap_stats(y, ei, ej, P, pw)
            far = (((y - mu) ** 2).sum(1) > (p['snap_threshold'] ** 2) * sp.clamp_min(1e-8))[:, None]
            y = torch.where(far, mu, y); upd = torch.where(far, torch.zeros_like(upd), upd)
            gains = torch.where(far, torch.ones_like(gains), gains)
        tick('snap')
        if pool and p['rigid'] > 0 and not early and it < rigid_until and it % p['rigid_every'] == 0:
            y = _rigid_step(y, pool[(it // p['rigid_every']) % len(pool)], ei, ej, P, p['rigid'], p['rigid_seam'])
        tick('rigid')
        y = LK.step(y.contiguous(), upd, gains, a, rout, Z, gl_f, gc_f, cnt1, assign, extra, exag,
                    lam * gsched, p['coherent_mix'], lr, mom, cl=cl_)
        tick('step')
        if it == early_iters - 1 or (gtest and it == early_iters + p['test_iters'] - 1 and gt_phase < 2) or it == total - 1:
            _log('iteration', it + 1, 'test phase', gt_phase if gtest else '-')
    if prof is not None:
        info['profile'] = {k_: round(v_, 3) for k_, v_ in sorted(prof.items(), key=lambda kv: -kv[1])}
    if use_graph:
        GR.close()
        rdev.prm.clear(); rdev.spec.clear()
        y = y.clone()
        L_st.clear()
        torch.cuda.empty_cache()
    return y
