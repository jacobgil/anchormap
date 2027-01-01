"""GPU engine (PyTorch + Triton): setup on the GPU and a fused iteration loop with few kernel launches and no host
synchronisation inside an iteration (FFT grid re-planned every few iterations).

t-SNE core (multiscale affinities, FFT repulsion, openTSNE's optimiser) started from a centres-first SMACOF layout;
global terms: point LMC (correlation of map and data distances to random landmarks, data side as global ranks,
measured global target), cluster LMC over an e-means pool, rigid cluster moves, cluster heads, snapping. 2-D maps are
finished by the window polish (_wpolish.py) and the rank step (_rankpolish.py).
"""
import math
import os
import time

import numpy as np
import torch

from anchormap._gpu_setup import (_pca, knn, knn_ivf, knn_refine, symmetric_blend, _centre_geodesic, smacof,
                                  classical_mds, local_offsets, morton_order)
from anchormap._gpu_affk import fuzzy_weights_k, perplexity_weights_k
from anchormap._gpu_cluster import Clusterings, ClusterTerm
from anchormap._gpu_emeans import emeans
from anchormap._gpu_graph import GraphRunner
from anchormap._gpu_kernels import RepulsionDev, attraction
from anchormap._gpu_loop import MAX_POINTS, ROW, FusedLoop, pull_target
from anchormap._gpu_parts import _Planner
from anchormap._params import exaggeration
from anchormap._rank_sizes import NEIGHBOURS
from anchormap._rankpolish import landmark_ranks, rankpolish
from anchormap._wpolish import wpolish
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
        X = torch.as_tensor(X, device='cuda', dtype=torch.float32)
        y, nb, ranks = _fit(X, p, info, _log)
        if p.get('polish') and p['dim'] == 2:
            y = wpolish(X, y, **p['polish'])
            if p.get('polish_fine', {}).get('passes'):
                y = wpolish(X, y, batch=256, **p['polish_fine'])
            if nb is not None:
                y, info['_ref']['early'] = rankpolish(y, nb, ranks)
            _log('polish')
        return y.cpu().numpy(), info


def _fused(p, n):
    """Whether the main loop runs as fused CUDA graphs: 2-D with the global terms, without the options that need the plain loop."""
    return (p['dim'] == 2 and p['global_weight'] > 0 and p['global_target'] != 'test' and not p['heads'] > 0 and not p['rigid'] > 0
            and not p['snap_every'] and p['lmc_reuse'] > 1 and n <= MAX_POINTS)


def _fit(X, p, info, _log):
    seed = int(p['random_state'])
    torch.manual_seed(seed)
    dev = 'cuda'
    x = X
    n = x.shape[0]
    fused = _fused(p, n)
    # Neighbours in the original space (PCA above knn_dim); centres and global terms in PCA space.
    V_eig = None
    mu_k = V_k = None            # the neighbour space as a map of the input: xk = (x - mu_k) @ V_k (None: no shift / rotation)
    if n > x.shape[1] and min(p['knn_dim'], p['pca_dim']) < x.shape[1] <= 4096:
        # one covariance eigendecomposition gives both projections (kNN space and global space) exactly, instead of
        # two randomised PCAs
        mu_k = x.mean(0)
        x = x - x.mean(0, keepdim=True)
        _, V_eig = torch.linalg.eigh((x.T @ x).double())
        V_eig = V_eig.flip(1).float()
    if V_eig is not None:
        xk = x @ V_eig[:, :p['knn_dim']] if x.shape[1] > p['knn_dim'] else x
        V_k = V_eig[:, :p['knn_dim']] if x.shape[1] > p['knn_dim'] else None
    elif x.shape[1] > p['knn_dim']:
        xk, mu_k, V_k = _pca(x, p['knn_dim'], basis=True)
    else:
        xk = x
    k_nb = min(p['n_neighbors'], n - 1)
    k_all = min(max(k_nb, NEIGHBOURS), n - 1) if p.get('rank') else k_nb         # the rank step takes more than the affinities
    if n > p['exact_knn_max']:
        idx, dist = knn_ivf(xk, k_all, nprobe=16, seed=seed)
        idx, dist = knn_refine(xk, idx, dist, rounds=2, fan=32); idx = idx.long()
    else:
        idx, dist = knn(xk, k_all)
    # what transform() needs of the neighbour space (host memory): the points, the map of the input onto it, and the
    # mean distance of every point to its close neighbours
    info['_ref'] = dict(X=xk.cpu().numpy(), mean=None if mu_k is None else mu_k.cpu().numpy(),
                        V=None if V_k is None else V_k.cpu().numpy(),
                        scale=dist[:, :min(p['local_neighbors'], k_nb)].mean(1).cpu().numpy())
    nb = idx[:, :NEIGHBOURS].int() if p.get('rank') else None
    ranks = landmark_ranks(xk, seed) if p.get('rank') and p['dim'] == 2 else None
    del xk, V_k
    if k_all > k_nb:
        idx = idx[:, :k_nb].contiguous(); dist = dist[:, :k_nb].contiguous()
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
    ws, _ = fuzzy_weights_k(dist[:, :ms], ms)
    ws = torch.cat([ws, torch.zeros(n, dist.shape[1] - ms, device=dev)], 1)
    wb = perplexity_weights_k(dist, p['perplexity'])
    s_, b_ = ws.sum(1, keepdim=True), wb.sum(1, keepdim=True)
    w = ws.mul_(p['local_mix']).div_(s_).add_(wb.mul_(1 - p['local_mix']).div_(b_))         # in place: n x k numbers each
    del ws, wb
    spare = None
    if p.get('pull'):
        # the pull of a point falls with its local outlier ratio: the distance to its 15th neighbour over the median of the same distance
        # at its 15 nearest neighbours (isolated points keep their place)
        far = dist[:, min(15, k_nb) - 1].clamp_min(1e-30)
        spare = (far / far[idx[:, :15]].median(1).values).clamp_min(1.0).pow(-p['pull']['spare'])
    del dist
    if p['aff_top'] and p['aff_top'] < idx.shape[1]:
        # each row keeps its aff_top strongest (nearest) neighbour weights, renormalised
        t_ = int(p['aff_top']); idx = idx[:, :t_].contiguous(); w = w[:, :t_]; w = w / w.sum(1, keepdim=True)
    _log('affinities; ID', round(idim, 2))
    # Centres first: e-means micro-centres, SMACOF of their distances (classical MDS start).
    k = k_fine = max(2, min(p['n_centers'], n // 4))
    if p.get('nc_sqrt', 0):      # groups of about sqrt(n) points: a group's shared global move is an average over many points
        k = max(2, min(k, int(round(float(p['nc_sqrt']) * n ** 0.5))))
    k_coarse = k
    if p['global_target'] in ('sheet', 'geodesic'):
        k = k_fine               # distances along the data need fine centres (few centres short-cut a rolled sheet)
    c, assign, cnt = emeans(x, k, seed=seed)
    cf, af = c, assign           # the finest centres: the groupings of other sizes are nested in them
    dc = torch.cdist(c, c)
    dim = int(p.get('dim', 2))
    dci = dc; geo_fine = None; flat = None
    if p['global_target'] == 'sheet':
        # A rolled-up sheet can be laid out in 2-D (almost) exactly when distances are measured along the data. If so, the
        # target and the start layout follow those distances, with a stronger pull; otherwise they get a small share.
        Gf = _centre_geodesic(c, p['geo_k']); G = Gf.to(dc.dtype)
        geo_fine = (Gf, None)
        sub = torch.linspace(0, k - 1, min(k, 256), device=dev).long()      # cheap check on 256 centres first
        fg = _fit_2d(G[sub][:, sub], cnt[sub].float().clamp_min(1))[0]
        if fg > 0.97:
            fg = _fit_2d(G, cnt.float())[0]
        sheet = min(1.0, max(0.0, (fg - 0.99) / 0.009))
        if sheet > 0:
            fit, flat = _fit_2d(dc, cnt.float())
            if fg <= fit:                    # straight-line distances fit just as well: not rolled up
                sheet = 0.0
        info.update(fit_geodesic=fg, sheet=sheet)
        p['global_target'] = max(sheet, float(p['geo_base']))
        if sheet > 0:
            p['global_weight'] = float(p['global_weight']) * (1.0 + 3.0 * sheet)
            gs = p['global_target']
            dci = (1.0 - gs) * dc + gs * G * (dc.mean() / G.mean().clamp_min(1e-12))
        elif k_coarse < k:
            geo_fine = (Gf, (assign.contiguous(), int(c.shape[0])))       # the fine centres keep serving the geodesics
            k = k_coarse; c, assign, cnt = emeans(x, k, seed=seed); dci = dc = torch.cdist(c, c); flat = None
    # the layout of the check above is the start layout when it was made from the same distances
    cy = flat if flat is not None and dci is dc and dim == 2 else smacof(dci, classical_mds(dci, dim), cnt.float(), fast=True)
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
    del dc, dci, flat
    # The points are renumbered along a Morton curve of the start layout, on which a point already sits near its neighbours: the
    # attraction then reads the map at the neighbours of consecutive points. The result is put back in the input order.
    order = morton_order(y0); inv = torch.empty_like(order); inv[order] = torch.arange(n, device=dev)
    x = x[order].contiguous(); idx = inv[idx[order]].int(); w = w[order]; knn10 = inv[knn10[order]]; y0 = y0[order].contiguous()
    af = assign[order].contiguous() if af is assign else af[order].contiguous(); assign = assign[order].contiguous()
    if geo_fine is not None and geo_fine[1] is not None:
        geo_fine = (geo_fine[0], (geo_fine[1][0][order].contiguous(), geo_fine[1][1]))
    if spare is not None:
        spare = spare[order]
    # Symmetrisation: (1 - b) (w_ij + w_ji) / 2 + b sqrt(w_ij w_ji): one-sided (hub) edges lose weight.
    ei, ej, ew = symmetric_blend(idx, w, n, float(p['aff_geo']))
    del idx, w
    _log('start layout,', ei.numel(), 'edges')
    gt = p['global_target']
    lo_, hi_ = p['geo_id']
    geo_w = (min(1.0, max(0.0, (hi_ - idim) / (hi_ - lo_))) if gt in ('auto', 'test')
             else float({'euclidean': 0.0, 'geodesic': 1.0}.get(gt, gt)))
    if p['global_weight'] <= 0:
        geo_w = 0.0
    Ggeo = geo_assign = None
    if geo_w > 0 and geo_fine is not None:
        Ggeo, geo_assign = geo_fine
    elif geo_w > 0 and k < k_fine:             # distances along the data on fine centres of their own
        cg, ag, _ = emeans(x, k_fine, seed=seed + 1)
        Ggeo = _centre_geodesic(cg, p['geo_k']); geo_assign = (ag.to(assign.dtype).contiguous(), int(cg.shape[0]))
    elif geo_w > 0:
        Ggeo = _centre_geodesic(c, p['geo_k'])
    late = p['late_exaggeration']
    late = (1 + min(2.0, max(0.0, (5 - idim) / 1.5))) if late == 'auto' else float(late)
    info['late_exaggeration'] = late
    pool = []
    if p['cluster_weight'] > 0 or p['rigid'] > 0 or p['heads'] > 0:
        pool = Clusterings(x, c, assign, p, seed) if fused else _pool(x, c, assign, n, p, seed)
        _log('pool')
    rot = []            # further groupings (sizes as multiples of sqrt(n)): the shared pull takes them in turn
    if p.get('rot_sizes') and not info.get('sheet', 0) > 0 and p['global_weight'] > 0:
        if Ggeo is not None and geo_assign is None:
            geo_assign = (assign.clone(), int(c.shape[0]))
        for j_, q_ in enumerate(p['rot_sizes']):
            kj = max(2, int(round(q_ * n ** 0.5)))
            rot.append((af if kj >= 0.9 * len(cf) else emeans(cf, kj, seed=seed + 1000 * (j_ + 1))[1][af]).to(assign.dtype).contiguous())
        _log('groupings')
    edges = [ei, ej, ew]; del ei, ej, ew        # handed over: the loop frees the edge lists once its own form is built
    y = (_fused_loop if fused else _loop)(x, edges, y0, n, assign, rot, Ggeo, geo_assign, geo_w, pool, late, spare, knn10, p, info, _log)
    _log('done')
    return y[inv], nb, ranks


def _fit_2d(D, mass):
    """How well a 2-D layout can hold the centre distances D: (mass-weighted squared correlation with the distances of
    their SMACOF layout, that layout)."""
    L = smacof(D, classical_mds(D, 2), mass, fast=True); dm = torch.cdist(L, L)
    w = mass[:, None] * mass[None, :]; w.fill_diagonal_(0); w = w / w.sum()
    a = D - (w * D).sum(); b = dm - (w * dm).sum()
    return float((w * a * b).sum() ** 2 / ((w * a * a).sum() * (w * b * b).sum()).clamp_min(1e-12)), L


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


def _teleport(x, y, assign, k, upd=None, frac=0.0, win=1):
    """Groups placed away from their data neighbours move as a whole: a group with fewer than frac of its k nearest
    groups in the data among its win * k nearest groups on the map (frac 0: none among its k nearest) goes to the mean map
    position of its k data neighbours, beside them (offset by twice its own radius away from the map centre). Moved points
    lose their momentum. Returns the number of groups moved."""
    a = assign.long(); G = int(a.max()) + 1; cnt = torch.bincount(a, minlength=G).clamp_min(1).to(y.dtype)
    if G < 2 * k + 2:
        return 0
    cx = torch.zeros(G, x.shape[1], device=x.device, dtype=torch.float32).index_add_(0, a, x.float()) / cnt[:, None]
    cy = torch.zeros(G, 2, device=y.device, dtype=y.dtype).index_add_(0, a, y) / cnt[:, None]
    dx = torch.cdist(cx, cx); dy = torch.cdist(cy, cy); dx.fill_diagonal_(float('inf')); dy.fill_diagonal_(float('inf'))
    nx = dx.topk(k, largest=False).indices; ny = dy.topk(k, largest=False).indices
    if frac > 0:        # misplaced: fewer than frac of the k data neighbours are among the win * k nearest groups on the map
        if G < win * k + 2:
            return 0
        ny = dy.topk(win * k, largest=False).indices
        hit = (nx[:, :, None] == ny[:, None, :]).any(2).float().mean(1) >= frac
    else:
        hit = (nx[:, :, None] == ny[:, None, :]).any(2).any(1)
    bad = (~hit) & (cnt >= 5)
    if not bool(bad.any()):
        return 0
    tgt = cy[nx].mean(1)                                                         # [G, 2] where the data neighbours are
    r = torch.zeros(G, device=y.device, dtype=y.dtype).index_add_(0, a, (y - cy[a]).pow(2).sum(1)) / cnt
    away = tgt - cy.mean(0); away = away / away.norm(dim=1, keepdim=True).clamp_min(1e-12)
    shift = torch.where(bad[:, None], tgt + away * r.sqrt()[:, None] * 2 - cy, torch.zeros_like(cy))
    y.add_(shift[a])
    if upd is not None:
        upd.mul_((~bad[a])[:, None].to(upd.dtype))        # moved points start without momentum
    return int(bad.sum())


def _groupings(assign, rot):
    """([(group of every point, points per group)], number of groups): the start layout's grouping and those that take turns with it."""
    kc = max(int(a.max()) for a in [assign] + rot) + 1
    return [(a.contiguous(), torch.bincount(a, minlength=kc).float().clamp_min(1)) for a in [assign] + rot], kc


def _teleports(p, dim):
    return p.get('teleport_at', ()) if p.get('teleport') and dim == 2 else ()


def _teleport_groups(x, y, groupings, upd, p):
    group = groupings[p['teleport_group'] % len(groupings)][0]
    return _teleport(x, y, group, p['teleport'], upd, p['teleport_frac'], p['teleport_win'])


def _csr(edges, n):
    """[source, target, weight] (sorted by source; the list is emptied) -> (row pointers, targets, weights that sum to 1)."""
    ei, ej, ew = edges; edges.clear()
    rowptr = torch.zeros(n + 1, dtype=torch.int64, device=ei.device)
    rowptr[1:] = torch.cumsum(torch.bincount(ei, minlength=n), 0)
    return rowptr, ej.to(torch.int32).contiguous(), (ew / ew.sum()).contiguous()


def _cell_at(p, it, total):
    """Grid cell size (map units) of the 2-D repulsion at iteration it."""
    cell = p['rep_cell']
    for f, c in p['cell_sched']:
        if it >= int(f * total):
            cell = c
    return cell


REPLAN = 5                # the FFT grid box is re-planned every so many iterations (more often at first)


def _fused_loop(x, edges, y0, n, assign, rot, Ggeo, geo_assign, geo_w, clusters, late, spare, knn_idx, p, info, _log):
    """The default 2-D loop: every iteration is one CUDA graph (_gpu_loop.py), its scalars come from a table on the device, and
    the host waits for the GPU only at a few re-plans of the repulsion grid."""
    dev = x.device; edges = _csr(edges, n)
    early_iters, n_iter = p['early_iters'], p['n_iter']; total = early_iters + n_iter
    y = (y0 / y0[:, 0].std() * 1e-2).contiguous(); upd = torch.zeros_like(y); gains = torch.ones_like(y)
    groupings, _ = _groupings(assign, rot); rot_every = p['rot_every']
    clusters = clusters if isinstance(clusters, Clusterings) and p['cluster_weight'] > 0 else None
    pull = p.get('pull'); restart = bool(p.get('ph_reset')); soft_until = early_iters + (25 if restart else 0)
    ex = exaggeration(p['early_exaggeration'], late, early_iters, n_iter, early_iters + p['late_until'] * n_iter, p.get('anneal', 0))
    t = np.arange(total); main = t >= early_iters
    ramp = np.where(main, np.interp(t / max(1, total - 1), *zip(*p['schedule'])), 0.0)
    pulled = main & (t - early_iters >= pull['start'] * n_iter) if pull else np.zeros(total, bool)
    table = np.zeros((total + 1, ROW), np.float32)
    table[:total, 0] = ex
    table[:total, 1] = p['global_weight'] * ramp
    table[:total, 2] = p['coherent_mix']
    table[:total, 3] = np.maximum(n / np.maximum(ex, np.where(main, p['lr_div'], 1.0)), 50.0)
    table[:total, 4] = 0.5
    table[soft_until:total, 4] = p['momentum'][soft_until - early_iters:]
    table[:total, 5] = p['cluster_weight'] * ramp
    table[:total, 6] = t % len(clusters.kl) if clusters is not None else 0
    table[:total, 7] = np.where(main, t // rot_every % len(groupings), 0)
    table[:total, 8] = ramp > 0
    flags = [(bool(g), bool(g) and clusters is not None, bool(q)) for g, q in zip(ramp > 0, pulled)]
    plan = _Planner(1.0, cell=p['rep_cell'], quad=True, split=p['rep_split2'])
    rep = RepulsionDev(plan.f, dev, exact=n <= p['exact_n'])
    runner = GraphRunner()
    info['geodesic_weight'] = geo_w; info['graph'] = True
    loop = FusedLoop(runner, y, upd, gains, edges, torch.as_tensor(table, device=dev), flags, pull, spare, rep, x.contiguous(),
                     Ggeo.contiguous() if Ggeo is not None else None, geo_w, geo_assign, groupings, clusters,
                     min(n, max(p['lmc_points'], n // 2)), p['lmc_landmarks'], p['lmc_reuse'])
    try:
        loop.refresh(0)
        for it in range(total):
            if (it - early_iters) in _teleports(p, 2):
                moved = _teleport_groups(x, y, groupings, upd, p); info['teleported'] = info.get('teleported', 0) + moved
                loop.refresh(it)
                if moved:
                    plan.plan = None                # moved groups may lie outside the grid's box: a new one from the map as it is now
            if restart and it == early_iters:       # in place: the graphs hold these buffers
                upd.zero_(); gains.fill_(1.0)
            cell = _cell_at(p, it, total)
            if plan.f.cell != cell:
                plan.f.cell = cell; plan.plan = None
            if not rep.exact and (plan.plan is None or it % (2 if it < early_iters else REPLAN) == 0 or early_iters <= it < early_iters + 10):
                if plan.plan is not None and it >= early_iters + 60:
                    plan.replan_lagged(y)
                else:
                    plan.replan(y)
                rep.plan(*plan.plan)
            loop(it)
    finally:
        runner.close()                          # also when the fit fails
    _log('iteration', total, 'graph captures', runner.n_capt)
    info['graph_captures'] = runner.n_capt; info['graph_capture_s'] = round(runner.t_capt, 3)
    return y.clone()


def _loop(x, edges, y0, n, assign, rot, Ggeo, geo_assign, geo_w, pool, late, spare, knn_idx, p, info, _log):
    """The loop for 3-D maps and for the options _fused_loop does not cover."""
    dev = x.device
    ei, ej, ew = edges; edges.clear()
    seed = int(p['random_state'])
    rowptr, col32, P = _csr([ei, ej, ew], n)
    y = (y0 / y0[:, 0].std() * 1e-2).contiguous()
    upd = torch.zeros_like(y); gains = torch.ones_like(y)
    early_iters, n_iter = p['early_iters'], p['n_iter']
    restart = bool(p.get('ph_reset', 0))       # a fresh optimiser state when exaggeration ends, low momentum for 25 steps
    soft_until = early_iters + (25 if restart else 0)
    total = early_iters + n_iter
    dim = y.shape[1]
    if dim == 3:
        rep = _Planner(1.0, cell=p.get('rep_cell3', 0.75), max_n=p.get('rep_max_n3', 256), quad=True, dim=3,
                       exact_n=int(n <= p.get('rep_exact_n3', 0)), split=p.get('rep_split3'))
    else:
        rep = _Planner(1.0, cell=p['rep_cell'], quad=p['rep_interp'] == 'quad', split=p.get('rep_split2'))
    rot_every = int(p.get('rot_every', 2))
    groupings, kc = _groupings(assign, rot); assign, cnt1 = groupings[0]
    pw = torch.zeros(n, device=dev).index_add_(0, ei, P).clamp_min(1e-12)
    del ew
    if not (p['rigid'] > 0 or p['snap_every']):
        ei = ej = None      # only the rigid moves and the snap read the edge lists: 16 bytes per edge freed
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
            lmc_cache.clear(); pull_at.clear()
            return st[0].clone(), st[1].clone(), st[2].clone(), st[3], st[4], st[5]
    cterms = [ClusterTerm(q['lab'], q['kl'], q['cntl'], q['okidx'], q['iu'], q['dh'], dim=dim) for q in pool] if gmics > 0 else []
    pull_at = []    # iteration of the last refresh of the long-range pull's weights
    luts = {}       # rank lookup table per global target (geo weight)
    lmc_reuse = int(p.get('lmc_reuse', 1)); lmc_cache = {}
    prof = {} if os.environ.get('ANCHORMAP_PROFILE') == '1' else None
    tprev = [0.0]

    def tick(label):            # ANCHORMAP_PROFILE=1: synchronising per-section timer (diagnostics only)
        if prof is not None:
            torch.cuda.synchronize(); t_ = time.perf_counter()
            if tprev[0]:
                prof[label] = prof.get(label, 0.0) + t_ - tprev[0]
            tprev[0] = t_

    ex_tab = exaggeration(p['early_exaggeration'], late, early_iters, n_iter, late_end, p.get('anneal', 0))
    pull = p.get('pull'); pull_w = None
    if pull:            # the long-range pull (see _gpu_loop.py) as a second pass over the edges
        row = torch.repeat_interleave(torch.arange(n, device=dev), rowptr[1:] - rowptr[:-1]); target = col32.long()
        pull_p = P * torch.minimum(spare[row], spare[target]); del row
        pull_from = early_iters + pull['start'] * n_iter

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
        if (it - early_iters) in _teleports(p, dim):
            moved = _teleport_groups(x, y, groupings, upd, p); info['teleported'] = info.get('teleported', 0) + moved
            if moved:
                rep.plan = None
        if rot and not early and it % rot_every == 0:
            assign, cnt1 = groupings[(it // rot_every) % len(groupings)]
        exag = float(ex_tab[it])
        mom = 0.5 if it < soft_until else float(p['momentum'][it - early_iters]) if p.get('momentum') is not None else 0.8
        if restart and it == early_iters:
            upd.zero_(); gains.fill_(1.0)
        gsched = float(np.interp(it / max(1, total - 1), sched_t, sched_w))
        lr = max(n / max(exag, 1.0 if early else p['lr_div']), 50.0)
        if dim == 2 and rep.quad and rep.f.cell != _cell_at(p, it, total):
            rep.f.cell = _cell_at(p, it, total); rep.plan = None
        if rep.plan is None or it < early_iters + 10 or it % REPLAN == 0:
            rep.replan(y)
        tick('test+plan')
        a = attraction(rowptr, col32, P, y, 1.0)
        if pull and it >= pull_from:
            if not pull_at or it - pull_at[0] >= pull['every']:
                pull_w = pull_p * pull_target(rowptr, col32, P, y, pull)[target]; pull_at[:] = [it]
            a.add_(attraction(rowptr, col32, pull_w, y, pull['dof']), alpha=pull['w'])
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
            fresh = (lmc_reuse <= 1 or lut_ is None or lmc_cache.get('geo') != geo_w
                     or lmc_cache.get('age', lmc_reuse) >= lmc_reuse)
            if fresh:
                pts = torch.randint(0, n, (m,), device=dev)
                lm = torch.randint(0, n, (L,), device=dev)
                lmc_cache.clear(); lmc_cache.update(pts=pts, lm=lm, geo=geo_w, age=0)
            else:
                pts, lm = lmc_cache['pts'], lmc_cache['lm']
            res_ = LK.lmc_grad(y, xc, pts, lm, assign, Gc, geo_w, kc, True, geo_assign=geo_assign, rank='global',
                               bufs='lut', lut=lut_,
                               cache=lmc_cache if (lmc_reuse > 1 and lut_ is not None) else None,
                               fresh=fresh)
            gl_f, gc_f = res_[0], res_[1]
            lmc_cache['age'] = lmc_cache.get('age', 0) + 1
            if lut_ is None:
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
                    lam * gsched, p['coherent_mix'], lr, mom, cl=cl_,
                    far=n / max(float((y * y).sum()), 1e-12) if p.get('far_own') and gl_f is not None else 0.0)
        tick('step')
        if it == early_iters - 1 or (gtest and it == early_iters + p['test_iters'] - 1 and gt_phase < 2) or it == total - 1:
            _log('iteration', it + 1, 'test phase', gt_phase if gtest else '-')
    if prof is not None:
        info['profile'] = {k_: round(v_, 3) for k_, v_ in sorted(prof.items(), key=lambda kv: -kv[1])}
    return y
