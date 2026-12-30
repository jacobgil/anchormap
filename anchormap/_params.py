"""Presets and the mapping from public parameters to the engines' internal ones."""
import math

import numpy as np

# Public parameters a preset sets (None in AnchorMap(...) = take the preset's value).
PRESETS = {
    # Local neighbourhoods and the global layout together: the global terms (straight-line data distances) ramp in
    # after early exaggeration and then stay on. Benchmark default.
    'default': dict(global_weight=12.0, global_fade=0.0, global_target='sheet', cluster_weight=0.5, rigid=0.0,
                    heads=0.0, snap_threshold=0.0),
    # Stronger global structure (distance correlation, DEMaP) for some local detail.
    'global': dict(global_weight=21.0, global_fade=0.0, global_target='sheet', cluster_weight=0.5, rigid=0.0,
                   heads=0.0, snap_threshold=0.0),
    # Plain t-SNE objective (all global terms off) from the centres-first start layout.
    'local': dict(global_weight=0.0, global_fade=0.0, global_target='euclidean', cluster_weight=0.0, rigid=0.0,
                  heads=0.0, snap_threshold=0.0, early_iters=50, n_iter=750, polish=False),
}

PUBLIC_DEFAULTS = dict(perplexity=30.0, n_neighbors=90, local_neighbors=15, local_mix=0.5, early_iters=25,
                       n_iter=350, early_exaggeration=12.0, late_exaggeration=1.1, n_centers=1024, pca_dim=256,
                       denoise=False, polish=True)

GLOBAL_TARGETS = ('sheet', 'test', 'auto', 'euclidean', 'geodesic')

# Final local refinement in overlapping windows of the map (_wpolish.py, _wpolish_cpu.py).
# far: extra repulsion for pairs that are far apart in the data (per standard deviation above the point's mean distance).
POLISH = dict(k=15, rep_w=1.5, lr=0.08, tether=0.7, steps=8, cal_it=8, far=1.0)

RAMP_ITERS = 50       # main-phase iterations over which the global terms ramp in

# Settings of 2-D fits (global terms on) that move with the number of points: log-linearly from the value of small inputs at SMALL
# points to the one given here at LARGE points. Inputs outside the range take the nearer end.
SMALL, LARGE = 5000, 20000
LARGE_PERPLEXITY = 2.0                                              # factor on the perplexity, with 3 x as many neighbours
LARGE_MIX = 0.4375                                                  # local_mix
LARGE_LR_DIV = 1.2                                                  # learning rate n / lr_div
LARGE_POLISH = dict(k=20, tether=0.3, far=3.0, lr=0.12)
LARGE_FINE_PASSES = 4                                               # further passes of the polish, in windows of 256 points
# Long-range pull (see _gpu_loop.py): none up to SMALL points, full weight w from 10,000 points.
PULL = dict(w=0.004, dof=2500.0, start=0.3, spare=6.0, lo=0.4, hi=0.7, frac=0.01, every=100)
PULL_LARGE = 10000


def exaggeration(early, late, early_iters, n_iter, late_end, anneal=0):
    """Exaggeration of every iteration: `early`, then `late` up to iteration late_end and 1 after it. anneal: over that many
    main-phase iterations it falls geometrically from early to late instead of in one jump (the map grows scale by scale)."""
    e = np.full(early_iters + n_iter, float(early))
    for it in range(early_iters, early_iters + n_iter):
        v = late if it < late_end else 1.0
        f = (it - early_iters + 1) / anneal if anneal and early > 0 else 1.0
        e[it] = max(v, early * (max(v, 1e-6) / early) ** f) if f < 1.0 else v
    return e


def momentum(n_iter):
    """Momentum of every main-phase iteration: 0.8 while the global terms ramp in, 0.9 in between (350 iterations then
    reach what 750 do at 0.8), 0.8 again at the end so that the points settle."""
    i = np.arange(n_iter)
    return 0.8 + 0.1 * np.clip(np.minimum((i - 50) / 50, (n_iter - 60 - i) / 60), 0.0, 1.0)


def schedule(early_iters, n_iter, fade=0.0, ramp=RAMP_ITERS):
    """Piecewise-linear factor on the global terms over the run (fraction of all iterations): off during early
    exaggeration, a linear ramp to 1 over the first `ramp` main-phase iterations, then 1 to the end; with fade > 0,
    linearly to 0 over the last `fade` of the run. The ramp lets the clusters formed under early exaggeration settle
    before the global terms move them (switching the global terms on at full strength tears clusters apart)."""
    total = early_iters + n_iter
    start = round(max(0.0, early_iters / total - 0.001), 4)
    full = round(min(1.0, (early_iters + min(ramp, n_iter)) / total), 4)
    pts = [(0.0, 0.0), (start, 0.0), (full, 1.0)]
    fade = float(fade or 0.0)
    if fade > 0:
        fs = round(1.0 - fade, 6)
        if fs <= full:
            raise ValueError(f'global_fade={fade}: the fade must start after the ramp (global_fade < {1 - full:.3f})')
        pts += [(fs, 1.0), (1.0, 0.0)]
    elif full < 1.0:
        pts += [(1.0, 1.0)]
    return tuple(pts)


def internal(pub, engine):
    """Resolved public parameters -> the engine's parameter dict."""
    gt = pub['global_target']
    if gt not in GLOBAL_TARGETS and not isinstance(gt, (int, float)):
        raise ValueError(f'global_target must be one of {GLOBAL_TARGETS} or a weight in [0, 1], got {gt!r}')
    if pub['denoise'] not in (False, True, 'auto'):
        raise ValueError(f"denoise must be False, True or 'auto', got {pub['denoise']!r}")
    snap = float(pub['snap_threshold'] or 0.0)
    p = dict(
        random_state=pub['random_state'], perplexity=float(pub['perplexity']), n_neighbors=int(pub['n_neighbors']),
        local_neighbors=int(pub['local_neighbors']), local_mix=float(pub['local_mix']), aff_geo=0.0, aff_top=30,
        pca_dim=int(pub['pca_dim']), n_centers=int(pub['n_centers']), init_scale=10.0, init_neighbours=16,
        early_iters=int(pub['early_iters']), n_iter=int(pub['n_iter']), early_exaggeration=float(pub['early_exaggeration']),
        late_exaggeration=pub['late_exaggeration'], late_until=1.0, lr_div=3.0,
        global_weight=float(pub['global_weight']), global_target=gt, geo_id=(8.0, 16.0), geo_k=10,
        schedule=schedule(int(pub['early_iters']), int(pub['n_iter']), pub['global_fade']),
        test_iters=250, test_eps=0.01, lmc_landmarks=64, coherent_mix=0.7,
        cluster_weight=float(pub['cluster_weight']), rigid=float(pub['rigid']), rigid_every=25, rigid_until=0.6,
        rigid_seam=1.5, pool_size=16, pool_kmin=8, pool_kmax=256,
        denoise=pub['denoise'], snap_threshold=snap, snap_every=50 if snap > 0 else 0,
        cell_sched=((0.0, 1.5), (0.9, 0.75)),     # 2-D repulsion grid cell (map units): coarse, then finer at the end
    )
    if engine == 'cpu':
        p.update(knn_dim=1024, knn_exact_flops=1e11, knn_approx_dim=100, knn_approx_max=256, fft_cell=0.75, lmc_reuse=4,
                 lmc_points=4096, pca_rows=32768, centres_small_n=16384, centres_small_k=1024, centres_dim=64, em_epochs=2,
                 smacof_iters=100, exact_n2=20000, p3m=(2.0, 6.0, 2.0), split3=(0.0, 2.0), lmc_bank=512, lmc_bank_mem=6.4e7)
    else:
        p.update(knn_dim=256, exact_knn_max=200_000, rep_cell=0.4, rep_interp='quad', heads=float(pub['heads']), heads_until=0.6,
                 heads_k=4, heads_lr=0.05, heads_temp=1.0, heads_warm=200, heads_warm_points=8192, lmc_reuse=4,
                 lmc_points=16384, exact_n=11000, pool_iters=10,
                 rep_cell3=0.75, rep_max_n3=192, rep_exact_n3=30000, rep_split3=(1.0, 3.0), rep_split2=(1.0, 3.0))
    if p['test_iters'] > p['n_iter']:
        p['test_iters'] = p['n_iter']
    if p['global_weight'] > 0:
        # Momentum schedule with a larger step; the optimiser restarts when exaggeration ends.
        p.update(momentum=momentum(p['n_iter']), lr_div=2.0, ph_reset=1)
        # About 1.5 sqrt(n) groups share a part of the global pull; the GPU engine keeps all affinity neighbours.
        # Groupings of other sizes (nested in the fine centres) take turns with it, rot_every iterations each.
        p.update(nc_sqrt=1.5, rot_sizes=(0.75, 3.0, 6.0), rot_every=2)
        # Points far outside the bulk of the map follow their own pull: the group and cluster parts fade out between 2.5 and 4 times
        # the map's root-mean-square radius (constants in the engines). Without this a few points can drift far away.
        p.update(far_own=1)
        # A group placed away from its data neighbours moves there once, 2/7 into the main phase: a group of the coarsest
        # grouping fewer than half of whose 10 nearest groups in the data are among its 30 nearest on the map.
        p.update(teleport=10, teleport_frac=0.5, teleport_win=3, teleport_group=1, teleport_at=(int(round(p['n_iter'] * 2 / 7)),))
        if engine != 'cpu':
            p['aff_top'] = 0
        if gt == 'sheet':
            p.update(geo_base=0.07)
    if gt == 'sheet' and p['global_weight'] <= 0:
        p['global_target'] = 'euclidean'
    if pub['polish']:
        p['polish'] = dict(POLISH)
    return p


def fit_to_n(p, n):
    """Neighbourhood sizes and cluster counts that n points can support (small inputs)."""
    p = dict(p)
    p['n_neighbors'] = int(max(2, min(p['n_neighbors'], n - 1)))
    p['local_neighbors'] = int(max(2, min(p['local_neighbors'], p['n_neighbors'])))
    p['perplexity'] = float(min(p['perplexity'], max(1.5, (p['n_neighbors'] - 1) / 3.0)))
    if n > 400_000 and p['aff_top'] == 0:
        p['aff_top'] = 45        # large inputs: the nearest 45 neighbours (half the GPU memory, same quality)
    k = min(p['n_centers'], n // 4)
    p['n_centers'] = int(max(2, k))
    p['pool_kmax'] = int(max(2, min(p['pool_kmax'], p['n_centers'] // 2)))
    p['pool_kmin'] = int(max(2, min(p['pool_kmin'], p['pool_kmax'])))
    return p


def size_share(n, small=SMALL, large=LARGE):
    """Position of n between small (0) and large (1) on a log scale."""
    return min(1.0, max(0.0, math.log(max(n, 2) / small) / math.log(large / small)))


def adapt_to_n(p, n, fixed=()):
    """The settings that move with the number of points (2-D fits with the global terms; call after fit_to_n). Depends on
    n only. fixed: names of public parameters the caller has set; they keep the given value."""
    f = size_share(n)
    p = dict(p, anneal=RAMP_ITERS)
    if f > 0:
        if 'perplexity' not in fixed and 'n_neighbors' not in fixed:
            perp = p['perplexity'] * LARGE_PERPLEXITY ** f
            p['n_neighbors'] = int(min(max(p['n_neighbors'], round(3.0 * perp)), n - 1))
            p['perplexity'] = float(min(perp, (p['n_neighbors'] - 1) / 3.0))
            if p['aff_top']:             # an engine that keeps only the nearest weights keeps the same share of them
                p['aff_top'] = int(round(p['aff_top'] * LARGE_PERPLEXITY ** f))
        if 'local_mix' not in fixed:
            p['local_mix'] += (LARGE_MIX - p['local_mix']) * f
        p['lr_div'] += (LARGE_LR_DIV - p['lr_div']) * f
    if p.get('polish'):
        pol = p['polish']
        p['polish'] = dict(pol, passes=2, **{k: pol[k] + (v - pol[k]) * f for k, v in LARGE_POLISH.items()})
        p['polish']['k'] = int(round(p['polish']['k']))
        p['polish_fine'] = dict(p['polish'], size=256, passes=int(round(LARGE_FINE_PASSES * f)), seed=1)
        p['rank'] = dict(hold=f)         # the last step (_rankpolish.py)
    w = PULL['w'] * size_share(n, SMALL, PULL_LARGE)
    if w > 0:
        p['pull'] = dict(PULL, w=w)
    return p
