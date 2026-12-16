"""Presets and the mapping from public parameters to the engines' internal ones."""

# Public parameters a preset sets (None in AnchorMap(...) = take the preset's value).
PRESETS = {
    # Local neighbourhoods and the global layout together: the global terms (straight-line data distances) ramp in
    # after early exaggeration and then stay on. Benchmark default.
    'default': dict(global_weight=6.0, global_fade=0.0, global_target='euclidean', cluster_weight=0.5, rigid=0.0,
                    heads=0.0, snap_threshold=0.0),
    # Stronger global structure (distance correlation, DEMaP) for some local detail.
    'global': dict(global_weight=10.0, global_fade=0.0, global_target='euclidean', cluster_weight=0.5, rigid=0.0,
                   heads=0.0, snap_threshold=0.0),
    # Plain t-SNE objective (all global terms off) from the centres-first start layout.
    'local': dict(global_weight=0.0, global_fade=0.0, global_target='euclidean', cluster_weight=0.0, rigid=0.0,
                  heads=0.0, snap_threshold=0.0),
}

PUBLIC_DEFAULTS = dict(perplexity=30.0, n_neighbors=90, local_neighbors=15, local_mix=0.5, early_iters=50,
                       n_iter=750, early_exaggeration=12.0, late_exaggeration=1.0, n_centers=1024, pca_dim=256)

GLOBAL_TARGETS = ('test', 'auto', 'euclidean', 'geodesic')

RAMP_ITERS = 50       # main-phase iterations over which the global terms ramp in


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
    snap = float(pub['snap_threshold'] or 0.0)
    p = dict(
        random_state=pub['random_state'], perplexity=float(pub['perplexity']), n_neighbors=int(pub['n_neighbors']),
        local_neighbors=int(pub['local_neighbors']), local_mix=float(pub['local_mix']), aff_geo=0.0, aff_top=30,
        pca_dim=int(pub['pca_dim']), n_centers=int(pub['n_centers']), init_scale=10.0, init_neighbours=16,
        early_iters=int(pub['early_iters']), n_iter=int(pub['n_iter']), early_exaggeration=float(pub['early_exaggeration']),
        late_exaggeration=pub['late_exaggeration'], late_until=0.5, lr_div=3.0,
        global_weight=float(pub['global_weight']), global_target=gt, geo_id=(8.0, 16.0), geo_k=10,
        schedule=schedule(int(pub['early_iters']), int(pub['n_iter']), pub['global_fade']),
        test_iters=250, test_eps=0.01, lmc_landmarks=64, coherent_mix=0.5,
        cluster_weight=float(pub['cluster_weight']), rigid=float(pub['rigid']), rigid_every=25, rigid_until=0.6,
        rigid_seam=1.5, pool_size=16, pool_kmin=8, pool_kmax=256,
        snap_threshold=snap, snap_every=50 if snap > 0 else 0,
        cell_sched=((0.0, 1.5), (0.9, 0.75)),     # 2-D repulsion grid cell (map units): coarse, then finer at the end
    )
    if engine == 'cpu':
        p.update(knn_dim=1024, knn_exact_flops=1e11, knn_approx_dim=100, knn_approx_max=256, fft_cell=0.75, lmc_reuse=4,
                 lmc_points=4096, pca_rows=32768, centres_small_n=16384, centres_small_k=512, centres_dim=64, em_epochs=2,
                 smacof_iters=100, exact_n2=20000, p3m=(2.0, 6.0, 2.0), lmc_bank=512, lmc_bank_mem=6.4e7)
    else:
        p.update(knn_dim=256, exact_knn_max=200_000, rep_cell=0.4, rep_interp='quad', heads=float(pub['heads']), heads_until=0.6,
                 heads_k=4, heads_lr=0.05, heads_temp=1.0, heads_warm=200, heads_warm_points=8192, lmc_reuse=4,
                 lmc_points=16384, exact_n=10000, pool_iters=10,
                 rep_cell3=0.75, rep_max_n3=192, rep_exact_n3=30000)
    if p['test_iters'] > p['n_iter']:
        p['test_iters'] = p['n_iter']
    return p


def fit_to_n(p, n):
    """Neighbourhood sizes and cluster counts that n points can support (small inputs)."""
    p = dict(p)
    p['n_neighbors'] = int(max(2, min(p['n_neighbors'], n - 1)))
    p['local_neighbors'] = int(max(2, min(p['local_neighbors'], p['n_neighbors'])))
    p['perplexity'] = float(min(p['perplexity'], max(1.5, (p['n_neighbors'] - 1) / 3.0)))
    k = min(p['n_centers'], n // 4)
    p['n_centers'] = int(max(2, k))
    p['pool_kmax'] = int(max(2, min(p['pool_kmax'], p['n_centers'] // 2)))
    p['pool_kmin'] = int(max(2, min(p['pool_kmin'], p['pool_kmax'])))
    return p
