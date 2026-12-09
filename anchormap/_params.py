"""Presets and the mapping from public parameters to the engines' internal ones."""

# Public parameters a preset sets (None in AnchorMap(...) = take the preset's value).
PRESETS = {
    # Best local structure while keeping the global layout: the global terms fade out over the last 20 % of the
    # iterations, and the global target (straight-line vs geodesic data distances) is chosen per dataset by a short
    # measured test. Benchmark default.
    'default': dict(global_weight=7.0, global_fade=0.2, global_target='test', cluster_weight=1.0, rigid=1.0,
                    heads=1.0, snap_threshold=6.0),
    # Strongest global structure (distance correlation, DEMaP): the global terms stay on to the end.
    'global': dict(global_weight=7.0, global_fade=0.0, global_target='test', cluster_weight=1.0, rigid=1.0,
                   heads=1.0, snap_threshold=3.0),
    # Plain t-SNE objective (all global terms off) from the centres-first start layout.
    'local': dict(global_weight=0.0, global_fade=0.0, global_target='euclidean', cluster_weight=0.0, rigid=0.0,
                  heads=0.0, snap_threshold=0.0),
}

PUBLIC_DEFAULTS = dict(perplexity=30.0, n_neighbors=90, local_neighbors=15, local_mix=0.15, early_iters=250,
                       n_iter=500, early_exaggeration=12.0, late_exaggeration='auto', n_centers=1024, pca_dim=50)

GLOBAL_TARGETS = ('test', 'auto', 'euclidean', 'geodesic')


def schedule(early_iters, n_iter, fade):
    """Piecewise-linear factor on the global terms over the run (fraction of all iterations): off during early
    exaggeration, 2 -> 1 over the first half of the main phase, 1, then linearly to 0 over the last `fade`."""
    total = early_iters + n_iter
    te = round(early_iters / total, 3)
    mid = round((early_iters + 0.5 * n_iter) / total, 3)
    pts = [(0.0, 0.0), (max(0.0, te - 0.001), 0.0), (te, 2.0), (mid, 1.0)]
    fade = float(fade or 0.0)
    if fade > 0:
        start = round(1.0 - fade, 6)
        if start <= mid:
            raise ValueError(f'global_fade={fade}: the fade must start after the first half of the main phase '
                             f'(global_fade < {1 - mid:.3f})')
        pts += [(start, 1.0), (1.0, 0.0)]
    else:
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
        local_neighbors=int(pub['local_neighbors']), local_mix=float(pub['local_mix']), aff_geo=0.5,
        pca_dim=int(pub['pca_dim']), n_centers=int(pub['n_centers']), init_scale=10.0, init_neighbours=16,
        early_iters=int(pub['early_iters']), n_iter=int(pub['n_iter']), early_exaggeration=float(pub['early_exaggeration']),
        late_exaggeration=pub['late_exaggeration'], late_until=0.5, lr_div=4.0,
        global_weight=float(pub['global_weight']), global_target=gt, geo_id=(8.0, 16.0), geo_k=10,
        schedule=schedule(int(pub['early_iters']), int(pub['n_iter']), pub['global_fade']),
        test_iters=250, test_eps=0.01, lmc_points=65536, lmc_landmarks=64, coherent_mix=0.5,
        cluster_weight=float(pub['cluster_weight']), rigid=float(pub['rigid']), rigid_every=25, rigid_until=0.6,
        rigid_seam=1.5, pool_size=16, pool_kmin=8, pool_kmax=256,
        snap_threshold=snap, snap_every=50 if snap > 0 else 0,
    )
    if engine == 'cpu':
        p.update(knn_dim=1024, knn_exact_flops=6e11, knn_approx_dim=100, knn_approx_max=256, fft_cell=0.75, lmc_reuse=4)
    else:
        p.update(knn_dim=1024, exact_knn_max=200_000, rep_cell=0.4, rep_interp='quad', heads=float(pub['heads']), heads_until=0.6,
                 heads_k=4, heads_lr=0.05, heads_temp=1.0, heads_warm=200, heads_warm_points=8192, lmc_reuse=4,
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
