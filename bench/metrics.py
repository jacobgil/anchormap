"""Quality metrics on the GPU, on a fixed evaluation subset (same subset for every method).

Local:  trustworthiness / continuity (k=10, Venna & Kaski), kNN recall@10 (fraction of the 10
        high-D neighbours kept), kNN-classifier accuracy in the embedding (labels).
Global: Spearman / Pearson of all pairwise distances of the subset, Spearman of class-centroid
        distances, random-triplet accuracy (which of two points is closer to a third).
"""
import numpy as np
import torch


def _rank_rows(d):
    """Rank of each column within each row (0 = itself)."""
    order = d.argsort(dim=1)
    ranks = torch.empty_like(order)
    ar = torch.arange(d.shape[1], device=d.device).expand_as(order)
    ranks.scatter_(1, order, ar)
    return ranks


def _ranks_of(d, cols, chunk=256):
    """1-based rank of d[i, cols[i, m]] within row i of d (self excluded via inf diagonal), in chunks."""
    out = torch.empty(cols.shape, device=d.device)
    for s in range(0, d.shape[0], chunk):
        rows = d[s:s + chunk]
        v = rows.gather(1, cols[s:s + chunk])
        out[s:s + chunk] = (rows[:, None, :] < v[:, :, None]).sum(2).float() + 1
    return out


def _trust(d_other, nn, k):
    """Trustworthiness (d_other = high-D, nn = low-D neighbours) or continuity (swapped)."""
    n = d_other.shape[0]
    r = _ranks_of(d_other, nn)
    penalty = torch.clamp(r - k, min=0).sum()
    return float(1 - 2.0 / (n * k * (2 * n - 3 * k - 1)) * penalty)


def _spearman(a, b):
    ra = a.argsort().argsort().float(); rb = b.argsort().argsort().float()
    ra = ra - ra.mean(); rb = rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm()))


def _pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()))


def _geodesic_spearman(dh, dl, k=10, sources=300, seed=0):
    """DEMaP (Moon et al. 2019): Spearman between shortest-path distances on the high-D kNN graph and
    map distances, from ``sources`` random points (unreachable pairs skipped)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    n = dh.shape[0]
    d = dh.clone(); d.fill_diagonal_(float('inf'))
    v, i = d.topk(k, largest=False)
    rows = np.repeat(np.arange(n), k)
    g = csr_matrix((v.cpu().numpy().ravel(), (rows, i.cpu().numpy().ravel())), shape=(n, n))
    src = np.random.default_rng(seed).choice(n, sources, replace=False)
    geo = dijkstra(g, directed=False, indices=src)
    lo = dl[torch.as_tensor(src, device=dl.device)].cpu().numpy()
    ok = np.isfinite(geo) & (geo > 0)
    return _spearman(torch.from_numpy(geo[ok]).float(), torch.from_numpy(lo[ok]).float())


def _local_spearman(dh, dl, m=100, points=2000, seed=0):
    """Mean Spearman between high-D and map distances within each point's m nearest neighbours."""
    g = torch.Generator(device=dh.device).manual_seed(seed + 7)
    p = torch.randperm(dh.shape[0], device=dh.device, generator=g)[:points]
    d = dh[p].clone(); d[torch.arange(len(p)), p] = float('inf')
    nb = d.topk(m, largest=False).indices
    a = dh[p].gather(1, nb); b = dl[p].gather(1, nb)
    ra = a.argsort(1).argsort(1).float(); rb = b.argsort(1).argsort(1).float()
    ra = ra - ra.mean(1, keepdim=True); rb = rb - rb.mean(1, keepdim=True)
    return float(((ra * rb).sum(1) / (ra.norm(dim=1) * rb.norm(dim=1) + 1e-8)).mean())


def _rnx_auc(x, y, with_q=False):
    """Area under the R_NX(K) curve with log-K weights (Lee, Peluffo-Ordonez & Verleysen 2015): the
    co-ranking quality over all neighbourhood sizes, from local (K=1) to global (K=N-2)."""
    n = x.shape[0]
    def ranks(z):
        d = torch.cdist(z, z); d.fill_diagonal_(-1)
        return _rank_rows(d)                                   # 0 = self, 1..n-1 = neighbours
    m = torch.maximum(ranks(x), ranks(y))
    m = m[~torch.eye(n, dtype=torch.bool, device=x.device)]
    q = torch.bincount(m, minlength=n).double().cumsum(0)[1:n - 1]   # pairs with both ranks <= K
    K = torch.arange(1, n - 1, device=x.device).double()
    qnx = q / (K * n)
    rnx = ((n - 1) * qnx - K) / (n - 1 - K)
    auc = float((rnx / K).sum() / (1 / K).sum())
    if not with_q:
        return auc
    # Q_local / Q_global (Lee & Verleysen 2009): mean Q_NX(K) up to / beyond K_max = argmax LCMC(K).
    lcmc = qnx - K / (n - 1)
    km = int(lcmc.argmax()) + 1
    return auc, float(qnx[:km].mean()), float(qnx[km:].mean()) if km < len(qnx) else float('nan')


ZADU_SPEC = [{'id': 'mrre', 'params': {'k': 10}}, {'id': 'lcmc', 'params': {'k': 10}},
             {'id': 'nd', 'params': {'k': 20}}, {'id': 'proc', 'params': {'k': 20}}, {'id': 'topo', 'params': {'k': 20}},
             {'id': 'snc', 'params': {}}, {'id': 'kl_div', 'params': {'sigma': 0.1}},
             {'id': 'dtm', 'params': {'sigma': 0.1}}]
ZADU_LABEL_SPEC = [{'id': 'ca_tnc', 'params': {'k': 10}}, {'id': 'l_tnc', 'params': {}},
                   {'id': 'nh', 'params': {'k': 10}}, {'id': 'dsc', 'params': {}},
                   {'id': 'cadi', 'params': {'random_seed': 0}}]  # CADI (2026): class angular distortion, lower is better


def zadu_measures(X, Y, labels=None):
    """ZADU (Jeon et al. 2023) measures on a subset: MRRE false/missing, LCMC, steadiness/cohesiveness,
    KL divergence and distance to measure (density, sigma 0.1; lower is better), class-aware and
    label T&C, neighbourhood hit, distance consistency."""
    from zadu import zadu
    spec = ZADU_SPEC + (ZADU_LABEL_SPEC if labels is not None else [])
    X = np.asarray(X, np.float64)
    if X.shape[1] > X.shape[0]:
        # Same pairwise distances in fewer coordinates (exact: the rows' own span, X - mean = U S V^T -> U S),
        # so ZADU's CPU cdist does not run over e.g. COIL-20's 16384 pixels.
        xt = torch.as_tensor(X - X.mean(0), device='cuda')
        u, sv, _ = torch.linalg.svd(xt, full_matrices=False)
        X = (u * sv).cpu().numpy()
    res = zadu.ZADU(spec, np.ascontiguousarray(X, np.float64)).measure(np.ascontiguousarray(Y, np.float64), labels)
    out = {}
    for r in res:
        out.update({k: float(v) for k, v in r.items()})
    return out


def evaluate(X, Y, labels=None, n_eval=10000, k=10, seed=0, n_zadu=5000):
    dev = 'cuda'
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), min(n_eval, len(X)), replace=False)
    x = torch.from_numpy(np.ascontiguousarray(X[idx], dtype=np.float32)).to(dev)
    y = torch.from_numpy(np.ascontiguousarray(Y[idx], dtype=np.float32)).to(dev)
    out = {}
    with torch.no_grad():
        dh = torch.cdist(x, x); dl = torch.cdist(y, y)
        n = len(idx)
        dh.fill_diagonal_(float('inf')); dl.fill_diagonal_(float('inf'))
        nn_h = dh.topk(k, largest=False).indices; nn_l = dl.topk(k, largest=False).indices
        out['trust'] = _trust(dh, nn_l, k)
        out['cont'] = _trust(dl, nn_h, k)
        hit = (nn_l.unsqueeze(2) == nn_h.unsqueeze(1)).any(2).float()
        out['knn_recall'] = float(hit.mean())
        # Larger neighbourhoods (mid-scale structure).
        for kk in (50, 200):
            a_ = dh.topk(kk, largest=False).indices; b_ = dl.topk(kk, largest=False).indices
            out[f'recall{kk}'] = float(sum(float((b_[s_:s_ + 500].unsqueeze(2) == a_[s_:s_ + 500].unsqueeze(1)).any(2).float().sum())
                                       for s_ in range(0, n, 500)) / (n * kk))
            if kk == 50:
                out['trust50'] = _trust(dh, b_, kk); out['cont50'] = _trust(dl, a_, kk)
        if labels is not None:
            lab = torch.from_numpy(np.asarray(labels)[idx]).to(dev)
            votes = lab[nn_l]
            pred = torch.mode(votes, dim=1).values
            out['knn_acc'] = float((pred == lab).float().mean())
            # Rare classes (< 2% of the points): kNN accuracy on their points only.
            share = torch.bincount(lab).float() / n
            rare = share[lab] < 0.02
            if rare.any():
                out['rare_acc'] = float((pred[rare] == lab[rare]).float().mean())
            # Cluster recovery in the map: k-means (k = #classes) ARI and silhouette of the labels.
            from sklearn.cluster import KMeans
            from sklearn.metrics import adjusted_rand_score, silhouette_score
            yn = y.cpu().numpy(); ln = lab.cpu().numpy(); kc = len(np.unique(ln))
            if kc > 1:
                out['ari'] = float(adjusted_rand_score(ln, KMeans(kc, n_init=3, random_state=seed).fit_predict(yn)))
                out['silhouette'] = float(silhouette_score(yn[:5000], ln[:5000]))
        # Local density preservation (densMAP, Narayan et al. 2021): Spearman of log kNN radii.
        rh = dh.topk(k, largest=False).values.mean(1); rl = dl.topk(k, largest=False).values.mean(1)
        out['density_corr'] = _spearman(rh.clamp_min(1e-12).log(), rl.clamp_min(1e-12).log())
        dh.fill_diagonal_(0); dl.fill_diagonal_(0)
        iu = torch.triu_indices(n, n, 1, device=dev)
        # Subsample pairs for the rank correlation (n*(n-1)/2 is too many to argsort quickly).
        m = iu.shape[1]; pick = torch.randperm(m, device=dev, generator=torch.Generator(dev).manual_seed(seed))[:2_000_000]
        a = dh[iu[0, pick], iu[1, pick]]; b = dl[iu[0, pick], iu[1, pick]]
        out['spearman'] = _spearman(a, b); out['pearson'] = _pearson(a, b)
        a64 = a.double(); b64 = b.double()
        out['snstress'] = float(1 - (a64 * b64).sum() ** 2 / ((a64 * a64).sum() * (b64 * b64).sum()))  # min over scale
        out['local_spearman'] = _local_spearman(dh, dl)
        out['demap'] = _geodesic_spearman(dh, dl)
        # Random triplets: is the order of d(i,j) and d(i,l) kept?
        g = torch.Generator(dev).manual_seed(seed + 1)
        t = torch.randint(0, n, (3, 200000), device=dev, generator=g)
        hi = dh[t[0], t[1]] < dh[t[0], t[2]]; lo = dl[t[0], t[1]] < dl[t[0], t[2]]
        out['triplet'] = float((hi == lo).float().mean())
        if labels is not None:
            labs = np.asarray(labels)
            classes = np.unique(labs)
            if len(classes) > 2:
                ch = np.stack([X[labs == c].mean(0) for c in classes]); cl = np.stack([Y[labs == c].mean(0) for c in classes])
                th = torch.from_numpy(ch).float(); tl = torch.from_numpy(cl).float()
                dch = torch.cdist(th, th); dcl = torch.cdist(tl, tl)
                iu2 = torch.triu_indices(len(classes), len(classes), 1)
                out['centroid_spearman'] = _spearman(dch[iu2[0], iu2[1]], dcl[iu2[0], iu2[1]])
        nz = min(n_zadu, n)
        out['rnx_auc'], out['q_local'], out['q_global'] = _rnx_auc(x[:nz], y[:nz], with_q=True)
    zl = np.asarray(labels)[idx[:nz]] if labels is not None else None
    try:
        out.update(zadu_measures(X[idx[:nz]], Y[idx[:nz]], zl))
    except Exception as e:  # ZADU missing or a measure failing must not lose the run
        print('zadu failed:', e)
    return out


def lcmc_full(X, Y, k=10, n_query=5000, seed=0):
    """Full-resolution LCMC: for n_query random points, the overlap of their k nearest neighbours among ALL points in
    the data (PCA-50 when wider) and in the map, minus k / (n - 1). Unlike the ZADU value (k-NN within a 5000-point
    subsample, i.e. ~10 n / 5000 neighbours of the full data for large n) this measures the truly nearest neighbours."""
    import torch
    from anchor.core import _pca, knn
    Xt = torch.as_tensor(np.asarray(X, np.float32), device='cuda')
    Xt = _pca(Xt, 50) if Xt.shape[1] > 50 else Xt
    Yt = torch.as_tensor(np.asarray(Y, np.float32), device='cuda')
    n = len(Xt)
    q = torch.as_tensor(np.random.default_rng(seed).choice(n, min(n_query, n), replace=False), device='cuda')
    def qknn(Z):
        out = []
        for s in range(0, len(q), 1024):
            d = torch.cdist(Z[q[s:s + 1024]], Z)
            d[torch.arange(len(q[s:s + 1024]), device='cuda'), q[s:s + 1024]] = float('inf')
            out.append(d.topk(k, largest=False).indices)
        return torch.cat(out)
    a, b = qknn(Xt), qknn(Yt)
    ov = (a[:, :, None] == b[:, None, :]).any(2).float().mean(1)
    return float(ov.mean()) - k / (n - 1)
