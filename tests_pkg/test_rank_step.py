"""The last step of a 2-D fit (_rankpolish.py): kernels against plain sums, and what it does to a map."""
import numpy as np
import pytest

from anchormap import AnchorMap
from anchormap._api import _cuda_available

GPU = pytest.mark.skipif(not _cuda_available(), reason='needs CUDA and Triton')
DEVICES = ['cpu', pytest.param('cuda', marks=GPU)]


def neighbours(X, k):
    import torch
    d = torch.cdist(X.double(), X.double()); d.fill_diagonal_(float('inf'))
    return d.topk(k, largest=False).indices


def plain_force(y, near, weight, nb, discs, entropy, push):
    """The force of _rankpolish, one size at a time in float64 (near, weight: map neighbours by rank and their
    push weights; discs: _rank_sizes.levels)."""
    import torch
    y = y.double(); n = len(y); F = torch.zeros_like(y)

    def pair(j, a):                     # force 2 a (y_i - y_j) / r^2 on i, its opposite on j
        d = y[:, None] - y[j]; f = 2 * (a / d.square().sum(-1).clamp_min(1e-12))[..., None] * d
        F.add_(f.sum(1)); F.index_add_(0, j.reshape(-1), -f.reshape(-1, 2))
    r2 = (y[:, None] - y[near]).square().sum(-1).clamp_min(1e-12)
    for s, lo, hi, c in discs:
        R2 = r2[:, lo:hi + 1].log().mean(1, keepdim=True).exp()
        u = (y[:, None] - y[nb[:, :s]]).square().sum(-1).clamp_min(1e-12) / R2
        g = c * (4 * u / (1 + u) ** 2) ** s
        pair(nb[:, :s], -g)
        w = weight[:, lo:hi + 1].double()
        pair(near[:, lo:hi + 1], push * g.sum(1, keepdim=True) * w / w.sum(1, keepdim=True).clamp_min(1))
    if entropy:
        pair(near[:, :1], torch.full((n, 1), entropy, device=y.device, dtype=torch.float64))
    return F


@GPU
@pytest.mark.parametrize('n', [70, 130, 2000])
def test_ranking_and_force_match_plain_sums(n):
    import torch
    from anchormap import _rank_sizes as S
    from anchormap._rankpolk import Level, rank, strangers
    g = torch.Generator('cuda').manual_seed(0); X = torch.randn(n, 6, device='cuda', generator=g)
    y = (X[:, :2] + 0.3 * torch.randn(n, 2, device='cuda', generator=g)).contiguous() * 5
    nb = neighbours(X, min(S.NEIGHBOURS, n - 1)); a, b = S.levels(nb.shape[1], n); C = S.candidates(a, b, n)
    assert len(b.discs) == (2 if n == 2000 else 0)
    level = Level(a, nb, S.ENTROPY); wide = Level(b, nb[:, 1::2], 0.0) if b.discs else None
    cand = neighbours(y, C); o = torch.argsort(torch.rand(n, C, device='cuda', generator=g), 1)
    mixed = cand.gather(1, o).int().contiguous()                                                # rank() has to sort them itself
    mask, wide_mask = strangers(mixed, nb.int().contiguous(), level.smax)
    rank(y, mixed, level, mask, wide, wide_mask, S.STRIDE)
    for lv, discs, st, known, ent in ((level, a, 1, level.smax, S.ENTROPY), (wide, b, S.STRIDE, nb.shape[1], 0.0)):
        if lv is None:
            continue
        near = lv.near[:, :lv.mb].long()
        assert (near == cand[:, st - 1::st][:, :lv.mb]).float().mean() > 0.999                  # (equal distances in float32)
        weight = 1 + S.STRANGE * (~(near[:, :, None] == nb[:, None, :known]).any(2)).float()
        assert torch.equal(lv.weight[:, :lv.mb], weight)
        F = torch.zeros(n, 2, device='cuda'); radius = torch.zeros(n, device='cuda')
        lv.add_force(y, F, radius=radius if ent else None)
        want = plain_force(y, near, weight, nb[:, st - 1::st], discs.discs, ent, S.PUSH)
        assert (F - want).abs().max() < 2e-3 * want.abs().max()
        if ent:
            r = (y[:, None] - y[near[:, a.room[0]:a.room[1] + 1]]).square().sum(-1).log().mean(1) / 2
            assert torch.allclose(radius, r, atol=1e-3)


def plain_early(y, near, nb, n):
    """Weight and force of the early pull in float64 (NumPy): near, nb map and data neighbours."""
    from anchormap import _rank_sizes as S
    y = np.asarray(y, np.float64); d = y[:, None] - y[nb[:, :10]]; d2 = np.maximum((d ** 2).sum(-1), 1e-12)
    R2 = np.exp(np.log(((y[:, None] - y[near[:, 12:17]]) ** 2).sum(-1)).mean(1))[:, None]; u = d2 / R2                # disc of 15 points
    share = np.minimum(1, 15 / n * u); w = min(S.EARLY_WEIGHT, S.EARLY_FAR / share.mean())
    f = (2 * w * u / (u + S.EARLY_RANK / 15) * share / d2)[..., None] * d; F = -f.sum(1); np.add.at(F, nb[:, :10].ravel(), f.reshape(-1, 2))
    return w, F


@GPU
@pytest.mark.parametrize('n,spread', [(70, 0.3), (2000, 0.01), (2000, 1.0)])
def test_early_pull_matches_plain_sums(n, spread):
    import torch
    from anchormap import _rank_sizes as S
    from anchormap._rankpolk import early_pull, early_weight
    r = np.random.default_rng(n); X = r.normal(size=(n, 2)); y = (X + spread * r.normal(size=(n, 2))).astype(np.float32) * 5
    nb = np_neighbours(X, 60 if n > 70 else 33); near = np_neighbours(y, 20); w, F = plain_early(y, near, nb, n); level = S.levels(nb.shape[1], n)[0]
    near_r = np.log(((y[:, None].astype(np.float64) - y[near[:, 12:17]]) ** 2).sum(-1)).mean(1) / 2
    yt, t, radius = (torch.as_tensor(np.ascontiguousarray(v), device='cuda') for v in (y, nb.T.astype(np.int32), near_r.astype(np.float32)))
    near_k, steps, half, share = S.early(level, n); assert (near_k, steps) == (10, 27)
    got = early_weight(yt, t, radius, share); assert abs(float(got) / w - 1) < 1e-4
    out = torch.zeros(n, 2, device='cuda'); early_pull(yt, t, radius, out, got, half, share)
    assert np.abs(out.cpu().numpy() - F).max() < 1e-4 * np.abs(F).max()


@pytest.mark.parametrize('device', DEVICES)
def test_early_pull_reaches_strays(device, monkeypatch):
    """Points put into a wrong group move towards their data neighbours; without the pull no force reaches that far."""
    from anchormap import _rank_sizes as S
    r = np.random.default_rng(1); lab = np.repeat([0, 1], 1000); at = np.array([[0, 0], [30, 0]])
    X = np.c_[lab * 50.0, r.normal(size=(2000, 2))]; y0 = (at[lab] + 3 * X[:, 1:]).astype(np.float32); stray = np.arange(5) * 7
    y0[stray, 0] += 30; nb = np_neighbours(X, 120); far = {}

    def step():
        if device == 'cpu':
            from anchormap._rankpolish_cpu import rankpolish_cpu
            return rankpolish_cpu(y0, nb, 2, hold=0.0)
        import torch
        from anchormap._rankpolish import rankpolish
        y, w = rankpolish(torch.as_tensor(y0, device='cuda'), torch.as_tensor(nb, device='cuda'), hold=0.0); return y.cpu().numpy(), w
    for weight in (S.EARLY_WEIGHT, 0.0):
        monkeypatch.setattr(S, 'EARLY_WEIGHT', weight); y, w = step(); assert np.isfinite(y).all() and (w > 0) == (weight > 0)
        far[weight] = y[stray, 0].mean() - y[:1000, 0].mean()
    assert far[0.4] < far[0.0] - 0.2


def test_size_weights_keep_the_mean():
    from anchormap import _rank_sizes as S
    s = S.ladder(60, 1.1); w = np.array(S.size_weights(s)); assert abs(w.mean() - 1) < 1e-12 and np.all(np.diff(w) <= 1e-12)
    assert np.isclose(w[0] / w[-1], 1.02 / 0.99) and np.isclose(w[s.index(8)], w[0]) and np.isclose(w[s.index(60)], w[-1])
    assert S.size_weights([1, 2]) == [1.0, 1.0]


def np_neighbours(X, k):
    X = np.asarray(X, np.float64); q = (X * X).sum(1); D = q[:, None] + q - 2 * X @ X.T; np.fill_diagonal(D, np.inf)
    return np.argsort(D, 1, kind='stable')[:, :k]


@pytest.mark.parametrize('device', DEVICES)
def test_rank_step_raises_recall_and_keeps_the_layout(device, monkeypatch):
    monkeypatch.setenv('ANCHORMAP_CUDA_LIBRARY', '0')           # the unpolished map comes from the engine whose rank step is tested
    r = np.random.default_rng(0); lab = r.integers(0, 8, 2000)
    X = (r.normal(scale=4, size=(8, 10))[lab] + r.normal(size=(2000, 10))).astype(np.float32)
    y0 = AnchorMap(device=device, polish=False, n_jobs=2).fit_transform(X); nb = np_neighbours(X, 120)
    if device == 'cuda':
        import torch
        from anchormap._rankpolish import rankpolish
        y = rankpolish(torch.as_tensor(y0, device='cuda'), torch.as_tensor(nb, device='cuda'), hold=1.0)[0].cpu().numpy()
    else:
        from anchormap._rankpolish_cpu import rankpolish_cpu
        y = rankpolish_cpu(y0, nb, 2, hold=1.0)[0]

    def recall(y, k):
        m = np_neighbours(y, k)
        return np.mean([len(set(a) & set(b)) for a, b in zip(m.tolist(), nb[:, :k].tolist())]) / k
    before, after = ([recall(z, k) for k in (10, 30, 100)] for z in (y0, y))
    assert np.isfinite(y).all() and all(b > a + 0.005 for a, b in zip(before, after)), (before, after)
    centres = lambda z: np.stack([z[lab == c].mean(0) for c in range(8)])
    assert np.linalg.norm(centres(y) - centres(y0), axis=1).max() < 0.1 * y0.std()


@GPU
@pytest.mark.parametrize('with_global', [False, True])
def test_the_engines_take_the_same_steps(with_global, monkeypatch):
    import torch
    from anchormap import _rank_sizes as S
    from anchormap._rankpolish import rankpolish
    from anchormap._rankpolish_cpu import rankpolish_cpu
    monkeypatch.setattr(S, 'STEPS', 5)                    # over many steps rounding differences grow in either engine
    r = np.random.default_rng(0); X = r.normal(size=(1500, 5)); y0 = (X[:, :2] * 9 + r.normal(size=(1500, 2))).astype(np.float32); nb = np_neighbours(X, 120)
    ranks = ranks_of(X.astype(np.float32), 0, 'cpu') if with_global else None; c = lambda v: torch.as_tensor(v, device='cuda')
    a, wa = rankpolish(c(y0), c(nb), ranks and tuple(map(c, ranks))); b, wb = rankpolish_cpu(y0, nb, 2, ranks); a = a.cpu().numpy()
    assert 0 < wa <= S.EARLY_WEIGHT and abs(wa / wb - 1) < 1e-4
    assert np.quantile(np.linalg.norm(a - b, axis=1), 0.99) < 0.05 * np.median(np.linalg.norm(a - y0, axis=1))


def ranks_of(X, seed, device):
    if device == 'cpu':
        from anchormap._rankpolish_cpu import landmark_ranks_cpu
        return landmark_ranks_cpu(X, seed, 2)
    import torch
    from anchormap._rankpolish import landmark_ranks
    r = landmark_ranks(torch.as_tensor(X, device='cuda'), seed); return r and tuple(v.cpu().numpy() for v in r)


@pytest.mark.parametrize('device', DEVICES)
def test_landmark_ranks(device):
    from anchormap import _rank_sizes as S
    for n, d in ((128, 2), (1500, 21), (1500, 40)):
        X = np.random.default_rng(n + d).normal(size=(n, d)).astype(np.float32); lm, A = ranks_of(X, 3, device)
        assert len(set(lm.tolist())) == S.LANDMARKS and A.shape == (n, S.LANDMARKS) and np.array_equal(lm, S.landmarks(n, 3))
        D = np.linalg.norm(X[:, None].astype(np.float64) - X[lm], axis=2).ravel(); want = np.empty(D.size); want[np.argsort(D)] = np.linspace(-1, 1, D.size)
        assert abs(A.sum(dtype=np.float64)) < 1e-3 and abs((A.astype(np.float64) ** 2).sum() - 1) < 1e-4
        apart = D > 0                                       # (a landmark and itself: equal distances, in any order)
        assert np.abs(A.ravel() - want / np.linalg.norm(want))[apart].max() < 4 * 2 / D.size / np.linalg.norm(want)      # 4 ranks: near ties in float32
    assert ranks_of(X[:127], 3, device) is None and S.landmarks(127, 3) is None
    assert [round(S.global_weight(n), 4) for n in (200, 5000, 10000, 20000, 10 ** 6)] == [0.1, 0.1, 0.075, 0.05, 0.05]


def correlation(y, lm, A):
    """Correlation of the ranks A with the square roots of the map distances to the landmarks, and its gradient for the points with the landmarks,
    the mean and the norm held fixed (float64)."""
    y = np.asarray(y, np.float64); d = y[:, None] - y[lm]; r2 = (d ** 2).sum(2); b = np.maximum(r2, 1e-12) ** 0.25; c = b - b.mean(); s = np.linalg.norm(c); r = (A * c).sum() / s
    return r, (np.where(r2 > 1e-10, (A - r * c / s) / s * 0.5 / b ** 3, 0)[..., None] * d).sum(1)


@pytest.mark.parametrize('device', DEVICES)
def test_global_term_matches_plain_sums(device, monkeypatch):
    """One step with the global term against a step without it, at a weight that leaves nothing else of the force."""
    from anchormap import _rank_sizes as S
    monkeypatch.setattr(S, 'STEPS', 1); r = np.random.default_rng(0); n = 1500; X = r.normal(size=(n, 6)).astype(np.float32); y0 = (X[:, :2] * 7 + r.normal(size=(n, 2))).astype(np.float32)
    nb = np_neighbours(X, 60); near = np_neighbours(y0, 20); lm, A = ranks_of(X, 1, device); _, g = correlation(y0, lm, A.astype(np.float64))
    R = np.exp(np.log(((y0[:, None].astype(np.float64) - y0[near[:, 12:17]]) ** 2).sum(-1)).mean(1) / 2); out = {}

    def step(ranks):
        if device == 'cpu':
            from anchormap._rankpolish_cpu import rankpolish_cpu
            return rankpolish_cpu(y0, nb, 2, ranks, hold=0.0)[0]
        import torch
        from anchormap._rankpolish import rankpolish
        c = lambda v: torch.as_tensor(v, device='cuda')
        return rankpolish(c(y0), c(nb), ranks and tuple(map(c, ranks)), hold=0.0)[0].cpu().numpy()
    q = S.RATE * np.minimum(R, S.CAP * y0.std())                      # a move m = q f / (1 + |f|), so f = m / (q - |m|)
    for name, ranks in (('with', (lm, A)), ('without', None)):
        m = step(ranks).astype(np.float64) - y0; out[name] = m / (q - np.linalg.norm(m, axis=1))[:, None]
    want = S.GLOBAL_WEIGHT[0][1] * n * y0.std() * g; got = out['with'] - out['without']; e = np.linalg.norm(got - want, axis=1)
    assert np.quantile(e, 0.99) < 0.01 * np.linalg.norm(want, axis=1).mean() + 1e-3


@pytest.mark.parametrize('device', DEVICES)
def test_global_term_keeps_the_correlation(device):
    r = np.random.default_rng(2); n = 1200; X = r.normal(size=(n, 8)).astype(np.float32); y0 = (X[:, :2] * 7 + 3 * r.normal(size=(n, 2))).astype(np.float32); nb = np_neighbours(X, 120)
    lm, A = ranks_of(X, 1, device); got = []
    for ranks in ((lm, A), None):
        if device == 'cpu':
            from anchormap._rankpolish_cpu import rankpolish_cpu
            y = rankpolish_cpu(y0, nb, 2, ranks)[0]
        else:
            import torch
            from anchormap._rankpolish import rankpolish
            c = lambda v: torch.as_tensor(v, device='cuda'); y = rankpolish(c(y0), c(nb), ranks and tuple(map(c, ranks)))[0].cpu().numpy()
        got.append(correlation(y, lm, A.astype(np.float64))[0])
    assert got[0] > got[1] + 0.003, got


@GPU
def test_a_point_with_neighbours_in_two_places_is_held():
    import torch
    from anchormap._rankpolk import move
    n = 64; y = torch.zeros(n, 2, device='cuda'); F = torch.zeros(n, 2, device='cuda'); F[:, 0] = -1.0
    toward = torch.zeros(n, 2, device='cuda'); toward[:, 0] = 1.0; log_r = torch.zeros(n, device='cuda')
    for share, want in ((0.0, -0.05), (0.5, -0.025), (1.0, 0.0)):
        z = y.clone(); move(z, F, log_r, toward, torch.full((n, 1), share, device='cuda'), 0.1, 9.0)
        assert torch.allclose(z[:, 0], torch.full((n,), want, device='cuda'), atol=1e-6)


@pytest.mark.parametrize('device', DEVICES)
def test_fit_runs_the_step_only_on_polished_maps(device, monkeypatch):
    monkeypatch.setenv('ANCHORMAP_CUDA_LIBRARY', '0')           # the step of the PyTorch engine
    if device == 'cuda':
        from anchormap import _gpu as module
        name = 'rankpolish'
    else:
        from anchormap import _cpu as module
        name = 'rankpolish_cpu'
    X = np.random.default_rng(0).normal(size=(300, 8)); calls = []; step = getattr(module, name)
    monkeypatch.setattr(module, name, lambda *a, **k: (calls.append(1), step(*a, **k))[1])
    AnchorMap(device=device).fit(X); assert len(calls) == 1
    AnchorMap(device=device, polish=False).fit(X); AnchorMap(device=device, n_components=3).fit(X); assert len(calls) == 1


@GPU
@pytest.mark.parametrize('weight', [0.0, 0.4])
def test_the_engines_take_the_same_steps_for_new_rows(weight, monkeypatch):
    import torch
    from anchormap import _rank_sizes as S, _transform as T, _transform_gpu as TG
    monkeypatch.setattr(S, 'STEPS', 10)
    r = np.random.default_rng(0); X = r.normal(size=(1500, 5)); Y = (X[:, :2] * 9 + r.normal(size=(1500, 2))).astype(np.float32)
    nb = np_neighbours(X, 90)[:200]; y0 = Y[:200] + r.normal(size=(200, 2)).astype(np.float32)
    a = T.rank_np(y0, nb, dict(Y=Y, early=weight), {}, 2); b = TG.rank_step(*(torch.as_tensor(v, device='cuda') for v in (y0, nb, Y)), weight).cpu().numpy()
    assert np.abs(a - y0).max() > 0.1 and np.quantile(np.linalg.norm(a - b, axis=1), 0.95) < 0.02 * np.median(np.linalg.norm(a - y0, axis=1))


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=GPU)])
def test_new_rows_do_not_depend_on_the_batch(device):
    r = np.random.default_rng(0); X = r.normal(scale=4, size=(8, 10))[r.integers(0, 8, 2400)] + r.normal(size=(2400, 10)); X = X.astype(np.float32)
    m = AnchorMap(device=device, n_jobs=2).fit(X[:2000]); whole = m.transform(X[2000:])
    parts = np.concatenate([m.transform(X[a:a + 25]) for a in range(2000, 2400, 25)])
    assert (np.abs(whole - parts).max(1) < 1e-4).mean() >= 0.995
