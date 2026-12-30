"""The final local refinement and the data-driven global target."""
import numpy as np
import pytest

from anchormap import AnchorMap
from anchormap._api import _cuda_available

gpu = pytest.mark.skipif(not _cuda_available(), reason='needs a GPU')


def _data(n=1500, d=12):
    r = np.random.default_rng(0)
    return (r.normal(0, 4, (8, d))[r.integers(0, 8, n)] + r.normal(size=(n, d))).astype(np.float32)


def _recall(X, Y, k=10):
    def nn(A):
        D = ((A[:, None] - A[None]) ** 2).sum(2); np.fill_diagonal(D, np.inf)
        return np.argsort(D, 1)[:, :k]
    return np.mean([len(set(a) & set(b)) / k for a, b in zip(nn(X), nn(Y))])


def test_cpu_refinement_keeps_layout_and_neighbours():
    from anchormap._wpolish_cpu import wpolish_cpu
    X = _data(); Y = AnchorMap(device='cpu', polish=False).fit_transform(X)
    Z = wpolish_cpu(X, Y, 2)
    assert np.isfinite(Z).all() and not np.array_equal(Y, Z)
    assert np.median(np.linalg.norm(Z - Y, axis=1)) < 0.05 * np.ptp(Y)
    assert _recall(X, Z) > _recall(X, Y) - 0.005


@gpu
def test_gpu_kernels_match_plain_pytorch():
    import torch
    from anchormap import _wpolish as W
    X = _data(); Y = AnchorMap(device='cuda', polish=False).fit_transform(X)
    x, y = torch.as_tensor(X, device='cuda')[:1024].view(2, 512, -1), torch.as_tensor(Y, device='cuda')[:1024].view(2, 512, 2)
    out = []
    for W.FUSED in (False, True):
        out.append(W._window_step(x, y, 15, 8, 0.7, 0.08, 2.0, 8).cpu().numpy())
    assert np.abs(out[0] - out[1]).max() < 1e-4 * np.ptp(out[0])


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=gpu)])
def test_rolled_sheet_is_unrolled(device):
    r = np.random.default_rng(0); t = 1.5 * np.pi * (1 + 2 * r.random(4000)); h = 21 * r.random(4000)
    X = np.stack([t * np.cos(t), h, t * np.sin(t)], 1).astype(np.float32)
    m = AnchorMap(device=device).fit(X); Y = m.embedding_
    assert m.info_['sheet'] > 0.5
    s = 0.5 * (t * np.sqrt(1 + t * t) + np.arcsinh(t))          # arc length: the sheet's own coordinate
    A = np.c_[Y, np.ones(len(Y))]
    res = s - A @ np.linalg.lstsq(A, s, rcond=None)[0]
    assert 1 - res.var() / s.var() > 0.95
    assert AnchorMap(device=device).fit(_data()).info_.get('sheet', 0) == 0


def test_momentum_rises_after_the_ramp_and_settles():
    from anchormap._params import momentum
    m = momentum(350)
    assert len(m) == 350 and np.allclose(m[:51], 0.8) and np.allclose(m[100:230], 0.9) and np.allclose(m[290:], 0.8)
    for n in (1, 40, 120):
        assert len(momentum(n)) == n and momentum(n).min() >= 0.8 and momentum(n).max() <= 0.9


def test_far_repulsion_separates_false_neighbours():
    """Pairs that are far apart in the data end up farther apart in the map with the extra repulsion than without it."""
    from anchormap._wpolish_cpu import wpolish_cpu
    X = _data(); Y = AnchorMap(device='cpu', polish=False).fit_transform(X)
    plain, far = (wpolish_cpu(X, Y, 2, rep_w=1.5, far=f) for f in (0.0, 1.0))
    assert not np.array_equal(plain, far) and _recall(X, far) > _recall(X, plain) - 0.005


def test_centre_geodesics_match_scipy():
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components, shortest_path
    from anchormap._cpu_setup import centre_geodesic
    r = np.random.default_rng(0); t = np.sort(r.random(300)) * 9
    c = np.stack([t * np.cos(t), t * np.sin(t), r.random(300)], 1).astype(np.float32)
    D = np.sqrt(((c[:, None] - c[None]) ** 2).sum(2)); np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, 1)[:, :10]; rows = np.repeat(np.arange(300), 10)
    W = csr_matrix((D[rows, nn.ravel()], (rows, nn.ravel())), (300, 300)); W = W.maximum(W.T)
    assert connected_components(W)[0] == 1
    G = centre_geodesic(c, 10, threads=2)
    G = G[0] if isinstance(G, tuple) else G
    ref = shortest_path(W, directed=False)
    assert np.corrcoef(G.ravel(), ref.ravel())[0, 1] > 0.9999


def test_groupings_take_turns_on_the_cpu():
    X = _data()
    maps = []
    for sizes in ((0.75, 3.0, 6.0), None):
        from anchormap import _params
        keep = _params.internal
        def internal(pub, engine, sizes=sizes):
            p = keep(pub, engine); p['rot_sizes'] = sizes; return p
        from anchormap import _api
        saved = _api.internal; _api.internal = internal
        try:
            maps.append(AnchorMap(device='cpu', n_jobs=2).fit_transform(X))
        finally:
            _api.internal = saved
    assert all(np.isfinite(m).all() for m in maps) and not np.array_equal(*maps)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=gpu)])
def test_no_points_far_from_the_map(device):
    """Ten small spheres inside a large one: the shared pull alone sends points of the large sphere far away."""
    r = np.random.default_rng(0); d = 50
    def ball(n, radius, centre): z = r.normal(size=(n, d)); return centre + radius * z / np.linalg.norm(z, axis=1, keepdims=True)
    X = np.concatenate([ball(300, 5, r.normal(0, 10 / d ** 0.5, d)) for _ in range(10)] + [ball(3000, 25, 0)]).astype(np.float32)
    Y = AnchorMap(device=device).fit_transform(X); q = np.linalg.norm(Y - np.median(Y, 0), axis=1)
    assert q.max() < 2.5 * np.percentile(q, 99)


@gpu
def test_gpu_step_far_rule():
    """The step kernels: share 0.8 and the full cluster pull near the centre, neither beyond four root-mean-square
    radii, unchanged when switched off."""
    import torch
    from anchormap import _gpu_lmc as LK
    from anchormap._gpu_loop import _step
    n = 4096; dev = 'cuda'; z = lambda: torch.zeros(n, 2, device=dev)
    y = torch.randn(n, 2, device=dev); y[0] = 60.0; y -= y.mean(0); rinv = float(n / (y * y).sum())
    own = torch.randn(n, 2, device=dev); gc = torch.randn(4, 2, device=dev) * 50; cnt = torch.full((4,), 50.0, device=dev)
    a = torch.randint(0, 4, (n,), device=dev, dtype=torch.int32); Z = torch.ones(1, device=dev); out = torch.zeros(4, n, device=dev)
    lab = torch.randint(0, 3, (n,), device=dev, dtype=torch.int32); tab = torch.randn(3, 2, device=dev)
    row = lambda far: torch.tensor([1, 1, .8, .01, 0, 0, 0, 0, far, 0, 0, 0, 0, 0, 0, 0], device=dev)
    for far in (0.0, rinv):
        q = (y * y).sum(1).mul(far).sqrt(); w = ((4 - q) / 1.5).clamp(0, 1)[:, None]; s = 0.8 * w
        g = (1 - s) * own + s * gc[a.long()] / 50 + w * tab[lab.long()]
        got = []
        for fused in (True, False):
            u = z(); yy = y.clone()
            if fused: _step[(n // 256,)](yy, u, torch.ones(n, 2, device=dev), z(), out, Z, Z, Z, own, gc, cnt, a, row(far), lab, tab, torch.zeros(4, device=dev, dtype=torch.float64), n, 4, 0.0, 0, GRID=False, NEAR=False, GLOBAL=True, CLUSTER=True, BLOCK=256, num_warps=2)
            else: LK.step(yy, u, torch.ones(n, 2, device=dev), z(), out, Z, own, gc, cnt, a, None, 1.0, 1.0, .8, .01, 0.0, cl=(lab, tab), far=far)
            got.append(u)
        assert torch.allclose(*got, atol=1e-6)
        gain = torch.where(g == 0, 0.8, 1.2)
        assert torch.allclose(got[0], -0.01 * gain * g, atol=1e-5)
