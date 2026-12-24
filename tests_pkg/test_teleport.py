"""A group placed away from its data neighbours moves back to them (both engines); the k-d tree neighbour search."""
import numpy as np
import pytest

from anchormap import _cpu, _cpu_setup


def _grid(seed=0, side=8, per=20):
    rng = np.random.default_rng(seed)
    g = np.stack(np.meshgrid(np.arange(side), np.arange(side), indexing='ij'), -1).reshape(-1, 2).astype(np.float64)
    assign = np.repeat(np.arange(len(g)), per)
    x = np.concatenate([g[assign], np.zeros((len(assign), 3))], 1) + 0.05 * rng.standard_normal((len(assign), 5))
    y = (10 * g[assign] + 0.5 * rng.standard_normal((len(assign), 2))).astype(np.float32)
    return x.astype(np.float32), y, assign, side * 3 + 3


def test_cpu_teleport_moves_only_the_misplaced_group():
    x, y, assign, bad = _grid()
    home = y[assign == bad].mean(0).copy()
    assert _cpu.teleport(x, y.copy(), assign, 10, None, 0.5, 3) == 0          # a faithful map is left alone
    y[assign == bad] += 500
    before = y.copy(); upd = np.ones_like(y)
    assert _cpu.teleport(x, y, assign, 10, upd, 0.5, 3) == 1
    assert np.linalg.norm(y[assign == bad].mean(0) - home) < 15
    assert np.array_equal(y[assign != bad], before[assign != bad])
    assert not upd[assign == bad].any() and upd[assign != bad].all()
    # the group keeps its shape
    assert np.allclose(y[assign == bad] - y[assign == bad].mean(0), before[assign == bad] - before[assign == bad].mean(0), atol=1e-3)


def test_gpu_teleport_matches_the_cpu():
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('no CUDA device')
    from anchormap import _gpu
    x, y, assign, bad = _grid(1)
    y[assign == bad] += 500
    yc = y.copy(); _cpu.teleport(x, yc, assign, 10, None, 0.5, 3)
    yg = torch.as_tensor(y, device='cuda'); upd = torch.ones_like(yg)
    moved = _gpu._teleport(torch.as_tensor(x, device='cuda'), yg, torch.as_tensor(assign, device='cuda'), 10, upd, 0.5, 3)
    assert int(moved) == 1
    assert np.allclose(yg.cpu().numpy(), yc, atol=1e-2)
    assert not upd[torch.as_tensor(assign == bad, device='cuda')].any()


def test_kd_tree_neighbours_are_exact():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3000, 6)).astype(np.float32)
    assert x.shape[1] <= _cpu_setup.KD_MAX_DIM
    idx, dist = _cpu_setup.knn(x, 15, 2)[:2]
    d = ((x[:, None] - x[None]) ** 2).sum(-1); np.fill_diagonal(d, np.inf)
    ref = np.sort(np.argsort(d, 1)[:, :15], 1)
    assert (np.sort(np.asarray(idx)[:, :15], 1) == ref).mean() > 0.999


def test_symmetrisation_in_row_ranges_matches_one_sort():
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('no CUDA device')
    from anchormap import _gpu_setup as S
    g = torch.Generator(device='cuda').manual_seed(0)
    n, k = 4000, 30
    x = torch.randn(n, 6, device='cuda', generator=g)
    D = torch.cdist(x, x); D.fill_diagonal_(float('inf'))
    idx = D.topk(k, largest=False).indices; w = torch.rand(n, k, device='cuda', generator=g)
    old = S.SYM_BUCKET
    try:
        one = S.symmetric_blend(idx, w, n, 0.3)
        S.SYM_BUCKET = 20000
        many = S.symmetric_blend(idx, w, n, 0.3)
    finally:
        S.SYM_BUCKET = old
    assert all(torch.equal(a, b) for a, b in zip(one[:2], many[:2])) and torch.allclose(one[2], many[2], rtol=1e-6)
    # symmetric: every edge has its reverse with the same weight
    key = one[0] * n + one[1]; rev = one[1] * n + one[0]
    assert torch.equal(key.sort().values, rev.sort().values)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_three_dimensional_map_with_many_groups(device):
    # enough points for the group move to be considered: it applies to 2-D maps only
    if device == 'cuda':
        torch = pytest.importorskip('torch')
        if not torch.cuda.is_available():
            pytest.skip('no CUDA device')
    from anchormap import AnchorMap
    X = np.random.default_rng(0).normal(size=(6000, 20)).astype(np.float32); X[:3000] += 4
    Y = AnchorMap(device=device, n_components=3, n_jobs=2).fit_transform(X)
    assert Y.shape == (6000, 3) and np.isfinite(Y).all()
