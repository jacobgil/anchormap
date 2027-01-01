"""3-D repulsion on maps much wider than the grid (python -m pytest tests_pkg). GPU tests are skipped without CUDA.

The 3-D grid has a fixed largest size, so on a wide map its cell is several map units, wider than the kernel. The
engines then add an exact near field to the grid's far field (near/far split); without it 3-D fits lost most of their
neighbour recall above 30,000 rows on the GPU engine and above 5,000 on the CPU engine (0.3.0).
"""
import numpy as np
import pytest

import anchormap._api as api
from anchormap import AnchorMap
from anchormap._api import _cuda_available
from anchormap._params import PRESETS, PUBLIC_DEFAULTS, internal


def wide_map(n=3000, extent=200.0, seed=0):
    """Tight groups (neighbours 0.05 to 0.5 apart) scattered over a wide box, as a fitted 3-D map looks."""
    r = np.random.default_rng(seed)
    c = r.uniform(-extent / 2, extent / 2, (60, 3))
    return (c[r.integers(0, 60, n)] + r.normal(size=(n, 3)) * r.uniform(0.3, 3.0, (n, 1))).astype(np.float32)


def exact_sums(y):
    """(Z, rep [n, 3]): Z = sum over ordered pairs of k, rep_i = sum_j k^2 (y_i - y_j) / Z, k = 1 / (1 + d^2)."""
    y = y.astype(np.float64); Z = 0.0; rep = np.zeros_like(y)
    for s in range(0, len(y), 500):
        d = y[s:s + 500, None, :] - y[None]
        k = 1.0 / (1.0 + (d * d).sum(2)); k[np.arange(len(d)), s + np.arange(len(d))] = 0.0
        Z += k.sum(); rep[s:s + 500] = ((k * k)[:, :, None] * d).sum(1)
    return Z, rep / Z


def manifold_clusters(n, seed=0):
    """Clusters that are 3-D sheets in 30 dimensions: every row has well defined nearest neighbours."""
    r = np.random.default_rng(seed)
    lab = r.integers(0, 12, n)
    A = r.normal(size=(12, 3, 30)); c = r.normal(scale=8, size=(12, 30))
    return (c[lab] + np.einsum('nk,nkd->nd', r.normal(size=(n, 3)), A[lab]) + 0.05 * r.normal(size=(n, 30))).astype(np.float32)


def recall10(X, Y, m=400):
    """Share of the 10 nearest rows in X that are among the 10 nearest on the map Y, over m sampled rows."""
    sub = np.random.default_rng(1).choice(len(X), m, replace=False)

    def nb(A):
        A = A.astype(np.float64)
        d = (A[sub] ** 2).sum(1)[:, None] + (A ** 2).sum(1)[None] - 2 * A[sub] @ A.T
        d[np.arange(m), sub] = np.inf
        return np.argsort(d, 1)[:, :10]
    return float(np.mean([len(np.intersect1d(a, b)) / 10 for a, b in zip(nb(X), nb(Y))]))


def with_params(monkeypatch, **over):
    """Engine parameters overridden for the fits of this test."""
    internal = api.internal

    def patched(pub, engine):
        p = internal(pub, engine); p.update(over); return p
    monkeypatch.setattr(api, 'internal', patched)


@pytest.mark.skipif(not _cuda_available(), reason='no CUDA')
def test_gpu_split_matches_exact_sums_on_a_wide_map():
    import torch
    from anchormap._gpu_kernels import FFTRepulsionQuad3D
    y = wide_map()
    Z0, rep0 = exact_sums(y)
    yt = torch.as_tensor(y, device='cuda')
    lo = (yt.min(0).values - 30).tolist(); extent = float((yt.max(0).values - yt.min(0).values).max()) + 60
    err = {}
    used = tuple(internal(dict(PUBLIC_DEFAULTS, **PRESETS['default'], random_state=0), 'cuda')['rep_split3'])
    for split in (None, used):
        f = FFTRepulsionQuad3D(cell=0.75, max_n=192, split=split)
        Z, out = f.call_planned(yt, lo, extent)
        assert f.grid(extent)[2] > 2.0                      # the cell is wider than the kernel
        rep = ((out[1][:, None] * yt - out[2:5].T) / Z).double().cpu().numpy()
        err[split] = (abs(float(Z) - Z0) / Z0, float(np.median(np.linalg.norm(rep - rep0, axis=1) / np.linalg.norm(rep0, axis=1))))
    assert err[used][0] < 1e-2 and err[used][1] < 0.05
    assert err[None][1] > 0.5                               # the grid alone is far off here


@pytest.mark.skipif(not _cuda_available(), reason='no CUDA')
def test_gpu_split_is_off_on_a_fine_grid():
    """A grid at the requested cell needs no near field: both give the same sums."""
    import torch
    from anchormap._gpu_kernels import FFTRepulsionQuad3D
    yt = torch.as_tensor(wide_map(2000, extent=30.0), device='cuda')
    lo = (yt.min(0).values - 3).tolist(); extent = float((yt.max(0).values - yt.min(0).values).max()) + 6
    Za, a = FFTRepulsionQuad3D(cell=0.75, max_n=192).call_planned(yt, lo, extent)
    Zb, b = FFTRepulsionQuad3D(cell=0.75, max_n=192, split=(1.0, 3.0)).call_planned(yt, lo, extent)
    assert torch.allclose(a, b, rtol=1e-4, atol=1e-5) and torch.allclose(Za, Zb, rtol=1e-4)


def test_cpu_split_matches_exact_sums_on_a_wide_map():
    from anchormap._native import NativeLoop, ptr
    y = wide_map()
    n = len(y)
    Z0, rep0 = exact_sums(y)
    err = {}
    used = tuple(internal(dict(PUBLIC_DEFAULTS, **PRESETS['default'], random_state=0), 'cpu')['split3'])
    for split in ((0.0, 0.0), used):
        nl = NativeLoop(np.zeros((n, 2), np.float32), np.zeros(n + 1, np.int64), np.zeros(1, np.int32), np.zeros(1, np.float32),
                        np.zeros(n, np.int32), 1, np.zeros((1, 1), np.float32), 0.0, np.full(1, float(n)), 1, 1, 0, 0.0, 0.0, 0.0,
                        0.75, 512, 1.0, 2, 0)
        nl.set(6, 3); nl.set(8, 64); nl.set(9, 0); nl.set(12, split[0]); nl.set(13, split[1])
        rep = np.zeros((n, 3), np.float32)
        Z = nl.L.an_repulsion(nl.h, ptr(y), ptr(rep))
        err[split] = (abs(Z - Z0) / Z0, float(np.median(np.linalg.norm(rep - rep0, axis=1) / np.linalg.norm(rep0, axis=1))))
    assert err[used][0] < 1e-2 and err[used][1] < 0.05
    assert err[(0.0, 0.0)][1] > 0.5                         # the grid alone is far off here


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_three_components_grid_keeps_neighbours(device, monkeypatch):
    """The grid path of a 3-D fit (forced here on a small input) keeps neighbours as the exact path does."""
    monkeypatch.setenv('ANCHORMAP_CUDA_LIBRARY', '0')           # the grid of the PyTorch engine
    if device == 'cuda' and not _cuda_available():
        pytest.skip('no CUDA')
    X = manifold_clusters(4000)
    with_params(monkeypatch, **({'rep_exact_n3': 10 ** 9} if device == 'cuda' else {'exact_n3': 10 ** 9}))
    exact = recall10(X, AnchorMap(device=device, n_components=3, n_jobs=2).fit_transform(X))
    with_params(monkeypatch, **({'rep_exact_n3': 0} if device == 'cuda' else {'exact_n3': 0, 'fft_max_n3': 64}))
    grid = recall10(X, AnchorMap(device=device, n_components=3, n_jobs=2).fit_transform(X))
    assert exact > 0.3 and grid > exact - 0.05


@pytest.mark.skipif(not _cuda_available(), reason='no CUDA')
@pytest.mark.parametrize('library, n', [('0', 31000), ('1', 31000), ('1', 51000)])
def test_gpu_three_components_above_the_exact_limit(library, n, monkeypatch):
    """The first sizes at which the engines leave the exact 3-D repulsion (default parameters): 30,000 rows, the CUDA library 50,000."""
    monkeypatch.setenv('ANCHORMAP_CUDA_LIBRARY', library); X = manifold_clusters(n)
    m = AnchorMap(device='cuda', n_components=3)
    Y = m.fit_transform(X)
    assert Y.shape == (n, 3) and np.isfinite(Y).all()
    assert recall10(X, Y) > 0.3
