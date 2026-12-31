"""The fused main loop, the settings that follow the number of points, and the setup kernels, against plain expressions."""
import numpy as np
import pytest

from anchormap import AnchorMap
from anchormap._api import _cuda_available
from anchormap._params import adapt_to_n, exaggeration, fit_to_n, internal

GPU = pytest.mark.skipif(not _cuda_available(), reason='needs CUDA and Triton')


def settings(n, fixed=(), **kw):
    return adapt_to_n(fit_to_n(internal(AnchorMap(**kw).resolved_params(), 'cuda'), n), n, fixed)


def test_settings_follow_the_number_of_points():
    small, mid, large = settings(4000), settings(10_000), settings(50_000)
    assert small['perplexity'] < mid['perplexity'] < large['perplexity']
    assert large['perplexity'] == pytest.approx(2 * small['perplexity'], rel=0.01)
    assert large['n_neighbors'] == pytest.approx(2 * small['n_neighbors'], rel=0.02) and settings(10**6)['perplexity'] == large['perplexity']
    assert 'pull' not in small and mid['pull']['w'] == large['pull']['w']
    assert small['polish_fine']['passes'] == 0 < mid['polish_fine']['passes'] < large['polish_fine']['passes'] == 4
    given = settings(50_000, ('perplexity',), perplexity=17.0)
    assert given['perplexity'] == 17.0 and given['local_mix'] == large['local_mix']         # what the caller sets stays
    assert 'rank' not in settings(50_000, polish=False)


def test_cpu_edge_share():
    from anchormap._cpu_kernels import edge_share
    n = 500; r = np.random.default_rng(0); A = (r.random((n, n)) < 0.05) * r.random((n, n)); P = A + A.T; np.fill_diagonal(P, 0); P /= P.sum()
    i, j = np.nonzero(P); rowptr = np.concatenate([[0], np.cumsum(np.bincount(i, minlength=n))]).astype(np.int64); col = j.astype(np.int32)
    p = P[i, j].astype(np.float32); y = (r.normal(size=(n, 2)) * 9).astype(np.float32); d2 = ((y[i] - y[j]) ** 2).sum(1)
    out = np.empty(n, np.float32); edge_share(rowptr, col, p, y, 4.0, out, 2)
    np.testing.assert_allclose(out, np.bincount(i, p / (1 + d2 / 4), n) / np.bincount(i, p, n), rtol=1e-4)


def test_exaggeration_falls_smoothly():
    e = exaggeration(12.0, 1.0, 250, 500, 750, anneal=50)
    assert e[0] == 12.0 and e[-1] == 1.0 and (np.diff(e) <= 0).all() and np.abs(np.diff(e)).max() < 1.0


@GPU
def test_packed_edges_and_attraction():
    import torch
    from anchormap._gpu_loop import _attract, pack_edges
    n = 1000; dev = 'cuda'; g = torch.Generator(dev).manual_seed(0)
    deg = torch.randint(0, 300, (n,), device=dev, generator=g); rowptr = torch.cat([torch.zeros(1, dtype=torch.long, device=dev), deg.cumsum(0)])
    m = int(rowptr[-1]); col = torch.randint(0, n, (m,), device=dev, dtype=torch.int32, generator=g)
    w = torch.rand(m, device=dev, generator=g) ** 4; w /= w.sum()
    packed, bits, top = pack_edges(col, w, n)
    y4 = torch.rand(n, 4, device=dev, generator=g); y4[:, :2] = y4[:, :2] * 20 - 10
    row = torch.repeat_interleave(torch.arange(n, device=dev), deg); c = col.long()
    d = y4[row, :2] - y4[c, :2]; r2 = d.square().sum(1)
    for pull in (False, True):
        a = w / (1 + r2)
        if pull:
            a = a + 0.7 * w * torch.minimum(y4[row, 2], y4[c, 2]) * y4[c, 3] / (1 + 0.01 * r2)
        want = torch.zeros(n, 2, device=dev).index_add_(0, row, a[:, None] * d)
        out = torch.empty(n, 2, device=dev)
        _attract[(n,)](rowptr, packed, y4, out, torch.zeros(4, dtype=torch.float64, device=dev), 0.7 if pull else 0.0, 0.01, top, CB=bits, PULL=pull,
                       B=128, num_warps=1)
        assert (out - want).abs().max() < 2e-3 * want.abs().max()


@GPU
@pytest.mark.parametrize('n', [30, 100, 256, 400])
def test_shortest_paths(n):
    import torch
    from scipy.sparse.csgraph import floyd_warshall as reference
    from anchormap._gpu_paths import floyd_warshall
    r = np.random.default_rng(n); G = r.uniform(1, 9, (n, n)); G = np.minimum(G, G.T); G[r.random((n, n)) < 0.9] = np.inf
    G = np.minimum(G, G.T); np.fill_diagonal(G, 0)
    got = floyd_warshall(torch.as_tensor(G, dtype=torch.float32, device='cuda')).cpu().numpy()
    np.testing.assert_allclose(got, reference(np.where(np.isinf(G), 0, G)), rtol=1e-5)


@GPU
@pytest.mark.parametrize('shape', [(600, 5), (3000, 33), (9000, 200)])
def test_neighbour_search_is_exact(shape):
    import torch
    from anchormap._gpu_setup import knn
    X = torch.randn(*shape, device='cuda', generator=torch.Generator('cuda').manual_seed(0))
    k = 90; I, D = knn(X, k)
    d = torch.cdist(X.double(), X.double()); d.fill_diagonal_(float('inf')); v, i = d.topk(k, largest=False)
    assert float((I == i).float().mean()) > 0.999 and torch.allclose(D.double(), v, rtol=1e-3)


@GPU
@pytest.mark.parametrize('library', ['0', '1'])
def test_maps_come_back_in_the_input_order(library, monkeypatch):
    # the loop works on renumbered points
    monkeypatch.setenv('ANCHORMAP_CUDA_LIBRARY', library)
    r = np.random.default_rng(0); lab = np.repeat(np.arange(5), 400); X = r.normal(scale=8, size=(5, 12))[lab] + r.normal(size=(2000, 12))
    Y = AnchorMap(device='cuda').fit_transform(X)
    c = np.stack([Y[lab == k].mean(0) for k in range(5)])
    assert (((Y[:, None] - c) ** 2).sum(-1).argmin(1) == lab).mean() > 0.99
