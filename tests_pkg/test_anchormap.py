"""Package tests (python -m pytest tests_pkg). GPU tests are skipped without CUDA."""
import numpy as np
import pytest

from anchormap import AnchorMap, PRESETS, embed
from anchormap._params import schedule, internal, fit_to_n
from anchormap._api import _cuda_available


def blobs(n=600, d=20, k=4, seed=0):
    rng = np.random.default_rng(seed)
    c = rng.normal(scale=6, size=(k, d))
    lab = rng.integers(0, k, n)
    return (c[lab] + rng.normal(size=(n, d))).astype(np.float32), lab


def test_default_schedule_matches_benchmark():
    # off during early exaggeration, linear ramp over the first 50 main iterations, then constant
    assert schedule(50, 750) == ((0.0, 0.0), (0.0615, 0.0), (0.125, 1.0), (1.0, 1.0))
    assert schedule(50, 750, 0.2) == ((0.0, 0.0), (0.0615, 0.0), (0.125, 1.0), (0.8, 1.0), (1.0, 0.0))
    p = internal(AnchorMap().resolved_params(), 'gpu')
    assert p['schedule'] == schedule(100, 350) and p['global_weight'] == 12.0 and p['late_exaggeration'] == 1.1
    with pytest.raises(ValueError):
        schedule(50, 750, 0.9)


def test_presets_and_overrides():
    m = AnchorMap(preset='global', global_weight=3.0)
    r = m.resolved_params()
    assert r['global_weight'] == 3.0 and r['global_fade'] == PRESETS['global']['global_fade']
    assert AnchorMap().resolved_params()['global_target'] == 'sheet'
    for engine in ('cpu', 'gpu'):
        local = internal(AnchorMap(preset='local').resolved_params(), engine)
        assert (local['early_iters'], local['n_iter'], local['global_target']) == (50, 750, 'euclidean')
        assert not {'polish', 'ph_reset', 'momentum', 'rot_sizes'} & set(local)
    with pytest.raises(ValueError):
        AnchorMap(preset='nope').resolved_params()
    with pytest.raises(ValueError):
        AnchorMap().set_params(nope=1)
    assert AnchorMap().set_params(perplexity=50).perplexity == 50
    assert 'perplexity' in AnchorMap().get_params()


def test_small_n_parameters():
    p = fit_to_n(internal(AnchorMap().resolved_params(), 'cpu'), 20)
    assert p['n_neighbors'] == 19 and p['perplexity'] <= 6 and p['n_centers'] == 5
    assert p['pool_kmin'] <= p['pool_kmax'] <= p['n_centers']


@pytest.mark.parametrize('bad', [np.full((40, 3), np.nan), np.zeros(10), np.zeros((5, 3))])
def test_input_validation(bad):
    with pytest.raises(ValueError):
        AnchorMap(device='cpu').fit_transform(bad)


@pytest.mark.parametrize('preset', ['default', 'global', 'local'])
def test_cpu_presets_run(preset):
    X, lab = blobs()
    Y = AnchorMap(preset=preset, device='cpu', n_jobs=2).fit_transform(X)
    assert Y.shape == (len(X), 2) and np.isfinite(Y).all()
    # clusters stay separate: 10-NN label agreement
    from scipy.spatial import cKDTree
    nb = cKDTree(Y).query(Y, 11)[1][:, 1:]
    assert (lab[nb] == lab[:, None]).mean() > 0.95


def test_cpu_deterministic():
    X, _ = blobs(400)
    a = AnchorMap(device='cpu', random_state=3, n_jobs=2).fit_transform(X)
    b = AnchorMap(device='cpu', random_state=3, n_jobs=2).fit_transform(X)
    assert np.array_equal(a, b)


@pytest.mark.parametrize('n', [16, 50, 200])
def test_cpu_small_inputs(n):
    X, _ = blobs(n)
    Y = embed(X, device='cpu', n_jobs=2)
    assert Y.shape == (n, 2) and np.isfinite(Y).all()


def test_info_and_fit():
    X, _ = blobs(500)
    m = AnchorMap(device='cpu', n_jobs=2).fit(X)
    assert m.embedding_.shape == (500, 2) and m.device_ == 'cpu'
    assert {'intrinsic_dim', 'seconds', 'late_exaggeration'} <= set(m.info_)


@pytest.mark.skipif(not _cuda_available(), reason='no CUDA')
def test_gpu_affinities_with_more_ties_than_perplexity():
    """More equidistant nearest neighbours than the perplexity: every row is still a distribution, uniform over the ties.
    (0.2.0 returned rows that did not sum to one, some of them all zero: the NaN after normalising an all-zero row
    removed every edge of the graph, and the map was made without attraction.)"""
    import torch
    kernels = pytest.importorskip('anchormap._gpu_affk')
    r = np.random.default_rng(0); n, k = 4096, 90
    ties = torch.as_tensor(r.integers(31, k, n), device='cuda')[:, None] > torch.arange(k, device='cuda')[None]
    near = torch.as_tensor(np.exp(r.uniform(-7, 7, (n, 1))), dtype=torch.float32, device='cuda')
    w = kernels.perplexity_weights_k(torch.where(ties, near, 1.5 * near), 30.0)
    assert torch.allclose(w.sum(1), torch.full((n,), float(k), device='cuda'), rtol=1e-4)
    assert torch.allclose(w, ties * k / ties.sum(1, keepdim=True), atol=1e-3)


@pytest.mark.skipif(not _cuda_available(), reason='no CUDA')
@pytest.mark.parametrize('preset', ['default', 'global', 'local'])
def test_gpu_presets_run(preset):
    X, lab = blobs(3000)
    m = AnchorMap(preset=preset, device='cuda')
    Y = m.fit_transform(X)
    assert Y.shape == (len(X), 2) and np.isfinite(Y).all() and m.device_ == 'cuda'
    from scipy.spatial import cKDTree
    nb = cKDTree(Y).query(Y, 11)[1][:, 1:]
    assert (lab[nb] == lab[:, None]).mean() > 0.95


@pytest.mark.skipif(not _cuda_available(), reason='no CUDA')
@pytest.mark.parametrize('n', [16, 50, 200])
def test_gpu_small_inputs(n):
    X, _ = blobs(n)
    Y = embed(X, device='cuda')
    assert Y.shape == (n, 2) and np.isfinite(Y).all()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_three_components(device):
    if device == 'cuda' and not _cuda_available():
        pytest.skip('no CUDA')
    X, lab = blobs(800)
    Y = AnchorMap(device=device, n_components=3, n_jobs=2).fit_transform(X)
    assert Y.shape == (800, 3) and np.isfinite(Y).all()
    # clusters stay separated in 3-D: each point's nearest map neighbour has its label
    d = ((Y[:, None] - Y[None]) ** 2).sum(-1); np.fill_diagonal(d, np.inf)
    assert (lab[d.argmin(1)] == lab).mean() > 0.95
    with pytest.raises(ValueError):
        AnchorMap(device=device, n_components=4).fit_transform(X)


def test_cpu_three_components_deterministic():
    X, _ = blobs(500)
    a = AnchorMap(device='cpu', n_components=3, n_jobs=2).fit_transform(X)
    b = AnchorMap(device='cpu', n_components=3, n_jobs=2).fit_transform(X)
    assert np.array_equal(a, b)


def test_knn_hnsw_duplicates_no_missing_ids():
    # Issue #1: with many exact duplicates HNSW returns fewer than k + 1 hits and faiss pads with id -1; the native
    # kernels index with these ids. knn must repair those rows with an exact search.
    import faiss
    from anchormap._cpu_setup import knn
    rng = np.random.default_rng(0)
    x = rng.standard_normal((200, 32)).astype(np.float32)[rng.integers(0, 200, 10000)]    # ~50 copies of each point
    k = 90
    h = faiss.IndexHNSWFlat(32, 16); h.hnsw.efConstruction = 64; h.hnsw.efSearch = 128; h.add(x)
    assert (h.search(x, k + 1)[1] < 0).any()          # the data does trigger the padding
    I, D = knn(x, k, exact_max=0, M=16, efc=64, efs=128)
    assert I.shape == (10000, k) and I.min() >= 0 and I.max() < 10000
    assert not (I == np.arange(10000)[:, None]).any()   # self removed
    assert np.isfinite(D).all() and D.max() < 1e10
    d_true = np.sqrt(((x[:, None, :] - x[I]) ** 2).sum(-1))
    assert np.allclose(D, d_true, atol=1e-2)       # faiss L2 via norms: duplicates get ~4e-3



def test_duplicates_share_a_position_and_polish_is_optional():
    X = np.random.default_rng(0).normal(size=(300, 8)).astype(np.float32)
    X = np.concatenate([X, X[:40]])
    for polish in (True, False):
        Y = AnchorMap(device='cpu', polish=polish).fit_transform(X)
        assert Y.shape == (340, 2) and np.isfinite(Y).all() and np.array_equal(Y[:40], Y[300:])


def test_denoise_option():
    r = np.random.default_rng(0)
    X = r.normal(0, 3, (200, 6)) @ np.linalg.qr(r.normal(size=(1000, 6)))[0].T + r.normal(0, 0.3, (200, 1000))
    m = AnchorMap(device='cpu', denoise=True).fit(X)
    assert m.info_['noise_rank'] == 6
    assert AnchorMap(device='cpu').fit(X).info_.get('noise_rank') is None
    with pytest.raises(ValueError):
        AnchorMap(device='cpu', denoise='yes').fit(X)


def test_large_inputs_keep_fewer_neighbours():
    from anchormap._params import fit_to_n
    p = internal(AnchorMap().resolved_params(), 'gpu')
    assert p['aff_top'] == 0 and fit_to_n(p, 400_000)['aff_top'] == 0 and fit_to_n(p, 400_001)['aff_top'] == 45
    assert fit_to_n(internal(AnchorMap().resolved_params(), 'cpu'), 10**6)['aff_top'] == 30
