"""AnchorMap.transform: new rows on a fitted map (python -m pytest tests_pkg). GPU cases are skipped without CUDA."""
import pickle

import numpy as np
import pytest

from anchormap import AnchorMap, NotFittedError
from anchormap import _transform as T
from anchormap._api import _cuda_available

DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not _cuda_available(), reason='no CUDA'))]


def blobs(n=700, d=20, k=4, seed=0, centres=None):
    rng = np.random.default_rng(seed)
    c = np.random.default_rng(100).normal(scale=6, size=(k, d)) if centres is None else centres
    lab = rng.integers(0, len(c), n)
    return (c[lab] + rng.normal(size=(n, d))).astype(np.float32), lab


def fitted(device, n=700, d=20, **kw):
    X, lab = blobs(n, d)
    return AnchorMap(device=device, n_jobs=2, **kw).fit(X), X, lab


@pytest.fixture(scope='module', params=DEVICES)
def model(request):
    m, X, lab = fitted(request.param)
    Xn, labn = blobs(150, seed=1)
    return m, X, lab, Xn, labn


def test_not_fitted():
    with pytest.raises(NotFittedError):
        AnchorMap(device='cpu').transform(np.zeros((5, 3), np.float32))
    with pytest.raises(ValueError):          # NotFittedError is a ValueError and an AttributeError, as in scikit-learn
        AnchorMap(device='cpu').transform(np.zeros((5, 3), np.float32))


def test_shape_dtype_and_classes(model):
    m, X, lab, Xn, labn = model
    Y = m.transform(Xn)
    assert Y.shape == (len(Xn), 2) and Y.dtype == np.float32 and np.isfinite(Y).all()
    Y2, nov = m.transform(Xn, return_novelty=True)
    assert np.array_equal(Y, Y2) and nov.shape == (len(Xn),) and nov.dtype == np.float32 and np.isfinite(nov).all()
    # new rows land among the fitted rows of their own blob
    from scipy.spatial import cKDTree
    nb = cKDTree(m.embedding_).query(Y, 10)[1]
    assert (lab[nb] == labn[:, None]).mean() > 0.95
    assert m.transform(Xn[:0]).shape == (0, 2)
    assert m.n_features_in_ == X.shape[1]


def test_input_errors(model):
    m, X, lab, Xn, labn = model
    with pytest.raises(ValueError, match='features'):
        m.transform(Xn[:, :-1])
    with pytest.raises(ValueError):
        m.transform(Xn[0])
    bad = Xn.copy(); bad[3, 2] = np.nan
    with pytest.raises(ValueError):
        m.transform(bad)


def test_deterministic(model):
    m, X, lab, Xn, labn = model
    a, na = m.transform(Xn, return_novelty=True)
    b, nb = m.transform(Xn, return_novelty=True)
    assert np.array_equal(a, b) and np.array_equal(na, nb)


def test_batch_independent(model):
    # the position of a row does not depend on what else is in the batch
    m, X, lab, Xn, labn = model
    full, nov = m.transform(Xn, return_novelty=True)
    pick = np.array([141, 3, 77, 20, 5])
    part, nov_part = m.transform(Xn[pick], return_novelty=True)
    one = m.transform(Xn[9:10])
    mixed = m.transform(np.concatenate([Xn[40:60], 50.0 + Xn[:30], X[:10]]))[:20]
    for got, want in ((part, full[pick]), (one, full[9:10]), (mixed, full[40:60])):
        np.testing.assert_allclose(got, want, atol=1e-4)
    np.testing.assert_allclose(nov_part, nov[pick], rtol=1e-5)


def test_fitted_map_unchanged_and_training_rows(model):
    m, X, lab, Xn, labn = model
    before, ref_before = m.embedding_.copy(), m._ref['Y'].copy()
    m.transform(Xn)
    assert np.array_equal(m.embedding_, before) and np.array_equal(m._ref['Y'], ref_before)
    # the fitted rows get their fitted positions
    assert np.array_equal(m.transform(X), m.embedding_)
    assert np.array_equal(m.transform(X[100:130]), m.embedding_[100:130])


def test_training_rows_as_new_rows_stay_close(model, monkeypatch):
    # without the same-row rule a fitted row is placed like any new row: it lands close to its fitted position
    m, X, lab, Xn, labn = model
    monkeypatch.setattr(T, 'SAME_ROW', -1.0)
    Y = m.transform(X[:200])
    spread = np.sqrt(((m.embedding_ - m.embedding_.mean(0)) ** 2).sum(1).mean())
    assert np.median(np.sqrt(((Y - m.embedding_[:200]) ** 2).sum(1))) < 0.05 * spread


def test_novelty(model):
    m, X, lab, Xn, labn = model
    far = (np.random.default_rng(5).normal(size=(40, X.shape[1])) + 40.0).astype(np.float32)
    Y, nov = m.transform(np.concatenate([Xn, far]), return_novelty=True)
    known, novel = nov[:len(Xn)], nov[len(Xn):]
    assert 0.7 < np.median(known) < 1.5
    assert novel.min() > 3 * np.quantile(known, 0.99)
    assert np.isfinite(Y).all()
    assert (m.transform(X[:50], return_novelty=True)[1] < 1.5).all()


def test_pickle_round_trip(model):
    m, X, lab, Xn, labn = model
    want, nov = m.transform(Xn, return_novelty=True)
    blob = pickle.dumps(m)
    m2 = pickle.loads(blob)
    assert not getattr(m2, '_cache', None)              # search structure and grid are not pickled
    got, nov2 = m2.transform(Xn, return_novelty=True)
    assert np.array_equal(m2.embedding_, m.embedding_)
    np.testing.assert_allclose(got, want, atol=1e-5)
    np.testing.assert_allclose(nov2, nov, rtol=1e-6)


@pytest.mark.parametrize('device', DEVICES)
def test_three_components(device):
    m, X, lab = fitted(device, n_components=3)
    Xn, labn = blobs(120, seed=2)
    Y, nov = m.transform(Xn, return_novelty=True)
    assert Y.shape == (120, 3) and Y.dtype == np.float32 and np.isfinite(Y).all()
    from scipy.spatial import cKDTree
    assert (lab[cKDTree(m.embedding_).query(Y, 10)[1]] == labn[:, None]).mean() > 0.95
    np.testing.assert_allclose(m.transform(Xn[50:60]), Y[50:60], atol=1e-4)
    assert np.array_equal(m.transform(X[:40]), m.embedding_[:40])
    # the guarantees in 3-D: nothing random, the fitted map untouched, no dependence on the batch
    before = m.embedding_.copy()
    assert np.array_equal(m.transform(Xn), Y) and np.array_equal(m.embedding_, before)
    np.testing.assert_allclose(m.transform(np.concatenate([Xn[100:], X[:5], 30.0 + Xn[:9], Xn[:7]]))[-7:], Y[:7], atol=1e-4)
    assert m._ref['polish'] is None
    if 'cuda' not in m._cache:                           # the CUDA library keeps its own structures
        assert m._cache['field'].split is not None and len(m._cache['windows'].R) == 1     # no window polish in 3-D: one cut of the map, for its scale


def test_three_components_dense_clusters():
    # 3-D counterpart of test_dense_clusters_keep_neighbours: where the map is denser than the kernel is wide
    # (local scale below DENSE) rows go to the densest spot of their neighbours; elsewhere step 3's result stands
    X = nested_clusters(6400)
    Xtr, Xte = X[:6000], X[6000:]
    m = AnchorMap(device='cpu', n_jobs=2, n_components=3).fit(Xtr)
    Y = m.transform(Xte)
    win = m._cache['windows']
    assert win.dim == 3 and np.isfinite(Y).all()
    ref = m._ref
    Z = T.project(Xte, ref)
    I, D = T.neighbours_np(Z, ref, m._cache, 2)
    h = np.median(win.scale(0, win.leaf[0][I[:, :T.LOCAL_K]].reshape(-1)).reshape(-1, T.LOCAL_K), 1)
    plain, _ = T.transform(Xte, ref, 'cpu', m._cache, threads=2, local=False)
    moved = np.sqrt(((Y - plain) ** 2).sum(1))
    # rows on a part of the map that the kernel resolves are where the iterations left them (same start or not,
    # they end within a fraction of the local scale); rows on a dense part moved to one of their neighbours' groups
    assert np.isfinite(h).all() and (h > 0).all()
    dense = h < T.DENSE
    if (~dense).any():
        assert np.median(moved[~dense] / h[~dense]) < 0.5
    with_local = shared_neighbours(Xte, Xtr, Y, m.embedding_)
    without = shared_neighbours(Xte, Xtr, plain, m.embedding_)
    assert with_local > without - 0.01
    np.testing.assert_allclose(m.transform(Xte[40:55]), Y[40:55], atol=1e-4)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('n,d,kw', [(700, 20, {}), (900, 300, {}), (300, 1200, {}), (200, 3000, {}), (1500, 1100, {}),
                                    (300, 500, dict(denoise=True)), (900, 300, dict(denoise=True)), (700, 6, {})])
def test_stored_preparation_reproduces_fit_space(device, n, d, kw):
    # fit keeps its preparation (noise reduction, PCA) as one matrix: applied to the fitted rows it gives the points
    # the neighbour search of fit saw
    m, X, lab = fitted(device, n, d, **kw)
    ref = m._ref
    Z = T.project(X, ref)
    assert Z.shape == ref['X'].shape
    assert np.abs(Z - ref['X']).max() < 2e-3 * np.abs(ref['X']).max()
    assert np.array_equal(m.transform(X), m.embedding_)
    Xn, labn = blobs(100, d, seed=3)
    from scipy.spatial import cKDTree
    assert (lab[cKDTree(m.embedding_).query(m.transform(Xn), 10)[1]] == labn[:, None]).mean() > 0.9


@pytest.mark.parametrize('device', DEVICES)
def test_duplicate_rows(device):
    # fit embeds identical rows once; transform gives every copy the same position
    X, _ = blobs(400)
    Xd = np.concatenate([X, X[:150], X[:50]])
    m = AnchorMap(device=device, n_jobs=2).fit(Xd)
    assert len(m._ref['X']) == 400 and m.embedding_.shape == (600, 2)
    assert np.array_equal(m.transform(Xd), m.embedding_)


def test_large_reference_search(monkeypatch):
    # above FLAT_MAX fitted points the CPU search uses inverted lists; exercised here by lowering the limit
    m, X, lab = fitted('cpu', 3000, 30)
    Xn, labn = blobs(200, 30, seed=4)
    exact = m.transform(Xn)
    monkeypatch.setattr(T, 'FLAT_MAX', 500)
    m._cache = {}
    Y, nov = m.transform(Xn, return_novelty=True)
    assert m._cache['index'][1].__class__.__name__ == 'IndexIVFFlat'
    assert np.array_equal(Y, m.transform(Xn))
    np.testing.assert_allclose(m.transform(Xn[20:40]), Y[20:40], atol=1e-4)
    assert np.median(np.sqrt(((Y - exact) ** 2).sum(1))) < 0.5
    m2 = pickle.loads(pickle.dumps(m))
    np.testing.assert_allclose(m2.transform(Xn), Y, atol=1e-5)


def test_gpu_model_on_cpu(monkeypatch):
    # a model fitted on the GPU and loaded where there is none places rows with the CPU code
    if not _cuda_available():
        pytest.skip('no CUDA')
    m, X, lab = fitted('cuda')
    Xn, _ = blobs(100, seed=6)
    want = m.transform(Xn)
    m2 = pickle.loads(pickle.dumps(m))
    monkeypatch.setattr(AnchorMap, '_transform_device', lambda self: 'cpu')
    got = m2.transform(Xn)
    assert np.median(np.sqrt(((got - want) ** 2).sum(1))) < 0.05


def test_compose():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(7, 12))
    m1, V1, m2, V2 = rng.normal(size=12), rng.normal(size=(12, 6)), rng.normal(size=6), rng.normal(size=(6, 3))
    W, b = T.compose([(m1, V1), (m2, V2)])
    np.testing.assert_allclose(x @ W - b, ((x - m1) @ V1 - m2) @ V2, rtol=1e-4, atol=1e-4)
    W, b = T.compose([(m1, None), (None, None)])
    assert W is None and np.allclose(b, m1)
    assert T.compose([(None, None)]) == (None, None)


def test_field_matches_direct_sums():
    # the grid values against the sums they stand for, read beside the fitted points
    rng = np.random.default_rng(0)
    for dim, tol in ((2, 0.03), (3, 0.05)):
        Y = (rng.normal(size=(400, dim)) * 6).astype(np.float32)
        f = T.Field(Y)
        q = (Y[:100] + rng.normal(size=(100, dim)) * 0.3).astype(np.float32)
        diff = q[:, None, :].astype(np.float64) - Y[None]
        w = 1.0 / (1.0 + (diff ** 2).sum(2))
        got = f.read(q)
        np.testing.assert_allclose(got[:, 0], w.sum(1), rtol=tol)
        want = (w[:, :, None] ** 2 * diff).sum(1)
        assert np.sqrt(((got[:, 1:] - want) ** 2).mean() / (want ** 2).mean()) < tol
        d = Y[:, None, :].astype(np.float64) - Y[None]
        z = ((1.0 / (1.0 + (d ** 2).sum(2))).sum(1) - 1.0).mean()
        assert abs(f.z - z) < 0.05 * z


def nested_clusters(n, d=50, seed=0):
    """Dense Gaussian clusters in groups (4 families of 3): the map packs each far tighter than the kernel's width."""
    r = np.random.default_rng(seed)
    c = np.concatenate([f + r.normal(0, 3, (3, d)) for f in r.normal(0, 10, (4, d))])
    return (c[r.integers(0, len(c), n)] + r.normal(size=(n, d))).astype(np.float32)


def shared_neighbours(Q, R, Yq, Yr, k=10):
    """Mean share of each row's k nearest rows of R (data) among its k nearest on the map."""
    def nearest(A, B):
        A, B = A.astype(np.float64), B.astype(np.float64)
        return np.argsort((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T, 1)[:, :k]
    return float(np.mean([len(np.intersect1d(a, b)) / k for a, b in zip(nearest(Q, R), nearest(Yq, Yr))]))


@pytest.mark.parametrize('device', DEVICES)
def test_dense_clusters_keep_neighbours(device):
    # where the fitted points lie closer together than the kernel's width, the forces of step 3 leave a new row at the
    # mean of its neighbours' positions; step 4 puts it among them
    X = nested_clusters(6400)
    Xtr, Xte = X[:6000], X[6000:]
    m = AnchorMap(device=device, n_jobs=2).fit(Xtr)
    Y = m.transform(Xte)
    plain, _ = T.transform(Xte, m._ref, device, m._cache, threads=2, local=False)
    with_local = shared_neighbours(Xte, Xtr, Y, m.embedding_)
    without = shared_neighbours(Xte, Xtr, plain, m.embedding_)
    fitted_rows = shared_neighbours(Xtr[:400], Xtr[400:], m.embedding_[:400], m.embedding_[400:])
    assert with_local > without + 0.015
    assert with_local > 0.6 * fitted_rows
    # placed rows are spaced like fitted ones, not stacked on them
    from scipy.spatial import cKDTree
    tree = cKDTree(m.embedding_)
    assert np.median(tree.query(Y, 1)[0]) > 0.3 * np.median(tree.query(m.embedding_, 2)[0][:, 1])


def test_refinement_in_native_code_matches_numpy():
    # the steps of the refinement run in the native library on the CPU; the NumPy version is the reference
    X = nested_clusters(3300, seed=3)
    Xtr, Xte = X[:3000], X[3000:]
    m = AnchorMap(device='cpu', n_jobs=2).fit(Xtr)
    ref, cache = m._ref, {}
    I, D = T.neighbours_np(T.project(Xte, ref), ref, cache, 2)
    y = T.place_np(I, T.affinities_np(D, ref, 2), ref, T.Field(ref['Y']), 20, 2)
    win = T.windows(ref, cache)
    y = T.densest_np(y, I, D, ref, win)
    want = T.refine_np(y, I, D, ref, win, 0)
    spread = float(np.sqrt(((ref['Y'] - ref['Y'].mean(0)) ** 2).sum(1).mean()))
    assert np.abs(want - y).max() > 1e-3 * spread                       # the refinement does move rows
    for threads in (1, 2):
        got = T.refine_np(y, I, D, ref, win, threads)
        assert np.abs(got - want).max() < 1e-5 * spread
    assert np.array_equal(T.refine_np(y, I, D, ref, win, 2)[5:9], T.refine_np(y[5:9], I[5:9], D[5:9], ref, win, 1))


def test_windows_partition_the_map():
    rng = np.random.default_rng(0)
    Y = (rng.normal(size=(5000, 2)) * [30, 8]).astype(np.float32)
    w = T.Windows(Y)
    assert w.levels == 4 and len(w.R) == T.PASSES
    for p in range(T.PASSES):
        mem = w.members[p]
        assert mem.shape[0] == 16 and mem.shape[1] <= T.WINDOW
        assert np.array_equal(np.sort(mem[mem >= 0]), np.arange(5000))          # every point in exactly one window
        assert ((mem >= 0).sum(1) >= 5000 // 16).all()                           # balanced
        assert (w.leaf[p][mem[3, :10]] == 3).all()
        # a position is sent to the window that holds the fitted points around it
        assert (w.find(p, Y) == w.leaf[p]).mean() > 0.99
        h = w.scale(p, np.arange(16))
        assert np.isfinite(h).all() and (h > 0).all() and np.array_equal(h, w.scale(p, np.arange(16)))
    w3 = T.Windows((rng.normal(size=(5000, 3)) * [30, 8, 3]).astype(np.float32), passes=1)     # 3-D: cuts on x, y, z in turn
    assert w3.dim == 3 and len(w3.R) == 1 and np.array_equal(np.sort(w3.members[0][w3.members[0] >= 0]), np.arange(5000))
    assert (w3.find(0, w3.Y) == w3.leaf[0]).mean() > 0.99 and np.isfinite(w3.scale(0, np.arange(16))).all()
    small = T.Windows(Y[:600])                                                   # few points: one window
    assert small.levels == 0 and small.members[0].shape == (1, 600) and (small.find(2, Y[:50]) == 0).all()


@pytest.mark.parametrize('device', DEVICES)
def test_local_step_only_reads_the_fit(device):
    # step 4 keeps the guarantees: the fitted map is untouched, a row's position does not depend on the batch, and
    # models fitted without the final polish skip the refinement (the densest-spot step still runs)
    X = nested_clusters(3300, seed=3)
    Xtr, Xte = X[:3000], X[3000:]
    m = AnchorMap(device=device, n_jobs=2).fit(Xtr)
    before = m.embedding_.copy()
    full = m.transform(Xte)
    assert np.array_equal(m.embedding_, before) and np.array_equal(m._ref['Y'], before)
    assert m._ref['polish'] is not None and np.isfinite(full).all()
    np.testing.assert_allclose(m.transform(Xte[40:55]), full[40:55], atol=1e-4)
    np.testing.assert_allclose(m.transform(np.concatenate([Xte[200:], Xtr[:5], Xte[:7]]))[-7:], full[:7], atol=1e-4)
    assert np.array_equal(m.transform(Xtr), m.embedding_)
    raw = AnchorMap(device=device, n_jobs=2, polish=False).fit(Xtr)
    assert raw._ref['polish'] is None and np.isfinite(raw.transform(Xte)).all()
