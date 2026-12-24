"""Native CPU setup kernels vs the earlier numba versions (tests_pkg/ref_numba.py; skipped without numba)."""
import math

import numpy as np
import pytest

numba = pytest.importorskip('numba')
from tests_pkg import ref_numba as R            # noqa: E402
from anchormap import _cpu_kernels as CK      # noqa: E402

rng = np.random.default_rng(0)


def knn_data(n=3000, d=20, k=90):
    x = rng.normal(size=(n, d)).astype(np.float32)
    from anchormap._cpu_setup import knn
    idx, dist = knn(x, k, exact_max=n, threads=4)
    return x, idx, dist


def test_affinities():
    x, idx, dist = knn_data()
    ws = np.zeros_like(dist)
    R.fuzzy_rows(dist, 15, ws); wb = np.empty_like(dist); R.perplexity_rows(dist, 30.0, wb)
    assert np.abs(CK.fuzzy_rows(dist, 15, 4) - ws).max() < 1e-5
    assert np.abs(CK.perplexity_rows(dist, 30.0, 4) - wb).max() / wb.max() < 1e-5


def test_symmetrisation():
    x, idx, dist = knn_data()
    w = rng.random(idx.shape)
    for b in (0.0, 0.5):
        ref = R.symmetric_edges_blend(idx, w, len(x), b) if b else R.symmetric_edges_mean(idx, w, len(x))
        got = CK.symmetric_edges_blend(idx, w, len(x), b, 4)
        assert np.array_equal(ref[0], got[0]) and np.array_equal(ref[1], got[1]) and np.array_equal(ref[3], got[3])
        assert np.abs(ref[2] - got[2]).max() / ref[2].max() < 1e-6


def test_smacof_loop():
    k = 200
    y = rng.normal(size=(k, 2)); c = rng.normal(size=(k, 5)); d = np.sqrt(((c[:, None] - c[None]) ** 2).sum(2))
    w = rng.random(k) + 0.1; W = np.outer(w, w); W /= W.mean(); np.fill_diagonal(W, 0)
    V = -W.copy(); np.fill_diagonal(V, W.sum(1)); J = np.full_like(V, 1.0 / k); Vp = np.linalg.inv(V + J) - J
    ref = R.smacof_loop(W, d, y.copy(), Vp, 1e-6, 50)
    got = CK.smacof_loop(W, d, y, Vp, 1e-6, 50, 4)
    assert np.abs(ref - got).max() / np.abs(ref).max() < 1e-4      # 2-D Guttman updates run in float32


def test_emeans_and_rows():
    x = rng.normal(size=(20000, 12)).astype(np.float32)
    c1, a1, n1 = R.emeans_fast(x, 64, seed=3)
    c2, a2, n2 = CK.emeans(x, 64, seed=3, threads=4)
    assert (a1 == a2).mean() > 0.999 and np.abs(c1 - c2).max() < 1e-3
    base = rng.normal(size=(300, 12)).astype(np.float32); rows = rng.integers(0, 300, 9000)
    c1, a1, n1 = R.emeans_rows(base, rows, 20, seed=5, serial=True)
    c2, a2, n2 = CK.emeans(base, 20, seed=5, threads=1, rows=rows)
    assert (a1 == a2).mean() > 0.999 and np.abs(c1 - c2).max() < 1e-3


def test_group_means_cross_rerank():
    x, idx, dist = knn_data(2000, 10, 30)
    lab = rng.integers(0, 17, len(x))
    m1, c1 = R.group_means(x, lab, 17); m2, c2 = CK.group_means(x, lab, 17)
    assert np.allclose(m1, m2) and np.array_equal(c1, c2)
    rp, col, P, ei = CK.symmetric_edges_blend(idx, rng.random(idx.shape), len(x), 0.5, 4)
    r1 = R.cross_edges(lab, rp, col, P, 17); r2 = CK.cross_edges(lab, rp, col, P, 17, 3)
    assert all(np.array_equal(a, b) for a, b in zip(r1, r2))
    cand = np.concatenate([idx, rng.integers(0, len(x), (len(x), 10))], 1)
    i1, d1 = R.knn_rerank(x, cand, 15); i2, d2 = CK.knn_rerank(x, cand, 15, 4)
    assert (i1 == i2).mean() > 0.999 and np.abs(d1 - d2).max() < 1e-4


@pytest.mark.parametrize('m, k', [(300, 50), (800, 100), (800, 500), (4200, 60)])      # full, partial, full, Lanczos
def test_top_eigenpairs(m, k):
    from anchormap._cpu_setup import _top_eigh
    r = np.random.default_rng(0); q = np.linalg.qr(r.normal(size=(m, k + 20)))[0]; ev = np.linspace(100, 1, k + 20)
    C = (q * ev) @ q.T; val, vec = _top_eigh(C.copy(), k)
    assert val.shape == (k,) and vec.shape == (m, k) and np.allclose(val, ev[:k], atol=1e-4)
    assert np.abs((vec * q[:, :k]).sum(0)).min() > 0.9999
    assert np.array_equal(vec, _top_eigh(C.copy(), k)[1])


def test_wide_data_matches_a_plain_svd():
    """More features than neighbour components: one PCA serves the neighbours and the global terms."""
    from anchormap._cpu_setup import _pca
    x = np.random.default_rng(0).normal(size=(700, 1500)).astype(np.float32) * np.linspace(2, .1, 1500, dtype=np.float32)
    s = np.linalg.svd(x - x.mean(0), compute_uv=False)
    a, b = _pca(x, 600), _pca(x, 100)
    assert np.allclose(np.linalg.norm(a, axis=0), s[:600], rtol=1e-3) and np.allclose(np.abs(a[:, :100]), np.abs(b), atol=1e-2)
