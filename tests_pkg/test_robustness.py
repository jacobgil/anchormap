"""Unusual but valid input, and clear errors for input that cannot be embedded, on both engines."""
import gc

import numpy as np
import pytest

from anchormap import AnchorMap
from anchormap._api import _cuda_available

GPU = pytest.mark.skipif(not _cuda_available(), reason='needs CUDA and Triton')
DEVICES = ['cpu', pytest.param('cuda', marks=GPU)]


def blobs(n=600, d=20, k=4):
    r = np.random.default_rng(0)
    return (r.normal(scale=6, size=(k, d))[r.integers(0, k, n)] + r.normal(size=(n, d))).astype(np.float32)


def fit(X, device, **kw):
    m = AnchorMap(device=device, n_jobs=2, **kw).fit(X)
    assert m.embedding_.shape == (len(X), m.n_components) and np.isfinite(m.embedding_).all()
    return m


def recall10(X, Y):
    def nn(A):
        D = ((A[:, None] - A[None]) ** 2).sum(-1); np.fill_diagonal(D, np.inf)
        return np.argsort(D, 1)[:, :10]
    a, b = nn(np.asarray(X, np.float64)), nn(Y.astype(np.float64))
    return np.mean([len(set(p) & set(q)) / 10 for p, q in zip(a, b)])


@pytest.mark.parametrize('device', DEVICES)
def test_float64_far_from_zero(device):
    # float32 has a spacing of 8 at 1e8: the values have to be centred before they are converted
    X = blobs().astype(np.float64)
    plain, far = fit(X, device), fit(X + 1e8, device)
    assert recall10(X, far.embedding_) > recall10(X, plain.embedding_) - 0.03
    assert recall10(X, plain.embedding_) > 0.2
    np.testing.assert_allclose(far.transform(X[:30] + 1e8), far.embedding_[:30], atol=1e-3)      # the same centre for new rows


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('scale', [1e-30, 1e30])
def test_very_small_and_very_large_values(device, scale):
    X = blobs().astype(np.float64)
    assert recall10(X, fit((X * scale).astype(np.float32), device).embedding_) > recall10(X, fit(X, device).embedding_) - 0.03


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('dtype', [np.float16, np.float64, np.int64, np.uint8, bool])
def test_number_types(device, dtype):
    X = blobs()
    fit((X > 0) if dtype is bool else (X * 10 + 100).clip(0, 255).astype(dtype), device)


@pytest.mark.parametrize('device', DEVICES)
def test_constant_and_repeated_columns(device):
    X = blobs()
    fit(np.c_[X, np.full((len(X), 200), 7.0, np.float32)], device)
    fit(np.c_[X, X, X], device)
    fit(X[:, :1], device)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('distinct', [2, 5, 30, 70])
def test_few_distinct_rows(device, distinct):
    X = np.random.default_rng(0).normal(size=(distinct, 6)).astype(np.float32)
    fit(np.repeat(X, 280 // distinct, 0), device)


@pytest.mark.parametrize('device', DEVICES)
def test_fewer_rows_than_neighbours_or_features(device):
    r = np.random.default_rng(0)
    for shape in ((16, 4), (25, 300), (60, 3000), (121, 10)):
        fit(r.normal(size=shape), device)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_values_that_are_not_finite(device, dtype, value):
    X = blobs().astype(dtype); X[17, 3] = value
    with pytest.raises(ValueError, match='NaN or infinite'):
        AnchorMap(device=device).fit(X)


@pytest.mark.parametrize('device', DEVICES)
def test_identical_rows(device):
    with pytest.raises(ValueError, match='identical'):
        AnchorMap(device=device).fit(np.ones((50, 4)))


@GPU
@pytest.mark.parametrize('library', ['0', '1'])
def test_gpu_second_fit_repeats_the_first(library, monkeypatch):
    monkeypatch.setenv('ANCHORMAP_CUDA_LIBRARY', library)
    # nothing of a fit may leak into the next one: same seed, same start of the run, another fit in between
    X, other = blobs(), np.random.default_rng(1).normal(size=(3000, 30))
    a = fit(X, 'cuda').embedding_; fit(other, 'cuda'); b = fit(X, 'cuda').embedding_
    assert abs(recall10(X, a) - recall10(X, b)) < 0.03
    assert abs(np.log(a.std() / b.std())) < 0.1


@GPU
def test_gpu_memory_is_released_between_fits(monkeypatch):
    monkeypatch.setenv('ANCHORMAP_CUDA_LIBRARY', '0')           # PyTorch's counters; both engines: test_memory.py
    import torch
    r = np.random.default_rng(0); X = r.normal(size=(6000, 40)).astype(np.float32); X[:3000] += 3
    held, reserved = [], []
    for seed in range(6):
        m = fit(X, 'cuda', random_state=seed); del m; gc.collect()
        held.append(torch.cuda.memory_allocated()); reserved.append(torch.cuda.memory_reserved())
    assert max(held[1:]) - held[0] < 2 ** 20                     # nothing kept from fit to fit
    assert reserved[-1] - reserved[2] < 64 * 2 ** 20             # and the allocator's cache settles
