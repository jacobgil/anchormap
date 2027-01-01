"""GPU memory over many fits in one process: what is in use and what is reserved level off, also when fits fail in between."""
import gc

import numpy as np
import pytest

from anchormap import AnchorMap, _cuda
from anchormap._api import _cuda_available

pytestmark = pytest.mark.skipif(not _cuda_available(), reason='no GPU')
MIB = 1 << 20


def _data(n, d, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.normal(scale=4, size=(10, d))[rng.integers(0, 10, n)] + rng.normal(size=(n, d))).astype(np.float32)


@pytest.fixture(params=['library', 'pytorch'])
def engine(request, monkeypatch):
    """Both GPU engines: the CUDA library with memory of its own, and the one in PyTorch."""
    if request.param == 'pytorch':
        monkeypatch.setenv('ANCHORMAP_CUDA_LIBRARY', '0')
    elif _cuda.problem() is not None:
        pytest.skip(f'no CUDA library: {_cuda.problem()}')
    return dict(library='cuda', pytorch='triton')[request.param]


def _memory():
    """MiB in use and reserved, PyTorch's and the library's together."""
    import torch
    gc.collect(); L = _cuda._lib.lib() if _cuda.problem() is None else None
    return np.array([torch.cuda.memory_allocated() + (L.am_mem(2) if L else 0), torch.cuda.memory_reserved() + (L.am_mem(0) if L else 0)]) / MIB


def _levels_off(work, rounds, warm=3):
    """work(i) for i below warm, then `rounds` more: the memory after the second part is that after the first."""
    for i in range(warm):
        work(i)
    before = _memory(); seen = []
    for i in range(warm, warm + rounds):
        work(i); seen.append(_memory())
    seen = np.array(seen)
    assert seen[-1, 0] - before[0] < 2, seen[:, 0]                              # in use
    assert seen[-3:, 1].max() - max(before[1], seen[0, 1]) < 40, seen[:, 1]     # reserved
    assert np.polyfit(np.arange(rounds), seen[:, 1], 1)[0] < 2, seen[:, 1]      # MiB per round


SETS = _data(1800, 60), _data(14000, 16)           # exact repulsion; repulsion on the grid


@pytest.mark.parametrize('dim', [2, 3])
def test_fits_of_alternating_sizes(dim, engine):
    def work(i):
        for X in SETS:
            m = AnchorMap(device='cuda', n_components=dim, random_state=i, n_iter=None if dim == 2 or engine == 'cuda' else 60).fit(X); assert m.info_['engine'] == engine and np.isfinite(m.embedding_).all()
    _levels_off(work, 12)


@pytest.mark.parametrize('inside', [False, True], ids=['between iterations', 'while a graph is recorded'])
def test_fits_that_fail(inside, monkeypatch):
    """A fit that stops half way leaves nothing behind, and the next one works."""
    import torch
    monkeypatch.setenv('ANCHORMAP_CUDA_LIBRARY', '0')
    from anchormap import _gpu_loop
    real = _gpu_loop.FusedLoop._iterate if inside else _gpu_loop.FusedLoop.__call__
    state = dict(calls=0, stop=None)

    def stops(self, *args):
        state['calls'] += 1
        out = real(self, *args)
        if state['stop'] is not None and state['calls'] >= state['stop'] and (not inside or torch.cuda.is_current_stream_capturing()):
            raise RuntimeError('stopped')
        return out
    monkeypatch.setattr(_gpu_loop.FusedLoop, '_iterate' if inside else '__call__', stops)

    def work(i):
        for X in SETS:
            state.update(calls=0, stop=3 + i % 5 if inside else 100 + 30 * (i % 5))
            with pytest.raises(RuntimeError, match='stopped'):
                AnchorMap(device='cuda', random_state=i).fit(X)
        state.update(stop=None)
        assert np.isfinite(AnchorMap(device='cuda', random_state=i).fit_transform(SETS[i % 2])).all()
    _levels_off(work, 10)


@pytest.mark.skipif(_cuda.problem() is not None, reason='no CUDA library')
@pytest.mark.parametrize('dim, step', [(2, 'graph'), (2, 'loop'), (2, 'wpolish'), (2, 'rankstep'), (3, 'smacof'), (3, 'pack'), (3, 'loop')])
def test_fits_that_fail_in_the_library(dim, step, monkeypatch):
    if dim == 2:
        from anchormap._cuda import _fit
    else:
        from anchormap._cuda import _fit3 as _fit
    real = getattr(_fit, step)

    def stops(*args, **kw):
        real(*args, **kw)
        raise ValueError('stopped')

    def work(i):
        with monkeypatch.context() as m:
            m.setattr(_fit, step, stops)
            for X in SETS:
                with pytest.raises(ValueError, match='stopped'):
                    AnchorMap(device='cuda', n_components=dim, random_state=i).fit(X)
        m = AnchorMap(device='cuda', n_components=dim, random_state=i).fit(SETS[i % 2]); assert m.info_['engine'] == 'cuda' and np.isfinite(m.embedding_).all()
    _levels_off(work, 10)


def test_transform_and_3d(engine):
    X = SETS[1]; m = AnchorMap(device='cuda').fit(X); m3 = AnchorMap(device='cuda', n_components=3).fit(SETS[0]); assert m3.info_['engine'] == engine

    def work(i):
        m._cache = {}; m.transform(X[:500 + 10 * i] + 0.01); m3._cache = {}; m3.transform(SETS[0][:100 + 10 * i] + 0.01)
        AnchorMap(device='cuda', n_components=3, n_iter=60).fit(SETS[0]).transform(SETS[0][:100] + 0.01)
        with pytest.raises(ValueError):
            AnchorMap(device='cuda').fit(np.full((100, 4), np.nan))
    _levels_off(work, 8)
