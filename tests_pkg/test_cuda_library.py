"""The CUDA library (anchormap/_cuda): what runs on it, what goes to the other engine, and that both behave alike to the caller."""
import ctypes
import glob
import hashlib
import os
import pickle
import platform
import struct
import subprocess
import sys
import threading
import warnings

import numpy as np
import pytest

from anchormap import AnchorMap, _cuda, _params, _rank_sizes
from anchormap._api import _cuda_available
from anchormap._cuda import _lib as _cuda_lib

LIB = pytest.mark.skipif(_cuda.problem() is not None, reason=f'no CUDA library: {_cuda.problem()}')
BOTH = pytest.mark.skipif(_cuda.problem() is not None or not _cuda_available(), reason='needs both GPU engines')

# settings, or values of them, that the library has no part in
OTHER = [dict(preset='local'), dict(late_exaggeration='auto'), dict(global_weight=0.0), dict(global_target='test'), dict(global_target='auto'),
         dict(global_target='euclidean'), dict(global_target='geodesic'), dict(global_target=0.3), dict(rigid=0.1), dict(heads=0.1), dict(snap_threshold=6.0),
         dict(pca_dim=20), dict(denoise=True), dict(denoise='auto'), dict(n_neighbors=241), dict(local_neighbors=33), dict(n_centers=1025), dict(n_iter=99)]
# settings it takes, away from their defaults
TAKEN = [dict(preset='global'), dict(perplexity=30.0), dict(perplexity=5), dict(n_neighbors=90), dict(n_neighbors=5), dict(n_neighbors=240, perplexity=80.0), dict(local_mix=0.5),
         dict(local_mix=0.0), dict(local_neighbors=10), dict(local_neighbors=32), dict(early_iters=30), dict(n_iter=100), dict(n_iter=700), dict(early_exaggeration=8.0),
         dict(late_exaggeration=1.3), dict(global_weight=6.0), dict(global_fade=0.2), dict(cluster_weight=0.0), dict(cluster_weight=0.2), dict(n_centers=16), dict(n_centers=200),
         dict(polish=False), dict(polish=False, n_neighbors=20, perplexity=np.float32(7))]
SAME = [dict(), dict(device='cuda'), dict(random_state=5), dict(n_jobs=1), dict(verbose=True), dict(local_neighbors=15), dict(n_iter=350),
        dict(global_target='sheet'), dict(polish=True), dict(denoise=False), dict(late_exaggeration=1.1)]

CASES = [dict(s, n_components=d) for d in (2, 3) for s in OTHER]


def _data(n=300, d=12, seed=0, groups=6):
    rng = np.random.default_rng(seed)
    return (rng.normal(scale=5, size=(groups, d))[rng.integers(0, groups, n)] + rng.normal(size=(n, d))).astype(np.float32)


def _other_engine(monkeypatch):
    monkeypatch.setenv('ANCHORMAP_CUDA_LIBRARY', '0')


# ---- which engine (no GPU needed)

@pytest.mark.parametrize('setting', CASES, ids=str)
def test_settings_the_library_does_not_take(setting, monkeypatch):
    monkeypatch.setattr(_cuda, 'problem', lambda: None)
    assert not AnchorMap(**setting)._library(_data())


@pytest.mark.parametrize('setting', [dict(s, n_components=d) for d in (2, 3) for s in SAME + TAKEN], ids=str)
def test_settings_it_takes(setting, monkeypatch):
    monkeypatch.setattr(_cuda, 'problem', lambda: None)
    assert AnchorMap(**setting)._library(_data())


def test_every_setting_is_covered():
    names = {k for s in OTHER + TAKEN for k in s}
    assert names | {'device', 'n_components', 'n_jobs', 'random_state', 'verbose'} == set(AnchorMap().get_params())


def test_limits_and_the_cpu(monkeypatch):
    monkeypatch.setattr(_cuda, 'problem', lambda: None)
    assert _cuda.takes((1 << 24, 16384)) and not _cuda.takes(((1 << 24) + 1, 5)) and not _cuda.takes((100, 16385))
    for dim in (2, 3):
        assert not AnchorMap(device='cpu', n_components=dim)._library(_data())
        assert AnchorMap(n_components=dim)._library(np.lib.stride_tricks.as_strided(np.zeros(1, np.float32), (5_000_000, 50), (0, 0)))
        for shape in (((1 << 24) + 1, 5), (100, 16385)):
            assert not AnchorMap(n_components=dim)._library(np.lib.stride_tricks.as_strided(np.zeros(1, np.float32), shape, (0, 0)))


def test_settings_are_those_of_the_package():
    from anchormap._cuda import _fit
    for n in (16, 300, 5000, 9000, 20000, 500_000):
        p = _fit.settings(n, 3)
        pub = AnchorMap(random_state=3).resolved_params()
        q = _params.adapt_to_n(dict(_params.fit_to_n(_params.internal(pub, 'cuda'), n), dim=2), n)
        assert p.pop('ex_anneal') == q.pop('anneal')
        pull, long = q.pop('pull', None), p.pop('long_pull', None)
        assert (pull is None) == (long is None) and set(p) == set(q)
        assert all(np.array_equal(p[k], q[k]) if isinstance(p[k], np.ndarray) else p[k] == q[k] for k in p)
        if pull:
            assert (long['w'], long['dof'], long['from'], long['spare']) == (pull['w'], pull['dof'], pull['start'], pull['spare'])
            assert long['intact'] == {k: pull[k] for k in ('lo', 'hi', 'every', 'frac')}


def test_3d_settings_are_those_of_the_package():
    from anchormap._cuda import _fit3
    for n in (16, 300, 5000, 9000, 20000, 500_000):
        p = _fit3.settings(n, 3); q = dict(_params.fit_to_n(_params.internal(AnchorMap(n_components=3, random_state=3).resolved_params(), 'cuda'), n), dim=3)
        assert set(p) == set(q) and all(np.array_equal(p[k], q[k]) if isinstance(p[k], np.ndarray) else p[k] == q[k] for k in p)


def test_the_gpu_code_is_that_of_the_sources():
    """Fails when a kernel was changed without running tools/build_cuda.sh afterwards, or the binary is damaged."""
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'cuda')
    if not os.path.isfile(os.path.join(root, 'kernels.sha256')):
        pytest.skip('the tests are not in a source tree')
    want = {name: code for code, name in (line.split() for line in open(os.path.join(root, 'kernels.sha256')))}
    files = [os.path.join(root, 'src', 'kernels.cu')] + sorted(glob.glob(os.path.join(root, 'src', '*.cuh')))
    code = b''.join(open(f, 'rb').read().replace(b'\r\n', b'\n') for f in files)
    assert hashlib.sha256(code).hexdigest() == want['sources']
    assert hashlib.sha256(open(os.path.join(root, 'kernels.fatbin'), 'rb').read()).hexdigest() == want['kernels.fatbin']


@pytest.mark.skipif(not (sys.platform == 'linux' and platform.machine() == 'x86_64'), reason='Linux on x86-64 only')
def test_linux_has_a_library_that_loads():
    """In the wheel jobs too: on a machine without an NVIDIA driver the library loads and says so."""
    path = _cuda._library()
    assert ctypes.CDLL(path).am_mem is not None
    assert _cuda.problem() is None or 'driver' in _cuda.problem() or 'GPU' in _cuda.problem()


@pytest.mark.skipif(sys.platform == 'linux' and platform.machine() == 'x86_64', reason='the library exists there')
def test_other_platforms_have_none():
    assert 'platform' in _cuda.problem()


def _old_system(path):
    """The library as an older system sees it: it asks for a version of the C library that is not there."""
    code = open(_cuda._library(), 'rb').read()
    assert code.count(b'\0GLIBC_2.2.5\0') == 1
    open(path, 'wb').write(code.replace(b'\0GLIBC_2.2.5\0', b'\0GLIBC_9.9.9\0'))


@pytest.mark.skipif(not (sys.platform == 'linux' and platform.machine() == 'x86_64'), reason='Linux on x86-64 only')
@pytest.mark.parametrize('case, text', [('old system', 'GLIBC_9.9.9'), ('damaged', 'invalid ELF'), ('missing', 'No such file')])
def test_a_library_that_does_not_load(case, text, tmp_path, monkeypatch):
    """The fit runs on another engine, without a warning."""
    path = str(tmp_path / 'library.so')
    if case == 'old system':
        _old_system(path)
    elif case == 'damaged':
        open(path, 'w').write('not a library ' * 100)
    monkeypatch.setattr(_cuda, '_state', {}); monkeypatch.setattr(_cuda, '_library', lambda: path)
    monkeypatch.setattr(_cuda_lib, '_L', None)
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        m = AnchorMap().fit(_data()); Y = m.transform(_data()[:5] + 0.1)
    assert text in _cuda.problem() and m.info_['engine'] in ('triton', 'cpu') and np.isfinite(m.embedding_).all() and np.isfinite(Y).all()


def test_no_library_no_harm(monkeypatch):
    """Where the library cannot load, a fit runs on another engine, without a warning."""
    def none():
        raise RuntimeError('none here')
    monkeypatch.setattr(_cuda, '_state', {}); monkeypatch.setattr(_cuda, '_library', none)
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        m = AnchorMap().fit(_data())
    assert 'none here' in _cuda.problem() and m.info_['engine'] in ('triton', 'cpu') and np.isfinite(m.embedding_).all()


NO_CODE = 'this build has no GPU code for'


def _another_gpu(path):
    """The library as a GPU of a generation it was not built for sees it: every piece of machine code is labelled for another one."""
    code = bytearray(open(_cuda._library(), 'rb').read()); found = 0
    at = code.find(b'\x50\xed\x55\xba')                                     # the container of the GPU code
    while at >= 0:
        head, = struct.unpack_from('<H', code, at + 6); size, = struct.unpack_from('<Q', code, at + 8); p, end = at + head, at + head + size
        while p < end:
            kind, _, skip, length = struct.unpack_from('<HHIQ', code, p)
            assert kind == 2                                              # machine code; 1 would be PTX, which this package does not carry
            assert struct.unpack_from('<I', code, p + 28)[0] in (75, 80, 86, 89, 90, 120)
            struct.pack_into('<I', code, p + 28, 52); found += 1; p += skip + length
        at = code.find(b'\x50\xed\x55\xba', end)
    assert found == 6
    open(path, 'wb').write(code)


@pytest.mark.skipif(not (sys.platform == 'linux' and platform.machine() == 'x86_64'), reason='Linux on x86-64 only')
def test_the_library_holds_machine_code_of_six_generations_and_no_ptx(tmp_path):
    _another_gpu(str(tmp_path / 'library.so'))


@LIB
def test_a_gpu_without_code_in_the_library(tmp_path):
    """In a new process, with the driver's own answer: the PyTorch engine where there is one, else the CPU, or a message for device='cuda'."""
    path = str(tmp_path / 'library.so'); _another_gpu(path)
    code = ("import sys, warnings\nif {alone}:\n    for k in ('torch', 'triton'): sys.modules[k] = None\nimport numpy as np\nfrom anchormap import AnchorMap, _cuda\n"
            "_cuda._library = lambda: {path!r}\nwarnings.simplefilter('error', RuntimeWarning)\nX = np.random.default_rng(0).normal(size=(500, 9))\n"
            "m = AnchorMap().fit(X); assert np.isfinite(m.embedding_).all() and np.isfinite(m.transform(X[:5] + 0.1)).all()\nprint(m.info_['engine'], '|', _cuda.problem())\n"
            "try:\n    print(AnchorMap(device='cuda').fit(X).info_['engine'])\nexcept RuntimeError as exc:\n    print(exc)")
    r = _python(code.format(alone=True, path=path)); engine, message = r.stdout.splitlines()
    assert engine.startswith('cpu |') and NO_CODE in engine and 'needs PyTorch' in message and NO_CODE in message, r.stderr
    if _cuda_available():
        r = _python(code.format(alone=False, path=path)); engine, other = r.stdout.splitlines()
        assert engine.startswith('triton |') and NO_CODE in engine and other == 'triton', r.stderr


@pytest.mark.parametrize('pytorch', [True, False])
def test_a_gpu_without_code_needs_no_gpu_to_test(pytorch, monkeypatch):
    """The same routing with the library's answer given by hand, so that it is tested everywhere."""
    from anchormap import _api
    monkeypatch.setattr(_cuda, 'problem', lambda: f'RuntimeError: {NO_CODE} this GPU'); monkeypatch.setattr(_api, '_gpu_problem', lambda: None if pytorch else 'absent')
    assert not AnchorMap()._library(_data())
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        assert AnchorMap()._device() == ('cuda' if pytorch else 'cpu')
    if pytorch:
        assert AnchorMap(device='cuda')._device() == 'cuda'
    else:
        assert AnchorMap().fit(_data()).info_['engine'] == 'cpu'
        with pytest.raises(RuntimeError, match=f'needs PyTorch.*{NO_CODE}'):
            AnchorMap(device='cuda').fit(_data())


# ---- on the GPU

@LIB
@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('n', [16, 40, 100, 1500, 6000, 21000])
def test_fit(n, dim):
    X = _data(n, 30); m = AnchorMap(n_components=dim).fit(X)
    assert m.device_ == 'cuda' and m.info_['engine'] == 'cuda' and m.embedding_.shape == (n, dim) and m.embedding_.dtype == np.float32
    assert np.isfinite(m.embedding_).all() and m.n_features_in_ == 30 and m.info_['distinct'] == n
    assert {'intrinsic_dim', 'seconds', 'late_exaggeration', 'sheet', 'geodesic_weight'} <= set(m.info_) and m.info_['intrinsic_dim'] > 1


@LIB
@pytest.mark.parametrize('dim', [2, 3])
def test_verbose(dim, capsys):
    m = AnchorMap(n_components=dim, verbose=True).fit(_data()); text = capsys.readouterr().err
    assert set(m.info_) == {'intrinsic_dim', 'fit_geodesic', 'sheet', 'late_exaggeration', 'geodesic_weight', 'distinct', 'engine', 'seconds'} | ({'teleported'} if dim == 2 else set())
    assert m.info_['engine'] == 'cuda' and 'main loop' in text and not any(isinstance(v, (dict, np.ndarray)) for v in m.info_.values())


@BOTH
@pytest.mark.parametrize('setting', CASES, ids=str)
def test_other_settings_run_on_the_other_engine(setting):
    m = AnchorMap(device='cuda', **setting).fit(_data())
    assert m.info_['engine'] == 'triton' and np.isfinite(m.embedding_).all()


@BOTH
@pytest.mark.parametrize('dim', [2, 3])
def test_wide_input_runs_on_the_other_engine(dim):
    m = AnchorMap(device='cuda', n_components=dim).fit(np.random.default_rng(0).normal(size=(80, 16385)).astype(np.float32))
    assert m.info_['engine'] == 'triton' and np.isfinite(m.embedding_).all()


@BOTH
@pytest.mark.parametrize('dim', [2, 3])
def test_a_failure_moves_the_fit_to_the_other_engine(dim, monkeypatch):
    from anchormap._cuda import _fit, _fit3, _place, _place3
    _fit, Placer = (_fit, _place.Placer) if dim == 2 else (_fit3, _place3.Placer3)
    X = _data()

    def broken(*a, **k):
        raise RuntimeError('CUDA driver error')
    with monkeypatch.context() as m:
        m.setattr(_fit, 'fit', broken)
        with pytest.warns(RuntimeWarning, match='CUDA driver error'):
            assert AnchorMap(n_components=dim).fit(X).info_['engine'] == 'triton'
    real = _fit.fit

    def bad(*a, **k):
        Y = real(*a, **k); Y[3] = np.nan
        return Y
    with monkeypatch.context() as m:
        m.setattr(_fit, 'fit', bad)
        with pytest.warns(RuntimeWarning, match='not finite'):
            assert np.isfinite(AnchorMap(n_components=dim).fit(X).embedding_).all()
    model = AnchorMap(n_components=dim).fit(X); want = model.transform(X[:5] + 0.1); model._cache = {}
    with monkeypatch.context() as m:
        m.setattr(Placer, '__call__', broken)
        with pytest.warns(RuntimeWarning, match='CUDA driver error'):
            assert np.allclose(model.transform(X[:5] + 0.1), want, atol=0.02 * model.embedding_.std())


@LIB
def test_does_not_need_the_other_engine(monkeypatch):
    """A PyTorch engine that cannot start does not concern a default fit, and the CPU takes what the library does not do."""
    from anchormap import _api
    monkeypatch.setattr(_api, '_gpu_problem', lambda: 'broken')
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        assert AnchorMap().fit(_data()).info_['engine'] == 'cuda' and AnchorMap(device='cuda').fit(_data()).info_['engine'] == 'cuda'
    with pytest.warns(RuntimeWarning, match='runs on the CPU'):
        assert AnchorMap(preset='local').fit(_data()).info_['engine'] == 'cpu'


@BOTH
def test_follows_pytorch_to_another_gpu(monkeypatch):
    import torch
    torch.zeros(1, device='cuda')
    assert _cuda.problem() is None
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 1)
    assert 'another GPU' in _cuda.problem()


BAD = {'nan': lambda X: np.where(np.arange(len(X))[:, None] == 3, np.nan, X), 'inf': lambda X: np.where(np.arange(len(X))[:, None] == 3, np.inf, X),
       'float64 inf': lambda X: np.where(np.arange(len(X))[:, None] == 3, np.inf, X.astype(np.float64)), 'few rows': lambda X: X[:10],
       'one dimension': lambda X: X[:, 0], 'three dimensions': lambda X: X[None], 'no features': lambda X: X[:, :0], 'identical': lambda X: np.ones((50, 4)),
       'identical float32': lambda X: np.ones((50, 4), np.float32), 'text': lambda X: [['a', 'b']] * 20, 'ragged': lambda X: [[1.0], [2.0, 3.0]] * 20,
       'none': lambda X: None}


@BOTH
@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('case', list(BAD) + ['sparse'])
def test_bad_input_raises_the_same_error(case, dim, monkeypatch):
    if case == 'sparse':
        from scipy.sparse import csr_matrix
        X = csr_matrix(_data())
    else:
        X = BAD[case](_data())

    def error():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                AnchorMap(device='cuda', n_components=dim).fit(X)
            except Exception as exc:
                return type(exc), str(exc)
    mine = error(); _other_engine(monkeypatch)
    assert mine is not None and mine == error()


@LIB
@pytest.mark.parametrize('dim', [2, 3])
def test_awkward_input(dim):
    X = _data(200)
    for Z in (X.tolist(), X.astype(np.float64) + 1e8, (X * 100).astype(np.int64), X[:, ::-1], np.asfortranarray(X), X * 1e-30, X.astype(np.float64) * 1e30,
              np.repeat(X, 3, 0), np.concatenate([X, np.zeros((200, 3), np.float32)], 1), X[:, :1], X.astype(np.complex64)):
        m = AnchorMap(n_components=dim).fit(Z)
        assert m.info_['engine'] == 'cuda' and np.isfinite(m.embedding_).all() and np.array_equal(m.transform(Z), m.embedding_)
    assert np.isfinite(AnchorMap(n_components=dim).fit(X > 0).embedding_).all()          # few distinct rows: equal rows stay apart, as on the other engines
    ro = X.copy(); ro.setflags(write=False)
    assert AnchorMap(n_components=dim).fit(ro).info_['engine'] == 'cuda'
    for seed in (None, -1, 2**32 + 1, 2**63):
        assert np.isfinite(AnchorMap(random_state=seed, n_components=dim).fit_transform(X)).all()


@BOTH
@pytest.mark.parametrize('dim', [2, 3])
def test_a_full_gpu_raises_the_same_error(dim, monkeypatch):
    import torch
    X = _data(20000, 60); torch.cuda.empty_cache()

    def error():
        hold = torch.empty(max(0, torch.cuda.mem_get_info()[0] - (100 << 20)), dtype=torch.uint8, device='cuda')
        try:
            AnchorMap(device='cuda', n_components=dim).fit(X)
        except Exception as exc:
            return type(exc)
        finally:
            del hold; torch.cuda.empty_cache()
    _cuda._fit.L().am_free_all()
    mine = error(); assert mine is torch.cuda.OutOfMemoryError
    m = AnchorMap(device='cuda', n_components=dim).fit(X); assert m.info_['engine'] == 'cuda' and np.isfinite(m.embedding_).all()       # and works again
    _other_engine(monkeypatch); _cuda._fit.L().am_free_all()
    assert mine is error()


@BOTH
def test_takes_memory_pytorch_holds_but_does_not_use():
    import torch
    _cuda._fit.L().am_free_all(); torch.cuda.empty_cache()
    a = torch.empty(max(1, torch.cuda.mem_get_info()[0] - (60 << 20)), dtype=torch.uint8, device='cuda'); del a
    m = AnchorMap(device='cuda').fit(_data(20000, 60))
    assert m.info_['engine'] == 'cuda'
    torch.cuda.empty_cache()


@LIB
def test_gives_memory_back():
    AnchorMap().fit(_data(30000, 100))
    assert _cuda._lib.lib().am_mem(0) <= _cuda.KEEP + (64 << 20)


@LIB
@pytest.mark.parametrize('dim', [2, 3])
def test_the_model_does_not_share_the_callers_array(dim):
    X = _data(); new = X[:7] + 0.1; m = AnchorMap(n_components=dim).fit(X); before = m.transform(new)
    m._cache = {}; X[:] = 0
    assert np.array_equal(m.transform(new), before)


# ---- transform

def _apart(a, b, m):
    return float(np.quantile(np.abs(a - b).max(1), 0.95) / m.embedding_.std())


@BOTH
@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('fitted_by', ['cuda', 'triton'])
@pytest.mark.parametrize('n, d', [(16, 4), (40, 4), (100, 8), (1500, 20), (9000, 40), (3000, 400), (120, 500)])
def test_both_engines_place_rows_alike(fitted_by, n, d, dim, monkeypatch):
    X = _data(n, d); new = _data(200, d, seed=0)[:60] + 0.05
    with monkeypatch.context() as c:
        if fitted_by == 'triton':
            _other_engine(c)
        m = AnchorMap(device='cuda', n_components=dim).fit(X)
    assert m.info_['engine'] == fitted_by
    a, va = m.transform(new, return_novelty=True); assert 'cuda' in m._cache and np.array_equal(m.transform(X), m.embedding_)
    m = pickle.loads(pickle.dumps(m)); m._cache = {}; _other_engine(monkeypatch)
    b, vb = m.transform(new, return_novelty=True); assert 'cuda' not in m._cache and np.array_equal(m.transform(X), m.embedding_)
    assert _apart(a, b, m) < 0.01 and np.allclose(va, vb, rtol=1e-3)
    m.device_ = 'cpu'; m._cache = {}
    c, vc = m.transform(new, return_novelty=True)
    assert _apart(a, c, m) < 0.02 and np.allclose(va, vc, rtol=1e-3)


@BOTH
@pytest.mark.parametrize('setting', [dict(preset='local'), dict(polish=False), dict(n_neighbors=20, perplexity=7), dict(n_neighbors=7, perplexity=2.0, local_neighbors=5),
                                     dict(late_exaggeration=2.0), dict(n_neighbors=260, perplexity=80), dict(n_components=3, global_weight=6.0), dict(n_components=3, n_neighbors=20, perplexity=7),
                                     dict(n_components=3, n_neighbors=260, perplexity=80)], ids=str)
def test_models_with_other_settings(setting, monkeypatch):
    X = _data(1500, 20); new = X[:60] + 0.05
    m = AnchorMap(device='cuda', **setting).fit(X); a = m.transform(new)
    assert ('cuda' in m._cache) == (setting.get('n_neighbors', 0) <= 240)
    m._cache = {}; _other_engine(monkeypatch)
    assert _apart(a, m.transform(new), m) < 0.01


@LIB
@pytest.mark.parametrize('dim', [2, 3])
def test_models_of_0_4_0_place_rows(dim):
    """Their fitted state has no rank step, no centring and no rescaling."""
    X = _data(800, 20); m = AnchorMap(n_components=dim).fit(X); new = X[:40] + 0.05
    for k in ('rank', 'early', 'centre', 'scale_in'):
        m._ref.pop(k)
    m = pickle.loads(pickle.dumps(m)); Y = m.transform(new)
    assert np.isfinite(Y).all() and np.array_equal(m.transform(X), m.embedding_)


@LIB
@pytest.mark.parametrize('setting', [dict(s, n_components=d) for d in (2, 3) for s in TAKEN], ids=str)
def test_fits_with_changed_settings(setting):
    X = _data(1500, 20); m = AnchorMap(device='cuda', **setting).fit(X); Y = m.embedding_
    assert m.info_['engine'] == 'cuda' and np.isfinite(Y).all() and Y.shape == (1500, setting['n_components'])
    ref = m._ref; assert ref['k'] == setting.get('n_neighbors', 90) and bool(ref['polish']) == (setting['n_components'] == 2 and setting.get('polish', True))
    new = m.transform(X[:40] + 0.05); assert np.isfinite(new).all() and np.array_equal(m.transform(X), Y)
    near = np.argsort(((Y[:, None] - Y[None]) ** 2).sum(2), 1)[:, 1:11]; far = ((X[:, None] - X[None]) ** 2).sum(2)
    assert np.median(np.take_along_axis(far, near, 1)) < 0.5 * np.median(far)           # neighbours on the map are close in the data


@LIB
@pytest.mark.parametrize('dim', [2, 3])
def test_resolved_settings_match_the_other_engine(dim):
    from anchormap._cuda import _fit, _fit3
    for n in (300, 9000, 50_000, 600_000):
        for s in TAKEN:
            m = AnchorMap(n_components=dim, **s); pub = m.resolved_params(); want = dict(_params.fit_to_n(_params.internal(pub, 'cuda'), n), dim=dim)
            if dim == 2:
                want = _params.adapt_to_n(want, n, m._fixed())
            got = (_fit if dim == 2 else _fit3).settings(n, 0, {k: v for k, v in pub.items() if k != 'random_state'}, m._fixed())
            for k in ('perplexity', 'n_neighbors', 'local_neighbors', 'local_mix', 'aff_top', 'lr_div', 'early_iters', 'n_iter', 'schedule', 'teleport_at', 'global_weight',
                      'cluster_weight', 'n_centers', 'early_exaggeration', 'late_exaggeration', 'polish', 'polish_fine', 'rank'):
                assert got.get(k) == want.get(k), (n, s, k)


# ---- processes and threads

@LIB
def test_two_fits_at_once():
    out = {}

    def work(i):
        out[i] = AnchorMap(random_state=i, n_components=2 + i % 2).fit_transform(_data(3000, 20))
    t = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    [a.start() for a in t]; [a.join() for a in t]
    assert len(out) == 4 and all(np.isfinite(Y).all() and Y.std() > 1 for Y in out.values())


def _python(code):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in [os.path.dirname(os.path.dirname(_cuda.HERE)), os.environ.get('PYTHONPATH', '')] if p))
    return subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env, timeout=300)


@LIB
def test_runs_without_pytorch():
    r = _python("import sys\nfor k in ('torch', 'triton'): sys.modules[k] = None\n"
                "import numpy as np\nfrom anchormap import AnchorMap\nX = np.random.default_rng(0).normal(size=(500, 9))\n"
                "m = AnchorMap().fit(X); Y = m.transform(X[:5]); print(m.info_['engine'], m.device_)\n"
                "m = AnchorMap(n_components=3).fit(X); Y = m.transform(X[:5]); print(m.info_['engine'], m.device_, Y.shape[1], AnchorMap(n_neighbors=20, perplexity=7).fit(X).info_['engine'], AnchorMap(preset='local').fit(X).device_)")
    assert r.stdout.split() == ['cuda', 'cuda', 'cuda', 'cuda', '3', 'cuda', 'cpu'], r.stderr


@LIB
def test_does_not_import_pytorch():
    r = _python("import sys, numpy as np\nfrom anchormap import AnchorMap\nX = np.random.default_rng(0).normal(size=(500, 9))\n"
                "m = AnchorMap().fit(X); m.transform(X[:5]); m = AnchorMap(n_components=3).fit(X); m.transform(X[:5]); print(m.info_['engine'], 'torch' in sys.modules)")
    assert r.stdout.split() == ['cuda', 'False'], r.stderr


@LIB
def test_a_forked_process_does_not_use_it():
    r = _python("import os, numpy as np\nfrom anchormap import AnchorMap, _cuda\nX = np.random.default_rng(0).normal(size=(200, 9))\nAnchorMap().fit(X)\n"
                "pid = os.fork()\nif pid == 0:\n    os._exit(0 if 'forked' in str(_cuda.problem()) else 1)\nprint(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))")
    assert r.stdout.split() == ['0'], r.stderr


@LIB
def test_2d_and_3d_fits_in_turn():
    """One process, both kinds of map, both kinds of transform, and models kept while others are fitted."""
    X = _data(2500, 20); new = X[:30] + 0.05; kept = []
    for i in range(6):
        m = AnchorMap(n_components=2 + i % 2, random_state=i).fit(X); kept.append((m, m.transform(new)))
        assert m.info_['engine'] == 'cuda' and m.embedding_.shape[1] == 2 + i % 2
    for m, before in kept:
        assert np.array_equal(m.transform(new), before)


@pytest.mark.parametrize('dim', [2, 3])
def test_switched_off(dim, monkeypatch):
    _other_engine(monkeypatch); m = AnchorMap(n_components=dim).fit(_data())
    assert m.info_['engine'] in ('triton', 'cpu') and 'switched off' in _cuda.problem()
    m.transform(_data()[:5] + 0.1); assert 'cuda' not in m._cache


def test_rank_tables():
    """The library holds at most 40 disc sizes and 192 candidates per point."""
    for n in (64, 300, 100_000):
        a, b = _rank_sizes.levels(min(120, n - 1), n)
        assert len(a.discs) <= 40 and _rank_sizes.candidates(a, b, n) <= 192


@BOTH
@pytest.mark.parametrize('dim', [2, 3])
def test_more_than_a_million_rows(dim):
    import torch
    if torch.cuda.mem_get_info()[0] < 5 << 30:
        pytest.skip('needs 5 GB of free GPU memory')
    g = np.random.default_rng(0); label = g.integers(0, 20, 1_050_000)
    X = (g.normal(size=(20, 8)) * 6)[label] + g.standard_normal((len(label), 8)); X = X.astype(np.float32)
    m = AnchorMap(device='cuda', n_components=dim, random_state=0).fit(X); Y = m.embedding_
    assert m.info_['engine'] == 'cuda' and Y.shape == (len(X), dim) and np.isfinite(Y).all()
    pick = g.choice(len(X), 200, replace=False)
    near = np.stack([np.argpartition(((Y - Y[i]) ** 2).sum(1), 16)[:16] for i in pick])
    assert (label[near] == label[pick][:, None]).mean() > 0.95
