"""A GPU that cannot be used (for example no C compiler for Triton) must not crash device='auto'."""
import warnings

import numpy as np
import pytest

from anchormap import AnchorMap, _api

X = np.random.default_rng(0).standard_normal((300, 8)).astype(np.float32)
BROKEN = 'RuntimeError: Failed to find C compiler.'


@pytest.fixture(autouse=True)
def pytorch_engine(monkeypatch):
    """What happens when the PyTorch / Triton engine is needed and cannot start; default fits would run on the CUDA library."""
    monkeypatch.setenv('ANCHORMAP_CUDA_LIBRARY', '0')


def test_auto_warns_and_uses_the_cpu(monkeypatch):
    monkeypatch.setattr(_api, '_gpu_problem', lambda: BROKEN)
    with pytest.warns(RuntimeWarning, match='C compiler'):
        model = AnchorMap(random_state=0).fit(X)
    assert model.device_ == 'cpu' and np.isfinite(model.embedding_).all()


def test_auto_is_silent_without_a_gpu(monkeypatch):
    monkeypatch.setattr(_api, '_gpu_problem', lambda: 'absent')
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        assert AnchorMap()._device() == 'cpu'


@pytest.mark.parametrize('problem, text', [(BROKEN, 'C compiler'), ('absent', 'needs PyTorch with CUDA')])
def test_cuda_says_what_is_missing(monkeypatch, problem, text):
    monkeypatch.setattr(_api, '_gpu_problem', lambda: problem)
    with pytest.raises(RuntimeError, match=text):
        AnchorMap(device='cuda')._device()


def test_auto_says_why_a_usable_gpu_is_not_used(monkeypatch):
    monkeypatch.setattr(_api, '_gpu_problem', lambda: 'absent')
    monkeypatch.setattr(_api._cuda, 'problem', lambda: None)
    with pytest.warns(RuntimeWarning, match='16,777,217 rows.*PyTorch with CUDA and Triton'):
        assert AnchorMap()._device(((1 << 24) + 1, 50)) == 'cpu'
    with pytest.warns(RuntimeWarning, match='16,385 columns'):
        assert AnchorMap()._device((1000, 16_385)) == 'cpu'
    with pytest.warns(RuntimeWarning, match='does not take global_weight=0.0'):
        assert AnchorMap(preset='local')._device((1000, 50)) == 'cpu'
    with pytest.raises(RuntimeError, match='16,777,217 rows'):
        AnchorMap(device='cuda')._device(((1 << 24) + 1, 50))
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        assert AnchorMap(device='cpu')._device(((1 << 24) + 1, 50)) == 'cpu'


def test_fit_passes_its_size_to_the_warning(monkeypatch):
    monkeypatch.setattr(_api, '_gpu_problem', lambda: 'absent')
    monkeypatch.setattr(_api._cuda, 'problem', lambda: None)
    monkeypatch.setattr(_api._cuda, 'MAX_ROWS', 200)
    with pytest.warns(RuntimeWarning, match='300 rows'):
        assert AnchorMap(random_state=0).fit(X).device_ == 'cpu'
