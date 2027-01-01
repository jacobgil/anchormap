"""The background work of the first fit (_coldstart.py)."""
import threading
import time

import numpy as np
import pytest

from anchormap import AnchorMap
from anchormap._api import _cuda_available

pytestmark = pytest.mark.skipif(not _cuda_available(), reason='needs CUDA and Triton')
X = np.random.default_rng(0).normal(size=(400, 8)).astype(np.float32)


@pytest.fixture(autouse=True)
def pytorch_engine(monkeypatch):
    """These tests are about the PyTorch / Triton engine; default fits would run on the CUDA library."""
    monkeypatch.setenv('ANCHORMAP_CUDA_LIBRARY', '0')


@pytest.fixture
def fresh(monkeypatch):
    """The state of a new process."""
    from anchormap import _coldstart
    _coldstart.wait(); monkeypatch.setattr(_coldstart, '_threads', None)
    return _coldstart


def test_no_graph_is_recorded_while_the_threads_run(fresh, monkeypatch):
    import torch
    done, seen = threading.Event(), []
    monkeypatch.setattr(fresh, '_libraries', lambda: (time.sleep(3.0), done.set()))
    begin = torch.cuda.CUDAGraph.capture_begin
    monkeypatch.setattr(torch.cuda.CUDAGraph, 'capture_begin', lambda self, *a, **k: (seen.append(done.is_set()), begin(self, *a, **k))[1])
    AnchorMap(device='cuda').fit(X)
    assert seen and all(seen)


def test_a_failure_in_a_thread_is_ignored(fresh, monkeypatch):
    def fail():
        raise RuntimeError('library missing')
    monkeypatch.setattr(fresh, '_libraries', fail); monkeypatch.setattr(fresh, '_hash', fail)
    assert np.isfinite(AnchorMap(device='cuda').fit_transform(X)).all()


def test_the_library_calls_work_and_leave_the_random_state(fresh):
    import torch
    torch.manual_seed(5); a = torch.randn(3, device='cuda')
    torch.manual_seed(5); fresh._libraries(); fresh._hash()              # called directly: an error would show
    assert torch.equal(a, torch.randn(3, device='cuda'))


def test_threads_start_once(fresh):
    fresh.start(); first = fresh._threads; fresh.start()
    assert fresh._threads is first
    fresh.wait(); assert not any(t.is_alive() for t in first)
