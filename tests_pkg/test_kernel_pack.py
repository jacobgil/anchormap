"""The precompiled GPU kernels (_kernel_pack.py)."""
import glob
import json
import os
import re

import numpy as np
import pytest

from anchormap import AnchorMap, _kernel_pack as pack
from anchormap._api import _cuda_available

GPU = pytest.mark.skipif(not _cuda_available(), reason='needs CUDA and Triton')
FILES = glob.glob(os.path.join(pack.FOLDER, '*.bin'))
X = np.random.default_rng(0).normal(size=(700, 12)).astype(np.float32)


def test_files_hold_json_and_binaries_only(tmp_path):
    key = 'a' * 64; path = str(tmp_path / 'k.bin')
    pack.write(path, {key: ({'name': 'f', 'num_warps': 4}, b'\x7fELF123')})
    assert pack.read(path) == {key: ({'name': 'f', 'num_warps': 4}, b'\x7fELF123')}
    with open(path, 'r+b') as f:
        f.write(b'XXXX')
    with pytest.raises(ValueError):
        pack.read(path)


@pytest.mark.parametrize('path', FILES or [None], ids=lambda p: os.path.basename(p or 'none'))
def test_shipped_files_are_readable(path):
    if path is None:
        pytest.skip('no kernel files in this build')
    kernels = pack.read(path)
    assert len(kernels) > 50 and all(code[:4] == b'\x7fELF' and json.dumps(meta) for meta, code in kernels.values())
    assert not any(re.search(rb'/[A-Za-z][^\0]*/anchormap|/home/|site-packages', code) for _, code in kernels.values())  # no folders of the build
    assert all(str(meta['target']['arch']) in path and '/' not in json.dumps(meta) for meta, _ in kernels.values())


@pytest.fixture(autouse=True)
def pytorch_engine(monkeypatch):
    """These tests are about the PyTorch / Triton engine; default fits would run on the CUDA library."""
    monkeypatch.setenv('ANCHORMAP_CUDA_LIBRARY', '0')


@pytest.fixture
def recompile(monkeypatch, tmp_path):
    """Kernels are asked for again (as in a new process), with an empty Triton cache."""
    monkeypatch.setenv('TRITON_CACHE_DIR', str(tmp_path)); pack._folder.cache_clear()
    from anchormap import _gpu_kernels as K
    kernel = K._exact4_kernel
    getattr(kernel, 'fn', kernel).device_caches.clear()
    if hasattr(kernel, 'cache'):
        kernel.cache.clear()
    monkeypatch.setattr(pack, 'used', {'pack': 0, 'compiled': 0})
    yield tmp_path
    pack._folder.cache_clear()


@GPU
def test_a_broken_pack_is_ignored(recompile, monkeypatch):
    bad = recompile / 'kernels'; bad.mkdir()
    from triton.runtime import driver
    name = pack.file_name(*pack.versions(), driver.active.get_current_target().arch)
    (bad / name).write_bytes(b'AMK1 this is not a pack'); monkeypatch.setattr(pack, 'FOLDER', str(bad))
    assert np.isfinite(AnchorMap(device='cuda').fit_transform(X)).all()
    assert pack.used['pack'] == 0 and pack.used['compiled'] >= 1


@GPU
def test_other_versions_do_not_match(recompile, monkeypatch):
    monkeypatch.setattr(pack, 'versions', lambda: ('0.0.0', '0.0'))
    assert np.isfinite(AnchorMap(device='cuda').fit_transform(X)).all()
    assert pack.used['pack'] == 0 and pack.used['compiled'] >= 1


@GPU
def test_the_pack_holds_the_current_kernels(recompile):
    """Fails when a kernel was changed without running tools/build_kernels.py afterwards."""
    from triton.runtime import driver
    if not os.path.isfile(os.path.join(pack.FOLDER, pack.file_name(*pack.versions(), driver.active.get_current_target().arch))):
        pytest.skip('no kernels for this GPU and these versions')
    a = AnchorMap(device='cuda').fit_transform(X)
    assert np.isfinite(a).all() and pack.used == {'pack': pack.used['pack'], 'compiled': 0} and pack.used['pack'] >= 1
