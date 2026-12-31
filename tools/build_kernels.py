"""Builds the precompiled GPU kernels of the package (anchormap/_kernels, see anchormap/_kernel_pack.py) from its own sources.

    python tools/build_kernels.py [--arch 75,80,86,89,90,120]

Fits synthetic data of many shapes on the GPU of this machine to learn which kernels, with which argument types and constants, the
engine asks for. Triton then compiles each of them for every architecture named; only the architecture of this machine can be tried
out here. Run it again after any change to a kernel: a kernel whose source changed no longer matches the pack and is compiled on first
use as if there were no pack (tests_pkg/test_kernel_pack.py finds that)."""
import argparse
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault('TRITON_CACHE_DIR', tempfile.mkdtemp())
os.environ['ANCHORMAP_CUDA_LIBRARY'] = '0'          # default fits of the PyTorch engine, whose kernels are recorded here

import numpy as np                                                                                        # noqa: E402
import torch                                                                                              # noqa: E402

from anchormap import AnchorMap, _kernel_pack as pack                                                     # noqa: E402


def shapes(rng):
    """(rows, columns) of the fits: every size class of the engine, sizes and widths with and without factors of 16 (Triton makes a
    separate kernel for whole numbers that are multiples of 16)."""
    out = [(n, d) for n in (40, 100, 150, 257, 400, 640, 1000, 2000, 3001, 4500, 6000, 8001, 10500, 11500, 14000, 16001, 20000, 24000, 33000, 45001, 70000)
           for d in (5, 48)]
    out += [(n, d) for n in (300, 1600, 5001, 13000, 25001) for d in (2, 3, 16, 100, 256, 300, 700, 1024)]
    out += [(int(np.exp(rng.uniform(np.log(200), np.log(30000)))), int(np.exp(rng.uniform(np.log(4), np.log(800))))) for _ in range(60)]
    return out


def data(kind, n, d, rng):
    if kind == 'groups':
        return rng.normal(scale=4, size=(12, d))[rng.integers(0, 12, n)] + rng.normal(size=(n, d))
    t = rng.uniform(1.5, 14, n); s = np.stack([t * np.cos(t), 10 * rng.random(n), t * np.sin(t)], 1)       # a rolled-up sheet
    return (s @ np.linalg.qr(rng.normal(size=(max(d, 3), 3)))[0].T)[:, :max(d, 3)]


def record():
    """All (source, options) the engine compiles for the synthetic fits."""
    seen = {}; compiled = pack._find

    def find(src, target, options):
        seen.setdefault(pack.kernel_key(src, options), (src, dict(options)))
        return None
    pack._find = find; rng = np.random.default_rng(0)
    try:
        for i, (n, d) in enumerate(shapes(rng)):
            for kind in ('groups', 'sheet'):
                X = data(kind, n, d, rng).astype(np.float32)
                m = AnchorMap(device='cuda', random_state=i).fit(X); m.transform(X[:50] + 0.01)
                if i % 8 == 0 and n <= 40000:
                    m = AnchorMap(device='cuda', n_components=3).fit(X); m.transform(X[:50] + 0.01)
                    AnchorMap(device='cuda', preset='local').fit(X)
            torch.cuda.empty_cache()
            print(f'{n} x {d}: {len(seen)} kernels', flush=True)
    finally:
        pack._find = compiled
    return seen


def neutral(code):
    """The binary without the folders of the machine that built it: its debug line tables name them. Same length, so nothing moves."""
    import triton
    for folder in (os.path.join(ROOT, 'anchormap'), os.path.dirname(triton.__file__)):
        a = folder.encode(); code = code.replace(a, os.path.basename(a).rjust(len(a), b'/'))
    return code


def build(seen, arch):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import compile, make_backend
    target = GPUTarget('cuda', arch, 32); backend = make_backend(target); out = {}
    for src, options in seen.values():
        opts = backend.parse_options({k: options[k] for k in ('num_warps', 'debug')}).__dict__
        k = compile(src, target=target, options=opts)
        meta = {a: b for a, b in k.metadata._asdict().items() if a not in ('extern_libs', 'hash')}
        meta['target'] = dict(backend='cuda', arch=arch, warp_size=32)
        out[pack.kernel_key(src, opts)] = (meta, neutral(k.kernel))
    path = os.path.join(pack.FOLDER, pack.file_name(*pack.versions(), arch)); pack.write(path, out)
    print(f'{os.path.basename(path)}: {len(out)} kernels, {sum(len(c) for _, c in out.values()) / 1e6:.1f} MB, file {os.path.getsize(path) / 1e6:.2f} MB', flush=True)
    return out


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--arch', default='75,80,86,89,90,120')
    archs = [int(v) for v in a.parse_args().arch.split(',')]
    from triton.runtime import driver
    here = driver.active.get_current_target().arch; seen = record()
    for arch in archs:
        kernels = build(seen, arch)
        if arch == here:
            assert set(kernels) == set(seen), 'keys differ from what the engine asks for'
