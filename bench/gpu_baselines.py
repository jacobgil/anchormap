"""GPU baselines: embed and time only (runs/<data>_<method>.npy + runs/gpu_baselines.json); scoring happens in the main
image through bench/run.py --methods pre:<method> (same metrics as every other method).

    cuML (RAPIDS, isolated venv with its own NumPy 2):   ./run.sh /work/.cumlvenv/bin/python bench/gpu_baselines.py cuml d1 d2 ...
    TorchDR (embedding venv, image torch):               ./run.sh /work/.embedvenv/bin/python bench/gpu_baselines.py torchdr d1 ...

Library defaults, as for the CPU baselines (UMAP 15 neighbours / min_dist 0.1, t-SNE perplexity 30); input = the raw
data as loaded (float32). Time = fit_transform wall time after a warm-up run (CUDA context, kernel JIT), synchronised.
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, 'runs')
OUT = os.path.join(RUNS, 'gpu_baselines.json')


def load(d):
    z = np.load(os.path.join(ROOT, 'data', f'{d}.npz'))
    return np.ascontiguousarray(z['X'], dtype=np.float32)


def methods(kind):
    if kind == 'cuml':
        import cupy as cp
        from cuml.manifold import TSNE, UMAP

        def run(f):
            def g(X):
                cp.cuda.Device().synchronize(); t = time.perf_counter()
                Y = f(X); cp.cuda.Device().synchronize()
                return np.asarray(Y.get() if hasattr(Y, 'get') else Y, np.float32), time.perf_counter() - t
            return g
        return {'cuml_umap': run(lambda X: UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(X)),
                'cuml_tsne': run(lambda X: TSNE(n_components=2, perplexity=30.0, method='fft', random_state=0).fit_transform(X))}
    if kind == 'torchdr':
        import torch
        import torchdr

        def run(cls, **kw):
            def g(X):
                torch.cuda.synchronize(); t = time.perf_counter()
                Y = cls(n_components=2, device='cuda', random_state=0, **kw).fit_transform(torch.as_tensor(X))
                torch.cuda.synchronize()
                Y = Y.detach().cpu().numpy() if hasattr(Y, 'detach') else np.asarray(Y)
                return np.asarray(Y, np.float32), time.perf_counter() - t
            return g
        out = {'torchdr_umap': run(torchdr.UMAP, n_neighbors=15, backend='faiss')}
        if hasattr(torchdr, 'TSNE') and os.environ.get('TORCHDR_TSNE', '0') == '1':   # dense O(n^2): OOM at 60k; not in the tables
            out['torchdr_tsne'] = run(torchdr.TSNE, perplexity=30, backend='faiss')
        return out
    raise ValueError(kind)


def main():
    kind, data = sys.argv[1], sys.argv[2:]
    ms = methods(kind)
    warm = np.random.default_rng(0).random((3000, 50)).astype(np.float32)
    for f in ms.values():
        try:
            f(warm)
        except Exception as e:
            print('warm-up failed', repr(e)[:300], flush=True)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for d in data:
        X = load(d)
        for name, f in ms.items():
            key = f'{d}/{name}'
            if key in res:
                continue
            try:
                Y, sec = f(X)
                if not np.isfinite(Y).all():
                    raise ValueError('non-finite embedding')
            except Exception as e:
                print('FAILED', d, name, repr(e)[:300], flush=True)
                continue
            np.save(os.path.join(RUNS, f'{d}_{name}.npy'), Y)
            res[key] = round(sec, 3)
            tmp = OUT + '.tmp'
            json.dump(res, open(tmp, 'w'), indent=0); os.replace(tmp, OUT)
            print(d, name, round(sec, 2), flush=True)


if __name__ == '__main__':
    main()
