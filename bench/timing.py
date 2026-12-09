"""Warm timing pass (fair comparison): per dataset and method, one warm-up run (JIT / kernel compilation, CUDA
context, caches) on the same data, then timed runs (min of R). Main environment methods; cuML / TorchDR run in their
own environments with --env cuml|torchdr (bench/gpu_baselines.py methods). Appends to runs/timing_warm.csv.
    ./run.sh python bench/timing.py main d1 d2 ...
    ./run.sh /work/.cumlvenv/bin/python bench/timing.py cuml d1 d2 ..."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'runs', 'timing_warm.csv')
env = sys.argv[1]; data = sys.argv[2:]
if env == 'main':
    from bench.run import run_method
    METHODS = os.environ.get('TMETHODS', 'anchormap anchormapcpu tsne umap pacmap localmap').split()
    def call(m, X):
        return run_method(m, X, {}, 0)
    def load(d):
        from bench.data import load as L
        return L(d)[0]
else:
    from bench.gpu_baselines import methods, load as gload
    M = methods(env)
    METHODS = list(M)
    def call(m, X):
        return M[m](X)
    load = gload
if not os.path.exists(OUT):
    open(OUT, 'w').write('data,n,d,method,seconds,runs\n')
for d in data:
    X = np.ascontiguousarray(load(d), np.float32)
    for m in METHODS:
        try:
            t = time.perf_counter(); call(m, X); first = time.perf_counter() - t
            R = 2 if first < 20 else 1
            ts = []
            for _ in range(R):
                t = time.perf_counter(); call(m, X); ts.append(time.perf_counter() - t)
            sec = min(ts)
        except Exception as e:
            print('FAILED', d, m, repr(e)[:200], flush=True); continue
        open(OUT, 'a').write(f'{d},{len(X)},{X.shape[1]},{m},{sec:.3f},{R}\n')
        print(d, m, f'{sec:.2f}s (first {first:.2f}s)', flush=True)
