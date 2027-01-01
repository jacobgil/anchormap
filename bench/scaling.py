# Scaling table (README and project page): Gaussian mixture in 50-D (20 components), release package defaults.
# Usage: python bench/scaling.py cuda|cpu 100000 300000 1000000 (DIM=3 in the environment: 3-D maps). One small warm-up fit, then one timed fit per size. GPU memory: bench/gpu_memory.py.
import sys, time, numpy as np
import os; sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anchormap import AnchorMap

dev = sys.argv[1]; dim = int(os.environ.get('DIM', 2))
rng = np.random.default_rng(0)
C = rng.normal(0, 6, (20, 50)).astype(np.float32)
def data(n):
    lab = rng.integers(0, 20, n); return (C[lab] + rng.normal(0, 1, (n, 50))).astype(np.float32)
AnchorMap(device=dev, random_state=0, n_components=dim).fit_transform(data(3000))
for n in map(int, sys.argv[2:]):
    X = data(n)
    t = time.perf_counter(); AnchorMap(device=dev, random_state=0, n_components=dim).fit_transform(X); s = time.perf_counter() - t
    print(f'{dev} {n} {s:.1f} s', flush=True)
