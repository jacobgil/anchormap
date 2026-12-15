# Scaling table (README and project page): Gaussian mixture in 50-D (20 components), release package defaults.
# Usage: python bench/scaling.py cuda|cpu 100000 300000 1000000. One small warm-up fit, then one timed fit per size. Prints peak GPU memory.
import sys, time, numpy as np
import os; sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anchormap import AnchorMap

dev = sys.argv[1]
rng = np.random.default_rng(0)
C = rng.normal(0, 6, (20, 50)).astype(np.float32)
def data(n):
    lab = rng.integers(0, 20, n); return (C[lab] + rng.normal(0, 1, (n, 50))).astype(np.float32)
AnchorMap(device=dev, random_state=0).fit_transform(data(3000))
for n in map(int, sys.argv[2:]):
    X = data(n)
    if dev == 'cuda':
        import torch; torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter(); AnchorMap(device=dev, random_state=0).fit_transform(X); s = time.perf_counter() - t
    mem = f" peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if dev == 'cuda' else ''
    print(f'{dev} {n} {s:.1f} s{mem}', flush=True)
