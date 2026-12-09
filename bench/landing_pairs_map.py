"""Adds each method's group means (all points, in the gallery's 0..4095 map frame, not clipped) to pairs.json."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench.data import load
from bench.landing_pairs_cfg import METHODS
OUT = 'runs/landing/why'
P = json.load(open(f'{OUT}/pairs.json'))
for d, ent in P.items():
    X, y = load(d)[:2]; n = len(X); _, inv = np.unique(np.asarray(y), return_inverse=True)
    sel = np.sort(np.random.default_rng(0).choice(n, min(4000, n), replace=False))   # as bench/landing_why.py
    ent['C'] = {}
    for name, m in METHODS:
        Y = np.load(f'runs/{d}_{m}.npy').astype(np.float64)
        lo = np.percentile(Y[sel], 0.5, 0); hi = np.percentile(Y[sel], 99.5, 0); c = (lo + hi) / 2; s = (hi - lo).max() * 1.08
        Z = ((Y - c) / s + 0.5) * 4095
        ent['C'][name] = np.round(np.stack([Z[inv == k].mean(0) for k in range(len(ent['names']))]), 1).tolist()
    print(d, flush=True)
json.dump(P, open(f'{OUT}/pairs.json', 'w'), separators=(',', ':'))
print('EXIT')
