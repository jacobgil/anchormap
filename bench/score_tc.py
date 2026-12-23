"""Trustworthiness and continuity (k = 10, Venna & Kaski 2001) of saved maps, on the same fixed 10k-point subsamples
as bench/score_final.py (two subsamples, averaged, when n > 10k). Reads <runs>/<data>_<method>.npy, appends to
<runs>/tc_scores.csv (data, method, trust, cont); rows already there are skipped.

    python bench/score_tc.py METHOD [METHOD ...]        (or TC_METHODS="m1 m2"; datasets: bench/datasets180.txt)
    BENCH_RUNS=/path/to/runs  sets the folder of maps and scores (default: runs/ next to bench/).
"""
import os, sys
import numpy as np, pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from data import load
from score_final import ranks_of, DEV, RUNS
METHODS = sys.argv[1:] or os.environ.get('TC_METHODS', '').split()
if not METHODS:
    sys.exit(__doc__)
OUT = os.path.join(RUNS, 'tc_scores.csv')
DATA = open(os.path.join(HERE, 'datasets180.txt')).read().split()
done = set(map(tuple, pd.read_csv(OUT)[['data', 'method']].values)) if os.path.exists(OUT) else set()
if not os.path.exists(OUT):
    open(OUT, 'w').write('data,method,trust,cont\n')


def tw(d_other, nn, k=10):
    """1 - normalised rank penalty of the k neighbours in `nn` under the distances d_other (trust or continuity)."""
    n = d_other.shape[0]
    pen = (ranks_of(d_other, nn) - k).clamp_min(0).sum().double()
    return float(1 - 2.0 / (n * k * (2 * n - 3 * k - 1)) * pen)


for d in DATA:
    todo = [m for m in METHODS if (d, m) not in done and os.path.exists(os.path.join(RUNS, f'{d}_{m}.npy'))]
    if not todo:
        continue
    Xn, _ = load(d)
    X = torch.as_tensor(np.asarray(Xn, np.float32), device=DEV); n = len(X)
    rows = []
    with torch.no_grad():
        idxs = [np.random.default_rng(s).choice(n, min(10000, n), replace=False) for s in ((0, 1) if n > 10000 else (0,))]
        for m in todo:
            Y = torch.as_tensor(np.load(os.path.join(RUNS, f'{d}_{m}.npy')).astype(np.float32), device=DEV)
            t, c = [], []
            for idx in idxs:
                it = torch.as_tensor(idx, device=DEV)
                x = X[it]; dh = torch.cdist(x, x); dh.fill_diagonal_(float('inf'))
                y = Y[it]; dl = torch.cdist(y, y); dl.fill_diagonal_(float('inf'))
                nn_h = dh.topk(10, largest=False).indices; nn_l = dl.topk(10, largest=False).indices
                t.append(tw(dh, nn_l)); c.append(tw(dl, nn_h))
                del dh, dl
            rows.append(f'{d},{m},{np.mean(t):.5f},{np.mean(c):.5f}')
    open(OUT, 'a').write('\n'.join(rows) + '\n')
    print(d, len(rows), flush=True)
