"""Scatter-plot gallery for the artifact: runs/gallery/<data>_<method>.png (+ metrics.json).

Saved seed-0 embeddings (runs/<data>_<method>.npy), coloured by label; transparent background so the page's
theme shows through. Each map is rotated to its principal axes (layout orientation carries no meaning).
    ./run.sh python bench/gallery.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, 'runs')
OUT = os.path.join(RUNS, 'gallery')
METHODS = [('anchor-l-X_MS1L4', 'Anchor'), ('tsne', 't-SNE'), ('umap', 'UMAP'), ('pacmap', 'PaCMAP'),
           ('localmap', 'LocalMAP'), ('pca', 'PCA')]
DATA = ['mnist', 'fmnist', 'cifar10', 'emnist', 'coil20', 'mammoth', 'pbmc3k', 'news20', 'hierarchy', 'tree',
        'swissroll', 'olivetti']
DATA = sys.argv[1:] or DATA


def colours(y):
    import matplotlib
    u, inv = np.unique(y, return_inverse=True)
    k = len(u)
    if k <= 10:
        pal = np.array(matplotlib.colormaps['tab10'].colors)[:k]
    elif k <= 20:
        pal = np.array(matplotlib.colormaps['tab20'].colors)[:k]
    else:                                      # many classes: hues spread round the wheel, shuffled
        pal = matplotlib.colormaps['hsv'](np.linspace(0, 1, k, endpoint=False))[:, :3]
        pal = pal[np.random.default_rng(1).permutation(k)] * 0.85
    return pal[inv]


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(OUT, exist_ok=True)
    r4 = pd.read_csv(os.path.join(RUNS, 'results4.csv'))
    lf = pd.read_csv(os.path.join(RUNS, 'lcmc_full.csv')).groupby(['data', 'method']).lcmc_full.last()
    meta = {}
    for d in DATA:
        X, y = load(d)
        n = len(X)
        if y is None:
            from sklearn.decomposition import PCA
            c = matplotlib.colormaps['viridis'](((lambda v: (v - v.min()) / (np.ptp(v) + 1e-12))(PCA(1).fit_transform(np.asarray(X, np.float32))[:, 0])))[:, :3]
        else:
            c = colours(np.asarray(y))
        order = np.random.default_rng(0).permutation(n)
        s = float(np.clip(6000 / n, 0.15, 6))
        meta[d] = {'n': int(n), 'dim': int(X.shape[1]), 'classes': int(len(np.unique(y))) if y is not None else 0, 'maps': {}}
        for m, name in METHODS:
            p = os.path.join(RUNS, f'{d}_{m}.npy')
            if not os.path.exists(p):
                continue
            Y = np.load(p).astype(np.float64)
            Y = Y - Y.mean(0)
            _, _, vt = np.linalg.svd(Y, full_matrices=False)
            Y = Y @ vt.T
            fig = plt.figure(figsize=(3.6, 3.6), dpi=100)
            ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
            ax.scatter(Y[order, 0], Y[order, 1], c=c[order], s=s, linewidths=0, rasterized=True)
            lo, hi = np.percentile(Y, [0.2, 99.8], axis=0)
            pad = (hi - lo) * 0.04
            ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
            ax.set_aspect('equal', adjustable='datalim'); ax.axis('off')
            fig.savefig(os.path.join(OUT, f'{d}_{name}.png'), transparent=True)
            plt.close(fig)
            row = r4[(r4.data == d) & (r4.method == m) & (r4.seed == 0)].tail(1)
            g = lambda k: (None if row.empty or pd.isna(row[k].iloc[0]) else round(float(row[k].iloc[0]), 3))
            meta[d]['maps'][name] = {'recall': g('knn_recall'), 'trust': g('trust'), 'spearman': g('spearman'),
                                     'demap': g('demap'), 'seconds': g('seconds'),
                                     'lcmc_full': (round(float(lf[(d, m)]), 3) if (d, m) in lf.index else None)}
        print(d, flush=True)
    with open(os.path.join(OUT, 'metrics.json'), 'w') as f:
        json.dump(meta, f)


if __name__ == '__main__':
    main()
