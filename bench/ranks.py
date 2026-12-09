"""Mean rank of each candidate among (candidate + baselines), per dataset and metric, seed-averaged.
Each candidate is ranked against the baselines only (not against the other candidates).

    python3 bench/ranks.py [results.csv] [--data d1,d2] NAME=method1,method2 ...
    (methods are full method names, e.g. anchor-c0-X_GEOH,anchor-c1-X_GEOH; rows of all listed names pool)
Groups: local, global (as before) and 'cluster' (ARI, silhouette, density preservation), reported separately.
"""
import collections
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GROUPS = {'local': ['trust', 'cont', 'knn_recall', 'knn_acc', 'rnx_auc', 'mrre_false', 'mrre_missing'],
          'global': ['steadiness', 'cohesiveness', 'spearman', 'pearson', 'triplet', 'centroid_spearman', 'demap', 'kl_divergence'],
          'cluster': ['ari', 'silhouette', 'density_corr'],
          # extended local set (results4.csv on): ZADU's other local measures + larger neighbourhoods
          'local2': ['lcmc', 'q_local', 'trust50', 'cont50', 'recall50', 'neighborhood_hit', 'ca_trustworthiness',
                     'ca_continuity', 'neighbor_dissimilarity', 'topographic_product']}
# (ZADU local Procrustes left out: not scale-invariant, UMAP 1.5 vs t-SNE 76 on the same data)
LOWER = {'kl_divergence', 'neighbor_dissimilarity', 'procrustes', 'topographic_product'}
ABS = {'topographic_product'}     # signed, 0 = best
BASE = os.environ.get('BASE', 'pca,mics,umap,pacmap,localmap,trimap,umato,phate,tsne,dreams').split(',')

args = sys.argv[1:]
f = args.pop(0) if args and args[0].endswith('.csv') else 'results3.csv'
only = None
if args and args[0] == '--data':
    args.pop(0); only = set(args.pop(0).split(','))
acc = collections.defaultdict(lambda: collections.defaultdict(list))
for r in csv.DictReader(open(os.path.join(ROOT, 'runs', f))):
    acc[r['data']][r['method']].append(r)
cands = [(a.split('=')[0], a.split('=')[1].split(',')) for a in args]


def mean(rs, c):
    v = [abs(float(r[c])) if c in ABS else float(r[c]) for r in rs if r.get(c) not in (None, '')]
    return np.mean(v) if v else np.nan


res = {n: collections.defaultdict(list) for n in [c[0] for c in cands] + BASE}
used = []
for d, ms in sorted(acc.items()):
    if only and d not in only:
        continue
    if not all(any(t in ms for t in tags) for _, tags in cands) or not all(b in ms for b in BASE):
        continue
    used.append(d)
    for grp, cols in GROUPS.items():
        for c in cols:
            base = {b: mean(ms[b], c) for b in BASE}
            for ci, (name, tags) in enumerate(cands):
                vals = dict(base); vals[name] = mean([r for t in tags for r in ms.get(t, [])], c)
                names = [k for k in vals if not np.isnan(vals[k])]
                if name not in names:
                    continue
                arr = np.array([vals[k] for k in names]) * (1 if c in LOWER else -1)
                rk = arr.argsort().argsort() + 1
                res[name][grp].append(rk[names.index(name)])
                if ci == 0:  # baselines ranked in the field of the first candidate
                    for b in BASE:
                        if b in names:
                            res[b][grp].append(rk[names.index(b)])
print(f'{len(used)} datasets: {" ".join(used)}')
print(f"{'method':14s} {'local':>6s} {'global':>6s} {'L+G':>6s} {'cluster':>7s} {'local2':>7s}   (rank among {len(BASE) + 1}; baselines vs {cands[0][0]})")
for n, v in sorted(res.items(), key=lambda kv: np.mean(kv[1]['local'] + kv[1]['global']) if kv[1]['local'] else 99):
    if v['local']:
        print(f"{n:14s} {np.mean(v['local']):6.2f} {np.mean(v['global']):6.2f} {np.mean(v['local'] + v['global']):6.2f} {np.mean(v['cluster']) if v['cluster'] else float('nan'):7.2f} {np.mean(v['local2']) if v['local2'] else float('nan'):7.2f}")
