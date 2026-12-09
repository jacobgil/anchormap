"""Ablation summary for the landing page: runs/ablation.csv (tag abl, runs/round_abl.sh) -> runs/landing/why/ablation.json.
Per variant: mean over datasets of (variant - full method), each dataset averaged over seeds; reference maps (t-SNE, UMAP)
are seed 0 only. triplet (class-triplet test) over the labelled datasets only."""
import json
import numpy as np, pandas as pd
A = pd.read_csv('runs/ablation.csv'); A = A[(A.tag == 'abl') & (A.data != 'swissroll')]   # unrolling the roll is the goal; straight-line measures penalise it
M = ['knn', 'trust', 'cont', 'sp', 'triplet']
g = A.groupby(['variant', 'data'])[M].mean()
full = g.loc['full']
LAB = {'full': 'Full method', 'no_lmc': 'No point-level global term', 'no_cluster': 'No cluster distance term',
       'no_rigid': 'No rigid cluster moves', 'no_heads': 'No MiCS heads', 'no_snap': 'No snapping',
       'euclid': 'Straight-line target only (no geodesic test)', 'no_centre_ref': 'No micro-centre averaging',
       'pca_start': 'PCA start instead of micro-centres', 'random_start': 'Random start',
       'local': 'All global terms off (t-SNE objective)', 'tsne': 't-SNE (openTSNE)', 'umap': 'UMAP'}
rows = []
for v in LAB:
    if v not in g.index.get_level_values(0):
        continue
    x = g.loc[v]; d = (x - full.reindex(x.index))
    r = dict(key=v, label=LAB[v], n=int(len(x)))
    for m in M:
        dd = d[m].dropna()
        r[m] = round(float(x[m].dropna().mean()), 4); r['d_' + m] = round(float(dd.mean()), 4)
        r['worse_' + m] = int((dd < -1e-3).sum()); r['n_' + m] = int(len(dd))
    rows.append(r)
json.dump(dict(datasets=sorted(set(A.data)), excluded=['swissroll'], rows=rows), open('runs/landing/why/ablation.json', 'w'), indent=0)
print(pd.DataFrame(rows)[['key', 'n'] + [p + m for m in M for p in ('', 'd_')]].to_string())
