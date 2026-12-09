"""Ablation summary for the landing page: runs/ablation.csv (tag abl, runs/round_abl.sh) -> runs/landing/why/ablation.json.
Per variant: mean over datasets of (variant - full method), each dataset averaged over seeds; reference maps (t-SNE, UMAP)
are seed 0 only. triplet (class-triplet test) over the labelled datasets only. rank_<m>: mean position of the variant among
itself and the 8 other methods (seed-0 maps of t-SNE, UMAP, PaCMAP, DREAMS, PCA, TriMap, PHATE, LocalMAP; 1 = best)."""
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
       'local': 'All global terms off (t-SNE objective)'}
COMP = ['tsne', 'umap', 'pacmap', 'dreams', 'pca', 'trimap', 'phate', 'localmap']


def mean_rank(v, m):
    rs = []
    for d in full.index:
        if (v, d) not in g.index or pd.isna(g.loc[(v, d), m]):
            continue
        x = g.loc[(v, d), m]
        cs = [g.loc[(c, d), m] for c in COMP if (c, d) in g.index and pd.notna(g.loc[(c, d), m])]
        rs.append(1 + sum(c > x for c in cs))
    return float(np.mean(rs))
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
        r['rank_' + m] = round(mean_rank(v, m), 2)
    rows.append(r)
for r in rows:
    for m in M:
        r['d_rank_' + m] = round(r['rank_' + m] - rows[0]['rank_' + m], 2)
json.dump(dict(datasets=sorted(set(A.data)), excluded=['swissroll'], methods=len(COMP) + 1, rows=rows), open('runs/landing/why/ablation.json', 'w'), indent=0)
print(pd.DataFrame(rows)[['key', 'n'] + ['rank_' + m for m in M]].to_string())
