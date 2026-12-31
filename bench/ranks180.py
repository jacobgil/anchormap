"""Average ranks of AnchorMap among 15 methods (AnchorMap + the 14 below) over the 180 datasets and 7 metrics, from
bench/results/scores.csv (or a CSV with the same columns). For each dataset and metric the 15 methods are ranked
1 (best) to 15; ranks are then averaged over datasets. Local = LCMC, trust, continuity, 10-NN recall;
global = distance Spearman, DEMaP, class-centre order.

    python bench/ranks180.py [scores.csv] [--ours anchormap]
"""
import os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
ours = 'anchormap'
if '--ours' in args:
    i = args.index('--ours'); ours = args[i + 1]; del args[i:i + 2]
path = args[0] if args else os.path.join(HERE, 'results', 'scores.csv')
BASE = ['ncvisplus', 'tsne', 'dreams', 'umap', 'pacmap', 'trimap', 'pca', 'umato', 'phate', 'localmap',
        'torchdr_umap', 'cuml_umap', 'cuml_tsne', 'meridian']
METS = {'LCMC': 'lcmc_raw', 'trust': 'trust', 'cont': 'cont', 'kNN10': 'knn10', 'Spear': 'spearman', 'DEMaP': 'demap',
        'centr': 'centroid_spearman'}
d = pd.read_csv(path).drop_duplicates(['data', 'method'], keep='last')
ds = open(os.path.join(HERE, 'datasets180.txt')).read().split()
ms = BASE + [ours]
dd = d[d.method.isin(ms) & d.data.isin(ds)]
common = set.intersection(*[set(dd[dd.method == m].dropna(subset=['cont']).data) for m in ms])
dd = dd[dd.data.isin(common)]
R = pd.DataFrame({k: dd.groupby('data')[c].rank(ascending=False) for k, c in METS.items()}); R['method'] = dd.method
A = R.groupby('method').mean()
A['local'] = A[['LCMC', 'trust', 'cont', 'kNN10']].mean(1); A['global'] = A[['Spear', 'DEMaP', 'centr']].mean(1)
A['all'] = A[list(METS)].mean(1)
print(f'{len(common)} datasets, {len(ms)} methods; average rank (1 = best)')
print(A.sort_values('all').round(2).to_string())
