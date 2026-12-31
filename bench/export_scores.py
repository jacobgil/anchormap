"""Write bench/results/scores.csv (one row per dataset and method: the 7 published metrics) and
bench/results/timing_warm.csv from a scorer output folder (final_scores.csv from score_final.py, tc_scores.csv from
score_tc.py, timing_warm.csv from timing.py).

    BENCH_RUNS=runs OURS=anchormap python bench/export_scores.py
OURS is AnchorMap's method key in those files (renamed to 'anchormap' in the output).
"""
import os
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.environ.get('BENCH_RUNS') or os.path.join(os.path.dirname(HERE), 'runs')
OURS = os.environ.get('OURS', 'anchormap')
BASE = ['ncvisplus', 'tsne', 'dreams', 'umap', 'pacmap', 'trimap', 'pca', 'umato', 'phate', 'localmap',
        'torchdr_umap', 'cuml_umap', 'cuml_tsne', 'meridian']
ds = open(os.path.join(HERE, 'datasets180.txt')).read().split()
f = pd.read_csv(os.path.join(RUNS, 'final_scores.csv')).drop_duplicates(['data', 'method'], keep='last').drop(columns=['trust'])
t = pd.read_csv(os.path.join(RUNS, 'tc_scores.csv')).drop_duplicates(['data', 'method'], keep='last')
d = f.merge(t, on=['data', 'method'], how='left')
d = d[d.data.isin(ds) & d.method.isin(BASE + [OURS])].copy()
d.loc[d.method == OURS, 'method'] = 'anchormap'
cols = ['data', 'method', 'lcmc_raw', 'knn10', 'trust', 'cont', 'spearman', 'demap', 'centroid_spearman']
os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
d['data'] = pd.Categorical(d.data, ds, ordered=True)
d.sort_values(['data', 'method'])[cols].to_csv(os.path.join(HERE, 'results', 'scores.csv'), index=False, float_format='%.5f')
tw = pd.read_csv(os.path.join(RUNS, 'timing_warm.csv')).drop_duplicates(['data', 'method'], keep='last')
tw.to_csv(os.path.join(HERE, 'results', 'timing_warm.csv'), index=False)
print('scores.csv', len(d), 'rows,', d.method.nunique(), 'methods,', d.data.nunique(), 'datasets; timing_warm.csv', len(tw), 'rows')
