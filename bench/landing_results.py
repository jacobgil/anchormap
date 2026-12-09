"""runs/landing/results.json for site/index.html: quality tables (product runs anchormap-q / anchormapcpu-p),
warm timings (runs/timing_warm.csv), headline figures, per-map scores for the gallery."""
import json, os, subprocess, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
subprocess.run([sys.executable, 'bench/landing_tables.py', 'anchormap-q', 'anchormap-q', 'anchormapcpu-p'], check=True, capture_output=True)
Q = json.load(open('runs/landing_tables.json'))
F = pd.read_csv('runs/final_scores.csv').drop_duplicates(['data', 'method', 'seed'], keep='last'); F = F[F.seed == 0]
# timings
TW = pd.read_csv('runs/timing_warm.csv').drop_duplicates(['data', 'method'], keep='last')
TN = {'anchormap': ('AnchorMap', True), 'anchormapcpu': ('AnchorMap', False), 'tsne': ('openTSNE', False), 'umap': ('UMAP', False),
      'pacmap': ('PaCMAP', False), 'localmap': ('LocalMAP', False), 'cuml_umap': ('cuML UMAP', True), 'cuml_tsne': ('cuML t-SNE', True),
      'torchdr_umap': ('TorchDR UMAP', True)}
TITLES = {'digits': 'Digits', 'coil20': 'COIL-20', 'pbmc3k': 'PBMC 3k', 'usps': 'USPS', 'news20': '20 Newsgroups', 'letter': 'Letter',
          'covtype50k': 'Covertype 50k', 'mnist': 'MNIST', 'cifar10': 'CIFAR-10 (features)', 'hierarchy': 'Hierarchy 100k'}
timing = {}
for d, g in TW.groupby('data', sort=False):
    timing[d] = dict(title=TITLES.get(d, d), short=TITLES.get(d, d).split(' (')[0], n=int(g.n.iloc[0]), d=int(g.d.iloc[0]),
                     methods={m: dict(name=TN[m][0], gpu=TN[m][1], s=float(s)) for m, s in zip(g.method, g.seconds) if m in TN})
order = ['mnist', 'cifar10', 'hierarchy', 'covtype50k', 'news20', 'letter', 'usps', 'pbmc3k', 'digits', 'coil20']
timing = {k: timing[k] for k in order if k in timing}
allq = Q['all (71)']
a, t, u = allq['AnchorMap'], allq['tsne'], allq['umap']
mn = timing.get('mnist', {}).get('methods', {})
headline = [
    dict(v=f"{a['lcmc_raw']:.3f}", c=f"<b>neighbours kept</b> (LCMC, mean of 71 datasets); t-SNE {t['lcmc_raw']:.3f}, UMAP {u['lcmc_raw']:.3f}"),
    dict(v=f"{a['spearman']:.2f}", c=f"<b>distance correlation</b> (Spearman); t-SNE {t['spearman']:.2f}, UMAP {u['spearman']:.2f}"),
    dict(v=(f"{mn['anchormap']['s']:.1f}" if 'anchormap' in mn else '–'), u=' s',
         c=(f"<b>MNIST 70k on a GPU</b>; {mn['anchormapcpu']['s']:.0f} s on 6 CPU cores, openTSNE {mn['tsne']['s']:.0f} s" if 'anchormapcpu' in mn and 'tsne' in mn else '')),
]
emb_scores = {}
for d in ['mammoth', 'mnist', 'fmnist', 'pbmc10k', 'swissroll', 'coil20', 'llm_agnews', 'hierarchy']:
    s = {}
    for name, m in [('AnchorMap', 'anchormap-q'), ('t-SNE', 'tsne'), ('UMAP', 'umap'), ('PaCMAP', 'pacmap')]:
        r = F[(F.data == d) & (F.method == m)]
        if len(r):
            s[name] = [float(r.lcmc_raw.iloc[0]), float(r.spearman.iloc[0])]
    emb_scores[d] = s
defs = [('LCMC', 'Local continuity meta-criterion at k = 10 in the raw input space: neighbours kept beyond chance (exact, 5,000 queries).'),
        ('10-NN recall', 'Share of each point\'s 10 nearest data neighbours among its 10 nearest map neighbours.'),
        ('Trustworthiness', 'Penalises map neighbours that are far apart in the data (k = 10).'),
        ('Continuity', 'Penalises data neighbours that end up far apart on the map (k = 10; same 10,000-point subsamples as trustworthiness).'),
        ('Distance Spearman', 'Rank correlation of 2 million pairwise distances, data vs map.'),
        ('DEMaP', 'Spearman correlation of map distances with geodesic (kNN-graph) data distances, 2,000 sources.'),
        ('Class-centre Spearman', 'Rank correlation of distances between class centres (datasets with real classes).'),
        ('ARI', 'Agreement of k-means clusters of the map with the classes (n_init 10).')]
footnote = ('Numbers are the mean over datasets with each library\'s defaults and seed 0; every embedding was produced and scored by the '
            'scripts in the repository (bench/). GPU timings include data transfer; CPU methods use 6 threads.')
# ZADU cross-check (results4.csv, 5,000-point subsample per dataset): mean over the 71 datasets
R = pd.read_csv('runs/results4.csv').drop_duplicates(['data', 'method', 'seed'], keep='last'); R = R[R.seed == 0]
from bench.landing_tables import CORE, EXT, VALX, TEST
ALL = CORE + EXT + VALX + TEST
ZM = [('lcmc', 'LCMC', 1), ('steadiness', 'Steadiness', 1), ('cohesiveness', 'Cohesiveness', 1), ('mrre_false', 'MRRE false', 1),
      ('mrre_missing', 'MRRE missing', 1), ('kl_divergence', 'KL divergence', -1), ('distance_to_measure', 'Distance to measure', -1),
      ('label_trustworthiness', 'Label trust', 1)]
zmeth = {'anchormap-q': 'AnchorMap', 'tsne': 'tsne', 'umap': 'umap', 'pacmap': 'pacmap', 'localmap': 'localmap', 'trimap': 'trimap',
         'dreams': 'dreams', 'phate': 'phate', 'umato': 'umato', 'pre:cuml_umap': 'cuml_umap', 'cuml_umap': 'cuml_umap',
         'pre:cuml_tsne': 'cuml_tsne', 'cuml_tsne': 'cuml_tsne', 'pre:torchdr_umap': 'torchdr_umap', 'torchdr_umap': 'torchdr_umap', 'pca': 'pca'}
Z = R[R.data.isin(ALL) & R.method.isin(zmeth)].assign(method=lambda d: d.method.map(zmeth)).drop_duplicates(['data', 'method'], keep='last')
cnt = Z.groupby('method').data.nunique(); keep = cnt[cnt >= cnt.max() - 2].index
Z = Z[Z.method.isin(keep)]
zadu = {'columns': [[c, l, sgn] for c, l, sgn in ZM], 'rows': {}, 'n': int(Z.data.nunique())}
for c, l, sgn in ZM:
    P = Z.pivot_table(index='data', columns='method', values=c).dropna()
    Rk = (P * sgn).rank(axis=1, ascending=False)
    for mth in P.columns:
        zadu['rows'].setdefault(mth, {})[c] = float(P[mth].mean()); zadu['rows'][mth][c + '_rank'] = float(Rk[mth].mean())
out = dict(quality=Q, timing=timing, headline=headline, defs=defs, footnote=footnote, emb_scores=emb_scores, zadu=zadu)
os.makedirs('runs/landing', exist_ok=True)
json.dump(out, open('runs/landing/results.json', 'w'), indent=1)
E = json.load(open('runs/landing/embeddings.json'))
for e in E:
    e['scores'] = emb_scores.get(e['key'], {})
json.dump(E, open('runs/landing/embeddings.json', 'w'), separators=(',', ':'))
print('ok', list(timing), headline)
