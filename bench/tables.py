"""Comparison tables: Anchor vs baselines (results4.csv + runs/lcmc_full.csv) -> runs/tables/{summary,per_dataset}.{md,tex}.

    python3 bench/tables.py --anchor anchor-t-C2 anchor-x-C2 [--name Anchor] [--data core|ext|all|d1 d2 ...]

Each (dataset, method) cell is the mean over the seeds present. Summary per metric: mean over datasets, mean rank
(1 = best; ties averaged) and number of datasets where the method is best. Only datasets where every method has a
result are used, so ranks compare like with like. Several --anchor names are merged (first match per dataset): the
same config run under different tags (core / extended rounds).
"""
import argparse
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = ['pca', 'tsne', 'umap', 'pacmap', 'localmap', 'trimap', 'phate', 'umato', 'dreams', 'cuml_umap', 'cuml_tsne',
        'torchdr_umap']                    # torchdr_tsne: O(n^2), fails above ~20k points
NAMES = {'pca': 'PCA', 'tsne': 't-SNE', 'umap': 'UMAP', 'pacmap': 'PaCMAP', 'localmap': 'LocalMAP', 'trimap': 'TriMap',
         'phate': 'PHATE', 'umato': 'UMATO', 'dreams': 'DREAMS',
         'cuml_umap': 'cuML UMAP', 'cuml_tsne': 'cuML t-SNE', 'torchdr_umap': 'TorchDR UMAP', 'torchdr_tsne': 'TorchDR t-SNE'}
# (column, label, higher is better, group)
METRICS = [('lcmc_raw', 'LCMC (full res., raw space)', True, 'local'), ('lcmc_full', 'LCMC (full res., PCA-50)', True, 'local'),
           ('lcmc', 'LCMC (ZADU)', True, 'local'),
           ('trust', 'Trustworthiness', True, 'local'), ('knn_recall', '10-NN recall', True, 'local'),
           ('spearman', 'Distance Spearman', True, 'global'), ('demap', 'DEMaP', True, 'global'),
           ('centroid_spearman', 'Class-centroid Spearman', True, 'global'),
           ('ari', 'ARI (k-means vs labels)', True, 'cluster'), ('silhouette', 'Silhouette (labels)', True, 'cluster'),
           ('seconds', 'Time (s)', False, 'time')]
CORE = ('coil20 scurve swissroll mammoth tree spheres pbmc3k digits optdigits semeion mfeat segment waveform texture cnae9 '
        'yeast eeg wallrobot plants artchar olivetti torus blobs_density rings gauss_line magic news20 emnist fmnist mnist '
        'cifar10 hierarchy').split()
EXT = ('llm_news20 st_news20 llm_agnews llmh_agnews llm_dbpedia llm_banking77 llm_emotion dino_cifar100 clip_cifar10 kmnist '
       'usps isolet letter har pendigits satimage gasdrift japvowels indianpines fotp mfeatpix covtype50k pbmc10k').split()


def frame(anchor, name, data):
    d = pd.read_csv(os.path.join(ROOT, 'runs', 'results4.csv'))
    lf = os.path.join(ROOT, 'runs', 'lcmc_full.csv')
    if os.path.exists(lf):
        f = pd.read_csv(lf)
        f = f[f.results == 'results4.csv'].groupby(['data', 'method', 'seed'], as_index=False).lcmc_full.last()
        d = d.merge(f, on=['data', 'method', 'seed'], how='left')
    lr = os.path.join(ROOT, 'runs', 'lcmc_raw.csv')        # bench/lcmc_space.py: primary local metric (raw space)
    if os.path.exists(lr):
        f = pd.read_csv(lr).groupby(['data', 'method', 'seed'], as_index=False).lcmc_raw.last()
        d = d.merge(f, on=['data', 'method', 'seed'], how='left')
    fill = os.path.join(ROOT, 'runs', 'lcmc_fill.csv')     # bench/rescore.py: ZADU LCMC for older baseline rows
    if os.path.exists(fill):
        f = pd.read_csv(fill).groupby(['data', 'method', 'seed'], as_index=False).lcmc.last().rename(columns={'lcmc': 'lcmc_fill'})
        d = d.merge(f, on=['data', 'method', 'seed'], how='left')
        d['lcmc'] = d.lcmc.fillna(d.pop('lcmc_fill'))
    rows = []
    for a in anchor:                       # first anchor name that has a dataset wins
        g = d[(d.method == a) & ~d.data.isin([r.data.iloc[0] for r in rows])]
        for _, h in g.groupby('data'):
            rows.append(h.assign(method=name))
    d = pd.concat([d[d.method.isin(BASE)].assign(method=lambda z: z.method.map(NAMES))] + rows)
    d = d[d.data.isin(data)]
    cols = [m[0] for m in METRICS if m[0] in d]
    return d.groupby(['data', 'method'])[cols].mean().reset_index()


def tables(t, methods, out, prefix):
    os.makedirs(out, exist_ok=True)
    cnt = t.groupby('data').method.nunique()
    full = cnt[cnt == len(methods)].index
    t = t[t.data.isin(full)]
    summ, per = [], {}
    for col, label, hib, grp in METRICS:
        if col not in t or t[col].isna().all():
            continue
        p = t.pivot(index='data', columns='method', values=col)[methods]
        p = p.dropna(how='any')                           # label metrics: datasets with labels only
        if p.empty:
            continue
        r = p.rank(axis=1, ascending=not hib)
        best = (r == r.min(axis=1).values[:, None]).sum()
        for m in methods:
            summ.append(dict(metric=label, group=grp, method=m, mean=p[m].mean(), rank=r[m].mean(), best=int(best[m]),
                             n=len(p)))
        per[label] = (p, hib)
    s = pd.DataFrame(summ)
    with open(os.path.join(out, f'{prefix}summary.md'), 'w') as f:
        f.write(f'Datasets: {len(full)} ({", ".join(full)})\n\n')
        for what in ('mean', 'rank', 'best'):
            q = s.pivot(index='metric', columns='method', values=what)[methods].loc[[m[1] for m in METRICS if m[1] in set(s.metric)]]
            q.insert(0, 'n', s.groupby('metric').n.first())
            f.write(f'### {dict(mean="Mean over datasets", rank="Mean rank (1 = best)", best="Datasets where best")[what]}\n\n')
            f.write(q.to_markdown(floatfmt='.3f' if what != 'best' else '.0f') + '\n\n')
    with open(os.path.join(out, f'{prefix}summary.tex'), 'w') as f:
        q = s.pivot(index='metric', columns='method', values='rank')[methods].loc[[m[1] for m in METRICS if m[1] in set(s.metric)]]
        f.write(q.to_latex(float_format='%.2f', caption=f'Mean rank over {len(full)} datasets (1 = best).'))
    with open(os.path.join(out, f'{prefix}per_dataset.md'), 'w') as f:
        for label, (p, hib) in per.items():
            f.write(f'### {label} ({"higher" if hib else "lower"} is better)\n\n')
            fmt = p.copy().astype(object)
            for i in p.index:
                b = p.loc[i].max() if hib else p.loc[i].min()
                for m in methods:
                    v = p.loc[i, m]
                    fmt.loc[i, m] = (f'**{v:.3f}**' if v == b else f'{v:.3f}') if label != 'Time (s)' else (f'**{v:.1f}**' if v == b else f'{v:.1f}')
            f.write(fmt.to_markdown() + '\n\n')
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--anchor', nargs='+', required=True)
    ap.add_argument('--name', default='Anchor')
    ap.add_argument('--data', nargs='+', default=['all'])
    ap.add_argument('--out', default=os.path.join(ROOT, 'runs', 'tables'))
    a = ap.parse_args()
    data = {'core': CORE, 'ext': EXT, 'all': CORE + EXT}.get(a.data[0], a.data) if len(a.data) == 1 else a.data
    t = frame(a.anchor, a.name, data)
    methods = [a.name] + [NAMES[b] for b in BASE if NAMES[b] in set(t.method)]
    prefix = '' if a.data == ['all'] else f'{a.data[0]}_' if len(a.data) == 1 else 'custom_'
    s = tables(t, methods, a.out, prefix)
    print(s.pivot(index='metric', columns='method', values='rank')[methods].round(2).to_string())


if __name__ == '__main__':
    main()
