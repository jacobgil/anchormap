"""Seed-aggregated comparison: Anchor (mean +- std over its seed rows) vs competitors, per dataset;
plus a win count (Anchor mean >= best competitor - 1 std, i.e. not beaten beyond its noise).

    python3 bench/summary.py anchor-F anchor-F1 anchor-F2 > runs/table_v2.md
"""
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLS = ['seconds', 'trust', 'cont', 'knn_recall', 'knn_acc', 'rnx_auc', 'mrre_false', 'mrre_missing', 'steadiness',
        'cohesiveness', 'spearman', 'centroid_spearman', 'demap', 'kl_divergence', 'distance_to_measure']
SHORT = dict(seconds='s', trust='T', cont='C', knn_recall='R10', knn_acc='acc', rnx_auc='RnxAUC', mrre_false='MRREf',
             mrre_missing='MRREm', steadiness='Stead', cohesiveness='Cohes', spearman='Sp', centroid_spearman='cenSp',
             demap='DEMaP', kl_divergence='KL↓', distance_to_measure='DTM↓')
LOWER = {'seconds', 'kl_divergence', 'distance_to_measure'}
BASE = ['umap', 'pacmap', 'localmap', 'trimap', 'phate', 'tsne', 'dreams']


def main():
    ours = sys.argv[1:]
    rows = {}
    for r in csv.DictReader(open(os.path.join(ROOT, 'runs', 'results2.csv'))):
        rows[(r['data'], r['method'])] = r
    datasets = list(dict.fromkeys(d for d, m in rows if m == ours[0]))
    out, wins, total = [], {c: 0 for c in COLS}, {c: 0 for c in COLS}
    for d in datasets:
        base = [m for m in BASE if (d, m) in rows]
        out.append(f'\n### {d}\n\n| method | ' + ' | '.join(SHORT[c] for c in COLS) + ' |\n|' + '---|' * (len(COLS) + 1))
        val = lambda r, c: float(r[c]) if r.get(c) not in (None, '') else np.nan
        A = {c: np.array([val(rows[(d, m)], c) for m in ours if (d, m) in rows]) for c in COLS}
        best = {}
        for c in COLS:
            v = [val(rows[(d, m)], c) for m in base]
            v = [x for x in v if not np.isnan(x)]
            if v:
                best[c] = min(v) if c in LOWER else max(v)
        for m in base:
            cells = []
            for c in COLS:
                x = val(rows[(d, m)], c)
                cells.append('' if np.isnan(x) else (f'**{x:.3f}**' if c in best and x == best[c] else f'{x:.3f}'))
            out.append(f'| {m} | ' + ' | '.join(cells) + ' |')
        cells = []
        for c in COLS:
            a = A[c]
            if not len(a) or np.isnan(a).all():
                cells.append(''); continue
            mu, sd = np.nanmean(a), np.nanstd(a)
            if c in best and c != 'seconds':
                total[c] += 1
                ok = mu <= best[c] + sd if c in LOWER else mu >= best[c] - max(sd, 1e-3)
                wins[c] += ok
            cells.append(f'**{mu:.3f}**±{sd:.3f}' if c in best and ((mu <= best[c]) if c in LOWER else (mu >= best[c])) else f'{mu:.3f}±{sd:.3f}')
        out.append(f'| **Anchor** ({len(A["trust"])} seeds) | ' + ' | '.join(cells) + ' |')
    head = ['## Anchor vs best competitor per metric', '',
            'Datasets where Anchor is best or within its seed noise of the best competitor (of ' + str(len(datasets)) + '):', '']
    head.append(' · '.join(f'{SHORT[c]} {wins[c]}/{total[c]}' for c in COLS if total[c]))
    print('\n'.join(head + out))


if __name__ == '__main__':
    main()
