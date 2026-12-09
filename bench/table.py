"""Comparison table from runs/results.csv: the latest row per (dataset, method); best value per column in bold.

    python3 bench/table.py [anchor-fin-XI anchor-fin-RI ...]   (extra Anchor rows to include)
"""
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL = ['trust', 'cont', 'knn_recall', 'recall50', 'trust50', 'cont50', 'local_spearman', 'knn_acc', 'rare_acc']
GLOBAL = ['spearman', 'triplet', 'centroid_spearman', 'demap']
ZADU = ['rnx_auc', 'mrre_false', 'mrre_missing', 'lcmc', 'steadiness', 'cohesiveness', 'kl_divergence', 'distance_to_measure',
        'snstress', 'ca_trustworthiness', 'ca_continuity', 'label_trustworthiness', 'label_continuity', 'neighborhood_hit']
LOWER = {'kl_divergence', 'distance_to_measure', 'snstress'}  # lower is better
SHORT = {'trust': 'T', 'cont': 'C', 'knn_recall': 'R10', 'recall50': 'R50', 'trust50': 'T50', 'cont50': 'C50',
         'local_spearman': 'locSp', 'knn_acc': 'acc', 'rare_acc': 'rare', 'spearman': 'Sp', 'triplet': 'tri',
         'centroid_spearman': 'cenSp', 'demap': 'DEMaP', 'rnx_auc': 'RnxAUC', 'mrre_false': 'MRREf',
         'mrre_missing': 'MRREm', 'lcmc': 'LCMC', 'steadiness': 'Stead', 'cohesiveness': 'Cohes', 'kl_divergence': 'KL↓',
         'distance_to_measure': 'DTM↓', 'snstress': 'Stress↓', 'ca_trustworthiness': 'caT', 'ca_continuity': 'caC',
         'label_trustworthiness': 'lT', 'label_continuity': 'lC', 'neighborhood_hit': 'NH'}
BASE = ['pca', 'umap', 'umap0', 'pacmap', 'localmap', 'trimap', 'phate', 'tsne', 'dreams']


def main():
    args = sys.argv[1:]
    src = 'results2.csv'
    if args and args[0].endswith('.csv'):
        src, args = args[0], args[1:]
    anchors = args or ['anchor-fin-A10', 'anchor-fin-A30']
    rows = {}
    for r in csv.DictReader(open(os.path.join(ROOT, 'runs', src))):
        rows[(r['data'], r['method'])] = r
    datasets = list(dict.fromkeys(d for d, _ in rows))
    out = []
    for d in datasets:
        methods = [m for m in BASE + anchors if (d, m) in rows]
        if not methods:
            continue
        cols = [c for c in LOCAL + GLOBAL + ZADU if any(rows[(d, m)].get(c) not in (None, '') for m in methods)]
        out.append(f'\n### {d}\n')
        out.append('| method | s | ' + ' | '.join(SHORT[c] for c in cols) + ' |')
        out.append('|' + '---|' * (len(cols) + 2))
        best = {}
        for c in cols:
            vals = [float(rows[(d, m)][c]) for m in methods if rows[(d, m)].get(c) not in (None, '')]
            best[c] = (min(vals) if c in LOWER else max(vals)) if vals else None
        for m in methods:
            r = rows[(d, m)]
            cells = []
            for c in cols:
                v = r.get(c)
                if v in (None, ''):
                    cells.append('')
                    continue
                v = float(v)
                cells.append(f'**{v:.3f}**' if best[c] is not None and abs(v - best[c]) < 5e-4 else f'{v:.3f}')
            out.append(f"| {m.replace('anchor-fin-', 'Anchor ')} | {float(r['seconds']):.1f} | " + ' | '.join(cells) + ' |')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
