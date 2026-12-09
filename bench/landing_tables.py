"""Final tables for the landing page / report: mean metric and mean rank per method on the 62 datasets, by split.
python bench/landing_tables.py OURS_CORE OURS_REST [CPU]  (method names in runs/final_scores.csv)"""
import json, os, sys
import numpy as np, pandas as pd
CORE = "coil20 scurve swissroll mammoth tree spheres pbmc3k digits optdigits semeion mfeat segment waveform texture cnae9 yeast eeg wallrobot plants artchar olivetti torus blobs_density rings gauss_line magic news20 emnist fmnist mnist cifar10 hierarchy".split()
EXT = "llm_news20 st_news20 llm_agnews llmh_agnews llm_dbpedia llm_banking77 llm_emotion dino_cifar100 clip_cifar10 kmnist usps isolet letter har pendigits satimage gasdrift japvowels indianpines fotp mfeatpix covtype50k pbmc10k".split()
VALX = "micromass shuttle bioresponse spambase steel miceprotein madelon vehicle ozone".split()
TEST = "devanagari30k dilbert christine qsar cardio wdbc ionosphere".split()
SPLITS = {'development (32)': CORE, 'validation (32)': EXT + VALX, 'test (7)': TEST, 'all (71)': CORE + EXT + VALX + TEST}
BASE = ['tsne', 'umap', 'pacmap', 'localmap', 'trimap', 'phate', 'umato', 'dreams', 'cuml_umap', 'cuml_tsne', 'torchdr_umap', 'pca']
METRICS = ['lcmc_raw', 'knn10', 'trust', 'cont', 'spearman', 'demap', 'centroid_spearman', 'ari']
if __name__ == '__main__':
    ours_core, ours_rest = sys.argv[1], sys.argv[2]
    cpu = sys.argv[3] if len(sys.argv) > 3 else None
    F = pd.read_csv('runs/final_scores.csv').drop_duplicates(['data', 'method', 'seed'], keep='last')
    F = F[F.seed == 0]
    if os.path.exists('runs/tc_scores.csv'):      # continuity (runs/t_tc.py, the same fixed subsamples as trust)
        TC = pd.read_csv('runs/tc_scores.csv').drop_duplicates(['data', 'method'], keep='last')[['data', 'method', 'cont']]
        F = F.merge(TC, on=['data', 'method'], how='left')
    ours = F[((F.method == ours_core) & F.data.isin(CORE)) | ((F.method == ours_rest) & ~F.data.isin(CORE))].assign(method='AnchorMap')
    parts = [ours, F[F.method.isin(BASE)]]
    if cpu:
        parts.append(F[F.method == cpu].assign(method='AnchorMap CPU'))
    A = pd.concat(parts)
    out = {}
    for name, ds in SPLITS.items():
        S = A[A.data.isin(ds)]
        have = S.groupby('method').data.nunique()
        full = have[have == have.max()].index
        S = S[S.method.isin(full)]
        rows = {}
        for m_ in METRICS:
            P = S.pivot_table(index='data', columns='method', values=m_)
            P = P.dropna(axis=0)
            R = P.rank(axis=1, ascending=False)
            for meth in P.columns:
                rows.setdefault(meth, {})[m_] = float(P[meth].mean()); rows[meth][m_ + '_rank'] = float(R[meth].mean())
                rows[meth][m_ + '_n'] = int(len(P))
        out[name] = rows
        print(f'\n== {name}: {len(set(S.data))} datasets; methods with full coverage: {len(full)}')
        T = pd.DataFrame(rows).T[[m + s for m in METRICS for s in ('', '_rank')]].sort_values('lcmc_raw_rank')
        print(T.round(3).to_string())
    json.dump(out, open('runs/landing_tables.json', 'w'), indent=1)
