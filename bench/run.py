"""Run methods on datasets: time, metrics, scatter plot, one CSV row each.

    ./run.sh python bench/run.py --data fmnist --methods umap pca anchor [--tag v1] [--opt key=value ...]
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # after PYTHONPATH: an installed or pinned anchormap wins
import torch  # noqa: E402
if torch.cuda.is_available():  # GPU memory cap per process (see run.sh)
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get('GPU_FRAC', '0.6')))
from bench.data import load  # noqa: E402
from bench.metrics import evaluate  # noqa: E402

FIELDS = ['data', 'method', 'seed', 'seconds', 'trust', 'cont', 'knn_recall', 'knn_acc', 'trust50', 'cont50', 'recall50', 'recall200', 'local_spearman', 'rare_acc', 'spearman', 'pearson', 'triplet', 'centroid_spearman', 'demap',
          'rnx_auc', 'snstress', 'mrre_false', 'mrre_missing', 'lcmc', 'steadiness', 'cohesiveness', 'kl_divergence',
          'distance_to_measure', 'ca_trustworthiness', 'ca_continuity', 'label_trustworthiness', 'label_continuity',
          'neighborhood_hit', 'distance_consistency', 'class_angular_distortion_index', 'ari', 'silhouette', 'density_corr',
          'q_local', 'q_global', 'neighbor_dissimilarity', 'procrustes', 'topographic_product', 'opts']
RESULTS = os.environ.get('RESULTS', 'results2.csv')  # extended metric set (ZADU, R_NX); results.csv: earlier rounds


def append_row(path, row):
    """Append a row using the file's own header (new metric columns only appear in new files)."""
    if os.path.exists(path):
        with open(path) as f:
            fields = f.readline().strip().split(',')
        new = False
    else:
        fields, new = FIELDS, True
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); new and w.writeheader(); w.writerow(row)
RUNS = os.environ.get('BENCH_RUNS') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'runs')


def run_method(name, X, opts, seed):
    if name.startswith('pre:'):
        Y = np.load(os.path.join(RUNS, f"{opts.get('_data')}_{name[4:]}.npy"))
        assert len(Y) == len(X), 'precomputed embedding size mismatch'
        return Y
    if name == 'umap':
        import umap
        return umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=None, n_jobs=int(os.environ.get('OMP_NUM_THREADS', 8))).fit_transform(X)
    if name == 'umap0':  # UMAP with the heavier tail and more negatives (its strongest local settings)
        import umap
        return umap.UMAP(n_neighbors=15, min_dist=0.0, negative_sample_rate=10, n_jobs=int(os.environ.get('OMP_NUM_THREADS', 8))).fit_transform(X)
    threads = int(os.environ.get('OMP_NUM_THREADS', 8))
    if name == 'ncvisplus':   # NCVis+ (github.com/SeanPedersen/ncvis-plus @ e2d6af1), its defaults (RINND kNN)
        from ncvis_plus import NCVisPlus
        return NCVisPlus(random_state=seed, n_jobs=threads).fit_transform(np.ascontiguousarray(X, dtype=np.float32))
    if name in ('meridian', 'meridiancpu'):   # MERIDIAN 0.4.0 (pip install meridian-embed==0.4.0), its defaults
        os.environ.setdefault('NUMBA_NUM_THREADS', str(threads))
        from meridian import MERIDIAN
        return np.asarray(MERIDIAN(device='cuda' if name == 'meridian' else 'cpu', seed=seed).fit_transform(np.ascontiguousarray(X, dtype=np.float32)))
    if name == 'pacmap':
        import pacmap
        return pacmap.PaCMAP(n_components=2, random_state=seed).fit_transform(X)
    if name == 'trimap':
        import trimap
        return trimap.TRIMAP().fit_transform(X)
    if name in ('tsne', 'dreams'):
        from openTSNE import TSNE
        from sklearn.decomposition import PCA
        Xp = PCA(50, random_state=seed).fit_transform(X) if X.shape[1] > 50 else X
        pca2 = Xp[:, :2] if X.shape[1] > 50 else PCA(2, random_state=seed).fit_transform(Xp)
        ref = pca2 / pca2[:, 0].std()
        ngm = os.environ.get('TSNE_NGM', 'auto')     # 'fft' forces FIt-SNE (BH is very slow on some n<10k sets)
        if name == 'tsne':
            return np.asarray(TSNE(n_jobs=threads, random_state=seed, negative_gradient_method=ngm).fit(Xp))
        return np.asarray(TSNE(n_jobs=threads, random_state=seed, negative_gradient_method=ngm, initialization=ref, regularization=True, reg_lambda=0.1, reg_embedding=ref).fit(Xp))
    if name == 'localmap':
        import pacmap
        return pacmap.LocalMAP(n_components=2, random_state=seed).fit_transform(X)
    if name == 'umato':
        import umato
        return umato.UMATO(hub_num=min(300, len(X) // 10), random_state=seed).fit_transform(X)
    if name == 'phate':
        import phate
        return phate.PHATE(n_jobs=threads, random_state=seed, verbose=0).fit_transform(X)
    if name == 'mics':  # the owner's parametric MiCS-LMC with the platform's default 'pmics' preset, 2 outputs
        sys.path.insert(0, '/ext')
        from msi_visual.parametric_mics_lmc import MSIParametricMiCSLMC
        preset = dict(clusters=[8, 32, 128], cluster=True, num_epochs=30, number_of_points=256, sampling='random',
                      pixel_sampling='random', num_samples=3000, beta=20.0, num_layers=3, k_epoch=10, temperature=100.0,
                      lr=1.0, batch_size=512, warmup_epochs=10, verbose=False)   # = workers/visualize.py PMICS
        m = MSIParametricMiCSLMC(**preset, number_of_components=2, lab_to_rgb=False, random_state=seed)
        img = np.ascontiguousarray(X, dtype=np.float32).reshape(len(X), 1, -1)
        if img.min() < 0:  # MiCS treats all-nonpositive rows as background: shift standardised data to >= 0
            img = img - img.min()
        m.fit(img)
        return m.predict_embedding(img).reshape(len(X), -1)
    if name in ('anchormap', 'anchormapcpu'):     # the product package (anchormap), GPU / CPU engine
        from anchormap import AnchorMap
        return AnchorMap(device='cuda' if name == 'anchormap' else 'cpu', random_state=seed,
                         n_jobs=threads if name == 'anchormapcpu' else None, **opts).fit_transform(X)
    if name == 'anchorcpu':   # CPU engine (anchor.cpu): X_GEO-family without MiCS heads
        from anchor.cpu import AnchorCPU
        return AnchorCPU(random_state=seed, threads=threads, **{k: v for k, v in opts.items() if k != 'config'}).fit_transform(X)
    if name == 'pca':
        from sklearn.decomposition import PCA
        return PCA(2, random_state=seed).fit_transform(X)
    if name == 'anchor':
        from anchor import Anchor
        if 'config' in opts:
            from bench import configs
            opts = dict(getattr(configs, opts['config']), **{k: v for k, v in opts.items() if k != 'config'})
        return Anchor(random_state=seed, **opts).fit_transform(X)
    raise ValueError(name)


def plot(Y, labels, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 8), dpi=110)
    order = np.random.default_rng(0).permutation(len(Y))
    c = labels[order] if labels is not None else 'k'
    ax.scatter(Y[order, 0], Y[order, 1], c=c, s=0.3, cmap='tab10', linewidths=0, rasterized=True)
    ax.set_title(title, fontsize=9); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def parse_opts(items):
    out = {}
    for item in items or []:
        key, value = item.split('=', 1)
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError:
            out[key] = value
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', nargs='+', default=['fmnist'])
    ap.add_argument('--methods', nargs='+', default=['anchor'])
    ap.add_argument('--tag', default='')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--opt', nargs='*')
    ap.add_argument('--configs', nargs='*', help='anchor configs, one run each (method name anchor-TAG-CONFIG)')
    ap.add_argument('--seeds', nargs='*', type=int, help='several seeds in one process (overrides --seed)')
    ap.add_argument('--skip-done', action='store_true', help='skip (data, method, seed) rows already in RESULTS')
    args = ap.parse_args()
    opts = parse_opts(args.opt)
    os.makedirs(RUNS, exist_ok=True)
    done = set()
    if args.skip_done and os.path.exists(os.path.join(RUNS, RESULTS)):
        with open(os.path.join(RUNS, RESULTS)) as f:
            done = {(r['data'], r['method'], int(r['seed'])) for r in csv.DictReader(f)}
    jobs = []   # (method, display name, opts)
    for method in args.methods:
        if method == 'anchor' and args.configs:
            jobs += [('anchor', f'anchor-{args.tag}-{c}' if args.tag else f'anchor-{c}', dict(opts, config=c)) for c in args.configs]
        else:
            if method.startswith('pre:'):      # precomputed embedding (bench/gpu_baselines.py): score only
                jobs.append((method, method[4:], {})); continue
            jobs.append((method, method + (f'-{args.tag}' if args.tag and method in ('anchor', 'anchorcpu', 'anchormap', 'anchormapcpu') else ''), opts if method in ('anchor', 'anchorcpu', 'anchormap', 'anchormapcpu') else {}))
    for data in args.data:
        X = None
        for seed in (args.seeds if args.seeds else [args.seed]):
          for method, name, mopts in jobs:
            if (data, name, seed) in done:
                continue
            if X is None:
                X, labels = load(data)
            args.seed = seed; opts = mopts
            t0 = time.perf_counter()
            try:
                Y = np.asarray(run_method(method, X, dict(opts, _data=data) if method.startswith('pre:') else opts, args.seed), dtype=np.float32)
            except Exception as e:  # one failing method must not stop the batch
                print('FAILED', data, name, seed, repr(e)[:300], file=sys.stderr, flush=True)
                continue
            seconds = time.perf_counter() - t0
            if method.startswith('pre:'):
                seconds = json.load(open(os.path.join(RUNS, 'gpu_baselines.json')))[f'{data}/{method[4:]}']
            m = evaluate(X, Y, labels)
            try:    # full-resolution LCMC (side file: results files keep their columns)
                from metrics import lcmc_full
                lf = lcmc_full(X, Y)
                sidef = os.path.join(RUNS, 'lcmc_full.csv'); newf = not os.path.exists(sidef)
                with open(sidef, 'a') as fh:
                    if newf:
                        fh.write('results,data,method,seed,lcmc_full\n')
                    fh.write(f'{RESULTS},{data},{name},{args.seed},{lf:.5f}\n')
            except Exception as e:  # never let the extra metric stop a batch
                print('lcmc_full failed', repr(e)[:200], file=sys.stderr, flush=True)
            m = {'data': data, 'method': name, 'seed': args.seed, 'seconds': round(seconds, 2), **{k: round(v, 4) for k, v in m.items()},
                 'opts': json.dumps(opts)}
            print(json.dumps(m), flush=True)
            np.save(os.path.join(RUNS, f'{data}_{name}' + (f'_s{seed}' if seed else '') + '.npy'), Y)
            plot(Y, labels, os.path.join(RUNS, f'{data}_{name}' + (f'_s{seed}' if seed else '') + '.png'),
                 f"{data} · {name} · {seconds:.1f}s · T {m['trust']} C {m['cont']} kNN {m['knn_recall']} · Sp {m['spearman']} tri {m['triplet']}")
            append_row(os.path.join(RUNS, RESULTS), m)


if __name__ == '__main__':
    main()
