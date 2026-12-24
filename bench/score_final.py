"""Final scorer for the published tables (fixes from the 2026-12-07 metric audit), from saved embeddings
runs/<data>_<method>[_s<seed>].npy, appending to runs/final_scores.csv (one row per data/method/seed/file mtime).

Per dataset the data side is computed once and shared by every method (identical samples for all methods):
  - lcmc_raw    full-resolution LCMC, raw data space, k = 10, 5000 fixed query points (as bench/lcmc_space.py)
  - trust, knn10, spearman, demap: on fixed 10k-point subsamples (two when n > 10k, averaged);
      spearman over 2M fixed random pairs; DEMaP (Moon et al. 2019) = Spearman of shortest-path distances on the
      data 10-NN graph vs map distances, from min(2000, n_sub) fixed sources (was 300: +-.01 per dataset)
  - ari         k-means (k = #classes, n_init = 10) on the map vs the labels; only datasets with real classes
  - centroid_spearman  class-mean distances (data vs map); only datasets with real classes
Labels of scurve / swissroll / mammoth / torus are position bands, not classes: no cluster metrics there.

    python bench/score_final.py [--data 180|71|core|ext|all|names...] [--methods glob ...]
"""
import argparse, fnmatch, glob, os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load
import tables
RUNS = os.environ.get('BENCH_RUNS') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'runs')
OUT = os.path.join(RUNS, 'final_scores.csv')
COLS = ['data', 'method', 'seed', 'mtime', 'lcmc_raw', 'trust', 'knn10', 'spearman', 'demap', 'ari', 'centroid_spearman']
BANDS = {'scurve', 'swissroll', 'mammoth', 'torus'}
DEV = 'cuda'


def spearman(a, b):
    ra = a.argsort().argsort().double(); rb = b.argsort().argsort().double()
    ra -= ra.mean(); rb -= rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm()))


def ranks_of(d, nn):
    """Rank (1 = nearest) of each nn[i, j] in row i of d (self excluded via inf diagonal)."""
    out = torch.empty(nn.shape, dtype=torch.long, device=d.device)
    for s in range(0, d.shape[0], 1024):
        dr = d[s:s + 1024]; v = dr.gather(1, nn[s:s + 1024])
        out[s:s + 1024] = torch.stack([(dr < v[:, j:j + 1]).sum(1) + 1 for j in range(nn.shape[1])], 1)
    return out


def trust(dh, nn_l, k):
    n = dh.shape[0]
    pen = (ranks_of(dh, nn_l) - k).clamp_min(0).sum().double()
    return float(1 - 2.0 / (n * k * (2 * n - 3 * k - 1)) * pen)


class Side:
    """Data side of one evaluation subsample."""
    def __init__(self, X, idx, seed):
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra
        self.idx = torch.as_tensor(idx, device=DEV)
        x = X[self.idx]; n = len(idx); self.n = n
        dh = torch.cdist(x, x); dh.fill_diagonal_(float('inf'))
        v, i = dh.topk(10, largest=False); self.nn_h = i
        self.dh = dh
        g = csr_matrix((v.cpu().numpy().ravel(), (np.repeat(np.arange(n), 10), i.cpu().numpy().ravel())), shape=(n, n))
        rng = np.random.default_rng(seed)
        self.src = np.sort(rng.choice(n, min(2000, n), replace=False))
        geo = dijkstra(g, directed=False, indices=self.src).astype(np.float32)
        self.geo_ok = np.isfinite(geo) & (geo > 0)
        self.geo = torch.as_tensor(geo[self.geo_ok], device=DEV)
        self.geo_okt = torch.as_tensor(self.geo_ok, device=DEV)
        m = n * (n - 1) // 2
        gen = torch.Generator(device=DEV).manual_seed(seed)
        pk = torch.randint(0, n, (2, min(2_000_000, m) * 2), device=DEV, generator=gen)
        pk = pk[:, pk[0] != pk[1]][:, :min(2_000_000, m)]
        self.pairs = pk
        dh0 = dh.clone(); dh0.fill_diagonal_(0)
        self.a = dh0[pk[0], pk[1]]
        del dh0

    def score(self, Y):
        y = Y[self.idx]
        dl = torch.cdist(y, y); dl.fill_diagonal_(float('inf'))
        nn_l = dl.topk(10, largest=False).indices
        out = dict(trust=trust(self.dh, nn_l, 10),
                   knn10=float((nn_l[:, :, None] == self.nn_h[:, None, :]).any(2).float().mean()))
        dl.fill_diagonal_(0)
        out['spearman'] = spearman(self.a, dl[self.pairs[0], self.pairs[1]])
        lo = dl[torch.as_tensor(self.src, device=DEV)][self.geo_okt]
        out['demap'] = spearman(self.geo, lo)
        return out


def qknn(Z, q, k=10):
    out = []
    for s in range(0, len(q), 512):
        d = torch.cdist(Z[q[s:s + 512]], Z)
        d[torch.arange(len(q[s:s + 512]), device=DEV), q[s:s + 512]] = float('inf')
        out.append(d.topk(k, largest=False).indices)
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', nargs='+', default=['all'])
    ap.add_argument('--methods', nargs='+', default=tables.BASE + ['anchor-t-C2', 'anchor-x-*', 'anchorcpu-*', 'anchor-t-V_T',
                                                                    'anchor-t-W_T20S', 'anchor-u-U_F20S', 'anchor-e-D_NOLMC'])
    a = ap.parse_args()
    groups = {'core': list(tables.CORE), 'ext': list(tables.EXT)}
    groups['all'] = groups['core'] + groups['ext']
    groups['71'] = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets71.txt')).read().split()   # the earlier benchmark
    groups['180'] = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'datasets180.txt')).read().split()   # the published table
    data = groups.get(a.data[0], a.data) if len(a.data) == 1 else a.data
    done = set()
    if os.path.exists(OUT):
        done = set(map(tuple, pd.read_csv(OUT)[['data', 'method', 'seed', 'mtime']].astype(str).values))
    else:
        open(OUT, 'w').write(','.join(COLS) + '\n')
    for d in data:
        todo = []
        for f in sorted(glob.glob(os.path.join(RUNS, f'{d}_*.npy'))):
            stem = os.path.basename(f)[len(d) + 1:-4]
            m, seed = (stem.rsplit('_s', 1) if '_s' in stem and stem.rsplit('_s', 1)[1].isdigit() else (stem, '0'))
            mt = str(int(os.path.getmtime(f)))
            if any(fnmatch.fnmatch(m, p) for p in a.methods) and (d, m, seed, mt) not in done:
                todo.append((m, seed, mt, f))
        if not todo:
            continue
        try:
            Xn, lab = load(d)
        except Exception as e:
            print('skip', d, repr(e)[:100], flush=True); continue
        X = torch.as_tensor(np.asarray(Xn, np.float32), device=DEV); n = len(X)
        real = lab is not None and d not in BANDS and len(np.unique(lab)) > 1
        with torch.no_grad():
            q = torch.as_tensor(np.random.default_rng(0).choice(n, min(5000, n), replace=False), device=DEV)
            ref = qknn(X, q)
            sides = [Side(X, np.random.default_rng(s).choice(n, min(10000, n), replace=False), s) for s in ((0, 1) if n > 10000 else (0,))]
            if real:
                classes = np.unique(lab)
                ch = torch.as_tensor(np.stack([Xn[lab == c].mean(0) for c in classes]), dtype=torch.float32)
                iu2 = torch.triu_indices(len(classes), len(classes), 1)
                dch = torch.cdist(ch, ch)[iu2[0], iu2[1]]
            rows = []
            for m, seed, mt, f in todo:
                Yn = np.load(f).astype(np.float32)
                if Yn.shape[0] != n or not np.isfinite(Yn).all():
                    print('bad embedding', d, m, seed, Yn.shape, flush=True); continue
                Y = torch.as_tensor(Yn, device=DEV)
                r = dict(data=d, method=m, seed=seed, mtime=mt)
                r['lcmc_raw'] = float((ref[:, :, None] == qknn(Y, q)[:, None, :]).any(2).float().mean()) - 10 / (n - 1)
                sc = [s_.score(Y) for s_ in sides]
                for k_ in sc[0]:
                    r[k_] = float(np.mean([s_[k_] for s_ in sc]))
                if real:
                    from sklearn.cluster import KMeans
                    from sklearn.metrics import adjusted_rand_score
                    i0 = sides[0].idx.cpu().numpy()
                    r['ari'] = float(adjusted_rand_score(lab[i0], KMeans(len(classes), n_init=10, random_state=0).fit_predict(Yn[i0])))
                    cl = torch.as_tensor(np.stack([Yn[lab == c].mean(0) for c in classes]))
                    r['centroid_spearman'] = spearman(dch, torch.cdist(cl, cl)[iu2[0], iu2[1]])
                rows.append(','.join('' if r.get(c) is None else (f'{r[c]:.5f}' if isinstance(r[c], float) else str(r[c])) for c in COLS))
            del sides
        with open(OUT, 'a') as fh:
            fh.write('\n'.join(rows) + '\n')
        print(d, len(rows), 'rows', flush=True)


if __name__ == '__main__':
    main()
