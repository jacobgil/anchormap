"""Data for the landing page's "why" sections (writes runs/landing/why/):
  gallery/<d>.json  4000 fixed points per dataset, each method's map (12-bit, robust box, base64 uint16), labels,
                    and a distance probe: 96 anchor points (farthest-point sampling in the data) with the true
                    high-D distance of every shown point to each anchor, as a percentile (base64 uint8)
  index.json        dataset list, methods, per-dataset scores (from runs/final_scores.csv)
  groups.json       class-triplet test on every labelled dataset: for random class triples (a; b, c), does the map
                    order |a-b| vs |a-c| (class means) as the data does? plus nearest-class agreement
  shepard.json      rank-rank density (48 x 48) of data vs map pair distances for a few datasets
"""
import base64, json, os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench.data import load
from bench.landing_tables import CORE, EXT, VALX, TEST
OUT = 'runs/landing/why'
os.makedirs(OUT + '/gallery', exist_ok=True)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
METHODS = [('AnchorMap', os.environ.get('OURS', 'anchormap-q')), ('t-SNE', 'tsne'), ('UMAP', 'umap'), ('PaCMAP', 'pacmap'), ('DREAMS', 'dreams'),
           ('PCA', 'pca')]
GALLERY = [('mnist', 'MNIST', 'handwritten digits', 'digit'), ('fmnist', 'Fashion-MNIST', 'clothing photos', 'class'),
           ('kmnist', 'Kuzushiji-MNIST', 'cursive Japanese characters', 'character'),
           ('coil20', 'COIL-20', 'photos of 20 objects on a turntable', 'object'),
           ('pbmc10k', 'PBMC 10k', 'single-cell RNA-seq, blood cells', 'cell type'),
           ('pbmc3k', 'PBMC 3k', 'single-cell RNA-seq, blood cells', 'cell type'),
           ('dino_cifar100', 'CIFAR-100 (DINOv2)', 'image embeddings, 100 classes', 'class'),
           ('clip_cifar10', 'CIFAR-10 (CLIP)', 'image embeddings', 'class'),
           ('llm_dbpedia', 'DBpedia (LLM)', 'text embeddings of Wikipedia abstracts', 'topic'),
           ('llm_agnews', 'AG News (LLM)', 'text embeddings of news articles', 'topic'),
           ('news20', '20 Newsgroups', 'TF-IDF of forum posts', 'newsgroup'),
           ('har', 'Human activity', 'smartphone accelerometer features', 'activity'),
           ('covtype50k', 'Forest cover', 'cartographic variables', 'cover type'),
           ('mammoth', 'Mammoth', '3-D scan of a mammoth skeleton', 'body part'),
           ('swissroll', 'Swiss roll', 'a 2-D sheet rolled up in 3-D', 'position on the sheet'),
           ('hierarchy', 'Nested clusters', 'clusters within clusters', 'cluster'),
           ('tree', 'Branching tree', 'a branching trajectory', 'branch'),
           ('spheres', 'Nested spheres', 'small spheres inside a big one', 'sphere')]
BANDS = {'scurve', 'swissroll', 'mammoth', 'torus'}
NP = 4000; NA = 96
F = pd.read_csv('runs/final_scores.csv').drop_duplicates(['data', 'method', 'seed'], keep='last'); F = F[F.seed == 0]
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()

def fps(X, k, seed=0):
    """farthest-point sampling (k rows of X)"""
    rng = np.random.default_rng(seed); idx = [int(rng.integers(len(X)))]
    d = torch.cdist(X[idx[0]][None], X)[0]
    for _ in range(k - 1):
        j = int(d.argmax()); idx.append(j); d = torch.minimum(d, torch.cdist(X[j][None], X)[0])
    return np.array(idx)

index = []
shepard = {}
for d, title, desc, labname in GALLERY:
    if any(not os.path.exists(f'runs/{d}_{m}.npy') for _, m in METHODS):
        print('skip', d, [m for _, m in METHODS if not os.path.exists(f'runs/{d}_{m}.npy')], flush=True); continue
    X, y = load(d)[:2]; X = np.asarray(X, np.float32); n = len(X)
    sel = np.sort(np.random.default_rng(0).choice(n, min(NP, n), replace=False))
    Xs = torch.as_tensor(X[sel], device=DEV)
    anc = fps(Xs, NA)
    D = torch.cdist(Xs[anc], Xs)                                   # [NA, NP] true distances
    pct = (D.argsort(1).argsort(1).float() / (len(sel) - 1) * 255).round().to(torch.uint8).cpu().numpy()
    ent = dict(key=d, title=title, desc=desc, label=labname, n=int(n), dim=int(X.shape[1]), np=int(len(sel)),
               anchors=anc.tolist(), probe=b64(pct), maps={})
    for name, m in METHODS:
        Y = np.load(f'runs/{d}_{m}.npy').astype(np.float64)[sel]
        lo = np.percentile(Y, 0.5, 0); hi = np.percentile(Y, 99.5, 0)
        c = (lo + hi) / 2; s = (hi - lo).max() * 1.08
        Z = np.clip(((Y - c) / s + 0.5) * 4095, 0, 4095).round().astype(np.uint16)
        ent['maps'][name] = b64(Z)
    yy = np.asarray(y)[sel] if y is not None else np.zeros(len(sel))
    if yy.dtype.kind == 'f' and len(np.unique(yy)) > 30:
        q = (yy - yy.min()) / max(np.ptp(yy), 1e-12); ent['labels'] = b64((q * 255).round().astype(np.uint8)); ent['continuous'] = True
    else:
        u, inv = np.unique(yy, return_inverse=True); ent['labels'] = b64(inv.astype(np.uint8)); ent['continuous'] = False
        ent['classes'] = int(len(u))
    json.dump(ent, open(f'{OUT}/gallery/{d}.json', 'w'), separators=(',', ':'))
    sc = {}
    for name, m in METHODS:
        r = F[(F.data == d) & (F.method == m)]
        if len(r):
            r = r.iloc[0]; sc[name] = {k: (None if pd.isna(r[k]) else round(float(r[k]), 4)) for k in ['lcmc_raw', 'trust', 'spearman', 'demap']}
    index.append(dict(key=d, title=title, desc=desc, n=int(n), dim=int(X.shape[1]), scores=sc))
    # rank-rank density of pair distances (200k random pairs over all n points)
    if d in ('mnist', 'pbmc10k', 'llm_dbpedia', 'hierarchy', 'mammoth', 'dino_cifar100'):
        g = np.random.default_rng(3); pi = g.integers(0, n, (2, 200000)); pi = pi[:, pi[0] != pi[1]]
        Xt = torch.as_tensor(X, device=DEV)
        dx = torch.cat([(Xt[pi[0, s:s + 20000]] - Xt[pi[1, s:s + 20000]]).norm(dim=1) for s in range(0, pi.shape[1], 20000)])
        rx = (dx.argsort().argsort().float() / len(dx) * 48).long().clamp_max(47)
        shepard[d] = {}
        for name, m in METHODS:
            Y = torch.as_tensor(np.load(f'runs/{d}_{m}.npy').astype(np.float32), device=DEV)
            dy = (Y[pi[0]] - Y[pi[1]]).norm(dim=1)
            ry = (dy.argsort().argsort().float() / len(dy) * 48).long().clamp_max(47)
            H = torch.bincount(rx * 48 + ry, minlength=48 * 48).reshape(48, 48).float()
            rho = float(np.corrcoef(rx.cpu().numpy(), ry.cpu().numpy())[0, 1])
            shepard[d][name] = dict(h=(H / H.max() * 255).round().to(torch.uint8).cpu().numpy().reshape(-1).tolist(), rho=round(rho, 3))
        del Xt
    print(d, 'ok', flush=True)
json.dump(dict(methods=[m for m, _ in METHODS], datasets=index), open(f'{OUT}/index.json', 'w'), separators=(',', ':'))
json.dump(shepard, open(f'{OUT}/shepard.json', 'w'), separators=(',', ':'))

# class-triplet test and nearest-class agreement over every labelled dataset
rows = []
for d in CORE + EXT + VALX + TEST:
    if d in BANDS:
        continue
    try:
        X, y = load(d)[:2]
    except Exception as e:
        print('skip', d, e); continue
    if y is None:
        continue
    y = np.asarray(y); u = np.unique(y)
    if len(u) < 3 or y.dtype.kind == 'f' and len(u) > 30:
        continue
    X = np.asarray(X, np.float32)
    cx = np.stack([X[y == c].mean(0) for c in u]); dcx = np.linalg.norm(cx[:, None] - cx[None], axis=2)
    k = len(u); g = np.random.default_rng(0)
    tri = g.integers(0, k, (20000, 3)); tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 0] != tri[:, 2]) & (tri[:, 1] != tri[:, 2])]
    truth = dcx[tri[:, 0], tri[:, 1]] < dcx[tri[:, 0], tri[:, 2]]
    np.fill_diagonal(dcx, np.inf); nn_true = dcx.argmin(1)
    for name, m in METHODS + [('openTSNE', 'tsne')][:0]:
        f = f'runs/{d}_{m}.npy'
        if not os.path.exists(f):
            continue
        Y = np.load(f).astype(np.float64)
        cy = np.stack([Y[y == c].mean(0) for c in u]); dcy = np.linalg.norm(cy[:, None] - cy[None], axis=2)
        acc = float(((dcy[tri[:, 0], tri[:, 1]] < dcy[tri[:, 0], tri[:, 2]]) == truth).mean())
        np.fill_diagonal(dcy, np.inf)
        nn_acc = float((dcy.argmin(1) == nn_true).mean())
        rows.append(dict(data=d, method=name, k=k, triplet=round(acc, 4), nearest=round(nn_acc, 4)))
    print('groups', d, k, flush=True)
G = pd.DataFrame(rows)
G.to_csv('runs/landing/groups.csv', index=False)
summ = G.groupby('method')[['triplet', 'nearest']].mean().round(4)
summ['datasets'] = G.groupby('method').size()
print(summ.sort_values('triplet', ascending=False).to_string())
json.dump(dict(summary=summ.reset_index().to_dict('records'), rows=rows), open(f'{OUT}/groups.json', 'w'), separators=(',', ':'))
print('EXIT')
