"""Data for the landing page's group-distance figure and rank-rank densities (writes runs/landing/why/):
  pairs.json    per labelled gallery dataset (<= 30 groups): group names, sizes, and the true distances between
                group means in the data (scaled to max 1). The page computes the map's group means from the
                gallery points.
  shepard.json  rank-rank density (48 x 48) of data vs map distances for 200k random pairs, every gallery dataset.
CPU only (numpy). Run after bench/landing_why.py (reads its index.json for the dataset list)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench.data import load
OUT = 'runs/landing/why'
METHODS = [('AnchorMap', os.environ.get('OURS', 'anchormap-q')), ('t-SNE', 'tsne'), ('UMAP', 'umap'), ('PaCMAP', 'pacmap'),
           ('DREAMS', 'dreams'), ('PCA', 'pca')]
NAMES = {
    'pbmc3k': ['CD4 T', 'CD14 monocytes', 'B', 'CD8 T', 'NK', 'FCGR3A monocytes', 'dendritic', 'megakaryocytes'],
    'mnist': [str(i) for i in range(10)],
    'fmnist': ['T-shirt', 'trouser', 'pullover', 'dress', 'coat', 'sandal', 'shirt', 'sneaker', 'bag', 'ankle boot'],
    'kmnist': ['o', 'ki', 'su', 'tsu', 'na', 'ha', 'ma', 'ya', 're', 'wo'],
    'clip_cifar10': ['airplane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck'],
    'llm_agnews': ['world', 'sports', 'business', 'sci/tech'],
    'llm_dbpedia': ['company', 'school', 'artist', 'athlete', 'politician', 'transport', 'building', 'natural place',
                    'village', 'animal', 'plant', 'album', 'film', 'book'],
    'news20': ['alt.atheism', 'comp.graphics', 'comp.os.ms-windows', 'comp.sys.ibm.pc', 'comp.sys.mac', 'comp.windows.x',
               'misc.forsale', 'rec.autos', 'rec.motorcycles', 'rec.sport.baseball', 'rec.sport.hockey', 'sci.crypt',
               'sci.electronics', 'sci.med', 'sci.space', 'soc.religion.christian', 'talk.politics.guns',
               'talk.politics.mideast', 'talk.politics.misc', 'talk.religion.misc'],
    'covtype50k': ['spruce/fir', 'lodgepole pine', 'ponderosa pine', 'cottonwood/willow', 'aspen', 'douglas-fir', 'krummholz'],
    'hierarchy': [f'family {f + 1} · {s + 1}' for f in range(5) for s in range(4)] +
                 ['rare, in family 1', 'rare, in family 4', 'rare, between 2 and 3', 'rare, between 3 and 5'],
    'spheres': [f'small sphere {i + 1}' for i in range(10)] + ['enclosing sphere'],
    'tree': [f'branch {i + 1}' for i in range(12)],
    'coil20': [f'object {i + 1}' for i in range(20)],
    'mammoth': [f'band {i + 1}' for i in range(8)],
}
idx = json.load(open(f'{OUT}/index.json'))
pairs, shepard = {}, {}
for ent in idx['datasets']:
    d = ent['key']
    X, y = load(d)[:2]; X = np.asarray(X, np.float32); n = len(X)
    if y is not None:
        y = np.asarray(y); u, inv = np.unique(y, return_inverse=True)
        if 3 <= len(u) <= 30 and not (y.dtype.kind == 'f' and len(u) > 30):
            cx = np.stack([X[inv == c].mean(0) for c in range(len(u))])
            D = np.linalg.norm(cx[:, None] - cx[None], axis=2); D /= D.max()
            names = NAMES.get(d, [f'group {i + 1}' for i in range(len(u))])
            assert len(names) == len(u), (d, len(names), len(u))
            pairs[d] = dict(names=names, size=np.bincount(inv).tolist(), D=np.round(D, 4).tolist())
    g = np.random.default_rng(3); pi = g.integers(0, n, (2, 200000)); pi = pi[:, pi[0] != pi[1]]
    dx = np.concatenate([np.linalg.norm(X[pi[0, s:s + 20000]] - X[pi[1, s:s + 20000]], axis=1) for s in range(0, pi.shape[1], 20000)])
    rk = lambda v: np.minimum((np.argsort(np.argsort(v, kind='stable'), kind='stable') * 48) // len(v), 47)
    rx = rk(dx); shepard[d] = {}
    for name, m in METHODS:
        Y = np.load(f'runs/{d}_{m}.npy').astype(np.float64)
        ry = rk(np.linalg.norm(Y[pi[0]] - Y[pi[1]], axis=1))
        H = np.bincount(rx * 48 + ry, minlength=48 * 48).astype(np.float64)
        shepard[d][name] = dict(h=np.round(H / H.max() * 255).astype(int).tolist(), rho=round(float(np.corrcoef(rx, ry)[0, 1]), 3))
    print(d, 'ok', d in pairs, flush=True)
json.dump(pairs, open(f'{OUT}/pairs.json', 'w'), separators=(',', ':'))
json.dump(shepard, open(f'{OUT}/shepard.json', 'w'), separators=(',', ':'))
print('EXIT')
