"""Benchmark datasets. Each loader returns (X float32 [n, d], labels int [n] or None)."""
import gzip
import os
import urllib.request

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
FASHION = 'http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/'
MNIST = 'https://storage.googleapis.com/cvdf-datasets/mnist/'


def _idx(url, name, prefix):
    os.makedirs(ROOT, exist_ok=True)
    path = os.path.join(ROOT, prefix + name)
    if not os.path.exists(path):
        req = urllib.request.Request(url + name, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as r, open(path + '.part', 'wb') as f:
            f.write(r.read())
        os.replace(path + '.part', path)
    with gzip.open(path, 'rb') as f:
        raw = f.read()
    ndim = raw[3]
    shape = [int.from_bytes(raw[4 + 4 * i:8 + 4 * i], 'big') for i in range(ndim)]
    return np.frombuffer(raw, np.uint8, offset=4 + 4 * ndim).reshape(shape)


def _mnist_like(url, prefix):
    xs, ys = [], []
    for split in ('train', 't10k'):
        xs.append(_idx(url, f'{split}-images-idx3-ubyte.gz', prefix).reshape(-1, 784))
        ys.append(_idx(url, f'{split}-labels-idx1-ubyte.gz', prefix))
    return np.concatenate(xs).astype(np.float32) / 255.0, np.concatenate(ys).astype(np.int64)


def fashion_mnist():
    return _mnist_like(FASHION, 'fashion-')


def mnist():
    return _mnist_like(MNIST, 'mnist-')


def cifar10():
    """CIFAR-10 ResNet-50 features (train + test, 60k x 2048), from the earlier benchmark."""
    a = np.load(os.path.join(ROOT, 'CIFAR10-resnet50.npy'), allow_pickle=True).item()
    return np.concatenate([a['X_train'], a['X_test']]).astype(np.float32), np.concatenate([a['y_train'], a['y_test']]).astype(np.int64)


def mammoth():
    """3-D mammoth point cloud (global-structure test). Labels: 8 height x length bands, for colour
    and the class-centroid metric only."""
    import json
    X = np.asarray(json.load(open(os.path.join(ROOT, 'mammoth_3d.json'))), dtype=np.float32)
    q = lambda v, k: np.minimum((np.argsort(np.argsort(v)) * k) // len(v), k - 1)
    return X, (q(X[:, 0], 4) * 2 + q(X[:, 1], 2)).astype(np.int64)


KMNIST = 'http://codh.rois.ac.jp/kmnist/dataset/kmnist/'


def kmnist():
    """Kuzushiji-MNIST 70k (OpenML copy: the CODH site refuses scripted downloads), pixels / 255 like mnist."""
    d = _fetch_openml('Kuzushiji-MNIST', version=1, as_frame=False, parser='auto', data_home=os.path.join(ROOT, 'sklearn'))
    _, y = np.unique(np.asarray(d.target), return_inverse=True)
    return np.asarray(d.data, dtype=np.float32) / 255.0, y.astype(np.int64)


def pbmc3k():
    """PBMC 3k (scanpy's processed version: scaled expression of highly variable genes; Louvain cell types)."""
    import h5py
    with h5py.File(os.path.join(ROOT, 'pbmc3k_processed.h5ad'), 'r') as f:
        # Single-cell practice: the top-50 PCA representation (scanpy's X_pca), not the noisy scaled genes.
        obsm = f['obsm']
        X = np.asarray(obsm['X_pca'] if isinstance(obsm, h5py.Group) else obsm[()]['X_pca'], dtype=np.float32)
        obs = f['obs']
        if isinstance(obs, h5py.Group):  # newer AnnData layout
            lv = obs['louvain']
            codes = np.asarray(lv['codes'] if isinstance(lv, h5py.Group) else lv)
        else:  # older layout: a structured array with the category codes
            codes = np.asarray(obs[()]['louvain'])
    return X, codes.astype(np.int64)


def _manifold(maker, n=20000):
    X, t = maker(n, noise=0.05, random_state=0)
    return X.astype(np.float32), np.minimum((np.argsort(np.argsort(t)) * 8) // n, 7).astype(np.int64)


def scurve():
    from sklearn.datasets import make_s_curve
    return _manifold(make_s_curve)


def swissroll():
    from sklearn.datasets import make_swiss_roll
    return _manifold(make_swiss_roll)


def hierarchy(n=100_000, d=50, seed=0):
    """Synthetic hierarchy with planted rare clusters: 5 families x 4 subtypes (well populated) plus
    4 rare clusters (0.2-0.5% of the points each), two of them between families. Labels: the 24 clusters."""
    rng = np.random.default_rng(seed)
    fam = rng.normal(0, 10, (5, d))
    centres = [f + rng.normal(0, 3, d) for f in fam for _ in range(4)]
    centres += [fam[0] + rng.normal(0, 3, d), fam[3] + rng.normal(0, 3, d),
                (fam[1] + fam[2]) / 2 + rng.normal(0, 1, d), (fam[2] + fam[4]) / 2 + rng.normal(0, 1, d)]
    share = np.r_[np.full(20, 1.0), [0.005, 0.003, 0.004, 0.002]]
    share[:20] = (1 - share[20:].sum()) / 20
    counts = rng.multinomial(n, share)
    X = np.concatenate([rng.normal(c, 1.0, (m, d)) for c, m in zip(centres, counts)]).astype(np.float32)
    y = np.repeat(np.arange(len(counts)), counts).astype(np.int64)
    p = rng.permutation(n)
    return X[p], y[p]


def hierarchy1m():
    return hierarchy(1_000_000)


def hierarchy2m():
    return hierarchy(2_000_000)


def coil20():
    """COIL-20 (processed): 20 objects x 72 rotations, 128x128 grey images (closed loops)."""
    import io, re, zipfile
    from PIL import Image
    z = zipfile.ZipFile(os.path.join(ROOT, 'raw', 'coil-20-proc.zip'))
    names = sorted(n for n in z.namelist() if n.endswith('.png'))
    X = np.stack([np.asarray(Image.open(io.BytesIO(z.read(n))).convert('L'), np.float32).ravel() / 255 for n in names])
    y = np.array([int(re.search(r'obj(\d+)__', n).group(1)) - 1 for n in names])
    return X, y


def news20():
    """20 Newsgroups (all, headers/footers/quotes removed): TF-IDF -> SVD-100, rows L2-normalised."""
    from sklearn.datasets import fetch_20newsgroups
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    d = fetch_20newsgroups(subset='all', remove=('headers', 'footers', 'quotes'), data_home=os.path.join(ROOT, 'sklearn'))
    T = TfidfVectorizer(max_features=20000, min_df=5, sublinear_tf=True, stop_words='english').fit_transform(d.data)
    keep = np.asarray(T.sum(1)).ravel() > 0
    Z = TruncatedSVD(100, random_state=0).fit_transform(T[keep])
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
    return Z.astype(np.float32), d.target[keep].astype(np.int64)


def covtype():
    """Forest covertype (581k x 54, standardised; 7 imbalanced classes). Scale test on real data."""
    from sklearn.datasets import fetch_covtype
    d = fetch_covtype(data_home=os.path.join(ROOT, 'sklearn'))
    X = d.data.astype(np.float32)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    return X, (d.target - 1).astype(np.int64)


def spheres(d=101, per=1000, big=10000, seed=0):
    """Nested spheres (Moor et al. 2020, topological autoencoders): 10 small spheres (r=5) inside a
    large one (r=25) in 101-D. Labels: sphere index (10 = the enclosing sphere)."""
    rng = np.random.default_rng(seed)
    def sph(m, r):
        v = rng.normal(size=(m, d)); return r * v / np.linalg.norm(v, axis=1, keepdims=True)
    shifts = rng.normal(0, 10 / np.sqrt(d), (10, d))
    X = [sph(per, 5) + shifts[i] for i in range(10)] + [sph(big, 25)]
    y = np.repeat(np.arange(11), [per] * 10 + [big])
    X = np.concatenate(X).astype(np.float32); p = rng.permutation(len(X))
    return X[p], y[p]


def tree(d=100, branches=12, per=2000, seed=0):
    """Branching tree (PHATE-style): each branch is a smooth random path starting at a random point
    of an earlier branch, plus noise. Labels: branch."""
    rng = np.random.default_rng(seed)
    paths = []
    for b in range(branches):
        start = np.zeros(d) if b == 0 else paths[rng.integers(b)][rng.integers(per // 2, per)]
        steps = np.cumsum(rng.normal(0, 1, (per, d)) * 0.02 + rng.normal(0, 1, d) * 0.08, axis=0)
        paths.append(start + steps)
    X = np.concatenate(paths) + rng.normal(0, 0.15, (branches * per, d))
    y = np.repeat(np.arange(branches), per)
    X = X.astype(np.float32); p = rng.permutation(len(X))
    return X[p], y[p]


def _fetch_openml(*a, **k):
    """sklearn's fetch_openml via openml.org (api.openml.org served HTML pages on 2026-12-01)."""
    import sklearn.datasets._openml as om
    om._OPENML_PREFIX = os.environ.get('OPENML_PREFIX', 'https://openml.org/')
    return om.fetch_openml(*a, **k)


def _openml(name, version=1):
    """OpenML dataset (cached under data/sklearn), standardised features, integer labels."""
    fetch_openml = _fetch_openml
    d = fetch_openml(name, version=version, as_frame=False, parser='auto', data_home=os.path.join(ROOT, 'sklearn'))
    X = np.asarray(d.data, dtype=np.float32)
    if np.isnan(X).any():   # missing values (MiceProtein): column means
        X = np.where(np.isnan(X), np.nanmean(X, 0), X)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    _, y = np.unique(np.asarray(d.target), return_inverse=True)
    return X, y.astype(np.int64)


# Held-out benchmark (not used for any tuning decision before the method is frozen).
def usps():
    return _openml('usps')


def isolet():
    return _openml('isolet')


def letter():
    return _openml('letter')


def har():
    return _openml('har')


# Extended-suite split (fixed before any run on them):
DEV_EXT = ['digits', 'optdigits', 'semeion', 'mfeat', 'segment', 'waveform', 'texture', 'cnae9', 'yeast', 'eeg',
           'wallrobot', 'plants', 'artchar', 'olivetti', 'torus', 'blobs_density', 'rings', 'gauss_line', 'magic', 'emnist']
HELDOUT2 = ['pendigits', 'satimage', 'gasdrift', 'micromass', 'shuttle', 'indianpines', 'mfeatpix',
            'japvowels', 'fotp', 'bioresponse']   # used 2026-12-01 to freeze X_MS1L4
# Held-out set 3 (fixed 2026-12-01 before any run on them; covtype was only ever timed, never scored).
HELDOUT3 = ['kmnist', 'covtype50k', 'spambase', 'steel', 'miceprotein', 'madelon', 'vehicle', 'ozone', 'pbmc10k']
# Held-out set 4 (fixed 2026-12-04 before any run on them; for the batch-18 decisions: MiCS heads, graph construction).
HELDOUT4 = ['svhn20k', 'devanagari30k', 'dilbert', 'christine', 'qsar', 'cardio', 'wdbc', 'ionosphere']

# ---- Extended suite (2026-11-29): more real tabular/image/text sets, synthetic structure tests. ----
def _om(name, version=1, cap=None, seed=0):
    X, y = _openml(name, version)
    if cap and len(X) > cap:
        p = np.random.default_rng(seed).choice(len(X), cap, replace=False)
        X, y = X[p], y[p]
    keep = X.std(0) > 1e-5
    return X[:, keep], y


def _uniq_rows(X, y):
    """Drop exact duplicate rows (several OpenML sets have many; they break neighbour statistics)."""
    _, i = np.unique(X, axis=0, return_index=True)
    i = np.sort(i)
    return X[i], y[i]


EXT_OPENML = {  # key: (OpenML name, cap)
    'pendigits': ('pendigits', None), 'satimage': ('satimage', None), 'optdigits': ('optdigits', None),
    'semeion': ('semeion', None), 'mfeat': ('mfeat-factors', None), 'segment': ('segment', None),
    'gasdrift': ('gas-drift', None), 'magic': ('MagicTelescope', None), 'waveform': ('waveform-5000', None),
    'texture': ('texture', None), 'micromass': ('micro-mass', None), 'cnae9': ('cnae-9', None),
    'shuttle': ('shuttle', None), 'yeast': ('yeast', None), 'eeg': ('eeg-eye-state', None),
    'mfeatpix': ('mfeat-pixel', None), 'wallrobot': ('wall-robot-navigation', None),
    'plants': ('one-hundred-plants-texture', None),
    'artchar': ('artificial-characters', None), 'indianpines': ('Indian_pines', None),
    'olivetti': ('Olivetti_Faces', None),
    'emnist': ('emnist_balanced', 40000), 'japvowels': ('JapaneseVowels', None),
    'fotp': ('first-order-theorem-proving', None), 'bioresponse': ('Bioresponse', None),
    # held-out set 3
    'spambase': ('spambase', None), 'steel': ('steel-plates-fault', None), 
    'madelon': ('madelon', None), 'vehicle': ('vehicle', None), 'ozone': ('ozone-level-8hr', None),
    # held-out set 4
    'svhn20k': ('SVHN', 20000), 'devanagari30k': ('Devnagari-Script', 30000), 'dilbert': ('dilbert', None),
    'christine': ('christine', None), 'qsar': ('qsar-biodeg', None), 'cardio': ('cardiotocography', None),
    'wdbc': ('wdbc', None), 'ionosphere': ('ionosphere', None),
    # further OpenML sets of the 180-dataset benchmark
    'nx_mfourier': ('mfeat-fourier', None), 'nx_mkarhunen': ('mfeat-karhunen', None), 'nx_mzernike': ('mfeat-zernike', None),
    'nx_mfactors': ('mfeat-factors', None), 'nx_vowel': ('vowel', None), 'nx_scene': ('scene', None), 'nx_wilt': ('wilt', None),
    'nx_phishing': ('PhishingWebsites', None), 'nx_gesture': ('GesturePhaseSegmentationProcessed', None),
    'nx_jannis': ('jannis', 30000), 'nx_helena': ('helena', 30000), 'nx_volkert': ('volkert', 30000), 'nx_fabert': ('fabert', None),
    'nx_jasmine': ('jasmine', None), 'nx_sylvine': ('sylvine', None), 'nx_gisette': ('gisette', None),
    'nx_hiva': ('hiva_agnostic', None), 'nx_ada': ('ada_agnostic', None), 'nx_sylva': ('sylva_agnostic', None),
    'nx_nomao': ('nomao', 30000), 'nx_pol': ('pol', None), 'nx_house16h': ('house_16H', None), 'nx_kin8nm': ('kin8nm', None),
    'nx_cpuact': ('cpu_act', None), 'nx_wind': ('wind', None), 'nx_elevators': ('elevators', None), 'nx_ailerons': ('ailerons', None),
    'nx_bank32nh': ('bank32nh', None), 'nx_puma32h': ('puma32H', None), 'nx_collins': ('collins', None),
    'nx_walking': ('walking-activity', 30000), 'nx_numerai': ('numerai28.6', 30000), 'nx_higgs': ('higgs', 30000),
    'nx_australian': ('Australian', None), 'nx_churn': ('churn', None), 'nx_robert': ('robert', None),
    'nx_guillermo': ('guillermo', None), 'nx_riccardo': ('riccardo', None), 'nx_cifar10s': ('CIFAR_10_small', None),
    'nx_stl10': ('STL-10', 13000),
}


def _ext(key):
    name, cap = EXT_OPENML[key]
    return lambda: _uniq_rows(*_om(name, cap=cap))


def digits():
    from sklearn.datasets import load_digits
    d = load_digits()
    return _uniq_rows(d.data.astype(np.float32), d.target.astype(np.int64))


def _embed(Z, d=50, noise=0.0, seed=0):
    """Random isometric embedding of low-D coordinates into d dimensions (+ isotropic noise)."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(d, Z.shape[1])))
    return (Z @ Q.T + rng.normal(0, noise, (len(Z), d))).astype(np.float32)


def torus(n=20000, seed=0):
    """Torus surface (R=3, r=1) in 50-D with small noise. Labels: 8 bands of the big angle."""
    rng = np.random.default_rng(seed)
    u, v = rng.uniform(0, 2 * np.pi, (2, n))
    Z = np.c_[(3 + np.cos(v)) * np.cos(u), (3 + np.cos(v)) * np.sin(u), np.sin(v)]
    return _embed(Z, noise=0.05, seed=seed), (u / (2 * np.pi) * 8).astype(np.int64)


def blobs_density(n=20000, d=50, seed=0):
    """Eight Gaussian clusters with 20x different spreads and 10x different sizes (density test)."""
    rng = np.random.default_rng(seed)
    sizes = np.round(np.geomspace(1, 10, 8) / np.geomspace(1, 10, 8).sum() * n).astype(int)
    sig = np.geomspace(0.25, 5, 8)
    C = rng.normal(0, 12, (8, d))
    X = np.concatenate([rng.normal(C[i], sig[i], (m, d)) for i, m in enumerate(sizes)]).astype(np.float32)
    y = np.repeat(np.arange(8), sizes)
    p = rng.permutation(len(X)); return X[p], y[p]


def rings(n=20000, seed=0):
    """Two linked circles plus a third ring around them in 3-D, embedded in 50-D (topology test)."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 2 * np.pi, n); g = rng.integers(0, 3, n)
    Z = np.zeros((n, 3))
    m = g == 0; Z[m] = np.c_[np.cos(t[m]), np.sin(t[m]), 0 * t[m]]
    m = g == 1; Z[m] = np.c_[1 + np.cos(t[m]), 0 * t[m], np.sin(t[m])]
    m = g == 2; Z[m] = np.c_[0.5 + 4 * np.cos(t[m]), 4 * np.sin(t[m]), 0.5 + 0 * t[m]]
    Z += rng.normal(0, 0.05, Z.shape)
    return _embed(Z, seed=seed), g.astype(np.int64)


def gauss_line(n=20000, d=50, seed=0):
    """Ten Gaussian clusters with centres evenly spaced on a line (global ordering test; labels = order)."""
    rng = np.random.default_rng(seed)
    dirv = rng.normal(size=d); dirv /= np.linalg.norm(dirv)
    y = rng.integers(0, 10, n)
    X = (y[:, None] * 6.0 * dirv + rng.normal(0, 1, (n, d))).astype(np.float32)
    return X, y.astype(np.int64)





def miceprotein():
    """Mice protein expression (1080 x 77 proteins; 8 classes). Genotype/treatment/behaviour columns (which define the
    class) dropped, missing values = column means, standardised."""
    d = _fetch_openml('MiceProtein', version=1, as_frame=True, parser='auto', data_home=os.path.join(ROOT, 'sklearn'))
    F = d.data.select_dtypes('number')
    X = F.to_numpy(np.float32)
    X = np.where(np.isnan(X), np.nanmean(X, 0), X)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    _, y = np.unique(np.asarray(d.target), return_inverse=True)
    return _uniq_rows(X, y.astype(np.int64))


def covtype50k(seed=0):
    """Covertype, a fixed random 50k subsample (all baselines can run it)."""
    X, y = covtype()
    p = np.sort(np.random.default_rng(seed).choice(len(X), 50000, replace=False))
    return _uniq_rows(X[p], y[p])


PBMC10K = 'https://cf.10xgenomics.com/samples/cell-exp/3.0.0/pbmc_10k_v3/pbmc_10k_v3_filtered_feature_bc_matrix.h5'


def pbmc10k():
    """10x PBMC 10k v3 (11.7k cells): library-size normalised, log1p, 2000 most variable genes, scaled (clip 10),
    top-50 PCA (single-cell practice, as pbmc3k). No labels."""
    import urllib.request
    import h5py
    from scipy.sparse import csc_matrix
    path = os.path.join(ROOT, 'pbmc_10k_v3.h5')
    if not os.path.exists(path):
        req = urllib.request.Request(PBMC10K, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as r, open(path + '.part', 'wb') as f:
            f.write(r.read())
        os.replace(path + '.part', path)
    with h5py.File(path, 'r') as f:
        g = f['matrix']
        M = csc_matrix((g['data'][:], g['indices'][:], g['indptr'][:]), shape=tuple(g['shape'][:]))  # genes x cells
    C = M.T.tocsr().astype(np.float32)
    lib = np.asarray(C.sum(1)).ravel()
    C = C.multiply(1e4 / lib[:, None]).tocsr(); C.data = np.log1p(C.data)
    mu = np.asarray(C.mean(0)).ravel(); var = np.asarray(C.multiply(C).mean(0)).ravel() - mu ** 2
    top = np.argsort(var)[::-1][:2000]
    X = C[:, top].toarray()
    X = np.clip((X - X.mean(0)) / (X.std(0) + 1e-6), -10, 10)
    X -= X.mean(0)
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    return (U[:, :50] * S[:50]).astype(np.float32), None














LOADERS_EXT = {k: _ext(k) for k in EXT_OPENML}
LOADERS_EXT.update(miceprotein=miceprotein, covtype50k=covtype50k, pbmc10k=pbmc10k)
LOADERS_EXT.update(digits=digits, torus=torus, blobs_density=blobs_density, rings=rings, gauss_line=gauss_line)


LOADERS = {'fmnist': fashion_mnist, 'mnist': mnist, 'cifar10': cifar10, 'mammoth': mammoth, 'kmnist': kmnist,
           'pbmc3k': pbmc3k, 'scurve': scurve, 'swissroll': swissroll, 'hierarchy': hierarchy,
           'hierarchy1m': hierarchy1m, 'hierarchy2m': hierarchy2m,
           'coil20': coil20, 'news20': news20, 'covtype': covtype, 'spheres': spheres, 'tree': tree,
           'usps': usps, 'isolet': isolet, 'letter': letter, 'har': har, **LOADERS_EXT}


def load(name):
    cache = os.path.join(ROOT, f'{name}.npz')
    if os.path.exists(cache):
        z = np.load(cache)
        return z['X'], (z['y'] if 'y' in z else None)
    if name.startswith('d2_'):   # loaders in bench/data_d2.py, imported only here
        import importlib.util
        spec = importlib.util.spec_from_file_location('bench_data_d2', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data_d2.py'))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        X, y = mod.load_raw(name)
    else:
        X, y = LOADERS[name]()
    np.savez(cache, X=X, **({'y': y} if y is not None else {}))
    return X, y
