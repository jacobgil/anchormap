"""Datasets named "d2_*": added to widen the benchmark beyond OpenML tabular / classic image sets.

Imported lazily by bench/data.py load() only for names starting with ``d2_`` (and only when the .npz cache under
data/ is missing), so nothing here can affect the older datasets. Each loader returns (X float32 [n, d], y int64 [n]
or None). Raw downloads go to data/d2_raw/<name>/ (shared archives: data/d2_raw/_<archive>/). Downloads are treated
as data only: nothing is executed, no pickles are loaded (np.load(..., allow_pickle=False), scipy loadmat, h5py, csv).

Conventions (same as bench/data.py): subsample to at most CAP = 30000 rows with
np.random.default_rng(0).choice(n, CAP, replace=False); tabular features standardised and constant columns dropped;
pixels / 255; single-cell = library-size normalise, log1p, 2000 most variable genes, scale (clip 10), PCA-50
(or, for a few sets, the log-normalised 1000 most variable genes); exact duplicate rows dropped.
"""
import gzip
import io
import os
import re
import shutil
import subprocess
import time
import urllib.request
import zipfile

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
RAW = os.path.join(ROOT, 'd2_raw')
UA = {'User-Agent': 'Mozilla/5.0'}
CAP = 30000

REG = {}  # name -> dict(fn, domain, src, lic, prep)


def _reg(name, domain, src, lic, prep):
    def deco(fn):
        REG['d2_' + name] = dict(fn=fn, domain=domain, src=src, lic=lic, prep=prep)
        return fn
    return deco


# ---------------------------------------------------------------- helpers
def _get(sub, url, fname=None, nbytes=None):
    """Download url to data/d2_raw/<sub>/<fname> (once). nbytes: only the first nbytes (HTTP Range)."""
    d = os.path.join(RAW, sub)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, fname or url.split('/')[-1].split('?')[0])
    if os.path.exists(path):
        return path
    h = dict(UA)
    if nbytes:
        h['Range'] = f'bytes=0-{nbytes - 1}'
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=h)
            with urllib.request.urlopen(req, timeout=120) as r, open(path + '.part', 'wb') as f:
                shutil.copyfileobj(r, f, 1 << 20)
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    os.replace(path + '.part', path)
    return path


def _sub(X, y=None, cap=CAP, seed=0):
    if len(X) > cap:
        p = np.random.default_rng(seed).choice(len(X), cap, replace=False)
        X = X[p]
        y = y[p] if y is not None else None
    return X, y


def _lab(v):
    _, y = np.unique(np.asarray(v), return_inverse=True)
    return y.astype(np.int64).ravel()


def _uniq(X, y):
    _, i = np.unique(X, axis=0, return_index=True)
    i = np.sort(i)
    return X[i], (y[i] if y is not None else None)


def _std(X):
    X = np.asarray(X, dtype=np.float32)
    if np.isnan(X).any():
        X = np.where(np.isnan(X), np.nanmean(X, 0), X)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    return X[:, X.std(0) > 1e-5]


def _tab(X, y, cap=CAP):
    """Tabular convention of bench/data.py::_om + _uniq_rows."""
    X = np.asarray(X, dtype=np.float32)
    y = None if y is None else _lab(y)
    X, y = _sub(X, y, cap)
    return _uniq(_std(X), y)


def _out(X, y):
    X = np.ascontiguousarray(X, dtype=np.float32)
    assert X.ndim == 2 and np.isfinite(X).all(), 'non-finite values'
    if y is not None:
        y = np.asarray(y).astype(np.int64).ravel()
        assert len(y) == len(X)
    return X, y


def _embed(Z, d=50, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(d, Z.shape[1])))
    return (Z @ Q.T + rng.normal(0, noise, (len(Z), d))).astype(np.float32)


def _bands(t, k=8):
    return np.minimum((np.argsort(np.argsort(t)) * k) // len(t), k - 1).astype(np.int64)


def _zip_member(zpath, member):
    with zipfile.ZipFile(zpath) as z:
        return z.read(member)


def _zip_find(zpath, pattern):
    with zipfile.ZipFile(zpath) as z:
        return [n for n in z.namelist() if re.search(pattern, n)]


# ---------------------------------------------------------------- single-cell
def _h5_matrix(g):
    import h5py
    import scipy.sparse as sp
    if isinstance(g, h5py.Dataset):
        return sp.csr_matrix(np.asarray(g[()], dtype=np.float32))
    enc = g.attrs.get('encoding-type', g.attrs.get('h5sparse_format', 'csr'))
    enc = enc.decode() if isinstance(enc, bytes) else str(enc)
    shape = tuple(int(v) for v in g.attrs.get('shape', g.attrs.get('h5sparse_shape')))
    cls = sp.csc_matrix if 'csc' in enc else sp.csr_matrix
    return cls((g['data'][()].astype(np.float32), g['indices'][()], g['indptr'][()]), shape=shape).tocsr()


def _h5_obs(f, key):
    import h5py
    obs = f['obs']
    if isinstance(obs, h5py.Group):
        v = obs[key]
        v = v['codes'][()] if isinstance(v, h5py.Group) else v[()]
    else:
        v = obs[()][key]
    return _lab(v.astype(str) if v.dtype.kind in 'OS' else v)


def _h5ad(path, key, raw=True):
    import h5py
    with h5py.File(path, 'r') as f:
        g = f['raw/X'] if (raw and 'raw' in f and 'X' in f['raw']) else f['X']
        return _h5_matrix(g), _h5_obs(f, key)


def _scprep(C, y, mode='pca', n_hvg=2000, n_pc=50):
    """cells x genes (sparse) -> library-normalised log1p -> top variable genes -> scaled PCA-50 ('pca') or the
    log-normalised top genes themselves ('hvg')."""
    import scipy.sparse as sp
    C = sp.csr_matrix(C, dtype=np.float32)
    if C.shape[0] > CAP:
        p = np.random.default_rng(0).choice(C.shape[0], CAP, replace=False)
        C = C[p]
        y = y[p] if y is not None else None
    lib = np.asarray(C.sum(1)).ravel()
    keep = lib > 0
    C = C[keep]
    lib = lib[keep]
    y = y[keep] if y is not None else None
    s = C.data[:200000]
    if np.all(s == np.round(s)) and C.data.min() >= 0:           # raw counts
        C = C.multiply(1e4 / lib[:, None]).tocsr()
        C.data = np.log1p(C.data)
    elif C.data.max() > 50:                                      # normalised but not logged
        C.data = np.log1p(np.maximum(C.data, 0))
    mu = np.asarray(C.mean(0)).ravel()
    var = np.asarray(C.multiply(C).mean(0)).ravel() - mu ** 2
    top = np.sort(np.argsort(var)[::-1][:n_hvg])
    X = np.asarray(C[:, top].todense(), dtype=np.float32)
    if mode == 'hvg':
        return X, y
    X = np.clip((X - X.mean(0)) / (X.std(0) + 1e-6), -10, 10)
    X -= X.mean(0)
    k = min(n_pc, X.shape[1])
    w, V = np.linalg.eigh((X.T @ X).astype(np.float64))
    V = V[:, ::-1][:, :k]
    V *= np.sign(V[np.abs(V).argmax(0), np.arange(k)])           # fixed sign
    return (X @ V.astype(np.float32)), y


CXG = 'https://datasets.cellxgene.cziscience.com/'
_SC = {  # name: (url, label key, mode, n_hvg, description, licence)
    'sc_pancreas': ('https://github.com/theislab/scvelo_notebooks/raw/master/data/Pancreas/endocrinogenesis_day15.h5ad',
                    'clusters', 'pca', 2000, 'scVelo pancreas endocrinogenesis E15.5 (Bastidas-Ponce 2019)', 'not stated (scvelo_notebooks, BSD-3 repo)'),
    'sc_dentate': ('https://github.com/theislab/scvelo_notebooks/raw/master/data/DentateGyrus/10X43_1.h5ad',
                   'clusters', 'hvg', 1000, 'scVelo dentate gyrus neurogenesis (Hochgerner 2018)', 'not stated (scvelo_notebooks, BSD-3 repo)'),
    'sc_heart': ('https://github.com/YosefLab/scVI-data/raw/master/hca_subsampled_20k.h5ad',
                 'cell_type', 'pca', 2000, 'Heart Cell Atlas, 20k-cell subsample shipped with scvi-tools (Litvinukova 2020)', 'not stated (scVI-data)'),
    'sc_spleenlymph': ('https://github.com/YosefLab/totalVI_reproducibility/raw/master/data/spleen_lymph_111.h5ad',
                       'cell_types', 'pca', 2000, 'Mouse spleen + lymph node CITE-seq, RNA part (Gayoso 2021, totalVI)', 'not stated (totalVI_reproducibility)'),
    'sc_tms_lung': (CXG + '8f816fcf-982e-4448-b292-bd6b937701fd.h5ad', 'cell_type', 'hvg', 1000,
                    'Tabula Muris Senis, lung, Smart-seq2 (CELLxGENE)', 'CC BY 4.0'),
    'sc_tms_trachea': (CXG + '333e577b-bc24-45dc-b14d-424dd46fb44d.h5ad', 'cell_type', 'pca', 2000,
                       'Tabula Muris Senis, trachea, 10x (CELLxGENE)', 'CC BY 4.0'),
    'sc_tms_brain': (CXG + '11554919-8ee5-411b-a088-7be1a7c9a5a6.h5ad', 'cell_type', 'pca', 2000,
                     'Tabula Muris Senis, brain non-myeloid, Smart-seq2 (CELLxGENE)', 'CC BY 4.0'),
    'sc_lemur_spleen': (CXG + '038459b5-a2d5-49be-afe7-a52db60f01a3.h5ad', 'cell_type', 'pca', 2000,
                        'Tabula Microcebus (mouse lemur), spleen (CELLxGENE)', 'CC BY 4.0'),
    'sc_lemur_pancreas': (CXG + 'a86b3955-8949-47c1-847f-cff83737c333.h5ad', 'cell_type', 'pca', 2000,
                          'Tabula Microcebus (mouse lemur), pancreas (CELLxGENE)', 'CC BY 4.0'),
    'sc_zf_hemato': (CXG + '327f697d-61d9-43ee-b453-129f48476a2b.h5ad', 'cell_type', 'hvg', 1000,
                     'Zebrafish embryo atlas, hematopoietic/endothelial subset (CELLxGENE, doi 10.1101/2023.03.06.531398)', 'CC BY 4.0'),
    'sc_zf_24hpf': (CXG + '92ea41dc-9c88-41af-be19-a6fa52b2a7a8.h5ad', 'cell_type', 'pca', 2000,
                    'Zebrafish embryo 24 hpf, 10x multiome RNA (CELLxGENE, doi 10.1101/2024.10.18.618987)', 'CC BY 4.0'),
    'sc_hs_retina': (CXG + '20236e1d-6c4d-451d-b6eb-a8f58075e6c3.h5ad', 'cell_type', 'pca', 2000,
                     'Human retina, 10x v3 (CELLxGENE)', 'CC BY 4.0'),
    'sc_hs_kidney': (CXG + '0ba0c399-e569-4d00-8b8a-3889a7034aa8.h5ad', 'cell_type', 'pca', 2000,
                     'Human mature kidney, non-PT parenchyma (CELLxGENE)', 'CC BY 4.0'),
}


def _mk_sc(name, url, key, mode, n_hvg):
    def fn():
        C, y = _h5ad(_get(name, url, 'data.h5ad'), key)
        return _scprep(C, y, mode, n_hvg)
    return fn


for _n, (_u, _k, _m, _h, _desc, _lic) in _SC.items():
    _reg(_n, 'single-cell', f'{_desc}; {_u}', _lic,
         'lib-norm 1e4, log1p, ' + ('2000 HVG, scale clip 10, PCA-50' if _m == 'pca' else f'top-{_h} variable genes (no PCA)')
         + f'; labels = obs[{_k}]')(_mk_sc(_n, _u, _k, _m, _h))


def _loom(path, key, cap=CAP):
    """Loom (HDF5): /matrix is genes x cells. Reads gene chunks and keeps a fixed-seed subset of cells."""
    import h5py
    import scipy.sparse as sp
    with h5py.File(path, 'r') as f:
        M = f['matrix']
        g, n = M.shape
        idx = np.arange(n) if n <= cap else np.sort(np.random.default_rng(0).choice(n, cap, replace=False))
        parts = [sp.csr_matrix(np.asarray(M[i:i + 512], dtype=np.float32)[:, idx]) for i in range(0, g, 512)]
        v = f['col_attrs'][key][()][idx]
    return sp.vstack(parts).T.tocsr(), _lab(v.astype(str) if v.dtype.kind in 'OS' else v)


@_reg('sc_retina', 'single-cell', 'Mouse retina bipolar cells (Shekhar 2016), scVI-data retina.loom; https://github.com/YosefLab/scVI-data/raw/master/retina.loom',
      'not stated (scVI-data)', 'lib-norm 1e4, log1p, 2000 HVG, scale clip 10, PCA-50; labels = ClusterID')
def sc_retina():
    C, y = _loom(_get('sc_retina', 'https://github.com/YosefLab/scVI-data/raw/master/retina.loom'), 'ClusterID')
    return _scprep(C, y)


@_reg('sc_fcdropseq', 'single-cell', 'Mouse frontal cortex Drop-seq (Saunders 2018), scVI-data fc-dropseq.loom; https://github.com/YosefLab/scVI-data/raw/master/fc-dropseq.loom',
      'not stated (scVI-data)', '30000-cell subsample, lib-norm 1e4, log1p, 2000 HVG, scale clip 10, PCA-50; labels = Clusters')
def sc_fcdropseq():
    C, y = _loom(_get('sc_fcdropseq', 'https://github.com/YosefLab/scVI-data/raw/master/fc-dropseq.loom'), 'Clusters')
    return _scprep(C, y)


@_reg('sc_starmap', 'single-cell', 'Mouse mPFC STARmap spatial transcriptomics, 158 genes (Wang 2018), scVI-data mpfc-starmap.loom; https://github.com/YosefLab/scVI-data/raw/master/mpfc-starmap.loom',
      'not stated (scVI-data)', 'lib-norm 1e4, log1p, all 158 genes (no PCA); labels = Clusters')
def sc_starmap():
    C, y = _loom(_get('sc_starmap', 'https://github.com/YosefLab/scVI-data/raw/master/mpfc-starmap.loom'), 'Clusters')
    return _scprep(C, y, 'hvg', 100000)


# ---------------------------------------------------------------- embeddings computed elsewhere
def _npy_head(sub, url, rows):
    """First `rows` rows of a remote C-ordered .npy via an HTTP Range request."""
    hp = _get(sub, url, 'header.bin', nbytes=4096)
    with open(hp, 'rb') as f:
        ver = np.lib.format.read_magic(f)
        shape, fortran, dt = (np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0)(f)
        off = f.tell()
    assert not fortran and not dt.hasobject
    rows = min(rows, shape[0])
    rowb = int(np.prod(shape[1:], dtype=np.int64)) * dt.itemsize
    p = _get(sub, url, f'first{rows}.bin', nbytes=off + rows * rowb)
    return np.fromfile(p, dtype=dt, count=rows * rowb // dt.itemsize, offset=off).reshape((rows,) + tuple(shape[1:]))


_WV = {  # name: (HF repo of gensim KeyedVectors, licence)
    'emb_glove100': ('fse/glove-wiki-gigaword-100', 'PDDL 1.0 (GloVe)'),
    'emb_w2v300': ('fse/word2vec-google-news-300', 'Apache-2.0 (word2vec)'),
    'emb_fasttext300': ('fse/fasttext-wiki-news-subwords-300', 'CC BY-SA 3.0 (fastText)'),
    'emb_glovetw50': ('fse/glove-twitter-50', 'PDDL 1.0 (GloVe)'),
}


def _mk_wv(name, repo):
    def fn():
        X = _npy_head(name, f'https://huggingface.co/{repo}/resolve/main/{repo.split("/")[1]}.model.vectors.npy', 20000)
        X = np.asarray(X, dtype=np.float32)
        X, _ = _uniq(X[np.abs(X).sum(1) > 0], None)
        return X, None
    return fn


for _n, (_r, _lic) in _WV.items():
    _reg(_n, 'embedding (word vectors)', f'HuggingFace {_r} (.model.vectors.npy, first rows by HTTP Range)', _lic,
         'the 20000 most frequent words (first rows of the vector table), raw vectors; no labels')(_mk_wv(_n, _r))

_ANN = {
    'emb_sift': ('http://ann-benchmarks.com/sift-128-euclidean.hdf5', 'SIFT1M image descriptors (ANN-Benchmarks / TEXMEX)', 'CC0 (TEXMEX)'),
    'emb_nytimes': ('http://ann-benchmarks.com/nytimes-256-angular.hdf5', 'NYTimes bag-of-words -> 256-d embedding (ANN-Benchmarks)', 'not stated'),
    'emb_lastfm': ('http://ann-benchmarks.com/lastfm-64-dot.hdf5', 'Last.fm matrix-factorisation item embeddings (ANN-Benchmarks)', 'not stated'),
    'emb_coco_i2i': ('https://github.com/fabiocarrara/str-encoders/releases/download/v0.1.3/coco-i2i-512-angular.hdf5',
                     'MS-COCO image embeddings, 512-d (ANN-Benchmarks coco-i2i)', 'not stated'),
    'emb_coco_t2i': ('https://github.com/fabiocarrara/str-encoders/releases/download/v0.1.3/coco-t2i-512-angular.hdf5',
                     'MS-COCO caption (text) query embeddings, 512-d, the 10000 text queries of ANN-Benchmarks coco-t2i', 'not stated'),
}


def _mk_ann(name, url, which='train'):
    def fn():
        import h5py
        with h5py.File(_get(name, url), 'r') as f:
            n = f[which].shape[0]
            idx = np.arange(n) if n <= 20000 else np.sort(np.random.default_rng(0).choice(n, 20000, replace=False))
            X = np.asarray(f[which][()], dtype=np.float32)[idx]
        X, _ = _uniq(X, None)
        return X, None
    return fn


for _n, (_u, _desc, _lic) in _ANN.items():
    _w = 'test' if _n == 'emb_coco_t2i' else 'train'
    _reg(_n, 'embedding', f'{_desc}; {_u}', _lic, f"'{_w}' array, fixed-seed 20000-row subsample, raw vectors; no labels")(_mk_ann(_n, _u, _w))

XLSA = 'http://datasets.d2.mpi-inf.mpg.de/xian/xlsa17.zip'


def _mk_xlsa(ds):
    def fn():
        from scipy.io import loadmat
        z = _get('_xlsa17', XLSA)
        m = loadmat(io.BytesIO(_zip_member(z, f'xlsa17/data/{ds}/res101.mat')), variable_names=['features', 'labels'])
        X = np.asarray(m['features'], dtype=np.float32).T
        y = _lab(m['labels'].ravel())
        X, y = _sub(X, y)
        return _uniq(X, y)
    return fn


for _n, _ds, _desc in [('emb_cub', 'CUB', 'CUB-200-2011 birds, 200 species'), ('emb_sun', 'SUN', 'SUN Attribute scenes, 717 categories'),
                       ('emb_apy', 'APY', 'aPascal-aYahoo objects, 32 classes'), ('emb_awa2', 'AWA2', 'Animals with Attributes 2, 50 classes')]:
    _reg(_n, 'embedding (image, ResNet-101)', f'{_desc}: ResNet-101 pool features from Xian et al. "Zero-shot learning: the good, the bad and the ugly" (xlsa17/data/{_ds}/res101.mat); {XLSA}',
         'not stated (research use)', '2048-d features as shipped; 30000-row cap; labels = class')(_mk_xlsa(_ds))


@_reg('emb_arxiv', 'embedding (text, word2vec mean)', 'OGB ogbn-arxiv node features: 128-d mean skip-gram embedding of title+abstract, 40 arXiv CS subject classes; http://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip',
      'ODC-BY (OGB / MAG)', 'fixed-seed 30000-paper subsample, raw vectors; labels = subject area')
def emb_arxiv():
    import pandas as pd
    z = _get('emb_arxiv', 'http://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip')
    rd = lambda m: pd.read_csv(io.BytesIO(gzip.decompress(_zip_member(z, m))), header=None).to_numpy()
    X = rd('arxiv/raw/node-feat.csv.gz').astype(np.float32)
    y = rd('arxiv/raw/node-label.csv.gz').ravel()
    X, y = _sub(X, _lab(y))
    return _uniq(X, y)


MTB = 'https://huggingface.co/datasets/multabench/embeddings-e5-small/resolve/main/'


def _mk_mtb(name, task):
    def fn():
        z = np.load(_get(name, MTB + task + '/embeddings.npz', 'embeddings.npz'), allow_pickle=False)
        ln = np.diff(z['inputs_offsets'])
        X = z['embeddings'][ln >= 100]                           # free-text fields only (drops short categorical strings)
        X, _ = _sub(np.asarray(X, dtype=np.float32), None, 20000)
        X, _ = _uniq(X, None)
        return X, None
    return fn


for _n, _t, _desc in [('emb_e5_wine', 'core-text-cls-wine-review', 'wine review texts'),
                      ('emb_e5_complaints', 'extended-text-cls-consumer-complaint', 'consumer complaint narratives')]:
    _reg(_n, 'embedding (text, e5-small-v2)', f'MulTaBench cached text embeddings (intfloat/e5-small-v2, 384-d) of {_desc}; {MTB}{_t}/embeddings.npz',
         'not stated', 'distinct text inputs of at least 100 bytes, fixed-seed 20000-row subsample, raw vectors; no labels')(_mk_mtb(_n, _t))


# ---------------------------------------------------------------- small image sets, raw pixels
MEDMNIST = 'https://huggingface.co/datasets/albertvillanova/medmnist-v2/resolve/main/data/'


def _mk_med(name, flag):
    def fn():
        z = np.load(_get(name, MEDMNIST + flag + '.npz'), allow_pickle=False)
        X = np.concatenate([z[f'{s}_images'] for s in ('train', 'val', 'test')])
        y = np.concatenate([z[f'{s}_labels'] for s in ('train', 'val', 'test')]).ravel()
        X, y = _sub(X.reshape(len(X), -1), _lab(y))
        return _uniq(X.astype(np.float32) / 255.0, y)
    return fn


for _f, _desc in [('bloodmnist', 'blood cell microscopy, 8 classes, 28x28 RGB'), ('dermamnist', 'dermatoscopy (HAM10000), 7 classes, 28x28 RGB'),
                  ('organamnist', 'abdominal CT axial organ crops, 11 classes, 28x28 grey'), ('pathmnist', 'colon pathology patches, 9 classes, 28x28 RGB'),
                  ('octmnist', 'retinal OCT, 4 classes, 28x28 grey')]:
    _reg('img_' + _f, 'image (pixels)', f'MedMNIST v2 {_f}: {_desc}; {MEDMNIST}{_f}.npz (HF mirror of zenodo 10.5281/zenodo.10519652)',
         'CC BY 4.0 (dermamnist: CC BY-NC 4.0)', 'train+val+test, pixels / 255, 30000-row cap')(_mk_med('img_' + _f, _f))

QD_CLASSES = ['cat', 'bicycle', 'airplane', 'apple', 'clock', 'fish', 'house', 'tree', 'star', 'umbrella']


@_reg('img_quickdraw', 'image (pixels)', 'Google Quick, Draw! 28x28 bitmaps, 10 categories (' + ', '.join(QD_CLASSES) + '); https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/<class>.npy',
      'CC BY 4.0', 'first 2000 drawings per category (HTTP Range), pixels / 255; labels = category')
def img_quickdraw():
    xs = [_npy_head('img_quickdraw/' + c, f'https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{c}.npy', 2000) for c in QD_CLASSES]
    X = np.concatenate(xs).astype(np.float32) / 255.0
    return _uniq(X, np.repeat(np.arange(len(xs)), [len(x) for x in xs]))


def _png_zip(zpath, pattern, size, mode):
    from PIL import Image
    out, names = [], []
    with zipfile.ZipFile(zpath) as z:
        for n in sorted(z.namelist()):
            if re.search(pattern, n):
                im = Image.open(io.BytesIO(z.read(n))).convert(mode).resize(size, Image.BILINEAR)
                out.append(np.asarray(im, dtype=np.uint8).ravel())
                names.append(n)
    return np.stack(out), names


@_reg('img_coil100', 'image (pixels)', 'COIL-100: 100 objects x 72 rotations, colour; http://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-100/coil-100.zip',
      'not stated (research use)', '128x128 RGB resized to 32x32 (bilinear), pixels / 255; labels = object')
def img_coil100():
    X, names = _png_zip(_get('img_coil100', 'http://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-100/coil-100.zip'), r'obj\d+__\d+\.png$', (32, 32), 'RGB')
    y = np.array([int(re.search(r'obj(\d+)__', n).group(1)) for n in names])
    return _uniq(X.astype(np.float32) / 255.0, _lab(y))


@_reg('img_omniglot', 'image (pixels)', 'Omniglot background set: 964 handwritten characters from 30 alphabets, 20 drawers each; https://github.com/brendenlake/omniglot/raw/master/python/images_background.zip',
      'MIT', '105x105 resized to 28x28 (bilinear), ink = 1; labels = alphabet (30)')
def img_omniglot():
    X, names = _png_zip(_get('img_omniglot', 'https://github.com/brendenlake/omniglot/raw/master/python/images_background.zip'), r'\.png$', (28, 28), 'L')
    y = _lab([n.split('/')[-3] for n in names])
    return _uniq(1.0 - X.astype(np.float32) / 255.0, y)


NORB = 'https://cs.nyu.edu/~ylclab/data/norb-v1.0-small/smallnorb-5x46789x9x18x6x2x96x96-training-'


def _norb(path):
    with gzip.open(path, 'rb') as f:
        raw = f.read()
    magic, nd = np.frombuffer(raw, '<i4', 2)
    dims = np.frombuffer(raw, '<i4', max(nd, 3), 8)[:nd]
    dt = {0x1E3D4C55: np.uint8, 0x1E3D4C54: '<i4'}[int(magic)]
    return np.frombuffer(raw, dt, offset=8 + 4 * max(nd, 3)).reshape(dims)


@_reg('img_smallnorb', 'image (pixels)', 'small NORB training set: 5 toy categories under 9 elevations x 18 azimuths x 6 lightings; ' + NORB + '{dat,cat}.mat.gz',
      'not stated (research use)', 'left camera image, 96x96 -> 32x32 (3x3 block mean), pixels / 255; labels = category')
def img_smallnorb():
    D = _norb(_get('img_smallnorb', NORB + 'dat.mat.gz'))[:, 0]
    y = _norb(_get('img_smallnorb', NORB + 'cat.mat.gz'))
    X = D.reshape(len(D), 32, 3, 32, 3).astype(np.float32).mean((2, 4)).reshape(len(D), -1) / 255.0
    return _uniq(X, _lab(y))


@_reg('img_silhouettes', 'image (pixels)', 'Caltech-101 Silhouettes 28x28 (Marlin 2010); https://people.cs.umass.edu/~marlin/data/caltech101_silhouettes_28.mat',
      'not stated (research use)', 'binary 28x28 masks as 0/1; labels = 101 object classes')
def img_silhouettes():
    from scipy.io import loadmat
    m = loadmat(_get('img_silhouettes', 'https://people.cs.umass.edu/~marlin/data/caltech101_silhouettes_28.mat'), variable_names=['X', 'Y'])
    return _uniq(np.asarray(m['X'], dtype=np.float32), _lab(m['Y'].ravel()))


@_reg('img_freyfaces', 'image (pixels)', 'Frey faces: 1965 video frames of one face, 20x28 grey; https://cs.nyu.edu/home/people/in_memoriam/roweis/data/frey_rawface.mat',
      'not stated (research use)', 'pixels / 255; no labels')
def img_freyfaces():
    from scipy.io import loadmat
    m = loadmat(_get('img_freyfaces', 'https://cs.nyu.edu/home/people/in_memoriam/roweis/data/frey_rawface.mat'), variable_names=['ff'])
    X, _ = _uniq(np.asarray(m['ff'], dtype=np.float32).T / 255.0, None)
    return X, None


@_reg('img_umist', 'image (pixels)', "UMIST cropped faces: 20 people, pose sequences, 112x92 grey; OpenML 'UMIST_Faces_Cropped' v1",
      'not stated (OpenML: public)', 'pixels / 255; labels = person')
def img_umist():
    import sklearn.datasets._openml as om
    om._OPENML_PREFIX = os.environ.get('OPENML_PREFIX', 'https://openml.org/')
    d = om.fetch_openml('UMIST_Faces_Cropped', version=1, as_frame=False, parser='auto', data_home=os.path.join(RAW, 'img_umist'))
    X = np.asarray(d.data, dtype=np.float32)
    return _uniq(X / max(1.0, float(X.max())), _lab(d.target))


# ---------------------------------------------------------------- time series (UCR archive 2018)
UCR = 'https://www.cs.ucr.edu/~eamonn/time_series_data_2018/UCRArchive_2018.zip'
UCR_SETS = {
    'ECG5000': 'ECG heartbeats', 'ElectricDevices': 'household electricity usage profiles', 'FordA': 'engine noise sensor',
    'Wafer': 'semiconductor fabrication sensor', 'StarLightCurves': 'stellar brightness curves', 'TwoPatterns': 'simulated patterns',
    'ChlorineConcentration': 'water-network chlorine simulation', 'Crop': 'satellite image time series of crops',
    'UWaveGestureLibraryAll': 'accelerometer gestures (x,y,z concatenated)', 'Mallat': 'simulated wavelet benchmark signals',
    'FaceAll': 'face outlines as 1-D series', 'SwedishLeaf': 'leaf outlines as 1-D series',
    'NonInvasiveFetalECGThorax1': 'fetal ECG', 'InsectWingbeatSound': 'insect wingbeat audio spectra', 'ShapesAll': 'shape outlines (MPEG-7 etc.)',
}


def _ucr_text(ds, split):
    z = _get('_ucr2018', UCR)
    out = os.path.join(RAW, '_ucr2018', 'x')
    member = f'UCRArchive_2018/{ds}/{ds}_{split}.tsv'
    path = os.path.join(out, member)
    if not os.path.exists(path):   # archive password is the public one from the UCR archive briefing document
        if shutil.which('unzip'):
            subprocess.run(['unzip', '-o', '-q', '-P', 'someone', z, member, '-d', out], check=True)
        else:
            with zipfile.ZipFile(z) as zf:
                zf.extract(member, out, pwd=b'someone')
    return path


def _mk_ucr(ds):
    def fn():
        A = np.concatenate([np.loadtxt(_ucr_text(ds, s), delimiter='\t', dtype=np.float32) for s in ('TRAIN', 'TEST')])
        X, y = _sub(A[:, 1:], _lab(A[:, 0]))
        return _uniq(X, y)
    return fn


for _ds, _desc in UCR_SETS.items():
    _reg('ts_' + _ds.lower(), 'time series', f'UCR Time Series Classification Archive 2018, {_ds} ({_desc}); {UCR}',
         'not stated (UCR archive: free for research)', 'TRAIN+TEST, each series as a vector, values as shipped (z-normalised by the archive where applicable); labels = class')(_mk_ucr(_ds))


# ---------------------------------------------------------------- synthetic geometry (fixed seeds)
SYN = 'generated in bench/data_d2.py (seed 0)'


@_reg('syn_trefoil', 'synthetic', SYN, '-', 'trefoil knot (thin noisy tube) in 3-D, random isometry to 50-D + noise 0.02; labels = 8 bands along the knot')
def syn_trefoil(n=15000, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 2 * np.pi, n)
    Z = np.c_[np.sin(t) + 2 * np.sin(2 * t), np.cos(t) - 2 * np.cos(2 * t), -np.sin(3 * t)] + rng.normal(0, 0.08, (n, 3))
    return _embed(Z, noise=0.02, seed=seed), _bands(t)


@_reg('syn_mobius', 'synthetic', SYN, '-', 'Moebius band (width 2, radius 2) in 3-D, random isometry to 50-D + noise 0.02; labels = 8 bands of the angle')
def syn_mobius(n=15000, seed=0):
    rng = np.random.default_rng(seed)
    u, v = rng.uniform(0, 2 * np.pi, n), rng.uniform(-1, 1, n)
    r = 2 + v * np.cos(u / 2)
    Z = np.c_[r * np.cos(u), r * np.sin(u), v * np.sin(u / 2)]
    return _embed(Z, noise=0.02, seed=seed), _bands(u)


@_reg('syn_helixbundle', 'synthetic', SYN, '-', '8 intertwined helices (two radii, 3 turns) around one axis, 50-D + noise 0.03; labels = helix')
def syn_helixbundle(per=2000, seed=0):
    rng = np.random.default_rng(seed)
    Z, y = [], []
    for k in range(8):
        t = rng.uniform(0, 1, per)
        a = 6 * np.pi * t + 2 * np.pi * k / 8
        r = 1.0 + 0.6 * (k % 2)
        Z.append(np.c_[r * np.cos(a), r * np.sin(a), 8 * t])
        y.append(np.full(per, k))
    Z = np.concatenate(Z)
    p = rng.permutation(len(Z))
    return _embed(Z, noise=0.03, seed=seed)[p], np.concatenate(y)[p]


@_reg('syn_gridholes', 'synthetic', SYN, '-', 'curved 2-D sheet with a 3x3 lattice of circular holes, 30-D + noise 0.01; labels = 4x4 sheet cells')
def syn_gridholes(n=15000, seed=0):
    rng = np.random.default_rng(seed)
    P = rng.uniform(0, 1, (4 * n, 2))
    c = np.array([[i, j] for i in (1 / 6, 1 / 2, 5 / 6) for j in (1 / 6, 1 / 2, 5 / 6)])
    P = P[(np.linalg.norm(P[:, None] - c[None], axis=2) > 0.10).all(1)][:n]
    Z = np.c_[4 * P[:, 0], 4 * P[:, 1], 0.8 * np.sin(2 * np.pi * P[:, 0]) * np.cos(np.pi * P[:, 1])]
    y = np.minimum((P[:, 0] * 4).astype(int), 3) * 4 + np.minimum((P[:, 1] * 4).astype(int), 3)
    return _embed(Z, d=30, noise=0.01, seed=seed), y.astype(np.int64)


@_reg('syn_noisesignal', 'synthetic', SYN, '-', '6 clusters on a circle in a 2-D plane hidden in 500-D unit Gaussian noise (random rotation); labels = cluster')
def syn_noisesignal(n=10000, d=500, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 6, n)
    X = rng.normal(0, 1, (n, d))
    X[:, 0] += 6 * np.cos(2 * np.pi * y / 6)
    X[:, 1] += 6 * np.sin(2 * np.pi * y / 6)
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    return (X @ Q).astype(np.float32), y.astype(np.int64)


@_reg('syn_klein', 'synthetic', SYN, '-', 'Klein bottle (4-D "figure-8 free" embedding, R=3, r=1), random isometry to 50-D + noise 0.03; labels = 8 bands of the long angle')
def syn_klein(n=15000, seed=0):
    rng = np.random.default_rng(seed)
    u, v = rng.uniform(0, 2 * np.pi, (2, n))
    Z = np.c_[(3 + np.cos(v)) * np.cos(u), (3 + np.cos(v)) * np.sin(u), np.sin(v) * np.cos(u / 2), np.sin(v) * np.sin(u / 2)]
    return _embed(Z, noise=0.03, seed=seed), _bands(u)


@_reg('syn_mixdims', 'synthetic', SYN, '-', 'six components of intrinsic dimension 1, 1 (circle), 2, 3, 10 and 30 at separated centres in 40-D + noise 0.02; labels = component')
def syn_mixdims(per=2500, d=40, seed=0):
    rng = np.random.default_rng(seed)
    comps = [np.c_[rng.uniform(-3, 3, per)],
             (lambda a: np.c_[2 * np.cos(a), 2 * np.sin(a)])(rng.uniform(0, 2 * np.pi, per)),
             rng.uniform(-2, 2, (per, 2)),
             (lambda g, r: 2 * g / np.linalg.norm(g, axis=1, keepdims=True) * r[:, None] ** (1 / 3))(rng.normal(size=(per, 3)), rng.uniform(0, 1, per)),
             rng.normal(0, 0.8, (per, 10)), rng.normal(0, 0.6, (per, 30))]
    X = []
    for i, Z in enumerate(comps):
        Q, _ = np.linalg.qr(rng.normal(size=(d, Z.shape[1])))
        X.append(Z @ Q.T + rng.normal(0, 7 / np.sqrt(d), d) * np.sqrt(d) / 2 + rng.normal(0, 0.02, (per, d)))
    X = np.concatenate(X).astype(np.float32)
    y = np.repeat(np.arange(len(comps)), per)
    p = rng.permutation(len(X))
    return X[p], y[p]


@_reg('syn_simplex', 'synthetic', SYN, '-', 'archetype mixtures: Dirichlet(0.3) weights over 8 random archetypes in 100-D + noise 0.3 (points concentrate near vertices and edges); labels = dominant archetype')
def syn_simplex(n=15000, d=100, k=8, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(0, 1, (k, d)) * 5 / np.sqrt(d) * np.sqrt(d) / 3
    W = rng.dirichlet(np.full(k, 0.3), n)
    return (W @ A + rng.normal(0, 0.3, (n, d))).astype(np.float32), W.argmax(1).astype(np.int64)


@_reg('syn_hypercube', 'synthetic', SYN, '-', '32 Gaussian clusters at the corners of a 5-D hypercube (edge 8) in a random subspace of 60-D, unit noise; labels = corner')
def syn_hypercube(n=16000, d=60, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 32, n)
    B = ((y[:, None] >> np.arange(5)) & 1).astype(np.float64) * 8.0
    Q, _ = np.linalg.qr(rng.normal(size=(d, 5)))
    return (B @ Q.T + rng.normal(0, 1, (n, d))).astype(np.float32), y.astype(np.int64)


@_reg('syn_cyclebranch', 'synthetic', SYN, '-', 'a loop (4 phases), a stem leaving it and 3 fates with denser endpoints, 3-D latent pushed through a random tanh feature map to 60-D + noise 0.05; labels = 8 segments')
def syn_cyclebranch(n=16000, d=60, seed=0):
    rng = np.random.default_rng(seed)
    seg = rng.choice(8, n, p=[.1, .1, .1, .1, .15, .15, .15, .15])
    t = rng.uniform(0, 1, n)
    Z = np.zeros((n, 3))
    m = seg < 4
    a = (seg[m] + t[m]) * np.pi / 2
    Z[m] = np.c_[np.cos(a), np.sin(a), 0 * a]
    m = seg == 4
    Z[m] = np.c_[1 + 2 * t[m], 0 * t[m], 0 * t[m]]
    ends = np.array([[5.5, 2.0, 0.0], [5.5, -2.0, 0.5], [5.0, 0.0, -2.5]])
    for j in range(3):
        m = seg == 5 + j
        s = t[m] ** 0.5                                         # denser towards the fate end
        Z[m] = np.array([3.0, 0, 0]) + s[:, None] * (ends[j] - np.array([3.0, 0, 0]))
    Z += rng.normal(0, 0.06, Z.shape)
    W, b = rng.normal(0, 0.35, (3, d)), rng.uniform(-1, 1, d)
    return (np.tanh(Z @ W + b) + rng.normal(0, 0.05, (n, d))).astype(np.float32), seg.astype(np.int64)


@_reg('syn_zipfblobs', 'synthetic', SYN, '-', '40 clusters with Zipf sizes (largest ~ 40x the smallest) and heavy-tailed Student-t(3) noise in 30-D; labels = cluster')
def syn_zipfblobs(n=20000, d=30, k=40, seed=0):
    rng = np.random.default_rng(seed)
    w = 1 / np.arange(1, k + 1)
    y = rng.choice(k, n, p=w / w.sum())
    C = rng.normal(0, 6, (k, d))
    return (C[y] + rng.standard_t(3, (n, d))).astype(np.float32), y.astype(np.int64)


# ---------------------------------------------------------------- other tabular domains
UCI = 'https://archive.ics.uci.edu/static/public/'


def _uci(name, path):
    return _get(name, UCI + path, 'data.zip')


def _csv(zpath, member, **kw):
    import pandas as pd
    with zipfile.ZipFile(zpath) as z, z.open(member) as f:
        return pd.read_csv(f, **kw)


@_reg('tab_tcga', 'tabular (genomics)', 'UCI 401 "gene expression cancer RNA-Seq" (TCGA PANCAN HiSeq, 801 tumours x 20531 genes, 5 tumour types); ' + UCI + '401/gene+expression+cancer+rna+seq.zip',
      'CC BY 4.0', 'expression values as shipped, standardised, constant genes dropped; labels = tumour type')
def tab_tcga():
    import tarfile
    import pandas as pd
    z = _uci('tab_tcga', '401/gene+expression+cancer+rna+seq.zip')
    with tarfile.open(fileobj=io.BytesIO(_zip_member(z, 'TCGA-PANCAN-HiSeq-801x20531.tar.gz'))) as t:   # members are read, never extracted
        X = pd.read_csv(t.extractfile('TCGA-PANCAN-HiSeq-801x20531/data.csv'), index_col=0).to_numpy(np.float32)
        y = pd.read_csv(t.extractfile('TCGA-PANCAN-HiSeq-801x20531/labels.csv'), index_col=0).iloc[:, 0].to_numpy()
    return _tab(X, y)


@_reg('tab_codon', 'tabular (genomics)', 'UCI 577 codon usage (13028 organisms x 64 codon frequencies); ' + UCI + '577/codon+usage.zip',
      'CC BY 4.0', 'malformed rows dropped, standardised; labels = kingdom (11)')
def tab_codon():
    import pandas as pd
    d = _csv(_uci('tab_codon', '577/codon+usage.zip'), 'codon_usage.csv', low_memory=False)
    F = d.iloc[:, 5:].apply(pd.to_numeric, errors='coerce')
    ok = F.notna().all(1).to_numpy()
    return _tab(F.to_numpy(np.float32)[ok], d['Kingdom'].to_numpy()[ok])


@_reg('tab_supercond', 'tabular (physics / materials)', 'UCI 464 superconductivity (21263 materials x 81 composition features); ' + UCI + '464/superconductivty+data.zip',
      'CC BY 4.0', 'train.csv without the critical-temperature target, standardised; regression source, so no labels')
def tab_supercond():
    d = _csv(_uci('tab_supercond', '464/superconductivty+data.zip'), 'train.csv')
    return _tab(d.drop(columns=['critical_temp']).to_numpy(np.float32), None)


@_reg('tab_htru2', 'tabular (astronomy)', 'UCI 372 HTRU2 pulsar candidates (17898 x 8); ' + UCI + '372/htru2.zip',
      'CC BY 4.0', 'standardised; labels = pulsar / not')
def tab_htru2():
    d = _csv(_uci('tab_htru2', '372/htru2.zip'), 'HTRU_2.csv', header=None)
    return _tab(d.iloc[:, :8].to_numpy(np.float32), d.iloc[:, 8].to_numpy())


@_reg('tab_anuran', 'tabular (audio features)', 'UCI 406 Anuran calls (7195 frog-call syllables x 22 MFCCs); ' + UCI + '406/anuran+calls+mfccs.zip',
      'CC BY 4.0', 'standardised; labels = species (10)')
def tab_anuran():
    d = _csv(_uci('tab_anuran', '406/anuran+calls+mfccs.zip'), 'Frogs_MFCCs.csv')
    return _tab(d.iloc[:, :22].to_numpy(np.float32), d['Species'].to_numpy())


@_reg('tab_sensorless', 'tabular (engineering sensors)', 'UCI 325 sensorless drive diagnosis (58509 x 48 current-signal features, 11 fault classes); ' + UCI + '325/dataset+for+sensorless+drive+diagnosis.zip',
      'CC BY 4.0', '30000-row subsample, standardised; labels = condition')
def tab_sensorless():
    d = _csv(_uci('tab_sensorless', '325/dataset+for+sensorless+drive+diagnosis.zip'), 'Sensorless_drive_diagnosis.txt', header=None, sep=r'\s+')
    return _tab(d.iloc[:, :48].to_numpy(np.float32), d.iloc[:, 48].to_numpy())


@_reg('tab_ujiindoor', 'tabular (WiFi fingerprints)', 'UCI 310 UJIIndoorLoc (21048 scans x 520 access-point signal strengths); ' + UCI + '310/ujiindoorloc.zip',
      'CC BY 4.0', 'training + validation, "not detected" (100) set to -105 dBm, standardised, constant columns dropped; labels = building x floor (13)')
def tab_ujiindoor():
    import pandas as pd
    z = _uci('tab_ujiindoor', '310/ujiindoorloc.zip')
    d = pd.concat([_csv(z, f'UJIndoorLoc/{f}Data.csv') for f in ('training', 'validation')])
    X = d.iloc[:, :520].to_numpy(np.float32)
    X[X == 100] = -105
    return _tab(X, d['BUILDINGID'].to_numpy() * 10 + d['FLOOR'].to_numpy())


@_reg('tab_musk2', 'tabular (chemistry)', 'UCI 75 Musk v2 (6598 molecule conformations x 166 shape descriptors); ' + UCI + '75/musk+version+2.zip',
      'CC BY 4.0', 'standardised; labels = musk / non-musk')
def tab_musk2():
    import pandas as pd
    raw = subprocess.run(['gzip', '-dc'], input=_zip_member(_uci('tab_musk2', '75/musk+version+2.zip'), 'clean2.data.Z'), capture_output=True, check=True).stdout
    d = pd.read_csv(io.BytesIO(raw), header=None)
    return _tab(d.iloc[:, 2:168].to_numpy(np.float32), d.iloc[:, 168].to_numpy())


@_reg('tab_oraltox', 'tabular (chemistry)', 'UCI 508 QSAR oral toxicity (8992 chemicals x 1024 binary fingerprint bits); ' + UCI + '508/qsar+oral+toxicity.zip',
      'CC BY 4.0', 'standardised, constant bits dropped; labels = very toxic / not')
def tab_oraltox():
    d = _csv(_uci('tab_oraltox', '508/qsar+oral+toxicity.zip'), 'qsar_oral_toxicity.csv', header=None, sep=';')
    return _tab(d.iloc[:, :1024].to_numpy(np.float32), d.iloc[:, 1024].to_numpy())


@_reg('tab_avila', 'tabular (palaeography)', 'UCI 459 Avila (20867 manuscript-page layout feature vectors x 10, 12 copyists); ' + UCI + '459/avila.zip',
      'CC BY 4.0', 'train + test, standardised; labels = copyist')
def tab_avila():
    import pandas as pd
    z = _uci('tab_avila', '459/avila.zip')
    d = pd.concat([_csv(z, f'avila/avila-{s}.txt', header=None) for s in ('tr', 'ts')])
    return _tab(d.iloc[:, :10].to_numpy(np.float32), d.iloc[:, 10].astype(str).str.strip().to_numpy())


@_reg('tab_drybean', 'tabular (agriculture, shape features)', 'UCI 602 Dry Bean (13611 grains x 16 shape features, 7 varieties); ' + UCI + '602/dry+bean+dataset.zip',
      'CC BY 4.0', 'standardised; labels = variety')
def tab_drybean():
    import pandas as pd
    txt = _zip_member(_uci('tab_drybean', '602/dry+bean+dataset.zip'), 'DryBeanDataset/Dry_Bean_Dataset.arff').decode('latin-1')
    d = pd.read_csv(io.StringIO(txt[txt.upper().index('@DATA') + 5:]), header=None)
    return _tab(d.iloc[:, :16].to_numpy(np.float32), d.iloc[:, 16].to_numpy())


@_reg('tab_crowdmap', 'tabular (remote sensing)', 'UCI 400 crowdsourced mapping (10845 Landsat NDVI time-series pixels x 28, 6 land-cover classes); ' + UCI + '400/crowdsourced+mapping.zip',
      'CC BY 4.0', 'training + testing, standardised; labels = land cover')
def tab_crowdmap():
    import pandas as pd
    z = _uci('tab_crowdmap', '400/crowdsourced+mapping.zip')
    d = pd.concat([_csv(z, f) for f in ('training.csv', 'testing.csv')])
    return _tab(d.iloc[:, 1:].to_numpy(np.float32), d.iloc[:, 0].to_numpy())


@_reg('tab_msd', 'tabular (audio features)', 'UCI 203 YearPredictionMSD (515345 songs x 90 timbre statistics, Million Song Dataset); ' + UCI + '203/yearpredictionmsd.zip',
      'CC BY 4.0', '30000-song subsample, standardised; labels = release decade (derived from the year target)')
def tab_msd():
    z = _uci('tab_msd', '203/yearpredictionmsd.zip')
    d = _csv(z, _zip_find(z, r'YearPredictionMSD\.txt$')[0], header=None, dtype=np.float32)
    return _tab(d.iloc[:, 1:].to_numpy(np.float32), (d.iloc[:, 0].to_numpy() // 10).astype(int))


@_reg('tab_fma', 'tabular (audio features)', 'FMA: Free Music Archive, 518 librosa features per track (Defferrard 2017); https://os.unil.cloud.switch.ch/fma/fma_metadata.zip',
      'CC BY 4.0 (metadata)', 'tracks with a top-level genre, 30000-track subsample, standardised; labels = top genre (16)')
def tab_fma():
    z = _get('tab_fma', 'https://os.unil.cloud.switch.ch/fma/fma_metadata.zip')
    t = _csv(z, 'fma_metadata/tracks.csv', header=[0, 1], index_col=0, low_memory=False)
    g = t[('track', 'genre_top')].dropna()
    del t
    F = _csv(z, 'fma_metadata/features.csv', header=[0, 1, 2], index_col=0, dtype=np.float32)
    F = F.loc[F.index.intersection(g.index)]
    return _tab(F.to_numpy(np.float32), g.loc[F.index].to_numpy().astype(str))


def _bow_svd(name, url, k=100):
    """Graph-benchmark npz (Shchur et al.): sparse bag-of-words node attributes -> TF-IDF -> SVD-100 -> L2 rows (as news20)."""
    import scipy.sparse as sp
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfTransformer
    z = np.load(_get(name, url), allow_pickle=False)
    A = sp.csr_matrix((z['attr_data'], z['attr_indices'], z['attr_indptr']), shape=tuple(z['attr_shape']))
    y = z['labels']
    keep = np.asarray(A.sum(1)).ravel() > 0
    T = TfidfTransformer(sublinear_tf=True).fit_transform(A[keep])
    Z = TruncatedSVD(k, random_state=0).fit_transform(T)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
    return _uniq(Z.astype(np.float32), _lab(y[keep]))


GNNB = 'https://github.com/shchur/gnn-benchmark/raw/master/data/npz/'


@_reg('tab_amzphoto', 'text bag-of-words', 'Amazon Photo co-purchase graph node features: bag-of-words of product reviews, 7650 products, 8 categories (Shchur 2018); ' + GNNB + 'amazon_electronics_photo.npz',
      'MIT (gnn-benchmark repo)', 'TF-IDF, SVD-100, rows L2-normalised (the news20 recipe); labels = product category')
def tab_amzphoto():
    return _bow_svd('tab_amzphoto', GNNB + 'amazon_electronics_photo.npz')


@_reg('tab_coauthorcs', 'text bag-of-words', 'Coauthor-CS (Microsoft Academic Graph) node features: paper-keyword counts per author, 18333 authors, 15 fields (Shchur 2018); ' + GNNB + 'ms_academic_cs.npz',
      'MIT (gnn-benchmark repo)', 'TF-IDF, SVD-100, rows L2-normalised (the news20 recipe); labels = research field')
def tab_coauthorcs():
    return _bow_svd('tab_coauthorcs', GNNB + 'ms_academic_cs.npz')


HSI = 'https://github.com/gokriznastic/HybridSN/raw/master/data/'


def _hsi(name, cube, gt):
    from scipy.io import loadmat
    first = lambda m: next(v for k, v in m.items() if not k.startswith('__'))
    C = first(loadmat(_get(name, HSI + cube)))
    G = first(loadmat(_get(name, HSI + gt))).ravel()
    X = C.reshape(-1, C.shape[-1]).astype(np.float32)[G > 0]
    return _tab(X, G[G > 0])


@_reg('tab_paviau', 'hyperspectral remote sensing', 'Pavia University ROSIS scene: 42776 labelled pixels x 103 bands, 9 classes; ' + HSI + 'PaviaU.mat (+ PaviaU_gt.mat), mirror of the EHU GIC scenes',
      'not stated (EHU GIC: free for research)', 'labelled pixels, 30000-pixel subsample, bands standardised; labels = land cover')
def tab_paviau():
    return _hsi('tab_paviau', 'PaviaU.mat', 'PaviaU_gt.mat')


@_reg('tab_salinas', 'hyperspectral remote sensing', 'Salinas AVIRIS scene: 54129 labelled pixels x 204 bands, 16 crop classes; ' + HSI + 'Salinas_corrected.mat (+ Salinas_gt.mat), mirror of the EHU GIC scenes',
      'not stated (EHU GIC: free for research)', 'labelled pixels, 30000-pixel subsample, bands standardised; labels = crop class')
def tab_salinas():
    return _hsi('tab_salinas', 'Salinas_corrected.mat', 'Salinas_gt.mat')


@_reg('tab_jets', 'tabular (particle physics)', "OpenML 'hls4ml_lhc_jets_hlf' v1 (830000 simulated LHC jets x 16 substructure features, 5 jet types)",
      'CC BY 4.0 (zenodo 3602260)', '30000-jet subsample, standardised; labels = jet type')
def tab_jets():
    import sklearn.datasets._openml as om
    om._OPENML_PREFIX = os.environ.get('OPENML_PREFIX', 'https://openml.org/')
    d = om.fetch_openml('hls4ml_lhc_jets_hlf', version=1, as_frame=False, parser='auto', data_home=os.path.join(RAW, 'tab_jets'))
    return _tab(np.asarray(d.data, dtype=np.float32), d.target)


# ---------------------------------------------------------------- entry points
def load_raw(name):
    return _out(*REG[name]['fn']())


NAMES = list(REG)
