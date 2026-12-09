"""Gallery data for the landing page: for each dataset, the same 6000 points embedded by each method, scaled to
0..999 (robust box), plus labels and class names. Writes runs/landing/embeddings.json."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench.data import load
OURS = os.environ.get('OURS', 'anchormap-p')
METHODS = [('AnchorMap', OURS), ('t-SNE', 'tsne'), ('UMAP', 'umap'), ('PaCMAP', 'pacmap')]
DATA = [('mammoth', 'Mammoth (3-D scan, body parts)', 'parts'), ('mnist', 'MNIST digits', 'digit'),
        ('fmnist', 'Fashion-MNIST', 'class'), ('pbmc10k', 'PBMC 10k single cells', 'cell type'),
        ('swissroll', 'Swiss roll', 'position along the roll'), ('coil20', 'COIL-20 objects', 'object'),
        ('llm_agnews', 'AG News (LLM embeddings)', 'topic'), ('hierarchy', 'Hierarchical clusters', 'cluster')]
out = []
for d, title, lab_name in DATA:
    X, y = load(d)[:2]
    n = len(X)
    rng = np.random.default_rng(0)
    sel = np.sort(rng.choice(n, min(6000, n), replace=False))
    entry = dict(key=d, title=title, n=int(n), dim=int(X.shape[1]), label=lab_name, methods={})
    ok = True
    for name, m in METHODS:
        f = f'runs/{d}_{m}.npy'
        if not os.path.exists(f) and m == OURS and os.environ.get('OURS_ALT'):
            f = f"runs/{d}_{os.environ['OURS_ALT']}.npy"
        if not os.path.exists(f):
            print('missing', f); ok = False; break
        Y = np.load(f).astype(np.float64)[sel]
        lo = np.percentile(Y, 0.5, 0); hi = np.percentile(Y, 99.5, 0)
        c = (lo + hi) / 2; s = (hi - lo).max() * 1.08
        Z = np.clip(((Y - c) / s + 0.5) * 999, 0, 999).round().astype(int)
        entry['methods'][name] = Z.reshape(-1).tolist()
    if not ok:
        continue
    if y is None:
        y = np.zeros(n)
    yy = np.asarray(y)[sel]
    cont = yy.dtype.kind == 'f' and len(np.unique(yy)) > 30
    if cont:
        q = (yy - yy.min()) / max(np.ptp(yy), 1e-12)
        entry['labels'] = (q * 99).round().astype(int).tolist(); entry['continuous'] = True
    else:
        u, inv = np.unique(yy, return_inverse=True)
        entry['labels'] = inv.tolist(); entry['continuous'] = False; entry['classes'] = int(len(u))
    out.append(entry)
    print(d, 'ok', len(sel), flush=True)
os.makedirs('runs/landing', exist_ok=True)
json.dump(out, open('runs/landing/embeddings.json', 'w'), separators=(',', ':'))
print('bytes', os.path.getsize('runs/landing/embeddings.json'))
