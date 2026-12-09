"""Hero data for the landing page (CPU, numpy): runs/landing/why/hero.json
For mammoth and swissroll, every point: the original 3-D coordinates, each method's 2-D map (12-bit, base64 uint16),
and a colour code from the original space (two ranks in 0..255: c1 along the main axis, c2 across it)."""
import base64, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench.data import load
OUT = 'runs/landing/why'
OURS = os.environ.get('OURS', 'anchormap-q')
METHODS = [('AnchorMap', OURS), ('UMAP', 'umap'), ('t-SNE', 'tsne')]
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
rank = lambda v: (np.argsort(np.argsort(v)) / (len(v) - 1) * 255).round().astype(np.uint8)
def q12(Y):
    lo = np.percentile(Y, 0.2, 0); hi = np.percentile(Y, 99.8, 0); c = (lo + hi) / 2; s = (hi - lo).max() * 1.04
    return np.clip(((Y - c) / s + 0.5) * 4095, 0, 4095).round().astype(np.uint16)
H = {}
VIEW = (0, 1)   # mammoth: original axes shown across and up (side view)
for d, title in [('mammoth', 'Mammoth skeleton')]:
    X = np.asarray(load(d)[0], np.float64); n = len(X)
    Xc = X - X.mean(0); U, S, Vt = np.linalg.svd(Xc, full_matrices=False); P = Xc @ Vt.T
    if d == 'swissroll':        # sklearn-style roll: x = t cos t, z = t sin t, height y; t = position along the sheet
        c1 = rank(np.hypot(X[:, 0], X[:, 2])); c2 = rank(X[:, 1])
    else:
        c1 = rank(P[:, 0]); c2 = rank(P[:, 1])
    ent = dict(key=d, title=title, n=n, c1=b64(c1), c2=b64(c2), xyz=b64(q12(Xc)), maps={})
    # every map is turned (rotation or mirror only) to face the same way as a 2-D view of the data, so the panels
    # can be compared by eye: the mammoth's side view, the unrolled sheet for the roll
    T = np.c_[np.hypot(X[:, 0], X[:, 2]), X[:, 1]] if d == 'swissroll' else Xc[:, [VIEW[0], VIEW[1]]]
    T = T - T.mean(0)
    for name, m in METHODS:
        Y = np.load(f'runs/{d}_{m}.npy').astype(np.float64); Y = Y - Y.mean(0)
        u, _, vt = np.linalg.svd(Y.T @ T); ent['maps'][name] = b64(q12(Y @ (u @ vt)))
    H[d] = ent; print(d, n, flush=True)
json.dump(H, open(f'{OUT}/hero.json', 'w'), separators=(',', ':'))
print('EXIT')
