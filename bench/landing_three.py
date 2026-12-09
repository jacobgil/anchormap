"""3-D maps for the landing page (runs/<d>_am3d_3.npy from runs/t_3d.py) on the gallery's 4000 points and labels.
Writes runs/landing/why/three.json."""
import base64, json, os, sys
import numpy as np
SETS = [('mnist', 'MNIST'), ('fmnist', 'Fashion-MNIST'), ('coil20', 'COIL-20'), ('pbmc3k', 'PBMC 3k'), ('swissroll', 'Swiss roll')]
out = []
for d, title in SETS:
    f = f'runs/{d}_am3d_3.npy'; g = f'runs/landing/why/gallery/{d}.json'
    if not (os.path.exists(f) and os.path.exists(g)):
        continue
    G = json.load(open(g)); Y = np.load(f).astype(np.float64); n = len(Y)
    sel = np.sort(np.random.default_rng(0).choice(n, min(4000, n), replace=False))
    Y = Y[sel]; lo = np.percentile(Y, 0.5, 0); hi = np.percentile(Y, 99.5, 0); c = (lo + hi) / 2; s = (hi - lo).max() * 1.1
    Z = np.clip(((Y - c) / s + 0.5) * 4095, 0, 4095).round().astype(np.uint16)
    out.append(dict(key=d, title=title, xyz=base64.b64encode(Z.tobytes()).decode(), labels=G['labels'],
                    continuous=G.get('continuous', False), classes=G.get('classes', 0)))
json.dump(dict(datasets=out, note='GPU engine, n_components=3.'), open('runs/landing/why/three.json', 'w'), separators=(',', ':'))
print([o['key'] for o in out])
