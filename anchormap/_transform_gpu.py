"""PyTorch versions of the neighbour search and the iterations of _transform.py (same arithmetic, float32)."""
import numpy as np
import torch

from anchormap import _transform as T
from anchormap._gpu_setup import fuzzy_weights, perplexity_weights

CHUNK = 65536          # rows placed together (memory only: rows do not interact)
EXTRA = 16             # candidates beyond k, re-ranked by distances from the coordinate differences


def neighbours(z, x, k):
    """(indices [m, k], distances [m, k]) of the k nearest rows of x for every row of z, nearest first: exact search
    in blocks of at most 2^27 distances."""
    m, n = z.shape[0], x.shape[0]
    kc = min(n, k + EXTRA)
    sq = (x * x).sum(1)
    idx = torch.empty(m, k, dtype=torch.long, device=z.device); dist = torch.empty(m, k, device=z.device)
    step = max(1, min(4096, (1 << 27) // n))
    for s in range(0, m, step):
        zz = z[s:s + step]
        i = (sq[None, :] - 2 * zz @ x.T).topk(kc, largest=False).indices
        for t in range(0, len(zz), 512):
            ii = i[t:t + 512]
            dd = ((zz[t:t + 512, None, :] - x[ii]) ** 2).sum(2)
            vv, o = dd.topk(k, largest=False)
            idx[s + t:s + t + len(ii)] = ii.gather(1, o); dist[s + t:s + t + len(ii)] = vv.sqrt()
    return idx, dist


def affinities(dist, ref):
    k, c = dist.shape[1], ref['close']
    ws, _ = fuzzy_weights(dist[:, :c], c)
    ws = torch.cat([ws, torch.zeros(len(dist), k - c, device=dist.device)], 1)
    wb = perplexity_weights(dist, ref['perplexity'])
    mix = ref['local_mix']
    w = mix * ws / ws.sum(1, keepdim=True) + (1 - mix) * wb / wb.sum(1, keepdim=True)
    if ref['top'] and ref['top'] < k:
        w = w[:, :ref['top']]
        w = w / w.sum(1, keepdim=True)
    return w


class _Field:
    def __init__(self, field, dev):
        self.values = torch.as_tensor(field.values, device=dev)
        self.lo = torch.as_tensor(field.lo, device=dev, dtype=torch.float32)
        self.G = torch.as_tensor(field.G, device=dev)
        self.hi = self.lo + (self.G - 1) * field.h
        self.h, self.dim, self.z = float(field.h), field.dim, float(field.z)
        self.corners = torch.as_tensor(field.corners, device=dev)
        self.offsets = torch.as_tensor(field.corners @ field.strides, device=dev)
        self.strides = torch.as_tensor(field.strides, device=dev)

    def read(self, y):
        u = ((y - self.lo) / self.h).clamp_min(0.0).minimum(self.G - 1.0)
        i0 = u.long().minimum(self.G - 2)
        f = u - i0
        base = (i0 * self.strides).sum(1)
        out = torch.zeros(len(y), self.values.shape[1], device=y.device)
        for c in range(len(self.corners)):
            w = torch.ones(len(y), device=y.device)
            for a in range(self.dim):
                w = w * (f[:, a] if int(self.corners[c, a]) else 1.0 - f[:, a])
            out += w[:, None] * self.values[base + self.offsets[c]]
        return out


def place(Z, ref, field, cache, n_iter):
    """(neighbour indices, distances, positions) as NumPy arrays."""
    dev = 'cuda'
    with torch.no_grad():
        x = torch.as_tensor(ref['X'], device=dev)
        yr = torch.as_tensor(ref['Y'], device=dev)
        fd = _Field(field, dev)
        m, k = len(Z), ref['k']
        ex = float(ref['exaggeration'])
        I = np.empty((m, k), np.int64); D = np.empty((m, k), np.float32); Y = np.empty((m, yr.shape[1]), np.float32)
        for s in range(0, m, CHUNK):
            idx, dist = neighbours(torch.as_tensor(Z[s:s + CHUNK], device=dev), x, k)
            p = affinities(dist, ref)
            ny = yr[idx[:, :p.shape[1]]]
            y = (p[:, :, None] * ny).sum(1)
            v = torch.zeros_like(y); gains = torch.ones_like(y)
            for _ in range(n_iter):
                diff = y[:, None, :] - ny
                pw = p / (1.0 + (diff * diff).sum(2))
                g = ex * (pw[:, :, None] * diff).sum(1) - fd.read(y)[:, 1:] / fd.z
                gains = torch.where((g > 0) != (v > 0), gains + 0.2, gains * 0.8).clamp_min(0.01)
                v = T.MOMENTUM * v - T.LR * gains * g
                v = v * (T.MAX_STEP / v.norm(dim=1, keepdim=True).clamp_min(1e-12)).clamp_max(1.0)
                y = (y + v).maximum(fd.lo).minimum(fd.hi)
            I[s:s + CHUNK] = idx.cpu().numpy(); D[s:s + CHUNK] = dist.cpu().numpy(); Y[s:s + CHUNK] = y.cpu().numpy()
    return I, D, Y
