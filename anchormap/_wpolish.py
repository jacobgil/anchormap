"""Final local refinement of a finished 2-D map (GPU; _wpolish_cpu.py is the CPU version).

The map is cut into windows of `size` points that are contiguous on the map: the leaves of a balanced k-d split (median
cuts, alternating axes), repeated for several rotations of the map so that window borders move. In each window, every
point is pulled toward its k nearest data-space neighbours among the window's members (fuzzy weights), pushed from every
other member (exact, normalised repulsion) and held near its start by a tether. A data neighbour that lies far away on
the map is never in the same window, so neighbourhoods get sharper without points crossing the global layout.
"""
import math

import torch

from anchormap import _wpolk

FUSED = True      # False: the plain PyTorch expressions (tests compare both)


def _fuzzy(d, k):
    """Row-normalised UMAP-style weights from sorted neighbour distances d [..., k]."""
    ds = (d - d[..., :1]).clamp_min(0)
    lo = torch.full_like(ds[..., :1], 1e-6); hi = ds[..., -1:].clamp_min(1e-3) * 8
    tgt = math.log2(max(k, 2))
    for _ in range(16):
        mid = (lo + hi) / 2
        val = torch.exp(-ds / mid).sum(-1, keepdim=True)
        lo = torch.where(val < tgt, mid, lo); hi = torch.where(val >= tgt, mid, hi)
    w = torch.exp(-ds / ((lo + hi) / 2))
    return w / w.sum(-1, keepdim=True)


def _window_step(xw, yw, k, steps, tether, lr, rep_w, cal_it, far=0.0):
    """Refine a batch of windows: xw [B, s, D] the data, yw [B, s, 2] the map. Returns the new yw."""
    B, s, _ = yw.shape
    sq = (xw * xw).sum(-1)
    d2 = (sq[:, :, None] + sq[:, None, :] - 2 * torch.bmm(xw, xw.transpose(1, 2))).clamp_min(0)
    rw = None
    if far:     # repulsion weights: above 1 for pairs farther apart in the data than the point's mean distance
        D = d2.sqrt(); mu = D.sum(2, keepdim=True) / (s - 1)
        sd = ((D * D).sum(2, keepdim=True) / (s - 1) - mu * mu).clamp_min(1e-20).sqrt()
        rw = (1.0 + (far * (D - mu) / sd).clamp_min(0.0)).clamp_max(4.0).contiguous(); del D
    d2.diagonal(dim1=1, dim2=2).fill_(float('inf'))
    dk, li = d2.topk(k, dim=2, largest=False); del d2
    dk = dk.sqrt()
    kern = FUSED and yw.is_cuda and _wpolk.usable(s)         # Triton kernels: windows of 2^m points on the GPU
    w = _wpolk.fuzzy(dk, k) if kern else _fuzzy(dk, k)
    # Kernel 1 / (1 + r^nu), r the squared distance: nu = 1 (Cauchy) in high dimension, up to 2 where the data are a 2-D
    # sheet (the flat top spaces points evenly). Local dimension: Levina-Bickel on the in-window distances.
    lg = torch.log(dk[..., -1:].clamp_min(1e-12) / dk[..., :-1].clamp_min(1e-12)).clamp_min(0)
    ok = (dk[..., :-1] > 2e-3 * dk[..., -1:]).float()
    dim = ok.sum(-1) / (lg * ok).sum(-1).clamp_min(1e-9)
    nu = 1.0 + (2.0 / dim.clamp_min(2.0)).square().clamp(0, 1).mean(1)[:, None, None]
    ids = li + (torch.arange(B, device=yw.device) * s)[:, None, None]
    c = yw.mean(1, keepdim=True)
    eye = None if kern else torch.eye(s, device=yw.device, dtype=torch.bool)[None]
    # Window scale h: the mean Cauchy mass per point is k (bisection on log h, started from the area per k points).
    h = ((yw - c).square().sum(-1).mean(1) * (k / s)).clamp_min(1e-12).sqrt()[:, None, None]
    if not kern:
        r2 = (yw[:, :, None] - yw[:, None]).square().sum(-1)
    else:
        px = (yw - c)[..., 0].contiguous(); py = (yw - c)[..., 1].contiguous()
    lo = torch.log(h) - 3; hi = torch.log(h) + 3
    for _ in range(cal_it):
        mid = (lo + hi) / 2
        if not kern:
            mass = (1.0 / (1.0 + r2 * torch.exp(-2 * mid))).masked_fill(eye, 0.0).sum(2).mean(1)[:, None, None]
        else:
            mass = _wpolk.mass(px, py, torch.exp(-2 * mid).reshape(-1).contiguous())[:, None, None]
        big = mass > k
        hi = torch.where(big, mid, hi); lo = torch.where(big, lo, mid)
    h = torch.exp((lo + hi) / 2)
    z0 = (yw - c) / h
    if kern:
        return _wpolk.steps(z0, ids, w, nu.reshape(-1).contiguous(), rw, steps, tether, lr, rep_w) * h + c
    z = z0.clone()
    m = torch.zeros_like(z); v = torch.zeros(B, s, 1, device=z.device)
    for t in range(steps):
        dn = z[:, :, None] - z.reshape(-1, 2)[ids]                  # [B, s, k, 2]
        rn = dn.square().sum(-1)
        qn = nu * rn.clamp_min(1e-12) ** (nu - 1.0) / (1.0 + rn ** nu)
        fe = (w * qn)[..., None] * dn
        att = fe.sum(2).reshape(-1, 2).index_add(0, ids.reshape(-1), -fe.reshape(-1, 2)).view(B, s, 2)     # both ends move
        dd = z[:, :, None] - z[:, None]                             # [B, s, s, 2]
        r = dd.square().sum(-1)
        q = (1.0 / (1.0 + r ** nu)).masked_fill(eye, 0.0)
        g = nu * r.clamp_min(1e-12) ** (nu - 1.0) * q * q
        rs = ((g if rw is None else g * rw)[..., None] * dd).sum(2); qs = q.sum(2, keepdim=True)
        f = att - rep_w * rs / qs.mean(1, keepdim=True).clamp_min(1e-6) + tether * (z - z0)
        m = 0.8 * m + 0.2 * f
        v = 0.95 * v + 0.05 * f.square().sum(-1, keepdim=True)
        z = z - lr * (1.0 - (t / steps) ** 2) * m / (v.sqrt() + 1e-6)
    return z * h + c


@torch.no_grad()
def wpolish(x, y, k=15, steps=8, size=512, passes=4, tether=0.7, lr=0.08, rep_w=2.0, cal_it=8, batch=64, seed=0, far=0.0):
    """x [n, D] data, y [n, 2] map (float32, same device). Returns the refined map."""
    n = y.shape[0]
    if steps <= 0 or n < 2 * k + 2:
        return y
    x = x - x.mean(0, keepdim=True)
    out = y.clone()
    if n < 2 * size:            # small data: one window holding every point
        for _ in range(passes):
            out = _window_step(x[None], out[None], k, steps, tether, lr, rep_w, cal_it, far)[0]
        return out
    batch = max(2, min(batch, int(3e7 // (size * x.shape[1]))))
    levels = max(1, int(math.ceil(math.log2(n / size))))
    full = (n // size) * size
    g = torch.Generator(device='cpu').manual_seed(seed)
    tables = _wpolk.kd_tables(n, levels, y.device)
    for p in range(passes):
        a = math.pi * p / (2 * passes) + (0.0 if p == 0 else float(torch.rand(1, generator=g)) * 0.2)
        R = torch.tensor([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], device=y.device, dtype=y.dtype)
        order = _wpolk.kd_order(out @ R, tables)
        o = order[:full].view(-1, size)
        if full < n:                                                # the tail: one window of the last `size` points
            o = torch.cat([o, order[-size:].view(1, size)])
        new = torch.cat([_window_step(x[o[b:b + batch]], out[o[b:b + batch]], k, steps, tether, lr, rep_w, cal_it, far)
                         for b in range(0, o.shape[0], batch)])
        out[order[:full]] = new[:full // size].reshape(-1, 2)
        if full < n:                                                # it moves only the points no other window holds
            out[order[full:]] = new[-1, size - (n - full):]
    return out
