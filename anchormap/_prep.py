"""Input preparation, label-free and size-independent in cost:
 dedupe   exact duplicate rows are embedded once and copied back. Groups of identical points larger than the neighbour
          list otherwise form closed components of the kNN graph.
 denoise  in high dimension, noise can make a few points the nearest neighbour of almost everyone ('hubs'). If the largest
          10-occurrence in a 2500-point subsample exceeds hub_max times its expectation, keep only the principal
          components above the Marchenko-Pastur noise edge.
Works on torch tensors (either device) ."""
import numpy as np
import torch

M = 2500


def dedupe(x, min_frac=0.01, min_rows=50):
    """(distinct rows, inverse index) or (x, None). Integer hashing of the bit patterns, then an exact comparison."""
    n, d = x.shape
    g = torch.Generator().manual_seed(0)
    c = (torch.randint(-2**62, 2**62, (d,), generator=g) | 1).to(x.device)
    h = torch.empty(n, dtype=torch.int64, device=x.device)
    step = max(1, 2**26 // d)
    for s in range(0, n, step):                     # +0.0 turns -0.0 into 0.0; int64 sums wrap, which is fine for a hash
        h[s:s + step] = ((x[s:s + step] + 0.0).contiguous().view(torch.int32).to(torch.int64) * c).sum(1)
    u, inv = torch.unique(h, return_inverse=True)
    m = len(u)
    if n - m < min_frac * n or m < min_rows:
        return x, None
    rep = torch.full((m,), n, dtype=torch.int64, device=x.device).scatter_reduce_(0, inv, torch.arange(n, device=x.device), 'amin')
    order = torch.argsort(rep)                      # keep the original order of first occurrences
    rank = torch.empty_like(order); rank[order] = torch.arange(m, device=x.device)
    rep, inv = rep[order], rank[inv]
    for s in range(0, n, step):
        if not torch.equal(x[s:s + step], x[rep[inv[s:s + step]]]):
            return x, None                          # hash collision: leave the data alone
    return x[rep], inv


def _subsample(x):
    if len(x) <= M:
        return x
    g = torch.Generator().manual_seed(0)
    return x[torch.randperm(len(x), generator=g)[:M].to(x.device)]


def hubness(x, k=10):
    a = _subsample(x)
    a = a - a.mean(0, keepdim=True)
    q = (a * a).sum(1)
    D = q[:, None] + q[None] - 2 * a @ a.T
    D.fill_diagonal_(float('inf'))
    nn = D.topk(k, dim=1, largest=False).indices
    return float(torch.bincount(nn.ravel(), minlength=len(a)).max()) / k


def noise_rank(x, min_rank=5):
    a = _subsample(x).double()
    a = a - a.mean(0, keepdim=True)
    n, d = a.shape
    w = torch.linalg.eigvalsh(a @ a.T if d > n else a.T @ a).flip(0).clamp_min(0)[:min(n - 1, d)].cpu().numpy() / n
    r = d / n
    lo, hi = (1 - r**.5)**2, (1 + r**.5)**2
    t = np.linspace(lo + 1e-9, hi, 4000)
    c = np.cumsum(np.sqrt(np.maximum((hi - t) * (t - lo), 0)) / t)
    med = t[np.searchsorted(c, c[-1] / 2)]
    return max(min_rank, int((w > np.median(w[w > w[0] * 1e-9]) / med * hi).sum()))


def denoise(x, mode='auto', hub_max=20.0, min_dim=50, basis=None):
    """(data, hubness or None, rank or None). mode True: always; 'auto': above min_dim features, when hubness > hub_max.
    basis: a dict that receives mean and V with data = (x - mean) @ V when the data are reduced (to project new rows)."""
    n, d = x.shape
    h = None
    if mode == 'auto':
        if d <= min_dim:
            return x, None, None
        h = hubness(x)
        if h <= hub_max:
            return x, h, None
    r = noise_rank(x)
    if r >= min(n - 1, d):
        return x, h, None
    mu = x.mean(0, keepdim=True)
    c = (x - mu).double()
    if d <= n:
        V = torch.linalg.eigh(c.T @ c)[1].flip(1)[:, :r]
        if basis is not None:
            basis.update(mean=mu[0].cpu().numpy(), V=V.float().cpu().numpy())
        return (c @ V).float().contiguous(), h, r
    w, U = torch.linalg.eigh(c @ c.T)
    sv = w.flip(0)[:r].clamp_min(0).sqrt()
    if basis is not None:       # scores = c @ V with V = c' u / sqrt(w)
        V = (c.T @ U.flip(1)[:, :r]) * torch.where(sv > 1e-6 * sv.max(), 1.0 / sv.clamp_min(1e-30), torch.zeros_like(sv))
        basis.update(mean=mu[0].cpu().numpy(), V=V.float().cpu().numpy())
    return (U.flip(1)[:, :r] * sv).float().contiguous(), h, r
