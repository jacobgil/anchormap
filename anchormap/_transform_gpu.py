"""PyTorch versions of the neighbour search and the iterations of _transform.py (same arithmetic, float32), and the
Triton kernels of the near sums of its repulsion field."""
import numpy as np
import torch

from anchormap import _rank_sizes as S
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


try:
    import triton
    import triton.language as tl
    from anchormap._gpu_launch import fast
    HAVE_TRITON = True
except Exception:       # a model fitted on a GPU can be used where Triton is missing: the near sums then run in PyTorch
    HAVE_TRITON = False

PAD = 5                # empty cells around the cell list: a row outside the fitted map needs no bounds tests

if HAVE_TRITON:
    @fast
    @triton.jit
    def _near2_kernel(yq, src, start, out, m, n, S1, lo0, lo1, inv_cs, c0max, c1max, r0sq, idr, r1sq,
                      BI: tl.constexpr, BJ: tl.constexpr):
        # yq [m, 2] rows; src [2, n] fitted points in cell order; start [cells + 1]; cells (c0 + PAD) * S1 + (c1 + PAD).
        # out [m, 3]: sums over the fitted points closer than r1 of k (1 - S) and k^2 (1 - S) (y - y_j).
        pid = tl.program_id(0)
        i = pid * BI + tl.arange(0, BI)
        mi = i < m
        y0 = tl.load(yq + 2 * i, mask=mi, other=0.0)
        y1 = tl.load(yq + 2 * i + 1, mask=mi, other=0.0)
        c0 = tl.minimum(tl.maximum(tl.floor((y0 - lo0) * inv_cs), -3.0), c0max).to(tl.int32) + 5
        c1 = tl.minimum(tl.maximum(tl.floor((y1 - lo1) * inv_cs), -3.0), c1max).to(tl.int32) + 5
        c = c0 * S1 + c1
        z = tl.zeros([BI], dtype=tl.float32); f0 = tl.zeros([BI], dtype=tl.float32); f1 = tl.zeros([BI], dtype=tl.float32)
        for dx in tl.static_range(5):
            cc = c + (dx - 2) * S1
            rs = tl.load(start + cc - 2, mask=mi, other=0)
            re = tl.load(start + cc + 3, mask=mi, other=0)
            longest = tl.max(re - rs, 0)
            for s in range(0, longest, BJ):
                j = rs[:, None] + s + tl.arange(0, BJ)[None, :]
                mj = j < re[:, None]
                d0 = y0[:, None] - tl.load(src + j, mask=mj, other=0.0)
                d1 = y1[:, None] - tl.load(src + n + j, mask=mj, other=0.0)
                r2 = d0 * d0 + d1 * d1
                k = 1.0 / (1.0 + r2)
                u = tl.minimum(tl.maximum((r2 - r0sq) * idr, 0.0), 1.0)
                kw = k * (1.0 - u * u * u * (u * (6.0 * u - 15.0) + 10.0))
                kw = tl.where(mj & (r2 < r1sq), kw, 0.0)
                kk = kw * k
                z += tl.sum(kw, 1); f0 += tl.sum(kk * d0, 1); f1 += tl.sum(kk * d1, 1)
        tl.store(out + 3 * i, z, mask=mi)
        tl.store(out + 3 * i + 1, f0, mask=mi)
        tl.store(out + 3 * i + 2, f1, mask=mi)

    @fast
    @triton.jit
    def _near3_kernel(yq, src, start, out, m, n, S1, S2, lo0, lo1, lo2, inv_cs, c0max, c1max, c2max, r0sq, idr, r1sq,
                      BI: tl.constexpr, BJ: tl.constexpr):
        # as _near2_kernel in 3-D: cells ((c0 + PAD) * S1 + c1 + PAD) * S2 + c2 + PAD, out [m, 4]
        pid = tl.program_id(0)
        i = pid * BI + tl.arange(0, BI)
        mi = i < m
        y0 = tl.load(yq + 3 * i, mask=mi, other=0.0)
        y1 = tl.load(yq + 3 * i + 1, mask=mi, other=0.0)
        y2 = tl.load(yq + 3 * i + 2, mask=mi, other=0.0)
        c0 = tl.minimum(tl.maximum(tl.floor((y0 - lo0) * inv_cs), -3.0), c0max).to(tl.int32) + 5
        c1 = tl.minimum(tl.maximum(tl.floor((y1 - lo1) * inv_cs), -3.0), c1max).to(tl.int32) + 5
        c2 = tl.minimum(tl.maximum(tl.floor((y2 - lo2) * inv_cs), -3.0), c2max).to(tl.int32) + 5
        c = (c0 * S1 + c1) * S2 + c2
        z = tl.zeros([BI], dtype=tl.float32); f0 = tl.zeros([BI], dtype=tl.float32)
        f1 = tl.zeros([BI], dtype=tl.float32); f2 = tl.zeros([BI], dtype=tl.float32)
        for dx in tl.static_range(5):
            for dy in tl.static_range(5):
                cc = c + ((dx - 2) * S1 + (dy - 2)) * S2
                rs = tl.load(start + cc - 2, mask=mi, other=0)
                re = tl.load(start + cc + 3, mask=mi, other=0)
                longest = tl.max(re - rs, 0)
                for s in range(0, longest, BJ):
                    j = rs[:, None] + s + tl.arange(0, BJ)[None, :]
                    mj = j < re[:, None]
                    d0 = y0[:, None] - tl.load(src + j, mask=mj, other=0.0)
                    d1 = y1[:, None] - tl.load(src + n + j, mask=mj, other=0.0)
                    d2 = y2[:, None] - tl.load(src + 2 * n + j, mask=mj, other=0.0)
                    r2 = d0 * d0 + d1 * d1 + d2 * d2
                    k = 1.0 / (1.0 + r2)
                    u = tl.minimum(tl.maximum((r2 - r0sq) * idr, 0.0), 1.0)
                    kw = k * (1.0 - u * u * u * (u * (6.0 * u - 15.0) + 10.0))
                    kw = tl.where(mj & (r2 < r1sq), kw, 0.0)
                    kk = kw * k
                    z += tl.sum(kw, 1); f0 += tl.sum(kk * d0, 1); f1 += tl.sum(kk * d1, 1); f2 += tl.sum(kk * d2, 1)
        tl.store(out + 4 * i, z, mask=mi)
        tl.store(out + 4 * i + 1, f0, mask=mi)
        tl.store(out + 4 * i + 2, f1, mask=mi)
        tl.store(out + 4 * i + 3, f2, mask=mi)


class _Field:
    def __init__(self, field, dev):
        self.values = torch.as_tensor(field.values, device=dev)
        self.lo = torch.as_tensor(field.lo, device=dev, dtype=torch.float32)
        self.G = torch.as_tensor(field.G, device=dev)
        self.hi = self.lo + (self.G - 1) * field.h
        self.h, self.dim, self.z = float(field.h), field.dim, float(field.z)
        self.upper = torch.as_tensor(field.corners == 1, device=dev)[None]             # [1, 2^dim, dim]
        self.offsets = torch.as_tensor(field.corners @ field.strides, device=dev)
        self.strides = torch.as_tensor(field.strides, device=dev)
        self.split = field.split
        if self.split:      # the cell list of the near sums, with PAD empty cells on every side
            c = field.cells
            self.src = torch.as_tensor(c['src'], device=dev).contiguous()                  # [dim, n], cell order
            self.clo = [float(v) for v in c['lo']]; self.cs = float(c['cs'])
            self.nc = [int(v) for v in c['nc']]
            size = [v + 2 * PAD for v in self.nc]
            ci = ((self.src.T.double() - torch.as_tensor(c['lo'], device=dev)) / self.cs).floor().long()
            ci = ci.minimum(torch.as_tensor(self.nc, device=dev) - 1) + PAD
            cid = ci[:, 0]
            for a in range(1, self.dim):
                cid = cid * size[a] + ci[:, a]
            cells = int(np.prod(size))
            self.start = torch.zeros(cells + 1, dtype=torch.int32, device=dev)
            self.start[1:] = torch.cumsum(torch.bincount(cid, minlength=cells), 0)
            self.size = size

    def near(self, y):
        """[m, 1 + dim]: the sums over the fitted points closer than split[1] that the grid does not carry."""
        m, n, dim = y.shape[0], self.src.shape[1], self.dim
        r0, r1 = self.split
        if not HAVE_TRITON:
            return self._near_torch(y)
        y = y.contiguous()
        out = torch.empty(m, 1 + dim, device=y.device)
        BI = 32
        args = [float(v) for v in self.clo] + [1.0 / self.cs] + [float(v + 2) for v in self.nc] + [r0 * r0, 1.0 / (r1 * r1 - r0 * r0), r1 * r1]
        if dim == 3:
            _near3_kernel[((m + BI - 1) // BI,)](y, self.src, self.start, out, m, n, self.size[1], self.size[2], *args, BI=BI, BJ=32, num_warps=4)
        else:
            _near2_kernel[((m + BI - 1) // BI,)](y, self.src, self.start, out, m, n, self.size[1], *args, BI=BI, BJ=32, num_warps=4)
        return out

    def _near_torch(self, y):
        """The near sums without Triton: every row against every fitted point, in blocks (slow; same sums)."""
        r0, r1 = self.split
        src = self.src.T
        out = torch.empty(len(y), 1 + self.dim, device=y.device)
        step = max(1, (1 << 24) // src.shape[0])
        for s in range(0, len(y), step):
            d = y[s:s + step, None, :] - src[None]
            r2 = (d * d).sum(2)
            k = 1.0 / (1.0 + r2)
            u = ((r2 - r0 * r0) / (r1 * r1 - r0 * r0)).clamp(0.0, 1.0)
            kw = torch.where(r2 < r1 * r1, k * (1.0 - u * u * u * (u * (6.0 * u - 15.0) + 10.0)), torch.zeros_like(k))
            out[s:s + step, 0] = kw.sum(1); out[s:s + step, 1:] = ((kw * k)[:, :, None] * d).sum(1)
        return out

    def grid(self, y):
        u = ((y - self.lo) / self.h).clamp_min(0.0).minimum(self.G - 1.0)
        i0 = u.long().minimum(self.G - 2)
        f = (u - i0)[:, None, :]
        w = torch.where(self.upper, f, 1.0 - f).prod(2)                                # [m, 2^dim]
        v = self.values[(i0 * self.strides).sum(1)[:, None] + self.offsets[None, :]]   # [m, 2^dim, 1 + dim]
        return (w[:, :, None] * v).sum(1)

    def read(self, y):
        return self.grid(y) + self.near(y) if self.split else self.grid(y)


def _windows(ref, cache, dev):
    """The windows of step 4 (_transform.Windows, built on the CPU once per model) and their arrays on the device."""
    win = T.windows(ref, cache)
    wd = cache.get('windows_dev')
    if wd is None:
        wd = cache['windows_dev'] = dict(R=[torch.as_tensor(r, device=dev) for r in win.R],
                                         thr=[torch.as_tensor(t, device=dev) for t in win.thr],
                                         leaf=[torch.as_tensor(l, device=dev).long() for l in win.leaf],
                                         members=[torch.as_tensor(m, device=dev).long() for m in win.members])
    return win, wd


def _find(win, wd, p, y):
    yp = y @ wd['R'][p]
    node = torch.zeros(len(y), dtype=torch.long, device=y.device)
    for lev in range(win.levels):
        node = 2 * node + (yp[:, lev % win.dim] > wd['thr'][p][2 ** lev - 1 + node]).long()
    return node


def _scale(win, p, leaves):
    """Window scales (kept by `win`, computed on the CPU on first use) for a tensor of windows."""
    return torch.as_tensor(win.scale(p, leaves.cpu().numpy()), device=leaves.device)


def _fuzzy(d, ok):
    ds = torch.where(ok, (d - d[:, :1]).clamp_min(0.0), torch.zeros_like(d))
    lo = torch.full_like(ds[:, :1], 1e-6); hi = ds.max(1, keepdim=True).values.clamp_min(1e-3) * 8
    tgt = torch.log2(ok.sum(1, keepdim=True).clamp_min(2).to(d.dtype))
    for _ in range(16):
        mid = (lo + hi) / 2
        val = (torch.exp(-ds / mid) * ok).sum(1, keepdim=True)
        lo = torch.where(val < tgt, mid, lo); hi = torch.where(val >= tgt, mid, hi)
    w = torch.exp(-ds / ((lo + hi) / 2)) * ok
    return w / w.sum(1, keepdim=True).clamp_min(1e-30)


def densest(y, idx, dist, yr, win, wd, below=None):
    """_transform.densest_np on the device (float64 for the energies, as there)."""
    k = min(T.LOCAL_K, idx.shape[1])
    nb = idx[:, :k]
    w = _fuzzy(dist[:, :k].double(), torch.ones_like(nb, dtype=torch.bool))
    yn = yr[nb].double()
    hs = _scale(win, 0, wd['leaf'][0][nb].reshape(-1)).reshape(nb.shape).double().sort(1).values
    h = (hs[:, (k - 1) // 2:(k - 1) // 2 + 1] + hs[:, k // 2:k // 2 + 1]) / 2          # the median, as NumPy's
    cand = torch.cat([y[:, None, :].double(), yn], 1)
    d2 = ((cand[:, :, None, :] - yn[:, None, :, :]) ** 2).sum(3)
    E = (w[:, None, :] * torch.log1p(d2 / (h * h)[:, :, None])).sum(2)
    out = cand[torch.arange(len(y), device=y.device), E.argmin(1)]
    for _ in range(T.SHIFT):
        q = w / (1.0 + ((out[:, None, :] - yn) ** 2).sum(2) / (h * h))
        out = (q[:, :, None] * yn).sum(1) / q.sum(1, keepdim=True)
    if below is not None:
        out = torch.where(h < below, out, y.double())
    return out.float()


def refine(y, idx, dist, yr, pol, win, wd):
    """_transform.refine_np on the device."""
    steps, lr, tether, rep_w = int(pol['steps']), float(pol['lr']), float(pol['tether']), float(pol['rep_w'])
    k = min(T.LOCAL_K, idx.shape[1])
    for p in range(len(win.R)):
        leaf = _find(win, wd, p, y)
        h = _scale(win, p, leaf)[:, None]
        mem = wd['members'][p][leaf]; okm = mem >= 0
        zw = (yr[mem.clamp_min(0)] - y[:, None, :]) / h[:, :, None]
        inw = wd['leaf'][p][idx] == leaf[:, None]
        o = torch.sort((~inw).to(torch.uint8), dim=1, stable=True).indices[:, :k]
        nb = idx.gather(1, o); dk = dist.gather(1, o).double(); ok = inw.gather(1, o)
        w = _fuzzy(dk, ok).float()
        last = dk.gather(1, (ok.sum(1, keepdim=True) - 1).clamp_min(0))
        use = ok & (dk > 2e-3 * last) & (dk < last)
        lg = torch.where(use, torch.log(last.clamp_min(1e-12) / dk.clamp_min(1e-12)), torch.zeros_like(dk))
        dim = use.sum(1) / lg.sum(1).clamp_min(1e-9)
        nu = torch.where(use.sum(1) >= 3, 1.0 + (2.0 / dim.clamp_min(2.0)).square().clamp(0.0, 1.0), torch.ones_like(dim)).float()[:, None]
        zn = (yr[nb] - y[:, None, :]) / h[:, :, None]
        z = torch.zeros_like(y); m = torch.zeros_like(y); v = torch.zeros(len(y), 1, device=y.device)
        for t in range(steps):
            dd = z[:, None, :] - zw
            r = (dd * dd).sum(2).clamp_min(1e-12)
            rp = r ** nu                                    # r^nu once; r^(nu - 1) = r^nu / r
            q = okm / (1.0 + rp)
            rs = ((nu * rp / r * q * q)[:, :, None] * dd).sum(1)
            dn = z[:, None, :] - zn
            rn = (dn * dn).sum(2).clamp_min(1e-12)
            rp = rn ** nu
            qn = nu * rp / rn / (1.0 + rp)
            f = ((w * qn)[:, :, None] * dn).sum(1) - (rep_w / T.LOCAL_K) * rs + tether * z
            m = 0.8 * m + 0.2 * f
            v = 0.95 * v + 0.05 * (f * f).sum(1, keepdim=True)
            z = z - lr * (1.0 - (t / steps) ** 2) * m / (v.sqrt() + 1e-6)
        y = y + z * h
    return y


def rank_step(y, idx, yr, weight):
    """_transform.rank_np on the GPU (weight: of the early pull). No matrix products: their rounding depends on how many rows there are."""
    n = len(yr)
    if n < 64 or len(y) == 0:
        return y
    a, _ = S.levels(idx.shape[1], n); K = a.discs[-1][0]; C = min(n, a.ranks + S.SLACK); dev = y.device
    std = float(yr.std()); grid = T.rank_grid(std); y = (y / grid).round() * grid
    cand = torch.cat([torch.cdist(y[s:s + 1024], yr, compute_mode='donot_use_mm_for_euclid_dist').topk(C, 1, largest=False).indices for s in range(0, len(y), 1024)])
    size = torch.tensor([float(d[0]) for d in a.discs], device=dev)[:, None]; coef = torch.tensor([d[3] for d in a.discs], device=dev)[:, None]
    band = torch.zeros(len(a.discs), a.ranks, device=dev)                               # [sizes, ranks], rows sum to 1
    for q, (_, lo, hi, _) in enumerate(a.discs):
        band[q, lo:hi + 1] = 1.0 / (hi - lo + 1)
    coef = coef * (torch.arange(K, device=dev) < size)                                  # [sizes, K]
    yn = yr[idx[:, :K]]; yc = yr[cand]; unit = S.CAP * std; lo, hi = a.room; near, early, half, share = S.early(a, n)
    for t in range(S.STEPS):
        d = y[:, None] - yc
        r2, o = d.square().sum(2).clamp_min(1e-12).topk(a.ranks, 1, largest=False)
        d = d.gather(1, o[:, :, None].expand(-1, -1, 2)); lg = r2.log()
        e = y[:, None] - yn; rn = e.square().sum(2).clamp_min(1e-12)
        u = rn[:, None] * torch.exp(-(lg[:, None] * band).sum(2))[:, :, None]                         # [m, sizes, K]
        g = coef * (4 * u / (1 + u).square()) ** size
        push = S.PUSH * (g.sum(2)[:, :, None] * band).sum(1); push[:, 0] += S.ENTROPY
        pull = g.sum(1)
        if t < early:
            u = rn[:, :near] * torch.exp(-lg[:, lo:hi + 1].mean(1, keepdim=True))
            pull[:, :near] += weight * u / (u + half) * (share * u).clamp_max(1.0)
        f = ((2 * push / r2)[:, :, None] * d).sum(1) - ((2 * pull / rn)[:, :, None] * e).sum(1)
        R = torch.exp(lg[:, lo:hi + 1].mean(1, keepdim=True) / 2); f = f * R
        y = y + S.RATE * (1 - t / S.STEPS) * R.clamp_max(unit) * f / (1 + f.norm(dim=1, keepdim=True))
    return y


LOCAL_CHUNK = 8192     # rows of step 4 handled together (memory only)


def place(Z, ref, field, cache, n_iter, local=True):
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
            flat = yr.shape[1] == 2
            if local:
                win, wd = _windows(ref, cache, dev)
                if not flat:                            # 3-D: step 3 starts at the densest spot of the neighbours
                    for t in range(0, len(y), LOCAL_CHUNK):
                        e = t + LOCAL_CHUNK
                        y[t:e] = densest(y[t:e], idx[t:e], dist[t:e], yr, win, wd)
            v = torch.zeros_like(y); gains = torch.ones_like(y)
            for _ in range(n_iter):
                diff = y[:, None, :] - ny
                pw = p / (1.0 + (diff * diff).sum(2))
                g = ex * (pw[:, :, None] * diff).sum(1) - fd.read(y)[:, 1:] / fd.z
                gains = torch.where((g > 0) != (v > 0), gains + 0.2, gains * 0.8).clamp_min(0.01)
                v = T.MOMENTUM * v - T.LR * gains * g
                v = v * (T.MAX_STEP / v.norm(dim=1, keepdim=True).clamp_min(1e-12)).clamp_max(1.0)
                y = (y + v).maximum(fd.lo).minimum(fd.hi)
            if local:
                for t in range(0, len(y), LOCAL_CHUNK):
                    e = t + LOCAL_CHUNK
                    y[t:e] = densest(y[t:e], idx[t:e], dist[t:e], yr, win, wd, None if flat else T.DENSE)
                    if flat and ref.get('polish'):
                        y[t:e] = refine(y[t:e], idx[t:e], dist[t:e], yr, ref['polish'], win, wd)
                        if ref.get('rank'):
                            y[t:e] = rank_step(y[t:e], idx[t:e], yr, ref['early'])
            I[s:s + CHUNK] = idx.cpu().numpy(); D[s:s + CHUNK] = dist.cpu().numpy(); Y[s:s + CHUNK] = y.cpu().numpy()
    return I, D, Y
