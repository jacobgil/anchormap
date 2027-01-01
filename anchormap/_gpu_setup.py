"""GPU engine setup pieces (PyTorch): PCA, kNN, affinities, centres-first start layout."""
import math
import os

import numpy as np
import torch

from anchormap._gpu_kernels import smacof_2d


def _pca(x, dim, basis=False):
    """PCA scores. basis: also (mean, V) with scores = (x - mean) @ V (V None: no rotation), to project new rows."""
    mu = x.mean(0, keepdim=True)
    x = x - mu
    if x.shape[1] <= dim:
        return (x, mu[0], None) if basis else x
    if x.shape[0] <= dim:
        # fewer points than dimensions (e.g. Olivetti, 400 x 4096): exact rotation into the rows' span,
        # all pairwise distances unchanged
        u, sv, vh = torch.linalg.svd(x, full_matrices=False)
        return (u * sv, mu[0], vh.T) if basis else u * sv
    _, _, v = torch.pca_lowrank(x, q=dim, center=False, niter=4)
    return (x @ v[:, :dim], mu[0], v[:, :dim]) if basis else x @ v[:, :dim]


def knn(x, k, chunk=4096, fast=True, extra=16):
    """Exact k nearest neighbours (excluding self): (indices [n,k], distances [n,k]).
    fast: candidates from a TF32 (tensor-core) distance matrix, the k + extra best then re-ranked with exact fp32
    differences; a true neighbour is lost only if TF32 rounding (relative ~1e-3 of |x|^2) pushes it past rank
    k + extra (tests/test_knn.py checks agreement with the plain fp32 search)."""
    n = x.shape[0]
    if fast and x.is_cuda and os.environ.get('ANCHOR_KNN16', '1') == '1':
        r = _knn_fp16(x, k, chunk, extra)
        if r is not None:
            return r
    sq = (x * x).sum(1)
    idx = torch.empty(n, k, dtype=torch.long, device=x.device)
    dist = torch.empty(n, k, device=x.device)
    kc = min(n - 1, k + extra) if fast else k
    tf = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = bool(fast)
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            d = sq[s:e, None] + sq[None, :] - 2 * x[s:e] @ x.T
            d[torch.arange(e - s), torch.arange(s, e)] = float('inf')
            v, i = d.topk(kc, largest=False)
            del d
            if fast:
                for t in range(0, e - s, 512):
                    ii = i[t:t + 512]
                    dd = ((x[s + t:s + t + len(ii), None, :] - x[ii]) ** 2).sum(2)
                    vv, o = dd.topk(k, largest=False)
                    idx[s + t:s + t + len(ii)] = ii.gather(1, o); dist[s + t:s + t + len(ii)] = vv.sqrt()
            else:
                idx[s:e] = i; dist[s:e] = v.clamp_min(0).sqrt()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf
    return idx, dist


def _knn_fp16(x, k, chunk=4096, extra=16):
    """Candidates from one fp16 tensor-core GEMM per chunk (same 10-bit mantissa as TF32) on centred data scaled to
    unit max norm, ranked by x_i.x_j - |x_j|^2 / 2 (the row term does not change the order), written as the product
    (x_i, 1).(x_j, -|x_j|^2 / 2) with widths padded to a multiple of 16; the k + extra best are re-ranked with exact fp32
    squared differences in a Triton kernel (no gathered [m, kc, D] temporaries).
    MNIST 70k x 784: 0.68 -> 0.21 s, CIFAR-10 3.5x, identical neighbour sets up to ties.
    None when fp16 would lose precision (one point's norm >> the typical norm) or Triton is missing."""
    from anchormap._gpu_kernels import HAVE_TRITON
    if not HAVE_TRITON:
        return None
    from anchormap._gpu_kernels import rerank, topk_rows
    n = x.shape[0]
    x = (x - x.mean(0)).contiguous().float()
    nrm = (x * x).sum(1).sqrt()
    scale = float(nrm.max())
    if scale == 0 or scale > 1e3 * float(nrm.median()):
        return None
    xh = (x / scale).half()
    hsq = (xh.float() ** 2).sum(1).mul_(0.5).half()
    kc = min(n - 1, k + extra)
    pad = lambda t: torch.nn.functional.pad(t, (0, -t.shape[1] % 16)).contiguous()
    xj = pad(torch.cat([xh, -hsq[:, None]], 1)); xi = pad(torch.cat([xh, torch.ones_like(hsq)[:, None]], 1)); x = pad(x)
    idx = torch.empty(n, k, dtype=torch.long, device=x.device)
    dist = torch.empty(n, k, device=x.device)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        g = xi[s:e] @ xj.T
        g[torch.arange(e - s), torch.arange(s, e)] = float('-inf')
        i = topk_rows(g, kc)
        del g
        dd = rerank(x, i, s)
        dd[i == torch.arange(s, e, device=x.device)[:, None]] = float('inf')
        vv, o = dd.topk(k, largest=False)
        idx[s:e] = i.gather(1, o); dist[s:e] = vv.clamp_min(0).sqrt()
    return idx, dist


def knn_ivf(x, k, nlist=None, nprobe=8, seed=0, block=8192):
    """Approximate kNN with an inverted file on the GPU: points are bucketed by k-means cells; each
    cell's points are compared only with the members of the cell's ``nprobe`` nearest cells."""
    n = x.shape[0]
    from anchormap._gpu_emeans import emeans
    nlist = nlist or int(4 * math.sqrt(n))
    sample = x[torch.randperm(n, device=x.device, generator=torch.Generator(device=x.device).manual_seed(seed))[:min(n, 64 * nlist)]]
    cen, _, _ = emeans(sample, nlist, epochs=4, seed=seed)
    assign = torch.cat([torch.cdist(x[s:s + 65536], cen).argmin(1) for s in range(0, n, 65536)])
    order = torch.argsort(assign)
    sizes = torch.bincount(assign, minlength=nlist)
    starts = torch.cumsum(sizes, 0) - sizes
    probe = torch.cdist(cen, cen).topk(min(nprobe, nlist), largest=False).indices      # [nlist, nprobe]
    idx = torch.empty(n, k, dtype=torch.int32, device=x.device)            # int32: these lists are the largest arrays of a fit
    dist = torch.empty(n, k, device=x.device)
    starts_l, sizes_l, probe_l = starts.tolist(), sizes.tolist(), probe.tolist()
    for cell in range(nlist):
        if sizes_l[cell] == 0:
            continue
        q = order[starts_l[cell]:starts_l[cell] + sizes_l[cell]]
        cand = torch.cat([order[starts_l[p]:starts_l[p] + sizes_l[p]] for p in probe_l[cell]])
        for a in range(0, len(q), block):
            qa = q[a:a + block]
            d = torch.cdist(x[qa], x[cand])
            d[qa[:, None] == cand[None, :]] = float('inf')
            kk = min(k, len(cand) - 1)
            v, j = d.topk(kk, largest=False)
            if kk < k:  # tiny candidate set: pad with the last neighbour
                v = torch.cat([v, v[:, -1:].expand(-1, k - kk)], 1); j = torch.cat([j, j[:, -1:].expand(-1, k - kk)], 1)
            idx[qa] = cand[j].int(); dist[qa] = v
    return idx, dist


def knn_refine(x, idx, dist, rounds=2, chunk=8192, fan=16):
    """NN-descent rounds on the GPU: each point checks the ``fan`` nearest neighbours of its ``fan`` nearest
    neighbours (k + fan^2 candidates; fan = k is full neighbour-of-neighbour search, k + k^2 candidates).
    From the second round on the results are written into the input tensors (two copies of the graph in memory, not
    three): idx and dist must not be used by the caller afterwards."""
    n, k = idx.shape
    f = min(fan, k) if fan else k
    m = k + f * f
    chunk = max(16, min(chunk, int(2.5e8 / (m * x.shape[1]))))
    spare = None
    for _ in range(rounds):
        new_i, new_d = spare if spare is not None else (torch.empty_like(idx), torch.empty_like(dist))
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            cand = torch.cat([idx[s:e], idx[idx[s:e, :f]][:, :, :f].reshape(e - s, -1)], 1)   # [c, k + f*f]
            t = x[cand]; t.sub_(x[s:e, None, :]); t.square_()      # one temporary instead of three (same values)
            d = t.sum(2).clamp_min(0).sqrt(); del t
            d[cand == torch.arange(s, e, device=x.device)[:, None]] = float('inf')
            # Remove duplicates: sort candidates, mask repeats.
            cs, order = cand.sort(1)
            ds = d.gather(1, order)
            ds[:, 1:][cs[:, 1:] == cs[:, :-1]] = float('inf')
            v, j = ds.topk(k, largest=False)
            new_i[s:e] = cs.gather(1, j); new_d[s:e] = v
        spare = (idx, dist)                 # read this round, free to be overwritten in the next
        idx, dist = new_i, new_d
    return idx, dist


def fuzzy_weights(dist, k, iters=64):
    """UMAP-style membership strengths: w_ij = exp(-(d_ij - rho_i) / sigma_i), sum_j w_ij = log2(k)."""
    rho = dist[:, :1]
    target = math.log2(k)
    lo = torch.zeros_like(rho); hi = torch.full_like(rho, float('inf')); sigma = torch.ones_like(rho)
    for _ in range(iters):
        s = torch.exp(-(dist - rho).clamp_min(0) / sigma).sum(1, keepdim=True)
        too_big = s > target
        hi = torch.where(too_big, sigma, hi)
        lo = torch.where(too_big, lo, sigma)
        sigma = torch.where(torch.isinf(hi), sigma * 2, (lo + hi) / 2)
    return torch.exp(-(dist - rho).clamp_min(0) / sigma), sigma.squeeze(1)


def perplexity_weights(dist, perplexity, iters=64):
    """t-SNE affinities on the kNN distances: p_j|i = exp(-d^2 / 2 s_i^2) / Z_i with entropy log(perplexity)."""
    d2 = dist ** 2
    d2 = d2 - d2.min(1, keepdim=True).values      # = d2[:, :1] for sorted rows (the kNN order)
    target = math.log(perplexity)
    lo = torch.full_like(d2[:, :1], 1e-20); hi = torch.full_like(lo, 1e20); beta = torch.ones_like(lo)
    for _ in range(iters):
        p = torch.exp(-d2 * beta); z = p.sum(1, keepdim=True).clamp_min(1e-20); p = p / z
        h = -(p * torch.log(p.clamp_min(1e-20))).sum(1, keepdim=True)
        big = h > target          # entropy too high -> sharpen (raise beta)
        lo = torch.where(big, beta, lo); hi = torch.where(big, hi, beta)
        beta = torch.where(hi >= 1e19, beta * 2, (lo + hi) / 2)
    return p * dist.shape[1]     # row sums = k, comparable to fuzzy weights


def _symmetric_edges_sort(idx, w, n, mode, keep_all=False):
    dev = idx.device
    k = idx.shape[1]
    key = torch.cat([torch.arange(n, device=dev).repeat_interleave(k) * n + idx.reshape(-1),
                     idx.reshape(-1) * n + torch.arange(n, device=dev).repeat_interleave(k)])
    key, order = key.sort()
    v = w.reshape(-1).float()
    vv = v[order % v.numel()]                       # order indexes the concatenation [v, v]
    del order
    flag = torch.ones(key.numel(), dtype=torch.bool, device=dev)
    flag[1:] = key[1:] != key[:-1]
    seg = (flag.cumsum(0, dtype=torch.int32) - 1)
    uk = key[flag]
    del key, flag
    ssum = torch.zeros(uk.numel(), device=dev).index_add_(0, seg, vv)
    if mode == 'union':
        sq = torch.zeros(uk.numel(), device=dev).index_add_(0, seg, vv * vv)
        val = ssum - (ssum * ssum - sq) / 2
        del sq
    elif mode == 'geo':      # sqrt(w_ij w_ji); 0 for one-sided edges
        sq = torch.zeros(uk.numel(), device=dev).index_add_(0, seg, vv * vv)
        val = ((ssum * ssum - sq) / 2).clamp_min(0).sqrt()
        del sq
    else:
        val = ssum * 0.5
    del seg, vv, ssum
    if keep_all:
        return uk // n, uk % n, val
    keep = val > 1e-3 * (1.0 if mode == 'union' else float(val.mean()))
    uk = uk[keep]
    return uk // n, uk % n, val[keep]


SYM_BUCKET = 1 << 23      # edges per sort in symmetric_blend (larger inputs are sorted in row ranges)


def symmetric_blend(idx, w, n, b):
    """p_ij = (1 - b) (w_ij + w_ji) / 2 + b sqrt(w_ij w_ji) over the union of kNN edges, edges below 1e-3 x the
    mean dropped: the two _symmetric_edges_sort calls ('mean', 'geo') with one sort. Returns (ei, ej, ew), int32 and float32.

    The keys i * n + j of both directions are sorted and reduced in ranges of rows i (about SYM_BUCKET edges each):
    the ranges hold disjoint keys, so the result is that of one global sort at a fraction of its memory."""
    dev = idx.device
    k = idx.shape[1]
    E = n * k
    flat = idx.reshape(-1)
    v = w.reshape(-1).float()
    P = max(1, -(-2 * E // SYM_BUCKET))
    rows_per = -(-n // P)
    keys, vals = [], []
    for a in range(0, n, rows_per):
        z = min(n, a + rows_per)
        # edges out of rows [a, z) (a slice) and edges into them (their positions in the flat list)
        fwd = torch.arange(a, z, device=dev).repeat_interleave(k) * n + flat[a * k:z * k].long()
        if P == 1:
            pos = torch.arange(E, device=dev)
        else:
            pos = ((flat >= a) & (flat < z)).nonzero().squeeze(1)
        key = torch.cat([fwd, flat[pos].long() * n + torch.div(pos, k, rounding_mode='floor')])
        src = torch.cat([torch.arange(a * k, z * k, device=dev), pos])
        del fwd, pos
        key, order = key.sort()
        vv = v[src[order]]
        del order, src
        flag = torch.ones(key.numel(), dtype=torch.bool, device=dev)
        flag[1:] = key[1:] != key[:-1]
        seg = (flag.cumsum(0, dtype=torch.int32) - 1)
        uk = key[flag]
        del key, flag
        ssum = torch.zeros(uk.numel(), device=dev).index_add_(0, seg, vv)
        sq = torch.zeros(uk.numel(), device=dev).index_add_(0, seg, vv * vv)
        del seg, vv
        keys.append(uk); vals.append((1 - b) * (ssum * 0.5) + b * ((ssum * ssum - sq) / 2).clamp_min(0).sqrt())
        del uk, ssum, sq
    least = 1e-3 * float(torch.cat(vals).mean())
    keep = [v > least for v in vals]
    ew = torch.cat([v[t] for v, t in zip(vals, keep)]); del vals
    ei, ej = [], []
    for t in keep:
        uk = keys.pop(0)[t]; ei.append((uk // n).int()); ej.append((uk % n).int()); del uk
    ei = torch.cat(ei)
    return ei, torch.cat(ej), ew


def _centre_geodesic(c, geo_k=10):
    """Geodesic distances between micro-centres (Isomap-style: shortest paths in their kNN graph). Disconnected
    components (e.g. COIL-20's separate rings): Euclidean distance times the median geodesic/Euclidean ratio.
    All-pairs shortest paths by Floyd-Warshall on the GPU (the values of scipy's Dijkstra, in float32)."""
    k_ = c.shape[0]
    dcc = torch.cdist(c.double(), c.double())
    kg = min(geo_k, k_ - 1)
    nbr = dcc.topk(kg + 1, largest=False).indices[:, 1:]
    G = torch.full_like(dcc, float('inf'))
    r_ = torch.arange(k_, device=c.device)[:, None].expand(-1, kg)
    G[r_, nbr] = dcc[r_, nbr]
    G = torch.minimum(G, G.T)                                   # undirected kNN graph
    G.fill_diagonal_(0)
    from anchormap._gpu_kernels import HAVE_TRITON
    if G.is_cuda and HAVE_TRITON:
        from anchormap._gpu_paths import floyd_warshall
        G = floyd_warshall(G.float()).double()
    else:
        for v in range(k_):
            G = torch.minimum(G, G[:, v:v + 1] + G[v:v + 1, :])
    bad = ~torch.isfinite(G)
    off = ~bad & (dcc > 0)
    ratio = torch.quantile(G[off] / dcc[off], 0.5) if bool(off.any()) else torch.tensor(1.0, device=c.device, dtype=G.dtype)
    G = torch.where(bad, dcc * ratio, G)
    return G.to(c.dtype)


def smacof(d, y, weights=None, iters=300, fast=False):
    """Stress majorization (SMACOF) of the centre distances, from the classical-MDS start. Pair weights =
    product of the centres' point counts (big centres matter more), so it fits the data's distances."""
    start = y
    if fast and weights is not None and y.is_cuda and y.shape[1] == 2 and int((weights > 0).sum()) > 2:
        y = smacof_2d(d, y, weights, iters)
        return y if torch.isfinite(y).all() else start
    d = d.double(); y = y.double()
    W = torch.ones_like(d) if weights is None else (weights[:, None] * weights[None, :]).double()
    W = W / W.mean(); W.fill_diagonal_(0)
    live = W.sum(1) > 0
    idx = None
    if fast and weights is not None and not bool(live.all()) and int(live.sum()) > 2:
        # zero-weight points (empty centres) do not interact: solve on the others (the full problem's pseudo-inverse
        # gives the same positions for them and 0 for the empty ones) instead of a slow float64 pinv on the GPU
        idx = torch.nonzero(live).squeeze(1)
        W = W[idx][:, idx]; y = y[idx]
    floor = 1e-6 * float(d.mean())
    if idx is not None:
        d = d[idx][:, idx]
    V = -W.clone(); V.fill_diagonal_(0); V.diagonal().copy_(W.sum(1))
    if fast and bool((W.sum(1) > 0).all()):
        # V is a connected graph Laplacian (all off-diagonal weights > 0): pinv(V) = inv(V + J/n) - J/n.
        J = torch.full_like(V, 1.0 / V.shape[0])
        Vp = torch.linalg.inv(V + J) - J
    else:
        Vp = torch.linalg.pinv(V)
    for _ in range(iters):
        dy = torch.cdist(y, y).clamp_min(floor)
        B = -W * d / dy; B.fill_diagonal_(0); B.diagonal().copy_(-B.sum(1))
        y = Vp @ (B @ y)
    if idx is not None:
        out = torch.zeros(len(live), y.shape[1], dtype=y.dtype, device=y.device); out[idx] = y; y = out
    y = y.float()
    return y if torch.isfinite(y).all() else start


def classical_mds(d, dim):
    n = d.shape[0]
    if n >= 128:
        y = _leading_mds(d, dim)
        if y is not None:
            return y
    j = torch.eye(n, device=d.device) - 1.0 / n
    b = -0.5 * j @ (d ** 2) @ j
    val, vec = torch.linalg.eigh(b)
    val, vec = val.flip(0)[:dim], vec.flip(1)[:, :dim]
    return vec * val.clamp_min(0).sqrt()


def _leading_mds(d, dim, block=16):
    """Classical MDS by block power iteration on B^2 (B: the doubly centred -d^2 / 2) with a Rayleigh-Ritz step, instead of a
    full eigendecomposition of B; None when the leading pairs have not converged."""
    n = d.shape[0]; a = d.float().square(); r = a.mean(1, keepdim=True)
    b = -0.5 * (a - r - r.T + a.mean()); tr = b.diagonal().abs().sum().clamp_min(1e-30); b = b / tr
    b2 = b @ b; b2 = b2 / b2.diagonal().sum(); b4 = b2 @ b2; b4 = b4 / b4.diagonal().sum(); b8 = b4 @ b4
    Q = torch.randn(n, block, device=d.device, generator=torch.Generator(device=d.device).manual_seed(7))

    def orth(Q):            # one round trip of a block x block matrix
        w, U = np.linalg.eigh((Q.T @ Q).double().cpu().numpy())
        return Q @ torch.as_tensor(U / np.sqrt(np.maximum(w, 1e-12 * w[-1] + 1e-300)), dtype=torch.float32, device=Q.device)
    for A in (b8, b8, b2, b2):          # 20 multiplications by b
        Q = A @ Q; Q = orth(Q / Q.norm())
    for more in range(4):               # another 24, up to three times
        if more:
            for A in (b8, b8, b8):
                Q = A @ Q; Q = orth(Q / Q.norm())
        Q = orth(Q)
        BQ = b @ Q
        w, U = np.linalg.eigh((Q.T @ BQ).double().cpu().numpy())
        w, U = w[::-1][:dim].copy(), U[:, ::-1][:, :dim].copy()
        U = torch.as_tensor(U, dtype=torch.float32, device=d.device); wt = torch.as_tensor(w, dtype=torch.float32, device=d.device)
        V = Q @ U
        if w[-1] > 0 and float((BQ @ U - V * wt).square().sum().sqrt()) < 1e-2 * w[-1]:
            return V * (wt * tr).clamp_min(0).sqrt()            # b was divided by tr
    return None


def morton_order(y):
    """The points of a map along a Morton curve: points close in this order are close on the map."""
    lo = y.min(0).values
    q = ((y - lo) / (y.max(0).values - lo).max().clamp_min(1e-30) * 16383).long().clamp_(0, 16383)

    def spread(v):
        v = (v | (v << 8)) & 0x00FF00FF; v = (v | (v << 4)) & 0x0F0F0F0F; v = (v | (v << 2)) & 0x33333333
        return (v | (v << 1)) & 0x55555555
    return (spread(q[:, 0]) | (spread(q[:, 1]) << 1)).int().argsort()


def local_offsets(x, c, cy, assign, m, ridge=1e-2):
    """Per-centre affine maps (ridge regression from the centre's ``m`` nearest centres): a point's
    offset from its centre in the full space, mapped to the plane."""
    k = c.shape[0]
    nb = torch.cdist(c, c).topk(min(m, k), largest=False).indices          # [k, m] (includes itself)
    dx = c[nb] - c[:, None]                                                # [k, m, d]
    dy = cy[nb] - cy[:, None]                                              # [k, m, 2]
    gram = dx.transpose(1, 2) @ dx                                         # [k, d, d]
    lam = ridge * gram.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] + 1e-6
    A = torch.linalg.solve(gram + lam * torch.eye(x.shape[1], device=x.device), dx.transpose(1, 2) @ dy)  # [k, d, 2]
    out = torch.empty(x.shape[0], cy.shape[1], device=x.device)
    for s in range(0, x.shape[0], 16384):
        a = assign[s:s + 16384]
        out[s:s + 16384] = ((x[s:s + 16384] - c[a])[:, None, :] @ A[a]).squeeze(1)
    return out
