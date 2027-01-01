"""The last step of a 2-D fit: smooth neighbour recall at many sizes at once (GPU; _rankpolish_cpu.py is the CPU version).

The window polish (_wpolish.py) sharpens one scale, about 15 neighbours. This step raises a smooth recall at the sizes 1, 2, 3, ... 60
and, on larger inputs, 100 and 120 together. For a point i and a size s let R_s(i) be the radius of the disc around i on the map
that holds s points (geometric mean of the distances to the map neighbours of rank about s). A data neighbour j of rank <= s counts
as recalled with the smooth indicator P_s(u), u = |y_i - y_j|^2 / R_s(i)^2, the regularised incomplete beta function I(s, s) at
1 / (1 + u): for s = 1 the Cauchy kernel, sharper around u = 1 as s grows. Its slope in log u is c_s sech(log(u) / 2)^(2 s), so
only neighbours near the edge of the disc feel a force: they are pulled in, and the points that stand at the edge are pushed out
by (nearly) the same total amount, those that are not data neighbours harder than the others. Neighbours well inside and far
outside get nothing, which is why the layout as a whole stays where the main optimisation left it.

Early pull: during the first steps the 10 nearest data neighbours of a point also pull from outside its discs, with a constant force in
log distance. It draws in neighbours that the layout left far apart, while the steps are still long. No push balances it, so it is
weak, and weaker still the farther such neighbours stand on the map as a whole (_rank_sizes.py: EARLY_...).

Global term: every step also moves a point along the gradient of the correlation, over the pairs of all points with 64 fixed random landmarks,
between the ranks of the distances in the data and the square roots of the distances on the map (the measure of the main optimisation's global
pull). Single points otherwise drift where the discs send them, whatever that does to the layout; the loss of rank correlation is largest on
small inputs, and so is the weight (_rank_sizes.py: GLOBAL_...).

A constant push from the nearest map neighbour (ENTROPY) keeps points from coinciding. The large sizes work on lists thinned by rank
(every STRIDE-th neighbour) and act on every WIDE_EVERY-th step only.

Hold: apart from that pull no force comes from a data neighbour far outside the discs, so a point with neighbours in two places would sink into the
nearer group. At the start every point gets the mean direction to those of its first 15 data neighbours that lie beyond its
candidates; the part of a move against that direction is removed, the more the larger the share of such neighbours.
"""
import math

import torch

from anchormap import _rank_sizes as S

EXACT_N = 32768          # exact search of the map neighbours up to here, windows of the map above


def _map_neighbours_exact(y, m):
    n = y.shape[0]
    out = torch.empty(n, m, dtype=torch.long, device=y.device)
    chunk = max(256, min(n, int(6e7 // n)))
    for a in range(0, n, chunk):
        d = torch.cdist(y[a:a + chunk], y)
        d[torch.arange(d.shape[0], device=y.device), torch.arange(a, a + d.shape[0], device=y.device)] = float('inf')
        out[a:a + chunk] = d.topk(m, largest=False).indices
    return out


def _map_neighbours_windows(y, m, size=1024, rotations=3, batch=48):
    """Approximate map neighbours for large n: the m nearest inside k-d windows of `size` points, for several rotations
    of the map (window borders move), merged. A neighbour is missed only if a border separates the pair every time."""
    from anchormap._wpolk import kd_order, kd_tables
    n = y.shape[0]
    tables = kd_tables(n, max(1, int(math.ceil(math.log2(n / size)))), y.device)
    full = (n // size) * size
    best = dist = None
    for p in range(rotations):
        a = math.pi * p / (2 * rotations) + 0.1
        R = torch.tensor([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], device=y.device, dtype=y.dtype)
        order = kd_order(y @ R, tables)
        o = order[:full].view(-1, size)
        if full < n:
            o = torch.cat([o, order[-size:].view(1, size)])
        new = torch.empty(n, m, dtype=torch.int32, device=y.device); far = torch.empty(n, m, device=y.device)
        for b in range(0, o.shape[0], batch):
            ob = o[b:b + batch]; yw = y[ob]
            d = torch.cdist(yw, yw); d.diagonal(dim1=1, dim2=2).fill_(float('inf'))
            v, li = d.topk(m, dim=2, largest=False)
            gi = ob.gather(1, li.reshape(ob.shape[0], -1)).view(li.shape).int()
            if full < n and b + batch >= o.shape[0]:      # the tail window only fills the points no other window holds
                t = n - full
                new[ob[-1, size - t:]] = gi[-1, size - t:]; far[ob[-1, size - t:]] = v[-1, size - t:]
                ob, gi, v = ob[:-1], gi[:-1], v[:-1]
            new[ob.reshape(-1)] = gi.reshape(-1, m); far[ob.reshape(-1)] = v.reshape(-1, m)
        if best is None:
            best, dist = new, far; continue
        for a in range(0, n, 65536):                             # merged in place, in blocks: these lists are large
            i, o = torch.cat([best[a:a + 65536], new[a:a + 65536]], 1).sort(1); d = torch.cat([dist[a:a + 65536], far[a:a + 65536]], 1).gather(1, o)
            d[:, 1:][i[:, 1:] == i[:, :-1]] = float('inf')       # the same neighbour found by several rotations: keep one
            v, o = d.topk(m, largest=False); best[a:a + 65536] = i.gather(1, o); dist[a:a + 65536] = v
    return best


def _hold(y, cand, nb, gamma):
    """(direction [n, 2], share [n, 1]) of the hold, see above."""
    n = y.shape[0]
    reach = torch.cat([(y[a:a + 16384, None, :] - y[cand[a:a + 16384]]).square().sum(-1).max(1).values for a in range(0, n, 16384)]).sqrt()
    d = y[nb[:, :15]] - y[:, None, :]
    r = d.square().sum(-1).sqrt().clamp_min(1e-12)
    c = (d / r[..., None] * (r > reach[:, None])[..., None]).sum(1) / d.shape[1]
    share = c.square().sum(1, keepdim=True).sqrt()
    return (c / share.clamp_min(1e-9)).contiguous(), (gamma * share).clamp_max(1.0).contiguous()


def landmark_ranks(x, seed):
    """(landmarks [L], ranks [n, L]) for the global term: ranks of the distances from the points x [n, d] to the landmarks among all n L of them,
    centred and scaled to unit norm. None: too few points."""
    lm = S.landmarks(len(x), seed)
    if lm is None:
        return None
    lm = torch.as_tensor(lm, device=x.device)
    order = torch.cdist(x, x[lm], compute_mode='use_mm_for_euclid_dist').flatten().argsort()
    A = torch.empty(len(order), device=x.device); A[order] = torch.linspace(-1, 1, len(order), device=x.device); del order
    A -= A.mean(); A /= A.norm()
    return lm, A.view(len(x), -1)


@torch.no_grad()
def rankpolish(y, nb, ranks=None, hold=S.HOLD):
    """y [n, 2] the map, nb [n, k] the data neighbours of every point, nearest first (S.NEIGHBOURS of them, or all there are),
    ranks: landmark_ranks of the data (None: no global term). Returns the refined map (same device) and the weight of the early pull; fewer than 64 points: y unchanged."""
    from anchormap._gpu_setup import morton_order
    from anchormap._rankpolk import Level, correlation, early_pull, early_weight, move, move_global, rank, strangers
    n = y.shape[0]
    if n < 64:
        return y, 0.0
    # Points along a Morton curve of the map: a point and its neighbours, on the map and in the data, sit close in memory.
    order = morton_order(y); inv = torch.empty_like(order); inv[order] = torch.arange(n, device=y.device)
    y = y[order].contiguous(); inv32 = inv.int(); nb = torch.cat([inv32[nb[order[s:s + 65536]]] for s in range(0, n, 65536)])
    if ranks is not None:
        lm, A = inv[ranks[0]], ranks[1][order].contiguous(); weight_global = S.global_weight(n) * n * float(y.std())
    a, b = S.levels(nb.shape[1], n); C = S.candidates(a, b, n)
    cand = _map_neighbours_exact(y, C) if n <= EXACT_N else _map_neighbours_windows(y, C)
    level = Level(a, nb, S.ENTROPY)
    wide = Level(b, nb[:, S.STRIDE - 1::S.STRIDE], 0.0) if b.discs else None
    known = nb[:, :S.STRIDE * wide.smax if wide else level.smax].contiguous()
    hold_dir, share = _hold(y, cand, nb, hold) if hold > 0 else (None, None)
    cand = cand.int().contiguous()
    mask, wide_mask = strangers(cand, known, level.smax)
    unit = S.CAP * float(y.std()); _, early, half, map_share = S.early(a, n)
    F = torch.empty(n, 2, device=y.device); radius = torch.empty(n, device=y.device)
    for t in range(S.STEPS):
        w = wide if t % S.WIDE_EVERY == 0 else None
        if t % S.RERANK == 0:
            rank(y, cand, level, mask, w, wide_mask, S.STRIDE)
        level.add_force(y, F.zero_(), radius=radius)
        if w is not None:
            w.add_force(y, F, mult=float(S.WIDE_EVERY))
        if t < early:
            if t == 0:
                weight = early_weight(y, level.nb, radius, map_share)
            early_pull(y, level.nb, radius, F, weight, half, map_share)
        rate = S.RATE * (1.0 - t / S.STEPS)
        if ranks is None:
            move(y, F, radius, hold_dir, share, rate, unit)
            continue
        at = y[lm]                              # the landmarks at the start of the step
        if t % S.GLOBAL_EVERY == 0:
            stats = correlation(y, at, A)
        move_global(y, at, A, stats, weight_global, F, radius, hold_dir, share, rate, unit)
    return y[inv], float(weight)
