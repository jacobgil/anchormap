"""Kernels of the window polish (same arithmetic as the PyTorch expressions in _wpolish) and of the balanced k-d order."""
import math

import numpy as np
import torch
import triton
import triton.language as tl

from anchormap._gpu_launch import fast


@fast
@triton.jit
def _mass(px, py, psc, pq, S: tl.constexpr):
    i = tl.program_id(0); w = i // S; base = w * S
    cols = tl.arange(0, S)
    dx = tl.load(px + i) - tl.load(px + base + cols); dy = tl.load(py + i) - tl.load(py + base + cols)
    q = tl.where(cols == i - base, 0.0, 1.0 / (1.0 + (dx * dx + dy * dy) * tl.load(psc + w)))
    tl.store(pq + i, tl.sum(q, axis=0))


@fast
@triton.jit
def _fuzzy(pd, pw, n, K, tgt, ITERS: tl.constexpr, BR: tl.constexpr, KP: tl.constexpr):
    # row-normalised fuzzy weights of the sorted distances of BR rows (bisection of the width, as _wpolish._fuzzy)
    r = (tl.program_id(0) * BR + tl.arange(0, BR)).to(tl.int64)
    c = tl.arange(0, KP)
    rm = r < n; cm = c < K
    m2 = rm[:, None] & cm[None, :]
    d0 = tl.load(pd + r * K, mask=rm, other=0.0)
    ds = tl.maximum(tl.load(pd + r[:, None] * K + c[None, :], mask=m2, other=0.0) - d0[:, None], 0.0)
    hi = tl.maximum(tl.maximum(tl.load(pd + r * K + (K - 1), mask=rm, other=0.0) - d0, 0.0), 1e-3) * 8.0
    lo = tl.full([BR], 1e-6, tl.float32)
    for _ in range(ITERS):
        mid = (lo + hi) / 2
        val = tl.sum(tl.where(m2, tl.exp(-ds / mid[:, None]), 0.0), 1)
        lo = tl.where(val < tgt, mid, lo); hi = tl.where(val >= tgt, mid, hi)
    w = tl.where(m2, tl.exp(-ds / ((lo + hi) / 2)[:, None]), 0.0)
    tl.store(pw + r[:, None] * K + c[None, :], w / tl.maximum(tl.sum(w, 1), 1e-30)[:, None], mask=m2)


@fast
@triton.jit
def _att(pz, pids, pw, pnu, patt, pfe, S, K, KP: tl.constexpr):
    # attraction of point i to its window neighbours, and the opposite forces on them (pfe)
    i = tl.program_id(0).to(tl.int64); win = i // S
    c = tl.arange(0, KP); cm = c < K
    j = tl.load(pids + i * K + c, mask=cm, other=0)
    dx = tl.load(pz + 2 * i) - tl.load(pz + 2 * j, mask=cm, other=0.0)
    dy = tl.load(pz + 2 * i + 1) - tl.load(pz + 2 * j + 1, mask=cm, other=0.0)
    nu = tl.load(pnu + win)
    lr = tl.log(tl.maximum(dx * dx + dy * dy, 1e-12))
    g = tl.where(cm, tl.load(pw + i * K + c, mask=cm, other=0.0) * nu * tl.exp((nu - 1.0) * lr) / (1.0 + tl.exp(nu * lr)), 0.0)
    fx = g * dx; fy = g * dy
    tl.store(patt + 2 * i, tl.sum(fx, axis=0)); tl.store(patt + 2 * i + 1, tl.sum(fy, axis=0))
    tl.store(pfe + 2 * (i * K + c), -fx, mask=cm); tl.store(pfe + 2 * (i * K + c) + 1, -fy, mask=cm)


@fast
@triton.jit
def _rep(pz, pnu, prs, pq, prw, S: tl.constexpr, RW: tl.constexpr):
    i = tl.program_id(0); w = i // S; base = w * S
    cols = tl.arange(0, S)
    dx = tl.load(pz + 2 * i) - tl.load(pz + 2 * (base + cols)); dy = tl.load(pz + 2 * i + 1) - tl.load(pz + 2 * (base + cols) + 1)
    nu = tl.load(pnu + w)
    r = tl.maximum(dx * dx + dy * dy, 1e-12)
    p = tl.exp((nu - 1.0) * tl.log(r))                      # r^(nu-1)
    q = tl.where(cols == i - base, 0.0, 1.0 / (1.0 + p * r))
    g = nu * p * q * q
    if RW:
        g = g * tl.load(prw + i.to(tl.int64) * S + cols)
    tl.store(prs + 2 * i, tl.sum(g * dx, axis=0)); tl.store(prs + 2 * i + 1, tl.sum(g * dy, axis=0)); tl.store(pq + i, tl.sum(q, axis=0))


@fast
@triton.jit
def _upd(pz, pz0, patt, prs, pcw, pm, pv, n, S, tether, a, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    cw = tl.load(pcw + i // S, mask=ok, other=0.0)
    z0 = tl.load(pz + 2 * i, mask=ok, other=0.0); z1 = tl.load(pz + 2 * i + 1, mask=ok, other=0.0)
    f0 = tl.load(patt + 2 * i, mask=ok, other=0.0) - cw * tl.load(prs + 2 * i, mask=ok, other=0.0) + tether * (z0 - tl.load(pz0 + 2 * i, mask=ok, other=0.0))
    f1 = tl.load(patt + 2 * i + 1, mask=ok, other=0.0) - cw * tl.load(prs + 2 * i + 1, mask=ok, other=0.0) + tether * (z1 - tl.load(pz0 + 2 * i + 1, mask=ok, other=0.0))
    m0 = 0.8 * tl.load(pm + 2 * i, mask=ok, other=0.0) + 0.2 * f0; m1 = 0.8 * tl.load(pm + 2 * i + 1, mask=ok, other=0.0) + 0.2 * f1
    v = 0.95 * tl.load(pv + i, mask=ok, other=0.0) + 0.05 * (f0 * f0 + f1 * f1)
    den = tl.sqrt(v) + 1e-6
    tl.store(pm + 2 * i, m0, mask=ok); tl.store(pm + 2 * i + 1, m1, mask=ok); tl.store(pv + i, v, mask=ok)
    tl.store(pz + 2 * i, z0 - a * m0 / den, mask=ok); tl.store(pz + 2 * i + 1, z1 - a * m1 / den, mask=ok)


@fast
@triton.jit
def _kd_side(O, side, gs, gz, n, BLOCK: tl.constexpr):
    # the points at slot s of the split axis: 1 in the upper half of their group (2 (s - start) >= size)
    s = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK); m = s < n
    g = tl.load(gs + s, mask=m, other=0); z = tl.load(gz + s, mask=m, other=1)
    tl.store(side + tl.load(O + s, mask=m, other=0), (2 * (s - g) >= z).to(tl.int32), mask=m)


@fast
@triton.jit
def _kd_move(O, side, cs, out, gs, gz, n, BLOCK: tl.constexpr):
    # stable partition of the other axis' order inside every group by side; cs = running sum of the sides along that order (inclusive)
    s = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK); m = s < n
    o = tl.load(O + s, mask=m, other=0); q = tl.load(side + o, mask=m, other=0)
    g = tl.load(gs + s, mask=m, other=0); z = tl.load(gz + s, mask=m, other=1)
    up = tl.load(cs + s, mask=m, other=0) - q - tl.where(g > 0, tl.load(cs + tl.maximum(g - 1, 0), mask=m, other=0), 0)     # upper ones before s in the group
    lo = (z + 1) // 2
    tl.store(out + tl.where(q > 0, g + lo + up, s - up), o, mask=m)


def usable(s):
    return 64 <= s <= 1024 and s & (s - 1) == 0


def mass(x, y, scale):
    """Mean kernel mass per point for each window: x, y [B, s], scale [B]."""
    q = torch.empty_like(x)
    _mass[(x.numel(),)](x, y, scale, q, S=x.shape[1], num_warps=4)
    return q.mean(1)


def _lanes(k):
    return max(16, triton.next_power_of_2(k))


def fuzzy(dk, k):
    """Row-normalised fuzzy weights of sorted neighbour distances dk [B, s, k] (as _wpolish._fuzzy)."""
    dk = dk.contiguous(); w = torch.empty_like(dk); n = dk.shape[0] * dk.shape[1]
    _fuzzy[((n + 15) // 16,)](dk, w, n, k, float(math.log2(max(k, 2))), ITERS=16, BR=16, KP=_lanes(k), num_warps=1)
    return w


def steps(z0, ids, w, nu, rw, steps, tether, lr, rep_w):
    """The optimisation steps of a batch of windows: z0 [B, s, 2] (window units), ids [B, s, k] neighbours as rows of
    z0.view(-1, 2), w [B, s, k], nu [B], rw [B, s, s] or None. Returns the final positions [B, s, 2]."""
    B, s, k = ids.shape; n = B * s; dev = z0.device
    z0 = z0.contiguous(); z = z0.clone(); ids = ids.contiguous(); w = w.contiguous(); idl = ids.reshape(-1)
    att = torch.empty(n, 2, device=dev); fe = torch.empty(n * k, 2, device=dev); rs = torch.empty(n, 2, device=dev)
    q = torch.empty(n, device=dev); m = torch.zeros(n, 2, device=dev); v = torch.zeros(n, device=dev)
    for t in range(steps):
        _att[(n,)](z, ids, w, nu, att, fe, s, k, KP=_lanes(k), num_warps=1)
        att.index_add_(0, idl, fe)
        _rep[(n,)](z, nu, rs, q, q if rw is None else rw, S=s, RW=rw is not None, num_warps=4)
        cw = rep_w / q.view(B, s).mean(1).clamp_min(1e-6)
        _upd[((n + 255) // 256,)](z, z0, att, rs, cw, m, v, n, s, float(tether), float(lr * (1.0 - (t / steps) ** 2)), BLOCK=256, num_warps=1)
    return z


def kd_tables(n, levels, dev):
    """[levels + 1, 2, n]: start and size of the group that every slot of a balanced k-d order belongs to, per level."""
    z = [n]; T = []
    for _ in range(levels + 1):
        size = np.asarray(z, np.int64); start = np.concatenate([[0], np.cumsum(size)[:-1]])
        T.append(np.stack([np.repeat(start, size), np.repeat(size, size)]))
        z = [v for q in z for v in ((q + 1) // 2, q // 2)]
    return torch.as_tensor(np.stack(T).astype(np.int32)).to(dev)


def kd_order(y, tables):
    """Order of all points of y [n, 2] along a balanced k-d split (median cuts, alternating axes, as deep as the tables):
    consecutive runs of the order are contiguous regions of the map. Both coordinate orders are sorted once and carried down
    by stable partitions."""
    n = y.shape[0]; g = (-(-n // 512),); levels = len(tables) - 1
    O = [y[:, 0].argsort().int(), y[:, 1].argsort().int()]
    side = torch.empty(n, dtype=torch.int32, device=y.device); buf = torch.empty_like(side)
    for lev in range(levels):
        a, b = O[lev % 2], O[1 - lev % 2]; start, size = tables[lev]
        _kd_side[g](a, side, start, size, n, BLOCK=512, num_warps=4)
        cs = side[b].cumsum(0, dtype=torch.int32)
        _kd_move[g](b, side, cs, buf, start, size, n, BLOCK=512, num_warps=4)
        O[1 - lev % 2], buf = buf, b
    return O[levels % 2].long()
