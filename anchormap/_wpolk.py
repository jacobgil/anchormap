"""Fused pairwise sums of the window polish (same arithmetic as the PyTorch expressions in _wpolish)."""
import torch
import triton
import triton.language as tl

from anchormap._gpu_launch import fast


@fast
@triton.jit
def _rep(px, py, pnu, pfx, pfy, pq, prw, S: tl.constexpr, RW: tl.constexpr):
    i = tl.program_id(0); w = i // S; base = w * S
    cols = tl.arange(0, S)
    dx = tl.load(px + i) - tl.load(px + base + cols); dy = tl.load(py + i) - tl.load(py + base + cols)
    nu = tl.load(pnu + w)
    r = tl.maximum(dx * dx + dy * dy, 1e-12)
    p = tl.exp((nu - 1.0) * tl.log(r))                      # r^(nu-1)
    q = tl.where(cols == i - base, 0.0, 1.0 / (1.0 + p * r))
    g = nu * p * q * q
    if RW:
        g = g * tl.load(prw + i.to(tl.int64) * S + cols)
    tl.store(pfx + i, tl.sum(g * dx, axis=0)); tl.store(pfy + i, tl.sum(g * dy, axis=0)); tl.store(pq + i, tl.sum(q, axis=0))


@fast
@triton.jit
def _mass(px, py, psc, pq, S: tl.constexpr):
    i = tl.program_id(0); w = i // S; base = w * S
    cols = tl.arange(0, S)
    dx = tl.load(px + i) - tl.load(px + base + cols); dy = tl.load(py + i) - tl.load(py + base + cols)
    q = tl.where(cols == i - base, 0.0, 1.0 / (1.0 + (dx * dx + dy * dy) * tl.load(psc + w)))
    tl.store(pq + i, tl.sum(q, axis=0))


def usable(s):
    return 64 <= s <= 1024 and s & (s - 1) == 0


def repulsion(z, nu, rw=None):
    """z [B, s, 2], nu [B] -> (sum_j nu r^(nu-1) q^2 (z_i - z_j) [B, s, 2], sum_j q [B, s, 1])"""
    B, s, _ = z.shape; x = z[..., 0].contiguous(); y = z[..., 1].contiguous()
    fx, fy, q = torch.empty_like(x), torch.empty_like(x), torch.empty_like(x)
    _rep[(B * s,)](x, y, nu, fx, fy, q, x if rw is None else rw, S=s, RW=rw is not None, num_warps=4)
    return torch.stack((fx, fy), -1), q[..., None]


def mass(x, y, scale):
    """Mean kernel mass per point for each window: x, y [B, s], scale [B]."""
    q = torch.empty_like(x)
    _mass[(x.numel(),)](x, y, scale, q, S=x.shape[1], num_warps=4)
    return q.mean(1)
