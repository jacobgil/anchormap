"""Fused per-row binary searches of the affinities: fuzzy_weights / perplexity_weights with
the 64 bisection steps inside one Triton kernel instead of ~10 PyTorch launches per step (host-bound on small inputs).
Same arithmetic and update order as the PyTorch versions in _gpu_setup."""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _fuzzy_kernel(d, out, sig, n, K, target, ITERS: tl.constexpr, BR: tl.constexpr, KP: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.arange(0, KP)
    rm = r < n; cm = c < K
    m2 = rm[:, None] & cm[None, :]
    x = tl.load(d + r[:, None].to(tl.int64) * K + c[None, :], mask=m2, other=0.0)
    rho = tl.load(d + r.to(tl.int64) * K, mask=rm, other=0.0)
    e = tl.maximum(x - rho[:, None], 0.0)
    lo = tl.zeros([BR], dtype=tl.float32); hi = tl.full([BR], float('inf'), tl.float32)
    sigma = tl.full([BR], 1.0, tl.float32)
    for _ in range(ITERS):
        s = tl.sum(tl.where(m2, tl.exp(-e / sigma[:, None]), 0.0), 1)
        big = s > target
        hi = tl.where(big, sigma, hi)
        lo = tl.where(big, lo, sigma)
        sigma = tl.where(hi == float('inf'), sigma * 2, (lo + hi) / 2)
    w = tl.exp(-e / sigma[:, None])
    tl.store(out + r[:, None].to(tl.int64) * K + c[None, :], w, mask=m2)
    tl.store(sig + r, sigma, mask=rm)


@triton.jit
def _perp_kernel(d, out, n, K, target, ITERS: tl.constexpr, BR: tl.constexpr, KP: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.arange(0, KP)
    rm = r < n; cm = c < K
    m2 = rm[:, None] & cm[None, :]
    x = tl.load(d + r[:, None].to(tl.int64) * K + c[None, :], mask=m2, other=0.0)
    d2 = x * x
    mn = tl.min(tl.where(m2, d2, float('inf')), 1)[:, None]
    d2 = d2 - mn
    # Neighbours tied with the nearest: the fused multiply-subtract leaves a rounding residue instead of 0, which the
    # doubling beta of a row with more ties than the perplexity turns into an all-zero row.
    d2 = tl.where(d2 <= 3e-7 * mn, 0.0, d2)
    lo = tl.full([BR], 1e-20, tl.float32); hi = tl.full([BR], 1e20, tl.float32); beta = tl.full([BR], 1.0, tl.float32)
    p = tl.zeros([BR, KP], dtype=tl.float32)
    for _ in range(ITERS):
        p = tl.where(m2, tl.exp(-d2 * beta[:, None]), 0.0)
        z = tl.maximum(tl.sum(p, 1), 1e-20)
        p = p / z[:, None]
        h = -tl.sum(p * tl.log(tl.maximum(p, 1e-20)), 1)
        big = h > target
        lo = tl.where(big, beta, lo); hi = tl.where(big, hi, beta)
        beta = tl.where(hi >= 1e19, beta * 2, (lo + hi) / 2)
    tl.store(out + r[:, None].to(tl.int64) * K + c[None, :], p * K, mask=m2)


def fuzzy_weights_k(dist, k, iters=64):
    dist = dist.contiguous().float(); n, K = dist.shape
    out = torch.empty_like(dist); sig = torch.empty(n, device=dist.device)
    KP = triton.next_power_of_2(K); BR = max(1, min(16, 2048 // KP))
    _fuzzy_kernel[(triton.cdiv(n, BR),)](dist, out, sig, n, K, math.log2(k), ITERS=iters, BR=BR, KP=KP)
    return out, sig


def perplexity_weights_k(dist, perplexity, iters=64):
    dist = dist.contiguous().float(); n, K = dist.shape
    out = torch.empty_like(dist)
    KP = triton.next_power_of_2(K); BR = max(1, min(16, 2048 // KP))
    _perp_kernel[(triton.cdiv(n, BR),)](dist, out, n, K, math.log(perplexity), ITERS=iters, BR=BR, KP=KP)
    return out
