"""Cluster heads with few launches: one Triton kernel per class-count bucket reads the sampled points, the heads'
weights and the labels in place (no gathered copies), accumulates the head gradients into one flat gradient buffer
and adds the map gradient straight into the caller's `extra`; one fused Adam kernel updates all heads.

Same loss, gradients and Adam updates as anchormap._gpu_parts._Heads (tests_pkg checks them against each other).
"""
import math

import torch

from anchormap._gpu_launch import fast
import triton
import triton.language as tl


@fast
@triton.jit
def _heads_step_kernel(y, pts, ysc_inv, W, b, mask, labs, hidx, H, KM, K, gW, gb, gy, gy_alpha, m, inv_temp,
                       scale, n_iter, BLOCK: tl.constexpr, KP: tl.constexpr, WRITE_Y: tl.constexpr,
                       DIM: tl.constexpr = 2):
    # grid (P, S): program pid of selected head s walks row blocks pid, pid + P, ...; the head's gradient stays in
    # registers (one atomic per class at the end)
    pid = tl.program_id(0); s = tl.program_id(1); P = tl.num_programs(0)
    h = tl.load(hidx + s)
    ks = tl.arange(0, KP)
    km = ks < K
    base = h * KM + ks
    w0 = tl.load(W + base * DIM, mask=km, other=0.0)
    w1 = tl.load(W + base * DIM + 1, mask=km, other=0.0)
    if DIM == 3:
        w2 = tl.load(W + base * DIM + 2, mask=km, other=0.0)
    bb = tl.load(b + base, mask=km, other=0.0) + tl.load(mask + base, mask=km, other=-1e9)
    acc0 = tl.zeros([KP], dtype=tl.float32); acc1 = tl.zeros([KP], dtype=tl.float32)
    acc2 = tl.zeros([KP], dtype=tl.float32)
    accb = tl.zeros([KP], dtype=tl.float32)
    for t in range(0, n_iter):
        rows = (pid + t * P) * BLOCK + tl.arange(0, BLOCK)
        rm = rows < m
        pi = tl.load(pts + rows, mask=rm, other=0)
        y0 = tl.load(y + DIM * pi, mask=rm, other=0.0) * ysc_inv
        y1 = tl.load(y + DIM * pi + 1, mask=rm, other=0.0) * ysc_inv
        if DIM == 3:
            y2 = tl.load(y + DIM * pi + 2, mask=rm, other=0.0) * ysc_inv
            lg = (y0[:, None] * w0[None, :] + y1[:, None] * w1[None, :] + y2[:, None] * w2[None, :] + bb[None, :]) * inv_temp
        else:
            lg = (y0[:, None] * w0[None, :] + y1[:, None] * w1[None, :] + bb[None, :]) * inv_temp     # [BLOCK, KP]
        lg = tl.where(km[None, :], lg, -1e30)
        mx = tl.max(lg, 1)
        e = tl.exp(lg - mx[:, None])
        se = tl.sum(e, 1)
        lb = tl.load(labs + pi.to(tl.int64) * H + h, mask=rm, other=0)
        onehot = ks[None, :] == lb[:, None]
        g = (e / se[:, None] - tl.where(onehot, 1.0, 0.0)) * scale * inv_temp
        g = tl.where(rm[:, None] & km[None, :], g, 0.0)
        if WRITE_Y:
            tl.atomic_add(gy + DIM * pi, gy_alpha * tl.sum(g * w0[None, :], 1), mask=rm)
            tl.atomic_add(gy + DIM * pi + 1, gy_alpha * tl.sum(g * w1[None, :], 1), mask=rm)
            if DIM == 3:
                tl.atomic_add(gy + DIM * pi + 2, gy_alpha * tl.sum(g * w2[None, :], 1), mask=rm)
        acc0 += tl.sum(g * y0[:, None], 0); acc1 += tl.sum(g * y1[:, None], 0); accb += tl.sum(g, 0)
        if DIM == 3:
            acc2 += tl.sum(g * y2[:, None], 0)
    tl.atomic_add(gW + base * DIM, acc0, mask=km)
    tl.atomic_add(gW + base * DIM + 1, acc1, mask=km)
    if DIM == 3:
        tl.atomic_add(gW + base * DIM + 2, acc2, mask=km)
    tl.atomic_add(gb + base, accb, mask=km)


@fast
@triton.jit
def _adam_kernel(p, g, mm, vv, n, lr_bc1, b1, b2, inv_sqrt_bc2, eps, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mk = i < n
    gi = tl.load(g + i, mask=mk, other=0.0)
    mi = tl.load(mm + i, mask=mk, other=0.0); vi = tl.load(vv + i, mask=mk, other=0.0)
    mi = mi + (1.0 - b1) * (gi - mi)                      # lerp
    vi = b2 * vi + (1.0 - b2) * gi * gi
    pi = tl.load(p + i, mask=mk, other=0.0) - lr_bc1 * mi / (tl.sqrt(vi) * inv_sqrt_bc2 + eps)
    tl.store(mm + i, mi, mask=mk); tl.store(vv + i, vi, mask=mk); tl.store(p + i, pi, mask=mk)
    tl.store(g + i, tl.zeros([BLOCK], dtype=tl.float32), mask=mk)     # gradient buffer ready for the next step


class HeadsFused:
    """One linear 2 -> k classifier per clustering (k = its cluster count), Adam, temperature; parameters as in
    _Heads (torch.nn.Linear default init from a CPU generator)."""

    def __init__(self, pool, dev, lr, temp, seed, ring=64, dim=2):
        H = len(pool); kmax = max(int(p_[1]) for p_ in pool)
        g = torch.Generator(device='cpu').manual_seed(seed)
        bd = 1 / math.sqrt(float(dim))
        W0 = (torch.rand(H, kmax, dim, generator=g) * 2 - 1) * bd
        b0 = (torch.rand(H, kmax, generator=g) * 2 - 1) * bd
        nW = H * kmax * dim
        self.dim = int(dim)
        self.flat = torch.cat([W0.reshape(-1), b0.reshape(-1)]).to(dev).contiguous()
        self.W = self.flat[:nW].view(H, kmax, dim); self.b = self.flat[nW:].view(H, kmax)
        self.grad = torch.zeros_like(self.flat)
        self.gW = self.grad[:nW]; self.gb = self.grad[nW:]
        self.m = torch.zeros_like(self.flat); self.v = torch.zeros_like(self.flat)
        mask = torch.full((H, kmax), -1e9)
        for h, p_ in enumerate(pool):
            mask[h, :int(p_[1])] = 0
        self.mask = mask.to(dev).contiguous()
        self.labs = torch.stack([p_[0] for p_ in pool], 1).to(torch.int32).contiguous()      # [n, H]
        self.H, self.KM = H, kmax
        self.ks = [int(p_[1]) for p_ in pool]
        self.lr, self.temp, self.t = lr, temp, 0
        self.b1, self.b2, self.eps = 0.9, 0.999, 1e-8
        # head-index uploads: a ring of pinned host slots copied asynchronously (no host synchronisation)
        self.ring = ring; self.slot = 0
        # one slot per step holds every group's head indices, each group at a 16-byte aligned offset (written
        # through a numpy view of the pinned buffer, one upload per step)
        self.h_host = torch.zeros(ring, 4 * H + 32, dtype=torch.int32).pin_memory()
        self.h_np = self.h_host.numpy()
        self.h_dev = torch.zeros(ring, 4 * H + 32, dtype=torch.int32, device=dev)
        self.dev = dev

    def _idx(self, groups):
        j = self.slot; self.slot = (self.slot + 1) % self.ring
        row = self.h_np[j]; offs = []; o = 0
        for hs in groups:
            row[o:o + len(hs)] = hs
            offs.append((o, len(hs))); o += (len(hs) + 3) & ~3
        self.h_dev[j, :o].copy_(self.h_host[j, :o], non_blocking=True)
        dj = self.h_dev[j]
        return [dj[a:a + l] for a, l in offs]

    def step(self, y, pts, ysc, sel, scale=1.0, gy=None, gy_alpha=0.0):
        """One update of all heads (zero gradient for the unselected ones, as autograd gives) on the sampled points;
        with gy, adds gy_alpha x d(scale x mean CE over points and selected heads)/d(y[pts] / ysc) into gy[pts]."""
        m = pts.numel()
        inv_den = scale / (m * len(sel))
        groups = {}
        for h in sel:
            groups.setdefault(max(16, 1 << (self.ks[h] - 1).bit_length()), []).append(h)
        idxs = self._idx(list(groups.values()))
        for (kp, hs), hidx in zip(groups.items(), idxs):
            kb = min(kp, self.KM, max(self.ks[h] for h in hs))
            KP = max(16, triton.next_power_of_2(kb))
            BLOCK = 32 if KP <= 256 else max(4, 8192 // KP)
            nb = triton.cdiv(m, BLOCK); S = len(hs); P = min(nb, max(1, 256 // S))
            _heads_step_kernel[(P, S)](y, pts, 1.0 / ysc, self.W, self.b, self.mask, self.labs, hidx, self.H,
                                       self.KM, kb, self.gW, self.gb, gy if gy is not None else y, float(gy_alpha), m,
                                       1.0 / self.temp, inv_den, triton.cdiv(nb, P), BLOCK=BLOCK, KP=KP,
                                       WRITE_Y=gy is not None, DIM=self.dim, num_warps=4)
        self.t += 1
        bc1 = 1 - self.b1 ** self.t; bc2 = 1 - self.b2 ** self.t
        n = self.flat.numel()
        _adam_kernel[(triton.cdiv(n, 1024),)](self.flat, self.grad, self.m, self.v, n, self.lr / bc1, self.b1, self.b2,
                                              1.0 / math.sqrt(bc2), self.eps, BLOCK=1024, num_warps=4)
