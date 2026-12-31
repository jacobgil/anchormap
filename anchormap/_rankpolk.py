"""Kernels of the rank step (_rankpolish.py)."""
import torch
import triton
import triton.language as tl

from anchormap import _rank_sizes as S
from anchormap._gpu_launch import fast


@fast
@triton.jit
def _order_kernel(py, pcand, pm1, pm2, pce, pstr, pce2, pstr2, C, mb, mb2, g, sbase, sbeta, NC: tl.constexpr, B: tl.constexpr, MB: tl.constexpr, MB2: tl.constexpr, W: tl.constexpr):
    # rank of every candidate of point i by map distance (ties by position), by counting; the nearest mb go to pce / pstr in rank order, and
    # (W) every g-th of the nearest g mb2 to pce2 / pstr2. Columns behind mb (mb2) hold the nearest candidate.
    i = tl.program_id(0).to(tl.int64)
    xi = tl.load(py + 2 * i); yi = tl.load(py + 2 * i + 1)
    ar = tl.arange(0, B)
    for a in tl.static_range(NC):
        ca = a * B + ar; ma = ca < C
        ja = tl.load(pcand + i * C + ca, mask=ma, other=0)
        dx = xi - tl.load(py + 2 * ja); dy = yi - tl.load(py + 2 * ja + 1)
        da = tl.where(ma, dx * dx + dy * dy, float('inf'))
        rk = tl.zeros([B], dtype=tl.int32)
        for b in tl.static_range(NC):
            cb = b * B + ar; mm = cb < C
            jb = tl.load(pcand + i * C + cb, mask=mm, other=0)
            ex = xi - tl.load(py + 2 * jb); ey = yi - tl.load(py + 2 * jb + 1)
            db = tl.where(mm, ex * ex + ey * ey, float('inf'))
            if b < a:
                rk += tl.sum((db[None, :] <= da[:, None]).to(tl.int32), 1)
            elif b == a:
                rk += tl.sum(((db[None, :] < da[:, None]) | ((db[None, :] == da[:, None]) & (cb[None, :] < ca[:, None]))).to(tl.int32), 1)
            else:
                rk += tl.sum((db[None, :] < da[:, None]).to(tl.int32), 1)
        k1 = ma & (rk < mb)
        tl.store(pce + i * MB + rk, ja.to(tl.int32), mask=k1)
        tl.store(pstr + i * MB + rk, sbase + sbeta * tl.load(pm1 + i * C + ca, mask=ma, other=0.0), mask=k1)
        z = ma & (rk == 0)
        zj = tl.sum(tl.where(z, ja, 0), axis=0).to(tl.int32); zy = tl.sum(z.to(tl.int32), axis=0) > 0
        pc = tl.arange(0, MB); tl.store(pce + i * MB + pc, zj, mask=zy & (pc >= mb))
        if W:
            r2 = rk // g; k2 = ma & (rk % g == g - 1) & (r2 < mb2)
            tl.store(pce2 + i * MB2 + r2, ja.to(tl.int32), mask=k2)
            tl.store(pstr2 + i * MB2 + r2, sbase + sbeta * tl.load(pm2 + i * C + ca, mask=ma, other=0.0), mask=k2)
            z2 = ma & (rk == g - 1)
            zj2 = tl.sum(tl.where(z2, ja, 0), axis=0).to(tl.int32); zy2 = tl.sum(z2.to(tl.int32), axis=0) > 0
            pd = tl.arange(0, MB2); tl.store(pce2 + i * MB2 + pd, zj2, mask=zy2 & (pd >= mb2))


@fast
@triton.jit
def _mask_kernel(pcand, pnh, pm1, pm2, n, C, sk, KH, zero):
    # position of every candidate (one per thread) in the point's list of KH data neighbours; mask 1: 1 where it is not among the
    # first sk, mask 2: 1 where it is not in the list
    i = tl.program_id(0).to(tl.int64); c = tl.program_id(1) * 32 + (tl.arange(0, 32) ^ zero)
    cm = c < C
    cj = tl.load(pcand + i * C + c, mask=cm, other=-1).to(tl.int32)
    pos = tl.full([32], 1 << 20, tl.int32)
    for k in range(0, KH):
        pos = tl.where(cj == tl.load(pnh + i * KH + k), k, pos)
    tl.store(pm1 + i * C + c, tl.where(pos < sk, 0.0, 1.0), mask=cm)
    tl.store(pm2 + i * C + c, tl.where(pos < KH, 0.0, 1.0), mask=cm)


@triton.jit
def _lg2(x):
    return tl.inline_asm_elementwise("lg2.approx.ftz.f32 $0, $1;", "=r,r", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _ex2(x):
    return tl.inline_asm_elementwise("ex2.approx.ftz.f32 $0, $1;", "=r,r", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _rcp(x):
    return tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=r,r", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _szs(S0: tl.constexpr, GP: tl.constexpr, SZ: tl.constexpr):
    # [GP, 32] sizes S0 .. S0 + GP - 1 out of SZ (8 bits each, 0 behind the last), equal along the 32 points: literals after constant
    # folding, no registers and no change of layout
    si = tl.arange(0, GP * 32).reshape(GP, 32) // 32; s = tl.zeros([GP, 32], dtype=tl.int32)
    for k in tl.static_range(GP):
        s = tl.where(si == k, (SZ >> (8 * (S0 + k))) & 255, s)
    return s


@triton.jit
def _cfs(S0: tl.constexpr, GP: tl.constexpr, CF: tl.constexpr):
    # their coefficients out of CF (32-bit fixed point each)
    si = tl.arange(0, GP * 32).reshape(GP, 32) // 32; c = tl.zeros([GP, 32], dtype=tl.float32)
    for k in tl.static_range(GP):
        c = tl.where(si == k, ((CF >> (32 * (S0 + k))) & 4294967295) * 2.3283064365386963e-10, c)
    return c


@triton.jit
def _radii(py, pce, i, xi, yi, n, five, S0: tl.constexpr, GP: tl.constexpr, SZ: tl.constexpr):
    # 1 / R^2 of the sizes S0 .. S0 + GP - 1: geometric mean of r^2 over the band of the size (ranks s - 1 - b .. s - 1 + b, b = min(s // 4, 2))
    s = _szs(S0, GP, SZ); b = tl.minimum(s // 4, 2); lo = tl.maximum(s - 1 - b, 0)
    L = tl.broadcast_to((xi * 0.0)[None, :], (GP, 32))
    for o in range(0, five):
        j = tl.load(pce + (lo + tl.minimum(o, 2 * b)) * n + i[None, :])
        dx = xi[None, :] - tl.load(py + 2 * j); dy = yi[None, :] - tl.load(py + 2 * j + 1)
        L += tl.where(o <= 2 * b, _lg2(tl.maximum(dx * dx + dy * dy, 1e-12)), 0.0)
    return _ex2(-L * _rcp((2 * b + 1).to(tl.float32)))


@triton.jit
def _bandw(pstr, i, n, five, S0: tl.constexpr, GP: tl.constexpr, SZ: tl.constexpr):
    s = _szs(S0, GP, SZ); b = tl.minimum(s // 4, 2); lo = tl.maximum(s - 1 - b, 0)
    W = tl.broadcast_to((i * 0).to(tl.float32)[None, :], (GP, 32))
    for o in range(0, five):
        W += tl.where(o <= 2 * b, tl.load(pstr + (lo + tl.minimum(o, 2 * b)) * n + i[None, :]), 0.0)
    return _rcp(tl.maximum(W, 1.0))


@triton.jit
def _slopes(R, rn, k, S0: tl.constexpr, GP: tl.constexpr, CUT: tl.constexpr, SZ: tl.constexpr, CF: tl.constexpr):
    s = _szs(S0, GP, SZ); c = _cfs(S0, GP, CF)
    u = rn[None, :] * R
    t = _rcp(1.0 + u)
    g = c * _ex2(s.to(tl.float32) * _lg2(4.0 * u * t * t))
    if CUT:
        g = tl.where(k < s, g, 0.0)
    return g


@triton.jit
def _push(H, c, S0: tl.constexpr, GP: tl.constexpr, SZ: tl.constexpr):
    s = _szs(S0, GP, SZ); b = tl.minimum(s // 4, 2)
    return tl.sum(tl.where((s > 0) & (c >= s - 1 - b) & (c <= s - 1 + b), H, 0.0), 0)


@fast
@triton.jit
def _force_kernel(py, pce, pnb, pstr, pF, prm, n, klo, khi, fsmax, fmb, ffive, entropy, pushf, mult, zero,
            P0: tl.constexpr, P1: tl.constexpr, P2: tl.constexpr, P3: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, S3: tl.constexpr,
            SZ: tl.constexpr, CF: tl.constexpr, ROOM: tl.constexpr, NQ: tl.constexpr):
    # One thread per point: a program serves 32 consecutive points and every sum over neighbours or sizes is a sum inside a thread (no
    # shuffles). The lists are stored by column ([K, n]). The sizes are cut into the groups s <= 16, <= 32, <= 48, <= 64 (on P0..P3
    # lanes, 0 = none): data neighbour k takes part in the sizes s > k only. c sech(log(u) / 2)^(2 s) is written c (4 u / (1 + u)^2)^s,
    # with the hardware's 1/x, log2 and 2^x. The forces are added to F (atomic, relaxed order), times mult.
    # i: the lane index goes through an integer the compiler cannot see through (zero = 0): otherwise it packs four consecutive points
    # into a thread to widen the loads, and the sums over the sizes run across threads
    i = tl.program_id(0) * 32 + (tl.arange(0, 32) ^ zero.to(tl.int32))
    nn = n.to(tl.int32); ok = i < nn; i = tl.minimum(i, nn - 1)
    xi = tl.load(py + 2 * i); yi = tl.load(py + 2 * i + 1)
    smax = fsmax.to(tl.int32); five = ffive.to(tl.int32)
    F0 = tl.zeros([32], dtype=tl.float32); F1 = tl.zeros([32], dtype=tl.float32)
    if P0 > 0:
        R0 = _radii(py, pce, i, xi, yi, nn, five, 0, P0, SZ); G0 = R0 * 0.0
    if P1 > 0:
        R1 = _radii(py, pce, i, xi, yi, nn, five, S1, P1, SZ); G1 = R1 * 0.0
    if P2 > 0:
        R2 = _radii(py, pce, i, xi, yi, nn, five, S2, P2, SZ); G2 = R2 * 0.0
    if P3 > 0:
        R3 = _radii(py, pce, i, xi, yi, nn, five, S3, P3, SZ); G3 = R3 * 0.0
    for q in tl.static_range(NQ):
        for k in range(16 * q, tl.minimum(smax, 16 * q + 16)):
            j = tl.load(pnb + k * nn + i)
            ex = xi - tl.load(py + 2 * j); ey = yi - tl.load(py + 2 * j + 1)
            rn = tl.maximum(ex * ex + ey * ey, 1e-12); a = tl.zeros([32], dtype=tl.float32)
            if q == 0 and P0 > 0:
                g = _slopes(R0, rn, k, 0, P0, True, SZ, CF); a += tl.sum(g, 0); G0 += g
            if q <= 1 and P1 > 0:
                g1 = _slopes(R1, rn, k, S1, P1, q == 1, SZ, CF); a += tl.sum(g1, 0); G1 += g1
            if q <= 2 and P2 > 0:
                g2 = _slopes(R2, rn, k, S2, P2, q == 2, SZ, CF); a += tl.sum(g2, 0); G2 += g2
            if P3 > 0:
                g3 = _slopes(R3, rn, k, S3, P3, q == 3, SZ, CF); a += tl.sum(g3, 0); G3 += g3
            wa = mult * 2.0 * a * _rcp(rn); fx = wa * ex; fy = wa * ey; m = ok & (a > 1e-9)
            F0 -= fx; F1 -= fy
            tl.atomic_add(pF + 2 * j, fx, mask=m, sem='relaxed'); tl.atomic_add(pF + 2 * j + 1, fy, mask=m, sem='relaxed')
    if P0 > 0:
        G0 *= _bandw(pstr, i, nn, five, 0, P0, SZ)
    if P1 > 0:
        G1 *= _bandw(pstr, i, nn, five, S1, P1, SZ)
    if P2 > 0:
        G2 *= _bandw(pstr, i, nn, five, S2, P2, SZ)
    if P3 > 0:
        G3 *= _bandw(pstr, i, nn, five, S3, P3, SZ)
    kl = tl.zeros([32], dtype=tl.float32)
    for c in range(0, fmb.to(tl.int32)):
        j = tl.load(pce + c * nn + i)
        dx = xi - tl.load(py + 2 * j); dy = yi - tl.load(py + 2 * j + 1); r2 = tl.maximum(dx * dx + dy * dy, 1e-12)
        b = tl.zeros([32], dtype=tl.float32)
        if P0 > 0:
            if c < 18:          # the ranks the bands of this group can reach
                b += _push(G0, c, 0, P0, SZ)
        if P1 > 0:
            if (c >= 14) & (c < 34):          # the ranks the bands of this group can reach
                b += _push(G1, c, S1, P1, SZ)
        if P2 > 0:
            if (c >= 30) & (c < 50):          # the ranks the bands of this group can reach
                b += _push(G2, c, S2, P2, SZ)
        if P3 > 0:
            if c >= 46:          # the ranks the bands of this group can reach
                b += _push(G3, c, S3, P3, SZ)
        b = b * pushf * tl.load(pstr + c * nn + i)
        if ROOM:
            kl += tl.where((c >= klo) & (c <= khi), _lg2(r2), 0.0)
            b += tl.where(c == 0, entropy, 0.0)
        wb = mult * 2.0 * b * _rcp(r2); fx = wb * dx; fy = wb * dy; m = ok & (b > 1e-9)
        F0 += fx; F1 += fy
        tl.atomic_add(pF + 2 * j, -fx, mask=m, sem='relaxed'); tl.atomic_add(pF + 2 * j + 1, -fy, mask=m, sem='relaxed')
    if ROOM:
        tl.store(prm + i, 0.34657359027997264 / (khi - klo + 1).to(tl.float32) * kl, mask=ok)
    tl.atomic_add(pF + 2 * i, F0, mask=ok, sem='relaxed'); tl.atomic_add(pF + 2 * i + 1, F1, mask=ok, sem='relaxed')


@fast
@triton.jit
def _early_kernel(py, pnb, prm, pw, pF, n, half, share, K: tl.constexpr):
    # The early pull (_rank_sizes.early): the first K data neighbours (lists by column) of 32 consecutive points, on both ends
    i = tl.program_id(0) * 32 + tl.arange(0, 32); nn = n.to(tl.int32); ok = i < nn; i = tl.minimum(i, nn - 1)
    xi = tl.load(py + 2 * i); yi = tl.load(py + 2 * i + 1); ir = tl.exp(-2.0 * tl.load(prm + i)); w = tl.load(pw)
    F0 = tl.zeros([32], dtype=tl.float32); F1 = tl.zeros([32], dtype=tl.float32)
    for k in range(0, K):
        j = tl.load(pnb + k * nn + i)
        ex = xi - tl.load(py + 2 * j); ey = yi - tl.load(py + 2 * j + 1); r2 = tl.maximum(ex * ex + ey * ey, 1e-12); u = r2 * ir
        a = 2.0 * w * u / (u + half) * tl.minimum(share * u, 1.0) / r2; fx = a * ex; fy = a * ey
        F0 -= fx; F1 -= fy
        tl.atomic_add(pF + 2 * j, fx, mask=ok, sem='relaxed'); tl.atomic_add(pF + 2 * j + 1, fy, mask=ok, sem='relaxed')
    tl.atomic_add(pF + 2 * i, F0, mask=ok, sem='relaxed'); tl.atomic_add(pF + 2 * i + 1, F1, mask=ok, sem='relaxed')


@fast
@triton.jit
def _move(py, pF, prm, phu, phg, n, a, unit, HOLD: tl.constexpr, BLOCK: tl.constexpr):
    # f = F R (R: the local radius), step a min(R, unit) f / (1 + |f|), minus the part against the hold direction
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    Rk = tl.exp(tl.load(prm + i, mask=ok, other=0.0))
    f0 = tl.load(pF + 2 * i, mask=ok, other=0.0) * Rk; f1 = tl.load(pF + 2 * i + 1, mask=ok, other=0.0) * Rk
    c = a * tl.minimum(Rk, unit) / (1.0 + tl.sqrt(f0 * f0 + f1 * f1))
    d0 = c * f0; d1 = c * f1
    if HOLD:
        u0 = tl.load(phu + 2 * i, mask=ok, other=0.0); u1 = tl.load(phu + 2 * i + 1, mask=ok, other=0.0)
        e = tl.minimum(d0 * u0 + d1 * u1, 0.0) * tl.load(phg + i, mask=ok, other=0.0)
        d0 = d0 - e * u0; d1 = d1 - e * u1
    tl.store(py + 2 * i, tl.load(py + 2 * i, mask=ok, other=0.0) + d0, mask=ok)
    tl.store(py + 2 * i + 1, tl.load(py + 2 * i + 1, mask=ok, other=0.0) + d1, mask=ok)


@fast
@triton.jit
def _move_global(py, pat, pA, pstats, pF, prm, phu, phg, n, w, a, unit, L: tl.constexpr, HOLD: tl.constexpr):
    # _move of one point with the global term: f = F R + w g, g the gradient of the correlation r between the ranks A of its distances to the
    # L landmarks in the data (centred, unit norm over all points) and b = sqrt(distance on the map). pat: the landmarks at the start of the
    # step, pstats: mean of b, 1 / norm of b - mean, r.
    i = tl.program_id(0).to(tl.int64); k = tl.arange(0, L)
    y0 = tl.load(py + 2 * i); y1 = tl.load(py + 2 * i + 1)
    d0 = y0 - tl.load(pat + 2 * k); d1 = y1 - tl.load(pat + 2 * k + 1); r2 = d0 * d0 + d1 * d1
    b = tl.sqrt(tl.sqrt(tl.maximum(r2, 1e-12))); mb = tl.load(pstats); ib = tl.load(pstats + 1); r = tl.load(pstats + 2)
    c = tl.where(r2 > 1e-10, (tl.load(pA + i * L + k) - r * (b - mb) * ib) * ib * 0.5 / (b * b * b), 0.0)
    Rk = tl.exp(tl.load(prm + i))
    f0 = tl.load(pF + 2 * i) * Rk + w * tl.sum(c * d0, axis=0); f1 = tl.load(pF + 2 * i + 1) * Rk + w * tl.sum(c * d1, axis=0)
    q = a * tl.minimum(Rk, unit) / (1.0 + tl.sqrt(f0 * f0 + f1 * f1)); e0 = q * f0; e1 = q * f1
    if HOLD:
        u0 = tl.load(phu + 2 * i); u1 = tl.load(phu + 2 * i + 1); s = tl.minimum(e0 * u0 + e1 * u1, 0.0) * tl.load(phg + i)
        e0 = e0 - s * u0; e1 = e1 - s * u1
    tl.store(py + 2 * i, y0 + e0); tl.store(py + 2 * i + 1, y1 + e1)


class Level:
    """One level of the step: its constants, its lists and its force. discs: see _rank_sizes.levels (sizes of at most 64), nb: the data
    neighbours, nearest first, thinned like the sizes."""

    def __init__(self, discs, nb, entropy):
        self.n, dev = nb.shape[0], nb.device
        sizes = [d[0] for d in discs.discs]; coef = [d[3] for d in discs.discs]
        self.smax, self.mb, self.room, self.entropy = sizes[-1], discs.ranks, discs.room, entropy
        self.nb = nb[:, :self.smax].int().T.contiguous()
        self.near = torch.zeros(self.n, 64, dtype=torch.int32, device=dev); self.weight = torch.ones(self.n, 64, device=dev)
        # sizes and coefficients as integers (compiled in), by groups of sizes <= 16, 32, 48, 64 on 2^m lanes each; spare lanes: 0
        count = [sum(16 * q < s <= 16 * q + 16 for s in sizes) for q in range(4)]
        lanes = [0 if v == 0 else 1 << (v - 1).bit_length() for v in count]
        first = [sum(lanes[:q]) for q in range(4)]
        coef = torch.tensor(coef, dtype=torch.float32).double().tolist(); SZ = CF = at = 0
        for q in range(4):
            for i in range(count[q]):
                SZ |= sizes[at] << (8 * (first[q] + i)); CF |= int(round(coef[at] * 2 ** 32)) << (32 * (first[q] + i)); at += 1
        self.spec = dict(P0=lanes[0], P1=lanes[1], P2=lanes[2], P3=lanes[3], S1=first[1], S2=first[2], S3=first[3], SZ=SZ, CF=CF,
                         NQ=-(-self.smax // 16))

    def by_column(self):
        self.near_t = self.near[:, :self.mb].T.contiguous(); self.weight_t = self.weight[:, :self.mb].T.contiguous()

    def add_force(self, y, F, mult=1.0, radius=None):
        """Adds mult x the force to F [n, 2]; radius [n]: receives the log radius of the disc of the ranks `room`."""
        n = self.n; room = radius is not None
        _force_kernel[((n + 31) // 32,)](y, self.near_t, self.nb, self.weight_t, F, radius if room else F, float(n), self.room[0], self.room[1],
                                         float(self.smax), float(self.mb), 5.0, self.entropy, S.PUSH, float(mult), 0.0,
                                         ROOM=room, num_warps=1, **self.spec)


def strangers(cand, nb, k):
    """Two float masks [n, C] of the candidates: 1 where a candidate is not among nb[:, :k], and where it is not in nb (int32) at all."""
    n, C = cand.shape
    a = torch.empty(n, C, device=cand.device); b = torch.empty(n, C, device=cand.device)
    _mask_kernel[(n, (C + 31) // 32)](cand, nb, a, b, n, C, k, nb.shape[1], 0, num_warps=1)
    return a, b


def rank(y, cand, level, mask, wide=None, wide_mask=None, stride=2):
    """Ranks the candidates of every point by map distance and writes the nearest ones, with their push weights, to the level's lists; for
    the wide level every stride-th of them."""
    n, C = cand.shape; W = wide is not None; w = wide if W else level
    _order_kernel[(n,)](y, cand, mask, wide_mask if W else mask, level.near, level.weight, w.near, w.weight, C, level.mb, w.mb if W else 0,
                        stride, 1.0, S.STRANGE, NC=(C + 31) // 32, B=32, MB=64, MB2=64, W=W, num_warps=1)
    level.by_column()
    if W:
        wide.by_column()


def early_weight(y, nb, radius, share):
    """Weight [1] of the early pull for the map the step starts from. nb [k, n]: data neighbours by column, radius: log radius of the
    disc of K points."""
    d2 = (y - y[nb[:S.EARLY_K].long()]).square().sum(-1)
    far = (share * d2 * torch.exp(-2 * radius)).clamp_max(1.0).mean()
    return (S.EARLY_FAR / far.clamp_min(1e-6)).clamp_max(S.EARLY_WEIGHT).reshape(1)


def early_pull(y, nb, radius, F, weight, half, share):
    """Adds the early pull to F."""
    n = y.shape[0]
    _early_kernel[((n + 31) // 32,)](y, nb, radius, weight, F, float(n), half, share, K=S.EARLY_K, num_warps=1)


def move(y, F, radius, hold_dir, hold, rate, unit):
    """One step of every point, in place: see _move."""
    n = y.shape[0]; held = hold_dir is not None
    _move[((n + 255) // 256,)](y, F, radius, hold_dir if held else y, hold if held else radius, n, float(rate), float(unit), HOLD=held, BLOCK=256,
                               num_warps=1)


def correlation(y, at, A):
    """[mean of b, 1 / norm of b - mean, correlation of b with A], b [n, L] the square roots of the map distances to the landmarks `at`."""
    b = (y[:, :1] - at[:, 0]).square_(); b += (y[:, 1:] - at[:, 1]).square_()
    b = b.clamp_min_(1e-12).pow_(0.25); m = b.mean(); b -= m; norm = b.norm()
    return torch.stack([m, 1.0 / norm, (A * b).sum() / norm]).float()


def move_global(y, at, A, stats, w, F, radius, hold_dir, hold, rate, unit):
    """One step of every point with the global term, in place: see _move_global."""
    n, L = A.shape; held = hold_dir is not None
    _move_global[(n,)](y, at, A, stats, F, radius, hold_dir if held else y, hold if held else radius, n, float(w), float(rate), float(unit), L=L, HOLD=held,
                       num_warps=1)
