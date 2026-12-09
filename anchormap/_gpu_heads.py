"""Fused MiCS-head loss (Triton): mean cross-entropy of linear 2 -> k classifiers over sampled map points, with all
gradients (map positions, weights, biases) in one pass, without materialising the [m, heads, k] logits.

    loss = mean_{i, h} [ logsumexp_k l_ihk - l_ih,lab(i,h) ],   l_ihk = (yn_i . W_hk + b_hk + mask_hk) / temp

Same value as anchor.lean._Heads.loss (reference: heads_loss_ref); tests/test_kernels.py checks both.
"""
import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:
    HAVE_TRITON = False


def heads_loss_ref(yn, W, b, mask, lab, temp):
    """yn [m, 2]; W [s, K, 2]; b, mask [s, K]; lab [m, s] (int64)."""
    logits = (torch.einsum('mi,hki->mhk', yn, W) + b + mask) / temp
    return (torch.logsumexp(logits, -1) - logits.gather(-1, lab[..., None]).squeeze(-1)).mean()


if HAVE_TRITON:
    @triton.jit
    def _heads_kernel(yn, W, b, mask, lab, loss, gy, gW, gb, m, S, K, inv_temp, scale, n_iter,
                      BLOCK: tl.constexpr, KP: tl.constexpr):
        # grid (P, S): program pid of head h walks row blocks pid, pid + P, ... and keeps the head's gradient
        # (gW, gb) and loss in registers, so each program does one atomic per class instead of one per row block.
        pid = tl.program_id(0); h = tl.program_id(1); P = tl.num_programs(0)
        ks = tl.arange(0, KP)
        km = ks < K
        w0 = tl.load(W + (h * K + ks) * 2, mask=km, other=0.0)
        w1 = tl.load(W + (h * K + ks) * 2 + 1, mask=km, other=0.0)
        bb = tl.load(b + h * K + ks, mask=km, other=0.0) + tl.load(mask + h * K + ks, mask=km, other=-1e9)
        acc0 = tl.zeros([KP], dtype=tl.float32); acc1 = tl.zeros([KP], dtype=tl.float32)
        accb = tl.zeros([KP], dtype=tl.float32); accl = tl.zeros([BLOCK], dtype=tl.float32)
        for t in range(0, n_iter):
            rows = (pid + t * P) * BLOCK + tl.arange(0, BLOCK)
            rm = rows < m
            y0 = tl.load(yn + 2 * rows, mask=rm, other=0.0)
            y1 = tl.load(yn + 2 * rows + 1, mask=rm, other=0.0)
            lg = (y0[:, None] * w0[None, :] + y1[:, None] * w1[None, :] + bb[None, :]) * inv_temp     # [BLOCK, KP]
            lg = tl.where(km[None, :], lg, -1e30)
            mx = tl.max(lg, 1)
            e = tl.exp(lg - mx[:, None])
            se = tl.sum(e, 1)
            lb = tl.load(lab + rows * S + h, mask=rm, other=0).to(tl.int32)
            onehot = ks[None, :] == lb[:, None]
            picked = tl.sum(tl.where(onehot, lg, 0.0), 1)
            accl += tl.where(rm, tl.log(se) + mx - picked, 0.0)
            # d loss / d logit = (softmax - onehot) * scale ; logits carry 1/temp
            g = (e / se[:, None] - tl.where(onehot, 1.0, 0.0)) * scale * inv_temp
            g = tl.where(rm[:, None] & km[None, :], g, 0.0)
            tl.atomic_add(gy + 2 * rows, tl.sum(g * w0[None, :], 1), mask=rm)
            tl.atomic_add(gy + 2 * rows + 1, tl.sum(g * w1[None, :], 1), mask=rm)
            acc0 += tl.sum(g * y0[:, None], 0); acc1 += tl.sum(g * y1[:, None], 0); accb += tl.sum(g, 0)
        tl.atomic_add(loss, tl.sum(accl, 0) * scale)
        tl.atomic_add(gW + (h * K + ks) * 2, acc0, mask=km)
        tl.atomic_add(gW + (h * K + ks) * 2 + 1, acc1, mask=km)
        tl.atomic_add(gb + h * K + ks, accb, mask=km)


def heads_grads(yn, W, b, mask, lab, temp, denom=None):
    """(loss, d/d yn, d/d W, d/d b) of the cross-entropy summed over points and heads / denom (default m * S, the
    mean), without autograd (lean loop's fused path). W [S, K, 2] may be a slice of the first K classes."""
    yn = yn.contiguous().float(); lab = lab.contiguous()
    m = yn.shape[0]; S, K = b.shape
    loss = torch.zeros(1, device=yn.device)
    gy = torch.zeros_like(yn); gW = torch.zeros(W.shape, device=W.device); gb = torch.zeros(b.shape, device=b.device)
    KP = max(16, triton.next_power_of_2(K))
    BLOCK = 32 if KP <= 256 else max(4, 8192 // KP); nb = triton.cdiv(m, BLOCK); P = min(nb, max(1, 256 // S))
    _heads_kernel[(P, S)](yn, W.contiguous(), b.contiguous(), mask.contiguous(), lab, loss, gy, gW, gb, m, S, K,
                          1.0 / temp, 1.0 / (denom or m * S), triton.cdiv(nb, P), BLOCK=BLOCK, KP=KP, num_warps=4)
    return loss[0], gy, gW, gb


class _HeadsLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, yn, W, b, mask, lab, temp):
        yn = yn.contiguous().float(); W = W.contiguous(); b = b.contiguous(); mask = mask.contiguous()
        lab = lab.contiguous()
        m = yn.shape[0]; S, K = b.shape
        loss = torch.zeros(1, device=yn.device)
        gy = torch.zeros_like(yn); gW = torch.zeros_like(W); gb = torch.zeros_like(b)
        KP = max(16, triton.next_power_of_2(K))
        BLOCK = 32; nb = triton.cdiv(m, BLOCK); P = min(nb, max(1, 256 // S))      # ~256 programs (swept)
        _heads_kernel[(P, S)](yn, W, b, mask, lab, loss, gy, gW, gb, m, S, K, 1.0 / temp, 1.0 / (m * S),
                              triton.cdiv(nb, P), BLOCK=BLOCK, KP=KP, num_warps=4)
        ctx.save_for_backward(gy, gW, gb)
        return loss[0]

    @staticmethod
    def backward(ctx, go):
        gy, gW, gb = ctx.saved_tensors
        return gy * go, gW * go, gb * go, None, None, None


def heads_loss(yn, W, b, mask, lab, temp):
    if HAVE_TRITON and yn.is_cuda:
        return _HeadsLoss.apply(yn, W, b, mask, lab, temp)
    return heads_loss_ref(yn, W, b, mask, lab, temp)
