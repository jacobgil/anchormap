"""All-pairs shortest paths between the centres: Floyd-Warshall in blocks of 32 pivots, three kernels per block."""
import torch
import triton
import triton.language as tl

from anchormap._gpu_launch import fast


@fast
@triton.jit
def _diagonal_kernel(G, D, k, pb, NB):
    # program 0: closes the diagonal block of pivots b .. b + 31 (into G and D)
    ar = tl.arange(0, 32); b = tl.load(pb)
    A = tl.load(G + (b + ar)[:, None] * k + (b + ar)[None, :])
    for v in range(0, 32):
        cv = tl.min(tl.where(ar[None, :] == v, A, float('inf')), 1); rv = tl.min(tl.where(ar[:, None] == v, A, float('inf')), 0)
        A = tl.minimum(A, cv[:, None] + rv[None, :])
    tl.store(G + (b + ar)[:, None] * k + (b + ar)[None, :], A); tl.store(D + ar[:, None] * 32 + ar[None, :], A)


@fast
@triton.jit
def _cross_kernel(G, D, R, C, k, pb):
    # block t of the pivot rows (side 0, into R [32, k]) or of the pivot columns (side 1, into C [k, 32]) through the closed diagonal block
    t = tl.program_id(0) * 32; side = tl.program_id(1); ar = tl.arange(0, 32); b = tl.load(pb)
    if side == 0:
        P = tl.load(G + (b + ar)[:, None] * k + (t + ar)[None, :]); Q = P
        for v in range(0, 32):
            Q = tl.minimum(Q, tl.load(D + ar * 32 + v)[:, None] + tl.load(G + (b + v) * k + t + ar)[None, :])
        tl.store(R + ar[:, None] * k + (t + ar)[None, :], Q)
    else:
        P = tl.load(G + (t + ar)[:, None] * k + (b + ar)[None, :]); Q = P
        for v in range(0, 32):
            Q = tl.minimum(Q, tl.load(G + (t + ar) * k + b + v)[:, None] + tl.load(D + v * 32 + ar)[None, :])
        tl.store(C + (t + ar)[:, None] * 32 + ar[None, :], Q)


@fast
@triton.jit
def _rest_kernel(G, R, C, k):
    i = tl.program_id(0) * 32 + tl.arange(0, 32); j = tl.program_id(1) * 32 + tl.arange(0, 32)
    A = tl.load(G + i[:, None] * k + j[None, :])
    for v in range(0, 32):
        A = tl.minimum(A, tl.load(C + i * 32 + v)[:, None] + tl.load(R + v * k + j)[None, :])
    tl.store(G + i[:, None] * k + j[None, :], A)


def floyd_warshall(G):
    """G [k, k] float32 edge lengths (inf: no edge) -> shortest path lengths."""
    k0 = G.shape[0]; k = -(-k0 // 32) * 32; nb = k // 32; dev = G.device
    A = torch.full((k, k), float('inf'), device=dev); A[:k0, :k0] = G; A.fill_diagonal_(0)
    D = torch.empty(32, 32, device=dev); R = torch.empty(32, k, device=dev); C = torch.empty(k, 32, device=dev)
    piv = torch.arange(k, device=dev, dtype=torch.int64)              # on the device: an int argument would be compiled in
    for b in range(0, k, 32):
        _diagonal_kernel[(1,)](A, D, k, piv[b:b + 1], nb, num_warps=1)
        _cross_kernel[(nb, 2)](A, D, R, C, k, piv[b:b + 1], num_warps=1)
        _rest_kernel[(nb, nb)](A, R, C, k, num_warps=1)
    return A[:k0, :k0].contiguous()
