"""All-pairs shortest paths between the centres (Floyd-Warshall, one fused kernel per pivot)."""
import torch
import triton
import triton.language as tl

from anchormap._gpu_launch import fast


@fast
@triton.jit
def _pivot(G, pv, k, BLOCK: tl.constexpr):
    # program i relaxes row i through pivot v; row v and column v do not change in this step, so it runs in place
    i = tl.program_id(0)
    v = tl.load(pv)
    g = tl.load(G + i * k + v)
    for s in range(0, k, BLOCK):
        o = s + tl.arange(0, BLOCK)
        mk = o < k
        a = tl.load(G + i * k + o, mask=mk, other=0.0)
        b = tl.load(G + v * k + o, mask=mk, other=0.0)
        tl.store(G + i * k + o, tl.minimum(a, g + b), mask=mk)


def floyd_warshall(G):
    k = G.shape[0]
    G = G.contiguous().clone()
    piv = torch.arange(k, device=G.device, dtype=torch.int64)
    for v in range(k):
        _pivot[(k,)](G, piv[v:v + 1], k, BLOCK=256, num_warps=4)
    return G
