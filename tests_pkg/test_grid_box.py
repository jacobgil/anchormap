"""The box of the repulsion grid when part of the map jumps. Two sevenths into the main phase groups placed away from their data neighbours
move as a whole; the grid's box has to follow at once, and a point outside it must not distort the repulsion of the others."""
import numpy as np
import pytest

from anchormap import AnchorMap
from anchormap._api import _cuda_available

GPU = pytest.mark.skipif(not _cuda_available(), reason='needs CUDA and Triton')


def exact(y):
    """(Z, sums of k^2 (y_i - y_j)) over all pairs, k = 1 / (1 + d^2)."""
    y = y.astype(np.float64); Z = 0.0; F = np.zeros_like(y)
    for s in range(0, len(y), 500):
        d = y[s:s + 500, None] - y[None]; k = 1 / (1 + (d * d).sum(2)); Z += k.sum() - len(d); F[s:s + 500] = ((k * k)[:, :, None] * d).sum(1)
    return Z, F


@GPU
@pytest.mark.parametrize('options', [dict(), dict(n_iter=80), dict(n_iter=80, snap_threshold=0.5)], ids=['default', 'between plans', 'plain loop'])
def test_the_box_follows_a_jump(options, monkeypatch):
    monkeypatch.setenv('ANCHORMAP_CUDA_LIBRARY', '0')           # the parts patched below are those of the PyTorch / Triton engine
    import torch
    from anchormap import _gpu as G
    from anchormap._gpu_kernels import FFTRepulsionQuad
    from anchormap._gpu_loop import FusedLoop
    n = 11500; r = np.random.default_rng(0); X = (r.normal(scale=4, size=(10, 12))[r.integers(0, 10, n)] + r.normal(size=(n, 12))).astype(np.float32)
    outside = []; jumped = []

    def jump(x, y, groupings, upd, p):
        y[:60] += 2 * (y.max() - y.min()); jumped.append(1); return 1

    def check(y, lo0, lo1, extent):
        if jumped:
            g = (y - torch.stack([torch.as_tensor(v, device='cuda', dtype=torch.float32) for v in (lo0, lo1)])) / extent
            outside.append(int(((g < 0) | (g > 1)).any(1).sum()))
    step, planned = FusedLoop.__call__, FFTRepulsionQuad.call_planned

    def fused(self, it):
        p = self.rep.prm[self.rep.N]; check(self.y, p[0], p[1], (self.rep.N // 2 - 3) / p[2]); step(self, it)

    def plain(self, y, lo0, lo1, extent, *a, **k):
        check(y, lo0, lo1, extent); return planned(self, y, lo0, lo1, extent, *a, **k)
    monkeypatch.setattr(G, '_teleport_groups', jump); monkeypatch.setattr(FusedLoop, '__call__', fused); monkeypatch.setattr(FFTRepulsionQuad, 'call_planned', plain)
    m = AnchorMap(device='cuda', polish=False, **options).fit(X)
    assert len(jumped) == 1 and len(outside) > 20 and m.info_['teleported'] == 1
    assert outside[:2] == [0, 0], outside[:12]          # later the thrown points may drift past the border one at a time


@GPU
@pytest.mark.parametrize('dim', [2, 3])
def test_a_point_outside_the_box_counts_as_one_on_its_border(dim):
    import torch
    from anchormap._gpu_kernels import FFTRepulsionQuad, FFTRepulsionQuad3D
    y = np.random.default_rng(0).uniform(-20, 20, (4000, dim)).astype(np.float32); y[0] = 21.5
    f = FFTRepulsionQuad(cell=0.4, max_n=2048) if dim == 2 else FFTRepulsionQuad3D(cell=0.75, max_n=192)
    box = (-22.0, -22.0, 44.0) if dim == 2 else ([-22.0] * 3, 44.0); Z = []
    for far in (21.5, 500.0):
        y[0, 0] = far; Z.append(float(f.call_planned(torch.as_tensor(y, device='cuda'), *box)[0]))
    assert abs(Z[1] / Z[0] - 1) < 0.01


@GPU
def test_the_fused_grid_limits_the_weights_too():
    import torch
    from anchormap._gpu_loop import _spread
    n, N, G = 2000, 128, 62.0; y = torch.rand(n, 2, device='cuda', generator=torch.Generator('cuda').manual_seed(0)) * 40; y[0] = 4000.0
    prm = torch.tensor([-2.0, -2.0, 1 / 0.8] + [0.0] * 6, device='cuda'); grid = torch.zeros(3, N, N, device='cuda')
    _spread[((n + 255) // 256,)](y.contiguous(), grid, torch.zeros(1, device='cuda'), n, prm, G, N, BLOCK=256, STRIDE=False, num_warps=4)
    assert float(grid[0].abs().max()) < 20 and abs(float(grid[0].sum()) - n) < 0.1


def test_the_cpu_grid_follows_a_jump():
    from anchormap._native import NativeLoop, ptr
    n = 6000; r = np.random.default_rng(0); y = (r.normal(size=(n, 2)) * 12).astype(np.float32)
    nl = NativeLoop(np.zeros((n, 2), np.float32), np.zeros(n + 1), np.zeros(1), np.zeros(1), np.zeros(n), 1, np.zeros((1, 1), np.float32), 0.0, np.full(1, float(n)),
                    64, 64, True, 0.0, 0.0, 0.0, 0.75, 2048, 1.0, 2, 0)
    errors = []
    for group in (0, 60, 900):                          # none, a few strays, a large group: the same accuracy
        z = y.copy(); z[:group] += 300; F = np.empty((n, 2), np.float32); Z = nl.L.an_repulsion(nl.h, ptr(z), ptr(F)); Z0, F0 = exact(z)
        assert abs(Z / Z0 - 1) < 1e-3
        errors.append(np.median(np.linalg.norm(F * Z - F0, axis=1) / np.linalg.norm(F0, axis=1)))
    assert max(errors) < 1.2 * errors[0] < 0.1
