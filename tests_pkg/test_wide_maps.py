"""Repulsion on maps wider than the repulsion grid can resolve (python -m pytest tests_pkg). GPU tests need CUDA.

Every repulsion grid has a largest size, so past some width of the map its cell is larger than asked for and, on wider
maps still, larger than the kernel (1 map unit). The 3-D grids reach that on ordinary maps (test_repulsion3d.py); the
2-D grids of fit reach it on maps wider than about 590 map units (765 with the margins), which takes hundreds of
thousands of rows of a spread-out data set; the grid of transform on maps wider than about 300 (2-D) or 55 (3-D).
Past that width the sums are split: the grid carries the far part, the pairs closer than a few cells are summed
exactly. These tests compare the kernels with direct sums on synthetic wide maps.
"""
import numpy as np
import pytest

from anchormap import _transform as T
from anchormap._api import _cuda_available
from anchormap._params import PRESETS, PUBLIC_DEFAULTS, internal

GPU = pytest.mark.skipif(not _cuda_available(), reason='no CUDA')


def wide_map(n, extent, dim=2, groups=80, seed=0):
    """Tight groups (neighbours a fraction of a map unit apart) scattered over a wide box, as a fitted map looks."""
    r = np.random.default_rng(seed)
    c = r.uniform(-extent / 2, extent / 2, (groups, dim))
    return (c[r.integers(0, groups, n)] + r.normal(size=(n, dim)) * r.uniform(0.3, 3.0, (n, 1))).astype(np.float32)


def exact_sums(y):
    """(Z, rep [n, dim]): Z = sum over ordered pairs of k, rep_i = sum_j k^2 (y_i - y_j) / Z, k = 1 / (1 + d^2)."""
    y = y.astype(np.float64); Z = 0.0; rep = np.zeros_like(y)
    for s in range(0, len(y), 500):
        d = y[s:s + 500, None, :] - y[None]
        k = 1.0 / (1.0 + (d * d).sum(2)); k[np.arange(len(d)), s + np.arange(len(d))] = 0.0
        Z += k.sum(); rep[s:s + 500] = ((k * k)[:, :, None] * d).sum(1)
    return Z, rep / Z


def errors(Z, rep, Z0, rep0):
    return abs(float(Z) - Z0) / Z0, float(np.median(np.linalg.norm(rep - rep0, axis=1) / np.linalg.norm(rep0, axis=1)))


def params(engine):
    return internal(dict(PUBLIC_DEFAULTS, **PRESETS['default'], random_state=0), engine)


# ---- fit, CPU engine (2-D) ----

def cpu_repulsion(y, max_n, split=True):
    from anchormap._native import NativeLoop, ptr
    n = len(y)
    p = params('cpu')
    nl = NativeLoop(np.zeros((n, 2), np.float32), np.zeros(n + 1, np.int64), np.zeros(1, np.int32), np.zeros(1, np.float32),
                    np.zeros(n, np.int32), 1, np.zeros((1, 1), np.float32), 0.0, np.full(1, float(n)), 1, 1, 0, 0.0, 0.0, 0.0,
                    0.75, max_n, 1.0, 2, 0)
    if split:
        r0, r1, cell = p['p3m']
        nl.set(15, r0); nl.set(16, r1); nl.set(17, cell)
    rep = np.zeros((n, 2), np.float32)
    Z = nl.L.an_repulsion(nl.h, ptr(y), ptr(rep))
    return Z, rep


@pytest.mark.parametrize('n,extent,max_n', [(4000, 1200.0, 2048),      # the grid of 0.75 is capped, the far grid is not
                                            (4000, 1000.0, 256),       # both capped: the radii grow with the far cell
                                            (300, 1500.0, 512)])       # few points on a wide map: larger list cells
def test_cpu_wide_map_matches_exact_sums(n, extent, max_n):
    y = wide_map(n, extent)
    Z0, rep0 = exact_sums(y)
    ez, ef = errors(*cpu_repulsion(y, max_n), Z0, rep0)
    assert ez < 1e-2 and ef < 0.05


def test_cpu_grid_alone_is_off_on_a_wide_map():
    # what the guard prevents: the capped grid without the split (a far-grid cell of several map units)
    y = wide_map(4000, 1000.0)
    Z0, rep0 = exact_sums(y)
    assert errors(*cpu_repulsion(y, 256, split=False), Z0, rep0)[1] > 0.5


def test_cpu_ordinary_map_is_unchanged_by_the_guard():
    # a map the grid resolves: the same numbers whether or not the far grid would be capped on a wider one
    y = wide_map(4000, 150.0)
    Z0, rep0 = exact_sums(y)
    ez, ef = errors(*cpu_repulsion(y, 2048), Z0, rep0)
    assert ez < 1e-2 and ef < 0.05


# ---- fit, GPU engine (2-D) ----

def gpu_box(yt, margin=0.15):
    lo = yt.min(0).values; ext = float((yt.max(0).values - lo).max()) + 1e-6
    pad = margin * ext
    return float(lo[0]) - pad, float(lo[1]) - pad, ext + 2 * pad


@GPU
def test_gpu_wide_map_matches_exact_sums():
    import torch
    from anchormap._gpu_kernels import FFTRepulsionQuad
    y = wide_map(4000, 1000.0)
    Z0, rep0 = exact_sums(y)
    yt = torch.as_tensor(y, device='cuda')
    box = gpu_box(yt)
    used = tuple(params('cuda')['rep_split2'])
    err = {}
    for split in (None, used):
        f = FFTRepulsionQuad(cell=0.75, max_n=512, split=split)
        assert f.grid(box[2])[2] > 2.0                      # the cell is wider than the kernel
        Z, out = f.call_planned(yt, *box)
        rep = ((out[1][:, None] * yt - out[2:4].T) / Z).double().cpu().numpy()
        err[split] = errors(Z, rep, Z0, rep0)
    assert err[used][0] < 1e-2 and err[used][1] < 0.05
    assert err[None][1] > 0.5                               # the grid alone is far off here


def fused_repulsion(y, max_n):
    """Repulsion of every point in one iteration of the fused loop (no attraction, no global terms), read off the step."""
    import torch
    from anchormap._gpu_graph import GraphRunner
    from anchormap._gpu_kernels import FFTRepulsionQuad, RepulsionDev
    from anchormap._gpu_loop import ROW, FusedLoop
    n = len(y); dev = 'cuda'; yt = torch.as_tensor(y - y.mean(0), device=dev).contiguous()
    rep = RepulsionDev(FFTRepulsionQuad(cell=0.75, max_n=max_n, split=tuple(params('cuda')['rep_split2'])), dev)
    rep.plan(*gpu_box(yt))
    table = torch.zeros(2, ROW, device=dev); table[0, 3] = 1.0                    # exaggeration 0, learning rate 1, momentum 0
    edges = (torch.arange(n + 1, device=dev), torch.arange(n, device=dev, dtype=torch.int32), torch.ones(n, device=dev))
    upd = torch.zeros(n, 2, device=dev)
    group = [(torch.zeros(n, dtype=torch.long, device=dev), torch.full((1,), float(n), device=dev))]
    runner = GraphRunner()
    loop = FusedLoop(runner, yt, upd, torch.ones(n, 2, device=dev), edges, table, [(False, False, False)], None, None, rep, yt, None, 0.0,
                     None, group, None, 64, 64, 4)
    loop.refresh(0); loop(0); runner.close()
    return rep, upd.double().cpu().numpy() / (1.2 * 4)               # gains 1 -> 1.2; the step is 4 x the repulsion


@GPU
def test_gpu_wide_map_in_the_fused_loop():
    # the default 2-D loop: planned on the device, the near field added before the graph
    y = wide_map(4000, 1000.0)
    Z0, rep0 = exact_sums(y)
    planned, rep = fused_repulsion(y, 512)
    assert planned.split is not None and errors(Z0, rep, Z0, rep0)[1] < 0.05


@GPU
def test_gpu_split_is_off_on_a_grid_that_resolves_the_map():
    import torch
    from anchormap._gpu_kernels import FFTRepulsionQuad, RepulsionDev
    yt = torch.as_tensor(wide_map(3000, 150.0), device='cuda')
    box = gpu_box(yt)
    Za, a = FFTRepulsionQuad(cell=0.75, max_n=2048).call_planned(yt, *box)
    f = FFTRepulsionQuad(cell=0.75, max_n=2048, split=(1.0, 3.0))
    Zb, b = f.call_planned(yt, *box)
    # same code path (the sums on the GPU are not bit-reproducible from call to call: atomic adds in any order)
    assert not f.grid(box[2])[3]
    assert torch.allclose(a, b, rtol=1e-3, atol=1e-3) and torch.allclose(Za, Zb, rtol=1e-5)
    r = RepulsionDev(f, 'cuda'); r.plan(*box)
    assert r.split is None


# ---- transform: the field of the fitted map ----

def field_errors(Y, q, f, threads=2):
    d = q[:, None, :].astype(np.float64) - Y[None].astype(np.float64)
    k = 1.0 / (1.0 + (d * d).sum(2))
    want = ((k * k)[:, :, None] * d).sum(1)
    got = f.read(q, threads)
    dd = Y[:, None, :].astype(np.float64) - Y[None].astype(np.float64)
    z = ((1.0 / (1.0 + (dd * dd).sum(2))).sum(1) - 1.0).mean()
    return (abs(f.z - z) / z, float(np.median(np.linalg.norm(got[:, 1:] - want, axis=1) / np.linalg.norm(want, axis=1))),
            float(np.median(np.abs(got[:, 0] - k.sum(1)) / k.sum(1))))


@pytest.mark.parametrize('dim,extent', [(2, 1500.0), (3, 200.0)])
def test_transform_field_on_a_wide_map(dim, extent):
    Y = wide_map(3000, extent, dim)
    q = (Y[:300] + np.random.default_rng(1).normal(size=(300, dim)) * 0.3).astype(np.float32)
    f = T.Field(Y, 2)
    assert f.split and f.h > 1.4                            # a cell wider than the kernel
    ez, ef, es = field_errors(Y, q, f)
    assert ez < 1e-2 and ef < 0.02 and es < 0.01
    ez, ef, es = field_errors(Y, q, T.Field(Y, 2, split=False))      # the grid alone, as before the split
    assert ef > 0.25


def test_transform_field_near_sums_do_not_depend_on_threads_or_batch():
    Y = wide_map(3000, 200.0, 3)
    q = (Y[:200] + 0.2).astype(np.float32)
    f = T.Field(Y, 2)
    a = f.read(q, 1)
    assert np.array_equal(a, f.read(q, 2)) and np.array_equal(a[50:60], f.read(q[50:60], 2))
    far = np.full((3, 3), 5000.0, np.float32)               # rows far outside the map: no fitted point is near
    assert np.isfinite(f.read(far, 2)).all() and (f.near(far, 2) == 0).all()


@GPU
@pytest.mark.parametrize('dim,extent', [(2, 1500.0), (3, 200.0)])
def test_transform_field_gpu_equals_cpu(dim, extent):
    import torch
    from anchormap import _transform_gpu as TG
    Y = wide_map(3000, extent, dim)
    q = np.concatenate([Y[:300] + 0.2, np.full((2, dim), 4000.0, np.float32), Y.min(0)[None] - 1.0, Y.max(0)[None] + 1.0]).astype(np.float32)
    f = T.Field(Y, 2)
    fd = TG._Field(f, 'cuda')
    qt = torch.as_tensor(q, device='cuda')
    want = f.read(f.clamp(q), 2)
    got = fd.read(qt.maximum(fd.lo).minimum(fd.hi)).cpu().numpy()
    np.testing.assert_allclose(got, want, rtol=2e-3, atol=2e-3 * np.abs(want).max())
    np.testing.assert_allclose(fd._near_torch(qt).cpu().numpy(), fd.near(qt).cpu().numpy(), rtol=1e-3, atol=1e-4)
