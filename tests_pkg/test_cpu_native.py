"""Native CPU kernels against plain float64 NumPy versions of the same sums."""
import numpy as np
import pytest

from anchormap import _cpu_kernels as CK
from anchormap._native import NativeLoop, lib, ptr


def sq(a, b):
    return ((a[:, None].astype(np.float64) - b[None].astype(np.float64)) ** 2).sum(-1)


def nearest(x, k):
    D = sq(x, x); np.fill_diagonal(D, np.inf); I = np.argsort(D, 1, kind='stable')[:, :k]
    return I, np.sqrt(np.take_along_axis(D, I, 1))


@pytest.mark.parametrize('threads', [1, 3])
@pytest.mark.parametrize('n, d, k, tree', [(17, 3, 5, True), (40, 2, 38, True), (1500, 3, 60, True), (1500, 10, 60, True), (50, 5, 20, False), (1501, 21, 60, False), (900, 130, 25, False)])
def test_exact_neighbours(n, d, k, tree, threads):
    x = np.random.default_rng(n + d).normal(size=(n, d)).astype(np.float32); I, D = CK.knn_exact(x, k, threads, tree=tree); J, E = nearest(x, k)
    F = np.sqrt(np.take_along_axis(sq(x, x), I, 1)); tol = 2e-6 * E.max()       # true distances of the points found
    assert np.abs(D - E).max() < tol and np.abs(F - E).max() < tol                # right points at every rank, up to ties within rounding
    assert all(len(set(v)) == k for v in I) and (I != np.arange(n)[:, None]).all() and (I == J).mean() > 0.999


@pytest.mark.parametrize('tree', [True, False])
def test_exact_neighbours_with_ties(tree):
    r = np.random.default_rng(0); x = r.integers(0, 4, (600, 3)).astype(np.float32)       # 64 places, each held about nine times
    I, D = CK.knn_exact(x, 30, 2, tree=tree)
    assert np.array_equal(D, nearest(x, 30)[1].astype(np.float32)) and (I != np.arange(600)[:, None]).all() and all(len(set(v)) == 30 for v in I)
    assert np.allclose(np.sqrt(((x[:, None] - x[I]) ** 2).sum(-1)), D)


def test_graph_search_finds_what_faiss_finds():
    import faiss
    x = np.random.default_rng(1).normal(size=(3000, 13)).astype(np.float32); index = faiss.IndexHNSWFlat(13, 16)
    index.hnsw.efConstruction = 64; index.hnsw.efSearch = 80; index.add(x)
    J = index.search(x, 41)[1]; I, D = CK.hnsw_search(index, x, 40, 3)
    assert np.mean([len(set(a) & set(b[b != i])) for i, (a, b) in enumerate(zip(I, J))]) > 0.999 * 40
    assert (np.diff(D) >= 0).all() and np.allclose(D, np.sqrt(((x[:, None] - x[I]) ** 2).sum(-1)), rtol=1e-5)


@pytest.mark.parametrize('n, d, k', [(5, 3, 2), (1003, 7, 37), (1003, 40, 128)])
def test_nearest_centre(n, d, k):
    r = np.random.default_rng(k); x = r.normal(size=(n, d)).astype(np.float32); c = r.normal(size=(k, d)).astype(np.float32)
    assert (CK.assign(x, c, 2) == sq(x, c).argmin(1)).mean() > 0.999


@pytest.mark.parametrize('k', [3, 8, 45])
def test_smacof_updates(k):
    r = np.random.default_rng(k); c = r.normal(size=(k, 4)); d = np.sqrt(sq(c, c)); w = r.random(k) + 0.1; W = np.outer(w, w); W /= W.mean(); np.fill_diagonal(W, 0)
    V = -W.copy(); np.fill_diagonal(V, W.sum(1)); J = np.full((k, k), 1 / k); Vp = np.linalg.inv(V + J) - J; y = y0 = r.normal(size=(k, 2))
    for _ in range(20):
        e = y[:, None] - y; q = np.sqrt((e ** 2).sum(-1)); np.fill_diagonal(q, 1); y = Vp @ ((W * d / q)[..., None] * e).sum(1)
    for threads in (1, 3):
        assert np.abs(CK.smacof_loop(W, d, y0, Vp, 1e-9, 20, threads) - y).max() < 2e-5 * np.abs(y).max()


# ---- one iteration of the loop -----------------------------------------------------------------------------------
def problem(n=700, d=6, k=12):
    r = np.random.default_rng(0); x = r.normal(size=(n, d)).astype(np.float32); y = (x[:, :2] * 4 + r.normal(size=(n, 2))).astype(np.float32); I, _ = nearest(x, k)
    P = np.zeros((n, n)); P[np.arange(n)[:, None], I] = r.random((n, k)); P = P + P.T; P /= P.sum(); i, j = np.nonzero(P)
    return dict(x=x, y=y, P=P, rowptr=np.searchsorted(i, np.arange(n + 1)), col=j, val=P[i, j], group=r.integers(0, 5, n), r=r)


def one_step(q, lmc=0.0, mix=0.0, pull=None, threads=2, m=500, bank=100):
    """The gradient behind the first update, and the loop: a first step is -lr 1.2 g (gains start at 1 + 0.2)."""
    y = q['y'].copy(); n = len(y); cnt = np.bincount(q['group'], minlength=5).astype(np.float64)
    nl = NativeLoop(q['x'], q['rowptr'], q['col'], q['val'], q['group'], 5, np.zeros((1, 1), np.float32), 0.0, cnt, 64, m, True, mix, lmc, 0.0, 1.0, 2048, 1.0, threads, 9)
    for a, b in ((11, 20000), (0, 1), (1, 1), (2, 1), (19, bank), (23, 1)):
        nl.set(a, b)
    if pull:
        nl.pull(*pull, 0)
    u = np.zeros_like(y); nl.run(y, u, np.ones_like(y), 0, 1, 0, 10, 1.0, 1.5, 10, 1.0)
    assert np.linalg.norm(u, axis=1).max() < 4.9                                     # (longer steps are cut)
    return -u.astype(np.float64) / (1.2 * n / 1.5), nl


def pair_forces(q, pull=None):
    y = q['y'].astype(np.float64); e = y[:, None] - y; d2 = (e ** 2).sum(-1); k = 1 / (1 + d2); a = q['P'] * k; Z = k.sum() - len(y)
    if pull:
        g, h, w, dof = pull; a = a + q['P'] * w * np.minimum(g[:, None], g) * h / (1 + d2 / dof)
    return 4 * (1.5 * (a[..., None] * e).sum(1) - ((k ** 2)[..., None] * e).sum(1) / Z)


@pytest.mark.parametrize('threads', [1, 3])
def test_attraction_pull_and_repulsion(threads):
    q = problem(); n = len(q['y'])
    want = pair_forces(q); got, _ = one_step(q, threads=threads); assert np.abs(got - want).max() < 3e-5 * np.abs(want).max()
    pull = (q['r'].random(n).astype(np.float32), q['r'].random(n).astype(np.float32), 0.3, 50.0)
    want = pair_forces(q, pull); got, _ = one_step(q, pull=pull, threads=threads); assert np.abs(got - want).max() < 3e-5 * np.abs(want).max()


class Draws:                # the loop's generator (splitmix64)
    M = 2 ** 64 - 1

    def __init__(self, seed):
        self.s = (seed * 0x9E3779B97F4A7C15 + 1) & self.M

    def below(self, n):
        self.s = (self.s + 0x9E3779B97F4A7C15) & self.M; z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & self.M; z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & self.M
        return (z ^ (z >> 31)) * n >> 64


@pytest.mark.parametrize('mix', [0.0, 0.7])
def test_landmark_term(mix):
    q = problem(); y = q['y'].astype(np.float64); n = len(y); m, bank, w = 500, 100, 3.0
    got, nl = one_step(q, lmc=w, mix=mix, m=m, bank=bank); got = got - pair_forces(q)
    r = Draws(9); pts = np.array([r.below(n) for _ in range(m)]); lm = np.array([r.below(n) for _ in range(bank)]); lm = lm[(r.below(bank) + np.arange(64)) % bank]
    D = np.sqrt(sq(q['x'], q['x'])); r = Draws(9); [r.below(n) for _ in range(m)]; every = np.sort(D[:, [r.below(n) for _ in range(bank)]].ravel())
    B = np.searchsorted(every, D[np.ix_(pts, lm)], side='right') / len(every)            # data side: the rank among all distances to the bank
    e = y[pts][:, None] - y[lm]; d = np.sqrt((e ** 2).sum(-1)); A = np.sqrt(d + 1e-6); a = A - A.mean(); b = B - B.mean()
    na, nb = np.sqrt((a ** 2).sum()), np.sqrt((b ** 2).sum()); c = (a * b).sum() / (na * nb); assert abs(nl.L.an_last(nl.h, 1) - c) < 1e-3
    dA = -(b / nb - c * a / na) / na; own = np.zeros((n, 2)); np.add.at(own, pts, ((dA / (2 * A * np.maximum(d, 1e-9)))[..., None] * e).sum(1))
    group = np.zeros((5, 2)); np.add.at(group, q['group'], own); group /= np.bincount(q['group'], minlength=5)[:, None]
    want = w * ((1 - mix) * own + mix * group[q['group']])
    assert np.abs(got - want).max() < 1e-2 * np.abs(want).max()


@pytest.mark.parametrize('n', [17, 500, 1003])
def test_exact_repulsion(n):
    q = problem(max(n, 16)); y = (np.random.default_rng(n).normal(size=(n, 2)) * 5).astype(np.float32); e = y[:, None].astype(np.float64) - y; k = 1 / (1 + (e ** 2).sum(-1))
    for threads in (1, 3):
        nl = NativeLoop(q['x'][:n], np.zeros(n + 1), np.zeros(1), np.zeros(1), np.zeros(n), 1, np.zeros((1, 1), np.float32), 0.0, np.ones(1) * n, 64, 64, True, 0.0, 0.0, 0.0, 0.01, 2048, 1.0, threads, 0)
        nl.set(11, 20000); nl.set(23, 1); out = np.empty((n, 2), np.float32); Z = nl.L.an_repulsion(nl.h, ptr(y), ptr(out)); want = ((k ** 2)[..., None] * e).sum(1)
        assert abs(Z / (k.sum() - n) - 1) < 1e-6 and np.abs(out * Z - want).max() < 2e-6 * np.abs(want).max()


def test_split_repulsion_adds_up():
    """Near pairs exactly and the rest on a coarse grid: together the sum over all pairs, on any number of threads."""
    n = 3001; r = np.random.default_rng(5); y = (r.normal(size=(n, 2)) * 12).astype(np.float32); e = y[:, None].astype(np.float64) - y; k = 1 / (1 + (e ** 2).sum(-1)); want = ((k ** 2)[..., None] * e).sum(1); res = []
    for threads in (1, 2, 5):
        nl = NativeLoop(np.zeros((n, 2)), np.zeros(n + 1), np.zeros(1), np.zeros(1), np.zeros(n), 1, np.zeros((1, 1), np.float32), 0.0, np.ones(1) * n, 64, 64, True, 0.0, 0.0, 0.0, 0.75, 2048, 1.0, threads, 0)
        nl.set(15, -2.0); nl.set(16, 6.0); nl.set(17, 0.5); nl.set(23, 1); out = np.empty((n, 2), np.float32); Z = nl.L.an_repulsion(nl.h, ptr(y), ptr(out)); res.append(out * Z)
        assert abs(Z / (k.sum() - n) - 1) < 1e-3 and np.abs(out * Z - want).max() < 1e-2 * np.abs(want).max()
    assert np.abs(res[0] - res[1]).max() < 1e-4 * np.abs(want).max() and np.abs(res[0] - res[2]).max() < 1e-4 * np.abs(want).max()


# ---- rank step ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('n,pull', [(90, 1), (1200, 1), (1200, 0)])
def test_one_rank_step(n, pull):
    from anchormap import _rank_sizes as S
    r = np.random.default_rng(n); X = r.normal(size=(n, 5)).astype(np.float32); y = (X[:, :2] * 5 + r.normal(size=(n, 2))).astype(np.float32); K = min(S.NEIGHBOURS, n - 1)
    nb = nearest(X, K)[0]; a, b = S.levels(K, n); C = S.candidates(a, b, n); near = nearest(y, C)[0]; Y = y.astype(np.float64); F = np.zeros((n, 2))
    at = lambda j: np.maximum(((Y[:, None] - Y[j]) ** 2).sum(-1), 1e-12)

    def pair(j, f):                     # force 2 f (y_i - y_j) / r^2 on i, its opposite on j
        v = (2 * f / at(j))[..., None] * (Y[:, None] - Y[j]); np.add.at(F, np.arange(n), v.sum(1)); np.add.at(F, j.ravel(), -v.reshape(-1, 2))
    for lv, st, known in ((a, 1, a.discs[-1][0]), (b, S.STRIDE, K)):
        if not lv.discs:
            continue
        m = near[:, st - 1::st][:, :lv.ranks]; t = nb[:, st - 1::st]; w = 1 + S.STRANGE * ~(m[:, :, None] == nb[:, None, :known]).any(2)
        for s, lo, hi, c in lv.discs:
            u = at(t[:, :s]) / np.exp(np.log(at(m[:, lo:hi + 1])).mean(1))[:, None]; g = c * (S.WIDE_EVERY if st > 1 else 1) * (4 * u / (1 + u) ** 2) ** s
            pair(t[:, :s], -g); v = w[:, lo:hi + 1]; pair(m[:, lo:hi + 1], S.PUSH * g.sum(1)[:, None] * v / np.maximum(v.sum(1), 1)[:, None])
        if st == 1:
            pair(m[:, :1], np.full((n, 1), S.ENTROPY)); R = np.exp(np.log(at(m[:, lv.room[0]:lv.room[1] + 1])).mean(1) / 2)
    k = a.discs[-1][0]; near_k, _, half, share = S.early(a, n); assert k >= S.K and (half, share) == (S.EARLY_RANK / S.K, S.K / n)
    u = at(nb[:, :near_k]) / R[:, None] ** 2; far = np.minimum(1, share * u); weight = min(S.EARLY_WEIGHT, S.EARLY_FAR / far.mean())
    if pull:
        pair(nb[:, :near_k], -weight * u / (u + half) * far)
    lm = np.random.default_rng(5).choice(n, 64, replace=False).astype(np.int32); A = np.random.default_rng(6).normal(size=(n, 64)); A = ((A - A.mean()) / np.linalg.norm(A - A.mean())).astype(np.float32)
    d = Y[:, None] - Y[lm]; q = (d ** 2).sum(2); root = np.maximum(q, 1e-12) ** 0.25; c = root - root.mean(); norm = np.linalg.norm(c); weight_g = 30.0 * n      # the global term
    g = (np.where(q > 1e-10, (A - (A * c).sum() / norm * c / norm) / norm * 0.5 / root ** 3, 0)[..., None] * d).sum(1); L = 64 if pull else 0
    f = F * R[:, None] + (weight_g * g if L else 0); unit = 0.5; want = S.RATE * np.minimum(R, unit)[:, None] * f / (1 + np.linalg.norm(f, axis=1))[:, None]
    sizes, lo, hi = (np.array([v[i] for v in a.discs + b.discs], np.int32) for i in range(3)); coef = np.array([v[3] for v in a.discs] + [S.WIDE_EVERY * v[3] for v in b.discs], np.float32)
    for threads in (1, 3):
        z = y.copy(); got = lib().an_rankpolish(ptr(z), n, ptr(np.ascontiguousarray(nb, np.int32)), K, ptr(sizes), ptr(lo), ptr(hi), ptr(coef), len(a.discs), len(b.discs), a.ranks, b.ranks, *a.room, S.STRIDE, C, 1,
                                          S.RERANK, S.WIDE_EVERY, S.RATE, unit, S.ENTROPY, S.STRANGE, S.PUSH, 0.0, near_k, pull, half, share, S.EARLY_WEIGHT, S.EARLY_FAR,
                                          ptr(lm), ptr(A), L, weight_g, 30, threads)
        assert abs(got / weight - 1) < 1e-5
        err = np.abs(z.astype(np.float64) - Y - want).max(1); assert np.quantile(err, 0.99) < 1e-4 * np.abs(want).max() and err.max() < 1e-2 * np.abs(want).max()


def test_start_layout_checks_the_result_not_the_flags(monkeypatch):
    """NumPy on Apple silicon can flag matrix products of finite numbers as invalid: no warning then, but one for a result that is not finite."""
    import warnings

    import numpy as np
    import pytest

    from anchormap import _cpu_setup as S
    rng = np.random.default_rng(0); x = rng.normal(size=(200, 8)).astype(np.float32); c = x[:10].copy(); cy = rng.normal(size=(10, 2)).astype(np.float32)
    args = x, c, cy, rng.integers(0, 10, 200), 4
    inner = S._local_offsets; right = inner(*args, 1e-2)

    def flagged(*a):
        np.zeros(1) / np.zeros(1)                 # raises the same flag
        return inner(*a)
    monkeypatch.setattr(S, '_local_offsets', flagged)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert np.array_equal(S.local_offsets(*args), right)
    monkeypatch.setattr(S, '_local_offsets', lambda *a: np.full((200, 2), np.nan, np.float32))
    with pytest.warns(RuntimeWarning, match='not finite'):
        S.local_offsets(*args)
