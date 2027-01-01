// Host side of the stages around the main loop. Every function works on buffers of the GPU; the sequence of a fit is in anchormap/_cuda/_fit.py.
static i64 sg(i64 n) { return std::max<i64>(1, std::min<i64>(cdiv(n, 128), 2048)); }             // blocks for a kernel over single items (STRIDED)
#define ITEMS(nm, n, ...) run(F(nm, 128, 0), sg(n), 1, __VA_ARGS__)
#define ROWS(nm, n, ...) run(F(nm, 128, 0), cdiv(n, 4), 1, __VA_ARGS__)       // one row per warp
static void sort32(Ptr k, Ptr v, int n, int lo, int hi) {        // stable, by the bits lo .. hi - 1
    if (n <= 4096) { run(F("rs_one", 256, 0), 1, 1, k, v, n, lo, hi); return; } int nb = (int)cdiv(n, 4096), ps = (int)cdiv(hi - lo, 8); ps += ps & 1; Buf<u32> k2(n), v2(n), h(256 * (size_t)nb + 1), f(256 * (size_t)nb);
    // the local sort leaves its result in (k2, v2), the scatter brings it back to (k, v)
    for (int p = 0; p < ps; p++) { int s = lo + 8 * p; if (s >= 32) break; run(F("rs_local", 256, 0), nb, 1, k, v, k2.p, v2.p, h.p, f.p, n, s, nb); run(F("xscan", 256, 0), 1, 1, h.p, 256 * nb); run(F("rs_scat", 256, 0), nb, 1, k2.p, v2.p, k, v, h.p, f.p, n, s, nb); }
}
static Buf<u32> randperm(int n, u32 seed, u32 stream, u32 draw) { Buf<u32> k(n), v(n); ITEMS("rkey", n, k.p, v.p, n, seed, stream, draw); sort32(k, v, n, 0, 32); return v; }
static void minmax(Ptr y, int n, double* v) { run(F("minmax2", RT, 0), RG, 1, y, R.pinD, n); R.sync(); const float* f = (const float*)R.pin; float m[4] = {INFINITY, INFINITY, INFINITY, INFINITY}; for (int w = 0; w < RW_; w++) for (int c = 0; c < 4; c++) m[c] = std::min(m[c], f[4 * w + c]); v[0] = m[0]; v[1] = m[1]; v[2] = -(double)m[2]; v[3] = -(double)m[3]; }
static Buf<u32> morton(Ptr y, int n) { double v[4]; minmax(y, n, v); float e = (float)std::max(std::max(v[2] - v[0], v[3] - v[1]), 1e-30); Buf<u32> k(n), o(n); ITEMS("mkey", n, y, k.p, o.p, (float)v[0], (float)v[1], e, n); sort32(k, o, n, 0, 32); return o; }
static void gemm(Ptr A, Ptr ia, Ptr mu, i64 sa, int ma, Ptr B, i64 sb, int mb, int D, Ptr out, i64 ldo) { run(F("gemm", 256, 0), cdiv(mb, 64), (unsigned)cdiv(ma, 64), A, ia, mu, sa, ma, B, sb, mb, D, out, ldo); }

// ---- micro-centres: _gpu_emeans.emeans; permutations from Philox
static void emeans(Ptr x, int n, int D, int k, u32 seed, u32 stream, Ptr cout, Ptr lab, Ptr cntout) {
    const int epochs = 3, batch = 4096, AB = 8192; Buf<float> mu(D), N(k), S((size_t)k * D), C((size_t)k * (D + 1)), sm((size_t)k * D); { std::vector<float> m(D); col_means(x, n, D, m.data()); mu.put(m.data(), D); R.sync(); } Ptr cnt = cntout; CU(cuMemsetD8Async(cnt, 0, 4 * (size_t)k, R.st)); sm.zero();
    { Buf<u32> o = randperm(n, seed, stream, 0); ROWS("eminit", k, x, o.p, mu.p, N.p, S.p, C.p, k, D); }
    int nb = std::max(1, n / batch), steps = epochs * nb, t = 0; Buf<float> g((size_t)std::min(n, AB) * k);
    for (int e = 0; e < epochs; e++) { Buf<u32> o = randperm(n, seed, stream, 1 + e); int tot = (int)std::min<i64>(n, (i64)nb * batch);
        for (int s = 0; s < tot; s += batch) { int m = std::min(batch, tot - s); gemm(x, o.at(s), mu, D, m, C, D + 1, k, D, g, k); ROWS("emacc", m, g.p, x, o.at(s), mu.p, sm.p, cnt, (Ptr)0, C.p, m, k, D, (i64)0); float al = (float)(0.5 * (0.1 + 0.9 * 0.5 * (1 + std::cos(M_PI * t / steps)))); t++; ROWS("emupd", k, N.p, S.p, C.p, sm.p, cnt, al, k, D); } }
    auto assign = [&] { for (int s = 0; s < n; s += AB) { int m = std::min(AB, n - s); gemm(x + (size_t)s * D * 4, 0, mu, D, m, C, D + 1, k, D, g, k); ROWS("emacc", m, g.p, x, (Ptr)0, mu.p, sm.p, cnt, lab, C.p, m, k, D, (i64)s); } };
    assign(); std::vector<float> h(k); R.sync(); CU(cuMemcpyDtoH(h.data(), cnt, 4 * (size_t)k)); std::vector<int> em; for (int i = 0; i < k; i++) if (h[i] == 0) em.push_back(i);
    if (!em.empty()) {       // centres without points: to the points worst served
        Buf<float> er(n); ROWS("emerr", n, x, mu.p, C.p, lab, er.p, n, D); std::vector<float> e(n); er.get(e.data(), n); std::vector<int> q(n); for (int i = 0; i < n; i++) q[i] = i; size_t m = std::min<size_t>(em.size(), n); std::partial_sort(q.begin(), q.begin() + m, q.end(), [&](int a, int b) { return e[a] > e[b] || (e[a] == e[b] && a < b); });
        Buf<int> a(m), b(m); a.put(em.data(), m); b.put(q.data(), m); ITEMS("emseed", (i64)m * D, x, mu.p, C.p, a.p, b.p, (int)m, D); ROWS("cnorm", k, C.p, k, D); sm.zero(); CU(cuMemsetD8Async(cnt, 0, 4 * (size_t)k, R.st)); assign(); R.sync(); }
    ITEMS("emend", (i64)k * D, sm.p, cnt, mu.p, cout, k, D);
}
// ---- shortest paths between the centres; returns whether pairs without a path are left (inf)
static bool geodesic(Ptr dc, int k, int kg, Ptr out) {
    int kp = (int)cdiv(k, 32) * 32, nb = kp / 32; Buf<float> G((size_t)kp * kp), D(1024), Rr((size_t)32 * kp), C((size_t)32 * kp); Buf<u32> bad(1); bad.zero(); ITEMS("ginit", (i64)kp * kp, G.p, kp); ROWS("gedge", k, dc, k, kg, G.p, kp);
    for (int b = 0; b < kp; b += 32) { run(F("fw_diag", 256, 0), 1, 1, G.p, D.p, kp, b); run(F("fw_cross", 256, 0), nb, 2, G.p, D.p, Rr.p, C.p, kp, b); run(F("fw_rest", 256, 0), nb, nb, G.p, Rr.p, C.p, kp); }
    ITEMS("unpad", (i64)k * k, G.p, kp, out, k, bad.p); u32 v; bad.get(&v, 1); return v;
}
// ---- edges: _gpu_setup.symmetric_blend (b = 0) on the points renumbered by `order`
static i64 graph(Ptr idx, Ptr w_, Ptr order, int n, int k, int ki, int kw, bool own, Ptr* orp, Ptr* ocol, Ptr* oew) {        // the first k of ki columns of idx and of kw of w; takes w over (own: idx too) and frees it; ocol has room for ne + 4
    Buf<int> id; id.p = idx; id.own = own;    Buf<float> w; w.p = w_; w.n = (size_t)n * kw;
    Buf<int> sc((size_t)n * k); Buf<float> sw((size_t)n * k); { Buf<u32> inv(n); ITEMS("invert", n, order, inv.p, n); ROWS("grow", n, order, inv.p, idx, w.p, n, k, ki, kw, sc.p, sw.p); } w = Buf<float>(); id = Buf<int>();
    Buf<float> sv((size_t)n * k); Buf<double> acc(2); acc.zero(); i64 E = (i64)n * k; ITEMS("gmatch", E, sc.p, sw.p, n, k, sv.p, acc.p); double a[2]; acc.get(a, 2); float least = (float)(1e-3 * (a[1] / ((double)E + a[0]))); sw = Buf<float>();
    Buf<u32> rp(n + 1), cur(n); rp.zero(); cur.zero(); ITEMS("gcount", E, sc.p, sv.p, n, k, least, rp.p, cur.p); run(F("xscan", 256, 0), 1, 1, rp.p, n); u32 ne; rp.get(&ne, 1, n);
    Buf<int> col((size_t)ne + 4); Buf<float> ew(ne); ROWS("gfill", n, sc.p, sv.p, n, k, least, rp.p, cur.p, col.p, ew.p); sc = Buf<int>(); sv = Buf<float>(); const int cap = 4096; Buf<int> big(cap + 1); big.zero(); run(F("gsort", 128, 0), n, 1, rp.p, col.p, ew.p, n, big.p, cap); std::vector<int> bh(cap + 1); big.get(bh.data(), 1);
    if (bh[0]) { int m = std::min(bh[0], cap); big.get(bh.data(), m + 1); std::vector<u32> r(n + 1); rp.get(r.data(), n + 1); for (int q = 1; q <= m; q++) { u32 s = r[bh[q]], L = r[bh[q] + 1] - s; sort32(col.at(s), ew.at(s), (int)L, 0, 32); } }
    Buf<i64> rl(n + 9); ITEMS("u2l", n + 1, rp.p, rl.p, n + 1); i64 pad[8]; for (i64& v : pad) v = ne; rl.put(pad, 8, n + 1); R.sync(); *orp = rl.p; *ocol = col.p; *oew = ew.p; rl.own = col.own = ew.own = false; return ne;
}
// ---- SMACOF of the centre distances (closed form for weights m_i m_j); y on the host
static void smacof(Ptr d, const float* m, int k, float* y, int iters, double dmean) {
    double M = 0; for (int i = 0; i < k; i++) M += m[i]; Buf<float> mb(k), wd((size_t)k * k), a(2 * k), b(2 * k); mb.put(m, k); a.put(y, 2 * k); ITEMS("mkwd", (i64)k * k, d, mb.p, (float)M, k, wd.p); wd.n = (size_t)k * k; float fl = (float)(1e-6 * dmean); Fn& f = F("smacof", 256, 0); for (int t = 0; t < iters; t++) { run(f, cdiv(k, 8), 1, a.p, wd.p, b.p, k, fl); std::swap(a, b); }
    a.get(y, 2 * k); double s0 = 0, s1 = 0, c = 0; for (int i = 0; i < k; i++) if (m[i] > 0) { s0 += y[2 * i]; s1 += y[2 * i + 1]; c++; } for (int i = 0; i < k; i++) { bool l = m[i] > 0; y[2 * i] = l ? (float)(y[2 * i] - s0 / c) : 0; y[2 * i + 1] = l ? (float)(y[2 * i + 1] - s1 / c) : 0; }
}
// ---- clusterings of the centres
static void pool(Ptr c, const float* w, Ptr as, int n, int k, int D, int J, int Kp, const int* kls, const int* init, int iters, Ptr lab, Ptr perm, Ptr T, int* starts, int* cnt, float* npv, float* nbv) {
    i64 m = (i64)J * Kp; Buf<float> C(m * D), S(m * D), W(m), wb(k); Buf<int> a((size_t)J * k), kb(J); wb.put(w, k); kb.put(kls, J); { Buf<u32> o(m); o.put((const u32*)init, m); ITEMS("take4", m * D, c, o.p, C.p, D, (int)m); } S.zero(); W.zero();
    for (int t = 0; t <= iters; t++) { ROWS("plloyd", (i64)J * k, c, wb.p, C.p, kb.p, k, J, Kp, D, a.p, S.p, W.p); ROWS("pupd", m, C.p, S.p, W.p, m, D, (int)(t < iters)); }
    std::vector<float> wh(m); W.get(wh.data(), m); std::vector<int> ah((size_t)J * k); a.get(ah.data(), ah.size()); for (int j = 0; j < J; j++) { int s = 0; for (int q = 0; q < Kp; q++) { cnt[j * Kp + q] = (int)std::lround(wh[j * Kp + q]); starts[j * Kp + q] = s; s += cnt[j * Kp + q]; } }
    // the points by centre, then every cluster as the runs of its centres
    Buf<u32> key(n), p0(n), s0(k), dst((size_t)J * k); std::vector<u32> sh(k), dh((size_t)J * k); u32 s = 0; for (int i = 0; i < k; i++) { sh[i] = s; s += (u32)std::lround(w[i]); } if ((int)s != n) fail(4, "pool: the counts of the centres do not add up"); s0.put(sh.data(), k);
    for (int j = 0; j < J; j++) { std::vector<int> at(starts + j * Kp, starts + (j + 1) * Kp); for (int i = 0; i < k; i++) { int q = ah[(size_t)j * k + i]; dh[(size_t)j * k + i] = at[q]; at[q] += (int)std::lround(w[i]); } } dst.put(dh.data(), dh.size());
    ITEMS("l2u", n, as, key.p, p0.p, n); sort32(key, p0, n, 0, 16); ITEMS("plab", (i64)J * n, a.p, as, p0.p, s0.p, dst.p, k, J, n, lab, perm);
    Buf<double> sum(2 * J), sq(J); sum.zero(); sq.zero(); ROWS("ptgt", m, C.p, W.p, J, Kp, D, T, sum.p); std::vector<double> u(2 * J), v(J); sum.get(u.data(), 2 * J); std::vector<float> mean(J); for (int j = 0; j < J; j++) { npv[j] = (float)(u[2 * j + 1] * 0.5); mean[j] = (float)(u[2 * j] * 0.5 / std::max(u[2 * j + 1] * 0.5, 1.0)); }
    Buf<float> mb(J); mb.put(mean.data(), J); ROWS("pcent", m, T, J, Kp, mb.p, sq.p); sq.get(v.data(), J); for (int j = 0; j < J; j++) nbv[j] = (float)std::sqrt(v[j] * 0.5) + 1e-12f;
}
// ---- window polish
static Buf<u32> kd_order(Ptr y, int n, int levels, float c, float s) {
    Buf<u32> O[2] = {Buf<u32>(n), Buf<u32>(n)}, buf(n), cnt(cdiv(n, 1024) + 1); { Buf<u32> k(n); for (int a = 0; a < 2; a++) { ITEMS("rotc", n, y, c, s, a, k.p, O[a].p, n); sort32(k, O[a], n, 0, 32); } } Buf<unsigned char> side(n);
    std::vector<u32> up; std::vector<int> z = {n}, off; for (int l = 0; l < levels; l++) { off.push_back((int)up.size()); u32 t = 0; std::vector<int> q; for (int v : z) { up.push_back(t); t += v / 2; q.push_back((v + 1) / 2); q.push_back(v / 2); } z.swap(q); } Buf<u32> ub(up.size() + 1); ub.put(up.data(), up.size()); R.sync(); i64 nc = cdiv(n, 1024);
    for (int l = 0; l < levels; l++) { Buf<u32>&a = O[l % 2], &b = O[1 - l % 2]; ITEMS("kd_side", n, a.p, side.p, n, l); run(F("kd_cnt", 256, 0), nc, 1, b.p, side.p, cnt.p, n); run(F("xscan", 256, 0), 1, 1, cnt.p, (int)nc); run(F("kd_move", 256, 0), nc, 1, b.p, side.p, cnt.p, ub.at(off[l]), buf.p, n, l); std::swap(b, buf); }
    return std::move(O[levels % 2]);
}
struct PolishIn { i64 n, D, k, steps, size, passes, cal; double tether, lr, repw, far; const double* angles; };
static void wpolish(Ptr x, Ptr mu, Ptr s2, Ptr y, const PolishIn& P, Ptr at) {        // y in place; at: point i is in row at[i] of x and s2 (0: row i)
    int n = (int)P.n, D = (int)P.D, k = (int)P.k, s = (int)P.size; if (P.steps <= 0 || n < 2 * k + 2) return; bool one = n < 2 * s; if (one) s = n; int B = one ? 1 : (int)cdiv(n, s), T = (int)cdiv(s, 64), lev = 1; if (!one) lev = std::max(1, (int)std::ceil(std::log2((double)n / s)));
    int bm = std::max(1, std::min(B, (int)((1 << 24) / ((i64)s * s)))); Buf<float> d2((size_t)bm * s * s), wt((size_t)bm * s * k), nu((size_t)bm * s), out(2 * (size_t)n); Buf<int> ids((size_t)bm * s * k);
    for (int p = 0; p < P.passes; p++) { Buf<u32> o; if (one) { o = Buf<u32>(n); ITEMS("iota", n, o.p, n); } else o = kd_order(y, n, lev, (float)std::cos(P.angles[p]), (float)std::sin(P.angles[p]));
        Buf<u32> ox; if (at) { ox = Buf<u32>(n); ITEMS("take4", n, at, o.p, ox.p, 1, n); }
        for (int w = 0; w < B; w += bm) { int b = std::min(bm, B - w); run(F("wdist", 256, 0), T * (T + 1) / 2, b, x, at ? ox.p : o.p, mu, s2, n, D, s, w, d2.p); ROWS("wprep", (i64)b * s, d2.p, b * s, s, k, (float)P.far, ids.p, wt.p, nu.p); run(F("wsteps", 256, 0), b, 1, y, o.p, d2.p, ids.p, wt.p, nu.p, out.p, n, s, w, k, (int)P.steps, (int)P.cal, (float)P.tether, (float)P.lr, (float)P.repw); }
        CU(cuMemcpyDtoDAsync(y, out.p, 8 * (size_t)n, R.st)); }
}
// ---- rank step
struct RankIn { i64 n, k, C, ns, mb, r0, r1, nw, mbw, stride, steps, rerank, every, pull_k, gl_L, gl_every; double hold, entropy, push, strange, rate, cap, pull_w, pull_c, pull_edge, pull_until, gl_w; const int *sizes, *wsizes; const float *coef, *wcoef; const int* gl_lm; Ptr gl_A; i64 own; };        // own: the step takes nb over and frees it
// the ranks of the data distances to L landmarks, over all n L pairs, centred, of unit norm; A [L, n]
static void glranks(Ptr x, Ptr map, int n, int D, const int* lm, int L, Ptr A) {       // in A and buffers of 16 bytes for each of about 8 million pairs. x: row map[i] is point i (0: row i)
    i64 N = (i64)n * L; { Buf<int> l(L); l.put(lm, L); R.sync(); ROWS("gldist", n, x, map, l.p, n, D, L, A); } const int nb = (int)cdiv(N, 2048), P = (int)std::min<i64>(16, cdiv(N, 8 << 20)), S = 1 << 14; const u32 TOP = 0x80000000u; std::vector<u32> hi(P, TOP);
    if (P > 1) { std::vector<u32> s(S); Buf<u32> b(S); ITEMS("glpick", S, A, b.p, S, N, n, L); b.get(s.data(), S); std::sort(s.begin(), s.end()); for (int p = 1; p < P; p++) hi[p - 1] = std::min(s[(size_t)p * S / P], TOP); }
    Buf<u32> h(P), c((size_t)P * nb + 1); h.put(hi.data(), P); ROWS("glcnt", nb, A, h.p, c.p, N, n, L, P, nb); run(F("xscan", 256, 0), 1, 1, c.p, P * nb); std::vector<u32> ch(c.n), st(P + 1); c.get(ch.data(), ch.size()); u32 mx = 0; for (int p = 0; p <= P; p++) st[p] = ch[(size_t)p * nb]; if (st[P] != (u32)N) fail(4, "global ranks: a distance is not a number"); for (int p = 0; p < P; p++) mx = std::max(mx, st[p + 1] - st[p]);
    Buf<u32> k(mx), v(mx); for (int p = 0; p < P; p++) { int m = (int)(st[p + 1] - st[p]); if (!m) continue; ROWS("glfill", nb, A, c.at((size_t)p * nb), k.p, v.p, p ? hi[p - 1] : 0u, hi[p], st[p], N, n, L, nb); sort32(k, v, m, 0, 32); ITEMS("glmark", m, v.p, A, m, st[p], n, L); }
    ITEMS("glfin", N, A, N, (float)std::sqrt(3.0 * (N - 1) / ((double)N * (N + 1))));
}
struct Disc { int s[40], b[40], lo[40]; float c[40], iw[40], fs[40]; };
static bool discs(const int* s, const float* c, int m, const int* P, Disc& d) { memset(&d, 0, sizeof d); int at[4], z = 0; for (int q = 0; q < 4; q++) { at[q] = z; z += P[q]; } int cap[4] = {at[1], at[2], at[3], z}; for (int i = 0; i < m; i++) { int q = (s[i] - 1) / 16; if (q > 3 || at[q] >= cap[q]) return false; int e = at[q]++, b = std::min(s[i] / 4, 2); d.s[e] = s[i]; d.b[e] = b; d.lo[e] = std::max(s[i] - 1 - b, 0); d.c[e] = c[i]; d.fs[e] = (float)s[i]; } for (int e = 0; e < 40; e++) d.iw[e] = 1.0f / (2 * d.b[e] + 1); return true; }
static double g_pull = 0;        // weight of the early pull in the last rank step
static void rankstep(Ptr yio, Ptr nbin, const RankIn& P, Ptr candout) {       // P.gl_A is brought into the order of the step in place
    Buf<int> nb; nb.p = nbin; nb.own = P.own != 0; g_pull = 0; int n = (int)P.n, K_ = (int)P.k, C = (int)P.C; if (C > 192) fail(4, "rank step: too many candidates"); Buf<u32> o = morton(yio, n), inv(n); ITEMS("invert", n, o.p, inv.p, n); Buf<float> y(2 * (size_t)n); ITEMS("take4", 2 * (i64)n, yio, o.p, y.p, 2, n); int L = P.gl_A ? (int)P.gl_L : 0; Buf<float> ly; const Ptr gA = P.gl_A; Buf<int> lmi; double gs[3] = {0, 0, 0}, gw = 0; if (L) { { const int g = std::min(8, L); Buf<float> z((size_t)n * g); for (int l = 0; l < L; l += g) { int q = std::min(g, L - l); Ptr a = gA + (size_t)l * n * 4; ITEMS("gltake", (i64)n * q, a, o.p, z.p, n, q); CU(cuMemcpyDtoDAsync(a, z.p, 4 * (size_t)n * q, R.st)); } } std::vector<int> h(L); Buf<int> l0(L); l0.put(P.gl_lm, L); lmi = Buf<int>(L); ITEMS("take4", L, inv.p, l0.p, lmi.p, 1, L); ly = Buf<float>(2 * L); }        // landmarks and their ranks in the order of the step
    Buf<int> cand((size_t)n * C); { Buf<float> bx(4 * (size_t)cdiv(n, 32)); ROWS("boxes", cdiv(n, 32), y.p, bx.p, n); run(F("mapnn", 128, 0), n, 1, y.p, bx.p, cand.p, n, C); }
    int smax = P.sizes[P.ns - 1], wmax = P.nw ? P.wsizes[P.nw - 1] : 0, KH = P.nw ? (int)P.stride * wmax : smax, mb = (int)P.mb, mbw = (int)P.mbw; const int A[4] = {16, 8, 4, 4}, B_[4] = {16, 8, 8, 8}, W1[4] = {0, 0, 0, 2}, W2[4] = {0, 8, 8, 8}; Disc d, dw; Fn *f1, *f2 = nullptr;
    if (discs(P.sizes, P.coef, (int)P.ns, A, d)) f1 = &F("force_a", 128, 0); else if (discs(P.sizes, P.coef, (int)P.ns, B_, d)) f1 = &F("force_b", 128, 0); else fail(4, "rank step: sizes"); if (P.nw) { if (discs(P.wsizes, P.wcoef, (int)P.nw, W1, dw)) f2 = &F("force_w", 128, 0); else if (discs(P.wsizes, P.wcoef, (int)P.nw, W2, dw)) f2 = &F("force_x", 128, 0); else fail(4, "rank step: wide sizes"); }
    if (candout) CU(cuMemcpyDtoDAsync(candout, cand.p, 4 * (size_t)n * C, R.st)); if (n > 1 << 30) fail(4, "rank step: too many points");
    Buf<int> nT((size_t)n * smax), nW; ITEMS("nbcol", (i64)n * smax, nb.p, o.p, inv.p, nT.p, n, K_, 0, 1, smax); if (P.nw) { nW = Buf<int>((size_t)n * wmax); ITEMS("nbcol", (i64)n * wmax, nb.p, o.p, inv.p, nW.p, n, K_, (int)P.stride - 1, (int)P.stride, wmax); } inv = Buf<u32>();
    Buf<float> Fo(2 * (size_t)n), rm(n), hu, hg; Fo.zero(); if (P.hold > 0) { if (smax < std::min(15, K_)) fail(4, "rank step: hold"); hu = Buf<float>(2 * (size_t)n); hg = Buf<float>(n); ITEMS("rhold", n, y.p, cand.p, nT.p, n, C, K_, (float)P.hold, hu.p, hg.p); }
    ROWS("rmask", (i64)n * cdiv(C, 32), cand.p, nb.p, o.p, n, C, K_, smax, KH); nb = Buf<int>(); Buf<int> ce((size_t)n * mb), cw((size_t)n * std::max(mbw, 1)); const float beta = (float)P.strange;
    double u[2]; run(F("stat2", RT, 0), RG, 1, y.p, R.pinD, n); rsum(F("stat2", RT, 0), n, 2, u); double N2 = 2.0 * n; float unit = (float)(P.cap * std::sqrt((u[1] - u[0] * u[0] / N2) / (N2 - 1))); i64 gf = cdiv(n, 128); int kk = (int)(P.r0 + P.r1) / 2 + 1, KC = (int)std::min<i64>(P.pull_k, smax); float pw = 0;       // kk: points of the disc whose radius is the unit; pw: weight of the pull, set once by the map the step starts from
    for (i64 t = 0; t < P.steps; t++) { bool w = P.nw && t % P.every == 0;
        if (t % P.rerank == 0) { Fn& q = F(w ? "rorder1" : "rorder0", 128, 0); run(q, cdiv(n, 4), 1, y.p, cand.p, ce.p, cw.p, n, C, mb, mbw, (int)P.stride); }
        run(*f1, gf, 1, y.p, ce.p, nT.p, beta, Fo.p, rm.p, n, (int)P.r0, (int)P.r1, smax, mb, (float)P.entropy, (float)P.push, 1.0f, d); if (w) run(*f2, gf, 1, y.p, cw.p, nW.p, beta, Fo.p, rm.p, n, 0, 0, wmax, mbw, 0.0f, (float)P.push, (float)P.every, dw);
        if (KC > 0 && P.pull_w > 0 && t < P.pull_until * P.steps) { if (!t) { double m; run(F("rmisp", RT, 0), RG, 1, y.p, nT.p, rm.p, R.pinD, n, KC, (float)((double)kk / n)); rsum(F("rmisp", RT, 0), n, 1, &m); pw = (float)std::min(P.pull_w, P.pull_c / std::max(m / ((double)n * KC), 1e-6)); g_pull = pw; }
            run(F("rpull", 128, 0), gf, 1, y.p, nT.p, rm.p, Fo.p, n, KC, pw, (float)(P.pull_edge / kk), (float)((double)kk / n)); }
        if (L) { ITEMS("take4", 2 * L, y.p, lmi.p, ly.p, 2, L); if (t % P.gl_every == 0) { double q[3], M = (double)n * L; float mid = (float)gs[0]; run(F("glstat", RT, 0), RG, 1, y.p, ly.p, gA, R.pinD, n, L, mid); rsum(F("glstat", RT, 0), n, 3, q); double nr = std::sqrt(std::max(q[1] - q[0] * q[0] / M, 1e-300)); gs[0] = mid + q[0] / M; gs[1] = 1 / nr; gs[2] = q[2] / nr; if (!t) gw = P.gl_w * n * (double)unit / P.cap; }
            ITEMS("glmove", n, y.p, ly.p, gA, Fo.p, rm.p, hu.p, hg.p, n, L, (float)gw, (float)gs[0], (float)gs[1], (float)gs[2], (float)(P.rate * (1.0 - (double)t / P.steps)), unit); continue; }
        ITEMS("rmove", n, y.p, Fo.p, rm.p, hu.p, hg.p, n, (float)(P.rate * (1.0 - (double)t / P.steps)), unit); }
    ITEMS("put4", 2 * (i64)n, y.p, o.p, yio, 2, n);
}
extern "C" {
int am_sort(Ptr k, Ptr v, int n, int lo, int hi) { return guard([&] { sort32(k, v, n, lo, hi); }); }
int am_hash(Ptr x, int n, int D, Ptr slot, int* info) { return guard([&] { u32 m = 1; while (m < 2u * n) m <<= 1; Buf<unsigned long long> tab(m); Buf<int> rep(m); Buf<u32> c(3); tab.zero(); c.zero(); CU(cuMemsetD32Async(rep.p, 0x7FFFFFFFu, m, R.st)); ROWS("rowhash", n, x, n, D, tab.p, rep.p, slot, m - 1, c.p); ITEMS("rowrep", n, rep.p, slot, n); c.get((u32*)info, 3); }); }
int am_knnd(Ptr x, i64 n, int D, int k, Ptr I, Ptr Q, double* info, int kd, int ki) { return guard([&] { knn(x, n, D, k, 16, I, Q, info, kd, ki); }); }
int am_items(const char* nm, i64 n, void** a) { return guard([&] { R.launch(F(nm, 128, 0), (unsigned)sg(n), 1, a); }); }        // any kernel over items / rows with the caller's arguments
int am_rows(const char* nm, i64 n, void** a) { return guard([&] { R.launch(F(nm, 128, 0), (unsigned)cdiv(n, 4), 1, a); }); }
int am_means(Ptr x, i64 n, int D, float* m) { return guard([&] { col_means(x, n, D, m); }); }
int am_idim(Ptr dist, int n, int Kk, int ms, double* out) { return guard([&] { Buf<float> c(n); ITEMS("colx", n, dist, Kk, ms - 1, c.p, n); Buf<u32> h(65536); std::vector<u32> q(65536); u32 pre = 0; i64 k = (n - 1) / 2; for (int p = 0; p < 2; p++) { h.zero(); ITEMS("hist16", n, c.p, h.p, (i64)n, p, pre); h.get(q.data(), 65536); u32 b = 0; while (k >= q[b]) k -= q[b++]; pre = p ? (pre << 16) | b : b; } float med; memcpy(&med, &pre, 4); med = std::max(med, 1e-12f);
    run(F("idim", RT, 0), RG, 1, dist, Kk, ms, 1e-9f * med, R.pinD, n); double s[3]; rsum(F("idim", RT, 0), n, 3, s); double m = s[1] > 100 ? s[0] / s[1] : s[2] / n; *out = 1.0 / std::max(m, 1e-6); }); }
int am_morton(Ptr y, int n, Ptr o) { return guard([&] { Buf<u32> q = morton(y, n); CU(cuMemcpyDtoDAsync(o, q.p, 4 * (size_t)n, R.st)); }); }
int am_emeans(Ptr x, int n, int D, int k, u32 seed, u32 stream, Ptr c, Ptr lab, Ptr cnt) { return guard([&] { emeans(x, n, D, k, seed, stream, c, lab, cnt); }); }
int am_geodesic(Ptr dc, int k, int kg, Ptr out, int* bad) { return guard([&] { *bad = geodesic(dc, k, kg, out); }); }
int am_graph(Ptr idx, Ptr w, Ptr order, int n, int k, int ki, int kw, int own, Ptr* rp, Ptr* col, Ptr* ew, i64* ne) { return guard([&] { *ne = graph(idx, w, order, n, k, ki, kw, own, rp, col, ew); }); }
int am_gemm(Ptr A, Ptr ia, Ptr mu, i64 sa, int ma, Ptr B, i64 sb, int mb, int D, Ptr out, i64 ldo) { return guard([&] { gemm(A, ia, mu, sa, ma, B, sb, mb, D, out, ldo); }); }
int am_covar(Ptr x, Ptr mu, int n, int D, double* out) { return guard([&] { Buf<double> C((size_t)D * D); C.zero(); int T = (int)cdiv(D, 64), t = T * (T + 1) / 2, sl = std::max(1, std::min((int)cdiv(n, 256), (int)cdiv(1024, t))); run(F("covar", 256, 0), t, sl, x, mu, n, D, C.p, T); C.get(out, C.n); }); }
int am_smacof(Ptr d, const float* m, int k, float* y, int iters, double dmean) { return guard([&] { smacof(d, m, k, y, iters, dmean); }); }
int am_fit2(Ptr d, const float* m, const float* y, int k, double* out) { return guard([&] { Buf<float> mb(k), yb(2 * k); mb.put(m, k); yb.put(y, 2 * k); run(F("fit2", RT, 0), RG, 1, d, yb.p, mb.p, k, R.pinD); rsum(F("fit2", RT, 0), k, 6, out); }); }
int am_mds(Ptr d, int k, Ptr b, Ptr b2, Ptr b8, double* tr) { return guard([&] {        // _leading_mds: b (over its trace), b^2, b^8, the powers over their traces
    Buf<double> r(k); Buf<float> rf(k), t(1); ROWS("rowsq", k, d, k, r.p); std::vector<double> h(k); r.get(h.data(), k); double m = 0; std::vector<float> f(k); for (int i = 0; i < k; i++) { h[i] /= k; f[i] = (float)h[i]; m += h[i]; } m /= k; double T = 0; for (int i = 0; i < k; i++) T += std::fabs(-0.5 * (m - 2 * h[i])); T = std::max(T, 1e-30); *tr = T; rf.put(f.data(), k); i64 q = (i64)k * k; ITEMS("dcent", q, d, k, rf.p, (float)m, (float)T, b);
    Buf<float> b4(q); auto sq = [&](Ptr a, Ptr o) { gemm(a, 0, 0, k, k, a, k, k, k, o, k); run(F("dtrace", 256, 0), 1, 1, o, k, t.p); ITEMS("dscale", q, o, q, t.p); }; sq(b, b2); sq(b2, b4); gemm(b4, 0, 0, k, k, b4, k, k, k, b8, k); }); }
int am_offsets(Ptr x, int n, int D, Ptr c, const float* cy, Ptr dc, int k, int m, Ptr as, Ptr y) { return guard([&] { Buf<float> cb(2 * k), A((size_t)2 * k * D); cb.put(cy, 2 * k); run(F("loffA", 128, 0), k, 1, c, cb.p, dc, k, D, m, A.p); ROWS("loffy", n, x, c, cb.p, as, A.p, y, n, D); }); }
int am_pool(Ptr c, const float* w, Ptr as, int n, int k, int D, int J, int Kp, const int* kls, const int* init, int iters, Ptr lab, Ptr perm, Ptr T, int* starts, int* cnt, float* npv, float* nbv) { return guard([&] { pool(c, w, as, n, k, D, J, Kp, kls, init, iters, lab, perm, T, starts, cnt, npv, nbv); }); }
int am_wpolish(Ptr x, Ptr mu, Ptr s2, Ptr y, const PolishIn* p, Ptr at) { return guard([&] { wpolish(x, mu, s2, y, *p, at); }); }
int am_kd(Ptr y, int n, int lev, double a, Ptr o) { return guard([&] { Buf<u32> q = kd_order(y, n, lev, (float)std::cos(a), (float)std::sin(a)); CU(cuMemcpyDtoDAsync(o, q.p, 4 * (size_t)n, R.st)); }); }
int am_rank(Ptr y, Ptr nb, const RankIn* p, Ptr cand) { return guard([&] { rankstep(y, nb, *p, cand); }); }
int am_pull(double* w) { *w = g_pull; return 0; }
int am_blocks(const char* nm, i64 n, void** a) { return guard([&] { R.launch(F(nm, 128, 0), (unsigned)n, 1, a); }); }        // one block per row
int am_glranks(Ptr x, Ptr map, int n, int D, const int* lm, int L, Ptr A) { return guard([&] { glranks(x, map, n, D, lm, L, A); }); }
int am_force(Ptr y, Ptr ce, Ptr nb, double beta, Ptr Fo, Ptr rm, int n, int r0, int r1, int smax, int mb, double ent, double push, double mult, const int* sz, const float* co, int ns, int wide) { return guard([&] {        // one force evaluation, for the checks
    const int A[4] = {16, 8, 4, 4}, B_[4] = {16, 8, 8, 8}, W1[4] = {0, 0, 0, 2}, W2[4] = {0, 8, 8, 8}; Disc d; const char* f; if (wide) f = discs(sz, co, ns, W1, d) ? "force_w" : (discs(sz, co, ns, W2, d), "force_x"); else f = discs(sz, co, ns, A, d) ? "force_a" : (discs(sz, co, ns, B_, d), "force_b");
    run(F(f, 128, 0), cdiv(n, 128), 1, y, ce, nb, (float)beta, Fo, rm, n, r0, r1, smax, mb, (float)ent, (float)push, (float)mult, d); }); }
int am_sync() { return guard([&] { R.sync(); }); }
int am_zero(Ptr p, i64 n) { return guard([&] { CU(cuMemsetD8Async(p, 0, (size_t)n, R.st)); }); }
int am_copy(Ptr a, Ptr b, i64 n) { return guard([&] { CU(cuMemcpyDtoDAsync(a, b, (size_t)n, R.st)); }); }
// the m leading eigenvectors (rows of Z, not yet orthogonal among close eigenvalues) and eigenvalues of a symmetric matrix; C: its upper triangle, destroyed
int am_eigtop(Ptr C, int D, int m, double* w, double* Z) { return guard([&] { if (D < 3 || m > D) fail(4, "am_eigtop: size"); ITEMS("symfill", (i64)D * D, C, D); i64 q = (i64)D * D; Buf<double> V(q), W(D), Pv(D), d(D), e(D), bt(D); Fn &f1 = F("tr_one", 256, 0), &f2 = F("tr_mat", 128, 0);
    for (int k = 0; k < D; k++) { run(f1, 1, 1, C, V.p, W.p, Pv.p, d.p, e.p, bt.p, D, k); if (k + 1 < D) run(f2, cdiv(D - 1 - k, 4), 1, C, V.p, W.p, Pv.p, bt.p, D, k); }
    std::vector<double> a(D), b(D); d.get(a.data(), D); e.get(b.data(), D); double lo = INFINITY, hi = -INFINITY; for (int i = 0; i < D; i++) { double r = (i ? std::fabs(b[i - 1]) : 0) + (i + 1 < D ? std::fabs(b[i]) : 0); lo = std::min(lo, a[i] - r); hi = std::max(hi, a[i] + r); } double g = (hi - lo) * 1e-12 + 1e-300; lo -= g; hi += g;
    Buf<double> wb(m), Zb((size_t)m * D); { Buf<double> U(4 * (size_t)D * m); run(F("tr_vec", 128, 0), cdiv(m, 4), 1, d.p, e.p, lo, hi, wb.p, Zb.p, U.p, D, m, 12345u); } run(F("tr_back", 256, 0), m, 1, V.p, bt.p, Zb.p, D, m); wb.get(w, m); Zb.get(Z, (size_t)m * D); }); }
int am_covard(Ptr x, Ptr mu, int n, int D, Ptr C) { return guard([&] { CU(cuMemsetD8Async(C, 0, 8 * (size_t)D * D, R.st)); int T = (int)cdiv(D, 64), t = T * (T + 1) / 2, sl = std::max(1, std::min((int)cdiv(n, 256), (int)cdiv(1024, t))); run(F("covar", 256, 0), t, sl, x, mu, n, D, C, T); }); }
int am_absmax(Ptr x, i64 n, u32* bits) { return guard([&] { run(F("absmax", RT, 0), RG, 1, x, R.pinD, n); R.sync(); const double* h = (const double*)R.pin; double m = 0; for (int w = 0; w < RW_; w++) m = std::max(m, h[w]); *bits = (u32)m; }); }
int am_free_all() { return guard([&] { R.trim(); }); }
}
