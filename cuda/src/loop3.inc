// Host side of the 3-D main loop and the 3-D pieces of the start layout. Uses LoopIn (dev = 1) of the 2-D loop; no long-range pull, no teleport, no polish or rank step in 3-D, as in the reference.
struct Pl3 { float l0, l1, l2, inv, G, r0sq, idr; int M; float ks[27]; };       // as in loop3.cuh
static const int LADDER3[] = {48, 64, 96, 128, 192, 256, 384};
struct Rep3 {        // the repulsion alone: also used by the checks
    int n, N = 0, M = 0, grown = 0, np = 0; bool exact, split = false; double h = -1; Pl3 P; Buf<float4_> phi, ys, nf; Buf<float> grid, F_, tw, K12; Buf<u32> cnt, start, part; int max_n; double cell, a0, a1; std::map<std::string, Fn*> fc;
    struct Fk { Fn *zf, *yf, *xc, *yi, *zi, *kx; } fk;
    Rep3(int n_, bool ex, int mx, double cell_, double s0, double s1) : n(n_), exact(ex), max_n(mx), cell(cell_), a0(s0), a1(s1) { if (exact) np = (int)cdiv(n, 256) * 256; else { ys = Buf<float4_>(n); } }
    void plan(const double* lo, double ext) {       // FFTRepulsionQuad3D.grid: a grid never gets smaller; spacings on a geometric ladder
        int need = 2 * (std::min(max_n / 2 - 3, std::max(16, (int)(ext / cell) + 2)) + 3), N_ = LADDER3[6]; for (int v : LADDER3) if (v >= need) { N_ = v; break; } N_ = std::max(std::min(N_, max_n), grown); grown = N_; int G = N_ / 2 - 2; double hn = ext / (G - 3), h_ = 1e-4 * std::pow(1.05, (int)std::ceil(std::log(hn / 1e-4) / std::log(1.05)));
        if (N_ != N) { N = N_; M = N / 2; size_t FC = M + 1, m3 = (size_t)M * M * M; phi = Buf<float4_>(); grid = Buf<float>(); F_ = Buf<float>(); K12 = Buf<float>(); cnt = Buf<u32>(); start = Buf<u32>(); phi = Buf<float4_>(m3); grid = Buf<float>(m3); F_ = Buf<float>(2 * 3 * (size_t)M * N * FC); K12 = Buf<float>(2 * FC * FC * FC); cnt = Buf<u32>(m3 + 1); cnt.zero(); start = Buf<u32>(m3 + 1); part = Buf<u32>(cdiv(m3 + 1, 4096) + 1);
            tw = Buf<float>(2 * N); std::vector<float> t(2 * N); for (int k = 0; k < N; k++) { double w = -2 * M_PI * k / N; t[2 * k] = (float)std::cos(w); t[2 * k + 1] = (float)std::sin(w); } tw.put(t.data(), 2 * N); R.sync(); h = -1;
            char b[32]; auto q = [&](const char* s) { snprintf(b, 32, "%s_%d", s, N); return &F(b, 256, 0); }; fk = {q("zf3"), q("yf3"), q("xc3"), q("yi3"), q("zi3"), q("kax3")}; }
        split = a1 > 0 && h_ > 1.06 * cell; if (split && !nf.p) nf = Buf<float4_>(n); P.M = M; P.G = (float)G; P.inv = (float)(1.0 / h_); P.l0 = (float)(lo[0] - h_); P.l1 = (float)(lo[1] - h_); P.l2 = (float)(lo[2] - h_); double r0 = split ? a0 * h_ : 0, r1 = split ? a1 * h_ : 0; P.r0sq = (float)(r0 * r0); P.idr = split ? (float)(1.0 / (r1 * r1 - r0 * r0)) : 0;
        if (h_ != h) { h = h_; for (int e = 0; e < 27; e++) { int x = e / 9, y = e / 3 % 3, z = e % 3; double r2 = (x * x + y * y + z * z) * h * h, S = 1; if (split) { double t = std::min(1.0, std::max(0.0, (r2 - r0 * r0) / (r1 * r1 - r0 * r0))); S = t * t * t * (t * (6 * t - 15) + 10); } P.ks[e] = (float)(S / (1 + r2)); }
            int FC = M + 1, C = N <= 256 ? 8 : 4; ITEMS("kimg3", (i64)FC * FC * FC, K12.p, FC, h, r0, r1); for (int ax = 2; ax >= 0; ax--) run(*fk.kx, cdiv(FC, C), FC, K12.p, tw.p, ax); }
    }
    void go(Ptr y4, Ptr out, Ptr Z) {        // adds to Z; out [n] float4: sum over j of k^2 (y_i - y_j)
        if (exact) { run(F("exact3", 256, 0), cdiv(n, 256), 1, y4, out, Z, n, np); return; }
        int m3 = M * M * M, C = N <= 256 ? 8 : 4, FC = M + 1; ITEMS("c3count", n, y4, cnt.p, n, P); i64 nb = cdiv(m3 + 1, 4096); run(F("scan3a", 256, 0), nb, 1, cnt.p, part.p, m3 + 1); run(F("xscan", 256, 0), 1, 1, part.p, (int)nb); run(F("scan3b", 256, 0), nb, 1, cnt.p, part.p, start.p, m3 + 1); ITEMS("c3place", n, y4, cnt.p, start.p, ys.p, n, P);
        if (split) run(F("near3", 128, 0), cdiv(n, 128), 1, ys.p, start.p, nf.p, Z, n, P);
        grid.zero(); run(F("spread3", 256, 0), cdiv(n, 256), 1, ys.p, grid.p, Z, n, P); run(*fk.zf, cdiv(M * M / 2, C), 1, grid.p, F_.p, tw.p); run(*fk.yf, cdiv(FC, C), M, F_.p, tw.p); run(*fk.xc, cdiv(FC, N <= 192 ? 8 : 4), N, F_.p, K12.p, Z, tw.p, (float)(1.0 / ((double)N * N * N))); run(*fk.yi, cdiv(FC, C), 3 * M, F_.p, tw.p); run(*fk.zi, cdiv(M * M + M * M / 2, C), 1, F_.p, phi.p, tw.p);
        run(F("interp3", 256, 0), cdiv(n, 256), 1, ys.p, phi.p, split ? nf.p : (Ptr)0, out, n, P);
    }
};
static void read_box3(const float* f, double* v) { float m[6]; for (float& a : m) a = INFINITY; for (int w = 0; w < RW_; w++) for (int c = 0; c < 6; c++) m[c] = std::min(m[c], f[6 * w + c]); for (int c = 0; c < 3; c++) { v[c] = m[c]; v[3 + c] = -(double)m[3 + c]; } }
struct Loop3 {
    const LoopIn& P; int n, CB, age; float sc; bool has_lut = false, planned = false, pend = false; int kbuf = 0; u32 draw = 0; CUevent ev[2] = {nullptr, nullptr}; float lut_lo = 0, lut_inv = 0;
    Buf<float4_> y; Buf<float> upd, gains, a, Z, row, T, gl, gc, A, B, cnt, g2, csum, tab, npv, nbv, lut; Buf<float4_> rout; Buf<i64> it, pts, lm; Buf<double> ysum, sums; Buf<int> starts, pcnt, kls; std::unique_ptr<Rep3> rep;
    // P.ew is not used: the edges are packed before (am_pack3: P.col holds the packed words), sc = the largest weight
    Loop3(const LoopIn& p, float sc_, int CB_, const double* rp) : P(p), n((int)p.n), CB(CB_), sc(sc_) {
        if (P.L > 64) fail(4, "more than 64 landmarks"); std::vector<float> yh(3 * (size_t)n); R.sync(); CU(cuMemcpyDtoH(yh.data(), (Ptr)P.y0, 12 * (size_t)n)); double m0 = 0, v0 = 0; for (int i = 0; i < n; i++) m0 += yh[3 * (size_t)i]; m0 /= n; for (int i = 0; i < n; i++) { double d = yh[3 * (size_t)i] - m0; v0 += d * d; } float s = 1e-2f / (float)std::sqrt(v0 / (n - 1)); yh = {};
        bool ex = rp[0] != 0; size_t np = ex ? cdiv(n, 256) * 256 : n; y = Buf<float4_>(np); if (ex) { float f = 1e15f; u32 b; memcpy(&b, &f, 4); CU(cuMemsetD32Async(y.p, b, 4 * np, R.st)); } ITEMS("y3to4", n, P.y0, y.p, s, n); rep.reset(new Rep3(n, ex, (int)rp[1], rp[2], rp[3], rp[4])); rout = Buf<float4_>(n);
        upd = Buf<float>(3 * (size_t)n); upd.zero(); gains = Buf<float>(3 * (size_t)n); one(gains); a = Buf<float>(3 * (size_t)cdiv(n, 4) * 4); Z = Buf<float>(1); Z.zero(); row = Buf<float>(16); it = Buf<i64>(1); ysum = Buf<double>(4); ysum.zero(); sums = Buf<double>(5); sums.zero(); T = Buf<float>((P.total + 1) * 16); T.put(P.T, (P.total + 1) * 16);
        gl = Buf<float>(3 * (size_t)n); gc = Buf<float>(3 * P.kc); gl.zero(); gc.zero(); pts = Buf<i64>(P.m); lm = Buf<i64>(P.L); A = Buf<float>(P.m * P.L); B = Buf<float>(P.m * P.L); cnt = Buf<float>(P.ngroup * P.kc); cnt.put(P.cnt, P.ngroup * P.kc);
        if (P.J) { i64 J = P.J, K_ = P.Kp; starts = Buf<int>(J * K_); starts.put(P.starts, J * K_); pcnt = Buf<int>(J * K_); pcnt.put(P.pcnt, J * K_); kls = Buf<int>(J); kls.put(P.kls, J); npv = Buf<float>(J); npv.put(P.npv, J); nbv = Buf<float>(J); nbv.put(P.nbv, J); g2 = Buf<float>(4 * K_); csum = Buf<float>(4); tab = Buf<float>(4 * K_); }
        CU(cuEventCreate(ev, 0)); CU(cuEventCreate(ev + 1, 0)); age = (int)P.reuse; R.sync();
    }
    ~Loop3() { for (CUevent e : ev) if (e) D_.cuEventDestroy(e); }
    void one(Buf<float>& b) { CU(cuMemsetD32Async(b.p, 0x3F800000u, b.n, R.st)); }
    void box(int s) { run(F("minmax3", RT, 0), RG, 1, y.p, R.pinD + (R.PIN / 4) * (1 + s), n); }
    const float* boxp(int s) { return (const float*)(R.pin + (R.PIN / 4) * (1 + s)); }
    void replan(bool async) {       // the box of the map with a margin; once the map has settled the one before, so that the host need not wait
        double v[6]; if (!async) { box(0); R.sync(); read_box3(boxp(0), v); pend = false; kbuf = 0; } else { int k = kbuf, old = 1 - k; box(k); CU(cuEventRecord(ev[k], R.st)); if (!pend) { old = k; pend = true; } CU(cuEventSynchronize(ev[old])); read_box3(boxp(old), v); kbuf = 1 - k; }
        double e = std::max(std::max(v[3] - v[0], v[4] - v[1]), v[5] - v[2]) + 1e-6, pad = P.margin * e, lo[3] = {v[0] - pad, v[1] - pad, v[2] - pad}; if (!(e < 1e30)) fail(4, "the map is not finite"); rep->plan(lo, e + 2 * pad); planned = true;
    }
    float kth(Ptr v, i64 nv, i64 k) { Buf<u32> h(65536); std::vector<u32> c(65536); u32 pre = 0; Fn& f = F("hist16", 128, 0); i64 g = std::min<i64>(cdiv(nv, 128), 1024); for (int p = 0; p < 2; p++) { h.zero(); run(f, g, 1, v, h.p, nv, p, pre); h.get(c.data(), 65536); u32 b = 0; while (k >= c[b]) k -= c[b++]; pre = p ? (pre << 16) | b : b; } float r; memcpy(&r, &pre, 4); return r; }
    void draw_sample() { u32 s = (u32)P.seed; run(F("randint", 128, 0), cdiv(cdiv(P.m, 2), 128), 1, pts.p, (int)P.m, n, s, 0u, draw); run(F("randint", 128, 0), 1, 1, lm.p, (int)P.L, n, s, 1u, draw); draw++; }
    void pairs(bool rank) { bool g = P.geo_w > 0; Fn& f = F(g ? (rank ? "pairs3_11" : "pairs3_10") : rank ? "pairs3_01" : "pairs3_00", 256, 32); Ptr as = (Ptr)(g ? P.geo_assign : P.asg); run(f, cdiv(P.m, 32), 1, y.p, (Ptr)P.x, pts.p, lm.p, as, g ? (Ptr)P.G : y.p, A.p, B.p, sums.p, (int)P.m, (int)P.D, (int)(g ? P.geo_k : P.kc), (float)P.geo_w, rank ? lut.p : y.p, rank ? lut_lo : 0.0f, rank ? lut_inv : 0.0f, (int)P.L); }
    void ggrad() { run(F("ggrad3", 128, 32), cdiv(P.m, 32), 1, y.p, pts.p, lm.p, (Ptr)P.asg, row.p, A.p, B.p, sums.p, gl.p, gc.p, (int)P.m, (float)(P.m * P.L), n, (int)P.L); }
    void build_lut() {      // Loop::build_lut
        const int NL = 16385; draw_sample(); sums.zero(); pairs(false); i64 nb = P.m * P.L; float lo = kth(B.p, nb, 0), hi = kth(B.p, nb, (i64)(0.9999 * (nb - 1))); double inv = hi > lo ? (NL - 1) / ((double)hi - (double)lo) : 0.0; std::vector<float> g(NL), l(NL); float w = (float)((double)hi - (double)lo);
        for (int j = 0; j < NL; j++) g[j] = lo + w * (float)j / (float)(NL - 1); Buf<float> gb(NL); gb.put(g.data(), NL); Buf<u32> h(NL + 1); h.zero(); run(F("lutcnt", 128, 0), 1024, 1, B.p, nb, gb.p, NL, lo, (float)inv, h.p); std::vector<u32> c(NL); h.get(c.data(), NL); i64 s = 0; for (int j = 0; j < NL; j++) { s += c[j]; l[j] = (float)((double)s / nb); }
        lut = Buf<float>(NL); lut.put(l.data(), NL); lut_lo = lo; lut_inv = (float)inv; has_lut = true; run(F("lutapply", RT, 0), RG, 1, A.p, B.p, nb, lut.p, NL, lut_lo, lut_inv, R.pinD); double q[5]; rsum(F("lutapply", RT, 0), nb, 5, q); sums.put(q, 5); ggrad(); R.sync(); age = (int)P.reuse;
    }
    void go(double* info, float* snap, const i64* at, int ns) {
        const int L = (int)P.L, kc = (int)P.kc, Kc = (int)P.Kp; i64 t0 = 0; it.put(&t0, 1); row.put(P.T, 16); R.sync(); int k = 0;
        for (i64 t = 0; t < P.total; t++) {
            if (P.restart && t == P.early) { upd.zero(); one(gains); }
            if (!rep->exact && (!planned || t < P.early + 10 || t % 5 == 0)) replan(t >= P.early + 60 && planned);
            bool need = P.flags[2 * t], cl = P.flags[2 * t + 1]; int kind = 0; if (need && !has_lut) build_lut(); else if (need) { kind = age >= P.reuse ? 1 : 2; age = kind == 1 ? 1 : age + 1; }
            run(F("attr3", 128, 4), cdiv(n, 4), 1, (Ptr)P.rowptr, (Ptr)P.col, y.p, a.p, sc, CB); rep->go(y.p, rout.p, Z.p);
            if (kind == 1) { draw_sample(); sums.zero(); pairs(true); } else if (kind == 2) run(F("greuse3", 128, 32), cdiv(P.m, 32), 1, y.p, pts.p, lm.p, A.p, B.p, sums.p, (int)P.m, L); if (kind) ggrad();
            if (cl) { run(F("cmeans3", 128, 1), Kc, 1, y.p, row.p, (Ptr)P.perm, starts.p, pcnt.p, kls.p, g2.p, csum.p, n, Kc); run(F("cmom3", 128, 1), Kc, 1, row.p, g2.p, pcnt.p, (Ptr)P.bcm, kls.p, csum.p, Kc); run(F("cgrad3", 128, 1), Kc, 1, row.p, g2.p, pcnt.p, (Ptr)P.bcm, kls.p, npv.p, nbv.p, csum.p, tab.p, Kc); }
            run(F(!need ? "step3_00" : cl ? "step3_11" : "step3_10", 256, 256), cdiv(n, 256), 1, y.p, upd.p, gains.p, a.p, rout.p, Z.p, gl.p, gc.p, cnt.p, (Ptr)P.asg, row.p, cl ? (Ptr)P.lab : (Ptr)P.asg, cl ? tab.p : y.p, ysum.p, n, kc);
            run(F("post3a", 256, 256), cdiv(std::max(n, kc), 256), 1, y.p, ysum.p, gl.p, gc.p, n, kc, (int)need); run(F("post3b", 128, 0), 1, 1, ysum.p, T.p, it.p, row.p, sums.p, Z.p, n);
            if (snap && k < ns && at[k] == t) y.get((float4_*)snap + (size_t)n * k++, n);
        }
        ITEMS("y4to3", n, y.p, (Ptr)P.out, (Ptr)0, n); R.sync(); if (info) { info[0] = 0; info[1] = rep->N; info[2] = rep->h; info[3] = rep->split; }
    }
};
extern "C" {
// edge weights and neighbours, in place -> packed words in col (ew is free afterwards)
int am_pack3(Ptr ew, Ptr col, i64 ne, int n, float* sc, int* cb) { return guard([&] { run(F("summax", RT, 0), RG, 1, ew, R.pinD, (i64)ne); R.sync(); double s = 0, mx = 0; const double* h = (const double*)R.pin; for (int w = 0; w < RW_; w++) { s += h[2 * w]; mx = std::max(mx, h[2 * w + 1]); } float norm = (float)s; *sc = (float)mx / norm; int CB = 12; while ((1ll << CB) < n) CB++; *cb = CB; run(F("pack", 128, 0), std::min<i64>(cdiv(ne, 128), 65535), 1, ew, col, ew, col, ne, norm, *sc, CB); }); }
int am_loop3(const LoopIn* p, float sc, int CB, const double* rep, double* info, float* snap, const i64* at, int ns) { return guard([&] { double t = now(); Loop3 l(*p, sc, CB, rep); l.go(info, snap, at, ns); if (info) info[4] = now() - t; }); }
// one evaluation of the repulsion on a map y [n, 3] of the host: out [n, 4], Z; box as the loop plans it. us: time of each repetition, microseconds
int am_rep3(const float* yh, int n, const double* rp, double margin, float* out, double* Zo, int reps, double* us, double* info) { return guard([&] { Buf<float> y3(3 * (size_t)n), Z(1); y3.put(yh, 3 * (size_t)n); bool ex = rp[0] != 0; size_t np = cdiv(n, 256) * 256; Buf<float4_> y(np), o(n); float f = 1e15f; u32 b; memcpy(&b, &f, 4); CU(cuMemsetD32Async(y.p, b, 4 * np, R.st)); ITEMS("y3to4", n, y3.p, y.p, 1.0f, n); Rep3 r(n, ex, (int)rp[1], rp[2], rp[3], rp[4]);
    if (!ex) { run(F("minmax3", RT, 0), RG, 1, y.p, R.pinD, n); R.sync(); double v[6]; read_box3((const float*)R.pin, v); double e = std::max(std::max(v[3] - v[0], v[4] - v[1]), v[5] - v[2]) + 1e-6, lo[3] = {v[0] - margin * e, v[1] - margin * e, v[2] - margin * e}; r.plan(lo, e * (1 + 2 * margin)); }
    for (int q = 0; q < reps; q++) { Z.zero(); R.sync(); double t = now(); r.go(y.p, o.p, Z.p); R.sync(); if (us) us[q] = 1e6 * (now() - t); } float z; Z.get(&z, 1); *Zo = z; o.get((float4_*)out, n); if (info) { info[0] = r.N; info[1] = r.h; info[2] = r.split; } }); }
int am_smacof3(Ptr d, const float* m, int k, float* y, int iters, double dmean) { return guard([&] { double M = 0; for (int i = 0; i < k; i++) M += m[i]; Buf<float> mb(k), wd((size_t)k * k), a(3 * k), b(3 * k); mb.put(m, k); a.put(y, 3 * k); ITEMS("mkwd", (i64)k * k, d, mb.p, (float)M, k, wd.p); float fl = (float)(1e-6 * dmean); for (int t = 0; t < iters; t++) { run(F("smacof3", 256, 0), cdiv(k, 8), 1, a.p, wd.p, b.p, k, fl); std::swap(a, b); }
    a.get(y, 3 * k); for (int q = 0; q < 3; q++) { double s = 0, c = 0; for (int i = 0; i < k; i++) if (m[i] > 0) { s += y[3 * i + q]; c++; } for (int i = 0; i < k; i++) y[3 * i + q] = m[i] > 0 ? (float)(y[3 * i + q] - s / c) : 0; } }); }
int am_offsets3(Ptr x, int n, int D, Ptr c, const float* cy, Ptr dc, int k, int m, Ptr as, Ptr y) { return guard([&] { Buf<float> cb(3 * k), A((size_t)3 * k * D); cb.put(cy, 3 * k); run(F("loffA3", 128, 0), k, 1, c, cb.p, dc, k, D, m, A.p); ROWS("loffy3", n, x, c, cb.p, as, A.p, y, n, D); R.sync(); }); }
int am_morton3(Ptr y, int n, Ptr o) { return guard([&] { Buf<float4_> t(n); ITEMS("y3to4", n, y, t.p, 1.0f, n); run(F("minmax3", RT, 0), RG, 1, t.p, R.pinD, n); R.sync(); double v[6]; read_box3((const float*)R.pin, v); float e = (float)std::max(std::max(v[3] - v[0], v[4] - v[1]), std::max(v[5] - v[2], 1e-30)); Buf<u32> k(n); ITEMS("mkey3", n, y, k.p, o, (float)v[0], (float)v[1], (float)v[2], e, n); sort32(k, o, n, 0, 32); }); }
}
