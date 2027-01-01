// The neighbour search and the main loop on the runtime of rt.h. "The reference" in these files: the PyTorch / Triton engine of the package (_gpu*.py), whose results they reproduce.
#include "rt.h"
#include <algorithm>
#include <memory>
#include <cmath>
#include <mutex>
static std::string g_err; static std::mutex g_mu; static std::map<std::string, Fn> g_tri;      // g_tri: kernels compiled by Triton that replace the library's own (measurement only)
struct Ctx { std::lock_guard<std::mutex> l; Ctx() : l(g_mu) { bool was = R.up; R.start(); if (was) CU(cuCtxPushCurrent(R.ctx)); } ~Ctx() { CUcontext c; D_.cuCtxPopCurrent(&c); } };
template <class F> static int guard(F f) { try { Ctx c; f(); return 0; } catch (const Err& e) { g_err = e.what(); return e.code; } catch (const std::exception& e) { g_err = e.what(); return 4; } }
static Fn& F(const char* nm, int threads, int items) { auto t = g_tri.find(nm); if (t != g_tri.end()) return t->second; Fn& f = R.fn(nm); f.nm = R.fns.find(nm)->first.c_str(); f.threads = threads; f.items = items; return f; }
static float fdiv_(double a, double b) { return (float)(a / b); }

// a warp's partial results in pinned memory
static const int RG = 64, RT = 128, RW_ = RG * RT / 32;
static void rsum(Fn& f, i64 n, int cols, double* out) { R.sync(); const double* h = (const double*)R.pin; for (int c = 0; c < cols; c++) { out[c] = 0; for (int w = 0; w < RW_; w++) out[c] += h[w * cols + c]; } }

// ------------------------------------------------------------------------------------------------------------------ neighbour search
static void col_means(Ptr X, i64 n, int D, float* m) { int g = (int)std::min<i64>(64, n); if ((size_t)g * D * 8 > R.PIN) fail(4, "too many columns"); run(F("colsum", 128, 0), g, 1, X, R.pinD, (int)n, D); R.sync(); const double* h = (const double*)R.pin; for (int d = 0; d < D; d++) { double s = 0; for (int q = 0; q < g; q++) s += h[q * D + d]; m[d] = (float)(s / n); } }
static i64 KORD = 20000; static int KTALL = 1;
static void sort32(Ptr k, Ptr v, int n, int lo, int hi); static void gemm(Ptr A, Ptr ia, Ptr mu, i64 sa, int ma, Ptr B, i64 sb, int mb, int D, Ptr out, i64 ldo);
// an order of the points in which near ones tend to be neighbours: by the nearest of 512 sample points, the samples along a greedy chain. It decides only where the half precision copy keeps a point, hence how much of the second product can be left out
static Buf<u32> near_order(Buf<float>& xp, const float* nr, int n, int DP) {
    const int Kc = 512, AB = 16384; std::vector<u32> sel(Kc), rk(Kc); std::vector<float> c2(Kc), g((size_t)Kc * Kc); for (int i = 0; i < Kc; i++) { sel[i] = (u32)((i64)i * n / Kc); c2[i] = nr[sel[i]]; } Buf<u32> sb(Kc), rb(Kc); Buf<float> C((size_t)Kc * DP), cb(Kc), G((size_t)std::min(n, AB) * Kc); sb.put(sel.data(), Kc); cb.put(c2.data(), Kc);
    run(F("take4", 128, 0), cdiv((i64)Kc * DP, 128), 1, xp.p, sb.p, C.p, DP, Kc); gemm(C, 0, 0, DP, Kc, C, DP, Kc, DP, G, Kc); G.get(g.data(), g.size()); std::vector<char> u(Kc, 0); int at = 0; for (int q = 0; q < Kc; q++) { rk[at] = q; u[at] = 1; int b = -1; float bv = INFINITY; for (int j = 0; j < Kc; j++) if (!u[j]) { float v = c2[j] - 2 * g[(size_t)at * Kc + j]; if (v < bv || b < 0) { bv = v; b = j; } } if (b < 0) break; at = b; } rb.put(rk.data(), Kc);
    Buf<u32> key(n), val(n); for (int s = 0; s < n; s += AB) { int m = std::min(AB, n - s); gemm(xp.at((i64)s * DP), 0, 0, DP, m, C, DP, Kc, DP, G, Kc); run(F("kkey", 128, 0), cdiv(m, 4), 1, G.p, cb.p, rb.p, key.p, val.p, m, Kc, s); } sort32(key, val, n, 0, 16); return val;
}
static void knn(Ptr X, i64 n, int D, int k, int extra, Ptr I, Ptr Q, double* info, int kd = 0, int ki = 0) {       // Q: the first kd distances, I: the first ki indices (0: all k)
    if (ki <= 0 || ki > k) ki = k;    if (kd <= 0 || kd > k) kd = k;
    if (k > n - 1 || k > 1000) fail(4, "k = %d is out of range", k);
    int DP = (int)cdiv(D, 16) * 16, kc = (int)std::min<i64>(n - 1, k + extra); Buf<float> mu(D), xp(n * DP), nr(n), hs(n);
    { std::vector<float> m(D); col_means(X, n, D, m.data()); mu.put(m.data(), D); }
    run(F("kprep", 128, 0), cdiv(n, 4), 1, X, mu.p, xp.p, nr.p, (int)n, D, DP);
    std::vector<float> r(n); nr.get(r.data(), n); std::vector<float> r0_ = r; float mx = 0; for (float v : r) mx = std::max(mx, v); std::nth_element(r.begin(), r.begin() + (n - 1) / 2, r.end()); float scale = std::sqrt(mx), med = std::sqrt(r[(n - 1) / 2]);
    if (scale == 0) fail(4, "all rows are identical"); bool fl32 = scale > 1e3f * med; if (fl32) scale = med > 0 ? med : scale;      // too wide for half precision: float32, in units of the median norm
    Buf<unsigned short> xh(n * DP * (fl32 ? 2 : 1)); Buf<u32> ord; if (n >= KORD) ord = near_order(xp, r0_.data(), (int)n, DP); run(F(fl32 ? "kscale" : "khalf", 128, 0), cdiv(n, 4), 1, xp.p, xh.p, hs.p, (int)n, DP, scale, ord.p);
    int b = n < 32 * (i64)kc ? 2 : 8, NB = (int)cdiv(n, b), CAP = 2048, m0 = (int)std::min<i64>(n, n <= 200000 ? 4096 : std::max<i64>(4096 * (i64)200000 / n / 256 * 256, 256)); Buf<unsigned short> M((size_t)m0 * NB); Buf<float> T(m0); Buf<int> cnt(m0), L((size_t)m0 * CAP); std::vector<int> over, c0(m0); i64 tot = 0;
    bool tall = fl32 || (b == 8 && KTALL); Fn &fm = F(fl32 ? (b == 2 ? "kmaxf2" : "kmaxf8") : b == 2 ? "kmax2" : tall ? "kmax8t" : "kmax8", 256, 0), &ft = F("kthr", 128, 0), &fl = F(fl32 ? "klistf" : tall ? "klistt" : "klist", 256, 0), &fr = F("krank", 256, 0); i64 gx = cdiv(n, tall ? 64 : 64 * 8);
    std::vector<Buf<int>> cs;
    for (i64 s = 0; s < n; s += m0) { int m = (int)std::min<i64>(m0, n - s), gy = (int)cdiv(m, tall ? 128 : 16), s_ = (int)s; Buf<int> cn(m0);
        run(fm, gx, gy, xh.p, hs.p, M.p, (int)n, DP, s_, m, NB); run(ft, m, 1, M.p, T.p, cn.p, m, NB, kc); run(fl, gx, gy, xh.p, hs.p, T.p, cn.p, L.p, (int)n, DP, s_, m, CAP, M.p, NB, ord.p); run(fr, m, 1, xp.p, L.p, cn.p, I, Q, DP, s_, m, CAP, k, ord.p, kd, ki); cs.push_back(std::move(cn)); }
    for (size_t q = 0; q < cs.size(); q++) { int m = (int)std::min<i64>(m0, n - q * m0); cs[q].get(c0.data(), m); for (int i = 0; i < m; i++) { tot += c0[i]; if (c0[i] > CAP || c0[i] < k) over.push_back((int)(q * m0) + i); } }
    if (!over.empty() && ord.p) { std::vector<u32> h(n); ord.get(h.data(), n); for (int& v : over) v = (int)h[v]; }       // rows of the stored order -> points
    if (!over.empty()) { Buf<int> o(over.size()); o.put(over.data(), over.size()); run(F("kbrute", 256, 0), over.size(), 1, xp.p, o.p, (int)over.size(), I, Q, (int)n, DP, k, kd, ki); }
    if (info) { info[0] = (double)tot / n; info[1] = over.size(); }
}

// ------------------------------------------------------------------------------------------------------------------ main loop
struct LoopIn {        // same layout in slice.py
    i64 n, D, ne, m, L, total, early, reuse, kc, ngroup, J, Kp, geo_k, exact, seed, every, tele_at, tele_k, tele_win, tele_group, restart, max_n, dev;
    double geo_w, lp_w, lp_dof, lp_frac, lp_lo, lp_hi, tele_frac, margin, cell0, cell1, cell_at;
    const i64* rowptr; const int* col; const float* ew; const float* y0; const float* x; const float* lp_g; const float* G; const i64* geo_assign; const i64* asg; const float* cnt; const float* T; const int *lab, *perm, *starts, *pcnt, *kls; const float *bcm, *npv, *nbv; const unsigned char* flags; float* out; const float* mu;        // mu: the data are x - mu (0: x)
};
static const int LADDER[] = {64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048};
struct Grid { int N; Buf<float> prm, K, g; Buf<float> F_, tw; double h = -1; Fn *rf, *co, *ri, *ck; int C, BT; };
struct Loop {
    const LoopIn& P; int n; Buf<i64> rowptr, asg, ga, it, pts, lm; Buf<u32> ep; Buf<int> lab, perm, starts, pcnt, kls; Buf<float> PP, y4, y, upd, gains, a, Z, row, T, gl, gc, A, B, cnt, G, x, mu, bcm, npv, nbv, g2, csum, tab, yp, rout, rad; Buf<double> ysum, sums; Buf<float> lut; float lut_lo = 0, lut_inv = 0; bool has_lut = false;
    float sc; int CB, np = 0, age; std::map<int, Grid> gr; int N = 0, n_grow = 0; bool planned = false; double plan[3], cell = -1; i64 lp_last = -(1ll << 40); u32 draw = 0; CUevent ev[2]; bool pend = false; int kbuf = 0; double t_wait = 0;
    template <class T> Buf<T> in(const T* p, i64 m) { if (P.dev) { Buf<T> b; b.p = (Ptr)p; b.n = m; b.own = false; return b; } Buf<T> b(m); b.put(p, m); return b; }       // P.dev: the pointer is one of the GPU
    explicit Loop(const LoopIn& p) : P(p), n((int)p.n) {
        if (P.L > 64) fail(4, "more than 64 landmarks");
        i64 ne = P.ne; if (P.dev) rowptr = in(P.rowptr, n + 9); else { std::vector<i64> r(P.rowptr, P.rowptr + n + 1); r.resize(n + 9, ne); rowptr = Buf<i64>(n + 9); rowptr.put(r.data(), n + 9); R.sync(); }
        PP = in(P.ew, ne); if (P.dev) ep = in((const u32*)P.col, ne); else { ep = Buf<u32>(ne + 4); ep.put((const u32*)P.col, ne); }        // P.dev: col has room for ne + 4 (whole quadruples are read); both lists are overwritten by their packed forms
         run(F("summax", RT, 0), RG, 1, PP.p, R.pinD, (i64)ne); R.sync(); double s = 0, mx = 0; const double* h = (const double*)R.pin; for (int w = 0; w < RW_; w++) { s += h[2 * w]; mx = std::max(mx, h[2 * w + 1]); }
        float norm = (float)s; sc = (float)mx / norm; CB = 12; while ((1ll << CB) < n) CB++; run(F("pack", 128, 0), std::min<i64>(cdiv(ne, 128), 65535), 1, PP.p, ep.p, PP.p, ep.p, ne, norm, sc, CB);
        y4 = Buf<float>(4 * (n + 8)); y4.zero(); Buf<float> g; if (P.lp_g) g = in(P.lp_g, n); run(F("inity4", 128, 0), std::min<i64>(cdiv(n, 128), 256), 1, y4.p, P.lp_g ? g.p : (Ptr)0, n);
        std::vector<float> yh; const float* Y0 = P.y0; if (P.dev) { yh.resize(2 * (size_t)n); in(P.y0, 2 * (i64)n).get(yh.data(), yh.size()); Y0 = yh.data(); } double m0 = 0, v0 = 0; for (int i = 0; i < n; i++) m0 += Y0[2 * i]; m0 /= n; for (int i = 0; i < n; i++) { double d = Y0[2 * i] - m0; v0 += d * d; } float sd = (float)std::sqrt(v0 / (n - 1)); std::vector<float> ys(2 * n); for (int i = 0; i < 2 * n; i++) ys[i] = Y0[i] / sd * 1e-2f;
        y = Buf<float>(2 * n); y.put(ys.data(), 2 * n); upd = Buf<float>(2 * n); upd.zero(); gains = Buf<float>(2 * n); one(gains); a = Buf<float>(2 * (n + 8)); Z = Buf<float>(1); row = Buf<float>(16); it = Buf<i64>(1); ysum = Buf<double>(4); sums = Buf<double>(5); sums.zero();
        T = Buf<float>((P.total + 1) * 16); T.put(P.T, (P.total + 1) * 16); gl = Buf<float>(2 * n); gc = Buf<float>(2 * P.kc); pts = Buf<i64>(P.m); lm = Buf<i64>(P.L); A = Buf<float>(P.m * P.L); B = Buf<float>(P.m * P.L);
        asg = in(P.asg, P.ngroup * n); cnt = Buf<float>(P.ngroup * P.kc); cnt.put(P.cnt, P.ngroup * P.kc); x = in(P.x, (i64)n * P.D); if (P.mu) mu = in(P.mu, P.D); else { mu = Buf<float>(P.D); mu.zero(); }
        if (P.geo_w > 0) { G = in(P.G, P.geo_k * P.geo_k); ga = in(P.geo_assign, n); }
        if (P.J) { i64 J = P.J, K_ = P.Kp; lab = in(P.lab, J * n); perm = in(P.perm, J * n); starts = Buf<int>(J * K_); starts.put(P.starts, J * K_); pcnt = Buf<int>(J * K_); pcnt.put(P.pcnt, J * K_); bcm = in(P.bcm, J * K_ * K_);
            kls = Buf<int>(J); kls.put(P.kls, J); npv = Buf<float>(J); npv.put(P.npv, J); nbv = Buf<float>(J); nbv.put(P.nbv, J); g2 = Buf<float>(2 * K_); csum = Buf<float>(4); tab = Buf<float>(2 * K_); }
        if (P.exact) { np = (int)cdiv(n, 128) * 128; yp = Buf<float>(2 * np); float f = 1e15f; u32 b; memcpy(&b, &f, 4); CU(cuMemsetD32Async(yp.p, b, 2 * np, R.st)); rout = Buf<float>(4 * n); }
        else { CU(cuEventCreate(ev, 0)); CU(cuEventCreate(ev + 1, 0)); } age = (int)P.reuse; R.sync();
    }
    void one(Buf<float>& b) { CU(cuMemsetD32Async(b.p, 0x3F800000u, b.n, R.st)); }
    Grid& grid(int N_) {
        auto f = gr.find(N_); if (f != gr.end()) return f->second; Grid g; g.N = N_; size_t FC = N_ / 2 + 1; g.prm = Buf<float>(9); g.K = Buf<float>(2 * N_ * FC); g.g = Buf<float>(3 * (size_t)N_ * N_); g.F_ = Buf<float>(6 * N_ * FC); g.tw = Buf<float>(2 * N_);
        std::vector<float> t(2 * N_); for (int k = 0; k < N_; k++) { double w = -2 * M_PI * k / N_; t[2 * k] = (float)std::cos(w); t[2 * k + 1] = (float)std::sin(w); } g.tw.put(t.data(), 2 * N_);
        g.C = N_ <= 256 ? 8 : N_ <= 512 ? 4 : N_ <= 1024 ? 2 : 1; char b[32]; auto q = [&](const char* s) { snprintf(b, 32, "%s_%d", s, N_); return &F(b, 256, 0); }; g.rf = q("rowf"); g.co = q("cols"); g.ri = q("rowi"); g.ck = q("colk"); return gr.emplace(N_, std::move(g)).first->second;
    }
    void set_plan(double l0, double l1, double ext) {     // RepulsionDev.plan
        plan[0] = l0; plan[1] = l1; plan[2] = ext; planned = true; int need = 2 * (std::min<int>((int)P.max_n / 2 - 3, std::max(30, (int)(ext / cell) + 2)) + 3), N_ = LADDER[10]; for (int v : LADDER) if (v >= need) { N_ = v; break; }
        N_ = std::max(std::min<int>(N_, (int)P.max_n), n_grow); if (N_ > n_grow) gr.erase(gr.begin(), gr.lower_bound(N_)); n_grow = N_; int Gc = N_ / 2 - 2; double hn = ext / (Gc - 3); int rung = (int)std::ceil(std::log(hn / 1e-4) / std::log(1.05)); double h = 1e-4 * std::pow(1.05, rung); auto kk = [&](double d) { return (float)(1.0 / (1.0 + d * h * h)); };
        Grid& g = grid(N_); float v[9] = {(float)(l0 - h), (float)(l1 - h), (float)(1.0 / h), kk(0), kk(1), kk(4), kk(2), kk(5), kk(8)}; g.prm.put(v, 9);
        if (g.h != h) { g.h = h; i64 FC = N_ / 2 + 1; run(F("kimg", 256, 0), cdiv((i64)N_ * N_, 256), 1, g.g.p, N_, h); run(*g.rf, cdiv(N_, g.C), 1, g.g.p, g.F_.p, g.tw.p, N_); run(*g.ck, cdiv(FC, g.C), 2, g.F_.p, g.K.p, g.tw.p); } N = N_;
    }
    void box(int s) { run(F("minmax2", RT, 0), RG, 1, y.p, R.pinD + (R.PIN / 4) * (1 + s), n); }
    void read_box(int s, double* v) { const float* f = (const float*)(R.pin + (R.PIN / 4) * (1 + s)); float m[4] = {INFINITY, INFINITY, INFINITY, INFINITY}; for (int w = 0; w < RW_; w++) for (int c = 0; c < 4; c++) m[c] = std::min(m[c], f[4 * w + c]); v[0] = m[0]; v[1] = m[1]; v[2] = -(double)m[2]; v[3] = -(double)m[3]; }
    void replan(bool async) {     // _Planner.replan / replan_async
        double v[4], t = now(); if (!async) { box(0); R.sync(); read_box(0, v); if (!pend) kbuf = 0; else { /* the asynchronous pair stays as it is */ } if (pend) { pend = false; kbuf = 0; } }
        else { int k = kbuf, old = 1 - k; box(k); CU(cuEventRecord(ev[k], R.st)); if (!pend) { CU(cuEventSynchronize(ev[k])); old = k; pend = true; } else CU(cuEventSynchronize(ev[old])); read_box(old, v); kbuf = 1 - k; }
        t_wait += now() - t; double e = std::max(v[2] - v[0], v[3] - v[1]) + 1e-6, pad = P.margin * e; set_plan(v[0] - pad, v[1] - pad, e + 2 * pad);
    }
    void refresh(i64 t) {
        it.put(&t, 1); float r[16]; memcpy(r, P.T + 16 * t, 64); if (P.flags[2 * t]) { run(F("rad2", 128, 0), std::min<i64>(cdiv(n, 128), 256), 1, y.p, radb().p, 0.0f, 0.0f, n); run(F("summax", RT, 0), RG, 1, rad.p, R.pinD, (i64)n); double s[2]; rsum(F("summax", RT, 0), n, 2, s); r[7] = (float)(n / std::max(s[0], 1e-12)); }
        row.put(r, 16); run(F("puty", 128, 0), std::min<i64>(cdiv(n, 128), 256), 1, y.p, y4.p, P.exact ? yp.p : (Ptr)0, n); Z.zero(); gl.zero(); gc.zero(); for (int c = 0; c < 5; c += 2) CU(cuMemsetD8Async(sums.at(c), 0, 8, R.st));       // the sums of the stored ranks (1, 3) stay
    }
    Buf<float>& radb() { if (!rad.p) rad = Buf<float>(n); return rad; }
    float kth(Ptr v, i64 nv, i64 k) {       // the k-th smallest (from 0) of positive floats
        Buf<u32> h(65536); std::vector<u32> c(65536); u32 pre = 0; Fn& f = F("hist16", 128, 0); i64 g = std::min<i64>(cdiv(nv, 128), 1024);
        for (int p = 0; p < 2; p++) { h.zero(); run(f, g, 1, v, h.p, nv, p, pre); h.get(c.data(), 65536); u32 b = 0; while (k >= c[b]) k -= c[b++]; pre = p ? (pre << 16) | b : b; } float r; memcpy(&r, &pre, 4); return r;
    }
    void lp_tick(i64 t) {
        if (t - lp_last < P.every) return; lp_last = t; double s[2]; run(F("sumxy", RT, 0), RG, 1, y.p, R.pinD, n); rsum(F("sumxy", RT, 0), n, 2, s); run(F("rad2", 128, 0), std::min<i64>(cdiv(n, 128), 256), 1, y.p, radb().p, (float)(s[0] / n), (float)(s[1] / n), n);
        double r2 = P.lp_frac * 2.0 * kth(rad.p, n, (n - 1) / 2); run(F("intact", 128, 0), cdiv(n, 4), 1, rowptr.p, PP.p, ep.p, (u32)((1ll << CB) - 1), y4p().p, y4.p, (float)(1.0 / r2), (float)P.lp_lo, (float)P.lp_hi);
    }
    Buf<float>& y4p() { return ypad; } Buf<float> ypad;
    void draw_sample() { u32 s = (u32)P.seed; run(F("randint", 128, 0), cdiv(cdiv(P.m, 2), 128), 1, pts.p, (int)P.m, n, s, 0u, draw); run(F("randint", 128, 0), 1, 1, lm.p, (int)P.L, n, s, 1u, draw); draw++; }
    void pairs(bool rank) { bool g = P.geo_w > 0; const char* nm = g ? (rank ? "pairs11" : "pairs10") : rank ? "pairs01" : "pairs00"; Fn& f = F(nm, 256, 32); int m = (int)P.m, D = (int)P.D, kc = (int)(g ? P.geo_k : P.kc), L = (int)P.L;
        run(f, cdiv(m, f.items), 1, y.p, x.p, pts.p, lm.p, g ? ga.p : pts.p, g ? G.p : y.p, A.p, B.p, sums.p, m, D, kc, (float)P.geo_w, rank ? lut.p : y.p, rank ? lut_lo : 0.0f, rank ? lut_inv : 0.0f, L, mu.p); }
    void ggrad() { Fn& f = F("ggrad", 128, 32); int m = (int)P.m, L = (int)P.L; run(f, cdiv(m, f.items), 1, y.p, pts.p, lm.p, asg.p, row.p, A.p, B.p, sums.p, gl.p, gc.p, m, (float)(P.m * P.L), n, L); }
    void build_lut() {     // rank_lut, _apply_lut and the first gradient of the global term
        const int NL = 16385; draw_sample(); sums.zero(); pairs(false); i64 nb = P.m * P.L; float lo = kth(B.p, nb, 0), hi = kth(B.p, nb, (i64)(0.9999 * (nb - 1))); double inv = hi > lo ? (NL - 1) / ((double)hi - (double)lo) : 0.0; std::vector<float> g(NL), l(NL); float w = (float)((double)hi - (double)lo);
        for (int j = 0; j < NL; j++) g[j] = lo + w * (float)j / (float)(NL - 1); Buf<float> gb(NL); gb.put(g.data(), NL); Buf<u32> h(NL + 1); h.zero(); run(F("lutcnt", 128, 0), 1024, 1, B.p, nb, gb.p, NL, lo, (float)inv, h.p); std::vector<u32> c(NL); h.get(c.data(), NL); i64 s = 0; for (int j = 0; j < NL; j++) { s += c[j]; l[j] = (float)((double)s / nb); }
        lut = Buf<float>(NL); lut.put(l.data(), NL); lut_lo = lo; lut_inv = (float)inv; has_lut = true; run(F("lutapply", RT, 0), RG, 1, A.p, B.p, nb, lut.p, NL, lut_lo, lut_inv, R.pinD); double q[5]; rsum(F("lutapply", RT, 0), nb, 5, q); sums.put(q, 5); gl.zero(); gc.zero(); ggrad(); age = (int)P.reuse;
    }
    int teleport() {       // _gpu._teleport
        int k = (int)P.tele_k, win = (int)P.tele_win, D = (int)P.D; std::vector<i64> ah; const i64* a = P.asg + P.tele_group * n; if (P.dev) { ah.resize(n); asg.get(ah.data(), n, P.tele_group * n); a = ah.data(); } i64 g_ = 0; for (int i = 0; i < n; i++) g_ = std::max(g_, a[i]); int g = (int)g_ + 1; if (g < 2 * k + 2 || g < win * k + 2) return 0;
        Buf<float> cx((size_t)g * D), cy(2 * g), c(g), r(g); cx.zero(); cy.zero(); c.zero(); r.zero(); Ptr as = asg.at(P.tele_group * n); i64 gg = std::min<i64>(cdiv(n, 128), 256); run(F("gsum", 128, 0), gg, 1, as, x.p, mu.p, D, y.p, n, cx.p, cy.p, c.p);
        std::vector<float> X((size_t)g * D), Y(2 * g), C(g), Q(g), S(3 * g); cx.get(X.data(), X.size()); cy.get(Y.data(), 2 * g); c.get(C.data(), g); for (int i = 0; i < g; i++) { float q = std::max(C[i], 1.0f); C[i] = q; for (int d = 0; d < D; d++) X[(size_t)i * D + d] /= q; Y[2 * i] /= q; Y[2 * i + 1] /= q; }
        cy.put(Y.data(), 2 * g); run(F("grad2", 128, 0), gg, 1, as, y.p, n, cy.p, r.p); r.get(Q.data(), g); int moved = 0; std::vector<std::pair<float, int>> dx(g), dy(g); double mx = 0, my = 0; for (int i = 0; i < g; i++) { mx += Y[2 * i]; my += Y[2 * i + 1]; } mx /= g; my /= g;
        for (int i = 0; i < g; i++) {
            for (int j = 0; j < g; j++) { float s = 0; const float *p = &X[(size_t)i * D], *q = &X[(size_t)j * D]; for (int d = 0; d < D; d++) { float e = p[d] - q[d]; s += e * e; } float u = Y[2 * i] - Y[2 * j], v = Y[2 * i + 1] - Y[2 * j + 1]; dx[j] = {i == j ? INFINITY : s, j}; dy[j] = {i == j ? INFINITY : u * u + v * v, j}; }
            std::partial_sort(dx.begin(), dx.begin() + k, dx.end()); std::partial_sort(dy.begin(), dy.begin() + win * k, dy.end()); int hit = 0; double tx = 0, ty = 0; for (int e = 0; e < k; e++) { int j = dx[e].second; tx += Y[2 * j]; ty += Y[2 * j + 1]; for (int f = 0; f < win * k; f++) if (dy[f].second == j) { hit++; break; } }
            bool bad = (float)hit / k < P.tele_frac && C[i] >= 5; S[3 * i] = S[3 * i + 1] = 0; S[3 * i + 2] = 1; if (!bad) continue; moved++; tx /= k; ty /= k; double ax = tx - mx, ay = ty - my, nn = std::max(std::sqrt(ax * ax + ay * ay), 1e-12), rr = 2 * std::sqrt(Q[i] / C[i]);
            S[3 * i] = (float)(tx + ax / nn * rr - Y[2 * i]); S[3 * i + 1] = (float)(ty + ay / nn * rr - Y[2 * i + 1]); S[3 * i + 2] = 0; }
        if (moved) { Buf<float> s(3 * g); s.put(S.data(), 3 * g); run(F("gshift", 128, 0), gg, 1, as, y.p, upd.p, n, s.p); } return moved;
    }
    void go(double* info) {
        const int L = (int)P.L; int kc = (int)P.kc, Kc = (int)P.Kp; float ka = (float)P.lp_w, kb = (float)(1.0 / P.lp_dof); cell = -1; if (P.lp_w > 0) ypad = Buf<float>(2 * (n + 8)); int moved = 0; double tl = 0;
        for (i64 t = 0; t < P.total; t++) {
            if (t == P.tele_at + P.early && P.tele_k) { int k = teleport(); moved += k; refresh(t); if (k) planned = false; }       // groups that jumped may lie outside the grid's box: a new box at once (the reference keeps the old one for up to 10 steps)
            if (P.restart && t == P.early) { upd.zero(); one(gains); }
            if (t == 0) refresh(0);
            double cw = t >= (i64)(P.cell_at * P.total) ? P.cell1 : P.cell0; if (cell != cw) { cell = cw; planned = false; }
            if (!P.exact && (!planned || t % (t < P.early ? 2 : 5) == 0 || (t >= P.early && t < P.early + 10))) replan(t >= P.early + 60 && planned);
            const float* r = P.T + 16 * t; bool need = P.flags[2 * t], cl = P.flags[2 * t + 1], lp = r[9] > 0, need2 = need || (t + 1 < P.total && P.flags[2 * t + 2]); if (lp) { if (t - lp_last >= P.every) CU(cuMemcpyDtoDAsync(ypad.p, y.p, 8 * (size_t)n, R.st)); lp_tick(t); }
            int kind = 0; if (need && !has_lut) build_lut(); else if (need) { kind = age >= P.reuse ? 1 : 2; age = kind == 1 ? 1 : age + 1; }
            double q0 = now(); Fn& fa = F(lp ? "attr1" : "attr0", 128, 4); run(fa, cdiv(n, fa.items), 1, rowptr.p, ep.p, y4.p, a.p, ysum.p, lp ? ka : 0.0f, lp ? kb : 1.0f, sc, CB); Ptr src, prm; float Gf = 0; int N_ = 0;
            if (P.exact) { Fn& f = F("exact4f", 128, 8); run(f, cdiv(n, f.items), 1, yp.p, rout.p, Z.p, n, np); src = rout.p; prm = Z.p; }
            else { Grid& g = gr.at(N); N_ = N; Gf = (float)(N / 2 - 2); i64 FC = N / 2 + 1; Ptr K2 = g.K.at(N * FC); g.g.zero(); Fn& f = F(g_tri.count("spread_s") && 4 * (i64)n > (i64)N * N ? "spread_s" : "spread", 256, 256); run(f, cdiv(n, f.items), 1, y.p, g.g.p, Z.p, n, g.prm.p, Gf, N);
                run(*g.rf, cdiv(3 * (N / 2), g.C), 1, g.g.p, g.F_.p, g.tw.p, 3 * (N / 2)); run(*g.co, cdiv(FC, g.C), 3, g.F_.p, g.K.p, K2, Z.p, g.tw.p, (float)(1.0 / ((double)N * N))); run(*g.ri, cdiv(3 * (N / 2), g.C), 1, g.F_.p, g.g.p, g.tw.p, 3 * (N / 2)); src = g.g.p; prm = g.prm.p; }
            if (kind == 1) { draw_sample(); sums.zero(); pairs(true); } else if (kind == 2) { Fn& f = F("greuse", 128, 32); run(f, cdiv(P.m, f.items), 1, y.p, pts.p, lm.p, A.p, B.p, sums.p, (int)P.m, L); }
            if (kind) ggrad();
            if (cl) { run(F("cmeans", 128, 1), Kc, 1, y.p, row.p, perm.p, starts.p, pcnt.p, kls.p, g2.p, csum.p, n, Kc); run(F("cmom", 128, 1), Kc, 1, row.p, g2.p, pcnt.p, bcm.p, kls.p, csum.p, Kc); run(F("cgrad", 128, 1), Kc, 1, row.p, g2.p, pcnt.p, bcm.p, kls.p, npv.p, nbv.p, csum.p, tab.p, Kc); }
            char b[16]; snprintf(b, 16, "step%d%d%d", !P.exact, need, cl); Fn& fs = F(b, 256, 256); run(fs, cdiv(n, fs.items), 1, y.p, upd.p, gains.p, a.p, src, prm, Z.p, gl.p, gc.p, cnt.p, asg.p, row.p, cl ? lab.p : asg.p, cl ? tab.p : y.p, ysum.p, n, kc, Gf, N_);
            snprintf(b, 16, "post%d%d", (int)P.exact, need2); Fn& fp = F(b, 256, 256); run(fp, cdiv(n, fp.items), 1, y.p, y4.p, P.exact ? yp.p : y4.p, ysum.p, T.p, it.p, row.p, gl.p, gc.p, sums.p, Z.p, n, (float)n, kc); tl += now() - q0;
        }
        if (P.dev) CU(cuMemcpyDtoDAsync((Ptr)P.out, y.p, 8 * (size_t)n, R.st)); else y.get(P.out, 2 * (size_t)n); if (info) { info[0] = moved; info[1] = N; info[2] = t_wait; info[3] = tl; }
    }
};
#include "fit.inc"
struct float4_ { float x, y, z, w; };
#include "loop3.inc"
extern "C" {
const char* am_error() { return g_err.c_str(); }
int am_start(double* t) { return guard([&] { if (t) { t[0] = R.t_init; t[1] = R.t_ctx; t[2] = R.t_mod; t[3] = R.cc; } }); }
int am_knn(const float* x, i64 n, int D, int k, int* idx, float* dist, double* info) { return guard([&] { Buf<float> X(n * D), Q(n * k); Buf<int> I(n * k); X.put(x, n * D); knn(X, n, D, k, 16, I, Q, info); I.get(idx, n * k); Q.get(dist, n * k); }); }
int am_loop(const LoopIn* p, double* info) { return guard([&] { i64 l0 = R.launches; double t = now(); { Loop l(*p); if (info) info[5] = now() - t; l.go(info); } if (info) { info[4] = (double)(R.launches - l0); } }); }
i64 am_mem(int what) { return what == 0 ? R.held : what == 1 ? R.peak : R.inuse; }
void am_stage(i64* o) { o[0] = R.speak; o[1] = R.sheld; o[2] = R.inuse; o[3] = R.held; R.speak = R.inuse; R.sheld = R.held; }        // since the last call: peak in use, peak held; now: in use, held
void am_cap(i64 bytes) { R.cap = bytes; }        // the pool holds at most this much (0: as much as the card has); beyond it a request fails as on a full card
void am_trim() { guard([&] { R.trim(); }); }
// measurement and checks: any kernel of the library, or one compiled by Triton, on buffers of the caller
int am_triton(const char* as, const char* fn, const void* cubin, int threads, int shared, int items) { return guard([&] { CUmodule m; CU(cuModuleLoadData(&m, cubin)); Fn f; CU(cuModuleGetFunction(&f.f, m, fn)); f.threads = threads; f.shared = shared; f.items = items; g_tri[as] = f; }); }
void am_kord(i64 v) { KORD = v; }
void am_ktall(int v) { KTALL = v; }
void am_prof(int on) { R.prof = on; R.pv.clear(); }
i64 am_prof_get(char* names, float* us, i64 cap) { i64 k = 0; guard([&] { R.sync(); for (auto& q : R.pv) { if (k < cap) { float ms = 0; D_.cuEventElapsedTime(&ms, q.a, q.b); strncpy(names + 16 * k, q.nm, 15); us[k++] = ms * 1e3f; } } }); return k; }
void am_triton_clear() { g_tri.clear(); }
int am_buf(i64 bytes, unsigned long long* p) { return guard([&] { *p = R.alloc(bytes); }); }
int am_unbuf(unsigned long long p) { return guard([&] { R.free(p); }); }        // one stream: memory that is taken again is written after its last reader
int am_put(unsigned long long p, const void* h, i64 b) { return guard([&] { R.sync(); CU(cuMemcpyHtoD(p, h, b)); }); }
int am_get(void* h, unsigned long long p, i64 b) { return guard([&] { R.sync(); CU(cuMemcpyDtoH(h, p, b)); }); }
int am_run(const char* nm, int threads, unsigned gx, unsigned gy, void** args, int reps, double* us) { return guard([&] { auto t = g_tri.find(nm); Fn f; if (t != g_tri.end()) f = t->second; else { f = R.fn(nm); f.threads = threads; } CUevent a, b; CU(cuEventCreate(&a, 0)); CU(cuEventCreate(&b, 0));
    for (int r = 0; r < reps; r++) { R.sync(); CU(cuEventRecord(a, R.st)); R.launch(f, gx, gy, args); CU(cuEventRecord(b, R.st)); R.sync(); float ms; CU(cuEventElapsedTime(&ms, a, b)); if (us) us[r] = ms * 1e3; } }); }
}
