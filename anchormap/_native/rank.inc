// The rank step (_rankpolish.py, _rankpolish_cpu.py), same arithmetic as the GPU kernels: one exact search of the map neighbours, the
// candidates ranked again every `rerank` steps, the slope c sech(log(u) / 2)^(2 s) of the smooth recall written as c (4 u / (1 + u)^2)^s
// (integer powers: no exp or log in the inner loop).
#if defined(__SSE2__)
#include <xmmintrin.h>       // _mm_getcsr, _mm_setcsr
#endif
extern "C++" {               // templates
namespace rk {

// The C nearest map neighbours of every point (self excluded), exact, nearest first. Uniform grid with about 2 points per cell, points
// copied in cell order: the cells of one grid row inside a square are one run of memory. The square around the point's cell grows until it
// holds more than C points; the C-th distance among them bounds the true one, and a second square of that radius holds every closer point.
static void map_knn(const float* y, int64_t n, int C, int32_t* out, int T) {
    float x0 = y[0], x1 = y[0], y0 = y[1], y1 = y[1];
    for (int64_t i = 1; i < n; ++i) { x0 = std::min(x0, y[2 * i]); x1 = std::max(x1, y[2 * i]); y0 = std::min(y0, y[2 * i + 1]); y1 = std::max(y1, y[2 * i + 1]); }
    const double area = std::max(1e-30, (double)(x1 - x0) * (double)(y1 - y0));
    float h = (float)std::sqrt(2.0 * area / (double)n);
    const float span = std::max(x1 - x0, y1 - y0);
    if (!(h > 0)) h = std::max(span, 1e-6f);
    if (span / h > 4096.f) h = span / 4096.f;          // a very elongated or very uneven map: at most 4096 cells per side
    const int gx = std::max(1, (int)std::floor((x1 - x0) / h) + 1), gy = std::max(1, (int)std::floor((y1 - y0) / h) + 1);
    std::vector<int32_t> cell(n); std::vector<int64_t> start((int64_t)gx * gy + 1, 0); std::vector<int32_t> order(n);
    for (int64_t i = 0; i < n; ++i) {
        const int cx = std::min(gx - 1, (int)((y[2 * i] - x0) / h)), cy = std::min(gy - 1, (int)((y[2 * i + 1] - y0) / h));
        cell[i] = cy * gx + cx; ++start[cell[i] + 1];
    }
    for (int64_t c = 0; c < (int64_t)gx * gy; ++c) start[c + 1] += start[c];
    { std::vector<int64_t> fill(start.begin(), start.end() - 1); for (int64_t i = 0; i < n; ++i) order[fill[cell[i]]++] = (int32_t)i; }
    std::vector<float> sx(n), sy(n);
    for (int64_t q = 0; q < n; ++q) { sx[q] = y[2 * (int64_t)order[q]]; sy[q] = y[2 * (int64_t)order[q] + 1]; }
    const int rmax = std::max(gx, gy); const int64_t need = std::min<int64_t>(C + 1, n);       // the point itself is among them
#pragma omp parallel num_threads(T)
    {
        std::vector<uint64_t> buf; std::vector<float> d;
#pragma omp for schedule(dynamic, 64)
        for (int64_t p = 0; p < n; ++p) {                   // in cell order: consecutive points scan nearly the same memory
            const int32_t i = order[p]; const float px = sx[p], py = sy[p];
            const int cx = cell[i] % gx, cy = cell[i] / gx;
            auto rows = [&](int r, auto&& f) {              // the runs of the square of radius r
                const int a = std::max(0, cx - r), b = std::min(gx - 1, cx + r);
                for (int yy = std::max(0, cy - r); yy <= std::min(gy - 1, cy + r); ++yy) f(start[(int64_t)yy * gx + a], start[(int64_t)yy * gx + b + 1]);
            };
            int r = 1;
            for (;; r = std::min(rmax, r + std::max(1, r / 4))) {
                int64_t m = 0; rows(r, [&](int64_t a, int64_t b) { m += b - a; });
                if (m >= need || r >= rmax) break;
            }
            float cap = INFINITY;
            for (int pass = 0; pass < 2; ++pass) {
                buf.clear();
                rows(r, [&](int64_t a, int64_t b) {
                    const int m = (int)(b - a); if ((int)d.size() < m) d.resize(m);
                    float* __restrict dd = d.data(); const float *u = sx.data() + a, *v = sy.data() + a;
                    for (int c = 0; c < m; ++c) { const float e = px - u[c], f = py - v[c]; dd[c] = e * e + f * f; }
                    for (int c = 0; c < m; ++c) if (dd[c] <= cap && a + c != p) {
                        uint32_t k; std::memcpy(&k, dd + c, 4); buf.push_back((uint64_t)k << 32 | (uint32_t)order[a + c]);       // non-negative floats sort as integers
                    }
                });
                if ((int)buf.size() < C) break;             // (all points scanned: C < n makes this impossible)
                std::nth_element(buf.begin(), buf.begin() + (C - 1), buf.end());
                const uint32_t k = (uint32_t)(buf[C - 1] >> 32); float kth; std::memcpy(&kth, &k, 4);
                const float safe = (float)r * h;            // every point closer than this has been scanned
                if (kth <= safe * safe || r >= rmax) break;
                r = (int)std::min<double>(rmax, std::floor(std::sqrt((double)kth) / h * (1 + 1e-6)) + 1); cap = kth;
            }
            const int m = std::min<int>(C, (int)buf.size());
            std::sort(buf.begin(), buf.begin() + m);
            for (int c = 0; c < C; ++c) out[i * (int64_t)C + c] = c < m ? (int32_t)(uint32_t)buf[c] : m ? (int32_t)(uint32_t)buf[0] : (int32_t)((i + 1) % n);
        }
    }
}

// One set of disc sizes: size, band of map ranks (lo..hi) that sets the radius, and weight of each of the S discs; mb ranked map
// neighbours and smax data neighbours of a point take part; total push = push x total pull.
struct Lev {
    const int32_t* sizes; const int32_t* lo; const int32_t* hi; const float* coef; int S, mb, smax; float push;
};
// The early pull (_rank_sizes.py): weight w u / (u + half) min(1, share u), u = d^2 / R^2, on the first k data neighbours, in the first `steps`
// steps; klo..khi: band of map ranks of the disc of radius R.
struct Early { int k, steps, klo, khi; float half, share, w; };
using namespace sv;
struct Buf {                            // work space of one thread; lists are read and written in whole vectors
    std::vector<float> dx, dy, r2, l, b, ex, ey, rn, a, w5, l5, q5, ir; std::vector<int32_t> ci, ni;
    static int pad(int m) { return up(m) + 16; }
    Buf(int mb, int smax, int S) : dx(pad(mb)), dy(pad(mb)), r2(pad(mb), 1.f), l(pad(mb)), b(pad(mb)), ex(pad(smax)), ey(pad(smax)), rn(pad(smax), 1.f), a(pad(smax)),
                                   w5(pad(mb)), l5(pad(mb)), q5(pad(mb) + 8), ir(pad(S)), ci(pad(mb)), ni(pad(smax)) {}
};
// Without flush-to-zero (see steps) floors keep the powers out of the denormal range, 100 times slower on some processors.
#if defined(__SSE2__)
static inline vf above(vf a, float) { return a; }
#else
static inline vf above(vf a, float lo) { return max(a, set(lo)); }
#endif
template <int S, int M> static inline void powers(vf* v) {              // v^S
    if constexpr (S > 1) {
        vf u[M];
        if constexpr (S % 2) for (int k = 0; k < M; ++k) u[k] = v[k];
        for (int k = 0; k < M; ++k) v[k] = above(v[k] * v[k], 1e-18f);
        powers<S / 2, M>(v);
        if constexpr (S % 2) for (int k = 0; k < M; ++k) v[k] = above(v[k] * u[k], 1e-30f);
    }
}
template <int M> static inline void powers(vf* v, int s) {              // v^s
    vf p[M]; for (int k = 0; k < M; ++k) p[k] = set(1.f);
    for (; s; s >>= 1) {
        if (s & 1) for (int k = 0; k < M; ++k) p[k] = above(p[k] * v[k], 1e-30f);
        for (int k = 0; k < M; ++k) v[k] = above(v[k] * v[k], 1e-18f);
    }
    for (int k = 0; k < M; ++k) v[k] = p[k];
}
// a[q] += cf (4 u / (1 + u)^2)^s, u = rn[q] iR2, over the s data neighbours of the disc; returns the sum. S: s as a constant, 0: only at run time
template <int S> static float disc(const float* rn, float* a, float iR2, float cf, int s) {
    const vf ir = set(iR2), ir4 = set(4.f * iR2), c = set(cf), one = set(1.f); vf g = set(0.f);
    if (S) s = S;
    const int V = (s + 7) / 8;
    groups(V, [&](int q, auto M) {
        vf r[M], k[M], v[M];
        for (int j = 0; j < M; ++j) r[j] = load(rn + 8 * (q + j));
        for (int j = 0; j < M; ++j) k[j] = rcp(fma(r[j], ir, one));
        for (int j = 0; j < M; ++j) v[j] = (r[j] * ir4) * (k[j] * k[j]);
        if constexpr (S > 0) powers<S, M>(v); else powers<M>(v, s);
        for (int j = 0; j < M; ++j) v[j] = v[j] * c;
        if (q + M == V && s % 8) v[M - 1] = first(v[M - 1], s % 8);
        for (int j = 0; j < M; ++j) store(a + 8 * (q + j), load(a + 8 * (q + j)) + v[j]);
        for (int j = 0; j < M; ++j) g = g + v[j];
    });
    return sum(g);
}
typedef float (*Disc)(const float*, float*, float, float, int);
template <int... I> static const Disc* discs(std::integer_sequence<int, I...>) { static const Disc t[] = {disc<I>...}; return t; }
static const int DISC_MAX = 64;         // sizes up to here have a kernel of their own (s is a constant in it)

// p - y[idx] over m indices, rounded up to whole vectors (idx is readable that far): dx, dy and the squared distance, at least 1e-12
static inline void offsets(const float* y, const int32_t* idx, int m, float px, float py, float* dx, float* dy, float* r2) {
    const vf X = set(px), Y = set(py), tiny = set(1e-12f);
    for (int c = 0; c < m; c += 8) {
        vf u, v; load2(y, idx + c, u, v); u = X - u; v = Y - v;
        store(dx + c, u); store(dy + c, v); store(r2 + c, max(fma(u, u, v * v), tiny));
    }
}
static inline vf sum5(const float* v) { return ((load(v - 2) + load(v + 2)) + (load(v - 1) + load(v + 1))) + load(v); }        // v[c - 2] + ... + v[c + 2]
// f = 2 v / r2 (dx, dy) over m points: returns the sums; both: F[idx] -= sg f
static inline void apply(bool both, const float* v, const float* r2, const float* dx, const float* dy, const int32_t* idx, int m, float sg, float* F, float& sx, float& sy) {
    const vf two = set(2.f), S = set(sg); vf tx = set(0.f), ty = tx;
    for (int c = 0; c < m; c += 8) {
        const vf w = (two * load(v + c)) * rcp(load(r2 + c)), fx = w * load(dx + c), fy = w * load(dy + c);
        tx = tx + fx; ty = ty + fy;
        if (both) sub2(F, idx + c, S * fx, S * fy, std::min(8, m - c));
    }
    sx = sum(tx); sy = sum(ty);
}
// Force of one level on point i (added to fx, fy) and its reactions on the other ends (added to Fl). cei [mb]: map neighbours by rank, wi
// their push weights (readable to the next whole vector), nbi [smax]: data neighbours. Leaves log2 r^2 of the map neighbours in B.l.
// both = false: no reactions (Fl unused). e: the early pull (null: none).
static inline void level(bool both, const Lev& L, Buf& B, const float* y, float px, float py, const int32_t* cei, const int32_t* nbi, const float* wi,
                         float entropy, const Early* e, float* Fl, float& fx, float& fy) {
    static const Disc* const D = discs(std::make_integer_sequence<int, DISC_MAX + 1>());
    float *l = B.l.data(), *b = B.b.data(), *a = B.a.data(), *rn = B.rn.data(), *r2 = B.r2.data(), *ir = B.ir.data(), *l5 = B.l5.data(), *w5 = B.w5.data(), *q5 = B.q5.data() + 8;
    const int S = L.S, mb = L.mb;
    // a list is copied when it does not fill its last vector
    if (mb % 8) { std::memcpy(B.ci.data(), cei, sizeof(int32_t) * mb); cei = B.ci.data(); }
    if (L.smax % 8) { std::memcpy(B.ni.data(), nbi, sizeof(int32_t) * L.smax); nbi = B.ni.data(); }
    offsets(y, cei, mb, px, py, B.dx.data(), B.dy.data(), r2);
    groups(up(mb) / 8, [&](int c, auto M) {
        vf t[M]; for (int j = 0; j < M; ++j) t[j] = load(r2 + 8 * (c + j));
        log2v<M>(t); for (int j = 0; j < M; ++j) store(l + 8 * (c + j), t[j]);
    });
    for (int c = 0; c < up(L.smax); c += 8) store(a + c, set(0.f));
    for (int c = 0; c < up(mb); c += 8) { store(b + c, set(0.f)); store(q5 + c, set(0.f)); }
    b[0] = entropy;
    // (between the logarithms and their sums: a load that spans two stores waits until both have left the store queue)
    offsets(y, nbi, L.smax, px, py, B.ex.data(), B.ey.data(), rn);
    // sums over bands of five ranks, by their middle
    for (int c = 2; c < mb - 2; c += 8) { store(l5 + c, sum5(l + c)); store(w5 + c, sum5(wi + c)); }
    for (int si = 0; si < S; ++si) {                        // -log2 R_s^2, then 1 / R_s^2
        const int b0 = L.lo[si], b1 = L.hi[si]; float lr = 0.f;
        if (b1 - b0 == 4) lr = l5[b0 + 2] * 0.2f;
        else { for (int c = b0; c <= b1; ++c) lr += l[c]; lr /= (float)(b1 - b0 + 1); }
        ir[si] = -lr;
    }
    groups(up(S) / 8, [&](int c, auto M) { vf t[M]; for (int j = 0; j < M; ++j) t[j] = load(ir + 8 * (c + j)); exp2v<M>(t); for (int j = 0; j < M; ++j) store(ir + 8 * (c + j), t[j]); });
    for (int si = 0; si < S; ++si) {
        const int s = L.sizes[si], b0 = L.lo[si], b1 = L.hi[si];
        const float g = L.push * D[s <= DISC_MAX ? s : 0](rn, a, ir[si], L.coef[si], s);
        if (b1 - b0 == 4) { q5[b0 + 2] += g / std::max(w5[b0 + 2], 1.f); continue; }          // spread over its band below
        float ws = 0.f; for (int c = b0; c <= b1; ++c) ws += wi[c];
        const float gg = g / std::max(ws, 1.f);
        for (int c = b0; c <= b1; ++c) b[c] += wi[c] * gg;
    }
    if (e) {
        float lr = 0.f; for (int c = e->klo; c <= e->khi; ++c) lr += l[c];
        const vf ir = set(std::exp2(-lr / (float)(e->khi - e->klo + 1))), half = set(e->half), share = set(e->share), w = set(e->w);
        for (int c = 0; c < e->k; c += 8) {
            const vf u = load(rn + c) * ir, v = (w * u) * rcp(u + half) * min(u * share, set(1.f));
            store(a + c, load(a + c) + first(v, std::min(8, e->k - c)));
        }
    }
    float ux, uy;
    apply(both, a, rn, B.ex.data(), B.ey.data(), nbi, L.smax, -1.f, Fl, ux, uy); fx -= ux; fy -= uy;
    for (int c = 0; c < mb; c += 8) store(b + c, fma(load(wi + c), sum5(q5 + c), load(b + c)));
    apply(both, b, r2, B.dx.data(), B.dy.data(), cei, mb, 1.f, Fl, ux, uy); fx += ux; fy += uy;
}

struct Hold { float x, y, w; };         // per point: direction of the hold and its weight (see _rankpolish.py)

static void hold(const float* y, int64_t n, const int32_t* cand, int C, const int32_t* nb, int K, int k, float gamma, Hold* out, int T) {
#pragma omp parallel for schedule(static) num_threads(T)
    for (int64_t i = 0; i < n; ++i) {
        const float px = y[2 * i], py = y[2 * i + 1]; float reach = 0.f, cx = 0.f, cy = 0.f;
        for (int c = 0; c < C; ++c) {
            const int32_t j = cand[i * C + c]; const float dx = px - y[2 * j], dy = py - y[2 * j + 1];
            reach = std::max(reach, dx * dx + dy * dy);
        }
        for (int q = 0; q < k; ++q) {
            const int32_t j = nb[i * K + q]; const float dx = y[2 * j] - px, dy = y[2 * j + 1] - py, d2 = dx * dx + dy * dy;
            if (d2 > reach) { const float v = 1.f / std::sqrt(std::max(d2, 1e-24f)); cx += dx * v; cy += dy * v; }
        }
        cx /= (float)k; cy /= (float)k; const float r = std::sqrt(cx * cx + cy * cy), v = 1.f / std::max(r, 1e-9f);
        out[i] = Hold{cx * v, cy * v, std::min(1.f, gamma * r)};
    }
}

// Weight of the early pull for the map y: at most `top`, and far / f, f the mean of min(1, share u) over the pairs. cand [n, C]: map neighbours.
static float early_weight(const float* y, int64_t n, const int32_t* cand, int C, const int32_t* nb, int K, const Early& e, float top, float far, int T) {
    std::vector<float> f(n);
#pragma omp parallel for schedule(static) num_threads(T)
    for (int64_t i = 0; i < n; ++i) {
        const float px = y[2 * i], py = y[2 * i + 1]; float lr = 0.f, s = 0.f;
        auto d2 = [&](int32_t j) { const float dx = px - y[2 * (int64_t)j], dy = py - y[2 * (int64_t)j + 1]; return std::max(dx * dx + dy * dy, 1e-12f); };
        for (int c = e.klo; c <= e.khi; ++c) lr += std::log2(d2(cand[i * C + c]));
        const float ir = e.share * std::exp2(-lr / (float)(e.khi - e.klo + 1));
        for (int q = 0; q < e.k; ++q) s += std::min(1.f, d2(nb[i * K + q]) * ir);
        f[i] = s;
    }
    double s = 0; for (int64_t i = 0; i < n; ++i) s += f[i];
    return (float)std::min<double>(top, far / std::max(s / ((double)n * e.k), 1e-6));
}

// The global term (_rankpolish.py): f += w g, g the gradient of the correlation between the ranks A [n, L] of the distances to the landmarks in the
// data (mean 0, unit norm) and b = sqrt(distance on the map). at: the landmarks at the start of the step, all x, then all y. mean, inv, corr:
// mean of b, 1 / norm of b - mean, the correlation. L is a multiple of 8.
struct Global { const int32_t* lm; const float* A; int L, every; float w, mean, inv, corr; std::vector<float> at; };
static inline void root(vf r2, vf& b, vf& i2) { const vf q = rsqrt(r2), d = r2 * q; b = d * rsqrt(d); i2 = q * q; }          // sqrt(distance), 1 / r2
static inline void add_global(const Global& g, const float* A, float px, float py, float& fx, float& fy) {
    const vf X = set(px), Y = set(py), m = set(g.mean), s = set(-g.corr * g.inv), k = set(0.5f * g.inv * g.w), tiny = set(1e-12f), far = set(1e-10f);
    const float *ax = g.at.data(), *ay = ax + g.L; vf gx = set(0.f), gy = gx;
    for (int c = 0; c < g.L; c += 8) {
        const vf u = X - load(ax + c), v = Y - load(ay + c), r2 = max(fma(u, u, v * v), tiny); vf b, i2; root(r2, b, i2);
        const vf e = only_ge(fma(b - m, s, load(A + c)) * k * (b * i2), r2, far);
        gx = fma(e, u, gx); gy = fma(e, v, gy);
    }
    fx += sum(gx); fy += sum(gy);
}
// sums of b, b^2 and A b for one point
static inline void add_moments(const Global& g, const float* A, float px, float py, double* t) {
    const float *ax = g.at.data(), *ay = ax + g.L; const vf X = set(px), Y = set(py), tiny = set(1e-12f); vf s = set(0.f), q = s, a = s;
    for (int c = 0; c < g.L; c += 8) {
        const vf u = X - load(ax + c), v = Y - load(ay + c); vf b, i2; root(max(fma(u, u, v * v), tiny), b, i2);
        s = s + b; q = fma(b, b, q); a = fma(b, load(A + c), a);
    }
    t[0] += sum(s); t[1] += sum(q); t[2] += sum(a);
}

struct Opts {
    int klo, khi, stride, C, steps, rerank, every2; float rate, unit, entropy, strange, gamma; int T;
};

// y [n, 2] in place; nb [n, K]: data neighbours, nearest first. L2 (S = 0: none) works on lists thinned by rank: its data side is every
// stride-th data neighbour, its map side every stride-th ranked candidate, and it acts on every every2-th step.
// cand [n, C]: the candidates of a point, kept sorted by map distance. The two top bits of an entry: the candidate is not a data neighbour
// (STR1: not among the first L1.smax, STR2: not among the first stride L2.smax).
static const uint32_t STR1 = 1u << 31, STR2 = 1u << 30, ID = STR2 - 1;
static void steps(float* y, int64_t n, const int32_t* nb, int K, const Lev& L1, const Lev& L2, const Opts& o, Early& early, float top, float far, Global* gl) {
    const int C = o.C, T = o.T, g = o.stride, mb = L1.mb, mb2 = L2.mb; const bool two = L2.S > 0;
    const int64_t n2 = 2 * n;
    std::vector<int32_t> cand((size_t)n * C);
    map_knn(y, n, C, cand.data(), T);
    std::vector<Hold> hd(o.gamma > 0.f ? (size_t)n : 0);
    if (o.gamma > 0.f) hold(y, n, cand.data(), C, nb, K, std::min(15, K), o.gamma, hd.data(), T);
    early.w = early_weight(y, n, cand.data(), C, nb, K, early, top, far, T);
    const int k1 = L1.smax, k2 = two ? g * L2.smax : k1;
#pragma omp parallel for schedule(static) num_threads(T)
    for (int64_t i = 0; i < n; ++i) {
        const int32_t* nbi = nb + i * K;
        for (int c = 0; c < C; ++c) {
            int32_t& e = cand[i * C + c]; const int32_t j = e; int in1 = 0, in2 = 0;
            for (int q = 0; q < k1; ++q) in1 |= nbi[q] == j;
            for (int q = k1; q < k2; ++q) in2 |= nbi[q] == j;
            e = (int32_t)((uint32_t)j | (in1 ? 0u : STR1) | (in1 | in2 ? 0u : STR2));
        }
    }
    std::vector<float> F((size_t)T * n2, 0.f), rm(n);
    const float kc = (float)(o.khi - o.klo + 1);
    std::vector<double> moments((size_t)T * 8);
    // one team for all steps (a team per loop cost more than the loops on small inputs)
#pragma omp parallel num_threads(T)
    {
#if defined(__SSE2__)
        // tiny products (far points, high powers) would otherwise run through the slow denormal / underflow path; the
        // thread's rounding mode is put back at the end of the region
        const unsigned csr = _mm_getcsr(); _mm_setcsr(csr | 0x8040);
#endif
        const int nt = omp_get_num_threads();
        float* Fl = F.data() + (size_t)omp_get_thread_num() * n2;
        std::vector<float> d(C + 8), w(Buf::pad(mb)), w2(Buf::pad(two ? mb2 : 1)); std::vector<uint64_t> key(C);
        std::vector<int32_t> cid(Buf::pad(C), 0), id(Buf::pad(mb)), ce2(Buf::pad(two ? mb2 : 1)), nb2(Buf::pad(two ? L2.smax : 1));
        Buf B1(mb, L1.smax, L1.S), B2(two ? mb2 : 1, two ? L2.smax : 1, two ? L2.S : 1);
        for (int t = 0; t < o.steps; ++t) {
            const bool rank = t % o.rerank == 0, wide = two && t % o.every2 == 0;
#pragma omp for schedule(static)
            for (int64_t i = 0; i < n; ++i) {
                const float px = y[2 * i], py = y[2 * i + 1]; int32_t* ci = cand.data() + i * C; const int32_t* nbi = nb + i * K;
                if (rank) {     // nearly sorted from the last ranking: an insertion sort is cheap
                    for (int c = 0; c < C; ++c) cid[c] = (int32_t)((uint32_t)ci[c] & ID);
                    for (int c = 0; c < C; c += 8) { vf u, v; load2(y, cid.data() + c, u, v); u = set(px) - u; v = set(py) - v; store(d.data() + c, fma(u, u, v * v)); }
                    for (int c = 0; c < C; ++c) {
                        uint32_t k; std::memcpy(&k, &d[c], 4); const uint64_t v = (uint64_t)k << 32 | (uint32_t)ci[c], top = v | 0xffffffffu; int b = c - 1;
                        while (b >= 0 && key[b] > top) { key[b + 1] = key[b]; --b; }
                        key[b + 1] = v;
                    }
                    for (int c = 0; c < C; ++c) ci[c] = (int32_t)(uint32_t)key[c];
                }
                float fx = 0.f, fy = 0.f;
                for (int c = 0; c < mb; ++c) { const uint32_t e = (uint32_t)ci[c]; id[c] = (int32_t)(e & ID); w[c] = 1.f + o.strange * (float)(e >> 31); }
                level(true, L1, B1, y, px, py, id.data(), nbi, w.data(), o.entropy, t < early.steps ? &early : nullptr, Fl, fx, fy);
                float lk = 0.f; for (int c = o.klo; c <= o.khi; ++c) lk += B1.l[c];
                rm[i] = 0.5f * lk / kc;
                if (wide) {
                    for (int c = 0; c < mb2; ++c) { const uint32_t e = (uint32_t)ci[g - 1 + c * g]; ce2[c] = (int32_t)(e & ID); w2[c] = 1.f + o.strange * (float)(e >> 30 & 1u); }
                    for (int q = 0; q < L2.smax; ++q) nb2[q] = nbi[g - 1 + q * g];
                    level(true, L2, B2, y, px, py, ce2.data(), nb2.data(), w2.data(), 0.f, nullptr, Fl, fx, fy);
                }
                Fl[2 * i] += fx; Fl[2 * i + 1] += fy;
            }
            if (gl) {
#pragma omp single
                for (int c = 0; c < gl->L; ++c) { gl->at[c] = y[2 * (int64_t)gl->lm[c]]; gl->at[gl->L + c] = y[2 * (int64_t)gl->lm[c] + 1]; }
                if (t % gl->every == 0) {
                    double m[3] = {0, 0, 0};
#pragma omp for schedule(static)
                    for (int64_t i = 0; i < n; ++i) add_moments(*gl, gl->A + i * gl->L, y[2 * i], y[2 * i + 1], m);
                    std::copy(m, m + 3, &moments[(size_t)omp_get_thread_num() * 8]);
#pragma omp barrier
#pragma omp single
                    {
                        double s[3] = {0, 0, 0}; for (int u = 0; u < nt; ++u) for (int c = 0; c < 3; ++c) s[c] += moments[(size_t)u * 8 + c];
                        const double N = (double)n * gl->L, inv = 1.0 / std::sqrt(std::max(s[1] - s[0] * s[0] / N, 1e-30));
                        gl->mean = (float)(s[0] / N); gl->inv = (float)inv; gl->corr = (float)(s[2] * inv);
                    }
                }
            }
            const float sc = o.rate * (1.f - (float)t / (float)o.steps);
            const int BL = 512; const int64_t blocks = (n + BL - 1) / BL;
#pragma omp for schedule(static)
            for (int64_t q = 0; q < blocks; ++q) {          // sum over the threads (their buffers are cleared for the next step), then move
                const int64_t s0 = q * BL; const int m = (int)std::min<int64_t>(BL, n - s0);
                float f[2 * BL], R[BL];
                std::memset(f, 0, sizeof(f)); std::memset(R, 0, sizeof(R)); std::memcpy(R, rm.data() + s0, sizeof(float) * m);
                for (int u = 0; u < nt; ++u) {
                    float* __restrict fu = F.data() + (size_t)u * n2 + 2 * s0;
                    for (int c = 0; c < 2 * m; ++c) { f[c] += fu[c]; fu[c] = 0.f; }
                }
                groups(up(m) / 8, [&](int c, auto M) { vf t[M]; for (int j = 0; j < M; ++j) t[j] = load(R + 8 * (c + j)); exp2v<M>(t); for (int j = 0; j < M; ++j) store(R + 8 * (c + j), t[j]); });
                float* __restrict yb = y + 2 * s0;
                for (int c = 0; c < m; ++c) {
                    float fx = f[2 * c] * R[c], fy = f[2 * c + 1] * R[c];
                    if (gl) add_global(*gl, gl->A + (s0 + c) * gl->L, yb[2 * c], yb[2 * c + 1], fx, fy);
                    const float st = sc * std::min(R[c], o.unit) / (1.f + std::sqrt(fx * fx + fy * fy));
                    f[2 * c] = fx * st; f[2 * c + 1] = fy * st;
                }
                if (o.gamma > 0.f) for (int c = 0; c < m; ++c) {
                    const Hold& h = hd[s0 + c]; const float a = std::min(0.f, f[2 * c] * h.x + f[2 * c + 1] * h.y) * h.w; f[2 * c] -= a * h.x; f[2 * c + 1] -= a * h.y;
                }
                for (int c = 0; c < 2 * m; ++c) yb[c] += f[c];
            }
        }
#if defined(__SSE2__)
        _mm_setcsr(csr);
#endif
    }
}

}  // namespace rk
}  // extern "C++"

// y [n, 2] is refined in place. nb [n, K]: data neighbours, nearest first. sizes / lo / hi / coef [S + S2]: the discs of the first level,
// then those of the wide level (in thinned counts; S2 = 0: none). mb, mb2: ranked map neighbours of the levels. klo, khi: band of the disc
// whose radius is the unit of a step, `unit` its cap. C: candidates (at least mb and stride x mb2, less than n). ek .. far: the early pull
// (rk::Early, rk::early_weight; ek <= sizes[S - 1]); its weight is returned. lm [L], A [n, L], wg: landmarks, ranks and weight of the global term
// (rk::Global; L = 0: none), its constants renewed every gevery steps.
float an_rankpolish(float* y, int64_t n, const int32_t* nb, int K, const int32_t* sizes, const int32_t* lo, const int32_t* hi, const float* coef,
                   int S, int S2, int mb, int mb2, int klo, int khi, int stride, int C, int steps, int rerank, int every2,
                   float rate, float unit, float entropy, float strange, float push, float gamma, int ek, int esteps, float half, float share, float top,
                   float far, const int32_t* lm, const float* A, int L, float wg, int gevery, int T) {
    rk::Early early{ek, esteps, klo, khi, half, share, 0.f};
    const rk::Opts o{klo, khi, stride, C, steps, rerank, every2, rate, unit, entropy, strange, gamma, T};
    const rk::Lev L1{sizes, lo, hi, coef, S, mb, sizes[S - 1], push};
    const rk::Lev L2{sizes + S, lo + S, hi + S, coef + S, S2, mb2, S2 > 0 ? sizes[S + S2 - 1] : 0, push};
    // The points are renumbered along a grid of the map: a point's map neighbours (and most of its data neighbours) then sit in nearby
    // memory. Same result up to the order of float sums.
    float x0 = y[0], x1 = y[0], y0 = y[1], y1 = y[1];
    for (int64_t i = 1; i < n; ++i) { x0 = std::min(x0, y[2 * i]); x1 = std::max(x1, y[2 * i]); y0 = std::min(y0, y[2 * i + 1]); y1 = std::max(y1, y[2 * i + 1]); }
    const int G = std::max(1, (int)std::sqrt((double)n / 16.0));
    const float gx = (float)G / std::max(x1 - x0, 1e-20f), gy = (float)G / std::max(y1 - y0, 1e-20f);
    std::vector<int32_t> cell(n), start((size_t)G * G + 1, 0), perm(n), inv(n);
    for (int64_t i = 0; i < n; ++i) {
        const int cx = std::min(G - 1, (int)((y[2 * i] - x0) * gx)), cy = std::min(G - 1, (int)((y[2 * i + 1] - y0) * gy));
        cell[i] = cy * G + ((cy & 1) ? G - 1 - cx : cx);        // rows walked back and forth
        ++start[cell[i] + 1];
    }
    for (size_t c = 0; c < (size_t)G * G; ++c) start[c + 1] += start[c];
    for (int64_t i = 0; i < n; ++i) { const int32_t r = start[cell[i]]++; perm[r] = (int32_t)i; inv[i] = r; }
    std::vector<float> yp(2 * (size_t)n);
    std::vector<int32_t> nbp((size_t)n * K), lmp(L); std::vector<float> Ap((size_t)n * L);
    for (int c = 0; c < L; ++c) lmp[c] = inv[lm[c]];
#pragma omp parallel for schedule(static) num_threads(T)
    for (int64_t r = 0; r < n; ++r) {
        const int64_t i = perm[r];
        yp[2 * r] = y[2 * i]; yp[2 * r + 1] = y[2 * i + 1];
        for (int q = 0; q < K; ++q) nbp[r * K + q] = inv[nb[i * K + q]];
        std::copy(A + i * L, A + (i + 1) * L, Ap.data() + r * L);
    }
    rk::Global gl{lmp.data(), Ap.data(), L, gevery, wg, 0.f, 0.f, 0.f, std::vector<float>(2 * (size_t)L)};
    rk::steps(yp.data(), n, nbp.data(), K, L1, L2, o, early, top, far, L ? &gl : nullptr);
    for (int64_t r = 0; r < n; ++r) { const int64_t i = perm[r]; y[2 * i] = yp[2 * r]; y[2 * i + 1] = yp[2 * r + 1]; }
    return early.w;
}

// A [n, L]: the ranks of the distances from the points x [n, d] to the landmarks x[lm] among all n L of them, mean 0 and unit norm.
void an_landmark_ranks(const float* x, int64_t n, int d, const int32_t* lm, int L, float* A, int T) {
    using namespace sv;
    const int64_t N = n * L; std::vector<uint64_t> a(N), b(N);              // distance (bits of a float >= 0: ordered like it), entry
#pragma omp parallel for schedule(static) num_threads(T)
    for (int64_t i = 0; i < n; ++i) for (int l = 0; l < L; ++l) {
        const float *p = x + i * d, *q = x + (int64_t)lm[l] * d; vf s = set(0.f), t = s; int c = 0; float r = 0.f;
        for (; c + 16 <= d; c += 16) { const vf u = load(p + c) - load(q + c), v = load(p + c + 8) - load(q + c + 8); s = fma(u, u, s); t = fma(v, v, t); }
        for (; c < d; ++c) r += (p[c] - q[c]) * (p[c] - q[c]);
        r += sum(s + t); uint32_t k; std::memcpy(&k, &r, 4); a[i * L + l] = (uint64_t)k << 32 | (uint32_t)(i * L + l);
    }
    const int BITS = 11, B = 1 << BITS; std::vector<int64_t> at((size_t)T * B);
#pragma omp parallel num_threads(T)
    {
        const int u = omp_get_thread_num(), nt = omp_get_num_threads(); const int64_t lo = N * u / nt, hi = N * (u + 1) / nt; int64_t* h = &at[(size_t)u * B];
        for (int s = 32; s < 64; s += BITS) {       // radix sort by the distance, stable
            std::fill(h, h + B, 0); for (int64_t k = lo; k < hi; ++k) ++h[a[k] >> s & (B - 1)];
#pragma omp barrier
#pragma omp single
            { int64_t e = 0; for (int v = 0; v < B; ++v) for (int w = 0; w < nt; ++w) { const int64_t m = at[(size_t)w * B + v]; at[(size_t)w * B + v] = e; e += m; } }
            for (int64_t k = lo; k < hi; ++k) b[h[a[k] >> s & (B - 1)]++] = a[k];
#pragma omp barrier
#pragma omp single
            a.swap(b);
        }
        const double c = 1.0 / std::sqrt((double)N * (N + 1.0) / (3.0 * (N - 1.0)));
        for (int64_t k = lo; k < hi; ++k) A[(uint32_t)a[k]] = (float)((2.0 * (double)k / (double)(N - 1) - 1.0) * c);
    }
}

// New rows on a finished map (transform): the points q [m, 2] take the steps of the first level against the fitted points y, which stay.
// nb [m, K]: their data neighbours, cand [m, C]: their map neighbours, both among the fitted points. No stranger weights, no hold; w: weight
// of the early pull in the fit.
void an_tf_rank(float* q, int64_t m, const float* y, const int32_t* nb, int K, const int32_t* cand, int C, const int32_t* sizes, const int32_t* lo,
                const int32_t* hi, const float* coef, int S, int mb, int klo, int khi, int steps, float rate, float unit, float entropy, float push,
                int ek, int esteps, float half, float share, float w, int T) {
    const rk::Early early{ek, esteps, klo, khi, half, share, w};
    const rk::Lev L{sizes, lo, hi, coef, S, mb, sizes[S - 1], push};
#pragma omp parallel num_threads(T)
    {
#if defined(__SSE2__)
        const unsigned csr = _mm_getcsr(); _mm_setcsr(csr | 0x8040);
#endif
        rk::Buf B(mb, L.smax, S); const std::vector<float> one(rk::Buf::pad(mb), 1.f); std::vector<std::pair<float, int32_t>> d(C); std::vector<int32_t> ce(mb);
#pragma omp for schedule(dynamic, 16)
        for (int64_t i = 0; i < m; ++i) {
            float px = q[2 * i], py = q[2 * i + 1];
            for (int c = 0; c < C; ++c) d[c].second = cand[i * C + c];
            for (int t = 0; t < steps; ++t) {
                for (auto& v : d) { const float dx = px - y[2 * v.second], dy = py - y[2 * v.second + 1]; v.first = dx * dx + dy * dy; }
                for (int a = 1; a < C; ++a) {               // nearly sorted from the last step
                    const auto v = d[a]; int b = a - 1;
                    while (b >= 0 && d[b].first > v.first) { d[b + 1] = d[b]; --b; }
                    d[b + 1] = v;
                }
                for (int c = 0; c < mb; ++c) ce[c] = d[c].second;
                float fx = 0.f, fy = 0.f, lk = 0.f;
                rk::level(false, L, B, y, px, py, ce.data(), nb + i * K, one.data(), entropy, t < esteps ? &early : nullptr, nullptr, fx, fy);
                for (int c = klo; c <= khi; ++c) lk += B.l[c];
                const float R = std::exp2(0.5f * lk / (float)(khi - klo + 1)); fx *= R; fy *= R;
                const float st = rate * (1.f - (float)t / (float)steps) * std::min(R, unit) / (1.f + std::sqrt(fx * fx + fy * fy));
                px += st * fx; py += st * fy;
            }
            q[2 * i] = px; q[2 * i + 1] = py;
        }
#if defined(__SSE2__)
        _mm_setcsr(csr);
#endif
    }
}
