// The rank step (_rankpolish.py, _rankpolish_cpu.py), same arithmetic as the GPU kernels: one exact search of the map neighbours, the
// candidates ranked again every `rerank` steps, the slope c sech(log(u) / 2)^(2 s) of the smooth recall written as c (4 u / (1 + u)^2)^s
// (integer powers: no exp or log in the inner loop).
#if defined(__SSE2__)
#include <xmmintrin.h>       // _mm_getcsr, _mm_setcsr
#endif
namespace rk {

// The C nearest map neighbours of every point (self excluded), exact, any order. Uniform grid with about 2 points per cell;
// rings of cells around the point's cell are scanned until the C-th distance is inside the scanned square.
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
#pragma omp parallel num_threads(T)
    {
        std::vector<std::pair<float, int32_t>> buf; buf.reserve(4096);
#pragma omp for schedule(dynamic, 256)
        for (int64_t i = 0; i < n; ++i) {
            const float px = y[2 * i], py = y[2 * i + 1];
            const int cx = cell[i] % gx, cy = cell[i] / gx;
            buf.clear();
            const int rmax = std::max(gx, gy);
            for (int r = 0; r <= rmax; ++r) {
                for (int yy = cy - r; yy <= cy + r; ++yy) {
                    if (yy < 0 || yy >= gy) continue;
                    const bool edge = (yy == cy - r || yy == cy + r);
                    for (int xx = cx - r; xx <= cx + r; xx += (edge ? 1 : std::max(1, 2 * r))) {
                        if (xx < 0 || xx >= gx) continue;
                        const int64_t c = (int64_t)yy * gx + xx;
                        for (int64_t q = start[c]; q < start[c + 1]; ++q) {
                            const int32_t j = order[q]; if (j == i) continue;
                            const float dx = px - y[2 * j], dy = py - y[2 * j + 1];
                            buf.emplace_back(dx * dx + dy * dy, j);
                        }
                    }
                }
                if ((int)buf.size() >= C) {
                    std::nth_element(buf.begin(), buf.begin() + (C - 1), buf.end());
                    // everything within r cells of the point's cell has been scanned: distance at least r h
                    const float safe = (float)r * h;
                    if (buf[C - 1].first <= safe * safe) break;
                    if (buf.size() > (size_t)(8 * C)) buf.resize(C);       // keep the best C so far (the rest cannot enter)
                }
            }
            if ((int)buf.size() > C) { std::nth_element(buf.begin(), buf.begin() + (C - 1), buf.end()); }
            for (int c = 0; c < C; ++c) out[i * (int64_t)C + c] = c < (int)buf.size() ? buf[c].second : buf.empty() ? (int32_t)((i + 1) % n) : buf[0].second;
        }
    }
}

// Natural logarithm of positive normal floats, written so that the compiler vectorises it (the scalar library call was a
// third of the step): x = 2^e m, m in [sqrt(1/2), sqrt(2)), log m = 2 atanh((m - 1) / (m + 1)) to the t^7 term (error < 1e-7).
static inline void logs(const float* x, float* out, int m) {
    for (int c = 0; c < m; ++c) {
        uint32_t u; std::memcpy(&u, x + c, 4);
        int32_t e = (int32_t)(u >> 23) - 127;
        uint32_t w = (u & 0x7fffffu) | 0x3f800000u;
        float f; std::memcpy(&f, &w, 4);
        const bool hi = f > 1.41421356f;
        f = hi ? 0.5f * f : f; e = hi ? e + 1 : e;
        const float t = (f - 1.f) / (f + 1.f), t2 = t * t;
        out[c] = (float)e * 0.69314718f + 2.f * t * (1.f + t2 * (0.33333333f + t2 * (0.2f + t2 * 0.14285714f)));
    }
}

// One set of disc sizes: size, band of map ranks (lo..hi) that sets the radius, and weight of each of the S discs; mb ranked map
// neighbours and smax data neighbours of a point take part; total push = push x total pull.
struct Lev {
    const int32_t* sizes; const int32_t* lo; const int32_t* hi; const float* coef; int S, mb, smax; float push;
};
struct Buf {
    std::vector<float> dx, dy, r2, l, b, ex, ey, rn, a, v, pw;
    Buf(int mb, int smax) : dx(mb), dy(mb), r2(mb), l(mb), b(mb), ex(smax), ey(smax), rn(smax), a(smax), v(smax), pw(smax) {}
};
// Force of one level on point i (added to fx, fy) and its reactions on the other ends (added to Fl). cei [mb]: map neighbours by rank, wi
// their push weights, nbi [smax]: data neighbours. Leaves log r^2 of the map neighbours in B.l. both = false: no reactions (Fl unused).
static inline void level(bool both, const Lev& L, Buf& B, const float* y, float px, float py, const int32_t* cei, const int32_t* nbi, const float* wi,
                         float entropy, float* Fl, float& fx, float& fy) {
    float *__restrict dx = B.dx.data(), *__restrict dy = B.dy.data(), *__restrict r2 = B.r2.data(), *__restrict l = B.l.data(),
          *__restrict b = B.b.data(), *__restrict ex = B.ex.data(), *__restrict ey = B.ey.data(), *__restrict rn = B.rn.data(),
          *__restrict a = B.a.data(), *__restrict v = B.v.data(), *__restrict pw = B.pw.data();

    for (int c = 0; c < L.mb; ++c) {
        const int32_t j = cei[c];
        dx[c] = px - y[2 * j]; dy[c] = py - y[2 * j + 1];
        r2[c] = std::max(dx[c] * dx[c] + dy[c] * dy[c], 1e-12f); b[c] = 0.f;
    }
    logs(r2, l, L.mb);
    b[0] = entropy;
    for (int q = 0; q < L.smax; ++q) {
        const int32_t j = nbi[q];
        ex[q] = px - y[2 * j]; ey[q] = py - y[2 * j + 1];
        rn[q] = std::max(ex[q] * ex[q] + ey[q] * ey[q], 1e-12f); a[q] = 0.f;
    }
    for (int si = 0; si < L.S; ++si) {
        const int s = L.sizes[si], b0 = L.lo[si], b1 = L.hi[si];
        float lr = 0.f; for (int c = b0; c <= b1; ++c) lr += l[c];
        const float iR2 = std::exp(-lr / (float)(b1 - b0 + 1));        // 1 / R_s^2
        float g = 0.f; const float cf = L.coef[si];
        for (int q = 0; q < s; ++q) { const float u = rn[q] * iR2; const float d1 = 1.f + u; v[q] = 4.f * u / (d1 * d1); pw[q] = 1.f; }
#if defined(__SSE2__)       // flush-to-zero is on in this region (see steps): tiny powers cost nothing
        for (int e = s; e; e >>= 1) {
            if (e & 1) for (int q = 0; q < s; ++q) pw[q] *= v[q];
            if (e > 1) for (int q = 0; q < s; ++q) v[q] *= v[q];
        }
#else
        // floors keep the powers out of the denormal range (100x slower there)
        for (int e = s; e; e >>= 1) {
            if (e & 1) for (int q = 0; q < s; ++q) pw[q] = std::max(pw[q] * v[q], 1e-30f);
            for (int q = 0; q < s; ++q) v[q] = std::max(v[q] * v[q], 1e-18f);
        }
#endif
        for (int q = 0; q < s; ++q) { const float gq = cf * pw[q]; a[q] += gq; g += gq; }
        float ws = 0.f; for (int c = b0; c <= b1; ++c) ws += wi[c];
        const float gg = L.push * g / std::max(ws, 1.f);
        for (int c = b0; c <= b1; ++c) b[c] += wi[c] * gg;
    }
    for (int q = 0; q < L.smax; ++q) {
        const float wa = 2.f * a[q] / rn[q]; const float ax = wa * ex[q], ay = wa * ey[q];
        fx -= ax; fy -= ay;
        if (both) { const int32_t j = nbi[q]; Fl[2 * j] += ax; Fl[2 * j + 1] += ay; }
    }
    for (int c = 0; c < L.mb; ++c) {
        const float wb = 2.f * b[c] / r2[c]; const float bx = wb * dx[c], by = wb * dy[c];
        fx += bx; fy += by;
        if (both) { const int32_t j = cei[c]; Fl[2 * j] -= bx; Fl[2 * j + 1] -= by; }
    }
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

struct Opts {
    int klo, khi, stride, C, steps, rerank, every2; float rate, unit, entropy, strange, gamma; int T;
};

// y [n, 2] in place; nb [n, K]: data neighbours, nearest first. L2 (S = 0: none) works on lists thinned by rank: nb2 [n, L2.smax] holds
// every stride-th data neighbour, its map side is every stride-th ranked candidate, and it acts on every every2-th step.
static void steps(float* y, int64_t n, const int32_t* nb, int K, const Lev& L1, const Lev& L2, const int32_t* nb2, const Opts& o) {
    const int C = o.C, T = o.T, g = o.stride, mb = L1.mb, mb2 = L2.mb; const bool two = L2.S > 0;
    std::vector<int32_t> cand((size_t)n * C), ce((size_t)n * mb), ce2(two ? (size_t)n * mb2 : 0);
    std::vector<uint8_t> s1((size_t)n * C), s2(two ? (size_t)n * C : 0);         // 1: the candidate is not a data neighbour
    std::vector<float> w((size_t)n * mb), w2(two ? (size_t)n * mb2 : 0);
    std::vector<uint16_t> ord((size_t)n * C);
    map_knn(y, n, C, cand.data(), T);
    std::vector<Hold> hd(o.gamma > 0.f ? (size_t)n : 0);
    if (o.gamma > 0.f) hold(y, n, cand.data(), C, nb, K, std::min(15, K), o.gamma, hd.data(), T);
#pragma omp parallel for schedule(static) num_threads(T)
    for (int64_t i = 0; i < n; ++i)
        for (int c = 0; c < C; ++c) {
            const int64_t e = i * C + c; const int32_t j = cand[e], *nbi = nb + i * K; const int k2 = two ? g * L2.smax : L1.smax;
            int q = 0; while (q < k2 && nbi[q] != j) ++q;
            s1[e] = q >= L1.smax; if (two) s2[e] = q >= k2;
            ord[e] = (uint16_t)c;
        }
    std::vector<float> F((size_t)T * 2 * n), rm(n), move(2 * (size_t)n);
    const float kc = (float)(o.khi - o.klo + 1);
    // one team for all steps (a team per loop cost more than the loops on small inputs)
#pragma omp parallel num_threads(T)
    {
#if defined(__SSE2__)
        // tiny products (far points, high powers) would otherwise run through the slow denormal / underflow path; the
        // thread's rounding mode is put back at the end of the region
        const unsigned csr = _mm_getcsr(); _mm_setcsr(csr | 0x8040);
#endif
        const int nt = omp_get_num_threads();
        float* Fl = F.data() + (size_t)omp_get_thread_num() * 2 * n;
        std::vector<float> d(C);
        Buf B1(mb, L1.smax), B2(two ? mb2 : 1, two ? L2.smax : 1);
        for (int t = 0; t < o.steps; ++t) {
            if (t % o.rerank == 0) {
                // the candidates keep their order from the last ranking; it is nearly right, so an insertion sort is cheap
#pragma omp for schedule(static)
                for (int64_t i = 0; i < n; ++i) {
                    const float px = y[2 * i], py = y[2 * i + 1];
                    const int32_t* ci = cand.data() + i * C; uint16_t* r = ord.data() + i * C;
                    for (int c = 0; c < C; ++c) { const float dx = px - y[2 * ci[c]], dy = py - y[2 * ci[c] + 1]; d[c] = dx * dx + dy * dy; }
                    for (int a = 1; a < C; ++a) {
                        const uint16_t v = r[a]; const float dv = d[v]; int b = a - 1;
                        while (b >= 0 && d[r[b]] > dv) { r[b + 1] = r[b]; --b; }
                        r[b + 1] = v;
                    }
                    for (int c = 0; c < mb; ++c) { ce[i * mb + c] = ci[r[c]]; w[i * mb + c] = 1.f + o.strange * (float)s1[i * C + r[c]]; }
                    if (two) for (int c = 0; c < mb2; ++c) {
                        const int q = r[g - 1 + c * g];
                        ce2[i * mb2 + c] = ci[q]; w2[i * mb2 + c] = 1.f + o.strange * (float)s2[i * C + q];
                    }
                }
            }
            std::memset(Fl, 0, sizeof(float) * 2 * n);
#pragma omp for schedule(static)
            for (int64_t i = 0; i < n; ++i) {
                float fx = 0.f, fy = 0.f; const float px = y[2 * i], py = y[2 * i + 1];
                level(true, L1, B1, y, px, py, ce.data() + i * mb, nb + i * K, w.data() + i * mb, o.entropy, Fl, fx, fy);
                float lk = 0.f; for (int c = o.klo; c <= o.khi; ++c) lk += B1.l[c];
                rm[i] = 0.5f * lk / kc;
                if (two && t % o.every2 == 0) level(true, L2, B2, y, px, py, ce2.data() + i * mb2, nb2 + i * L2.smax, w2.data() + i * mb2, 0.f, Fl, fx, fy);
                Fl[2 * i] += fx; Fl[2 * i + 1] += fy;
            }
            const float sc = o.rate * (1.f - (float)t / (float)o.steps);
#pragma omp for schedule(static)
            for (int64_t i = 0; i < n; ++i) {
                float fx = 0.f, fy = 0.f;
                for (int q = 0; q < nt; ++q) { fx += F[(size_t)q * 2 * n + 2 * i]; fy += F[(size_t)q * 2 * n + 2 * i + 1]; }
                const float R = std::exp(rm[i]); fx *= R; fy *= R;
                const float st = sc * std::min(R, o.unit) / (1.f + std::sqrt(fx * fx + fy * fy));
                fx *= st; fy *= st;
                if (o.gamma > 0.f) { const Hold& h = hd[i]; const float a = std::min(0.f, fx * h.x + fy * h.y) * h.w; fx -= a * h.x; fy -= a * h.y; }
                move[2 * i] = fx; move[2 * i + 1] = fy;
            }
#pragma omp for schedule(static)
            for (int64_t i = 0; i < 2 * n; ++i) y[i] += move[i];
        }
#if defined(__SSE2__)
        _mm_setcsr(csr);
#endif
    }
}

}  // namespace rk

// y [n, 2] is refined in place. nb [n, K]: data neighbours, nearest first. sizes / lo / hi / coef [S + S2]: the discs of the first level,
// then those of the wide level (in thinned counts; S2 = 0: none). mb, mb2: ranked map neighbours of the levels. klo, khi: band of the disc
// whose radius is the unit of a step, `unit` its cap. C: candidates (at least mb and stride x mb2, less than n).
void an_rankpolish(float* y, int64_t n, const int32_t* nb, int K, const int32_t* sizes, const int32_t* lo, const int32_t* hi, const float* coef,
                   int S, int S2, int mb, int mb2, int klo, int khi, int stride, int C, int steps, int rerank, int every2,
                   float rate, float unit, float entropy, float strange, float push, float gamma, int T) {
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
    std::vector<int32_t> nbp((size_t)n * K), nb2((size_t)n * L2.smax);
#pragma omp parallel for schedule(static) num_threads(T)
    for (int64_t r = 0; r < n; ++r) {
        const int64_t i = perm[r];
        yp[2 * r] = y[2 * i]; yp[2 * r + 1] = y[2 * i + 1];
        for (int q = 0; q < K; ++q) nbp[r * K + q] = inv[nb[i * K + q]];
        for (int q = 0; q < L2.smax; ++q) nb2[r * L2.smax + q] = nbp[r * K + stride - 1 + q * stride];
    }
    rk::steps(yp.data(), n, nbp.data(), K, L1, L2, nb2.data(), o);
    for (int64_t r = 0; r < n; ++r) { const int64_t i = perm[r]; y[2 * i] = yp[2 * r]; y[2 * i + 1] = yp[2 * r + 1]; }
}

// New rows on a finished map (transform): the points q [m, 2] take the steps of the first level against the fitted points y, which stay.
// nb [m, K]: their data neighbours, cand [m, C]: their map neighbours, both among the fitted points. No stranger weights, no hold.
void an_tf_rank(float* q, int64_t m, const float* y, const int32_t* nb, int K, const int32_t* cand, int C, const int32_t* sizes, const int32_t* lo,
                const int32_t* hi, const float* coef, int S, int mb, int klo, int khi, int steps, float rate, float unit, float entropy, float push, int T) {
    const rk::Lev L{sizes, lo, hi, coef, S, mb, sizes[S - 1], push};
#pragma omp parallel num_threads(T)
    {
#if defined(__SSE2__)
        const unsigned csr = _mm_getcsr(); _mm_setcsr(csr | 0x8040);
#endif
        rk::Buf B(mb, L.smax); const std::vector<float> one(mb, 1.f); std::vector<std::pair<float, int32_t>> d(C); std::vector<int32_t> ce(mb);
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
                rk::level(false, L, B, y, px, py, ce.data(), nb + i * K, one.data(), entropy, nullptr, fx, fy);
                for (int c = klo; c <= khi; ++c) lk += B.l[c];
                const float R = std::exp(0.5f * lk / (float)(khi - klo + 1)); fx *= R; fy *= R;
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
