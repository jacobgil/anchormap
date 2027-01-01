// Window polish (CPU): the algorithm of _wpolish.py with the recipe options inwin, sym, calib, nu = 'local'.
// The map is cut into windows of `size` points (balanced k-d split, rotated between passes); in each window every point
// is attracted to its k nearest data neighbours among the members, repelled by all members, and tethered to its start.
extern "C++" {               // templates
namespace wp {

static void kd_order(const float* y, int64_t* o, int64_t n, int lev, int levels) {
    if (lev == levels) return;
    const int a = lev & 1; const int64_t h = (n + 1) / 2;        // the first half takes the extra point
    auto less = [&](int64_t p, int64_t q) { const float u = y[2 * p + a], v = y[2 * q + a]; return u < v || (u == v && p < q); };
    std::nth_element(o, o + h, o + n, less);
#pragma omp task if (n > 20000) default(shared)
    kd_order(y, o, h, lev + 1, levels);
    kd_order(y, o + h, n - h, lev + 1, levels);
#pragma omp taskwait
}

// 2^x and log2(x) to about 1e-6 relative, one value (transform)
static inline float log2f_(float x) {
    union { float f; int32_t i; } u{x};
    const int32_t e = (u.i - 0x3f3504f3) >> 23; u.i -= e * (1 << 23);
    const float t = (u.f - 1.0f) / (u.f + 1.0f), t2 = t * t;
    return (float)e + t * (2.885390082f + t2 * (0.9617966939f + t2 * (0.5770780164f + t2 * 0.4121985831f)));
}
static inline float exp2f_(float x) {
    x = x < -126.0f ? -126.0f : x > 126.0f ? 126.0f : x;
    const int32_t e = (int32_t)(x + (x < 0 ? -0.5f : 0.5f)); const float f = x - (float)e;
    const float p = 1.0f + f * (0.6931471806f + f * (0.2402265070f + f * (0.0555041087f + f * (0.0096181291f + f * (0.0013333558f + f * 0.0001540353f)))));
    union { int32_t i; float f; } u{(e + 127) << 23};
    return p * u.f;
}

using namespace sv;
static const int KMAX = 64;                     // neighbours per point, at most

struct Buf {
    int S, K, d1;                               // row lengths: members, neighbours and data columns, rounded up to whole vectors
    std::vector<float> xw, pan, D, rw, rt, zx, zy, sx, sy, mx, my, v, fx, fy, qs, w, dk, zz, ff; std::vector<int32_t> nb; std::vector<uint64_t> key, all;
    Buf(int s, int d, int k) : S(up(s + 8)), K(up(k)), d1(up(d)), xw((size_t)s * d1, 0.f), pan((size_t)up(s + 8) * d + 16), D((size_t)s * S), rw((size_t)s * S, 1.f), rt((size_t)s * S, 1.f), zx(S), zy(S),
                               sx(S), sy(S), mx(S), my(S), v(S), fx(S), fy(S), qs(S), w((size_t)up(s) * K), dk((size_t)up(s) * K), zz(2 * S), ff(2 * S), nb((size_t)up(s) * K), key(s), all(s) {}
};

// squared distances of R rows a (stride da) to the 16 points of a panel p [d][16], into out (stride S)
template <int R> static inline void dist16(const float* a, int da, const float* p, int d, float* out, int S) {
    vf q[R][2]; for (int r = 0; r < R; ++r) q[r][0] = q[r][1] = set(0.f);
    for (int t = 0; t < d; ++t) {
        const vf c0 = load(p + 16 * t), c1 = load(p + 16 * t + 8);
        for (int r = 0; r < R; ++r) { const vf x = set(a[r * da + t]), u = x - c0, v = x - c1; q[r][0] = fma(u, u, q[r][0]); q[r][1] = fma(v, v, q[r][1]); }
    }
    for (int r = 0; r < R; ++r) { store(out + r * S, q[r][0]); store(out + r * S + 8, q[r][1]); }
}

static inline uint64_t key_of(float d, int j) { uint32_t u; std::memcpy(&u, &d, 4); return (uint64_t)u << 32 | (uint32_t)j; }      // sorts by distance, then index
static inline float dist_of(uint64_t k) { const uint32_t u = (uint32_t)(k >> 32); float d; std::memcpy(&d, &u, 4); return d; }

// The m smallest of the s >= 64 (or fewer) distances r, unordered, as keys in b[0..m). A bound taken from 64 of the values leaves few to sort out.
static void smallest(const float* r, int s, int m, uint64_t* b) {
    float t = INFINITY;
    if (s >= 128) {
        float q[64]; for (int c = 0; c < 64; ++c) q[c] = r[(c * s) >> 6];
        const int e = std::min(63, m * 64 / s + 6); std::nth_element(q, q + e, q + 64); t = q[e];
    }
    int c = 0;
    for (;;) {
        c = 0;
#ifdef AN_AVX2
        const __m256 T = _mm256_set1_ps(t);
        for (int j = 0; j < s; j += 8) {        // (rows are padded with infinities)
            unsigned h = (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(r + j), T, _CMP_LE_OQ));
            if (s - j < 8) h &= (1u << (s - j)) - 1;
            for (; h; h &= h - 1) { const int i = j + (int)_tzcnt_u32(h); b[c++] = key_of(r[i], i); }
        }
#else
        for (int j = 0; j < s; ++j) { if (r[j] <= t) b[c++] = key_of(r[j], j); }
#endif
        if (c >= m) break;
        t = INFINITY;
    }
    if (c > m) std::nth_element(b, b + (m - 1), b + c);
}

// UMAP-style weights exp(-(d - d_0) / sigma) of eight rows of k ascending distances dk (stride K), rows summing to 1; returns the sum over
// the first `rows` of them of the flatness from the intrinsic dimension of the distances (1: a 2-D sheet, -> 0: high)
static float weights8(const float* dk, float* w, int k, int K, int rows) {
    vf d[KMAX], o[KMAX]; float c[8];
    for (int t = 0; t < k; ++t) { for (int r = 0; r < 8; ++r) c[r] = dk[(size_t)r * K + t]; d[t] = load(c); }
    const vf d0 = d[0], dl = d[k - 1], tgt = set(std::log2((float)std::max(k, 2))), half = set(0.5f);
    vf lo = set(1e-6f), hi = max(dl - d0, set(1e-3f)) * set(8.f);
    for (int t = 0; t < k; ++t) o[t] = (d0 - d[t]) * set(1.4426950409f);
    vf e[KMAX];
    for (int it = 0; it < 16; ++it) {
        const vf mid = (lo + hi) * half, im = rcp(mid); vf val = set(0.f);
        groups(k, [&](int t, auto M) { for (int q = 0; q < M; ++q) e[t + q] = o[t + q] * im; exp2v<M>(e + t); for (int q = 0; q < M; ++q) val = val + e[t + q]; });
        const vf l = pick_lt(val, tgt, mid, lo); hi = pick_lt(val, tgt, hi, mid); lo = l;
    }
    const vf im = rcp((lo + hi) * half); vf total = set(0.f);
    groups(k, [&](int t, auto M) { for (int q = 0; q < M; ++q) e[t + q] = o[t + q] * im; exp2v<M>(e + t); for (int q = 0; q < M; ++q) total = total + e[t + q]; });
    const vf is = rcp(total);
    for (int t = 0; t < k; ++t) { store(c, e[t] * is); for (int r = 0; r < 8; ++r) w[(size_t)r * K + t] = c[r]; }
    const vf last = max(dl, set(1e-12f)), cut = set(2e-3f) * dl; vf lg = set(0.f), ok = lg;
    for (int t = 0; t < k - 1; ++t) e[t] = last * rcp(max(d[t], set(1e-12f)));
    groups(k - 1, [&](int t, auto M) {
        log2v<M>(e + t);
        for (int q = 0; q < M; ++q) { const vf in = pick_lt(cut, d[t + q], set(1.f), set(0.f)); lg = fma(max(e[t + q], set(0.f)), in, lg); ok = ok + in; }
    });
    const vf dim = max(ok * rcp(max(lg * set(0.6931471806f), set(1e-9f))), set(2.f)), f = set(2.f) * rcp(dim);
    store(c, min(f * f, set(1.f))); float s = 0; for (int r = 0; r < rows; ++r) s += c[r];
    return s;
}

static void window(const float* x, int d, float* y, const int64_t* id, int s, int k, int steps, float tether, float lr, float rep_w, int cal_it, float far, Buf& b) {
    const int S = b.S, K = b.K, d1 = b.d1; float* const D = b.D.data();
    for (int i = 0; i < s; ++i) memcpy(&b.xw[(size_t)i * d1], x + id[i] * d, sizeof(float) * d);
    // distances on the leading d0 components; with more components (sorted by variance) these only pick a shortlist
    const int d0 = std::min(d, 32), sl = d0 < d ? std::min(s - 1, 4 * k) : k;
    for (int j = 0; j < s; j += 16) {
        float* p = &b.pan[(size_t)j * d0];
        for (int t = 0; t < d0; ++t) for (int q = 0; q < 16; ++q) p[16 * t + q] = j + q < s ? b.xw[(size_t)(j + q) * d1 + t] : 0.f;
    }
    for (int i = 0; i < s; i += 4) {
        const int R = std::min(4, s - i); const float* a = &b.xw[(size_t)i * d1]; float* o = D + (size_t)i * S;
        for (int j = 0; j < i + R; j += 16) {
            const float* p = &b.pan[(size_t)j * d0];
            if (R == 4) dist16<4>(a, d1, p, d0, o + j, S); else for (int r = 0; r < R; ++r) dist16<1>(a + r * d1, d1, p, d0, o + r * S + j, S);
        }
    }
    for (int i = 0; i < s; i += 8) for (int j = 0; j <= i; j += 8) {             // the other half
        const int ie = std::min(s, i + 8);
        for (int q = i; q < ie; ++q) for (int c = j; c < std::min(j + 8, q); ++c) D[(size_t)c * S + q] = D[(size_t)q * S + c];
    }
    for (int i = 0; i < s; ++i) { float* r = D + (size_t)i * S; for (int j = s; j < S; ++j) r[j] = INFINITY; r[i] = 0.f; }
    if (far > 0) {                              // repulsion weights, as _wpolish.py (distances on the leading components): rw(i, j) and rw(j, i), j < i
        float *mu = b.fx.data(), *is = b.fy.data();
        for (int i = 0; i < s; ++i) {
            const float* r = D + (size_t)i * S; float* o = &b.rw[(size_t)i * S]; vf a[2] = {set(0.f), set(0.f)}, q[2] = {a[0], a[0]};
            for (int j = 0; j < s; j += 16) for (int c = 0; c < 2 && j + 8 * c < s; ++c) {
                vf u = load(r + j + 8 * c); if (s - j - 8 * c < 8) u = first(u, s - j - 8 * c);
                const vf v = u * rsqrt(max(u, set(1e-30f))); store(o + j + 8 * c, v); a[c] = a[c] + v; q[c] = q[c] + u;
            }
            const float m = sum(a[0] + a[1]) / (s - 1); mu[i] = m; is[i] = far / std::sqrt(std::max(sum(q[0] + q[1]) / (s - 1) - m * m, 1e-20f));
        }
        const vf zero = set(0.f), three = set(3.f), one = set(1.f);
        for (int i = 0; i < s; ++i) {
            float *o = &b.rw[(size_t)i * S], *t = &b.rt[(size_t)i * S]; const vf m = set(mu[i]), v = set(is[i]);
            for (int j = 0; j < i; j += 8) { const vf u = load(o + j); store(o + j, one + min(max((u - m) * v, zero), three)); store(t + j, one + min(max((u - load(mu + j)) * load(is + j), zero), three)); }
        }
    }
    double flat = 0;
    for (int i = 0; i < s; ++i) {
        float* r = D + (size_t)i * S; uint64_t* h = b.key.data(); r[i] = INFINITY;
        smallest(r, s, sl, h);
        if (d0 < d) {                                       // the shortlist is ranked by the full distances
            const float* a = &b.xw[(size_t)i * d1];
            for (int c = 0; c < sl; c += 4) {
                const int e = std::min(4, sl - c); vf q[4]; const float* p[4];
                for (int u = 0; u < 4; ++u) { p[u] = &b.xw[(size_t)(uint32_t)h[c + std::min(u, e - 1)] * d1]; q[u] = set(0.f); }
                for (int t = d0; t < d1; t += 8) { const vf v = load(a + t); for (int u = 0; u < 4; ++u) { const vf g = v - load(p[u] + t); q[u] = fma(g, g, q[u]); } }
                for (int u = 0; u < e; ++u) h[c + u] = key_of(dist_of(h[c + u]) + sum(q[u]), (int)(uint32_t)h[c + u]);
            }
            std::nth_element(h, h + (k - 1), h + sl);
        }
        std::sort(h, h + k);
        for (int t = 0; t < k; ++t) { b.dk[(size_t)i * K + t] = std::sqrt(dist_of(h[t])); b.nb[(size_t)i * K + t] = (int32_t)(uint32_t)h[t]; }
        for (int t = k; t < K; ++t) { b.nb[(size_t)i * K + t] = i; b.w[(size_t)i * K + t] = 0.f; }
    }
    for (int i = s; i < up(s); ++i) memcpy(&b.dk[(size_t)i * K], &b.dk[0], sizeof(float) * k);
    for (int i = 0; i < s; i += 8) flat += weights8(&b.dk[(size_t)i * K], &b.w[(size_t)i * K], k, K, std::min(8, s - i));
    const float nu = 1.0f + (float)(flat / s);
    double cxs = 0, cys = 0;
    for (int i = 0; i < s; ++i) { cxs += y[2 * id[i]]; cys += y[2 * id[i] + 1]; }
    const float cx = (float)(cxs / s), cy = (float)(cys / s); double r2 = 0; float *const zx = b.zx.data(), *const zy = b.zy.data();
    for (int i = 0; i < s; ++i) { zx[i] = y[2 * id[i]] - cx; zy[i] = y[2 * id[i] + 1] - cy; r2 += zx[i] * zx[i] + zy[i] * zy[i]; }
    float lh = 0.5f * (float)std::log(std::max(r2 / s * k / s, 1e-12)), lo = lh - (cal_it >= 20 ? 6 : 3), hi = lh + (cal_it >= 20 ? 6 : 3);
    for (int it = 0; it < cal_it; ++it) {       // kernel width: mean kernel mass per point = k
        const float mid = (lo + hi) / 2; const vf sc = set(std::exp(-2 * mid)), one = set(1.f); double mass = 0;
        for (int i = 1; i < s; ++i) {
            const vf xi = set(zx[i]), yi = set(zy[i]); vf q[4] = {set(0.f), set(0.f), set(0.f), set(0.f)};
            const int v = (i + 7) / 8;
            groups(v, [&](int j, auto M) {
                vf t[M];
                for (int c = 0; c < M; ++c) { const vf dx = xi - load(zx + 8 * (j + c)), dy = yi - load(zy + 8 * (j + c)); t[c] = fma(dx, dx, dy * dy); }
                for (int c = 0; c < M; ++c) t[c] = rcp(fma(t[c], sc, one));
                if (j + M == v && i % 8) t[M - 1] = first(t[M - 1], i % 8);
                for (int c = 0; c < M; ++c) q[c] = q[c] + t[c];
            });
            mass += sum((q[0] + q[1]) + (q[2] + q[3]));
        }
        if (2 * mass / s > k) hi = mid; else lo = mid;
    }
    const float H = std::exp((lo + hi) / 2);
    float *const vv = b.v.data(), *const mx = b.mx.data(), *const my = b.my.data(), *const ax = b.fx.data(), *const ay = b.fy.data(), *const aq = b.qs.data(), *const zz = b.zz.data(), *const ff = b.ff.data();
    for (int i = 0; i < s; ++i) { b.sx[i] = zx[i] /= H; b.sy[i] = zy[i] /= H; vv[i] = 0; mx[i] = my[i] = 0; }
    const float e = nu - 1.0f; const vf E = set(e), NU = set(nu), one = set(1.f), tiny = set(1e-12f);
    for (int t = 0; t < steps; ++t) {
        double Z = 0;
        for (int i = 0; i < S; ++i) ax[i] = ay[i] = aq[i] = 0;
        for (int i = 1; i < s; ++i) {           // every pair once: the kernel is symmetric, the weights are not (rw, rt)
            const vf xi = set(zx[i]), yi = set(zy[i]); vf q = set(0.f), gx = q, gy = q; const int v = (i + 7) / 8;
            const float* rw = &b.rw[(size_t)i * S]; const float* rt = &b.rt[(size_t)i * S];
            groups(v, [&](int j0, auto M) {
                vf dx[M], dy[M], r[M], p[M], qq[M];
                for (int c = 0; c < M; ++c) { const int j = 8 * (j0 + c); dx[c] = xi - load(zx + j); dy[c] = yi - load(zy + j); }
                for (int c = 0; c < M; ++c) p[c] = r[c] = max(fma(dx[c], dx[c], dy[c] * dy[c]), tiny);
                log2v<M>(p); for (int c = 0; c < M; ++c) p[c] = p[c] * E; exp2v<M>(p);
                for (int c = 0; c < M; ++c) qq[c] = rcp(fma(p[c], r[c], one));
                if (j0 + M == v && i % 8) qq[M - 1] = first(qq[M - 1], i % 8);
                for (int c = 0; c < M; ++c) {
                    const int j = 8 * (j0 + c); const vf g0 = NU * p[c] * (qq[c] * qq[c]), g = g0 * load(rw + j), gt = g0 * load(rt + j);
                    q = q + qq[c]; gx = fma(g, dx[c], gx); gy = fma(g, dy[c], gy);
                    store(aq + j, load(aq + j) + qq[c]); store(ax + j, fnma(gt, dx[c], load(ax + j))); store(ay + j, fnma(gt, dy[c], load(ay + j)));
                }
            });
            aq[i] += sum(q); ax[i] += sum(gx); ay[i] += sum(gy);
        }
        for (int i = 0; i < s; ++i) Z += aq[i];
        const float Zi = -rep_w / std::max((float)(Z / s), 1e-6f);
        for (int i = 0; i < s; ++i) { zz[2 * i] = zx[i]; zz[2 * i + 1] = zy[i]; ff[2 * i] = ff[2 * i + 1] = 0.f; }
        for (int i = 0; i < s; ++i) {
            const int32_t* n_ = &b.nb[(size_t)i * K]; const float* w = &b.w[(size_t)i * K]; const vf xi = set(zx[i]), yi = set(zy[i]); vf sx = set(0.f), sy = sx;
            groups(K / 8, [&](int j0, auto M) {
                vf dx[M], dy[M], r[M], p[M];
                for (int c = 0; c < M; ++c) { load2(zz, n_ + 8 * (j0 + c), dx[c], dy[c]); dx[c] = xi - dx[c]; dy[c] = yi - dy[c]; }
                for (int c = 0; c < M; ++c) p[c] = r[c] = max(fma(dx[c], dx[c], dy[c] * dy[c]), tiny);
                log2v<M>(p); for (int c = 0; c < M; ++c) p[c] = p[c] * E; exp2v<M>(p);
                for (int c = 0; c < M; ++c) {
                    const vf g = load(w + 8 * (j0 + c)) * NU * p[c] * rcp(fma(p[c], r[c], one)), gx = g * dx[c], gy = g * dy[c];
                    sx = sx + gx; sy = sy + gy; sub2(ff, n_ + 8 * (j0 + c), gx, gy, std::min(8, k - 8 * (j0 + c)));       // symmetric: the neighbour reacts
                }
            });
            ff[2 * i] += sum(sx); ff[2 * i + 1] += sum(sy);
        }
        const float u = (float)t / steps, st = lr * (1.0f - u * u);
        for (int i = 0; i < s; ++i) {
            const float fx = ax[i] * Zi + tether * (zx[i] - b.sx[i]) + ff[2 * i], fy = ay[i] * Zi + tether * (zy[i] - b.sy[i]) + ff[2 * i + 1];
            mx[i] = 0.8f * mx[i] + 0.2f * fx; my[i] = 0.8f * my[i] + 0.2f * fy; vv[i] = 0.95f * vv[i] + 0.05f * (fx * fx + fy * fy);
            const float c = st / (std::sqrt(vv[i]) + 1e-6f); zx[i] -= c * mx[i]; zy[i] -= c * my[i];
        }
    }
    for (int i = 0; i < s; ++i) { y[2 * id[i]] = zx[i] * H + cx; y[2 * id[i] + 1] = zy[i] * H + cy; }
}
}  // namespace wp
}  // extern "C++"

// y [n, 2] is polished in place. angles [passes]: rotation of the map for each pass.
void an_wpolish(const float* x, int64_t n, int d, float* y, int k, int size, int steps, int passes, const float* angles, float tether, float lr, float rep_w, int cal_it, int T, float far) {
    const bool one = n < 2 * (int64_t)size; const int s = one ? (int)n : size;
    const int64_t W = one ? 1 : n / size; const bool tail = !one && W * size < n;
    int levels = 0; while (((int64_t)size << levels) < n) ++levels; if (levels < 1) levels = 1;
    std::vector<int64_t> o(n); std::vector<float> yr(2 * n);
#pragma omp parallel num_threads(T)
    {
        wp::Buf b(s, d, k);
        for (int p = 0; p < passes; ++p) {
#pragma omp single
            {
                const float c = std::cos(angles[p]), q = std::sin(angles[p]);
                for (int64_t i = 0; i < n; ++i) { o[i] = i; yr[2 * i] = c * y[2 * i] + q * y[2 * i + 1]; yr[2 * i + 1] = -q * y[2 * i] + c * y[2 * i + 1]; }
                if (!one) wp::kd_order(yr.data(), o.data(), n, 0, levels);
            }
#pragma omp for schedule(dynamic, 1)
            for (int64_t w = 0; w < W; ++w) wp::window(x, d, y, o.data() + w * s, s, k, steps, tether, lr, rep_w, cal_it, far, b);
#pragma omp single
            if (tail) wp::window(x, d, y, o.data() + n - s, s, k, steps, tether, lr, rep_w, cal_it, far, b);
        }
    }
}
