// Window polish (CPU): the algorithm of _wpolish.py with the recipe options inwin, sym, calib, nu = 'local'.
// The map is cut into windows of `size` points (balanced k-d split, rotated between passes); in each window every point
// is attracted to its k nearest data neighbours among the members, repelled by all members, and tethered to its start.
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

// 2^x and log2(x) to about 1e-6 relative, in a form compilers vectorise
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

struct Buf {
    std::vector<float> D, xw, zx, zy, sx, sy, m, v, fx, fy, w, qs, rw, rwT; std::vector<int> nb;
    Buf(int s, int d, int k) : D((size_t)s * s), xw((size_t)s * d), zx(s), zy(s), sx(s), sy(s), m(2 * s), v(s), fx(s), fy(s), w((size_t)s * k), qs(s), nb((size_t)s * k) {}
};

static void window(const float* x, int d, float* y, const int64_t* id, int s, int k, int steps, float tether, float lr, float rep_w, int cal_it, float far, Buf& b) {
    for (int i = 0; i < s; ++i) memcpy(&b.xw[(size_t)i * d], x + id[i] * d, sizeof(float) * d);
    // distances on the leading d0 components; with more components (sorted by variance) these only pick a shortlist
    const int d0 = std::min(d, 32), sl = d0 < d ? std::min(s - 1, 4 * k) : k;
    for (int i = 0; i < s; ++i) {
        const float* a = &b.xw[(size_t)i * d]; b.D[(size_t)i * s + i] = INFINITY;
        for (int j = 0; j < i; ++j) {
            const float* c = &b.xw[(size_t)j * d]; float r = 0;
#pragma omp simd reduction(+ : r)
            for (int t = 0; t < d0; ++t) { const float u = a[t] - c[t]; r += u * u; }
            b.D[(size_t)i * s + j] = b.D[(size_t)j * s + i] = r;
        }
    }
    if (far > 0) {                          // repulsion weights, as _wpolish.py (distances on the leading components)
        b.rw.resize((size_t)s * s);
        for (int i = 0; i < s; ++i) {
            const float* r = &b.D[(size_t)i * s]; float* o = &b.rw[(size_t)i * s]; float a = 0, q = 0;
            b.D[(size_t)i * s + i] = 0;
#pragma omp simd reduction(+ : a, q)
            for (int j = 0; j < s; ++j) { const float v = std::sqrt(r[j]); o[j] = v; a += v; q += r[j]; }
            const float mu = a / (s - 1), is = far / std::sqrt(std::max(q / (s - 1) - mu * mu, 1e-20f));
#pragma omp simd
            for (int j = 0; j < s; ++j) { float t = (o[j] - mu) * is; t = t < 0 ? 0.f : t; t = t > 3 ? 3.f : t; o[j] = 1.f + t; }
            b.D[(size_t)i * s + i] = INFINITY;
        }
    } else b.rw.assign((size_t)s * s, 1.f);
    b.rwT.resize((size_t)s * s);
    for (int i = 0; i < s; ++i) for (int j = 0; j < s; ++j) b.rwT[(size_t)i * s + j] = b.rw[(size_t)j * s + i];
    double flat = 0;
    std::vector<std::pair<float, int>> h(s);
    for (int i = 0; i < s; ++i) {
        h.resize(s);
        for (int j = 0; j < s; ++j) h[j] = {b.D[(size_t)i * s + j], j};
        if (d0 < d) {                                       // the shortlist is ranked by the full distances
            std::nth_element(h.begin(), h.begin() + sl, h.end());
            const float* a = &b.xw[(size_t)i * d];
            // Candidates in order of their partial distance; a candidate is dropped as soon as its running distance
            // exceeds the k-th smallest full distance found so far (it cannot be among the k nearest).
            std::sort(h.begin(), h.begin() + sl);
            float best[64]; int nb_ = 0; float kth = INFINITY;
            for (int c = 0; c < sl; ++c) {
                const float* q = &b.xw[(size_t)h[c].second * d]; float r = h[c].first; int t = d0;
                while (t < d && r <= kth) {
                    const int e_ = std::min(d, t + 64); float r1 = 0;
#pragma omp simd reduction(+ : r1)
                    for (int u_ = t; u_ < e_; ++u_) { const float u = a[u_] - q[u_]; r1 += u * u; }
                    r += r1; t = e_;
                }
                if (r > kth) { h[c].first = INFINITY; continue; }
                h[c].first = r;
                int p_ = nb_ < k ? nb_++ : k - 1;
                while (p_ > 0 && best[p_ - 1] > r) { best[p_] = best[p_ - 1]; --p_; }
                best[p_] = r;
                if (nb_ == k) kth = best[k - 1];
            }
        }
        std::partial_sort(h.begin(), h.begin() + k, d0 < d ? h.begin() + sl : h.end());
        float dk[64];
        for (int t = 0; t < k; ++t) { dk[t] = std::sqrt(h[t].first); b.nb[(size_t)i * k + t] = h[t].second; }
        // UMAP-style weights, rows summing to 1
        const float tgt = std::log2((float)std::max(k, 2)); float lo = 1e-6f, hi = std::max(dk[k - 1] - dk[0], 1e-3f) * 8;
        for (int it = 0; it < 16; ++it) {
            const float mid = (lo + hi) / 2; float val = 0;
            const float im = -1.4426950409f / mid;
#pragma omp simd reduction(+ : val)
            for (int t = 0; t < k; ++t) val += exp2f_((dk[t] - dk[0]) * im);
            if (val < tgt) lo = mid; else hi = mid;
        }
        const float sg = (lo + hi) / 2; float sum = 0;
        for (int t = 0; t < k; ++t) sum += (b.w[(size_t)i * k + t] = std::exp(-(dk[t] - dk[0]) / sg));
        for (int t = 0; t < k; ++t) b.w[(size_t)i * k + t] /= sum;
        // flatness from the intrinsic dimension of the window's neighbour distances (1: a 2-D sheet, -> 0: high)
        const float last = std::max(dk[k - 1], 1e-12f); float lg = 0; int ok = 0;
        for (int t = 0; t < k - 1; ++t) if (dk[t] > 2e-3f * dk[k - 1]) { lg += std::max(0.0f, std::log(last / std::max(dk[t], 1e-12f))); ++ok; }
        const float dim = std::max(ok / std::max(lg, 1e-9f), 2.0f); flat += std::min(1.0f, (2 / dim) * (2 / dim));
    }
    const float nu = 1.0f + (float)(flat / s);
    double mx = 0, my = 0;
    for (int i = 0; i < s; ++i) { mx += y[2 * id[i]]; my += y[2 * id[i] + 1]; }
    const float cx = (float)(mx / s), cy = (float)(my / s); double r2 = 0;
    for (int i = 0; i < s; ++i) { b.zx[i] = y[2 * id[i]] - cx; b.zy[i] = y[2 * id[i] + 1] - cy; r2 += b.zx[i] * b.zx[i] + b.zy[i] * b.zy[i]; }
    float lh = 0.5f * (float)std::log(std::max(r2 / s * k / s, 1e-12)), lo = lh - (cal_it >= 20 ? 6 : 3), hi = lh + (cal_it >= 20 ? 6 : 3);
    for (int it = 0; it < cal_it; ++it) {       // kernel width: mean kernel mass per point = k
        const float mid = (lo + hi) / 2, sc = std::exp(-2 * mid); double mass = 0;
        for (int i = 1; i < s; ++i) {
            const float xi = b.zx[i], yi = b.zy[i]; float q = 0;
#pragma omp simd reduction(+ : q)
            for (int j = 0; j < i; ++j) { const float dx = xi - b.zx[j], dy = yi - b.zy[j]; q += 1.0f / (1.0f + (dx * dx + dy * dy) * sc); }
            mass += q;
        }
        if (2 * mass / s > k) hi = mid; else lo = mid;
    }
    const float H = std::exp((lo + hi) / 2);
    for (int i = 0; i < s; ++i) { b.sx[i] = b.zx[i] /= H; b.sy[i] = b.zy[i] /= H; b.v[i] = 0; b.m[2 * i] = b.m[2 * i + 1] = 0; }
    const float e = nu - 1.0f;
    for (int t = 0; t < steps; ++t) {
        double Z = 0;
        float* const ax = b.fx.data(); float* const ay = b.fy.data(); float* const aq = b.qs.data();
        const float* const zx = b.zx.data(); const float* const zy = b.zy.data();
        for (int i = 0; i < s; ++i) ax[i] = ay[i] = aq[i] = 0;
        for (int i = 1; i < s; ++i) {           // every pair once: the kernel is symmetric, the weights are not (rw, rwT)
            const float xi = zx[i], yi = zy[i]; float q = 0, gx = 0, gy = 0;
            const float* rw = &b.rw[(size_t)i * s]; const float* rt = &b.rwT[(size_t)i * s];
#pragma omp simd reduction(+ : q, gx, gy)
            for (int j = 0; j < i; ++j) {
                const float dx = xi - zx[j], dy = yi - zy[j]; float r = dx * dx + dy * dy; r = r < 1e-12f ? 1e-12f : r;
                const float p = exp2f_(e * log2f_(r)), qq = 1.0f / (1.0f + p * r), g0 = nu * p * qq * qq, g = g0 * rw[j], gt = g0 * rt[j];
                q += qq; gx += g * dx; gy += g * dy;
                aq[j] += qq; ax[j] -= gt * dx; ay[j] -= gt * dy;
            }
            aq[i] += q; ax[i] += gx; ay[i] += gy;
        }
        for (int i = 0; i < s; ++i) { Z += aq[i]; ax[i] *= -rep_w; ay[i] *= -rep_w; }
        const float Zi = 1.0f / std::max((float)(Z / s), 1e-6f);
        for (int i = 0; i < s; ++i) { b.fx[i] = b.fx[i] * Zi + tether * (b.zx[i] - b.sx[i]); b.fy[i] = b.fy[i] * Zi + tether * (b.zy[i] - b.sy[i]); }
        for (int i = 0; i < s; ++i) for (int c = 0; c < k; ++c) {
            const int j = b.nb[(size_t)i * k + c]; const float dx = b.zx[i] - b.zx[j], dy = b.zy[i] - b.zy[j], r = std::max(dx * dx + dy * dy, 1e-12f);
            const float p = exp2f_(e * log2f_(r)), g = b.w[(size_t)i * k + c] * nu * p / (1.0f + p * r);
            b.fx[i] += g * dx; b.fy[i] += g * dy; b.fx[j] -= g * dx; b.fy[j] -= g * dy;             // symmetric: the neighbour reacts
        }
        const float u = (float)t / steps, st = lr * (1.0f - u * u);
        for (int i = 0; i < s; ++i) {
            b.m[2 * i] = 0.8f * b.m[2 * i] + 0.2f * b.fx[i]; b.m[2 * i + 1] = 0.8f * b.m[2 * i + 1] + 0.2f * b.fy[i];
            b.v[i] = 0.95f * b.v[i] + 0.05f * (b.fx[i] * b.fx[i] + b.fy[i] * b.fy[i]);
            const float c = st / (std::sqrt(b.v[i]) + 1e-6f); b.zx[i] -= c * b.m[2 * i]; b.zy[i] -= c * b.m[2 * i + 1];
        }
    }
    for (int i = 0; i < s; ++i) { y[2 * id[i]] = b.zx[i] * H + cx; y[2 * id[i] + 1] = b.zy[i] * H + cy; }
}
}  // namespace wp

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
