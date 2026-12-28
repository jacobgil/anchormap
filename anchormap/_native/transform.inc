// Loops of AnchorMap.transform on the CPU (anchormap/_transform.py): new rows against a fitted map that does not move.
// Every row is handled on its own (rows do not interact), so the result of a row does not depend on the batch or on
// the number of threads.
namespace tf {

// sums over the sources q in [rs, re) (cell order, one array per axis) for a target at (y0, y1[, y2]):
// z += k (1 - S), f += k^2 (1 - S) (target - source); k = 1 / (1 + d^2), S the smoothstep in d^2 from r0 to r1
static inline void near_run(int dim, const float* S0, const float* S1, const float* S2, int64_t rs, int64_t re, float y0, float y1,
                            float y2, float r0sq, float r1sq, float idr, float& z, float& f0, float& f1, float& f2) {
    float az = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f;
    if (dim == 3) {
#pragma omp simd reduction(+ : az, a0, a1, a2)
        for (int64_t q = rs; q < re; ++q) {
            const float d0 = y0 - S0[q], d1 = y1 - S1[q], d2 = y2 - S2[q];
            const float r2 = d0 * d0 + d1 * d1 + d2 * d2;
            const float k = 1.f / (1.f + r2);
            const float u = std::min(std::max((r2 - r0sq) * idr, 0.f), 1.f);
            const float kw = r2 < r1sq ? k * (1.f - u * u * u * (u * (6.f * u - 15.f) + 10.f)) : 0.f;
            const float kk = kw * k;
            az += kw; a0 += kk * d0; a1 += kk * d1; a2 += kk * d2;
        }
    } else {
#pragma omp simd reduction(+ : az, a0, a1)
        for (int64_t q = rs; q < re; ++q) {
            const float d0 = y0 - S0[q], d1 = y1 - S1[q];
            const float r2 = d0 * d0 + d1 * d1;
            const float k = 1.f / (1.f + r2);
            const float u = std::min(std::max((r2 - r0sq) * idr, 0.f), 1.f);
            const float kw = r2 < r1sq ? k * (1.f - u * u * u * (u * (6.f * u - 15.f) + 10.f)) : 0.f;
            const float kk = kw * k;
            az += kw; a0 += kk * d0; a1 += kk * d1;
        }
    }
    z += az; f0 += a0; f1 += a1; f2 += a2;
}

static inline int64_t cell_of(float v, double lo, double inv_cs) {
    const double c = std::floor(((double)v - lo) * inv_cs);
    return (int64_t)std::min(std::max(c, -4.0), 2147483000.0);
}

}  // namespace tf

// Near field of the near/far split of the fitted map's repulsion, at m target positions yq [m, dim] (dim 2 or 3).
// The n fitted points are given in cell order, one array per axis (src [dim][n]); cells of size cs = r1 / 2, nc [dim]
// per axis from lo [dim], row-major, start [cells + 1] the first point of every cell. The pairs of a target closer
// than r1 lie in the 5^dim cells around its own; along the last axis these are one contiguous run.
// out [m, 1 + dim]: sum k (1 - S), sum k^2 (1 - S) (y - y_j).
void an_tf_near(int dim, int64_t m, const float* yq, const float* src, int64_t n, const int64_t* start, const int32_t* nc,
                const double* lo, double cs, float r0sq, float r1sq, float* out, int T) {
    const float idr = 1.f / std::max(r1sq - r0sq, 1e-30f);
    const float* S0 = src; const float* S1 = src + n; const float* S2 = dim == 3 ? src + 2 * n : nullptr;
    const double inv = 1.0 / cs;
    const int64_t n0 = nc[0], n1 = nc[1], n2 = dim == 3 ? nc[2] : 1;
#pragma omp parallel for schedule(dynamic, 64) num_threads(T)
    for (int64_t i = 0; i < m; ++i) {
        const float y0 = yq[dim * i], y1 = yq[dim * i + 1], y2 = dim == 3 ? yq[dim * i + 2] : 0.f;
        const int64_t c0 = tf::cell_of(y0, lo[0], inv), c1 = tf::cell_of(y1, lo[1], inv), c2 = dim == 3 ? tf::cell_of(y2, lo[2], inv) : 0;
        float z = 0.f, f0 = 0.f, f1 = 0.f, f2 = 0.f;
        if (dim == 3) {
            const int64_t l = std::max<int64_t>(0, c2 - 2), u = std::min<int64_t>(n2 - 1, c2 + 2);
            if (l <= u)
                for (int64_t ax = std::max<int64_t>(0, c0 - 2); ax <= std::min<int64_t>(n0 - 1, c0 + 2); ++ax)
                    for (int64_t ay = std::max<int64_t>(0, c1 - 2); ay <= std::min<int64_t>(n1 - 1, c1 + 2); ++ay) {
                        const int64_t row = (ax * n1 + ay) * n2;
                        tf::near_run(3, S0, S1, S2, start[row + l], start[row + u + 1], y0, y1, y2, r0sq, r1sq, idr, z, f0, f1, f2);
                    }
        } else {
            const int64_t l = std::max<int64_t>(0, c1 - 2), u = std::min<int64_t>(n1 - 1, c1 + 2);
            if (l <= u)
                for (int64_t ax = std::max<int64_t>(0, c0 - 2); ax <= std::min<int64_t>(n0 - 1, c0 + 2); ++ax)
                    tf::near_run(2, S0, S1, S2, start[ax * n1 + l], start[ax * n1 + u + 1], y0, y1, y2, r0sq, r1sq, idr, z, f0, f1, f2);
        }
        float* o = out + (1 + dim) * i;
        o[0] = z; o[1] = f0; o[2] = f1; if (dim == 3) o[3] = f2;
    }
}

// The window polish of fit for new rows, one rotation of the windows (_transform.refine_np; 2-D maps).
// y [m, 2] is moved in place. Row i: window members[leaf[i]] (wmax ids of fitted points, -1: none), window scale
// h[i], its k data neighbours inside the window nb [m, k] with weights w [m, k] (0: none), kernel exponent nu[i].
// In window units from the row's start: attraction to the neighbours, repulsion (rep) from every member, tether.
void an_tf_refine(int64_t m, float* y, const float* yr, const int32_t* members, int wmax, const int64_t* leaf, const float* h,
                  const int32_t* nb, const float* w, const float* nu, int k, int steps, float lr, float tether, float rep, int T) {
#pragma omp parallel num_threads(T)
    {
        std::vector<float> wx((size_t)wmax), wy((size_t)wmax), nx((size_t)k), ny((size_t)k);
#pragma omp for schedule(dynamic, 16)
        for (int64_t i = 0; i < m; ++i) {
            const float y0 = y[2 * i], y1 = y[2 * i + 1], ih = 1.f / h[i], v_ = nu[i];
            const int32_t* mem = members + leaf[i] * (int64_t)wmax;
            int s = 0;
            for (int c = 0; c < wmax; ++c) if (mem[c] >= 0) { wx[s] = (yr[2 * (int64_t)mem[c]] - y0) * ih; wy[s] = (yr[2 * (int64_t)mem[c] + 1] - y1) * ih; ++s; }
            for (int c = 0; c < k; ++c) { const int64_t j = nb[i * k + c]; nx[c] = (yr[2 * j] - y0) * ih; ny[c] = (yr[2 * j + 1] - y1) * ih; }
            const float* const ax = wx.data(); const float* const ay = wy.data();
            float zx = 0.f, zy = 0.f, mx = 0.f, my = 0.f, v = 0.f;
            for (int t = 0; t < steps; ++t) {
                float rx = 0.f, ry = 0.f;
#pragma omp simd reduction(+ : rx, ry)
                for (int c = 0; c < s; ++c) {
                    const float dx = zx - ax[c], dy = zy - ay[c]; float r = dx * dx + dy * dy; r = r < 1e-12f ? 1e-12f : r;
                    const float p = wp::exp2f_(v_ * wp::log2f_(r)), q = 1.f / (1.f + p), g = v_ * p / r * q * q;
                    rx += g * dx; ry += g * dy;
                }
                float fx = 0.f, fy = 0.f;
                for (int c = 0; c < k; ++c) {
                    const float dx = zx - nx[c], dy = zy - ny[c]; float r = dx * dx + dy * dy; r = r < 1e-12f ? 1e-12f : r;
                    const float p = wp::exp2f_(v_ * wp::log2f_(r)), g = w[i * k + c] * v_ * p / r / (1.f + p);
                    fx += g * dx; fy += g * dy;
                }
                fx += tether * zx - rep * rx; fy += tether * zy - rep * ry;
                mx = 0.8f * mx + 0.2f * fx; my = 0.8f * my + 0.2f * fy;
                v = 0.95f * v + 0.05f * (fx * fx + fy * fy);
                const float u = (float)t / steps, c_ = lr * (1.f - u * u) / (std::sqrt(v) + 1e-6f);
                zx -= c_ * mx; zy -= c_ * my;
            }
            y[2 * i] = y0 + zx * h[i]; y[2 * i + 1] = y1 + zy * h[i];
        }
    }
}
