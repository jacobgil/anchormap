// CPU engine setup kernels (C ABI, OpenMP): the former numba functions of anchormap._cpu_fast / _cpu_setup.
// Included inside the extern "C" block of anchor_native.cpp. Random draws stay in numpy (permutations passed in).

// ---- affinities -------------------------------------------------------------------------------------------------
// exp(-x) for x >= 0 to about 2e-7 relative, in a form compilers vectorise
static inline float expn_(float x) {
    float t = -1.4426950409f * x; t = t < -126.0f ? -126.0f : t;
    const int32_t e = (int32_t)(t - 0.5f); const float f = t - (float)e;
    const float p = 1.0f + f * (0.6931471806f + f * (0.2402265070f + f * (0.0555041087f + f * (0.0096181291f + f * (0.0013333558f + f * 0.0001540353f)))));
    union { int32_t i; float f; } u{(e + 127) << 23};
    return p * u.f;
}

// t-SNE affinities per row, rows sum to k. Binary search on the precision in units of the row's mean squared distance
// (float arithmetic at any scale), until the entropy is within 1e-5 of the target or 48 steps.
void an_perplexity_rows(int64_t n, int k, const float* dist, double perplexity, float* out, int nthreads) {
    const float target = (float)std::log(perplexity);
#pragma omp parallel num_threads(nthreads)
    {
        std::vector<float> D((size_t)k);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const float* d = dist + i * k; float* dj = D.data(); float* o = out + i * k;
            const double d0 = (double)d[0] * d[0]; double mean = 0.0;
            for (int j = 0; j < k; ++j) mean += (double)d[j] * d[j] - d0;
            mean /= k;
            if (!(mean > 0)) { for (int j = 0; j < k; ++j) o[j] = 1.0f; continue; }      // all neighbours equally far
            for (int j = 0; j < k; ++j) dj[j] = (float)std::max(((double)d[j] * d[j] - d0) / mean, 0.0);
            float lo = 0.0f, hi = -1.0f, beta = 1.0f;                // hi < 0: no upper bound yet
            for (int it = 0; it < 48; ++it) {
                float z = 0.0f, hs = 0.0f;
#pragma omp simd reduction(+ : z, hs)
                for (int j = 0; j < k; ++j) { const float e = expn_(dj[j] * beta); z += e; hs += e * dj[j]; }
                const float h = std::log(z) + beta * hs / z;         // entropy of p = e / z
                if (std::fabs(h - target) < 1e-5f) break;
                if (h > target) lo = beta; else hi = beta;
                if (hi < 0 && beta > 1e12f) break;                   // ties: more nearest points than the perplexity
                beta = hi < 0 ? beta * 2 : (lo + hi) / 2;
            }
            float z = 0.0f;
#pragma omp simd reduction(+ : z)
            for (int j = 0; j < k; ++j) { o[j] = expn_(dj[j] * beta); z += o[j]; }
            const float sc = (float)k / z;
            for (int j = 0; j < k; ++j) o[j] *= sc;
        }
    }
}

// UMAP membership strengths on the first kk columns of each row (stride k): exp(-(d - rho) / sigma), sum = log2(kk).
void an_fuzzy_rows(int64_t n, int k, const float* dist, int kk, float* out, int nthreads) {
    const float target = std::log2((float)kk);
#pragma omp parallel num_threads(nthreads)
    {
        std::vector<float> D((size_t)kk);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const float* d = dist + i * k; float* r = D.data(); double mean = 0.0;
            for (int j = 0; j < kk; ++j) mean += std::max((double)d[j] - d[0], 0.0);
            mean = mean > 0 ? mean / kk : 1.0;
            for (int j = 0; j < kk; ++j) r[j] = (float)(std::max((double)d[j] - d[0], 0.0) / mean);
            float lo = 0.0f, hi = -1.0f, beta = 1.0f;                // beta = mean / sigma
            for (int it = 0; it < 48; ++it) {
                float s = 0.0f;
#pragma omp simd reduction(+ : s)
                for (int j = 0; j < kk; ++j) s += expn_(r[j] * beta);
                if (std::fabs(s - target) < 1e-5f) break;
                if (s > target) lo = beta; else hi = beta;
                if (hi < 0 && beta > 1e12f) break;
                beta = hi < 0 ? beta * 2 : (lo + hi) / 2;
            }
            float* o = out + i * k;
            for (int j = 0; j < k; ++j) o[j] = j < kk ? expn_(r[j] * beta) : 0.f;
        }
    }
}

// All-pairs shortest paths in a sparse undirected graph (CSR, weights >= 0): Dijkstra from every node; G [k, k], infinity
// where there is no path.
void an_paths(int k, const int32_t* rowptr, const int32_t* col, const double* w, double* G, int nthreads) {
#pragma omp parallel num_threads(nthreads)
    {
        typedef std::pair<double, int> Q; std::vector<Q> h;
#pragma omp for schedule(dynamic, 8)
        for (int s = 0; s < k; ++s) {
            double* d = G + (size_t)s * k;
            std::fill(d, d + k, INFINITY); d[s] = 0; h.clear(); h.push_back(Q(0.0, s));
            while (!h.empty()) {
                std::pop_heap(h.begin(), h.end(), std::greater<Q>()); const Q q = h.back(); h.pop_back();
                if (q.first > d[q.second]) continue;
                for (int e = rowptr[q.second]; e < rowptr[q.second + 1]; ++e) {
                    const double t = q.first + w[e];
                    if (t < d[col[e]]) { d[col[e]] = t; h.push_back(Q(t, col[e])); std::push_heap(h.begin(), h.end(), std::greater<Q>()); }
                }
            }
        }
    }
}

// Symmetrised kNN graph p_ij = (1 - b) (w_ij + w_ji) / 2 + b sqrt(w_ij w_ji) (one-sided edges: geometric part 0), as
// CSR rows sorted by column; edges below 1e-3 x the mean dropped. Outputs sized 2 n k; returns the edge count.
int64_t an_sym_blend(int64_t n, int k, const int64_t* idx, const double* w, double b, int64_t* rowptr_out,
                     int32_t* col_out, float* val_out, int32_t* ei_out, int nthreads) {
    std::vector<int64_t> deg((size_t)n, k);
    for (int64_t e = 0; e < n * k; ++e) deg[(size_t)idx[e]] += 1;
    std::vector<int64_t> rp((size_t)n + 1, 0);
    for (int64_t i = 0; i < n; ++i) rp[i + 1] = rp[i] + deg[i];
    const int64_t tot = rp[n];
    std::vector<int32_t> col((size_t)tot); std::vector<double> val((size_t)tot), sq((size_t)tot);      // int32: n < 2^31
    std::vector<int64_t> pos(rp.begin(), rp.end() - 1);
    for (int64_t i = 0; i < n; ++i)
        for (int t = 0; t < k; ++t) {
            const int64_t j = idx[i * k + t]; const double v = w[i * k + t];
            col[pos[i]] = (int32_t)j; val[pos[i]] = v; sq[pos[i]] = v * v; pos[i]++;
            col[pos[j]] = (int32_t)i; val[pos[j]] = v; sq[pos[j]] = v * v; pos[j]++;
        }
    std::vector<int64_t> cnt((size_t)n);
    double vsum = 0.0;
#pragma omp parallel num_threads(nthreads)
    {
        std::vector<int64_t> ord; std::vector<int32_t> c2; std::vector<double> v2, q2;
#pragma omp for schedule(dynamic, 256) reduction(+ : vsum)
        for (int64_t i = 0; i < n; ++i) {
            const int64_t a = rp[i], m0 = rp[i + 1] - a;
            ord.resize((size_t)m0);
            for (int64_t t = 0; t < m0; ++t) ord[t] = t;
            std::stable_sort(ord.begin(), ord.end(), [&](int64_t u, int64_t v) { return col[a + u] < col[a + v]; });
            c2.resize((size_t)m0); v2.resize((size_t)m0); q2.resize((size_t)m0);
            for (int64_t t = 0; t < m0; ++t) { c2[t] = col[a + ord[t]]; v2[t] = val[a + ord[t]]; q2[t] = sq[a + ord[t]]; }
            int64_t m = 0;
            for (int64_t t = 0; t < m0; ++t) {
                if (m > 0 && c2[t] == col[a + m - 1]) { val[a + m - 1] += v2[t]; sq[a + m - 1] += q2[t]; }
                else { col[a + m] = c2[t]; val[a + m] = v2[t]; sq[a + m] = q2[t]; ++m; }
            }
            for (int64_t t = 0; t < m; ++t) {
                const double s_ = val[a + t]; const double g = std::sqrt(std::max((s_ * s_ - sq[a + t]) * 0.5, 0.0));
                const double v = (1.0 - b) * s_ * 0.5 + b * g;
                val[a + t] = v; vsum += v;
            }
            cnt[i] = m;
        }
    }
    int64_t ce = 0; for (int64_t i = 0; i < n; ++i) ce += cnt[i];
    const double thr = 1e-3 * (vsum / (double)std::max<int64_t>(ce, 1));
    rowptr_out[0] = 0;
    for (int64_t i = 0; i < n; ++i) {
        int64_t kept = 0;
        for (int64_t t = 0; t < cnt[i]; ++t) kept += val[rp[i] + t] > thr;
        rowptr_out[i + 1] = rowptr_out[i] + kept;
    }
#pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int64_t i = 0; i < n; ++i) {
        int64_t p = rowptr_out[i];
        for (int64_t t = 0; t < cnt[i]; ++t) {
            const double v = val[rp[i] + t];
            if (v > thr) { col_out[p] = col[rp[i] + t]; val_out[p] = (float)v; ei_out[p] = (int32_t)i; ++p; }
        }
    }
    return rowptr_out[n];
}

// ---- SMACOF -----------------------------------------------------------------------------------------------------
// iters Guttman updates y <- Vp B(y) y (y [k][2] float64, in place).
// an_smacof for 3-D layouts (n_components=3)
void an_smacof3(int k, const double* W, const double* d, double* y, const double* Vp, double floor, int iters, int nthreads) {
    std::vector<double> wd((size_t)k * k), by((size_t)3 * k), yc((size_t)3 * k);
#pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int i = 0; i < k; ++i) for (int j = 0; j < k; ++j) wd[(size_t)i * k + j] = j == i ? 0.0 : W[(size_t)i * k + j] * d[(size_t)i * k + j];
    for (int it = 0; it < iters; ++it) {
        for (int j = 0; j < 3 * k; ++j) yc[j] = y[j];
#pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int i = 0; i < k; ++i) {
            double s0 = 0, s1 = 0, s2 = 0; const double a0 = yc[3 * i], a1 = yc[3 * i + 1], a2 = yc[3 * i + 2];
            const double* wr = wd.data() + (size_t)i * k;
            for (int j = 0; j < k; ++j) {
                const double e0 = a0 - yc[3 * j], e1 = a1 - yc[3 * j + 1], e2 = a2 - yc[3 * j + 2];
                const double ww = wr[j] / std::max(std::sqrt(e0 * e0 + e1 * e1 + e2 * e2), floor);
                s0 += ww * e0; s1 += ww * e1; s2 += ww * e2;
            }
            by[3 * i] = s0; by[3 * i + 1] = s1; by[3 * i + 2] = s2;
        }
#pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int i = 0; i < k; ++i) {
            double s0 = 0, s1 = 0, s2 = 0; const double* vr = Vp + (size_t)i * k;
            for (int j = 0; j < k; ++j) { s0 += vr[j] * by[3 * j]; s1 += vr[j] * by[3 * j + 1]; s2 += vr[j] * by[3 * j + 2]; }
            y[3 * i] = s0; y[3 * i + 1] = s1; y[3 * i + 2] = s2;
        }
    }
}

// Guttman updates of the 2-D start layout in float32 (for speed); the positions are read and written as float64.
void an_smacof(int k, const double* W, const double* d, double* y, const double* Vp, double floor, int iters, int nthreads) {
    std::vector<float> wd((size_t)k * k), vp((size_t)k * k), by((size_t)2 * k), y0((size_t)k), y1((size_t)k);
#pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int i = 0; i < k; ++i) for (int j = 0; j < k; ++j) {
        wd[(size_t)i * k + j] = j == i ? 0.f : (float)(W[(size_t)i * k + j] * d[(size_t)i * k + j]);
        vp[(size_t)i * k + j] = (float)Vp[(size_t)i * k + j];
    }
    const float fl = (float)floor;
    for (int j = 0; j < k; ++j) { y0[j] = (float)y[2 * j]; y1[j] = (float)y[2 * j + 1]; }
#pragma omp parallel num_threads(nthreads)
    for (int it = 0; it < iters; ++it) {
#pragma omp for schedule(static)
        for (int i = 0; i < k; ++i) {
            float s0 = 0, s1 = 0; const float a0 = y0[i], a1 = y1[i]; const float* wr = wd.data() + (size_t)i * k;
#pragma omp simd reduction(+ : s0, s1)
            for (int j = 0; j < k; ++j) {
                const float e0 = a0 - y0[j], e1 = a1 - y1[j];
                const float ww = wr[j] / std::max(std::sqrt(e0 * e0 + e1 * e1), fl);
                s0 += ww * e0; s1 += ww * e1;
            }
            by[2 * i] = s0; by[2 * i + 1] = s1;
        }
#pragma omp for schedule(static)
        for (int i = 0; i < k; ++i) {
            float s0 = 0, s1 = 0; const float* vr = vp.data() + (size_t)i * k;
#pragma omp simd reduction(+ : s0, s1)
            for (int j = 0; j < k; ++j) { s0 += vr[j] * by[2 * j]; s1 += vr[j] * by[2 * j + 1]; }
            y0[i] = s0; y1[i] = s1;
        }
    }
    for (int j = 0; j < k; ++j) { y[2 * j] = y0[j]; y[2 * j + 1] = y1[j]; }
}

// ---- e-means (mini-batch k-means with EMA statistics) ------------------------------------------------------------
// out[i] = argmin_j |x_i - c_j|^2 via |c_j|^2 - 2 x_i.c_j (float32); the first of equal minima.
extern "C++" {
// products of R rows a (stride D) with the 16 centres of a panel p [D][16]: v[r][j] = cn[j] - 2 a_r.c_j
template <int R> static inline void em_block(const float* a, const float* p, const float* cn, int D, float* v, int S) {
    using namespace sv;
    vf q[R][2]; for (int r = 0; r < R; ++r) q[r][0] = q[r][1] = set(0.f);
    for (int t = 0; t < D; ++t) {
        const vf c0 = load(p + 16 * t), c1 = load(p + 16 * t + 8);
        for (int r = 0; r < R; ++r) { const vf x = set(a[r * (int64_t)D + t]); q[r][0] = fma(x, c0, q[r][0]); q[r][1] = fma(x, c1, q[r][1]); }
    }
    const vf two = set(2.f);
    for (int r = 0; r < R; ++r) { store(v + r * S, fnma(two, q[r][0], load(cn))); store(v + r * S + 8, fnma(two, q[r][1], load(cn + 8))); }
}
}
static void em_assign(const float* x, int64_t n, int D, const float* c, int k, int64_t* out, int nthreads) {
    const int S = (k + 15) / 16 * 16;
    std::vector<float> cn((size_t)S, INFINITY), pan((size_t)D * S, 0.f);
    for (int j = 0; j < k; ++j) { float s = 0.f; for (int t = 0; t < D; ++t) { const float u = c[(size_t)j * D + t]; s += u * u; pan[(size_t)(j / 16 * 16) * D + 16 * t + j % 16] = u; } cn[j] = s; }
    const int64_t BL = 64, blocks = (n + BL - 1) / BL;       // rows per panel pass: the panel stays in the first-level cache
#pragma omp parallel num_threads(nthreads)
    {
        std::vector<float> v((size_t)BL * S);
#pragma omp for schedule(static)
        for (int64_t b = 0; b < blocks; ++b) {
            const int64_t i0 = b * BL; const int m = (int)std::min(BL, n - i0); const float* xb = x + i0 * D;
            for (int j = 0; j < S; j += 16) {
                const float* p = pan.data() + (size_t)j * D; int r = 0;
                for (; r + 4 <= m; r += 4) em_block<4>(xb + r * (int64_t)D, p, cn.data() + j, D, v.data() + (size_t)r * S + j, S);
                for (; r < m; ++r) em_block<1>(xb + r * (int64_t)D, p, cn.data() + j, D, v.data() + (size_t)r * S + j, S);
            }
            for (int r = 0; r < m; ++r) {
                const float* u = v.data() + (size_t)r * S; float q[8]; sv::vf lo = sv::load(u);
                for (int j = 8; j < S; j += 8) lo = sv::min(lo, sv::load(u + j));
                sv::store(q, lo); const float best = *std::min_element(q, q + 8); int j = 0; while (j < k - 1 && u[j] != best) ++j;
                out[i0 + r] = j;
            }
        }
    }
}

void an_assign(const float* x, int64_t n, int D, const float* c, int k, int64_t* out, int nthreads) {
    em_assign(x, n, D, c, k, out, nthreads);
}

// Epochs of e-means on the rows base[rows[q]] (rows = null: base itself, nr = its row count). c [k][D], N [k], S [k][D]
// in place; perms [epochs][nr]. Distinct base rows are assigned once per batch step when rows repeat a small base.
void an_emeans_epochs(const float* base, int64_t nb, int D, const int64_t* rows, int64_t nr, const int64_t* perms,
                      int epochs, int batch, float* c, float* N, float* S, int k, int nthreads) {
    const int64_t steps = (int64_t)epochs * std::max<int64_t>(1, nr / batch); int64_t t = 0;
    std::vector<int64_t> ab((size_t)(rows ? nb : std::min<int64_t>(batch, nr)));
    std::vector<float> cnt((size_t)k), sm((size_t)k * D), bx;
    if (!rows) bx.resize((size_t)std::min<int64_t>(batch, nr) * D);
    const int64_t stop = nr >= batch ? nr - batch + 1 : 1;
    for (int ep = 0; ep < epochs; ++ep) {
        const int64_t* perm = perms + (int64_t)ep * nr;
        for (int64_t s = 0; s < stop; s += batch) {
            const int64_t bsz = std::min<int64_t>(batch, nr - s);
            std::fill(cnt.begin(), cnt.end(), 0.f); std::fill(sm.begin(), sm.end(), 0.f);
            if (rows) {
                em_assign(base, nb, D, c, k, ab.data(), nthreads);           // every distinct row once
                for (int64_t q = 0; q < bsz; ++q) {
                    const int64_t r = rows[perm[s + q]]; const int64_t j = ab[r]; cnt[j] += 1.f;
                    for (int u = 0; u < D; ++u) sm[(size_t)j * D + u] += base[r * D + u];
                }
            } else {
                for (int64_t q = 0; q < bsz; ++q) std::memcpy(bx.data() + q * D, base + perm[s + q] * D, sizeof(float) * D);
                em_assign(bx.data(), bsz, D, c, k, ab.data(), nthreads);
                for (int64_t q = 0; q < bsz; ++q) {
                    const int64_t j = ab[q]; cnt[j] += 1.f;
                    for (int u = 0; u < D; ++u) sm[(size_t)j * D + u] += bx[q * D + u];
                }
            }
            const double alpha = 0.5 * (0.1 + 0.9 * 0.5 * (1 + std::cos(M_PI * (double)t / (double)steps))); ++t;
            const float al = (float)alpha;
            for (int j = 0; j < k; ++j) {
                N[j] = (1 - al) * N[j] + al * cnt[j];
                for (int u = 0; u < D; ++u) {
                    S[(size_t)j * D + u] = (1 - al) * S[(size_t)j * D + u] + al * sm[(size_t)j * D + u];
                    c[(size_t)j * D + u] = S[(size_t)j * D + u] / std::max(N[j], 1e-10f);
                }
            }
        }
    }
}

// Per-label sums (float64) and counts of the rows x[rows[q]] (rows = null: all n rows of x).
void an_group_sums(const float* x, int64_t n, int D, const int64_t* rows, const int64_t* lab, int k, double* sm, double* cnt) {
    std::memset(sm, 0, sizeof(double) * (size_t)k * D); std::memset(cnt, 0, sizeof(double) * (size_t)k);
    for (int64_t q = 0; q < n; ++q) {
        const int64_t r = rows ? rows[q] : q; const int64_t j = lab[q]; cnt[j] += 1.0;
        for (int u = 0; u < D; ++u) sm[(size_t)j * D + u] += x[r * D + u];
    }
}

// ---- rigid moves: kNN edges leaving the clusters of lab -----------------------------------------------------------
int64_t an_cross_edges(int64_t n, const int64_t* lab, const int64_t* rowptr, const int32_t* col, const float* P, int kl,
                       int32_t* ce, int32_t* cj, float* cp, int32_t* pid, int nthreads) {
    std::vector<int64_t> cnt((size_t)nthreads + 1, 0);
    const int64_t chunk = (n + nthreads - 1) / nthreads;
#pragma omp parallel for num_threads(nthreads)
    for (int t = 0; t < nthreads; ++t) {
        int64_t c = 0;
        for (int64_t i = t * chunk; i < std::min(n, (t + 1) * chunk); ++i)
            for (int64_t e = rowptr[i]; e < rowptr[i + 1]; ++e) c += lab[col[e]] != lab[i];
        cnt[t + 1] = c;
    }
    for (int t = 0; t < nthreads; ++t) cnt[t + 1] += cnt[t];
#pragma omp parallel for num_threads(nthreads)
    for (int t = 0; t < nthreads; ++t) {
        int64_t p = cnt[t];
        for (int64_t i = t * chunk; i < std::min(n, (t + 1) * chunk); ++i) {
            const int64_t a = lab[i];
            for (int64_t e = rowptr[i]; e < rowptr[i + 1]; ++e) {
                const int64_t b = lab[col[e]];
                if (b != a) { ce[p] = (int32_t)i; cj[p] = col[e]; cp[p] = P[e]; pid[p] = (int32_t)(a * kl + b); ++p; }
            }
        }
    }
    return cnt[nthreads];
}

// ---- kNN re-rank: exact full-space distances of candidate lists, k best ------------------------------------------
void an_knn_rerank(const float* X, int64_t n, int D, const int64_t* I, int kc, int k, int64_t* out, float* od, int nthreads) {
#pragma omp parallel num_threads(nthreads)
    {
        std::vector<float> d((size_t)kc); std::vector<int> o((size_t)kc);
#pragma omp for schedule(dynamic, 256)
        for (int64_t i = 0; i < n; ++i) {
            const float* xi = X + i * D;
            for (int j = 0; j < kc; ++j) {
                const int64_t c = I[i * kc + j];
                if (c < 0 || c == i) { d[j] = INFINITY; continue; }
                const float* xc = X + c * D; float s = 0.f;
#pragma omp simd reduction(+ : s)
                for (int t = 0; t < D; ++t) { const float e = xi[t] - xc[t]; s += e * e; }
                d[j] = s;
            }
            for (int j = 0; j < kc; ++j) o[j] = j;
            std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int a, int b) { return d[a] < d[b] || (d[a] == d[b] && a < b); });
            for (int j = 0; j < k; ++j) { out[i * k + j] = I[i * kc + o[j]]; od[i * k + j] = std::sqrt(d[o[j]]); }
        }
    }
}

// ---- search of an HNSW graph (built by FAISS) for every one of its own points ------------------------------------
// The search of the HNSW paper as FAISS does it: greedy descent through the upper levels, then on level 0 the ef nearest points seen so far
// are kept and expanded nearest first until all of them have been. Same points visited, so the same neighbours up to equal distances.
// x [n][D]; links, off, cum: FAISS's neighbour table (the links of point i at level l: links[off[i] + cum[l] .. off[i] + cum[l + 1]), -1 ends
// them early). idx, dist [n][k]: neighbours nearest first, the point itself left out. Returns the number of points for which fewer than
// k + 1 points were found; idx[i][0] = -1 for them.
int64_t an_hnsw_search(const float* x, int64_t n, int D, const int32_t* links, const uint64_t* off, const int32_t* cum, int32_t entry, int top, int ef, int k,
                       int64_t* idx, float* dist, int nthreads) {
    using namespace sv;
    const int S = up(D); std::vector<float> pad;
    if (S != D) {                       // rows filled up to whole vectors
        pad.assign((size_t)n * S, 0.f);
#pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int64_t i = 0; i < n; ++i) std::memcpy(pad.data() + (size_t)i * S, x + i * D, sizeof(float) * D);
        x = pad.data();
    }
    ef = std::max(ef, k + 1);
    int widest = 0; for (int l = 0; l <= top; ++l) widest = std::max(widest, cum[l + 1] - cum[l]);
    int64_t lacking = 0; const uint32_t DONE = 1u << 31;
#pragma omp parallel num_threads(nthreads) reduction(+ : lacking)
    {
        std::vector<uint8_t> seen((size_t)n, 0); uint8_t mark = 0;
        std::vector<uint64_t> beam((size_t)ef + 1);             // distance (its bits sort as integers) and id, ascending; top bit of the id: expanded
        std::vector<int32_t> id((size_t)widest + 4); std::vector<float> ds((size_t)widest + 4);
        auto many = [&](const float* q, int m) {                 // squared distances of q to the points id[0..m)
            for (int c = m; c < (m + 3) / 4 * 4; ++c) id[c] = id[m - 1];
            for (int c = 0; c < m; c += 4) {
                const float* p[4]; vf a[4]; for (int u = 0; u < 4; ++u) { p[u] = x + (int64_t)id[c + u] * S; a[u] = set(0.f); }
                for (int t = 0; t < S; t += 8) { const vf v = load(q + t); for (int u = 0; u < 4; ++u) { const vf e = v - load(p[u] + t); a[u] = fma(e, e, a[u]); } }
                for (int u = 0; u < 4; ++u) ds[c + u] = sum(a[u]);
            }
        };
        auto fetch = [&](int32_t j) { const char* p = (const char*)(x + (int64_t)j * S); for (int b = 0; b < S * 4; b += 64) __builtin_prefetch(p + b); };
#pragma omp for schedule(dynamic, 128)
        for (int64_t i = 0; i < n; ++i) {
            const float* q = x + i * S; int32_t at = entry; id[0] = at; many(q, 1); float da = ds[0];
            for (int l = top; l >= 1; --l) for (;;) {
                const int32_t from = at, *b = links + off[at] + cum[l]; int m = 0;
                for (int c = 0; c < cum[l + 1] - cum[l] && b[c] >= 0; ++c) { id[m++] = b[c]; fetch(b[c]); }
                if (m) many(q, m);
                for (int c = 0; c < m; ++c) if (ds[c] < da) { da = ds[c]; at = id[c]; }
                if (at == from) break;
            }
            if (++mark == 0) { std::fill(seen.begin(), seen.end(), (uint8_t)0); mark = 1; }
            auto key = [](float d, int32_t j) { uint32_t u; std::memcpy(&u, &d, 4); return (uint64_t)u << 32 | (uint32_t)j; };
            int m = 1, cur = 0; beam[0] = key(da, at); seen[at] = mark; uint32_t worst = 0xffffffffu;
            while (cur < m) {
                if ((uint32_t)beam[cur] & DONE) { ++cur; continue; }
                const int32_t v = (int32_t)(uint32_t)beam[cur]; beam[cur] |= DONE; ++cur;
                const int32_t* b = links + off[v]; const int nb = cum[1]; int c = 0;
                for (int e = 0; e < nb && b[e] >= 0; ++e) { const int32_t j = b[e]; if (seen[j] != mark) { seen[j] = mark; id[c++] = j; fetch(j); } }
                if (!c) continue;
                for (int e = cur; e < m; ++e) if (!((uint32_t)beam[e] & DONE)) { __builtin_prefetch(links + off[(uint32_t)beam[e]]); break; }       // likely the next one
                many(q, c);
                for (int e = 0; e < c; ++e) {
                    uint32_t u; std::memcpy(&u, &ds[e], 4); if (u >= worst) continue;
                    const uint64_t kv = (uint64_t)u << 32 | (uint32_t)id[e];
                    const uint64_t* p = beam.data(); int len = m;                 // first entry farther than the new one
                    while (len > 1) { const int h = len / 2; p += (uint32_t)(p[h - 1] >> 32) <= u ? h : 0; len -= h; }
                    const int pos = (int)(p - beam.data()) + ((uint32_t)(*p >> 32) <= u);
                    if (m < ef) ++m;
                    std::memmove(&beam[pos + 1], &beam[pos], sizeof(uint64_t) * (m - 1 - pos)); beam[pos] = kv;
                    if (m == ef) worst = (uint32_t)(beam[m - 1] >> 32);
                    if (pos < cur) cur = pos;
                }
            }
            if (m < k + 1) { idx[i * k] = -1; ++lacking; continue; }
            int o = 0;
            for (int c = 0; c <= k && o < k; ++c) {
                const uint32_t j = (uint32_t)beam[c] & ~DONE; if ((int64_t)j == i) continue;
                const uint32_t u = (uint32_t)(beam[c] >> 32); float d; std::memcpy(&d, &u, 4); idx[i * k + o] = j; dist[i * k + o] = std::sqrt(d); ++o;
            }
        }
    }
    return lacking;
}
