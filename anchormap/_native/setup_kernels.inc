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
int64_t an_sym_blend(int64_t n, int k, const int64_t* idx, const double* w, double b_, int64_t* rowptr_out,
                     int32_t* col_out, float* val_out, int32_t* ei_out, int nthreads) {
    // incoming edges of every point, in the order of their sources
    std::vector<int64_t> rin((size_t)n + 1, 0), rp((size_t)n + 1, 0), cnt((size_t)n);
    for (int64_t e = 0; e < n * k; ++e) ++rin[(size_t)idx[e] + 1];
    for (int64_t i = 0; i < n; ++i) { rin[i + 1] += rin[i]; rp[i + 1] = rin[i + 1] + (i + 1) * k; }
    RawVec<int32_t> src((size_t)(n * k)); RawVec<double> vin((size_t)(n * k));
    const int64_t tot = rp[n]; RawVec<int32_t> col((size_t)tot); RawVec<double> val((size_t)tot);      // int32: n < 2^31
    double vsum = 0.0;
#pragma omp parallel num_threads(nthreads)
    {
        const int t = omp_get_thread_num(), T = omp_get_num_threads(); const int64_t j0 = n * t / T, j1 = n * (t + 1) / T;      // every thread fills the lists of its own targets
        {
            std::vector<int64_t> pos(rin.begin() + j0, rin.begin() + j1);
            for (int64_t i = 0; i < n; ++i) for (int q = 0; q < k; ++q) { const int64_t j = idx[i * k + q]; if (j >= j0 && j < j1) { int64_t& p = pos[j - j0]; src[p] = (int32_t)i; vin[p] = w[i * k + q]; ++p; } }
        }
#pragma omp barrier
        std::vector<uint64_t> key((size_t)k);
#pragma omp for schedule(dynamic, 256) reduction(+ : vsum)
        for (int64_t i = 0; i < n; ++i) {       // outgoing and incoming edges merged by the other end
            for (int q = 0; q < k; ++q) key[q] = (uint64_t)idx[i * k + q] << 32 | (uint32_t)q;
            std::sort(key.begin(), key.end());
            int64_t p = rin[i], m = 0; const int64_t e = rin[i + 1]; int q = 0; int32_t* co = col.data() + rp[i]; double* vo = val.data() + rp[i];
            while (q < k || p < e) {
                const int32_t a = q < k ? (int32_t)(key[q] >> 32) : INT32_MAX, b = p < e ? src[p] : INT32_MAX, j = std::min(a, b); double s_ = 0.0, sq = 0.0;
                for (; q < k && (int32_t)(key[q] >> 32) == j; ++q) { const double v = w[i * k + (uint32_t)key[q]]; s_ += v; sq += v * v; }
                for (; p < e && src[p] == j; ++p) { s_ += vin[p]; sq += vin[p] * vin[p]; }
                const double g = std::sqrt(std::max((s_ * s_ - sq) * 0.5, 0.0)), v = (1.0 - b_) * s_ * 0.5 + b_ * g;
                co[m] = j; vo[m] = v; ++m; vsum += v;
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
// W, d and Vp are symmetric: their upper triangles are kept in blocks of four rows, and each entry serves both of its points.
void an_smacof(int k, const double* W, const double* d, double* y, const double* Vp, double floor, int iters, int nthreads) {
    using namespace sv;
    const int S = up(k), B = S / 4; std::vector<int64_t> at((size_t)B + 1, 0); auto from = [](int b) { return b * 4 / 8 * 8; };        // first column of block b
    for (int b = 0; b < B; ++b) at[b + 1] = at[b] + 4 * (S - from(b));
    std::vector<float> wd((size_t)at[B]), vp((size_t)at[B]), y0(S, 0.f), y1(S, 0.f), acc((size_t)nthreads * 2 * S, 0.f);
    auto own = [](int i, int j) { return j / 8 > i / 8; };                   // the entry also stands for (j, i); the 8 x 8 diagonal blocks are whole
#pragma omp parallel for schedule(dynamic, 8) num_threads(nthreads)
    for (int b = 0; b < B; ++b) for (int j = from(b); j < S; j += 8) for (int r = 0; r < 4; ++r) for (int l = 0; l < 8; ++l) {
        const int i = 4 * b + r, u = j + l; const int64_t e = at[b] + 4 * (int64_t)(j - from(b)) + 8 * r + l; const bool in = i < k && u < k; const size_t q = (size_t)i * k + u;
        wd[e] = !in || i == u ? 0.f : (float)(W[q] * d[q]); vp[e] = in ? (float)Vp[q] : 0.f;
    }
    const vf fl2 = set(std::max((float)(floor * floor), 1e-30f));
    for (int j = 0; j < k; ++j) { y0[j] = (float)y[2 * j]; y1[j] = (float)y[2 * j + 1]; }
    std::vector<int> cut((size_t)nthreads + 1, B); cut[0] = 0;               // equal shares of the entries
    for (int t = 1; t < nthreads; ++t) cut[t] = (int)(std::lower_bound(at.begin(), at.end(), at[B] * t / nthreads) - at.begin());
#pragma omp parallel num_threads(nthreads)
    {
        const int t = omp_get_thread_num(); float *f0 = acc.data() + (size_t)t * 2 * S, *f1 = f0 + S;
        // f += M(entry, difference or value) over the block rows of this thread, then the sum over the threads -> (o0, o1)
        auto gather = [&](float* o0, float* o1) {
#pragma omp barrier
#pragma omp for schedule(static)
            for (int j = 0; j < S; j += 8) {
                vf a = set(0.f), b = a;
                for (int u = 0; u < nthreads; ++u) { float *g0 = acc.data() + (size_t)u * 2 * S + j, *g1 = g0 + S; a = a + load(g0); b = b + load(g1); store(g0, set(0.f)); store(g1, set(0.f)); }
                store(o0 + j, a); store(o1 + j, b);
            }
        };
        for (int it = 0; it < iters; ++it) {
            for (int b = cut[t]; b < cut[t + 1]; ++b) {
                const float* w = wd.data() + at[b]; vf A[4], C[4], s0[4], s1[4];
                for (int r = 0; r < 4; ++r) { A[r] = set(y0[4 * b + r]); C[r] = set(y1[4 * b + r]); s0[r] = s1[r] = set(0.f); }
                for (int j = from(b); j < S; j += 8, w += 32) {
                    const vf p0 = load(y0.data() + j), p1 = load(y1.data() + j); vf g0 = load(f0 + j), g1 = load(f1 + j);
                    for (int r = 0; r < 4; ++r) {
                        const vf e0 = A[r] - p0, e1 = C[r] - p1, ww = load(w + 8 * r) * rsqrt(max(fma(e0, e0, e1 * e1), fl2)), h0 = ww * e0, h1 = ww * e1;
                        s0[r] = s0[r] + h0; s1[r] = s1[r] + h1; g0 = g0 - h0; g1 = g1 - h1;
                    }
                    if (own(4 * b, j)) { store(f0 + j, g0); store(f1 + j, g1); }
                }
                for (int r = 0; r < 4; ++r) { f0[4 * b + r] += sum(s0[r]); f1[4 * b + r] += sum(s1[r]); }
            }
            gather(y0.data(), y1.data());                                    // (the Guttman sums; the old positions are not needed again)
            for (int b = cut[t]; b < cut[t + 1]; ++b) {
                const float* v = vp.data() + at[b]; vf A[4], C[4], s0[4], s1[4];
                for (int r = 0; r < 4; ++r) { A[r] = set(y0[4 * b + r]); C[r] = set(y1[4 * b + r]); s0[r] = s1[r] = set(0.f); }
                for (int j = from(b); j < S; j += 8, v += 32) {
                    const vf p0 = load(y0.data() + j), p1 = load(y1.data() + j); vf g0 = load(f0 + j), g1 = load(f1 + j);
                    for (int r = 0; r < 4; ++r) {
                        const vf m = load(v + 8 * r);
                        s0[r] = fma(m, p0, s0[r]); s1[r] = fma(m, p1, s1[r]); g0 = fma(m, A[r], g0); g1 = fma(m, C[r], g1);
                    }
                    if (own(4 * b, j)) { store(f0 + j, g0); store(f1 + j, g1); }
                }
                for (int r = 0; r < 4; ++r) { f0[4 * b + r] += sum(s0[r]); f1[4 * b + r] += sum(s1[r]); }
            }
            gather(y0.data(), y1.data());
        }
    }
    for (int j = 0; j < k; ++j) { y[2 * j] = y0[j]; y[2 * j + 1] = y1[j]; }
}

// ---- e-means (mini-batch k-means with EMA statistics) ------------------------------------------------------------
// out[i] = argmin_j |x_i - c_j|^2 via |c_j|^2 - 2 x_i.c_j (float32); the first of equal minima.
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
    std::vector<int32_t> times(rows ? (size_t)nb : 0);
    if (!rows) bx.resize((size_t)std::min<int64_t>(batch, nr) * D);
    const int64_t stop = nr >= batch ? nr - batch + 1 : 1;
    for (int ep = 0; ep < epochs; ++ep) {
        const int64_t* perm = perms + (int64_t)ep * nr;
        for (int64_t s = 0; s < stop; s += batch) {
            const int64_t bsz = std::min<int64_t>(batch, nr - s);
            std::fill(cnt.begin(), cnt.end(), 0.f); std::fill(sm.begin(), sm.end(), 0.f);
            if (rows) {
                em_assign(base, nb, D, c, k, ab.data(), nthreads);           // every distinct row once
                std::fill(times.begin(), times.end(), 0);
                for (int64_t q = 0; q < bsz; ++q) ++times[rows[perm[s + q]]];
                for (int64_t r = 0; r < nb; ++r) if (times[r]) {
                    const int64_t j = ab[r]; const float m = (float)times[r]; cnt[j] += m;
                    for (int u = 0; u < D; ++u) sm[(size_t)j * D + u] += m * base[r * D + u];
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

// ---- search of an HNSW graph built by FAISS, for every one of its own points ------------------------------------
extern "C++" {
struct Rows {                           // rows of floats filled up to whole vectors
    int S; const float* x; std::vector<float> pad;
    Rows(const float* x0, int64_t n, int D, int T) : S(sv::up(D)), x(x0) {
        if (S == D) return;
        pad.assign((size_t)n * S, 0.f); x = pad.data();
#pragma omp parallel for schedule(static) num_threads(T)
        for (int64_t i = 0; i < n; ++i) std::memcpy(pad.data() + (size_t)i * S, x0 + i * D, sizeof(float) * D);
    }
    const float* row(int64_t i) const { return x + i * S; }
    void fetch(int64_t j) const { const char* p = (const char*)row(j); for (int b = 0; b < S * 4; b += 64) __builtin_prefetch(p + b); }
    // squared distances of q to the points id[0..m); id and d are writable up to the next multiple of 4
    void many(const float* q, int32_t* id, int m, float* d) const {
        using namespace sv;
        for (int c = m; c < (m + 3) / 4 * 4; ++c) id[c] = id[m - 1];
        for (int c = 0; c < m; c += 4) {
            const float* p[4]; vf a[4]; for (int u = 0; u < 4; ++u) { p[u] = row(id[c + u]); a[u] = set(0.f); }
            for (int t = 0; t < S; t += 8) { const vf v = load(q + t); for (int u = 0; u < 4; ++u) { const vf e = v - load(p[u] + t); a[u] = fma(e, e, a[u]); } }
            for (int u = 0; u < 4; ++u) d[c + u] = sum(a[u]);
        }
    }
};
struct Graph {                          // FAISS's table: links of point i at level l: link[off[i] + cum[l] .. off[i] + cum[l + 1]), -1 ends them early
    const int32_t* link; const uint64_t* off; const int32_t* cum; int32_t entry; int top;
};
struct Walk {                           // one thread's search
    const Rows& X; const Graph& G; std::vector<uint8_t> seen; uint8_t mark = 0; std::vector<uint64_t> beam; int m = 0; std::vector<int32_t> id; std::vector<float> ds;
    static const uint32_t DONE = 1u << 31;
    Walk(const Rows& X, const Graph& G, int64_t n, int ef) : X(X), G(G), seen((size_t)n, 0), beam((size_t)ef + 1) {
        int w = 0; for (int l = 0; l <= G.top; ++l) w = std::max(w, G.cum[l + 1] - G.cum[l]);
        id.resize((size_t)w + 4); ds.resize((size_t)w + 4);
    }
    static uint64_t key(float d, uint32_t j) { uint32_t u; std::memcpy(&u, &d, 4); return (uint64_t)u << 32 | j; }        // sorts by distance (>= 0)
    static float dist(uint64_t v) { const uint32_t u = (uint32_t)(v >> 32); float d; std::memcpy(&d, &u, 4); return d; }
    static int32_t point(uint64_t v) { return (int32_t)((uint32_t)v & ~DONE); }
    float to(const float* q, int32_t j) { id[0] = j; X.many(q, id.data(), 1, ds.data()); return ds[0]; }
    void descend(const float* q, int l, int32_t& at, float& d) {        // to the nearest point of level l that single steps reach
        for (;;) {
            const int32_t was = at, *b = G.link + G.off[at] + G.cum[l]; const int nb = G.cum[l + 1] - G.cum[l]; int c = 0;
            for (int e = 0; e < nb && b[e] >= 0; ++e) { id[c++] = b[e]; X.fetch(b[e]); }
            if (c) X.many(q, id.data(), c, ds.data());
            for (int e = 0; e < c; ++e) if (ds[e] < d) { d = ds[e]; at = id[e]; }
            if (at == was) return;
        }
    }
    // The ef nearest points seen on the way, nearest first, in beam[0..m): the nearest one not yet expanded is expanded until all have been.
    // The top bit of an id marks the expanded ones.
    void search(const float* q, int l, int ef, int32_t at, float d) {
        if (++mark == 0) { std::fill(seen.begin(), seen.end(), (uint8_t)0); mark = 1; }
        const int nb = G.cum[l + 1] - G.cum[l]; int cur = 0; uint32_t worst = 0xffffffffu;
        m = 1; beam[0] = key(d, (uint32_t)at); seen[at] = mark;
        while (cur < m) {
            if ((uint32_t)beam[cur] & DONE) { ++cur; continue; }
            const int32_t v = point(beam[cur]); beam[cur] |= DONE; ++cur;
            const int32_t* b = G.link + G.off[v] + G.cum[l]; int c = 0;
            for (int e = 0; e < nb && b[e] >= 0; ++e) { const int32_t j = b[e]; id[c] = j; c += seen[j] != mark; seen[j] = mark; }     // (no branch: hard to predict)
            for (int e = 0; e < c; ++e) X.fetch(id[e]);
            if (!c) continue;
            for (int e = cur; e < m; ++e) if (!((uint32_t)beam[e] & DONE)) { __builtin_prefetch(G.link + G.off[(uint32_t)beam[e]] + G.cum[l]); break; }       // likely the next one
            X.many(q, id.data(), c, ds.data());
            for (int e = 0; e < c; ++e) {
                const uint64_t kv = key(ds[e], (uint32_t)id[e]); const uint32_t u = (uint32_t)(kv >> 32); if (u >= worst) continue;
                const uint64_t* p = beam.data(); int len = m;                 // the first entry farther than the new one
                while (len > 1) { const int h = len / 2; p += (uint32_t)(p[h - 1] >> 32) <= u ? h : 0; len -= h; }
                const int pos = (int)(p - beam.data()) + ((uint32_t)(*p >> 32) <= u);
                if (m < ef) ++m;
                std::memmove(&beam[pos + 1], &beam[pos], sizeof(uint64_t) * (m - 1 - pos)); beam[pos] = kv;
                if (m == ef) worst = (uint32_t)(beam[m - 1] >> 32);
                if (pos < cur) cur = pos;
            }
        }
    }
};
}
// The search of the HNSW paper as FAISS does it: single steps down through the upper levels, then the ef nearest points of level 0. The same
// points are visited, so it finds the same neighbours up to equal distances. idx, dist [n][k]: neighbours of the points x [n][D] nearest
// first, the point itself left out. Returns the number of points for which fewer than k others were found; idx[i][0] = -1 for them.
int64_t an_hnsw_search(const float* x, int64_t n, int D, const int32_t* links, const uint64_t* off, const int32_t* cum, int32_t entry, int top, int ef, int k,
                       int64_t* idx, float* dist, int nthreads) {
    const Rows X(x, n, D, nthreads); const Graph G{links, off, cum, entry, top};
    ef = std::max(ef, k + 1); int64_t lacking = 0;
#pragma omp parallel num_threads(nthreads) reduction(+ : lacking)
    {
        Walk w(X, G, n, ef);
#pragma omp for schedule(dynamic, 128)
        for (int64_t i = 0; i < n; ++i) {
            const float* q = X.row(i); int32_t at = G.entry; float d = w.to(q, at);
            for (int l = G.top; l > 0; --l) w.descend(q, l, at, d);
            w.search(q, 0, ef, at, d);
            int o = 0;
            for (int c = 0; c < w.m && o < k; ++c) { const int32_t j = Walk::point(w.beam[c]); if (j != i) { idx[i * k + o] = j; dist[i * k + o] = std::sqrt(Walk::dist(w.beam[c])); ++o; } }
            if (o < k) { idx[i * k] = -1; ++lacking; }
        }
    }
    return lacking;
}

// ---- exact nearest neighbours of all points among the others -----------------------------------------------------
extern "C++" {
// The k nearest of the points offered so far (squared distances): points nearer than `lim` are collected, and lim falls to the k-th
// distance whenever the list is full.
struct Nearest {
    int k, m = 0, cap; float lim = INFINITY; std::vector<uint64_t> a;
    explicit Nearest(int k) : k(k), cap(k + std::max(k / 2, 64)), a((size_t)cap + 16) {}
    static uint64_t key(float d, uint32_t j) { uint32_t u; std::memcpy(&u, &d, 4); return (uint64_t)u << 32 | j; }        // d >= 0: ordered as integers
    static float dist(uint64_t v) { const uint32_t u = (uint32_t)(v >> 32); float d; std::memcpy(&d, &u, 4); return d; }
    void start(float bound) { m = 0; lim = bound; }
    void cut() { std::nth_element(a.begin(), a.begin() + (k - 1), a.begin() + m); lim = dist(a[k - 1]); m = k; }
    inline void offer(const float* d, const int32_t* id, int c) {      // c <= 16
        for (int l = 0; l < c; ++l) { a[m] = key(std::max(d[l], 0.f), (uint32_t)id[l]); m += d[l] < lim; }
        if (m > cap) cut();
    }
    void finish() { if (m > k) cut(); std::sort(a.begin(), a.begin() + m); }
};
static inline bool any_lt(const float* v, float lim) {                 // over 16 values
    using namespace sv; const vf m = min(load(v), load(v + 8));
#ifdef AN_AVX2
    return _mm256_movemask_ps(_mm256_cmp_ps(m.v, _mm256_set1_ps(lim), _CMP_LT_OQ)) != 0;
#else
    bool r = false; for (int i = 0; i < 8; ++i) r |= m.v[i] < lim; return r;
#endif
}
static inline float gap2(const float* a, const float* b, int D) { float s = 0.f; for (int t = 0; t < D; ++t) { const float e = a[t] - b[t]; s += e * e; } return s; }
}
// By comparing all pairs (|a|^2 + |b|^2 - 2 a.b; the distances returned are recomputed from the differences). idx, dist [n][k], nearest
// first, the point itself left out; n > k. Returns the number of points without k others at a finite distance (idx[i][0] = -1).
int64_t an_knn_flat(const float* x, int64_t n, int D, int k, int64_t* idx, float* dist, int nthreads) {
    const int64_t P = (n + 15) / 16; std::vector<float> pan((size_t)P * 16 * D, 0.f), cn((size_t)P * 16, INFINITY); float top = 0.f;
#pragma omp parallel for schedule(static) num_threads(nthreads) reduction(max : top)
    for (int64_t j = 0; j < n; ++j) {
        float s = 0.f; float* p = pan.data() + j / 16 * 16 * D + j % 16;
        for (int t = 0; t < D; ++t) { const float u = x[j * D + t]; p[16 * t] = u; s += u * u; }
        cn[j] = s; top = std::max(top, s);
    }
    const int BL = 32; const int64_t blocks = (n + BL - 1) / BL; int64_t lacking = 0;
#pragma omp parallel num_threads(nthreads) reduction(+ : lacking)
    {
        std::vector<Nearest> near(BL, Nearest(k)); float v[4 * 16]; int32_t id[16];
#pragma omp for schedule(dynamic, 4)
        for (int64_t b = 0; b < blocks; ++b) {
            const int64_t i0 = b * BL; const int m = (int)std::min<int64_t>(BL, n - i0);
            for (int r = 0; r < m; ++r) near[r].start(INFINITY);
            // panels from the block outwards: neighbours tend to be close in the order of the points, so the limits fall early
            const int64_t own = i0 / 16;
            for (int64_t s = 0; s < 2 * P; ++s) {
                const int64_t q = own + (s & 1 ? (s + 1) / 2 : -(s / 2)); if (q < 0 || q >= P) continue;
                const float *p = pan.data() + q * 16 * D, *c = cn.data() + q * 16;
                for (int l = 0; l < 16; ++l) id[l] = (int32_t)(16 * q + l);
                for (int r = 0; r < m; r += 4) {
                    const int w = std::min(4, m - r); const float* a = x + (i0 + r) * D;
                    if (w == 4) em_block<4>(a, p, c, D, v, 16); else for (int u = 0; u < w; ++u) em_block<1>(a + (int64_t)u * D, p, c, D, v + 16 * u, 16);
                    for (int u = 0; u < w; ++u) {
                        const int64_t i = i0 + r + u; float* z = v + 16 * u; const float an = cn[i];
                        for (int l = 0; l < 16; ++l) z[l] += an;
                        if (i / 16 == q) z[i % 16] = INFINITY;
                        if (any_lt(z, near[r + u].lim)) near[r + u].offer(z, id, 16);
                    }
                }
            }
            for (int r = 0; r < m; ++r) {
                const int64_t i = i0 + r; Nearest& a = near[r]; a.finish();
                if (a.m < k) { idx[i * k] = -1; ++lacking; continue; }
                for (int c = 0; c < k; ++c) { const uint32_t j = (uint32_t)a.a[c]; a.a[c] = Nearest::key(gap2(x + i * D, x + (int64_t)j * D, D), j); }
                std::sort(a.a.begin(), a.a.begin() + k);
                for (int c = 0; c < k; ++c) { idx[i * k + c] = (uint32_t)a.a[c]; dist[i * k + c] = std::sqrt(Nearest::dist(a.a[c])); }
            }
        }
    }
    return lacking;
}
// The same with a balanced k-d tree with leaves of 16 points, for few features.
int64_t an_knn_tree(const float* x, int64_t n, int D, int k, int64_t* idx, float* dist, int nthreads) {
    using namespace sv;
    const int64_t P = (n + 15) / 16; int depth = 0; while (((int64_t)1 << depth) < P) ++depth;
    const int64_t nodes = (int64_t)2 << depth; std::vector<int32_t> ord((size_t)n), lo((size_t)nodes, 0), hi((size_t)nodes, 0);      // node v covers the leaves [lo, hi)
    std::vector<float> box((size_t)nodes * 2 * D);
    for (int64_t i = 0; i < n; ++i) ord[i] = (int32_t)i;
    lo[1] = 0; hi[1] = (int32_t)P;
    for (int l = 0; l <= depth; ++l) {
#pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
        for (int64_t v = (int64_t)1 << l; v < (int64_t)2 << l; ++v) {
            if (lo[v] >= hi[v]) continue;
            const int64_t a = 16 * (int64_t)lo[v], e = std::min<int64_t>(n, 16 * (int64_t)hi[v]); float* b = box.data() + v * 2 * D;
            for (int t = 0; t < D; ++t) { b[t] = INFINITY; b[D + t] = -INFINITY; }
            for (int64_t q = a; q < e; ++q) { const float* p = x + (int64_t)ord[q] * D; for (int t = 0; t < D; ++t) { b[t] = std::min(b[t], p[t]); b[D + t] = std::max(b[D + t], p[t]); } }
            if (hi[v] - lo[v] == 1) continue;
            int w = 0; for (int t = 1; t < D; ++t) if (b[D + t] - b[t] > b[D + w] - b[w]) w = t;
            const int32_t h = (lo[v] + hi[v]) / 2;                     // split the widest side at the middle leaf
            std::nth_element(ord.begin() + a, ord.begin() + 16 * (int64_t)h, ord.begin() + e, [&](int32_t p, int32_t q) { const float u = x[(int64_t)p * D + w], z = x[(int64_t)q * D + w]; return u < z || (u == z && p < q); });
            lo[2 * v] = lo[v]; hi[2 * v] = lo[2 * v + 1] = h; hi[2 * v + 1] = hi[v];
        }
    }
    std::vector<float> pan((size_t)P * 16 * D, INFINITY); std::vector<int32_t> id((size_t)P * 16, 0);
    for (int64_t q = 0; q < n; ++q) { id[q] = ord[q]; for (int t = 0; t < D; ++t) pan[(size_t)(q / 16 * 16) * D + 16 * t + q % 16] = x[(int64_t)ord[q] * D + t]; }
    int64_t lacking = 0;
#pragma omp parallel num_threads(nthreads) reduction(+ : lacking)
    {
        Nearest a(k); float z[16]; struct Open { float d; int32_t v; }; std::vector<Open> st((size_t)depth * 2 + 4);
        auto away = [&](const float* p, int64_t v) { const float* b = box.data() + v * 2 * D; float s = 0.f; for (int t = 0; t < D; ++t) { const float u = std::max(std::max(b[t] - p[t], p[t] - b[D + t]), 0.f); s += u * u; } return s; };
#pragma omp for schedule(dynamic, 16)
        for (int64_t leaf = 0; leaf < P; ++leaf) {
            float reach = INFINITY; const float* prev = nullptr;
            for (int64_t q = 16 * leaf; q < std::min(n, 16 * leaf + 16); ++q) {
                const int64_t i = ord[q]; const float* p = x + i * D;
                // the k-th distance changes by no more than the way from the point before
                float bound = INFINITY; if (prev) { const float r = (reach + std::sqrt(gap2(p, prev, D))) * 1.00001f; bound = r * r + 1e-30f; }
                a.start(bound); int m = 0; st[m++] = {0.f, 1};
                while (m) {
                    const Open o = st[--m]; if (o.d >= a.lim) continue;
                    int64_t v = o.v;
                    while (hi[v] - lo[v] > 1) {                       // down the nearer side
                        const float d0 = away(p, 2 * v), d1 = away(p, 2 * v + 1); const bool right = d1 < d0; const float f = right ? d0 : d1;
                        if (f < a.lim) st[m++] = {f, (int32_t)(2 * v + !right)};
                        v = 2 * v + right;
                    }
                    const int64_t g = lo[v]; const float* c = pan.data() + g * 16 * D; vf s0 = set(0.f), s1 = s0;
                    for (int t = 0; t < D; ++t) { const vf u = set(p[t]), e0 = u - load(c + 16 * t), e1 = u - load(c + 16 * t + 8); s0 = fma(e0, e0, s0); s1 = fma(e1, e1, s1); }
                    store(z, s0); store(z + 8, s1);
                    if (g == leaf) z[q % 16] = INFINITY;
                    if (any_lt(z, a.lim)) a.offer(z, id.data() + g * 16, 16);
                }
                a.finish(); if (a.m < k) { idx[i * k] = -1; ++lacking; prev = nullptr; continue; }
                reach = std::sqrt(Nearest::dist(a.a[k - 1])); prev = p;
                for (int c = 0; c < k; ++c) { idx[i * k + c] = (uint32_t)a.a[c]; dist[i * k + c] = std::sqrt(Nearest::dist(a.a[c])); }
            }
        }
    }
    return lacking;
}
