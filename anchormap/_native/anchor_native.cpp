// Native CPU loop for anchor.cpu (AnchorCPU): whole stretches of iterations in C++ (OpenMP threads, AVX2/FMA by the
// compiler, pocketfft single precision). Same algorithm and update as the numba kernels in anchor/cpu.py:
//   attraction (Student-t, CSR edges)  +  FFT repulsion (quadratic Lagrange spreading, FIt-SNE style)
//   + point LMC (65k points x 64 landmarks, sqrt map vs sqrt data distance, ID-gated geodesic blend, centre coherence)
//   + cluster LMC (pool of clusterings, one per iteration)  ->  openTSNE step (gains, momentum, step cap) + centring.
// Python keeps the setup and the occasional rigid moves / snapping, calling run() between them.
// Build: see anchor/native/build.sh.  C ABI (ctypes), no Python headers needed.
#include <functional>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>
#include <utility>
#include <cstdlib>
#include "fft2d.hpp"
#include "simd.hpp"
// FFT: pocketfft 1-D plans in our OpenMP pool (fft2d.hpp). The buffers keep FFTW's complex layout (float[2]).
typedef float fftwf_complex[2];
#ifdef _MSC_VER
#include <malloc.h>
static inline void* an_alloc(size_t bytes) { return _aligned_malloc((bytes + 63) / 64 * 64, 64); }
static inline void an_aligned_free(void* p) { _aligned_free(p); }
#else
static inline void* an_alloc(size_t bytes) { return std::aligned_alloc(64, (bytes + 63) / 64 * 64); }
static inline void an_aligned_free(void* p) { std::free(p); }
#endif
static inline float* fftwf_alloc_real(size_t n) { return (float*)an_alloc(n * sizeof(float)); }
static inline fftwf_complex* fftwf_alloc_complex(size_t n) { return (fftwf_complex*)an_alloc(n * sizeof(fftwf_complex)); }
static inline void fftwf_free(void* p) { an_aligned_free(p); }
#include <omp.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif


namespace {

struct Plan3;
struct Pool {                 // one clustering of the pool
    std::vector<int32_t> lab; int kl = 0;
    std::vector<float> cntl;  // [kl]
    std::vector<int32_t> ok;  // ids of non-empty clusters [nok]
    std::vector<int32_t> iu0, iu1;  // pairs (positions in ok)
    std::vector<double> dh;   // data target per pair
};

struct FFTPlan {
    int N = 0;
    float* grid = nullptr;            // [3][N][N] real
    fftwf_complex* F = nullptr;       // [3][N][N/2+1]
    float* kgrid = nullptr;           // [2][N][N]
    fftwf_complex* KF = nullptr;      // [2][N][N/2+1]
    float* phi = nullptr;             // [4][N][N]
    fftwf_complex* T = nullptr;       // [4][N][N/2+1] products
    std::shared_ptr<FFT2> fft;
};

struct KernCache { int N; int64_t rung; int mode; float e1; fftwf_complex* KF; };   // e1: outer radius of the split (mode 2)

struct Rng {                  // xoshiro128+ style splitmix64 stream
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ULL + 1) {}
    inline uint64_t next() { uint64_t z = (s += 0x9E3779B97F4A7C15ULL); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                             z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); }
    inline int64_t below(int64_t n) { return (int64_t)((unsigned __int128)next() * (uint64_t)n >> 64); }
};

// Vector memory left as it comes: large arrays whose first use fills them, by all threads
template <class T> struct Raw : std::allocator<T> { template <class U> struct rebind { typedef Raw<U> other; }; template <class U> void construct(U* p) { ::new ((void*)p) U; } template <class U, class... A> void construct(U* p, A&&... a) { ::new ((void*)p) U(std::forward<A>(a)...); } };
template <class T> using RawVec = std::vector<T, Raw<T>>;

struct Ctx {
    int64_t n; int D; const float* x;            // data [n][D] (PCA space), reordered by centre
    const int64_t* rowptr; const int32_t* col; const float* P;
    const int32_t* assign; int kc; const float* G; float geo_w; const double* cntc;
    int L; int64_t m; int coherent; float mix; int far_own = 0;   // far_own: the shared part fades out far from the bulk of the map
    float lmc_w; float gmics_w;
    float cell; int max_n; float alpha; int nthreads;
    Rng rng;
    std::vector<Pool> pool;
    std::map<int, FFTPlan> plans;
    std::vector<int> fastN;
    // buffers
    std::vector<float> attr, rep, extra, Abuf, gq, XT, GL, ylm, bw, own; RawVec<float> Bbuf, gs; std::vector<int32_t> pcnt;
    std::vector<double> gl;      // [n][2] LMC gradient (double, as numba g_l_buf)
    std::vector<int64_t> pts; std::vector<int32_t> lm;
    std::vector<float> tgrid;    // per-thread spreading grids (3-D path)
    std::vector<int32_t> prow, pord; std::vector<int64_t> rcnt;   // 2-D banded spreading
    // 2-D near/far split: far field on a coarse grid, near field (d < p3m_r1) exact over a cell list, when cheaper
    float p3m_r0 = 0.f, p3m_r1 = 0.f, p3m_cell = 3.f; int p3m_on = 0; int p3m_skip = 0;
    float p3m_e0 = 0.f, p3m_e1 = 0.f;   // the radii in use: p3m_r0, p3m_r1, or larger when the far grid's cell is capped (very wide maps)
    double p3m_pair_ms = 2.7e-7;   // cost per near pair (measured 2.3e-7 ms on MNIST, 6 threads; margin toward the grid)
    std::vector<int32_t> nb_ord; std::vector<int64_t> nb_st; std::vector<float> nb_f; std::vector<double> nb_upto; double znear = 0.0;   // cell order, cell starts, near sums
    std::vector<float> interp;   // [n][5]
    std::vector<float> xsq; int tiled = 1; int robust = 1; int64_t last_nout = 0;
    std::vector<int32_t> outl; std::vector<uint8_t> isout; std::vector<KernCache> kcache;
    double lastZ = 0, last_r = 0, last_rg = 0;
    std::vector<float> sched;    // per-iteration factor on point + cluster LMC (lmc_sched), empty = 1 after early
    float gscale = 1.f;          // current factor
    int reuse = 1; int64_t lmc_calls = 0; double sb_c = 0, sbb_c = 0;   // lmc sample reuse (data side fixed for `reuse` steps)
    int fast_rcp = 0;              // AVX2 rcp + one Newton step in the pair loops
    // point-LMC landmark bank: squared data distances of every point to bank_L fixed random landmarks, built once
    int bank_L = 0; int bank_ranked = 0; RawVec<float> bank; std::vector<int32_t> bank_lm;
    int rank_global = 0;         // lmc_rank 'global': data side -> its global rank (empirical CDF, quantile table)
    std::vector<float> lut; float lut_lo = 0.f, lut_inv = 0.f;   // CDF on 16384 uniform bins of the data side
    double tl[4] = {0, 0, 0, 0};   // point LMC stages: setup, pass 1, pass 2, scatter
    int sym_attr = 1;              // attraction over the upper triangle (P is symmetric): half the edge traffic
    // long-range pull from iteration lp_from on: the force on i along (i, j) is p d [1 / (1 + d^2) + lp_w min(g_i, g_j) h_j / (1 + d^2 / dof)]
    const float* lp_g = nullptr; const float* lp_h = nullptr; float lp_w = 0.f, lp_inv_dof = 0.f; int lp_from = 0;
    std::vector<int64_t> urp, ucut; std::vector<int32_t> ucol; std::vector<float> uP, tbuf, yrow;
    const int32_t* ga = nullptr; int gk = 0;   // centres of the geodesics G (their own, finer than the groups)
    struct Grouping { const int32_t* assign; int kc; const double* cntc; };
    std::vector<Grouping> grp; int grp_every = 2;   // groupings the shared pull takes in turn (empty: the first one only)
    std::vector<float> moms; int soft = 0;   // main-phase momentum per step (empty: 0.8); its first `soft` steps keep the early one
    int dim = 2;                   // 3: n_components=3 (native3d.inc)
    float cell3 = 0.75f; int max_n3 = 128; int n3_grow = 0; int64_t exact3 = 0; int64_t exact2 = 0; std::shared_ptr<Plan3> p3;
    float split3_r0 = 0.f, split3_r1 = 0.f;   // 3-D near/far split: smoothstep from r0 to r1 grid cells (r1 = 0: grid only)
    Ctx(uint64_t seed) : rng(seed) {}
};

#if defined(__AVX2__) && defined(__FMA__)
static inline __m256 rcp_nr(__m256 q) {          // 1/q: rcp (12 bit) + one Newton step (~23 bit)
    const __m256 r = _mm256_rcp_ps(q);
    return _mm256_mul_ps(r, _mm256_fnmadd_ps(q, r, _mm256_set1_ps(2.f)));
}
static inline float hsum8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1); lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo); lo = _mm_hadd_ps(lo, lo); return _mm_cvtss_f32(lo);
}
static inline __m256 sqrt_nr(__m256 x) {        // sqrt(x) = x rsqrt(x), one Newton step; x >= 1e-30
    x = _mm256_max_ps(x, _mm256_set1_ps(1e-30f));
    __m256 r = _mm256_rsqrt_ps(x);
    r = _mm256_mul_ps(r, _mm256_fnmadd_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), x), _mm256_mul_ps(r, r), _mm256_set1_ps(1.5f)));
    return _mm256_mul_ps(x, r);
}
#endif

// ------------------------------------------------------------------------------------------------ attraction
void attraction(const Ctx& c, const float* y, float* out, bool pull) {
    const float inv_dof = 1.0f / c.alpha; const float* g = c.lp_g; const float* h = c.lp_h;
#pragma omp parallel for schedule(dynamic, 2048)
    for (int64_t i = 0; i < c.n; ++i) {
        float a0 = 0.f, a1 = 0.f; const float yi0 = y[2 * i], yi1 = y[2 * i + 1];
        for (int64_t e = c.rowptr[i]; e < c.rowptr[i + 1]; ++e) {
            const int32_t j = c.col[e];
            const float d0 = yi0 - y[2 * j], d1 = yi1 - y[2 * j + 1];
            const float r2 = d0 * d0 + d1 * d1;
            float f = c.P[e] / (1.f + r2 * inv_dof);
            if (pull) f += c.P[e] * c.lp_w * std::min(g[i], g[j]) * h[j] / (1.f + r2 * c.lp_inv_dof);
            a0 += f * d0; a1 += f * d1;
        }
        out[2 * i] = a0; out[2 * i + 1] = a1;
    }
}

// Same forces from the upper triangle of the symmetric P: each pair read once, f_ij added to i and subtracted from j
// (per-thread force buffers, then a sum). The edge arrays are the memory traffic of this step, so this halves it.
// One row: point i against the points col[0..m), weights P. row [n][4]: x, y, g, h of every point (g, h: the long-range pull; unused without).
template <bool PULL>
static inline void attract_row(const float* row, int64_t i, const int32_t* col, const float* P, int64_t m, float lw, float idof, float* f) {
    using namespace sv;
    const float* ri = row + 4 * i; const vf X = set(ri[0]), Y = set(ri[1]), GI = set(ri[2]), HI = set(ri[3]), one = set(1.f), LW = set(lw), ID = set(idof);
    vf s0 = set(0.f), s1 = s0; int32_t jt[8]; float pt[8];
    for (int64_t e = 0; e < m; e += 8) {
        const int32_t* j = col + e; const float* p = P + e; const int k = (int)std::min<int64_t>(8, m - e);
        if (k < 8) {                    // the last few: filled up with the point itself at weight 0
            for (int q = 0; q < 8; ++q) { jt[q] = q < k ? j[q] : (int32_t)i; pt[q] = q < k ? p[q] : 0.f; }
            j = jt; p = pt;
        }
        vf x, y, g, h; load4<PULL>(row, j, x, y, g, h);
        const vf d0 = X - x, d1 = Y - y, dd = fma(d0, d0, d1 * d1), w = load(p), q = w * rcp(dd + one); vf qi = q, qj = q;
        if (PULL) {                     // one-sided: i is drawn by h_j, j by h_i
            const vf l = (w * LW) * min(GI, g) * rcp(fma(dd, ID, one)); qi = fma(l, h, q); qj = fma(l, HI, q);
        }
        s0 = fma(qi, d0, s0); s1 = fma(qi, d1, s1); sub2(f, j, qj * d0, qj * d1, k);
    }
    f[2 * i] += sum(s0); f[2 * i + 1] += sum(s1);
}
void attraction_sym(Ctx& c, const float* y, float* out, bool pull) {
    const int64_t n = c.n; const int T = c.nthreads;
    if (c.urp.empty()) {
        c.urp.assign((size_t)n + 1, 0);
        for (int64_t i = 0; i < n; ++i) { int64_t k = 0; for (int64_t e = c.rowptr[i]; e < c.rowptr[i + 1]; ++e) k += c.col[e] > i; c.urp[i + 1] = c.urp[i] + k; }
        c.ucol.resize((size_t)c.urp[n]); c.uP.resize((size_t)c.urp[n]);
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n; ++i) { int64_t p = c.urp[i]; for (int64_t e = c.rowptr[i]; e < c.rowptr[i + 1]; ++e) if (c.col[e] > i) { c.ucol[p] = c.col[e]; c.uP[p] = c.P[e]; ++p; } }
        c.tbuf.assign((size_t)T * 2 * n, 0.f); c.yrow.assign((size_t)4 * n, 0.f);
        c.ucut.assign((size_t)T + 1, n); c.ucut[0] = 0;          // threads take rows with about equal numbers of edges (+ a row's fixed cost)
        for (int t = 1; t < T; ++t) {
            const double want = ((double)c.urp[n] + 8.0 * n) * t / T; int64_t a = c.ucut[t - 1], b = n;
            while (a < b) { const int64_t h = (a + b) / 2; if ((double)c.urp[h] + 8.0 * h < want) a = h + 1; else b = h; }
            c.ucut[t] = a;
        }
    }
    float* tb = c.tbuf.data(); float* row = c.yrow.data(); const float ia = 1.f / std::sqrt(c.alpha);
#pragma omp parallel num_threads(T)
    {
        const int t = omp_get_thread_num(); const bool a1 = c.alpha == 1.f;
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {       // (degrees of freedom other than 1: 1 + d^2 / alpha is taken as 1 + (d / sqrt(alpha))^2)
            row[4 * i] = a1 ? y[2 * i] : y[2 * i] * ia; row[4 * i + 1] = a1 ? y[2 * i + 1] : y[2 * i + 1] * ia;
            row[4 * i + 2] = pull ? c.lp_g[i] : 0.f; row[4 * i + 3] = pull ? c.lp_h[i] : 0.f;
        }
        float* f = tb + (int64_t)t * 2 * n; const float lw = c.lp_w, idof = c.lp_inv_dof * c.alpha;
        for (int64_t i = c.ucut[t]; i < c.ucut[t + 1]; ++i) {
            const int64_t e = c.urp[i], m = c.urp[i + 1] - e;
            if (pull) attract_row<true>(row, i, c.ucol.data() + e, c.uP.data() + e, m, lw, idof, f);
            else attract_row<false>(row, i, c.ucol.data() + e, c.uP.data() + e, m, 0.f, 0.f, f);
        }
#pragma omp barrier
        // sum over the threads; thread t wrote to the points from its first row on. The buffers are cleared for the next call.
        const int64_t BL = 1024, blocks = (n + BL - 1) / BL; const float sc = a1 ? 1.f : std::sqrt(c.alpha);
#pragma omp for schedule(static)
        for (int64_t b = 0; b < blocks; ++b) {
            const int64_t k0 = 2 * b * BL, k1 = std::min(2 * n, k0 + 2 * BL); float* __restrict o = out;
            for (int64_t k = k0; k < k1; ++k) { o[k] = tb[k]; tb[k] = 0.f; }
            for (int u = 1; u < T; ++u) {
                if (2 * c.ucut[u] >= k1) break;
                float* __restrict fu = tb + (int64_t)u * 2 * n; for (int64_t k = k0; k < k1; ++k) { o[k] += fu[k]; fu[k] = 0.f; }
            }
            if (!a1) for (int64_t k = k0; k < k1; ++k) o[k] *= sc;
        }
    }
}

// ------------------------------------------------------------------------------------------------ FFT repulsion
FFTPlan& plan_for(Ctx& c, int N) {
    auto it = c.plans.find(N);
    if (it != c.plans.end()) return it->second;
    FFTPlan p; p.N = N; const int NC = N / 2 + 1;
    p.grid = fftwf_alloc_real(3 * N * N); p.F = fftwf_alloc_complex(3 * N * NC);
    p.kgrid = fftwf_alloc_real(2 * N * N); p.KF = fftwf_alloc_complex(2 * N * NC);
    p.phi = fftwf_alloc_real(4 * N * N); p.T = fftwf_alloc_complex(4 * N * NC);
    std::memset(p.grid, 0, sizeof(float) * 3 * (size_t)N * N);   // padding stays zero: only the G x G block is written
    p.fft = std::make_shared<FFT2>(N);
    return c.plans.emplace(N, p).first->second;
}

inline void lag3(float t, float* w) { w[0] = 0.5f * t * (t - 1.f); w[1] = 1.f - t * t; w[2] = 0.5f * t * (t + 1.f); }

// near/far split weight: 0 below r0, 1 above r1, quintic smoothstep between (far kernel = K S, near = K (1 - S))
inline double p3m_S(double d, double r0, double r1) {   // smoothstep in d^2 (no square root in the near loop)
    const double d2 = d * d;
    if (d2 <= r0 * r0) return 0.0;
    if (d2 >= r1 * r1) return 1.0;
    const double t = (d2 - r0 * r0) / (r1 * r1 - r0 * r0);
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0);
}

// Kernel spectra for grid size N and spacing h (rounded up to a 5% geometric ladder: cached per rung); with the
// near/far split on, the far-field kernels (K S)
const fftwf_complex* kernels_for(Ctx& c, FFTPlan& p, int N, int64_t rung, double h) {
    const int mode = c.p3m_on ? 2 : 0;
    const float e1 = mode == 2 ? c.p3m_e1 : 0.f;
    for (auto& k : c.kcache) if (k.N == N && k.rung == rung && k.mode == mode && k.e1 == e1) return k.KF;
    const double pr0 = c.p3m_e0, pr1 = c.p3m_e1;
    const int NC = N / 2 + 1; const int64_t NN = (int64_t)N * N; const double a = c.alpha;
#pragma omp parallel for
    for (int r = 0; r < N; ++r) {
        const double o0 = (r <= N / 2 ? r : r - N) * h;
        for (int s = 0; s < N; ++s) {
            const double o1 = (s <= N / 2 ? s : s - N) * h;
            double w1 = a == 1.0 ? 1.0 / (1.0 + (o0 * o0 + o1 * o1)) : std::pow(1.0 + (o0 * o0 + o1 * o1) / a, -a);   // Cauchy: no pow
            double w2 = a == 1.0 ? w1 * w1 : std::pow(w1, 1.0 + 1.0 / a);
            if (mode == 2) { const double S_ = p3m_S(std::sqrt(o0 * o0 + o1 * o1), pr0, pr1); w1 *= S_; w2 *= S_; }
            p.kgrid[(int64_t)r * N + s] = (float)w1;
            p.kgrid[NN + (int64_t)r * N + s] = (float)w2;
        }
    }
    p.fft->forward(p.kgrid, (std::complex<float>*)p.KF, 2, N);
    if (c.kcache.size() >= 8) { fftwf_free(c.kcache.front().KF); c.kcache.erase(c.kcache.begin()); }
    KernCache k{N, rung, mode, e1, fftwf_alloc_complex(2 * (int64_t)N * NC)};
    std::memcpy(k.KF, p.KF, sizeof(fftwf_complex) * 2 * (int64_t)N * NC);
    c.kcache.push_back(k);
    return c.kcache.back().KF;
}

inline void kern_pair(double d2, double a, float& k, float& kk) {
    if (a == 1.0) { k = (float)(1.0 / (1.0 + d2)); kk = k * k; }
    else { const double w = std::pow(1.0 + d2 / a, -a); k = (float)w; kk = (float)std::pow(w, 1.0 + 1.0 / a); }
}

// exact pairwise repulsion for small maps (n <= exact2): no grid, so the cost does not depend on the map's extent
#if defined(__AVX2__) && defined(__FMA__)
// point LMC map side for one sample row: A = sqrt(sqrt(|y_i - y_l|) + 1e-6) over L landmarks (L % 8 == 0), stores A,
// returns sum A, sum A^2, sum A B
static inline void lmc_row_fast(float yi0, float yi1, const float* lx, const float* ly, const float* Bq, float* Aq, int L,
                                float& ta, float& taa, float& tab) {
    const __m256 Y0 = _mm256_set1_ps(yi0), Y1 = _mm256_set1_ps(yi1), eps = _mm256_set1_ps(1e-6f);
    __m256 sa = _mm256_setzero_ps(), saa = sa, sab = sa;
    for (int l = 0; l < L; l += 8) {
        const __m256 d0 = _mm256_sub_ps(Y0, _mm256_loadu_ps(lx + l)), d1 = _mm256_sub_ps(Y1, _mm256_loadu_ps(ly + l));
        const __m256 av = sqrt_nr(_mm256_add_ps(sqrt_nr(_mm256_fmadd_ps(d0, d0, _mm256_mul_ps(d1, d1))), eps));
        _mm256_storeu_ps(Aq + l, av);
        sa = _mm256_add_ps(sa, av); saa = _mm256_fmadd_ps(av, av, saa); sab = _mm256_fmadd_ps(av, _mm256_loadu_ps(Bq + l), sab);
    }
    ta = hsum8(sa); taa = hsum8(saa); tab = hsum8(sab);
}
#endif
// Student-t repulsion between points q0 [n], q1 [n]: the R points from i on against the points [j0, j1). f0, f1 [n] get the forces,
// k^2 (y_i - y_j) with k = 1 / (1 + d^2), and with BOTH the reactions on the other points; returns the sum of k. The arrays are accessible
// for 8 more entries. NEAR: k is multiplied by 1 - smoothstep of d^2 between r0sq and r0sq + 1 / idr.
template <int R, bool NEAR, bool BOTH>
static inline float repel(const float* q0, const float* q1, int64_t i, int64_t j0, int64_t j1, float r0sq, float idr, float* f0, float* f1) {
    using namespace sv;
    const vf one = set(1.f), R0 = set(r0sq), IDR = set(idr); vf A[R], C[R], s0[R], s1[R], z = set(0.f);
    for (int r = 0; r < R; ++r) { A[r] = set(q0[i + r]); C[r] = set(q1[i + r]); s0[r] = s1[r] = set(0.f); }
    auto some = [&](int64_t j, int m) {
        const vf p0 = load(q0 + j), p1 = load(q1 + j); vf g0 = set(0.f), g1 = g0;
        for (int r = 0; r < R; ++r) {
            const vf e0 = A[r] - p0, e1 = C[r] - p1, d2 = fma(e0, e0, e1 * e1), k = rcp(d2 + one); vf w = k;
            if (NEAR) { const vf u = min(max((d2 - R0) * IDR, set(0.f)), one); w = k * fnma((u * u) * u, fma(u, fma(set(6.f), u, set(-15.f)), set(10.f)), one); }
            if (m < 8) w = first(w, m);
            const vf kk = w * k, h0 = kk * e0, h1 = kk * e1;
            z = z + w; s0[r] = s0[r] + h0; s1[r] = s1[r] + h1;
            if (BOTH) { g0 = g0 + h0; g1 = g1 + h1; }
        }
        if (BOTH) { store(f0 + j, load(f0 + j) - g0); store(f1 + j, load(f1 + j) - g1); }
    };
    int64_t j = j0; for (; j + 8 <= j1; j += 8) some(j, 8);
    if (j < j1) some(j, (int)(j1 - j));
    for (int r = 0; r < R; ++r) { f0[i + r] += sum(s0[r]); f1[i + r] += sum(s1[r]); }
    return sum(z);
}
// All pairs of n points: out [n][2] = sum_j k^2 (y_i - y_j); returns the sum of k over i != j
static double repel_all(const float* y, int64_t n, float* out, int T) {
    const int64_t S = n + 16, B = (n + 3) / 4;
    std::vector<float> q0((size_t)S, 0.f), q1((size_t)S, 0.f), acc((size_t)T * 2 * S, 0.f);
    for (int64_t i = 0; i < n; ++i) { q0[i] = y[2 * i]; q1[i] = y[2 * i + 1]; }
    double z = 0.0;
#pragma omp parallel num_threads(T) reduction(+ : z)
    {
        float *f0 = acc.data() + (size_t)omp_get_thread_num() * 2 * S, *f1 = f0 + S; const float *a = q0.data(), *b = q1.data();
#pragma omp for schedule(static, 2)
        for (int64_t v = 0; v < B; ++v) {           // four points: among themselves, then each later point once
            const int64_t i = 4 * v, e = std::min(n, i + 4);
            if (e - i == 4) z += repel<4, false, false>(a, b, i, i, e, 0.f, 0.f, f0, f1) + 2.0 * repel<4, false, true>(a, b, i, e, n, 0.f, 0.f, f0, f1);
            else for (int64_t q = i; q < e; ++q) z += repel<1, false, false>(a, b, q, i, e, 0.f, 0.f, f0, f1);
        }
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) { float u = 0.f, w = 0.f; for (int t = 0; t < T; ++t) { u += acc[(size_t)t * 2 * S + i]; w += acc[(size_t)t * 2 * S + S + i]; } out[2 * i] = u; out[2 * i + 1] = w; }
    }
    return z - (double)n;                           // (without the pairs i = i)
}
double repulsion2_exact(Ctx& c, const float* y, float* rep) {
    const int64_t n = c.n; const double a = c.alpha;
    if (a == 1.0) {
        const double Z = std::max(repel_all(y, n, rep, c.nthreads), 1e-12); const float iz = (float)(1.0 / Z);
        for (int64_t i = 0; i < 2 * n; ++i) rep[i] *= iz;
        c.last_nout = 0;
        return Z;
    }
    std::vector<float> y0((size_t)n), y1((size_t)n);
    for (int64_t i = 0; i < n; ++i) { y0[i] = y[2 * i]; y1[i] = y[2 * i + 1]; }
    std::vector<float> f((size_t)2 * n);
    double zs = 0.0;
#pragma omp parallel for reduction(+ : zs) schedule(dynamic, 64)
    for (int64_t i = 0; i < n; ++i) {
        const float a0 = y0[i], a1 = y1[i];
        float z = 0.f, f0 = 0.f, f1 = 0.f;
        {
            for (int64_t j = 0; j < n; ++j) {
                if (j == i) continue;
                const float d0 = a0 - y0[j], d1 = a1 - y1[j];
                float k_, kk_; kern_pair((double)d0 * d0 + (double)d1 * d1, a, k_, kk_);
                z += k_; f0 += kk_ * d0; f1 += kk_ * d1;
            }
        }
        f[2 * i] = f0; f[2 * i + 1] = f1; zs += z;
    }
    const double Z = std::max(zs, 1e-12); const float iz = (float)(1.0 / Z);
#pragma omp parallel for
    for (int64_t i = 0; i < 2 * n; ++i) rep[i] = f[i] * iz;
    c.last_nout = 0;
    return Z;
}

double repulsion(Ctx& c, const float* y, float* rep) {
    const int64_t n = c.n;
    float lo0 = y[0], lo1 = y[1], hi0 = y[0], hi1 = y[1];
#pragma omp parallel for reduction(min : lo0, lo1) reduction(max : hi0, hi1)
    for (int64_t i = 0; i < n; ++i) {
        lo0 = std::min(lo0, y[2 * i]); hi0 = std::max(hi0, y[2 * i]);
        lo1 = std::min(lo1, y[2 * i + 1]); hi1 = std::max(hi1, y[2 * i + 1]);
    }
    // Robust grid: when a few far points stretch the map, the grid covers the 0.5-99.5% box (+25% margin) and the
    // points outside it get exact pairwise repulsion with every point (n x outliers; the grid would otherwise grow
    // with the outliers' extent, not with n).
    double b0 = lo0, b1 = lo1, e0 = hi0, e1 = hi1;
    std::vector<int32_t>& outl = c.outl; outl.clear();
    if ((int64_t)c.isout.size() != n) c.isout.assign(n, 0);
    if (c.robust && n >= 1000) {
        const int S = (int)std::min<int64_t>(n, 8192);
        std::vector<float> v0(S), v1(S);
        for (int k = 0; k < S; ++k) { const int64_t i = (int64_t)k * n / S; v0[k] = y[2 * i]; v1[k] = y[2 * i + 1]; }
        const int ql = (int)(0.005 * S), qh = std::max(ql, (int)std::ceil(0.995 * S) - 1);
        std::nth_element(v0.begin(), v0.begin() + ql, v0.end()); const float q0l = v0[ql];
        std::nth_element(v0.begin(), v0.begin() + qh, v0.end()); const float q0h = v0[qh];
        std::nth_element(v1.begin(), v1.begin() + ql, v1.end()); const float q1l = v1[ql];
        std::nth_element(v1.begin(), v1.begin() + qh, v1.end()); const float q1h = v1[qh];
        const double er = std::max((double)q0h - q0l, (double)q1h - q1l), mg = 0.25 * er + 2.0 * c.cell;
        const double rb0 = q0l - mg, rb1 = q1l - mg, re0 = q0h + mg, re1 = q1h + mg;
        const double full = std::max((double)hi0 - lo0, (double)hi1 - lo1);
        if (full > 1.5 * std::max(re0 - rb0, re1 - rb1)) {
            for (int64_t i = 0; i < n; ++i) {
                const bool o = y[2 * i] < rb0 || y[2 * i] > re0 || y[2 * i + 1] < rb1 || y[2 * i + 1] > re1;
                c.isout[i] = o; if (o) outl.push_back((int32_t)i);
            }
            if ((int64_t)outl.size() > n / 50) {          // not a few strays: whole-map grid
                for (int32_t i : outl) c.isout[i] = 0;
                outl.clear();
            } else { b0 = rb0; b1 = rb1; e0 = re0; e1 = re1; }
        }
    }
    const uint8_t* isout = c.isout.data();
    const bool any_out = !outl.empty();
    const double extent = std::max(e0 - b0, e1 - b1) + 1e-6;
    const int need = 2 * (std::min(c.max_n / 2 - 3, std::max(30, (int)(extent / c.cell) + 2)) + 3);
    int N = c.fastN.back();
    for (int v : c.fastN) if (v >= need) { N = v; break; }
    N = std::min(N, c.max_n);
    c.p3m_on = 0;
    // the split's cost model (a serial pass over the points and cells) re-evaluated every 8th call while it says
    // 'no split' (the map's occupancy changes slowly); a 'split' decision rebuilds its cell lists every call
    // Very wide maps: the grid has at most max_n nodes per axis, so past extent = cell (max_n / 2 - 5) its cell is
    // larger than asked for and approaches the kernel's width; the grid alone then cannot resolve the repulsion between
    // map neighbours (the 3-D grid of 0.3.0 failed this way). The split is then used whatever it costs, with its radii
    // kept at their size in far-grid cells if that grid is capped too.
    const bool capped = c.p3m_r1 > 0.f && c.alpha == 1.0 && extent / (c.max_n / 2 - 5) > 1.06 * c.cell;
    const bool p3m_eval = c.p3m_skip <= 0 || capped;
    if (!p3m_eval) c.p3m_skip--;
    if (c.p3m_r1 > 0.f && c.alpha == 1.0 && p3m_eval) {
        // near/far split: far field (K S) on a coarse grid, near field (K (1 - S), d < r1) exact over a cell list.
        // Chosen per call when cheaper (near pairs counted from the cell occupancy).
        const int need_f = 2 * (std::min(c.max_n / 2 - 3, std::max(30, (int)(extent / c.p3m_cell) + 2)) + 3);
        int Nf = c.fastN.back();
        for (int v : c.fastN) if (v >= need_f) { Nf = v; break; }
        Nf = std::min(Nf, c.max_n);
        double pr0 = std::fabs(c.p3m_r0), pr1 = c.p3m_r1;
        if (capped) {
            const double grow = extent / (Nf / 2 - 5) / c.p3m_cell;          // far cell over the cell the radii were set for
            if (grow > 1.06) { const double g = std::pow(1.05, std::ceil(std::log(grow) / std::log(1.05))); pr0 *= g; pr1 *= g; }
            const double cells = ((e0 - b0) / (0.5 * pr1) + 1) * ((e1 - b1) / (0.5 * pr1) + 1), room = 16.0 * n + 4096;
            if (cells > room) {         // a sparse map: larger list cells (and radii with them), so that the list stays O(n)
                const double g = std::pow(1.05, std::ceil(0.5 * std::log(cells / room) / std::log(1.05)) + 1); pr0 *= g; pr1 *= g;
            }
        }
        const double r1 = pr1, cs = 0.5 * r1;       // cells of r1/2, 5 x 5 neighbourhood
        const int nx = (int)((e0 - b0) / cs) + 1, ny = (int)((e1 - b1) / cs) + 1;
        if ((int64_t)nx * ny <= 16 * n + 4096) {
            std::vector<int64_t>& st = c.nb_st; st.assign((size_t)nx * ny + 1, 0);
            if ((int64_t)c.nb_ord.size() < n) c.nb_ord.resize(n);
            std::vector<int32_t> cid((size_t)n);
            for (int64_t i = 0; i < n; ++i) {
                if (any_out && isout[i]) { cid[i] = -1; continue; }
                const int cx = std::min(nx - 1, std::max(0, (int)((y[2 * i] - b0) / cs))), cy = std::min(ny - 1, std::max(0, (int)((y[2 * i + 1] - b1) / cs)));
                cid[i] = cx * ny + cy; st[cid[i] + 1]++;
            }
            double pairs = 0.0; std::vector<double>& upto = c.nb_upto; upto.assign((size_t)nx * ny + 1, 0.0);      // pairs before each cell
            for (int cx = 0; cx < nx; ++cx) for (int cy = 0; cy < ny; ++cy) {
                upto[(int64_t)cx * ny + cy] = pairs;
                const int64_t cc = st[(int64_t)cx * ny + cy + 1]; if (!cc) continue;
                int64_t nbc = 0;
                for (int dx = -2; dx <= 2; ++dx) for (int dy = -2; dy <= 2; ++dy) {
                    const int ax = cx + dx, ay = cy + dy;
                    if (ax >= 0 && ax < nx && ay >= 0 && ay < ny) nbc += st[(int64_t)ax * ny + ay + 1];
                }
                pairs += (double)cc * nbc;
            }
            upto[(int64_t)nx * ny] = pairs;
            const double std_ms = 0.15 + 1.3e-6 * (double)N * N * std::log2((double)N) + 1.5e-5 * n;
            const double p3m_ms = 0.15 + 1.3e-6 * (double)Nf * Nf * std::log2((double)Nf) + 1.5e-5 * n + c.p3m_pair_ms * pairs;   // near pairs (measured ~3e-7 ms each, 6 threads)
            // exact pairs (n <= exact2) when cheaper than both grids: small maps
            const bool exact_cheaper = n <= c.exact2 && 1.5e-7 * (double)n * n < std::min(p3m_ms, std_ms);
            const bool use = (p3m_ms < std_ms || c.p3m_r0 < 0.f || capped) && !exact_cheaper;
            if (!use) c.p3m_skip = 7;
            if (use) {
                c.p3m_e0 = (float)pr0; c.p3m_e1 = (float)pr1;
                for (int64_t k = 1; k <= (int64_t)nx * ny; ++k) st[k] += st[k - 1];
                std::vector<int64_t> fill(st.begin(), st.end() - 1);
                for (int64_t i = 0; i < n; ++i) if (cid[i] >= 0) c.nb_ord[fill[cid[i]]++] = (int32_t)i;
                c.p3m_on = 1; N = Nf; c.p3m_skip = 0;
                c.nb_f.assign((size_t)2 * n, 0.f);
                const int32_t* ord = c.nb_ord.data(); const int64_t* stp = st.data(); float* nf = c.nb_f.data();
                const int64_t used = stp[(int64_t)nx * ny], cells = (int64_t)nx * ny, S = used + 16; const int T = c.nthreads;
                // points copied in cell order: the cells (ax, cy - 2 .. cy + 2) are one contiguous run
                std::vector<float> s0((size_t)S, 0.f), s1((size_t)S, 0.f), acc((size_t)T * 2 * S, 0.f);
                for (int64_t q = 0; q < used; ++q) { s0[q] = y[2 * (int64_t)ord[q]]; s1[q] = y[2 * (int64_t)ord[q] + 1]; }
                const float r0sq = c.p3m_e0 * c.p3m_e0, idr = 1.f / (c.p3m_e1 * c.p3m_e1 - r0sq); double z = 0.0;
#pragma omp parallel num_threads(T) reduction(+ : z)
                {
                    const int t = omp_get_thread_num(); float *f0 = acc.data() + (size_t)t * 2 * S, *f1 = f0 + S;
                    auto cut = [&](int u) { return u >= T ? cells : (int64_t)(std::lower_bound(upto.begin(), upto.end(), pairs * u / T) - upto.begin()); };      // equal shares of the pairs
                    for (int64_t cc = t ? cut(t) : 0, end = cut(t + 1); cc < end; ++cc) {
                        const int64_t a = stp[cc], e = stp[cc + 1]; if (a == e) continue;
                        const int cx = (int)(cc / ny), cy = (int)(cc % ny), lo = std::max(0, cy - 2), hi = std::min(ny - 1, cy + 2);
                        // the cell itself, then the later half of the cells around it, each pair of points once
                        int64_t rs[3] = {e}, re[3] = {stp[(int64_t)cx * ny + hi + 1]}; int nr = 1;
                        for (int ax = cx + 1; ax <= std::min(nx - 1, cx + 2); ++ax) { rs[nr] = stp[(int64_t)ax * ny + lo]; re[nr++] = stp[(int64_t)ax * ny + hi + 1]; }
                        auto rows = [&](int64_t i, auto R) {
                            z += repel<R, true, false>(s0.data(), s1.data(), i, a, e, r0sq, idr, f0, f1);
                            for (int k = 0; k < nr; ++k) if (rs[k] < re[k]) z += 2.0 * repel<R, true, true>(s0.data(), s1.data(), i, rs[k], re[k], r0sq, idr, f0, f1);
                        };
                        int64_t i = a;
                        for (; i + 4 <= e; i += 4) rows(i, std::integral_constant<int, 4>());
                        if (e - i >= 2) { rows(i, std::integral_constant<int, 2>()); i += 2; }
                        if (i < e) rows(i, std::integral_constant<int, 1>());
                    }
#pragma omp barrier
#pragma omp for schedule(static)
                    for (int64_t q = 0; q < used; ++q) {
                        float u = 0.f, w = 0.f; for (int v = 0; v < T; ++v) { u += acc[(size_t)v * 2 * S + q]; w += acc[(size_t)v * 2 * S + S + q]; }
                        nf[2 * (int64_t)ord[q]] = u; nf[2 * (int64_t)ord[q] + 1] = w;
                    }
                }
                c.znear = z - (double)used;                  // minus the pairs i = i
            }
        }
    }
    if (n <= c.exact2 && !c.p3m_on) {
        // exact pairs when cheaper than this grid (cost model fitted on 6 threads: exact ~1.27e-7 n^2 ms,
        // grid ~0.15 + 1.3e-6 N^2 log2 N + 1.5e-5 n ms); deterministic, depends only on n and the map's extent
        const double ex_ms = 1.5e-7 * (double)n * n;      // measured 1.27e-7, margin toward the grid
        const double ff_ms = 0.15 + 1.3e-6 * (double)N * N * std::log2((double)N) + 1.5e-5 * n;
        if (ex_ms < ff_ms) return repulsion2_exact(c, y, rep);
    }
    const int G = N / 2 - 2;
    const double h_need = extent / (G - 3);
    const int64_t rung = (int64_t)std::ceil(std::log(h_need / 1e-4) / std::log(1.05));
    const double h = 1e-4 * std::pow(1.05, (double)rung);          // >= h_need: the grid still covers the box
    const double L0 = b0 - h, L1 = b1 - h, inv_h = 1.0 / h;
    FFTPlan& p = plan_for(c, N);
    const int NC = N / 2 + 1; const int64_t NN = (int64_t)N * N;
    const double a = c.alpha;
    const fftwf_complex* KF = kernels_for(c, p, N, rung, h);
    // spread straight into the FFT grid: points bucketed by stencil centre row, rows split into 2T bands of about
    // equal point counts (>= 2 rows each); even bands, then odd bands, so concurrent bands never touch a row
    const int T = c.nthreads;
    if ((int64_t)c.prow.size() < n) { c.prow.resize(n); c.pord.resize(n); }
    int32_t* prow = c.prow.data(); int32_t* pord = c.pord.data();
    c.rcnt.assign((size_t)G + 1, 0);
    {
        std::vector<int64_t> tcnt((size_t)T * G, 0);
#pragma omp parallel num_threads(T)
        {
            const int t = omp_get_thread_num(); int64_t* tc = tcnt.data() + (int64_t)t * G;
#pragma omp for schedule(static)
            for (int64_t i = 0; i < n; ++i) {
                if (any_out && isout[i]) { prow[i] = -1; continue; }
                const double g0 = (y[2 * i] - L0) * inv_h;
                const int r = (int)std::min(std::max(std::floor(g0 + 0.5), 1.0), G - 2.0);
                prow[i] = r; tc[r]++;
            }
        }
        // per-(row, thread) offsets keep the bucket order deterministic (thread t's static chunk is fixed)
        int64_t off = 0;
        std::vector<int64_t> toff((size_t)T * G);
        for (int r = 0; r < G; ++r) { c.rcnt[r] = off; for (int t = 0; t < T; ++t) { toff[(int64_t)t * G + r] = off; off += tcnt[(int64_t)t * G + r]; } }
        c.rcnt[G] = off;
#pragma omp parallel num_threads(T)
        {
            const int t = omp_get_thread_num(); int64_t* to = toff.data() + (int64_t)t * G;
#pragma omp for schedule(static)
            for (int64_t i = 0; i < n; ++i) if (prow[i] >= 0) pord[to[prow[i]]++] = (int32_t)i;
        }
    }
    const int64_t* rc = c.rcnt.data();
    const int64_t used = rc[G];
    const int NB = 2 * T;
    std::vector<int> bs((size_t)NB + 1, G);
    bs[0] = 0;
    {
        int r = 0;
        for (int b = 1; b < NB; ++b) {
            const int64_t target = used * b / NB;
            int r2 = std::max(r + 2, bs[b - 1] + 2);
            while (r2 < G && rc[r2] < target) ++r2;
            bs[b] = std::min(r2, G); r = bs[b];
        }
        for (int b = 1; b <= NB; ++b) bs[b] = std::max(bs[b], bs[b - 1]);
        bs[NB] = G;
    }
#pragma omp parallel for collapse(2)
    for (int ch = 0; ch < 3; ++ch)
        for (int r = 0; r < G; ++r) std::memset(p.grid + (int64_t)ch * NN + (int64_t)r * N, 0, sizeof(float) * G);
    for (int phase = 0; phase < 2; ++phase) {
#pragma omp parallel for schedule(dynamic, 1) num_threads(T)
        for (int b = phase; b < NB; b += 2) {
            float wx[3], wy[3];
            float* g0p = p.grid; float* g1p = p.grid + NN; float* g2p = p.grid + 2 * NN;
            for (int64_t q = rc[bs[b]]; q < rc[bs[b + 1]]; ++q) {
                const int64_t i = pord[q];
                const double g0 = (y[2 * i] - L0) * inv_h, g1 = (y[2 * i + 1] - L1) * inv_h;
                const double c0 = std::min(std::max(std::floor(g0 + 0.5), 1.0), G - 2.0), c1 = std::min(std::max(std::floor(g1 + 0.5), 1.0), G - 2.0);
                lag3((float)(g0 - c0), wx); lag3((float)(g1 - c1), wy);
                const int64_t bb = ((int64_t)c0 - 1) * N + (int64_t)c1 - 1;
                const float v0 = y[2 * i], v1 = y[2 * i + 1];
#if defined(__SSE2__)
                const __m128 wv = _mm_setr_ps(wy[0], wy[1], wy[2], 0.f), V0 = _mm_set1_ps(v0), V1 = _mm_set1_ps(v1);
                for (int aa = 0; aa < 3; ++aa) {        // (a fourth cell gets 0: inside the grid's padding)
                    const int64_t k = bb + aa * N; const __m128 w = _mm_mul_ps(_mm_set1_ps(wx[aa]), wv);
                    _mm_storeu_ps(g0p + k, _mm_add_ps(_mm_loadu_ps(g0p + k), w));
                    _mm_storeu_ps(g1p + k, _mm_add_ps(_mm_loadu_ps(g1p + k), _mm_mul_ps(w, V0)));
                    _mm_storeu_ps(g2p + k, _mm_add_ps(_mm_loadu_ps(g2p + k), _mm_mul_ps(w, V1)));
                }
#else
                for (int aa = 0; aa < 3; ++aa)
                    for (int cc = 0; cc < 3; ++cc) {
                        const float w = wx[aa] * wy[cc]; const int64_t k = bb + aa * N + cc;
                        g0p[k] += w; g1p[k] += w * v0; g2p[k] += w * v1;
                    }
#endif
            }
        }
    }
    p.fft->forward(p.grid, (std::complex<float>*)p.F, 3, G);         // rows >= G are zero padding
    const int64_t NNC = (int64_t)N * NC;
    const float scale = 1.f / (float)NN;
    double zgrid = 0.0;
    // Z's grid part sum_i (K1 * rho)(y_i) = sum_q rho_q (K1 * rho)_q (read-back weights = spreading weights) is taken
    // from the spectrum (Parseval, K1 real and even): no inverse FFT for the K1 channel.
#pragma omp parallel for reduction(+ : zgrid) schedule(static)
    for (int64_t row = 0; row < N; ++row) {
        const int64_t at = row * NC; const float* K1 = (const float*)(KF + at); const float* K2 = (const float*)(KF + NNC + at); float zr[8] = {};
        for (int ch = 0; ch < 3; ++ch) {
            const float* __restrict f = (const float*)(p.F + ch * NNC + at); float* __restrict t = (float*)(p.T + ch * NNC + at);
#pragma omp simd
            for (int k = 0; k < NC; ++k) {
                const float fr = f[2 * k], fi = f[2 * k + 1], kr = K2[2 * k], ki = K2[2 * k + 1];
                t[2 * k] = (fr * kr - fi * ki) * scale; t[2 * k + 1] = (fr * ki + fi * kr) * scale;
            }
        }
        const float* f = (const float*)(p.F + at); auto e = [&](int k) { return (f[2 * k] * f[2 * k] + f[2 * k + 1] * f[2 * k + 1]) * K1[2 * k]; };
        int k = 0; for (; k + 8 <= NC; k += 8) for (int l = 0; l < 8; ++l) zr[l] += e(k + l);
        double z = 0.0; for (int l = 0; l < 8; ++l) z += zr[l];
        for (; k < NC; ++k) z += e(k);
        zgrid += 2.0 * z - e(0) - (N % 2 == 0 ? e(NC - 1) : 0.f);           // the other half of the spectrum mirrors this one
    }
    zgrid /= (double)NN;
    p.fft->inverse((std::complex<float>*)p.T, p.phi, 3, G);          // only rows < G are read back
    float kself[3][3];
    for (int aa = 0; aa < 3; ++aa) for (int cc = 0; cc < 3; ++cc) kself[aa][cc] = (float)(std::pow(1.0 + (aa * aa + cc * cc) * h * h / a, -a) * (c.p3m_on ? p3m_S(std::sqrt((double)(aa * aa + cc * cc)) * h, c.p3m_e0, c.p3m_e1) : 1.0));
    double zs = 0.0;
    float* io = c.interp.data();
    const int64_t no = (int64_t)outl.size(); const int32_t* ol = outl.data();
#pragma omp parallel for reduction(+ : zs) schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        if (any_out && isout[i]) continue;
        float wx[3], wy[3];
        const double g0 = (y[2 * i] - L0) * inv_h, g1 = (y[2 * i + 1] - L1) * inv_h;
        const double c0 = std::min(std::max(std::floor(g0 + 0.5), 1.0), G - 2.0), c1 = std::min(std::max(std::floor(g1 + 0.5), 1.0), G - 2.0);
        lag3((float)(g0 - c0), wx); lag3((float)(g1 - c1), wy);
        const int64_t b = ((int64_t)c0 - 1) * N + (int64_t)c1 - 1;
        float acc[4] = {0, 0, 0, 0};
        float s = 0.f;
#if defined(__SSE2__)
        const __m128 wv = _mm_setr_ps(wy[0], wy[1], wy[2], 0.f), x0 = _mm_set1_ps(wx[0]), x1 = _mm_set1_ps(wx[1]), x2 = _mm_set1_ps(wx[2]);
        __m128 q[4]; q[0] = _mm_setzero_ps();
        for (int ch = 0; ch < 3; ++ch) {
            const float* g = p.phi + ch * NN + b;
            q[ch + 1] = _mm_mul_ps(wv, _mm_add_ps(_mm_add_ps(_mm_mul_ps(x0, _mm_loadu_ps(g)), _mm_mul_ps(x1, _mm_loadu_ps(g + N))), _mm_mul_ps(x2, _mm_loadu_ps(g + 2 * N))));
        }
        _MM_TRANSPOSE4_PS(q[0], q[1], q[2], q[3]);
        _mm_storeu_ps(acc, _mm_add_ps(_mm_add_ps(q[0], q[1]), q[2]));
#else
        for (int aa = 0; aa < 3; ++aa)
            for (int cc = 0; cc < 3; ++cc) {
                const float w = wx[aa] * wy[cc]; const int64_t k = b + aa * N + cc;
                acc[1] += w * p.phi[k]; acc[2] += w * p.phi[NN + k]; acc[3] += w * p.phi[2 * NN + k];
            }
#endif
        // self term sum_{aa,cc,a2,c2} wx wy wx' wy' kself[|aa-a2|][|cc-c2|], grouped by offset (9 terms, not 81)
        const float ua[3] = {wx[0] * wx[0] + wx[1] * wx[1] + wx[2] * wx[2], 2.f * (wx[0] * wx[1] + wx[1] * wx[2]), 2.f * wx[0] * wx[2]};
        const float va[3] = {wy[0] * wy[0] + wy[1] * wy[1] + wy[2] * wy[2], 2.f * (wy[0] * wy[1] + wy[1] * wy[2]), 2.f * wy[0] * wy[2]};
        for (int d1 = 0; d1 < 3; ++d1) for (int d2 = 0; d2 < 3; ++d2) s += ua[d1] * va[d2] * kself[d1][d2];
        // exact interaction with the outliers (grid holds the inliers only)
        float zo = 0.f, fo0 = 0.f, fo1 = 0.f;
        for (int64_t u = 0; u < no; ++u) {
            const int64_t o = ol[u]; const float d0 = y[2 * i] - y[2 * o], d1 = y[2 * i + 1] - y[2 * o + 1];
            float k_, kk_; kern_pair((double)d0 * d0 + (double)d1 * d1, a, k_, kk_);
            zo += k_; fo0 += kk_ * d0; fo1 += kk_ * d1;
        }
        io[5 * i] = acc[0]; io[5 * i + 1] = acc[1]; io[5 * i + 2] = acc[2] - fo0; io[5 * i + 3] = acc[3] - fo1; io[5 * i + 4] = s;
        zs += -(double)s + zo;
    }
    // outlier rows: exact sums over every other point
    std::vector<float> ofo((size_t)2 * no);
    double zo_rows = 0.0;
#pragma omp parallel for reduction(+ : zo_rows) schedule(dynamic, 1)
    for (int64_t u = 0; u < no; ++u) {
        const int64_t o = ol[u]; double z = 0, f0 = 0, f1 = 0;
        for (int64_t j = 0; j < n; ++j) {
            if (j == o) continue;
            const float d0 = y[2 * o] - y[2 * j], d1 = y[2 * o + 1] - y[2 * j + 1];
            float k_, kk_; kern_pair((double)d0 * d0 + (double)d1 * d1, a, k_, kk_);
            z += k_; f0 += kk_ * d0; f1 += kk_ * d1;
        }
        ofo[2 * u] = (float)f0; ofo[2 * u + 1] = (float)f1; zo_rows += z;
    }
    const double znear = c.p3m_on ? c.znear : 0.0;
    const double Z = std::max(zs + zgrid + zo_rows + znear, 1e-12);
    const float iz = (float)(1.0 / Z);
    const float* nfp = c.p3m_on ? c.nb_f.data() : nullptr;
#pragma omp parallel for
    for (int64_t i = 0; i < n; ++i) {
        if (any_out && isout[i]) continue;
        rep[2 * i] = (y[2 * i] * io[5 * i + 1] - io[5 * i + 2] + (nfp ? nfp[2 * i] : 0.f)) * iz;
        rep[2 * i + 1] = (y[2 * i + 1] * io[5 * i + 1] - io[5 * i + 3] + (nfp ? nfp[2 * i + 1] : 0.f)) * iz;
    }
    for (int64_t u = 0; u < no; ++u) { rep[2 * (int64_t)ol[u]] = ofo[2 * u] * iz; rep[2 * (int64_t)ol[u] + 1] = ofo[2 * u + 1] * iz; }
    c.last_nout = no;
    return Z;
}

// ------------------------------------------------------------------------------------------------ point LMC
// Fused: data distances (landmarks as the vector dimension), A/B and the correlation sums, then the gradient per
// sample and its scatter (+ centre coherence) into c.gl (double [n][2]).
// 1 / mean squared radius of the (centred) map
double inv_mean_r2(const float* y, int64_t n, int dim) {
    double s = 0;
#pragma omp parallel for reduction(+ : s)
    for (int64_t i = 0; i < n * dim; ++i) s += (double)y[i] * y[i];
    return (double)n / std::max(s, 1e-12);
}
// 1 up to 2.5 root-mean-square radii from the centre, falling to 0 at 4 (far = inv_mean_r2, or 0: always 1)
inline double bulk(const float* yi, int dim, double far) {
    double r2 = 0; for (int d = 0; d < dim; ++d) r2 += (double)yi[d] * yi[d];
    return std::min(1.0, std::max(0.0, (4.0 - std::sqrt(r2 * far)) / 1.5));
}
void lmc_finish(Ctx& c, const float* y, double sa, double sb, double saa, double sbb, double sab, double tp1);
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
// Landmark bank: squared data distances of all n points to bank_L random landmarks, once (n x bank_L x D FMAs).
static void build_bank(Ctx& c) {
    const int64_t n = c.n; const int D = c.D, BL = c.bank_L;
    c.bank_lm.resize(BL);
    for (int b = 0; b < BL; ++b) c.bank_lm[b] = (int32_t)c.rng.below(n);
    const int S = (BL + 15) / 16 * 16; std::vector<float> LT((size_t)D * S, 0.f), lsq(S, 0.f);      // panels of 16 landmarks
    for (int b = 0; b < BL; ++b) {
        const float* xl = c.x + (int64_t)c.bank_lm[b] * D; float s_ = 0.f, *p = LT.data() + (size_t)(b / 16 * 16) * D + b % 16;
        for (int t = 0; t < D; ++t) { p[16 * t] = xl[t]; s_ += xl[t] * xl[t]; }
        lsq[b] = s_;
    }
    c.bank.resize((size_t)n * BL);
    const float* xsq = c.xsq.data(); const int64_t R = 32, blocks = (n + R - 1) / R;       // rows per pass over the panels
#pragma omp parallel
    {
        std::vector<float> v((size_t)R * S);
#pragma omp for schedule(static)
        for (int64_t q = 0; q < blocks; ++q) {
            const int64_t i0 = q * R; const int m = (int)std::min(R, n - i0);
            for (int j = 0; j < S; j += 16) {
                const float* p = LT.data() + (size_t)j * D; int u = 0;
                for (; u + 4 <= m; u += 4) em_block<4>(c.x + (i0 + u) * D, p, lsq.data() + j, D, v.data() + (size_t)u * S + j, S);
                for (; u < m; ++u) em_block<1>(c.x + (i0 + u) * D, p, lsq.data() + j, D, v.data() + (size_t)u * S + j, S);
            }
            for (int u = 0; u < m; ++u) {
                const int64_t i = i0 + u; const float *a = v.data() + (size_t)u * S, *xi = c.x + i * D; float* out = c.bank.data() + (size_t)i * BL; int close = 0;
#pragma omp simd reduction(+ : close)
                for (int b = 0; b < BL; ++b) { const float d2 = a[b] + xsq[i]; close += d2 < 1e-3f * (xsq[i] + lsq[b]); out[b] = std::max(d2, 0.f); }
                if (close) for (int b = 0; b < BL; ++b) if (a[b] + xsq[i] < 1e-3f * (xsq[i] + lsq[b])) {      // rounding: from the differences
                    float e2 = 0.f; const float* xl = c.x + (int64_t)c.bank_lm[b] * D;
                    for (int t = 0; t < D; ++t) { const float e = xi[t] - xl[t]; e2 += e * e; }
                    out[b] = e2;
                }
            }
        }
    }
    c.bank_ranked = 0;
    if (c.rank_global) {
        // store the data side as its global rank (the same transform as the point-LMC pass: v = sqrt(sqrt(d2) + 1e-6),
        // rank = empirical CDF over point / landmark pairs, here from the whole bank, so every step is a fresh sample
        // at the cost of a reused one)
        const int NL = 16385; const size_t NB = c.bank.size();
        float* bk = c.bank.data();
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            float* r = bk + (size_t)i * BL;
            if (c.geo_w > 0.f) {            // a share of the distances along the data (never below the straight line)
                const float* gr = c.G + (int64_t)c.ga[i] * c.gk; const float gw = c.geo_w;
                for (int b = 0; b < BL; ++b) {
                    const float dh = std::sqrt(r[b]) + 1e-6f;
                    r[b] = std::sqrt((1.f - gw) * dh + gw * std::max(dh, gr[c.ga[c.bank_lm[b]]]));
                }
            } else
                for (int b = 0; b < BL; ++b) r[b] = std::sqrt(std::sqrt(r[b]) + 1e-6f);
        }
        // empirical CDF from a fine histogram (linear time; the sort of the bank cost ~0.3 s)
        float lo = bk[0], hmax = bk[0];
#pragma omp parallel for reduction(min : lo) reduction(max : hmax)
        for (int64_t e = 0; e < (int64_t)NB; ++e) { lo = std::min(lo, bk[e]); hmax = std::max(hmax, bk[e]); }
        const int H = 1 << 18; std::vector<double> cum(H + 1, 0.0);
        const double hs = hmax > lo ? (double)H / ((double)hmax - lo) : 0.0;
        {
            std::vector<uint32_t> hist(H, 0);
#pragma omp parallel
            {
                std::vector<uint32_t> own(H, 0);
#pragma omp for schedule(static) nowait
                for (int64_t e = 0; e < (int64_t)NB; ++e) own[std::min(H - 1, (int)(((double)bk[e] - lo) * hs))]++;
#pragma omp critical
                for (int h = 0; h < H; ++h) hist[h] += own[h];
            }
            for (int h = 0; h < H; ++h) cum[h + 1] = cum[h] + hist[h];
            for (double& v : cum) v /= (double)NB;
        }
        auto cdf = [&](double v) {      // fraction of bank values <= v (linear within a histogram bin)
            const double u = std::min(std::max((v - lo) * hs, 0.0), (double)H);
            const int h = std::min(H - 1, (int)u);
            return cum[h] + (u - h) * (cum[h + 1] - cum[h]);
        };
        int hq = 0; while (hq < H && cum[hq + 1] < 0.9999) ++hq;
        const float hi = (float)(lo + (hq + 1) / hs);
        c.lut.resize(NL); c.lut_lo = lo; c.lut_inv = hi > lo ? (float)(NL - 1) / (hi - lo) : 0.f;
        for (int j = 0; j < NL; ++j) c.lut[j] = (float)cdf(lo + ((double)hi - lo) * j / (NL - 1));
        const float* lt = c.lut.data(); const float inv = c.lut_inv;
#pragma omp parallel for schedule(static)
        for (int64_t e = 0; e < (int64_t)NB; ++e) {
            const float u = std::min(std::max((bk[e] - lo) * inv, 0.f), (float)(NL - 1) - 1e-3f);
            const int j = (int)u; const float f = u - (float)j;
            bk[e] = lt[j] + f * (lt[j + 1] - lt[j]);
        }
        c.bank_ranked = 1;
    }
}
// Weight of a point's own pull and of its cluster's: see bulk(). Computed once per iteration for the point and the cluster LMC.
void bulk_weights(Ctx& c, const float* y) {
    const int64_t n = c.n; c.bw.resize((size_t)n);
    if (!c.far_own) { std::fill(c.bw.begin(), c.bw.end(), 1.f); return; }
    const float far = (float)inv_mean_r2(y, n, 2); float* w = c.bw.data();
#pragma omp parallel for simd schedule(static)
    for (int64_t i = 0; i < n; ++i) w[i] = std::min(1.f, std::max(0.f, (4.f - std::sqrt((y[2 * i] * y[2 * i] + y[2 * i + 1] * y[2 * i + 1]) * far)) * (1.f / 1.5f)));
}
// One sampled point against the L landmarks (lx, ly) with data sides Bq: A = sqrt(d + 1e-6), d the map distance.
// t: sums of A, A^2, A B; g: sums of B v, v and A v with v = (y_i - y_l) / (A d) (x and y each; pairs closer than 1e-9 left out).
static inline void lmc_row(float yi0, float yi1, const float* lx, const float* ly, const float* Bq, int L, float* t, float* g) {
    using namespace sv;
    const vf Y0 = set(yi0), Y1 = set(yi1), eps = set(1e-6f), tiny = set(1e-30f), near = set(1e-9f);
    vf sa = set(0.f), saa = sa, sab = sa, b0 = sa, b1 = sa, v0 = sa, v1 = sa, a0 = sa, a1 = sa;
    groups(L / 8, [&](int l, auto M) {          // several vectors side by side: the two roots make a long chain
        vf d0[M], d1[M], r2[M], r[M], u[M], q[M];
        for (int k = 0; k < M; ++k) { d0[k] = Y0 - load(lx + 8 * (l + k)); d1[k] = Y1 - load(ly + 8 * (l + k)); r2[k] = max(fma(d0[k], d0[k], d1[k] * d1[k]), tiny); }
        for (int k = 0; k < M; ++k) r[k] = rsqrt(r2[k]);          // 1 / d
        for (int k = 0; k < M; ++k) { const vf d = r2[k] * r[k], rr = only_ge(r[k], d, near); u[k] = d + eps; d0[k] = d0[k] * rr; d1[k] = d1[k] * rr; a0 = a0 + d0[k]; a1 = a1 + d1[k]; saa = saa + u[k]; }
        for (int k = 0; k < M; ++k) q[k] = rsqrt(u[k]);
        for (int k = 0; k < M; ++k) {
            const vf A = u[k] * q[k], B = load(Bq + 8 * (l + k)), x0 = d0[k] * q[k], x1 = d1[k] * q[k];
            sa = sa + A; sab = fma(A, B, sab); v0 = v0 + x0; v1 = v1 + x1; b0 = fma(B, x0, b0); b1 = fma(B, x1, b1);
        }
    });
    t[0] = sum(sa); t[1] = sum(saa); t[2] = sum(sab); g[0] = sum(b0); g[1] = sum(b1); g[2] = sum(v0); g[3] = sum(v1); g[4] = sum(a0); g[5] = sum(a1);
}
// Point LMC with the ranked landmark bank, in one pass over the sample: the gradient of a point is linear in three sums that do not
// depend on the correlation, so they are taken together with the correlation's own. Leaves the pull (own part and shared part mixed) in ex.
void point_lmc_bank(Ctx& c, const float* y, float* ex) {
    const double tps = omp_get_wtime();
    const int64_t m = c.m, n = c.n; const int L = c.L, T = c.nthreads;
    if (c.bank.empty()) { c.lmc_calls = 0; }
    const bool fresh = (c.lmc_calls++ % c.reuse) == 0 || c.bank.empty() || c.lut.empty();
    if (fresh) {
        std::vector<int32_t>& cnt = c.pcnt; cnt.assign((size_t)n, 0);
        for (int64_t q = 0; q < m; ++q) ++cnt[c.rng.below(n)];
        int64_t q = 0; for (int64_t i = 0; i < n; ++i) for (int k = cnt[i]; k > 0; --k) c.pts[q++] = i;       // in memory order
        if (c.bank.empty()) build_bank(c);
        // a random window of L consecutive bank columns (bank landmarks are random, so any window is a random
        // landmark set; rows are then read contiguously instead of L scattered loads)
        const int BL = c.bank_L, s0 = (int)c.rng.below(BL), k1 = std::min(L, BL - s0);
        for (int l = 0; l < L; ++l) c.lm[l] = c.bank_lm[(s0 + l) % BL];
        double sb = 0, sbb = 0;
#pragma omp parallel for reduction(+ : sb, sbb) schedule(static)
        for (int64_t q = 0; q < m; ++q) {
            if (q + 6 < m) { const float* ahead = c.bank.data() + (size_t)c.pts[q + 6] * BL + s0; for (int l = 0; l < k1; l += 16) __builtin_prefetch(ahead + l); }      // (strides too long for the hardware)
            const float* br = c.bank.data() + (size_t)c.pts[q] * BL; float* Bq = c.Bbuf.data() + q * L; float tb = 0, tbb = 0;
            std::memcpy(Bq, br + s0, sizeof(float) * k1); if (k1 < L) std::memcpy(Bq + k1, br, sizeof(float) * (L - k1));
#pragma omp simd reduction(+ : tb, tbb)
            for (int l = 0; l < L; ++l) { tb += Bq[l]; tbb += Bq[l] * Bq[l]; }
            sb += tb; sbb += tbb;
        }
        c.sb_c = sb; c.sbb_c = sbb;
    }
    alignas(32) float lx[256], ly[256];
    for (int l = 0; l < L; ++l) { lx[l] = y[2 * (int64_t)c.lm[l]]; ly[l] = y[2 * (int64_t)c.lm[l] + 1]; }
    const double tp0 = omp_get_wtime(); c.tl[0] += tp0 - tps;
    c.gs.resize((size_t)6 * m); float* gs = c.gs.data(); const float* B = c.Bbuf.data();
    double sa = 0, saa = 0, sab = 0;
#pragma omp parallel for reduction(+ : sa, saa, sab) schedule(static)
    for (int64_t q = 0; q < m; ++q) {
        const int64_t i = c.pts[q]; float t[3]; lmc_row(y[2 * i], y[2 * i + 1], lx, ly, B + q * L, L, t, gs + 6 * q);
        sa += t[0]; saa += t[1]; sab += t[2];
    }
    const double tp1 = omp_get_wtime(); c.tl[1] += tp1 - tp0;
    const double N_ = (double)m * L, ma = sa / N_, mb = c.sb_c / N_;
    const double na = std::sqrt(std::max(saa - sa * ma, 0.0)) + 1e-12, nb = std::sqrt(std::max(c.sbb_c - c.sb_c * mb, 0.0)) + 1e-12;
    const double r = (sab - sa * mb) / (na * nb); c.last_r = r;
    // d(1 - corr)/dA / (2 A d) (y_i - y_l) summed over the landmarks = k0 sum(B v) + k1 sum(v) + k2 sum(A v)
    const float k0 = (float)(-0.5 / (na * nb)), k1 = (float)(0.5 / na * (mb / nb - r * ma / na)), k2 = (float)(0.5 * r / (na * na));
    c.own.resize((size_t)2 * n); float* own = c.own.data();
    std::vector<double> gm((size_t)2 * c.kc, 0.0), part((size_t)T * 2 * c.kc, 0.0);
    const float w = c.lmc_w * c.gscale, mix = c.coherent ? c.mix : 0.f; const float* bw = c.bw.data();
#pragma omp parallel num_threads(T)
    {
        const int t = omp_get_thread_num(), nt = omp_get_num_threads(); double* pm = part.data() + (size_t)t * 2 * c.kc;
        const int64_t i0 = n * t / nt, i1 = n * (t + 1) / nt; std::memset(own + 2 * i0, 0, sizeof(float) * 2 * (i1 - i0));
        for (int64_t q = std::lower_bound(c.pts.begin(), c.pts.end(), i0) - c.pts.begin(); q < m && c.pts[q] < i1; ++q) {     // (sorted: no two threads share a point)
            const int64_t i = c.pts[q]; const float* g = gs + 6 * q; const int a = c.assign[i];
            const float g0 = k0 * g[0] + k1 * g[2] + k2 * g[4], g1 = k0 * g[1] + k1 * g[3] + k2 * g[5];
            own[2 * i] += g0; own[2 * i + 1] += g1; pm[2 * a] += g0; pm[2 * a + 1] += g1;
        }
#pragma omp barrier
#pragma omp single
        for (int a = 0; a < c.kc; ++a) for (int d = 0; d < 2; ++d) { double v = 0; for (int u = 0; u < nt; ++u) v += part[(size_t)u * 2 * c.kc + 2 * a + d]; gm[2 * a + d] = v / c.cntc[a]; }
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const int a = c.assign[i]; const float x = mix * bw[i];
            ex[2 * i] = w * ((1.f - x) * own[2 * i] + x * (float)gm[2 * a]); ex[2 * i + 1] = w * ((1.f - x) * own[2 * i + 1] + x * (float)gm[2 * a + 1]);
        }
    }
    c.tl[3] += omp_get_wtime() - tp1;
}
void point_lmc(Ctx& c, const float* y) {
    const double tps = omp_get_wtime();
    const int64_t m = c.m; const int L = c.L, D = c.D; c.Abuf.resize((size_t)m * L);
    const bool fresh = (c.lmc_calls++ % c.reuse) == 0 || c.lut.empty() != !c.rank_global;
    if (!fresh) {
        // Reuse the previous sample (points, landmarks, data-side B): only the map side A and the cross sums change.
        for (int l = 0; l < L; ++l) { c.ylm[2 * l] = y[2 * (int64_t)c.lm[l]]; c.ylm[2 * l + 1] = y[2 * (int64_t)c.lm[l] + 1]; }
        const float* B = c.Bbuf.data(); float* Ab = c.Abuf.data(); const float* yl = c.ylm.data();
        double sa = 0, saa = 0, sab = 0;
        const double tq0 = omp_get_wtime(); c.tl[0] += tq0 - tps;
#if defined(__AVX2__) && defined(__FMA__)
        if (c.fast_rcp && L % 8 == 0 && L <= 256) {
            alignas(32) float lx[256], ly[256];
            for (int l = 0; l < L; ++l) { lx[l] = yl[2 * l]; ly[l] = yl[2 * l + 1]; }
#pragma omp parallel for reduction(+ : sa, saa, sab) schedule(static)
            for (int64_t q = 0; q < m; ++q) {
                const int64_t i = c.pts[q];
                float ta, taa, tab;
                lmc_row_fast(y[2 * i], y[2 * i + 1], lx, ly, B + q * L, Ab + q * L, L, ta, taa, tab);
                sa += ta; saa += taa; sab += tab;
            }
            const double tq1 = omp_get_wtime(); c.tl[1] += tq1 - tq0;
            lmc_finish(c, y, sa, c.sb_c, saa, c.sbb_c, sab, tq1);
            return;
        }
#endif
#pragma omp parallel for reduction(+ : sa, saa, sab) schedule(static)
        for (int64_t q = 0; q < m; ++q) {
            const int64_t i = c.pts[q]; const float yi0 = y[2 * i], yi1 = y[2 * i + 1];
            const float* Bq = B + q * L; float* Aq = Ab + q * L;
            float ta = 0, taa = 0, tab = 0;
#pragma omp simd reduction(+ : ta, taa, tab)
            for (int l = 0; l < L; ++l) {
                const float d0 = yi0 - yl[2 * l], d1 = yi1 - yl[2 * l + 1];
                const float av = std::sqrt(std::sqrt(d0 * d0 + d1 * d1) + 1e-6f);
                Aq[l] = av; ta += av; taa += av * av; tab += av * Bq[l];
            }
            sa += ta; saa += taa; sab += tab;
        }
        const double tq1 = omp_get_wtime(); c.tl[1] += tq1 - tq0;
        lmc_finish(c, y, sa, c.sb_c, saa, c.sbb_c, sab, tq1);
        return;
    }
    for (int64_t q = 0; q < m; ++q) c.pts[q] = c.rng.below(c.n);
    const bool bk = c.bank_L >= L && L <= 256;
    int selv[256];
    if (bk) {
        if (c.bank.empty()) build_bank(c);
        // a random window of L consecutive bank columns (bank landmarks are random, so any window is a random
        // landmark set; rows are then read contiguously instead of L scattered loads)
        const int s0 = (int)c.rng.below(c.bank_L);
        for (int l = 0; l < L; ++l) { selv[l] = (s0 + l) % c.bank_L; c.lm[l] = c.bank_lm[selv[l]]; }
    } else
        for (int l = 0; l < L; ++l) c.lm[l] = (int32_t)c.rng.below(c.n);
    const float* bank = c.bank.data(); const int BLk = c.bank_L;
    const bool bkr = bk && c.bank_ranked;
    for (int t = 0; t < D; ++t) for (int l = 0; l < L; ++l) c.XT[(int64_t)t * L + l] = c.x[(int64_t)c.lm[l] * D + t];
    if (c.geo_w > 0) {
#pragma omp parallel for
        for (int k = 0; k < c.gk; ++k) for (int l = 0; l < L; ++l) c.GL[(int64_t)k * L + l] = c.G[(int64_t)k * c.gk + c.ga[c.lm[l]]];
    }
    for (int l = 0; l < L; ++l) { c.ylm[2 * l] = y[2 * (int64_t)c.lm[l]]; c.ylm[2 * l + 1] = y[2 * (int64_t)c.lm[l] + 1]; }
    double sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
    float* B = c.Bbuf.data(); float* Ab = c.Abuf.data(); const float* XT = c.XT.data(); const float* GL = c.GL.data(); const float* yl = c.ylm.data();
    const float gw = c.geo_w;
    const double tp0 = omp_get_wtime(); c.tl[0] += tp0 - tps;
    // landmark squared norms (exact, from x)
    alignas(32) float lsq[256];
    for (int l = 0; l < L; ++l) { float s_ = 0.f; const float* xl = c.x + (int64_t)c.lm[l] * D; for (int t = 0; t < D; ++t) s_ += xl[t] * xl[t]; lsq[l] = s_; }
    const float* xsq = c.xsq.data();
    const bool tiled = c.tiled && (L % 16 == 0);
    const int NL = 16385;
    const bool rk = c.rank_global && !c.lut.empty();
    const float* lt = c.lut.data(); const float lo_ = c.lut_lo, inv_ = c.lut_inv;
#pragma omp parallel for reduction(+ : sa, sb, saa, sbb, sab) schedule(static)
    for (int64_t q0 = 0; q0 < m; q0 += 4) {
        const int np = (int)std::min<int64_t>(4, m - q0);
        alignas(32) float dd[4][256];
        const float* xr[4];
        for (int p = 0; p < 4; ++p) xr[p] = c.x + c.pts[q0 + std::min(p, np - 1)] * D;
        if (bk) {
            for (int p = 0; p < np; ++p) {
                const float* br = bank + (size_t)c.pts[q0 + p] * BLk;
                const int s0 = selv[0], k1 = std::min(L, BLk - s0);
                std::memcpy(dd[p], br + s0, sizeof(float) * k1);
                if (k1 < L) std::memcpy(dd[p] + k1, br, sizeof(float) * (L - k1));
            }
        } else if (tiled) {
            // 4 points x 16 landmarks of dot products in 8 AVX2 accumulators: per data dimension 2 loads, 4 broadcasts, 8 FMAs
#if defined(__AVX2__) && defined(__FMA__)
            for (int lb = 0; lb < L; lb += 16) {
                __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
                __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps(), a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
                for (int t = 0; t < D; ++t) {
                    const __m256 v0 = _mm256_loadu_ps(XT + (int64_t)t * L + lb), v1 = _mm256_loadu_ps(XT + (int64_t)t * L + lb + 8);
                    __m256 b = _mm256_broadcast_ss(xr[0] + t); a00 = _mm256_fmadd_ps(b, v0, a00); a01 = _mm256_fmadd_ps(b, v1, a01);
                    b = _mm256_broadcast_ss(xr[1] + t); a10 = _mm256_fmadd_ps(b, v0, a10); a11 = _mm256_fmadd_ps(b, v1, a11);
                    b = _mm256_broadcast_ss(xr[2] + t); a20 = _mm256_fmadd_ps(b, v0, a20); a21 = _mm256_fmadd_ps(b, v1, a21);
                    b = _mm256_broadcast_ss(xr[3] + t); a30 = _mm256_fmadd_ps(b, v0, a30); a31 = _mm256_fmadd_ps(b, v1, a31);
                }
                _mm256_store_ps(&dd[0][lb], a00); _mm256_store_ps(&dd[0][lb + 8], a01);
                _mm256_store_ps(&dd[1][lb], a10); _mm256_store_ps(&dd[1][lb + 8], a11);
                _mm256_store_ps(&dd[2][lb], a20); _mm256_store_ps(&dd[2][lb + 8], a21);
                _mm256_store_ps(&dd[3][lb], a30); _mm256_store_ps(&dd[3][lb + 8], a31);
            }
#else
            // portable version (same dot products; the compiler vectorises the 16-wide inner loop)
            for (int lb = 0; lb < L; lb += 16) {
                float acc4[4][16] = {};
                for (int t = 0; t < D; ++t) {
                    const float* xt = XT + (int64_t)t * L + lb;
                    for (int p = 0; p < 4; ++p) {
                        const float xv = xr[p][t];
#pragma omp simd
                        for (int j = 0; j < 16; ++j) acc4[p][j] += xv * xt[j];
                    }
                }
                for (int p = 0; p < 4; ++p) for (int j = 0; j < 16; ++j) dd[p][lb + j] = acc4[p][j];
            }
#endif
            for (int p = 0; p < np; ++p) {
                const float xs = xsq[c.pts[q0 + p]];
                for (int l = 0; l < L; ++l) {
                    const float ss = xs + lsq[l];
                    float d2 = ss - 2.f * dd[p][l];
                    if (d2 < 1e-3f * ss) {          // cancellation: close pair, recompute exactly
                        float e2 = 0.f; const float* xl = c.x + (int64_t)c.lm[l] * D;
                        for (int t = 0; t < D; ++t) { const float e = xr[p][t] - xl[t]; e2 += e * e; }
                        d2 = e2;
                    }
                    dd[p][l] = std::max(d2, 0.f);
                }
            }
        } else {
            for (int p = 0; p < np; ++p) {
                for (int l = 0; l < L; ++l) dd[p][l] = 0.f;
                for (int t = 0; t < D; ++t) {
                    const float xv = xr[p][t]; const float* xt = XT + (int64_t)t * L;
#pragma omp simd
                    for (int l = 0; l < L; ++l) { const float e = xv - xt[l]; dd[p][l] += e * e; }
                }
            }
        }
        for (int p = 0; p < np; ++p) {
            const int64_t q = q0 + p, i = c.pts[q];
            const float* acc = dd[p];
            const float yi0 = y[2 * i], yi1 = y[2 * i + 1];
            const float* gl = GL + (int64_t)c.ga[i] * L;
            float ta = 0, tb = 0, taa = 0, tbb = 0, tab = 0;
            float* Bq = B + q * L; float* Aq = Ab + q * L;
#pragma omp simd reduction(+ : ta, tb, taa, tbb, tab)
            for (int l = 0; l < L; ++l) {
                const float d0 = yi0 - yl[2 * l], d1 = yi1 - yl[2 * l + 1];
                const float av = std::sqrt(std::sqrt(d0 * d0 + d1 * d1) + 1e-6f);
                Aq[l] = av;
                float bv;
                if (bkr) bv = acc[l];
                else {
                float dh = std::sqrt(acc[l]) + 1e-6f;
                if (gw > 0) dh = (1.f - gw) * dh + gw * std::max(dh, gl[l]);
                bv = std::sqrt(dh);
                if (rk) {        // global rank = empirical CDF (lookup table, linear within a bin)
                    const float u = std::min(std::max((bv - lo_) * inv_, 0.f), (float)(NL - 1) - 1e-3f);
                    const int j = (int)u; const float f = u - (float)j;
                    bv = lt[j] + f * (lt[j + 1] - lt[j]);
                }
                }
                Bq[l] = bv;
                ta += av; tb += bv; taa += av * av; tbb += bv * bv; tab += av * bv;
            }
            sa += ta; sb += tb; saa += taa; sbb += tbb; sab += tab;
        }
    }
    if (c.rank_global && !rk) {
        // GPU: B <- rank(B) / (m L) over all sampled pairs. Random point / landmark pairs follow a fixed distribution,
        // so the rank is its empirical CDF: built once from the first sample as a lookup table on uniform bins
        // (later steps map inline in the pass above; sorting 4M values per step would cost more than the step).
        const int64_t NB = m * (int64_t)L;
        std::vector<float> sv(B, B + NB);
        std::sort(sv.begin(), sv.end());
        const float lo = sv.front(), hi = sv[(size_t)(0.9999 * (double)(NB - 1))];   // far tail -> clamped (CDF ~1)
        c.lut.resize(NL); c.lut_lo = lo; c.lut_inv = hi > lo ? (float)(NL - 1) / (hi - lo) : 0.f;
        for (int j = 0; j < NL; ++j) {
            const float b = lo + (hi - lo) * (float)j / (float)(NL - 1);
            c.lut[j] = (float)((double)(std::upper_bound(sv.begin(), sv.end(), b) - sv.begin()) / (double)NB);
        }
        const float* lt2 = c.lut.data(); const float inv2 = c.lut_inv;
        sb = 0; sbb = 0; sab = 0;
#pragma omp parallel for reduction(+ : sb, sbb, sab) schedule(static)
        for (int64_t e = 0; e < NB; ++e) {
            const float u = std::min(std::max((B[e] - lo) * inv2, 0.f), (float)(NL - 1) - 1e-3f);
            const int j = (int)u; const float f = u - (float)j;
            const float r = lt2[j] + f * (lt2[j + 1] - lt2[j]);
            B[e] = r; sb += r; sbb += (double)r * r; sab += (double)r * Ab[e];
        }
    }
    const double tp1 = omp_get_wtime(); c.tl[1] += tp1 - tp0;
    c.sb_c = sb; c.sbb_c = sbb;
    lmc_finish(c, y, sa, sb, saa, sbb, sab, tp1);
}

// Correlation, per-sample gradient and scatter (shared by fresh and reused samples).
void lmc_finish(Ctx& c, const float* y, double sa, double sb, double saa, double sbb, double sab, double tp1) {
    const int64_t m = c.m; const int L = c.L;
    const float* B = c.Bbuf.data(); const float* Ab = c.Abuf.data(); const float* yl = c.ylm.data();
    const double N_ = (double)m * L, ma = sa / N_, mb = sb / N_;
    const double na = std::sqrt(std::max(saa - sa * ma, 0.0)) + 1e-12, nb = std::sqrt(std::max(sbb - sb * mb, 0.0)) + 1e-12;
    const double r = (sab - sa * mb) / (na * nb);
    c.last_r = r;
    const float fma_ = (float)ma, fmb = (float)mb, fna = (float)na, fnb = (float)nb, fr = (float)r;
    float* gq = c.gq.data();
#if defined(__AVX2__) && defined(__FMA__)
    if (c.fast_rcp && L % 8 == 0 && L <= 256) {
        alignas(32) float lx[256], ly[256];
        for (int l = 0; l < L; ++l) { lx[l] = yl[2 * l]; ly[l] = yl[2 * l + 1]; }
        const __m256 C1 = _mm256_set1_ps(1.f / fnb), C2 = _mm256_set1_ps(fr / fna), C3 = _mm256_set1_ps(-0.5f / fna);
        const __m256 MB = _mm256_set1_ps(fmb), MA = _mm256_set1_ps(fma_), EPS = _mm256_set1_ps(1e-6f), TINY = _mm256_set1_ps(1e-9f);
#pragma omp parallel for schedule(static)
        for (int64_t q = 0; q < m; ++q) {
            const int64_t i = c.pts[q];
            const __m256 Y0 = _mm256_set1_ps(y[2 * i]), Y1 = _mm256_set1_ps(y[2 * i + 1]);
            const float* Bq = B + q * L; const float* Aq = Ab + q * L;
            __m256 g0 = _mm256_setzero_ps(), g1 = g0;
            for (int l = 0; l < L; l += 8) {
                const __m256 d0 = _mm256_sub_ps(Y0, _mm256_load_ps(lx + l)), d1 = _mm256_sub_ps(Y1, _mm256_load_ps(ly + l));
                const __m256 av = _mm256_loadu_ps(Aq + l);
                const __m256 rr = _mm256_fmsub_ps(av, av, EPS);
                const __m256 ga = _mm256_mul_ps(C3, _mm256_fnmadd_ps(C2, _mm256_sub_ps(av, MA), _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(Bq + l), MB), C1)));
                __m256 cf = _mm256_mul_ps(ga, rcp_nr(_mm256_max_ps(_mm256_mul_ps(av, rr), _mm256_set1_ps(1e-30f))));
                cf = _mm256_and_ps(cf, _mm256_cmp_ps(rr, TINY, _CMP_GE_OQ));
                g0 = _mm256_fmadd_ps(cf, d0, g0); g1 = _mm256_fmadd_ps(cf, d1, g1);
            }
            gq[2 * q] = hsum8(g0); gq[2 * q + 1] = hsum8(g1);
        }
    } else
#endif
#pragma omp parallel for schedule(static)
    for (int64_t q = 0; q < m; ++q) {
        const int64_t i = c.pts[q]; const float yi0 = y[2 * i], yi1 = y[2 * i + 1];
        const float* Bq = B + q * L; const float* Aq = Ab + q * L;
        float g0 = 0.f, g1 = 0.f;
        const float c1 = 1.f / fnb, c2 = fr / fna, c3 = -0.5f / fna;
#pragma omp simd reduction(+ : g0, g1)
        for (int l = 0; l < L; ++l) {
            const float d0 = yi0 - yl[2 * l], d1 = yi1 - yl[2 * l + 1];
            const float av = Aq[l];
            const float rr = av * av - 1e-6f;                       // map distance (av = sqrt(rr + 1e-6))
            const float ga = c3 * ((Bq[l] - fmb) * c1 - c2 * (av - fma_));   // d(1 - corr)/dA / 2
            const float cf = rr < 1e-9f ? 0.f : ga / (av * rr);
            g0 += cf * d0; g1 += cf * d1;
        }
        gq[2 * q] = g0; gq[2 * q + 1] = g1;
    }
    const double tp2 = omp_get_wtime(); c.tl[2] += tp2 - tp1;
    // scatter (serial: duplicates add; m ~ 65k, cheap) + coherence
    double* g = c.gl.data();
    std::fill(c.gl.begin(), c.gl.end(), 0.0);
    std::vector<double> gm;
    if (c.coherent) gm.assign((size_t)2 * c.kc, 0.0);
    for (int64_t q = 0; q < m; ++q) {
        const int64_t i = c.pts[q];
        g[2 * i] += gq[2 * q]; g[2 * i + 1] += gq[2 * q + 1];
        if (c.coherent) { const int a = c.assign[i]; gm[2 * a] += gq[2 * q]; gm[2 * a + 1] += gq[2 * q + 1]; }
    }
    if (c.coherent) {
        const double far = c.far_own ? inv_mean_r2(y, c.n, 2) : 0.0;
#pragma omp parallel for
        for (int64_t i = 0; i < c.n; ++i) {
            const int a = c.assign[i];
            const double mix = c.mix * bulk(y + 2 * i, 2, far);
            g[2 * i] = (1 - mix) * g[2 * i] + mix * gm[2 * a] / c.cntc[a];
            g[2 * i + 1] = (1 - mix) * g[2 * i + 1] + mix * gm[2 * a + 1] / c.cntc[a];
        }
    }
    c.tl[3] += omp_get_wtime() - tp2;
}

// ------------------------------------------------------------------------------------------------ cluster LMC
void cluster_lmc(Ctx& c, const float* y, const Pool& p, float* extra, bool has_extra) {
    const int kl = p.kl; const int nok = (int)p.ok.size(); const int64_t np_ = (int64_t)p.iu0.size();
    std::vector<double> mu((size_t)2 * kl, 0.0);
    const int T = c.nthreads;
    std::vector<double> part((size_t)T * 2 * kl, 0.0);
#pragma omp parallel num_threads(T)
    {
        double* pm = part.data() + (int64_t)omp_get_thread_num() * 2 * kl;
#pragma omp for schedule(static)
        for (int64_t i = 0; i < c.n; ++i) { const int a = p.lab[i]; pm[2 * a] += y[2 * i]; pm[2 * a + 1] += y[2 * i + 1]; }
    }
    for (int t = 0; t < T; ++t) for (int k = 0; k < 2 * kl; ++k) mu[k] += part[(int64_t)t * 2 * kl + k];
    std::vector<double> g2((size_t)2 * nok);
    for (int u = 0; u < nok; ++u) { const int a = p.ok[u]; const double w = std::max(p.cntl[a], 1.f);
        g2[2 * u] = mu[2 * a] / w; g2[2 * u + 1] = mu[2 * a + 1] / w; }
    std::vector<double> dx(np_), dy(np_), av(np_), iv(np_);       // av = s^(1/4), iv = s^(-3/4), s = squared distance + 1e-8
    double sa = 0, sb = 0;
    for (int64_t e = 0; e < np_; ++e) { dx[e] = g2[2 * p.iu0[e]] - g2[2 * p.iu1[e]]; dy[e] = g2[2 * p.iu0[e] + 1] - g2[2 * p.iu1[e] + 1]; }
#pragma omp simd reduction(+ : sa, sb)
    for (int64_t e = 0; e < np_; ++e) {
        const double q = std::sqrt(dx[e] * dx[e] + dy[e] * dy[e] + 1e-8), a = std::sqrt(q);
        av[e] = a; iv[e] = 1.0 / (q * a); sa += a; sb += p.dh[e];
    }
    const double ma = sa / np_, mb = sb / np_;
    double saa = 0, sbb = 0, sab = 0;
#pragma omp simd reduction(+ : saa, sbb, sab)
    for (int64_t e = 0; e < np_; ++e) { const double ac = av[e] - ma, bc = p.dh[e] - mb; saa += ac * ac; sbb += bc * bc; sab += ac * bc; }
    const double na = std::sqrt(saa) + 1e-12, nb = std::sqrt(sbb) + 1e-12, r = sab / (na * nb);
    c.last_rg = r;
    std::vector<double> gk((size_t)2 * nok, 0.0);
    for (int64_t e = 0; e < np_; ++e) {
        const double gdl = -((p.dh[e] - mb) / nb - r * (av[e] - ma) / na) / na;
        const double coef = gdl * 0.5 * iv[e], d0 = dx[e], d1 = dy[e];
        const int u = p.iu0[e], v = p.iu1[e];
        gk[2 * u] += coef * d0; gk[2 * u + 1] += coef * d1; gk[2 * v] -= coef * d0; gk[2 * v + 1] -= coef * d1;
    }
    std::vector<float> gc((size_t)2 * kl, 0.f);
    for (int u = 0; u < nok; ++u) { const int a = p.ok[u]; const double w = std::max(p.cntl[a], 1.f);
        gc[2 * a] = (float)(c.gmics_w * c.gscale * gk[2 * u] / w); gc[2 * a + 1] = (float)(c.gmics_w * c.gscale * gk[2 * u + 1] / w); }
    const float* bw = c.bw.data();
#pragma omp parallel for
    for (int64_t i = 0; i < c.n; ++i) {
        const int a = p.lab[i]; const float w = bw[i];
        if (has_extra) { extra[2 * i] += w * gc[2 * a]; extra[2 * i + 1] += w * gc[2 * a + 1]; }
        else { extra[2 * i] = w * gc[2 * a]; extra[2 * i + 1] = w * gc[2 * a + 1]; }
    }
}

// ------------------------------------------------------------------------------------------------ update step
void step(Ctx& c, float* y, float* upd, float* gains, const float* attr, const float* rep, const float* extra,
          bool has_extra, float exag, float mom, float lr) {
    const int64_t n = c.n;
    double s0 = 0, s1 = 0; const int64_t BL = 512, blocks = (n + BL - 1) / BL;
#pragma omp parallel for reduction(+ : s0, s1) schedule(static)
    for (int64_t b = 0; b < blocks; ++b) {
        const int m = (int)std::min(BL, n - b * BL); const int64_t o = 2 * b * BL;
        const float *__restrict at = attr + o, *__restrict re = rep + o, *__restrict xt = extra + o; float *__restrict yb = y + o, *__restrict ub = upd + o, *__restrict gb = gains + o;
        const float ew = has_extra ? 1.f : 0.f;
        for (int k = 0; k < 2 * m; ++k) {
            const float g = 4.f * (exag * at[k] - re[k]) + ew * xt[k], u = ub[k], gn = ((g > 0.f) & (u > 0.f)) | ((g < 0.f) & (u < 0.f)) ? gb[k] * 0.8f : gb[k] + 0.2f, gm = std::max(gn, 0.01f);
            gb[k] = gm; ub[k] = mom * u - lr * gm * g;
        }
        float t0 = 0.f, t1 = 0.f;
#pragma omp simd reduction(+ : t0, t1)
        for (int i = 0; i < m; ++i) {
            const float r2 = ub[2 * i] * ub[2 * i] + ub[2 * i + 1] * ub[2 * i + 1], sc = r2 > 25.f ? 5.f / std::sqrt(std::max(r2, 25.f)) : 1.f;
            ub[2 * i] *= sc; ub[2 * i + 1] *= sc; yb[2 * i] += ub[2 * i]; yb[2 * i + 1] += ub[2 * i + 1]; t0 += yb[2 * i]; t1 += yb[2 * i + 1];
        }
        s0 += t0; s1 += t1;
    }
    const float m0 = (float)(s0 / n), m1 = (float)(s1 / n);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) { y[2 * i] -= m0; y[2 * i + 1] -= m1; }
}



#include "native3d.inc"

}  // namespace

extern "C" {

void* an_create(int64_t n, int D, const float* x, const int64_t* rowptr, const int32_t* col, const float* P,
                const int32_t* assign, int kc, const float* G, float geo_w, const double* cntc,
                int L, int64_t m, int coherent, float mix, float lmc_w, float gmics_w,
                float cell, int max_n, float alpha, int nthreads, uint64_t seed) {
    static bool init = false;
    if (!init) { init = true; }
    Ctx* c = new Ctx(seed);
    c->n = n; c->D = D; c->x = x; c->rowptr = rowptr; c->col = col; c->P = P; c->assign = assign; c->kc = kc; c->G = G;
    c->ga = assign; c->gk = kc;
    c->geo_w = geo_w; c->cntc = cntc; c->L = L; c->m = m; c->coherent = coherent; c->mix = mix; c->lmc_w = lmc_w;
    c->gmics_w = gmics_w; c->cell = cell; c->max_n = max_n; c->alpha = alpha; c->nthreads = nthreads;
    omp_set_num_threads(nthreads);
    for (int a = 1; a < 12; ++a) for (int b = 0; b < 3; ++b) for (int d = 0; d < 2; ++d) {
        int v = (1 << a); for (int t = 0; t < b; ++t) v *= 3; for (int t = 0; t < d; ++t) v *= 5;
        if (v >= 64 && v <= 4096) c->fastN.push_back(v);
    }
    std::sort(c->fastN.begin(), c->fastN.end()); c->fastN.erase(std::unique(c->fastN.begin(), c->fastN.end()), c->fastN.end());
    c->attr.resize(2 * n); c->rep.resize(2 * n); c->extra.resize(2 * n); c->gl.resize(2 * n); c->interp.resize(5 * n);
    c->Bbuf.resize((size_t)m * L); c->gq.resize(2 * m); c->XT.resize((size_t)D * L); c->GL.resize((size_t)std::max(kc, 1) * L);
    c->ylm.resize(2 * L); c->pts.resize(m); c->lm.resize(L);
    c->xsq.resize(n);
#pragma omp parallel for
    for (int64_t i = 0; i < n; ++i) { float s_ = 0.f; for (int t = 0; t < D; ++t) s_ += x[i * D + t] * x[i * D + t]; c->xsq[i] = s_; }
    return c;
}

void an_add_pool(void* h, const int32_t* lab, int kl, const float* cntl, const int32_t* ok, int nok,
                 const int32_t* iu0, const int32_t* iu1, int64_t npairs, const double* dh) {
    Ctx* c = (Ctx*)h; Pool p;
    p.lab.assign(lab, lab + c->n); p.kl = kl; p.cntl.assign(cntl, cntl + kl); p.ok.assign(ok, ok + nok);
    p.iu0.assign(iu0, iu0 + npairs); p.iu1.assign(iu1, iu1 + npairs); p.dh.assign(dh, dh + npairs);
    c->pool.push_back(std::move(p));
}

// Iterations [it0, it1). exag/mom/lr per iteration follow AnchorCPU.fit_transform.
// timing (optional, double[4]): seconds in attraction, repulsion, point LMC, cluster LMC + step.
void an_run(void* h, float* y, float* upd, float* gains, int it0, int it1, int early_iters, int total,
            float tsne_exag, float late, int late_end, float lr_div, double* timing) {
    Ctx* c = (Ctx*)h; omp_set_num_threads(c->nthreads);
    const int64_t n = c->n;
    for (int it = it0; it < it1; ++it) {
        const bool early = it < early_iters;
        float exag = early ? tsne_exag : late;
        if (!early && it >= late_end) exag = 1.f;
        const float mom = it < early_iters + c->soft ? 0.5f : c->moms.empty() ? 0.8f : c->moms[std::min<size_t>(it - early_iters, c->moms.size() - 1)];
        const float lr = std::max((float)n / std::max(exag, early ? 1.f : lr_div), 50.f);
        const bool d3 = c->dim == 3;
        double t0 = omp_get_wtime();
        if (d3) attraction3(*c, y, c->attr.data());
        else {
            const bool pull = c->lp_w > 0.f && it >= c->lp_from;
            if (c->sym_attr) attraction_sym(*c, y, c->attr.data(), pull); else attraction(*c, y, c->attr.data(), pull);
        }
        double t1 = omp_get_wtime();
        c->lastZ = d3 ? repulsion3(*c, y, c->rep.data()) : repulsion(*c, y, c->rep.data());
        double t2 = omp_get_wtime();
        bool has_extra = false;
        const bool sch = !c->sched.empty();
        c->gscale = sch ? c->sched[std::min<int>(it, (int)c->sched.size() - 1)] : 1.f;
        const bool lmc_on = sch ? c->gscale > 0.f : !early;
        if (!c->grp.empty() && !early) { const auto& g = c->grp[(it / c->grp_every) % c->grp.size()]; c->assign = g.assign; c->kc = g.kc; c->cntc = g.cntc; }
        const bool cl = !c->pool.empty() && c->gmics_w > 0 && !early;
        if (!d3 && ((c->lmc_w > 0 && lmc_on) || cl)) bulk_weights(*c, y);
        if (c->lmc_w > 0 && lmc_on && !d3 && c->rank_global && c->bank_L >= c->L && c->L <= 256 && c->L % 8 == 0) { point_lmc_bank(*c, y, c->extra.data()); has_extra = true; }
        else if (c->lmc_w > 0 && lmc_on) {
            if (d3) point_lmc3(*c, y); else point_lmc(*c, y);
            const float w = c->lmc_w * c->gscale; const double* g = c->gl.data(); float* ex = c->extra.data();
            const int64_t nd = (int64_t)c->dim * n;
#pragma omp parallel for
            for (int64_t i = 0; i < nd; ++i) ex[i] = (float)(w * g[i]);
            has_extra = true;
        }
        double t3 = omp_get_wtime();
        if (cl) {
            if (d3) cluster_lmc3(*c, y, c->pool[it % c->pool.size()], c->extra.data(), has_extra);
            else cluster_lmc(*c, y, c->pool[it % c->pool.size()], c->extra.data(), has_extra);
            has_extra = true;
        }
        if (d3) step3(*c, y, upd, gains, c->attr.data(), c->rep.data(), c->extra.data(), has_extra, exag, mom, lr);
        else step(*c, y, upd, gains, c->attr.data(), c->rep.data(), c->extra.data(), has_extra, exag, mom, lr);
        double t4 = omp_get_wtime();
        if (timing) { timing[0] += t1 - t0; timing[1] += t2 - t1; timing[2] += t3 - t2; timing[3] += t4 - t3; }
    }
}

double an_last(void* h, int what) { Ctx* c = (Ctx*)h; return what == 0 ? c->lastZ : what == 1 ? c->last_r : what == 2 ? c->last_rg : what == 7 ? (double)c->last_nout : c->tl[what - 3]; }

void an_set(void* h, int what, double v) {
    Ctx* c = (Ctx*)h;
    if (what == 0) c->tiled = (int)v; else if (what == 1) c->robust = (int)v; else if (what == 2) c->rank_global = (int)v; else if (what == 3) c->reuse = std::max(1, (int)v);
    else if (what == 4) { c->geo_w = (float)v; c->lut.clear(); c->bank.clear(); }
    else if (what == 5) c->sym_attr = (int)v;   // global target blend (lmc_geo test); rank CDF rebuilt
    else if (what == 6) {                       // embedding dimension (before the first run)
        c->dim = (int)v; const int64_t n = c->n, d = c->dim;
        c->attr.assign(d * n, 0.f); c->rep.assign(d * n, 0.f); c->extra.assign(d * n, 0.f); c->gl.assign(d * n, 0.0);
        c->gq.assign(d * c->m, 0.f); c->ylm.assign(d * c->L, 0.f); c->interp.assign(5 * n, 0.f); c->tbuf.clear();
    }
    else if (what == 7) c->cell3 = (float)v;
    else if (what == 8) c->max_n3 = (int)v;
    else if (what == 9) c->exact3 = (int64_t)v;
    else if (what == 12) c->split3_r0 = (float)v;    // 3-D near/far split, in grid cells (see repulsion3)
    else if (what == 13) c->split3_r1 = (float)v;
    else if (what == 11) c->exact2 = (int64_t)v;     // 2-D: exact pairs up to this many points (when cheaper)
    else if (what == 15) c->p3m_r0 = (float)v;       // 2-D near/far split: smoothstep from r0 to r1 (map units),
    else if (what == 16) c->p3m_r1 = (float)v;       // far-field grid cell
    else if (what == 17) c->p3m_cell = (float)v;
    else if (what == 19) { c->bank_L = (int)v; c->bank.clear(); }   // point-LMC landmark bank size
    else if (what == 20) c->cell = (float)v;         // 2-D grid cell (coarse-to-fine schedule)
    else if (what == 22) c->soft = (int)v;
    else if (what == 24) c->far_own = (int)v;
    else if (what == 23) c->fast_rcp = (int)v;       // AVX2 reciprocal in the pair loops
}

// lmc_geo='test' rewinds: op 0 saves (rng, lmc_calls) into buf, op 1 restores them; the rank CDF and any reused
// sample are dropped (the next point-LMC step draws a fresh sample and rebuilds the CDF).
void an_state(void* h, int op, uint64_t* buf) {
    Ctx* c = (Ctx*)h;
    if (op == 0) { buf[0] = c->rng.s; buf[1] = (uint64_t)c->lmc_calls; }
    else { c->rng.s = buf[0]; c->lmc_calls = (int64_t)buf[1]; c->lut.clear(); }
}

void an_moms(void* h, const float* w, int len) { Ctx* c = (Ctx*)h; c->moms.assign(w, w + len); }
// the long-range pull (see Ctx); g, h [n]: kept alive by the caller, which updates h in place
void an_pull(void* p, const float* g, const float* h, float w, float dof, int from) {
    Ctx* c = (Ctx*)p; c->lp_g = g; c->lp_h = h; c->lp_w = w; c->lp_inv_dof = 1.f / dof; c->lp_from = from;
}
// out [n]: the share of the edge weight of every point that lies within the map radius sqrt(r2) of it (smooth edge: 1 / (1 + d^2 / r2))
void an_edge_share(int64_t n, const int64_t* rowptr, const int32_t* col, const float* P, const float* y, float r2, float* out, int T) {
#pragma omp parallel for schedule(dynamic, 2048) num_threads(T)
    for (int64_t i = 0; i < n; ++i) {
        double s = 0.0, t = 1e-30;
        for (int64_t e = rowptr[i]; e < rowptr[i + 1]; ++e) {
            const float d0 = y[2 * i] - y[2 * (int64_t)col[e]], d1 = y[2 * i + 1] - y[2 * (int64_t)col[e] + 1];
            t += P[e]; s += P[e] / (1.f + (d0 * d0 + d1 * d1) / r2);
        }
        out[i] = (float)(s / t);
    }
}
// one more grouping for the shared pull: each point's group [n], group sizes [kc] (at least 1); the caller keeps the arrays
void an_add_grouping(void* h, const int32_t* assign, int kc, const double* cntc, int every) {
    Ctx* c = (Ctx*)h; c->grp.push_back({assign, kc, cntc}); c->grp_every = std::max(1, every);
}
// geodesics between centres of their own: G [gk, gk], each point's centre ga [n]
void an_geo(void* h, const int32_t* ga, const float* G, int gk) {
    Ctx* c = (Ctx*)h; c->ga = ga; c->G = G; c->gk = gk; c->GL.resize((size_t)std::max(gk, 1) * c->L);
}

void an_sched(void* h, const float* w, int len) { Ctx* c = (Ctx*)h; c->sched.assign(w, w + len); }
// Snapping (as cpu.py attraction_mean / spread_around + the far test): points farther from their P-weighted
// neighbour mean than thresh x the neighbours' spread jump to that mean (momentum reset, gains 1). Same OpenMP
// pool as the loop (a numba pool here competed with the spinning OpenMP workers). Returns the number snapped.
int64_t an_snap(void* h, float* y, float* upd, float* gains, const float* pw, float thresh) {
    Ctx& c = *(Ctx*)h; const int64_t n = c.n;
    if (c.dim == 3) return snap3(c, y, upd, gains, pw, thresh);
    std::vector<float> mu((size_t)2 * n); std::vector<uint8_t> far((size_t)n);
    const float t2 = thresh * thresh;
    int64_t cnt = 0;
#pragma omp parallel for schedule(static) reduction(+ : cnt)
    for (int64_t i = 0; i < n; ++i) {
        double a0 = 0, a1 = 0;
        for (int64_t e = c.rowptr[i]; e < c.rowptr[i + 1]; ++e) { const float p = c.P[e]; const int64_t j = c.col[e]; a0 += p * y[2 * j]; a1 += p * y[2 * j + 1]; }
        const float m0 = (float)a0 / pw[i], m1 = (float)a1 / pw[i];
        double s = 0;
        for (int64_t e = c.rowptr[i]; e < c.rowptr[i + 1]; ++e) {
            const int64_t j = c.col[e]; const float d0 = y[2 * j] - m0, d1 = y[2 * j + 1] - m1; s += c.P[e] * (d0 * d0 + d1 * d1);
        }
        const float sp = (float)s / pw[i];
        const float e0 = y[2 * i] - m0, e1 = y[2 * i + 1] - m1;
        mu[2 * i] = m0; mu[2 * i + 1] = m1;
        far[i] = (e0 * e0 + e1 * e1) > t2 * std::max(sp, 1e-8f);
        cnt += far[i];
    }
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) if (far[i]) {
        y[2 * i] = mu[2 * i]; y[2 * i + 1] = mu[2 * i + 1]; upd[2 * i] = upd[2 * i + 1] = 0.f; gains[2 * i] = gains[2 * i + 1] = 1.f;
    }
    return cnt;
}

// Rigid-move seam statistics over the kNN edges that cross clusters (pid = a * kl + b):
//   V[pid][d] += p (y_i - y_j)_d,  S0[a] += p |y_i - y_j|^2   (per-thread buffers, then a reduction)
void an_seam(int64_t nc, const int32_t* ce, const int32_t* cj, const float* cp, const int32_t* pid, const float* y,
             int kl, double* V, double* S0, int nthreads) {
    const int64_t KK = (int64_t)kl * kl;
    std::vector<double> buf((size_t)nthreads * (2 * KK + kl), 0.0);
#pragma omp parallel num_threads(nthreads)
    {
        double* b = buf.data() + (int64_t)omp_get_thread_num() * (2 * KK + kl);
#pragma omp for schedule(static)
        for (int64_t e = 0; e < nc; ++e) {
            const int64_t i = ce[e], j = cj[e];
            const double d0 = (double)y[2 * i] - y[2 * j], d1 = (double)y[2 * i + 1] - y[2 * j + 1];
            const int64_t k = pid[e];
            b[2 * k] += cp[e] * d0; b[2 * k + 1] += cp[e] * d1;
            b[2 * KK + k / kl] += cp[e] * (d0 * d0 + d1 * d1);
        }
    }
#pragma omp parallel for num_threads(nthreads)
    for (int64_t k = 0; k < 2 * KK + kl; ++k) {
        double s_ = 0.0;
        for (int t = 0; t < nthreads; ++t) s_ += buf[(size_t)t * (2 * KK + kl) + k];
        if (k < 2 * KK) V[k] = s_; else S0[k - 2 * KK] = s_;
    }
}

// repulsion only (tests): rep [n][dim], returns Z
double an_repulsion(void* h, const float* y, float* rep) {
    Ctx* c = (Ctx*)h; omp_set_num_threads(c->nthreads);
    return c->dim == 3 ? repulsion3(*c, y, rep) : repulsion(*c, y, rep);
}

// an_seam for 3-D maps: V[pid][3], S0[a]
void an_seam3(int64_t nc, const int32_t* ce, const int32_t* cj, const float* cp, const int32_t* pid, const float* y,
              int kl, double* V, double* S0, int nthreads) {
    const int64_t KK = (int64_t)kl * kl;
    std::vector<double> buf((size_t)nthreads * (3 * KK + kl), 0.0);
#pragma omp parallel num_threads(nthreads)
    {
        double* b = buf.data() + (int64_t)omp_get_thread_num() * (3 * KK + kl);
#pragma omp for schedule(static)
        for (int64_t e = 0; e < nc; ++e) {
            const int64_t i = ce[e], j = cj[e];
            const double d0 = (double)y[3 * i] - y[3 * j], d1 = (double)y[3 * i + 1] - y[3 * j + 1], d2 = (double)y[3 * i + 2] - y[3 * j + 2];
            const int64_t k = pid[e];
            b[3 * k] += cp[e] * d0; b[3 * k + 1] += cp[e] * d1; b[3 * k + 2] += cp[e] * d2;
            b[3 * KK + k / kl] += cp[e] * (d0 * d0 + d1 * d1 + d2 * d2);
        }
    }
#pragma omp parallel for num_threads(nthreads)
    for (int64_t k = 0; k < 3 * KK + kl; ++k) {
        double s_ = 0.0;
        for (int t = 0; t < nthreads; ++t) s_ += buf[(size_t)t * (3 * KK + kl) + k];
        if (k < 3 * KK) V[k] = s_; else S0[k - 3 * KK] = s_;
    }
}

void an_free(void* h) {
    Ctx* c = (Ctx*)h;
    for (auto& kv : c->plans) {
        FFTPlan& p = kv.second;
        fftwf_free(p.grid); fftwf_free(p.F); fftwf_free(p.kgrid); fftwf_free(p.KF); fftwf_free(p.phi); fftwf_free(p.T);
    }
    for (auto& k : c->kcache) fftwf_free(k.KF);
    delete c;
}

#include "setup_kernels.inc"
#include "polish.inc"
#include "rank.inc"
#include "transform.inc"

}  // extern "C"
