// Batched 2-D real FFTs (N x N, row-major) on pocketfft's 1-D plans (BSD-3, third_party/pocketfft), threaded with
// the caller's OpenMP pool. Same conventions as FFTW's r2c / c2r: unnormalised, output [B][N][N/2+1] complex.
// The spreading grids use only their first `rows` rows (the rest is zero padding): the forward row pass skips the
// zero rows and the inverse row pass computes only the rows that are read back.
#pragma once
#include <complex>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>
#include <omp.h>
#if defined(__AVX2__)
#include <immintrin.h>
static inline void flip8(__m256* r) {           // 8 x 8 transpose
    __m256 t[8], u[8];
    for (int j = 0; j < 4; ++j) { t[2 * j] = _mm256_unpacklo_ps(r[2 * j], r[2 * j + 1]); t[2 * j + 1] = _mm256_unpackhi_ps(r[2 * j], r[2 * j + 1]); }
    for (int j = 0; j < 8; j += 4) for (int q = 0; q < 2; ++q) { u[j + 2 * q] = _mm256_shuffle_ps(t[j + q], t[j + 2 + q], 0x44); u[j + 2 * q + 1] = _mm256_shuffle_ps(t[j + q], t[j + 2 + q], 0xee); }
    for (int j = 0; j < 4; ++j) { r[j] = _mm256_permute2f128_ps(u[j], u[j + 4], 0x20); r[j + 4] = _mm256_permute2f128_ps(u[j], u[j + 4], 0x31); }
}
#endif
#define POCKETFFT_NO_MULTITHREADING
#include "pocketfft_hdronly.h"

// Between rows of numbers and vectors across V rows (V complex numbers): v[k] = {in[k], in[stride + k], ...} for k < N, and back.
template <int V, class VT> static inline void across(const float* in, int64_t stride, int m, int N, VT* v) {        // rows from m on: 0
    int k = 0;
#if defined(__AVX2__)
    if constexpr (V == 8) if (m == 8) for (; k + 8 <= N; k += 8) {
        __m256 r[8]; for (int j = 0; j < 8; ++j) r[j] = _mm256_loadu_ps(in + j * stride + k);
        flip8(r); for (int j = 0; j < 8; ++j) v[k + j] = (VT)r[j];
    }
#endif
    for (; k < N; ++k) { VT u = {}; for (int j = 0; j < m; ++j) u[j] = in[j * stride + k]; v[k] = u; }
}
template <int V, class VT> static inline void along(const VT* v, float* out, int64_t stride, int m, int N) {
    int k = 0;
#if defined(__AVX2__)
    if constexpr (V == 8) if (m == 8) for (; k + 8 <= N; k += 8) {
        __m256 r[8]; for (int j = 0; j < 8; ++j) r[j] = (__m256)v[k + j];
        flip8(r); for (int j = 0; j < 8; ++j) _mm256_storeu_ps(out + j * stride + k, r[j]);
    }
#endif
    for (; k < N; ++k) for (int j = 0; j < m; ++j) out[j * stride + k] = v[k][j];
}
// V complex numbers in a row to their real and imaginary parts, and back (the AVX2 version leaves the lanes in another order, the same both ways)
template <int V, class VT> static inline void parts(const float* c, VT& re, VT& im) {
#if defined(__AVX2__)
    if constexpr (V == 8) { const __m256 a = _mm256_loadu_ps(c), b = _mm256_loadu_ps(c + 8); re = (VT)_mm256_shuffle_ps(a, b, 0x88); im = (VT)_mm256_shuffle_ps(a, b, 0xdd); return; }
#endif
    for (int j = 0; j < V; ++j) { re[j] = c[2 * j]; im[j] = c[2 * j + 1]; }
}
template <int V, class VT> static inline void whole(const VT& re, const VT& im, float* c) {
#if defined(__AVX2__)
    if constexpr (V == 8) { _mm256_storeu_ps(c, _mm256_unpacklo_ps((__m256)re, (__m256)im)); _mm256_storeu_ps(c + 8, _mm256_unpackhi_ps((__m256)re, (__m256)im)); return; }
#endif
    for (int j = 0; j < V; ++j) { c[2 * j] = re[j]; c[2 * j + 1] = im[j]; }
}

struct FFT2 {
    int N = 0, NC = 0;
    std::unique_ptr<pocketfft::detail::pocketfft_r<float>> rp;
    std::unique_ptr<pocketfft::detail::pocketfft_c<float>> cp;
    explicit FFT2(int n) : N(n), NC(n / 2 + 1), rp(new pocketfft::detail::pocketfft_r<float>((size_t)n)),
                           cp(new pocketfft::detail::pocketfft_c<float>((size_t)n)) {}

    // in: [B][N][N] real, rows >= rows_used are zero; out: [B][N][NC]
    void forward(const float* in, std::complex<float>* out, int B, int rows_used) const {
        const int64_t NN = (int64_t)N * N, NNC = (int64_t)N * NC;
        const int R = std::min(rows_used, N);
        using namespace pocketfft::detail;
        constexpr int V = (int)VLEN<float>::val;
#if !defined(POCKETFFT_NO_VECTORS)
        if constexpr (V > 1) {
            using VT = vtype_t<float>;
            const int nt = (R + V - 1) / V;
#pragma omp parallel
            {
                std::vector<VT> vb((size_t)N);
#pragma omp for schedule(static) collapse(2)
                for (int b = 0; b < B; ++b)
                    for (int t = 0; t < nt; ++t) {
                        const int r0 = t * V, rw = std::min(V, R - r0);
                        across<V>(in + b * NN + (int64_t)r0 * N, N, rw, N, vb.data());
                        rp->exec(vb.data(), 1.f, true);
                        // r0 r1 i1 r2 i2 ... is r0 0 r1 i1 ... without the first (and for even N the last) imaginary part
                        float* o = (float*)(out + b * NNC + (int64_t)r0 * NC);
                        along<V>(vb.data() + 1, o + 2, 2 * NC, rw, N - 1);
                        for (int j = 0; j < rw; ++j) { o[2 * (int64_t)NC * j] = vb[0][j]; o[2 * (int64_t)NC * j + 1] = 0.f; if (N % 2 == 0) o[2 * (int64_t)NC * j + 2 * NC - 1] = 0.f; }
                    }
#pragma omp for schedule(static) collapse(2)
                for (int b = 0; b < B; ++b)
                    for (int r = R; r < N; ++r) std::memset((void*)(out + b * NNC + (int64_t)r * NC), 0, sizeof(std::complex<float>) * NC);
            }
            columns(out, B, true);
            return;
        }
#endif
#pragma omp parallel
        {
            std::vector<float> buf((size_t)N);
#pragma omp for schedule(static) collapse(2)
            for (int b = 0; b < B; ++b)
                for (int r = 0; r < N; ++r) {
                    std::complex<float>* o = out + b * NNC + (int64_t)r * NC;
                    if (r >= R) { std::memset((void*)o, 0, sizeof(std::complex<float>) * NC); continue; }
                    std::memcpy(buf.data(), in + b * NN + (int64_t)r * N, sizeof(float) * N);
                    rp->exec(buf.data(), 1.f, true);           // halfcomplex: r0, r1, i1, ..., r_{N/2}
                    o[0] = {buf[0], 0.f};
                    for (int k = 1; k < NC - 1; ++k) o[k] = {buf[2 * k - 1], buf[2 * k]};
                    o[NC - 1] = (N % 2 == 0) ? std::complex<float>(buf[N - 1], 0.f) : std::complex<float>(buf[2 * (NC - 1) - 1], buf[2 * (NC - 1)]);
                }
        }
        columns(out, B, true);
    }

    // in: [B][N][NC] complex (overwritten), out: [B][N][N] real, only rows < rows_needed are written
    void inverse(std::complex<float>* in, float* out, int B, int rows_needed) const {
        columns(in, B, false);
        const int64_t NN = (int64_t)N * N, NNC = (int64_t)N * NC;
        const int R = std::min(rows_needed, N);
        using namespace pocketfft::detail;
        constexpr int V = (int)VLEN<float>::val;
#if !defined(POCKETFFT_NO_VECTORS)
        if constexpr (V > 1) {
            using VT = vtype_t<float>;
            const int nt = (R + V - 1) / V;
#pragma omp parallel
            {
                std::vector<VT> vb((size_t)N);
#pragma omp for schedule(static) collapse(2)
                for (int b = 0; b < B; ++b)
                    for (int t = 0; t < nt; ++t) {
                        const int r0 = t * V, rw = std::min(V, R - r0);
                        const float* c = (const float*)(in + b * NNC + (int64_t)r0 * NC);
                        vb[0] = VT{}; for (int j = 0; j < rw; ++j) vb[0][j] = c[2 * (int64_t)NC * j];
                        across<V>(c + 2, 2 * NC, rw, N - 1, vb.data() + 1);
                        rp->exec(vb.data(), 1.f, false);
                        along<V>(vb.data(), out + b * NN + (int64_t)r0 * N, N, rw, N);
                    }
            }
            return;
        }
#endif
#pragma omp parallel
        {
            std::vector<float> buf((size_t)N);
#pragma omp for schedule(static) collapse(2)
            for (int b = 0; b < B; ++b)
                for (int r = 0; r < R; ++r) {
                    const std::complex<float>* c = in + b * NNC + (int64_t)r * NC;
                    buf[0] = c[0].real();
                    for (int k = 1; k < NC - 1; ++k) { buf[2 * k - 1] = c[k].real(); buf[2 * k] = c[k].imag(); }
                    if (N % 2 == 0) buf[N - 1] = c[NC - 1].real();
                    else { buf[2 * (NC - 1) - 1] = c[NC - 1].real(); buf[2 * (NC - 1)] = c[NC - 1].imag(); }
                    rp->exec(buf.data(), 1.f, false);
                    std::memcpy(out + b * NN + (int64_t)r * N, buf.data(), sizeof(float) * N);
                }
        }
    }

private:
    // complex FFT along axis 0 of every column, in tiles of V columns transformed together with SIMD (pocketfft's
    // vector types: V = 8 floats with AVX, 16 with AVX-512, 4 with SSE2/NEON)
    void columns(std::complex<float>* a, int B, bool fwd) const {
        const int64_t NNC = (int64_t)N * NC;
        using namespace pocketfft::detail;
        constexpr int V = (int)VLEN<float>::val;
#if !defined(POCKETFFT_NO_VECTORS)
        if constexpr (V > 1) {
            using VT = vtype_t<float>;
            const int ntile = (NC + V - 1) / V;
#pragma omp parallel
            {
                std::vector<cmplx<VT>> tmp((size_t)N);
#pragma omp for schedule(static) collapse(2)
                for (int b = 0; b < B; ++b)
                    for (int t = 0; t < ntile; ++t) {
                        const int k0 = t * V, kw = std::min(V, NC - k0);
                        std::complex<float>* base = a + b * NNC + k0;
                        for (int r = 0; r < N; ++r) {
                            const std::complex<float>* row = base + (int64_t)r * NC;
                            if (kw == V) { parts<V>((const float*)row, tmp[r].r, tmp[r].i); continue; }
                            VT vr = {}, vi = {};
                            for (int j = 0; j < kw; ++j) { vr[j] = row[j].real(); vi[j] = row[j].imag(); }
                            tmp[r].r = vr; tmp[r].i = vi;
                        }
                        cp->exec(tmp.data(), 1.f, fwd);
                        for (int r = 0; r < N; ++r) {
                            std::complex<float>* row = base + (int64_t)r * NC;
                            if (kw == V) { whole<V>(tmp[r].r, tmp[r].i, (float*)row); continue; }
                            for (int j = 0; j < kw; ++j) row[j] = {tmp[r].r[j], tmp[r].i[j]};
                        }
                    }
            }
            return;
        }
#endif
        const int TW = 8, ntile = (NC + TW - 1) / TW;
        using C = cmplx<float>;
#pragma omp parallel
        {
            std::vector<C> tmp((size_t)N * TW);
#pragma omp for schedule(static) collapse(2)
            for (int b = 0; b < B; ++b)
                for (int t = 0; t < ntile; ++t) {
                    const int k0 = t * TW, kw = std::min(TW, NC - k0);
                    std::complex<float>* base = a + b * NNC + k0;
                    for (int r = 0; r < N; ++r) {
                        const std::complex<float>* row = base + (int64_t)r * NC;
                        for (int j = 0; j < kw; ++j) { tmp[(size_t)j * N + r].r = row[j].real(); tmp[(size_t)j * N + r].i = row[j].imag(); }
                    }
                    for (int j = 0; j < kw; ++j) cp->exec(tmp.data() + (size_t)j * N, 1.f, fwd);
                    for (int r = 0; r < N; ++r) {
                        std::complex<float>* row = base + (int64_t)r * NC;
                        for (int j = 0; j < kw; ++j) row[j] = {tmp[(size_t)j * N + r].r, tmp[(size_t)j * N + r].i};
                    }
                }
        }
    }
};
