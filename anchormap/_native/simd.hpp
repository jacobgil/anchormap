// Eight floats at a time: AVX2 / FMA where the library is built for it, plain loops over eight values elsewhere (which compilers turn into
// SSE or NEON). The kernels of the CPU engine are written once on top of this.
// Long chains of operations are run on M vectors side by side (templates over M): a core's scheduler sees only a few dozen operations ahead
// and cannot overlap the chains of successive vectors by itself.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define AN_AVX2 1
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace sv {

static const int W = 8;
static inline int up(int m) { return (m + W - 1) / W * W; }

#ifdef AN_AVX2
struct vf { __m256 v; };
static inline vf set(float a) { return {_mm256_set1_ps(a)}; }
static inline vf load(const float* p) { return {_mm256_loadu_ps(p)}; }
static inline void store(float* p, vf a) { _mm256_storeu_ps(p, a.v); }
static inline vf operator+(vf a, vf b) { return {_mm256_add_ps(a.v, b.v)}; }
static inline vf operator-(vf a, vf b) { return {_mm256_sub_ps(a.v, b.v)}; }
static inline vf operator*(vf a, vf b) { return {_mm256_mul_ps(a.v, b.v)}; }
static inline vf fma(vf a, vf b, vf c) { return {_mm256_fmadd_ps(a.v, b.v, c.v)}; }         // a b + c
static inline vf fnma(vf a, vf b, vf c) { return {_mm256_fnmadd_ps(a.v, b.v, c.v)}; }       // c - a b
static inline vf max(vf a, vf b) { return {_mm256_max_ps(a.v, b.v)}; }
static inline vf min(vf a, vf b) { return {_mm256_min_ps(a.v, b.v)}; }
static inline vf only_ge(vf x, vf a, vf b) { return {_mm256_and_ps(x.v, _mm256_cmp_ps(a.v, b.v, _CMP_GE_OQ))}; }      // a >= b ? x : 0
static inline vf pick_lt(vf a, vf b, vf x, vf y) { return {_mm256_blendv_ps(y.v, x.v, _mm256_cmp_ps(a.v, b.v, _CMP_LT_OQ))}; }      // a < b ? x : y
static inline __m256i lanes(int m) { return _mm256_cmpgt_epi32(_mm256_set1_epi32(m), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)); }
static inline vf first(vf a, int m) { return {_mm256_and_ps(a.v, _mm256_castsi256_ps(lanes(m)))}; }        // lanes from m on: 0
static inline vf rcp(vf a) {                    // 1 / a: 12 bits and one Newton step (about 23)
    const __m256 r = _mm256_rcp_ps(a.v); return {_mm256_mul_ps(r, _mm256_fnmadd_ps(a.v, r, _mm256_set1_ps(2.f)))};
}
static inline vf rsqrt(vf a) {                  // 1 / sqrt(a) in the same way, a >= 1e-30
    const __m256 r = _mm256_rsqrt_ps(a.v);
    return {_mm256_mul_ps(r, _mm256_fnmadd_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), a.v), _mm256_mul_ps(r, r), _mm256_set1_ps(1.5f)))};
}
static inline float sum(vf a) {
    __m128 t = _mm_add_ps(_mm256_castps256_ps128(a.v), _mm256_extractf128_ps(a.v, 1));
    t = _mm_add_ps(t, _mm_movehl_ps(t, t)); return _mm_cvtss_f32(_mm_add_ss(t, _mm_movehdup_ps(t)));
}
// a = m 2^e with m in [sqrt(1/2), sqrt(2)); a: positive normal numbers
static inline void split(vf a, vf& m, vf& e) {
    const __m256i u = _mm256_castps_si256(a.v), k = _mm256_srai_epi32(_mm256_sub_epi32(u, _mm256_set1_epi32(0x3f3504f3)), 23);
    m.v = _mm256_castsi256_ps(_mm256_sub_epi32(u, _mm256_slli_epi32(k, 23))); e.v = _mm256_cvtepi32_ps(k);
}
// a = n + f, n whole, |f| <= 1/2; s = 2^n (|a| <= 126)
static inline void whole(vf a, vf& s, vf& f) {
    const __m256i n = _mm256_cvtps_epi32(a.v); f.v = _mm256_sub_ps(a.v, _mm256_cvtepi32_ps(n));
    s.v = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n, _mm256_set1_epi32(127)), 23));
}
// x, y of the points idx[0..8) of p [n][2]
static inline void load2(const float* p, const int32_t* idx, vf& x, vf& y) {
    auto two = [&](int k) { return _mm_loadh_pi(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i*)(p + 2 * (int64_t)idx[k]))), (const __m64*)(p + 2 * (int64_t)idx[k + 1])); };
    const __m256 a = _mm256_insertf128_ps(_mm256_castps128_ps256(two(0)), two(4), 1), b = _mm256_insertf128_ps(_mm256_castps128_ps256(two(2)), two(6), 1);
    x.v = _mm256_shuffle_ps(a, b, 0x88); y.v = _mm256_shuffle_ps(a, b, 0xdd);
}
// the first two or all four values of the rows idx[0..8) of p [n][4]
template <bool ALL> static inline void load4(const float* p, const int32_t* idx, vf& a, vf& b, vf& c, vf& d) {
    auto two = [&](int k) { return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(p + 4 * (int64_t)idx[k])), _mm_loadu_ps(p + 4 * (int64_t)idx[k + 4]), 1); };
    const __m256 r0 = two(0), r1 = two(1), r2 = two(2), r3 = two(3), t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpacklo_ps(r2, r3);
    a.v = _mm256_shuffle_ps(t0, t1, 0x44); b.v = _mm256_shuffle_ps(t0, t1, 0xee);
    if (ALL) { const __m256 t2 = _mm256_unpackhi_ps(r0, r1), t3 = _mm256_unpackhi_ps(r2, r3); c.v = _mm256_shuffle_ps(t2, t3, 0x44); d.v = _mm256_shuffle_ps(t2, t3, 0xee); }
}
// f[idx[k]] -= (x[k], y[k]) for k < m, one after the other (an index may repeat); f [n][2]
static inline void sub2(float* f, const int32_t* idx, vf x, vf y, int m = 8) {
    const __m256 lo = _mm256_unpacklo_ps(x.v, y.v), hi = _mm256_unpackhi_ps(x.v, y.v);          // points 0 1 | 4 5, 2 3 | 6 7
    const __m128 u[4] = {_mm256_castps256_ps128(lo), _mm256_castps256_ps128(hi), _mm256_extractf128_ps(lo, 1), _mm256_extractf128_ps(hi, 1)};
    auto one = [&](int k, __m128 s) { __m64* q = (__m64*)(f + 2 * (int64_t)idx[k]); _mm_storel_pi(q, _mm_sub_ps(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i*)q)), s)); };
    if (m >= 8) { for (int c = 0; c < 4; ++c) { one(2 * c, u[c]); one(2 * c + 1, _mm_movehl_ps(u[c], u[c])); } }
    else for (int k = 0; k < m; ++k) one(k, k & 1 ? _mm_movehl_ps(u[k >> 1], u[k >> 1]) : u[k >> 1]);
}
#else
struct vf { float v[W]; };
#define AN_EACH(expr) { vf r; for (int i = 0; i < W; ++i) r.v[i] = (expr); return r; }
static inline vf set(float a) AN_EACH(a)
static inline vf load(const float* p) AN_EACH(p[i])
static inline void store(float* p, vf a) { for (int i = 0; i < W; ++i) p[i] = a.v[i]; }
static inline vf operator+(vf a, vf b) AN_EACH(a.v[i] + b.v[i])
static inline vf operator-(vf a, vf b) AN_EACH(a.v[i] - b.v[i])
static inline vf operator*(vf a, vf b) AN_EACH(a.v[i] * b.v[i])
static inline vf fma(vf a, vf b, vf c) AN_EACH(a.v[i] * b.v[i] + c.v[i])
static inline vf fnma(vf a, vf b, vf c) AN_EACH(c.v[i] - a.v[i] * b.v[i])
static inline vf max(vf a, vf b) AN_EACH(a.v[i] > b.v[i] ? a.v[i] : b.v[i])
static inline vf min(vf a, vf b) AN_EACH(a.v[i] < b.v[i] ? a.v[i] : b.v[i])
static inline vf only_ge(vf x, vf a, vf b) AN_EACH(a.v[i] >= b.v[i] ? x.v[i] : 0.f)
static inline vf pick_lt(vf a, vf b, vf x, vf y) AN_EACH(a.v[i] < b.v[i] ? x.v[i] : y.v[i])
static inline vf first(vf a, int m) AN_EACH(i < m ? a.v[i] : 0.f)
static inline vf rcp(vf a) AN_EACH(1.f / a.v[i])
static inline vf rsqrt(vf a) AN_EACH(1.f / std::sqrt(a.v[i]))
static inline float sum(vf a) { return ((a.v[0] + a.v[4]) + (a.v[2] + a.v[6])) + ((a.v[1] + a.v[5]) + (a.v[3] + a.v[7])); }
static inline void split(vf a, vf& m, vf& e) {
    int32_t u[W], k[W]; std::memcpy(u, a.v, sizeof(u));
    for (int i = 0; i < W; ++i) k[i] = (u[i] - 0x3f3504f3) >> 23;
    for (int i = 0; i < W; ++i) u[i] -= k[i] * (1 << 23);
    std::memcpy(m.v, u, sizeof(u)); for (int i = 0; i < W; ++i) e.v[i] = (float)k[i];
}
static inline void whole(vf a, vf& s, vf& f) {
    int32_t n[W]; for (int i = 0; i < W; ++i) n[i] = (int32_t)(a.v[i] + (a.v[i] < 0.f ? -0.5f : 0.5f));
    for (int i = 0; i < W; ++i) f.v[i] = a.v[i] - (float)n[i];
    for (int i = 0; i < W; ++i) n[i] = (n[i] + 127) * (1 << 23);
    std::memcpy(s.v, n, sizeof(n));
}
static inline void load2(const float* p, const int32_t* idx, vf& x, vf& y) { for (int i = 0; i < W; ++i) { x.v[i] = p[2 * (int64_t)idx[i]]; y.v[i] = p[2 * (int64_t)idx[i] + 1]; } }
template <bool ALL> static inline void load4(const float* p, const int32_t* idx, vf& a, vf& b, vf& c, vf& d) {
    for (int i = 0; i < W; ++i) { const float* q = p + 4 * (int64_t)idx[i]; a.v[i] = q[0]; b.v[i] = q[1]; if (ALL) { c.v[i] = q[2]; d.v[i] = q[3]; } }
}
static inline void sub2(float* f, const int32_t* idx, vf x, vf y, int m = 8) { for (int i = 0; i < m; ++i) { f[2 * (int64_t)idx[i]] -= x.v[i]; f[2 * (int64_t)idx[i] + 1] -= y.v[i]; } }
#undef AN_EACH
#endif

// log2(a) of positive normal numbers and 2^a (a limited to [-126, 126]), to about 2e-7 (absolute, relative), M vectors in place
template <int M> static inline void log2v(vf* a) {
    vf m[M], e[M], t[M], q[M];
    for (int k = 0; k < M; ++k) split(a[k], m[k], e[k]);
    for (int k = 0; k < M; ++k) t[k] = (m[k] - set(1.f)) * rcp(m[k] + set(1.f));
    for (int k = 0; k < M; ++k) q[k] = t[k] * t[k];
    for (int k = 0; k < M; ++k) a[k] = fma(q[k], set(0.4121985831f), set(0.5770780164f));
    for (int k = 0; k < M; ++k) a[k] = fma(q[k], a[k], set(0.9617966939f));
    for (int k = 0; k < M; ++k) a[k] = fma(q[k], a[k], set(2.885390082f));
    for (int k = 0; k < M; ++k) a[k] = fma(a[k], t[k], e[k]);
}
template <int M> static inline void exp2v(vf* a) {
    vf s[M], f[M];
    for (int k = 0; k < M; ++k) whole(min(max(a[k], set(-126.f)), set(126.f)), s[k], f[k]);
    for (int k = 0; k < M; ++k) a[k] = fma(f[k], set(0.0001540353f), set(0.0013333558f));
    for (int k = 0; k < M; ++k) a[k] = fma(f[k], a[k], set(0.0096181291f));
    for (int k = 0; k < M; ++k) a[k] = fma(f[k], a[k], set(0.0555041087f));
    for (int k = 0; k < M; ++k) a[k] = fma(f[k], a[k], set(0.2402265070f));
    for (int k = 0; k < M; ++k) a[k] = fma(f[k], a[k], set(0.6931471806f));
    for (int k = 0; k < M; ++k) a[k] = fma(f[k], a[k], set(1.f)) * s[k];
}
// calls f(first vector, M as a constant) over v vectors, four at a time and then the rest
template <class F> static inline void groups(int v, F&& f) {
    int k = 0;
    for (; k + 4 <= v; k += 4) f(k, std::integral_constant<int, 4>());
    if (v - k == 3) f(k, std::integral_constant<int, 3>()); else if (v - k == 2) f(k, std::integral_constant<int, 2>()); else if (v - k == 1) f(k, std::integral_constant<int, 1>());
}

}  // namespace sv
