// Kernels of the standalone CUDA engine. Compiled by nvcc to a fatbin that is embedded in the library; no CUDA runtime, no toolkit at run time.
// Where a kernel stands for one of the reference (the PyTorch / Triton engine), its name is given; parameter order is that of the reference's kernel, so that the
// runtime can launch either one.
#include <cstdint>
typedef long long i64; typedef unsigned int u32;
#define K extern "C" __global__ void
#define DEV __device__ __forceinline__
static DEV float fdiv(float a, float b) { return __fdividef(a, b); }

// ------------------------------------------------------------------------------------------------------------------ main loop
// _sp3loop._attr: one warp per point, a lane takes four edges at a time
template <bool LP> DEV void attr_(const i64* rowptr, const u32* ep, const float4* y4, float* out, double* ysum, float ka, float kb, float sc, int CB) {
    const int per = 4; int wid = threadIdx.x >> 5, ln = threadIdx.x & 31, i = blockIdx.x * (blockDim.x >> 5) + wid;
    if (blockIdx.x == 0 && threadIdx.x < 4) ysum[threadIdx.x] = 0.0;
    i64 s0 = rowptr[i], e0 = rowptr[i + 1];
    float4 yi = y4[i]; float a0 = 0, a1 = 0; const float st = 24.0f / (float)(1u << (32 - CB)); const u32 mc = (1u << CB) - 1;
    for (i64 s = (s0 & ~3ll) + ln * per; s < e0; s += 32 * per) {
        uint4 q = *(const uint4*)(ep + s); u32 e[4] = {q.x, q.y, q.z, q.w};
        for (int c = 0; c < 4; c++) {
            if (s + c < s0 || s + c >= e0) continue;
            float4 yj = y4[e[c] & mc]; float pj = sc * exp2f(-st * (float)(e[c] >> CB)), d0 = yi.x - yj.x, d1 = yi.y - yj.y, s2 = d0 * d0 + d1 * d1, f = fdiv(pj, 1.0f + s2);
            if (LP) f += fdiv(pj * fminf(yi.z, yj.z) * yj.w * ka, 1.0f + s2 * kb);
            a0 += f * d0; a1 += f * d1;
        }
    }
    for (int o = 16; o; o >>= 1) { a0 += __shfl_xor_sync(~0u, a0, o); a1 += __shfl_xor_sync(~0u, a1, o); }
    if (!ln) *(float2*)(out + 2 * i) = make_float2(a0, a1);
}
K attr0(const i64* r, const u32* e, const float4* y, float* o, double* ys, float ka, float kb, float sc, int CB) { attr_<false>(r, e, y, o, ys, ka, kb, sc, CB); }
K attr1(const i64* r, const u32* e, const float4* y, float* o, double* ys, float ka, float kb, float sc, int CB) { attr_<true>(r, e, y, o, ys, ka, kb, sc, CB); }

DEV void cell_(float y0, float y1, const float* prm, float G, int& c0, int& c1, float& t0, float& t1) {
    float g0 = (y0 - prm[0]) * prm[2], g1 = (y1 - prm[1]) * prm[2], a = fminf(fmaxf(floorf(g0 + 0.5f), 1.0f), G - 2.0f), b = fminf(fmaxf(floorf(g1 + 0.5f), 1.0f), G - 2.0f);
    c0 = (int)a; c1 = (int)b; t0 = fminf(fmaxf(g0 - a, -0.5f), 0.5f); t1 = fminf(fmaxf(g1 - b, -0.5f), 0.5f);      // a point outside the box counts as one on its border: without the limit its three weights grow with the square of its distance (the reference has no limit)
}
DEV void lag3(float t, float* w) { w[0] = 0.5f * t * (t - 1.0f); w[1] = 1.0f - t * t; w[2] = 0.5f * t * (t + 1.0f); }

DEV float bsumf(float v, float* sh) {       // sum over the block, result in thread 0
    int ln = threadIdx.x & 31; for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    if (!ln) sh[threadIdx.x >> 5] = v; __syncthreads(); v = 0; if (!threadIdx.x) for (int i = 0; i < (int)(blockDim.x >> 5); i++) v += sh[i]; return v;
}
DEV double bsumd(double v, double* sh) {
    int ln = threadIdx.x & 31; for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    if (!ln) sh[threadIdx.x >> 5] = v; __syncthreads(); v = 0; if (!threadIdx.x) for (int i = 0; i < (int)(blockDim.x >> 5); i++) v += sh[i]; return v;
}
// _sp3loop._spread
K spread(const float2* y, float* grid, float* Zp, int n, const float* prm, float G, int N) {
    __shared__ float sh[32]; int bd = blockDim.x, i = (4 * (i64)n > (i64)N * N) ? blockIdx.x + ((n + bd - 1) / bd) * threadIdx.x : blockIdx.x * bd + threadIdx.x; float s = 0;
    if (i < n) {
        float2 p = y[i]; int c0, c1; float t0, t1, wx[3], wy[3]; cell_(p.x, p.y, prm, G, c0, c1, t0, t1); lag3(t0, wx); lag3(t1, wy);
        int base = (c0 - 1) * N + c1 - 1, NN = N * N;
        for (int a = 0; a < 3; a++) for (int c = 0; c < 3; c++) {
            float w = wx[a] * wy[c]; int k = base + a * N + c; atomicAdd(grid + k, w); atomicAdd(grid + NN + k, w * p.x); atomicAdd(grid + 2 * NN + k, w * p.y); }
        float a0 = wx[0] * wx[0] + wx[1] * wx[1] + wx[2] * wx[2], a1 = 2.0f * (wx[0] * wx[1] + wx[1] * wx[2]), a2 = 2.0f * wx[0] * wx[2];
        float b0 = wy[0] * wy[0] + wy[1] * wy[1] + wy[2] * wy[2], b1 = 2.0f * (wy[0] * wy[1] + wy[1] * wy[2]), b2 = 2.0f * wy[0] * wy[2];
        s = a0 * b0 * prm[3] + (a0 * b1 + a1 * b0) * prm[4] + (a0 * b2 + a2 * b0) * prm[5] + a1 * b1 * prm[6] + (a1 * b2 + a2 * b1) * prm[7] + a2 * b2 * prm[8];
    }
    s = bsumf(s, sh); if (!threadIdx.x) atomicAdd(Zp, -s);
}

// ---- FFT: Stockham, radix 3 / 4 / 2, in shared memory; twiddles exp(-2 pi i k / N) from a table computed in float64 on the host
DEV float2 cm(float2 a, float2 b) { return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
DEV float2 ca(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
DEV float2 cs(float2 a, float2 b) { return make_float2(a.x - b.x, a.y - b.y); }
template <int N, int R, int L> DEV void pass_(const float2* a, float2* b, const float2* tw, int t, int T) {
    const int S = N / R, Q = N / (L * R);
    for (int j = t; j < S; j += T) {
        int k = j % L; float2 v[4];
        for (int m = 0; m < R; m++) { v[m] = a[j + m * S]; if (L > 1 && m) v[m] = cm(v[m], tw[m * k * Q]); }
        int o = (j / L) * L * R + k;
        if (R == 2) { b[o] = ca(v[0], v[1]); b[o + L] = cs(v[0], v[1]); }
        else if (R == 3) {
            float2 s = ca(v[1], v[2]), d = cs(v[1], v[2]), m = make_float2(v[0].x - 0.5f * s.x, v[0].y - 0.5f * s.y); const float h = 0.86602540378443864676f;
            b[o] = ca(v[0], s); b[o + L] = make_float2(m.x + h * d.y, m.y - h * d.x); b[o + 2 * L] = make_float2(m.x - h * d.y, m.y + h * d.x);
        } else {
            float2 p = ca(v[0], v[2]), q = cs(v[0], v[2]), r = ca(v[1], v[3]), s = cs(v[1], v[3]);
            b[o] = ca(p, r); b[o + 2 * L] = cs(p, r); b[o + L] = make_float2(q.x + s.y, q.y - s.x); b[o + 3 * L] = make_float2(q.x - s.y, q.y + s.x);
        }
    }
    __syncthreads();
}
template <int N, int L> struct Fft { static DEV float2* run(float2* a, float2* b, const float2* tw, int t, int T) {
    const int M = N / L, R = M % 3 == 0 ? 3 : (M % 4 == 0 ? 4 : 2); pass_<N, R, L>(a, b, tw, t, T); return Fft<N, L * R>::run(b, a, tw, t, T); } };
template <int N> struct Fft<N, N> { static DEV float2* run(float2* a, float2* b, const float2* tw, int t, int T) { return a; } };
template <int N> struct Bat { enum { C = N <= 256 ? 8 : N <= 512 ? 4 : N <= 1024 ? 2 : 1 }; };      // transforms per block: C N <= 2048 points

// rows of the real grid [ch, N, N] -> half spectra F [ch, N, N/2+1]; two rows per complex transform
template <int N> DEV void rowf_(const float* g, float2* F, const float2* tw, int nt) {
    const int C = Bat<N>::C, FC = N / 2 + 1; __shared__ float2 A[C * N], B[C * N]; int c = threadIdx.x % C, t = threadIdx.x / C, T = blockDim.x / C, p = blockIdx.x * C + c; bool ok = p < nt;
    const float *r0 = g + (size_t)(2 * p) * N, *r1 = r0 + N;
    for (int j = t; j < N; j += T) A[c * N + j] = ok ? make_float2(r0[j], r1[j]) : make_float2(0, 0);
    __syncthreads(); float2* z = Fft<N, 1>::run(A + c * N, B + c * N, tw, t, T);
    if (ok) for (int k = t; k < FC; k += T) {
        float2 a = z[k], b = z[k ? N - k : 0]; float2 *f0 = F + (size_t)(2 * p) * FC, *f1 = f0 + FC;
        f0[k] = make_float2(0.5f * (a.x + b.x), 0.5f * (a.y - b.y)); f1[k] = make_float2(0.5f * (a.y + b.y), 0.5f * (b.x - a.x)); }
}
// columns: forward transform, Z by Parseval's identity on channel 0 (_sp3loop._spec), product with the kernel spectrum (real), inverse transform; in place
template <int N> DEV void cols_(float2* F, const float* K1, const float* K2, float* Zp, const float2* tw, float inv) {
    const int C = Bat<N>::C, FC = N / 2 + 1; __shared__ float2 A[C * N], B[C * N]; __shared__ float sh[32];
    int c = threadIdx.x % C, t = threadIdx.x / C, T = blockDim.x / C, q = blockIdx.x * C + c, ch = blockIdx.y; bool ok = q < FC; float2* f = F + (size_t)ch * N * FC + q;
    for (int j = t; j < N; j += T) A[c * N + j] = ok ? f[(size_t)j * FC] : make_float2(0, 0);
    __syncthreads(); float2 *a = A + c * N, *b = B + c * N, *z = Fft<N, 1>::run(a, b, tw, t, T), *o = z == a ? b : a; float s = 0, w = (q == 0 || q == FC - 1) ? 1.0f : 2.0f;
    if (ok) for (int k = t; k < N; k += T) { float2 v = z[k]; size_t e = (size_t)k * FC + q; if (!ch) s += (v.x * v.x + v.y * v.y) * K1[e] * w; float m = K2[e] * inv; z[k] = make_float2(v.x * m, -v.y * m); }
    __syncthreads(); z = Fft<N, 1>::run(z, o, tw, t, T);
    if (ok) for (int j = t; j < N; j += T) f[(size_t)j * FC] = make_float2(z[j].x, -z[j].y);
    if (!ch) { s = bsumf(s, sh); if (!threadIdx.x) atomicAdd(Zp, s * inv); }
}
template <int N> DEV void rowi_(const float2* F, float* g, const float2* tw, int nt) {
    const int C = Bat<N>::C, FC = N / 2 + 1; __shared__ float2 A[C * N], B[C * N]; int c = threadIdx.x % C, t = threadIdx.x / C, T = blockDim.x / C, p = blockIdx.x * C + c; bool ok = p < nt;
    const float2 *f0 = F + (size_t)(2 * p) * FC, *f1 = f0 + FC;        // z = conj(X0 + i X1): the inverse transform by a forward one
    if (ok) for (int k = t; k < FC; k += T) { float2 a = f0[k], b = f1[k]; if (k == 0 || k == N / 2) a.y = b.y = 0; A[c * N + k] = make_float2(a.x - b.y, -(a.y + b.x)); if (k && k < N / 2) A[c * N + N - k] = make_float2(a.x + b.y, -(b.x - a.y)); }
    __syncthreads(); float2* z = Fft<N, 1>::run(A + c * N, B + c * N, tw, t, T);
    if (ok) { float *r0 = g + (size_t)(2 * p) * N, *r1 = r0 + N; for (int j = t; j < N; j += T) { r0[j] = z[j].x; r1[j] = -z[j].y; } }
}
template <int N> DEV void colk_(const float2* F, float* K12, const float2* tw) {        // forward columns of the two kernel images -> their (real) spectra
    const int C = Bat<N>::C, FC = N / 2 + 1; __shared__ float2 A[C * N], B[C * N]; int c = threadIdx.x % C, t = threadIdx.x / C, T = blockDim.x / C, q = blockIdx.x * C + c, ch = blockIdx.y; bool ok = q < FC;
    const float2* f = F + (size_t)ch * N * FC + q; for (int j = t; j < N; j += T) A[c * N + j] = ok ? f[(size_t)j * FC] : make_float2(0, 0);
    __syncthreads(); float2* z = Fft<N, 1>::run(A + c * N, B + c * N, tw, t, T);
    if (ok) for (int k = t; k < N; k += T) K12[(size_t)ch * N * FC + (size_t)k * FC + q] = z[k].x;
}
#define FFTK(N) \
  K rowf_##N(const float* g, float2* F, const float2* tw, int nt) { rowf_<N>(g, F, tw, nt); } \
  K cols_##N(float2* F, const float* K1, const float* K2, float* Zp, const float2* tw, float inv) { cols_<N>(F, K1, K2, Zp, tw, inv); } \
  K rowi_##N(const float2* F, float* g, const float2* tw, int nt) { rowi_<N>(F, g, tw, nt); } \
  K colk_##N(const float2* F, float* K12, const float2* tw) { colk_<N>(F, K12, tw); }
FFTK(64) FFTK(96) FFTK(128) FFTK(192) FFTK(256) FFTK(384) FFTK(512) FFTK(768) FFTK(1024) FFTK(1536) FFTK(2048)
// images of 1 / (1 + r^2) (float64, rounded) and its square on the periodic grid
K kimg(float* g, int N, double h) {
    size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (e >= (size_t)N * N) return; int a = e / N, b = e % N;
    double u = (a <= N / 2 ? a : a - N) * h, v = (b <= N / 2 ? b : b - N) * h; float w = (float)(1.0 / (1.0 + (u * u + v * v))); g[e] = w; g[e + (size_t)N * N] = w * w;
}

// _gpu_kernels._exact4f_kernel: all pairs; two points per warp, the others spread over the lanes, four at a time
K exact4f(const float2* yp, float* out, float* Zp, int n, int np) {
    const int BI = 2; int ln = threadIdx.x & 31, i0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * BI; float2 yi[BI]; float z[BI], w[BI], b0[BI], b1[BI];
    for (int q = 0; q < BI; q++) { yi[q] = i0 + q < np ? yp[i0 + q] : make_float2(0, 0); z[q] = w[q] = b0[q] = b1[q] = 0; }
    for (int j = ln * 4; j < np; j += 128) {
        float4 u = *(const float4*)(yp + j), v = *(const float4*)(yp + j + 2); float2 yj[4] = {{u.x, u.y}, {u.z, u.w}, {v.x, v.y}, {v.z, v.w}};
        for (int c = 0; c < 4; c++) for (int q = 0; q < BI; q++) {
            float d0 = yi[q].x - yj[c].x, d1 = yi[q].y - yj[c].y, r = rsqrtf(d0 * d0 + (d1 * d1 + 1.0f)), k = r * r, k2 = k * k; z[q] += k; w[q] += k2; b0[q] += k2 * d0; b1[q] += k2 * d1; }
    }
    float s = 0;
    for (int q = 0; q < BI; q++) {
        for (int o = 16; o; o >>= 1) { z[q] += __shfl_xor_sync(~0u, z[q], o); w[q] += __shfl_xor_sync(~0u, w[q], o); b0[q] += __shfl_xor_sync(~0u, b0[q], o); b1[q] += __shfl_xor_sync(~0u, b1[q], o); }
        int i = i0 + q; if (!ln && i < n) { float zs = z[q] - 1.0f; s += zs; out[i] = zs; out[n + i] = w[q]; out[2 * n + i] = yi[q].x * w[q] - b0[q]; out[3 * n + i] = yi[q].y * w[q] - b1[q]; }
    }
    if (!ln) atomicAdd(Zp, s);
}

// ---- random numbers: Philox 4x32-10 (Salmon et al. 2011), key (seed, stream), counter (block, draw)
DEV uint4 philox(u32 c0, u32 c1, u32 k0, u32 k1) {
    uint4 c = make_uint4(c0, c1, 0, 0);
    for (int r = 0; r < 10; r++) { u32 h0 = __umulhi(0xD2511F53u, c.x), l0 = 0xD2511F53u * c.x, h1 = __umulhi(0xCD9E8D57u, c.z), l1 = 0xCD9E8D57u * c.z; c = make_uint4(h1 ^ c.y ^ k0, l1, h0 ^ c.w ^ k1, l0); k0 += 0x9E3779B9u; k1 += 0xBB67AE85u; }
    return c;
}
K randint(i64* out, int m, int n, u32 seed, u32 stream, u32 draw) {        // uniform on 0 .. n - 1 with replacement, 64 random bits per number
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (2 * i >= m) return; uint4 r = philox(i, draw, seed, stream);
    out[2 * i] = (i64)__umul64hi(((unsigned long long)r.x << 32) | r.y, (unsigned long long)n); if (2 * i + 1 < m) out[2 * i + 1] = (i64)__umul64hi(((unsigned long long)r.z << 32) | r.w, (unsigned long long)n);
}

// _gpu_lmc._lmc_pairs_kernel: 32 sampled points x L (at most 64) landmarks per block; the columns pass through shared memory 16 at a time. Sums in float32 over the block, then float64, as in the reference
template <bool GEO, bool RANK> DEV void pairs_(const float2* y, const float* x, const i64* pts, const i64* lm, const i64* assign, const float* G, float* Ao, float* Bo, double* sums, int m, int D, int kc, float gw,
                                               const float* lut, float lo, float inv, int L, const float* mu) {       // the data are x - mu
    __shared__ float XL[64][16], XR[32][16], sh[32]; const int T = 256, KB = 16, NL = 16385; int t = threadIdx.x, l = t & 63, g = (t >> 6) * 8, b0 = blockIdx.x * 32; float sA = 0, sB = 0, sAA = 0, sBB = 0, sAB = 0, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int k0 = 0; k0 < D; k0 += KB) {
        for (int e = t; e < (64 + 32) * KB; e += T) { int r = e / KB, k = e % KB; float v = 0; if (k0 + k < D) { if (r < 64) { if (r < L) v = x[lm[r] * D + k0 + k] - mu[k0 + k]; } else if (b0 + r - 64 < m) v = x[pts[b0 + r - 64] * D + k0 + k] - mu[k0 + k]; } if (r < 64) XL[r][k] = v; else XR[r - 64][k] = v; }
        __syncthreads();
        for (int r = 0; r < 8; r++) { float a = acc[r]; for (int k = 0; k < KB; k++) { float d = XR[g + r][k] - XL[l][k]; a += d * d; } acc[r] = a; }
        __syncthreads();
    }
    if (l < L) { i64 q = lm[l], aq = GEO ? assign[q] : 0; float2 yq = y[q];
        for (int r = 0; r < 8; r++) { int row = b0 + g + r; if (row >= m) break; i64 p = pts[row]; float2 yp = y[p]; float d0 = yp.x - yq.x, d1 = yp.y - yq.y, A = sqrtf(sqrtf(d0 * d0 + d1 * d1) + 1e-6f);
            float dh = sqrtf(acc[r]) + 1e-6f; if (GEO) { float e = G[assign[p] * kc + aq]; dh = (1.0f - gw) * dh + gw * fmaxf(dh, e); }
            float B = sqrtf(dh);
            if (RANK) { float u = fminf(fmaxf((B - lo) * inv, 0.0f), (float)(NL - 1 - 1e-3)); int j = (int)u; float f = u - (float)j, l0 = lut[j], l1 = lut[j + 1]; B = l0 + f * (l1 - l0); }
            size_t e = (size_t)row * L + l; Ao[e] = A; Bo[e] = B; sA += A; sB += B; sAA += A * A; sBB += B * B; sAB += A * B; } }
    float v; v = bsumf(sA, sh); if (!t) atomicAdd(sums, (double)v); __syncthreads(); v = bsumf(sB, sh); if (!t) atomicAdd(sums + 1, (double)v); __syncthreads(); v = bsumf(sAA, sh); if (!t) atomicAdd(sums + 2, (double)v);
    __syncthreads(); v = bsumf(sBB, sh); if (!t) atomicAdd(sums + 3, (double)v); __syncthreads(); v = bsumf(sAB, sh); if (!t) atomicAdd(sums + 4, (double)v);
}
#define PK(nm, G_, R_) K nm(const float2* y, const float* x, const i64* pts, const i64* lm, const i64* as, const float* G, float* A, float* B, double* s, int m, int D, int kc, float gw, const float* lut, float lo, float inv, int L, const float* mu) \
  { pairs_<G_, R_>(y, x, pts, lm, as, G, A, B, s, m, D, kc, gw, lut, lo, inv, L, mu); }
PK(pairs00, false, false) PK(pairs01, false, true) PK(pairs10, true, false) PK(pairs11, true, true)

// _sp3loop._greuse: 32 points per block, a warp takes 8 of them, a lane L / 32 landmarks
K greuse(const float2* y, const i64* pts, const i64* lm, float* Ao, const float* Bi, double* sums, int m, int L) {
    __shared__ float sh[32]; int t = threadIdx.x, ln = t & 31, b0 = blockIdx.x * 32 + (t >> 5) * 8; float sA = 0, sAA = 0, sAB = 0;
    for (int l = ln; l < L; l += 32) { float2 yq = y[lm[l]]; for (int r = b0; r < b0 + 8 && r < m; r++) { float2 yp = y[pts[r]]; float d0 = yp.x - yq.x, d1 = yp.y - yq.y, A = sqrtf(sqrtf(d0 * d0 + d1 * d1) + 1e-6f); size_t e = (size_t)r * L + l; float B = Bi[e]; Ao[e] = A; sA += A; sAA += A * A; sAB += A * B; } }
    float v; v = bsumf(sA, sh); if (!t) atomicAdd(sums, (double)v); __syncthreads(); v = bsumf(sAA, sh); if (!t) atomicAdd(sums + 2, (double)v); __syncthreads(); v = bsumf(sAB, sh); if (!t) atomicAdd(sums + 4, (double)v);
}
// _sp3loop._ggrad: 32 points per block, a warp takes 8 of them one after the other (the sum over the landmarks is a sum over its lanes)
K ggrad(const float2* y, const i64* pts, const i64* lm, const i64* asg, const float* row, const float* Ai, const float* Bi, const double* sums, float* gl, float* gc, int m, float N, int n, int L) {
    int ln = threadIdx.x & 31, b0 = blockIdx.x * 32 + (threadIdx.x >> 5) * 8; double sa = sums[0], sb = sums[1], saa = sums[2], sbb = sums[3], sab = sums[4], ma_ = sa / N, mb_ = sb / N;
    float na = (float)(sqrt(fmax(saa - sa * ma_, 0.0)) + 1e-12), nb = (float)(sqrt(fmax(sbb - sb * mb_, 0.0)) + 1e-12), r = (float)((sab - sa * mb_) / ((double)na * (double)nb)), ma = (float)ma_, mb = (float)mb_; float2 yq[2]; i64 gi = (i64)row[11] * n; const int LL = L < 64 ? L : 64;
    for (int c = 0; c < 2; c++) yq[c] = ln + 32 * c < LL ? y[lm[ln + 32 * c]] : make_float2(0, 0);
    for (int r_ = b0; r_ < b0 + 8 && r_ < m; r_++) {
        i64 p = pts[r_]; float2 yp = y[p]; float g0 = 0, g1 = 0;
        for (int c = 0; c < 2; c++) { int l = ln + 32 * c; if (l >= LL) break; size_t e = (size_t)r_ * L + l; float A = Ai[e], B = Bi[e], gA = -fdiv(fdiv(B - mb, nb) - fdiv(r * (A - ma), na), na), d0 = yp.x - yq[c].x, d1 = yp.y - yq[c].y, rr = sqrtf(d0 * d0 + d1 * d1);
            float f = rr > 1e-12f ? fdiv(fdiv(gA, 2.0f * A), fmaxf(rr, 1e-12f)) : 0.0f; g0 += f * d0; g1 += f * d1; }
        for (int o = 16; o; o >>= 1) { g0 += __shfl_xor_sync(~0u, g0, o); g1 += __shfl_xor_sync(~0u, g1, o); }
        if (!ln) { atomicAdd(gl + 2 * p, g0); atomicAdd(gl + 2 * p + 1, g1); i64 a = asg[gi + p]; atomicAdd(gc + 2 * a, g0); atomicAdd(gc + 2 * a + 1, g1); }
    }
}
// _sp3loop._cmeans, _cmom, _cgrad
K cmeans(const float2* y, const float* row, const int* perm, const int* starts, const int* cnt, const int* kls, float2* g2, float* sums, int n, int Kc) {
    int a = blockIdx.x; i64 ci = (i64)row[10]; __shared__ float sh[32]; if (a == 0 && threadIdx.x < 4) sums[threadIdx.x] = 0; if (a >= kls[ci]) return;
    int s0 = starts[ci * Kc + a], c = cnt[ci * Kc + a]; float a0 = 0, a1 = 0; const int* pm = perm + ci * n + s0; const int B = blockDim.x;
    for (int k = threadIdx.x; k < c; k += 4 * B) { int q[4]; float2 v[4]; for (int u = 0; u < 4; u++) q[u] = k + u * B < c ? pm[k + u * B] : -1; for (int u = 0; u < 4; u++) v[u] = q[u] >= 0 ? y[q[u]] : make_float2(0, 0); for (int u = 0; u < 4; u++) { a0 += v[u].x; a1 += v[u].y; } }
    float inv = 1.0f / (float)max(c, 1); a0 = bsumf(a0, sh); __syncthreads(); a1 = bsumf(a1, sh); if (!threadIdx.x) g2[a] = make_float2(a0 * inv, a1 * inv);
}
K cmom(const float* row, const float2* g2, const int* cnt, const float* bcm, const int* kls, float* sums, int Kc) {
    int a = blockIdx.x; i64 ci = (i64)row[10]; int k = kls[ci]; __shared__ float sh[32]; if (a >= k) return; const float* bc = bcm + ci * Kc * Kc + (i64)a * Kc; const int* cn = cnt + ci * Kc; float2 ga = g2[a]; float sA = 0, sAA = 0, sAB = 0;
    if (cn[a] > 0) for (int b = threadIdx.x; b < k; b += blockDim.x) if (b > a && cn[b] > 0) { float d0 = ga.x - g2[b].x, d1 = ga.y - g2[b].y, A = sqrtf(sqrtf(d0 * d0 + d1 * d1 + 1e-8f)); sA += A; sAA += A * A; sAB += A * bc[b]; }
    sA = bsumf(sA, sh); __syncthreads(); sAA = bsumf(sAA, sh); __syncthreads(); sAB = bsumf(sAB, sh); if (!threadIdx.x) { atomicAdd(sums, sA); atomicAdd(sums + 1, sAA); atomicAdd(sums + 2, sAB); }
}
K cgrad(const float* row, const float2* g2, const int* cnt, const float* bcm, const int* kls, const float* npv, const float* nbv, const float* sums, float2* tab, int Kc) {
    int a = blockIdx.x; i64 ci = (i64)row[10]; int k = kls[ci]; __shared__ float sh[32]; if (a >= k) return; const float* bc = bcm + ci * Kc * Kc + (i64)a * Kc; const int* cn = cnt + ci * Kc; int ca = cn[a]; float P = npv[ci], nb = nbv[ci], mA = sums[0] / P;
    float na = sqrtf(fmaxf(sums[1] - P * mA * mA, 0.0f)) + 1e-12f, r = sums[2] / (na * nb); float2 ga = g2[a]; float a0 = 0, a1 = 0;
    if (ca > 0) for (int b = threadIdx.x; b < k; b += blockDim.x) if (b != a && cn[b] > 0) { float d0 = ga.x - g2[b].x, d1 = ga.y - g2[b].y, rs = sqrtf(d0 * d0 + d1 * d1 + 1e-8f), A = sqrtf(rs), gd = -fdiv(fdiv(bc[b], nb) - fdiv(r * (A - mA), na), na), f = fdiv(gd * 0.5f, rs * A); a0 += f * d0; a1 += f * d1; }
    float inv = row[6] / (float)max(ca, 1); a0 = bsumf(a0, sh); __syncthreads(); a1 = bsumf(a1, sh); if (!threadIdx.x) tab[a] = make_float2(a0 * inv, a1 * inv);
}
DEV float sgn(float v) { return v > 0 ? 1.0f : v < 0 ? -1.0f : 0.0f; }
// _sp3loop._step
template <bool GRID, bool LMC, bool CL> DEV void step_(float2* y, float2* upd, float2* gains, const float2* att, const float* src, const float* prm, const float* Zp, const float2* gl, const float2* gc, const float* cnt,
        const i64* asg, const float* row, const int* lab, const float2* tab, double* ysum, int n, int kc, float G, int N) {
    __shared__ double sh[32]; int i = blockIdx.x * blockDim.x + threadIdx.x; float s0_ = 0, s1_ = 0, s2_ = 0;
    if (i < n) {
        float Z = fmaxf(Zp[0], 1e-12f), exag = row[0], lam = row[1], mix = row[2], lr = row[3], mom = row[4], far = row[7]; float2 p = y[i], at = att[i]; float w2 = 0, v0 = 0, v1 = 0;
        if (GRID) { int c0, c1; float t0, t1, wx[3], wy[3]; cell_(p.x, p.y, prm, G, c0, c1, t0, t1); lag3(t0, wx); lag3(t1, wy); int base = (c0 - 1) * N + c1 - 1, NN = N * N;
            for (int a = 0; a < 3; a++) for (int c = 0; c < 3; c++) { float w = wx[a] * wy[c]; int k = base + a * N + c; w2 += w * src[k]; v0 += w * src[NN + k]; v1 += w * src[2 * NN + k]; } }
        else { w2 = src[n + i]; v0 = src[2 * n + i]; v1 = src[3 * n + i]; }
        float g0 = 4.0f * (exag * at.x - fdiv(p.x * w2 - v0, Z)), g1 = 4.0f * (exag * at.y - fdiv(p.y * w2 - v1, Z)), bulk = fminf(fmaxf((4.0f - sqrtf((p.x * p.x + p.y * p.y) * far)) / 1.5f, 0.0f), 1.0f);
        if (LMC) { i64 gi = (i64)row[11], a = asg[gi * n + i]; float c = cnt[gi * kc + a], mi = mix * bulk; float2 l = gl[i], u = gc[a]; g0 += lam * ((1.0f - mi) * l.x + fdiv(mi * u.x, c)); g1 += lam * ((1.0f - mi) * l.y + fdiv(mi * u.y, c)); }
        if (CL) { float2 t = tab[lab[(i64)row[10] * n + i]]; g0 += bulk * t.x; g1 += bulk * t.y; }
        float2 u = upd[i], k = gains[i]; k.x = fmaxf(sgn(g0) == sgn(u.x) ? k.x * 0.8f : k.x + 0.2f, 0.01f); k.y = fmaxf(sgn(g1) == sgn(u.y) ? k.y * 0.8f : k.y + 0.2f, 0.01f);
        u.x = mom * u.x - lr * k.x * g0; u.y = mom * u.y - lr * k.y * g1; float nr = sqrtf(u.x * u.x + u.y * u.y), sc = nr > 5.0f ? fdiv(5.0f, fmaxf(nr, 1e-12f)) : 1.0f; u.x *= sc; u.y *= sc; p.x += u.x; p.y += u.y;
        gains[i] = k; upd[i] = u; y[i] = p; s0_ = p.x; s1_ = p.y; s2_ = p.x * p.x + p.y * p.y;
    }
    double v = bsumd(s0_, sh); if (!threadIdx.x) atomicAdd(ysum, v); __syncthreads(); v = bsumd(s1_, sh); if (!threadIdx.x) atomicAdd(ysum + 1, v); __syncthreads(); v = bsumd(s2_, sh); if (!threadIdx.x) atomicAdd(ysum + 2, v);
}
#define SK(nm, A_, B_, C_) K nm(float2* y, float2* upd, float2* gains, const float2* att, const float* src, const float* prm, const float* Zp, const float2* gl, const float2* gc, const float* cnt, const i64* asg, const float* row, \
  const int* lab, const float2* tab, double* ysum, int n, int kc, float G, int N) { step_<A_, B_, C_>(y, upd, gains, att, src, prm, Zp, gl, gc, cnt, asg, row, lab, tab, ysum, n, kc, G, N); }
SK(step000, 0, 0, 0) SK(step010, 0, 1, 0) SK(step011, 0, 1, 1) SK(step100, 1, 0, 0) SK(step110, 1, 1, 0) SK(step111, 1, 1, 1)
// _sp3loop._post
template <bool EX, bool LMC> DEV void post_(float2* y, float* y4, float2* yp, const double* ysum, const float* T, i64* it, float* row, float2* gl, float2* gc, double* sums, float* Zp, int n, float nf_, int kc) {
    const int W = 16; double nf = nf_; int i = blockIdx.x * blockDim.x + threadIdx.x; double m0 = ysum[0] / nf, m1 = ysum[1] / nf;
    if (i < n) { float2 p = y[i]; p.x -= (float)m0; p.y -= (float)m1; y[i] = p; *(float2*)(y4 + 4 * i) = p; if (EX) yp[i] = p; if (LMC) gl[i] = make_float2(0, 0); }
    if (LMC && i < kc) gc[i] = make_float2(0, 0);
    if (blockIdx.x == 0) { __shared__ i64 t; if (!threadIdx.x) { t = it[0] + 1; it[0] = t; Zp[0] = 0; sums[0] = sums[2] = sums[4] = 0; } __syncthreads();
        int c = threadIdx.x; if (c < W) { float yy = fmaxf((float)(ysum[2] - nf * (m0 * m0 + m1 * m1)), 1e-12f); row[c] = (c == 7 && T[t * W + 12] > 0) ? (float)nf / yy : T[t * W + c]; } }
}
#define OK(nm, E_, L_) K nm(float2* y, float* y4, float2* yp, const double* ys, const float* T, i64* it, float* row, float2* gl, float2* gc, double* s, float* Zp, int n, float nf, int kc) { post_<E_, L_>(y, y4, yp, ys, T, it, row, gl, gc, s, Zp, n, nf, kc); }
OK(post00, 0, 0) OK(post01, 0, 1) OK(post10, 1, 0) OK(post11, 1, 1)
// _gpu_kernels._intact_kernel followed by h = clip((c - lo) / (hi - lo), 0, 1) -> y4[:, 3]; the edge weights are read from the packed words
K intact(const i64* rowptr, const float* p, const u32* ep, u32 mc, const float2* y, float* y4, float inv_r2, float lo, float hi) {       // the neighbour is in the low bits of the packed edge (mask mc)
    int i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), ln = threadIdx.x & 31; i64 e = rowptr[i + 1]; float2 yi = y[i]; float a = 0, b = 0;
    for (i64 s = rowptr[i] + ln; s < e; s += 32) { float2 yj = y[ep[s] & mc]; float pj = p[s], d0 = yi.x - yj.x, d1 = yi.y - yj.y; a += fdiv(pj, 1.0f + (d0 * d0 + d1 * d1) * inv_r2); b += pj; }
    for (int o = 16; o; o >>= 1) { a += __shfl_xor_sync(~0u, a, o); b += __shfl_xor_sync(~0u, b, o); }
    if (!ln) y4[4 * i + 3] = fminf(fmaxf((a / fmaxf(b, 1e-30f) - lo) / (hi - lo), 0.0f), 1.0f);
}
// reductions leave one partial result per warp in host memory (pinned); the host finishes them
#define WARP_ID (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5))
#define STRIDED(i, n) for (i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += (i64)gridDim.x * blockDim.x)
K minmax2(const float2* y, float4* out, int n) {
    float4 v = {INFINITY, INFINITY, INFINITY, INFINITY}; STRIDED(i, n) { float2 p = y[i]; v.x = fminf(v.x, p.x); v.y = fminf(v.y, p.y); v.z = fminf(v.z, -p.x); v.w = fminf(v.w, -p.y); }
    for (int o = 16; o; o >>= 1) { v.x = fminf(v.x, __shfl_xor_sync(~0u, v.x, o)); v.y = fminf(v.y, __shfl_xor_sync(~0u, v.y, o)); v.z = fminf(v.z, __shfl_xor_sync(~0u, v.z, o)); v.w = fminf(v.w, __shfl_xor_sync(~0u, v.w, o)); }
    if (!(threadIdx.x & 31)) out[WARP_ID] = v;
}
DEV void wsum(double v, double* out) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); if (!(threadIdx.x & 31)) *out = v; }
K summax(const float* p, double* out, i64 n) {      // out [warps, 2]: sum, max
    double s = 0; float m = 0; STRIDED(i, n) { s += p[i]; m = fmaxf(m, p[i]); }
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o)); wsum(s, out + 2 * WARP_ID); if (!(threadIdx.x & 31)) out[2 * WARP_ID + 1] = m;
}
K sumxy(const float2* y, double* out, int n) { double a = 0, b = 0; STRIDED(i, n) { a += y[i].x; b += y[i].y; } wsum(a, out + 2 * WARP_ID); wsum(b, out + 2 * WARP_ID + 1); }
K rad2(const float2* y, float* out, float mx, float my, int n) { STRIDED(i, n) { float a = y[i].x - mx, b = y[i].y - my; out[i] = a * a + b * b; } }
// _sp3k.pack_edges, in float64 as there; P = ew / sum
K pack(const float* ew, const int* col, float* P, u32* ep, i64 ne, float norm, float sc, int CB) {      // P may be ew and ep col: every edge on its own

    const i64 Q = 1ll << (32 - CB); STRIDED(i, ne) { float p = ew[i] / norm; P[i] = p; i64 q = (i64)rint(-log2((double)p / (double)sc) * ((double)Q / 24.0)); q = q < 0 ? 0 : q > Q - 1 ? Q - 1 : q; ep[i] = (u32)(q << CB) | (u32)col[i]; }
}
K inity4(float* y4, const float* g, int n) { STRIDED(i, n) { y4[4 * i + 2] = g ? g[i] : 1.0f; y4[4 * i + 3] = 1.0f; } }
K puty(const float2* y, float* y4, float2* yp, int n) { STRIDED(i, n) { *(float2*)(y4 + 4 * i) = y[i]; if (yp) yp[i] = y[i]; } }
// order statistics of positive floats: a histogram of the upper, then of the lower 16 bits
K hist16(const float* v, u32* h, i64 n, int lower, u32 pre) { STRIDED(i, n) { u32 b = __float_as_uint(v[i]); if (!lower) atomicAdd(h + (b >> 16), 1u); else if ((b >> 16) == pre) atomicAdd(h + (b & 65535u), 1u); } }
// _gpu_lmc.rank_lut without the sort: h[j] = number of values in (grid[j - 1], grid[j]]
K lutcnt(const float* B, i64 nb, const float* grid, int NL, float lo, float inv, u32* h) {
    STRIDED(i, nb) { float v = B[i]; int j = (int)((v - lo) * inv); j = j < 0 ? 0 : j > NL ? NL : j; while (j > 0 && grid[j - 1] >= v) j--; while (j < NL && grid[j] < v) j++; if (j < NL) atomicAdd(h + j, 1u); }
}
K lutapply(const float* A, float* B, i64 nb, const float* lut, int NL, float lo, float inv, double* out) {
    double s[5] = {0, 0, 0, 0, 0}; STRIDED(i, nb) { float u = fminf(fmaxf((B[i] - lo) * inv, 0.0f), (float)(NL - 1 - 1e-3)); int j = (int)u; float f = u - (float)j, b = lut[j] + f * (lut[j + 1] - lut[j]), a = A[i]; B[i] = b; s[0] += a; s[1] += b; s[2] += (double)a * a; s[3] += (double)b * b; s[4] += (double)a * b; }
    for (int c = 0; c < 5; c++) wsum(s[c], out + 5 * WARP_ID + c);
}
// _gpu._teleport: group sums, squared radii, shifts
K gsum(const i64* a, const float* x, const float* mu, int D, const float2* y, int n, float* cx, float* cy, float* cnt) { STRIDED(i, n) { i64 g = a[i]; atomicAdd(cnt + g, 1.0f); atomicAdd(cy + 2 * g, y[i].x); atomicAdd(cy + 2 * g + 1, y[i].y); for (int d = 0; d < D; d++) atomicAdd(cx + g * D + d, x[i * D + d] - mu[d]); } }
K grad2(const i64* a, const float2* y, int n, const float2* cy, float* r) { STRIDED(i, n) { i64 g = a[i]; float u = y[i].x - cy[g].x, v = y[i].y - cy[g].y; atomicAdd(r + g, u * u + v * v); } }
K gshift(const i64* a, float2* y, float2* upd, int n, const float* sh) { STRIDED(i, n) { const float* s = sh + 3 * a[i]; y[i].x += s[0]; y[i].y += s[1]; upd[i].x *= s[2]; upd[i].y *= s[2]; } }

// ------------------------------------------------------------------------------------------------------------------ exact neighbours of the data
// Two half precision products on the tensor cores (PTX mma, documented in the PTX ISA), neither written to memory: the first keeps the maxima of blocks of b
// consecutive points per query (the kc-th largest of them, T, is a lower bound of the kc-th largest entry), the second lists the points at or above T. The
// list holds every candidate the reference re-ranks (its k + 16 best); its exact float32 distances are sorted as there.
#include <cuda_fp16.h>
K colsum(const float* x, double* out, int n, int D) { int r = (n + gridDim.x - 1) / gridDim.x; for (int d = threadIdx.x; d < D; d += blockDim.x) { double s = 0; for (int i = blockIdx.x * r; i < min(n, (int)(blockIdx.x + 1) * r); i++) s += x[(i64)i * D + d]; out[blockIdx.x * D + d] = s; } }
K kscale(const float* xp, float* xf, float* hs, int n, int DP, float scale, const u32* ord) {
    int i = WARP_ID; if (i >= n) return; const i64 o_ = ord ? ord[i] : i; float s = 0; for (int d = threadIdx.x & 31; d < DP; d += 32) { float v = xp[o_ * DP + d] / scale; xf[(i64)i * DP + d] = v; s += v * v; }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o); if (!(threadIdx.x & 31)) hs[i] = 0.5f * s;
}
K kprep(const float* x, const float* mu, float* xp, float* nrm2, int n, int D, int DP) {
    int i = WARP_ID; if (i >= n) return; float s = 0; for (int d = threadIdx.x & 31; d < DP; d += 32) { float v = d < D ? x[(i64)i * D + d] - mu[d] : 0.0f; xp[(i64)i * DP + d] = v; s += v * v; }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o); if (!(threadIdx.x & 31)) nrm2[i] = s;
}
K khalf(const float* xp, half* xh, float* hs, int n, int DP, float scale, const u32* ord) {      // row i: point ord[i]
    int i = WARP_ID; if (i >= n) return; const i64 o_ = ord ? ord[i] : i; float s = 0; for (int d = threadIdx.x & 31; d < DP; d += 32) { half h = __float2half(xp[o_ * DP + d] / scale); xh[(i64)i * DP + d] = h; float v = __half2float(h); s += v * v; }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o); if (!(threadIdx.x & 31)) hs[i] = 0.5f * s;
}
// one warp: queries r0 .. r0 + 15 against points j0 .. j0 + 8 NF - 1; c[f] = this lane's four entries of fragment f: rows g, g + 8 (g = lane / 4), columns 8 f + 2 (lane % 4) + 0, 1
template <int NF> DEV void prod_(const half* xh, int n, int DP, int r0, int j0, float c[NF][4], u32 mask = ~0u) {
    int g = (threadIdx.x & 31) >> 2, q = threadIdx.x & 3; for (int f = 0; f < NF; f++) c[f][0] = c[f][1] = c[f][2] = c[f][3] = 0; const u32* X = (const u32*)xh; const int W = DP / 2;
    int ra = min(r0 + g, n - 1), rb = min(r0 + g + 8, n - 1);
#if __CUDA_ARCH__ >= 800
    for (int k = 0; k < W; k += 8) {
        const uint2 A0 = *(const uint2*)(X + (i64)ra * W + k + 2 * q), A1 = *(const uint2*)(X + (i64)rb * W + k + 2 * q); u32 a0 = A0.x, a1 = A1.x, a2 = A0.y, a3 = A1.y;       // the 16 columns in another order, the same for both factors: one 8-byte load per lane
        for (int f = 0; f < NF; f++) { if (!(mask >> f & 1)) continue; i64 j = min(j0 + 8 * f + g, n - 1); const uint2 B0 = *(const uint2*)(X + j * W + k + 2 * q); u32 b0 = B0.x, b1 = B0.y; float* z = c[f];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                : "=f"(z[0]), "=f"(z[1]), "=f"(z[2]), "=f"(z[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(z[0]), "f"(z[1]), "f"(z[2]), "f"(z[3])); }
    }
#else       // Turing: the same sums with ordinary instructions
    for (int k = 0; k < DP; k++) { float a = __half2float(xh[(i64)ra * DP + k]), b = __half2float(xh[(i64)rb * DP + k]);
        for (int f = 0; f < NF; f++) for (int e = 0; e < 2; e++) { float v = __half2float(xh[(i64)min(j0 + 8 * f + 2 * q + e, n - 1) * DP + k]); c[f][e] += a * v; c[f][2 + e] += b * v; } }
#endif
}
// TALL: the warps of a block take 16 queries each against the same 64 points (which then come out of the L1 cache); otherwise the same 16 queries against 64 points each
#define HCLAMP(u) __float2half(fmaxf(fminf(u, 65504.0f), u == -INFINITY ? u : -65504.0f))
// the same products in float32 on ordinary cores: data whose spread half precision cannot hold (a few points very far out)
template <int NF> DEV void prod_(const float* xf, int n, int DP, int r0, int j0, float c[NF][4], u32 mask = ~0u) {
    int g = (threadIdx.x & 31) >> 2, q = threadIdx.x & 3; for (int f = 0; f < NF; f++) c[f][0] = c[f][1] = c[f][2] = c[f][3] = 0; const float *a = xf + (i64)min(r0 + g, n - 1) * DP, *b = xf + (i64)min(r0 + g + 8, n - 1) * DP;
    for (int k = 0; k < DP; k += 4) { float4 u = *(const float4*)(a + k), v = *(const float4*)(b + k); for (int f = 0; f < NF; f++) if (mask >> f & 1) for (int e = 0; e < 2; e++) { float4 z = *(const float4*)(xf + (i64)min(j0 + 8 * f + 2 * q + e, n - 1) * DP + k); c[f][e] += u.x * z.x + u.y * z.y + u.z * z.z + u.w * z.w; c[f][2 + e] += v.x * z.x + v.y * z.y + v.z * z.z + v.w * z.w; } }
}
template <int B, bool TALL = false, class T_ = half> DEV void kmax_(const T_* xh, const float* hs, half* M, int n, int DP, int row0, int m, int NB) {
    const int NF = 8; int w = threadIdx.x >> 5, q = threadIdx.x & 3, g = (threadIdx.x & 31) >> 2, W_ = blockDim.x >> 5, r = TALL ? (blockIdx.y * W_ + w) * 16 : blockIdx.y * 16, j0 = (TALL ? blockIdx.x : blockIdx.x * W_ + w) * 8 * NF; if (j0 >= n || r >= m) return; float c[NF][4];
    prod_<NF>(xh, n, DP, row0 + r, j0, c);
    if (B == 8 && j0 + 8 * NF <= n && r + 16 <= m && (row0 + r + 16 <= j0 || row0 + r >= j0 + 8 * NF)) {      // inner tile: the maxima of both rows as a pair of halves; a tournament with 3 exchanges for 4 fragments, lane q ends with fragment 4 h + q
        u32 v[NF]; for (int f = 0; f < NF; f++) { const float2 h = *(const float2*)(hs + j0 + 8 * f + 2 * q); float u = fmaxf(c[f][0] - h.x, c[f][1] - h.y), z = fmaxf(c[f][2] - h.x, c[f][3] - h.y); half2 o = __halves2half2(HCLAMP(u), HCLAMP(z)); v[f] = *(u32*)&o; }
        auto mx = [](u32 a_, u32 b_) { half2 o = __hmax2(*(half2*)&a_, *(half2*)&b_); return *(u32*)&o; }; const int o0 = q & 1, o1 = q >> 1;
        for (int h = 0; h < NF; h += 4) { u32 a_ = mx(o0 ? v[h + 1] : v[h], __shfl_xor_sync(~0u, o0 ? v[h] : v[h + 1], 1)), b_ = mx(o0 ? v[h + 3] : v[h + 2], __shfl_xor_sync(~0u, o0 ? v[h + 2] : v[h + 3], 1)), z = mx(o1 ? b_ : a_, __shfl_xor_sync(~0u, o1 ? a_ : b_, 2)); half2 t = *(half2*)&z;
            M[(i64)(r + g) * NB + j0 / 8 + h + q] = __low2half(t); M[(i64)(r + g + 8) * NB + j0 / 8 + h + q] = __high2half(t); }
        return; }
    for (int f = 0; f < NF; f++) { int j = j0 + 8 * f + 2 * q;
        for (int s = 0; s < 2; s++) { int i = r + g + 8 * s; float u = -INFINITY; for (int e = 0; e < 2; e++) if (j + e < n && j + e != row0 + i) u = fmaxf(u, c[f][2 * s + e] - hs[j + e]);
            if (B == 2) { if (i < m && j < n) M[(i64)i * NB + j / 2] = HCLAMP(u); }
            else { u = fmaxf(u, __shfl_xor_sync(~0u, u, 1)); u = fmaxf(u, __shfl_xor_sync(~0u, u, 2)); if (q == (f & 3) && i < m && j0 + 8 * f < n) M[(i64)i * NB + j0 / 8 + f] = HCLAMP(u); } } }
}
K kmax2(const half* xh, const float* hs, half* M, int n, int DP, int row0, int m, int NB) { kmax_<2>(xh, hs, M, n, DP, row0, m, NB); }
K kmax8(const half* xh, const float* hs, half* M, int n, int DP, int row0, int m, int NB) { kmax_<8>(xh, hs, M, n, DP, row0, m, NB); }
K kmax8t(const half* xh, const float* hs, half* M, int n, int DP, int row0, int m, int NB) { kmax_<8, true>(xh, hs, M, n, DP, row0, m, NB); }
K kmaxf2(const float* xh, const float* hs, half* M, int n, int DP, int row0, int m, int NB) { kmax_<2, true, float>(xh, hs, M, n, DP, row0, m, NB); }
K kmaxf8(const float* xh, const float* hs, half* M, int n, int DP, int row0, int m, int NB) { kmax_<8, true, float>(xh, hs, M, n, DP, row0, m, NB); }
DEV u32 okey(half h) { u32 b = __half_as_ushort(h); return b & 0x8000u ? (~b & 0xFFFFu) : (b | 0x8000u); }
K kthr(const half* M, float* T, int* cnt, int m, int NB, int kc) {      // T[i] = the kc-th largest of row i, less two steps of the half format (rounding of the maxima); -inf when there are fewer
    int i = blockIdx.x; __shared__ int h[256]; if (i >= m) return; const half* r = M + (i64)i * NB; u32 hi = 0, key = 0; int need = kc;
    for (int p = 0; p < 2; p++) {
        for (int b = threadIdx.x; b < 256; b += blockDim.x) h[b] = 0; __syncthreads();
        for (int b = threadIdx.x; b < NB; b += blockDim.x) { u32 k = okey(r[b]); if (!p) atomicAdd(h + (k >> 8), 1); else if ((k >> 8) == hi) atomicAdd(h + (k & 255), 1); }
        __syncthreads(); int b = 255, s = 0; while (b >= 0 && s + h[b] < need) s += h[b--]; if (b < 0) { key = 0; break; } if (!p) { hi = b; need -= s; } else key = (hi << 8) | b; __syncthreads();
    }
    if (!threadIdx.x) { float t = -INFINITY; if (key > 0x0402u) { key -= 2; t = __half2float(__ushort_as_half((unsigned short)(key & 0x8000u ? key & 0x7FFFu : ~key & 0xFFFFu))); } T[i] = t; cnt[i] = 0; }
}
template <bool TALL, class T_> DEV void klist_(const T_* xh, const float* hs, const float* T, int* cnt, int* L, int n, int DP, int row0, int m, int CAP, const half* M, int NB, const u32* ord) {
    const int NF = 8; int w = threadIdx.x >> 5, q = threadIdx.x & 3, g = (threadIdx.x & 31) >> 2, W_ = blockDim.x >> 5, r = TALL ? (blockIdx.y * W_ + w) * 16 : blockIdx.y * 16, j0 = (TALL ? blockIdx.x : blockIdx.x * W_ + w) * 8 * NF; if (j0 >= n || r >= m) return; float c[NF][4];
    int ia = r + g; float t[2] = {ia < m ? T[ia] : INFINITY, ia + 8 < m ? T[ia + 8] : INFINITY}; u32 mask = 0;
    if ((i64)NB * 8 >= (i64)n + 8) mask = ~0u; else {       // blocks of 8: only the fragments with a maximum at or above one of the 16 thresholds (a half; rounding to half keeps the order, so nothing is missed)
        for (int s = 0; s < 2; s++) for (int f = q; f < NF; f += 4) { int i = ia + 8 * s; if (i < m && j0 / 8 + f < NB && __half2float(M[(i64)i * NB + j0 / 8 + f]) >= t[s]) mask |= 1u << f; }
        for (int o = 16; o; o >>= 1) mask |= __shfl_xor_sync(~0u, mask, o); if (!mask) return; }
    prod_<NF>(xh, n, DP, row0 + r, j0, c, mask);
    for (int f = 0; f < NF; f++) if (mask >> f & 1) for (int s = 0; s < 2; s++) for (int e = 0; e < 2; e++) { int j = j0 + 8 * f + 2 * q + e, i = ia + 8 * s; if (i < m && j < n && j != row0 + i && c[f][2 * s + e] - hs[j] >= t[s]) { int p = atomicAdd(cnt + i, 1); if (p < CAP) L[(i64)i * CAP + p] = ord ? (int)ord[j] : j; } }
}
K klist(const half* xh, const float* hs, const float* T, int* cnt, int* L, int n, int DP, int row0, int m, int CAP, const half* M, int NB, const u32* ord) { klist_<false, half>(xh, hs, T, cnt, L, n, DP, row0, m, CAP, M, NB, ord); }
K klistt(const half* xh, const float* hs, const float* T, int* cnt, int* L, int n, int DP, int row0, int m, int CAP, const half* M, int NB, const u32* ord) { klist_<true, half>(xh, hs, T, cnt, L, n, DP, row0, m, CAP, M, NB, ord); }
K klistf(const float* xh, const float* hs, const float* T, int* cnt, int* L, int n, int DP, int row0, int m, int CAP, const half* M, int NB, const u32* ord) { klist_<true, float>(xh, hs, T, cnt, L, n, DP, row0, m, CAP, M, NB, ord); }
DEV bool kless(float a, int i, float b, int j) { return a < b || (a == b && i < j); }
DEV void bsort(float* d, int* id, int P) {       // bitonic; ties by index
    for (int k = 2; k <= P; k <<= 1) for (int s = k >> 1; s; s >>= 1) {
        for (int t = threadIdx.x; t < P / 2; t += blockDim.x) { int a = (t & ~(s - 1)) * 2 + (t & (s - 1)), b = (s == k >> 1) ? (a ^ (k - 1)) : a + s; float da = d[a], db = d[b]; int ia = id[a], ib = id[b]; if (kless(db, ib, da, ia)) { d[a] = db; d[b] = da; id[a] = ib; id[b] = ia; } }
        __syncthreads(); }
}
DEV float xdist(const float* a, const float* b, int DP) { float s = 0; for (int d = 0; d < DP; d += 4) { float4 u = *(const float4*)(a + d), v = *(const float4*)(b + d); float e = u.x - v.x, f = u.y - v.y, g = u.z - v.z, h = u.w - v.w; s += e * e + f * f + g * g + h * h; } return s; }
K krank(const float* xp, const int* L, const int* cnt, int* idx, float* dist, int DP, int row0, int m, int CAP, int k, const u32* ord, int kd, int ki) {      // kept: the first kd distances, the first ki indices

    const int MX = 2048; __shared__ float d[MX]; __shared__ int id[MX]; int i = blockIdx.x; if (i >= m) return; int c = cnt[i]; if (c > CAP || c < k) return;
    int P = 1; while (P < c) P <<= 1; const i64 me = ord ? ord[row0 + i] : row0 + i; const float* q = xp + me * DP;
    for (int t = threadIdx.x; t < P; t += blockDim.x) { if (t < c) { int j = L[(i64)i * CAP + t]; id[t] = j; d[t] = xdist(q, xp + (i64)j * DP, DP); } else { id[t] = 0x7FFFFFFF; d[t] = INFINITY; } }
    __syncthreads(); bsort(d, id, P); for (int t = threadIdx.x; t < k; t += blockDim.x) { if (t < ki) idx[me * ki + t] = id[t]; if (t < kd) dist[me * kd + t] = sqrtf(d[t]); }
}
K kbrute(const float* xp, const int* rows, int nr, int* idx, float* dist, int n, int DP, int k, int kd, int ki) {     // rows whose list overflowed (many points at one distance): exact float32 distances to all points
    const int MX = 2048; __shared__ float d[MX]; __shared__ int id[MX]; if (blockIdx.x >= nr) return; int i = rows[blockIdx.x]; const float* q = xp + (i64)i * DP; int have = 0;
    for (int j0 = 0; j0 < n; j0 += MX - k) { for (int t = threadIdx.x; t < MX; t += blockDim.x) if (t >= have) { int j = j0 + t - k; if (have == 0 && t < k) j = -1; bool ok = j >= 0 && j < n && j != i; id[t] = ok ? j : 0x7FFFFFFF; d[t] = ok ? xdist(q, xp + (i64)j * DP, DP) : INFINITY; }
        have = k; __syncthreads(); bsort(d, id, MX); }
    for (int t = threadIdx.x; t < k; t += blockDim.x) { if (t < ki) idx[(i64)i * ki + t] = id[t]; if (t < kd) dist[(i64)i * kd + t] = sqrtf(d[t]); }
}
#include "prims.cuh"
#include "setup.cuh"
#include "rank.cuh"
#include "polish.cuh"
#include "eig.cuh"
#include "tf.cuh"
#include "loop3.cuh"
#include "tf3.cuh"
