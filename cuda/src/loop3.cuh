// The main loop for 3-D maps. The map is one float4 per point (x, y, z, 0). The reference: _gpu._loop, _gpu_kernels.FFTRepulsionQuad3D / ExactRepulsion3D, _gpu_lmc, _gpu_cluster with DIM = 3.
DEV float wsumf(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); return v; }
// ---- attraction: one warp per point, a lane takes four edges at a time (attr_ of the 2-D loop without the long-range pull)
K attr3(const i64* rowptr, const u32* ep, const float4* y4, float3* out, float sc, int CB) {
    int i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), ln = threadIdx.x & 31; i64 s0 = rowptr[i], e0 = rowptr[i + 1]; float4 yi = y4[i]; float a0 = 0, a1 = 0, a2 = 0; const float st = 24.0f / (float)(1u << (32 - CB)); const u32 mc = (1u << CB) - 1;
    for (i64 s = (s0 & ~3ll) + ln * 4; s < e0; s += 128) {
        uint4 q = *(const uint4*)(ep + s); u32 e[4] = {q.x, q.y, q.z, q.w};
        for (int c = 0; c < 4; c++) { if (s + c < s0 || s + c >= e0) continue; float4 yj = y4[e[c] & mc]; float pj = sc * exp2f(-st * (float)(e[c] >> CB)), d0 = yi.x - yj.x, d1 = yi.y - yj.y, d2 = yi.z - yj.z, f = fdiv(pj, 1.0f + d0 * d0 + d1 * d1 + d2 * d2); a0 += f * d0; a1 += f * d1; a2 += f * d2; }
    }
    a0 = wsumf(a0); a1 = wsumf(a1); a2 = wsumf(a2); if (!ln) out[i] = make_float3(a0, a1, a2);
}
// ---- repulsion over all pairs: a thread is a point, the others pass through shared memory 256 at a time. out: sum over j of k^2 (y_i - y_j); entries from n to np are far away
K exact3(const float4* yp, float4* out, float* Zp, int n, int np) {
    const int TJ = 256; __shared__ float4 sj[TJ]; __shared__ float sh[32]; int t = threadIdx.x, i = blockIdx.x * blockDim.x + t; float4 p = i < np ? yp[i] : make_float4(0, 0, 0, 0); float z = 0, a = 0, b = 0, c = 0;
    for (int j0 = 0; j0 < np; j0 += TJ) {
        for (int e = t; e < TJ; e += blockDim.x) sj[e] = yp[j0 + e]; __syncthreads(); float z_ = 0;
#pragma unroll 8
        for (int e = 0; e < TJ; e++) { float4 q = sj[e]; float d0 = p.x - q.x, d1 = p.y - q.y, d2 = p.z - q.z, r = rsqrtf(d0 * d0 + (d1 * d1 + (d2 * d2 + 1.0f))), k = r * r, k2 = k * k; z_ += k; a += k2 * d0; b += k2 * d1; c += k2 * d2; }
        z += z_; __syncthreads();
    }
    if (i < n) { z -= 1.0f; out[i] = make_float4(a, b, c, z); } else z = 0; z = bsumf(z, sh); if (!t) atomicAdd(Zp, z);
}
// ---- the grid: node spacing h, M = N / 2 nodes per axis hold points, N with the padding (never stored: the transforms add it)
struct Pl3 { float l0, l1, l2, inv, G, r0sq, idr; int M; float ks[27]; };
DEV void cell3_(const float4& p, const Pl3& P, int* c, float* t) {        // centre node, offset from it; a point outside the box counts as one on its border
    float g[3] = {(p.x - P.l0) * P.inv, (p.y - P.l1) * P.inv, (p.z - P.l2) * P.inv}; for (int d = 0; d < 3; d++) { float a = fminf(fmaxf(floorf(g[d] + 0.5f), 1.0f), P.G - 2.0f); c[d] = (int)a; t[d] = fminf(fmaxf(g[d] - a, -0.5f), 0.5f); }
}
// points by cell (cell = nearest node): count, running sum, place. The counts are back at zero after the placing
K c3count(const float4* y, u32* cnt, int n, Pl3 P) { STRIDED(i, n) { int c[3]; float t[3]; cell3_(y[i], P, c, t); atomicAdd(cnt + (c[0] * P.M + c[1]) * P.M + c[2], 1u); } }
K scan3a(const u32* a, u32* s, int m) { __shared__ u32 sh[32]; u32 v = 0; int b = blockIdx.x * 4096, e = min(b + 4096, m); for (int i = b + threadIdx.x; i < e; i += blockDim.x) v += a[i]; for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); if (!(threadIdx.x & 31)) sh[threadIdx.x >> 5] = v; __syncthreads(); if (!threadIdx.x) { v = 0; for (int i = 0; i < (int)(blockDim.x >> 5); i++) v += sh[i]; s[blockIdx.x] = v; } }
K scan3b(const u32* a, const u32* s, u32* out, int m) {
    typedef cub::BlockScan<u32, 256> Sc; __shared__ typename Sc::TempStorage ts; const int IT = 16; int b = blockIdx.x * 4096; u32 x[IT]; for (int e = 0; e < IT; e++) { int p = b + threadIdx.x * IT + e; x[e] = p < m ? a[p] : 0; } Sc(ts).ExclusiveSum(x, x); u32 q = s[blockIdx.x]; for (int e = 0; e < IT; e++) { int p = b + threadIdx.x * IT + e; if (p < m) out[p] = q + x[e]; }
}
K c3place(const float4* y, u32* cnt, const u32* start, float4* ys, int n, Pl3 P) { STRIDED(i, n) { int c[3]; float t[3]; float4 p = y[i]; cell3_(p, P, c, t); int q = (c[0] * P.M + c[1]) * P.M + c[2]; u32 at = start[q] + atomicSub(cnt + q, 1u) - 1u; p.w = __int_as_float((int)i); ys[at] = p; } }
// points (in cell order) -> grid [M, M, M]; Zp -= the self terms. Points of a warp that share a cell are added up first
K spread3(const float4* ys, float* grid, float* Zp, int n, Pl3 P) {
    __shared__ float sh[32]; int i = blockIdx.x * blockDim.x + threadIdx.x, M = P.M, base = -1; float s = 0, w[3][3]; bool on = i < n; for (int d = 0; d < 3; d++) for (int a = 0; a < 3; a++) w[d][a] = 0;
    if (on) { int c[3]; float t[3], S[3][3]; cell3_(ys[i], P, c, t); base = ((c[0] - 1) * M + c[1] - 1) * M + c[2] - 1; for (int d = 0; d < 3; d++) { lag3(t[d], w[d]); float *u = w[d]; S[d][0] = u[0] * u[0] + u[1] * u[1] + u[2] * u[2]; S[d][1] = 2.0f * (u[0] * u[1] + u[1] * u[2]); S[d][2] = 2.0f * u[0] * u[2]; }
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) { float v = S[0][a] * S[1][b]; for (int c_ = 0; c_ < 3; c_++) s += v * S[2][c_] * P.ks[9 * a + 3 * b + c_]; } }
    int ln = threadIdx.x & 31; u32 left = __ballot_sync(~0u, true), same = 0; while (left) { int l = __ffs(left) - 1, b = __shfl_sync(~0u, base, l); u32 m = __ballot_sync(~0u, base == b); if (base == b) same = m; left &= ~m; } const bool many = on && __popc(same) >= 6;
    if (on && !many) for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) for (int c = 0; c < 3; c++) atomicAdd(grid + base + (a * M + b) * M + c, w[0][a] * w[1][b] * w[2][c]);
    left = __ballot_sync(~0u, many);
    while (left) { int l = __ffs(left) - 1; u32 m = __shfl_sync(~0u, same, l); left &= ~m; bool in = m >> ln & 1; for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) for (int c = 0; c < 3; c++) { float v = wsumf(in ? w[0][a] * w[1][b] * w[2][c] : 0.0f); if (ln == l) atomicAdd(grid + base + (a * M + b) * M + c, v); } }
    s = bsumf(s, sh); if (!threadIdx.x) atomicAdd(Zp, -s);
}
// forces of the grid at the points, nf: the near sums in cell order (0: none). out [row of the point]: sum over j of k^2 (y_i - y_j)
K interp3(const float4* ys, const float4* phi, const float4* nf, float4* out, int n, Pl3 P) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, M = P.M; if (i >= n) return; float4 p = ys[i]; int c[3]; float t[3], w[3][3]; cell3_(p, P, c, t); for (int d = 0; d < 3; d++) lag3(t[d], w[d]); int base = ((c[0] - 1) * M + c[1] - 1) * M + c[2] - 1; float4 r = nf ? nf[i] : make_float4(0, 0, 0, 0);
    for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) for (int e = 0; e < 3; e++) { float v = w[0][a] * w[1][b] * w[2][e]; float4 q = phi[base + (a * M + b) * M + e]; r.x += v * q.x; r.y += v * q.y; r.z += v * q.z; } out[__float_as_int(p.w)] = r;
}
// near field of the split: pairs closer than r1 = 3 h, weight 1 - S. A warp takes 32 points in cell order, cell by cell: I of its lanes are points of one cell, times 32 / I partners at a time
K near3(const float4* ys, const u32* start, float4* nf, float* Zp, int n, Pl3 P) {
    __shared__ float sh[32]; int wd = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), ln = threadIdx.x & 31, M = P.M, end = min(n, 32 * wd + 32); float zt = 0; const float G2 = P.G - 2.0f;
    for (int p = 32 * wd; p < end;) {
        int c[3]; float t[3]; cell3_(ys[p], P, c, t); int e = min(end, (int)start[(c[0] * M + c[1]) * M + c[2] + 1]), m = e - p, I = 1; while (I < m) I <<= 1; const int J = 32 / I, i = p + (ln & (I - 1)), jo = ln / I; const bool on = i < e;
        float4 q = on ? ys[i] : ys[p]; float lo[3], hi[3]; { float g[3] = {(q.x - P.l0) * P.inv, (q.y - P.l1) * P.inv, (q.z - P.l2) * P.inv}; for (int d = 0; d < 3; d++) { float v = fminf(fmaxf(g[d], 0.5f), P.G - 1.5f); lo[d] = hi[d] = v; for (int o = 16; o; o >>= 1) { lo[d] = fminf(lo[d], __shfl_xor_sync(~0u, lo[d], o)); hi[d] = fmaxf(hi[d], __shfl_xor_sync(~0u, hi[d], o)); } } }
        float z = 0, a = 0, b = 0, f = 0;
        for (int x = max(c[0] - 3, 1); x <= min(c[0] + 3, (int)G2); x++) { float gx = fmaxf(fmaxf((float)x - 0.5f - hi[0], lo[0] - (float)x - 0.5f), 0.0f);
            for (int y = max(c[1] - 3, 1); y <= min(c[1] + 3, (int)G2); y++) { float gy = fmaxf(fmaxf((float)y - 0.5f - hi[1], lo[1] - (float)y - 0.5f), 0.0f), rem = 9.0001f - gx * gx - gy * gy; if (rem <= 0) continue; rem = sqrtf(rem) + 1e-3f;
                int z0 = max((int)floorf(lo[2] - rem + 0.5f), 1), z1 = min((int)floorf(hi[2] + rem + 0.5f), (int)G2), row = (x * M + y) * M, rs = start[row + z0], re = start[row + z1 + 1];
                for (int j = rs; j < re; j += J) { int k_ = j + jo; if (k_ < re && on && k_ != i) { float4 u = ys[k_]; float d0 = q.x - u.x, d1 = q.y - u.y, d2 = q.z - u.z, r2 = d0 * d0 + d1 * d1 + d2 * d2, r = rsqrtf(1.0f + r2), k = r * r, v = __saturatef((r2 - P.r0sq) * P.idr), kw = k * (1.0f - v * v * v * (v * (6.0f * v - 15.0f) + 10.0f)), kk = kw * k; z += kw; a += kk * d0; b += kk * d1; f += kk * d2; } } } }
        for (int o = I; o < 32; o <<= 1) { z += __shfl_xor_sync(~0u, z, o); a += __shfl_xor_sync(~0u, a, o); b += __shfl_xor_sync(~0u, b, o); f += __shfl_xor_sync(~0u, f, o); }
        if (on && ln < I) { nf[i] = make_float4(a, b, f, z); zt += z; } p = e;
    }
    zt = bsumf(zt, sh); if (!threadIdx.x) atomicAdd(Zp, zt);
}
// ---- transforms. One field goes in (the density of the points), three come out (the force S k^2 d, d the displacement: an odd kernel, so its spectrum is imaginary).
// Spectra F [3, M, N, N/2 + 1] (channel, x, y, kz); the density uses channel 0. Rows along z: two real rows per complex transform
#define F3(ch, x, y) (F + (((size_t)(ch) * M + (x)) * N + (y)) * FC)
template <int N> DEV void zf3_(const float* g, float2* F, const float2* tw) {
    const int C = Bat<N>::C, FC = N / 2 + 1, M = N / 2; __shared__ float2 A[C * N], B[C * N]; int c = threadIdx.x % C, t = threadIdx.x / C, T = blockDim.x / C, q = 2 * (blockIdx.x * C + c), x = q / M, y = q % M; bool ok = q < M * M; const float *r0 = g + (size_t)q * M, *r1 = r0 + M;
    for (int j = t; j < N; j += T) A[c * N + j] = ok && j < M ? make_float2(r0[j], r1[j]) : make_float2(0, 0); __syncthreads(); float2* z = Fft<N, 1>::run(A + c * N, B + c * N, tw, t, T);
    if (ok) { float2 *f0 = F3(0, x, y), *f1 = f0 + FC; for (int k = t; k < FC; k += T) { float2 a = z[k], b = z[k ? N - k : 0]; f0[k] = make_float2(0.5f * (a.x + b.x), 0.5f * (a.y - b.y)); f1[k] = make_float2(0.5f * (a.y + b.y), 0.5f * (b.x - a.x)); } }
}
template <int N> DEV void yf3_(float2* F, const float2* tw) {       // block y: x
    const int C = Bat<N>::C, FC = N / 2 + 1, M = N / 2; __shared__ float2 A[C * N], B[C * N]; int c = threadIdx.x % C, t = threadIdx.x / C, T = blockDim.x / C, q = blockIdx.x * C + c; bool ok = q < FC; float2* f = F3(0, blockIdx.y, 0) + q;
    for (int j = t; j < N; j += T) A[c * N + j] = ok && j < M ? f[(size_t)j * FC] : make_float2(0, 0); __syncthreads(); float2* z = Fft<N, 1>::run(A + c * N, B + c * N, tw, t, T); if (ok) for (int k = t; k < N; k += T) f[(size_t)k * FC] = z[k];
}
template <int N> DEV void xc3_(float2* F, const float2* K12, float* Zp, const float2* tw, float inv) {      // along x: forward, Z by Parseval's identity, products with the three spectra, inverses. block y: ky. K12 [kx, ky, kz]: (spectrum of S k; imaginary part of that of S k^2 d_x), the other two by exchanging axes
    const int C = N <= 192 ? 8 : 4, FC = N / 2 + 1, M = N / 2; __shared__ float2 A[C * N], B[C * N], V[C * N]; __shared__ float sh[32]; int c = threadIdx.x % C, t = threadIdx.x / C, T = blockDim.x / C, q = blockIdx.x * C + c, ky = blockIdx.y; bool ok = q < FC; const size_t S = (size_t)N * FC; const int kf = ky <= M ? ky : N - ky;
    { float2* f = F3(0, 0, ky) + q; for (int j = t; j < N; j += T) V[c * N + j] = ok && j < M ? f[(size_t)j * S] : make_float2(0, 0); } __syncthreads(); float2 *v = V + c * N, *a = A + c * N, *b = B + c * N, *z = Fft<N, 1>::run(v, b, tw, t, T); if (z != v) { for (int j = t; j < N; j += T) v[j] = z[j]; __syncthreads(); }
    float s = 0, w = (q == 0 || q == FC - 1) ? 1.0f : 2.0f; if (ok) for (int k = t; k < N; k += T) { float2 u = v[k]; s += (u.x * u.x + u.y * u.y) * K12[((size_t)(k <= M ? k : N - k) * FC + kf) * FC + q].x * w; }
    for (int ch = 0; ch < 3; ch++) {
        for (int k = t; k < N; k += T) { float2 u = make_float2(0, 0); if (ok) { int kx = k <= M ? k : N - k; float m = K12[ch == 0 ? ((size_t)kx * FC + kf) * FC + q : ch == 1 ? ((size_t)kf * FC + kx) * FC + q : ((size_t)q * FC + kx) * FC + kf].y * inv; if (ch == 0 ? k > M : ch == 1 && ky > M) m = -m; u = make_float2(-v[k].y * m, -v[k].x * m); } a[k] = u; }        // conjugate of i m v
        __syncthreads(); z = Fft<N, 1>::run(a, b, tw, t, T); if (ok) { float2* f = F3(ch, 0, ky) + q; for (int j = t; j < M; j += T) f[(size_t)j * S] = make_float2(z[j].x, -z[j].y); } __syncthreads();
    }
    s = bsumf(s, sh); if (!threadIdx.x) atomicAdd(Zp, s * inv);
}
template <int N> DEV void yi3_(float2* F, const float2* tw) {       // block y: channel * M + x
    const int C = Bat<N>::C, FC = N / 2 + 1, M = N / 2; __shared__ float2 A[C * N], B[C * N]; int c = threadIdx.x % C, t = threadIdx.x / C, T = blockDim.x / C, q = blockIdx.x * C + c; bool ok = q < FC; float2* f = F3(0, blockIdx.y, 0) + q;
    for (int j = t; j < N; j += T) { float2 v = ok ? f[(size_t)j * FC] : make_float2(0, 0); A[c * N + j] = make_float2(v.x, -v.y); } __syncthreads(); float2* z = Fft<N, 1>::run(A + c * N, B + c * N, tw, t, T); if (ok) for (int k = t; k < M; k += T) f[(size_t)k * FC] = make_float2(z[k].x, -z[k].y);
}
template <int N> DEV void zi3_(const float2* F, float4* g, const float2* tw) {      // lines 0 .. M^2 - 1: channels 0 and 1 of a row, then channel 2 of two rows
    const int C = Bat<N>::C, FC = N / 2 + 1, M = N / 2; __shared__ float2 A[C * N], B[C * N]; int c = threadIdx.x % C, t = threadIdx.x / C, T = blockDim.x / C, p = blockIdx.x * C + c; const bool two = p < M * M; int q = two ? p : 2 * (p - M * M), x = q / M, y = q % M; bool ok = q < M * M; const float2 *f0 = F3(two ? 0 : 2, x, y), *f1 = two ? F3(1, x, y) : f0 + FC;
    if (ok) for (int k = t; k < FC; k += T) { float2 a = f0[k], b = f1[k]; if (k == 0 || k == M) a.y = b.y = 0; A[c * N + k] = make_float2(a.x - b.y, -(a.y + b.x)); if (k && k < M) A[c * N + N - k] = make_float2(a.x + b.y, -(b.x - a.y)); } __syncthreads(); float2* z = Fft<N, 1>::run(A + c * N, B + c * N, tw, t, T);
    if (ok) { float4* r = g + (size_t)q * M; for (int j = t; j < M; j += T) { if (two) *(float2*)&r[j].x = make_float2(z[j].x, -z[j].y); else { r[j].z = z[j].x; r[M + j].z = -z[j].y; } } }
}
// the kernels on one octant [N/2 + 1]^3: real part S k (even), imaginary part S k^2 d_x (odd along the first axis); transformed axis by axis, the first one last
K kimg3(float2* g, int FC, double h, double r0, double r1) {
    STRIDED(e, (i64)FC * FC * FC) { double c = (double)(e % FC) * h, b = (double)(e / FC % FC) * h, a = (double)(e / FC / FC) * h, r2 = a * a + b * b + c * c, w = 1.0 / (1.0 + r2), S = 1.0; if (r1 > 0) { double t = (r2 - r0 * r0) / (r1 * r1 - r0 * r0); t = t < 0 ? 0 : t > 1 ? 1 : t; S = t * t * t * (t * (6 * t - 15) + 10); } g[e] = make_float2((float)(w * S), e / FC / FC == FC - 1 ? 0.0f : (float)(w * S * w * a)); }
}
template <int N> DEV void kax3_(float2* g, const float2* tw, int ax) {
    const int C = Bat<N>::C, FC = N / 2 + 1, M = N / 2; __shared__ float2 A[C * N], B[C * N]; int c = threadIdx.x % C, t = threadIdx.x / C, T = blockDim.x / C, q = blockIdx.x * C + c, u = blockIdx.y; bool ok = q < FC; const i64 S = ax == 0 ? (i64)FC * FC : ax == 1 ? FC : 1; float2* f = g + (ax == 0 ? (i64)u * FC + q : ax == 1 ? (i64)u * FC * FC + q : ((i64)u * FC + q) * FC);
    for (int j = t; j < N; j += T) { float2 v = ok ? f[(j <= M ? j : N - j) * S] : make_float2(0, 0); if (!ax) v = make_float2(j <= M ? v.x + v.y : v.x - v.y, 0); A[c * N + j] = v; } __syncthreads(); float2* z = Fft<N, 1>::run(A + c * N, B + c * N, tw, t, T); if (ok) for (int k = t; k < FC; k += T) f[k * S] = z[k];
}
#define FFT3K(N) \
  K zf3_##N(const float* g, float2* F, const float2* tw) { zf3_<N>(g, F, tw); } \
  K yf3_##N(float2* F, const float2* tw) { yf3_<N>(F, tw); } \
  K xc3_##N(float2* F, const float2* K12, float* Zp, const float2* tw, float inv) { xc3_<N>(F, K12, Zp, tw, inv); } \
  K yi3_##N(float2* F, const float2* tw) { yi3_<N>(F, tw); } \
  K zi3_##N(const float2* F, float4* g, const float2* tw) { zi3_<N>(F, g, tw); } \
  K kax3_##N(float2* g, const float2* tw, int ax) { kax3_<N>(g, tw, ax); }
FFT3K(48) FFT3K(64) FFT3K(96) FFT3K(128) FFT3K(192) FFT3K(256) FFT3K(384)
// ---- the global term on a sample of points and landmarks (pairs_, greuse, ggrad of the 2-D loop)
template <bool GEO, bool RANK> DEV void pairs3_(const float4* y, const float* x, const i64* pts, const i64* lm, const i64* assign, const float* G, float* Ao, float* Bo, double* sums, int m, int D, int kc, float gw, const float* lut, float lo, float inv, int L) {
    __shared__ float XL[64][16], XR[32][16], sh[32]; const int T = 256, KB = 16, NL = 16385; int t = threadIdx.x, l = t & 63, g = (t >> 6) * 8, b0 = blockIdx.x * 32; float sA = 0, sB = 0, sAA = 0, sBB = 0, sAB = 0, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int k0 = 0; k0 < D; k0 += KB) {
        for (int e = t; e < (64 + 32) * KB; e += T) { int r = e / KB, k = e % KB; float v = 0; if (k0 + k < D) { if (r < 64) { if (r < L) v = x[lm[r] * D + k0 + k]; } else if (b0 + r - 64 < m) v = x[pts[b0 + r - 64] * D + k0 + k]; } if (r < 64) XL[r][k] = v; else XR[r - 64][k] = v; }
        __syncthreads(); for (int r = 0; r < 8; r++) { float a = acc[r]; for (int k = 0; k < KB; k++) { float d = XR[g + r][k] - XL[l][k]; a += d * d; } acc[r] = a; } __syncthreads();
    }
    if (l < L) { i64 q = lm[l], aq = GEO ? assign[q] : 0; float4 yq = y[q];
        for (int r = 0; r < 8; r++) { int row = b0 + g + r; if (row >= m) break; i64 p = pts[row]; float4 yp = y[p]; float d0 = yp.x - yq.x, d1 = yp.y - yq.y, d2 = yp.z - yq.z, A = sqrtf(sqrtf(d0 * d0 + d1 * d1 + d2 * d2) + 1e-6f);
            float dh = sqrtf(acc[r]) + 1e-6f; if (GEO) { float e = G[assign[p] * kc + aq]; dh = (1.0f - gw) * dh + gw * fmaxf(dh, e); } float B = sqrtf(dh);
            if (RANK) { float u = fminf(fmaxf((B - lo) * inv, 0.0f), (float)(NL - 1 - 1e-3)); int j = (int)u; float f = u - (float)j, l0 = lut[j], l1 = lut[j + 1]; B = l0 + f * (l1 - l0); }
            size_t e = (size_t)row * L + l; Ao[e] = A; Bo[e] = B; sA += A; sB += B; sAA += A * A; sBB += B * B; sAB += A * B; } }
    float v; v = bsumf(sA, sh); if (!t) atomicAdd(sums, (double)v); __syncthreads(); v = bsumf(sB, sh); if (!t) atomicAdd(sums + 1, (double)v); __syncthreads(); v = bsumf(sAA, sh); if (!t) atomicAdd(sums + 2, (double)v);
    __syncthreads(); v = bsumf(sBB, sh); if (!t) atomicAdd(sums + 3, (double)v); __syncthreads(); v = bsumf(sAB, sh); if (!t) atomicAdd(sums + 4, (double)v);
}
#define PK3(nm, G_, R_) K nm(const float4* y, const float* x, const i64* pts, const i64* lm, const i64* as, const float* G, float* A, float* B, double* s, int m, int D, int kc, float gw, const float* lut, float lo, float inv, int L) { pairs3_<G_, R_>(y, x, pts, lm, as, G, A, B, s, m, D, kc, gw, lut, lo, inv, L); }
PK3(pairs3_00, false, false) PK3(pairs3_01, false, true) PK3(pairs3_10, true, false) PK3(pairs3_11, true, true)
K greuse3(const float4* y, const i64* pts, const i64* lm, float* Ao, const float* Bi, double* sums, int m, int L) {
    __shared__ float sh[32]; int t = threadIdx.x, ln = t & 31, b0 = blockIdx.x * 32 + (t >> 5) * 8; float sA = 0, sAA = 0, sAB = 0;
    for (int l = ln; l < L; l += 32) { float4 yq = y[lm[l]]; for (int r = b0; r < b0 + 8 && r < m; r++) { float4 yp = y[pts[r]]; float d0 = yp.x - yq.x, d1 = yp.y - yq.y, d2 = yp.z - yq.z, A = sqrtf(sqrtf(d0 * d0 + d1 * d1 + d2 * d2) + 1e-6f); size_t e = (size_t)r * L + l; float B = Bi[e]; Ao[e] = A; sA += A; sAA += A * A; sAB += A * B; } }
    float v; v = bsumf(sA, sh); if (!t) atomicAdd(sums, (double)v); __syncthreads(); v = bsumf(sAA, sh); if (!t) atomicAdd(sums + 2, (double)v); __syncthreads(); v = bsumf(sAB, sh); if (!t) atomicAdd(sums + 4, (double)v);
}
K ggrad3(const float4* y, const i64* pts, const i64* lm, const i64* asg, const float* row, const float* Ai, const float* Bi, const double* sums, float* gl, float* gc, int m, float N, int n, int L) {
    int ln = threadIdx.x & 31, b0 = blockIdx.x * 32 + (threadIdx.x >> 5) * 8; double sa = sums[0], sb = sums[1], saa = sums[2], sbb = sums[3], sab = sums[4], ma_ = sa / N, mb_ = sb / N;
    float na = (float)(sqrt(fmax(saa - sa * ma_, 0.0)) + 1e-12), nb = (float)(sqrt(fmax(sbb - sb * mb_, 0.0)) + 1e-12), r = (float)((sab - sa * mb_) / ((double)na * (double)nb)), ma = (float)ma_, mb = (float)mb_; float4 yq[2]; i64 gi = (i64)row[11] * n; const int LL = L < 64 ? L : 64;
    for (int c = 0; c < 2; c++) yq[c] = ln + 32 * c < LL ? y[lm[ln + 32 * c]] : make_float4(0, 0, 0, 0);
    for (int r_ = b0; r_ < b0 + 8 && r_ < m; r_++) {
        i64 p = pts[r_]; float4 yp = y[p]; float g[3] = {0, 0, 0};
        for (int c = 0; c < 2; c++) { int l = ln + 32 * c; if (l >= LL) break; size_t e = (size_t)r_ * L + l; float A = Ai[e], B = Bi[e], gA = -fdiv(fdiv(B - mb, nb) - fdiv(r * (A - ma), na), na), d0 = yp.x - yq[c].x, d1 = yp.y - yq[c].y, d2 = yp.z - yq[c].z, rr = sqrtf(d0 * d0 + d1 * d1 + d2 * d2);
            float f = rr > 1e-12f ? fdiv(fdiv(gA, 2.0f * A), fmaxf(rr, 1e-12f)) : 0.0f; g[0] += f * d0; g[1] += f * d1; g[2] += f * d2; }
        i64 a = asg[gi + p]; for (int d = 0; d < 3; d++) { float v = wsumf(g[d]); if (!ln) { atomicAdd(gl + 3 * p + d, v); atomicAdd(gc + 3 * a + d, v); } }
    }
}
// ---- the cluster term (cmeans, cmom, cgrad)
K cmeans3(const float4* y, const float* row, const int* perm, const int* starts, const int* cnt, const int* kls, float4* g2, float* sums, int n, int Kc) {
    int a = blockIdx.x; i64 ci = (i64)row[10]; __shared__ float sh[32]; if (a == 0 && threadIdx.x < 4) sums[threadIdx.x] = 0; if (a >= kls[ci]) return; int s0 = starts[ci * Kc + a], c = cnt[ci * Kc + a]; float v[3] = {0, 0, 0}; const int* pm = perm + ci * n + s0;
    for (int k = threadIdx.x; k < c; k += blockDim.x) { float4 p = y[pm[k]]; v[0] += p.x; v[1] += p.y; v[2] += p.z; } float inv = 1.0f / (float)max(c, 1); for (int d = 0; d < 3; d++) { v[d] = bsumf(v[d], sh) * inv; __syncthreads(); } if (!threadIdx.x) g2[a] = make_float4(v[0], v[1], v[2], 0);
}
K cmom3(const float* row, const float4* g2, const int* cnt, const float* bcm, const int* kls, float* sums, int Kc) {
    int a = blockIdx.x; i64 ci = (i64)row[10]; int k = kls[ci]; __shared__ float sh[32]; if (a >= k) return; const float* bc = bcm + ci * Kc * Kc + (i64)a * Kc; const int* cn = cnt + ci * Kc; float4 ga = g2[a]; float sA = 0, sAA = 0, sAB = 0;
    if (cn[a] > 0) for (int b = threadIdx.x; b < k; b += blockDim.x) if (b > a && cn[b] > 0) { float d0 = ga.x - g2[b].x, d1 = ga.y - g2[b].y, d2 = ga.z - g2[b].z, A = sqrtf(sqrtf(d0 * d0 + d1 * d1 + d2 * d2 + 1e-8f)); sA += A; sAA += A * A; sAB += A * bc[b]; }
    sA = bsumf(sA, sh); __syncthreads(); sAA = bsumf(sAA, sh); __syncthreads(); sAB = bsumf(sAB, sh); if (!threadIdx.x) { atomicAdd(sums, sA); atomicAdd(sums + 1, sAA); atomicAdd(sums + 2, sAB); }
}
K cgrad3(const float* row, const float4* g2, const int* cnt, const float* bcm, const int* kls, const float* npv, const float* nbv, const float* sums, float4* tab, int Kc) {
    int a = blockIdx.x; i64 ci = (i64)row[10]; int k = kls[ci]; __shared__ float sh[32]; if (a >= k) return; const float* bc = bcm + ci * Kc * Kc + (i64)a * Kc; const int* cn = cnt + ci * Kc; int ca = cn[a]; float P = npv[ci], nb = nbv[ci], mA = sums[0] / P;
    float na = sqrtf(fmaxf(sums[1] - P * mA * mA, 0.0f)) + 1e-12f, r = sums[2] / (na * nb); float4 ga = g2[a]; float v[3] = {0, 0, 0};
    if (ca > 0) for (int b = threadIdx.x; b < k; b += blockDim.x) if (b != a && cn[b] > 0) { float d0 = ga.x - g2[b].x, d1 = ga.y - g2[b].y, d2 = ga.z - g2[b].z, rs = sqrtf(d0 * d0 + d1 * d1 + d2 * d2 + 1e-8f), A = sqrtf(rs), gd = -fdiv(fdiv(bc[b], nb) - fdiv(r * (A - mA), na), na), f = fdiv(gd * 0.5f, rs * A); v[0] += f * d0; v[1] += f * d1; v[2] += f * d2; }
    float inv = row[6] / (float)max(ca, 1); for (int d = 0; d < 3; d++) { v[d] = bsumf(v[d], sh) * inv; __syncthreads(); } if (!threadIdx.x) tab[a] = make_float4(v[0], v[1], v[2], 0);
}
// ---- the step (step_) and the end of an iteration (post_)
template <bool LMC, bool CL> DEV void step3_(float4* y, float3* upd, float3* gains, const float3* att, const float4* rep, const float* Zp, const float3* gl, const float3* gc, const float* cnt, const i64* asg, const float* row, const int* lab, const float4* tab, double* ysum, int n, int kc) {
    __shared__ double sh[32]; int i = blockIdx.x * blockDim.x + threadIdx.x; float s[4] = {0, 0, 0, 0};
    if (i < n) {
        float Z = fmaxf(Zp[0], 1e-12f), exag = row[0], lam = row[1], mix = row[2], lr = row[3], mom = row[4], far = row[7]; float4 q = y[i], r = rep[i]; float3 at = att[i], u_ = upd[i], k_ = gains[i]; float p[3] = {q.x, q.y, q.z}, bulk = fminf(fmaxf((4.0f - sqrtf((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) * far)) / 1.5f, 0.0f), 1.0f);
        float g[3] = {4.0f * (exag * at.x - fdiv(r.x, Z)), 4.0f * (exag * at.y - fdiv(r.y, Z)), 4.0f * (exag * at.z - fdiv(r.z, Z))}, u[3] = {u_.x, u_.y, u_.z}, k[3] = {k_.x, k_.y, k_.z};
        if (LMC) { i64 gi = (i64)row[11], a = asg[gi * n + i]; float c = cnt[gi * kc + a], mi = mix * bulk; float3 l = gl[i], v = gc[a]; g[0] += lam * ((1.0f - mi) * l.x + fdiv(mi * v.x, c)); g[1] += lam * ((1.0f - mi) * l.y + fdiv(mi * v.y, c)); g[2] += lam * ((1.0f - mi) * l.z + fdiv(mi * v.z, c)); }
        if (CL) { float4 t = tab[lab[(i64)row[10] * n + i]]; g[0] += bulk * t.x; g[1] += bulk * t.y; g[2] += bulk * t.z; }
        for (int d = 0; d < 3; d++) { k[d] = fmaxf(sgn(g[d]) == sgn(u[d]) ? k[d] * 0.8f : k[d] + 0.2f, 0.01f); u[d] = mom * u[d] - lr * k[d] * g[d]; } float nr = sqrtf(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]), sc = nr > 5.0f ? fdiv(5.0f, fmaxf(nr, 1e-12f)) : 1.0f;
        for (int d = 0; d < 3; d++) { u[d] *= sc; p[d] += u[d]; s[d] = p[d]; s[3] += p[d] * p[d]; } gains[i] = make_float3(k[0], k[1], k[2]); upd[i] = make_float3(u[0], u[1], u[2]); y[i] = make_float4(p[0], p[1], p[2], 0);
    }
    for (int d = 0; d < 4; d++) { double v = bsumd(s[d], sh); if (!threadIdx.x) atomicAdd(ysum + d, v); __syncthreads(); }
}
#define SK3(nm, B_, C_) K nm(float4* y, float3* upd, float3* gains, const float3* att, const float4* rep, const float* Zp, const float3* gl, const float3* gc, const float* cnt, const i64* asg, const float* row, const int* lab, const float4* tab, double* ysum, int n, int kc) { step3_<B_, C_>(y, upd, gains, att, rep, Zp, gl, gc, cnt, asg, row, lab, tab, ysum, n, kc); }
SK3(step3_00, 0, 0) SK3(step3_10, 1, 0) SK3(step3_11, 1, 1)
K post3a(float4* y, const double* ysum, float3* gl, float3* gc, int n, int kc, int lmc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; double nf = n; if (i < n) { float4 p = y[i]; p.x -= (float)(ysum[0] / nf); p.y -= (float)(ysum[1] / nf); p.z -= (float)(ysum[2] / nf); y[i] = p; if (lmc) gl[i] = make_float3(0, 0, 0); } if (lmc && i < kc) gc[i] = make_float3(0, 0, 0);
}
K post3b(double* ysum, const float* T, i64* it, float* row, double* sums, float* Zp, int n) {       // one block: the row of the next iteration, zeros
    __shared__ i64 t; int c = threadIdx.x; double nf = n, m0 = ysum[0] / nf, m1 = ysum[1] / nf, m2 = ysum[2] / nf; float yy = fmaxf((float)(ysum[3] - nf * (m0 * m0 + m1 * m1 + m2 * m2)), 1e-12f); __syncthreads();
    if (!c) { t = it[0] + 1; it[0] = t; Zp[0] = 0; sums[0] = sums[2] = sums[4] = 0; } if (c < 4) ysum[c] = 0; __syncthreads(); if (c < 16) row[c] = (c == 7 && T[t * 16 + 12] > 0) ? (float)nf / yy : T[t * 16 + c];
}
K minmax3(const float4* y, float* out, int n) {
    float v[6]; for (int d = 0; d < 6; d++) v[d] = INFINITY; STRIDED(i, n) { float4 p = y[i]; v[0] = fminf(v[0], p.x); v[1] = fminf(v[1], p.y); v[2] = fminf(v[2], p.z); v[3] = fminf(v[3], -p.x); v[4] = fminf(v[4], -p.y); v[5] = fminf(v[5], -p.z); } for (int d = 0; d < 6; d++) { float a = wmn(v[d]); if (!(threadIdx.x & 31)) out[6 * WARP_ID + d] = a; }
}
// ---- start layout in 3-D: SMACOF of the centres (smacof), local offsets (loffA, loffy), Morton order
K smacof3(const float3* y, const float* wd, float3* out, int n, float fl) {
    int i = WARP_ID; if (i >= n) return; float3 p = y[i]; float a = 0, b = 0, c = 0; const float* w = wd + (i64)i * n; for (int j = threadIdx.x & 31; j < n; j += 32) { float3 q = y[j]; float u = p.x - q.x, v = p.y - q.y, s = p.z - q.z, f = fdiv(w[j], fmaxf(sqrtf(u * u + v * v + s * s), fl)); a += f * u; b += f * v; c += f * s; } a = wsf(a); b = wsf(b); c = wsf(c); if (!(threadIdx.x & 31)) out[i] = make_float3(a, b, c);
}
K loffA3(const float* c, const float* cy, const double* dc, int k, int D, int m, float* A) {
    const int MM = 16; __shared__ float X[MM][256]; __shared__ int nb[MM]; __shared__ double Gm[MM][MM], Z[MM][3], sh[32]; int i = blockIdx.x, t = threadIdx.x; if (i >= k) return; const double* r = dc + (i64)i * k;
    if (t < 32) { double ld = -1; int li = -1; for (int q = 0; q < m; q++) { double b = INFINITY; int a = k; for (int j = t; j < k; j += 32) { double v = r[j]; if ((v > ld || (v == ld && j > li)) && v < b) { b = v; a = j; } } for (int o = 16; o; o >>= 1) { double u = __shfl_xor_sync(~0u, b, o); int z = __shfl_xor_sync(~0u, a, o); if (u < b || (u == b && z < a)) { b = u; a = z; } } if (!t) nb[q] = a; ld = b; li = a; } }
    __syncthreads(); for (int e = t; e < m * D; e += blockDim.x) X[e / D][e % D] = c[(i64)nb[e / D] * D + e % D] - c[(i64)i * D + e % D]; __syncthreads();
    double tr = 0; for (int e = t; e < m * m; e += blockDim.x) { int a = e / m, b = e % m; double s = 0; for (int d = 0; d < D; d++) s += (double)X[a][d] * X[b][d]; Gm[a][b] = s; if (a == b) tr += s; } tr = bsumd(tr, sh); __syncthreads();
    if (!t) { double l = 1e-2 * tr / D + 1e-6; for (int a = 0; a < m; a++) { Gm[a][a] += l; for (int z = 0; z < 3; z++) Z[a][z] = (double)cy[3 * nb[a] + z] - cy[3 * i + z]; }
        for (int a = 0; a < m; a++) for (int b = 0; b <= a; b++) { double s = Gm[a][b]; for (int q = 0; q < b; q++) s -= Gm[a][q] * Gm[b][q]; Gm[a][b] = a == b ? sqrt(s) : s / Gm[b][b]; }
        for (int z = 0; z < 3; z++) { for (int a = 0; a < m; a++) { double s = Z[a][z]; for (int q = 0; q < a; q++) s -= Gm[a][q] * Z[q][z]; Z[a][z] = s / Gm[a][a]; } for (int a = m - 1; a >= 0; a--) { double s = Z[a][z]; for (int q = a + 1; q < m; q++) s -= Gm[q][a] * Z[q][z]; Z[a][z] = s / Gm[a][a]; } } }
    __syncthreads(); for (int d = t; d < D; d += blockDim.x) for (int z = 0; z < 3; z++) { double u = 0; for (int a = 0; a < m; a++) u += X[a][d] * Z[a][z]; A[((i64)i * D + d) * 3 + z] = (float)u; }
}
K loffy3(const float* x, const float* c, const float3* cy, const i64* as, const float3* A, float3* y, int n, int D) {
    int i = WARP_ID, ln = threadIdx.x & 31; if (i >= n) return; i64 a = as[i]; float u = 0, v = 0, w = 0; for (int d = ln; d < D; d += 32) { float e = x[(i64)i * D + d] - c[a * D + d]; float3 q = A[a * D + d]; u += e * q.x; v += e * q.y; w += e * q.z; } u = wsf(u); v = wsf(v); w = wsf(w); if (!ln) y[i] = make_float3(cy[a].x + u, cy[a].y + v, cy[a].z + w);
}
DEV u32 spread10(u32 v) { v = (v | (v << 16)) & 0x030000FFu; v = (v | (v << 8)) & 0x0300F00Fu; v = (v | (v << 4)) & 0x030C30C3u; return (v | (v << 2)) & 0x09249249u; }
K mkey3(const float3* y, u32* k, u32* v, float lx, float ly, float lz, float ext, int n) { STRIDED(i, n) { float a[3] = {(y[i].x - lx) / ext, (y[i].y - ly) / ext, (y[i].z - lz) / ext}; u32 q = 0; for (int d = 0; d < 3; d++) q |= spread10((u32)min(max((int)(a[d] * 1023.0f), 0), 1023)) << d; k[i] = q; v[i] = (u32)i; } }
K y3to4(const float3* a, float4* b, float s, int n) { STRIDED(i, n) b[i] = make_float4(a[i].x * s, a[i].y * s, a[i].z * s, 0); }
K y4to3(const float4* a, float3* b, const u32* o, int n) { STRIDED(i, n) b[o ? o[i] : i] = make_float3(a[i].x, a[i].y, a[i].z); }
