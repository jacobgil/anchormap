// Sorting, running sums, products. CUB's block level (header only) is used inside kernels; nothing of it is needed at run time.
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
static const int CH = 4096;        // items per block in the radix sort
// least significant digit first, 8 bits per pass, stable: (1) every chunk sorted by the digit, its digit counts and first positions; (2) running sum of the counts (xscan); (3) every item to its place
typedef cub::BlockRadixSort<u32, 256, 16, u32> RSort;
K rs_local(const u32* k, const u32* v, u32* k2, u32* v2, u32* hist, u32* first, int n, int lo, int nb) {
    __shared__ union { typename RSort::TempStorage ts; struct { unsigned char dig[CH]; int f[256], l[256]; } s; } S; const int IT = 16; u32 key[IT], val[IT]; int b0 = blockIdx.x * CH, t = threadIdx.x, c = min(CH, n - b0);
    for (int e = 0; e < IT; e++) { int p = t * IT + e; key[e] = p < c ? k[b0 + p] : ~0u; val[e] = p < c ? v[b0 + p] : ~0u; }
    RSort(S.ts).Sort(key, val, lo, lo + 8); __syncthreads();
    S.s.f[t] = CH; S.s.l[t] = -1; for (int e = 0; e < IT; e++) { int p = t * IT + e; S.s.dig[p] = (key[e] >> lo) & 255; if (p < c) { k2[b0 + p] = key[e]; v2[b0 + p] = val[e]; } }
    __syncthreads();
    for (int e = 0; e < IT; e++) { int p = t * IT + e; if (p >= c) break; int d = S.s.dig[p]; if (!p || S.s.dig[p - 1] != d) S.s.f[d] = p; if (p == c - 1 || S.s.dig[p + 1] != d) S.s.l[d] = p; }
    __syncthreads(); hist[t * nb + blockIdx.x] = S.s.l[t] >= 0 ? S.s.l[t] - S.s.f[t] + 1 : 0; first[blockIdx.x * 256 + t] = S.s.f[t];
}
K rs_scat(const u32* k, const u32* v, u32* k2, u32* v2, const u32* hist, const u32* first, int n, int lo, int nb) {
    int b0 = blockIdx.x * CH, c = min(CH, n - b0); __shared__ u32 o[256]; int t = threadIdx.x; o[t] = hist[t * nb + blockIdx.x] - first[blockIdx.x * 256 + t]; __syncthreads();
    for (int p = t; p < c; p += 256) { u32 q = k[b0 + p], w = o[(q >> lo) & 255] + p; k2[w] = q; v2[w] = v[b0 + p]; }
}
K rs_one(u32* k, u32* v, int n, int lo, int hi) {        // at most CH items
    __shared__ typename RSort::TempStorage ts; const int IT = 16; u32 key[IT], val[IT]; int t = threadIdx.x;
    for (int e = 0; e < IT; e++) { int p = t * IT + e; key[e] = p < n ? k[p] : ~0u; val[e] = p < n ? v[p] : ~0u; }
    RSort(ts).Sort(key, val, lo, hi); for (int e = 0; e < IT; e++) { int p = t * IT + e; if (p < n) { k[p] = key[e]; v[p] = val[e]; } }
}
// exclusive running sum in place, a[m] = the total; one block, meant for up to some 100,000 numbers
K xscan(u32* a, int m) {
    typedef cub::BlockScan<u32, 256> Sc; __shared__ typename Sc::TempStorage ts; const int IT = 16; u32 base = 0; int t = threadIdx.x;
    for (int b0 = 0; b0 < m; b0 += 256 * IT) { u32 x[IT], tot; for (int e = 0; e < IT; e++) { int p = b0 + t * IT + e; x[e] = p < m ? a[p] : 0; } __syncthreads(); Sc(ts).ExclusiveSum(x, x, tot); for (int e = 0; e < IT; e++) { int p = b0 + t * IT + e; if (p < m) a[p] = base + x[e]; } base += tot; __syncthreads(); }
    if (!t) a[m] = base;
}
K iota(u32* v, int n) { STRIDED(i, n) v[i] = (u32)i; }
K fkey(const float* y, int stride, int col, u32* k, u32* v, int n) { STRIDED(i, n) { u32 b = __float_as_uint(y[i * stride + col] + 0.0f); k[i] = b >> 31 ? ~b : b | 0x80000000u; v[i] = (u32)i; } }
K rkey(u32* k, u32* v, int n, u32 seed, u32 stream, u32 draw) { STRIDED(i, n) { k[i] = philox((u32)i, draw, seed, stream).x; v[i] = (u32)i; } }      // random keys: sorted, a random permutation
// _gpu_setup.morton_order: the keys
DEV u32 spread14(u32 v) { v = (v | (v << 8)) & 0x00FF00FFu; v = (v | (v << 4)) & 0x0F0F0F0Fu; v = (v | (v << 2)) & 0x33333333u; return (v | (v << 1)) & 0x55555555u; }
K mkey(const float2* y, u32* k, u32* v, float lx, float ly, float ext, int n) { STRIDED(i, n) { u32 a = (u32)min(max((int)((y[i].x - lx) / ext * 16383.0f), 0), 16383), b = (u32)min(max((int)((y[i].y - ly) / ext * 16383.0f), 0), 16383); k[i] = spread14(a) | (spread14(b) << 1); v[i] = (u32)i; } }
K invert(const u32* o, u32* inv, int n) { STRIDED(i, n) inv[o[i]] = (u32)i; }
template <class T> DEV void take_(const T* a, const u32* o, T* b, int w, int n) { STRIDED(e, (i64)n * w) { i64 i = e / w; b[e] = a[(i64)o[i] * w + (e - i * w)]; } }
K take4(const u32* a, const u32* o, u32* b, int w, int n) { take_(a, o, b, w, n); }       // b[i, :] = a[o[i], :]
K take8(const i64* a, const u32* o, i64* b, int w, int n) { take_(a, o, b, w, n); }
K put4(const u32* a, const u32* o, u32* b, int w, int n) { STRIDED(e, (i64)n * w) { i64 i = e / w; b[(i64)o[i] * w + (e - i * w)] = a[e]; } }       // b[o[i], :] = a[i, :]
K l2i(const i64* a, i64* b, const u32* c, int n) { STRIDED(i, n) b[i] = c ? a[c[i]] : a[i]; }

// ---- float32 products out[r, c] = sum_k a(r, k) b(c, k): blocks of 256 threads make 64 x 64 results, 4 x 4 per thread; 32 values of k at a time go through shared memory
template <class FA, class FB> DEV void tile_(const FA& a, const FB& b, int D, float acc[4][4]) {
    const int KB = 32; __shared__ float SA[KB][64], SB[KB][64]; int t = threadIdx.x, tr = (t >> 4) * 4, tc = (t & 15) * 4; for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = 0;
    for (int k0 = 0; k0 < D; k0 += KB) {
        for (int e = t; e < 64 * KB; e += 256) { int r = e / KB, k = e % KB; SA[k][r] = k0 + k < D ? a(r, k0 + k) : 0.0f; SB[k][r] = k0 + k < D ? b(r, k0 + k) : 0.0f; }
        __syncthreads(); int m = min(KB, D - k0);
        for (int k = 0; k < m; k++) { float4 u = *(const float4*)&SA[k][tr], v = *(const float4*)&SB[k][tc]; float p[4] = {u.x, u.y, u.z, u.w}, q[4] = {v.x, v.y, v.z, v.w}; for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] += p[i] * q[j]; }
        __syncthreads();
    }
}
struct Rows { const float* x; const u32* idx; const float* mu; int r0, n; i64 st; DEV float operator()(int r, int k) const { r += r0; if (r >= n) return 0.0f; i64 q = idx ? idx[r] : r; float v = x[q * st + k]; return mu ? v - mu[k] : v; } };
// out [ma, ldo] = A[idx] - mu times B', both by rows of D columns
K gemm(const float* A, const u32* ia, const float* mu, i64 sa, int ma, const float* B, i64 sb, int mb, int D, float* out, i64 ldo) {
    float acc[4][4]; int r0 = blockIdx.y * 64, c0 = blockIdx.x * 64, tr = (threadIdx.x >> 4) * 4, tc = (threadIdx.x & 15) * 4; Rows a = {A, ia, mu, r0, ma, sa}, b = {B, 0, 0, c0, mb, sb}; tile_(a, b, D, acc);
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) { int r = r0 + tr + i, c = c0 + tc + j; if (r < ma && c < mb) out[(i64)r * ldo + c] = acc[i][j]; }
}
// covariance: C[a, b] = sum_i (x_ia - mu_a)(x_ib - mu_b), float32 products summed over 256 rows, then float64; block x: one tile of the upper triangle, block y: a slice of the rows
K covar(const float* x, const float* mu, int n, int D, double* C, int T) {
    const int KB = 32; __shared__ float SA[KB][64], SB[KB][64]; int q = blockIdx.x, ta = 0; while (q >= T - ta) { q -= T - ta; ta++; } int a0 = ta * 64, b0 = (ta + q) * 64, t = threadIdx.x, tr = (t >> 4) * 4, tc = (t & 15) * 4; double tot[4][4]; float acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) { tot[i][j] = 0; acc[i][j] = 0; }
    int per = (n + (int)gridDim.y - 1) / (int)gridDim.y, s = blockIdx.y * per, z = min(n, s + per), h = 0;
    for (int k0 = s; k0 < z; k0 += KB) {
        for (int e = t; e < 64 * KB; e += 256) { int c = e & 63, k = e >> 6; bool in = k0 + k < z; const float* r = x + (i64)(k0 + k) * D; SA[k][c] = in && a0 + c < D ? r[a0 + c] - mu[a0 + c] : 0.0f; SB[k][c] = in && b0 + c < D ? r[b0 + c] - mu[b0 + c] : 0.0f; }
        __syncthreads();
        for (int k = 0; k < KB; k++) { float4 u = *(const float4*)&SA[k][tr], v = *(const float4*)&SB[k][tc]; float p[4] = {u.x, u.y, u.z, u.w}, w[4] = {v.x, v.y, v.z, v.w}; for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] += p[i] * w[j]; }
        __syncthreads(); if (++h == 8 || k0 + KB >= z) { h = 0; for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) { tot[i][j] += acc[i][j]; acc[i][j] = 0; } }
    }
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) { int a = a0 + tr + i, b = b0 + tc + j; if (a < D && b < D) atomicAdd(C + (i64)a * D + b, tot[i][j]); }
}
