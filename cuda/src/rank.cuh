// The rank step (_rankpolish / _rankpolk). Points in Morton order of the map; lists by column ([ranks, n]) as in the reference.
K nbcol(const int* nb, const u32* order, const u32* inv, int* out, int n, int Kk, int g0, int step, int m) { STRIDED(e, (i64)n * m) { i64 i = e % n; out[e] = (int)inv[nb[(i64)order[i] * Kk + g0 + (e / n) * step]]; } }      // out[c, i]: data neighbour g0 + c step of the i-th point of the order
K boxes(const float2* y, float4* bx, int n) {        // bounding box of 32 consecutive points: min x, min y, max x, max y
    int b = WARP_ID, i = b * 32 + (threadIdx.x & 31); if (b * 32 >= n) return; float2 p = y[min(i, n - 1)]; float4 v = make_float4(wmn(p.x), wmn(p.y), wmx(p.x), wmx(p.y)); if (!(threadIdx.x & 31)) bx[b] = v;
}
// the C nearest points on the map, exact float32 differences, ordered by distance, then index. A first bound from the 512 neighbours in the order; then every box nearer than the bound
K mapnn(const float2* y, const float4* bx, int* cand, int n, int C) {
    const int W = 512, CAP = 1024, HC = 1024; __shared__ float d[CAP]; __shared__ int id[CAP]; __shared__ int hit[HC + 128]; __shared__ int cnt, nh; int i = blockIdx.x, t = threadIdx.x; const int B = 128; if (i >= n) return; float2 p = y[i];
    int s0 = max(min(i - W / 2, n - W), 0) & ~31, m = min(W, n - s0); for (int e = t; e < W; e += B) { int j = s0 + e; bool ok = e < m && j != i; if (ok) { float2 q = y[j]; float a = p.x - q.x, b = p.y - q.y; d[e] = a * a + b * b; id[e] = j; } else { d[e] = INFINITY; id[e] = 0x7FFFFFFF; } }
    __syncthreads(); bsort(d, id, W); if (!t) cnt = min(m - 1, W);
    if (n > m || s0 > 0) {
        for (int e = t; e < CAP; e += B) if (e >= C) { d[e] = INFINITY; id[e] = 0x7FFFFFFF; } if (!t) { nh = 0; cnt = C; } __syncthreads(); float T = d[C - 1]; int nb = (n + 31) / 32, w0 = s0 / 32, w1 = w0 + W / 32;
        for (int b0 = 0; b0 < nb; b0 += HC) {
            for (int b = b0 + t; b < min(b0 + HC, nb); b += B) if (b < w0 || b >= w1) { float4 q = bx[b]; float a = fmaxf(fmaxf(q.x - p.x, p.x - q.z), 0.0f), c = fmaxf(fmaxf(q.y - p.y, p.y - q.w), 0.0f); if (a * a + c * c <= T) hit[atomicAdd(&nh, 1)] = b; }
            __syncthreads(); int H = nh;
            for (int h = 0; h < H; h += 4) {        // 4 boxes: one point per thread
                int q = h + (t >> 5); if (q < H) { int j = hit[q] * 32 + (t & 31); if (j < n && j != i) { float2 z = y[j]; float a = p.x - z.x, b = p.y - z.y, v = a * a + b * b; if (v <= T) { int at = atomicAdd(&cnt, 1); d[at] = v; id[at] = j; } } }
                __syncthreads(); bool full = cnt > CAP - B; __syncthreads();
                if (full) { bsort(d, id, CAP); __syncthreads(); for (int e = t; e < CAP; e += B) if (e >= C) { d[e] = INFINITY; id[e] = 0x7FFFFFFF; } if (!t) cnt = C; __syncthreads(); T = d[C - 1]; }
            }
            __syncthreads(); if (!t) nh = 0; __syncthreads();
        }
        int c = cnt, P = 1; while (P < c) P <<= 1; __syncthreads(); bsort(d, id, P);
    }
    for (int e = t; e < C; e += B) cand[(i64)i * C + e] = id[e];
}
// _mask_kernel: two flags in the top bits of every candidate; 1: not among the first sk data neighbours, 2: not among the first KH. nb: the neighbours in the order of the data
const int JM = 0x3FFFFFFF;
K rmask(int* cand, const int* nb, const u32* order, int n, int C, int Kk, int sk, int KH) {
    int w = WARP_ID, ln = threadIdx.x & 31, per = (C + 31) / 32, i = w / per, c = (w % per) * 32 + ln; if (i >= n) return; int j = c < C ? cand[(i64)i * C + c] : -1, jo = j < 0 ? -1 : (int)order[j], pos = 1 << 20; const int* r = nb + (i64)order[i] * Kk; for (int k = 0; k < KH; k++) if (r[k] == jo) pos = k; if (c < C) cand[(i64)i * C + c] = (int)((u32)j | (pos < sk ? 0u : 1u << 30) | (pos < KH ? 0u : 2u << 30));
}
// _order_kernel: rank of every candidate by map distance, ties by position; the nearest mb and (WIDE) every g-th of the nearest g mb2, the top bit says that it is a stranger
template <bool WIDE> DEV void order_(const float2* y, const int* cand, int* ce, int* ce2, int n, int C, int mb, int mb2, int g) {
    const int M = 6; __shared__ float D_[4][32 * M]; int q = threadIdx.x >> 5, ln = threadIdx.x & 31, i = WARP_ID; if (i >= n) return; float* D = D_[q]; float2 p = y[i]; const int* cd = cand + (i64)i * C; int j[M], rk[M]; float d[M];
    for (int e = 0; e < M; e++) { int c = ln + 32 * e; rk[e] = 0; d[e] = INFINITY; j[e] = 0; if (c < C) { j[e] = cd[c]; float2 z = y[j[e] & JM]; float a = p.x - z.x, b = p.y - z.y; d[e] = a * a + b * b; } D[c] = d[e]; } __syncwarp();
    for (int b = 0; b < C; b++) { float v = D[b]; for (int e = 0; e < M; e++) rk[e] += (v < d[e]) | ((v == d[e]) & (b < ln + 32 * e)); }
    for (int e = 0; e < M; e++) { int c = ln + 32 * e; if (c >= C) break; int r = rk[e]; const u32 m = (u32)j[e], ji = m & JM; if (r < mb) ce[(i64)r * n + i] = (int)(ji | (m >> 30 & 1) << 31); if (WIDE && r % g == g - 1 && r / g < mb2) ce2[(i64)(r / g) * n + i] = (int)(ji | (m >> 31) << 31); }
}
K rorder0(const float2* y, const int* cand, int* ce, int* ce2, int n, int C, int mb, int mb2, int g) { order_<false>(y, cand, ce, ce2, n, C, mb, mb2, g); }
K rorder1(const float2* y, const int* cand, int* ce, int* ce2, int n, int C, int mb, int mb2, int g) { order_<true>(y, cand, ce, ce2, n, C, mb, mb2, g); }

DEV float lg2a(float x) { float r; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DEV float ex2a(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DEV float rcpa(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
// sizes of one level, by groups s <= 16, 32, 48, 64 of P0 .. P3 places each; a free place has s = 0, c = 0. b: half width of the band, lo: its first rank, iw = 1 / (2 b + 1)
struct Disc { int s[40], b[40], lo[40]; float c[40], iw[40], fs[40]; };
// _force_kernel: one thread per point, all sums inside the thread, forces on the other points by atomic adds
template <int P0, int P1, int P2, int P3, bool ROOM> DEV void force_(const float2* y, const int* ce, const int* nb, const float beta, float* F, float* rm, int n, int klo, int khi, int smax, int mb, float ent, float pushf, float mult, const Disc& q) {        // a stranger is pushed (1 + beta) times as hard
    const int JF = 0x7FFFFFFF; const float s1 = 1.0f + beta;
    const int P = P0 + P1 + P2 + P3, E0 = P0, E1 = P0 + P1, E2 = P0 + P1 + P2; int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return; float2 p = y[i]; float F0 = 0, F1 = 0, R_[P], G[P];
#pragma unroll
    for (int x = 0; x < P; x++) { G[x] = 0; float L = 0; int b2 = 2 * q.b[x];
#pragma unroll
        for (int o = 0; o < 5; o++) if (o <= b2) { float2 z = y[ce[(i64)(q.lo[x] + o) * n + i] & JF]; float a = p.x - z.x, b = p.y - z.y; L += lg2a(fmaxf(a * a + b * b, 1e-12f)); } R_[x] = ex2a(-L * q.iw[x]); }
#define SLOPE(x, CUT) { float u = rn * R_[x], t = rcpa(1.0f + u), g = q.c[x] * ex2a(q.fs[x] * lg2a(4.0f * u * t * t)); if (CUT) g = k < q.s[x] ? g : 0.0f; a += g; G[x] += g; }
#define PULL(Q, X0) for (int k = 16 * Q; k < min(smax, 16 * Q + 16); k++) { int j = nb[(i64)k * n + i]; float2 z = y[j]; float ex = p.x - z.x, ey = p.y - z.y, rn = fmaxf(ex * ex + ey * ey, 1e-12f), a = 0; \
    _Pragma("unroll") for (int x = X0; x < P; x++) SLOPE(x, (Q == 0 ? x < E0 : Q == 1 ? x < E1 : Q == 2 ? x < E2 : true)) \
    float wa = mult * 2.0f * a * rcpa(rn), fx = wa * ex, fy = wa * ey; F0 -= fx; F1 -= fy; if (a > 1e-9f) { atomicAdd(F + 2 * j, fx); atomicAdd(F + 2 * j + 1, fy); } }
    PULL(0, 0) PULL(1, E0) PULL(2, E1) PULL(3, E2)
#pragma unroll
    for (int x = 0; x < P; x++) { float W = 0; int b2 = 2 * q.b[x];
#pragma unroll
        for (int o = 0; o < 5; o++) if (o <= b2) W += ce[(i64)(q.lo[x] + o) * n + i] < 0 ? s1 : 1.0f; G[x] *= rcpa(fmaxf(W, 1.0f)); }
    float kl = 0;
    for (int c = 0; c < mb; c++) {
        const int jr = ce[(i64)c * n + i], j = jr & JF; float2 z = y[j]; float dx = p.x - z.x, dy = p.y - z.y, r2 = fmaxf(dx * dx + dy * dy, 1e-12f), b = 0;
#define BANDS(X0, X1) _Pragma("unroll") for (int x = X0; x < X1; x++) if (c >= q.lo[x] && c <= q.lo[x] + 2 * q.b[x] && q.s[x] > 0) b += G[x];
        if (P0 && c < 18) { BANDS(0, E0) } if (P1 && c >= 14 && c < 34) { BANDS(E0, E1) } if (P2 && c >= 30 && c < 50) { BANDS(E1, E2) } if (P3 && c >= 46) { BANDS(E2, P) }
        b = b * pushf * (jr < 0 ? s1 : 1.0f); if (ROOM) { if (c >= klo && c <= khi) kl += lg2a(r2); if (!c) b += ent; }
        float wb = mult * 2.0f * b * rcpa(r2), fx = wb * dx, fy = wb * dy; F0 += fx; F1 += fy; if (b > 1e-9f) { atomicAdd(F + 2 * j, -fx); atomicAdd(F + 2 * j + 1, -fy); }
    }
    if (ROOM) rm[i] = 0.34657359027997264f / (float)(khi - klo + 1) * kl; atomicAdd(F + 2 * i, F0); atomicAdd(F + 2 * i + 1, F1);
}
#define FK(nm, A, B, C_, D_, RM) K nm(const float2* y, const int* ce, const int* nb, float beta, float* F, float* rm, int n, int klo, int khi, int smax, int mb, float ent, float pushf, float mult, Disc q) { force_<A, B, C_, D_, RM>(y, ce, nb, beta, F, rm, n, klo, khi, smax, mb, ent, pushf, mult, q); }
FK(force_a, 16, 8, 4, 4, true) FK(force_b, 16, 8, 8, 8, true) FK(force_w, 0, 0, 0, 2, false) FK(force_x, 0, 8, 8, 8, false)
K rmove(float2* y, float2* F, const float* rm, const float2* hu, const float* hg, int n, float a, float unit) {        // _move; clears the forces
    STRIDED(i, n) { float R_ = expf(rm[i]), f0 = F[i].x * R_, f1 = F[i].y * R_, c = a * fminf(R_, unit) / (1.0f + sqrtf(f0 * f0 + f1 * f1)), d0 = c * f0, d1 = c * f1; if (hu) { float2 u = hu[i]; float e = fminf(d0 * u.x + d1 * u.y, 0.0f) * hg[i]; d0 -= e * u.x; d1 -= e * u.y; } y[i].x += d0; y[i].y += d1; F[i] = make_float2(0, 0); }
}
K rhold(const float2* y, const int* cand, const int* nb, int n, int C, int Kk, float gamma, float2* hu, float* hg) {        // _hold; nb by column
    int m = min(15, Kk); STRIDED(i, n) { float2 p = y[i]; float r = 0; for (int c = 0; c < C; c++) { float2 z = y[cand[i * C + c]]; float a = p.x - z.x, b = p.y - z.y; r = fmaxf(r, a * a + b * b); } r = sqrtf(r); float u = 0, v = 0;
        for (int c = 0; c < m; c++) { float2 z = y[nb[(i64)c * n + i]]; float a = z.x - p.x, b = z.y - p.y, d = fmaxf(sqrtf(a * a + b * b), 1e-12f); if (d > r) { u += a / d; v += b / d; } } u /= m; v /= m; float s = sqrtf(u * u + v * v); hu[i] = make_float2(u / fmaxf(s, 1e-9f), v / fmaxf(s, 1e-9f)); hg[i] = fminf(gamma * s, 1.0f); }
}
K transp(const int* a, int* b, int n, int Kk, int g0, int step, int m) { STRIDED(e, (i64)n * m) { i64 i = e % n; int c = (int)(e / n); b[e] = a[i * Kk + g0 + c * step]; } }      // b[c, i] = a[i, g0 + c step]
// _sp3k.misplaced: sum over the points of min(1, k u / n) for their first KC data neighbours, u = d^2 / R_k^2; one partial sum per warp
K rmisp(const float2* y, const int* nb, const float* rm, double* out, int n, int KC, float kn) {
    double s = 0; STRIDED(i, n) { float2 p = y[i]; float ir = expf(-2.0f * rm[i]) * kn, a = 0; for (int k = 0; k < KC; k++) { float2 z = y[nb[(i64)k * n + i]]; float ex = p.x - z.x, ey = p.y - z.y; a += fminf((ex * ex + ey * ey) * ir, 1.0f); } s += a; } wsum(s, out + WARP_ID);
}
// _sp3k._pull2: the first KC data neighbours keep a pull beyond the discs, weight w u / (u + te) min(1, tkn u), on both ends, not balanced by a push
K rpull(const float2* y, const int* nb, const float* rm, float* F, int n, int KC, float w, float te, float tkn) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return; float2 p = y[i]; float ir = expf(-2.0f * rm[i]), F0 = 0, F1 = 0;
    for (int k = 0; k < KC; k++) { int j = nb[(i64)k * n + i]; float2 z = y[j]; float ex = p.x - z.x, ey = p.y - z.y, r2 = fmaxf(ex * ex + ey * ey, 1e-12f), u = r2 * ir, a = fdiv(fdiv(2.0f * w * u, u + te) * fminf(tkn * u, 1.0f), r2), fx = a * ex, fy = a * ey; F0 -= fx; F1 -= fy; atomicAdd(F + 2 * j, fx); atomicAdd(F + 2 * j + 1, fy); }
    atomicAdd(F + 2 * i, F0); atomicAdd(F + 2 * i + 1, F1);
}
// ---- the global term (_sp3k `gl`): the correlation between the ranks of the data distances to L fixed points ("landmarks") and the square roots of the map distances
// key of (point i, landmark l), the bits of the squared distance (exact float32 differences), at A[l, i]; one point per warp, 32 landmarks' columns summed one after the other. map: the row of x that holds point i (0: i)
K gldist(const float* x, const u32* map, const int* lm, int n, int D, int L, u32* A) {
    int w = WARP_ID, t = threadIdx.x & 31; for (i64 i = w; i < n; i += (i64)gridDim.x * (blockDim.x / 32)) { const float* a = x + (map ? (i64)map[i] : i) * D; for (int l = 0; l < L; l++) { const float* b = x + (map ? (i64)map[lm[l]] : (i64)lm[l]) * D; float s = 0; for (int d = t; d < D; d += 32) { float e = a[d] - b[d]; s += e * e; } s = wsm(s); if (!t) A[(i64)l * n + i] = __float_as_uint(s); } }
}
// the ranks part by part of the range of the keys: a key is replaced by its rank with the top bit set (no key has it). Pairs are taken in the order q = i L + l, which breaks ties
#define GLK(q) A[(i64)((q) % L) * n + (q) / L]
K glpick(const u32* A, u32* out, int S, i64 N, int n, int L) { STRIDED(e, S) { u32 q = (u32)(e * N / S); out[e] = GLK(q); } }
K glcnt(const u32* A, const u32* hi, u32* cnt, i64 N, int n, int L, int P, int nb) {       // cnt[p, b]: keys of block b (2,048 pairs) in part p
    int b = WARP_ID, t = threadIdx.x & 31; if (b >= nb) return; u32 c[16]; for (int p = 0; p < P; p++) c[p] = 0; u32 h[16]; for (int p = 0; p < P; p++) h[p] = hi[p];
    for (int e = t; e < 2048; e += 32) { i64 q = (i64)b * 2048 + e; bool in = q < N; u32 k = in ? GLK((u32)q) : 0xFFFFFFFFu; bool below = false; for (int p = 0; p < P; p++) { bool z = k < h[p]; c[p] += (u32)(z && !below); below = z; } }
    for (int p = 0; p < P; p++) { u32 s = c[p]; for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o); if (!t) cnt[(i64)p * nb + b] = s; }
}
K glfill(const u32* A, const u32* cnt, u32* key, u32* val, u32 lo, u32 hi, u32 base, i64 N, int n, int L, int nb) {        // the pairs with lo <= key < hi, in order
    int b = WARP_ID, t = threadIdx.x & 31; if (b >= nb) return; u32 at = cnt[b] - base;
    for (int e = t; e < 2048; e += 32) { i64 q = (i64)b * 2048 + e; u32 k = q < N ? GLK((u32)q) : 0xFFFFFFFFu; bool in = k >= lo && k < hi; u32 m = __ballot_sync(~0u, in); if (in) { u32 z = at + __popc(m & ((1u << t) - 1)); key[z] = k; val[z] = (u32)q; } at += __popc(m); }
}
K glmark(const u32* val, u32* A, int m, u32 base, int n, int L) { STRIDED(r, m) { u32 q = val[r]; GLK(q) = 0x80000000u | (base + (u32)r); } }
K glfin(u32* A, i64 N, float inorm) { double h = 2.0 / (double)(N - 1); STRIDED(e, N) { u32 r = A[e] & 0x7FFFFFFFu; ((float*)A)[e] = (float)((i64)r * h - 1.0) * inorm; } }        // centred ranks of unit norm, by column
K gltake(const float* A, const u32* o, float* B, int n, int L) { STRIDED(e, (i64)n * L) { i64 l = e / n; B[e] = A[l * n + o[e - l * n]]; } }
DEV float groot(float r2) { return sqrtf(sqrtf(fmaxf(r2, 1e-12f))); }
K glstat(const float2* y, const float2* ly, const float* A, double* out, int n, int L, float mid) {        // sums of b - mid, its square, A b
    double s = 0, q = 0, c = 0; STRIDED(i, n) { float2 p = y[i]; float s1 = 0, q1 = 0, c1 = 0; for (int l = 0; l < L; l++) { float a = p.x - ly[l].x, b = p.y - ly[l].y, v = groot(a * a + b * b) - mid; s1 += v; q1 += v * v; c1 += A[(i64)l * n + i] * v; } s += s1; q += q1; c += c1; } out += 3 * WARP_ID; wsum(s, out); wsum(q, out + 1); wsum(c, out + 2);
}
K glmove(float2* y, const float2* ly, const float* A, float2* F, const float* rm, const float2* hu, const float* hg, int n, int L, float w, float mb, float ib, float r, float a, float unit) {        // rmove with the term's gradient, weight w, added to the force; ly: the landmarks at the start of the step
    STRIDED(i, n) { float2 p = y[i]; float g0 = 0, g1 = 0; for (int l = 0; l < L; l++) { float d0 = p.x - ly[l].x, d1 = p.y - ly[l].y, r2 = d0 * d0 + d1 * d1; if (r2 > 1e-10f) { float b = groot(r2), c = fdiv((A[(i64)l * n + i] - r * (b - mb) * ib) * ib * 0.5f, b * b * b); g0 += c * d0; g1 += c * d1; } }
        float R_ = expf(rm[i]), f0 = F[i].x * R_ + w * g0, f1 = F[i].y * R_ + w * g1, c = a * fminf(R_, unit) / (1.0f + sqrtf(f0 * f0 + f1 * f1)), e0 = c * f0, e1 = c * f1; if (hu) { float2 u = hu[i]; float e = fminf(e0 * u.x + e1 * u.y, 0.0f) * hg[i]; e0 -= e * u.x; e1 -= e * u.y; } y[i] = make_float2(p.x + e0, p.y + e1); F[i] = make_float2(0, 0); }
}
