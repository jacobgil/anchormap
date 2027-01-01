// From the neighbour lists to the edge list; micro-centres, shortest paths, SMACOF, start layout, clusterings.
// ------------------------------------------------------------------------------------------------------------------ affinities
K colx(const float* d, int Kk, int c, float* out, int n) { STRIDED(i, n) out[i] = d[i * Kk + c]; }
K idim(const float* d, int Kk, int ms, float thr, double* out, int n) {        // _fit: Levina-Bickel over the first ms distances. out per warp: sum and count over the rows above thr, sum over all rows
    double a = 0, b = 0, c = 0; STRIDED(i, n) { const float* r = d + i * Kk; float l = fmaxf(r[ms - 1], 1e-12f), s = 0; for (int j = 0; j < ms - 1; j++) s += logf(l / fmaxf(r[j], 1e-12f)); s /= (float)(ms - 1); c += s; if (fmaxf(r[0], 1e-12f) > thr) { a += s; b += 1; } }
    wsum(a, out + 3 * WARP_ID); wsum(b, out + 3 * WARP_ID + 1); wsum(c, out + 3 * WARP_ID + 2);
}
DEV float wsf(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); return v; }
DEV float wsm(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); return v; }
DEV float wmn(float v) { for (int o = 16; o; o >>= 1) v = fminf(v, __shfl_xor_sync(~0u, v, o)); return v; }
DEV float wmx(float v) { for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o)); return v; }
// _gpu_affk._fuzzy_kernel (the ms nearest) and _perp_kernel (all k), 64 bisection steps each, and their mix; one row per warp, up to 256 neighbours
K affin(const float* d, float* w, int n, int Kk, int ms, float perp, float mix) {
    const int M = 8; int i = WARP_ID, ln = threadIdx.x & 31; if (i >= n) return; const float* r = d + (i64)i * Kk; float x[M], p[M];
    for (int c = 0; c < M; c++) { int k = ln + 32 * c; x[c] = k < Kk ? r[k] : INFINITY; }
    float ws = 0, ss = 0; bool in = ln < ms; float e = in ? fmaxf(x[0] - r[0], 0.0f) : 0.0f;
    { float lo = 0, hi = INFINITY, sig = 1, tg = (float)log2((double)ms); for (int t = 0; t < 64; t++) { float s = wsf(in ? expf(-e / sig) : 0.0f); if (s > tg) hi = sig; else lo = sig; sig = hi == INFINITY ? sig * 2 : (lo + hi) / 2; } ws = in ? expf(-e / sig) : 0.0f; ss = wsf(ws); }
    float mn = INFINITY; for (int c = 0; c < M; c++) { x[c] = x[c] * x[c]; mn = fminf(mn, x[c]); } mn = wmn(mn); for (int c = 0; c < M; c++) { x[c] -= mn; if (x[c] <= 3e-7f * mn) x[c] = 0; }
    float lo = 1e-20f, hi = 1e20f, beta = 1, tg = (float)log((double)perp), sb = 0; const int C = min(M, (Kk + 31) / 32);
    for (int t = 0; t < 64; t++) {
        float z = 0, h = 0; for (int c = 0; c < C; c++) { p[c] = ln + 32 * c < Kk ? expf(-x[c] * beta) : 0.0f; z += p[c]; } z = fmaxf(wsf(z), 1e-20f);
        for (int c = 0; c < C; c++) { p[c] /= z; h -= p[c] * logf(fmaxf(p[c], 1e-20f)); } h = wsf(h); if (h > tg) lo = beta; else hi = beta; beta = hi >= 1e19f ? beta * 2 : (lo + hi) / 2;
    }
    for (int c = 0; c < C; c++) sb += p[c]; sb = wsf(sb);
    for (int c = 0; c < C; c++) { int k = ln + 32 * c; if (k < Kk) w[(i64)i * Kk + k] = (c == 0 ? mix * ws / ss : 0.0f) + (1.0f - mix) * p[c] / sb; }
}
K spare(const float* d, const int* idx, int Kk, int Ki, float pw, float* g, int n) {        // Ki: columns of idx
        // (distance to the 15th neighbour over the median of the same at the 15 nearest) ^ -pw, at most 1
    const int m = min(15, Kk); STRIDED(i, n) { float v[15]; for (int j = 0; j < m; j++) { float q = fmaxf(d[(i64)idx[i * Ki + j] * Kk + m - 1], 1e-30f); int s = j; while (s > 0 && v[s - 1] > q) { v[s] = v[s - 1]; s--; } v[s] = q; }
        g[i] = powf(fmaxf(fmaxf(d[i * Kk + m - 1], 1e-30f) / v[(m - 1) / 2], 1.0f), -pw); }
}
// ------------------------------------------------------------------------------------------------------------------ edges (_gpu_setup.symmetric_blend with b = 0)
template <class V> DEV void wbsort(int* k, V* v, int P) {       // bitonic sort of P = 2^m keys in shared memory by one warp
    int ln = threadIdx.x & 31; for (int q = 2; q <= P; q <<= 1) for (int s = q >> 1; s; s >>= 1) { __syncwarp(); for (int t = ln; t < P / 2; t += 32) { int a = (t & ~(s - 1)) * 2 + (t & (s - 1)), b = (s == q >> 1) ? (a ^ (q - 1)) : a + s; int x = k[a], y = k[b]; if (y < x) { k[a] = y; k[b] = x; V u = v[a]; v[a] = v[b]; v[b] = u; } } } __syncwarp();
}
// row i of the renumbered lists, sorted by neighbour
K grow(const u32* order, const u32* inv, const int* idx, const float* w, int n, int Kk, int Ki, int Kw, int* sc, float* sw) {       // the first Kk of Ki columns of idx and of Kw of w

    __shared__ int k_[4][256]; __shared__ float v_[4][256]; int q = threadIdx.x >> 5, ln = threadIdx.x & 31, i = WARP_ID; if (i >= n) return; int *k = k_[q]; float* v = v_[q]; i64 o = (i64)order[i] * Ki, ow = (i64)order[i] * Kw; int P = 1; while (P < Kk) P <<= 1;
    for (int c = ln; c < P; c += 32) { k[c] = c < Kk ? (int)inv[idx[o + c]] : 0x7FFFFFFF; v[c] = c < Kk ? w[ow + c] : 0.0f; } wbsort(k, v, P); for (int c = ln; c < Kk; c += 32) { sc[(i64)i * Kk + c] = k[c]; sw[(i64)i * Kk + c] = v[c]; }
}
// (w_ij + w_ji) / 2 of every listed edge, negative when j does not list i; acc: number of those, sum of w
K gmatch(const int* sc, const float* sw, int n, int Kk, float* sv, double* acc) {
    double one = 0, s = 0; STRIDED(e, (i64)n * Kk) { int i = (int)(e / Kk), j = sc[e], lo = 0, hi = Kk - 1; const int* r = sc + (i64)j * Kk; while (lo < hi) { int m = (lo + hi) >> 1; if (r[m] < i) lo = m + 1; else hi = m; } float w = sw[e]; s += w; if (r[lo] == i) sv[e] = 0.5f * (w + sw[(i64)j * Kk + lo]); else { sv[e] = -0.5f * w; one += 1; } }
    __shared__ double sh[32]; one = bsumd(one, sh); __syncthreads(); s = bsumd(s, sh); if (!threadIdx.x) { atomicAdd(acc, one); atomicAdd(acc + 1, s); }
}
K gcount(const int* sc, const float* sv, int n, int Kk, float least, u32* cnt, u32* fwd) { STRIDED(e, (i64)n * Kk) { float v = sv[e]; if (fabsf(v) > least) { u32 i = (u32)(e / Kk); atomicAdd(cnt + i, 1u); atomicAdd(fwd + i, 1u); if (v < 0) atomicAdd(cnt + sc[e], 1u); } } }
K gfill(const int* sc, const float* sv, int n, int Kk, float least, const u32* rp, u32* cur, int* col, float* ew) {      // cur: next free place of the row's edges from the other side (starts behind its own)
    int i = WARP_ID, ln = threadIdx.x & 31; if (i >= n) return; u32 at = rp[i];
    for (int c0 = 0; c0 < Kk; c0 += 32) { int c = c0 + ln; bool k = false; float v = 0; int j = 0; if (c < Kk) { v = sv[(i64)i * Kk + c]; j = sc[(i64)i * Kk + c]; k = fabsf(v) > least; } u32 m = __ballot_sync(~0u, k); if (k) { u32 p = at + __popc(m & ((1u << ln) - 1)); col[p] = j; ew[p] = fabsf(v); if (v < 0) { u32 z = rp[j] + atomicAdd(cur + j, 1u); col[z] = i; ew[z] = fabsf(v); } } at += __popc(m); }
}
K gsort(const u32* rp, int* col, float* ew, int n, int* big, int cap) {      // every row by neighbour; rows of more than 2048 edges are reported (big[0]: how many) and sorted by the caller
    __shared__ int k[2048]; __shared__ float v[2048]; int i = blockIdx.x; if (i >= n) return; u32 a = rp[i]; int L = rp[i + 1] - a, t = threadIdx.x, B = blockDim.x; if (L > 2048) { if (!t) { int q = atomicAdd(big, 1); if (q < cap) big[1 + q] = i; } return; } int P = 1; while (P < L) P <<= 1;
    for (int e = t; e < P; e += B) { k[e] = e < L ? col[a + e] : 0x7FFFFFFF; v[e] = e < L ? ew[a + e] : 0.0f; } __syncthreads();
    for (int q = 2; q <= P; q <<= 1) for (int s = q >> 1; s; s >>= 1) { for (int u = t; u < P / 2; u += B) { int x = (u & ~(s - 1)) * 2 + (u & (s - 1)), y = (s == q >> 1) ? (x ^ (q - 1)) : x + s; int c = k[x], d = k[y]; if (d < c) { k[x] = d; k[y] = c; float f = v[x]; v[x] = v[y]; v[y] = f; } } __syncthreads(); }
    for (int e = t; e < L; e += B) { col[a + e] = k[e]; ew[a + e] = v[e]; }
}
K u2l(const u32* a, i64* b, int n) { STRIDED(i, n) b[i] = a[i]; }
// ------------------------------------------------------------------------------------------------------------------ duplicates: hash of the rows, table with the first row of every hash
DEV unsigned long long smix(unsigned long long z) { z += 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
K rowhash(const float* x, int n, int D, unsigned long long* tab, int* rep, u32* slot, u32 mask, u32* cnt) {      // cnt: distinct hashes, rows equal to row 0, values that are not finite
    int i = WARP_ID, ln = threadIdx.x & 31; if (i >= n) return; unsigned long long h = 0; int ne = 0, bad = 0; for (int d = ln; d < D; d += 32) { float v = x[(i64)i * D + d]; h += (unsigned long long)(i64)(int)__float_as_uint(v + 0.0f) * (smix(d) | 1); ne |= !(v == x[d]); bad |= !isfinite(v); }
    for (int o = 16; o; o >>= 1) h += __shfl_xor_sync(~0u, h, o); bool same = !__any_sync(~0u, ne); int nb = __any_sync(~0u, bad); if (ln) return; if (same) atomicAdd(cnt + 1, 1u); if (nb) atomicAdd(cnt + 2, 1u); h = smix(h); if (!h) h = 1;
    for (u32 s = (u32)h & mask;; s = (s + 1) & mask) { unsigned long long q = atomicCAS(tab + s, 0ull, h); if (!q || q == h) { if (!q) atomicAdd(cnt, 1u); atomicMin(rep + s, i); slot[i] = s; return; } }
}
K rowrep(const int* rep, u32* slot, int n) { STRIDED(i, n) slot[i] = (u32)rep[slot[i]]; }
K submean(const float* x, const float* mu, float* y, int n, int D) { STRIDED(e, (i64)n * D) y[e] = x[e] - mu[e % D]; }
// ------------------------------------------------------------------------------------------------------------------ micro-centres (_gpu_emeans)
// g [m, Kc] = x . c: with C[k, D] = -|c|^2 / 2 added the largest entry of a row is the nearest centre; adds the row to that centre's sum
K emacc(const float* g, const float* x, const u32* ix, const float* mu, float* sm, float* cnt, i64* lab, const float* C, int m, int Kc, int D, i64 r0) {
    int i = WARP_ID, ln = threadIdx.x & 31; if (i >= m) return; float best = -INFINITY; int arg = Kc; const float* r = g + (i64)i * Kc; for (int k = ln; k < Kc; k += 32) { float v = r[k] + C[(i64)k * (D + 1) + D]; if (v > best) { best = v; arg = k; } }
    float bm = wmx(best); int a = best == bm ? arg : Kc; for (int o = 16; o; o >>= 1) a = min(a, __shfl_xor_sync(~0u, a, o)); if (a >= Kc) a = 0; if (lab && !ln) lab[r0 + i] = a; if (!ln) atomicAdd(cnt + a, 1.0f); i64 q = ix ? ix[i] : r0 + i; for (int d = ln; d < D; d += 32) atomicAdd(sm + (i64)a * D + d, x[q * D + d] - mu[d]);
}
K emupd(float* N, float* S, float* C, float* sm, float* cnt, float al, int Kc, int D) {
    int k = WARP_ID, ln = threadIdx.x & 31; if (k >= Kc) return; float nk = (1.0f - al) * N[k] + al * cnt[k], q = 0; __syncwarp();
    for (int d = ln; d < D; d += 32) { float s = (1.0f - al) * S[(i64)k * D + d] + al * sm[(i64)k * D + d], c = s / fmaxf(nk, 1e-10f); S[(i64)k * D + d] = s; C[(i64)k * (D + 1) + d] = c; sm[(i64)k * D + d] = 0; q += c * c; } q = wsf(q); __syncwarp(); if (!ln) { N[k] = nk; cnt[k] = 0; C[(i64)k * (D + 1) + D] = -0.5f * q; }
}
K eminit(const float* x, const u32* o, const float* mu, float* N, float* S, float* C, int Kc, int D) {
    int k = WARP_ID, ln = threadIdx.x & 31; if (k >= Kc) return; float q = 0; for (int d = ln; d < D; d += 32) { float c = x[(i64)o[k] * D + d] - mu[d]; C[(i64)k * (D + 1) + d] = c; S[(i64)k * D + d] = c * 1e-10f; q += c * c; } q = wsf(q); if (!ln) { N[k] = 1e-10f; C[(i64)k * (D + 1) + D] = -0.5f * q; }
}
K emerr(const float* x, const float* mu, const float* C, const i64* lab, float* err, int n, int D) { int i = WARP_ID, ln = threadIdx.x & 31; if (i >= n) return; float s = 0; i64 a = lab[i]; for (int d = ln; d < D; d += 32) { float e = x[(i64)i * D + d] - mu[d] - C[a * (D + 1) + d]; s += e * e; } s = wsf(s); if (!ln) err[i] = s; }
K emend(const float* sm, const float* cnt, const float* mu, float* c, int Kc, int D) { STRIDED(e, (i64)Kc * D) { int k = (int)(e / D), d = (int)(e % D); c[e] = cnt[k] > 0 ? sm[e] / fmaxf(cnt[k], 1.0f) + mu[d] : 0.0f; } }
// ------------------------------------------------------------------------------------------------------------------ tables of the centres
K cdist2(const float* c, int k, int D, double* out) {      // exact differences, float64 sums; symmetric, zero diagonal
    int i = WARP_ID, ln = threadIdx.x & 31; if (i >= k) return; if (!ln) out[(i64)i * k + i] = 0; for (int j = i + 1; j < k; j++) { double s = 0; for (int d = ln; d < D; d += 32) { double e = (double)c[(i64)i * D + d] - (double)c[(i64)j * D + d]; s += e * e; } for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o); if (!ln) { s = sqrt(s); out[(i64)i * k + j] = s; out[(i64)j * k + i] = s; } }
}
K d2f(const double* a, float* b, i64 n) { STRIDED(i, n) b[i] = (float)a[i]; }
// _centre_geodesic: edges to the kg nearest centres, both directions; padded to a multiple of 32
K ginit(float* G, int kp) { STRIDED(e, (i64)kp * kp) G[e] = e / kp == e % kp ? 0.0f : INFINITY; }
K gedge(const double* dc, int k, int kg, float* G, int kp) {
    int i = WARP_ID, ln = threadIdx.x & 31; if (i >= k) return; double ld = -1; int li = -1; const double* r = dc + (i64)i * k;
    for (int q = 0; q < kg; q++) { double b = INFINITY; int a = k; for (int j = ln; j < k; j += 32) { double v = r[j]; if (j != i && (v > ld || (v == ld && j > li)) && v < b) { b = v; a = j; } }
        for (int o = 16; o; o >>= 1) { double u = __shfl_xor_sync(~0u, b, o); int z = __shfl_xor_sync(~0u, a, o); if (u < b || (u == b && z < a)) { b = u; a = z; } } if (a >= k) break; if (!ln) { G[(i64)i * kp + a] = (float)b; G[(i64)a * kp + i] = (float)b; } ld = b; li = a; }
}
K fw_diag(float* G, float* D, int k, int b) {
    __shared__ float A[32][32]; int t = threadIdx.x; for (int e = t; e < 1024; e += blockDim.x) A[e >> 5][e & 31] = G[(i64)(b + (e >> 5)) * k + b + (e & 31)]; __syncthreads();
    for (int v = 0; v < 32; v++) { float n[4]; int c = 0; for (int e = t; e < 1024; e += blockDim.x) n[c++] = fminf(A[e >> 5][e & 31], A[e >> 5][v] + A[v][e & 31]); __syncthreads(); c = 0; for (int e = t; e < 1024; e += blockDim.x) A[e >> 5][e & 31] = n[c++]; __syncthreads(); }
    for (int e = t; e < 1024; e += blockDim.x) { G[(i64)(b + (e >> 5)) * k + b + (e & 31)] = A[e >> 5][e & 31]; D[e] = A[e >> 5][e & 31]; }
}
K fw_cross(const float* G, const float* D, float* R_, float* C, int k, int b) {       // 256 threads
    __shared__ float P[32][32], Q[32][32]; int t = threadIdx.x, o = blockIdx.x * 32; bool col = blockIdx.y; for (int e = t; e < 1024; e += 256) { int i = e >> 5, j = e & 31; P[i][j] = col ? G[(i64)(o + i) * k + b + j] : G[(i64)(b + i) * k + o + j]; Q[i][j] = D[e]; } __syncthreads();
    for (int e = t; e < 1024; e += 256) { int i = e >> 5, j = e & 31; float m = P[i][j]; for (int v = 0; v < 32; v++) m = fminf(m, col ? P[i][v] + Q[v][j] : Q[i][v] + P[v][j]); if (col) C[(o + i) * 32 + j] = m; else R_[(i64)i * k + o + j] = m; }
}
K fw_rest(float* G, const float* R_, const float* C, int k) {
    __shared__ float P[32][32], Q[32][32]; int t = threadIdx.x, r = blockIdx.x * 32, o = blockIdx.y * 32; for (int e = t; e < 1024; e += 256) { P[e >> 5][e & 31] = C[(r + (e >> 5)) * 32 + (e & 31)]; Q[e >> 5][e & 31] = R_[(i64)(e >> 5) * k + o + (e & 31)]; } __syncthreads();
    for (int e = t; e < 1024; e += 256) { int i = e >> 5, j = e & 31; float m = G[(i64)(r + i) * k + o + j]; for (int v = 0; v < 32; v++) m = fminf(m, P[i][v] + Q[v][j]); G[(i64)(r + i) * k + o + j] = m; }
}
K unpad(const float* G, int kp, float* out, int k, u32* bad) { u32 b = 0; STRIDED(e, (i64)k * k) { float v = G[(e / k) * kp + e % k]; out[e] = v; b |= !isfinite(v); } if (b) atomicOr(bad, 1u); }
K submat(const float* A, i64 lda, const int* s, int m, float* B) { STRIDED(e, (i64)m * m) B[e] = A[s[e / m] * lda + s[e % m]]; }
// classical MDS: row means of d^2, the centred matrix over its trace; trace, division
K rowsq(const float* d, int k, double* r) { int i = WARP_ID; if (i >= k) return; double s = 0; for (int j = threadIdx.x & 31; j < k; j += 32) { float v = d[(i64)i * k + j]; s += v * v; } wsum(s, r + i); }
K dcent(const float* d, int k, const float* r, float m, float tr, float* b) { STRIDED(e, (i64)k * k) { float v = d[e]; b[e] = -0.5f * (v * v - r[e / k] - r[e % k] + m) / tr; } }
K dtrace(const float* a, int k, float* t) { double s = 0; for (int i = threadIdx.x; i < k; i += blockDim.x) s += a[(i64)i * k + i]; __shared__ double sh[32]; s = bsumd(s, sh); if (!threadIdx.x) *t = (float)s; }
K dscale(float* a, i64 n, const float* t) { float q = *t; STRIDED(i, n) a[i] = a[i] / q; }
// _smacof_kernel: one Guttman step for pair weights m_i m_j, wd_ij = d_ij m_j / M
K mkwd(const float* d, const float* m, float M, int k, float* wd) { STRIDED(e, (i64)k * k) { int i = (int)(e / k), j = (int)(e % k); wd[e] = i == j ? 0.0f : d[e] * (m[j] / M); } }
K smacof(const float2* y, const float* wd, float2* out, int n, float fl) {
    int i = WARP_ID; if (i >= n) return; float2 p = y[i]; float a = 0, b = 0; const float* w = wd + (i64)i * n; for (int j = threadIdx.x & 31; j < n; j += 32) { float2 q = y[j]; float u = p.x - q.x, v = p.y - q.y, f = fdiv(w[j], fmaxf(sqrtf(u * u + v * v), fl)); a += f * u; b += f * v; } a = wsf(a); b = wsf(b); if (!(threadIdx.x & 31)) out[i] = make_float2(a, b);
}
K fit2(const float* D, const float2* L, const float* m, int k, double* out) {       // weighted moments of (D, distance in the layout), weights m_i m_j, i != j; per warp
    double s[6] = {0, 0, 0, 0, 0, 0}; STRIDED(e, (i64)k * k) { int i = (int)(e / k), j = (int)(e % k); if (i == j) continue; float u = L[i].x - L[j].x, v = L[i].y - L[j].y; double w = (double)m[i] * m[j], a = D[e], b = sqrtf(u * u + v * v); s[0] += w; s[1] += w * a; s[2] += w * b; s[3] += w * a * a; s[4] += w * b * b; s[5] += w * a * b; }
    for (int c = 0; c < 6; c++) wsum(s[c], out + 6 * WARP_ID + c);
}
K blendg(const float* d, const float* G, float a, float b, float* o, i64 n) { STRIDED(i, n) o[i] = a * d[i] + b * G[i]; }
// ------------------------------------------------------------------------------------------------------------------ local offsets: ridge maps from the m nearest centres
// (X'X + l I)^-1 X'Y = X'(X X' + l I)^-1 Y: a system of m <= 16 unknowns per centre in place of one of D; Cholesky in float64
K loffA(const float* c, const float2* cy, const double* dc, int k, int D, int m, float* A) {
    const int MM = 16; __shared__ float X[MM][256]; __shared__ int nb[MM]; __shared__ double Gm[MM][MM], Z[MM][2], sh[32]; int i = blockIdx.x, t = threadIdx.x; if (i >= k) return; const double* r = dc + (i64)i * k;
    if (t < 32) { double ld = -1; int li = -1; for (int q = 0; q < m; q++) { double b = INFINITY; int a = k; for (int j = t; j < k; j += 32) { double v = r[j]; if ((v > ld || (v == ld && j > li)) && v < b) { b = v; a = j; } } for (int o = 16; o; o >>= 1) { double u = __shfl_xor_sync(~0u, b, o); int z = __shfl_xor_sync(~0u, a, o); if (u < b || (u == b && z < a)) { b = u; a = z; } } if (!t) nb[q] = a; ld = b; li = a; } }
    __syncthreads(); for (int e = t; e < m * D; e += blockDim.x) X[e / D][e % D] = c[(i64)nb[e / D] * D + e % D] - c[(i64)i * D + e % D]; __syncthreads();
    double tr = 0; for (int e = t; e < m * m; e += blockDim.x) { int a = e / m, b = e % m; double s = 0; for (int d = 0; d < D; d++) s += (double)X[a][d] * X[b][d]; Gm[a][b] = s; if (a == b) tr += s; } tr = bsumd(tr, sh); __syncthreads();
    if (!t) { double l = 1e-2 * tr / D + 1e-6; for (int a = 0; a < m; a++) { Gm[a][a] += l; Z[a][0] = (double)cy[nb[a]].x - cy[i].x; Z[a][1] = (double)cy[nb[a]].y - cy[i].y; }
        for (int a = 0; a < m; a++) { for (int b = 0; b <= a; b++) { double s = Gm[a][b]; for (int q = 0; q < b; q++) s -= Gm[a][q] * Gm[b][q]; Gm[a][b] = a == b ? sqrt(s) : s / Gm[b][b]; } }
        for (int z = 0; z < 2; z++) { for (int a = 0; a < m; a++) { double s = Z[a][z]; for (int q = 0; q < a; q++) s -= Gm[a][q] * Z[q][z]; Z[a][z] = s / Gm[a][a]; } for (int a = m - 1; a >= 0; a--) { double s = Z[a][z]; for (int q = a + 1; q < m; q++) s -= Gm[q][a] * Z[q][z]; Z[a][z] = s / Gm[a][a]; } } }
    __syncthreads(); for (int d = t; d < D; d += blockDim.x) { double u = 0, v = 0; for (int a = 0; a < m; a++) { u += X[a][d] * Z[a][0]; v += X[a][d] * Z[a][1]; } A[((i64)i * D + d) * 2] = (float)u; A[((i64)i * D + d) * 2 + 1] = (float)v; }
}
K loffy(const float* x, const float* c, const float2* cy, const i64* as, const float2* A, float2* y, int n, int D) {
    int i = WARP_ID, ln = threadIdx.x & 31; if (i >= n) return; i64 a = as[i]; float u = 0, v = 0; for (int d = ln; d < D; d += 32) { float e = x[(i64)i * D + d] - c[a * D + d]; float2 q = A[a * D + d]; u += e * q.x; v += e * q.y; } u = wsf(u); v = wsf(v); if (!ln) y[i] = make_float2(cy[a].x + u, cy[a].y + v);
}
// ------------------------------------------------------------------------------------------------------------------ clusterings of the centres (_gpu_cluster.Clusterings): J at a time
K plloyd(const float* c, const float* w, const float* C, const int* kls, int k, int J, int Kp, int D, int* a, float* S, float* W) {
    int q = WARP_ID, ln = threadIdx.x & 31; if (q >= J * k) return; int j = q / k, i = q % k, kl = kls[j]; const float *x = c + (i64)i * D, *Cj = C + (i64)j * Kp * D; float best = INFINITY; int arg = kl;
    for (int b = ln; b < kl; b += 32) { float s = 0; for (int d = 0; d < D; d++) { float e = x[d] - Cj[(i64)b * D + d]; s += e * e; } if (s < best) { best = s; arg = b; } } float bm = wmn(best); int g = best == bm ? arg : kl; for (int o = 16; o; o >>= 1) g = min(g, __shfl_xor_sync(~0u, g, o)); if (g >= kl) g = 0;
    if (!ln) { a[q] = g; atomicAdd(W + j * Kp + g, w[i]); } for (int d = ln; d < D; d += 32) atomicAdd(S + ((i64)j * Kp + g) * D + d, x[d] * w[i]);
}
K pupd(float* C, float* S, float* W, i64 m, int D, int clear) { int q = WARP_ID, ln = threadIdx.x & 31; if (q >= m) return; float w = W[q]; __syncwarp(); for (int d = ln; d < D; d += 32) { if (w > 0) C[(i64)q * D + d] = S[(i64)q * D + d] / w; S[(i64)q * D + d] = 0; } __syncwarp(); if (clear && !ln) W[q] = 0; }
K ptgt(const float* C, const float* W, int J, int Kp, int D, float* T, double* sum) {       // sqrt of the distances between non-empty clusters; sum [J, 2]: their sum and number (both directions)
    int q = WARP_ID, ln = threadIdx.x & 31; if (q >= J * Kp) return; int j = q / Kp, a = q % Kp; double s = 0, m = 0; const float *x = C + (i64)q * D, *Cj = C + (i64)j * Kp * D, *w = W + j * Kp;
    for (int b = ln; b < Kp; b += 32) { float v = -1; if (a != b && w[a] > 0 && w[b] > 0) { float r = 0; for (int d = 0; d < D; d++) { float e = x[d] - Cj[(i64)b * D + d]; r += e * e; } v = sqrtf(sqrtf(r)); s += v; m += 1; } T[(i64)q * Kp + b] = v; }
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); m += __shfl_xor_sync(~0u, m, o); } if (!ln) { atomicAdd(sum + 2 * j, s); atomicAdd(sum + 2 * j + 1, m); }
}
K pcent(float* T, int J, int Kp, const float* mean, double* sq) { int q = WARP_ID, ln = threadIdx.x & 31; if (q >= J * Kp) return; int j = q / Kp; double s = 0; for (int b = ln; b < Kp; b += 32) { float v = T[(i64)q * Kp + b]; v = v < 0 ? 0.0f : v - mean[j]; T[(i64)q * Kp + b] = v; s += (double)v * v; } for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o); if (!ln) atomicAdd(sq + j, s); }
K plab(const int* a, const i64* as, const u32* p0, const u32* s0, const u32* dst, int k, int J, int n, int* lab, int* perm) {        // labels of the points; the members of every cluster, centre after centre (p0: the points by centre, s0: where a centre starts in it)
    STRIDED(e, (i64)J * n) { int j = (int)(e / n), i = (int)(e % n); lab[e] = a[(i64)j * k + as[i]]; u32 p = p0[i]; i64 c = as[p]; perm[(i64)j * n + dst[(i64)j * k + c] + (i - s0[c])] = (int)p; }
}
K labof(const i64* a, const i64* m, i64* out, int n) { STRIDED(i, n) out[i] = a[m[i]]; }
K bincnt(const i64* a, float* c, int n) { STRIDED(i, n) atomicAdd(c + a[i], 1.0f); }
// index lists in b bits per entry (b: bits of n - 1), the first m of Kk columns; a row takes W = ceil(m b / 32) words
K nbpack(const u32* a, u32* p, int n, int Kk, int m, int b, int W) { STRIDED(e, (i64)n * W) { i64 i = e / W; int w = (int)(e - i * W), lo = w * 32; u32 z = 0; for (int k = lo / b; k < m && k * b < lo + 32; k++) { u32 v = a[i * Kk + k]; int s = k * b - lo; z |= s >= 0 ? v << s : v >> -s; } p[e] = z; } }
K nbunpack(const u32* p, u32* a, int n, int m, int b, int W) { STRIDED(e, (i64)n * m) { i64 i = e / m; int k = (int)(e - i * m), at = k * b, w = at >> 5, s = at & 31; const u32* r = p + i * W; u32 v = r[w] >> s; if (s + b > 32) v |= r[w + 1] << (32 - s); a[e] = v & (b == 32 ? ~0u : (1u << b) - 1); } }
K cut4(const u32* a, u32* b, int n, int Kk, int m) { STRIDED(e, (i64)n * m) { i64 i = e / m; b[e] = a[i * Kk + (e - i * m)]; } }        // the first m columns
K emseed(const float* x, const float* mu, float* C, const int* ks, const int* rows, int m, int D) { STRIDED(e, (i64)m * D) { int q = (int)(e / D), d = (int)(e % D); C[(i64)ks[q] * (D + 1) + d] = x[(i64)rows[q] * D + d] - mu[d]; } }
K cnorm(float* C, int Kc, int D) { int k = WARP_ID, ln = threadIdx.x & 31; if (k >= Kc) return; float q = 0; for (int d = ln; d < D; d += 32) { float c = C[(i64)k * (D + 1) + d]; q += c * c; } q = wsf(q); if (!ln) C[(i64)k * (D + 1) + D] = -0.5f * q; }
K stat2(const float2* y, double* out, int n) { double a = 0, b = 0; STRIDED(i, n) { float2 p = y[i]; a += (double)p.x + p.y; b += (double)p.x * p.x + (double)p.y * p.y; } wsum(a, out + 2 * WARP_ID); wsum(b, out + 2 * WARP_ID + 1); }
K l2u(const i64* a, u32* k, u32* v, int n) { STRIDED(i, n) { k[i] = (u32)a[i]; v[i] = (u32)i; } }
K rowmean(const float* d, int k, double* r) { int i = WARP_ID; if (i >= k) return; double s = 0; for (int j = threadIdx.x & 31; j < k; j += 32) s += d[(i64)i * k + j]; wsum(s / k, r + i); }
// place of the nearest of Kc sample points (its rank rk along a chain of near samples): the key of the order in which the half precision copy is stored
K kkey(const float* g, const float* c2, const u32* rk, u32* key, u32* val, int m, int Kc, int r0) { int i = WARP_ID, ln = threadIdx.x & 31; if (i >= m) return; float b = -INFINITY; int a = 0; for (int j = ln; j < Kc; j += 32) { float v = g[(i64)i * Kc + j] - 0.5f * c2[j]; if (v > b) { b = v; a = j; } }
    float z = wmx(b); int w = __ffs(__ballot_sync(~0u, b == z)) - 1; if (w < 0) w = 0; a = __shfl_sync(~0u, a, w); if (!ln) { key[r0 + i] = rk[a]; val[r0 + i] = (u32)(r0 + i); } }
// largest |x| as bits (NaN and infinity come out at or above 0x7F800000)
K absmax(const float* x, double* out, i64 n) { u32 m = 0; STRIDED(i, n) { u32 b = __float_as_uint(x[i]) & 0x7FFFFFFFu; m = m > b ? m : b; } for (int o = 16; o; o >>= 1) { u32 b = __shfl_xor_sync(~0u, m, o); m = m > b ? m : b; } if (!(threadIdx.x & 31)) out[WARP_ID] = m; }
