// The window polish (_wpolish / _wpolk) and the balanced k-d order.
K rotc(const float2* y, float c, float s, int col, u32* k, u32* v, int n) {        // sort keys of coordinate `col` of y R, R = [[c, -s], [s, c]]
    STRIDED(i, n) { float q = col ? -y[i].x * s + y[i].y * c : y[i].x * c + y[i].y * s; u32 b = __float_as_uint(q + 0.0f); k[i] = b >> 31 ? ~b : b | 0x80000000u; v[i] = (u32)i; }
}
DEV void kdgrp(int s, int n, int lev, int& g, int& z, int& id) { g = 0; z = n; id = 0; for (int l = 0; l < lev; l++) { int h = (z + 1) >> 1; id <<= 1; if (s < g + h) z = h; else { g += h; z -= h; id |= 1; } } }       // group of slot s: start, size, number
K kd_side(const u32* O, unsigned char* side, int n, int lev) { STRIDED(s, n) { int g, z, id; kdgrp((int)s, n, lev, g, z, id); side[O[s]] = 2 * ((int)s - g) >= z; } }
K kd_cnt(const u32* O, const unsigned char* side, u32* cnt, int n) { int b0 = blockIdx.x * 1024; u32 c = 0; for (int s = b0 + threadIdx.x; s < min(n, b0 + 1024); s += blockDim.x) c += side[O[s]]; __shared__ u32 t; if (!threadIdx.x) t = 0; __syncthreads(); atomicAdd(&t, c); __syncthreads(); if (!threadIdx.x) cnt[blockIdx.x] = t; }
K kd_move(const u32* O, const unsigned char* side, const u32* cnt, const u32* ups, u32* out, int n, int lev) {      // stable partition of the other axis' order inside every group; ups[id]: upper points in the groups before
    typedef cub::BlockScan<u32, 256> Sc; __shared__ typename Sc::TempStorage ts; int b0 = blockIdx.x * 1024, t = threadIdx.x; u32 q[4], x[4], o[4]; for (int e = 0; e < 4; e++) { int s = b0 + t * 4 + e; o[e] = s < n ? O[s] : 0; q[e] = s < n ? side[o[e]] : 0; } Sc(ts).ExclusiveSum(q, x);
    for (int e = 0; e < 4; e++) { int s = b0 + t * 4 + e; if (s >= n) break; int g, z, id; kdgrp(s, n, lev, g, z, id); int up = (int)(cnt[blockIdx.x] + x[e] - ups[id]); out[q[e] ? g + ((z + 1) >> 1) + up : s - up] = o[e]; }
}
K nrm2(const float* x, const float* mu, int n, int D, float* s2) { int i = WARP_ID, ln = threadIdx.x & 31; if (i >= n) return; float s = 0; for (int d = ln; d < D; d += 32) { float v = x[(i64)i * D + d] - mu[d]; s += v * v; } s = wsf(s); if (!ln) s2[i] = s; }
struct WRows { const float* x; const u32* o; const float* mu; int r0, s, D; DEV float operator()(int r, int k) const { r += r0; return r < s ? x[(i64)o[r] * D + k] - mu[k] : 0.0f; } };
DEV int wstart(int w, int n, int s) { return min(w * s, n - s); }          // window w of the order; the last one holds the last s points
// squared data distances of all pairs of a window (|a|^2 + |b|^2 - 2 a.b in float32, as there); block x: one tile of the upper triangle, y: the window
K wdist(const float* x, const u32* order, const float* mu, const float* s2, int n, int D, int s, int w0, float* d2) {
    int T = (s + 63) / 64, q = blockIdx.x, ta = 0; while (q >= T - ta) { q -= T - ta; ta++; } int r0 = ta * 64, c0 = (ta + q) * 64, tr = (threadIdx.x >> 4) * 4, tc = (threadIdx.x & 15) * 4; const u32* o = order + wstart(w0 + blockIdx.y, n, s); float acc[4][4]; WRows a = {x, o, mu, r0, s, D}, b = {x, o, mu, c0, s, D}; tile_(a, b, D, acc);
    float* W = d2 + (i64)blockIdx.y * s * s; for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) { int r = r0 + tr + i, c = c0 + tc + j; if (r < s && c < s) { float v = fmaxf(s2[o[r]] + s2[o[c]] - 2.0f * acc[i][j], 0.0f); W[(i64)r * s + c] = v; if (q) W[(i64)c * s + r] = v; } }
}
// per row: repulsion weights (in place of the distances), k nearest of the window, their fuzzy weights, the row's part of nu
K wprep(float* d2, int m, int s, int k, float far, int* ids, float* wt, float* nup) {
    __shared__ float V_[4][1024]; int q = threadIdx.x >> 5, ln = threadIdx.x & 31, w = WARP_ID; if (w >= m) return; float *V = V_[q], *r = d2 + (i64)w * s; int me = w % s; float a = 0, b = 0; for (int j = ln; j < s; j += 32) { float v = r[j]; V[j] = v; float D = sqrtf(v); a += D; b += D * D; } a = wsf(a); b = wsf(b); __syncwarp();
    float mu = a / (float)(s - 1), sd = sqrtf(fmaxf(b / (float)(s - 1) - mu * mu, 1e-20f)); for (int j = ln; j < s; j += 32) r[j] = far > 0 ? fminf(1.0f + fmaxf(far * (sqrtf(V[j]) - mu) / sd, 0.0f), 4.0f) : 1.0f;
    float ld = -1, mine = INFINITY; int li = -1; float first = 0, last = 0;
    for (int e = 0; e < k; e++) { float bd = INFINITY; int bi = s; for (int j = ln; j < s; j += 32) { float v = V[j]; if (j != me && (v > ld || (v == ld && j > li)) && v < bd) { bd = v; bi = j; } } float z = wmn(bd); int g = bd == z ? bi : s; for (int o = 16; o; o >>= 1) g = min(g, __shfl_xor_sync(~0u, g, o)); ld = z; li = g; float dk = sqrtf(z); if (ln == e) mine = dk; if (!e) first = dk; last = dk; if (!ln) ids[(i64)w * k + e] = g; }
    bool in = ln < k; float x = in ? fmaxf(mine - first, 0.0f) : 0.0f, lo = 1e-6f, hi = fmaxf(fmaxf(last - first, 0.0f), 1e-3f) * 8.0f, tg = (float)log2((double)max(k, 2)); for (int t = 0; t < 16; t++) { float mid = (lo + hi) / 2, v = wsf(in ? expf(-x / mid) : 0.0f); if (v < tg) lo = mid; else hi = mid; }
    float f = in ? expf(-x / ((lo + hi) / 2)) : 0.0f, fs = fmaxf(wsf(f), 1e-30f); if (in) wt[(i64)w * k + ln] = f / fs;
    bool u = ln < k - 1; float lg = u ? fmaxf(logf(fmaxf(last, 1e-12f) / fmaxf(mine, 1e-12f)), 0.0f) : 0.0f, ok = u && mine > 2e-3f * last ? 1.0f : 0.0f, dim = wsf(ok) / fmaxf(wsf(lg * ok), 1e-9f), v = 2.0f / fmaxf(dim, 2.0f); if (!ln) nup[w] = fminf(v * v, 1.0f);
}
// _window_step from the calibration of the scale on: one block per window, all optimisation steps
K wsteps(const float2* y, const u32* order, const float* rw, const int* ids, const float* wt, const float* nup, float2* out, int n, int s, int w0, int k, int nst, int cal, float tether, float lr, float repw) {
    const int B = blockDim.x, t = threadIdx.x, M = 4; __shared__ float2 z[1024], at[1024]; __shared__ double sh[32]; __shared__ float g0, g1, g2; int w = blockIdx.x, W = w0 + w, a0 = wstart(W, n, s); const u32* o = order + a0; float2 z0[M], mo[M], q[M]; float v[M]; const int C = (s - t + B - 1) / B;
#define OWN(e, i) for (int e = 0, i = t; e < C; e++, i += B)
    double sx = 0, sy = 0, nv = 0; OWN(e, i) { q[e] = y[o[i]]; sx += q[e].x; sy += q[e].y; nv += nup[(i64)w * s + i]; }
    sx = bsumd(sx, sh); if (!t) g0 = (float)(sx / s); __syncthreads(); sy = bsumd(sy, sh); if (!t) g1 = (float)(sy / s); __syncthreads(); nv = bsumd(nv, sh); if (!t) g2 = (float)(nv / s); __syncthreads(); float cx = g0, cy = g1, nu = 1.0f + g2;
    double r = 0; OWN(e, i) { q[e].x -= cx; q[e].y -= cy; z[i] = q[e]; r += q[e].x * q[e].x + q[e].y * q[e].y; } __syncthreads(); r = bsumd(r, sh); if (!t) g0 = (float)(r / s); __syncthreads(); float h = sqrtf(fmaxf(g0 * ((float)k / (float)s), 1e-12f)), lo = logf(h) - 3, hi = logf(h) + 3;
    for (int c = 0; c < cal; c++) { float mid = (lo + hi) / 2, sc = expf(-2 * mid); double ms = 0; OWN(e, i) { float u = 0; for (int j = 0; j < s; j++) { float2 p = z[j]; float a = q[e].x - p.x, b = q[e].y - p.y; u += rcpa(1.0f + (a * a + b * b) * sc); } ms += (double)u - 1.0; } ms = bsumd(ms, sh); __syncthreads(); if (!t) g0 = (float)(ms / s); __syncthreads(); if (g0 > (float)k) hi = mid; else lo = mid; __syncthreads(); }
    h = expf((lo + hi) / 2); OWN(e, i) { z0[e] = make_float2(q[e].x / h, q[e].y / h); mo[e] = make_float2(0, 0); v[e] = 0; } __syncthreads(); OWN(e, i) z[i] = z0[e];
    for (int st = 0; st < nst; st++) {
        OWN(e, i) at[i] = make_float2(0, 0); __syncthreads(); double qs = 0; float2 rs[M];
        OWN(e, i) { float2 p = z[i]; float a0_ = 0, a1_ = 0; const int* id = ids + ((i64)w * s + i) * k; const float* ww = wt + ((i64)w * s + i) * k;
            for (int c = 0; c < k; c++) { int j = id[c]; float2 u = z[j]; float a = p.x - u.x, b = p.y - u.y, lr_ = lg2a(fmaxf(a * a + b * b, 1e-12f)), f = ww[c] * nu * ex2a((nu - 1.0f) * lr_) * rcpa(1.0f + ex2a(nu * lr_)), fx = f * a, fy = f * b; a0_ += fx; a1_ += fy; atomicAdd(&at[j].x, -fx); atomicAdd(&at[j].y, -fy); }
            atomicAdd(&at[i].x, a0_); atomicAdd(&at[i].y, a1_); const float* rr = rw + ((i64)w * s + i) * s; float x0 = 0, x1 = 0, qq = 0;
            for (int j = 0; j < s; j++) { float2 u = z[j]; float a = p.x - u.x, b = p.y - u.y, r_ = fmaxf(a * a + b * b, 1e-12f), pw = ex2a((nu - 1.0f) * lg2a(r_)), g = j == i ? 0.0f : rcpa(1.0f + pw * r_); qq += g; g = nu * pw * g * g * rr[j]; x0 += g * a; x1 += g * b; } rs[e] = make_float2(x0, x1); qs += qq; }
        qs = bsumd(qs, sh); __syncthreads(); if (!t) g0 = repw / fmaxf((float)(qs / s), 1e-6f); __syncthreads(); float cw = g0, x = (float)st / nst, al = lr * (1.0f - x * x);
        OWN(e, i) { float2 p = z[i]; float f0 = at[i].x - cw * rs[e].x + tether * (p.x - z0[e].x), f1 = at[i].y - cw * rs[e].y + tether * (p.y - z0[e].y); mo[e].x = 0.8f * mo[e].x + 0.2f * f0; mo[e].y = 0.8f * mo[e].y + 0.2f * f1; v[e] = 0.95f * v[e] + 0.05f * (f0 * f0 + f1 * f1); float dn = sqrtf(v[e]) + 1e-6f; rs[e] = make_float2(p.x - al * mo[e].x / dn, p.y - al * mo[e].y / dn); }
        __syncthreads(); OWN(e, i) z[i] = rs[e]; __syncthreads();
    }
    OWN(e, i) if (a0 + i >= W * s) out[o[i]] = make_float2(z[i].x * h + cx, z[i].y * h + cy);        // the last window moves only the points no other window holds
}
