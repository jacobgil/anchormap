// New rows on a fitted 3-D map; the 3-D forms of tf.cuh's tfread, tfplace, tfscale and tfdense
struct TField3 { const float4* v; const float4* src; const int* start; float lo[3], hi[3], clo[3], h, z, ics, r0sq, idr, r1sq; int G[3], nc[3], n; };
DEV float4 tfread3(const TField3& f, const float* y) {        // the four sums (k; k^2 d) at a position; to be called by a whole warp
    int i[3]; float a[3], s[4] = {0, 0, 0, 0}; for (int d = 0; d < 3; d++) { float u = fminf(fmaxf((y[d] - f.lo[d]) / f.h, 0.0f), f.G[d] - 1.0f); i[d] = min((int)u, f.G[d] - 2); a[d] = u - i[d]; }
    const float4* p = f.v + ((i64)i[0] * f.G[1] + i[1]) * f.G[2] + i[2]; for (int c = 0; c < 8; c++) { int x = c >> 2, q = c >> 1 & 1, r = c & 1; float w = (x ? a[0] : 1 - a[0]) * (q ? a[1] : 1 - a[1]) * (r ? a[2] : 1 - a[2]); float4 g = p[((i64)x * f.G[1] + q) * f.G[2] + r]; s[0] += w * g.x; s[1] += w * g.y; s[2] += w * g.z; s[3] += w * g.w; }
    int l = threadIdx.x & 31, c[3]; float t[4] = {0, 0, 0, 0}; for (int d = 0; d < 3; d++) c[d] = (int)fminf(fmaxf(floorf((y[d] - f.clo[d]) * f.ics), -3.0f), f.nc[d] + 2.0f); int a2 = max(c[2] - 2, 0), b2 = min(c[2] + 2, f.nc[2] - 1);
    if (a2 <= b2) for (int e = max(c[0] - 2, 0); e <= min(c[0] + 2, f.nc[0] - 1); e++) for (int g = max(c[1] - 2, 0); g <= min(c[1] + 2, f.nc[1] - 1); g++) { i64 row = ((i64)e * f.nc[1] + g) * f.nc[2]; int re = f.start[row + b2 + 1];
        for (int j = f.start[row + a2] + l; j < re; j += 32) { float4 w = f.src[j]; float d0 = y[0] - w.x, d1 = y[1] - w.y, d2 = y[2] - w.z, r2 = d0 * d0 + d1 * d1 + d2 * d2; if (r2 < f.r1sq) { float k = 1.0f / (1.0f + r2), u = fminf(fmaxf((r2 - f.r0sq) * f.idr, 0.0f), 1.0f), kw = k * (1.0f - u * u * u * (u * (6.0f * u - 15.0f) + 10.0f)), kk = kw * k; t[0] += kw; t[1] += kk * d0; t[2] += kk * d1; t[3] += kk * d2; } } }
    return make_float4(s[0] + wsm(t[0]), s[1] + wsm(t[1]), s[2] + wsm(t[2]), s[3] + wsm(t[3]));
}
K tfread3_(const float* y, float4* out, int m, TField3 f) { int i = WARP_ID; if (i >= m) return; float p[3] = {y[3 * i], y[3 * i + 1], y[3 * i + 2]}; float4 s = tfread3(f, p); if (!(threadIdx.x & 31)) out[i] = s; }
K tfstart3(const int* I, const float* P, const float* yr, float* y, int m, int k) { STRIDED(i, m) { double s[3] = {0, 0, 0}; for (int c = 0; c < k; c++) { float w = P[i * k + c]; const float* q = yr + 3 * (i64)I[i * k + c]; for (int d = 0; d < 3; d++) s[d] += w * q[d]; } for (int d = 0; d < 3; d++) y[3 * i + d] = (float)s[d]; } }
K tfplace3(const int* I, const float* P, const float* yr, float* yy, int m, int k, int iters, float ex, float mom, float lr, float mx, TField3 f) {        // step 3 from the position in yy
    int i = WARP_ID, l = threadIdx.x & 31; if (i >= m) return; const int M = 8, C = min(M, (k + 31) / 32); float q[M][3], w[M], y[3], v[3] = {0, 0, 0}, g[3] = {1, 1, 1}; for (int d = 0; d < 3; d++) y[d] = yy[3 * i + d];
    for (int c = 0; c < M; c++) { int e = l + 32 * c; w[c] = 0; for (int d = 0; d < 3; d++) q[c][d] = 0; if (e < k) { w[c] = P[(i64)i * k + e]; const float* b = yr + 3 * (i64)I[(i64)i * k + e]; for (int d = 0; d < 3; d++) q[c][d] = b[d]; } }
    for (int t = 0; t < iters; t++) {
        float s[3] = {0, 0, 0}; for (int c = 0; c < C; c++) { float d0 = y[0] - q[c][0], d1 = y[1] - q[c][1], d2 = y[2] - q[c][2], u = w[c] / (1.0f + (d0 * d0 + d1 * d1 + d2 * d2)); s[0] += u * d0; s[1] += u * d1; s[2] += u * d2; }
        float4 r4 = tfread3(f, y); float r[3] = {r4.y, r4.z, r4.w}, nn = 0; for (int d = 0; d < 3; d++) { float h = ex * wsm(s[d]) - r[d] / f.z; g[d] = fmaxf((h > 0) != (v[d] > 0) ? g[d] + 0.2f : g[d] * 0.8f, 0.01f); v[d] = mom * v[d] - lr * g[d] * h; nn += v[d] * v[d]; }
        float c = fminf(mx / fmaxf(sqrtf(nn), 1e-12f), 1.0f); for (int d = 0; d < 3; d++) { v[d] *= c; y[d] = fminf(fmaxf(y[d] + v[d], f.lo[d]), f.hi[d]); } }
    if (!l) for (int d = 0; d < 3; d++) yy[3 * i + d] = y[d];
}
K tfscale3(const float* yr, const int* mem, float* h, int L, int W, int S, double kk) {        // as tfscale
    __shared__ double part[4]; __shared__ float sm[64][3]; int b = blockIdx.x, t = threadIdx.x, w = t >> 5; if (b >= L) return; const int* M = mem + (i64)b * W; double c = 0, m1[3] = {0, 0, 0}, s2 = 0; auto sum = [&](double v) { wsum(v, part + w); __syncthreads(); double r = part[0] + part[1] + part[2] + part[3]; __syncthreads(); return r; };
    for (int e = t; e < W; e += 128) if (M[e] >= 0) { const float* p = yr + 3 * (i64)M[e]; c++; for (int d = 0; d < 3; d++) m1[d] += p[d]; } int cnt = (int)sum(c); for (int d = 0; d < 3; d++) m1[d] = sum(m1[d]) / cnt; for (int e = t; e < W; e += 128) if (M[e] >= 0) { const float* p = yr + 3 * (i64)M[e]; for (int d = 0; d < 3; d++) { double a = p[d] - m1[d]; s2 += a * a; } }
    double h0 = sqrt(fmax(sum(s2) / cnt * (kk / cnt), 1e-12)), lo = log(h0) - 3, hi = log(h0) + 3; if (t < S) for (int d = 0; d < 3; d++) sm[t][d] = yr[3 * (i64)M[(int)((i64)t * cnt / S)] + d]; __syncthreads();
    for (int r = 0; r < 8; r++) { double mid = (lo + hi) / 2, f = exp(-2 * mid), m = 0; for (int e = t; e < W; e += 128) if (M[e] >= 0) { const float* p = yr + 3 * (i64)M[e]; for (int s = 0; s < S; s++) { double q = 0; for (int d = 0; d < 3; d++) { double a = (double)sm[s][d] - p[d]; q += a * a; } m += 1.0 / (1.0 + q * f); } } if (sum(m) / S - 1.0 > kk) hi = mid; else lo = mid; }
    if (!t) h[b] = (float)exp((lo + hi) / 2);
}
K tfdense3(const int* I, const float* Q, const float* yr, const int* leaf, const float* h, float* y, int m, int K_, int k, int shift, double below) {        // as tfdense; rows whose local scale is not below `below` stay
    const int MX = 16; STRIDED(i, m) { const int* a = I + i * K_; const float* d = Q + i * K_; double w[MX], ds[MX], hs[MX], mx = 0; const float* p[MX]; for (int j = 0; j < k; j++) { ds[j] = fmax((double)d[j] - (double)d[0], 0.0); mx = fmax(mx, ds[j]); p[j] = yr + 3 * (i64)a[j]; double v = h[leaf[a[j]]]; int e = j; while (e > 0 && hs[e - 1] > v) { hs[e] = hs[e - 1]; e--; } hs[e] = v; }
        double lo = 1e-6, hi = fmax(mx, 1e-3) * 8, tg = log2((double)max(k, 2)), s = 0, hh = (hs[(k - 1) / 2] + hs[k / 2]) / 2; if (!(hh < below)) continue; hh *= hh; for (int r = 0; r < 16; r++) { double mid = (lo + hi) / 2, v = 0; for (int j = 0; j < k; j++) v += exp(-ds[j] / mid); if (v < tg) lo = mid; else hi = mid; }
        for (int j = 0; j < k; j++) { w[j] = exp(-ds[j] / ((lo + hi) / 2)); s += w[j]; } s = fmax(s, 1e-30); for (int j = 0; j < k; j++) w[j] /= s; double best = INFINITY, o[3] = {0, 0, 0};
        for (int c = 0; c <= k; c++) { const float* q = c ? p[c - 1] : y + 3 * i; double E = 0; for (int j = 0; j < k; j++) { double r2 = 0; for (int e = 0; e < 3; e++) { double u = (double)q[e] - p[j][e]; r2 += u * u; } E += w[j] * log1p(r2 / hh); } if (E < best) { best = E; for (int e = 0; e < 3; e++) o[e] = q[e]; } }
        for (int r = 0; r < shift; r++) { double n[3] = {0, 0, 0}, b = 0; for (int j = 0; j < k; j++) { double r2 = 0; for (int e = 0; e < 3; e++) { double u = o[e] - p[j][e]; r2 += u * u; } double q = w[j] / (1.0 + r2 / hh); for (int e = 0; e < 3; e++) n[e] += q * p[j][e]; b += q; } for (int e = 0; e < 3; e++) o[e] = n[e] / b; }
        for (int e = 0; e < 3; e++) y[3 * i + e] = (float)o[e]; }
}
