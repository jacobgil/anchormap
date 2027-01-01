// New rows on a fitted 2-D map (_transform.py / _transform_gpu.py of the package). Rows do not act on each other; everything here is per row.
template <class V> DEV int smallest_(V val, int n, int C, float* d, int* id) {        // the C smallest of val(0 .. n - 1), sorted, ties by index, into the block's shared arrays of 1024; one block of 128 threads per row
    const int CAP = 1024, B = 128; __shared__ int cnt; int t = threadIdx.x; for (int e = t; e < CAP; e += B) { bool ok = e < min(n, 512); d[e] = ok ? val(e) : INFINITY; id[e] = ok ? e : 0x7FFFFFFF; } if (!t) cnt = min(n, 512); __syncthreads(); bsort(d, id, 512); float T = d[min(C, 512) - 1];
    if (!t) cnt = min(min(C, n), 512); __syncthreads();
    for (int j0 = 512; j0 < n; j0 += 512) {
        for (int e = t; e < 512; e += B) { int j = j0 + e; if (j < n) { float v = val(j); if (v <= T) { int at = atomicAdd(&cnt, 1); d[at] = v; id[at] = j; } } }
        __syncthreads(); bool full = cnt > CAP - 512; __syncthreads();
        if (full || j0 + 512 >= n) { int c = cnt; for (int e = t; e < CAP; e += B) if (e >= c) { d[e] = INFINITY; id[e] = 0x7FFFFFFF; } __syncthreads(); bsort(d, id, CAP); if (!t) cnt = min(c, C); __syncthreads(); T = d[C - 1]; }
    }
    return min(C, n);
}
K tfknn(const float* G, const float* sq, const float* z, const float* x, int m, int n, int D, int kc, int k, int* I, float* Q) {        // G [m, n]: products of the new rows with the fitted ones; the kc nearest by them, ranked again by exact differences, the first k kept
    __shared__ float d[1024]; __shared__ int id[1024]; int i = blockIdx.x, t = threadIdx.x; if (i >= m) return; const float* g = G + (i64)i * n; kc = smallest_([&](int j) { return sq[j] - 2.0f * g[j]; }, n, kc, d, id); const float* q = z + (i64)i * D;
    for (int c = t >> 5; c < 256; c += 4) { float s = INFINITY; if (c < kc) { const float* b = x + (i64)id[c] * D; s = 0; for (int e = t & 31; e < D; e += 32) { float v = q[e] - b[e]; s += v * v; } s = wsm(s); } if (!(t & 31)) { d[c] = s; if (c >= kc) id[c] = 0x7FFFFFFF; } }
    __syncthreads(); bsort(d, id, 256); for (int c = t; c < k; c += 128) { I[(i64)i * k + c] = id[c]; Q[(i64)i * k + c] = sqrtf(d[c]); }
}
K tfmap(const float2* y, const float2* yr, int m, int n, int C, int* cand) {        // the C nearest fitted positions, exact float32 differences
    __shared__ float d[1024]; __shared__ int id[1024]; int i = blockIdx.x; if (i >= m) return; float2 p = y[i]; C = smallest_([&](int j) { float2 q = yr[j]; float a = p.x - q.x, b = p.y - q.y; return a * a + b * b; }, n, C, d, id); for (int c = threadIdx.x; c < C; c += 128) cand[(i64)i * C + c] = id[c];
}
K tftop(float* w, int m, int k, int top) { int i = WARP_ID, l = threadIdx.x & 31; if (i >= m) return; float* r = w + (i64)i * k; float s = 0; for (int c = l; c < k; c += 32) if (c < top) s += r[c]; s = wsm(s); for (int c = l; c < k; c += 32) r[c] = c < top ? r[c] / s : 0.0f; }
struct TField { const float* v; const float2* src; const int* start; float lo0, lo1, h, hi0, hi1, z, clo0, clo1, ics, r0sq, idr, r1sq; int G0, G1, nc0, nc1, split, n; };
DEV float3 tfread(const TField& f, float y0, float y1) {        // the three sums at a position; to be called by a whole warp
    float u0 = fminf(fmaxf((y0 - f.lo0) / f.h, 0.0f), f.G0 - 1.0f), u1 = fminf(fmaxf((y1 - f.lo1) / f.h, 0.0f), f.G1 - 1.0f); int i0 = min((int)u0, f.G0 - 2), i1 = min((int)u1, f.G1 - 2); float a = u0 - i0, b = u1 - i1; const float* p = f.v + 3 * ((i64)i0 * f.G1 + i1); const float* q = p + 3 * (i64)f.G1; float s[3];
    for (int c = 0; c < 3; c++) s[c] = (1 - a) * (1 - b) * p[c] + (1 - a) * b * p[3 + c] + a * (1 - b) * q[c] + a * b * q[3 + c];
    if (f.split) { int l = threadIdx.x & 31, c0 = (int)fminf(fmaxf(floorf((y0 - f.clo0) * f.ics), -3.0f), f.nc0 + 2.0f), c1 = (int)fminf(fmaxf(floorf((y1 - f.clo1) * f.ics), -3.0f), f.nc1 + 2.0f); float z = 0, g0 = 0, g1 = 0;
        for (int e = max(c0 - 2, 0); e <= min(c0 + 2, f.nc0 - 1); e++) { int a1 = max(c1 - 2, 0), b1 = min(c1 + 2, f.nc1 - 1); if (a1 > b1) continue; int re = f.start[(i64)e * f.nc1 + b1 + 1];
            for (int j = f.start[(i64)e * f.nc1 + a1] + l; j < re; j += 32) { float2 w = f.src[j]; float d0 = y0 - w.x, d1 = y1 - w.y, r2 = d0 * d0 + d1 * d1; if (r2 < f.r1sq) { float k = 1.0f / (1.0f + r2), u = fminf(fmaxf((r2 - f.r0sq) * f.idr, 0.0f), 1.0f), kw = k * (1.0f - u * u * u * (u * (6.0f * u - 15.0f) + 10.0f)); z += kw; g0 += kw * k * d0; g1 += kw * k * d1; } } }
        s[0] += wsm(z); s[1] += wsm(g0); s[2] += wsm(g1); }
    return make_float3(s[0], s[1], s[2]);
}
K tfread_(const float2* y, float* out, int m, TField f) { int i = WARP_ID; if (i >= m) return; float2 p = y[i]; float3 s = tfread(f, p.x, p.y); if (!(threadIdx.x & 31)) { out[3 * i] = s.x; out[3 * i + 1] = s.y; out[3 * i + 2] = s.z; } }
K tfplace(const int* I, const float* P, const float2* yr, float2* y, int m, int k, int iters, float ex, float mom, float lr, float mx, TField f) {        // step 3: the forces of the fit against the fitted points
    int i = WARP_ID, l = threadIdx.x & 31; if (i >= m) return; const int* I_ = I + (i64)i * k; const float* p = P + (i64)i * k; const int M = 8; float2 q[M]; float w[M]; float a = 0, b = 0; for (int c = 0; c < M; c++) { int e = l + 32 * c; w[c] = 0; q[c] = make_float2(0, 0); if (e < k) { w[c] = p[e]; q[c] = yr[I_[e]]; a += w[c] * q[c].x; b += w[c] * q[c].y; } }
    float y0 = wsm(a), y1 = wsm(b), v0 = 0, v1 = 0, g0 = 1, g1 = 1; const int C = min(M, (k + 31) / 32);
    for (int t = 0; t < iters; t++) {
        float s0 = 0, s1 = 0; for (int c = 0; c < C; c++) { float d0 = y0 - q[c].x, d1 = y1 - q[c].y, u = w[c] / (1.0f + (d0 * d0 + d1 * d1)); s0 += u * d0; s1 += u * d1; } float3 r = tfread(f, y0, y1); float h0 = ex * wsm(s0) - r.y / f.z, h1 = ex * wsm(s1) - r.z / f.z;
        g0 = fmaxf((h0 > 0) != (v0 > 0) ? g0 + 0.2f : g0 * 0.8f, 0.01f); g1 = fmaxf((h1 > 0) != (v1 > 0) ? g1 + 0.2f : g1 * 0.8f, 0.01f); v0 = mom * v0 - lr * g0 * h0; v1 = mom * v1 - lr * g1 * h1;
        float s = fminf(mx / fmaxf(sqrtf(v0 * v0 + v1 * v1), 1e-12f), 1.0f); v0 *= s; v1 *= s; y0 = fminf(fmaxf(y0 + v0, f.lo0), f.hi0); y1 = fminf(fmaxf(y1 + v1, f.lo1), f.hi1); }
    if (!l) y[i] = make_float2(y0, y1);
}
K tfscale(const float2* yr, const int* mem, float* h, int L, int W, int S, double kk) {        // Windows.scale: the kernel width at which a member of the window has a Cauchy mass of kk; one block per window
    __shared__ double part[4]; __shared__ float2 sm[64]; int b = blockIdx.x, t = threadIdx.x, w = t >> 5; if (b >= L) return; const int* M = mem + (i64)b * W; int c = 0; double sx = 0, sy = 0, s2 = 0; auto sum = [&](double v) { wsum(v, part + w); __syncthreads(); double r = part[0] + part[1] + part[2] + part[3]; __syncthreads(); return r; };
    for (int e = t; e < W; e += 128) if (M[e] >= 0) { float2 p = yr[M[e]]; c++; sx += p.x; sy += p.y; } int cnt = (int)sum(c); sx = sum(sx) / cnt; sy = sum(sy) / cnt; for (int e = t; e < W; e += 128) if (M[e] >= 0) { float2 p = yr[M[e]]; double a = p.x - sx, q = p.y - sy; s2 += a * a + q * q; }
    double h0 = sqrt(fmax(sum(s2) / cnt * (kk / cnt), 1e-12)), lo = log(h0) - 3, hi = log(h0) + 3; if (t < S) sm[t] = yr[M[(int)((i64)t * cnt / S)]]; __syncthreads();
    for (int r = 0; r < 8; r++) { double mid = (lo + hi) / 2, f = exp(-2 * mid), m = 0; for (int e = t; e < W; e += 128) if (M[e] >= 0) { float2 p = yr[M[e]]; for (int s = 0; s < S; s++) { double a = (double)sm[s].x - p.x, q = (double)sm[s].y - p.y; m += 1.0 / (1.0 + (a * a + q * q) * f); } } if (sum(m) / S - 1.0 > kk) hi = mid; else lo = mid; }
    if (!t) h[b] = (float)exp((lo + hi) / 2);
}
K tfdense(const int* I, const float* Q, const float2* yr, const int* leaf, const float* h, float2* y, int m, int K_, int k, int shift) {        // densest_np: the best of the row's place and its k nearest neighbours' places, then mean shifts; float64
    const int MX = 16; STRIDED(i, m) { const int* a = I + i * K_; const float* d = Q + i * K_; double w[MX], ds[MX], yx[MX], yy[MX], hs[MX], mx = 0; for (int j = 0; j < k; j++) { ds[j] = fmax((double)d[j] - (double)d[0], 0.0); mx = fmax(mx, ds[j]); float2 p = yr[a[j]]; yx[j] = p.x; yy[j] = p.y; double v = h[leaf[a[j]]]; int e = j; while (e > 0 && hs[e - 1] > v) { hs[e] = hs[e - 1]; e--; } hs[e] = v; }
        double lo = 1e-6, hi = fmax(mx, 1e-3) * 8, tg = log2((double)max(k, 2)), s = 0, hh = (hs[(k - 1) / 2] + hs[k / 2]) / 2; hh *= hh; for (int r = 0; r < 16; r++) { double mid = (lo + hi) / 2, v = 0; for (int j = 0; j < k; j++) v += exp(-ds[j] / mid); if (v < tg) lo = mid; else hi = mid; }
        for (int j = 0; j < k; j++) { w[j] = exp(-ds[j] / ((lo + hi) / 2)); s += w[j]; } s = fmax(s, 1e-30); for (int j = 0; j < k; j++) w[j] /= s; double best = INFINITY, ox = 0, oy = 0;
        for (int c = 0; c <= k; c++) { double px = c ? yx[c - 1] : (double)y[i].x, py = c ? yy[c - 1] : (double)y[i].y, E = 0; for (int j = 0; j < k; j++) { double u = px - yx[j], v = py - yy[j]; E += w[j] * log1p((u * u + v * v) / hh); } if (E < best) { best = E; ox = px; oy = py; } }
        for (int r = 0; r < shift; r++) { double a0 = 0, a1 = 0, b = 0; for (int j = 0; j < k; j++) { double u = ox - yx[j], v = oy - yy[j], q = w[j] / (1.0 + (u * u + v * v) / hh); a0 += q * yx[j]; a1 += q * yy[j]; b += q; } ox = a0 / b; oy = a1 / b; }
        y[i] = make_float2((float)ox, (float)oy); }
}
DEV double wsd(double v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); return v; }
DEV double wxd(double v) { for (int o = 16; o; o >>= 1) v = fmax(v, __shfl_xor_sync(~0u, v, o)); return v; }
K tfrefine(const int* I, const float* Q, const float2* yr, float2* y, int m, int K_, int k, float co, float si, const float* thr, int lev, const int* leaf, const int* mem, int W, const float* hw, int steps, float lr, float tether, float rep) {        // refine_np, one rotation: the window polish of the fit against the window's members, which stay
    int i = WARP_ID, l = threadIdx.x & 31; if (i >= m) return; float y0 = y[i].x, y1 = y[i].y, a0 = y0 * co + y1 * si, a1 = -y0 * si + y1 * co; int node = 0; for (int e = 0; e < lev; e++) node = 2 * node + ((e & 1 ? a1 : a0) > thr[(1 << e) - 1 + node]); float h = hw[node]; const int* a = I + (i64)i * K_; const float* d = Q + (i64)i * K_;
    int c = 0, at = -1, first = -1; for (int e = 0; e < K_; e++) if (leaf[a[e]] == node) { if (first < 0) first = e; if (c == l && l < k) at = e; if (c < k) c++; } bool ok = at >= 0; double dk = ok ? d[at] : 0.0, d0 = first >= 0 ? d[first] : 0.0, ds = ok ? fmax(dk - d0, 0.0) : 0.0;        // the row's first k neighbours that lie in its window
    double lo = 1e-6, hi = fmax(wxd(ds), 1e-3) * 8, tg = log2((double)max(c, 2)); for (int r = 0; r < 16; r++) { double mid = (lo + hi) / 2, v = wsd(ok ? exp(-ds / mid) : 0.0); if (v < tg) lo = mid; else hi = mid; } double wd = ok ? exp(-ds / ((lo + hi) / 2)) : 0.0; float w = (float)(wd / fmax(wsd(wd), 1e-30));
    double last = c > 0 ? wxd(dk) : 0.0; bool use = ok && dk > 2e-3 * last && dk < last; double nu_n = wsd(use ? 1.0 : 0.0), nu_l = wsd(use ? log(fmax(last, 1e-12) / fmax(dk, 1e-12)) : 0.0), dim = nu_n / fmax(nu_l, 1e-9), e2 = 2.0 / fmax(dim, 2.0); float nu = nu_n >= 3 ? (float)(1.0 + fmin(fmax(e2 * e2, 0.0), 1.0)) : 1.0f;
    const int* M = mem + (i64)node * W; float2 q = ok ? yr[a[at]] : make_float2(0, 0); float nx = (q.x - y0) / h, ny = (q.y - y1) / h, z0 = 0, z1 = 0, m0 = 0, m1 = 0, v = 0;
    for (int t = 0; t < steps; t++) { float r0 = 0, r1 = 0, p0 = 0, p1 = 0;
        for (int e = l; e < W; e += 32) { int j = M[e]; if (j < 0) continue; float2 b = yr[j]; float u0 = z0 - (b.x - y0) / h, u1 = z1 - (b.y - y1) / h, r = fmaxf(u0 * u0 + u1 * u1, 1e-12f), rp = powf(r, nu), s = 1.0f / (1.0f + rp), f = nu * rp / r * s * s; r0 += f * u0; r1 += f * u1; }
        if (ok) { float u0 = z0 - nx, u1 = z1 - ny, r = fmaxf(u0 * u0 + u1 * u1, 1e-12f), rp = powf(r, nu), f = w * (nu * rp / r / (1.0f + rp)); p0 = f * u0; p1 = f * u1; }
        float f0 = wsm(p0) - rep * wsm(r0) + tether * z0, f1 = wsm(p1) - rep * wsm(r1) + tether * z1, s = (float)t / steps; m0 = 0.8f * m0 + 0.2f * f0; m1 = 0.8f * m1 + 0.2f * f1; v = 0.95f * v + 0.05f * (f0 * f0 + f1 * f1); s = lr * (1.0f - s * s) / (sqrtf(v) + 1e-6f); z0 -= s * m0; z1 -= s * m1; }
    if (!l) y[i] = make_float2(y0 + z0 * h, y1 + z1 * h);
}
K tfround(float* y, i64 m, float g) { STRIDED(i, m) y[i] = rintf(y[i] / g) * g; }
struct TRank { int ns, ranks, r0, r1, near, early, steps; float ent, push, rate, unit, weight, half, share; int s[40], lo[40], hi[40]; float c[40]; };
K tfrank(const int* I, const int* cand, const float2* yr, float2* y, int m, int K_, int C, TRank q) {        // the rank step's sizes up to 60 against the fitted points; the map neighbours are ranked again at every step
    __shared__ float D2[4][128]; __shared__ int at[4][128]; int i = WARP_ID, w = threadIdx.x >> 5, l = threadIdx.x & 31; bool on = i < m; if (!on) i = m - 1; const int* a = I + (i64)i * K_; const int* cd = cand + (i64)i * C; int smax = q.s[q.ns - 1]; float y0 = y[i].x, y1 = y[i].y; float2 nb[2], cz[4]; for (int e = 0; e < 2; e++) nb[e] = l + 32 * e < smax ? yr[a[l + 32 * e]] : make_float2(0, 0); for (int e = 0; e < 4; e++) cz[e] = l + 32 * e < C ? yr[cd[l + 32 * e]] : make_float2(0, 0);
    for (int t = 0; t < q.steps; t++) {
        for (int e = 0; e < 4; e++) { int c = l + 32 * e; if (c < C) { float u = y0 - cz[e].x, v = y1 - cz[e].y; D2[w][c] = fmaxf(u * u + v * v, 1e-12f); } } __syncthreads();
        for (int e = 0; e < 4; e++) { int c = l + 32 * e; if (c < C) { float v = D2[w][c]; int r = 0; for (int j = 0; j < C; j++) r += D2[w][j] < v || (D2[w][j] == v && j < c); at[w][r] = c; } } __syncthreads();
        auto lg = [&](int r) { return logf(D2[w][at[w][r]]); }; float room = 0; for (int r = q.r0; r <= q.r1; r++) room += lg(r); room /= (float)(q.r1 - q.r0 + 1); float rn[2], pull[2] = {0, 0}, ps[2] = {0, 0}; for (int e = 0; e < 2; e++) { float u = y0 - nb[e].x, v = y1 - nb[e].y; rn[e] = fmaxf(u * u + v * v, 1e-12f); }
        for (int s = 0; s < q.ns; s++) { float L = 0; for (int r = q.lo[s]; r <= q.hi[s]; r++) L += lg(r); float ib = 1.0f / (float)(q.hi[s] - q.lo[s] + 1), R = expf(-L * ib), G = 0; for (int e = 0; e < 2; e++) if (l + 32 * e < q.s[s]) { float u = rn[e] * R, g = q.c[s] * powf(4.0f * u / ((1.0f + u) * (1.0f + u)), (float)q.s[s]); pull[e] += g; G += g; } G = wsm(G) * ib; for (int e = 0; e < 2; e++) { int r = l + 32 * e; if (r >= q.lo[s] && r <= q.hi[s]) ps[e] += G; } }
        if (t < q.early) { float R = expf(-room); for (int e = 0; e < 2; e++) if (l + 32 * e < q.near) { float u = rn[e] * R; pull[e] += q.weight * u / (u + q.half) * fminf(q.share * u, 1.0f); } }
        float f0 = 0, f1 = 0; for (int e = 0; e < 2; e++) { int r = l + 32 * e; if (r < q.ranks) { int c = at[w][r]; float2 z = yr[cd[c]]; float p = q.push * ps[e] + (r ? 0.0f : q.ent), b = 2.0f * p / D2[w][c]; f0 += b * (y0 - z.x); f1 += b * (y1 - z.y); } if (r < smax) { float b = 2.0f * pull[e] / rn[e]; f0 -= b * (y0 - nb[e].x); f1 -= b * (y1 - nb[e].y); } }
        float R = expf(room / 2); f0 = wsm(f0) * R; f1 = wsm(f1) * R; float s = q.rate * (1.0f - (float)t / q.steps) * fminf(R, q.unit) / (1.0f + sqrtf(f0 * f0 + f1 * f1)); y0 += s * f0; y1 += s * f1; __syncthreads(); }
    if (on && !l) y[i] = make_float2(y0, y1);
}
K rowsq2(const float* x, float* s, int n, int D) { STRIDED(i, n) { const float* a = x + i * D; float v = 0; for (int d = 0; d < D; d++) v += a[d] * a[d]; s[i] = v; } }
