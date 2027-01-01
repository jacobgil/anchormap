// Leading eigenvectors of a symmetric matrix in float64: Householder tridiagonalisation, bisection, inverse iteration, back-transformation.
K symfill(double* A, int D) { STRIDED(e, (i64)D * D) { i64 i = e / D, j = e % D; if (i > j) A[e] = A[j * D + i]; } }      // lower triangle from the upper one
// step k: (k > 0) finishes w of step k - 1 from p = beta A v; then the reflector of row k of the matrix as it is after that step. V [D, D]: reflectors by row, W, P [D]
K tr_one(const double* A, double* V, double* W, const double* Pv, double* d, double* e, double* bt, int D, int k) {
    __shared__ double sh[32]; __shared__ double g[4]; int t = threadIdx.x; const int B = blockDim.x; const double *v = V + (i64)(k - 1) * D, *a = A + (i64)k * D; double* u = V + (i64)k * D;
    if (k > 0) { double s = 0; for (int j = k + t; j < D; j += B) s += v[j] * Pv[j]; s = bsumd(s, sh); if (!t) g[0] = s * bt[k - 1] * 0.5; __syncthreads(); double h = g[0]; for (int j = k + t; j < D; j += B) W[j] = Pv[j] - h * v[j]; __syncthreads(); if (!t) { g[1] = v[k]; g[2] = W[k]; } __syncthreads(); }
    double vk = k ? g[1] : 0.0, wk = k ? g[2] : 0.0, s = 0;
    for (int j = k + t; j < D; j += B) { double x = a[j]; if (k) x -= vk * W[j] + wk * v[j]; if (j == k) d[k] = x; else { u[j] = x; s += x * x; } } s = bsumd(s, sh); if (!t) g[3] = s; __syncthreads();
    if (t || k + 1 >= D) return; double x0 = u[k + 1], r = g[3] - x0 * x0; u[k] = 0; if (r <= 0) { e[k] = x0; bt[k] = 0; return; } double al = x0 > 0 ? -sqrt(g[3]) : sqrt(g[3]); u[k + 1] = x0 - al; e[k] = al; bt[k] = 2.0 / (r + (x0 - al) * (x0 - al));
}
K tr_mat(double* A, const double* V, const double* W, double* Pv, const double* bt, int D, int k) {      // one warp per row i > k: A -= v w' + w v' of step k - 1, then P = beta A u of step k
    int i = k + 1 + WARP_ID; if (i >= D) return; double* a = A + (i64)i * D; const double *v = V + (i64)(k - 1) * D, *u = V + (i64)k * D; double vi = k ? v[i] : 0.0, wi = k ? W[i] : 0.0, s = 0;
    for (int j = k + 1 + (threadIdx.x & 31); j < D; j += 32) { double x = a[j]; if (k) { x -= vi * W[j] + wi * v[j]; a[j] = x; } s += x * u[j]; } for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o); if (!(threadIdx.x & 31)) Pv[i] = s * bt[k];
}
// the m largest eigenvalues of the tridiagonal (d, e), one per warp, by cutting the interval into 33 parts at a time; then its vector by inverse iteration (LU with row exchanges), Z [m, D], U: work space [4, D, m]
K tr_vec(const double* d, const double* e, double lo, double hi, double* w, double* Z, double* U, int D, int m, u32 seed) {
    int q = WARP_ID, ln = threadIdx.x & 31; if (q >= m) return; double a = lo, b = hi; const double tiny = (hi - lo) * 1e-300 + 1e-290;
    for (int t = 0; t < 14 && b - a > 1e-15 * fmax(fabs(a), fabs(b)); t++) { double st = (b - a) / 33, x = a + st * (ln + 1), g = d[0] - x; int c = g > 0; for (int i = 1; i < D; i++) { if (fabs(g) < tiny) g = -tiny; g = d[i] - x - e[i - 1] * e[i - 1] / g; c += g > 0; }       // c: eigenvalues above x
        int u = 32 - __clz(__ballot_sync(~0u, c > q)); double a0 = a; if (u) a = a0 + st * u; if (u < 32) b = a0 + st * (u + 1); }
    if (ln) return;
    double la = 0.5 * (a + b); w[q] = la; la += (hi - lo) * 1e-16 * (q % 64); double *u0 = U + q, *u1 = u0 + (i64)D * m, *u2 = u1 + (i64)D * m, *y = u2 + (i64)D * m; const double ep = (hi - lo) * 1e-17 + 1e-290;
    for (int i = 0; i < D; i++) y[(i64)i * m] = (double)philox((u32)i, (u32)q, seed, 99u).x * 2.3283064365386963e-10 - 0.5;
    for (int it = 0; it < 3; it++) { double p0 = d[0] - la, p1 = D > 1 ? e[0] : 0.0, yi = y[0];       // elimination, carried along with the right-hand side
        for (int i = 0; i + 1 < D; i++) { double s = e[i], n0 = d[i + 1] - la, n1 = i + 2 < D ? e[i + 1] : 0.0, yn = y[(i64)(i + 1) * m]; i64 z = (i64)i * m;
            if (fabs(p0) >= fabs(s)) { if (fabs(p0) < ep) p0 = ep; double f = s / p0; u0[z] = p0; u1[z] = p1; u2[z] = 0; y[z] = yi; p0 = n0 - f * p1; p1 = n1; yi = yn - f * yi; }
            else { double f = p0 / s; u0[z] = s; u1[z] = n0; u2[z] = n1; y[z] = yn; p0 = p1 - f * n0; p1 = -f * n1; yi = yi - f * yn; } }
        if (fabs(p0) < ep) p0 = ep; double x1 = yi / p0, x2 = 0, nn = x1 * x1; y[(i64)(D - 1) * m] = x1; for (int i = D - 2; i >= 0; i--) { i64 z = (i64)i * m; double x = (y[z] - u1[z] * x1 - u2[z] * x2) / u0[z]; x2 = x1; x1 = x; y[z] = x; nn += x * x; }
        nn = 1.0 / sqrt(nn); for (int i = 0; i < D; i++) y[(i64)i * m] *= nn; }
    for (int i = 0; i < D; i++) Z[(i64)q * D + i] = y[(i64)i * m];
}
K tr_back(const double* V, const double* bt, double* Z, int D, int m) {       // block q: row q of Z times the reflectors, last first
    __shared__ double sh[32]; __shared__ double g; int q = blockIdx.x, t = threadIdx.x; const int B = blockDim.x; if (q >= m) return; double* z = Z + (i64)q * D;
    for (int k = D - 2; k >= 0; k--) { double b = bt[k]; if (b == 0) continue; const double* v = V + (i64)k * D; double s = 0; for (int j = k + 1 + t; j < D; j += B) s += v[j] * z[j]; s = bsumd(s, sh); if (!t) g = s * b; __syncthreads(); double f = g; for (int j = k + 1 + t; j < D; j += B) z[j] -= f * v[j]; __syncthreads(); }
}
K symf32(const double* C, float* A, int D) { STRIDED(e, (i64)D * D) { i64 i = e / D, j = e % D; A[e] = (float)(i <= j ? C[e] : C[j * D + i]); } }
