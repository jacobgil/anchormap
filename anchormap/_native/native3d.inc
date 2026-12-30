// 3-D embedding (n_components=3): the same loop as the 2-D functions in anchor_native.cpp, written separately so
// the 2-D code (and its validated results) stays unchanged. Included inside the anonymous namespace.
//   attraction3      upper-triangle Student-t attraction (per-thread force buffers)
//   repulsion3       FFT repulsion on an N^3 grid, quadratic Lagrange spreading / interpolation (3 x 3 x 3 nodes)
//   point_lmc3       point LMC (data side as in point_lmc; map distances in 3-D)
//   cluster_lmc3, step3, snap3, seam3

// Batched 3-D real FFT (N^3, row-major) on pocketfft 1-D plans. Only the first `used` indices along every axis are
// non-zero on input / needed on output (the rest is the convolution's zero padding).
struct FFT3 {
    int N = 0, NC = 0;
    std::unique_ptr<pocketfft::detail::pocketfft_r<float>> rp;
    std::unique_ptr<pocketfft::detail::pocketfft_c<float>> cp;
    explicit FFT3(int n) : N(n), NC(n / 2 + 1), rp(new pocketfft::detail::pocketfft_r<float>((size_t)n)),
                           cp(new pocketfft::detail::pocketfft_c<float>((size_t)n)) {}
    using C = pocketfft::detail::cmplx<float>;

    // complex FFT along axis `ax` (0 or 1) of a [B][N][N][NC] array; lines whose other index (the non-transformed
    // of axes 0/1) is >= lim are skipped (all zero, or not needed). Slabs of lines go to pocketfft's multi-line
    // transform (SIMD across lines), one slab per task.
    void lines(std::complex<float>* a, int B, int ax, int lim, bool fwd) const {
        const int64_t NNN = (int64_t)N * N * NC;
        const ptrdiff_t cs = (ptrdiff_t)sizeof(std::complex<float>);
        const int T = omp_get_max_threads(), per = std::max(1, (lim + 2 * T - 1) / (2 * T));
        const int ns = (lim + per - 1) / per;
#pragma omp parallel for schedule(dynamic, 1) collapse(2)
        for (int b = 0; b < B; ++b)
            for (int s = 0; s < ns; ++s) {
                const int o0 = s * per, ol = std::min(per, lim - o0);
                pocketfft::shape_t shape; pocketfft::stride_t st; std::complex<float>* base;
                if (ax == 0) { shape = {(size_t)N, (size_t)ol, (size_t)NC}; base = a + b * NNN + (int64_t)o0 * NC; }
                else { shape = {(size_t)ol, (size_t)N, (size_t)NC}; base = a + b * NNN + (int64_t)o0 * N * NC; }
                st = {(ptrdiff_t)N * NC * cs, (ptrdiff_t)NC * cs, cs};
                pocketfft::c2c(shape, st, st, {(size_t)ax}, fwd, base, base, 1.f, 1);
            }
    }

    // in: [B][N][N][N] real (non-zero only for indices < used on every axis); out: [B][N][N][NC]
    void forward(const float* in, std::complex<float>* out, int B, int used) const {
        const int64_t NNN = (int64_t)N * N * N, NNC = (int64_t)N * N * NC;
        const int U = std::min(used, N);
#pragma omp parallel
        {
            std::vector<float> buf((size_t)N);
#pragma omp for schedule(static) collapse(3)
            for (int b = 0; b < B; ++b)
                for (int i = 0; i < N; ++i)
                    for (int j = 0; j < N; ++j) {
                        std::complex<float>* o = out + b * NNC + ((int64_t)i * N + j) * NC;
                        if (i >= U || j >= U) { std::memset((void*)o, 0, sizeof(std::complex<float>) * NC); continue; }
                        std::memcpy(buf.data(), in + b * NNN + ((int64_t)i * N + j) * N, sizeof(float) * N);
                        rp->exec(buf.data(), 1.f, true);
                        o[0] = {buf[0], 0.f};
                        for (int k = 1; k < NC - 1; ++k) o[k] = {buf[2 * k - 1], buf[2 * k]};
                        o[NC - 1] = (N % 2 == 0) ? std::complex<float>(buf[N - 1], 0.f) : std::complex<float>(buf[2 * (NC - 1) - 1], buf[2 * (NC - 1)]);
                    }
        }
        lines(out, B, 1, U, true);      // along j, for i < U (rows i >= U are zero)
        lines(out, B, 0, N, true);      // along i, every j
    }

    // in: [B][N][N][NC] complex (overwritten); out: [B][N][N][N] real, written for i, j < used
    void inverse(std::complex<float>* in, float* out, int B, int used) const {
        const int64_t NNN = (int64_t)N * N * N, NNC = (int64_t)N * N * NC;
        const int U = std::min(used, N);
        lines(in, B, 0, N, false);      // along i, every j
        lines(in, B, 1, U, false);      // along j, only rows i < U are read back
#pragma omp parallel
        {
            std::vector<float> buf((size_t)N);
#pragma omp for schedule(static) collapse(3)
            for (int b = 0; b < B; ++b)
                for (int i = 0; i < U; ++i)
                    for (int j = 0; j < U; ++j) {
                        const std::complex<float>* c = in + b * NNC + ((int64_t)i * N + j) * NC;
                        buf[0] = c[0].real();
                        for (int k = 1; k < NC - 1; ++k) { buf[2 * k - 1] = c[k].real(); buf[2 * k] = c[k].imag(); }
                        if (N % 2 == 0) buf[N - 1] = c[NC - 1].real();
                        else { buf[2 * (NC - 1) - 1] = c[NC - 1].real(); buf[2 * (NC - 1)] = c[NC - 1].imag(); }
                        rp->exec(buf.data(), 1.f, false);
                        std::memcpy(out + b * NNN + ((int64_t)i * N + j) * N, buf.data(), sizeof(float) * N);
                    }
        }
    }
};

struct Plan3 {
    int N = 0; std::shared_ptr<FFT3> fft;
    std::vector<float> grid, phi;                       // [4][N^3], [5][N^3]
    std::vector<std::complex<float>> F, T, KF;          // [4][N^2 NC], [5][N^2 NC], kernels [2][N^2 NC]
    int64_t rung = INT64_MIN; int split = -1;           // the spacing and kind (near/far split or not) of KF
};

void attraction3(Ctx& c, const float* y, float* out) {
    const int64_t n = c.n; const int T = c.nthreads;
    if (c.urp.empty()) {
        c.urp.assign((size_t)n + 1, 0);
        for (int64_t i = 0; i < n; ++i) { int64_t k = 0; for (int64_t e = c.rowptr[i]; e < c.rowptr[i + 1]; ++e) k += c.col[e] > i; c.urp[i + 1] = c.urp[i] + k; }
        c.ucol.resize((size_t)c.urp[n]); c.uP.resize((size_t)c.urp[n]);
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n; ++i) { int64_t p = c.urp[i]; for (int64_t e = c.rowptr[i]; e < c.rowptr[i + 1]; ++e) if (c.col[e] > i) { c.ucol[p] = c.col[e]; c.uP[p] = c.P[e]; ++p; } }
    }
    if ((int64_t)c.tbuf.size() < (int64_t)T * 3 * n) c.tbuf.resize((size_t)T * 3 * n);
    const float inv_dof = 1.0f / c.alpha;
    float* tb = c.tbuf.data();
#pragma omp parallel num_threads(T)
    {
        const int t = omp_get_thread_num();
        float* f = tb + (int64_t)t * 3 * n;
        std::memset(f, 0, sizeof(float) * 3 * n);
        const int64_t chunk = (n + T - 1) / T, s0 = t * chunk, s1 = std::min(n, s0 + chunk);
        for (int64_t i = s0; i < s1; ++i) {
            float a0 = 0.f, a1 = 0.f, a2 = 0.f; const float yi0 = y[3 * i], yi1 = y[3 * i + 1], yi2 = y[3 * i + 2];
            for (int64_t e = c.urp[i]; e < c.urp[i + 1]; ++e) {
                const int32_t j = c.ucol[e];
                const float d0 = yi0 - y[3 * j], d1 = yi1 - y[3 * j + 1], d2 = yi2 - y[3 * j + 2];
                const float q = c.uP[e] / (1.f + (d0 * d0 + d1 * d1 + d2 * d2) * inv_dof);
                a0 += q * d0; a1 += q * d1; a2 += q * d2;
                f[3 * j] -= q * d0; f[3 * j + 1] -= q * d1; f[3 * j + 2] -= q * d2;
            }
            f[3 * i] += a0; f[3 * i + 1] += a1; f[3 * i + 2] += a2;
        }
    }
#pragma omp parallel for schedule(static) num_threads(T)
    for (int64_t k = 0; k < 3 * n; ++k) { float s_ = 0.f; for (int t = 0; t < T; ++t) s_ += tb[(int64_t)t * 3 * n + k]; out[k] = s_; }
}

// exact all-pairs 3-D repulsion (small n): cheaper than the N^3 grid and exact
double repulsion3_exact(Ctx& c, const float* y, float* rep) {
    const int64_t n = c.n;
    std::vector<float> y0((size_t)n), y1((size_t)n), y2((size_t)n), io((size_t)4 * n);
    for (int64_t i = 0; i < n; ++i) { y0[i] = y[3 * i]; y1[i] = y[3 * i + 1]; y2[i] = y[3 * i + 2]; }
    double zs = 0.0;
#pragma omp parallel for reduction(+ : zs) schedule(dynamic, 64)
    for (int64_t i = 0; i < n; ++i) {
        const float a0 = y0[i], a1 = y1[i], a2 = y2[i];
        float z = 0.f, s1 = 0.f, t0 = 0.f, t1 = 0.f, t2 = 0.f;
#pragma omp simd reduction(+ : z, s1, t0, t1, t2)
        for (int64_t j = 0; j < n; ++j) {
            const float d0 = a0 - y0[j], d1 = a1 - y1[j], d2 = a2 - y2[j];
            const float k = j == i ? 0.f : 1.f / (1.f + d0 * d0 + d1 * d1 + d2 * d2), k2 = k * k;
            z += k; s1 += k2; t0 += k2 * y0[j]; t1 += k2 * y1[j]; t2 += k2 * y2[j];
        }
        io[4 * i] = s1; io[4 * i + 1] = t0; io[4 * i + 2] = t1; io[4 * i + 3] = t2; zs += z;
    }
    const double Z = std::max(zs, 1e-12); const float iz = (float)(1.0 / Z);
#pragma omp parallel for
    for (int64_t i = 0; i < n; ++i)
        for (int d = 0; d < 3; ++d) rep[3 * i + d] = (y[3 * i + d] * io[4 * i] - io[4 * i + 1 + d]) * iz;
    c.last_nout = 0;
    return Z;
}

double repulsion3(Ctx& c, const float* y, float* rep) {
    const int64_t n = c.n;
    if (n <= c.exact3) return repulsion3_exact(c, y, rep);
    float lo[3] = {y[0], y[1], y[2]}, hi[3] = {y[0], y[1], y[2]};
    float lo0 = lo[0], lo1 = lo[1], lo2 = lo[2], hi0 = hi[0], hi1 = hi[1], hi2 = hi[2];
#pragma omp parallel for reduction(min : lo0, lo1, lo2) reduction(max : hi0, hi1, hi2)
    for (int64_t i = 0; i < n; ++i) {
        lo0 = std::min(lo0, y[3 * i]); hi0 = std::max(hi0, y[3 * i]);
        lo1 = std::min(lo1, y[3 * i + 1]); hi1 = std::max(hi1, y[3 * i + 1]);
        lo2 = std::min(lo2, y[3 * i + 2]); hi2 = std::max(hi2, y[3 * i + 2]);
    }
    const double extent = std::max({(double)hi0 - lo0, (double)hi1 - lo1, (double)hi2 - lo2}) + 1e-6;
    const int need = 2 * (std::min(c.max_n3 / 2 - 3, std::max(16, (int)(extent / c.cell3) + 2)) + 3);
    static const int ladder[] = {32, 48, 64, 96, 128, 192, 256, 384, 512};
    int N = 0;
    for (int v : ladder) if (v >= need && v <= c.max_n3) { N = v; break; }
    if (!N) { N = 32; for (int v : ladder) if (v <= c.max_n3) N = v; }
    N = std::max(N, c.n3_grow); c.n3_grow = N;                       // grow-only (plans and kernels per size)
    const int G = N / 2 - 2;
    const double h_need = extent / (G - 3);
    const int64_t rung = (int64_t)std::ceil(std::log(h_need / 1e-4) / std::log(1.05));
    const double h = 1e-4 * std::pow(1.05, (double)rung);
    const double L0 = lo0 - h, L1 = lo1 - h, L2 = lo2 - h, inv_h = 1.0 / h;
    // Near/far split (as the 2-D one, radii in grid cells): the grid cannot be finer than extent / (max_n3 / 2), which
    // on most maps is several map units, wider than the kernel. The grid carries the kernels times S (smoothstep from
    // sr0 to sr1, smooth at the grid's scale); the rest, kernels times (1 - S), is summed over the pairs closer than sr1.
    // Only when the grid is coarser than asked for (cell3): a grid at cell3 is accurate without the near field.
    const bool split = c.split3_r1 > 0.f && h > 1.06 * c.cell3;
    const double sr0 = c.split3_r0 * h, sr1 = c.split3_r1 * h;
    if (!c.p3 || c.p3->N != N) {
        c.p3.reset(new Plan3()); c.p3->N = N; c.p3->fft = std::make_shared<FFT3>(N);
        const int64_t N3 = (int64_t)N * N * N, NC3 = (int64_t)N * N * (N / 2 + 1);
        c.p3->grid.assign((size_t)4 * N3, 0.f); c.p3->phi.assign((size_t)5 * N3, 0.f);
        c.p3->F.resize((size_t)4 * NC3); c.p3->T.resize((size_t)5 * NC3); c.p3->KF.resize((size_t)2 * NC3);
    }
    Plan3& p = *c.p3;
    const int64_t N3 = (int64_t)N * N * N, NC3 = (int64_t)N * N * (N / 2 + 1);
    if (p.rung != rung || p.split != (int)split) {           // kernel spectra for this spacing (Cauchy kernel; alpha = 1 in this engine)
        std::vector<float> kg((size_t)2 * N3);
#pragma omp parallel for collapse(2)
        for (int a = 0; a < N; ++a)
            for (int b = 0; b < N; ++b) {
                const double o0 = (a <= N / 2 ? a : a - N) * h, o1 = (b <= N / 2 ? b : b - N) * h;
                for (int s = 0; s < N; ++s) {
                    const double o2 = (s <= N / 2 ? s : s - N) * h;
                    const double w1 = 1.0 / (1.0 + o0 * o0 + o1 * o1 + o2 * o2);
                    const double sp = split ? p3m_S(std::sqrt(o0 * o0 + o1 * o1 + o2 * o2), sr0, sr1) : 1.0;   // far-field part
                    const int64_t k = ((int64_t)a * N + b) * N + s;
                    kg[k] = (float)(w1 * sp); kg[N3 + k] = (float)(w1 * w1 * sp);
                }
            }
        p.fft->forward(kg.data(), p.KF.data(), 2, N);
        p.rung = rung; p.split = (int)split;
    }
    // spread (per-thread G^3 grids for 4 channels, then a parallel sum into the padded grid)
    const int T = c.nthreads;
    const int64_t G3 = (int64_t)G * G * G, GG = (int64_t)G * G;
    if ((int64_t)c.tgrid.size() < (int64_t)T * 4 * G3) c.tgrid.resize((size_t)T * 4 * G3);
    float* tg = c.tgrid.data();
#pragma omp parallel num_threads(T)
    {
        const int t = omp_get_thread_num();
        float* g = tg + (int64_t)t * 4 * G3;
        std::memset(g, 0, sizeof(float) * 4 * G3);
        const int64_t chunk = (n + T - 1) / T, s0 = t * chunk, s1 = std::min(n, s0 + chunk);
        float wx[3], wy[3], wz[3];
        for (int64_t i = s0; i < s1; ++i) {
            const double g0 = (y[3 * i] - L0) * inv_h, g1 = (y[3 * i + 1] - L1) * inv_h, g2 = (y[3 * i + 2] - L2) * inv_h;
            const double c0 = std::min(std::max(std::floor(g0 + 0.5), 1.0), G - 2.0), c1 = std::min(std::max(std::floor(g1 + 0.5), 1.0), G - 2.0),
                         c2 = std::min(std::max(std::floor(g2 + 0.5), 1.0), G - 2.0);
            lag3((float)(g0 - c0), wx); lag3((float)(g1 - c1), wy); lag3((float)(g2 - c2), wz);
            const int64_t b = ((int64_t)c0 - 1) * GG + ((int64_t)c1 - 1) * G + (int64_t)c2 - 1;
            const float v0 = y[3 * i], v1 = y[3 * i + 1], v2 = y[3 * i + 2];
            for (int aa = 0; aa < 3; ++aa)
                for (int bb = 0; bb < 3; ++bb) {
                    const float wab = wx[aa] * wy[bb];
                    for (int cc = 0; cc < 3; ++cc) {
                        const float w = wab * wz[cc]; const int64_t k = b + aa * GG + bb * G + cc;
                        g[k] += w; g[G3 + k] += w * v0; g[2 * G3 + k] += w * v1; g[3 * G3 + k] += w * v2;
                    }
                }
        }
    }
    std::fill(p.grid.begin(), p.grid.end(), 0.f);
#pragma omp parallel for collapse(3)
    for (int ch = 0; ch < 4; ++ch)
        for (int r = 0; r < G; ++r)
            for (int s_ = 0; s_ < G; ++s_) {
                for (int u = 0; u < G; ++u) {
                    float v = 0.f; const int64_t k = (int64_t)ch * G3 + (int64_t)r * GG + (int64_t)s_ * G + u;
                    for (int t = 0; t < T; ++t) v += tg[(int64_t)t * 4 * G3 + k];
                    p.grid[(int64_t)ch * N3 + ((int64_t)r * N + s_) * N + u] = v;
                }
            }
    p.fft->forward(p.grid.data(), p.F.data(), 4, G);
    const float scale = 1.f / (float)N3;
    const std::complex<float>* KF = p.KF.data();
#pragma omp parallel for
    for (int64_t k = 0; k < NC3; ++k) {
        const std::complex<float> k1 = KF[k], k2 = KF[NC3 + k];
        p.T[k] = p.F[k] * k1 * scale;
        for (int ch = 0; ch < 4; ++ch) p.T[(ch + 1) * NC3 + k] = p.F[ch * NC3 + k] * k2 * scale;
    }
    p.fft->inverse(p.T.data(), p.phi.data(), 5, G);
    float kself[3][3][3];
    for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) for (int d = 0; d < 3; ++d) kself[a][b][d] = (float)((split ? p3m_S(std::sqrt((double)(a * a + b * b + d * d)) * h, sr0, sr1) : 1.0) / (1.0 + (a * a + b * b + d * d) * h * h));
    double zs = 0.0;
    std::vector<float>& io = c.interp;
    if ((int64_t)io.size() < 5 * n) io.resize((size_t)5 * n);
    const float* ph = p.phi.data();
#pragma omp parallel for reduction(+ : zs) schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        float wx[3], wy[3], wz[3];
        const double g0 = (y[3 * i] - L0) * inv_h, g1 = (y[3 * i + 1] - L1) * inv_h, g2 = (y[3 * i + 2] - L2) * inv_h;
        const double c0 = std::min(std::max(std::floor(g0 + 0.5), 1.0), G - 2.0), c1 = std::min(std::max(std::floor(g1 + 0.5), 1.0), G - 2.0),
                     c2 = std::min(std::max(std::floor(g2 + 0.5), 1.0), G - 2.0);
        lag3((float)(g0 - c0), wx); lag3((float)(g1 - c1), wy); lag3((float)(g2 - c2), wz);
        const int64_t b = (((int64_t)c0 - 1) * N + (int64_t)c1 - 1) * N + (int64_t)c2 - 1;
        float acc[5] = {0, 0, 0, 0, 0};
        for (int aa = 0; aa < 3; ++aa)
            for (int bb = 0; bb < 3; ++bb) {
                const float wab = wx[aa] * wy[bb];
                for (int cc = 0; cc < 3; ++cc) {
                    const float w = wab * wz[cc]; const int64_t k = b + ((int64_t)aa * N + bb) * N + cc;
                    for (int ch = 0; ch < 5; ++ch) acc[ch] += w * ph[ch * N3 + k];
                }
            }
        // self term through the grid: per axis S[d] = sum of node-weight products at offset d (separable)
        const float sx[3] = {wx[0] * wx[0] + wx[1] * wx[1] + wx[2] * wx[2], 2.f * (wx[0] * wx[1] + wx[1] * wx[2]), 2.f * wx[0] * wx[2]};
        const float sy[3] = {wy[0] * wy[0] + wy[1] * wy[1] + wy[2] * wy[2], 2.f * (wy[0] * wy[1] + wy[1] * wy[2]), 2.f * wy[0] * wy[2]};
        const float sz[3] = {wz[0] * wz[0] + wz[1] * wz[1] + wz[2] * wz[2], 2.f * (wz[0] * wz[1] + wz[1] * wz[2]), 2.f * wz[0] * wz[2]};
        float s = 0.f;
        for (int a = 0; a < 3; ++a) for (int bq = 0; bq < 3; ++bq) for (int d = 0; d < 3; ++d) s += sx[a] * sy[bq] * sz[d] * kself[a][bq][d];
        for (int ch = 0; ch < 5; ++ch) io[5 * i + ch] = acc[ch];
        zs += (double)acc[0] - (double)s;
    }
    const float* nf = nullptr;
    if (split) {
        // near field: pairs closer than sr1, over a cell list with cells of sr1 / 2 (5 x 5 x 5 cells around a point;
        // the 5 cells along the last axis are one contiguous run of the cell order)
        const double cs = 0.5 * sr1;
        const int nx = (int)((hi0 - lo0) / cs) + 1, ny = (int)((hi1 - lo1) / cs) + 1, nz = (int)((hi2 - lo2) / cs) + 1;
        const int64_t ncell = (int64_t)nx * ny * nz;
        std::vector<int64_t>& st = c.nb_st; st.assign((size_t)ncell + 1, 0);
        if ((int64_t)c.nb_ord.size() < n) c.nb_ord.resize(n);
        std::vector<int32_t> cid((size_t)n);
        for (int64_t i = 0; i < n; ++i) {
            const int cx = std::min(nx - 1, std::max(0, (int)((y[3 * i] - lo0) / cs))), cy = std::min(ny - 1, std::max(0, (int)((y[3 * i + 1] - lo1) / cs))),
                      cz = std::min(nz - 1, std::max(0, (int)((y[3 * i + 2] - lo2) / cs)));
            cid[i] = (int32_t)(((int64_t)cx * ny + cy) * nz + cz); st[cid[i] + 1]++;
        }
        for (int64_t k = 1; k <= ncell; ++k) st[k] += st[k - 1];
        {
            std::vector<int64_t> fill(st.begin(), st.end() - 1);
            for (int64_t i = 0; i < n; ++i) c.nb_ord[fill[cid[i]]++] = (int32_t)i;
        }
        c.nb_f.assign((size_t)4 * n, 0.f);
        const int32_t* ord = c.nb_ord.data(); const int64_t* stp = st.data(); float* nfw = c.nb_f.data();
        std::vector<float> s0((size_t)n), s1((size_t)n), s2((size_t)n);
        for (int64_t q = 0; q < n; ++q) { s0[q] = y[3 * (int64_t)ord[q]]; s1[q] = y[3 * (int64_t)ord[q] + 1]; s2[q] = y[3 * (int64_t)ord[q] + 2]; }
        const float r0sq = (float)(sr0 * sr0), r1sq = (float)(sr1 * sr1), idr = 1.f / (r1sq - r0sq);
        const float* S0 = s0.data(); const float* S1 = s1.data(); const float* S2 = s2.data();
        double zn = 0.0;
#pragma omp parallel for schedule(dynamic, 16) reduction(+ : zn)
        for (int64_t cc = 0; cc < ncell; ++cc) {
            if (stp[cc] == stp[cc + 1]) continue;
            const int cx = (int)(cc / ((int64_t)ny * nz)), cy = (int)((cc / nz) % ny), cz = (int)(cc % nz);
            int64_t rs[25], re[25]; int nr = 0;
            const int zl = std::max(0, cz - 2), zh = std::min(nz - 1, cz + 2);
            for (int dx = -2; dx <= 2; ++dx) {
                const int ax = cx + dx; if (ax < 0 || ax >= nx) continue;
                for (int dy = -2; dy <= 2; ++dy) {
                    const int ay = cy + dy; if (ay < 0 || ay >= ny) continue;
                    const int64_t row = ((int64_t)ax * ny + ay) * nz;
                    rs[nr] = stp[row + zl]; re[nr] = stp[row + zh + 1];
                    if (re[nr] > rs[nr]) ++nr;
                }
            }
            for (int64_t qi = stp[cc]; qi < stp[cc + 1]; ++qi) {
                const float yi0 = S0[qi], yi1 = S1[qi], yi2 = S2[qi];
                float z = 0.f, f0 = 0.f, f1 = 0.f, f2 = 0.f;
                for (int t = 0; t < nr; ++t) {
#pragma omp simd reduction(+ : z, f0, f1, f2)
                    for (int64_t q = rs[t]; q < re[t]; ++q) {
                        const float d0 = yi0 - S0[q], d1 = yi1 - S1[q], d2 = yi2 - S2[q];
                        const float r2 = d0 * d0 + d1 * d1 + d2 * d2;
                        const float k = 1.f / (1.f + r2);
                        const float u = std::min(std::max((r2 - r0sq) * idr, 0.f), 1.f);
                        const float wn = 1.f - u * u * u * (u * (6.f * u - 15.f) + 10.f);   // 1 - smoothstep
                        const float kw = r2 < r1sq ? k * wn : 0.f;
                        const float kk = kw * k;
                        z += kw; f0 += kk * d0; f1 += kk * d1; f2 += kk * d2;
                    }
                }
                const int64_t i = ord[qi];
                nfw[4 * i] = f0; nfw[4 * i + 1] = f1; nfw[4 * i + 2] = f2;
                zn += (double)z - 1.0;       // minus the pair of the point with itself (d = 0)
            }
        }
        zs += zn; nf = nfw;
    }
    const double Z = std::max(zs, 1e-12);
    const float iz = (float)(1.0 / Z);
#pragma omp parallel for
    for (int64_t i = 0; i < n; ++i)
        for (int d = 0; d < 3; ++d) rep[3 * i + d] = (y[3 * i + d] * io[5 * i + 1] - io[5 * i + 2 + d] + (nf ? nf[4 * i + d] : 0.f)) * iz;
    c.last_nout = 0;
    return Z;
}

void lmc_finish3(Ctx& c, const float* y, double sa, double sb, double saa, double sbb, double sab, double tp1) {
    const int64_t m = c.m; const int L = c.L;
    const float* B = c.Bbuf.data(); const float* Ab = c.Abuf.data(); const float* yl = c.ylm.data();
    const double N_ = (double)m * L, ma = sa / N_, mb = sb / N_;
    const double na = std::sqrt(std::max(saa - sa * ma, 0.0)) + 1e-12, nb = std::sqrt(std::max(sbb - sb * mb, 0.0)) + 1e-12;
    const double r = (sab - sa * mb) / (na * nb);
    c.last_r = r;
    const float fma_ = (float)ma, fmb = (float)mb, fna = (float)na, fnb = (float)nb, fr = (float)r;
    float* gq = c.gq.data();
#pragma omp parallel for schedule(static)
    for (int64_t q = 0; q < m; ++q) {
        const int64_t i = c.pts[q]; const float yi0 = y[3 * i], yi1 = y[3 * i + 1], yi2 = y[3 * i + 2];
        const float* Bq = B + q * L; const float* Aq = Ab + q * L;
        float g0 = 0.f, g1 = 0.f, g2 = 0.f;
        const float c1 = 1.f / fnb, c2 = fr / fna, c3 = -0.5f / fna;
#pragma omp simd reduction(+ : g0, g1, g2)
        for (int l = 0; l < L; ++l) {
            const float d0 = yi0 - yl[3 * l], d1 = yi1 - yl[3 * l + 1], d2 = yi2 - yl[3 * l + 2];
            const float av = Aq[l];
            const float rr = av * av - 1e-6f;
            const float ga = c3 * ((Bq[l] - fmb) * c1 - c2 * (av - fma_));
            const float cf = rr < 1e-9f ? 0.f : ga / (av * rr);
            g0 += cf * d0; g1 += cf * d1; g2 += cf * d2;
        }
        gq[3 * q] = g0; gq[3 * q + 1] = g1; gq[3 * q + 2] = g2;
    }
    const double tp2 = omp_get_wtime(); c.tl[2] += tp2 - tp1;
    double* g = c.gl.data();
    std::fill(c.gl.begin(), c.gl.end(), 0.0);
    std::vector<double> gm;
    if (c.coherent) gm.assign((size_t)3 * c.kc, 0.0);
    for (int64_t q = 0; q < m; ++q) {
        const int64_t i = c.pts[q];
        for (int d = 0; d < 3; ++d) g[3 * i + d] += gq[3 * q + d];
        if (c.coherent) { const int a = c.assign[i]; for (int d = 0; d < 3; ++d) gm[3 * a + d] += gq[3 * q + d]; }
    }
    if (c.coherent) {
        const double far = c.far_own ? inv_mean_r2(y, c.n, 3) : 0.0;
#pragma omp parallel for
        for (int64_t i = 0; i < c.n; ++i) {
            const int a = c.assign[i];
            const double mix = c.mix * bulk(y + 3 * i, 3, far);
            for (int d = 0; d < 3; ++d) g[3 * i + d] = (1 - mix) * g[3 * i + d] + mix * gm[3 * a + d] / c.cntc[a];
        }
    }
    c.tl[3] += omp_get_wtime() - tp2;
}

void point_lmc3(Ctx& c, const float* y) {
    c.Abuf.resize((size_t)c.m * c.L);
    const double tps = omp_get_wtime();
    const int64_t m = c.m; const int L = c.L, D = c.D;
    const bool fresh = (c.lmc_calls++ % c.reuse) == 0 || c.lut.empty() != !c.rank_global;
    for (int l = 0; l < L; ++l) for (int d = 0; d < 3; ++d) c.ylm[3 * l + d] = y[3 * (int64_t)c.lm[l] + d];
    if (!fresh) {
        for (int l = 0; l < L; ++l) for (int d = 0; d < 3; ++d) c.ylm[3 * l + d] = y[3 * (int64_t)c.lm[l] + d];
        const float* B = c.Bbuf.data(); float* Ab = c.Abuf.data(); const float* yl = c.ylm.data();
        double sa = 0, saa = 0, sab = 0;
        const double tq0 = omp_get_wtime(); c.tl[0] += tq0 - tps;
#pragma omp parallel for reduction(+ : sa, saa, sab) schedule(static)
        for (int64_t q = 0; q < m; ++q) {
            const int64_t i = c.pts[q]; const float yi0 = y[3 * i], yi1 = y[3 * i + 1], yi2 = y[3 * i + 2];
            const float* Bq = B + q * L; float* Aq = Ab + q * L;
            float ta = 0, taa = 0, tab = 0;
#pragma omp simd reduction(+ : ta, taa, tab)
            for (int l = 0; l < L; ++l) {
                const float d0 = yi0 - yl[3 * l], d1 = yi1 - yl[3 * l + 1], d2 = yi2 - yl[3 * l + 2];
                const float av = std::sqrt(std::sqrt(d0 * d0 + d1 * d1 + d2 * d2) + 1e-6f);
                Aq[l] = av; ta += av; taa += av * av; tab += av * Bq[l];
            }
            sa += ta; saa += taa; sab += tab;
        }
        const double tq1 = omp_get_wtime(); c.tl[1] += tq1 - tq0;
        lmc_finish3(c, y, sa, c.sb_c, saa, c.sbb_c, sab, tq1);
        return;
    }
    for (int64_t q = 0; q < m; ++q) c.pts[q] = c.rng.below(c.n);
    for (int l = 0; l < L; ++l) c.lm[l] = (int32_t)c.rng.below(c.n);
    for (int l = 0; l < L; ++l) for (int d = 0; d < 3; ++d) c.ylm[3 * l + d] = y[3 * (int64_t)c.lm[l] + d];
    for (int t = 0; t < D; ++t) for (int l = 0; l < L; ++l) c.XT[(int64_t)t * L + l] = c.x[(int64_t)c.lm[l] * D + t];
    if (c.geo_w > 0) {
#pragma omp parallel for
        for (int k = 0; k < c.gk; ++k) for (int l = 0; l < L; ++l) c.GL[(int64_t)k * L + l] = c.G[(int64_t)k * c.gk + c.ga[c.lm[l]]];
    }
    double sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
    float* B = c.Bbuf.data(); float* Ab = c.Abuf.data(); const float* XT = c.XT.data(); const float* GL = c.GL.data(); const float* yl = c.ylm.data();
    const float gw = c.geo_w;
    const double tp0 = omp_get_wtime(); c.tl[0] += tp0 - tps;
    const int NL = 16385;
    const bool rk = c.rank_global && !c.lut.empty();
    const float* lt = c.lut.data(); const float lo_ = c.lut_lo, inv_ = c.lut_inv;
#pragma omp parallel for reduction(+ : sa, sb, saa, sbb, sab) schedule(static)
    for (int64_t q = 0; q < m; ++q) {
        alignas(32) float dd[256];
        const int64_t i = c.pts[q];
        const float* xi = c.x + i * D;
        for (int l = 0; l < L; ++l) dd[l] = 0.f;
        for (int t = 0; t < D; ++t) {
            const float xv = xi[t]; const float* xt = XT + (int64_t)t * L;
#pragma omp simd
            for (int l = 0; l < L; ++l) { const float e = xv - xt[l]; dd[l] += e * e; }
        }
        const float yi0 = y[3 * i], yi1 = y[3 * i + 1], yi2 = y[3 * i + 2];
        const float* gl = GL + (int64_t)c.ga[i] * L;
        float ta = 0, tb = 0, taa = 0, tbb = 0, tab = 0;
        float* Bq = B + q * L; float* Aq = Ab + q * L;
        for (int l = 0; l < L; ++l) {
            const float d0 = yi0 - yl[3 * l], d1 = yi1 - yl[3 * l + 1], d2 = yi2 - yl[3 * l + 2];
            const float av = std::sqrt(std::sqrt(d0 * d0 + d1 * d1 + d2 * d2) + 1e-6f);
            Aq[l] = av;
            float dh = std::sqrt(dd[l]) + 1e-6f;
            if (gw > 0) dh = (1.f - gw) * dh + gw * std::max(dh, gl[l]);
            float bv = std::sqrt(dh);
            if (rk) {
                const float u = std::min(std::max((bv - lo_) * inv_, 0.f), (float)(NL - 1) - 1e-3f);
                const int j = (int)u; const float f = u - (float)j;
                bv = lt[j] + f * (lt[j + 1] - lt[j]);
            }
            Bq[l] = bv;
            ta += av; tb += bv; taa += av * av; tbb += bv * bv; tab += av * bv;
        }
        sa += ta; sb += tb; saa += taa; sbb += tbb; sab += tab;
    }
    if (c.rank_global && !rk) {
        const int64_t NB = m * (int64_t)L;
        std::vector<float> sv(B, B + NB);
        std::sort(sv.begin(), sv.end());
        const float lo = sv.front(), hi = sv[(size_t)(0.9999 * (double)(NB - 1))];
        c.lut.resize(NL); c.lut_lo = lo; c.lut_inv = hi > lo ? (float)(NL - 1) / (hi - lo) : 0.f;
        for (int j = 0; j < NL; ++j) {
            const float b = lo + (hi - lo) * (float)j / (float)(NL - 1);
            c.lut[j] = (float)((double)(std::upper_bound(sv.begin(), sv.end(), b) - sv.begin()) / (double)NB);
        }
        const float* lt2 = c.lut.data(); const float inv2 = c.lut_inv;
        sb = 0; sbb = 0; sab = 0;
#pragma omp parallel for reduction(+ : sb, sbb, sab) schedule(static)
        for (int64_t e = 0; e < NB; ++e) {
            const float u = std::min(std::max((B[e] - lo) * inv2, 0.f), (float)(NL - 1) - 1e-3f);
            const int j = (int)u; const float f = u - (float)j;
            const float r = lt2[j] + f * (lt2[j + 1] - lt2[j]);
            B[e] = r; sb += r; sbb += (double)r * r; sab += (double)r * Ab[e];
        }
    }
    const double tp1 = omp_get_wtime(); c.tl[1] += tp1 - tp0;
    c.sb_c = sb; c.sbb_c = sbb;
    lmc_finish3(c, y, sa, sb, saa, sbb, sab, tp1);
}

void cluster_lmc3(Ctx& c, const float* y, const Pool& p, float* extra, bool has_extra) {
    const int kl = p.kl; const int nok = (int)p.ok.size(); const int64_t np_ = (int64_t)p.iu0.size();
    std::vector<double> mu((size_t)3 * kl, 0.0);
    const int T = c.nthreads;
    std::vector<double> part((size_t)T * 3 * kl, 0.0);
#pragma omp parallel num_threads(T)
    {
        double* pm = part.data() + (int64_t)omp_get_thread_num() * 3 * kl;
#pragma omp for schedule(static)
        for (int64_t i = 0; i < c.n; ++i) { const int a = p.lab[i]; for (int d = 0; d < 3; ++d) pm[3 * a + d] += y[3 * i + d]; }
    }
    for (int t = 0; t < T; ++t) for (int k = 0; k < 3 * kl; ++k) mu[k] += part[(int64_t)t * 3 * kl + k];
    std::vector<double> g2((size_t)3 * nok);
    for (int u = 0; u < nok; ++u) { const int a = p.ok[u]; const double w = std::max(p.cntl[a], 1.f);
        for (int d = 0; d < 3; ++d) g2[3 * u + d] = mu[3 * a + d] / w; }
    std::vector<double> s2(np_), av(np_);
    double sa = 0, sb = 0;
    for (int64_t e = 0; e < np_; ++e) {
        double ss = 1e-8;
        for (int d = 0; d < 3; ++d) { const double dv = g2[3 * p.iu0[e] + d] - g2[3 * p.iu1[e] + d]; ss += dv * dv; }
        s2[e] = ss; av[e] = std::pow(ss, 0.25); sa += av[e]; sb += p.dh[e];
    }
    const double ma = sa / np_, mb = sb / np_;
    double saa = 0, sbb = 0, sab = 0;
    for (int64_t e = 0; e < np_; ++e) { const double ac = av[e] - ma, bc = p.dh[e] - mb; saa += ac * ac; sbb += bc * bc; sab += ac * bc; }
    const double na = std::sqrt(saa) + 1e-12, nb = std::sqrt(sbb) + 1e-12, r = sab / (na * nb);
    c.last_rg = r;
    std::vector<double> gk((size_t)3 * nok, 0.0);
    for (int64_t e = 0; e < np_; ++e) {
        const double gdl = -((p.dh[e] - mb) / nb - r * (av[e] - ma) / na) / na;
        const double coef = gdl * 0.5 * std::pow(s2[e], -0.75);
        const int u = p.iu0[e], v = p.iu1[e];
        for (int d = 0; d < 3; ++d) { const double dv = g2[3 * u + d] - g2[3 * v + d]; gk[3 * u + d] += coef * dv; gk[3 * v + d] -= coef * dv; }
    }
    std::vector<float> gc((size_t)3 * kl, 0.f);
    for (int u = 0; u < nok; ++u) { const int a = p.ok[u]; const double w = std::max(p.cntl[a], 1.f);
        for (int d = 0; d < 3; ++d) gc[3 * a + d] = (float)(c.gmics_w * c.gscale * gk[3 * u + d] / w); }
    const double far = c.far_own ? inv_mean_r2(y, c.n, 3) : 0.0;
#pragma omp parallel for
    for (int64_t i = 0; i < c.n; ++i) {
        const int a = p.lab[i];
        const float w = (float)bulk(y + 3 * i, 3, far);
        for (int d = 0; d < 3; ++d) { if (has_extra) extra[3 * i + d] += w * gc[3 * a + d]; else extra[3 * i + d] = w * gc[3 * a + d]; }
    }
}

void step3(Ctx& c, float* y, float* upd, float* gains, const float* attr, const float* rep, const float* extra,
           bool has_extra, float exag, float mom, float lr) {
    const int64_t n = c.n;
    double s0 = 0, s1 = 0, s2 = 0;
#pragma omp parallel for reduction(+ : s0, s1, s2) schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        for (int d = 0; d < 3; ++d) {
            float g = 4.f * (exag * attr[3 * i + d] - rep[3 * i + d]);
            if (has_extra) g += extra[3 * i + d];
            const float u = upd[3 * i + d];
            const bool same = ((g > 0) == (u > 0)) && g != 0 && u != 0;
            const float gn = same ? gains[3 * i + d] * 0.8f : gains[3 * i + d] + 0.2f;
            gains[3 * i + d] = std::max(gn, 0.01f);
            upd[3 * i + d] = mom * u - lr * gains[3 * i + d] * g;
        }
        const float nr = std::sqrt(upd[3 * i] * upd[3 * i] + upd[3 * i + 1] * upd[3 * i + 1] + upd[3 * i + 2] * upd[3 * i + 2]);
        if (nr > 5.f) for (int d = 0; d < 3; ++d) upd[3 * i + d] *= 5.f / nr;
        for (int d = 0; d < 3; ++d) y[3 * i + d] += upd[3 * i + d];
        s0 += y[3 * i]; s1 += y[3 * i + 1]; s2 += y[3 * i + 2];
    }
    const float m0 = (float)(s0 / n), m1 = (float)(s1 / n), m2 = (float)(s2 / n);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) { y[3 * i] -= m0; y[3 * i + 1] -= m1; y[3 * i + 2] -= m2; }
}

int64_t snap3(Ctx& c, float* y, float* upd, float* gains, const float* pw, float thresh) {
    const int64_t n = c.n;
    std::vector<float> mu((size_t)3 * n); std::vector<uint8_t> far((size_t)n);
    const float t2 = thresh * thresh;
    int64_t cnt = 0;
#pragma omp parallel for schedule(static) reduction(+ : cnt)
    for (int64_t i = 0; i < n; ++i) {
        double a[3] = {0, 0, 0};
        for (int64_t e = c.rowptr[i]; e < c.rowptr[i + 1]; ++e) { const float p = c.P[e]; const int64_t j = c.col[e]; for (int d = 0; d < 3; ++d) a[d] += p * y[3 * j + d]; }
        float mm[3]; for (int d = 0; d < 3; ++d) mm[d] = (float)a[d] / pw[i];
        double s = 0;
        for (int64_t e = c.rowptr[i]; e < c.rowptr[i + 1]; ++e) {
            const int64_t j = c.col[e]; float q = 0.f;
            for (int d = 0; d < 3; ++d) { const float dv = y[3 * j + d] - mm[d]; q += dv * dv; }
            s += c.P[e] * q;
        }
        const float sp = (float)s / pw[i];
        float e2 = 0.f; for (int d = 0; d < 3; ++d) { const float ev = y[3 * i + d] - mm[d]; e2 += ev * ev; mu[3 * i + d] = mm[d]; }
        far[i] = e2 > t2 * std::max(sp, 1e-8f);
        cnt += far[i];
    }
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) if (far[i]) for (int d = 0; d < 3; ++d) { y[3 * i + d] = mu[3 * i + d]; upd[3 * i + d] = 0.f; gains[3 * i + d] = 1.f; }
    return cnt;
}
