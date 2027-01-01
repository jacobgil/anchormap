#include "rt.h"
Drv D_; Rt R;
asm(".section .rodata\n.balign 64\n.global am_fatbin\nam_fatbin:\n.incbin \"" FATBIN "\"\n.balign 8\n.quad 0\n.previous\n");
void ck_(CUresult r, const char* what) {
    if (r == CUDA_SUCCESS) return; const char* s = "?"; if (D_.cuGetErrorName) D_.cuGetErrorName(r, &s);
    if (r == CUDA_ERROR_OUT_OF_MEMORY) fail(3, "the GPU is out of memory (%s)", what);
    fail(4, "CUDA driver error %s (%d) in %s", s, (int)r, what);
}
void Rt::start() {
    if (up) return; double t0 = now(); void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL); if (!h) fail(1, "no NVIDIA driver on this machine (libcuda.so.1 could not be opened)");
#define X(f, s) D_.f = (decltype(D_.f))dlsym(h, s); if (!D_.f) fail(1, "the NVIDIA driver is too old: it has no %s", s);
    DRV(X)
#undef X
    CUresult r = D_.cuInit(0); int c = 0; if (r == CUDA_ERROR_NO_DEVICE || (!r && (D_.cuDeviceGetCount(&c), c == 0))) fail(1, "no NVIDIA GPU is visible (CUDA_VISIBLE_DEVICES?)"); ck_(r, "cuInit");
    CU(cuDeviceGet(&dev, 0)); CU(cuDeviceGetName(name, sizeof name, dev)); int a, b; CU(cuDeviceGetAttribute(&a, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev)); CU(cuDeviceGetAttribute(&b, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev)); cc = 10 * a + b;
    double t1 = now(); CU(cuDevicePrimaryCtxRetain(&ctx, dev)); CU(cuCtxPushCurrent(ctx)); CU(cuStreamCreate(&st, 0)); double t2 = now();
    r = D_.cuModuleLoadData(&mod, am_fatbin);
    if (r == CUDA_ERROR_NO_BINARY_FOR_GPU || r == CUDA_ERROR_UNSUPPORTED_PTX_VERSION || r == CUDA_ERROR_INVALID_PTX || r == CUDA_ERROR_JIT_COMPILER_NOT_FOUND) { CUcontext q; D_.cuCtxPopCurrent(&q); fail(2, "this build has no GPU code for %s (compute capability %d.%d)", name, a, b); }
    ck_(r, "cuModuleLoadData"); CU(cuMemAllocHost((void**)&pin, PIN)); CU(cuMemHostGetDevicePointer(&pinD, pin, 0)); double t3 = now(); t_init = t1 - t0; t_ctx = t2 - t1; t_mod = t3 - t2; up = true;
}
Fn& Rt::fn(const char* nm) { auto it = fns.find(nm); if (it != fns.end()) return it->second; Fn f; CUresult r = D_.cuModuleGetFunction(&f.f, mod, nm); if (r) fail(4, "kernel %s is missing from the library", nm); return fns[nm] = f; }
Ptr Rt::alloc(size_t b) {
    b = (b + 511) & ~size_t(511); if (!b) b = 512; auto take = [&](Blk& k, size_t off, size_t sz) { k.fr.erase(off); if (sz > b) k.fr[off + b] = sz - b; Ptr p = k.base + off; used[p] = b; inuse += b; if (inuse > peak) peak = inuse; if (inuse > speak) speak = inuse; return p; };
    Blk* bk; size_t bo, bs; auto find = [&](bool any) { bk = nullptr; bs = ~size_t(0); for (auto& k : blk) if (any || b >= (8u << 20) || k.size <= (64u << 20)) for (auto& f : k.fr) if (f.second >= b && f.second < bs) { bk = &k; bo = f.first; bs = f.second; } return bk != nullptr; }; if (find(false)) return take(*bk, bo, bs);        // the smallest piece that fits; buffers under 8 MiB stay out of the large blocks, which they would keep from being given back
    size_t s = b > (32u << 20) ? ((b + (2u << 20) - 1) & ~size_t((2u << 20) - 1)) : (64u << 20); Ptr p; if (b > (32u << 20) && held + s > (512u << 20)) trim(64u << 20); auto get = [&] { return cap && held + s > cap ? CUDA_ERROR_OUT_OF_MEMORY : D_.cuMemAlloc(&p, s); }; CUresult r = get();        // free large blocks go back before a new one is taken: the sum of the blocks stays near what is in use (not worth the driver's time below 512 MiB)
    if (r == CUDA_ERROR_OUT_OF_MEMORY) { if (find(true)) return take(*bk, bo, bs); trim(); r = get(); }
    if (r == CUDA_ERROR_OUT_OF_MEMORY) { size_t fr = 0, tot = 0; D_.cuMemGetInfo(&fr, &tot); fail(3, "the GPU is out of memory: %.0f MiB more needed, %.0f of %.0f MiB free, %.0f MiB held by this library", s / 1048576., fr / 1048576., tot / 1048576., held / 1048576.); }
    ck_(r, "cuMemAlloc"); held += s; if (held > sheld) sheld = held; blk.push_back({p, s, {{0, s}}}); return take(blk.back(), 0, s);
}
void Rt::free(Ptr p) {
    auto u = used.find(p); if (u == used.end()) return; size_t b = u->second; used.erase(u); inuse -= b;
    for (auto& k : blk) if (p >= k.base && p < k.base + k.size) { size_t o = p - k.base; auto it = k.fr.emplace(o, b).first; auto nx = std::next(it); if (nx != k.fr.end() && it->first + it->second == nx->first) { it->second += nx->second; k.fr.erase(nx); }
        if (it != k.fr.begin()) { auto pv = std::prev(it); if (pv->first + pv->second == it->first) { pv->second += it->second; k.fr.erase(it); } } return; }
}
void Rt::trim(size_t over) { bool any = false; for (auto& k : blk) any |= k.size > over && k.fr.size() == 1 && k.fr.begin()->second == k.size; if (!any) return; sync(); for (size_t i = 0; i < blk.size();) if (blk[i].size > over && blk[i].fr.size() == 1 && blk[i].fr.begin()->second == blk[i].size) { D_.cuMemFree(blk[i].base); held -= blk[i].size; blk.erase(blk.begin() + i); } else i++; }
