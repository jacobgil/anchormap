// Runtime: the CUDA driver library opened at run time (libcuda.so.1), one context, one stream, a memory pool, the embedded fatbin, launches, copies, errors.
#pragma once
#include <cuda.h>
#include <dlfcn.h>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
typedef long long i64; typedef unsigned int u32;
struct Err : std::runtime_error { int code; Err(int c, const std::string& s) : std::runtime_error(s), code(c) {} };       // 1 no GPU / driver, 2 architecture, 3 memory, 4 other
[[noreturn]] inline void fail(int c, const char* f, ...) { char b[1024]; va_list a; va_start(a, f); vsnprintf(b, sizeof b, f, a); va_end(a); throw Err(c, b); }
#define DRV(X) X(cuInit, "cuInit") X(cuDriverGetVersion, "cuDriverGetVersion") X(cuDeviceGetCount, "cuDeviceGetCount") X(cuDeviceGet, "cuDeviceGet") X(cuDeviceGetName, "cuDeviceGetName") X(cuDeviceGetAttribute, "cuDeviceGetAttribute") \
  X(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain") X(cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2") X(cuCtxPushCurrent, "cuCtxPushCurrent_v2") X(cuCtxPopCurrent, "cuCtxPopCurrent_v2") \
  X(cuMemGetInfo, "cuMemGetInfo_v2") X(cuMemAlloc, "cuMemAlloc_v2") X(cuMemFree, "cuMemFree_v2") X(cuMemAllocHost, "cuMemAllocHost_v2") X(cuMemFreeHost, "cuMemFreeHost") X(cuMemHostGetDevicePointer, "cuMemHostGetDevicePointer_v2") \
  X(cuMemcpyHtoD, "cuMemcpyHtoD_v2") X(cuMemcpyDtoH, "cuMemcpyDtoH_v2") X(cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2") X(cuMemcpyDtoDAsync, "cuMemcpyDtoDAsync_v2") X(cuMemsetD8Async, "cuMemsetD8Async") X(cuMemsetD32Async, "cuMemsetD32Async") \
  X(cuModuleLoadData, "cuModuleLoadData") X(cuModuleUnload, "cuModuleUnload") X(cuModuleGetFunction, "cuModuleGetFunction") X(cuLaunchKernel, "cuLaunchKernel") X(cuStreamCreate, "cuStreamCreate") X(cuStreamSynchronize, "cuStreamSynchronize") \
  X(cuEventCreate, "cuEventCreate") X(cuEventDestroy, "cuEventDestroy_v2") X(cuEventRecord, "cuEventRecord") X(cuEventSynchronize, "cuEventSynchronize") X(cuEventElapsedTime, "cuEventElapsedTime") X(cuGetErrorName, "cuGetErrorName")
struct Drv {
#define X(f, s) decltype(&::f) f = nullptr;
    DRV(X)
#undef X
};
extern Drv D_; extern const unsigned char am_fatbin[];
void ck_(CUresult r, const char* what);
#define CU(call) ck_(D_.call, #call)
typedef CUdeviceptr Ptr;
struct Fn { CUfunction f = nullptr; int threads = 128, shared = 0, items = 0; const char* nm = "?"; };
struct Prof { const char* nm; CUevent a, b; };       // items: work items per block (0: the caller's)
struct Rt {
    bool up = false; CUdevice dev; CUcontext ctx; CUstream st; CUmodule mod; char name[128]; int cc = 0; std::map<std::string, Fn> fns; i64 launches = 0; double t_init = 0, t_ctx = 0, t_mod = 0;
    struct Blk { Ptr base; size_t size; std::map<size_t, size_t> fr; }; std::vector<Blk> blk; std::map<Ptr, size_t> used; size_t held = 0, inuse = 0, peak = 0, speak = 0, sheld = 0, cap = 0;       // pool: large blocks, first fit, merged on free
    bool prof = false; std::vector<Prof> pv; char* pin = nullptr; Ptr pinD = 0; static constexpr size_t PIN = 8 << 20;
    void start(); Fn& fn(const char* nm);
    Ptr alloc(size_t b); void free(Ptr p); void trim(size_t over = 0);        // gives back the free blocks of more than `over` bytes
    void sync() { CU(cuStreamSynchronize(st)); }
    void launch(Fn& f, unsigned gx, unsigned gy, void** a) { if (!gx || !gy) return; launches++; if (prof) { Prof q{f.nm}; D_.cuEventCreate(&q.a, 0); D_.cuEventCreate(&q.b, 0); D_.cuEventRecord(q.a, st); D_.cuLaunchKernel(f.f, gx, gy, 1, f.threads, 1, 1, f.shared, st, a, nullptr); D_.cuEventRecord(q.b, st); pv.push_back(q); return; } CUresult r = D_.cuLaunchKernel(f.f, gx, gy, 1, f.threads, 1, 1, f.shared, st, a, nullptr); if (r) ck_(r, "cuLaunchKernel"); }
};
extern Rt R;
template <class T> struct Buf { Ptr p = 0; size_t n = 0; bool own = true; Buf() {} explicit Buf(size_t n_) : p(R.alloc(n_ * sizeof(T))), n(n_) {} Buf(const Buf&) = delete; Buf(Buf&& o) : p(o.p), n(o.n), own(o.own) { o.p = 0; } Buf& operator=(Buf&& o) { std::swap(p, o.p); std::swap(n, o.n); std::swap(own, o.own); return *this; }
    ~Buf() { if (p && own) R.free(p); } operator Ptr() const { return p; } Ptr at(size_t i) const { return p + i * sizeof(T); }
    void zero() { CU(cuMemsetD8Async(p, 0, n * sizeof(T), R.st)); } void put(const T* h, size_t c, size_t off = 0) { if (c) CU(cuMemcpyHtoDAsync(at(off), h, c * sizeof(T), R.st)); }
    void get(T* h, size_t c, size_t off = 0) const { R.sync(); if (c) CU(cuMemcpyDtoH(h, at(off), c * sizeof(T))); } };
template <class... A> inline void run(Fn& f, i64 gx, unsigned gy, A... a) { static unsigned long long no_scratch = 0; void* p[] = {(void*)&a..., &no_scratch}; R.launch(f, (unsigned)gx, gy, p); }
inline double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
inline i64 cdiv(i64 a, i64 b) { return (a + b - 1) / b; }
