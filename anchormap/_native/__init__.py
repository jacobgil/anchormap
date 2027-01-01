"""ctypes binding of the native CPU loop (anchor_native.cpp, C ABI, no Python headers).

Wheels ship prebuilt libraries (`_lib_v3*`: x86-64-v3 = AVX2/FMA, `_lib_v2*`: baseline x86-64-v2, `_lib*`: other
architectures); the best one this CPU supports is loaded. In a source checkout without them the library is compiled
on first use with g++ (OpenMP) into anchormap/_native/_build. FFTs: pocketfft (header-only, BSD-3, vendored here).
"""
import ctypes
import glob
import hashlib
import os
import sys
import platform
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'anchor_native.cpp')
# fast-math pieces without -ffast-math itself: that links crtfastmath, which turns on flush-to-zero for the whole
# process (numpy and everything else) when the library is loaded
COMMON = ['-O3', '-fopenmp', '-fno-math-errno', '-fno-trapping-math', '-fassociative-math', '-freciprocal-math', '-fno-signed-zeros', '-std=c++17', '-shared', '-fPIC']
LIBS = ['-lm']
_lib = None


def _has_avx2_fma():
    if platform.machine().lower() not in ('x86_64', 'amd64'):
        return False
    if os.name == 'nt':                     # Windows: PF_AVX2_INSTRUCTIONS_AVAILABLE (FMA ships with AVX2 on x86-64-v3 CPUs)
        try:
            return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))
        except Exception:
            return False
    try:
        flags = open('/proc/cpuinfo').read()
        return ' avx2' in flags and ' fma' in flags
    except OSError:
        pass
    try:                                    # macOS
        out = subprocess.run(['sysctl', '-n', 'machdep.cpu.leaf7_features', 'machdep.cpu.features'],
                             capture_output=True, text=True, timeout=5).stdout.upper()
        return 'AVX2' in out and 'FMA' in out
    except Exception:
        return False


def _x86():
    return platform.machine().lower() in ('x86_64', 'amd64')


def _prebuilt():
    names = (['_lib_v3', '_lib_v2'] if _has_avx2_fma() else ['_lib_v2']) if _x86() else ['_lib']
    for name in names:
        for ext in ('so', 'dylib', 'pyd'):
            hits = sorted(glob.glob(os.path.join(HERE, f'{name}.*{ext}')) + glob.glob(os.path.join(HERE, f'{name}.{ext}')))
            if hits:
                return hits[0]
    return None


def _build():
    """Compile for this machine (source checkouts; cached by source hash)."""
    if os.environ.get('ANCHORMAP_NO_BUILD') == '1':       # wheel tests: the prebuilt library must be found
        raise RuntimeError('anchormap: no prebuilt CPU library found (ANCHORMAP_NO_BUILD=1)')
    flags = COMMON + (['-march=x86-64-v3', '-mrecip=all'] if _has_avx2_fma() else ['-march=x86-64-v2'] if _x86() else [])
    src = b''.join(open(os.path.join(HERE, f), 'rb').read() for f in ('anchor_native.cpp', 'fft2d.hpp', 'simd.hpp', 'setup_kernels.inc', 'native3d.inc', 'polish.inc', 'rank.inc', 'transform.inc'))
    tag = hashlib.sha1(src + ' '.join(flags + LIBS).encode()).hexdigest()[:12]
    out_dir = os.environ.get('ANCHORMAP_NATIVE_BUILD', os.path.join(HERE, '_build'))
    os.makedirs(out_dir, exist_ok=True)
    so = os.path.join(out_dir, f'libanchor_native_{tag}.so')
    if not os.path.exists(so):
        tmp = so + f'.{os.getpid()}.tmp'
        cxx = os.environ.get('CXX', 'g++')
        try:
            subprocess.run([cxx, *flags, '-I', HERE, SRC, '-o', tmp, *LIBS], check=True)
        except (OSError, subprocess.CalledProcessError) as e:
            raise RuntimeError('anchormap: no prebuilt CPU library for this platform and compiling it failed '
                               f'({e}); install a wheel, or a C++17 compiler with OpenMP (set CXX)') from e
        os.replace(tmp, so)
    return so


def lib():
    global _lib
    if _lib is None:
        path = None if os.environ.get('ANCHORMAP_NATIVE_REBUILD') == '1' else _prebuilt()
        if sys.platform == 'darwin':
            try:            # macOS wheels use faiss-cpu's OpenMP runtime (one copy per process): load it first
                import faiss  # noqa: F401
            except ImportError:
                pass
        L = ctypes.CDLL(path or _build())
        P = ctypes.c_void_p; i64 = ctypes.c_int64; i32 = ctypes.c_int; f32 = ctypes.c_float; f64 = ctypes.c_double
        L.an_create.restype = P
        L.an_create.argtypes = [i64, i32, P, P, P, P, P, i32, P, f32, P, i32, i64, i32, f32, f32, f32, f32, i32, f32, i32,
                                ctypes.c_uint64]
        L.an_add_pool.argtypes = [P, P, i32, P, P, i32, P, P, i64, P]
        L.an_run.argtypes = [P, P, P, P, i32, i32, i32, i32, f32, f32, i32, f32, P]
        L.an_last.restype = f64; L.an_last.argtypes = [P, i32]
        L.an_free.argtypes = [P]
        L.an_set.argtypes = [P, i32, f64]
        L.an_seam.argtypes = [i64, P, P, P, P, P, i32, P, P, i32]
        L.an_seam3.argtypes = [i64, P, P, P, P, P, i32, P, P, i32]
        L.an_repulsion.restype = f64; L.an_repulsion.argtypes = [P, P, P]
        L.an_add_grouping.argtypes = [P, P, i32, P, i32]
        L.an_moms.argtypes = [P, P, i32]
        L.an_pull.argtypes = [P, P, P, f32, f32, i32]
        L.an_edge_share.argtypes = [i64, P, P, P, P, f32, P, i32]
        L.an_geo.argtypes = [P, P, P, i32]
        L.an_sched.argtypes = [P, P, i32]
        L.an_state.argtypes = [P, i32, P]
        L.an_perplexity_rows.argtypes = [i64, i32, P, f64, P, i32]
        L.an_paths.argtypes = [i32, P, P, P, P, i32]
        L.an_fuzzy_rows.argtypes = [i64, i32, P, i32, P, i32]
        L.an_sym_blend.restype = i64; L.an_sym_blend.argtypes = [i64, i32, P, P, f64, P, P, P, P, i32]
        L.an_smacof.argtypes = [i32, P, P, P, P, f64, i32, i32]
        L.an_smacof3.argtypes = [i32, P, P, P, P, f64, i32, i32]
        L.an_assign.argtypes = [P, i64, i32, P, i32, P, i32]
        L.an_emeans_epochs.argtypes = [P, i64, i32, P, i64, P, i32, i32, P, P, P, i32, i32]
        L.an_group_sums.argtypes = [P, i64, i32, P, P, i32, P, P]
        L.an_cross_edges.restype = i64; L.an_cross_edges.argtypes = [i64, P, P, P, P, i32, P, P, P, P, i32]
        L.an_knn_rerank.argtypes = [P, i64, i32, P, i32, i32, P, P, i32]
        for f in (L.an_knn_flat, L.an_knn_tree): f.restype = i64; f.argtypes = [P, i64, i32, i32, P, P, i32]
        L.an_hnsw_search.restype = i64; L.an_hnsw_search.argtypes = [P, i64, i32, P, P, P, i32, i32, i32, i32, P, P, i32]
        L.an_wpolish.argtypes = [P, i64, i32, P, i32, i32, i32, i32, P, f32, f32, f32, i32, i32, f32]
        L.an_rankpolish.restype = f32; L.an_rankpolish.argtypes = [P, i64, P, i32, P, P, P, P] + [i32] * 11 + [f32] * 6 + [i32] * 2 + [f32] * 4 + [P, P, i32, f32, i32, i32]
        L.an_landmark_ranks.argtypes = [P, i64, i32, P, i32, P, i32]
        L.an_tf_rank.argtypes = [P, i64, P, P, i32, P, i32, P, P, P, P] + [i32] * 5 + [f32] * 4 + [i32] * 2 + [f32] * 3 + [i32]
        L.an_snap.restype = i64; L.an_snap.argtypes = [P, P, P, P, P, f32]
        L.an_tf_near.argtypes = [i32, i64, P, P, i64, P, P, P, f64, f32, f32, P, i32]
        L.an_tf_refine.argtypes = [i64, P, P, P, i32, P, P, P, P, P, i32, i32, f32, f32, f32, i32]
        _lib = L
    return _lib


def ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


class NativeLoop:
    """Owns the C++ context and keeps every array it points to alive."""

    def __init__(self, x, rowptr, col, P, assign, kc, G, geo_w, cntc, L, m, coherent, mix, lmc_w, gmics_w, cell,
                 max_n, alpha, threads, seed):
        self._keep = [np.ascontiguousarray(x, np.float32), np.ascontiguousarray(rowptr, np.int64),
                      np.ascontiguousarray(col, np.int32), np.ascontiguousarray(P, np.float32),
                      np.ascontiguousarray(assign, np.int32), np.ascontiguousarray(G, np.float32),
                      np.ascontiguousarray(cntc, np.float64)]
        x_, rp, cl, P_, a_, G_, cn = self._keep
        self.L = lib()
        self.h = self.L.an_create(len(x_), x_.shape[1], ptr(x_), ptr(rp), ptr(cl), ptr(P_), ptr(a_), int(kc), ptr(G_),
                                  float(geo_w), ptr(cn), int(L), int(m), int(coherent), float(mix), float(lmc_w),
                                  float(gmics_w), float(cell), int(max_n), float(alpha), int(threads), int(seed))
        self.timing = np.zeros(4)

    def grouping(self, assign, kc, every):
        a = np.ascontiguousarray(assign, np.int32); cn = np.maximum(np.bincount(a, minlength=kc), 1).astype(np.float64)
        self._keep += [a, cn]; self.L.an_add_grouping(self.h, ptr(a), len(cn), ptr(cn), int(every))

    def pull(self, g, h, w, dof, start):
        """The long-range pull (_gpu_loop.py) from iteration `start` on; g, h float32 [n], read in place: the caller keeps h up to date."""
        self._keep += [g, h]; self.L.an_pull(self.h, ptr(g), ptr(h), float(w), float(dof), int(start))

    def momentum(self, w):
        w = np.ascontiguousarray(w, np.float32); self.L.an_moms(self.h, ptr(w), len(w))

    def geodesics(self, assign, G):
        """Distances along the data between centres of their own (finer than the groups of the shared pull)."""
        a = np.ascontiguousarray(assign, np.int32); G = np.ascontiguousarray(G, np.float32)
        if G.shape != (len(G), len(G)) or a.min() < 0 or a.max() >= len(G):
            raise ValueError('geodesics: centre ids out of range')
        self._keep += [a, G]; self.L.an_geo(self.h, ptr(a), ptr(G), len(G))

    def add_pool(self, lab, kl, cntl, ok, iu0, iu1, dh):
        lab = np.ascontiguousarray(lab, np.int32); cntl = np.ascontiguousarray(cntl, np.float32)
        ok = np.ascontiguousarray(ok, np.int32); iu0 = np.ascontiguousarray(iu0, np.int32)
        iu1 = np.ascontiguousarray(iu1, np.int32); dh = np.ascontiguousarray(dh, np.float64)
        self.L.an_add_pool(self.h, ptr(lab), int(kl), ptr(cntl), ptr(ok), len(ok), ptr(iu0), ptr(iu1), len(iu0), ptr(dh))

    def run(self, y, upd, gains, it0, it1, early_iters, total, tsne_exag, late, late_end, lr_div):
        for a in (y, upd, gains):
            assert a.dtype == np.float32 and a.flags.c_contiguous
        self.L.an_run(self.h, ptr(y), ptr(upd), ptr(gains), int(it0), int(it1), int(early_iters), int(total),
                      float(tsne_exag), float(late), int(late_end), float(lr_div), ptr(self.timing))

    def set(self, what, v):
        self.L.an_set(self.h, int(what), float(v))

    def snap(self, y, upd, gains, pw, thresh):
        return int(self.L.an_snap(self.h, ptr(y), ptr(upd), ptr(gains), ptr(pw), float(thresh)))

    def save_state(self):
        buf = np.zeros(2, np.uint64); self.L.an_state(self.h, 0, ptr(buf)); return buf

    def load_state(self, buf):
        self.L.an_state(self.h, 1, ptr(np.ascontiguousarray(buf, np.uint64)))

    def sched(self, w):
        """Per-iteration factor on the point and cluster LMC weights (GPU lmc_sched); LMC runs where it is > 0."""
        self._sched = np.ascontiguousarray(w, np.float32)
        self.L.an_sched(self.h, ptr(self._sched), len(self._sched))

    def __del__(self):
        try:
            self.L.an_free(self.h)
        except Exception:
            pass


def seam(item, y, kl, threads):
    """Rigid-move seam statistics (V [kl, kl, dim], S0 [kl]) over the cluster-crossing edges of one pool clustering."""
    if 'cross32' not in item:
        ce, cj, cp, pid = item['cross']
        item['cross32'] = (np.ascontiguousarray(ce, np.int32), np.ascontiguousarray(cj, np.int32),
                           np.ascontiguousarray(cp, np.float32), np.ascontiguousarray(pid, np.int32))
    ce, cj, cp, pid = item['cross32']
    dim = y.shape[1]
    V = np.empty((kl, kl, dim)); S0 = np.empty(kl)
    y = np.ascontiguousarray(y, np.float32)
    (lib().an_seam3 if dim == 3 else lib().an_seam)(len(ce), ptr(ce), ptr(cj), ptr(cp), ptr(pid), ptr(y), int(kl), ptr(V), ptr(S0), int(threads))
    return V, S0
