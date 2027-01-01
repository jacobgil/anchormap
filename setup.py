"""Native CPU loop: plain shared libraries (C ABI, loaded with ctypes), one per x86-64 level.

Built as setuptools Extensions so that wheels carry them; they are not Python modules (no PyInit), so the export list
is the library's own `an_*` C functions. Compilers: GCC/Clang with OpenMP on Linux and macOS (libomp), clang-cl with
LLVM's OpenMP on Windows.
"""
import glob
import os
import platform
import re
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

HERE = os.path.dirname(os.path.abspath(__file__))
NAT = os.path.join('anchormap', '_native')
DEPENDS = [os.path.join(NAT, f) for f in ('anchor_native.cpp', 'fft2d.hpp', 'simd.hpp', 'setup_kernels.inc', 'native3d.inc', 'polish.inc', 'rank.inc', 'transform.inc')]
# ANCHORMAP_TARGET_MACHINE: the target CPU when cross-compiling (conda-forge builds osx-arm64 / linux-aarch64 on x86-64)
X86 = (os.environ.get('ANCHORMAP_TARGET_MACHINE') or platform.machine()).lower() in ('x86_64', 'amd64', 'x64', 'i686')
MSVC = sys.platform == 'win32'

LLVM = os.environ.get('ANCHORMAP_LLVM', r'C:\Program Files\LLVM')
if MSVC:
    # Windows: clang-cl (LLVM) with LLVM's OpenMP runtime. MSVC's own OpenMP lacks simd / non-rectangular collapse
    # and MSVC has no __int128, which the native code uses. Same math flags as on Linux and macOS.
    COMMON = ['/O2', '/std:c++17', '/openmp', '/EHsc', '/DNOMINMAX', '/D_USE_MATH_DEFINES', '/D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH',
              '/clang:-fno-math-errno', '/clang:-fno-trapping-math', '/clang:-fassociative-math', '/clang:-freciprocal-math',
              '/clang:-fno-signed-zeros']
    OMP_L = [f'/LIBPATH:{os.path.join(LLVM, "lib")}', 'libomp.lib']
    LEVELS = ([('_lib_v3', ['/clang:-march=x86-64-v3', '/clang:-mrecip=all']), ('_lib_v2', ['/clang:-march=x86-64-v2'])]
              if X86 else [('_lib', [])])
else:
    # fast-math pieces without -ffast-math (which would link crtfastmath: flush-to-zero for the whole process)
    COMMON = ['-O3', '-fno-math-errno', '-fno-trapping-math', '-fassociative-math', '-freciprocal-math', '-fno-signed-zeros',
              '-std=c++17']
    if sys.platform == 'darwin':
        pre = os.environ.get('LIBOMP_PREFIX') or next((p for p in ('/opt/homebrew/opt/libomp', '/usr/local/opt/libomp')
                                                       if os.path.isdir(p)), '/opt/homebrew/opt/libomp')
        COMMON += ['-Xpreprocessor', '-fopenmp', f'-I{pre}/include']
        if os.environ.get('ANCHORMAP_FAISS_OMP') == '1':
            # macOS wheels: no OpenMP copy of our own. faiss-cpu (a dependency) ships libomp in faiss/.dylibs; linking
            # to @rpath/libomp.dylib with this rpath loads that same file, so the process has one OpenMP runtime
            # (two copies abort, or hang with KMP_DUPLICATE_LIB_OK).
            OMP_L = [f'-L{pre}/lib', '-lomp', '-Wl,-rpath,@loader_path/../../faiss/.dylibs', '-lc++']
        else:
            OMP_L = [f'-L{pre}/lib', '-lomp', f'-Wl,-rpath,{pre}/lib', '-lc++']   # setuptools links with the C driver
    else:
        COMMON += ['-fopenmp']
        OMP_L = ['-fopenmp', '-lstdc++']                    # setuptools links with the C driver
    LEVELS = ([('_lib_v3', ['-march=x86-64-v3', '-mtune=generic', '-mrecip=all']), ('_lib_v2', ['-march=x86-64-v2', '-mtune=generic'])]
              if X86 else [('_lib', [])])


def exported():
    """The C ABI: every `an_*` function defined at the start of a line (static helpers are excluded)."""
    names = set()
    for f in DEPENDS:
        txt = open(os.path.join(HERE, f), encoding='utf-8').read()
        names |= set(re.findall(r'^(?:void\s*\*?|int|int64_t|double|float|uint64_t)\s+\*?\s*(an_\w+)\s*\(', txt, re.M))
    return sorted(names)


class BuildLib(build_ext):
    def get_export_symbols(self, ext):
        return [] if ext.name.startswith('anchormap._cuda') else exported()          # not a Python module: no PyInit_<name>

    def build_extensions(self):
        if MSVC:
            cc = self.compiler
            if not getattr(cc, 'initialized', True):
                cc.initialize()
            clang = os.path.join(LLVM, 'bin', 'clang-cl.exe')
            if not os.path.exists(clang):
                raise RuntimeError(f'anchormap needs clang-cl (LLVM) on Windows: {clang} not found; set ANCHORMAP_LLVM')
            cc.cc = clang
            # no whole-program optimisation: link.exe cannot read clang's LTO objects
            # static C++ runtime (/MT): no dependency on the user's msvcp140.dll version
            cc.compile_options = ['/MT' if o == '/MD' else o for o in cc.compile_options if o != '/GL']
            cc.ldflags_shared = [o for o in cc.ldflags_shared if o != '/LTCG']
            if hasattr(cc, '_ldflags'):
                for k, v in list(cc._ldflags.items()):
                    cc._ldflags[k] = [o for o in v if o != '/LTCG']
        super().build_extensions()


def lib(name, march):
    return Extension(f'anchormap._native.{name}', sources=[os.path.join(NAT, f'{name}.cpp')], depends=DEPENDS,
                     include_dirs=[NAT], extra_compile_args=COMMON + march, extra_link_args=OMP_L, language='c++')


def cuda_lib():
    """The CUDA library (anchormap/_cuda): the host side is compiled here, the GPU code is cuda/kernels.fatbin (tools/build_cuda.sh), embedded by
    the assembler. Linux on x86-64 only. It opens the NVIDIA driver at run time: no CUDA toolkit is needed to build or use it."""
    if not (sys.platform == 'linux' and X86):
        return []
    src = os.path.join('cuda', 'src')
    return [Extension('anchormap._cuda._library', sources=[os.path.join(src, f) for f in ('rt.cpp', 'engine.cpp')],
                      depends=[os.path.join('cuda', 'kernels.fatbin'), os.path.join(src, 'rt.h'), os.path.join(src, 'fit.inc'), os.path.join(src, 'loop3.inc')],
                      include_dirs=[os.path.join('cuda', 'include')], define_macros=[('FATBIN', '"cuda/kernels.fatbin"')],
                      extra_compile_args=['-O3', '-std=c++17', '-march=x86-64-v2', '-g0'], extra_link_args=['-lstdc++', '-ldl', '-s'], language='c++')]


setup(ext_modules=[lib(n, m) for n, m in LEVELS] + cuda_lib(), cmdclass={'build_ext': BuildLib})
