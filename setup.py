"""Native CPU loop: plain shared libraries (C ABI, loaded with ctypes), one per x86-64 level.

Built as setuptools Extensions so that wheels carry them; they are not Python modules (no PyInit), so the export list
is the library's own `an_*` C functions. Compilers: GCC/Clang with OpenMP on Linux and macOS (libomp), MSVC on Windows.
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
DEPENDS = [os.path.join(NAT, f) for f in ('anchor_native.cpp', 'fft2d.hpp', 'setup_kernels.inc', 'native3d.inc')]
X86 = platform.machine().lower() in ('x86_64', 'amd64', 'x64', 'i686')
MSVC = sys.platform == 'win32'

if MSVC:
    # /openmp:llvm: OpenMP 3.x (min/max reductions, collapse, simd); /fp:fast is not used so float semantics stay strict
    COMMON = ['/O2', '/std:c++17', '/openmp:llvm', '/EHsc', '/DNOMINMAX']
    OMP_L = []
    LEVELS = [('_lib_v3', ['/arch:AVX2']), ('_lib_v2', [])] if X86 else [('_lib', [])]
else:
    # fast-math pieces without -ffast-math (which would link crtfastmath: flush-to-zero for the whole process)
    COMMON = ['-O3', '-fno-math-errno', '-fno-trapping-math', '-fassociative-math', '-freciprocal-math', '-fno-signed-zeros',
              '-std=c++17']
    if sys.platform == 'darwin':
        pre = os.environ.get('LIBOMP_PREFIX') or next((p for p in ('/opt/homebrew/opt/libomp', '/usr/local/opt/libomp')
                                                       if os.path.isdir(p)), '/opt/homebrew/opt/libomp')
        COMMON += ['-Xpreprocessor', '-fopenmp', f'-I{pre}/include']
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
        return exported()          # not a Python module: no PyInit_<name>


def lib(name, march):
    return Extension(f'anchormap._native.{name}', sources=[os.path.join(NAT, f'{name}.cpp')], depends=DEPENDS,
                     include_dirs=[NAT], extra_compile_args=COMMON + march, extra_link_args=OMP_L, language='c++')


setup(ext_modules=[lib(n, m) for n, m in LEVELS], cmdclass={'build_ext': BuildLib})
