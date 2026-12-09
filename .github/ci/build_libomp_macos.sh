#!/usr/bin/env bash
# LLVM's OpenMP runtime built for MACOSX_DEPLOYMENT_TARGET (Homebrew's libomp targets the runner's own macOS, which
# delocate rejects for wheels that support older macOS). Installs to $LIBOMP_PREFIX (default ~/libomp).
set -euo pipefail
V=19.1.7
PREFIX="${LIBOMP_PREFIX:-$HOME/libomp}"
TARGET="${MACOSX_DEPLOYMENT_TARGET:-11.0}"
W="$(mktemp -d)"
cd "$W"
for p in openmp cmake; do
  curl -fsSL -o "$p.tar.xz" "https://github.com/llvm/llvm-project/releases/download/llvmorg-$V/$p-$V.src.tar.xz"
  tar xf "$p.tar.xz"
done
mv "cmake-$V.src" cmake
cmake -S "openmp-$V.src" -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DCMAKE_OSX_DEPLOYMENT_TARGET="$TARGET" -DLIBOMP_INSTALL_ALIASES=OFF -DOPENMP_ENABLE_OMPT_TOOLS=OFF \
  -DLIBOMP_OMPD_SUPPORT=OFF -DLIBOMP_OMPT_SUPPORT=OFF -DOPENMP_ENABLE_LIBOMPTARGET=OFF
cmake --build build -j 4 --target install
# link name @rpath/libomp.dylib: the wheel resolves it to faiss-cpu's bundled copy (one OpenMP runtime per process)
install_name_tool -id @rpath/libomp.dylib "$PREFIX/lib/libomp.dylib"
ls -l "$PREFIX/lib" "$PREFIX/include"
