#!/usr/bin/env bash
# Builds cuda/kernels.fatbin, the GPU code of the CUDA library (anchormap/_cuda), from cuda/src: machine code for the NVIDIA generations sm_75, 80, 86,
# 89, 90 and 120. There is no PTX on purpose: a GPU without machine code here is left to the PyTorch / Triton engine. Needs nvcc of CUDA 12.8 (NVCC=path of nvcc). Run it after any
# change to a .cu or .cuh file. The host side (cuda/src/*.cpp) is compiled by setup.py and needs no CUDA toolkit.
# The committed file was made with nvcc 12.8, V12.8.61. That compiler is not repeatable for one kernel, force_b: from the same source it computes 1 + beta once
# or anew at each of its 200 uses, so that two builds can differ on some architectures (never seen on sm_120). Both forms do the same arithmetic.
set -euo pipefail
cd "$(dirname "$0")/../cuda/src"
G=""
for a in ${ARCHS:-75 80 86 89 90 120}; do G="$G -gencode arch=compute_$a,code=sm_$a"; done
"${NVCC:-nvcc}" -U_GNU_SOURCE -D_XOPEN_SOURCE=700 -D_DEFAULT_SOURCE -std=c++17 -O3 -fatbin -Xfatbin -compress-all -prec-div=false -prec-sqrt=false \
  -ftz=true -diag-suppress 177 $G kernels.cu -o ../kernels.fatbin
# checked by tests_pkg/test_cuda_library.py, also in the wheel jobs: the sources this binary was made from, and the binary
{ cat kernels.cu *.cuh | sha256sum | sed 's/-$/sources/'; (cd ..; sha256sum kernels.fatbin); } > ../kernels.sha256
ls -l ../kernels.fatbin
