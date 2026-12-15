#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
CUDA_ARCH="${CUDA_ARCH:-sm_75}"
CUDA_BIN="/usr/local/cuda-11.8/bin"
[ -d "${CUDA_BIN}" ] && export PATH="${CUDA_BIN}:${PATH}"
mkdir -p bin
echo "[build] nvcc -O3 -std=c++17 -arch=${CUDA_ARCH} -Xcompiler -fopenmp src/cloud3d_mc.cu -> bin/cloud3d-gpu"
nvcc -O3 -std=c++17 -arch="${CUDA_ARCH}" -use_fast_math -Xcompiler -fopenmp src/cloud3d_mc.cu -o bin/cloud3d-gpu
FP64_CNT=$(cuobjdump --dump-sass bin/cloud3d-gpu | grep -E '\b(DFMA|DADD|DMUL|DSETP|F2F\.F64)\b' | wc -l || true)
echo "[build] OK: bin/cloud3d-gpu (GPU FP64 SASS instructions = ${FP64_CNT})"
