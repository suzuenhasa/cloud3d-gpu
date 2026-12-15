#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
CUDA_ARCH="${CUDA_ARCH:-sm_75}"
CUDA_BIN="/usr/local/cuda-11.8/bin"
[ -d "${CUDA_BIN}" ] && export PATH="${CUDA_BIN}:${PATH}"

HDF5_FLAGS=""
for cand in "${HDF5_ROOT:-}" /home/suzunik/anaconda3 /usr/lib/x86_64-linux-gnu/hdf5/serial /usr; do
    [ -z "$cand" ] && continue
    if [ -f "$cand/include/hdf5.h" ]; then
        INC="$cand/include"
        LIB="$cand/lib"
        [ -d "$cand/lib/x86_64-linux-gnu/hdf5/serial" ] && LIB="$cand/lib/x86_64-linux-gnu/hdf5/serial"
        HDF5_FLAGS="-DHAVE_HDF5 -I${INC} -L${LIB} -Xlinker -rpath,${LIB} -lhdf5"
        echo "[build] libhdf5 detected: inc=${INC} lib=${LIB} (100% native C++/CUDA GOES-19 & S5P reader enabled!)"
        break
    fi
done

mkdir -p bin
echo "[build] nvcc -O3 -std=c++17 -arch=${CUDA_ARCH} -Xcompiler -fopenmp src/cloud3d_mc.cu -> bin/cloud3d-gpu"
nvcc -O3 -std=c++17 -arch="${CUDA_ARCH}" -use_fast_math -Xcompiler -fopenmp src/cloud3d_mc.cu ${HDF5_FLAGS} -o bin/cloud3d-gpu
FP64_CNT=$(cuobjdump --dump-sass bin/cloud3d-gpu | grep -E '\b(DFMA|DADD|DMUL|DSETP|F2F\.F64)\b' | wc -l || true)
echo "[build] OK: bin/cloud3d-gpu (GPU FP64 SASS instructions = ${FP64_CNT})"
