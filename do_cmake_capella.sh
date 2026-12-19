#!/bin/bash
#
# QUDA build configuration on the machine "capella".
#
# The compiler paths of capella (each can be overridden from the environment):
#
#   C_COMPILER    = /usr/lib64/openmpi/bin/mpicc
#   CXX_COMPILER  = /usr/lib64/openmpi/bin/mpicxx
#   CUDA_COMPILER = /usr/local/cuda-13.0/bin/nvcc
#
# This is a wrapper around do_cmake.sh of this tree: it sets the three compiler
# paths of capella, enables MPI (the cluster runs one MPI rank per GPU; a QUDA
# built without MPI cannot pick the device itself, see QUDA_DEVICE in the qcd_dd
# test scripts) and names the GPU architecture.  The rest of the configuration -
# the DD/multigrid switches that make the kernels the qcd_dd interface needs
# (QUDA_DOMAIN_DECOMPOSITION=7, QUDA_MULTIGRID=ON, QUDA_PRECISION=14, ...) - is
# the one of do_cmake.sh, so the same kernels are instantiated as on the local
# machine.  The build tree is the same (./build), i.e. the two configurations
# replace each other; remove build/ (or use another build directory through
# CMake) when switching between them.
#
# Usage (from the root of this QUDA tree):
#
#   bash ./do_cmake_capella.sh
#   cmake --build build -j <n> --target quda
#
#   # the QUDA test binaries against it (dd_test, dd_invert_test, invert_test,
#   # laph_test - see doc/multi_level_implementation.md):
#   cmake --build build -j <n> --target dd_test dd_invert_test invert_test laph_test
#
# and then the qcd_dd side (the library links this build/lib/libquda.so):
#
#   cd ../qcd_dd/build && ./compile_capella.sh L8 1 1 1 1
#
# QUDA_GPU_ARCH: the architecture the kernels are compiled for.  If not set, the
# compute capability of the GPU this node sees is used (nvidia-smi, e.g. 8.0 ->
# sm_80); on a node without a visible GPU (login node) it falls back to sm_80
# and says so.  Set it explicitly if the GPUs of the partition differ:
#
#   QUDA_GPU_ARCH=sm_90 bash ./do_cmake_capella.sh
#
set -e
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)

# --- the capella compiler paths ---------------------------------------------
C_COMPILER=${C_COMPILER:-/usr/lib64/openmpi/bin/mpicc}
CXX_COMPILER=${CXX_COMPILER:-/usr/lib64/openmpi/bin/mpicxx}
CUDA_COMPILER=${CUDA_COMPILER:-/usr/local/cuda-13.0/bin/nvcc}

for c in "${C_COMPILER}" "${CXX_COMPILER}" "${CUDA_COMPILER}"; do
  if [ ! -x "${c}" ]; then
    echo "ERROR: ${c} not found (set C_COMPILER / CXX_COMPILER / CUDA_COMPILER)" >&2
    exit 1
  fi
done

# the CUDA toolkit the CUDA compiler belongs to: <toolkit>/bin/nvcc
CUDA_HOME=${CUDA_HOME:-$(cd "$(dirname "${CUDA_COMPILER}")/.." && pwd)}

# --- the GPU architecture ---------------------------------------------------
if [ -z "${QUDA_GPU_ARCH}" ]; then
  cap=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '. ')
  fi
  if [ -n "${cap}" ]; then
    QUDA_GPU_ARCH="sm_${cap}"
  else
    QUDA_GPU_ARCH=sm_80
    echo "WARNING: no GPU visible on this node, configuring for QUDA_GPU_ARCH=${QUDA_GPU_ARCH};" >&2
    echo "         set QUDA_GPU_ARCH for another architecture (e.g. QUDA_GPU_ARCH=sm_90)" >&2
  fi
fi

# MPI on: the cluster runs one rank per GPU, QUDA maps the ranks to the devices
QUDA_MPI=${QUDA_MPI:-ON}
# the cmake in PATH (the local machine's Kitware binary of do_cmake.sh does not
# exist on capella)
CMAKE_BIN=${CMAKE_BIN:-cmake}

export C_COMPILER CXX_COMPILER CUDA_COMPILER CUDA_HOME QUDA_GPU_ARCH QUDA_MPI CMAKE_BIN

echo "=== QUDA configuration for capella ==="
echo "  C compiler    : ${C_COMPILER}"
echo "  C++ compiler  : ${CXX_COMPILER}"
echo "  CUDA compiler : ${CUDA_COMPILER}"
echo "  CUDA toolkit  : ${CUDA_HOME}"
echo "  GPU arch      : ${QUDA_GPU_ARCH}"
echo "  MPI           : ${QUDA_MPI}"

cd "${SCRIPT_DIR}"
exec bash ./do_cmake.sh
