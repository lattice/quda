#!/bin/bash
#
# Local (glimmlicht) build configuration for this QUDA tree.
#
# This tree is the plain QUDA that the qcd library is built against; its
# interface (see lib/interface_quda.cpp and the QudaInvertParam members
# dd_enable / dd_block_size / dd_color in quda.h) exposes the block-local red-black
# domain decomposition the domain-decomposed operators of the qcd library request
# (_setQudaDD in qcd/src/quda_interface_dd.c), so that library can be built and
# linked against this tree instead of the DD fork in ../quda_dd.
#
# Machine specifics detected on this host:
#   - GPU:  NVIDIA GeForce GTX 1660  (compute capability 7.5 -> sm_75)
#   - CUDA: 12.0 in /usr/local/cuda-12.0 (driver 12.8)
#   - host compilers: gcc/g++ 9.4 (system), cmake 3.24
#   - MPI: OpenMPI (mpicc/mpirun in /usr/local/bin)
#   - no QMP/QIO installed -> build without them (QUDA_QMP=OFF, QUDA_QIO=OFF)
#
# The former cluster configuration (JURECA / juwelsbooster) was
#   -DQUDA_GPU_ARCH=sm_80 -DQUDA_QMP=ON -DQUDA_QIO=ON -DQUDA_DOWNLOAD_USQCD=ON
# with CMAKE_INSTALL_PREFIX="$(pwd)/../install/"; it is preserved in the git
# history.  The settings below match this host and are the ones the DD fork in
# ../quda_dd is built with (see ../quda_dd/do_cmake.sh), so that the two
# libraries instantiate the same kernels and the tests linked against them can
# be compared directly:
#
#   * QUDA_PRECISION is a bit mask over the QudaPrecision enum
#     (1 quarter, 2 half, 4 single, 8 double).  The qcd DD interface needs all of
#     double (outer precision), single (sloppy mixed-precision solver) and half
#     (multigrid null vectors / sloppy-preconditioner precision), i.e. 8+4+2 = 14,
#     which is also QUDA's own default.  Without single precision the runs stop
#     with "QUDA_PRECISION=10 does not enable single precision" in
#     copyGenericGauge.
#   * QUDA_MULTIGRID=ON: the DD tests of the qcd library solve with the
#     multigrid preconditioner (inv_type_precondition = QUDA_MG_INVERTER)
#   * QUDA_DOMAIN_DECOMPOSITION=7: all three domain decompositions of this tree —
#     the red-black DD (bit 0, the one the qcd DD interface requests through
#     dd_enable/dd_block_size/dd_color), the time-based DD (bit 1) and the 4D block
#     mask (bit 2, QUDA_DD_BLOCK_MASK).  The qcd library itself only needs bit 0,
#     but the DD tests of this tree (tests/dd_test.cpp, tests/dd_invert_test.cpp)
#     cover the other two as well, and instantiating all three in one build avoids
#     repeated full rebuilds (any change of a DD argument rebuilds the library, see
#     doc/DD4D_Schur_complement_plan.md §5, Phase 2)
#   * QUDA_DIRAC_STAGGERED=OFF and the two ndeg options OFF: the qcd library uses
#     Wilson/clover/twisted-mass operators only
#
SRCDIR=.

# CUDA toolkit used for this build
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.0}

# CMake: the cmake first in PATH (/usr/local/bin/cmake 3.24.3) was compiled
# without TLS/cURL support, so the `file(DOWNLOAD ...)` bootstrap of
# cmake/CPM.cmake (needed for the Eigen download) fails with
# "Unsupported protocol".  Use the self-contained Kitware binary that is
# already present in the home directory (the same one used for the
# ../quda_dd build) instead.
CMAKE_BIN=${CMAKE_BIN:-/home/neko/.local/cmake-3.30.5-linux-x86_64/bin/cmake}
if [ ! -x "${CMAKE_BIN}" ]; then
  echo "WARNING: ${CMAKE_BIN} not found, falling back to cmake in PATH" >&2
  CMAKE_BIN=cmake
fi

# Host compilers: QUDA 1.1 requires C++20 and include/array.h uses <concepts>,
# which is only provided by libstdc++ >= 10.  The system compiler on this host
# is gcc 9.4 (/usr/bin/c++), so use the gcc 11 toolchain that is unpacked in
# /tmp/gcc11 (the same one the ../quda_dd build uses).  nvcc picks this compiler
# up automatically, because quda sets CMAKE_CUDA_HOST_COMPILER to
# CMAKE_CXX_COMPILER.
GCC_DIR=${GCC_DIR:-/tmp/gcc11/bin}
C_COMPILER=${C_COMPILER:-${GCC_DIR}/x86_64-conda-linux-gnu-gcc}
CXX_COMPILER=${CXX_COMPILER:-${GCC_DIR}/x86_64-conda-linux-gnu-g++}
if [ ! -x "${CXX_COMPILER}" ]; then
  echo "WARNING: ${CXX_COMPILER} not found, falling back to system compilers" >&2
  C_COMPILER=/usr/bin/gcc
  CXX_COMPILER=/usr/bin/c++
fi

CXXFLAGS="-O2" \
CFLAGS="-O2" \
${CMAKE_BIN} -S ${SRCDIR} -B build \
-DCMAKE_INSTALL_PREFIX="$(pwd)/install" \
-DCMAKE_BUILD_TYPE=RELEASE \
-DCMAKE_C_COMPILER="${C_COMPILER}" \
-DCMAKE_CXX_COMPILER="${CXX_COMPILER}" \
-DCMAKE_CUDA_COMPILER="${CUDA_HOME}/bin/nvcc" \
-DQUDA_GPU_ARCH=sm_75 \
-DQUDA_BUILD_SHAREDLIB=ON \
-DQUDA_BUILD_ALL_TESTS=OFF \
-DQUDA_INSTALL_ALL_TESTS=OFF \
-DQUDA_INTERFACE_QDP=ON \
-DQUDA_INTERFACE_MILC=OFF \
-DQUDA_MPI=OFF \
-DQUDA_DIRAC_WILSON=ON \
-DQUDA_DIRAC_TWISTED_MASS=ON \
-DQUDA_DIRAC_TWISTED_CLOVER=ON \
-DQUDA_DIRAC_NDEG_TWISTED_CLOVER=OFF \
-DQUDA_DIRAC_NDEG_TWISTED_MASS=OFF \
-DQUDA_DIRAC_CLOVER=ON \
-DQUDA_DIRAC_STAGGERED=OFF \
-DQUDA_MULTIGRID=ON \
-DQUDA_DOMAIN_DECOMPOSITION=7 \
-DQUDA_PRECISION=14 \
-DQUDA_RECONSTRUCT=7 \
-DQUDA_DOWNLOAD_EIGEN=ON \
-DQUDA_NVSHMEM=OFF \
-DQUDA_QMP=OFF \
-DQUDA_QIO=OFF \
-DQUDA_DOWNLOAD_USQCD=OFF
