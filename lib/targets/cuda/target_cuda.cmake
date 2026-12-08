# ######################################################################################################################
# CUDA specific part of CMakeLists
set(CMAKE_CUDA_EXTENSIONS OFF)

set(QUDA_TARGET_CUDA ON)

if(DEFINED ENV{QUDA_GPU_ARCH})
  set(QUDA_DEFAULT_GPU_ARCH $ENV{QUDA_GPU_ARCH})
else()
  set(QUDA_DEFAULT_GPU_ARCH sm_70)
endif()
if(NOT QUDA_GPU_ARCH)
  message(STATUS "Building QUDA for GPU ARCH " "${QUDA_DEFAULT_GPU_ARCH}")
endif()

set(QUDA_GPU_ARCH
    ${QUDA_DEFAULT_GPU_ARCH}
    CACHE STRING "set the GPU architecture (sm_60, sm_70, sm_80 sm_90 sm_100)")
set_property(CACHE QUDA_GPU_ARCH PROPERTY STRINGS sm_60 sm_70 sm_80 sm_90 sm_100)
set(QUDA_GPU_ARCH_SUFFIX
    ""
    CACHE STRING "set the GPU architecture suffix (virtual, real). Leave empty for no suffix.")
set_property(CACHE QUDA_GPU_ARCH_SUFFIX PROPERTY STRINGS "real" "virtual" " ")
mark_as_advanced(QUDA_GPU_ARCH_SUFFIX)

# we don't yet use CMAKE_CUDA_ARCHITECTURES as primary way to set GPU architecture so marking it advanced to avoid
# confusion
mark_as_advanced(CMAKE_CUDA_ARCHITECTURES)

# ######################################################################################################################
# define CUDA flags
set(CMAKE_CUDA_HOST_COMPILER
    "${CMAKE_CXX_COMPILER}"
    CACHE FILEPATH "Host compiler to be used by nvcc")
set(CMAKE_CUDA_STANDARD ${CMAKE_CXX_STANDARD})
set(CMAKE_CUDA_STANDARD_REQUIRED True)
mark_as_advanced(CMAKE_CUDA_HOST_COMPILER)

set(CMAKE_CUDA_FLAGS_DEVEL
    "-g -O3 "
    CACHE STRING "Flags used by the CUDA compiler during regular development builds.")
set(CMAKE_CUDA_FLAGS_STRICT
    "-O3"
    CACHE STRING "Flags used by the CUDA compiler during strict jenkins builds.")
set(CMAKE_CUDA_FLAGS_RELEASE
    "-O3 -Xcompiler \"${CXX_OPT}\""
    CACHE STRING "Flags used by the CUDA compiler during release builds.")
set(CMAKE_CUDA_FLAGS_HOSTDEBUG
    "-g"
    CACHE STRING "Flags used by the CUDA compiler during host-debug builds.")
set(CMAKE_CUDA_FLAGS_DEBUG
    "-G -g -fno-inline"
    CACHE STRING "Flags used by the CUDA compiler during full (host+device) debug builds.")
set(CMAKE_CUDA_FLAGS_SANITIZE
    "-g -fno-inline \"-fsanitize=address,undefined\" "
    CACHE STRING "Flags used by the CUDA compiler during sanitizer debug builds.")

mark_as_advanced(CMAKE_CUDA_FLAGS_DEVEL)
mark_as_advanced(CMAKE_CUDA_FLAGS_STRICT)
mark_as_advanced(CMAKE_CUDA_FLAGS_RELEASE)
mark_as_advanced(CMAKE_CUDA_FLAGS_DEBUG)
mark_as_advanced(CMAKE_CUDA_FLAGS_HOSTDEBUG)
mark_as_advanced(CMAKE_CUDA_FLAGS_SANITIZE)
enable_language(CUDA)
message(STATUS "CUDA Compiler is " ${CMAKE_CUDA_COMPILER})
message(STATUS "Compiler ID is " ${CMAKE_CUDA_COMPILER_ID})
# TODO: Do we stil use that?
if(${CMAKE_CUDA_COMPILER} MATCHES "nvcc")
  set(QUDA_CUDA_BUILD_TYPE "NVCC")
  message(STATUS "CUDA Build Type: ${QUDA_CUDA_BUILD_TYPE}")
elseif(${CMAKE_CUDA_COMPILER} MATCHES "clang")
  set(QUDA_CUDA_BUILD_TYPE "Clang")
  message(STATUS "CUDA Build Type: ${QUDA_CUDA_BUILD_TYPE}")
elseif(${CMAKE_CUDA_COMPILER_ID} MATCHES "NVHPC")
  set(QUDA_CUDA_BUILD_TYPE "NVHPC")
  message(STATUS "CUDA Build Type: ${QUDA_CUDA_BUILD_TYPE}")
endif()

# Compiler detection records CMAKE_CUDA_COMPILER_TOOLKIT_ROOT from the nvcc in
# CMAKE_CUDA_COMPILER. Searching before enable_language follows CUDA_PATH or PATH
# and can attach a different toolkit's headers to that compiler.
find_package(CUDAToolkit REQUIRED)

if(QUDA_MNNVL AND CUDAToolkit_VERSION VERSION_LESS "12.3")
  message(FATAL_ERROR "QUDA_MNNVL requires CUDA Toolkit 12.3 or newer (found ${CUDAToolkit_VERSION}).")
endif()

# ######################################################################################################################
# CUDA specific QUDA options
include(CMakeDependentOption)

option(QUDA_VERBOSE_BUILD "display kernel register usage" OFF)
option(QUDA_JITIFY "build QUDA using Jitify" OFF)
option(QUDA_DOWNLOAD_NVSHMEM "Download NVSHMEM" OFF)
set(QUDA_NVSHMEM
    OFF
    CACHE BOOL "set to 'yes' to build the NVSHMEM multi-GPU code")
set(QUDA_NVSHMEM_HOME
    $ENV{NVSHMEM_HOME}
    CACHE PATH "path to NVSHMEM")
set(QUDA_GDRCOPY_HOME
    "/usr/local/gdrcopy"
    CACHE STRING "path to gdrcopy used when QUDA_DOWNLOAD_NVSHMEM is enabled")
# NVTX options
option(QUDA_INTERFACE_NVTX "add NVTX markup to interface calls" OFF)

if(CMAKE_CUDA_COMPILER_ID MATCHES "NVIDIA" OR CMAKE_CUDA_COMPILER_ID MATCHES "NVHPC")
  set(QUDA_HETEROGENEOUS_ATOMIC_SUPPORT ON)
  message(STATUS "Heterogeneous atomics support: ${QUDA_HETEROGENEOUS_ATOMIC_SUPPORT}")
endif()
cmake_dependent_option(QUDA_HETEROGENEOUS_ATOMIC "enable heterogeneous atomic support ?" ON
                       "QUDA_HETEROGENEOUS_ATOMIC_SUPPORT" OFF)
cmake_dependent_option(QUDA_HETEROGENEOUS_ATOMIC_INF_INIT "use infinity as the sentinel for heterogeneous atomic support?" ON
                       "QUDA_HETEROGENEOUS_ATOMIC_SUPPORT" OFF)

mark_as_advanced(QUDA_HETEROGENEOUS_ATOMIC)
mark_as_advanced(QUDA_HETEROGENEOUS_ATOMIC_INF_INIT)
mark_as_advanced(QUDA_JITIFY)
mark_as_advanced(QUDA_DOWNLOAD_NVSHMEM)
mark_as_advanced(QUDA_DOWNLOAD_NVSHMEM_TAR)
mark_as_advanced(QUDA_GDRCOPY_HOME)
mark_as_advanced(QUDA_VERBOSE_BUILD)
mark_as_advanced(QUDA_INTERFACE_NVTX)

# ######################################################################################################################
# CUDA specific variables
string(REGEX REPLACE sm_ "" QUDA_COMPUTE_CAPABILITY ${QUDA_GPU_ARCH})
if(${CMAKE_BUILD_TYPE} STREQUAL "RELEASE")
  set(QUDA_GPU_ARCH_SUFFIX real)
endif()
if(QUDA_GPU_ARCH_SUFFIX)
  set(CMAKE_CUDA_ARCHITECTURES "${QUDA_COMPUTE_CAPABILITY}-${QUDA_GPU_ARCH_SUFFIX}")
else()
  set(CMAKE_CUDA_ARCHITECTURES ${QUDA_COMPUTE_CAPABILITY})
endif()

set_target_properties(quda PROPERTIES CUDA_ARCHITECTURES ${CMAKE_CUDA_ARCHITECTURES})

message(STATUS "QUDA_GPU_ARCH: ${QUDA_GPU_ARCH}")

# Low FP64:FP32 parts (32:1 or 64:1). First-configure defaults: bulk float-float
# low, reductions mid. High-FP64 parts (70/80/90/100/107) stay IEEE double.
# QUDA_SCALAR_TYPE=float128 stays on IEEE double too: CCCL deletes the
# binary128 <-> fp32mp2 conversions those defaults would require.
set(_quda_low_fp64_caps 72 75 86 87 89 103 110 120 121)
string(REGEX MATCH "^[0-9]+" _quda_fp64_cap "${QUDA_COMPUTE_CAPABILITY}")
if(_quda_fp64_cap IN_LIST _quda_low_fp64_caps AND NOT QUDA_SCALAR_TYPE STREQUAL "float128")
  set(QUDA_FPMP_FLOATFLOAT_DEFAULT ON)
  set(QUDA_FPMP_FLOATFLOAT_ACCURACY_DEFAULT low)
  # An explicit QUDA_FPMP_FLOATFLOAT=OFF has to leave the reductions on IEEE double
  if(DEFINED QUDA_FPMP_FLOATFLOAT AND NOT QUDA_FPMP_FLOATFLOAT)
    set(QUDA_REDUCTION_TYPE_DEFAULT double)
  else()
    set(QUDA_REDUCTION_TYPE_DEFAULT floatfloat_mid)
  endif()
  message(STATUS "Low-FP64 arch ${QUDA_GPU_ARCH}: default float-float bulk=low, "
                 "reductions=${QUDA_REDUCTION_TYPE_DEFAULT}")
else()
  set(QUDA_FPMP_FLOATFLOAT_DEFAULT OFF)
  set(QUDA_FPMP_FLOATFLOAT_ACCURACY_DEFAULT high)
  set(QUDA_REDUCTION_TYPE_DEFAULT double)
  if(_quda_fp64_cap IN_LIST _quda_low_fp64_caps)
    message(STATUS "Low-FP64 arch ${QUDA_GPU_ARCH}: float-float defaults disabled "
                   "for QUDA_SCALAR_TYPE=float128")
  endif()
endif()
unset(_quda_low_fp64_caps)
unset(_quda_fp64_cap)

# ######################################################################################################################
# data order variables
cmake_dependent_option(LDG256 "are 256-bit load instructions supported" ON
  "${CMAKE_CUDA_COMPILER_VERSION} VERSION_GREATER_EQUAL 12.9 AND ${QUDA_COMPUTE_CAPABILITY} GREATER_EQUAL 100"
  OFF)

if(LDG256)
  set(QUDA_ORDER_DOUBLE "4" CACHE STRING "which data order to use for double precision fields (4 = default, 0 = legacy)")
  set(QUDA_ORDER_SINGLE "8" CACHE STRING "which data order to use for single precision fields (8 = default, 0 = legacy)")
  set(QUDA_ORDER_HALF "16" CACHE STRING "which data order to use for half precision fields (16 = default, 0 = legacy)")
  set(QUDA_ORDER_QUARTER "16" CACHE STRING "which data order to use for quarter precision fields (16 = default, 0 = legacy)")
else()
  set(QUDA_ORDER_DOUBLE "2" CACHE STRING "which data order to use for double precision fields (2 = default, 0 = legacy)")
  set(QUDA_ORDER_SINGLE "4" CACHE STRING "which data order to use for single precision fields (4 = default, 0 = legacy)")
  set(QUDA_ORDER_HALF "8" CACHE STRING "which data order to use for half precision fields (8 = default, 0 = legacy)")
  set(QUDA_ORDER_QUARTER "8" CACHE STRING "which data order to use for quarter precision fields (8 = default, 0 = legacy)")
endif()

# Default I2F alternative-path percentage: Blackwell and newer (sm_100+).
if(${QUDA_COMPUTE_CAPABILITY} GREATER_EQUAL 100)
  set(QUDA_ALTERNATIVE_I_TO_F_DEFAULT "25")
else()
  set(QUDA_ALTERNATIVE_I_TO_F_DEFAULT "0")
endif()
message(
  STATUS
  "I2F alternative-path cache default: ${QUDA_ALTERNATIVE_I_TO_F_DEFAULT}% (QUDA_COMPUTE_CAPABILITY=${QUDA_COMPUTE_CAPABILITY})")

# large arg support requires CUDA 12.1 and Volta+
cmake_dependent_option(QUDA_LARGE_KERNEL_ARG "enable large kernel arg support" ON
  "${CMAKE_CUDA_COMPILER_VERSION} VERSION_GREATER_EQUAL 12.1 AND ${QUDA_COMPUTE_CAPABILITY} GREATER_EQUAL 70"
  OFF)
message(STATUS "Large kernel arguments support: ${QUDA_LARGE_KERNEL_ARG}")
mark_as_advanced(QUDA_LARGE_KERNEL_ARG)

# single-precision vectorization presently disabled by default
cmake_dependent_option(QUDA_VECTORIZE_SINGLE "use vector instructions for single precision device code" ON
  "${CMAKE_CUDA_COMPILER_VERSION} VERSION_GREATER_EQUAL 13.2 AND ${QUDA_COMPUTE_CAPABILITY} GREATER_EQUAL 100"
  OFF)
message(STATUS "Single-precision vectorization support: ${QUDA_VECTORIZE_SINGLE}")
mark_as_advanced(QUDA_VECTORIZE_SINGLE)

# Set the maximum multi-RHS per kernel
if(QUDA_LARGE_KERNEL_ARG)
  set(QUDA_MAX_MULTI_RHS "64" CACHE STRING "maximum number of simultaneous RHS in a kernel")
else()
  set(QUDA_MAX_MULTI_RHS "16" CACHE STRING "maximum number of simultaneous RHS in a kernel")
endif()
message(STATUS "Max number of rhs per kernel: ${QUDA_MAX_MULTI_RHS}")

# Enable shared memory spilling
option(QUDA_SHARED_MEMORY_SPILL "enable shared memory spilling?" OFF)
mark_as_advanced(QUDA_SHARED_MEMORY_SPILL)
message(STATUS "Shared memory spilling: ${QUDA_SHARED_MEMORY_SPILL}")


# ---------------------------
# Set Dslash prefetching
# ---------------------------

# Arch-dependent defaults
set(_dslash_double_store_default OFF)
set(_dslash_prefetch_type_default NONE)
set(_dslash_prefetch_dist_w_default 0)
set(_dslash_prefetch_dist_s_default 0)

# These are expected Blackwell+ defaults
if(${QUDA_COMPUTE_CAPABILITY} GREATER_EQUAL 100)
  set(_dslash_double_store_default ON)
  set(_dslash_prefetch_type_default BULK)
  set(_dslash_prefetch_dist_w_default 2)
  set(_dslash_prefetch_dist_s_default 2)
endif()

# Cache variables (set only if not already defined)
if(NOT DEFINED QUDA_DSLASH_DOUBLE_STORE)
  set(QUDA_DSLASH_DOUBLE_STORE ${_dslash_double_store_default}
      CACHE BOOL "store a forwards shifted copy of the gauge fields for simplified Dslash indexing")
endif()
mark_as_advanced(QUDA_DSLASH_DOUBLE_STORE)
message(STATUS "QUDA_DSLASH_DOUBLE_STORE: ${QUDA_DSLASH_DOUBLE_STORE}")

if(NOT DEFINED QUDA_DSLASH_PREFETCH_TYPE)
  set(QUDA_DSLASH_PREFETCH_TYPE ${_dslash_prefetch_type_default}
      CACHE STRING "enable Dslash prefetching (NONE, THREAD, BULK, TENSOR)")
endif()
set_property(CACHE QUDA_DSLASH_PREFETCH_TYPE PROPERTY STRINGS NONE THREAD BULK TENSOR)
mark_as_advanced(QUDA_DSLASH_PREFETCH_TYPE)
message(STATUS "QUDA_DSLASH_PREFETCH_TYPE: ${QUDA_DSLASH_PREFETCH_TYPE}")

if(NOT DEFINED QUDA_DSLASH_PREFETCH_DISTANCE_WILSON)
  set(QUDA_DSLASH_PREFETCH_DISTANCE_WILSON ${_dslash_prefetch_dist_w_default}
      CACHE STRING "Dslash prefetch distance for Wilson kernels")
endif()
mark_as_advanced(QUDA_DSLASH_PREFETCH_DISTANCE_WILSON)
message(STATUS "QUDA_DSLASH_PREFETCH_DISTANCE_WILSON: ${QUDA_DSLASH_PREFETCH_DISTANCE_WILSON}")

if(NOT DEFINED QUDA_DSLASH_PREFETCH_DISTANCE_STAGGERED)
  set(QUDA_DSLASH_PREFETCH_DISTANCE_STAGGERED ${_dslash_prefetch_dist_s_default}
      CACHE STRING "Dslash prefetch distance for Staggered kernels")
endif()
mark_as_advanced(QUDA_DSLASH_PREFETCH_DISTANCE_STAGGERED)
message(STATUS "QUDA_DSLASH_PREFETCH_DISTANCE_STAGGERED: ${QUDA_DSLASH_PREFETCH_DISTANCE_STAGGERED}")

# Validate prefetch type
set(_valid_prefetch NONE THREAD BULK TENSOR)
if(NOT QUDA_DSLASH_PREFETCH_TYPE IN_LIST _valid_prefetch)
  message(FATAL_ERROR
    "Invalid QUDA_DSLASH_PREFETCH_TYPE='${QUDA_DSLASH_PREFETCH_TYPE}'. "
    "Allowed: ${_valid_prefetch}")
endif()

# TMA prefetching requires double-store
set(_tma_modes BULK TENSOR)

# TMA prefetching requires double store
if(QUDA_DSLASH_PREFETCH_TYPE IN_LIST _tma_modes AND NOT QUDA_DSLASH_DOUBLE_STORE)
  message(FATAL_ERROR
    "QUDA_DSLASH_PREFETCH_TYPE=${QUDA_DSLASH_PREFETCH_TYPE} "
    "requires QUDA_DSLASH_DOUBLE_STORE=ON")
endif()

# TMA prefetching requires sm_90+
if(QUDA_DSLASH_PREFETCH_TYPE IN_LIST _tma_modes AND QUDA_COMPUTE_CAPABILITY LESS 90)
  message(FATAL_ERROR
    "QUDA_DSLASH_PREFETCH_TYPE=${QUDA_DSLASH_PREFETCH_TYPE} "
    "requires QUDA_GPU_ARCH=sm_90 or newer")
endif()

# validate prefetching distances
if(QUDA_DSLASH_PREFETCH_DISTANCE_WILSON GREATER 7)
  message(SEND_ERROR "QUDA_DSLASH_PREFETCH_DISTANCE_WILSON is greater than pipeline length")
endif()
if(QUDA_DSLASH_PREFETCH_DISTANCE_STAGGERED GREATER 15)
  message(SEND_ERROR "QUDA_DSLASH_PREFETCH_DISTANCE_STAGGERED is greater than pipeline length")
endif()

# BLAS bulk prefetch uses cp.async.bulk on CUDA Hopper+
if(QUDA_BLAS_PREFETCH_TYPE STREQUAL "BULK" AND QUDA_COMPUTE_CAPABILITY LESS 90)
  message(FATAL_ERROR "QUDA_BLAS_PREFETCH_TYPE=BULK requires QUDA_GPU_ARCH=sm_90 or newer")
endif()

# QUDA_HASH for tunecache
set(HASH cpu_arch=${CPU_ARCH},gpu_arch=${QUDA_GPU_ARCH},cuda_version=${CMAKE_CUDA_COMPILER_VERSION})
set(GITVERSION "${PROJECT_VERSION}-${GITVERSION}-${QUDA_GPU_ARCH}")

# ######################################################################################################################
# cuda specific compile options

set(QUDA_CUDA_NVCC_EXTRA_FLAGS "" CACHE STRING "")
mark_as_advanced(QUDA_CUDA_NVCC_EXTRA_FLAGS)

if(NOT QUDA_CUDA_NVCC_EXTRA_FLAGS STREQUAL "" AND QUDA_CUDA_BUILD_TYPE STREQUAL "NVCC")
  separate_arguments(_quda_cuda_nvcc_extra_flags UNIX_COMMAND "${QUDA_CUDA_NVCC_EXTRA_FLAGS}")
  target_compile_options(quda PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:${_quda_cuda_nvcc_extra_flags}>)
endif()

target_compile_options(
  quda
  PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:
          -prec-div=false
          -prec-sqrt=false>
          $<$<COMPILE_LANG_AND_ID:CUDA,NVHPC>:
          -Mfpapprox=div
          -Mfpapprox=sqrt>
          $<$<COMPILE_LANG_AND_ID:CUDA,Clang>:
          -fcuda-approx-transcendentals
          -Xclang
          -fcuda-allow-variadic-functions>)
target_compile_options(
  quda PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,Clang>:-Wno-unknown-cuda-version> $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:
               -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)

if(QUDA_FLUSH_DENORMALS)
  target_compile_options(quda PRIVATE
  $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>: -ftz=true>
  $<$<COMPILE_LANG_AND_ID:CUDA,NVHPC>: -gpu=flushz>
  $<$<COMPILE_LANG_AND_ID:CUDA,Clang>: -Xclang -fcuda-flush-denormals-to-zero>)
else()
  target_compile_options(quda PRIVATE
  $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>: -ftz=false>
  $<$<COMPILE_LANG_AND_ID:CUDA,NVHPC>: -gpu=noflushz>
  $<$<COMPILE_LANG_AND_ID:CUDA,Clang>: -Xclang -fno-cuda-flush-denormals-to-zero>)
endif()

target_compile_options(quda PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>: -Wno-deprecated-gpu-targets
                                    --expt-relaxed-constexpr>)
target_compile_options(quda PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,Clang>: --cuda-path=${CUDAToolkit_TARGET_DIR}>)
target_link_options(quda PUBLIC $<$<CUDA_COMPILER_ID:Clang>: --cuda-path=${CUDAToolkit_TARGET_DIR}>)

if(QUDA_VERBOSE_BUILD)
  target_compile_options(quda PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--ptxas-options=-v>)
endif(QUDA_VERBOSE_BUILD)

if(${CMAKE_CUDA_COMPILER_ID} MATCHES "NVHPC" AND NOT ${CMAKE_BUILD_TYPE} MATCHES "DEBUG")
  target_compile_options(quda PRIVATE "$<$<COMPILE_LANG_AND_ID:CUDA,NVHPC>:SHELL: -gpu=nodebug" >)
endif()

if((${QUDA_TARGET_TYPE} STREQUAL "CUDA") AND (${QUDA_COMPUTE_CAPABILITY} GREATER_EQUAL 70))
  set(MRHS_MMA_ENABLED 1)
else()
  set(MRHS_MMA_ENABLED 0)
endif()

if(${MRHS_MMA_ENABLED})
  set(QUDA_MULTIGRID_MRHS_DEFAULT_LIST "16")
else()
  set(QUDA_MULTIGRID_MRHS_DEFAULT_LIST "")
endif()
set(QUDA_MULTIGRID_MRHS_LIST ${QUDA_MULTIGRID_MRHS_DEFAULT_LIST} CACHE STRING "The list of multi-rhs sizes that get compiled")
mark_as_advanced(QUDA_MULTIGRID_MRHS_LIST)
message(STATUS "QUDA_MULTIGRID_MRHS_LIST=${QUDA_MULTIGRID_MRHS_LIST}")

option(QUDA_ENABLE_MMA "Enabling using tensor core" ON)
mark_as_advanced(QUDA_ENABLE_MMA)

macro(process_mma_type MMA_TYPE)
  if("${${MMA_TYPE}}" MATCHES "^[0-9]+$" AND "${${MMA_TYPE}}" GREATER_EQUAL "0" AND "${${MMA_TYPE}}" LESS "8")
    if("${${MMA_TYPE}}" GREATER_EQUAL "5" AND "${QUDA_COMPUTE_CAPABILITY}" LESS "80")
      message(FATAL_ERROR "${MMA_TYPE}=${${MMA_TYPE}} not available for SM 70")
    endif()
    message(STATUS "${MMA_TYPE}=${${MMA_TYPE}}")
  else()
    message(FATAL_ERROR "Invalid ${MMA_TYPE}=${${MMA_TYPE}}")
  endif()
endmacro()

if(QUDA_MULTIGRID)

  set(HELP_STRING "1->SIMT; 2->SMMA; 3->1xFP16; 4->3xFP16; 5->1xTF32; 6->3xTF32; 7->3xBF16; 0->DEFAULT")

  set(QUDA_MULTIGRID_MMA_SETUP_TYPE_HALF "0" CACHE STRING "MMA type to be used for setup/half: ${HELP_STRING}")
  process_mma_type(QUDA_MULTIGRID_MMA_SETUP_TYPE_HALF)
  set(QUDA_MULTIGRID_MMA_SETUP_TYPE_SINGLE "0" CACHE STRING "MMA type to be used for setup/single: ${HELP_STRING}")
  process_mma_type(QUDA_MULTIGRID_MMA_SETUP_TYPE_SINGLE)

  set(QUDA_MULTIGRID_MMA_DSLASH_TYPE_HALF "0" CACHE STRING "MMA type to be used for dslash/half: ${HELP_STRING}")
  process_mma_type(QUDA_MULTIGRID_MMA_DSLASH_TYPE_HALF)
  set(QUDA_MULTIGRID_MMA_DSLASH_TYPE_SINGLE "0" CACHE STRING "MMA type to be used for dslash/single: ${HELP_STRING}")
  process_mma_type(QUDA_MULTIGRID_MMA_DSLASH_TYPE_SINGLE)

  set(QUDA_MULTIGRID_MMA_PROLONGATOR_TYPE_HALF "0" CACHE STRING "MMA type to be used for prolongator/half: ${HELP_STRING}")
  process_mma_type(QUDA_MULTIGRID_MMA_PROLONGATOR_TYPE_HALF)
  set(QUDA_MULTIGRID_MMA_PROLONGATOR_TYPE_SINGLE "0" CACHE STRING "MMA type to be used for prolongator/single: ${HELP_STRING}")
  process_mma_type(QUDA_MULTIGRID_MMA_PROLONGATOR_TYPE_SINGLE)

  set(QUDA_MULTIGRID_MMA_RESTRICTOR_TYPE_HALF "0" CACHE STRING "MMA type to be used for restrictor/half: ${HELP_STRING}")
  process_mma_type(QUDA_MULTIGRID_MMA_RESTRICTOR_TYPE_HALF)
  set(QUDA_MULTIGRID_MMA_RESTRICTOR_TYPE_SINGLE "0" CACHE STRING "MMA type to be used for restrictor/single: ${HELP_STRING}")
  process_mma_type(QUDA_MULTIGRID_MMA_RESTRICTOR_TYPE_SINGLE)

  string(REPLACE "," ";" QUDA_MULTIGRID_MRHS_LIST_SEMICOLON "${QUDA_MULTIGRID_MRHS_LIST}")

  if(${QUDA_COMPUTE_CAPABILITY} GREATER_EQUAL 70)

    if(${QUDA_COMPUTE_CAPABILITY} EQUAL 70)
      set(MRHS_ATOM 16)
    else()
      set(MRHS_ATOM 8)
    endif()

    # add dslash_coarse last to the list so it is compiled first
    foreach(QUDA_MULTIGRID_NVEC ${QUDA_MULTIGRID_NVEC_LIST_SEMICOLON})
      foreach(QUDA_MULTIGRID_MRHS ${QUDA_MULTIGRID_MRHS_LIST_SEMICOLON})

        math(EXPR MRHS_MODULO "${QUDA_MULTIGRID_MRHS} % ${MRHS_ATOM}")

        if((${QUDA_MULTIGRID_MRHS} GREATER 0) AND (${QUDA_MULTIGRID_MRHS} LESS_EQUAL 64) AND (${MRHS_MODULO} EQUAL 0))
          foreach(QUDA_DSLASH_COARSE_TRIPLE ${QUDA_DSLASH_COARSE_TRIPLES})
            quda_parse_dslash_coarse_triple(${QUDA_DSLASH_COARSE_TRIPLE})
            set(QUDA_MULTIGRID_DAGGER "false")
            configure_file(dslash_coarse_mma.in.cu "dslash_coarse_mma_${QUDA_MULTIGRID_NVEC}_${QUDA_MULTIGRID_MRHS}_${QUDA_COARSE_TRIPLE_TAG}.cu" @ONLY)
            list(PREPEND QUDA_CU_OBJS "dslash_coarse_mma_${QUDA_MULTIGRID_NVEC}_${QUDA_MULTIGRID_MRHS}_${QUDA_COARSE_TRIPLE_TAG}.cu")
            set(QUDA_MULTIGRID_DAGGER "true")
            configure_file(dslash_coarse_mma.in.cu "dslash_coarse_mma_dagger_${QUDA_MULTIGRID_NVEC}_${QUDA_MULTIGRID_MRHS}_${QUDA_COARSE_TRIPLE_TAG}.cu" @ONLY)
            list(PREPEND QUDA_CU_OBJS "dslash_coarse_mma_dagger_${QUDA_MULTIGRID_NVEC}_${QUDA_MULTIGRID_MRHS}_${QUDA_COARSE_TRIPLE_TAG}.cu")
          endforeach()
        else()
          message(SEND_ERROR "MRHS not supported:" "${QUDA_MULTIGRID_MRHS}")
        endif()

      endforeach()
    endforeach()
  endif()

endif()

set(QUDA_MAX_SHARED_MEMORY "0" CACHE STRING "Max shared memory per block, 0 corresponds to architecture default")
mark_as_advanced(QUDA_MAX_SHARED_MEMORY)
configure_file(${CMAKE_SOURCE_DIR}/include/targets/cuda/device.in.hpp
               ${CMAKE_BINARY_DIR}/include/targets/cuda/device.hpp @ONLY)
# Expose the override to C++ translation units (e.g. device.cpp) that cannot
# include the CUDA-only generated device.hpp but need to cap runtime queries.
target_compile_definitions(quda_cpp PRIVATE QUDA_MAX_SHARED_MEMORY_OVERRIDE=${QUDA_MAX_SHARED_MEMORY})
install(FILES "${CMAKE_BINARY_DIR}/include/targets/cuda/device.hpp" DESTINATION include/)

target_include_directories(quda SYSTEM PUBLIC $<$<COMPILE_LANGUAGE:CUDA>:${CUDAToolkit_INCLUDE_DIRS}>)
target_include_directories(quda SYSTEM PUBLIC $<$<COMPILE_LANGUAGE:CUDA>:${CUDAToolkit_MATH_INCLUDE_DIR}>)
target_include_directories(quda_cpp SYSTEM PUBLIC ${CUDAToolkit_INCLUDE_DIRS} ${CUDAToolkit_MATH_INCLUDE_DIR})

target_compile_options(quda PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,Clang>:--cuda-path=${CUDAToolkit_TARGET_DIR}>)
target_compile_options(quda PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xfatbin=-compress-all>)
target_include_directories(quda PUBLIC $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include/targets/cuda>
                                       $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include/targets/cuda>
                                       $<INSTALL_INTERFACE:include/targets/cuda>)
target_include_directories(quda SYSTEM PRIVATE ${CMAKE_SOURCE_DIR}/include/targets/cuda/externals)
target_include_directories(quda_cpp SYSTEM PRIVATE ${CMAKE_SOURCE_DIR}/include/targets/cuda/externals)

# Specific config dependent warning suppressions and lineinfo forwarding

target_compile_options(
  quda 
  PRIVATE $<$<COMPILE_LANGUAGE:CUDA>: 
          $<IF:$<CONFIG:RELEASE>,-w,-Wall -Wextra>
          >)

target_compile_options(
  quda
  PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:
          -Wreorder
          $<$<CXX_COMPILER_ID:Clang>:
          -Xcompiler=-Wno-unused-function
          -Xcompiler=-Wno-unknown-pragmas
          -Xcompiler=-mllvm\ -unroll-count=4
          $<$<CONFIG:STRICT>:-Xcompiler=-Wno-pass-failed>
          >
          $<$<CXX_COMPILER_ID:GNU>:
          -Xcompiler=-Wno-unknown-pragmas>
          $<$<CONFIG:DEVEL>:-Xptxas
          -warn-lmem-usage,-warn-spills
          -lineinfo>
          $<$<CONFIG:STRICT>:
          -Werror=all-warnings
          -lineinfo>
          $<$<CONFIG:HOSTDEBUG>:-lineinfo>
          $<$<CONFIG:SANITIZE>:-lineinfo>
          >)

# older gcc throws false warnings so disable these
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU")
  if (CMAKE_CXX_COMPILER_VERSION VERSION_LESS 11.0)
    target_compile_options(quda PUBLIC $<$<COMPILE_LANGUAGE:CUDA,NVIDIA>: -Wno-unused-but-set-parameter>)
  endif()

  if (CMAKE_CXX_COMPILER_VERSION VERSION_LESS 10.0)
    target_compile_options(quda PUBLIC $<$<COMPILE_LANGUAGE:CUDA,NVIDIA>: -Wno-unused-but-set-variable>)
  endif()
endif()

# older nvcc throws false warnings with respect to constexpr if code removal
if(${CMAKE_CUDA_COMPILER_VERSION} VERSION_LESS "11.3")
  target_compile_options(
    quda
    PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:
            "SHELL:-Xcudafe --diag_suppress=607" >)
endif()

if(${CMAKE_CUDA_COMPILER_VERSION} VERSION_LESS "11.5")
  target_compile_options(
    quda
    PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:
            "SHELL: -Xcudafe --diag_suppress=177" >)
endif()

target_compile_options(
  quda 
  PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVHPC>:
          $<$<CONFIG:DEVEL>:-Xptxas
          -warn-lmem-usage,-warn-spills
          -gpu=lineinfo>
          $<$<CONFIG:STRICT>:-Werror>
          >)

target_compile_options(
  quda
  PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,Clang>:
          -Wall
          -Wextra
          -Wno-unknown-pragmas
          $<$<CONFIG:STRICT>:-Werror
          -Wno-error=pass-failed>
          $<$<CONFIG:SANITIZE>:-fsanitize=address
          -fsanitize=undefined>
          >)

if(QUDA_OPENMP)
  target_compile_options(
    quda
    PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:
    "-Xcompiler=${OpenMP_CXX_FLAGS}"
    >)
endif()

# malloc.cpp uses both the driver and runtime api So we need to find the CUDA_CUDA_LIBRARY (driver api) or the stub
find_package(LibDL)
target_link_libraries(quda PUBLIC CUDA::cuda_driver)
target_link_libraries(quda PUBLIC CUDA::nvml)
target_link_libraries(quda PUBLIC ${LIBDL_LIBRARIES})
if(CUDAToolkit_FOUND)
  target_link_libraries(quda INTERFACE CUDA::cudart_static)
endif()

option(QUDA_DOWNLOAD_CCCL "Download CCCL via CPM; OFF = use the CUDA toolkit's CCCL" ON)
if(QUDA_DOWNLOAD_CCCL)
  # v3.6.0-rc0 is the first tagged CCCL that ships FPMP, including native
  # fp32mp2 sinpi/cospi/sincospi, in namespace cuda::.
  # The installed QUDA headers include <cuda/fpmp>, so the downloaded CCCL has
  # to be installed alongside them; CCCL disables its install rules when it is
  # a subproject.
  CPMAddPackage(
      NAME CCCL
      GITHUB_REPOSITORY NVIDIA/cccl
      GIT_TAG v3.6.0-rc0
      OPTIONS "CCCL_ENABLE_INSTALL_RULES ON"
              "libcudacxx_ENABLE_INSTALL_RULES ON"
              "CUB_ENABLE_INSTALL_RULES ON"
              "Thrust_ENABLE_INSTALL_RULES ON"
  )
else()
  # Use the CUDA toolkit's CCCL (the same one NVSHMEM 3.x's config find_dependency
  # resolves to) so QUDA and NVSHMEM share ONE CCCL -> no libcudacxx/cub clash.
  # QUDA requires CUDAToolkit, so CUDAToolkit_LIBRARY_ROOT points at the toolkit.
  find_package(CCCL CONFIG
      HINTS "${CUDAToolkit_LIBRARY_ROOT}/lib/cmake/cccl"
            "${CUDAToolkit_LIBRARY_ROOT}/lib64/cmake/cccl")
  if(NOT TARGET CCCL::CCCL)
    message(FATAL_ERROR
            "QUDA_DOWNLOAD_CCCL=OFF but CCCL was not found in the CUDA toolkit "
            "(looked under ${CUDAToolkit_LIBRARY_ROOT}). "
            "Update the toolkit CCCL, set QUDA_DOWNLOAD_CCCL=ON, or install CCCL so CMake can find it.")
  endif()
endif()

# Double-double is only worth pulling FPMP in for when double-double is actually
# a compute type: the reduction accumulator or the host scalar.  Everything else
# is served by the legacy dbldbl fallback, which is also all a non-CUDA target
# can use.
if(DEFINED QUDA_REDUCTION_TYPE)
  set(_quda_dd_reduction "${QUDA_REDUCTION_TYPE}")
else()
  set(_quda_dd_reduction "${QUDA_REDUCTION_TYPE_DEFAULT}")
endif()
if(_quda_dd_reduction MATCHES "^doubledouble" OR QUDA_SCALAR_IS_DOUBLEDOUBLE)
  set(QUDA_FPMP_DOUBLEDOUBLE_DEFAULT ON)
else()
  set(QUDA_FPMP_DOUBLEDOUBLE_DEFAULT OFF)
endif()
unset(_quda_dd_reduction)

# FPMP options are declared after this file returns. Use cache values when the
# user already passed -D, otherwise the same defaults option() will apply.
set(_quda_need_fpmp)
if(DEFINED QUDA_FPMP_DOUBLEDOUBLE)
  if(QUDA_FPMP_DOUBLEDOUBLE)
    list(APPEND _quda_need_fpmp QUDA_FPMP_DOUBLEDOUBLE)
  endif()
elseif(QUDA_FPMP_DOUBLEDOUBLE_DEFAULT)
  list(APPEND _quda_need_fpmp QUDA_FPMP_DOUBLEDOUBLE)
endif()
if(DEFINED QUDA_FPMP_FLOATFLOAT)
  if(QUDA_FPMP_FLOATFLOAT)
    list(APPEND _quda_need_fpmp QUDA_FPMP_FLOATFLOAT)
  endif()
elseif(QUDA_FPMP_FLOATFLOAT_DEFAULT)
  list(APPEND _quda_need_fpmp QUDA_FPMP_FLOATFLOAT)
endif()

set(_quda_fpmp_hints)
# The libcudacxx target is where <cuda/fpmp> lives, for both the downloaded and
# the toolkit CCCL.  CPM exports CCCL_SOURCE_DIR (the name passed to it), so keep
# that as a fallback rather than FetchContent's lower-case spelling.
foreach(_quda_cccl_target CCCL::libcudacxx libcudacxx::libcudacxx)
  if(TARGET ${_quda_cccl_target})
    get_target_property(_quda_cccl_inc ${_quda_cccl_target} INTERFACE_INCLUDE_DIRECTORIES)
    if(_quda_cccl_inc)
      list(APPEND _quda_fpmp_hints ${_quda_cccl_inc})
    endif()
  endif()
endforeach()
unset(_quda_cccl_target)
unset(_quda_cccl_inc)
if(CCCL_SOURCE_DIR)
  list(APPEND _quda_fpmp_hints "${CCCL_SOURCE_DIR}/libcudacxx/include" "${CCCL_SOURCE_DIR}/include")
endif()
if(CUDAToolkit_INCLUDE_DIRS)
  list(APPEND _quda_fpmp_hints ${CUDAToolkit_INCLUDE_DIRS})
endif()
if(CUDAToolkit_LIBRARY_ROOT)
  list(APPEND _quda_fpmp_hints "${CUDAToolkit_LIBRARY_ROOT}/include")
endif()
find_path(QUDA_CCCL_FPMP_INCLUDE
          NAMES cuda/fpmp
          HINTS ${_quda_fpmp_hints}
          DOC "Directory containing CCCL <cuda/fpmp>")
mark_as_advanced(QUDA_CCCL_FPMP_INCLUDE)
if(QUDA_CCCL_FPMP_INCLUDE)
  message(STATUS "CCCL FPMP headers: ${QUDA_CCCL_FPMP_INCLUDE}")
elseif(_quda_need_fpmp)
  string(REPLACE ";" ", " _quda_need_fpmp_str "${_quda_need_fpmp}")
  message(FATAL_ERROR
          "The selected CCCL does not provide FPMP (<cuda/fpmp>), which this build needs "
          "for ${_quda_need_fpmp_str}. Searched ${_quda_fpmp_hints}. "
          "Update CCCL to 3.6+ / a toolkit that ships FPMP, set QUDA_DOWNLOAD_CCCL=ON, "
          "or disable FPMP with -DQUDA_FPMP_FLOATFLOAT=OFF -DQUDA_FPMP_DOUBLEDOUBLE=OFF.")
else()
  message(STATUS "CCCL has no FPMP headers; OK because QUDA_FPMP_DOUBLEDOUBLE and QUDA_FPMP_FLOATFLOAT are OFF")
endif()
unset(_quda_fpmp_hints)
unset(_quda_need_fpmp)
unset(_quda_need_fpmp_str)
target_link_libraries(quda PRIVATE CCCL::CCCL)
target_link_libraries(quda_cpp PRIVATE CCCL::CCCL)

# CCCL declares its fp128 conversions __device__ only for sm_100 and newer. A quad scalar
# is converted to and from doubledouble in device code on every architecture we build for,
# so opt in to the conversions CCCL documents as available to toolchains that provide them.
if(QUDA_USE_QUAD_SCALAR AND QUDA_CUDA_BUILD_TYPE STREQUAL "NVCC")
  target_compile_definitions(quda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:_CCCL_FPMP_FP128_DEVICE_OPS=1>)
endif()
# Internal build-tree consumers include quda_internal.h / dbldbl.h directly.
# Do not export CCCL as an installed-package dependency.
target_link_libraries(quda INTERFACE "$<BUILD_INTERFACE:CCCL::CCCL>")

if(QUDA_MNNVL)
  target_compile_definitions(quda PUBLIC MNNVL_COMMS)
endif()

# nvshmem enabled parts need SEPARABLE_COMPILATION ...
if(QUDA_NVSHMEM)
  list(APPEND QUDA_DSLASH_OBJS dslash_constant_arg.cu)
  add_library(quda_pack OBJECT ${QUDA_DSLASH_OBJS})
  # ####################################################################################################################
  # NVSHMEM Download
  # ####################################################################################################################
  if(QUDA_DOWNLOAD_NVSHMEM)
    # workaround potential UCX interaction issue with CUDA 11.3+ and UCX in NVSHMEM 2.1.2
    if(${CMAKE_CUDA_COMPILER_VERSION} VERSION_LESS "11.3")
      set(QUDA_DOWNLOAD_NVSHMEM_TAR
          "https://developer.download.nvidia.com/compute/redist/nvshmem/2.1.2/source/nvshmem_src_2.1.2-0.txz"
          CACHE STRING "location of NVSHMEM tarball")
    else()
      set(QUDA_DOWNLOAD_NVSHMEM_TAR
          "https://developer.download.nvidia.com/compute/redist/nvshmem/2.2.1/source/nvshmem_src_2.2.1-0.txz"
          CACHE STRING "location of NVSHMEM tarball")
    endif()
    get_filename_component(NVSHMEM_CUDA_HOME ${CUDAToolkit_INCLUDE_DIRS} DIRECTORY)
    find_path(
      GDRCOPY_HOME NAME gdrapi.h
      PATHS "/usr/local/gdrcopy" ${QUDA_GDRCOPY_HOME}
      PATH_SUFFIXES "include")
    mark_as_advanced(GDRCOPY_HOME)
    if(NOT GDRCOPY_HOME)
      message(
        SEND_ERROR
          "QUDA_DOWNLOAD_NVSHMEM requires gdrcopy to be installed. Please set QUDA_GDRCOPY_HOME to the location of your gdrcopy installation."
      )
    endif()
    get_filename_component(NVSHMEM_GDRCOPY_HOME ${GDRCOPY_HOME} DIRECTORY)
    ExternalProject_Add(
      NVSHMEM
      URL ${QUDA_DOWNLOAD_NVSHMEM_TAR}
      PREFIX nvshmem
      CONFIGURE_COMMAND ""
      BUILD_IN_SOURCE ON
      BUILD_COMMAND make -j8 MPICC=${MPI_C_COMPILER} CUDA_HOME=${NVSHMEM_CUDA_HOME} NVSHMEM_PREFIX=<INSTALL_DIR>
                    NVSHMEM_MPI_SUPPORT=1 GDRCOPY_HOME=${NVSHMEM_GDRCOPY_HOME} install
      INSTALL_COMMAND ""
      LOG_INSTALL ON
      LOG_BUILD ON
      LOG_DOWNLOAD ON)
    ExternalProject_Get_Property(NVSHMEM INSTALL_DIR)
    set(QUDA_NVSHMEM_HOME
        ${INSTALL_DIR}
        CACHE PATH "path to NVSHMEM" FORCE)
    set(NVSHMEM_LIBS ${INSTALL_DIR}/lib/libnvshmem.a)
    set(NVSHMEM_INCLUDE ${INSTALL_DIR}/include/)
  else()
    if("${QUDA_NVSHMEM_HOME}" STREQUAL "")
      message(FATAL_ERROR "QUDA_NVSHMEM_HOME must be defined if QUDA_NVSHMEM is set")
    endif()
    # NVSHMEM 3.x config-package linking (QUDA/NCI patch)
    # NVSHMEM 3.x ships split host/device libs + a CMake config package. Its
    # NVSHMEMConfig.cmake does find_dependency(CCCL); QUDA is built against the
    # SAME (CUDA toolkit) CCCL just above (see the CCCL find_package patch), so
    # this reuses it -> one consistent CCCL, no version clash.
    find_package(NVSHMEM REQUIRED CONFIG
      HINTS "${QUDA_NVSHMEM_HOME}/lib/cmake/nvshmem")
    find_path(
      NVSHMEM_INCLUDE
      NAMES nvshmem.h
      PATHS "${QUDA_NVSHMEM_HOME}/include/")
  endif()

  mark_as_advanced(NVSHMEM_LIBS)
  mark_as_advanced(NVSHMEM_INCLUDE)
  # Resolve NVSHMEM device/host targets across NVSHMEM 3.x config layouts.
  if(TARGET nvshmem::nvshmem_device)
    set(QUDA_NVSHMEM_DEVICE_TGT nvshmem::nvshmem_device)
  elseif(TARGET nvshmem::nvshmem)
    set(QUDA_NVSHMEM_DEVICE_TGT nvshmem::nvshmem)
  else()
    message(FATAL_ERROR "NVSHMEM config package found but no device target "
                        "(nvshmem::nvshmem_device) is defined")
  endif()
  if(TARGET nvshmem::nvshmem_host)
    set(QUDA_NVSHMEM_HOST_TGT nvshmem::nvshmem_host)
  else()
    set(QUDA_NVSHMEM_HOST_TGT ${QUDA_NVSHMEM_DEVICE_TGT})
  endif()

  # set_target_properties(quda_pack PROPERTIES CUDA_ARCHITECTURES ${QUDA_COMPUTE_CAPABILITY})
  target_include_directories(quda_pack PRIVATE dslash_core)
  target_include_directories(quda_pack SYSTEM PRIVATE ../include/externals)
  target_include_directories(quda_pack PRIVATE .)
  set_target_properties(quda_pack PROPERTIES POSITION_INDEPENDENT_CODE ${QUDA_BUILD_SHAREDLIB})
  target_compile_definitions(quda_pack PRIVATE $<TARGET_PROPERTY:quda,COMPILE_DEFINITIONS>)
  target_include_directories(quda_pack PRIVATE $<TARGET_PROPERTY:quda,INCLUDE_DIRECTORIES>)
  target_compile_options(quda_pack PRIVATE $<TARGET_PROPERTY:quda,COMPILE_OPTIONS>)
  if((${QUDA_COMPUTE_CAPABILITY} LESS "70"))
    message(SEND_ERROR "QUDA_NVSHMEM=ON requires at least QUDA_GPU_ARCH=sm_70")
  endif()
  set_target_properties(quda_pack PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
  set_property(TARGET quda PROPERTY CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  target_link_libraries(quda PUBLIC MPI::MPI_C)
  target_compile_definitions(quda PUBLIC NVSHMEM_COMMS)
  if(QUDA_DOWNLOAD_NVSHMEM)
    add_dependencies(quda NVSHMEM)
    add_dependencies(quda_cpp NVSHMEM)
    add_dependencies(quda_pack NVSHMEM)
  endif()
  # Device lib into quda_pack (device code) AND quda (device link); host into quda.
  # PRIVATE, not PUBLIC: libquda.so is shared and fully absorbs the nvshmem
  # device symbols + gets a DT_NEEDED on libnvshmem_host, so consumers (MILC via
  # find_package(QUDA)) must NOT see nvshmem::* in QUDA's exported interface
  # (PUBLIC leaked nvshmem::nvshmem_host into QUDATargets.cmake -> MILC configure
  # failed: "target nvshmem::nvshmem_host not found").
  target_link_libraries(quda_pack PRIVATE ${QUDA_NVSHMEM_DEVICE_TGT})
  target_link_libraries(quda PRIVATE ${QUDA_NVSHMEM_HOST_TGT} ${QUDA_NVSHMEM_DEVICE_TGT})
  target_include_directories(quda SYSTEM PUBLIC $<BUILD_INTERFACE:${NVSHMEM_INCLUDE}>)
endif()

if(${QUDA_BUILD_NATIVE_LAPACK} STREQUAL "ON")
  target_link_libraries(quda PUBLIC ${CUDA_cublas_LIBRARY})
endif()

if(${QUDA_BUILD_NATIVE_FFT} STREQUAL "ON")
  target_link_libraries(quda PUBLIC ${CUDA_cufft_LIBRARY})
endif()

if(QUDA_JITIFY)
  target_compile_definitions(quda PRIVATE JITIFY)
  target_link_libraries(quda PUBLIC ${CUDA_nvrtc_LIBRARY})
  target_include_directories(quda PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/include)

  configure_file(${CMAKE_SOURCE_DIR}/include/targets/cuda/jitify_options.hpp.in
                 ${CMAKE_BINARY_DIR}/include/targets/cuda/jitify_options.hpp)
  install(FILES "${CMAKE_BINARY_DIR}/include/targets/cuda/jitify_options.hpp" DESTINATION include/)
endif()

if(QUDA_INTERFACE_NVTX)
  target_compile_definitions(quda PRIVATE INTERFACE_NVTX)
  target_link_libraries(quda PRIVATE CUDA::nvtx3)
endif(QUDA_INTERFACE_NVTX)

add_subdirectory(targets/cuda)

install(FILES ${CMAKE_SOURCE_DIR}/cmake/find_target_cuda_dependencies.cmake DESTINATION lib/cmake/QUDA)
