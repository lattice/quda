# ######################################################################################################################
# SYCL target

set(QUDA_TARGET_SYCL ON)

# ######################################################################################################################
# SYCL specific options

if(DEFINED ENV{QUDA_WARP_SIZE})
  set(QUDA_WARP_SIZE_DEFAULT $ENV{QUDA_WARP_SIZE})
else()
  set(QUDA_WARP_SIZE_DEFAULT 16)
endif()
set(QUDA_WARP_SIZE
    ${QUDA_WARP_SIZE_DEFAULT}
    CACHE STRING "SYCL subgroup size (warp size)")
set_property(CACHE QUDA_WARP_SIZE PROPERTY STRINGS 8 16 32)
target_compile_definitions(quda PUBLIC QUDA_WARP_SIZE=${QUDA_WARP_SIZE})
message(STATUS "Using subgroup (warp) size " "${QUDA_WARP_SIZE}")
mark_as_advanced(QUDA_WARP_SIZE)

if(DEFINED ENV{QUDA_MAX_BLOCK_SIZE})
  set(QUDA_MAX_BLOCK_SIZE_DEFAULT $ENV{QUDA_MAX_BLOCK_SIZE})
else()
  set(QUDA_MAX_BLOCK_SIZE_DEFAULT 512)
endif()
set(QUDA_MAX_BLOCK_SIZE
    ${QUDA_MAX_BLOCK_SIZE_DEFAULT}
    CACHE STRING "SYCL max group size (max block size)")
#set_property(CACHE QUDA_MAX_BLOCK_SIZE PROPERTY STRINGS 8 16 32)
target_compile_definitions(quda PUBLIC QUDA_MAX_BLOCK_SIZE=${QUDA_MAX_BLOCK_SIZE})
message(STATUS "Using max group (block) size " "${QUDA_MAX_BLOCK_SIZE}")
mark_as_advanced(QUDA_MAX_BLOCK_SIZE)

#if(DEFINED ENV{QUDA_MAX_ARGUMENT_SIZE})
#  set(QUDA_MAX_ARGUMENT_SIZE_DEFAULT $ENV{QUDA_MAX_ARGUMENT_SIZE})
#else()
#  set(QUDA_MAX_ARGUMENT_SIZE_DEFAULT 2048)
#endif()
#set(QUDA_MAX_ARGUMENT_SIZE
#    ${QUDA_MAX_ARGUMENT_SIZE_DEFAULT}
#    CACHE STRING "SYCL max argument size")
##set_property(CACHE QUDA_MAX_ARGUMENT_SIZE PROPERTY STRINGS 8 16 32)
#target_compile_definitions(quda PUBLIC QUDA_MAX_ARGUMENT_SIZE=${QUDA_MAX_ARGUMENT_SIZE})
#message(STATUS "Using max argument size " "${QUDA_MAX_ARGUMENT_SIZE}")
#mark_as_advanced(QUDA_MAX_ARGUMENT_SIZE)

if(DEFINED ENV{QUDA_SYCL_TARGETS})
  set(QUDA_SYCL_TARGETS_DEFAULT $ENV{QUDA_SYCL_TARGETS})
else()
  set(QUDA_SYCL_TARGETS_DEFAULT "")
endif()
set(QUDA_SYCL_TARGETS
    ${QUDA_SYCL_TARGETS_DEFAULT}
    CACHE STRING "SYCL targets: spir64_gen spir64_x86_64 nvptx64-nvidia-cuda amdgcn-amd-amdhsa")
message(STATUS "Using SYCL targets: ${QUDA_SYCL_TARGETS}")
mark_as_advanced(QUDA_SYCL_TARGETS)

# ######################################################################################################################
# define SYCL flags

set(CMAKE_SYCLX_FLAGS_DEVEL
    "-O3 -gline-directives-only -Wall -Wextra"
    CACHE STRING "Flags used by the C++ compiler during regular development builds.")
set(CMAKE_SYCLX_FLAGS_STRICT
    "-Os -Wall -Wextra -Werror"
    CACHE STRING "Flags used by the C++ compiler during strict jenkins builds.")
set(CMAKE_SYCLX_FLAGS_RELEASE
    "-O3 -w ${CXX_OPT}"
    CACHE STRING "Flags used by the C++ compiler during release builds.")
set(CMAKE_SYCLX_FLAGS_HOSTDEBUG
    "-gline-directives-only -Wall -Wextra"
    CACHE STRING "Flags used by the C++ compiler during host-debug builds.")
set(CMAKE_SYCLX_FLAGS_DEBUG
    "-gline-directives-only -Wall -Wextra"
    CACHE STRING "Flags used by the C++ compiler during full (host+device) debug builds.")
set(CMAKE_SYCLX_FLAGS_SANITIZE
    "-gline-directives-only -fno-inline -Wall -Wextra"
    CACHE STRING "Flags used by the C++ compiler during sanitizer debug builds.")

mark_as_advanced(CMAKE_SYCLX_FLAGS_DEVEL)
mark_as_advanced(CMAKE_SYCLX_FLAGS_STRICT)
mark_as_advanced(CMAKE_SYCLX_FLAGS_RELEASE)
mark_as_advanced(CMAKE_SYCLX_FLAGS_HOSTDEBUG)
mark_as_advanced(CMAKE_SYCLX_FLAGS_DEBUG)
mark_as_advanced(CMAKE_SYCLX_FLAGS_SANITIZE)

#enable_language(SYCL)
enable_language(SYCLX)

#set(CMAKE_SYCL_FLAGS "${CMAKE_SYCL_FLAGS_${CMAKE_BUILD_TYPE}}")
#message(STATUS "CMAKE_BUILD_TYPE " ${CMAKE_BUILD_TYPE})
#message(STATUS "CMAKE_SYCL_FLAGS " ${CMAKE_SYCL_FLAGS})

# ######################################################################################################################
# SYCL specific QUDA options

set(QUDA_ORDER_DOUBLE "2" CACHE STRING "which data order to use for double precision fields (2 = default, 0 = legacy)")
set(QUDA_ORDER_SINGLE "4" CACHE STRING "which data order to use for single precision fields (4 = default, 0 = legacy)")
set(QUDA_ORDER_HALF "8" CACHE STRING "which data order to use for half precision fields (8 = default, 0 = legacy)")
set(QUDA_ORDER_QUARTER "8" CACHE STRING "which data order to use for quarter precision fields (8 = default, 0 = legacy)")

# ######################################################################################################################
# SYCL specific variables

# QUDA_HASH for tunecache
#set(HASH cpu_arch=${CPU_ARCH},gpu_arch=${QUDA_GPU_ARCH},sycl_version=${CMAKE_SYCLX_COMPILER_VERSION})
set(HASH cpu_arch=${CPU_ARCH},SYCL)
#set(GITVERSION "${PROJECT_VERSION}-${GITVERSION}-${QUDA_GPU_ARCH}")
set(GITVERSION "${PROJECT_VERSION}-${GITVERSION}-SYCL")

# ######################################################################################################################
# sycl specific compile options

if("x${CMAKE_SYCLX_COMPILER_ID}" STREQUAL "xIntelLLVM" OR "x${CMAKE_SYCLX_COMPILER_ID}" STREQUAL "xClang")
  target_compile_options(quda PUBLIC $<$<COMPILE_LANGUAGE:CXX>:-fsycl>)
  target_compile_options(quda PUBLIC $<$<COMPILE_LANGUAGE:SYCLX>:-fsycl>)
  target_link_options(quda PUBLIC -fsycl)
  if(QUDA_SYCL_TARGETS)
    #string(APPEND CMAKE_CXX_FLAGS " -fsycl-targets=${QUDA_SYCL_TARGETS}")
    #string(APPEND CMAKE_SYCL_FLAGS " -fsycl-targets=${QUDA_SYCL_TARGETS}")
    target_compile_options(quda PUBLIC $<$<COMPILE_LANGUAGE:CXX>:-fsycl-targets=${QUDA_SYCL_TARGETS}>)
    target_compile_options(quda PUBLIC $<$<COMPILE_LANGUAGE:SYCLX>:-fsycl-targets=${QUDA_SYCL_TARGETS}>)
    target_link_options(quda PUBLIC -fsycl-targets=${QUDA_SYCL_TARGETS})
  endif()
  set(SYCL_LINK_FLAGS -fsycl-device-code-split=per_kernel)
  list(APPEND SYCL_LINK_FLAGS -fsycl-max-parallel-link-jobs=8)
  list(APPEND SYCL_LINK_FLAGS -flink-huge-device-code)

  target_compile_options(quda PRIVATE "SHELL:-mllvm -pragma-unroll-threshold=16")
  #target_compile_options(quda PUBLIC -fno-fast-math)
  target_compile_options(quda PRIVATE -Wno-division-by-zero)
  target_compile_options(quda PRIVATE -Wno-pass-failed)
  target_compile_options(quda PRIVATE -fno-strict-aliasing)
  #target_compile_options(quda PRIVATE -Wno-sign-compare)
  if("x${CMAKE_BUILD_TYPE}" STREQUAL "xDEVEL")
    target_link_options(quda PUBLIC -gline-directives-only)
  endif()
endif()

target_compile_options(quda PRIVATE -std=c++20)

if("x${CMAKE_SYCLX_COMPILER_ID}" STREQUAL "xIntelLLVM")
  target_compile_options(quda PUBLIC -fhonor-nan-compares)
  target_compile_options(quda PUBLIC -Wno-tautological-constant-compare)
  target_compile_options(quda PUBLIC -Rno-debug-disables-optimization)
  target_compile_options(quda PUBLIC $<$<COMPILE_LANGUAGE:CXX>:-fhonor-infinities>)
  target_link_options(quda PUBLIC -Rno-debug-disables-optimization)
  #if("x${CMAKE_BUILD_TYPE}" STREQUAL "xSANITIZE")
  #  #find_library(CXXSAN NAMES libclang_rt.asan_cxx.a PATHS /opt/intel/oneapi/compiler/latest/linux/lib/clang/17/lib/x86_64-unknown-linux-gnu)
  #  set(SANDIR /opt/intel/oneapi/compiler/latest/linux/lib/clang/17/lib/x86_64-unknown-linux-gnu)
  #  set(CXXSAN ${SANDIR}/libclang_rt.asan.a ${SANDIR}/libclang_rt.asan_cxx.a)
  #  target_link_libraries(quda PUBLIC ${CXXSAN})
  #endif()
endif()

if("x${CMAKE_SYCLX_COMPILER_ID}" STREQUAL "xClang")
  target_compile_options(quda PUBLIC -fhonor-nans)
  target_compile_options(quda PUBLIC -Wno-vla-cxx-extension)
endif()

if(DEFINED ENV{SYCL_FLAGS})
  message(STATUS "Replacing default SYCL_FLAGS: ${SYCL_FLAGS}")
  set(SYCL_FLAGS_DEFAULT $ENV{SYCL_FLAGS})
  #message(STATUS "With user SYCL_FLAGS: ${SYCL_FLAGS_DEFAULT}")
endif()
set(SYCL_FLAGS ${SYCL_FLAGS_DEFAULT} CACHE STRING "SYCL compile flags")
message(STATUS "Using SYCL_FLAGS: ${SYCL_FLAGS}")
if(SYCL_FLAGS)
  string(APPEND CMAKE_SYCLX_FLAGS " ${SYCL_FLAGS}")
endif()

if(DEFINED ENV{SYCL_LINK_FLAGS})
  message(STATUS "Replacing default SYCL_LINK_FLAGS: ${SYCL_LINK_FLAGS}")
  #separate_arguments(SYCL_LINK_FLAGS NATIVE_COMMAND $ENV{SYCL_LINK_FLAGS})
  set(SYCL_LINK_FLAGS_DEFAULT $ENV{SYCL_LINK_FLAGS})
  #message(STATUS "With user SYCL_LINK_FLAGS: ${SYCL_LINK_FLAGS}")
  #string(APPEND CMAKE_EXE_LINKER_FLAGS " ${SYCL_LINK_FLAGS}")
endif()
set(SYCL_LINK_FLAGS ${SYCL_LINK_FLAGS_DEFAULT} CACHE STRING "SYCL link flags")
message(STATUS "Using SYCL_LINK_FLAGS: ${SYCL_LINK_FLAGS}")
if(SYCL_LINK_FLAGS)
  target_link_options(quda PUBLIC "SHELL:${SYCL_LINK_FLAGS}")
endif()

string(JOIN " " CMAKE_SYCLX_FLAGS ${CMAKE_SYCLX_FLAGS} ${CMAKE_SYCLX_COMPILE_OPTIONS_EXPLICIT_LANGUAGE})
set_source_files_properties(${QUDA_CU_OBJS} PROPERTIES LANGUAGE SYCLX)

# Work around an Intel OpenCL CPU device-compiler miscompile (oneAPI 2026.2) of the
# flavor exchange through local memory in the non-degenerate twisted-mass/clover
# kernels: build those translation units with device optimization disabled.
#if(QUDA_SYCL_TARGETS MATCHES "spir64_x86_64")
#  set(QUDA_SYCL_NOOPT_OBJS ${QUDA_CU_OBJS})
#  list(FILTER QUDA_SYCL_NOOPT_OBJS INCLUDE REGEX "^dslash_ndeg_|^dslash_clover_helper\\.cu$")
#  if(CMAKE_SYCLX_FLAGS MATCHES "(^| )-fno-sycl-rdc( |$)")
#    set_source_files_properties(${QUDA_SYCL_NOOPT_OBJS} PROPERTIES COMPILE_OPTIONS "-Xs;--bo=-cl-opt-disable")
#  #else()
#  #  set_source_files_properties(${QUDA_SYCL_NOOPT_OBJS} PROPERTIES COMPILE_OPTIONS "-Xs;-cl-opt-disable")
#  endif()
#endif()

#set_source_files_properties(${QUDA_CU_OBJS} PROPERTIES LANGUAGE CXX)
#if(SYCL_FLAGS)
#  set_source_files_properties(${QUDA_CU_OBJS} PROPERTIES COMPILE_FLAGS ${SYCL_FLAGS})
#endif()
#target_link_options(quda PUBLIC ${SYCL_LINK_FLAGS})
#set_property(TARGET quda APPEND_STRING PROPERTY LINK_FLAGS " ${SYCL_LINK_FLAGS}")

# MKL library flags

set(SYCL_MKL_LIBRARY "-lmkl_sycl -lmkl_intel_ilp64 -lmkl_core -lmkl_tbb_thread")

if(${QUDA_BUILD_NATIVE_LAPACK} STREQUAL "ON" OR ${QUDA_BUILD_NATIVE_FFT} STREQUAL "ON")
  target_link_libraries(quda PUBLIC ${SYCL_MKL_LIBRARY})
  target_compile_options(quda PRIVATE -Wno-unused-parameter)
endif()

# add SYCL include and lib directories

target_include_directories(quda PRIVATE ${CMAKE_SOURCE_DIR}/include/targets/sycl)
target_include_directories(quda_cpp PRIVATE ${CMAKE_SOURCE_DIR}/include/targets/sycl)
target_include_directories(quda PUBLIC $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include/targets/sycl>
                                       $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include/targets/sycl>
                                       $<INSTALL_INTERFACE:include/targets/sycl>)

add_subdirectory(targets/sycl)
