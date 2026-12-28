# ######################################################################################################################
# Level Zero IPC for intra-node peer-to-peer communication, shared by targets that run on Level Zero (OMPTARGET, SYCL).
# Included from a target's cmake file after the quda and quda_cpp targets exist.

find_path(
  LEVEL_ZERO_INCLUDE_DIR level_zero/ze_api.h
  HINTS ENV LEVEL_ZERO_ROOT
  PATH_SUFFIXES include)
find_library(
  LEVEL_ZERO_LIBRARY ze_loader
  HINTS ENV LEVEL_ZERO_ROOT
  PATH_SUFFIXES lib lib64)
if(LEVEL_ZERO_INCLUDE_DIR AND LEVEL_ZERO_LIBRARY)
  set(QUDA_LEVEL_ZERO_FOUND ON)
else()
  set(QUDA_LEVEL_ZERO_FOUND OFF)
endif()

option(QUDA_LEVEL_ZERO_IPC "Use Level Zero IPC for intra-node peer-to-peer communication" ${QUDA_LEVEL_ZERO_FOUND})

if(QUDA_LEVEL_ZERO_IPC)
  if(NOT QUDA_LEVEL_ZERO_FOUND)
    message(FATAL_ERROR "QUDA_LEVEL_ZERO_IPC needs level_zero/ze_api.h and libze_loader; set LEVEL_ZERO_ROOT")
  endif()
  message(STATUS "Level Zero IPC: ${LEVEL_ZERO_LIBRARY}")
  target_sources(quda_cpp PRIVATE ${CMAKE_CURRENT_LIST_DIR}/ze_ipc.cpp)
  # only the host code in quda_cpp (the target's comm_target.cpp and quda_api.cpp) uses it
  target_include_directories(quda_cpp PRIVATE ${CMAKE_CURRENT_LIST_DIR})
  target_include_directories(quda_cpp SYSTEM PRIVATE ${LEVEL_ZERO_INCLUDE_DIR})
  target_compile_definitions(quda_cpp PRIVATE QUDA_LEVEL_ZERO_IPC)
  target_link_libraries(quda PUBLIC ${LEVEL_ZERO_LIBRARY})
endif()
