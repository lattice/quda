#pragma once

/**
   @file ze_ipc.h

   @brief Level Zero interprocess communication (IPC) for intra-node peer-to-peer halo exchange.

   Targets that run on Level Zero (the OpenMP target through libomptarget, and SYCL) share this code.  The target
   passes the Level Zero handles of its runtime to init(), forwards the comm_peer2peer_* and comm_*_neighbor_* hooks
   of comm_quda.h to the functions here, and maps qudaEvent_t operations on interprocess events to record_host(),
   query() and synchronize(), or to native() for asynchronous targets.

   Requirements, checked with explicit errors:
   - Devices without subdevices, such as PVC tiles with ZE_FLAT_DEVICE_HIERARCHY=FLAT: an allocation then is a single
     buffer object, which one IPC handle exports.
   - Linux 5.6 or newer: IPC handles hold a file descriptor of the exporting process, which the importer duplicates
     with pidfd_getfd.  This needs ptrace access to the peer process (same user); init() allows it under Yama.
   - For IPC events, a peer must be able to open this process's event pool.  The pool spans all devices of the
     driver: with compute-runtime 25.18, peers fail to open pools made for one FLAT tile or for the tiles of a SYCL
     context (ZE_RESULT_ERROR_INVALID_ARGUMENT), with libomptarget and SYCL alike.  When every process sees only its
     own device (ZE_AFFINITY_MASK), PVC places the pool in device memory, which other devices cannot open; see the
     remote_optional argument of create_neighbor_event.  IPC memory works in that case.
   Without peer-to-peer (QUDA_ENABLE_P2P=0) no Level Zero call is made.

   compute-runtime debug settings that recycle freed device allocations (EnableDeviceUsmAllocationPool,
   ExperimentalEnableDeviceAllocationCache; both off by default on PVC) do not exclude imported allocations, and
   would hand a closed IPC mapping out again.
 */

#include <vector>
#include <level_zero/ze_api.h>
#include <comm_quda.h>

namespace quda::ze_ipc
{

  /**
     @brief Level Zero handles of the target runtime
   */
  struct runtime_handles {
    /** Context of the runtime.  IPC memory is opened in it, so kernels and copies of the runtime can access it. */
    ze_context_handle_t context = nullptr;
    /** Device this process computes on */
    ze_device_handle_t device = nullptr;
    /** devices[i] is the device with number i in the target runtime (the gpuid values of comm_quda.h), nullptr where
        unknown.  Peer access is checked between these. */
    std::vector<ze_device_handle_t> devices;
  };

  /**
     @brief Set the handles of the target runtime.  Call again when the device of this process changes; the context
     must stay the same while IPC memory or events are open.
     @param[in] handles Handles of the target runtime
   */
  void init(const runtime_handles &handles);

  /**
     @return Whether init() has been called
   */
  bool initialized();

  /**
     @brief Implementation of comm_peer2peer_possible
     @param[in] local_gpuid Device number of this process in the target runtime
     @param[in] neighbor_gpuid Device number of the neighbor process
     @return Whether the two devices can access each other's memory
   */
  bool peer_possible(int local_gpuid, int neighbor_gpuid);

  /**
     @brief Implementation of comm_peer2peer_performance
     @param[in] local_gpuid Device number of this process in the target runtime
     @param[in] neighbor_gpuid Device number of the neighbor process
     @return 0 for the same device or two tiles of one card, 1 for tiles of different cards
   */
  int peer_performance(int local_gpuid, int neighbor_gpuid);

  /**
     @brief Implementation of comm_create_neighbor_memory.  Collective over the communicator.
     @param[out] remote remote[dim][dir] is the buffer `local` of the neighbor in direction dir, where peer-to-peer
     is enabled toward it, and nullptr elsewhere
     @param[in] local Device buffer that the neighbors write into
   */
  void create_neighbor_memory(array_2d<void *, QUDA_MAX_DIM, 2> &remote, void *local);

  /**
     @brief Implementation of comm_destroy_neighbor_memory: close the buffers opened by create_neighbor_memory
     @param[in,out] remote Buffers to close, set to nullptr on return
   */
  void destroy_neighbor_memory(array_2d<void *, QUDA_MAX_DIM, 2> &remote);

  /**
     @brief An interprocess event: either created by this process (local), or opened from a neighbor (remote)
   */
  struct event;

  /**
     @brief Implementation of comm_create_neighbor_event.  Collective over the communicator.
     @param[out] remote remote[dim][dir] is the event that the neighbor in direction dir records after writing into
     this process, where peer-to-peer is enabled toward it, and nullptr elsewhere
     @param[out] local local[dim][dir] is the event this process records after writing into the neighbor in
     direction dir, where peer-to-peer is enabled toward it, and nullptr elsewhere.  New events count as complete,
     as CUDA events that were never recorded do.
     @param[in] remote_optional Leave a remote event that cannot be opened as nullptr, with one warning, instead of
     stopping.  Only for targets whose writes into a neighbor complete before the message that announces them, so
     that waiting on the remote event adds no ordering.
   */
  void create_neighbor_event(array_2d<event *, QUDA_MAX_DIM, 2> &remote, array_2d<event *, QUDA_MAX_DIM, 2> &local,
                             bool remote_optional = false);

  /**
     @brief Implementation of comm_destroy_neighbor_event: release the events of create_neighbor_event
     @param[in,out] remote Events opened from neighbors, set to nullptr on return
     @param[in,out] local Events of this process, set to nullptr on return
   */
  void destroy_neighbor_event(array_2d<event *, QUDA_MAX_DIM, 2> &remote, array_2d<event *, QUDA_MAX_DIM, 2> &local);

  /**
     @brief Record a local event from the host: reset it, then signal it.  For targets whose preceding work has
     completed when this is called.
     @param[in] e Local event
   */
  void record_host(event *e);

  /**
     @param[in] e Local or remote event
     @return Whether the event is signaled
   */
  bool query(event *e);

  /**
     @brief Wait on the host until the event is signaled
     @param[in] e Local or remote event
   */
  void synchronize(event *e);

  /**
     @brief For asynchronous targets, which append the reset, signal and wait of IPC events to their command lists
     @param[in] e Local or remote event
     @return The Level Zero event
   */
  ze_event_handle_t native(event *e);

} // namespace quda::ze_ipc
