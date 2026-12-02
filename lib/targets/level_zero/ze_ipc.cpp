#include <ze_ipc.h>
#include <util_quda.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef SYS_pidfd_open
#define SYS_pidfd_open 434
#endif
#ifndef SYS_pidfd_getfd
#define SYS_pidfd_getfd 438
#endif

namespace quda::ze_ipc
{

  struct event {
    ze_event_handle_t handle = nullptr;
    ze_event_pool_handle_t pool = nullptr; // pool opened from a neighbor (remote event), nullptr for a local event
    uint32_t index = 0;                    // index of the event in its pool
  };

  namespace
  {

    const char *result_string(ze_result_t r)
    {
      switch (r) {
      case ZE_RESULT_SUCCESS: return "ZE_RESULT_SUCCESS";
      case ZE_RESULT_NOT_READY: return "ZE_RESULT_NOT_READY";
      case ZE_RESULT_ERROR_DEVICE_LOST: return "ZE_RESULT_ERROR_DEVICE_LOST";
      case ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY: return "ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY";
      case ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY: return "ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY";
      case ZE_RESULT_ERROR_UNINITIALIZED: return "ZE_RESULT_ERROR_UNINITIALIZED";
      case ZE_RESULT_ERROR_UNSUPPORTED_FEATURE: return "ZE_RESULT_ERROR_UNSUPPORTED_FEATURE";
      case ZE_RESULT_ERROR_INVALID_ARGUMENT: return "ZE_RESULT_ERROR_INVALID_ARGUMENT";
      case ZE_RESULT_ERROR_INVALID_NULL_HANDLE: return "ZE_RESULT_ERROR_INVALID_NULL_HANDLE";
      case ZE_RESULT_ERROR_INVALID_NULL_POINTER: return "ZE_RESULT_ERROR_INVALID_NULL_POINTER";
      case ZE_RESULT_ERROR_UNKNOWN: return "ZE_RESULT_ERROR_UNKNOWN";
      default: return "ZE_RESULT_ERROR";
      }
    }

#define ZE_CHECK(call) check_result(call, #call, __func__, __FILE__, __LINE__)

    void check_result(ze_result_t r, const char *call, const char *func, const char *file, int line)
    {
      if (r != ZE_RESULT_SUCCESS)
        errorQuda("%s returned %s (0x%x) (%s:%d in %s())", call, result_string(r), static_cast<unsigned>(r), file, line,
                  func);
    }

    runtime_handles runtime;
    bool device_has_subdevices = false;

    // Buffers opened from neighbors: pointer handed to QUDA -> base returned by zeMemOpenIpcHandle
    std::map<void *, void *> opened_memory;

    // Local events come from one IPC event pool that lives as long as the process.  The driver does not close the
    // file descriptor of an exported event pool when the pool is destroyed (and does not implement
    // zeEventPoolPutIpcHandle), so a pool per event would leak one descriptor each time QUDA recreates its IPC events.
    constexpr uint32_t event_pool_size = 64;
    ze_event_pool_handle_t event_pool = nullptr;
    ze_ipc_event_pool_handle_t event_pool_ipc;
    std::vector<uint32_t> free_event_slots;
    int opened_events = 0;

    void check_init()
    {
      if (!runtime.context)
        errorQuda("Level Zero IPC is not initialized; the target could not provide Level Zero handles. Set "
                  "QUDA_ENABLE_P2P=0 to disable peer-to-peer communication");
      if (device_has_subdevices)
        errorQuda("Level Zero IPC supports devices without subdevices, such as single PVC tiles with "
                  "ZE_FLAT_DEVICE_HIERARCHY=FLAT. Set QUDA_ENABLE_P2P=0 to disable peer-to-peer communication");
    }

    /**
       On Linux, Level Zero IPC handles start with a dma-buf file descriptor (as uint64_t) of the exporting process
       (IpcMemoryData and IpcEventPoolData in Intel's compute-runtime; MPICH, oneCCL and UCX rely on the same layout).
       Check that a handle about to be exported starts with one.
     */
    void check_exported_fd(const char *data)
    {
      uint64_t fd;
      std::memcpy(&fd, data, sizeof(fd));
      char path[64];
      char target[256] = {};
      std::snprintf(path, sizeof(path), "/proc/self/fd/%llu", static_cast<unsigned long long>(fd));
      ssize_t n = readlink(path, target, sizeof(target) - 1);
      if (n < 0 || !std::strstr(target, "dmabuf"))
        errorQuda("Level Zero IPC handle does not start with a dma-buf file descriptor (%llu -> %s); this driver's "
                  "handle layout is not supported. Set QUDA_ENABLE_P2P=0 to disable peer-to-peer communication",
                  static_cast<unsigned long long>(fd), n < 0 ? std::strerror(errno) : target);
    }

    /** A file descriptor duplicated from a peer process */
    struct peer_fd {
      int fd = -1;
      struct stat st = {}; // identifies the file, in case the number is reused once the driver closes it
    };

    /**
       Replace the file descriptor at the start of a handle received from process pid with a duplicate in this
       process.  Pass the result to release_fd after opening the handle.
     */
    peer_fd localize_fd(char *data, int64_t pid)
    {
      uint64_t remote_fd;
      std::memcpy(&remote_fd, data, sizeof(remote_fd));
      int pidfd = syscall(SYS_pidfd_open, static_cast<pid_t>(pid), 0);
      if (pidfd < 0)
        errorQuda("pidfd_open(%lld) failed: %s. Level Zero IPC needs Linux 5.6 or newer. Set QUDA_ENABLE_P2P=0 to "
                  "disable peer-to-peer communication",
                  static_cast<long long>(pid), std::strerror(errno));
      peer_fd p;
      p.fd = syscall(SYS_pidfd_getfd, pidfd, static_cast<int>(remote_fd), 0);
      int err = errno;
      close(pidfd);
      if (p.fd < 0)
        errorQuda("pidfd_getfd(pid %lld, fd %llu) failed: %s. Level Zero IPC duplicates file descriptors of peer "
                  "processes, which needs ptrace access to them (same user; see kernel.yama.ptrace_scope). Set "
                  "QUDA_ENABLE_P2P=0 to disable peer-to-peer communication",
                  static_cast<long long>(pid), static_cast<unsigned long long>(remote_fd), std::strerror(err));
      if (fstat(p.fd, &p.st) != 0) errorQuda("fstat of a duplicated file descriptor failed: %s", std::strerror(errno));
      uint64_t local_fd = p.fd;
      std::memcpy(data, &local_fd, sizeof(local_fd));
      return p;
    }

    /**
       Close the duplicate unless the driver has taken it over.  compute-runtime leaves the descriptor to the caller
       when it opens device memory, and closes it when it opens host memory, such as host-visible event pools
       (createUSMHostAllocationFromSharedHandle).  Close only if the number still refers to the duplicated file.
     */
    void release_fd(const peer_fd &p)
    {
      struct stat st;
      if (fstat(p.fd, &st) == 0 && st.st_dev == p.st.st_dev && st.st_ino == p.st.st_ino) close(p.fd);
    }

    /**
       Send mine[dim][dir] to the neighbor in direction dir and receive theirs[dim][dir] from it, for each direction
       with peer-to-peer enabled.  Same pairing of sends and receives as the CUDA target.
     */
    template <typename T> void exchange(array_2d<T, QUDA_MAX_DIM, 2> &theirs, array_2d<T, QUDA_MAX_DIM, 2> &mine)
    {
      for (int dim = 0; dim < 4; ++dim) {
        if (comm_dim(dim) == 1) continue;
        for (int dir = 0; dir < 2; ++dir) {
          const int disp = (dir == 1) ? +1 : -1;
          MsgHandle *receive = nullptr;
          MsgHandle *send = nullptr;
          if (comm_peer2peer_enabled(1 - dir, dim))
            receive = comm_declare_receive_relative(&theirs[dim][1 - dir], dim, -disp, sizeof(T));
          if (comm_peer2peer_enabled(dir, dim))
            send = comm_declare_send_relative(&mine[dim][dir], dim, disp, sizeof(T));
          if (receive) comm_start(receive);
          if (send) comm_start(send);
          if (receive) comm_wait(receive);
          if (send) comm_wait(send);
          if (send) comm_free(send);
          if (receive) comm_free(receive);
        }
      }
    }

    bool any_peer2peer()
    {
      for (int dim = 0; dim < 4; ++dim)
        for (int dir = 0; dir < 2; ++dir)
          if (comm_dim(dim) > 1 && comm_peer2peer_enabled(dir, dim)) return true;
      return false;
    }

    struct memory_message {
      ze_ipc_mem_handle_t handle; // exports the whole allocation that contains the buffer
      int64_t pid;                // process that holds the file descriptor in the handle
      uint64_t offset;            // of the buffer from the start of the allocation
    };

    struct event_message {
      ze_ipc_event_pool_handle_t handle;
      int64_t pid;
      uint32_t index;
    };

    /**
       Export the allocation that contains ptr.  Runtimes suballocate (libomptarget pools small allocations), and
       zeMemOpenIpcHandle returns the start of the allocation, so the offset of ptr travels with the handle.
     */
    memory_message export_memory(void *ptr)
    {
      memory_message msg = {};
      void *base = nullptr;
      ZE_CHECK(zeMemGetAddressRange(runtime.context, ptr, &base, nullptr));
      ZE_CHECK(zeMemGetIpcHandle(runtime.context, base, &msg.handle));
      check_exported_fd(msg.handle.data);
      msg.pid = getpid();
      msg.offset = static_cast<char *>(ptr) - static_cast<char *>(base);
      return msg;
    }

    void *open_memory(memory_message msg)
    {
      auto fd = localize_fd(msg.handle.data, msg.pid);
      void *base = nullptr;
      ze_result_t r = zeMemOpenIpcHandle(runtime.context, runtime.device, msg.handle, 0, &base);
      release_fd(fd);
      ZE_CHECK(r);
      void *ptr = static_cast<char *>(base) + msg.offset;
      opened_memory[ptr] = base;
      return ptr;
    }

    event *create_local_event()
    {
      if (!event_pool) {
        // HOST_VISIBLE for host signal and query.  All devices of the driver (numDevices = 0), see ze_ipc.h; the
        // pool then lives in host memory.
        ze_event_pool_desc_t desc = {ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr,
                                     ZE_EVENT_POOL_FLAG_IPC | ZE_EVENT_POOL_FLAG_HOST_VISIBLE, event_pool_size};
        ZE_CHECK(zeEventPoolCreate(runtime.context, &desc, 0, nullptr, &event_pool));
        ZE_CHECK(zeEventPoolGetIpcHandle(event_pool, &event_pool_ipc));
        check_exported_fd(event_pool_ipc.data);
        for (uint32_t i = event_pool_size; i > 0; i--) free_event_slots.push_back(i - 1);
      }
      if (free_event_slots.empty()) errorQuda("All %u Level Zero IPC events are in use", event_pool_size);

      auto e = new event;
      e->index = free_event_slots.back();
      free_event_slots.pop_back();
      ze_event_desc_t desc
        = {ZE_STRUCTURE_TYPE_EVENT_DESC, nullptr, e->index, ZE_EVENT_SCOPE_FLAG_HOST, ZE_EVENT_SCOPE_FLAG_HOST};
      ZE_CHECK(zeEventCreate(event_pool, &desc, &e->handle));
      ZE_CHECK(zeEventHostSignal(e->handle));
      return e;
    }

    /**
       Open event msg.index of a neighbor's pool.  Returns nullptr if the pool cannot be opened and optional is set.
     */
    event *open_event(event_message msg, bool optional)
    {
      auto fd = localize_fd(msg.handle.data, msg.pid);
      ze_event_pool_handle_t pool = nullptr;
      ze_result_t r = zeEventPoolOpenIpcHandle(runtime.context, msg.handle, &pool);
      release_fd(fd);
      if (r != ZE_RESULT_SUCCESS) {
        const char *reason = "A peer's event pool cannot be opened when the peer sees only its own device "
                             "(ZE_AFFINITY_MASK), as PVC then places the pool in device memory";
        if (!optional)
          errorQuda("zeEventPoolOpenIpcHandle returned %s (0x%x). %s. Make all devices visible, or set "
                    "QUDA_ENABLE_P2P=0 to disable peer-to-peer communication",
                    result_string(r), static_cast<unsigned>(r), reason);
        static bool warned = false;
        if (!warned)
          warningQuda("zeEventPoolOpenIpcHandle returned %s (0x%x). %s. Continuing without IPC events, which this "
                      "target does not need for ordering",
                      result_string(r), static_cast<unsigned>(r), reason);
        warned = true;
        return nullptr;
      }
      auto e = new event;
      e->pool = pool;
      e->index = msg.index;
      ze_event_desc_t desc
        = {ZE_STRUCTURE_TYPE_EVENT_DESC, nullptr, e->index, ZE_EVENT_SCOPE_FLAG_HOST, ZE_EVENT_SCOPE_FLAG_HOST};
      ZE_CHECK(zeEventCreate(e->pool, &desc, &e->handle));
      opened_events++;
      return e;
    }

    struct pci_address {
      bool valid = false;
      ze_pci_address_ext_t address = {};
    };

    pci_address get_pci_address(ze_device_handle_t device)
    {
      pci_address a;
      ze_pci_ext_properties_t props = {ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES, nullptr, {}, {}};
      if (zeDevicePciGetPropertiesExt(device, &props) == ZE_RESULT_SUCCESS) {
        a.valid = true;
        a.address = props.address;
      }
      return a;
    }

    ze_device_handle_t numbered_device(int gpuid)
    {
      if (gpuid < 0 || gpuid >= static_cast<int>(runtime.devices.size())) return nullptr;
      return runtime.devices[gpuid];
    }

  } // namespace

  void init(const runtime_handles &handles)
  {
    if (runtime.context && handles.context != runtime.context && (!opened_memory.empty() || event_pool))
      errorQuda("The Level Zero context changed while IPC memory or events are open");
    runtime = handles;

    uint32_t subdevices = 0;
    ZE_CHECK(zeDeviceGetSubDevices(runtime.device, &subdevices, nullptr));
    device_has_subdevices = subdevices > 0;

    // Under Yama ptrace_scope 1, pidfd_getfd needs the peer to allow it (as Open MPI does for CMA).  Without Yama
    // this fails harmlessly.
    prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);
  }

  bool initialized() { return runtime.context != nullptr; }

  bool peer_possible(int local_gpuid, int neighbor_gpuid)
  {
    if (!initialized() || device_has_subdevices) return false;
    if (neighbor_gpuid == local_gpuid) return true;
    auto local = numbered_device(local_gpuid);
    auto neighbor = numbered_device(neighbor_gpuid);
    if (!local || !neighbor) return false;
    ze_bool_t access[2] = {false, false};
    ZE_CHECK(zeDeviceCanAccessPeer(local, neighbor, &access[0]));
    ZE_CHECK(zeDeviceCanAccessPeer(neighbor, local, &access[1]));
    return access[0] && access[1];
  }

  int peer_performance(int local_gpuid, int neighbor_gpuid)
  {
    if (!peer_possible(local_gpuid, neighbor_gpuid) || local_gpuid == neighbor_gpuid) return 0;
    // In the FLAT hierarchy the tiles of one card are separate devices with the PCI address of the card.
    auto a = get_pci_address(numbered_device(local_gpuid));
    auto b = get_pci_address(numbered_device(neighbor_gpuid));
    if (!a.valid || !b.valid) return 0;
    const bool same_card = a.address.domain == b.address.domain && a.address.bus == b.address.bus
      && a.address.device == b.address.device && a.address.function == b.address.function;
    return same_card ? 0 : 1;
  }

  void create_neighbor_memory(array_2d<void *, QUDA_MAX_DIM, 2> &remote, void *local)
  {
    remote = {};
    // The same on all ranks, so either all ranks take part in the barrier below or none.
    if (!comm_peer2peer_enabled_global()) return;

    const bool export_local = any_peer2peer();
    memory_message msg = {};
    if (export_local) {
      check_init();
      msg = export_memory(local);
    }
    array_2d<memory_message, QUDA_MAX_DIM, 2> mine = {}, theirs = {};
    for (int dim = 0; dim < QUDA_MAX_DIM; ++dim)
      for (int dir = 0; dir < 2; ++dir) mine[dim][dir] = msg;
    exchange(theirs, mine);

    for (int dim = 0; dim < 4; ++dim) {
      if (comm_dim(dim) == 1) continue;
      // with two processes in this dimension, the neighbors in both directions are the same process
      const int num_dir = (!comm_dim_cstar(dim) && comm_dim(dim) == 2 && comm_peer2peer_enabled(0, dim)
                           && comm_peer2peer_enabled(1, dim)) ?
        1 :
        2;
      for (int dir = 0; dir < num_dir; ++dir)
        if (comm_peer2peer_enabled(dir, dim)) remote[dim][dir] = open_memory(theirs[dim][dir]);
      if (num_dir == 1) remote[dim][1] = remote[dim][0];
    }

    // Once every neighbor holds its own descriptor, return the handle, which lets the driver close ours.
    comm_barrier();
    if (export_local) ZE_CHECK(zeMemPutIpcHandle(runtime.context, msg.handle));
    logQuda(QUDA_DEBUG_VERBOSE, "Level Zero IPC: %zu buffers open after create\n", opened_memory.size());
  }

  void destroy_neighbor_memory(array_2d<void *, QUDA_MAX_DIM, 2> &remote)
  {
    std::vector<void *> closed;
    for (int dim = 0; dim < 4; ++dim) {
      for (int dir = 0; dir < 2; ++dir) {
        void *ptr = remote[dim][dir];
        remote[dim][dir] = nullptr;
        if (!ptr) continue;
        auto it = opened_memory.find(ptr);
        if (it != opened_memory.end()) {
          ZE_CHECK(zeMemCloseIpcHandle(runtime.context, it->second));
          opened_memory.erase(it);
          closed.push_back(ptr);
        } else if (std::find(closed.begin(), closed.end(), ptr) == closed.end()) {
          errorQuda("Remote buffer %p (dim=%d dir=%d) was not opened by create_neighbor_memory", ptr, dim, dir);
        }
      }
    }
    logQuda(QUDA_DEBUG_VERBOSE, "Level Zero IPC: %zu buffers open after destroy\n", opened_memory.size());
  }

  void create_neighbor_event(array_2d<event *, QUDA_MAX_DIM, 2> &remote, array_2d<event *, QUDA_MAX_DIM, 2> &local,
                             bool remote_optional)
  {
    remote = {};
    local = {};
    if (!any_peer2peer()) return;
    check_init();

    array_2d<event_message, QUDA_MAX_DIM, 2> mine = {}, theirs = {};
    for (int dim = 0; dim < 4; ++dim) {
      if (comm_dim(dim) == 1) continue;
      for (int dir = 0; dir < 2; ++dir) {
        if (!comm_peer2peer_enabled(dir, dim)) continue;
        local[dim][dir] = create_local_event();
        mine[dim][dir] = {event_pool_ipc, getpid(), local[dim][dir]->index};
      }
    }
    exchange(theirs, mine);

    for (int dim = 0; dim < 4; ++dim) {
      if (comm_dim(dim) == 1) continue;
      for (int dir = 0; dir < 2; ++dir)
        if (comm_peer2peer_enabled(dir, dim)) remote[dim][dir] = open_event(theirs[dim][dir], remote_optional);
    }
    logQuda(QUDA_DEBUG_VERBOSE, "Level Zero IPC: %u local and %d remote events after create\n",
            event_pool_size - static_cast<uint32_t>(free_event_slots.size()), opened_events);
  }

  void destroy_neighbor_event(array_2d<event *, QUDA_MAX_DIM, 2> &remote, array_2d<event *, QUDA_MAX_DIM, 2> &local)
  {
    for (int dim = 0; dim < 4; ++dim) {
      for (int dir = 0; dir < 2; ++dir) {
        if (auto e = remote[dim][dir]) {
          ZE_CHECK(zeEventDestroy(e->handle));
          ZE_CHECK(zeEventPoolCloseIpcHandle(e->pool));
          delete e;
          remote[dim][dir] = nullptr;
          opened_events--;
        }
        if (auto e = local[dim][dir]) {
          ZE_CHECK(zeEventDestroy(e->handle));
          free_event_slots.push_back(e->index);
          delete e;
          local[dim][dir] = nullptr;
        }
      }
    }
    logQuda(QUDA_DEBUG_VERBOSE, "Level Zero IPC: %u local and %d remote events after destroy\n",
            event_pool_size - static_cast<uint32_t>(free_event_slots.size()), opened_events);
  }

  void record_host(event *e)
  {
    if (e->pool) errorQuda("Only the process that created an IPC event may record it");
    ZE_CHECK(zeEventHostReset(e->handle));
    ZE_CHECK(zeEventHostSignal(e->handle));
  }

  bool query(event *e)
  {
    ze_result_t r = zeEventQueryStatus(e->handle);
    if (r == ZE_RESULT_NOT_READY) return false;
    ZE_CHECK(r);
    return true;
  }

  void synchronize(event *e) { ZE_CHECK(zeEventHostSynchronize(e->handle, UINT64_MAX)); }

  ze_event_handle_t native(event *e) { return e->handle; }

} // namespace quda::ze_ipc
