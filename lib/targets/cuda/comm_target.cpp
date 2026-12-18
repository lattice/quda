#include <comm_quda.h>
#include <quda_api.h>
#include <quda_cuda_api.h>
#include <util_quda.h>
#include <algorithm>
#include <shmem_helper.cuh>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <cstdint>
#include <random>
#include <string>
#include <vector>
#ifdef MNNVL_COMMS
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace quda
{

#define CU_CHECK(cmd) target::cuda::set_driver_error((cmd), #cmd, __func__, __FILE__, __STRINGIFY__(__LINE__))

#define CHECK_CUDA_ERROR(func)                                                                                         \
  target::cuda::set_runtime_error(func, #func, __func__, __FILE__, __STRINGIFY__(__LINE__));

  bool comm_peer2peer_possible(int local_gpuid, int neighbor_gpuid)
  {
    int canAccessPeer[2];
    CHECK_CUDA_ERROR(cudaDeviceCanAccessPeer(&canAccessPeer[0], local_gpuid, neighbor_gpuid));
    CHECK_CUDA_ERROR(cudaDeviceCanAccessPeer(&canAccessPeer[1], neighbor_gpuid, local_gpuid));

    // require symmetric peer-to-peer access to enable peer-to-peer
    return canAccessPeer[0] && canAccessPeer[1];
  }

  int comm_peer2peer_performance(int local_gpuid, int neighbor_gpuid)
  {
    int accessRank[2] = {};
    if (comm_peer2peer_possible(local_gpuid, neighbor_gpuid)) {
      CHECK_CUDA_ERROR(
        cudaDeviceGetP2PAttribute(&accessRank[0], cudaDevP2PAttrPerformanceRank, local_gpuid, neighbor_gpuid));
      CHECK_CUDA_ERROR(
        cudaDeviceGetP2PAttribute(&accessRank[1], cudaDevP2PAttrPerformanceRank, neighbor_gpuid, local_gpuid));
    }

    // return the slowest direction of access (lower is faster)
    return std::max(accessRank[0], accessRank[1]);
  }

#ifdef MNNVL_COMMS
  /**
     @brief Map an allocation handle for device access, cleaning up the mapping on failure.
  */
  static CUresult try_map_device_ptr_from_handle(void **ptr, CUmemGenericAllocationHandle handle, size_t bytes, int device)
  {
    // reserve / map its allocation (we could also map into one huge range)
    CUdeviceptr dptr = 0;
    CUresult result = cuMemAddressReserve(&dptr, bytes, 0, 0, 0);
    if (result != CUDA_SUCCESS) return result;

    result = cuMemMap(dptr, bytes, 0, handle, 0);
    if (result != CUDA_SUCCESS) {
      cuMemAddressFree(dptr, bytes);
      return result;
    }

    // cuMemMap does not make the address accessible, we need to make it
    // accessible explicitly
    CUmemAccessDesc access_desc {};
    access_desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access_desc.location.id = (int)device;
    access_desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    result = cuMemSetAccess(dptr, bytes, &access_desc, 1);
    if (result != CUDA_SUCCESS) {
      cuMemUnmap(dptr, bytes);
      cuMemAddressFree(dptr, bytes);
      return result;
    }

    *ptr = reinterpret_cast<void *>(dptr);
    return CUDA_SUCCESS;
  }

  /**
     @brief Map an allocation handle for device access, aborting on failure.
  */
  void *map_device_ptr_from_handle(CUmemGenericAllocationHandle handle, size_t bytes, int device)
  {
    void *ptr = nullptr;
    CU_CHECK(try_map_device_ptr_from_handle(&ptr, handle, bytes, device));
    return ptr;
  }
#endif

#if defined(MNNVL_COMMS) || defined(NVSHMEM_COMMS)
  /**
     @brief Collectively disable peer links without valid mappings at both endpoints.
  */
  static void validate_neighbor_memory(array_2d<void *, QUDA_MAX_DIM, 2> &remote, const char *mapping,
                                       bool release_invalid);
#endif

  void comm_peer2peer_validate_nvshmem()
  {
#ifdef NVSHMEM_COMMS
    if (!comm_nvshmem_enabled()) return;

    void *probe = nvshmem_malloc(1);
    if (!probe) errorQuda("Failed to allocate NVSHMEM peer-reachability probe");

    array_2d<void *, QUDA_MAX_DIM, 2> remote {};
#ifdef MNNVL_COMMS
    int cross_clique_links = 0;
#endif
    for (int dim = 0; dim < 4; ++dim) {
      for (int dir = 0; dir < 2; ++dir) {
        if (comm_dim(dim) <= 1) continue;
        void *neighbor = nvshmem_ptr(probe, comm_neighbor_rank(dir, dim));
#ifdef MNNVL_COMMS
        if (!neighbor) cross_clique_links++;
#endif
        if (comm_peer2peer_enabled(dir, dim)) remote[dim][dir] = neighbor;
      }
    }

    validate_neighbor_memory(remote, "NVSHMEM", false);
    comm_peer2peer_finalize_validation();
    nvshmem_free(probe);
#ifdef MNNVL_COMMS
    comm_allreduce_int(cross_clique_links);
    if (cross_clique_links)
      warningQuda("You are working with MNNVL=ON, NVSHMEM=ON and enabled, using cross-clique communications "
                  "(neighbors without direct NVSHMEM mappings). This mode has known issues with MPI communications "
                  "across clique boundaries. A current workaround is to disable GDR with QUDA_ENABLE_GDR=0.");
#endif
#endif
  }

#ifdef MNNVL_COMMS
  static QudaBufferLocalization localize_p2p_bufs = QUDA_LOCALIZE_NONE;
  static QudaBufferLocalization localize_gdr_bufs = QUDA_LOCALIZE_NONE;

  bool comm_fabric_handles_enabled()
  {
    static int enabled = -1;
    if (enabled < 0) {
      const char *value = std::getenv("QUDA_ENABLE_FABRIC_HANDLES");
      if (!value || std::strcmp(value, "1") == 0) {
        enabled = 1;
      } else if (std::strcmp(value, "0") == 0) {
        enabled = 0;
      } else {
        errorQuda("QUDA_ENABLE_FABRIC_HANDLES must be 0 or 1 (got '%s')", value);
      }
    }
    return enabled == 1;
  }

  static CUmemAllocationHandleType vmm_handle_type()
  {
    return comm_fabric_handles_enabled() ? CU_MEM_HANDLE_TYPE_FABRIC : CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  }

  /**
     @brief Datagram socket in the abstract Unix namespace, used to pass file descriptors
     between ranks on one node. The name carries a random nonce, so ranks in different
     containers or PID namespaces cannot collide.
  */
  struct FdSocket {
    int fd = -1;
    uint64_t nonce = 0;

    static socklen_t make_address(sockaddr_un &addr, uint64_t nonce)
    {
      std::memset(&addr, 0, sizeof(addr));
      addr.sun_family = AF_UNIX;
      const std::string name = "quda_p2p_" + std::to_string(nonce);
      std::memcpy(addr.sun_path + 1, name.data(), name.size()); // sun_path[0] = 0: abstract namespace
      return socklen_t(offsetof(sockaddr_un, sun_path) + 1 + name.size());
    }

    FdSocket()
    {
      std::random_device rd;
      nonce = (uint64_t(rd()) << 32) ^ uint64_t(rd());
      fd = socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
      if (fd < 0) errorQuda("Failed to create a Unix socket for file descriptor exchange: %s", std::strerror(errno));
      sockaddr_un addr;
      socklen_t len = make_address(addr, nonce);
      if (bind(fd, reinterpret_cast<sockaddr *>(&addr), len))
        errorQuda("Failed to bind the file descriptor exchange socket: %s", std::strerror(errno));
      // never block forever if a peer fails to send its descriptor
      timeval tv {};
      tv.tv_sec = 60;
      setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    }

    ~FdSocket()
    {
      if (fd >= 0) close(fd);
    }

    FdSocket(const FdSocket &) = delete;
    FdSocket &operator=(const FdSocket &) = delete;

    /** @brief Send a descriptor tagged with the sender's (dim, dir) to the socket with the given nonce. */
    void send(uint64_t peer_nonce, int shared_fd, int dim, int dir) const
    {
      int tag[2] = {dim, dir};
      iovec io {tag, sizeof(tag)};
      char control[CMSG_SPACE(sizeof(int))] = {};
      sockaddr_un addr;
      socklen_t len = make_address(addr, peer_nonce);
      msghdr m {};
      m.msg_name = &addr;
      m.msg_namelen = len;
      m.msg_iov = &io;
      m.msg_iovlen = 1;
      m.msg_control = control;
      m.msg_controllen = sizeof(control);
      cmsghdr *c = CMSG_FIRSTHDR(&m);
      c->cmsg_level = SOL_SOCKET;
      c->cmsg_type = SCM_RIGHTS;
      c->cmsg_len = CMSG_LEN(sizeof(int));
      std::memcpy(CMSG_DATA(c), &shared_fd, sizeof(int));
      if (sendmsg(fd, &m, 0) != ssize_t(sizeof(tag)))
        errorQuda("Failed to send a file descriptor to a neighbor: %s", std::strerror(errno));
    }

    /** @brief Receive one descriptor and the sender's (dim, dir) tag. */
    int receive(int &dim, int &dir) const
    {
      int tag[2] = {};
      iovec io {tag, sizeof(tag)};
      char control[CMSG_SPACE(sizeof(int))] = {};
      msghdr m {};
      m.msg_iov = &io;
      m.msg_iovlen = 1;
      m.msg_control = control;
      m.msg_controllen = sizeof(control);
      if (recvmsg(fd, &m, MSG_CMSG_CLOEXEC) != ssize_t(sizeof(tag)))
        errorQuda("Failed to receive a file descriptor from a neighbor: %s", std::strerror(errno));
      cmsghdr *c = CMSG_FIRSTHDR(&m);
      if (!c || c->cmsg_type != SCM_RIGHTS || c->cmsg_len != CMSG_LEN(sizeof(int)))
        errorQuda("Neighbor message did not carry a file descriptor");
      int received_fd;
      std::memcpy(&received_fd, CMSG_DATA(c), sizeof(int));
      dim = tag[0];
      dir = tag[1];
      return received_fd;
    }
  };

  static QudaBufferLocalization read_buffer_localization(const char *name)
  {
    const char *value = std::getenv(name);
    if (!value || std::strcmp(value, "0") == 0) return QUDA_LOCALIZE_NONE;
    if (std::strcmp(value, "1") == 0) return QUDA_LOCALIZE_DEFAULT;
    errorQuda("%s must be 0 or 1 (got '%s')", name, value);
    return QUDA_LOCALIZE_NONE;
  }

  void comm_init_buffer_localization()
  {
    localize_p2p_bufs = read_buffer_localization("QUDA_LOCALIZE_BUFFERS_P2P");
    localize_gdr_bufs = read_buffer_localization("QUDA_LOCALIZE_BUFFERS_GDR");

    // Fabric imports use the local allocation size, so every rank must request the same placement.
    int settings = (localize_p2p_bufs == QUDA_LOCALIZE_DEFAULT) + 2 * (localize_gdr_bufs == QUDA_LOCALIZE_DEFAULT)
      + 4 * comm_fabric_handles_enabled();
    int root_settings = settings;
    comm_broadcast(&root_settings, sizeof(root_settings));
    int mismatch = settings != root_settings;
    comm_allreduce_int(mismatch);
    if (mismatch)
      errorQuda("QUDA_LOCALIZE_BUFFERS_P2P, QUDA_LOCALIZE_BUFFERS_GDR and QUDA_ENABLE_FABRIC_HANDLES must agree across "
                "ranks");

    CUdevice device;
    CU_CHECK(cuCtxGetDevice(&device));
    int supported = 0;
    CU_CHECK(cuDeviceGetAttribute(&supported,
                                  comm_fabric_handles_enabled() ?
                                    CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED :
                                    CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED,
                                  device));
    if (!supported)
      errorQuda(
        "Device %d does not support %s handles for CUDA VMM allocations%s", (int)device,
        comm_fabric_handles_enabled() ? "Fabric" : "POSIX file descriptor",
        comm_fabric_handles_enabled() ? "; set QUDA_ENABLE_FABRIC_HANDLES=0 to share memory with file descriptors" : "");

    printfQuda("MNNVL buffer localization: P2P=%d GDR=%d, %s handles\n", localize_p2p_bufs == QUDA_LOCALIZE_DEFAULT,
               localize_gdr_bufs == QUDA_LOCALIZE_DEFAULT,
               comm_fabric_handles_enabled() ? "Fabric" : "POSIX file descriptor");
  }

  QudaBufferLocalization comm_localize_p2p_buffers() { return localize_p2p_bufs; }

  QudaBufferLocalization comm_localize_gdr_buffers() { return localize_gdr_bufs; }

  bool comm_buffer_requires_rdma_capability(QudaBufferLocalization localization)
  {
    // MLOPart localizes allocations by default. Request RDMA capability to escape that placement.
    if (localization == QUDA_LOCALIZE_NONE) return true;
    if (localization == QUDA_LOCALIZE_DEFAULT) return false;
    errorQuda("Explicit uGPU placement is not supported for MLOPart communication buffers");
    return false;
  }

  /**
     @brief Send a payload to each peer-to-peer neighbor and receive theirs. Slot [dim][dir]
     of remote, laid out as [QUDA_MAX_DIM][2] elements of bytes each, receives the payload
     from the neighbor in direction dir.
  */
  static void comm_exchange_p2p_payload(const void *local, void *remote, size_t bytes)
  {
    char *remote_bytes = static_cast<char *>(remote);
    for (int dim = 0; dim < 4; ++dim) {
      if (comm_dim(dim) == 1) continue;
      for (int dir = 0; dir < 2; ++dir) {
        MsgHandle *sendHandle = nullptr;
        MsgHandle *receiveHandle = nullptr;
        int disp = (dir == 1) ? +1 : -1;

        // first set up receive
        if (comm_peer2peer_enabled(1 - dir, dim)) {
          receiveHandle = comm_declare_receive_relative(remote_bytes + (2 * dim + (1 - dir)) * bytes, dim, -disp, bytes);
        }
        // now send
        if (comm_peer2peer_enabled(dir, dim)) {
          sendHandle = comm_declare_send_relative(const_cast<void *>(local), dim, disp, bytes);
        }
        if (receiveHandle) comm_start(receiveHandle);
        if (sendHandle) comm_start(sendHandle);

        if (receiveHandle) comm_wait(receiveHandle);
        if (sendHandle) comm_wait(sendHandle);

        if (sendHandle) comm_free(sendHandle);
        if (receiveHandle) comm_free(receiveHandle);
      }
    }
  }

  void *comm_create_local_neighbor_memory(array_2d<void *, QUDA_MAX_DIM, 2> &remote, size_t bytes,
                                          QudaBufferLocalization localization)
  {
    // Allocate local memory handle
    CUdevice device;
    CU_CHECK(cuCtxGetDevice(&device));

    int devAttr = -1;
    CU_CHECK(cuDeviceGetAttribute(&devAttr, CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED, device));
    if (devAttr == 0) { printf("Device %d does not support the CUDA VMM APis, fabric cannot be used", (int)device); }
    const bool use_fabric = comm_fabric_handles_enabled();
    CU_CHECK(cuDeviceGetAttribute(&devAttr,
                                  use_fabric ? CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED :
                                               CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED,
                                  device));
    if (devAttr == 0) {
      printf("Device %d does not support the CUDA %s handles, they cannot be used", (int)device,
             use_fabric ? "fabric" : "file descriptor");
    }

    size_t granularity = 0;
    CUmemAllocationProp prop;
    std::memset(&prop, 0, sizeof(CUmemAllocationProp));
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.requestedHandleTypes = vmm_handle_type();
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = (int)device;
    if (comm_buffer_requires_rdma_capability(localization)) {
      CU_CHECK(cuDeviceGetAttribute(&devAttr, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, device));
      if (!devAttr) errorQuda("Device %d does not support GPUDirect RDMA for CUDA VMM allocations", device);
      prop.allocFlags.gpuDirectRDMACapable = 1;
    }
    CU_CHECK(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    // get the padded size from minimum granularity
    size_t sz_align = ((bytes + granularity - 1) / granularity) * granularity;

    // each rank creates a handle that is exchanged among all ranks
    CUmemGenericAllocationHandle this_handle = 0;
    CU_CHECK(cuMemCreate(&this_handle, sz_align, &prop, 0));

    // handles for obtained ghost pointers; slot [dim][dir] holds the neighbor in direction dir
    CUmemFabricHandle remote_handle[QUDA_MAX_DIM][2] = {};
    int remote_fd[QUDA_MAX_DIM][2] = {{-1, -1}, {-1, -1}, {-1, -1}, {-1, -1}};

    if (use_fabric) {
      CUmemFabricHandle shandle;
      CU_CHECK(cuMemExportToShareableHandle(&shandle, this_handle, CU_MEM_HANDLE_TYPE_FABRIC, 0));
      comm_exchange_p2p_payload(&shandle, remote_handle, sizeof(CUmemFabricHandle));
    } else {
      // File descriptors cannot travel over MPI. Exchange the neighbors' socket names, then pass the
      // descriptor of our allocation to each neighbor over the sockets.
      int shared_fd = -1;
      CU_CHECK(cuMemExportToShareableHandle(&shared_fd, this_handle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0));
      FdSocket sock;
      uint64_t remote_nonce[QUDA_MAX_DIM][2] = {};
      comm_exchange_p2p_payload(&sock.nonce, remote_nonce, sizeof(uint64_t));

      int expected = 0;
      for (int dim = 0; dim < 4; ++dim) {
        if (comm_dim(dim) == 1) continue;
        for (int dir = 0; dir < 2; ++dir) {
          if (!comm_peer2peer_enabled(dir, dim)) continue;
          sock.send(remote_nonce[dim][dir], shared_fd, dim, dir);
          expected++;
        }
      }
      // a descriptor sent in direction dir arrives from the neighbor in direction 1 - dir
      for (int n = 0; n < expected; ++n) {
        int dim, dir;
        int received = sock.receive(dim, dir);
        if (dim < 0 || dim >= 4 || dir < 0 || dir > 1 || remote_fd[dim][1 - dir] >= 0) {
          close(received);
          errorQuda("Unexpected file descriptor from a neighbor (dim=%d dir=%d)", dim, dir);
        }
        remote_fd[dim][1 - dir] = received;
      }
      close(shared_fd);
    }

    void *local_ptr = map_device_ptr_from_handle(this_handle, sz_align, device);

    // open the remote memory handles and set the send ghost pointers
    for (int dim = 0; dim < 4; ++dim) {
      // TODO: We maybe can force loopback comms to use the IB path here
      if (comm_dim(dim) == 1) continue;
      // even if comm_dim(2) == 2, we might not have p2p enabled in both directions, so check this
      const int num_dir
        = (comm_dim(dim) == 2 && comm_peer2peer_enabled(0, dim) && comm_peer2peer_enabled(1, dim)) ? 1 : 2;
      for (int dir = 0; dir < num_dir; dir++) {
        remote[dim][dir] = nullptr;
        if (!comm_peer2peer_enabled(dir, dim)) continue;
        CUmemGenericAllocationHandle handle = 0;
        CUresult result = use_fabric ?
          cuMemImportFromShareableHandle(&handle, &remote_handle[dim][dir], CU_MEM_HANDLE_TYPE_FABRIC) :
          cuMemImportFromShareableHandle(&handle, reinterpret_cast<void *>(uintptr_t(remote_fd[dim][dir])),
                                         CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
        if (result == CUDA_SUCCESS) {
          (void)try_map_device_ptr_from_handle(&remote[dim][dir], handle, sz_align, device);
          CU_CHECK(cuMemRelease(handle));
        }
      }
      if (num_dir == 1) remote[dim][1] = remote[dim][0];
    }
    // imports hold their own references to the memory, so the descriptors are no longer needed
    for (int dim = 0; dim < 4; ++dim)
      for (int dir = 0; dir < 2; ++dir)
        if (remote_fd[dim][dir] >= 0) close(remote_fd[dim][dir]);
    validate_neighbor_memory(remote, use_fabric ? "Fabric" : "File descriptor", true);
    CU_CHECK(cuMemRelease(this_handle));

    return local_ptr;
  }

  /**
     @brief Unmap a VMM allocation and release its reserved virtual address range.
  */
  void free_cu_ptr(void *ptr)
  {
    CUdeviceptr alloc_ptr;
    size_t sz;
    // get the original allocation from the pointer
    CU_CHECK(cuMemGetAddressRange(&alloc_ptr, &sz, (CUdeviceptr)ptr));
    // release the data
    CU_CHECK(cuMemUnmap(alloc_ptr, sz));
    CU_CHECK(cuMemAddressFree(alloc_ptr, sz));
  }

  void comm_destroy_local_neighbor_memory(void *local, array_2d<void *, QUDA_MAX_DIM, 2> &remote)
  {
    if (local) { free_cu_ptr(local); }
    for (int dim = 0; dim < 4; ++dim) {
      if (comm_dim(dim) == 1) continue;
      if (remote[dim][0]) free_cu_ptr(remote[dim][0]);
      if (remote[dim][1] && remote[dim][1] != remote[dim][0]) free_cu_ptr(remote[dim][1]);
      remote[dim][0] = nullptr;
      remote[dim][1] = nullptr;
    } // iterate over dim
  }
#endif

#if defined(MNNVL_COMMS) || defined(NVSHMEM_COMMS)
  static void validate_neighbor_memory(array_2d<void *, QUDA_MAX_DIM, 2> &remote, const char *mapping,
                                       [[maybe_unused]] bool release_invalid)
  {
    for (int dim = 0; dim < 4; ++dim) {
      if (comm_dim(dim) == 1) continue;

      int local_access[2] = {};
      int neighbor_access[2] = {};
      MsgHandle *send_handle[2] = {};
      MsgHandle *recv_handle[2] = {};

      for (int dir = 0; dir < 2; ++dir) {
        int disp = dir == 0 ? -1 : +1;
        local_access[dir] = comm_peer2peer_enabled(dir, dim) && remote[dim][dir] != nullptr;
        recv_handle[dir] = comm_declare_receive_relative(&neighbor_access[dir], dim, disp, sizeof(int));
        send_handle[dir] = comm_declare_send_relative(&local_access[dir], dim, disp, sizeof(int));
      }

      for (int dir = 0; dir < 2; ++dir) comm_start(recv_handle[dir]);
      for (int dir = 0; dir < 2; ++dir) comm_start(send_handle[dir]);
      for (int dir = 0; dir < 2; ++dir) comm_wait(recv_handle[dir]);
      for (int dir = 0; dir < 2; ++dir) comm_wait(send_handle[dir]);

      bool valid[2];
      for (int dir = 0; dir < 2; ++dir) valid[dir] = local_access[dir] && neighbor_access[dir];

#ifdef MNNVL_COMMS
      if (release_invalid) {
        if (remote[dim][0] == remote[dim][1]) {
          if (!valid[0] && !valid[1] && remote[dim][0]) free_cu_ptr(remote[dim][0]);
        } else {
          if (!valid[0] && remote[dim][0]) free_cu_ptr(remote[dim][0]);
          if (!valid[1] && remote[dim][1]) free_cu_ptr(remote[dim][1]);
        }
      }
#endif

      for (int dir = 0; dir < 2; ++dir) {
        comm_free(recv_handle[dir]);
        comm_free(send_handle[dir]);

        if (!valid[dir]) {
          if (comm_peer2peer_enabled(dir, dim)) {
            warningQuda("Disabling peer-to-peer access to rank %d in dir=%d, dim=%d because the %s remote mapping "
                        "is not bidirectional",
                        comm_neighbor_rank(dir, dim), dir, dim, mapping);
            comm_peer2peer_disable(dir, dim);
          }
          remote[dim][dir] = nullptr;
        }
      }
    }
  }
#endif

  void comm_create_neighbor_memory(array_2d<void *, QUDA_MAX_DIM, 2> &remote, void *local)
  {
    const bool use_nvshmem = comm_nvshmem_enabled();

    if (use_nvshmem) {
#ifdef NVSHMEM_COMMS
      for (int dim = 0; dim < 4; ++dim) {
        for (int dir = 0; dir < 2; ++dir) {
          remote[dim][dir] = nullptr;
          if (comm_dim(dim) > 1 && comm_peer2peer_enabled(dir, dim))
            remote[dim][dir] = nvshmem_ptr(static_cast<char *>(local), comm_neighbor_rank(dir, dim));
        }
      }
      validate_neighbor_memory(remote, "NVSHMEM", false);
      return;
#else
      errorQuda("NVSHMEM peer mapping requested in a build without NVSHMEM support");
#endif
    }

    // handles for obtained ghost pointers
    cudaIpcMemHandle_t remote_handle[QUDA_MAX_DIM][2];

    for (int dim = 0; dim < 4; ++dim) {
      if (comm_dim(dim) == 1) continue;
      for (int dir = 0; dir < 2; ++dir) {
        MsgHandle *sendHandle = nullptr;
        MsgHandle *receiveHandle = nullptr;
        int disp = (dir == 1) ? +1 : -1;

        if (comm_peer2peer_enabled(1 - dir, dim)) {
          receiveHandle = comm_declare_receive_relative(&remote_handle[dim][1 - dir], dim, -disp,
                                                        sizeof(remote_handle[dim][1 - dir]));
        }
        cudaIpcMemHandle_t local_handle;
        if (comm_peer2peer_enabled(dir, dim)) {
          CHECK_CUDA_ERROR(cudaIpcGetMemHandle(&local_handle, local));
          sendHandle = comm_declare_send_relative(&local_handle, dim, disp, sizeof(local_handle));
        }
        if (receiveHandle) comm_start(receiveHandle);
        if (sendHandle) comm_start(sendHandle);

        if (receiveHandle) comm_wait(receiveHandle);
        if (sendHandle) comm_wait(sendHandle);
        if (sendHandle) comm_free(sendHandle);
        if (receiveHandle) comm_free(receiveHandle);
      }
    }

    // Open the remote IPC handles.
    for (int dim = 0; dim < 4; ++dim) {
      if (comm_dim(dim) == 1) continue;
      // even if comm_dim(dim) == 2, we might not have p2p enabled in both directions, so check this
      const int num_dir = (!comm_dim_cstar(dim) && comm_dim(dim) == 2 && comm_peer2peer_enabled(0, dim)
                           && comm_peer2peer_enabled(1, dim)) ?
        1 :
        2;
      for (int dir = 0; dir < num_dir; dir++) {
        remote[dim][dir] = nullptr;
        if (comm_peer2peer_enabled(dir, dim)) {
          CHECK_CUDA_ERROR(
            cudaIpcOpenMemHandle(&remote[dim][dir], remote_handle[dim][dir], cudaIpcMemLazyEnablePeerAccess));
        }
      }
      if (num_dir == 1) remote[dim][1] = remote[dim][0];
    }
  }

void comm_destroy_neighbor_memory(array_2d<void *, QUDA_MAX_DIM, 2> &remote)
{
#ifdef NVSHMEM_COMMS
  if (comm_nvshmem_enabled()) return;
#endif
  for (int dim = 0; dim < 4; ++dim) {

    if (comm_dim(dim) == 1) continue;
    const int num_dir = (comm_dim(dim) == 2 && comm_peer2peer_enabled(0, dim) && comm_peer2peer_enabled(1, dim)) ? 1 : 2;

    if (comm_peer2peer_enabled(1, dim)) {
      // only close this handle if it doesn't alias the back ghost
      if (num_dir == 2 && remote[dim][1]) CHECK_CUDA_ERROR(cudaIpcCloseMemHandle(remote[dim][1]));
    }

    if (comm_peer2peer_enabled(0, dim)) {
      if (remote[dim][0]) CHECK_CUDA_ERROR(cudaIpcCloseMemHandle(remote[dim][0]));
    }
  } // iterate over dim
}

void comm_create_local_event(array_2d<qudaEvent_t, QUDA_MAX_DIM, 2> &local)
{
  for (int dim = 0; dim < 4; ++dim) {
    if (comm_dim(dim) == 1) continue;
    for (int dir = 0; dir < 2; ++dir) {
      if (comm_peer2peer_enabled(dir, dim)) {
        cudaEvent_t event;
        CHECK_CUDA_ERROR(cudaEventCreate(&event, cudaEventDisableTiming | cudaEventInterprocess));
        local[dim][dir].event = reinterpret_cast<void *>(event);
      } else {
        local[dim][dir].event = nullptr;
      }
    }
  }
}

void comm_destroy_local_event(array_2d<qudaEvent_t, QUDA_MAX_DIM, 2> &local)
{
  for (int dim = 0; dim < 4; ++dim) {
    if (comm_dim(dim) == 1) continue;
    for (int dir = 0; dir < 2; dir++) {
      cudaEvent_t &event = reinterpret_cast<cudaEvent_t &>(local[dim][dir].event);
      if (comm_peer2peer_enabled(dir, dim)) CHECK_CUDA_ERROR(cudaEventDestroy(event));
    }
  } // iterate over dim
}

void comm_create_neighbor_event(array_2d<qudaEvent_t, QUDA_MAX_DIM, 2> &remote,
                                array_2d<qudaEvent_t, QUDA_MAX_DIM, 2> &local)
{
  // handles for obtained events
  cudaIpcEventHandle_t ipcRemoteEventHandle[QUDA_MAX_DIM][2];

  for (int dim = 0; dim < 4; ++dim) {
    if (comm_dim(dim) == 1) continue;
    for (int dir = 0; dir < 2; ++dir) {
      MsgHandle *sendHandle = nullptr;
      MsgHandle *receiveHandle = nullptr;
      int disp = (dir == 1) ? +1 : -1;

      // first set up receive
      if (comm_peer2peer_enabled(1 - dir, dim)) {
        receiveHandle = comm_declare_receive_relative(&ipcRemoteEventHandle[dim][1 - dir], dim, -disp,
                                                      sizeof(ipcRemoteEventHandle[dim][1 - dir]));
      }

      cudaIpcEventHandle_t handle;

      // now send
      if (comm_peer2peer_enabled(dir, dim)) {
        cudaEvent_t event;
        CHECK_CUDA_ERROR(cudaEventCreate(&event, cudaEventDisableTiming | cudaEventInterprocess));
        local[dim][dir].event = reinterpret_cast<void *>(event);
        CHECK_CUDA_ERROR(cudaIpcGetEventHandle(&handle, event));
        sendHandle = comm_declare_send_relative(&handle, dim, disp, sizeof(handle));
      } else {
        local[dim][dir].event = nullptr;
      }

      if (receiveHandle) comm_start(receiveHandle);
      if (sendHandle) comm_start(sendHandle);

      if (receiveHandle) comm_wait(receiveHandle);
      if (sendHandle) comm_wait(sendHandle);

      if (sendHandle) comm_free(sendHandle);
      if (receiveHandle) comm_free(receiveHandle);
    }
  }

  for (int dim = 0; dim < 4; ++dim) {
    if (comm_dim(dim) == 1) continue;
    for (int dir = 0; dir < 2; ++dir) {
      if (!comm_peer2peer_enabled(dir, dim)) continue;
      cudaEvent_t event;
      CHECK_CUDA_ERROR(cudaIpcOpenEventHandle(&event, ipcRemoteEventHandle[dim][dir]));
      remote[dim][dir].event = reinterpret_cast<void *>(event);
    }
  }
}

void comm_destroy_neighbor_event(array_2d<qudaEvent_t, QUDA_MAX_DIM, 2> &remote,
                                 array_2d<qudaEvent_t, QUDA_MAX_DIM, 2> &local)
{
  for (int dim = 0; dim < 4; ++dim) {
    if (comm_dim(dim) == 1) continue;
    for (int dir = 0; dir < 2; dir++) {
      if (!comm_peer2peer_enabled(dir, dim)) continue;
      // First close our imported view of the neighbour's event (the
      // counterpart to cudaIpcOpenEventHandle in
      // comm_create_neighbor_event).  Without this, every IPC reset
      // leaks the imported handle.
      cudaEvent_t &remote_event = reinterpret_cast<cudaEvent_t &>(remote[dim][dir].event);
      if (remote_event) {
        CHECK_CUDA_ERROR(cudaEventDestroy(remote_event));
        remote[dim][dir].event = nullptr;
      }
      // Then destroy the local interprocess event we exported.
      cudaEvent_t &event = reinterpret_cast<cudaEvent_t &>(local[dim][dir].event);
      if (event) {
        CHECK_CUDA_ERROR(cudaEventDestroy(event));
        local[dim][dir].event = nullptr;
      }
    }
  } // iterate over dim
}

} // namespace quda
