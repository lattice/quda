#include <comm_quda.h>
#include <quda_api.h>
#include <util_quda.h>

#ifdef QUDA_LEVEL_ZERO_IPC
#include <algorithm>
#include <cstring>
#include <omp.h>
#include <ze_ipc.h>
#include "ipc_event.h"
#endif

namespace quda
{

#ifdef QUDA_LEVEL_ZERO_IPC

  namespace
  {
    int bound_device = -1;     // OpenMP device whose Level Zero handles ze_ipc holds
    bool level_zero_ok = true; // false once libomptarget turned out not to run on Level Zero

    /**
       Pass the Level Zero handles behind OpenMP device dev to ze_ipc, unless they are there already.  QUDA sets up
       peer-to-peer before it makes its device the default device, hence the explicit device.
       @return Whether libomptarget runs on Level Zero, so that ze_ipc is usable
     */
    bool ze_ipc_bind(int dev)
    {
      if (dev == bound_device) return true;
      if (!level_zero_ok) return false;

      omp_interop_t obj = omp_interop_none;
#pragma omp interop init(prefer_type("level_zero"), target : obj) device(dev)
      int err = 0;
      const char *runtime = omp_get_interop_str(obj, omp_ipr_fr_name, &err);
      if (!runtime || std::strcmp(runtime, "level_zero") != 0) {
        warningQuda("OpenMP device %d runs on %s, not Level Zero; peer-to-peer communication is unavailable", dev,
                    runtime ? runtime : "an unknown runtime");
        level_zero_ok = false;
      } else {
        auto driver = static_cast<ze_driver_handle_t>(omp_get_interop_ptr(obj, omp_ipr_platform, &err));
        ze_ipc::runtime_handles handles;
        handles.context = static_cast<ze_context_handle_t>(omp_get_interop_ptr(obj, omp_ipr_device_context, &err));
        handles.device = static_cast<ze_device_handle_t>(omp_get_interop_ptr(obj, omp_ipr_device, &err));
        // libomptarget numbers the root devices of the driver in zeDeviceGet order (each PVC tile with
        // ZE_FLAT_DEVICE_HIERARCHY=FLAT).
        uint32_t count = 0;
        if (zeDeviceGet(driver, &count, nullptr) == ZE_RESULT_SUCCESS) {
          handles.devices.resize(count);
          if (zeDeviceGet(driver, &count, handles.devices.data()) != ZE_RESULT_SUCCESS) count = 0;
        }
        if (dev >= static_cast<int>(count) || handles.devices[dev] != handles.device) {
          warningQuda("OpenMP device numbers do not follow zeDeviceGet order (LIBOMPTARGET_DEVICES other than DEVICE, "
                      "or ZE_FLAT_DEVICE_HIERARCHY other than FLAT); peer-to-peer access between different devices "
                      "is disabled");
          handles.devices.assign(std::max(dev + 1, static_cast<int>(count)), nullptr);
          handles.devices[dev] = handles.device;
        }
        ze_ipc::init(handles);
        bound_device = dev;
      }
      if (obj != omp_interop_none) {
#pragma omp interop destroy(obj)
      }
      return level_zero_ok;
    }

    /**
       Rebind to the device that kernels run on, in case it is not the one peer-to-peer setup was checked for
       (initQuda with an explicit device).  Level Zero is only touched with peer-to-peer enabled.
     */
    void ze_ipc_bind_current()
    {
      if (comm_peer2peer_enabled_global()) ze_ipc_bind(omp_get_default_device());
    }
  } // namespace

  bool comm_peer2peer_possible(int local_gpuid, int neighbor_gpuid)
  {
    return ze_ipc_bind(local_gpuid) && ze_ipc::peer_possible(local_gpuid, neighbor_gpuid);
  }

  int comm_peer2peer_performance(int local_gpuid, int neighbor_gpuid)
  {
    return ze_ipc_bind(local_gpuid) ? ze_ipc::peer_performance(local_gpuid, neighbor_gpuid) : 0;
  }

  void comm_create_neighbor_memory(array_2d<void *, QUDA_MAX_DIM, 2> &remote, void *local)
  {
    ze_ipc_bind_current();
    ze_ipc::create_neighbor_memory(remote, local);
  }

  void comm_destroy_neighbor_memory(array_2d<void *, QUDA_MAX_DIM, 2> &remote)
  {
    ze_ipc::destroy_neighbor_memory(remote);
  }

  void comm_create_neighbor_event(array_2d<qudaEvent_t, QUDA_MAX_DIM, 2> &remote,
                                  array_2d<qudaEvent_t, QUDA_MAX_DIM, 2> &local)
  {
    ze_ipc_bind_current();
    // All work runs synchronously here, so the MPI message that announces a write already follows its completion,
    // and a remote event that cannot be opened may be left out.
    array_2d<ze_ipc::event *, QUDA_MAX_DIM, 2> remote_ipc = {}, local_ipc = {};
    ze_ipc::create_neighbor_event(remote_ipc, local_ipc, true);
    for (int dim = 0; dim < QUDA_MAX_DIM; ++dim) {
      for (int dir = 0; dir < 2; ++dir) {
        remote[dim][dir] = target::omptarget::ipc_event_wrap(remote_ipc[dim][dir]);
        local[dim][dir] = target::omptarget::ipc_event_wrap(local_ipc[dim][dir]);
      }
    }
  }

  void comm_destroy_neighbor_event(array_2d<qudaEvent_t, QUDA_MAX_DIM, 2> &remote,
                                   array_2d<qudaEvent_t, QUDA_MAX_DIM, 2> &local)
  {
    array_2d<ze_ipc::event *, QUDA_MAX_DIM, 2> remote_ipc = {}, local_ipc = {};
    for (int dim = 0; dim < QUDA_MAX_DIM; ++dim) {
      for (int dir = 0; dir < 2; ++dir) {
        remote_ipc[dim][dir] = target::omptarget::ipc_event_unwrap(remote[dim][dir]);
        local_ipc[dim][dir] = target::omptarget::ipc_event_unwrap(local[dim][dir]);
      }
    }
    ze_ipc::destroy_neighbor_event(remote_ipc, local_ipc);
  }

#else

  bool comm_peer2peer_possible(int, int) { return false; }

  int comm_peer2peer_performance(int, int) { return 0; }

  void comm_create_neighbor_memory(array_2d<void *, QUDA_MAX_DIM, 2> &remote, void *)
  {
    remote = {};
    for (int dim = 0; dim < 4; ++dim)
      for (int dir = 0; dir < 2; ++dir)
        if (comm_dim(dim) > 1 && comm_peer2peer_enabled(dir, dim))
          errorQuda("Peer-to-peer communication on the OpenMP target needs QUDA_LEVEL_ZERO_IPC=ON; set "
                    "QUDA_ENABLE_P2P=0");
  }

  void comm_destroy_neighbor_memory(array_2d<void *, QUDA_MAX_DIM, 2> &) { }

  void comm_create_neighbor_event(array_2d<qudaEvent_t, QUDA_MAX_DIM, 2> &remote,
                                  array_2d<qudaEvent_t, QUDA_MAX_DIM, 2> &local)
  {
    remote = {};
    local = {};
  }

  void comm_destroy_neighbor_event(array_2d<qudaEvent_t, QUDA_MAX_DIM, 2> &, array_2d<qudaEvent_t, QUDA_MAX_DIM, 2> &)
  {
  }

#endif

} // namespace quda
