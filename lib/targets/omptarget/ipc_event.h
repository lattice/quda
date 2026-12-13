#pragma once

#include <quda_api.h>

namespace quda
{

  namespace ze_ipc
  {
    struct event;
  }

  namespace target::omptarget
  {

    /**
       @brief Wrap a Level Zero IPC event in a qudaEvent_t, so that qudaEventRecord, qudaEventQuery,
       qudaEventSynchronize and qudaStreamWaitEvent act on it
       @param[in] e IPC event, or nullptr
       @return The wrapped event, with a null event pointer for nullptr
     */
    qudaEvent_t ipc_event_wrap(ze_ipc::event *e);

    /**
       @brief Release the wrapper made by ipc_event_wrap
       @param[in,out] event Wrapped event, set to null on return
       @return The IPC event, or nullptr
     */
    ze_ipc::event *ipc_event_unwrap(qudaEvent_t &event);

  } // namespace target::omptarget

} // namespace quda
