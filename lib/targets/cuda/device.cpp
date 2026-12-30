#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <cuda_occupancy.h>
#include <util_quda.h>
#include <quda_internal.h>
#include <quda_cuda_api.h>
#include <nvml.h>
#include <algorithm>
#include <dlfcn.h> // for dynamic loading of NVML library
#include "monitor.h"

static cudaDeviceProp deviceProp;
static cudaStream_t *streams;
static const int Nstream = 9;

#define CHECK_CUDA_ERROR(func)                                                                                         \
  target::cuda::set_runtime_error(func, #func, __func__, __FILE__, __STRINGIFY__(__LINE__));

#define NVML_CHECK(func)                                                                                               \
  {                                                                                                                    \
    nvmlReturn_t ret = func;                                                                                           \
    if (ret == NVML_ERROR_NOT_SUPPORTED) {                                                                             \
      warningQuda("%s not supported on this GPU\n", nvmlErrorString(ret));                                             \
    } else if (ret != NVML_SUCCESS) {                                                                                  \
      errorQuda(" NVML returns %s", nvmlErrorString(ret));                                                             \
    }                                                                                                                  \
  }

namespace quda
{

  namespace device
  {

    static bool initialized = false;

    static int device_id = -1;

    static nvmlDevice_t monitor_device_id;

    static bool nvml_initialized = false;

    static void *nvml_handle = nullptr;
    using nvmlDeviceGetTemperature_t = nvmlReturn_t (*)(nvmlDevice_t, nvmlTemperatureSensors_t, unsigned int *);
#if defined(nvmlTemperature_v1)
    using nvmlDeviceGetTemperatureV_t = nvmlReturn_t (*)(nvmlDevice_t, nvmlTemperature_t *);
#endif

    int get_driver_version()
    {
      int driver_version;
      CHECK_CUDA_ERROR(cudaDriverGetVersion(&driver_version));
      return driver_version;
    }

    int get_runtime_version()
    {
      int runtime_version;
      CHECK_CUDA_ERROR(cudaRuntimeGetVersion(&runtime_version));
      return runtime_version;
    }

    int get_nvml_driver_version()
    {
      static int nvml_driver_major_version = []() {
        constexpr int length = 80;
        char graphics_version[length];
        NVML_CHECK(nvmlSystemGetDriverVersion(graphics_version, length));
        logQuda(QUDA_DEBUG_VERBOSE, "NVML-Reported driver version = %s\n", graphics_version);
        return static_cast<int>(strtol(graphics_version, nullptr, 10));
      }();
      return nvml_driver_major_version;
    }

    void init_nvml_library()
    {
      nvml_handle = dlopen("libnvidia-ml.so", RTLD_NOW);
      if (nvml_handle != nullptr) {
        logQuda(QUDA_DEBUG_VERBOSE, "Successfully opened libnvidia-ml.so\n");
      } else {
        (void)dlerror(); // clear the error state from the previous failed load attempt
        nvml_handle = dlopen("libnvidia-ml.so.1", RTLD_NOW);
        if (nvml_handle != nullptr) {
          logQuda(QUDA_DEBUG_VERBOSE, "Successfully opened libnvidia-ml.so.1\n");
        } else {
          warningQuda("Failed to open libnvidia-ml.so or libnvidia-ml.so.1: %s", dlerror());
        }
      }
    }

    void destroy_nvml_library()
    {
      if (nvml_handle != nullptr) {
        if (dlclose(nvml_handle) != 0) warningQuda("Failed to close the NVML library: %s", dlerror());
        nvml_handle = nullptr;
      }
    }

    namespace impl
    {

      auto get_temperature_legacy()
      {
        unsigned int temp = 0;
        if (nvml_handle != nullptr) {
          static auto func_temperature = [&]() -> nvmlDeviceGetTemperature_t {
            logQuda(QUDA_DEBUG_VERBOSE, "We are trying to load 'nvmlDeviceGetTemperature'\n");
            nvmlDeviceGetTemperature_t func_temperature = nullptr;
            *(void **)(&func_temperature) = dlsym(nvml_handle, "nvmlDeviceGetTemperature");
            if (func_temperature == nullptr)
              warningQuda("Could not load 'nvmlDeviceGetTemperature': %s; temperature reporting will return 0",
                          dlerror());
            else
              logQuda(QUDA_DEBUG_VERBOSE, "Successfully loaded 'nvmlDeviceGetTemperature'\n");
            return func_temperature;
          }();

          if (func_temperature != nullptr) NVML_CHECK(func_temperature(monitor_device_id, NVML_TEMPERATURE_GPU, &temp));
        }
        return temp;
      }

      auto get_temperature_v()
      {
        if (get_nvml_driver_version() < 580) {
          static bool legacy_path_printed = false;
          if (!legacy_path_printed) {
            logQuda(QUDA_DEBUG_VERBOSE,
                    "Since the NVML driver version < 580, we are taking the nvmlDeviceGetTemperature path\n");
            legacy_path_printed = true;
          }
          return get_temperature_legacy();
        }

        static bool versioned_path_printed = false;
        if (!versioned_path_printed) {
          logQuda(
            QUDA_DEBUG_VERBOSE,
            "Since the NVML driver version >= 580, we are attempting to take the nvmlDeviceGetTemperatureV path\n");
          versioned_path_printed = true;
        }

#if defined(nvmlTemperature_v1)
        static auto func_temperature_v = [&]() -> nvmlDeviceGetTemperatureV_t {
          logQuda(QUDA_DEBUG_VERBOSE,
                  "'nvmlTemperature_v1' was defined at compile time; attempting to load 'nvmlDeviceGetTemperatureV'\n");
          nvmlDeviceGetTemperatureV_t func_temperature_v = nullptr;
          *(void **)(&func_temperature_v) = dlsym(nvml_handle, "nvmlDeviceGetTemperatureV");
          if (func_temperature_v == nullptr) {
            logQuda(QUDA_DEBUG_VERBOSE,
                    "We cannot load 'nvmlDeviceGetTemperatureV' from the driver library with error '%s'\n", dlerror());
            logQuda(QUDA_DEBUG_VERBOSE, "We are now falling back to the nvmlDeviceGetTemperature path.\n");
          } else {
            logQuda(QUDA_DEBUG_VERBOSE, "We successfully loaded 'nvmlDeviceGetTemperatureV' from the driver library.\n");
          }
          return func_temperature_v;
        }();

        if (func_temperature_v == nullptr) return get_temperature_legacy();

        nvmlTemperature_t temperature;
        temperature.version = nvmlTemperature_v1;
        temperature.sensorType = NVML_TEMPERATURE_GPU;
        if (nvml_handle != nullptr) NVML_CHECK(func_temperature_v(monitor_device_id, &temperature));
        return static_cast<unsigned int>(temperature.temperature);
#else
        static bool fallback_printed = false;
        if (!fallback_printed) {
          logQuda(QUDA_DEBUG_VERBOSE,
                  "'nvmlTemperature_v1' was not defined at compile time, falling back to nvmlDeviceGetTemperature.\n");
          fallback_printed = true;
        }
        return get_temperature_legacy();
#endif
      }

    } // namespace impl

    void init(int dev)
    {
      if (initialized) return;
      initialized = true;

      printfQuda("CUDA Driver version = %d\n", get_driver_version());
      printfQuda("CUDA Runtime version = %d\n", get_runtime_version());

#ifdef QUDA_LARGE_KERNEL_ARG
      if (get_driver_version() < 12010) errorQuda("Large kernel arguments not supported on pre CUDA 12.1 driver");
#endif

      NVML_CHECK(nvmlInit());
      nvml_initialized = true;
      printfQuda("NVML-Reported driver major version = %d\n", get_nvml_driver_version());
      init_nvml_library();

      for (int i = 0; i < get_device_count(); i++) {
        CHECK_CUDA_ERROR(cudaGetDeviceProperties(&deviceProp, i));
        logQuda(QUDA_SUMMARIZE, "Found device %d: %s\n", i, deviceProp.name);
      }

      CHECK_CUDA_ERROR(cudaGetDeviceProperties(&deviceProp, dev));
      if (deviceProp.major < 1) errorQuda("Device %d does not support CUDA", dev);

      // Check GPU and QUDA build compatibiliy
      // 4 cases:
      // a) QUDA and GPU match: great
      // b) QUDA built for higher compute capability: error
      // c) QUDA built for lower major compute capability: warn if QUDA_ALLOW_JIT, else error
      // d) QUDA built for same major compute capability but lower minor: warn

      const int my_major = __COMPUTE_CAPABILITY__ / 100;
      const int my_minor = (__COMPUTE_CAPABILITY__ - my_major * 100) / 10;
      // b) QUDA was compiled for a higher compute capability
      if (deviceProp.major * 100 + deviceProp.minor * 10 < __COMPUTE_CAPABILITY__)
        errorQuda("** Running on a device with compute capability %i.%i but QUDA was compiled for %i.%i. ** \n --- "
                  "Please set the correct QUDA_GPU_ARCH when running cmake.\n",
                  deviceProp.major, deviceProp.minor, my_major, my_minor);

      // c) QUDA was compiled for a lower compute capability
      if (deviceProp.major < my_major) {
        char *allow_jit_env = getenv("QUDA_ALLOW_JIT");
        if (allow_jit_env && strcmp(allow_jit_env, "1") == 0) {
          if (getVerbosity() > QUDA_SILENT)
            warningQuda("** Running on a device with compute capability %i.%i but QUDA was compiled for %i.%i. **\n -- "
                        "Jitting the PTX since QUDA_ALLOW_JIT=1 was set. Note that this will take some time.\n",
                        deviceProp.major, deviceProp.minor, my_major, my_minor);
        } else {
          errorQuda("** Running on a device with compute capability %i.%i but QUDA was compiled for %i.%i. **\n --- "
                    "Please set the correct QUDA_GPU_ARCH when running cmake.\n If you want the PTX to be jitted for "
                    "your current GPU arch please set the enviroment variable QUDA_ALLOW_JIT=1.",
                    deviceProp.major, deviceProp.minor, my_major, my_minor);
        }
      }
      // d) QUDA built for same major compute capability but lower minor
      if (deviceProp.major == my_major and deviceProp.minor > my_minor) {
        warningQuda(
          "** Running on a device with compute capability %i.%i but QUDA was compiled for %i.%i. **\n -- This might "
          "result in a lower performance. Please consider adjusting QUDA_GPU_ARCH when running cmake.\n",
          deviceProp.major, deviceProp.minor, my_major, my_minor);
      }

      if (!deviceProp.unifiedAddressing) errorQuda("Device %d does not support unified addressing", dev);

      logQuda(QUDA_SUMMARIZE, "Using device %d: %s\n", dev, deviceProp.name);
#ifndef USE_QDPJIT
      CHECK_CUDA_ERROR(cudaSetDevice(dev));
#endif

      CHECK_CUDA_ERROR(cudaDeviceSetCacheConfig(cudaFuncCachePreferL1));
      //cudaDeviceSetSharedMemConfig(cudaSharedMemBankSizeEightByte);
      // cudaGetDeviceProperties(&deviceProp, dev);

      device_id = dev;

      char pciBusId[13];
      CHECK_CUDA_ERROR(cudaDeviceGetPCIBusId(pciBusId, 13, device_id));
      NVML_CHECK(nvmlDeviceGetHandleByPciBusId(pciBusId, &monitor_device_id));
      char name[NVML_DEVICE_NAME_BUFFER_SIZE];
      NVML_CHECK(nvmlDeviceGetName(monitor_device_id, name, NVML_DEVICE_NAME_BUFFER_SIZE));

      if (monitor::is_enabled())
        printf("Initializing monitoring on device %d with pciBusId %s: %s\n", device_id, pciBusId, name);
      monitor::init();
    }

    void init_thread()
    {
      if (device_id == -1) errorQuda("No CUDA device has been initialized for this process");
      CHECK_CUDA_ERROR(cudaSetDevice(device_id));
    }

    auto get_power()
    {
      unsigned int power = 0;
      NVML_CHECK(nvmlDeviceGetPowerUsage(monitor_device_id, &power));
      return 1e-3 * power;
    }

    auto get_clock()
    {
      // other clocks available NVML_CLOCK_MEM and NVML_CLOCK_GRAPHICS
      unsigned int clock = 0;
      NVML_CHECK(nvmlDeviceGetClockInfo(monitor_device_id, NVML_CLOCK_SM, &clock));
      return clock;
    }

    auto get_temperature()
    {
      if (nvml_handle == nullptr) {
        static bool missing_nvml_printed = false;
        if (!missing_nvml_printed) {
          warningQuda("We could not dynamically load NVML, so we cannot query the temperature, returning 0.\n");
          missing_nvml_printed = true;
        }
        return 0u;
      } else {
        return impl::get_temperature_v();
      }
    }

    state_t get_state()
    {
      state_t state;
      state.time = std::chrono::high_resolution_clock::now();
      state.power = get_power();
      state.clock = get_clock();
      state.temp = get_temperature();
      return state;
    }

    int get_device_count()
    {
      static int device_count = 0;
      if (device_count == 0) {
        CHECK_CUDA_ERROR(cudaGetDeviceCount(&device_count));
        if (device_count == 0) errorQuda("No CUDA devices found");
      }
      return device_count;
    }

    void get_visible_devices_string(char device_list_string[128])
    {
      char *device_order_env = getenv("CUDA_VISIBLE_DEVICES");

      if (device_order_env) {
        std::stringstream device_list_raw(device_order_env); // raw input
        std::stringstream device_list;                       // formatted (no commas)

        int device;
        while (device_list_raw >> device) {
          // check this is a valid policy choice
          if (device < 0) { errorQuda("Invalid CUDA_VISIBLE_DEVICES ordinal %d", device); }

          device_list << device;
          if (device_list_raw.peek() == ',') device_list_raw.ignore();
        }
        snprintf(device_list_string, 128, "%s", device_list.str().c_str());
      }
    }

    void print_device_properties()
    {
      for (int device = 0; device < get_device_count(); device++) {

        // cudaDeviceProp deviceProp;
        CHECK_CUDA_ERROR(cudaGetDeviceProperties(&deviceProp, device));
        printfQuda("%d - name:                    %s\n", device, deviceProp.name);
        printfQuda("%d - totalGlobalMem:          %lu bytes ( %.2f Gbytes)\n", device, deviceProp.totalGlobalMem,
                   deviceProp.totalGlobalMem / (float)(1024 * 1024 * 1024));
        printfQuda("%d - sharedMemPerBlock:       %lu bytes ( %.2f Kbytes)\n", device, deviceProp.sharedMemPerBlock,
                   deviceProp.sharedMemPerBlock / (float)1024);
        printfQuda("%d - regsPerBlock:            %d\n", device, deviceProp.regsPerBlock);
        printfQuda("%d - warpSize:                %d\n", device, deviceProp.warpSize);
        printfQuda("%d - memPitch:                %lu\n", device, deviceProp.memPitch);
        printfQuda("%d - maxThreadsPerBlock:      %d\n", device, deviceProp.maxThreadsPerBlock);
        printfQuda("%d - maxThreadsDim[0]:        %d\n", device, deviceProp.maxThreadsDim[0]);
        printfQuda("%d - maxThreadsDim[1]:        %d\n", device, deviceProp.maxThreadsDim[1]);
        printfQuda("%d - maxThreadsDim[2]:        %d\n", device, deviceProp.maxThreadsDim[2]);
        printfQuda("%d - maxGridSize[0]:          %d\n", device, deviceProp.maxGridSize[0]);
        printfQuda("%d - maxGridSize[1]:          %d\n", device, deviceProp.maxGridSize[1]);
        printfQuda("%d - maxGridSize[2]:          %d\n", device, deviceProp.maxGridSize[2]);
        printfQuda("%d - totalConstMem:           %lu bytes ( %.2f Kbytes)\n", device, deviceProp.totalConstMem,
                   deviceProp.totalConstMem / (float)1024);
        printfQuda("%d - compute capability:      %d.%d\n", device, deviceProp.major, deviceProp.minor);
        printfQuda("%d - multiProcessorCount      %d\n", device, deviceProp.multiProcessorCount);
#if CUDA_VERSION <= 12090
        printfQuda("%d - kernelExecTimeoutEnabled %s\n", device,
                   (deviceProp.kernelExecTimeoutEnabled ? "true" : "false"));
#endif
        printfQuda("%d - integrated               %s\n", device, (deviceProp.integrated ? "true" : "false"));
        printfQuda("%d - canMapHostMemory         %s\n", device, (deviceProp.canMapHostMemory ? "true" : "false"));
        int deviceComputeMode;
        CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&deviceComputeMode, cudaDevAttrComputeMode, device));
        switch (deviceComputeMode) {
        case 0: printfQuda("%d - computeMode              0: cudaComputeModeDefault\n", device); break;
        case 1: printfQuda("%d - computeMode              1: cudaComputeModeExclusive\n", device); break;
        case 2: printfQuda("%d - computeMode              2: cudaComputeModeProhibited\n", device); break;
        case 3: printfQuda("%d - computeMode              3: cudaComputeModeExclusiveProcess\n", device); break;
        default: errorQuda("Unknown deviceProp.computeMode.");
        }

        printfQuda("%d - surfaceAlignment         %lu\n", device, deviceProp.surfaceAlignment);
        printfQuda("%d - concurrentKernels        %s\n", device, (deviceProp.concurrentKernels ? "true" : "false"));
        printfQuda("%d - ECCEnabled               %s\n", device, (deviceProp.ECCEnabled ? "true" : "false"));
        printfQuda("%d - pciBusID                 %d\n", device, deviceProp.pciBusID);
        printfQuda("%d - pciDeviceID              %d\n", device, deviceProp.pciDeviceID);
        printfQuda("%d - pciDomainID              %d\n", device, deviceProp.pciDomainID);
        printfQuda("%d - tccDriver                %s\n", device, (deviceProp.tccDriver ? "true" : "false"));
        switch (deviceProp.asyncEngineCount) {
        case 0: printfQuda("%d - asyncEngineCount         1: host -> device only\n", device); break;
        case 1: printfQuda("%d - asyncEngineCount         2: host <-> device\n", device); break;
        case 2: printfQuda("%d - asyncEngineCount         0: not supported\n", device); break;
        default: errorQuda("Unknown deviceProp.asyncEngineCount.");
        }
        printfQuda("%d - unifiedAddressing        %s\n", device, (deviceProp.unifiedAddressing ? "true" : "false"));
#if CUDA_VERSION <= 12090
        printfQuda("%d - memoryClockRate          %d kilohertz\n", device, deviceProp.memoryClockRate);
#endif
        printfQuda("%d - memoryBusWidth           %d bits\n", device, deviceProp.memoryBusWidth);
        printfQuda("%d - l2CacheSize              %d bytes\n", device, deviceProp.l2CacheSize);
        printfQuda("%d - maxThreadsPerMultiProcessor          %d\n\n", device, deviceProp.maxThreadsPerMultiProcessor);
      }
    }

    void create_context()
    {
      streams = new cudaStream_t[Nstream];

      int greatestPriority;
      int leastPriority;
      CHECK_CUDA_ERROR(cudaDeviceGetStreamPriorityRange(&leastPriority, &greatestPriority));
      for (int i=0; i<Nstream-1; i++) {
        CHECK_CUDA_ERROR(cudaStreamCreateWithPriority(&streams[i], cudaStreamDefault, greatestPriority));
      }
      CHECK_CUDA_ERROR(cudaStreamCreateWithPriority(&streams[Nstream - 1], cudaStreamDefault, leastPriority));
    }

    void destroy()
    {
      if (streams) {
        for (int i = 0; i < Nstream; i++) CHECK_CUDA_ERROR(cudaStreamDestroy(streams[i]));
        delete []streams;
        streams = nullptr;
      }

      monitor::destroy();

      destroy_nvml_library();
      if (nvml_initialized) {
        NVML_CHECK(nvmlShutdown());
        nvml_initialized = false;
      }

      char *device_reset_env = getenv("QUDA_DEVICE_RESET");
      if (device_reset_env && strcmp(device_reset_env, "1") == 0) {
        // end this CUDA context
        CHECK_CUDA_ERROR(cudaDeviceReset());
      }
    }

    qudaStream_t get_stream(unsigned int i)
    {
      if (i >= Nstream) errorQuda("Invalid stream index %u", i);
      qudaStream_t stream;
      stream.idx = i;
      return stream;
      // return qudaStream_t(i);
      // return streams[i];
    }

    qudaStream_t get_default_stream()
    {
      qudaStream_t stream;
      stream.idx = Nstream - 1;
      return stream;
      // return qudaStream_t(Nstream - 1);
      // return streams[Nstream - 1];
    }

    unsigned int get_default_stream_idx() { return Nstream - 1; }

    bool managed_memory_supported()
    {
      // managed memory is supported on Pascal and up
      return deviceProp.major >= 6;
    }

    bool shared_memory_atomic_supported()
    {
      // shared memory atomics are supported on Maxwell and up
      return deviceProp.major >= 5;
    }

    size_t max_default_shared_memory() { return deviceProp.sharedMemPerBlock; }

    size_t max_dynamic_shared_memory()
    {
      static int max_shared_bytes = 0;
      if (!max_shared_bytes)
        CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&max_shared_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, comm_gpuid()));
      // If the user has set QUDA_MAX_SHARED_MEMORY at cmake time, cap the runtime-queried value.
      // This ensures that cuKernelSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES, ...) never records
      // a value larger than the override into APIC traces (or actually requests more than the
      // user-specified limit), making traces portable across chip families with different smem caps.
      // Note: qudaLaunchKernel already subtracts static shared memory from this value before
      // passing it to cuKernelSetAttribute, so the total (static + dynamic) stays within the limit.
#if defined(QUDA_MAX_SHARED_MEMORY_OVERRIDE) && QUDA_MAX_SHARED_MEMORY_OVERRIDE > 0
      return std::min(max_shared_bytes, static_cast<int>(QUDA_MAX_SHARED_MEMORY_OVERRIDE));
#else
      return max_shared_bytes;
#endif
    }

    size_t reserved_shared_memory_per_block() { return deviceProp.reservedSharedMemPerBlock; }

    size_t shared_memory_allocation_granularity()
    {
      static int granularity = 0;
      if (!granularity) {
        cudaOccDeviceProp prop(deviceProp);
        if (cudaOccSMemAllocationGranularity(&granularity, &prop) != CUDA_OCC_SUCCESS) granularity = 256;
      }
      return granularity;
    }

    const std::vector<std::pair<int, int>> &shared_capacity_carve_outs(bool limit_l1_on_small_l2)
    {
      // The shared memory capacities come from the occupancy calculator (cuda_occupancy.h), which maps a carve-out
      // percentage p to p x sharedMemPerMultiprocessor / 100 rounded up to the next capacity of the architecture.
      // The driver agrees on the capacities but switches to the next one up at a lower percentage near the top of
      // each band (measured with tools/smem_probe.cu on sm_80 and sm_103), never at a higher one, so for each
      // capacity the first percentage the calculator maps to it is used: it lies in the driver's band too.  The
      // smallest capacity uses 0.  If the calculator does not know the architecture, the single capacity is the
      // largest (carve-out 100).
      //
      // With limit_l1_on_small_l2 and an L2 smaller than min_l2_for_full_l1 the single capacity is the largest, so
      // the L1 is not maximised: on GV100 (6 MB L2) a larger L1 at the same occupancy made the dslash up to 4% slower.
      // Loads that hit in a large L1 no longer refresh their lines in the L2, so lines shared between SMs are evicted
      // from the small L2 and re-read from DRAM (asqtad half, nsrc 8: L2 hit rate 65% -> 48%, DRAM reads +9% at
      // 128 KiB vs 32 KiB L1).  16 MB includes A30 (24 MB) and excludes sm_70, sm_75 and sm_86 parts (4-6 MB).  This
      // was measured for the dslash only, so it is opt-in: other kernels keep the full table and the largest L1.
      constexpr size_t min_l2_for_full_l1 = 16 * 1024 * 1024;
      static std::vector<std::pair<int, int>> table;
      static std::vector<std::pair<int, int>> largest; // the largest capacity alone
      static bool init = false;
      if (!init) {
        cudaOccDeviceProp prop(deviceProp);
        for (int p = 0; p <= 100; p++) {
          size_t size = static_cast<size_t>(p) * deviceProp.sharedMemPerMultiprocessor / 100;
          if (cudaOccAlignUpShmemSizeVoltaPlus(&size, &prop) != CUDA_OCC_SUCCESS) {
            table.clear();
            break;
          }
          if (size > 0 && (table.empty() || static_cast<int>(size) > table.back().first))
            table.push_back({static_cast<int>(size), p});
        }
        if (!table.empty()) table.front().second = 0;
        if (table.empty()) table.push_back({static_cast<int>(deviceProp.sharedMemPerMultiprocessor), 100});
        largest = {{table.back().first, 100}};
        init = true;
      }
      return limit_l1_on_small_l2 && static_cast<size_t>(deviceProp.l2CacheSize) < min_l2_for_full_l1 ? largest : table;
    }

    unsigned int max_threads_per_block() { return deviceProp.maxThreadsPerBlock; }

    unsigned int max_threads_per_processor() { return deviceProp.maxThreadsPerMultiProcessor; }

    unsigned int max_threads_per_block_dim(int i) { return deviceProp.maxThreadsDim[i]; }

    unsigned int max_grid_size(int i) { return deviceProp.maxGridSize[i]; }

    unsigned int processor_count() { return deviceProp.multiProcessorCount; }

    unsigned int max_blocks_per_processor()
    {
      static int max_blocks_per_sm = 0;
      if (!max_blocks_per_sm)
        CHECK_CUDA_ERROR(cudaDeviceGetAttribute(&max_blocks_per_sm, cudaDevAttrMaxBlocksPerMultiprocessor, comm_gpuid()));
      return max_blocks_per_sm;
    }

    bool shared_carve_out_supported() { return true; }

    namespace profile
    {

      void start() { cudaProfilerStart(); }

      void stop() { cudaProfilerStop(); }

    } // namespace profile

  } // namespace device

  namespace target
  {

    namespace cuda
    {

      cudaStream_t get_stream(const qudaStream_t &stream) { return streams[stream.idx]; }

    } // namespace cuda

  } // namespace target

} // namespace quda
