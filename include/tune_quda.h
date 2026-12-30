#pragma once

#include <string>
#include <iostream>
#include <cstring>
#include <cfloat>
#include <algorithm>
#include <cstdarg>
#include <iomanip>
#include <typeinfo>
#include <map>

#include <tune_key.h>
#include <quda_internal.h>
#include <device.h>
#include <uint_to_char.h>
#include <kernel_ops_base.h>

namespace quda {

  struct TuneParam {
    dim3 block = {1, 1, 1};
    dim3 grid;
    unsigned int shared_bytes = 0;
    bool set_max_shared_bytes = false; // whether to opt in to max shared bytes per thread block
    int shared_carve_out = 0;          // what to set the shared carve out
    int resident_blocks = 0; // occupancy sweep state: target resident blocks per SM (0: first candidate of a block
                             // size); see Tunable::advanceSharedBytes.  Not stored in the tune cache.
    int4 aux = {1, 1, 1, 1};           // free parameter used as an arbitrary autotuning dimension

    std::string comment;
    float time = FLT_MAX;
    long long n_calls = 0;

    TuneParam();
    TuneParam(const TuneParam &) = default;
    TuneParam(TuneParam &&) = default;
    TuneParam &operator=(const TuneParam &) = default;
    TuneParam &operator=(TuneParam &&) = default;
  };

  std::ostream &operator<<(std::ostream &, const TuneParam &);

  /**
   * @brief Returns a reference to the tunecache map
   * @return tunecache reference
   */
  const std::map<TuneKey, TuneParam> &getTuneCache();

  /**
   * @brief Return the most recently used  TuneParam
   * @retrn Most recent TuneParam
   */
  TuneParam getLastTuneParam();

  /**
     @brief Unify all instances of the tunecache across ranks.  This
     is called after returning to a global communicator.
     @param[in] rank_list The list of ranks from whose tunecaches we
     want to merge to form the global tunecache
   */
  void joinTuneCache(const std::vector<int> &rank_list);

  /**
     @brief Return a string encoding the QUDA version
   */
  const std::string get_quda_version();

  /**
     @brief Return a string encoding the git hash
   */
  const std::string get_quda_hash();

  /**
     @brief Return the resource path (directory where QUDA read/write
     tunecache and other internal info
  */
  const std::string get_resource_path();

  class Tunable {

    friend TuneParam tuneLaunch(Tunable &, bool, QudaVerbosity);
    static inline uint64_t _flops_global = 0;
    static inline uint64_t _bytes_global = 0;

  protected:
    virtual long long flops() const { return 0; }
    virtual long long bytes() const { return 0; }

    // the minimum number of shared bytes per thread
    virtual unsigned int sharedBytesPerThread() const { return 0; }

    // the minimum number of shared bytes per thread block
    virtual unsigned int sharedBytesPerBlock(const TuneParam &) const{ return 0; }

    // override this if a specific thread count is required (e.g., if not grid size tuning)
    virtual unsigned int minThreads() const { return 1; }
    virtual bool tuneGridDim() const { return true; }
    virtual bool tuneAuxDim() const { return false; }

    virtual bool tuneSharedBytes() const;

    virtual bool advanceGridDim(TuneParam &param) const
    {
      if (tuneGridDim()) {
        const int step = gridStep();
        param.grid.x += step;
        if (param.grid.x > maxGridSize()) {
          param.grid.x = minGridSize();
          return false;
        } else {
          return true;
        }
      } else {
	return false;
      }
    }

    /**
       @brief Return the maximum block size in the x dimension
       explored by the autotuner.
     */
    virtual unsigned int maxBlockSize(const TuneParam &param) const
    {
      return device::max_threads_per_block() / (param.block.y * param.block.z);
    }

    /**
       @brief Return the maximum grid size in the x dimension explored
       by the autotuner.  This defaults to twice the number of
       processors on the GPU, since it's unlikely a large grid size
       will help (if a kernels needs more parallelism, the autotuner
       will find this through increased block size).
     */
    virtual unsigned int maxGridSize() const { return 2 * device::processor_count(); }

    /**
       @brief Return the minimum grid size in the x dimension explored
       by the autotuner.  Default is 1, but it may be desirable to
       increase this to pare down the tuning dimension size.
    */
    virtual unsigned int minGridSize() const { return 1; }

    /**
       @brief gridStep sets the step size when iterating the grid size
       in advanceGridDim.
       @return Grid step size
    */
    virtual int gridStep() const { return 1; }

    virtual int blockStep() const;
    virtual int blockMin() const;

    virtual void resetBlockDim(TuneParam &param) const {
      if (tuneGridDim()) {
        param.block.x = blockMin();
      } else { // not tuning the grid dimension so have to set a valid grid size
        const auto step = blockStep();
        const auto max_threads = maxBlockSize(param);
        const auto max_blocks = device::max_grid_size(0);

        // ensure the blockDim is large enough given the limit on gridDim
        param.block.x = (minThreads() + max_blocks - 1) / max_blocks;
        param.block.x = ((param.block.x + step - 1) / step) * step; // round up to nearest step size
        if (param.block.x > max_threads && param.block.y == 1 && param.block.z == 1)
	  errorQuda("Local lattice volume is too large for device");
      }
    }

    auto setSharedBytes(TuneParam &param) const
    {
      int nthreads = param.block.x * param.block.y * param.block.z;
      param.shared_bytes = std::max(sharedBytesPerThread() * nthreads, sharedBytesPerBlock(param));
      return param.shared_bytes;
    }

    virtual bool advanceBlockDim(TuneParam &param) const
    {
      const unsigned int max_threads = maxBlockSize(param);
      const unsigned int max_shared = maxSharedBytesPerBlock();
      bool ret;

      param.block.x += blockStep();
      setSharedBytes(param);

      if (param.block.x > max_threads || param.shared_bytes > max_shared
          || param.block.x * param.block.y * param.block.z > device::max_threads_per_block()) {
        resetBlockDim(param);
        setSharedBytes(param);
        ret = false;
      } else {
        ret = true;
      }

      if (!tuneGridDim()) param.grid.x = (minThreads() + param.block.x - 1) / param.block.x;

      return ret;
    }

    /**
     * @brief Returns the maximum dynamic shared memory per block.
     * @return The maximum dynamic shared memory to CUDA thread block
     */
    unsigned int maxDynamicSharedBytesPerBlock() const { return device::max_dynamic_shared_memory(); }

    /**
     * @brief The maximum shared memory that a CUDA thread block can
     * use in the autotuner.  This isn't necessarily the same as
     * maxDynamicSharedMemoryPerBlock since that may need explicit opt
     * in to enable.  If the kernel in question does this opt in then
     * this function can be overloaded to return
     * maxDynamicSharedBytesPerBlock.
     * @return The maximum shared bytes limit per block the autotung
     * will utilize.
     */
    virtual unsigned int maxSharedBytesPerBlock() const { return device::max_default_shared_memory(); }

    mutable int max_active_blocks = 0;

    /** static shared memory of the kernel last launched while tuning (recorded with max_active_blocks) */
    mutable int static_shared_bytes = 0;

    /**
       @brief Return the maximum number of blocks resident per SM
       @param[in] param TuneParam containing the launch parameters
    */
    virtual int maxBlocksPerMultiprocessor(const TuneParam &) const { return max_active_blocks; }

    /**
       @brief Largest ratio between successive numbers of resident blocks per SM tried when throttling the occupancy
       (see advanceSharedBytes): each level allows at most this fraction of the blocks of the previous one.  The value
       is empirical: stepping down one block at a time made the throttled candidates most of the tuning time, and 0.75
       left the tuned dslash performance unchanged (GV100, mean -0.1%) while cutting its tuning time by a third.  Occupancy tuning matters less on newer architectures than on Volta, and to a
       lesser extent Ampere.
    */
    static constexpr double occupancy_step = 0.75;

    /**
       @brief Smallest number of resident threads per SM (4 warps of 32 threads) tried when throttling the occupancy
       (see advanceSharedBytes).  Empirical: no occupancy-throttled dslash winner had fewer resident warps.  A kernel
       whose maximum occupancy is already below this has no throttled candidates, only the unthrottled launch.
    */
    static constexpr int min_resident_threads = 128;

    /**
       @brief Advance the occupancy (resident blocks per SM) of the launch by changing its shared memory and carve-out.
       Each block size is first run with only the shared memory the kernel needs and the smallest shared memory
       capacity; this launch records max_active_blocks and the static shared memory.  A kernel whose shared memory
       is tuned (tuneSharedBytes) then steps the number of resident blocks n down geometrically (occupancy_step, down
       to min_resident_threads), choosing for each n the smallest capacity that holds exactly n blocks.  The capacities
       come from sharedCapacityCarveOuts, and the sweep state is TuneParam::resident_blocks.  See the target's
       device::shared_capacity_carve_outs for how the capacity and the carve-out are determined.
       @param[in,out] param The tuning parameters, whose shared memory, carve-out and sweep state are advanced
       @return Whether the occupancy advanced without wrapping around
    */
    virtual bool advanceSharedBytes(TuneParam &param) const;

    /**
       @brief The shared memory capacities, each with the carve-out that selects it, that the occupancy sweep (see
       advanceSharedBytes) chooses from.  By default every capacity the device offers, so a launch starts from the
       largest L1.  Override to restrict them (the dslash limits the L1 on GPUs with a small L2).
       @return Pairs of (capacity in bytes, carve-out percentage), in increasing order of capacity
    */
    virtual const std::vector<std::pair<int, int>> &sharedCapacityCarveOuts() const
    {
      return device::shared_capacity_carve_outs();
    }

    virtual bool advanceAux(TuneParam &) const { return false; }

    char vol[TuneKey::volume_n];
    char aux[TuneKey::aux_n];

    /** This is the return result from kernels launched using jitify,
        and can also be used to allow user invalidation of a tuning
        configuration */
    qudaError_t launch_error;

    /**
       @brief Whether the present instance has already been tuned or not
       @return True if tuned, false if not
    */
    bool tuned() const;

  public:
    Tunable() : launch_error(QUDA_SUCCESS) { aux[0] = '\0'; }
    virtual ~Tunable() = default;
    virtual TuneKey tuneKey() const = 0;
    virtual void apply(const qudaStream_t &stream) = 0;
    virtual void preTune() { }
    virtual void postTune() { }

    /**
     * @brief Number of iterations used in the 1st phase of tuning, i.e. finding the candidates for the 2nd phase/
     *
     * @return number of iterations
     */
    virtual int candidate_iter() const { return 2; }

    /**
     * @brief Number of candidates to be identified in the 1st phase for the 2nd tuning phase
     *
     * @return number of candidates
     */
    virtual size_t num_candidates() const { return 10; }

    /**
     * @brief Parameter to control the number of iteration used in the 2nd phase of tuning, i.e. for the candidates.
     *
     * @return minimum number of iterations
     */
    virtual int min_tune_iter() const { return 3; }

    /**
     * @brief Time parameter to control the number of iteration used in the 2nd phase of tuning, i.e. for the candidates.
     * This controls that the measured time for the number of iterations is at least this long based on the time from phase 1.
     *
     * @return minimum time that should be measured
     */
    virtual float min_tune_time() const { return 1e-3; }

    virtual std::string paramString(const TuneParam &param) const;
    virtual std::string perfString(float time) const;
    virtual std::string miscString(const TuneParam &) const;

    virtual void initTuneParam(TuneParam &param) const
    {
      const unsigned int max_threads = device::max_threads_per_block_dim(0);
      const unsigned int max_blocks = device::max_grid_size(0);
      const int min_grid_size = minGridSize();
      const int min_block_size = blockMin();

      if (tuneGridDim()) {
	param.block = dim3(min_block_size,1,1);
	param.grid = dim3(min_grid_size,1,1);
      } else {
	// find the minimum valid blockDim
	param.block = dim3((minThreads()+max_blocks-1)/max_blocks, 1, 1);
	param.block.x = ((param.block.x+min_block_size-1) / min_block_size) * min_block_size; // round up to the nearest multiple of desired minimum block size
	if (param.block.x > max_threads) errorQuda("Local lattice volume is too large for device");

	param.grid = dim3((minThreads()+param.block.x-1)/param.block.x, 1, 1);
      }
      // the first candidate of the occupancy sweep: the smallest shared memory capacity (see advanceSharedBytes)
      param.shared_carve_out = sharedCapacityCarveOuts().front().second;
      param.resident_blocks = 0;
      setSharedBytes(param);
    }

    /** sets default values for when tuning is disabled */
    virtual void defaultTuneParam(TuneParam &param) const
    {
      initTuneParam(param);
      if (tuneGridDim()) param.grid.x = maxGridSize(); // don't set y and z in case derived initTuneParam has
    }

    virtual bool advanceTuneParam(TuneParam &param) const
    {
      return advanceSharedBytes(param) || advanceBlockDim(param) || advanceGridDim(param) || advanceAux(param);
    }

    /**
     * Check the launch parameters of the kernel to ensure that they are
     * valid for the current device.
     */
    void checkLaunchParam(TuneParam &tp)
    {
      if (tp.block.x * tp.block.y * tp.block.z > device::max_threads_per_block())
        errorQuda("Requested block size %dx%dx%d=%d greater than max %d", tp.block.x, tp.block.y, tp.block.z,
                  tp.block.x * tp.block.y * tp.block.z, device::max_threads_per_block());

      if (tp.block.x > device::max_threads_per_block_dim(0))
        errorQuda("Requested X-dimension block size %d greater than max %d", tp.block.x,
                  device::max_threads_per_block_dim(0));

      if (tp.block.y > device::max_threads_per_block_dim(1))
        errorQuda("Requested Y-dimension block size %d greater than max %d", tp.block.y,
                  device::max_threads_per_block_dim(1));

      if (tp.block.z > device::max_threads_per_block_dim(2))
        errorQuda("Requested Z-dimension block size %d greater than max %d", tp.block.z,
                  device::max_threads_per_block_dim(2));

      if (tp.grid.x > device::max_grid_size(0))
        errorQuda("Requested X-dimension grid size %d greater than max %d", tp.grid.x, device::max_grid_size(0));

      if (tp.grid.y > device::max_grid_size(1))
        errorQuda("Requested Y-dimension grid size %d greater than max %d", tp.grid.y, device::max_grid_size(1));

      if (tp.grid.z > device::max_grid_size(2))
        errorQuda("Requested Z-dimension grid size %d greater than max %d", tp.grid.z, device::max_grid_size(2));

      if (tuneAuxDim() && tp.aux.x == -1 && tp.aux.y == -1 && tp.aux.z == -1 && tp.aux.w == -1)
        errorQuda("aux tuning enabled but param.aux is not initialized");
    }

    /**
     * @brief self-consistency check that the shared memory is set
     * correctly (e.g., check that block size has been correctly
     * factored in when set setting shared_bytes)
     */
    template <template <typename> class Functor, typename Arg>
    void checkSharedBytes(const TuneParam &tp, const Arg &arg) const
    {
      auto tp2 = TuneParam(tp);
      auto expected = setSharedBytes(tp2);
      auto sizeOps = sharedMemSize<getKernelOps<Functor<Arg>>>(tp.block, arg);
      if (sizeOps != expected) {
        printfQuda("Functor: %s\n", typeid(Functor<Arg>).name());
        printfQuda("block: %i %i %i\n", tp.block.x, tp.block.y, tp.block.z);
        errorQuda("Shared bytes mismatch KernelOps: %u  cu: %u\n", sizeOps, expected);
      }
      if (tp.shared_bytes < expected)
        errorQuda("Shared bytes %u insufficient (expected %u)", tp.shared_bytes, expected);

      if (sharedBytesPerThread() && sharedBytesPerBlock(tp))
        errorQuda("Not supported: non-zero shared bytes per thread (%u) and per block (%u)", sharedBytesPerThread(),
                  sharedBytesPerBlock(tp));
    }

    /**
     * @brief Return the rank on which kernel tuning is performed.
     * This will default to 0, but can be globally overriden with the
     * QUDA_TUNING_RANK environment variable.
     */
    virtual int32_t getTuneRank() const;

    qudaError_t launchError() const { return launch_error; }
    qudaError_t &launchError() { return launch_error; }

    static void flops_global(uint64_t value) { _flops_global = value; }
    static uint64_t flops_global() { return _flops_global; }

    static void bytes_global(uint64_t value) { _bytes_global = value; }
    static uint64_t bytes_global() { return _bytes_global; }
  };

  /**
     @brief query if tuning is in progress
     @return tuning in progress?
  */
  bool activeTuning();

  /**
     @brief query if tuning warmup is in progress
     @return tuning warming up in progress?
  */
  bool activeTuningWarmup();

  void loadTuneCache();
  void saveTuneCache(bool error = false);

  /**
   * @brief Save profile to disk.
   */
  void saveProfile(const std::string label = "");

  /**
   * @brief Flush profile contents, setting all counts to zero.
   */
  void flushProfile();

  /**
   * @brief Launch the autotuner.  If the tunable instance has already
   * been tuned, the launch parameters will be returned immediately.
   * If not, autotuner will commence, if enabled, else default launch
   * parameters will be returned.
   * @param[in,out] tunable The instance tunable we are tuning
   * @param[in] Whether tuning is enabled (if not then just return the
   * default parameters specificed in Tunable::defaultTuneParam()
   * @param[in] verbosity What verbosity to use during tuning?
   * @return The tuned launch parameters
   */
  TuneParam tuneLaunch(Tunable &tunable, bool enabled = getTuning(), QudaVerbosity verbosity = getVerbosity());

  /**
   * @brief Post an event in the trace, recording where it was posted
   */
  void postTrace_(const char *func, const char *file, int line);

  /**
   * @brief Enable the profile kernel counting
   */
  void enableProfileCount();

  /**
   * @brief Disable the profile kernel counting
   */
  void disableProfileCount();

  /**
   * @brief Enable / disable whether are tuning a policy
   */
  void setPolicyTuning(bool);

  /**
   * @brief Query whether we are currently tuning a policy
   */
  bool policyTuning();

  /**
   * @brief Enable / disable whether we are tuning an uber kernel
   */
  void setUberTuning(bool);

  /**
   * @brief Query whether we are tuning an uber kernel
   */
  bool uberTuning();

  /**
   * @brief Helper for setting the rhs string
   */
  inline void setRHSstring(char *str, int size)
  {
    strcat(str, ",n_rhs=");
    char rhs_str[16];
    i32toa(rhs_str, size);
    strcat(str, rhs_str);
  }

} // namespace quda

#define postTrace() quda::postTrace_(__func__, quda::file_name(__FILE__), __LINE__)
