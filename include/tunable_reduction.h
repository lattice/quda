#pragma once

#include <tunable_kernel.h>
#include <lattice_field.h>
#include <register_traits.h>
#include <reduction_kernel.h>
#include <reduction_kernel_host.h>
#include <rfa_traits.h>

namespace quda
{

  /**
     @brief This derived tunable class is for reduction kernels, and
     partners the Reduction2D kernel.  The x threads will
     typically correspond to the checkerboarded volume.  Each thread
     block is two dimensional, with the y dimension typically equal to
     two and is the parity dimension.
   */
  class TunableReduction2D : public TunableKernel
  {
  protected:
    static constexpr bool grid_stride = true;

    /**
       Number of items being reduced in x dimension: used as a heuristic for setting tuning parameters
    */
    const size_t n_items;

    /**
       Number of threads in y thread block
     */
    const unsigned int block_size_y;

    /**
       @brief Reduction kernels require grid-size tuning, so enable this, and
       we mark as final to prevent a derived class from accidentally
       switching it off.
    */
    bool tuneGridDim() const final { return grid_stride; }

    /**
       @brief Reductions are not throttled: their shared memory holds the block reduction, and no reduction gained from
       a lower occupancy (B300, CG solvers), so the occupancy sweep only costs tuning time.  They run with the smallest
       shared memory capacity, so the largest L1.
    */
    bool tuneSharedBytes() const override { return false; }

    unsigned int minGridSize() const override { return std::max(maxGridSize() / 32, 1u); }

    unsigned int maxGridSize() const override
    {
      return std::min((n_items + device::warp_size() - 1) / device::warp_size(),
                      static_cast<uint64_t>(TunableKernel::maxGridSize()));
    }

    int gridStep() const override { return minGridSize(); }

    /**
       @brief The maximum block size in the x dimension is the total number
       of threads divided by the size of the y dimension.  Since
       parity is local to the thread block in the y dimension, half
       the max threads in the x dimension.
       @return Maximum block size
     */
    unsigned int maxBlockSize(const TuneParam &) const override { return device::max_block_size(); }

    template <typename T, typename U> void copy(T &out, const U &in)
    {
      using out_t = typename T::value_type;
      using in_t = typename U::value_type;

      // copy back result element by element and convert if necessary to host reduce type
      // unit size here may differ from system_atomic_t size, e.g., if doing double-double
      const int n_element_in = in.size() * sizeof(in_t) / sizeof(get_scalar_t<in_t>);
      const int n_element_out = out.size() * sizeof(out_t) / sizeof(get_scalar_t<out_t>);
      if (n_element_in != n_element_out)
        errorQuda("output elements %d does not match input %d", n_element_out, n_element_in);
      for (auto i = 0; i < n_element_in; i++)
        reinterpret_cast<get_scalar_t<out_t> *>(&out[0])[i]
          = static_cast<get_scalar_t<out_t>>(reinterpret_cast<const get_scalar_t<in_t> *>(&in[0])[i]);
    }

    /**
       @brief Launch reduction kernel on the device performing the
       reduction defined in the functor.  After the local computation
       has completed, the comm_reduce function that is defined in the
       functor class will be used to perform the inter-comm reduction.
       @tparam Functor The functor that defined the reduction operation
       @param[out] result The reduction result is copied here
       @param[in] tp The launch parameters
       @param[in] stream The stream on which we the reduction is being done
       @param[in] arg Kernel argument struct
     */
    template <template <typename> class Functor, typename T, typename Arg>
    void launch_device(T &result, const TuneParam &tp, const qudaStream_t &stream, Arg &arg)
    {
      if (tp.block.x * tp.block.y < static_cast<unsigned>(device::warp_size()))
        errorQuda("Reduction kernels must use at least a warp of threads per block (%u %u < %u)", tp.block.x,
                  tp.block.y, device::warp_size());
      if (arg.threads.y != block_size_y)
        errorQuda("Unexected y threads: received %d, expected %d", arg.threads.y, block_size_y);
      // Upload this TU's RFA bin table if needed. Unlike a bare ReduceArg<T>
      // construction (whose ctor is a template shared by every TU that
      // instantiates the same T, and so is vulnerable to the compiler/linker
      // folding all those "identical" ctors into a single copy taken from
      // just one TU -- silently leaving every other TU's private
      // bin_device_buffer uninitialized), this instantiation of
      // launch_device is keyed on the call-site-specific Functor/Arg types,
      // which are unique per translation unit. No other TU ever instantiates
      // this exact specialization, so it can't be folded away, and this call
      // reliably reaches this TU's own init_rfa_device_bins_impl().
      reducer::init_rfa_device_bins<typename Arg::reduce_t>();
      arg.launch_error = TunableKernel::launch_device<Functor, grid_stride>(KERNEL(Reduction2D), tp, stream, arg);

      if (!commAsyncReduction()) {
        auto result_ = arg.complete(stream);
        if (!activeTuning() && commGlobalReduction()) Functor<Arg>::comm_reduce(result_);
        std::vector<T> result_out(1);
        copy(result_out, result_);
        result = result_out[0];
      }
    }

    /**
       @brief Launch reduction kernel on the host performing the reduction defined
       in the functor.  After the local computation has completed, the
       comm_reduce function that is defined in the functor class will
       be used to perform the inter-comm reduction.
       @tparam Functor The functor that defined the reduction operation
       @param[out] result The reduction result is copied here
       @param[in] arg Kernel argument struct
     */
    template <template <typename> class Functor, typename T, typename Arg>
    void launch_host(T &result, const TuneParam &, const qudaStream_t &, Arg &arg)
    {
      if (arg.threads.y != block_size_y)
        errorQuda("Unexected y threads: received %d, expected %d", arg.threads.y, block_size_y);

      auto result_host = Reduction2D_host<Functor, Arg>(arg);
      if (!activeTuning() && commGlobalReduction()) Functor<Arg>::comm_reduce(result_host);
      std::vector<T> result_(1);
      copy(result_, result_host);
      result = result_[0];
    }

    /**
       @brief Launch reduction kernel on the set location performing
       the reduction defined in the functor.  After the local
       computation has completed, the comm_reduce function that is
       defined in the functor class will be used to perform the
       inter-comm reduction.
       @tparam Functor The functor that defined the reduction operation
       @tparam enable_host Whether to enable host compilation (default is not to)
       @param[out] result The reduction result is copied here
       @param[in] tp The launch parameters
       @param[in] stream The stream on which the execution is done
       @param[in] arg Kernel argument struct
     */
    template <template <typename> class Functor, bool enable_host = false, typename T, typename Arg>
    void launch(T &result, const TuneParam &tp, const qudaStream_t &stream, Arg &arg)
    {
      if (location == QUDA_CUDA_FIELD_LOCATION) {
        launch_device<Functor>(result, tp, stream, arg);
      } else if constexpr (enable_host) {
        launch_host<Functor>(result, tp, stream, arg);
      } else {
        errorQuda("CPU not supported yet");
      }
    }

  public:
    /**
       @brief Constructor for kernels that use a lattice field
       @param[in] field A lattice field instance used for metadata
       @param[in] block_size_y Number of y threads in the block
       @param[in] location Optional overload for the location where the calculation will take place
     */
    TunableReduction2D(const LatticeField &field, unsigned int block_size_y = 2,
                       QudaFieldLocation location = QUDA_INVALID_FIELD_LOCATION) :
      TunableKernel(field, location),
      n_items(field.Volume()),
      block_size_y(block_size_y)
    {
      if (commAsyncReduction()) strcat(aux, ",async");
    }

    /**
       @brief Constructor for kernels that have a problem size only
       @param[in] n_items Number of items being reduced
       @param[in] location Location where the calculation will take place
     */
    TunableReduction2D(size_t n_items, QudaFieldLocation location) :
      TunableKernel(n_items, location), n_items(n_items), block_size_y(1)
    {
      if (commAsyncReduction()) strcat(aux, ",async");
    }

    /**
       @brief Overload that sets ensures the z-dimension block size is set appropriately
       @param[in,out] param TuneParam object passed during autotuning
     */
    void initTuneParam(TuneParam &param) const override
    {
      TunableKernel::initTuneParam(param);
      param.block.y = block_size_y;
      setSharedBytes(param);
    }

    /**
       @brief Overload that sets ensures the z-dimension block size is set appropriately
       @param[in,out] param TuneParam object passed during autotuning
     */
    void defaultTuneParam(TuneParam &param) const override
    {
      TunableKernel::defaultTuneParam(param);
      param.block.y = block_size_y;
      setSharedBytes(param);
    }
  };

  /**
     @brief This derived tunable class is for multi-reduction kernels,
     and partners the MultiReduction kernel.  Each thread block is
     three dimensional.  The x threads will typically correspond to
     the checkerboarded volume.  The y thread dimension is constrained
     to remain inside the thread block and this dimension is
     contracted in the reduction.  The z thread dimension is a batch
     dimension that is not contracted in the reduction.
   */
  class TunableMultiReduction : public TunableReduction2D
  {
    using Tunable::apply;

  protected:
    const unsigned int n_batch;           /** Reduction batch size */
    const unsigned int n_batch_block_max; /** Maximum reduction batch per thread block */

    /**
       @brief The maximum block size in the x dimension is the total number
       of threads divided by the size of the y dimension.  Since
       parity is local to the thread block in the y dimension, half
       the max threads in the x dimension.
       @return Maximum block size
     */
    unsigned int maxBlockSize(const TuneParam &) const override { return device::max_block_size(); }

    /**
       @brief Launch multi-reduction kernel on the device performing
       the reduction defined in the functor.  After the local
       computation has completed, the comm_reduce function that is
       defined in the functor class will be used to perform the
       inter-comm reduction.
       @tparam Functor The functor that defined the reduction operation
       @param[out] result The reduction result is copied here
       @param[in] tp The launch parameters
       @param[in] stream The stream on which we the reduction is being done
       @param[in] arg Kernel argument struct
     */
    template <template <typename> class Functor, typename T, typename Arg>
    void launch_device(std::vector<T> &result, const TuneParam &tp, const qudaStream_t &stream, Arg &arg)
    {
      if (tp.block.x * tp.block.y < static_cast<unsigned>(device::warp_size()))
        errorQuda("Reduction kernels must use at least a warp of threads per block (%u %u < %u)", tp.block.x,
                  tp.block.y, device::warp_size());
      if (n_batch_block_max > Arg::max_n_batch_block)
        errorQuda("n_batch_block_max = %u greater than maximum supported %u", n_batch_block_max, Arg::max_n_batch_block);
      if (tp.block.z > n_batch_block_max)
        errorQuda("block.z = %u exceeds n_batch_block_max = %u", tp.block.z, n_batch_block_max);
      if (tp.block.z > Arg::max_n_batch_block)
        errorQuda("block.z = %u exceeds max_n_batch_block = %u", tp.block.z, Arg::max_n_batch_block);
      // See the comment in TunableReduction2D::launch_device: this
      // instantiation is keyed on the call-site-specific Arg type, so it is
      // never folded across TUs and reliably initializes this TU's own RFA
      // bin table.
      reducer::init_rfa_device_bins<typename Arg::reduce_t>();
      arg.launch_error = TunableKernel::launch_device<Functor, grid_stride>(KERNEL(MultiReduction), tp, stream, arg);

      if (!commAsyncReduction()) {
        auto result_ = arg.complete(stream);
        if (!activeTuning() && commGlobalReduction()) Functor<Arg>::comm_reduce(result_);
        copy(result, result_);
      }
    }

    /**
       @brief Launch multi-reduction kernel on the host performing the
       reduction defined in the functor.  After the local computation
       has completed, the comm_reduce function that is defined in the
       functor class will be used to perform the inter-comm reduction.
       @tparam Functor The functor that defined the reduction operation
       @param[out] result The reduction result is copied here
       @param[in] arg Kernel argument struct
     */
    template <template <typename> class Functor, typename T, typename Arg>
    void launch_host(std::vector<T> &result, const TuneParam &, const qudaStream_t &, Arg &arg)
    {
      if (n_batch_block_max > Arg::max_n_batch_block)
        errorQuda("n_batch_block_max = %u greater than maximum supported %u", n_batch_block_max, Arg::max_n_batch_block);

      auto value = MultiReduction_host<Functor, Arg>(arg);
      if (!activeTuning() && commGlobalReduction()) Functor<Arg>::comm_reduce(value);
      copy(result, value);
    }

    /**
       @brief Launch multi-reduction kernel on the set location
       performing the reduction defined in the functor.  After the
       local computation has completed, the comm_reduce function that
       is defined in the functor class will be used to perform the
       inter-comm reduction.
       @tparam Functor The functor that defined the reduction operation
       @tparam enable_host Whether to enable host compilation (default is not to)
       @param[out] result The reduction result is copied here
       @param[in] tp The launch parameters
       @param[in] stream The stream on which we the reduction is being done
       @param[in] arg Kernel argument struct
     */
    template <template <typename> class Functor, bool enable_host = false, typename T, typename Arg>
    void launch(T &result, const TuneParam &tp, const qudaStream_t &stream, Arg &arg)
    {
      if (location == QUDA_CUDA_FIELD_LOCATION) {
        launch_device<Functor>(result, tp, stream, arg);
      } else if constexpr (enable_host) {
        launch_host<Functor>(result, tp, stream, arg);
      } else {
        errorQuda("CPU not supported yet");
      }
    }

  public:
    /**
       @brief Constructor for kernels that use a lattice field
       @param[in] block_size_y Number of y threads in the block
       @param[in] n_batch The batch size for the multi-reduction (number of reductions we are performing)
       @param[in] n_batch_block_max Maximum batch size per block (maximum z-dimension block size)
       @param[in] field A lattice field instance used for metadata
       @param[in] location Optional overload for the location where the calculation will take place
     */
    TunableMultiReduction(const LatticeField &field, unsigned int block_size_y, unsigned int n_batch,
                          unsigned int n_batch_block_max = 1u, QudaFieldLocation location = QUDA_INVALID_FIELD_LOCATION) :
      TunableReduction2D(field, block_size_y, location), n_batch(n_batch), n_batch_block_max(n_batch_block_max)
    {
    }

    /**
       @brief Constructor for kernels that have a problem size only
       @param[in] n_items Number of items being reduced
       @param[in] n_batch The batch size for the multi-reduction (number of reductions we are performing)
       @param[in] n_batch_block_max Maximum batch size per block (maximum z-dimension block size)
       @param[in] location Location where the calculation will take place
     */
    TunableMultiReduction(size_t n_items, unsigned int n_batch, unsigned int n_batch_block_max,
                          QudaFieldLocation location) :
      TunableReduction2D(n_items, location), n_batch(n_batch), n_batch_block_max(n_batch_block_max)
    {
    }

    template <typename T> bool is_power2(T x) const { return (x != 0) && ((x & (x - 1)) == 0); }

    /**
       @brief Overload that only selects power of two block
       sizes.  We restrict in this way to limit instantiations.
       @param[in,out] param TuneParam object passed during autotuning
     */
    bool advanceBlockDim(TuneParam &param) const override
    {
      bool rtn;
      do {
        rtn = TunableReduction2D::advanceBlockDim(param);
      } while (rtn && !is_power2(param.block.x));

      if (rtn) {
        return true;
      } else {

        auto next = param;
        next.block.z++;
        auto shared_bytes = setSharedBytes(next);

        if (param.block.z < n_batch && param.block.z < device::max_threads_per_block_dim(2)
            && param.block.x * param.block.y * (param.block.z + 1) <= device::max_threads_per_block()
            && param.block.z < n_batch_block_max && shared_bytes <= this->maxSharedBytesPerBlock()) {
          param.block.z++;
          param.grid.z = (n_batch + param.block.z - 1) / param.block.z;
          param.shared_bytes = shared_bytes;
          return true;
        } else { // we have run off the end so let's reset
          param.block.z = std::max(1u, (n_batch + device::max_grid_size(2) - 1) / device::max_grid_size(2));
          param.grid.z = (n_batch + param.block.z - 1) / param.block.z;
          setSharedBytes(param); // the reset block's own shared memory (see Tunable::advanceSharedBytes)
          return false;
        }
      }
    }

    /**
       @brief Overload that sets ensures the z-dimension block size is set appropriately
       @param[in,out] param TuneParam object passed during autotuning
     */
    void initTuneParam(TuneParam &param) const override
    {
      TunableReduction2D::initTuneParam(param);
      param.block = {param.block.x, param.block.y,
                     std::max(1u, (n_batch + device::max_grid_size(2) - 1) / device::max_grid_size(2))};
      param.grid = {param.grid.x, param.grid.y, (n_batch + param.block.z - 1) / param.block.z};
      setSharedBytes(param);
    }

    /**
       @brief Overload that sets ensures the z-dimension block size is set appropriately
       @param[in,out] param TuneParam object passed during autotuning
     */
    void defaultTuneParam(TuneParam &param) const override
    {
      TunableReduction2D::defaultTuneParam(param);
      param.block = {param.block.x, param.block.y,
                     std::max(1u, (n_batch + device::max_grid_size(2) - 1) / device::max_grid_size(2))};
      param.grid = {param.grid.x, param.grid.y, (n_batch + param.block.z - 1) / param.block.z};
      setSharedBytes(param);
    }
  };

} // namespace quda
