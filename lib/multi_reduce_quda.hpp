#pragma once

#include <blas_quda.h>
#include <comm_quda.h>
#include <float_vector.h>
#include <uint_to_char.h>
#include <kernels/multi_reduce_core.cuh>
#include <tunable_reduction.h>

namespace quda
{

  namespace blas
  {

    namespace
    {
      /** Hermitian transpose: conjugate for complex_t; real scalars unchanged. */
      template <typename T> inline T transpose_conj(const T &z)
      {
        if constexpr (std::is_same_v<T, complex_t>) {
          return std::conj(z);
        } else {
          return z;
        }
      }

      /** Copy a multi-reduce accumulator into the host result vector element. */
      template <typename T, typename ReduceT> inline void assign_multi_reduce_result(T &dst, const ReduceT &src)
      {
        if constexpr (std::is_same_v<ReduceT, device_reduce_t> && std::is_same_v<T, real_t>) {
          dst = reduction_to_real(src);
        } else if constexpr (std::is_same_v<ReduceT, array<device_reduce_t, 2>> && std::is_same_v<T, complex_t>) {
          dst = complex_t(reduction_to_real(src[0]), reduction_to_real(src[1]));
        } else if constexpr (std::is_same_v<ReduceT, T>) {
          dst = src;
        } else {
          *reinterpret_cast<ReduceT *>(&dst) = src;
        }
      }
    } // namespace

    template <template <typename...> class Reducer, typename store_t, typename y_store_t, int nSpin, typename T>
    class MultiReduce : public TunableMultiReduction
    {
      using real = typename mapper<y_store_t>::type;
      using host_reduce_t = typename Reducer<device_reduce_t, real>::reduce_t;
      const int NXZ;
      const int NYW;
      Reducer<device_reduce_t, real> r;
      const int nParity;
      const T &a, &b, &c;
      cvector_ref<ColorSpinorField> &x, &y, &z, &w;
      T &result;
      QudaFieldLocation location;
      bool tuneSharedBytes() const override { return false; }

    public:
      template <typename Vx, typename Vy, typename Vz, typename Vw>
      MultiReduce(const T &a, const T &b, const T &c, const ColorSpinorField &x0, const ColorSpinorField &y0, Vx &x,
                  Vy &y, Vz &z, Vw &w, T &result) :
        TunableMultiReduction(x[0], 1u, y.size(), max_n_batch_block_multi_reduce()),
        NXZ(x.size()),
        NYW(y.size()),
        r(NXZ, NYW),
        nParity(x0.SiteSubset()),
        a(a),
        b(b),
        c(c),
        x(reinterpret_cast<cvector_ref<ColorSpinorField> &>(x)),
        y(reinterpret_cast<cvector_ref<ColorSpinorField> &>(y)),
        z(reinterpret_cast<cvector_ref<ColorSpinorField> &>(z)),
        w(reinterpret_cast<cvector_ref<ColorSpinorField> &>(w)),
        result(result),
        location(checkLocation(x[0], y[0], z[0], w[0]))
      {
        checkLength(x[0], y[0], z[0], w[0]);
        auto x_prec = checkPrecision(x[0], z[0], w[0]);
        auto y_prec = y0.Precision();
        auto x_order = checkOrder(x[0], z[0], w[0]);
        auto y_order = y0.FieldOrder();
        if (sizeof(store_t) != x_prec) errorQuda("Expected precision %lu but received %d", sizeof(store_t), x_prec);
        if (sizeof(y_store_t) != y_prec) errorQuda("Expected precision %lu but received %d", sizeof(y_store_t), y_prec);
        if (x_prec == y_prec && x_order != y_order) errorQuda("Orders %d %d do not match", x_order, y_order);

        char aux2[TuneKey::aux_n];
        strcpy(aux2, aux);
        strcpy(aux, "policy_kernel,");
        strcat(aux, aux2);
        if (x_prec != y_prec) {
          strcat(aux, ",");
          strcat(aux, y0.AuxString().c_str());
        }

        char NXZ_str[16];
        char NYW_str[16];
        u32toa(NXZ_str, NXZ);
        u32toa(NYW_str, NYW);
        strcat(aux, ",Nxz=");
        strcat(aux, NXZ_str);
        strcat(aux, ",Nyw=");
        strcat(aux, NYW_str);

        char max_nyw_tile[8];
        u32toa(max_nyw_tile, max_n_batch_block_multi_reduce());
        strcat(aux, ",max_nyw_tile=");
        strcat(aux, max_nyw_tile);

        // since block dot product and block norm use the same functors, we need to distinguish them
        bool is_norm = false;
        if (NXZ == NYW) {
          is_norm = true;
          for (int i = 0; i < NXZ; i++) {
            if (x[i].data() != y[i].data() || x[i].data() != z[i].data() || x[i].data() != w[i].data()) {
              is_norm = false;
              break;
            }
          }
        }
        if (is_norm) strcat(aux, ",norm");
        if (location == QUDA_CUDA_FIELD_LOCATION) {
          blas_tune_aux_prefetch(aux);
          blas_tune_aux_work_item_unroll(aux, multi_reduce_unroll);
        }

        apply(device::get_default_stream());
      }

      TuneKey tuneKey() const override { return TuneKey(vol, typeid(r).name(), aux); }

      template <int NXZ> void compute(const qudaStream_t &stream)
      {
        staticCheck<NXZ, store_t, y_store_t, decltype(r)>(r, x, y);

        auto &x0 = x[0];
        constexpr bool site_unroll_check = !std::is_same<store_t, y_store_t>::value || isFixed<store_t>::value
          || (spinor_bitpack() && nSpin == 1 && std::is_same_v<store_t, float>);
        if (site_unroll_check && (x0.Ncolor() != 3 || x0.Nspin() == 2))
          errorQuda("site unroll not supported for nSpin = %d nColor = %d", x0.Nspin(), x0.Ncolor());

        TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());

        if (location == QUDA_CUDA_FIELD_LOCATION) {
          // multi-reduce has no CPU fallback (see the errorQuda below), so unlike
          // Reduce/Blas there is no reason to instantiate anything here at all when
          // either side is a disabled double precision: just error out at compile time
          // rather than redundantly compiling a device kernel already built for
          // whichever precision is actually enabled.
          if constexpr ((std::is_same_v<store_t, double> || std::is_same_v<y_store_t, double>)&&!is_enabled(
                          QUDA_DOUBLE_PRECISION)) {
            errorQuda("QUDA_PRECISION=%d does not enable double precision", QUDA_PRECISION);
          } else {
            if (site_unroll_check) checkNative(x[0], y[0], z[0], w[0]); // require native order when using site_unroll
            using device_real_t = typename mapper<y_store_t>::type;
            Reducer<device_reduce_t, device_real_t> r_(NXZ, NYW);

            constexpr int N = n_vector<store_t, true>(nSpin, site_unroll_check);
            constexpr int Ny = n_vector<y_store_t, true>(nSpin, site_unroll_check);
            constexpr int M = site_unroll_check ? (nSpin == 4 ? 24 : 6) : N; // real numbers per thread
            const int length = x0.Length() / M;

            MultiReduceArg<device_real_t, M, NXZ, store_t, N, y_store_t, Ny, decltype(r_)> arg(x, y, z, w, r_, NYW,
                                                                                               length, nParity);

            std::vector<host_reduce_t> result_(NXZ * arg.NYW);

#if 0 // no parameters to set so far
          constexpr bool multi_1d = false;
          if (a.size()) { set_param<multi_1d>(arg, 'a', a); }
          if (b.size()) { set_param<multi_1d>(arg, 'b', b); }
          if (c.size()) { set_param<multi_1d>(arg, 'c', c); }
#endif
            launch<MultiReduce_>(result_, tp, stream, arg);

            // need to transpose for same order with vector thread reduction
            for (int i = 0; i < NXZ; i++) {
              for (int j = 0; j < arg.NYW; j++) {
                assign_multi_reduce_result(result[i * arg.NYW + j], result_[j * NXZ + i]);
              }
            }
          }
        } else {
          errorQuda("Only implemented for GPU fields");
        }
      }

      template <int n> std::enable_if_t<n != 1, void> instantiateLinear(const qudaStream_t &stream)
      {
        if (NXZ == n)
          compute<n>(stream);
        else
          instantiateLinear<n - 1>(stream);
      }

      template <int n> std::enable_if_t<n == 1, void> instantiateLinear(const qudaStream_t &stream)
      {
        compute<1>(stream);
      }

      template <int n> std::enable_if_t<n != 1, void> instantiatePow2(const qudaStream_t &stream)
      {
        if (NXZ == n)
          compute<n>(stream);
        else
          instantiatePow2<n / 2>(stream);
      }

      template <int n> std::enable_if_t<n == 1, void> instantiatePow2(const qudaStream_t &stream)
      {
        compute<1>(stream);
      }

      void apply(const qudaStream_t &stream) override
      {
        constexpr int pow2_max = max_NXZ_power2(true);
        if (NXZ <= pow2_max && is_power2(NXZ))
          instantiatePow2<pow2_max>(stream);
        else if (NXZ <= MAX_MULTI_BLAS_N)
          instantiateLinear<MAX_MULTI_BLAS_N>(stream);
        else
          errorQuda("x.size %lu greater than MAX_MULTI_BLAS_N %d", x.size(), MAX_MULTI_BLAS_N);
      }

      void preTune() override
      {
        for (int i = 0; i < NYW; ++i) {
          if (r.write.X) x[i].backup();
          if (r.write.Y) y[i].backup();
          if (r.write.Z) z[i].backup();
          if (r.write.W) w[i].backup();
        }
      }

      void postTune() override
      {
        for (int i = 0; i < NYW; ++i) {
          if (r.write.X) x[i].restore();
          if (r.write.Y) y[i].restore();
          if (r.write.Z) z[i].restore();
          if (r.write.W) w[i].restore();
        }
      }

      long long flops() const override { return NYW * NXZ * r.flops() * x[0].Length(); }

      long long bytes() const override
      {
        // X and Z reads are repeated (and hopefully cached) across NYW
        // each Y and W read/write is done once
        return NYW * NXZ * (r.read.X + r.write.X) * x[0].Bytes() + NYW * (r.read.Y + r.write.Y) * y[0].Bytes()
          + NYW * NXZ * (r.read.Z + r.write.Z) * z[0].Bytes() + NYW * (r.read.W + r.write.W) * w[0].Bytes();
      }
    };

    template <typename store_t, template <typename...> class ReducerDiagonal, template <typename...> class ReducerOffDiagonal,
              typename T, typename Vx, typename Vy, typename Vz, typename Vw>
    void multiReduce(std::vector<T> &result, const std::vector<T> &a, const std::vector<T> &b, const std::vector<T> &c,
                     Vx &x, Vy &y, Vz &z, Vw &w, int i, int j)
    {
      if (i == j) { // we are on the diagonal so invoke the diagonal reducer
        instantiate<ReducerDiagonal, MultiReduce, true, std::vector<T>, store_t>(a, b, c, x[0], y[0], x, y, z, w, result);
      } else { // we are on the diagonal so invoke the off-diagonal reducer
        instantiate<ReducerOffDiagonal, MultiReduce, true, std::vector<T>, store_t>(a, b, c, x[0], y[0], x, y, z, w,
                                                                                    result);
      }
    }

    // This function does the outer product of dot products... in column major.
    // There's a function below called 'cDotProduct' that flips it to row major.
    template <typename store_t, template <typename...> class reducer_diag, template <typename...> class reducer_off,
              typename T, typename Vx, typename Vy, typename Vz, typename Vw>
    void multiReduce_recurse(std::vector<T> &result, Vx &x, Vy &y, Vz &z, Vw &w, int i_idx, int j_idx, bool hermitian,
                             uint2 tile_size)
    {
      if (y.size() > tile_size.y) { // if greater than max single-kernel size, split and recurse
        // Do the recurse first.
        auto result_ = std::make_pair(std::vector<T>((y.size() / 2) * x.size()),
                                      std::vector<T>(result.size() - (y.size() / 2) * x.size()));
        auto y_ = bisect(y);
        multiReduce_recurse<store_t, reducer_diag, reducer_off>(result_.first, x, y_.first, z, w, i_idx, j_idx,
                                                                hermitian, tile_size);
        multiReduce_recurse<store_t, reducer_diag, reducer_off>(result_.second, x, y_.second, z, w, i_idx,
                                                                j_idx + y_.first.size(), hermitian, tile_size);

        result = join(result_);
      } else {

        if (x.size() <= tile_size.x && is_valid_NXZ(x.size(), true)) { // problem fits, so do the computation
          // if at bottom of recursion, return if on strict sub-diagonal
          if (hermitian && (j_idx + y.size() < i_idx + x.size())) return;

          std::vector<T> tmp_dot(x.size() * y.size());
          std::vector<T> a, b, c;

          multiReduce<store_t, reducer_diag, reducer_off>(tmp_dot, a, b, c, x, y, z, w, i_idx, j_idx);

          // perform the row-to-column-major transpose here.
          result = transpose(tmp_dot, x.size(), y.size());
        } else {
          // split the problem and recurse. Splitting in x requires
          // memory reshuffling (unless y = 1).

          auto result_ = std::make_pair(std::vector<T>((x.size() / 2) * y.size()),
                                        std::vector<T>(result.size() - (x.size() / 2) * y.size()));
          auto x_ = bisect(x);
          auto z_ = bisect(z);
          auto w_ = bisect(w);

          multiReduce_recurse<store_t, reducer_diag, reducer_off>(result_.first, x_.first, y, z_.first, w_.first, i_idx,
                                                                  j_idx, hermitian, tile_size);
          multiReduce_recurse<store_t, reducer_diag, reducer_off>(result_.second, x_.second, y, z_.second, w_.second,
                                                                  i_idx + x_.first.size(), j_idx, hermitian, tile_size);

          result = join_row(result_, x.size() / 2, x.size() - x.size() / 2, y.size());
        }
      }
    }

    /**
       @brief The maximum NYW for a reducer instantiated as MultiReduce
       does, i.e., with the compute type mapper<y_store_t>::type.  This
       is double for single-precision y with BITPACK_SPINOR, which
       doubles the size of the coefficients over a float reducer.
       @param[in] NXZ The number of X (and Z) vectors
       @param[in] x_prec The precision of the X (and Z) vectors
       @param[in] y_prec The precision of the Y (and W) vectors
    */
    template <template <typename...> class Reducer>
    size_t max_YW_size_reduce(int NXZ, QudaPrecision x_prec, QudaPrecision y_prec)
    {
      switch (y_prec) {
      case QUDA_DOUBLE_PRECISION:
        return max_YW_size<Reducer<device_reduce_t, mapper<double>::type>>(NXZ, x_prec, y_prec);
      case QUDA_SINGLE_PRECISION:
        return max_YW_size<Reducer<device_reduce_t, mapper<float>::type>>(NXZ, x_prec, y_prec);
      case QUDA_HALF_PRECISION: return max_YW_size<Reducer<device_reduce_t, mapper<short>::type>>(NXZ, x_prec, y_prec);
      default: return max_YW_size<Reducer<device_reduce_t, mapper<int8_t>::type>>(NXZ, x_prec, y_prec);
      }
    }

    template <typename store_t, template <typename...> class ReducerDiagonal, template <typename...> class ReducerOffDiagonal,
              typename T, typename Vx, typename Vy, typename Vz = Vx, typename Vw = Vx>
    class TileSizeTune : public Tunable
    {
      std::vector<T> &result;
      Vx &x;
      Vy &y;
      Vz &z;
      Vw &w;
      bool hermitian;
      bool Anorm;

      int NYW_max;
      uint2 max_tile_size;

    public:
      TileSizeTune(std::vector<T> &result, Vx &x, Vy &y, Vz &z, Vw &w, bool hermitian, bool Anorm = false,
                   bool nested_policy = false) :
        result(result), x(x), y(y), z(z), w(w), hermitian(hermitian), Anorm(Anorm)
      {
        auto &x0 = x[0];
        auto &y0 = y[0];

        NYW_max = std::min(max_YW_size_reduce<ReducerDiagonal>(x.size(), x0.Precision(), y0.Precision()),
                           max_YW_size_reduce<ReducerOffDiagonal>(x.size(), x0.Precision(), y0.Precision()));

        max_tile_size = make_uint2(1, 1);

        strcpy(aux, nested_policy ? "nested_policy," : "policy,");
        strcat(aux, x.AuxString().c_str());
        strcat(aux, ",");
        strcat(aux, y.AuxString().c_str());
        if (hermitian) strcat(aux, ",hermitian");
        if (Anorm) strcat(aux, ",Anorm");
        strcat(aux, ",n=");
        char size[8];
        u64toa(size, x.size());
        strcat(aux, size);
        strcat(aux, ",m=");
        u64toa(size, y.size());
        strcat(aux, size);
        u64toa(size, MAX_MULTI_BLAS_N);
        strcat(aux, ",multi-blas-n=");
        strcat(aux, size);

        char max_nyw_tile[8];
        u32toa(max_nyw_tile, max_n_batch_block_multi_reduce());
        strcat(aux, ",max_nyw_tile=");
        strcat(aux, max_nyw_tile);
        if (x0.Location() == QUDA_CUDA_FIELD_LOCATION) {
          blas_tune_aux_prefetch(aux);
          blas_tune_aux_work_item_unroll(aux, multi_reduce_unroll);
        }

        // before we do policy tuning we must ensure the kernel
        // constituents have been tuned since we can't do nested tuning
        // FIXME this will break if the kernels are destructive - which they aren't here
        if (!tuned()) {
          if (!nested_policy) disableProfileCount(); // purely for profiling reasons, don't want to profile tunings.

          // note the 1-d tuning is all redundant now that we call
          // multiReduce_recurse directly now for 1-d multi
          // reductions, but I'll keep this code here for now
          if (x.size() == 1) { // 1-d reduction

            max_tile_size = make_uint2(1, std::min(NYW_max, (int)y.size()));
            multiReduce_recurse<store_t, ReducerDiagonal, ReducerOffDiagonal>(result, x, y, z, w, 0, 0, hermitian,
                                                                              max_tile_size);

          } else if (y.size() == 1) { // 1-d reduction

            max_tile_size = make_uint2(std::min((size_t)max_NXZ_power2(true), x.size()), 1);
            multiReduce_recurse<store_t, ReducerDiagonal, ReducerOffDiagonal>(result, x, y, z, w, 0, 0, hermitian,
                                                                              max_tile_size);

          } else { // 2-d reduction

            // max_tile_size should be set to the largest power of 2,
            // since we have a requirement that the tile size is a
            // power of 2.
            // FIXME - we only do simple square tiling here
            max_tile_size = make_uint2(max_NXZ_power2(true), max_NXZ_power2(true));

            // Make sure constituents are tuned.
            for (unsigned int tile_size = 1;
                 tile_size <= max_tile_size.x && tile_size <= x.size() && (tile_size <= y.size() || y.size() == 1);
                 tile_size *= 2) {
              multiReduce_recurse<store_t, ReducerDiagonal, ReducerOffDiagonal>(result, x, y, z, w, 0, 0, hermitian,
                                                                                make_uint2(tile_size, tile_size));
            }

            // also test case using a single kernel if both dimensions are less than max
            if (is_valid_NXZ(x.size(), true) && y.size() <= (unsigned int)NYW_max) {
              multiReduce_recurse<store_t, ReducerDiagonal, ReducerOffDiagonal>(result, x, y, z, w, 0, 0, hermitian,
                                                                                make_uint2(x.size(), y.size()));
            }
          }

          if (!nested_policy) enableProfileCount();
          setPolicyTuning(true);
        }

        apply(device::get_default_stream());
      }

      virtual ~TileSizeTune() { setPolicyTuning(false); }

      void apply(const qudaStream_t &) override
      {
        TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());

        // tp.aux.x is where the tile size is stored. "tp" is the tuning struct.
        // it contains blocksize, grid size, etc. Since we're only tuning
        // a policy, we don't care about those sizes. That's why we only
        // tune "aux.x", which is the tile size.
        multiReduce_recurse<store_t, ReducerDiagonal, ReducerOffDiagonal>(result, x, y, z, w, 0, 0, hermitian,
                                                                          make_uint2(tp.aux.x, tp.aux.y));
      }

      // aux.x is the tile size
      bool advanceAux(TuneParam &param) const override
      {
        // for 1-d reductions we don't do any tuning and just use the largest tile
        if (x.size() == 1 || y.size() == 1) {
          return false;
        } else { // 2-d reduction

          if ((unsigned int)(2 * param.aux.x) <= max_tile_size.x && (unsigned int)(2 * param.aux.y) <= max_tile_size.y
              && (unsigned int)(2 * param.aux.x) <= x.size() && (unsigned int)(2 * param.aux.y) <= y.size()) {
            // only tune powers of two
            param.aux.x *= 2;
            param.aux.y *= 2;
            return true;
          } else if (is_valid_NXZ(x.size(), true) && y.size() <= (size_t)NYW_max
                     && ((size_t)param.aux.x != x.size() || (size_t)param.aux.y != y.size())) {
            // we've run out of power of two tiles to try, but before
            // we finish, try a single kernel if it fits
            param.aux.x = x.size();
            param.aux.y = y.size();
            return true;
          } else {
            // reset to the beginning (which we'd need for multi-dimensional tuning)
            param.aux.x = 1;
            param.aux.y = 1;
            return false;
          }
        }
      }

      bool advanceTuneParam(TuneParam &param) const override { return advanceAux(param); }

      void initTuneParam(TuneParam &param) const override
      {
        Tunable::initTuneParam(param);
        if (x.size() == 1 || y.size() == 1) {
          param.aux.x = max_tile_size.x;
          param.aux.y = max_tile_size.y;
        } else { // only do non-trivial tuning for 2-d reductions
          param.aux.x = 1;
          param.aux.y = 1;
        }
        param.aux.z = 0;
        param.aux.w = 0;
      }

      void defaultTuneParam(TuneParam &param) const override
      {
        Tunable::defaultTuneParam(param); // default is max tile size
        param.aux.x = max_tile_size.x;
        param.aux.y = max_tile_size.y;
        param.aux.z = 0;
        param.aux.w = 0;
      }

      TuneKey tuneKey() const override { return TuneKey(x.VolString().c_str(), typeid(*this).name(), aux); }

      long long bytes() const override { return 0; } // FIXME

      void preTune() override { }  // FIXME - use write to determine what needs to be saved
      void postTune() override { } // FIXME - use write to determine what needs to be saved
    };

    template <typename store_t, template <typename...> class ReducerDiagonal,
              template <typename...> class ReducerOffDiagonal, typename T, typename Vx, typename Vy>
    class TransposeTune : public Tunable
    {
      using TileTuner = TileSizeTune<store_t, ReducerDiagonal, ReducerOffDiagonal, T, Vx, Vy, Vx, Vx>;
      std::vector<T> &result;
      Vx &x;
      Vy &y;
      bool hermitian;
      bool Anorm;

    public:
      TransposeTune(std::vector<T> &result, Vx &x, Vy &y, bool hermitian, bool Anorm = false) :
        result(result), x(x), y(y), hermitian(hermitian), Anorm(Anorm)
      {
        strcpy(aux, "policy,");
        strcat(aux, x.AuxString().c_str());
        strcat(aux, ",");
        strcat(aux, y.AuxString().c_str());
        if (hermitian) strcat(aux, ",hermitian");
        if (Anorm) strcat(aux, ",Anorm");
        strcat(aux, ",n=");
        char size[8];
        u64toa(size, x.size());
        strcat(aux, size);
        strcat(aux, ",m=");
        u64toa(size, y.size());
        strcat(aux, size);
        u64toa(size, MAX_MULTI_BLAS_N);
        strcat(aux, ",multi-blas-n=");
        strcat(aux, size);

        char max_nyw_tile[8];
        u32toa(max_nyw_tile, max_n_batch_block_multi_reduce());
        strcat(aux, ",max_nyw_tile=");
        strcat(aux, max_nyw_tile);
        if (x[0].Location() == QUDA_CUDA_FIELD_LOCATION) {
          blas_tune_aux_prefetch(aux);
          blas_tune_aux_work_item_unroll(aux, multi_reduce_unroll);
        }

        // before we do policy tuning we must ensure the kernel
        // constituents have been tuned since we can't do nested tuning
        if (!tuned()) {
          disableProfileCount(); // purely for profiling reasons, don't want to profile tunings.

          // note the 1-d tuning is all redundent now that we call
          // multiReduce_recurse directly now for 1-d multi
          // reductions, but I'll keep this code here for now
          if (x.size() == 1) {
            TileTuner tile(result, x, y, x, x, hermitian, Anorm, true);
          } else if (y.size() == 1) {
            TileTuner tile(result, y, x, y, y, hermitian, Anorm, true);
          } else {

            { // tune regular inner product
              TileTuner tile(result, x, y, x, x, hermitian, Anorm, true);
            }

            { // tune transpose inner product
              TileTuner tile(result, y, x, y, y, hermitian, Anorm, true);
            }
          }

          enableProfileCount();
          setPolicyTuning(true);
        }

        apply(device::get_default_stream());
      }

      virtual ~TransposeTune() { setPolicyTuning(false); }

      void apply(const qudaStream_t &) override
      {
        TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());

        if (tp.aux.x == 0) {
          TileTuner(result, x, y, x, x, hermitian, Anorm, true);
        } else if (tp.aux.x == 1) {
          std::vector<T> result_trans(x.size() * y.size());

          // swap (x<->y and w<-z> when doing transpose calculation)
          TileTuner(result_trans, y, x, y, y, hermitian, Anorm, true);

          // tranpose the result if we are doing the transpose calculation
          const auto xlen = x.size();
          const auto ylen = y.size();
          for (unsigned int j = 0; j < xlen; j++)
            for (unsigned int i = 0; i < ylen; i++) result[i * xlen + j] = transpose_conj(result_trans[j * ylen + i]);
        } else {
          errorQuda("Unexpected transpose parameter %d", static_cast<int>(tp.aux.x));
        }
      }

      bool advanceAux(TuneParam &param) const override
      {
        if (x.size() == 1 || y.size() == 1) {
          return false;
        } else {
          if (param.aux.x == 0) {
            param.aux.x = 1;
            return true;
          } else {
            param.aux.x = 0;
            return false;
          }
        }
      }

      bool advanceTuneParam(TuneParam &param) const override { return advanceAux(param); }

      void initTuneParam(TuneParam &param) const override
      {
        Tunable::initTuneParam(param);
        if (x.size() == 1)
          param.aux = make_int4(0, 0, 0, 0);
        else if (y.size() == 1)
          param.aux = make_int4(1, 0, 0, 0);
        else
          param.aux = make_int4(0, 0, 0, 0); // default is not to transpose
      }

      void defaultTuneParam(TuneParam &param) const override { initTuneParam(param); }

      TuneKey tuneKey() const override { return TuneKey(x.VolString().c_str(), typeid(*this).name(), aux); }

      long long bytes() const override { return 0; } // FIXME

      void preTune() override { }  // FIXME - use write to determine what needs to be saved
      void postTune() override { } // FIXME - use write to determine what needs to be saved
    };

    namespace block
    {

      template <typename store_t>
      void reDotProduct_impl(std::vector<real_t> &result, cvector_ref<const ColorSpinorField> &x,
                             cvector_ref<const ColorSpinorField> &y)
      {
        auto &x0 = x[0];
        auto &y0 = y[0];

        if (x.size() == 0 || y.size() == 0) errorQuda("vector.size() == 0");
        std::vector<real_t> result_tmp(x.size() * y.size(), 0.0);

        if (x.size() == 1) {
          auto NYW_max = y0.Precision() == QUDA_DOUBLE_PRECISION ?
            max_YW_size<multiDot<device_reduce_t, double>>(x.size(), x0.Precision(), y0.Precision()) :
            max_YW_size<multiDot<device_reduce_t, float>>(x.size(), x0.Precision(), y0.Precision());

          // if fine-grid then we set max tile size to 32 to avoid unnecessary tuning
          uint2 max_tile_size = make_uint2(1, std::min({NYW_max, (int)y.size(), x0.Ncolor() == 3 ? 32 : NYW_max}));
          multiReduce_recurse<store_t, multiDot, multiDot>(result_tmp, x, y, x, x, 0, 0, false, max_tile_size);
        } else if (y.size() == 1 && x0.Precision() == y0.Precision()) {

          std::vector<real_t> result_trans(x.size() * y.size());

          // swap (x<->y and w<-z> when doing transpose calculation)
          auto NXZ_max = x0.Precision() == QUDA_DOUBLE_PRECISION ?
            max_YW_size<multiDot<device_reduce_t, double>>(y.size(), y0.Precision(), x0.Precision()) :
            max_YW_size<multiDot<device_reduce_t, float>>(y.size(), y0.Precision(), x0.Precision());

          // if fine-grid then we set max tile size to 32 to avoid unnecessary tuning
          uint2 max_tile_size = make_uint2(1, std::min({NXZ_max, (int)x.size(), x0.Ncolor() == 3 ? 32 : NXZ_max}));
          multiReduce_recurse<store_t, multiDot, multiDot>(result_trans, y, x, y, y, 0, 0, false, max_tile_size);

          // transpose the result if we are doing the transpose calculation
          const auto xlen = x.size();
          const auto ylen = y.size();
          for (unsigned int j = 0; j < xlen; j++)
            for (unsigned int i = 0; i < ylen; i++) result_tmp[i * xlen + j] = result_trans[j * ylen + i];

        } else if (x0.Precision() == y0.Precision()) {
          TransposeTune<store_t, multiDot, multiDot, real_t, decltype(x), decltype(y)>(result_tmp, x, y, false);
        } else {
          TileSizeTune<store_t, multiDot, multiDot, real_t, decltype(x), decltype(y)>(result_tmp, x, y, x, x, false);
        }

        // do a single multi-node reduction only once we have computed all local dot products
        comm_allreduce_sum(result_tmp);

        // multiReduce_recurse returns a column-major matrix.
        // To be consistent with the multi-blas functions, we should
        // switch this to row-major.
        result = transpose(result_tmp, y.size(), x.size());
      }

      template <typename store_t>
      void cDotProduct_impl(std::vector<complex_t> &result, cvector_ref<const ColorSpinorField> &x,
                            cvector_ref<const ColorSpinorField> &y)
      {
        auto &x0 = x[0];
        auto &y0 = y[0];

        if (x.size() == 0 || y.size() == 0) errorQuda("vector.size() == 0");
        std::vector<complex_t> result_tmp(x.size() * y.size(), 0.0);

        if (x.size() == 1) {
          auto NYW_max = y0.Precision() == QUDA_DOUBLE_PRECISION ?
            max_YW_size<multiCdot<device_reduce_t, double>>(x.size(), x0.Precision(), y0.Precision()) :
            max_YW_size<multiCdot<device_reduce_t, float>>(x.size(), x0.Precision(), y0.Precision());

          // if fine-grid then we set max tile size to 32 to avoid unnecessary tuning
          uint2 max_tile_size = make_uint2(1, std::min({NYW_max, (int)y.size(), x0.Ncolor() == 3 ? 32 : NYW_max}));
          multiReduce_recurse<store_t, multiCdot, multiCdot>(result_tmp, x, y, x, x, 0, 0, false, max_tile_size);
        } else if (y.size() == 1 && x0.Precision() == y0.Precision()) {

          std::vector<complex_t> result_trans(x.size() * y.size());

          // swap (x<->y and w<-z> when doing transpose calculation)
          auto NXZ_max = x0.Precision() == QUDA_DOUBLE_PRECISION ?
            max_YW_size<multiCdot<device_reduce_t, double>>(y.size(), y0.Precision(), x0.Precision()) :
            max_YW_size<multiCdot<device_reduce_t, float>>(y.size(), y0.Precision(), x0.Precision());

          // if fine-grid then we set max tile size to 32 to avoid unnecessary tuning
          uint2 max_tile_size = make_uint2(1, std::min({NXZ_max, (int)x.size(), x0.Ncolor() == 3 ? 32 : NXZ_max}));
          multiReduce_recurse<store_t, multiCdot, multiCdot>(result_trans, y, x, y, y, 0, 0, false, max_tile_size);

          // transpose the result if we are doing the transpose calculation
          const auto xlen = x.size();
          const auto ylen = y.size();
          for (unsigned int j = 0; j < xlen; j++) {
            for (unsigned int i = 0; i < ylen; i++)
              result_tmp[i * xlen + j] = transpose_conj(result_trans[j * ylen + i]);
          }
        } else if (x0.Precision() == y0.Precision()) {
          TransposeTune<store_t, multiCdot, multiCdot, complex_t, decltype(x), decltype(y)>(result_tmp, x, y, false);
        } else {
          TileSizeTune<store_t, multiCdot, multiCdot, complex_t, decltype(x), decltype(y)>(result_tmp, x, y, x, x, false);
        }

        // do a single multi-node reduction only once we have computed all local dot products
        comm_allreduce_sum(result_tmp);

        // multiReduce_recurse returns a column-major matrix.
        // To be consistent with the multi-blas functions, we should
        // switch this to row-major.
        result = transpose(result_tmp, y.size(), x.size());
      }

      template <typename store_t>
      void hDotProduct_impl(std::vector<complex_t> &result, cvector_ref<const ColorSpinorField> &x,
                            cvector_ref<const ColorSpinorField> &y)
      {
        if (x.size() == 0 || y.size() == 0) errorQuda("vector.size() == 0");
        if (x.size() != y.size()) errorQuda("Cannot call Hermitian block dot product on non-square inputs");

        std::vector<complex_t> result_tmp(x.size() * y.size(), 0.0);
        TileSizeTune<store_t, multiCdot, multiCdot, complex_t, decltype(x), decltype(y)>(
          result_tmp, x, y, x, x, true,
          false); // last false is b/c L2 norm

        // do a single multi-node reduction only once we have computed all local dot products
        comm_allreduce_sum(result_tmp); // FIXME - could optimize this for Hermiticity as well

        // multiReduce_recurse returns a column-major matrix.
        // To be consistent with the multi-blas functions, we should
        // switch this to row-major.
        result = transpose(result_tmp, y.size(), x.size());

        // we have only computed result on upper block trinagular part
        // so copy over to lower block tringaular
        for (auto i = 0u; i < x.size(); i++)
          for (auto j = 0u; j < i; j++) result[i * y.size() + j] = transpose_conj(result[j * x.size() + i]);
      }

      // for (p, Ap) norms in CG which are Hermitian.
      template <typename store_t>
      void hDotProduct_Anorm_impl(std::vector<complex_t> &result, cvector_ref<const ColorSpinorField> &x,
                                  cvector_ref<const ColorSpinorField> &y)
      {
        if (x.size() == 0 || y.size() == 0) errorQuda("vector.size() == 0");
        if (x.size() != y.size()) errorQuda("Cannot call Hermitian block A-norm dot product on non-square inputs");

        std::vector<complex_t> result_tmp(x.size() * y.size(), 0.0);
        TileSizeTune<store_t, multiCdot, multiCdot, complex_t, decltype(x), decltype(y)>(result_tmp, x, y, x, x, true,
                                                                                         true); // last true is b/c A norm

        // do a single multi-node reduction only once we have computed all local dot products
        comm_allreduce_sum(result_tmp);

        // multiReduce_recurse returns a column-major matrix.
        // To be consistent with the multi-blas functions, we should
        // switch this to row-major.
        result = transpose(result_tmp, y.size(), x.size());

        // we have only computed result on upper block trinagular part
        // so copy over to lower block tringaular
        for (auto i = 0u; i < x.size(); i++)
          for (auto j = 0u; j < i; j++) result[i * y.size() + j] = transpose_conj(result[j * x.size() + i]);
      }

    } // namespace block

  } // namespace blas

} // namespace quda
