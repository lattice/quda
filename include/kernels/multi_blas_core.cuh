#pragma once

#include <blas_helper.cuh>
#include <multi_blas_helper.cuh>
#include <array.h>
#include <kernel.h>
#include <kernels/blas_domain_decomposition.cuh>
#include <warp_collective.h>

namespace quda
{

  namespace blas
  {

    constexpr bool grid_stride = false;

    /**
       @brief Effective work-item unroll for multi-BLAS given the X/Z batch width \a NXZ.

       When \a NXZ > 1, multi-blas uses unroll 1 because the inner batch dimension already provides parallelism;
       otherwise the compile-time \c QUDA_BLAS_UNROLL_STREAMING value is used.

       @param[in] NXZ Number of X (and Z) vectors in the multi-blas batch.

       @return Unroll factor to pass to \c kernel_param and autotune aux strings (1 or \c QUDA_BLAS_UNROLL_STREAMING).
     */
    constexpr unsigned int multi_blas_unroll(int NXZ) { return NXZ > 1 ? 1 : QUDA_BLAS_UNROLL_STREAMING; }

    constexpr bool enable_warp_split() { return true; }

    /**
       @brief Parameter struct for generic multi-blas kernel.
       @tparam warp_split_ The degree of warp splitting over the NXZ dimension
       @tparam real_ The precision of the calculation
       @tparam n_ The number of real elements per thread
       @tparam NXZ_ is dimension of input vectors: X,Z
       @tparam store_t Default store type for the fields
       @tparam N Default field vector i/o length
       @tparam y_store_t Store type for the y fields
       @tparam N Y-field vector i/o length
       @tparam Functor_ Functor used to operate on data
    */
    /**
       @brief Maximum size of the Y and W accessor arrays of a multi-blas argument.

       The multi-blas argument always carries the domain-decomposition meta data
       (see BlasDDArg / dd_arg_size), so the latter has to be part of the size
       model: going through this wrapper is the single place where that is done,
       so that the size of the accessor arrays and the size of the argument
       struct cannot drift apart.
    */
    template <int NXZ_, typename store_t, typename y_store_t, typename Functor_>
    constexpr int max_NYW_size() { return max_YW_size<NXZ_, store_t, y_store_t, Functor_, dd_arg_size()>(); }

    template <int warp_split_, typename real_, int n_, int NXZ_, typename store_t, int N, typename y_store_t, int Ny, typename Functor_>
    struct MultiBlasArg : kernel_param<>,
      SpinorXZ<NXZ_, store_t, N, Functor_::use_z>,
      SpinorYW<max_NYW_size<NXZ_, store_t, y_store_t, Functor_>(), store_t, N, y_store_t, Ny, Functor_::use_w> {
      using real = real_;
      using Functor = Functor_;
      static constexpr int warp_split = warp_split_;
      static constexpr int n = n_;
      static constexpr int NXZ = NXZ_;
      static constexpr int NYW_max = max_NYW_size<NXZ, store_t, y_store_t, Functor>();
      static constexpr unsigned int work_item_unroll = multi_blas_unroll(NXZ);
      Functor f;

      // Domain decomposition meta data used to skip the sites outside of the
      // active domain (see BlasArg).  All fields must share the same
      // decomposition (enforced in the constructor below), hence only a single
      // (representative) BlasDD is stored.  The meta data is accounted for when
      // sizing the Y and W arrays (see dd_arg_size).
      BlasDDArg dd_arg;

      template <typename V>
      MultiBlasArg(V &x, V &y, V &z, V &w, Functor f, int NYW, int length) :
        kernel_param(dim3(length * warp_split, NYW, x.SiteSubset()), grid_stride ? 1u : work_item_unroll),
        f(f)
      {
        // An argument larger than device::max_constant_size() cannot be passed to
        // the kernel: with QUDA_LARGE_KERNEL_ARG it is passed by value, which is
        // limited to device::max_kernel_arg_size() == device::max_constant_size(),
        // otherwise it is copied into the __constant__ buffer, which has the same
        // limit.  Asserting it here reports an undersized size model at the
        // argument struct, instead of as a failure to resolve device::get_arg in
        // the kernel framework (see check_arg_size in tunable_kernel.h).
        static_assert(sizeof(MultiBlasArg) <= device::max_constant_size(),
                      "MultiBlasArg exceeds the maximum kernel argument size: the size model in max_YW_size must "
                      "account for every argument member (see dd_arg_size for the domain decomposition meta data)");

        if (NYW > NYW_max) errorQuda("NYW = %d greater than maximum size of %d", NYW, NYW_max);

        for (int i = 0; i < NXZ; ++i) {
          this->X[i] = static_cast<ColorSpinorField&>(x[i]);
          if (Functor::use_z) this->Z[i] = static_cast<ColorSpinorField&>(z[i]);
        }
        for (int i = 0; i < NYW; ++i) {
          this->Y[i] = static_cast<ColorSpinorField&>(y[i]);
          if (Functor::use_w) this->W[i] = static_cast<ColorSpinorField&>(w[i]);
        }

        // the geometry is stored in the same form the dslash kernels use (see
        // isActiveSite), i.e. from the full local lattice dimensions and the
        // global coordinate of the local origin
        dd_arg.site_subset = x.SiteSubset();
        // a single-parity field has no parity kernel dimension, so its stored
        // parity is used for the coordinate reconstruction
        dd_arg.field_parity =
          x[0].SiteSubset() == QUDA_PARITY_SITE_SUBSET && x[0].SuggestedParity() == QUDA_ODD_PARITY ? 1 : 0;
        dd_arg.X0h = x[0].full_dim(0) / 2;
        for (int d = 0; d < QUDA_MAX_DIM; d++) {
          dd_arg.dim[d] = x[0].full_dim(d);
          dd_arg.gDim[d] = comm_dim(d) * x[0].full_dim(d);
          dd_arg.commCoord[d] = comm_coord(d) * x[0].full_dim(d);
        }

        // the index a work item carries is the index of a site only when a whole
        // site is unrolled onto it (n is the number of real components it covers);
        // otherwise the site test recovers the site index from the index of the
        // vector the work item covers (see BlasDDArg)
        updateItemSite(dd_arg, n, x[0]);

        // Detect the domain decomposition of the participating fields: they must
        // all describe the same decomposition (see updateDD).  The representative
        // decomposition is a host-side accumulator (it is not part of the kernel
        // argument, see BlasDDArg): a DDParam owns the label array of a block mask
        // and is therefore not trivially copyable.
        DDParam dd_param;
        updateDD(dd_param, dd_arg.dd, x);
        updateDD(dd_param, dd_arg.dd, y);
        updateDD(dd_param, dd_arg.dd, z);
        updateDD(dd_param, dd_arg.dd, w);
      }
    };

    /**
       @brief Generic multi-blas kernel with four loads and up to four stores.
       @param[in,out] arg Argument struct with required meta data
       (input/output fields, functor, etc.)
    */
    template <typename Arg>
    struct MultiBlas_ : KernelOps<op_warp_combine<array<complex<typename Arg::real>, Arg::n / 2>>> {
      const Arg &arg;
      constexpr MultiBlas_(const Arg &arg) : arg(arg) {}
      static constexpr const char *filename() { return KERNEL_FILE; }

      /**
         @brief Multi-BLAS body with optional work-item unroll and warp-split indexing.

         @tparam UnrollCount Compile-time unroll width as \c std::integral_constant<int, N> (\c N >= 1).
         @tparam allthreads If true, all threads in the block enter; out-of-range threads use \a alive to gate loads.

         @param[in] i Base linearized x-domain index before warp layout remapping.
         @param[in] k Index along the NYW (Y/W) batch dimension.
         @param[in] parity Parity or site subset index.
         @param[in] stride Spacing between unrolled indices inside the warp layout: \c i + j*stride for \c j in \c [0, N).
         @param[in] alive When \a allthreads is true, whether this thread should perform loads/stores.

         @return None.
       */
      template <typename UnrollCount = std::integral_constant<int, 1>, bool allthreads = false>
      __device__ __host__ inline void operator()(int i, int k, int parity, int stride, bool alive)
      {
        static_assert(std::is_same_v<UnrollCount, std::integral_constant<int, UnrollCount::value>>,
                      "work-item unroll uses std::integral_constant<int, N> as the template argument");
        constexpr int n = UnrollCount::value;
        static_assert(n >= 1, "unroll count must be positive");

        using vec = array<complex<typename Arg::real>, Arg::n / 2>;

        // partition the warp between grid points and the NXZ update
        constexpr int warp_size = device::warp_size();
        constexpr int warp_split = Arg::warp_split;
        constexpr int vector_site_width = warp_size / warp_split;
        int idx[n];
        int l_idx[n];

#pragma unroll
        for (int j = 0; j < n; j++) {
          const int lane_id = (i + j * stride) % warp_size;
          const int warp_id = (i + j * stride) / warp_size;
          idx[j] = warp_id * (warp_size / warp_split) + lane_id % vector_site_width;
          l_idx[j] = lane_id / vector_site_width;
        }

        // Domain decomposition: the sites outside of the active domain are
        // processed with zero input and produce zero output (see Blas_), so that
        // the multi-BLAS never introduces data outside of the active domain.
        // Since warp-split lanes that share a site also share its activity, the
        // zeroed (not loaded) results combine to zero as required.
        bool active[n];
#pragma unroll
        for (int j = 0; j < n; j++) active[j] = isActiveSite(arg, idx[j], parity);

        vec y[n], w[n];
        if (!allthreads || alive) {
#pragma unroll
          for (int j = 0; j < n; j++) {
            y[j] = {};
            w[j] = {};
            if ((l_idx[j] == 0 || warp_split == 1) && active[j]) {
              if constexpr (Arg::Functor::read.Y) arg.Y[k].load(y[j], idx[j], parity);
              if constexpr (Arg::Functor::read.W) arg.W[k].load(w[j], idx[j], parity);
            }
          }

#pragma unroll
          for (int l_ = 0; l_ < Arg::NXZ; l_ += warp_split) {
            vec x[n], z[n];
#pragma unroll
            for (int j = 0; j < n; j++) {
              x[j] = {};
              z[j] = {};
              const int l = l_ + l_idx[j];
              if ((l < Arg::NXZ || warp_split == 1) && active[j]) {
                if constexpr (Arg::Functor::read.X) arg.X[l].load(x[j], idx[j], parity);
                if constexpr (Arg::Functor::read.Z) arg.Z[l].load(z[j], idx[j], parity);
              }
            }

#pragma unroll
            for (int j = 0; j < n; j++) {
              const int l = l_ + l_idx[j];
              // inactive sites are skipped: their (zeroed) y and w are the result
              if ((l < Arg::NXZ || warp_split == 1) && active[j]) arg.f(x[j], y[j], z[j], w[j], k, l);
            }
          }
        }

        // now combine the results across the warp if needed
#pragma unroll
        for (int j = 0; j < n; j++) {
          if constexpr (Arg::Functor::write.Y) y[j] = warp_combine<warp_split>(y[j]);
          if constexpr (Arg::Functor::write.W) w[j] = warp_combine<warp_split>(w[j]);
        }

        if (!allthreads || alive) {
#pragma unroll
          for (int j = 0; j < n; j++) {
            if (l_idx[j] == 0 || warp_split == 1) {
              if constexpr (Arg::Functor::write.Y) arg.Y[k].save(y[j], idx[j], parity);
              if constexpr (Arg::Functor::write.W) arg.W[k].save(w[j], idx[j], parity);
            }
          }
        }
      }

      /**
         @brief Multi-BLAS entry with default unroll and zero stride (delegates to the unrolled \c operator()).

         @tparam allthreads If true, all threads in the block enter; out-of-range threads use \a alive to gate work.

         @param[in] i Base linearized x-domain index before warp layout remapping.
         @param[in] k Index along the NYW (Y/W) batch dimension.
         @param[in] parity Parity or site subset index.
         @param[in] alive When \a allthreads is true, whether this thread should perform loads/stores.

         @return None.
       */
      template <bool allthreads = false>
      __device__ __host__ inline void operator()(int i, int k, int parity, bool alive = true)
      {
        this->operator()<std::integral_constant<int, 1>, allthreads>(i, k, parity, 0, alive);
      }

      __device__ __host__ inline void prefetch(int i, int j, int k) const
      {
        if constexpr (blas_prefetch_enabled_v) {
          constexpr int warp_size = device::warp_size();
          constexpr int warp_split = Arg::warp_split;
          constexpr int vector_site_width = warp_size / warp_split;
          const int lane_id = i % warp_size;
          const int warp_id = i / warp_size;
          const int idx = warp_id * (warp_size / warp_split) + lane_id % vector_site_width;
          const int l_idx = lane_id / vector_site_width;
          const int nyw = j;
          const int parity = k;

          if (l_idx == 0 || warp_split == 1) {
            if constexpr (Arg::Functor::read.Y) arg.Y[nyw].template prefetch<typename Arg::real, Arg::n / 2>(idx, parity);
            if constexpr (Arg::Functor::read.W) arg.W[nyw].template prefetch<typename Arg::real, Arg::n / 2>(idx, parity);
          }
#pragma unroll
          for (int l_ = 0; l_ < Arg::NXZ; l_ += warp_split) {
            const int l = l_ + l_idx;
            if (l < Arg::NXZ || warp_split == 1) {
              if constexpr (Arg::Functor::read.X) arg.X[l].template prefetch<typename Arg::real, Arg::n / 2>(idx, parity);
              if constexpr (Arg::Functor::read.Z) arg.Z[l].template prefetch<typename Arg::real, Arg::n / 2>(idx, parity);
            }
          }
        }
      }
    };

    template <typename coeff_t_, bool multi_1d_ = false>
    struct MultiBlasFunctor : MultiBlasParam<coeff_t_, false, multi_1d_> {
      using coeff_t = coeff_t_;
      static constexpr bool reducer = false;
      static constexpr bool coeff_mul = true;
      static constexpr bool multi_1d = multi_1d_;

      MultiBlasFunctor(int NXZ, int NYW) : MultiBlasParam<coeff_t, reducer, multi_1d>(NXZ, NYW) {}
    };

    /**
       Functor performing the operations: y[i] = a*x[i] + y[i]
    */
    template <typename real>
    struct multiaxpy_ : public MultiBlasFunctor<real> {
      static constexpr memory_access<1, 1> read{ };
      static constexpr memory_access<0, 1> write{ };
      static constexpr bool use_z = false;
      static constexpr bool use_w = false;
      static constexpr int NXZ_max = 0;
      using MultiBlasFunctor<real>::a;
      multiaxpy_(int NXZ, int NYW) : MultiBlasFunctor<real>(NXZ, NYW) {}

      template <typename T> __device__ __host__ inline void operator()(T &x, T &y, T &, T &, int i, int j) const
      {
#pragma unroll
        for (int k = 0; k < x.size(); k++) y[k] = fma2({a(j, i), a(j, i)}, x[k], y[k]);
      }

      constexpr int flops() const { return 2; }         //! flops per real element
    };

    /**
       Functor to perform the operation y += a * x  (complex-valued)
    */
    template <typename real>
    struct multicaxpy_ : public MultiBlasFunctor<complex<real>> {
      static constexpr memory_access<1, 1> read{ };
      static constexpr memory_access<0, 1> write{ };
      static constexpr bool use_z = false;
      static constexpr bool use_w = false;
      static constexpr int NXZ_max = 0;
      using MultiBlasFunctor<complex<real>>::a;
      multicaxpy_(int NXZ, int NYW) : MultiBlasFunctor<complex<real>>(NXZ, NYW) {}

      template <typename T> __device__ __host__ inline void operator()(T &x, T &y, T &, T &, int i, int j) const
      {
#pragma unroll
        for (int k = 0; k < x.size(); k++) y[k] = cmac(a(j, i), x[k], y[k]);
      }

      constexpr int flops() const { return 4; }         //! flops per real element
    };

    /**
       Functor to perform the operation w = a * x + y
    */
    template <typename real>
    struct multiaxpyz_ : public MultiBlasFunctor<real> {
      static constexpr memory_access<1, 1, 0, 0> read{ };
      static constexpr memory_access<0, 0, 0, 1> write{ };
      static constexpr bool use_z = false;
      static constexpr bool use_w = true;
      static constexpr int NXZ_max = 0;
      using MultiBlasFunctor<real>::a;
      multiaxpyz_(int NXZ, int NYW) : MultiBlasFunctor<real>(NXZ, NYW) {}

      template <typename T> __device__ __host__ inline void operator()(T &x, T &y, T &, T &w, int i, int j) const
      {
#pragma unroll
        for (int k = 0; k < x.size(); k++) {
          if (j == 0) w[k] = y[k];
          w[k] = fma2({a(j, i), a(j, i)}, x[k], w[k]);
        }
      }

      constexpr int flops() const { return 2; }         //! flops per real element
    };

    /**
       Functor to perform the operation w = a * x + y  (complex-valued)
    */
    template <typename real>
    struct multicaxpyz_ : public MultiBlasFunctor<complex<real>> {
      static constexpr memory_access<1, 1, 0, 0> read{ };
      static constexpr memory_access<0, 0, 0, 1> write{ };
      static constexpr bool use_z = false;
      static constexpr bool use_w = true;
      static constexpr int NXZ_max = 0;
      using MultiBlasFunctor<complex<real>>::a;
      multicaxpyz_(int NXZ, int NYW) : MultiBlasFunctor<complex<real>>(NXZ, NYW) {}

      template <typename T> __device__ __host__ inline void operator()(T &x, T &y, T &, T &w, int i, int j) const
      {
#pragma unroll
        for (int k = 0; k < x.size(); k++) {
          if (j == 0) w[k] = y[k];
          w[k] = cmac(a(j, i), x[k], w[k]);
        }
      }

      constexpr int flops() const { return 4; }         //! flops per real element
    };

    /**
       Functor performing the operations: y[i] = a*w[i] + y[i]; w[i] = b*x[i] + c*w[i]
    */
    template <typename real>
    struct multi_axpyBzpcx_ : public MultiBlasFunctor<real, true> {
      static constexpr memory_access<1, 1, 0, 1> read{ };
      static constexpr memory_access<0, 1, 0, 1> write{ };
      static constexpr bool use_z = false;
      static constexpr bool use_w = true;
      static constexpr int NXZ_max = 1; // we never have NXZ > 1 for this kernel
      // this is a multi-1d functor so the coefficients are stored in the struct
      // set max 1-d size equal to max power of two
      static constexpr int N = max_N_multi_1d();
      real a[N];
      real b[N];
      real c[N];
      multi_axpyBzpcx_(int NXZ, int NYW) : MultiBlasFunctor<real, true>(NXZ, NYW) {}

      template <typename T> __device__ __host__ inline void operator()(T &x, T &y, T &, T &w, int i, int) const
      {
#pragma unroll
        for (int k = 0; k < x.size(); k++) {
          y[k] = fma2({a[i], a[i]}, w[k], y[k]);
          w[k] = c[i] * w[k];
          w[k] = fma2({b[i], b[i]}, x[k], w[k]);
        }
      }

      constexpr int flops() const { return 5; }   //! flops per real element
    };

    /**
       Functor performing the operations y[i] = a*x[i] + y[i] and w[i] = b*x[i] + w[i]
    */
    template <typename real>
    struct multi_caxpyBxpz_ : public MultiBlasFunctor<complex<real>, true> {
      static constexpr memory_access<1, 1, 0, 1> read{ };
      static constexpr memory_access<0, 1, 0, 1> write{ };
      static constexpr bool use_z = false;
      static constexpr bool use_w = true;
      static constexpr int NXZ_max = 0;
      static constexpr int N = max_N_multi_1d();
      complex<real> a[N];
      complex<real> b[N];
      complex<real> c[N];
      multi_caxpyBxpz_(int NXZ, int NYW) : MultiBlasFunctor<complex<real>, true>(NXZ, NYW)
      {
        for (int i = 0; i < N; i++) {
          a[i] = 0.0;
          b[i] = 0.0;
          c[i] = 0.0;
        }
      }

      // i loops over NYW, j loops over NXZ
      template <typename T> __device__ __host__ inline void operator()(T &x, T &y, T &, T &w, int, int j) const
      {
#pragma unroll
        for (int k = 0; k < x.size(); k++) {
          y[k] = cmac(a[j], x[k], y[k]);
          w[k] = cmac(b[j], x[k], w[k]);
        }
      }

      constexpr int flops() const { return 8; }   //! flops per real element
    };

  } // namespace blas

} // namespace quda
