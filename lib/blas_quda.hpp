#pragma once

#include <blas_quda.h>
#include <color_spinor_field.h>
#include <tunable_nd.h>
#include <kernels/blas_core.cuh>

namespace quda {

  namespace blas {

    template <template <typename real> class Functor, typename store_t, typename y_store_t, int nSpin, typename coeff_t>
    class Blas : public TunableKernel3D_base<grid_stride>
    {
      using real = typename mapper<y_store_t>::type;
      Functor<real> f;
      const int nParity; // for composite fields this includes the number of composites

      coeff_t a, b, c;
      cvector_ref<ColorSpinorField> &x, &y, &z, &w, &v;

      bool tuneSharedBytes() const override { return false; }
      // for these streaming kernels, there is no need to tune the grid size, just use max
      unsigned int minGridSize() const override { return maxGridSize(); }

      /**
         @brief Minimum x-domain length (in sites) required for one active thread per logical work item.

         Derived from field length, parity count, spin/site unroll, and device vector widths so tuning does not
         under-provision threads relative to the packed workload.

         @return Minimum \c threads.x for the 3D launch (length along the primary BLAS dimension).
       */
      unsigned minThreads() const override
      {
        using device_store_t = typename device_type_mapper<store_t>::type;
        using device_y_store_t = typename device_type_mapper<y_store_t>::type;
        constexpr bool site_unroll
          = !std::is_same<device_store_t, device_y_store_t>::value || isFixed<device_store_t>::value
          || (spinor_bitpack() && nSpin == 1 && std::is_same_v<device_store_t, float>);
        constexpr int N = n_vector<device_store_t, true>(nSpin, site_unroll);
        constexpr int M = site_unroll ? (nSpin == 4 ? 24 : 6) : N; // real numbers per thread
        return x.Length() / (nParity * M);
      }

    public:
      /**
         @brief Construct a tunable single-BLAS launcher, validate fields, extend scalar coeffs, and enqueue the kernel.

         @param[in] a Per-RHS or broadcast coefficients for the x-like combination (type \c coeff_t).
         @param[in] b Per-RHS or broadcast coefficients for the y-like combination.
         @param[in] c Per-RHS or broadcast coefficients for the z-like combination.
         @param[in] x Reference to a vector of X (and matching Z/W) fields.
         @param[in] y Reference to a vector of Y (and matching V) fields.
         @param[in] z Reference to a vector of Z fields.
         @param[in] w Reference to a vector of W fields.
         @param[in] v Reference to a vector of V fields.

         @return None.
       */
      template <typename Vx, typename Vy, typename Vz, typename Vw, typename Vv>
      Blas(const coeff_t &a, const coeff_t &b, const coeff_t &c, Vx &x, Vy &y, Vz &z, Vw &w, Vv &v) :
        TunableKernel3D_base<grid_stride>(x[0], x.size(),
                                          (x[0].IsComposite() ? x[0].CompositeDim() : 1) * x.SiteSubset()),
        f(a, b, c),
        nParity(vector_length_z),
        a(a),
        b(b),
        c(c),
        x(reinterpret_cast<cvector_ref<ColorSpinorField> &>(x)),
        y(reinterpret_cast<cvector_ref<ColorSpinorField> &>(y)),
        z(reinterpret_cast<cvector_ref<ColorSpinorField> &>(z)),
        w(reinterpret_cast<cvector_ref<ColorSpinorField> &>(w)),
        v(reinterpret_cast<cvector_ref<ColorSpinorField> &>(v))
      {
        if (a.size() != x.size()) this->a.resize(x.size(), a.size() == 1 ? a[0] : 0.0);
        if (b.size() != x.size()) this->b.resize(x.size(), b.size() == 1 ? b[0] : 0.0);
        if (c.size() != x.size()) this->c.resize(x.size(), c.size() == 1 ? c[0] : 0.0);
        check_size(this->a, this->b, this->c, x, y, z, w, v);
        checkLocation(x, y, z, w, v);
        checkLength(x, y, z, w, v);
        auto x_prec = checkPrecision(x, z, w);
        auto y_prec = checkPrecision(y, v);
        auto x_order = checkOrder(x, z, w);
        auto y_order = checkOrder(y, v);
        if (sizeof(store_t) != x_prec) errorQuda("Expected precision %lu but received %d", sizeof(store_t), x_prec);
        if (sizeof(y_store_t) != y_prec) errorQuda("Expected precision %lu but received %d", sizeof(y_store_t), y_prec);
        if (x_prec == y_prec && x_order != y_order) errorQuda("Orders %d %d do not match", x_order, y_order);

        if (x_prec != y_prec) {
          strcat(aux, ",");
          strcat(aux, y.AuxString().c_str());
        }
        setRHSstring(aux, x.size());
        if (location == QUDA_CUDA_FIELD_LOCATION) {
          blas_tune_aux_prefetch(aux);
          blas_tune_aux_work_item_unroll(aux, blas_unroll);
          if constexpr (grid_stride) { strcat(aux, ",grid_stride"); }
        }

        apply(device::get_default_stream());
      }

      TuneKey tuneKey() const override { return TuneKey(vol, typeid(f).name(), aux); }

      void apply(const qudaStream_t &stream) override
      {
        constexpr bool site_unroll_check = !std::is_same<store_t, y_store_t>::value || isFixed<store_t>::value
          || (spinor_bitpack() && nSpin == 1 && std::is_same_v<store_t, float>);
        if (site_unroll_check && (x.Ncolor() != 3 || x.Nspin() == 2))
          errorQuda("site unroll not supported for nSpin = %d nColor = %d", x.Nspin(), x.Ncolor());

        if (location == QUDA_CUDA_FIELD_LOCATION) {
          // Double is always kept instantiable so CPU fields work even when GPU
          // double is disabled (see the CPU branch below). But there's no need to
          // actually build the GPU kernel for that case: error out at compile time
          // instead of redundantly compiling a device kernel already built for
          // whichever precision is actually enabled.
          if constexpr ((std::is_same_v<store_t, double> || std::is_same_v<y_store_t, double>)&&!is_enabled(
                          QUDA_DOUBLE_PRECISION)) {
            errorQuda("QUDA_PRECISION=%d does not enable double precision on the GPU", QUDA_PRECISION);
          } else {
            if (site_unroll_check) checkNative(x, y, z, w, v); // require native order when using site_unroll
            using device_real_t = typename mapper<y_store_t>::type;
            Functor<device_real_t> f_(a, b, c);

            constexpr int N = n_vector<store_t, true>(nSpin, site_unroll_check);
            constexpr int Ny = n_vector<y_store_t, true>(nSpin, site_unroll_check);
            constexpr int M = site_unroll_check ? (nSpin == 4 ? 24 : 6) : N; // real numbers per thread
            const int threads = x.Length() / (nParity * M);

            TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
            BlasArg<device_real_t, M, store_t, N, y_store_t, Ny, decltype(f_)> arg(x, y, z, w, v, f_, threads, nParity);
            launch<Blas_>(tp, stream, arg);
          }
        } else {
          if (checkOrder(x, y, z, w, v) != QUDA_SPACE_SPIN_COLOR_FIELD_ORDER)
            errorQuda("CPU Blas functions expect AoS field order");

          using host_store_t = typename host_type_mapper<store_t>::type;
          using host_y_store_t = typename host_type_mapper<y_store_t>::type;
          using host_real_t = typename mapper<host_y_store_t>::type;
          Functor<host_real_t> f_(a, b, c);

          // redefine site_unroll with host_store types to ensure we have correct N/Ny/M values 
          constexpr bool site_unroll = !std::is_same<host_store_t, host_y_store_t>::value || isFixed<host_store_t>::value
          || (spinor_bitpack() && nSpin == 1 && std::is_same_v<host_store_t, float>);
          constexpr int N = n_vector<host_store_t, false>(nSpin, site_unroll);
          constexpr int Ny = n_vector<host_y_store_t, false>(nSpin, site_unroll);
          constexpr int M = N; // if site unrolling then M=N will be 24/6, e.g., full AoS
          const int threads = x.Length() / (nParity * M);

          TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
          BlasArg<host_real_t, M, host_store_t, N, host_y_store_t, Ny, decltype(f_)> arg(x, y, z, w, v, f_, threads, nParity);

          launch_host<Blas_>(tp, stream, arg);
        }
      }

      void preTune() override
      {
        if (f.write.X) x.backup();
        if (f.write.Y) y.backup();
        if (f.write.Z) z.backup();
        if (f.write.W) w.backup();
        if (f.write.V) v.backup();
      }

      void postTune() override
      {
        if (f.write.X) x.restore();
        if (f.write.Y) y.restore();
        if (f.write.Z) z.restore();
        if (f.write.W) w.restore();
        if (f.write.V) v.restore();
      }

      bool advanceTuneParam(TuneParam &param) const override
      {
        return location == QUDA_CPU_FIELD_LOCATION ? false : Tunable::advanceTuneParam(param);
      }

      long long flops() const override { return f.flops() * x.Length() * x.size(); }
      long long bytes() const override
      {
        return (f.read.X + f.write.X) * x.Bytes() + (f.read.Y + f.write.Y) * y.Bytes() +
          (f.read.Z + f.write.Z) * z.Bytes() + (f.read.W + f.write.W) * w.Bytes() + (f.read.V + f.write.V) * v.Bytes();
      }
    };

    // split the fields and recurse if needed
    template <typename store_t, template <typename real> class Functor, bool mixed, typename coeff_t, typename X,
              typename Y, typename Z, typename W, typename V>
    void instantiateBlas(const coeff_t &a, const coeff_t &b, const coeff_t &c, X &x, Y &y, Z &z, W &w, V &v)
    {
      // besides being a no-op, this keeps a non-recursive path that returns
      // for builds where the instantiation below is entirely disabled at
      // compile time, e.g., a build with no nSpin enabled: without it the
      // compiler flags the splitting below as infinite recursion
      if (x.size() == 0) return;

      if (x.size() > get_max_multi_rhs()) {
        instantiateBlas<store_t, Functor, mixed, coeff_t, X, Y, Z, W, V>(
          a, b, c, {x.begin(), x.begin() + x.size() / 2}, {y.begin(), y.begin() + y.size() / 2},
          {z.begin(), z.begin() + z.size() / 2}, {w.begin(), w.begin() + w.size() / 2},
          {v.begin(), v.begin() + v.size() / 2});
        instantiateBlas<store_t, Functor, mixed, coeff_t, X, Y, Z, W, V>(
          a, b, c, {x.begin() + x.size() / 2, x.end()}, {y.begin() + y.size() / 2, y.end()},
          {z.begin() + z.size() / 2, z.end()}, {w.begin() + w.size() / 2, w.end()}, {v.begin() + v.size() / 2, v.end()});
        return;
      }

      instantiate<Functor, Blas, mixed, coeff_t, store_t>(a, b, c, x, y, z, w, v);
    }

    template <typename store_t>
    void axpbyz_impl(cvector<real_t> &a, cvector_ref<const ColorSpinorField> &x, cvector<real_t> &b,
                     cvector_ref<const ColorSpinorField> &y, cvector_ref<ColorSpinorField> &z)
    {
      instantiateBlas<store_t, axpbyz_, true>(a, b, cvector<real_t>(), x, y, x, x, z);
    }

    template <typename store_t>
    void axy_impl(cvector<complex_t> &a, cvector_ref<const ColorSpinorField> &x, cvector_ref<ColorSpinorField> &y)
    {
      instantiateBlas<store_t, axy_, false>(a, cvector<complex_t>(), cvector<complex_t>(), x, y, y, y, y);
    }

    template <typename store_t>
    void caxpyz_impl(cvector<complex_t> &a, cvector_ref<const ColorSpinorField> &x,
                     cvector_ref<const ColorSpinorField> &y, cvector_ref<ColorSpinorField> &z)
    {
      instantiateBlas<store_t, caxpyz_, true>(a, cvector<complex_t>(), cvector<complex_t>(), x, y, x, x, z);
    }

    template <typename store_t>
    void caxpby_impl(cvector<complex_t> &a, cvector_ref<const ColorSpinorField> &x, cvector<complex_t> &b,
                     cvector_ref<ColorSpinorField> &y)
    {
      instantiateBlas<store_t, caxpby_, false>(a, b, cvector<complex_t>(), x, y, x, x, y);
    }

    template <typename store_t>
    void axpbypczw_impl(cvector<real_t> &a, cvector_ref<const ColorSpinorField> &x, cvector<real_t> &b,
                        cvector_ref<const ColorSpinorField> &y, cvector<real_t> &c,
                        cvector_ref<const ColorSpinorField> &z, cvector_ref<ColorSpinorField> &w)
    {
      instantiateBlas<store_t, axpbypczw_, false>(a, b, c, x, y, z, w, y);
    }

    template <typename store_t>
    void caxpbypzw_impl(cvector<complex_t> &a, cvector_ref<const ColorSpinorField> &x, cvector<complex_t> &b,
                        cvector_ref<const ColorSpinorField> &y, cvector_ref<const ColorSpinorField> &z,
                        cvector_ref<ColorSpinorField> &w)
    {
      instantiateBlas<store_t, caxpbypzw_, false>(a, b, cvector<complex_t>(), x, y, z, x, w);
    }

    template <typename store_t>
    void axpyBzpcx_impl(cvector<real_t> &a, cvector_ref<ColorSpinorField> &x, cvector_ref<ColorSpinorField> &y,
                        cvector<real_t> &b, cvector_ref<const ColorSpinorField> &z, cvector<real_t> &c)
    {
      instantiateBlas<store_t, axpyBzpcx_, true>(a, b, c, x, y, z, x, y);
    }

    template <typename store_t>
    void axpyZpbx_impl(cvector<real_t> &a, cvector_ref<ColorSpinorField> &x, cvector_ref<ColorSpinorField> &y,
                       cvector_ref<const ColorSpinorField> &z, cvector<real_t> &b)
    {
      instantiateBlas<store_t, axpyZpbx_, true>(a, b, cvector<real_t>(), x, y, z, x, y);
    }

    template <typename store_t>
    void caxpyBzpx_impl(cvector<complex_t> &a, cvector_ref<ColorSpinorField> &x, cvector_ref<ColorSpinorField> &y,
                        cvector<complex_t> &b, cvector_ref<const ColorSpinorField> &z)
    {
      instantiateBlas<store_t, caxpyBzpx_, true>(a, b, cvector<complex_t>(), x, y, z, x, y);
    }

    template <typename store_t>
    void caxpyBxpz_impl(cvector<complex_t> &a, cvector_ref<const ColorSpinorField> &x, cvector_ref<ColorSpinorField> &y,
                        cvector<complex_t> &b, cvector_ref<ColorSpinorField> &z)
    {
      instantiateBlas<store_t, caxpyBxpz_, true>(a, b, cvector<complex_t>(), x, y, z, x, y);
    }

    template <typename store_t>
    void caxpbypzYmbw_impl(cvector<complex_t> &a, cvector_ref<const ColorSpinorField> &x, cvector<complex_t> &b,
                           cvector_ref<ColorSpinorField> &y, cvector_ref<ColorSpinorField> &z,
                           cvector_ref<const ColorSpinorField> &w)
    {
      instantiateBlas<store_t, caxpbypzYmbw_, false>(a, b, cvector<complex_t>(), x, y, z, w, y);
    }

    template <typename store_t>
    void cabxpyAx_impl(cvector<real_t> &ar, cvector<complex_t> &b, cvector_ref<ColorSpinorField> &x,
                       cvector_ref<ColorSpinorField> &y)
    {
      vector<complex_t> a(ar.size());
      for (auto i = 0u; i < ar.size(); i++) a[i] = complex_t(ar[i]);
      instantiateBlas<store_t, cabxpyAx_, false>(a, b, cvector<complex_t>(), x, y, x, x, y);
    }

    template <typename store_t>
    void caxpyXmaz_impl(cvector<complex_t> &a, cvector_ref<ColorSpinorField> &x, cvector_ref<ColorSpinorField> &y,
                        cvector_ref<const ColorSpinorField> &z)
    {
      instantiateBlas<store_t, caxpyxmaz_, false>(a, cvector<complex_t>(), cvector<complex_t>(), x, y, z, x, y);
    }

    template <typename store_t>
    void caxpyXmazMR_impl(cvector<real_t> &a, cvector_ref<ColorSpinorField> &x, cvector_ref<ColorSpinorField> &y,
                          cvector_ref<const ColorSpinorField> &z)
    {
      // Blas (unlike Reduce/MultiReduce) derives from TunableKernel3D_base, not
      // TunableReduction2D/TunableMultiReduction, so it never goes through
      // TunableReduction2D::launch_device's automatic per-TU RFA bin init.
      // caxpyxmazMR_'s conv() reads this TU's bin_device_buffer directly (via
      // the async-reduction completion path, not ReduceArg::complete()), so
      // this call must stay in the precision .cu (via this _impl), not the
      // host dispatch .cpp.
      reducer::init_rfa_device_bins<device_reduce_t>();
      instantiateBlas<store_t, caxpyxmazMR_, false>(a, cvector<real_t>(), cvector<real_t>(), x, y, z, y, y);
    }

    template <typename store_t>
    void tripleCGUpdate_impl(cvector<real_t> &a, cvector<real_t> &b, cvector_ref<const ColorSpinorField> &x,
                             cvector_ref<ColorSpinorField> &y, cvector_ref<ColorSpinorField> &z,
                             cvector_ref<ColorSpinorField> &w)
    {
      instantiateBlas<store_t, tripleCGUpdate_, true>(a, b, cvector<real_t>(), x, y, z, w, y);
    }

  } // namespace blas

} // namespace quda
