#include <gauge_field_order.h>
#include <quda_matrix.h>
#include <array.h>
#include <kernel.h>
#include <reduction_kernel.h>

namespace quda {

  template <typename Float_, int nColor_, QudaReconstructType recon_> struct MomActionArg : ReduceArg<device_reduce_t> {
    using Float = Float_;
    using real = typename mapper<Float>::type;
    static constexpr int nColor = nColor_;
    static constexpr QudaReconstructType recon = recon_;
    const typename gauge_mapper<Float, recon>::type mom;

    MomActionArg(const GaugeField &mom) : ReduceArg<reduce_t>(dim3(mom.VolumeCB(), 2, 1)), mom(mom) { }
  };

  template <typename Arg> struct MomAction : plus<typename Arg::reduce_t> {
    using reduce_t = typename Arg::reduce_t;
    using plus<reduce_t>::operator();
    static constexpr int reduce_block_dim = 2; // x_cb in x, parity in y
    const Arg &arg;
    constexpr MomAction(const Arg &arg) : arg(arg) {}
    static constexpr const char *filename() { return KERNEL_FILE; }

    // calculate the momentum contribution to the action.  This uses the
    // MILC convention where we subtract 4.0 from each matrix norm in
    // order to increase stability
    __device__ __host__ inline reduce_t operator()(reduce_t &action, int x_cb, int parity)
    {
      using matrix = Matrix<complex<typename Arg::real>, Arg::nColor>;

      // loop over direction
      for (int mu=0; mu<4; mu++) {
	const matrix mom = arg.mom(mu, x_cb, parity);

        reduction_t local_sum;
        local_sum = reduction_t(0.5) * reduction_t(mom(0, 0).imag()) * reduction_t(mom(0, 0).imag());
        local_sum += reduction_t(0.5) * reduction_t(mom(1, 1).imag()) * reduction_t(mom(1, 1).imag());
        local_sum += reduction_t(0.5) * reduction_t(mom(2, 2).imag()) * reduction_t(mom(2, 2).imag());
        local_sum += reduction_t(mom(0, 1).real()) * reduction_t(mom(0, 1).real());
        local_sum += reduction_t(mom(0, 1).imag()) * reduction_t(mom(0, 1).imag());
        local_sum += reduction_t(mom(0, 2).real()) * reduction_t(mom(0, 2).real());
        local_sum += reduction_t(mom(0, 2).imag()) * reduction_t(mom(0, 2).imag());
        local_sum += reduction_t(mom(1, 2).real()) * reduction_t(mom(1, 2).real());
        local_sum += reduction_t(mom(1, 2).imag()) * reduction_t(mom(1, 2).imag());
        local_sum -= reduction_t(4);

        action = operator()(action, local_sum);
      }
      return action;
    }
  };

  /**
     Argument for the largest magnitude of the real and imaginary parts
     of a momentum field, read through any gauge order accessor that
     loads a link as a matrix
  */
  template <typename Order_> struct MomAbsMaxArg : ReduceArg<double> {
    using Order = Order_;
    using real = typename Order::real;
    static constexpr int nColor = 3;
    const Order mom;
    const int d_begin; // first direction reduced over
    const int d_end;   // one past the last direction reduced over

    MomAbsMaxArg(const GaugeField &u, const Order &mom, int d) :
      ReduceArg<reduce_t>(dim3(u.VolumeCB(), 2, 1)), mom(mom), d_begin(d < 0 ? 0 : d), d_end(d < 0 ? u.Geometry() : d + 1)
    {
    }
  };

  template <typename Arg> struct MomAbsMax : maximum<typename Arg::reduce_t> {
    using reduce_t = typename Arg::reduce_t;
    using maximum<reduce_t>::operator();
    static constexpr int reduce_block_dim = 2; // x_cb in x, parity in y
    const Arg &arg;
    constexpr MomAbsMax(const Arg &arg) : arg(arg) { }
    static constexpr const char *filename() { return KERNEL_FILE; }

    /**
       Orders that store momentum as 10 reals (e.g., MILC, QDP) load
       the stored values into the first 5 complex elements of the
       matrix without reconstructing it, while a reconstructing order
       (length 18) loads the full anti-hermitian matrix.  Either way
       the largest stored value is the largest element, since the
       stored values are the diagonal and upper-triangular elements.
    */
    __device__ __host__ inline reduce_t operator()(reduce_t &value, int x_cb, int parity)
    {
      using matrix = Matrix<complex<typename Arg::real>, Arg::nColor>;
      for (int d = arg.d_begin; d < arg.d_end; d++) {
        const matrix m = arg.mom(d, x_cb, parity);
        for (int i = 0; i < Arg::Order::length / 2; i++)
          value = operator()(value, static_cast<reduce_t>(fmax(fabs(m(i).real()), fabs(m(i).imag()))));
      }
      return value;
    }
  };

  template <typename Float_, int nColor_, QudaReconstructType recon_, bool per_link = false>
  struct UpdateMomArg : ReduceArg<array<reduction_t, 2>> {
    using Float = Float_;
    using real = typename mapper<Float>::type;
    static constexpr int nColor = nColor_;
    static constexpr QudaReconstructType recon = recon_;
    typename gauge_mapper<Float, QUDA_RECONSTRUCT_10>::type mom;
    typename gauge_mapper<Float, QUDA_RECONSTRUCT_10>::type mom_in; // mom read with its prior fixed-point scale
    typename gauge_mapper<Float, recon, 18, QUDA_STAGGERED_PHASE_NO, QUDA_GHOST_EXCHANGE_INVALID, false,
                          QUDA_NATIVE_GAUGE_ORDER, false, QUDA_INVALID_GEOMETRY, per_link>::type force;
    real coeff;
    bool max_pass; // compute the max element of the updated mom without storing it
    int X[4]; // grid dimensions on mom
    int E[4]; // grid dimensions on force (possibly extended)
    int border[4]; //

    /**
       @param[in,out] mom Momentum field written (with its current scale)
       @param[in] mom_in Alias of mom read (with the scale it was last written with)
       @param[in] coeff Force coefficient
       @param[in] force Force field
       @param[in] max_pass Whether to only compute the largest element of the result
    */
    UpdateMomArg(GaugeField &mom, const GaugeField &mom_in, real_t coeff, const GaugeField &force, bool max_pass) :
      ReduceArg<reduce_t>(dim3(mom.VolumeCB(), 2, 1)),
      mom(mom),
      mom_in(mom_in),
      force(force),
      coeff(static_cast<real>(coeff)),
      max_pass(max_pass)
    {
      for (int dir=0; dir<4; ++dir) {
        X[dir] = mom.X()[dir];
        E[dir] = force.X()[dir];
        border[dir] = force.R()[dir];
      }
    }
  };

  template <typename Arg> struct MomUpdate : maximum<typename Arg::reduce_t> {
    using reduce_t = typename Arg::reduce_t;
    using maximum<reduce_t>::operator();
    static constexpr int reduce_block_dim = 2; // x_cb in x, parity in y
    const Arg &arg;
    constexpr MomUpdate(const Arg &arg) : arg(arg) {}
    static constexpr const char *filename() { return KERNEL_FILE; }

    // calculate the momentum contribution to the action.  This uses the
    // MILC convention where we subtract 4.0 from each matrix norm in
    // order to increase stability
    __device__ __host__ inline reduce_t operator()(reduce_t &norm, int x_cb, int parity)
    {
      int x[4];
      getCoords(x, x_cb, arg.X, parity);
      for (int d=0; d<4; d++) x[d] += arg.border[d];
      int e_cb = linkIndex(x, arg.E);

#pragma unroll
      for (int d=0; d<4; d++) {
        Matrix<complex<typename Arg::real>, Arg::nColor> m = arg.mom_in(d, x_cb, parity);
        Matrix<complex<typename Arg::real>, Arg::nColor> f = arg.force(d, e_cb, parity);

        // project to traceless anti-hermitian prior to taking norm
        makeAntiHerm(f);

        // compute force norms (not needed for the max pass)
        if (!arg.max_pass) {
          const reduce_t force_norm {static_cast<reduction_t>(f.L1()), static_cast<reduction_t>(f.L2())};
          norm = operator()(norm, force_norm);
        }

        m = m + arg.coeff * f;

        // strictly speaking this shouldn't be needed since the
        // momentum should already be traceless anti-hermitian but at
        // present the unit test will fail without this
        makeAntiHerm(m);
        if (arg.max_pass) {
          typename Arg::real m_max = 0.0;
#pragma unroll
          for (int i = 0; i < Arg::nColor; i++)
#pragma unroll
            for (int j = 0; j < Arg::nColor; j++)
              m_max = max(m_max, max(abs(m(i, j).real()), abs(m(i, j).imag())));
          norm = operator()(norm, reduce_t {static_cast<reduction_t>(m_max), static_cast<reduction_t>(0)});
        } else {
          arg.mom(d, x_cb, parity) = m;
        }
      }
      return norm;
    }
  };

  template <typename Float_, int nColor_, QudaReconstructType recon>
  struct ApplyUArg : kernel_param<>
  {
    using Float = Float_;
    using real = typename mapper<Float>::type;
    static constexpr int nColor = nColor_;
    typename gauge_mapper<Float, QUDA_RECONSTRUCT_NO>::type force;
    const typename gauge_mapper<Float, recon>::type U;
    int X[4]; // grid dimensions
    ApplyUArg(GaugeField &force, const GaugeField &U) :
      kernel_param(dim3(U.VolumeCB(), 2, 1)),
      force(force),
      U(U)
    {
      for (int dir=0; dir<4; ++dir) X[dir] = U.X()[dir];
    }
  };

  template <typename Arg> struct ApplyU
  {
    const Arg &arg;
    constexpr ApplyU(const Arg &arg) : arg(arg) {}
    static constexpr const char *filename() { return KERNEL_FILE; }

    __device__ __host__ inline void operator()(int x_cb, int parity)
    {
      using mat = Matrix<complex<typename Arg::real>, Arg::nColor>;

      for (int d=0; d<4; d++) {
        mat f = arg.force(d, x_cb, parity);
        mat u = arg.U(d, x_cb, parity);

        f = u * f;

        arg.force(d, x_cb, parity) = f;
      }
    }
  };

}
