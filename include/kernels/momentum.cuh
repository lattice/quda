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

  template <typename Float_, int nColor_, QudaReconstructType recon_>
  struct UpdateMomArg : ReduceArg<array<reduction_t, 2>> {
    using Float = Float_;
    using real = typename mapper<Float>::type;
    static constexpr int nColor = nColor_;
    static constexpr QudaReconstructType recon = recon_;
    typename gauge_mapper<Float, QUDA_RECONSTRUCT_10>::type mom;
    typename gauge_mapper<Float, recon>::type force;
    real coeff;
    int X[4]; // grid dimensions on mom
    int E[4]; // grid dimensions on force (possibly extended)
    int border[4]; //

    UpdateMomArg(GaugeField &mom, real_t coeff, const GaugeField &force) :
      ReduceArg<reduce_t>(dim3(mom.VolumeCB(), 2, 1)), mom(mom), force(force), coeff(static_cast<real>(coeff))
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

#ifdef QUDA_TARGET_OMPTARGET
    static reduce_t reduce_omp(const reduce_t &a, const reduce_t &b)
    {
      auto c = a;
      if (b[0] > a[0]) c[0] = b[0];
      if (b[1] > a[1]) c[1] = b[1];
      return c;
    }
    static reduce_t init_omp() { return reduce_t(); }  // see UpdateMomArg::init().
#endif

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
        Matrix<complex<typename Arg::real>, Arg::nColor> m = arg.mom(d, x_cb, parity);
        Matrix<complex<typename Arg::real>, Arg::nColor> f = arg.force(d, e_cb, parity);

        // project to traceless anti-hermitian prior to taking norm
        makeAntiHerm(f);

        // compute force norms
        const reduce_t force_norm {static_cast<reduction_t>(f.L1()), static_cast<reduction_t>(f.L2())};
        norm = operator()(norm, force_norm);

        m = m + arg.coeff * f;

        // strictly speaking this shouldn't be needed since the
        // momentum should already be traceless anti-hermitian but at
        // present the unit test will fail without this
        makeAntiHerm(m);
        arg.mom(d, x_cb, parity) = m;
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
