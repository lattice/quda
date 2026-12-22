#pragma once

#include <index_helper.cuh>
#include <gauge_field_order.h>
#include <fast_intdiv.h>
#include <kernel.h>
#include <packed_array.h>

namespace quda {

  /**
     @brief Staggered phase convention of the input-link accessor: reconstruct 12 links carry the MILC
     phases implicitly, while reconstruct 13 links (such as the resident W, which is U(3)) store
     their phase
   */
  template <QudaReconstructType recon>
  constexpr QudaStaggeredPhase llfat_phase
    = recon == QUDA_RECONSTRUCT_13 ? QUDA_STAGGERED_PHASE_NO : QUDA_STAGGERED_PHASE_MILC;

  /**
     @brief Check that the input links' phase convention is the one their accessor assumes
   */
  inline void checkLlfatPhase(const GaugeField &u)
  {
    if (u.Reconstruct() == QUDA_RECONSTRUCT_12 && u.StaggeredPhase() != QUDA_STAGGERED_PHASE_MILC)
      errorQuda("Staggered phase type %d not supported for reconstruct 12", u.StaggeredPhase());
    if (u.Reconstruct() == QUDA_RECONSTRUCT_13 && u.StaggeredPhase() != QUDA_STAGGERED_PHASE_NO)
      errorQuda("Reconstruct 13 links must store their phase (have staggered phase type %d)", u.StaggeredPhase());
  }

  /**
     @tparam recon Reconstruct of the input links
     @tparam recon_out Reconstruct of the output links
     @tparam phase_out Staggered phase convention of the output accessor (matters for reconstruct 9)
   */
  template <typename Float_, int nColor_, QudaReconstructType recon,
            QudaReconstructType recon_out = QUDA_RECONSTRUCT_NO, QudaStaggeredPhase phase_out = QUDA_STAGGERED_PHASE_NO>
  struct LinkArg : kernel_param<> {
    using Float = Float_;
    using real = typename mapper<Float>::type;
    static constexpr int nColor = nColor_;
    typedef typename gauge_mapper<Float, recon_out, 18, phase_out>::type Link;
    typedef typename gauge_mapper<Float, recon, 18, llfat_phase<recon>>::type Gauge;

    Link link;
    Gauge u;
    real coeff;
    bool accumulate = false; /** Whether the one-link term is added to the link, rather than overwriting it */

    int_fastdiv X[4];
    int_fastdiv E[4];
    int border[4];

    /** This keeps track of any parity changes that result in using a
    radius of 1 for the extended border (the staple computations use
    such an extension, and if an odd number of dimensions are
    partitioned then we have to correct for this when computing the local index */
    int odd_bit;

    LinkArg(GaugeField &link, const GaugeField &u, real_t coeff) :
      kernel_param(dim3(link.VolumeCB(), 2, 4)), link(link), u(u), coeff(static_cast<real>(coeff))
    {
      checkLlfatPhase(u);
      for (int d=0; d<4; d++) {
        X[d] = link.X()[d];
        E[d] = u.X()[d];
        border[d] = (E[d] - X[d]) / 2;
      }
    }
  };

  template <int dir, typename Arg>
  __device__ void longLinkDir(const Arg &arg, int idx, int parity) {
    int x[4];
    int dx[4] = {0, 0, 0, 0};

    getCoords(x, idx, arg.X, parity);
    for (int d=0; d<4; d++) x[d] += arg.border[d];

    using Link = Matrix<complex<typename Arg::real>, Arg::nColor>;

    Link a = arg.u(dir, linkIndex(x, arg.E), parity);

    dx[dir]++;
    Link b = arg.u(dir, linkIndexShift(x, dx, arg.E), 1-parity);

    dx[dir]++;
    Link c = arg.u(dir, linkIndexShift(x, dx, arg.E), parity);
    dx[dir]-=2;

    arg.link(dir, idx, parity) = arg.coeff * a * b * c;
  }

  template <typename Arg> struct ComputeLongLink
  {
    const Arg &arg;
    constexpr ComputeLongLink(const Arg &arg) : arg(arg) {}
    static constexpr const char* filename() { return KERNEL_FILE; }

    __device__ __host__ void operator()(int x_cb, int parity, int dir)
    {
      switch(dir) {
      case 0: longLinkDir<0>(arg, x_cb, parity); break;
      case 1: longLinkDir<1>(arg, x_cb, parity); break;
      case 2: longLinkDir<2>(arg, x_cb, parity); break;
      case 3: longLinkDir<3>(arg, x_cb, parity); break;
      }
    }
  };

  template <typename Arg> struct ComputeOneLink
  {
    const Arg &arg;
    constexpr ComputeOneLink(const Arg &arg) : arg(arg) {}
    static constexpr const char* filename() { return KERNEL_FILE; }

    __device__ __host__ void operator()(int x_cb, int parity, int dir)
    {
      int x[4];
      getCoords(x, x_cb, arg.X, parity);
      for (int d=0; d<4; d++) x[d] += arg.border[d];

      using Link = Matrix<complex<typename Arg::real>, Arg::nColor>;

      Link a = arg.u(dir, linkIndex(x,arg.E), parity);
      Link f = arg.coeff * a;
      if (arg.accumulate) {
        Link f0 = arg.link(dir, x_cb, parity);
        f += f0;
      }
      arg.link(dir, x_cb, parity) = f;
    }
  };

  template <typename Float_, int nColor_, QudaReconstructType recon, QudaReconstructType recon_mu, bool save_staple_>
  struct StapleArg : kernel_param<> {
    using Float = Float_;
    using real = typename mapper<Float>::type;
    using Link = typename gauge_mapper<Float, QUDA_RECONSTRUCT_NO>::type;
    using Gauge = typename gauge_mapper<Float, recon, 18, llfat_phase<recon>>::type;
    using MuLink = typename gauge_mapper<Float, recon_mu, 18, llfat_phase<recon_mu>>::type;
    static constexpr int nColor = nColor_;
    static constexpr bool save_staple = save_staple_;

    int_fastdiv X[4];
    int_fastdiv E[4];
    int border[4];

    int_fastdiv inner_X[4];
    int inner_border[4];

    Link fat;
    Link staple;
    MuLink mulink;
    Gauge u;
    real coeff;

    int nu;
    int mu_map[4];

    /** This keeps track of any parity changes that result in using a
    radius of 1 for the extended border (the staple computations use
    such an extension, and if an odd number of dimensions are
    partitioned then we have to correct for this when computing the local index */
    int odd_bit;

    StapleArg(GaugeField &fat, GaugeField &staple, const GaugeField &mulink, const GaugeField &u, real_t coeff, int nu,
              int mu_map[4]) :
      kernel_param(dim3(1, 2, 1)),
      fat(fat),
      staple(staple),
      mulink(mulink),
      u(u),
      coeff(static_cast<real>(coeff)),
      nu(nu),
      odd_bit((commDimPartitioned(0) + commDimPartitioned(1) + commDimPartitioned(2) + commDimPartitioned(3)) % 2)
    {
      for (int d=0; d<4; d++) {
        X[d] = (fat.X()[d] + u.X()[d]) / 2;
        E[d] = u.X()[d];
        border[d] = (E[d] - X[d]) / 2;
        this->threads.x *= X[d];

        inner_X[d] = fat.X()[d];
        inner_border[d] = (E[d] - inner_X[d]) / 2;

        this->mu_map[d] = mu_map[d];
      }
      this->threads.x /= 2; // account for parity in y dimension
    }
  };

  template <typename Arg>
  __device__ inline void computeStaple(Matrix<complex<typename Arg::real>, Arg::nColor> &staple, const Arg &arg,
                                       int x[], int parity, int mu, int nu)
  {
    using Link = Matrix<complex<typename Arg::real>, Arg::nColor>;
    packed_array<int8_t, 4> dx = {};

    /* Computes the upper staple :
     *                 mu (B)
     *               +-------+
     *       nu	   |	   |
     *	     (A)   |	   |(C)
     *		   X	   X
     */
    {
      /* load matrix A*/
      Link a = arg.u(nu, linkIndex(x, arg.E), parity);

      /* load matrix B*/
      dx[nu]++;
      Link b = arg.mulink(mu, linkIndexShift(x, dx, arg.E), 1-parity);
      dx[nu]--;

      /* load matrix C*/
      dx[mu]++;
      Link c = arg.u(nu, linkIndexShift(x, dx, arg.E), 1-parity);
      dx[mu]--;

      staple = a * b * conj(c);
    }

    /* Computes the lower staple :
     *                 X       X
     *           nu    |       |
     *	         (A)   |       | (C)
     *		       +-------+
     *                  mu (B)
     */
    {
      /* load matrix A*/
      dx[nu]--;
      Link a = arg.u(nu, linkIndexShift(x, dx, arg.E), 1-parity);

      /* load matrix B*/
      Link b = arg.mulink(mu, linkIndexShift(x, dx, arg.E), 1-parity);

      /* load matrix C*/
      dx[mu]++;
      Link c = arg.u(nu, linkIndexShift(x, dx, arg.E), parity);
      dx[mu]--;
      dx[nu]++;

      staple = staple + conj(a)*b*c;
    }
  }

  template <typename Arg> struct ComputeStaple
  {
    const Arg &arg;
    constexpr ComputeStaple(const Arg &arg) : arg(arg) {}
    static constexpr const char* filename() { return KERNEL_FILE; }

    __device__ __host__ void operator()(int x_cb, int parity, int mu_idx)
    {
      int mu;
      switch(mu_idx) {
      case 0: mu = arg.mu_map[0]; break;
      case 1: mu = arg.mu_map[1]; break;
      case 2: mu = arg.mu_map[2]; break;
      }

      int x[4];
      getCoords(x, x_cb, arg.X, (parity+arg.odd_bit)%2);
      for (int d=0; d<4; d++) x[d] += arg.border[d];

      using Link = Matrix<complex<typename Arg::real>, Arg::nColor>;
      Link staple;
      computeStaple(staple, arg, x, parity, mu, arg.nu);

      // exclude inner halo
      if ( !(x[0] < arg.inner_border[0] || x[0] >= arg.inner_X[0] + arg.inner_border[0] ||
             x[1] < arg.inner_border[1] || x[1] >= arg.inner_X[1] + arg.inner_border[1] ||
             x[2] < arg.inner_border[2] || x[2] >= arg.inner_X[2] + arg.inner_border[2] ||
             x[3] < arg.inner_border[3] || x[3] >= arg.inner_X[3] + arg.inner_border[3]) ) {
        // convert to inner coords
        int inner_x[] = {x[0]-arg.inner_border[0], x[1]-arg.inner_border[1], x[2]-arg.inner_border[2], x[3]-arg.inner_border[3]};
        Link fat = arg.fat(mu, linkIndex(inner_x, arg.inner_X), parity);
        fat += arg.coeff * staple;
        arg.fat(mu, linkIndex(inner_x, arg.inner_X), parity) = fat;
      }

      if (arg.save_staple) arg.staple(mu, linkIndex(x, arg.E), parity) = staple;
    }
  };

}
