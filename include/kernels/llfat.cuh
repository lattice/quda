#pragma once

#include <index_helper.cuh>
#include <gauge_field_order.h>
#include <fast_intdiv.h>
#include <kernel.h>
#include <packed_array.h>

namespace quda {

  template <typename Float_, int nColor_, QudaReconstructType recon>
  struct LinkArg : kernel_param<> {
    using Float = Float_;
    using real = typename mapper<Float>::type;
    static constexpr int nColor = nColor_;
    typedef typename gauge_mapper<Float, QUDA_RECONSTRUCT_NO>::type Link;
    typedef typename gauge_mapper<Float, recon, 18, QUDA_STAGGERED_PHASE_MILC>::type Gauge;

    Link link;
    Gauge u;
    real coeff;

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
      if (u.StaggeredPhase() != QUDA_STAGGERED_PHASE_MILC && u.Reconstruct() != QUDA_RECONSTRUCT_NO)
        errorQuda("Staggered phase type %d not supported", u.StaggeredPhase());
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

  /**
     @return The number of staples computed per site by each stage of the fat-link construction (the z thread dimension)
  */
  constexpr int fatLinkStageWidth(int stage) { return stage == 0 ? 3 : (stage == 1 ? 6 : 1); }

  /**
     Fat-link construction for one direction mu, in three stages:
     stage 0 stores the three 3-staples S3[nu] (nu != mu), stage 1 stores
     the six 5-staples S5[nu][rho] built on them, and stage 2 sums every
     contribution to fat(mu) in registers, computing the Lepage and
     7-staple terms on the fly, and stores each fat link once.
  */
  template <typename Float_, int nColor_, QudaReconstructType recon, int stage_> struct FatLinkArg : kernel_param<> {
    using Float = Float_;
    using real = typename mapper<Float>::type;
    static constexpr int nColor = nColor_;
    static constexpr int stage = stage_;
    using Link = typename gauge_mapper<Float, QUDA_RECONSTRUCT_NO>::type;
    using Gauge = typename gauge_mapper<Float, recon, 18, QUDA_STAGGERED_PHASE_MILC>::type;

    int_fastdiv X[4];       // staple region (the local volume plus half the halo)
    int_fastdiv E[4];       // extended volume
    int border[4];          // border of the staple region in the extended volume
    int_fastdiv inner_X[4]; // local volume
    int inner_border[4];    // border of the local volume in the extended volume
    int odd_bit;

    Link fat;      // output fat link
    Link s3;       // 3-staples, slot nu
    Link s5;       // 5-staples, slot pair index (tensor geometry)
    const Gauge u; // extended input links
    int mu;
    int dir[3];     // the directions != mu
    int pair[6][3]; // (nu, rho, sig) for each 5-staple slot, with sig the remaining direction
    real c1, c3, c5, c7, cL;

    FatLinkArg(GaugeField &fat, GaugeField &s3, GaugeField &s5, const GaugeField &u, int mu, const double *coeff) :
      kernel_param(dim3(1, 2, fatLinkStageWidth(stage))),
      odd_bit((commDimPartitioned(0) + commDimPartitioned(1) + commDimPartitioned(2) + commDimPartitioned(3)) % 2),
      fat(fat),
      s3(s3),
      s5(s5),
      u(u),
      mu(mu),
      c1(coeff[0] - 6.0 * coeff[5]),
      c3(coeff[2]),
      c5(coeff[3]),
      c7(coeff[4]),
      cL(coeff[5])
    {
      if (u.StaggeredPhase() != QUDA_STAGGERED_PHASE_MILC && u.Reconstruct() != QUDA_RECONSTRUCT_NO)
        errorQuda("Staggered phase type %d not supported", u.StaggeredPhase());
      for (int d = 0; d < 4; d++) {
        X[d] = (fat.X()[d] + u.X()[d]) / 2;
        E[d] = u.X()[d];
        border[d] = (E[d] - X[d]) / 2;
        inner_X[d] = fat.X()[d];
        inner_border[d] = (E[d] - inner_X[d]) / 2;
        this->threads.x *= (stage == 2 ? inner_X[d] : X[d]);
      }
      this->threads.x /= 2; // parity is the y dimension
      for (int d = 0, j = 0; d < 4; d++)
        if (d != mu) dir[j++] = d;
      for (int a = 0, k = 0; a < 3; a++)
        for (int b = 0; b < 3; b++)
          if (b != a) {
            pair[k][0] = dir[a];
            pair[k][1] = dir[b];
            pair[k][2] = dir[3 - a - b];
            k++;
          }
    }
  };

  /**
     @brief The sum of the upper and lower staples in direction nu of the
     link m(slot) (which stands in for the mu link), at site x
  */
  template <typename Arg, typename M>
  __device__ __host__ inline auto fatStaple(const Arg &arg, const M &m, int slot, const int x[4], int parity, int nu)
  {
    using Link = Matrix<complex<typename Arg::real>, Arg::nColor>;
    packed_array<int8_t, 4> dx = {};
    Link staple;
    {
      Link a = arg.u(nu, linkIndex(x, arg.E), parity);
      dx[nu]++;
      Link b = m(slot, linkIndexShift(x, dx, arg.E), 1 - parity);
      dx[nu]--;
      dx[arg.mu]++;
      Link c = arg.u(nu, linkIndexShift(x, dx, arg.E), 1 - parity);
      dx[arg.mu]--;
      staple = a * b * conj(c);
    }
    {
      dx[nu]--;
      Link a = arg.u(nu, linkIndexShift(x, dx, arg.E), 1 - parity);
      Link b = m(slot, linkIndexShift(x, dx, arg.E), 1 - parity);
      dx[arg.mu]++;
      Link c = arg.u(nu, linkIndexShift(x, dx, arg.E), parity);
      staple = staple + conj(a) * b * c;
    }
    return staple;
  }

  template <typename Arg> struct ComputeFatLink {
    const Arg &arg;
    constexpr ComputeFatLink(const Arg &arg) : arg(arg) { }
    static constexpr const char *filename() { return KERNEL_FILE; }

    __device__ __host__ void operator()(int x_cb, int parity, int k)
    {
      using Link = Matrix<complex<typename Arg::real>, Arg::nColor>;
      int x[4];

      if constexpr (Arg::stage == 0) {
        getCoords(x, x_cb, arg.X, (parity + arg.odd_bit) % 2);
        for (int d = 0; d < 4; d++) x[d] += arg.border[d];
        const int nu = arg.dir[k];
        arg.s3(nu, linkIndex(x, arg.E), parity) = fatStaple(arg, arg.u, arg.mu, x, parity, nu);
      } else if constexpr (Arg::stage == 1) {
        getCoords(x, x_cb, arg.X, (parity + arg.odd_bit) % 2);
        for (int d = 0; d < 4; d++) x[d] += arg.border[d];
        arg.s5(k, linkIndex(x, arg.E), parity) = fatStaple(arg, arg.s3, arg.pair[k][0], x, parity, arg.pair[k][1]);
      } else {
        getCoords(x, x_cb, arg.inner_X, parity);
        for (int d = 0; d < 4; d++) x[d] += arg.inner_border[d];
        const int e = linkIndex(x, arg.E);

        Link u = arg.u(arg.mu, e, parity);
        Link fat = arg.c1 * u;
        if (arg.c3 != 0 || arg.c5 != 0 || arg.c7 != 0 || arg.cL != 0) {
          // the three stored 3-staples with their Lepage terms, then the six stored 5-staples with their 7-staple
          // terms
          const int n = (arg.c5 != 0 || arg.c7 != 0) ? 9 : 3;
          // Do not unroll: each fatStaple is several fp64 3x3 complex matrix products, and fully unrolling all nine
          // overflows the instruction cache (on GV100 the Lepage case then stalls on instruction fetch and runs 2x
          // slower).  Kept explicit so the compiler's heuristics cannot unroll it.
#pragma unroll 1
          for (int j = 0; j < n; j++) {
            const bool three = j < 3;
            const auto &m = three ? arg.s3 : arg.s5;
            const int slot = three ? arg.dir[j] : j - 3;
            const int nu = three ? slot : arg.pair[j - 3][2];
            const typename Arg::real c = three ? arg.c3 : arg.c5;
            const typename Arg::real c_staple = three ? arg.cL : arg.c7;
            Link s = m(slot, e, parity);
            fat += c * s;
            if (c_staple != 0) fat += c_staple * fatStaple(arg, m, slot, x, parity, nu);
          }
        }
        arg.fat(arg.mu, x_cb, parity) = fat; // x_cb indexes the local volume
      }
    }
  };
}
