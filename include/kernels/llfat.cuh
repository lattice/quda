#pragma once

#include <index_helper.cuh>
#include <gauge_field_order.h>
#include <fast_intdiv.h>
#include <kernel.h>
#include <packed_array.h>
#include <thread_local_cache.h>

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

  /**
     Staged fat-link construction (the design of lattice/quda#1677) for one direction mu in three stages.
     Stage 0 stores the three 3-staples S3[nu] (nu != mu), stage 1 stores the six 5-staples
     S5[nu][rho] built on them, and stage 2 sums every contribution to fat(mu) in registers,
     computing the Lepage and 7-staple terms on the fly, and stores each fat link once.
  */
  constexpr int fatLinkStageWidth(int stage) { return stage == 0 ? 3 : (stage == 1 ? 6 : 1); }

  template <typename Float_, int nColor_, QudaReconstructType recon, int stage_> struct FatLinkArg : kernel_param<> {
    using Float = Float_;
    using real = typename mapper<Float>::type;
    static constexpr int nColor = nColor_;
    static constexpr int stage = stage_;
    using Link = typename gauge_mapper<Float, QUDA_RECONSTRUCT_NO>::type;
    using Gauge = typename gauge_mapper<Float, recon, 18, llfat_phase<recon>>::type;

    int_fastdiv X[4];       // staple region (the local volume plus half the halo)
    int_fastdiv E[4];       // extended volume
    int border[4];          // border of the staple region in the extended volume
    int_fastdiv inner_X[4]; // local volume
    int inner_border[4];    // border of the local volume in the extended volume
    int odd_bit;

    Link fat;
    Link s3;
    Link s5;
    const Gauge u;
    int mu;
    int dir[3];
    int pair[6][3];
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
      checkLlfatPhase(u);
      for (int d = 0; d < 4; d++) {
        X[d] = (fat.X()[d] + u.X()[d]) / 2;
        E[d] = u.X()[d];
        border[d] = (E[d] - X[d]) / 2;
        inner_X[d] = fat.X()[d];
        inner_border[d] = (E[d] - inner_X[d]) / 2;
        this->threads.x *= (stage == 2 ? inner_X[d] : X[d]);
      }
      this->threads.x /= 2;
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
          const int n = (arg.c5 != 0 || arg.c7 != 0) ? 9 : 3;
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
        arg.fat(arg.mu, x_cb, parity) = fat;
      }
    }
  };

  /**
     Fully per-site fat-link construction.  One thread computes fat(x, mu) from the
     input links alone, evaluating every 3-, 5-, 7-staple and Lepage path recursively and reading
     the links from cache, so no lattice-wide temporaries are needed.  Each staple level is the
     staple operator Staple_nu[M](x) = U_nu(x) M(x+nu) U_nu(x+mu)^dag
     + U_nu(x-nu)^dag M(x-nu) U_nu(x-nu+mu), applied to the level below, with the bottom level
     M = U_mu.
  */
  template <typename Float_, int nColor_, QudaReconstructType recon> struct FatLinkPerSiteArg : kernel_param<> {
    using Float = Float_;
    using real = typename mapper<Float>::type;
    static constexpr int nColor = nColor_;
    using Link = typename gauge_mapper<Float, QUDA_RECONSTRUCT_NO>::type;
    using Gauge = typename gauge_mapper<Float, recon, 18, llfat_phase<recon>>::type;

    int_fastdiv X[4];     // local volume
    int_fastdiv E[4];     // extended volume
    int border[4];        // border of the local volume in the extended volume
    int_fastdiv B[4];     // tile of sites walked together, for cache locality
    int_fastdiv nTile[4]; // number of tiles in each dimension
    int_fastdiv tileVolume;

    Link fat;
    const Gauge u;
    real c1, c3, c5, c7, cL;

    FatLinkPerSiteArg(GaugeField &fat, const GaugeField &u, const double *coeff) :
      kernel_param(dim3(2 * fat.VolumeCB(), 1, 4)),
      fat(fat),
      u(u),
      c1(coeff[0] - 6.0 * coeff[5]),
      c3(coeff[2]),
      c5(coeff[3]),
      c7(coeff[4]),
      cL(coeff[5])
    {
      checkLlfatPhase(u);
      for (int d = 0; d < 4; d++) {
        X[d] = fat.X()[d];
        E[d] = u.X()[d];
        border[d] = (E[d] - X[d]) / 2;
        if (border[d] % 2 != 0) errorQuda("Per-site fat link needs an even border (border[%d] = %d)", d, border[d]);
      }
      setTile(fat.X().data);
    }

    /** @brief Set the tile of sites walked together; each entry must divide the local dimension */
    void setTile(const int tile[4])
    {
      int tv = 1;
      for (int d = 0; d < 4; d++) {
        if (tile[d] < 1 || X[d] % tile[d] != 0)
          errorQuda("Invalid tile %d for X[%d] = %d (stale tunecache entry?)", tile[d], d, static_cast<int>(X[d]));
        B[d] = tile[d];
        nTile[d] = X[d] / tile[d];
        tv *= tile[d];
      }
      tileVolume = tv;
    }
  };

  /** @brief Load link U_d(x + dx), where the parity of x + dx follows from that of x and the offset */
  template <typename Arg, typename DX>
  __device__ __host__ inline auto fat7Link(const Arg &arg, int d, const int x[4], int parity, const DX &dx)
  {
    using Link = Matrix<complex<typename Arg::real>, Arg::nColor>;
    const int p = (parity + dx[0] + dx[1] + dx[2] + dx[3]) & 1;
    Link l = arg.u(d, linkIndexShift(x, dx, arg.E), p);
    return l;
  }

  /** @brief out += v, for a register matrix */
  template <typename Link> __device__ __host__ inline void fat7Add(Link &out, const Link &v) { out += v; }

  /** @brief out += v, for a matrix held in a thread-local shared-memory cache */
  template <typename T, int N, typename O, typename Link>
  __device__ __host__ inline void fat7Add(const ThreadLocalCache<T, N, O> &out, const Link &v)
  {
    Link t = out;
    t += v;
    out.save(t);
  }

  /**
     @brief out += coeff * Staple_d[M](y), y = x + dx, where inner(dz) returns the mu-link M(x + dz):
     Staple_d[M](y) = U_d(y) M(y+d) U_d(y+mu)^dag + U_d(y-d)^dag M(y-d) U_d(y-d+mu).  The upper and
     lower staples share one loop body, so each nesting level holds one copy of the level below.
  */
  template <typename Arg, typename Out, typename DX, typename Inner>
  __device__ __host__ inline void fat7Staple(Out &out, typename Arg::real coeff, const Arg &arg, const int x[4],
                                             int parity, int mu, const DX &dx, int d, const Inner &inner)
  {
    using Link = Matrix<complex<typename Arg::real>, Arg::nColor>;
#pragma unroll 1
    for (int i = 0; i < 2; i++) {
      const bool upper = i == 0;
      DX dm = dx; // the inner link sits at y + d (upper) or y - d (lower)
      if (upper)
        dm[d]++;
      else
        dm[d]--;
      Link m = inner(dm);
      DX da = dx;
      if (!upper) da[d]--;
      Link a = fat7Link(arg, d, x, parity, da);
      if (!upper) a = conj(a);
      Link am = a * m;
      da[mu]++;
      Link c = fat7Link(arg, d, x, parity, da);
      if (upper) c = conj(c);
      fat7Add(out, coeff * (am * c));
    }
  }

  /**
     @return The number of 3x3 matrix products per fat link of the nested evaluation in
     ComputeFatLinkPerSite, for these coefficients
  */
  template <typename real> constexpr long long fatLinkPerSiteProducts(real c3, real c5, real c7, real cL)
  {
    if (c3 == 0 && c5 == 0 && c7 == 0 && cL == 0) return 0;
    const long long l1 = c7 != 0 ? 4 : 0;                                                 // c7 Staple_a[U]
    const long long l2 = (cL != 0 ? 4 : 0) + (c5 != 0 || c7 != 0 ? 2 * (2 * l1 + 4) : 0); // Lepage, two Staple_b[L1]
    return 3 * (2 * l2 + 4);                                                              // three Staple_r[L2]
  }

  template <typename Arg> struct FatLinkPerSiteOps {
    using Link = Matrix<complex<typename Arg::real>, Arg::nColor>;
    using Ops = KernelOps<ThreadLocalCache<Link>>;
  };

  template <typename Arg> struct ComputeFatLinkPerSite : FatLinkPerSiteOps<Arg>::Ops {
    const Arg &arg;
    using typename FatLinkPerSiteOps<Arg>::Ops::KernelOpsT;
    template <typename... OpsArgs>
    constexpr ComputeFatLinkPerSite(const Arg &arg, const OpsArgs &...ops) : KernelOpsT(ops...), arg(arg)
    {
    }
    static constexpr const char *filename() { return KERNEL_FILE; }

    __device__ __host__ void operator()(int idx, int, int mu)
    {
      using real = typename Arg::real;
      using Link = Matrix<complex<real>, Arg::nColor>;
      // site from (tile, offset in tile), both lexicographic
      int tile = idx / arg.tileVolume;
      int off = idx - tile * arg.tileVolume;
      int x[4];
#pragma unroll
      for (int d = 0; d < 4; d++) {
        int t = tile / arg.nTile[d];
        int o = off / arg.B[d];
        x[d] = (tile - t * arg.nTile[d]) * arg.B[d] + (off - o * arg.B[d]);
        tile = t;
        off = o;
      }
      const int parity = (x[0] + x[1] + x[2] + x[3]) & 1;
      const int x_cb = (((x[3] * arg.X[2] + x[2]) * arg.X[1] + x[1]) * arg.X[0] + x[0]) >> 1;
      for (int d = 0; d < 4; d++) x[d] += arg.border[d];
      packed_array<int8_t, 4> dx = {};

      // the fat-link accumulator lives in shared memory to relieve register pressure
      ThreadLocalCache<Link> fat {*this};
      fat.save(arg.c1 * fat7Link(arg, mu, x, parity, dx));

      // The staple operator is linear, so the paths are summed from the inside out, sharing their outer links:
      //   fat = c1 U + sum_r Staple_r[ c3 U + cL Staple_r[U] + sum_{b != r} Staple_b[ c5 U + c7 Staple_a[U] ] ]
      // where r, b, a are distinct directions != mu.  Expanded, this is the one-link, 3-staple, Lepage, 5-staple
      // and 7-staple sum, in 180 matrix products per link (288 path by path).
      if (arg.c3 != 0 || arg.c5 != 0 || arg.c7 != 0 || arg.cL != 0) {
        int dir[3];
        for (int d = 0, j = 0; d < 4; d++)
          if (d != mu) dir[j++] = d;
        const bool five = arg.c5 != 0 || arg.c7 != 0;
        auto U = [&](const auto &dz) { return fat7Link(arg, mu, x, parity, dz); };

#pragma unroll 1
        for (int i = 0; i < 3; i++) {
          const int r = dir[i];
          // L2(y) = c3 U + cL Staple_r[U] + sum_{b != r} Staple_b[L1], L1 = c5 U + c7 Staple_a[U]
          auto L2 = [&](const auto &dy) {
            Link m = arg.c3 * U(dy);
#pragma unroll 1
            for (int j = 0; j < 3; j++) {
              if (j == 0 ? arg.cL == 0 : !five) continue;
              const int b = j == 0 ? r : dir[(i + j) % 3];
              const int a = dir[(i + 3 - j) % 3]; // the third direction, for j > 0
              const real u = j == 0 ? arg.cL : arg.c5;
              const bool seven = j > 0 && arg.c7 != 0;
              fat7Staple(m, static_cast<real>(1.0), arg, x, parity, mu, dy, b, [&](const auto &dz) {
                Link l = u * U(dz);
                if (seven) fat7Staple(l, arg.c7, arg, x, parity, mu, dz, a, U);
                return l;
              });
            }
            return m;
          };
          fat7Staple(fat, static_cast<real>(1.0), arg, x, parity, mu, dx, r, L2);
        }
      }
      Link f = fat;
      arg.fat(mu, x_cb, parity) = f;
    }
  };

  template <typename Arg> struct FatLinkPerSiteSharedOps {
    using Link = Matrix<complex<typename Arg::real>, Arg::nColor>;
    using Ops = KernelOps<ThreadLocalCache<Link, 7>>;
  };

  /** @brief a * m * c of one staple of direction d, based at y = x + dy (upper: m sits at y + d, lower: at y - d) */
  template <typename Arg, typename DX, typename Link>
  __device__ __host__ inline Link fat7HalfStaple(const Arg &arg, const int x[4], int parity, int mu, const DX &dy,
                                                 int d, bool upper, const Link &m)
  {
    DX da = dy;
    if (!upper) da[d]--;
    Link a = fat7Link(arg, d, x, parity, da);
    if (!upper) a = conj(a);
    Link am = a * m;
    da[mu]++;
    Link c = fat7Link(arg, d, x, parity, da);
    if (upper) c = conj(c);
    return am * c;
  }

  /**
     @return The number of 3x3 matrix products per fat link of ComputeFatLinkPerSiteShared: as the nested
     evaluation, but each distinct inner staple L1(a, corner) is computed once, not twice
  */
  template <typename real> constexpr long long fatLinkPerSiteSharedProducts(real c3, real c5, real c7, real cL)
  {
    if (c3 == 0 && c5 == 0 && c7 == 0 && cL == 0) return 0;
    const bool five = c5 != 0 || c7 != 0;
    return (five ? 12 * (c7 != 0 ? 4 : 0) + 48 : 0) + (cL != 0 ? 24 : 0) + 12;
  }

  /**
     Per-site fat link with the shared inner staples (QUDA_HISQ_FAT7=3).  Same sum as ComputeFatLinkPerSite,
     reorganised so that each distinct L1(a, corner) = c5 U + c7 Staple_a[U] is evaluated once and fed to both of
     the two staple chains that end on it.  The six partial sums L2 (one per direction r != mu and sign) and the
     fat link live in a thread-local shared-memory cache: slot 0 is the fat link, slot 1 + 2 i + s is the partial
     sum of direction dir[i], sign s (0: upper).
  */
  template <typename Arg> struct ComputeFatLinkPerSiteShared : FatLinkPerSiteSharedOps<Arg>::Ops {
    const Arg &arg;
    using typename FatLinkPerSiteSharedOps<Arg>::Ops::KernelOpsT;
    template <typename... OpsArgs>
    constexpr ComputeFatLinkPerSiteShared(const Arg &arg, const OpsArgs &...ops) : KernelOpsT(ops...), arg(arg)
    {
    }
    static constexpr const char *filename() { return KERNEL_FILE; }

    __device__ __host__ void operator()(int idx, int, int mu)
    {
      using real = typename Arg::real;
      using Link = Matrix<complex<real>, Arg::nColor>;
      int tile = idx / arg.tileVolume;
      int off = idx - tile * arg.tileVolume;
      int x[4];
#pragma unroll
      for (int d = 0; d < 4; d++) {
        int t = tile / arg.nTile[d];
        int o = off / arg.B[d];
        x[d] = (tile - t * arg.nTile[d]) * arg.B[d] + (off - o * arg.B[d]);
        tile = t;
        off = o;
      }
      const int parity = (x[0] + x[1] + x[2] + x[3]) & 1;
      const int x_cb = (((x[3] * arg.X[2] + x[2]) * arg.X[1] + x[1]) * arg.X[0] + x[0]) >> 1;
      for (int d = 0; d < 4; d++) x[d] += arg.border[d];
      packed_array<int8_t, 4> dx = {};

      ThreadLocalCache<Link, 7> acc {*this};
      acc.save(arg.c1 * fat7Link(arg, mu, x, parity, dx), 0);

      if (arg.c3 != 0 || arg.c5 != 0 || arg.c7 != 0 || arg.cL != 0) {
        const bool five = arg.c5 != 0 || arg.c7 != 0;
        auto U = [&](const auto &dz) { return fat7Link(arg, mu, x, parity, dz); };
        auto dirOf = [&](int j) { return j + (j >= mu ? 1 : 0); }; // the j-th direction other than mu

        // L2(y) = c3 U(y) + cL Staple_r[U](y) at y = +/- r, to be completed by the c5 and c7 terms
#pragma unroll 1
        for (int i = 0; i < 3; i++) {
          const int r = dirOf(i);
#pragma unroll 1
          for (int s = 0; s < 2; s++) {
            packed_array<int8_t, 4> dy = {};
            dy[r] = s == 0 ? 1 : -1;
            Link m = arg.c3 * U(dy);
            if (arg.cL != 0)
              fat7Staple(m, static_cast<real>(1.0), arg, x, parity, mu, dy, r,
                         [&](const auto &dz) { return arg.cL * U(dz); });
            acc.save(m, 1 + 2 * i + s);
          }
        }

        // each corner +/-p +/-q with its third direction a: L1 once, then a staple in q onto L2(+/-p) and in p onto L2(+/-q)
        if (five) {
#pragma unroll 1
          for (int k = 0; k < 12; k++) {
            const int ia = k >> 2, c = k & 3;
            const int ip = (ia + 1) % 3, iq = (ia + 2) % 3;
            const int a = dirOf(ia), p = dirOf(ip), q = dirOf(iq);
            const int sp = c & 1, sq = c >> 1;
            const int8_t vp = sp == 0 ? 1 : -1, vq = sq == 0 ? 1 : -1;
            packed_array<int8_t, 4> dz = {};
            dz[p] = vp;
            dz[q] = vq;
            Link l = arg.c5 * U(dz);
            if (arg.c7 != 0) fat7Staple(l, arg.c7, arg, x, parity, mu, dz, a, U);

            packed_array<int8_t, 4> dyp = {};
            dyp[p] = vp;
            Link t = acc.load(1 + 2 * ip + sp);
            t += fat7HalfStaple(arg, x, parity, mu, dyp, q, sq == 0, l);
            acc.save(t, 1 + 2 * ip + sp);

            packed_array<int8_t, 4> dyq = {};
            dyq[q] = vq;
            Link t2 = acc.load(1 + 2 * iq + sq);
            t2 += fat7HalfStaple(arg, x, parity, mu, dyq, p, sp == 0, l);
            acc.save(t2, 1 + 2 * iq + sq);
          }
        }

        // the outer staples: fat += Staple_r[L2]
#pragma unroll 1
        for (int i = 0; i < 3; i++) {
#pragma unroll 1
          for (int s = 0; s < 2; s++) {
            Link m = acc.load(1 + 2 * i + s);
            Link t = acc.load(0);
            t += fat7HalfStaple(arg, x, parity, mu, dx, dirOf(i), s == 0, m);
            acc.save(t, 0);
          }
        }
      }
      Link f = acc.load(0);
      arg.fat(mu, x_cb, parity) = f;
    }
  };
}
