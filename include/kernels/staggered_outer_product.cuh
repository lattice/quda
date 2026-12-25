#pragma once

#include <gauge_field_order.h>
#include <color_spinor_field_order.h>
#include <quda_matrix.h>
#include <index_helper.cuh>
#include <kernel.h>

namespace quda {

  template <typename Float, int nColor_, int dim_ = -1>
  struct StaggeredOprodArg : kernel_param<> {
    typedef typename mapper<Float>::type real;
    static constexpr int nColor = nColor_;
    static constexpr int nSpin = 1;
    static constexpr int dim = dim_;
    using F = typename colorspinor_mapper<Float, nSpin, nColor, false, true>::type;
    using Ghost = typename colorspinor::GhostNOrder<Float, nSpin, nColor, false, false>;
    using GU = typename gauge_mapper<Float, QUDA_RECONSTRUCT_NO, 18>::type;
    using GL = typename gauge_mapper<Float, QUDA_RECONSTRUCT_NO, 18>::type;

    GU U;                /** output one-hop field */
    GL L;                /** output three-hop field */
    F in[MAX_MULTI_RHS]; /** input vector fields, both parities */
    Ghost halo;          /** batched halo of the input vector fields */
    const unsigned int n_src;

    int displacement;
    const int nFace;
    real coeff[2][MAX_MULTI_RHS][2]; /** coeff[parity][i][hop]: field i's one- and three-hop coefficients */
    int X[4];                        /** local lattice dimensions */
    unsigned int ghost_stride;       /** distance between consecutive fields' halos in the batched halo */

    /** Where an output field holds the local lattice: its dimensions E, extended by R */
    struct Layout {
      int E[4];
      int R[4];
      bool extended;
      Layout(const GaugeField &f) : extended(false)
      {
        for (int i = 0; i < 4; ++i) {
          R[i] = f.R()[i];
          E[i] = f.X()[i];
          extended = extended || R[i] > 0;
        }
      }
    };
    Layout U_layout;
    Layout L_layout;
    bool partitioned[4];

    /**
       @param[in] coeff coeff[i][parity][hop]: coefficient of field i's one- or three-hop term on
       sites of a parity
     */
    StaggeredOprodArg(GaugeField &U, GaugeField &L, cvector_ref<const ColorSpinorField> &in, const ColorSpinorField &halo,
                      int displacement, int nFace, const std::vector<std::array<std::array<double, 2>, 2>> &coeff) :
      kernel_param(dim3(dim == -1 ? in.VolumeCB() : displacement * halo.getDslashConstant().ghostFaceCB[dim], 2,
                        dim == -1 ? 4 : 1)),
      U(U),
      L(L),
      halo(halo, nFace),
      n_src(in.size()),
      displacement(displacement),
      nFace(nFace),
      ghost_stride(nFace * halo.getDslashConstant().ghostFaceCB[dim == -1 ? 0 : dim]),
      U_layout(U),
      L_layout(L)
    {
      if (in.size() > get_max_multi_rhs())
        errorQuda("vector set size %lu greater than max size %d", in.size(), get_max_multi_rhs());
      for (auto i = 0u; i < in.size(); i++) {
        this->in[i] = in[i];
        for (int parity = 0; parity < 2; parity++)
          for (int hop = 0; hop < 2; hop++) this->coeff[parity][i][hop] = static_cast<real>(coeff[i][parity][hop]);
      }
      for (int i = 0; i < 4; ++i) this->X[i] = U.X()[i] - 2 * U.R()[i];
      for (int i = 0; i < 4; ++i) this->partitioned[i] = commDimPartitioned(i) ? true : false;

      // point the halo accessor at the receive buffer the halo was exchanged into
      void *ghost[8] = {};
      for (int d = 0; d < 4; d++) {
        for (int dir = 0; dir < 2; dir++) ghost[2 * d + dir] = (char *)halo.Ghost2() + halo.GhostOffset(d, dir);
      }
      this->halo.resetGhost(ghost, halo.SiteSubset());
    }

    /**
       @return Checkerboard index in an output field of the local site x_cb of the given parity:
       the same site of its interior when it is extended (an even total extension keeps the parity)
     */
    __device__ __host__ inline int outIndex(int x_cb, int parity, const Layout &out) const
    {
      if (!out.extended) return x_cb;
      int x[4];
      getCoords(x, x_cb, X, parity);
      for (int d = 0; d < 4; d++) x[d] += out.R[d];
      return linkIndex(x, out.E);
    }
  };

  template <typename Arg> struct Interior {
    const Arg &arg;
    constexpr Interior(const Arg &arg) : arg(arg) {}
    static constexpr const char *filename() { return KERNEL_FILE; }

    template <int dim> __device__ __host__ inline void apply(int x_cb, int parity)
    {
      using matrix = Matrix<complex<typename Arg::real>, Arg::nColor>;
      using vector = ColorSpinor<typename Arg::real, Arg::nColor, 1>;

      int shift[4] = {0, 0, 0, 0};
      shift[dim] = 1;
      const int first_nbr_idx = neighborIndex(x_cb, shift, arg.partitioned, parity, arg.X);
      if (first_nbr_idx < 0) return; // done by the exterior kernel

      shift[dim] = 3;
      const int third_nbr_idx = arg.nFace == 3 ? neighborIndex(x_cb, shift, arg.partitioned, parity, arg.X) : -1;

      const int u_cb = arg.outIndex(x_cb, parity, arg.U_layout);
      const int l_cb = arg.outIndex(x_cb, parity, arg.L_layout);

      // the fields' terms are added one after another, in the order separate launches would add them
      matrix u = arg.U(dim, u_cb, parity);
      matrix l;
      if (third_nbr_idx >= 0) l = arg.L(dim, l_cb, parity);

      for (unsigned int src = 0; src < arg.n_src; src++) {
        const vector x = arg.in[src](x_cb, parity);
        const vector y = arg.in[src](first_nbr_idx, 1 - parity);
        u = u + outerProduct(y, x) * arg.coeff[parity][src][0];

        if (third_nbr_idx >= 0) {
          const vector z = arg.in[src](third_nbr_idx, 1 - parity);
          l = l + outerProduct(z, x) * arg.coeff[parity][src][1];
        }
      }

      arg.U(dim, u_cb, parity) = u;
      if (third_nbr_idx >= 0) arg.L(dim, l_cb, parity) = l;
    }

    __device__ __host__ inline void operator()(int x_cb, int parity, int dim)
    {
      switch (dim) {
      case 0: apply<0>(x_cb, parity); break;
      case 1: apply<1>(x_cb, parity); break;
      case 2: apply<2>(x_cb, parity); break;
      case 3: apply<3>(x_cb, parity); break;
      }
    }
  };

  template <typename Arg> struct Exterior {
    const Arg &arg;
    constexpr Exterior(const Arg &arg) : arg(arg) {}
    static constexpr const char *filename() { return KERNEL_FILE; }

    __device__ __host__ inline void operator()(int x_cb, int parity, int)
    {
      using matrix = Matrix<complex<typename Arg::real>, Arg::nColor>;
      using vector = ColorSpinor<typename Arg::real, Arg::nColor, 1>;

      const int hop = arg.displacement == 1 ? 0 : 1;

      int x[4];
      coordsFromIndexExterior(x, x_cb, arg.X, Arg::dim, arg.displacement, parity);
      const unsigned int bulk_cb_idx = ((((x[3] * arg.X[2] + x[2]) * arg.X[1] + x[1]) * arg.X[0] + x[0]) >> 1);

      const auto &out = hop == 0 ? arg.U : arg.L;
      const int out_cb = arg.outIndex(bulk_cb_idx, parity, hop == 0 ? arg.U_layout : arg.L_layout);
      matrix m = out(Arg::dim, out_cb, parity);

      for (unsigned int src = 0; src < arg.n_src; src++) {
        const vector a = arg.in[src](bulk_cb_idx, parity);
        const vector b = arg.halo.Ghost(Arg::dim, 1, x_cb + src * arg.ghost_stride, 1 - parity);
        m = m + outerProduct(b, a) * arg.coeff[parity][src][hop];
      }

      out(Arg::dim, out_cb, parity) = m;
    }
  };

} // namespace quda
