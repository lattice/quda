#pragma once

#include <kernels/dslash_staggered.cuh>

namespace quda
{

  /**
     @brief Wrapper arg for the local halo kernel, which runs over the
     face sites of the partitioned dimensions in the same layout as
     the fused exterior dslash kernel.
  */
  template <typename Arg_> struct StaggeredLocalHaloArg : kernel_param<use_kernel_arg> {
    using Arg = Arg_;
    Arg arg;

    StaggeredLocalHaloArg(const Arg &arg) :
      kernel_param(dim3(arg.threads, (arg.dc.Ls + Arg::n_src_tile - 1) / Arg::n_src_tile, arg.nParity)), arg(arg)
    {
    }
  };

  /**
     @brief Fill the receive halo of a staggered dslash with D applied
     to the local sites of x, in place of the halo received from
     neighboring ranks.  Each thread takes a local site in the nFace
     outermost slices and computes the halo at the ghost site nFace
     hops away, which for the improved operator also gathers the
     one-hop term when that ghost site is in the first ghost slice.
     The link and halo indexing mirror the exterior kernel in
     applyStaggered, so that the exterior kernel applied to this halo
     gives the out-and-back paths through the ghost sites.  The halo
     is always built with the undaggered D, independent of the dagger
     setting used for the subsequent exterior kernel.
  */
  template <typename Arg_> struct staggered_local_halo {
    using Arg = typename Arg_::Arg;
    const Arg &arg;
    constexpr staggered_local_halo(const Arg_ &arg) : arg(arg.arg) { }
    static constexpr const char *filename() { return KERNEL_FILE; }

    template <int d, int n_src_tile, typename Coord>
    __device__ __host__ inline void apply(const Coord &coord, int src_idx, int parity)
    {
      using real = typename mapper<typename Arg::Float>::type;
      using Vector = ColorSpinor<real, Arg::nColor, 1>;
      using Link = Matrix<complex<real>, Arg::nColor>;
      constexpr int nFace = Arg::nFace;

      const int spinor_parity = arg.nParity == 2 ? parity : 0;
      const int ghost_parity = arg.nParity == 2 ? 1 - parity : 0;

      array<Vector, n_src_tile> h;
      int dir;
      int ghost_idx;

      if (coord[d] >= nFace) { // forwards face: the ghost site is coord + nFace
        dir = 1;
        ghost_idx = ghostFaceIndexStaggered<1>(coord, arg.dc.X, d, nFace);
        if constexpr (Arg::improved) {
          const Link L = dslash_double_store() ? static_cast<const Link>(arg.Lback.Ghost(d, ghost_idx, 1 - parity)) :
                                                 static_cast<const Link>(arg.L(d, coord.x_cb, parity));
#pragma unroll
          for (auto s = 0; s < n_src_tile; s++) {
            const Vector x = arg.x[src_idx + s](coord.x_cb, spinor_parity);
            h[s] = mv_sub(conj(L), x, h[s]);
          }

          if (coord[d] == arg.dc.X[d] - nFace) { // the ghost site is also one hop from coord + 2
            auto coord2 = coord;
            coord2[d] += 2;
            coord2.x_cb = linkIndexP2(coord, arg.dc.X, d);
            const int ghost_idx1 = ghostFaceIndexStaggered<1>(coord2, arg.dc.X, d, 1);
            const Link U = dslash_double_store() ?
              static_cast<const Link>(arg.Uback.Ghost(d, ghost_idx1, 1 - parity, StaggeredPhase(coord2, d, +1, arg))) :
              static_cast<const Link>(arg.U(d, coord2.x_cb, parity, StaggeredPhase(coord2, d, +1, arg)));
#pragma unroll
            for (auto s = 0; s < n_src_tile; s++) {
              const Vector x = arg.x[src_idx + s](coord2.x_cb, spinor_parity);
              h[s] = mv_sub(conj(U), x, h[s]);
            }
          }
        } else {
          const Link U = dslash_double_store() ?
            static_cast<const Link>(arg.Uback.Ghost(d, ghost_idx, 1 - parity, StaggeredPhase(coord, d, +1, arg))) :
            static_cast<const Link>(arg.U(d, coord.x_cb, parity, StaggeredPhase(coord, d, +1, arg)));
#pragma unroll
          for (auto s = 0; s < n_src_tile; s++) {
            const Vector x = arg.x[src_idx + s](coord.x_cb, spinor_parity);
            h[s] = mv_sub(conj(U), x, h[s]);
          }
        }
      } else { // backwards face: the ghost site is coord - nFace
        dir = 0;
        ghost_idx = ghostFaceIndexStaggered<0>(coord, arg.dc.X, d, 1);
        if constexpr (Arg::improved) {
          const Link L = arg.L.Ghost(d, ghost_idx, 1 - parity);
#pragma unroll
          for (auto s = 0; s < n_src_tile; s++) {
            const Vector x = arg.x[src_idx + s](coord.x_cb, spinor_parity);
            h[s] = mv_add(L, x, h[s]);
          }

          if (coord[d] == nFace - 1) { // the ghost site is also one hop from coord - 2
            auto coord2 = coord;
            coord2[d] -= 2;
            coord2.x_cb = linkIndexM2(coord, arg.dc.X, d);
            const int ghost_idx1 = ghostFaceIndexStaggered<0>(coord2, arg.dc.X, d, 1);
            const Link U = arg.U.Ghost(d, ghost_idx1, 1 - parity, StaggeredPhase(coord2, d, -1, arg));
#pragma unroll
            for (auto s = 0; s < n_src_tile; s++) {
              const Vector x = arg.x[src_idx + s](coord2.x_cb, spinor_parity);
              h[s] = mv_add(U, x, h[s]);
            }
          }
        } else {
          const Link U = arg.U.Ghost(d, ghost_idx, 1 - parity, StaggeredPhase(coord, d, -1, arg));
#pragma unroll
          for (auto s = 0; s < n_src_tile; s++) {
            const Vector x = arg.x[src_idx + s](coord.x_cb, spinor_parity);
            h[s] = mv_add(U, x, h[s]);
          }
        }
      }

#pragma unroll
      for (auto s = 0; s < n_src_tile; s++)
        arg.halo.Ghost(d, dir, ghost_idx + (src_idx + s) * arg.dc.ghostFaceCB[d], ghost_parity) = h[s];
    }

    template <int n_src_tile> __device__ __host__ inline void apply(int idx, int src_idx, int parity)
    {
      int d;
      const auto coord = getCoords<QUDA_4D_PC, EXTERIOR_KERNEL_ALL, Arg>(arg, idx, 0, parity, d);
      switch (d) {
      case 0: apply<0, n_src_tile>(coord, src_idx, parity); break;
      case 1: apply<1, n_src_tile>(coord, src_idx, parity); break;
      case 2: apply<2, n_src_tile>(coord, src_idx, parity); break;
      case 3: apply<3, n_src_tile>(coord, src_idx, parity); break;
      }
    }

    template <int n_src_tile = Arg::n_src_tile>
    __device__ __host__ inline void operator()(int idx, int src_idx_block_, int parity)
    {
      if (arg.nParity == 1) parity = arg.parity;
      int src_idx_block = MAX_MULTI_RHS == 1 ? 0 : src_idx_block_;
      int src_idx = src_idx_block * Arg::n_src_tile;
      if (src_idx + n_src_tile <= arg.n_src) {
        apply<n_src_tile>(idx, src_idx, parity);
      } else if constexpr (n_src_tile - 1 > 0) {
        operator()<n_src_tile - 1>(idx, src_idx_block, parity);
      }
    }
  };

} // namespace quda
