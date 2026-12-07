#pragma once

#include <kernels/dslash_staggered.cuh>

namespace quda
{

  /**
     @brief Accumulate the out-and-back paths of a site onto the
     result of the interior kernel, out = out -/+ dagger_scale * path,
     where we subtract when doing xpay.
  */
  template <bool xpay, typename Arg, typename Vector>
  __device__ __host__ inline void accumulateLocalHalo(const Arg &arg, int src, int x_cb, int spinor_parity, Vector path)
  {
    const Vector out = arg.out[src](x_cb, spinor_parity);
    path *= arg.dagger_scale;
    arg.out[src](x_cb, spinor_parity) = xpay ? out - path : out + path;
  }

  /**
     @brief The out-and-back paths of the rank-local staggered dslash
     through the ghost sites in dimension d, which hop from a local
     site to a ghost site and back to a local site, accumulated onto
     the result of the interior kernel.

     Since the other neighbors of a ghost site are all ghost sites,
     these paths stay on the line through the site in dimension d, so
     each thread takes one such line and both of its faces.  The value
     of the undaggered D x at each ghost site, restricted to the local
     sites of x, is formed once in registers and applied to every
     local site of the output parity it hops back to, which are the
     sites at distance 1 and 3 from the rank boundary on one face and
     the site at distance 2 on the other face when the local extent is
     even.  The lines are ordered by the parity of their transverse
     coordinates so that each warp takes the same faces.  Since the
     lines of different dimensions share sites, this is launched once
     per dimension.  The signs and the links follow the exterior kernel
     in applyStaggered.
  */
  template <bool dummy, bool xpay, KernelType kernel_type, typename Arg> struct staggered_local_halo : dslash_default {

    const Arg &arg;
    template <typename Ftor> constexpr staggered_local_halo(const Ftor &ftor) : arg(ftor.arg) { }
    static constexpr const char *filename() { return KERNEL_FILE; } // this file name - used for run-time compilation

    template <KernelType mykernel_type, int n_src_tile>
    __device__ __host__ __forceinline__ void apply(int idx, int src_idx, int parity)
    {
      constexpr int d = static_cast<int>(mykernel_type);
      static_assert(d >= 0 && d < 4, "staggered_local_halo is a single dimension exterior kernel");
      using real = typename mapper<typename Arg::Float>::type;
      using Vector = ColorSpinor<real, Arg::nColor, 1>;
      using Link = Matrix<complex<real>, Arg::nColor>;
      const int spinor_parity = arg.nParity == 2 ? parity : 0;
      const auto *X = arg.dc.X;

      // the transverse dimensions, fastest running first
      constexpr int a = d == 0 ? 1 : 0;
      constexpr int b = d <= 1 ? 2 : 1;
      constexpr int c = d <= 2 ? 3 : 2;

      Coord<4> coord;
      if (X[a] % 2 == 0) { // lines of even transverse parity first, then odd
        const int half = static_cast<int>(arg.threads) / 2;
        const int tp = idx >= half;
        const int j = idx - tp * half;
        const int jb = j / (X[a] / 2);
        coord[b] = jb % X[b];
        coord[c] = jb / X[b];
        coord[a] = 2 * (j - jb * (X[a] / 2)) + ((tp + coord[b] + coord[c]) & 1);
      } else {
        const int jb = idx / X[a];
        coord[a] = idx - jb * X[a];
        coord[b] = jb % X[b];
        coord[c] = jb / X[b];
      }

      const int stride[4] = {1, X[0], static_cast<int>(arg.dc.X2X1), static_cast<int>(arg.dc.X3X2X1)};
      const int base = coord[a] * stride[a] + coord[b] * stride[b] + coord[c] * stride[c];
      const int transverse_parity = (coord[a] + coord[b] + coord[c]) & 1;
      auto site = [&](int k) { return (base + k * stride[d]) >> 1; };
      auto is_output = [&](int k) { return ((transverse_parity + k) & 1) == parity; };

      if constexpr (Arg::improved) {
        // forwards face: the ghost sites X, X + 1 and X + 2 gather from X - 1, X - 2 and X - 3
        if (is_output(X[d] - 1)) { // sites X - 1 and X - 3, through the ghost sites X and X + 2
          coord[d] = X[d] - 1;
          const int x1 = site(X[d] - 1);
          const int x3 = site(X[d] - 3);
          const Link U1 = arg.U(d, x1, parity, StaggeredPhase(coord, d, +1, arg));
          const Link L1 = arg.L(d, x1, parity);
          const Link L3 = arg.L(d, x3, parity);
#pragma unroll
          for (auto s = 0; s < n_src_tile; s++) {
            const Vector v1 = arg.x[src_idx + s](x1, spinor_parity);
            const Vector v3 = arg.x[src_idx + s](x3, spinor_parity);
            const Vector h0 = mv_sub(conj(L3), v3, -(conj(U1) * v1));
            const Vector h2 = -(conj(L1) * v1);
            accumulateLocalHalo<xpay>(arg, src_idx + s, x1, spinor_parity, mv_add(L1, h2, U1 * h0));
            accumulateLocalHalo<xpay>(arg, src_idx + s, x3, spinor_parity, L3 * h0);
          }
        } else { // site X - 2, through the ghost site X + 1
          const int x2 = site(X[d] - 2);
          const Link L2 = arg.L(d, x2, parity);
#pragma unroll
          for (auto s = 0; s < n_src_tile; s++) {
            const Vector v2 = arg.x[src_idx + s](x2, spinor_parity);
            accumulateLocalHalo<xpay>(arg, src_idx + s, x2, spinor_parity, L2 * -(conj(L2) * v2));
          }
        }

        // backwards face: the ghost sites -1, -2 and -3 gather from 0, 1 and 2
        if (is_output(0)) { // sites 0 and 2, through the ghost sites -1 and -3
          coord[d] = 0;
          const int x0 = site(0);
          const int x2 = site(2);
          const int ghost1 = ghostFaceIndexStaggered<0>(coord, X, d, 1); // fat link at -1, long link at -3
          const int ghost3 = ghostFaceIndexStaggered<0>(coord, X, d, 3); // long link at -1
          const Link U1 = arg.U.Ghost(d, ghost1, 1 - parity, StaggeredPhase(coord, d, -1, arg));
          const Link L1 = arg.L.Ghost(d, ghost3, 1 - parity);
          const Link L3 = arg.L.Ghost(d, ghost1, 1 - parity);
#pragma unroll
          for (auto s = 0; s < n_src_tile; s++) {
            const Vector v0 = arg.x[src_idx + s](x0, spinor_parity);
            const Vector v2 = arg.x[src_idx + s](x2, spinor_parity);
            const Vector h1 = mv_add(L1, v2, U1 * v0);
            const Vector h3 = L3 * v0;
            accumulateLocalHalo<xpay>(arg, src_idx + s, x0, spinor_parity, -mv_add(conj(L3), h3, conj(U1) * h1));
            accumulateLocalHalo<xpay>(arg, src_idx + s, x2, spinor_parity, -(conj(L1) * h1));
          }
        } else { // site 1, through the ghost site -2
          coord[d] = 1;
          const int x1 = site(1);
          const Link L2 = arg.L.Ghost(d, ghostFaceIndexStaggered<0>(coord, X, d, 1), 1 - parity);
#pragma unroll
          for (auto s = 0; s < n_src_tile; s++) {
            const Vector v1 = arg.x[src_idx + s](x1, spinor_parity);
            accumulateLocalHalo<xpay>(arg, src_idx + s, x1, spinor_parity, -(conj(L2) * (L2 * v1)));
          }
        }
      } else {
        if (is_output(X[d] - 1)) { // site X - 1, through the ghost site X
          coord[d] = X[d] - 1;
          const int x1 = site(X[d] - 1);
          const Link U1 = arg.U(d, x1, parity, StaggeredPhase(coord, d, +1, arg));
#pragma unroll
          for (auto s = 0; s < n_src_tile; s++) {
            const Vector v1 = arg.x[src_idx + s](x1, spinor_parity);
            accumulateLocalHalo<xpay>(arg, src_idx + s, x1, spinor_parity, U1 * -(conj(U1) * v1));
          }
        }

        if (is_output(0)) { // site 0, through the ghost site -1
          coord[d] = 0;
          const int x0 = site(0);
          const Link U1
            = arg.U.Ghost(d, ghostFaceIndexStaggered<0>(coord, X, d, 1), 1 - parity, StaggeredPhase(coord, d, -1, arg));
#pragma unroll
          for (auto s = 0; s < n_src_tile; s++) {
            const Vector v0 = arg.x[src_idx + s](x0, spinor_parity);
            accumulateLocalHalo<xpay>(arg, src_idx + s, x0, spinor_parity, -(conj(U1) * (U1 * v0)));
          }
        }
      }
    }

    template <KernelType mykernel_type = kernel_type, int n_src_tile = Arg::n_src_tile>
    __device__ __host__ __forceinline__ void operator()(int idx, int src_idx_block_, int parity)
    {
      int src_idx_block = MAX_MULTI_RHS == 1 ? 0 : src_idx_block_;
      int src_idx = src_idx_block * Arg::n_src_tile;
      if (src_idx + n_src_tile <= arg.n_src) {
        apply<mykernel_type, n_src_tile>(idx, src_idx, parity);
      } else if constexpr (n_src_tile - 1 > 0) {
        operator()<mykernel_type, n_src_tile - 1>(idx, src_idx_block, parity);
      }
    }
  };

} // namespace quda
