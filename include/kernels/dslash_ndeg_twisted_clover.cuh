#pragma once

#include <kernels/dslash_wilson.cuh>
#include <clover_field_order.h>
#include <shared_memory_cache_helper.h>

namespace quda
{

  template <typename Float, int nColor, int nDim, typename DDArg, QudaReconstructType reconstruct_>
  struct NdegTwistedCloverArg : WilsonArg<Float, nColor, nDim, DDArg, reconstruct_> {

    using WilsonArg<Float, nColor, nDim, DDArg, reconstruct_>::nSpin;
    static constexpr int length = (nSpin / (nSpin / 2)) * 2 * nColor * nColor * (nSpin / 2) * (nSpin / 2) / 2;
    typedef typename clover_mapper<Float, length, true>::type C;
    typedef typename mapper<Float>::type real;

    const C A; /** the clover field */
    real a; /** this is the Wilson-dslash scale factor */
    real b; /** this is the chiral twist factor */
    real c; /** this is the flavor twist factor */

    NdegTwistedCloverArg(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                         const ColorSpinorField &halo, const GaugeField &U, const CloverField &A, real_t a, real_t b,
                         real_t c, cvector_ref<const ColorSpinorField> &x, int parity, bool dagger,
                         const int *comm_override) :
      WilsonArg<Float, nColor, nDim, DDArg, reconstruct_>(out, in, halo, U, a, x, parity, dagger, comm_override),
      A(A, false),
      a(static_cast<real>(a)),
      // if dagger flip the chiral twist
      // factor of 1/2 comes from clover normalization
      b(static_cast<real>(dagger ? -0.5 * b : 0.5 * b)),
      c(static_cast<real>(c))
    {
      checkPrecision(U, A);
      checkLocation(U, A);
    }
  };

  template <KernelType kernel_type, typename Arg> struct nDegTwistedCloverParams {
    using real = typename mapper<typename Arg::Float>::type;
    using Vec = ColorSpinor<real, Arg::nColor, 4>;
    using Cache = SharedMemoryCache<Vec>;
    using Ops
      = std::conditional_t<kernel_type == INTERIOR_KERNEL || kernel_type == UBER_KERNEL, KernelOps<Cache>, NoKernelOps>;
  };

  template <bool dagger, bool xpay, KernelType kernel_type, typename Arg>
  struct nDegTwistedClover : dslash_default, nDegTwistedCloverParams<kernel_type, Arg>::Ops {

    const Arg &arg;
    using typename nDegTwistedCloverParams<kernel_type, Arg>::Ops::KernelOpsT;
    template <typename Ftor> constexpr nDegTwistedClover(const Ftor &ftor) : KernelOpsT(ftor), arg(ftor.arg) { }
    static constexpr const char *filename() { return KERNEL_FILE; } // this file name - used for run-time compilation

    /**
       @brief Apply the non-degenerate twisted-clover dslash
       out(x) = M*in = a * D * in + (A(x) + i*b*gamma_5*tau_3 + c*tau_1)*x
       Note this routine only exists in xpay form.
    */
    template <KernelType mykernel_type = kernel_type, bool allthreads = false>
    __device__ __host__ __forceinline__ void operator()(int idx, int src_flavor, int parity, bool alive = true)
    {
      typedef typename mapper<typename Arg::Float>::type real;
      typedef ColorSpinor<real, Arg::nColor, 4> Vector;
      typedef ColorSpinor<real, Arg::nColor, 2> HalfVector;

      int src_idx = src_flavor / 2;
      int flavor = src_flavor % 2;
      bool active = mykernel_type != EXTERIOR_KERNEL_ALL; // is thread active (non-trival for fused kernel only)
      int thread_dim;                                     // which dimension is thread working on (fused kernel only)

      auto coord = getCoords<QUDA_4D_PC, mykernel_type>(arg, idx, flavor, parity, thread_dim);

      const int my_spinor_parity = arg.nParity == 2 ? parity : 0;
      const int my_flavor_idx = coord.x_cb + flavor * arg.dc.volume_4d_cb;
      Vector out;

      if (!allthreads || alive) {
        if (arg.dd_out.isZero(coord)) {
          if (mykernel_type != EXTERIOR_KERNEL_ALL || active) arg.out[src_idx](my_flavor_idx, my_spinor_parity) = out;
          if constexpr (!allthreads)
            return;
          else
            alive = false;
        }
      }

      if (!allthreads || alive) {
        // defined in dslash_wilson.cuh
        applyWilson<dagger, mykernel_type>(out, arg, coord, parity, idx, thread_dim, active, src_idx);
      }

      if constexpr (mykernel_type == INTERIOR_KERNEL) {
        const bool zero_x = arg.dd_x.isZero(coord);
        if (zero_x && !allthreads) { // keep all threads at the cache barrier
          out = arg.a * out;
        } else {
          SharedMemoryCache<Vector> cache {*this};
          Vector tmp;
          if ((!allthreads || alive) && !zero_x) {
            // apply the chiral and flavor twists
            // use consistent load order across s to ensure better cache locality
            Vector x = arg.x[src_idx](my_flavor_idx, my_spinor_parity);
            cache.save(x);

            x.toRel(); // switch to chiral basis

#pragma unroll
            for (int chirality = 0; chirality < 2; chirality++) {
              constexpr int n = Arg::nColor * Arg::nSpin / 2;
              HMatrix<real, n> A = arg.A(coord.x_cb, parity, chirality);
              HalfVector x_chi = x.chiral_project(chirality);
              HalfVector Ax_chi = A * x_chi;
              // i * mu * gamma_5 * tau_3
              const complex<real> b(real(0.0),
                                    (chirality ^ flavor) == 0 ? static_cast<real>(arg.b) : -static_cast<real>(arg.b));
              Ax_chi += b * x_chi;
              tmp += Ax_chi.chiral_reconstruct(chirality);
            }

            tmp.toNonRel();
            // tmp += (c * tau_1) * x
          }
          cache.sync();
          if (!allthreads || alive) {
            if (!zero_x) tmp += arg.c * cache.load_y(target::thread_idx().y + 1 - 2 * flavor);

            // add the Wilson part with normalisation
            out = tmp + arg.a * out;
          }
        }
      } else if (active) {
        Vector x = arg.out[src_idx](my_flavor_idx, my_spinor_parity);
        out = x + arg.a * out;
      }

      if (!allthreads || alive)
        if (mykernel_type != EXTERIOR_KERNEL_ALL || active) arg.out[src_idx](my_flavor_idx, my_spinor_parity) = out;
    }
  };

} // namespace quda
