#pragma once

#include <kernels/dslash_wilson.cuh>
#include <kernels/dslash_twisted_mass_preconditioned.cuh>
#include <shared_memory_cache_helper.h>

namespace quda
{

  template <typename Float, int nColor, int nDim, typename DDArg, QudaReconstructType reconstruct_, bool asymmetric_>
  struct NdegTwistedMassArg : WilsonArg<Float, nColor, nDim, DDArg, reconstruct_> {
    typedef typename mapper<Float>::type real;
    static constexpr bool asymmetric = asymmetric_; /** whether we are applying the asymetric operator or not */
    real a;          /** this is the Wilson-dslash scale factor */
    real b;          /** this is the chiral twist factor */
    real c;          /** this is the flavor twist factor */
    real a_inv;      /** inverse scaling factor - used to allow early xpay inclusion */
    real b_inv;      /** inverse chiral twist factor - used to allow early xpay inclusion */
    real c_inv;      /** inverse flavor twist factor - used to allow early xpay inclusion */

    NdegTwistedMassArg(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                       const ColorSpinorField &halo, const GaugeField &U, real_t a, real_t b, real_t c, bool xpay,
                       cvector_ref<const ColorSpinorField> &x, int parity, bool dagger, const int *comm_override) :
      WilsonArg<Float, nColor, nDim, DDArg, reconstruct_>(out, in, halo, U, xpay ? 1.0 : 0.0, x, parity, dagger,
                                                          comm_override),
      a(static_cast<real>(a)),
      b(static_cast<real>(dagger ? -b : b)), // if dagger flip the chiral twist
      c(static_cast<real>(c)),
      a_inv(static_cast<real>(1.0 / (a * (1.0 + b * b - c * c)))),
      b_inv(static_cast<real>(dagger ? b : -b)),
      c_inv(static_cast<real>(-c))
    {
      // set parameters for twisting in the packing kernel
      if (dagger && !asymmetric) {
        DslashArg<Float, nDim, DDArg>::twist_a = this->a;
        DslashArg<Float, nDim, DDArg>::twist_b = this->b;
        DslashArg<Float, nDim, DDArg>::twist_c = this->c;
      }
    }
  };

  template <bool dagger, typename Arg> struct nDegTwistedMassPreconditionedParams {
    using real = typename mapper<typename Arg::Float>::type;
    using Vec = ColorSpinor<real, Arg::nColor, 4>;
    using Cache = SharedMemoryCache<Vec>;
    using Ops = std::conditional_t<!dagger || Arg::asymmetric, KernelOps<Cache>, NoKernelOps>;
  };

  template <bool dagger, bool xpay, KernelType kernel_type, typename Arg>
  struct nDegTwistedMassPreconditioned : dslash_default, nDegTwistedMassPreconditionedParams<dagger, Arg>::Ops {

    const Arg &arg;
    using typename nDegTwistedMassPreconditionedParams<dagger, Arg>::Ops::KernelOpsT;
    template <typename Ftor> constexpr nDegTwistedMassPreconditioned(const Ftor &ftor) : KernelOpsT(ftor), arg(ftor.arg)
    {
    }
    constexpr int twist_pack() const { return (!Arg::asymmetric && dagger) ? 2 : 0; }
    static constexpr const char *filename() { return KERNEL_FILE; } // this file name - used for run-time compilation

    /**
       @brief Apply the preconditioned non-degenerate twisted-mass dslash
       out(x) = M*in = a * D * in + (1 + i*b*gamma_5*tau_3 + c*tau_1)*x
       - no xpay: out(x) = M*in = a*(1+i*b*gamma_5*tau_3 + c*tau_1)D * in
       - with xpay:  out(x) = M*in = x + a*(1+i*b*gamma_5 + c*tau_1)D * in
    */

    template <KernelType mykernel_type = kernel_type, bool allthreads = false>
    __device__ __host__ __forceinline__ void operator()(int idx, int src_flavor, int parity, bool alive = true)
    {
      typedef typename mapper<typename Arg::Float>::type real;
      typedef ColorSpinor<real, Arg::nColor, 4> Vector;

      int src_idx = src_flavor / 2;
      int flavor = src_flavor % 2;
      // Read the thread index once at entry: the Intel OpenCL CPU device compiler (oneAPI 2026.2)
      // returns local id x = 0 when it is re-queried later in the dagger-asymmetric instantiation.
      //const auto tid = target::thread_idx();

      bool active = mykernel_type != EXTERIOR_KERNEL_ALL; // is thread active (non-trival for fused kernel only)
      int thread_dim;                                     // which dimension is thread working on (fused kernel only)
      auto coord = getCoords<QUDA_4D_PC, mykernel_type>(arg, idx, flavor, parity, thread_dim);

      const int my_spinor_parity = arg.nParity == 2 ? parity : 0;
      int my_flavor_idx = coord.x_cb + flavor * arg.dc.volume_4d_cb;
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
        if (!dagger || Arg::asymmetric) // defined in dslash_wilson.cuh
          applyWilson<dagger, mykernel_type>(out, arg, coord, parity, idx, thread_dim, active, src_idx);
        else // defined in dslash_twisted_mass_preconditioned
          applyWilsonTM<dagger, 2, mykernel_type>(out, arg, coord, parity, idx, thread_dim, active, src_idx);

        if (xpay && mykernel_type == INTERIOR_KERNEL && !arg.dd_x.isZero(coord)) {
          if constexpr (!dagger || Arg::asymmetric) { // apply inverse twist which is undone below
            // use consistent load order across s to ensure better cache locality
            Vector x0 = arg.x[src_idx](coord.x_cb + 0 * arg.dc.volume_4d_cb, my_spinor_parity);
            Vector x1 = arg.x[src_idx](coord.x_cb + 1 * arg.dc.volume_4d_cb, my_spinor_parity);
            if (flavor == 0)
              out += arg.a_inv * (x0 + arg.b_inv * x0.igamma(4) + arg.c_inv * x1);
            else
              out += arg.a_inv * (x1 - arg.b_inv * x1.igamma(4) + arg.c_inv * x0);
          } else {
            Vector x = arg.x[src_idx](my_flavor_idx, my_spinor_parity);
            out += x; // just directly add since twist already applied in the dslash
          }
        } else if (mykernel_type != INTERIOR_KERNEL && active) {
          // if we're not the interior kernel, then we must sum the partial
          Vector x = arg.out[src_idx](my_flavor_idx, my_spinor_parity);
          out += x;
        }
      }

      if constexpr (!dagger || Arg::asymmetric) { // apply A^{-1} to D*in
        SharedMemoryCache<Vector> cache {*this};
        if (!allthreads || alive) {
          if (isComplete<mykernel_type>(arg, coord) && active) {
            // to apply the preconditioner we need to put "out" in shared memory so the other flavor can access it
            cache.save(out);
            //cache.save(out, tid.x, tid.y, tid.z);
          }
        }
        cache.sync(); // safe to sync here since other threads will exit if allowed, or all be here
        if (!allthreads || alive) {
          if (isComplete<mykernel_type>(arg, coord) && active) {
            if (flavor == 0)
              out = arg.a * (out + arg.b * out.igamma(4) + arg.c * cache.load_y(target::thread_idx().y + 1));
	      //out = arg.a * (out + arg.b * out.igamma(4) + arg.c * cache.load(tid.x, tid.y + 1, tid.z));
            else
              out = arg.a * (out - arg.b * out.igamma(4) + arg.c * cache.load_y(target::thread_idx().y - 1));
	      //out = arg.a * (out - arg.b * out.igamma(4) + arg.c * cache.load(tid.x, tid.y - 1, tid.z));
          }
        }
      }

      if (!allthreads || alive)
        if (mykernel_type != EXTERIOR_KERNEL_ALL || active) arg.out[src_idx](my_flavor_idx, my_spinor_parity) = out;
    }
  };

} // namespace quda
