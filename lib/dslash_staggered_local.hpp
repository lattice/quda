#pragma once

#include <dslash.h>
#include <dslash_quda.h>
#include <kernels/dslash_staggered_local.cuh>

namespace quda
{

  /**
     @brief Driver for the out-and-back paths of the rank-local
     staggered dslash through the ghost sites, which are accumulated
     onto the result of the interior kernel by a kernel over the lines
     in each partitioned dimension, with no halo.
  */
  template <typename Arg> class StaggeredLocalHalo : public Dslash<staggered_local_halo, Arg>
  {
    using Dslash = Dslash<staggered_local_halo, Arg>;
    using Dslash::arg;
    using Dslash::halo;
    using Dslash::in;
    const GaugeField &U;
    const GaugeField &L;

  public:
    StaggeredLocalHalo(Arg &arg, cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                       const ColorSpinorField &halo, const GaugeField &U, const GaugeField &L) :
      Dslash(arg, out, in, halo), U(U), L(L)
    {
    }

    void apply(const qudaStream_t &stream) override
    {
      TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
      Dslash::template setParam<Arg::improved>(tp, U, L);
      // operator is anti-Hermitian so do not instantiate dagger
      if (arg.xpay)
        launch<true>(tp, stream);
      else
        launch<false>(tp, stream);
    }

    template <bool xpay> void launch(TuneParam &tp, const qudaStream_t &stream)
    {
      switch (arg.kernel_type) {
      case EXTERIOR_KERNEL_X:
        Dslash::template launch<packStaggeredShmem, false, xpay, EXTERIOR_KERNEL_X>(tp, stream);
        break;
      case EXTERIOR_KERNEL_Y:
        Dslash::template launch<packStaggeredShmem, false, xpay, EXTERIOR_KERNEL_Y>(tp, stream);
        break;
      case EXTERIOR_KERNEL_Z:
        Dslash::template launch<packStaggeredShmem, false, xpay, EXTERIOR_KERNEL_Z>(tp, stream);
        break;
      case EXTERIOR_KERNEL_T:
        Dslash::template launch<packStaggeredShmem, false, xpay, EXTERIOR_KERNEL_T>(tp, stream);
        break;
      default: errorQuda("Unexpected kernel type %d", arg.kernel_type);
      }
    }

    /**
       Each line of the improved operator has three long and one fat
       link, three sites of x, and three output sites, with eight
       matrix-vector products and the accumulation onto the output.  The
       naive operator has one link, site of x and output site per line.
    */
    long long flops() const override
    {
      int mv_flops = (8 * in.Ncolor() - 2) * in.Ncolor();
      int add_flops = 2 * in.Ncolor();
      long long lines = static_cast<long long>(arg.threads) * arg.nParity * halo.X(4);
      return (Arg::improved ? 8 * mv_flops + 6 * add_flops : 2 * mv_flops + add_flops) * lines;
    }

    long long bytes() const override
    {
      int fat_bytes = static_cast<int>(Arg::reconstruct_u) * in.Precision();
      int long_bytes = static_cast<int>(Arg::reconstruct_l) * in.Precision();
      int spinor_bytes = 2 * in.Ncolor() * in.Precision() + (isFixed<typename Arg::Float>::value ? sizeof(float) : 0);
      long long lines = static_cast<long long>(arg.threads) * arg.nParity * halo.X(4);
      return (Arg::improved ? fat_bytes + 3 * long_bytes + 9 * spinor_bytes : fat_bytes + 3 * spinor_bytes) * lines;
    }
  };

  /**
     @brief Apply a staggered dslash with zero Dirichlet boundaries on
     each rank, without any communication.  This runs the interior
     kernel of the given dslash, and with LOCAL_HALO it then
     accumulates the out-and-back paths through the ghost sites, acting
     on arg.x, onto the face sites of each partitioned dimension.
     @param[in,out] dslash The dslash to apply
     @param[in] arg The dslash's parameter struct
     @param[out] out The output fields
     @param[in] in The input fields
     @param[in] halo The halo field of the dslash
     @param[in] U The (fat) gauge field
     @param[in] L The long gauge field (aliases U for the naive operator)
     @param[in] local Whether to include the out-and-back paths or drop them
  */
  template <typename D, typename Arg>
  void applyStaggeredLocal(D &dslash, Arg &arg, cvector_ref<ColorSpinorField> &out,
                           cvector_ref<const ColorSpinorField> &in, const ColorSpinorField &halo, const GaugeField &U,
                           const GaugeField &L, StaggeredLocalType local)
  {
    arg.kernel_type = INTERIOR_KERNEL;
    arg.threads = halo.getDslashConstant().volume_4d_cb;
    dslash.setShmem(0);
    dslash.apply(device::get_default_stream());

    bool partitioned = false;
    for (int d = 0; d < 4; d++) partitioned = partitioned || arg.commDim[d];
    if (local != StaggeredLocalType::LOCAL_HALO || !partitioned) return;

    // one kernel per dimension, so that the face sites shared between dimensions are updated in turn
    StaggeredLocalHalo<Arg> local_halo(arg, out, in, halo, U, L);
    for (int d = 0; d < 4; d++) {
      if (!arg.commDim[d]) continue;
      arg.kernel_type = static_cast<KernelType>(d);
      arg.threads = 2 * halo.getDslashConstant().ghostFaceCB[d]; // one thread per line in dimension d
      local_halo.apply(device::get_default_stream());
    }
  }

} // namespace quda
