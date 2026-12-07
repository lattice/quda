#pragma once

#include <tunable_nd.h>
#include <dslash_quda.h>
#include <kernels/dslash_staggered_local.cuh>

namespace quda
{

  template <typename Arg> class StaggeredLocalHalo : public TunableKernel3D
  {
    const Arg &arg;
    const ColorSpinorField &halo;
    unsigned int minThreads() const override { return arg.threads; }

  public:
    StaggeredLocalHalo(const Arg &arg, const ColorSpinorField &halo) :
      TunableKernel3D(halo, (halo.X(4) + Arg::n_src_tile - 1) / Arg::n_src_tile, arg.nParity), arg(arg), halo(halo)
    {
      strcat(aux, Arg::improved ? ",improved" : ",naive");
      strcat(aux, ",n_rhs_tile=");
      char tile_str[16];
      i32toa(tile_str, Arg::n_src_tile);
      strcat(aux, tile_str);
      if constexpr (dslash_double_store()) strcat(aux, ",double_store");
      strcat(aux, comm_dim_partitioned_string());
      apply(device::get_default_stream());
    }

    void apply(const qudaStream_t &stream) override
    {
      TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
      StaggeredLocalHaloArg<Arg> local_arg(arg);
      void *ghost[8] = {};
      for (int dim = 0; dim < 4; dim++)
        for (int dir = 0; dir < 2; dir++)
          ghost[2 * dim + dir] = const_cast<char *>(static_cast<const char *>(halo.Ghost2())) + halo.GhostOffset(dim, dir);
      local_arg.arg.halo.resetGhost(ghost, halo.SiteSubset());
      launch<staggered_local_halo>(tp, stream, local_arg);
    }

    long long flops() const override
    {
      int mv_flops = (8 * halo.Ncolor() - 2) * halo.Ncolor();
      long long sites = static_cast<long long>(arg.threads) * arg.nParity * halo.X(4);
      // with the improved operator, one in three ghost slices also has a one-hop term
      return (mv_flops + (Arg::improved ? (mv_flops + 2 * halo.Ncolor()) / 3 : 0)) * sites;
    }

    long long bytes() const override
    {
      int gauge_bytes = static_cast<int>(Arg::improved ? Arg::reconstruct_l : Arg::reconstruct_u) * halo.Precision();
      int spinor_bytes = 2 * halo.Ncolor() * halo.Precision() + (isFixed<typename Arg::Float>::value ? sizeof(float) : 0);
      long long sites = static_cast<long long>(arg.threads) * arg.nParity * halo.X(4);
      long long bytes_ = (gauge_bytes + 2 * spinor_bytes) * sites;
      if (Arg::improved)
        bytes_ += (static_cast<int>(Arg::reconstruct_u) * halo.Precision() + spinor_bytes) * sites / 3;
      return bytes_;
    }
  };

  /**
     @brief Apply a staggered dslash with zero Dirichlet boundaries on
     each rank, without any communication.  This runs the interior
     kernel alone, and with LOCAL_HALO it then fills the halo with D
     applied to the local sites of x and runs the fused exterior
     kernel on it.
     @param[in,out] dslash The dslash to apply
     @param[in] halo The halo field of the dslash
     @param[in] local Whether to build the halo from x or drop it
  */
  template <typename D> void applyStaggeredLocal(D &dslash, const ColorSpinorField &halo, StaggeredLocalType local)
  {
    auto &arg = dslash.dslashParam;
    arg.kernel_type = INTERIOR_KERNEL;
    arg.threads = halo.getDslashConstant().volume_4d_cb;
    dslash.setShmem(0);
    dslash.apply(device::get_default_stream());

    bool partitioned = false;
    for (int d = 0; d < 4; d++) partitioned = partitioned || arg.commDim[d];
    if (local != StaggeredLocalType::LOCAL_HALO || !partitioned) return;

    dslash::setFusedParam(arg, dslash, halo);
    StaggeredLocalHalo<std::remove_reference_t<decltype(arg)>> local_halo(arg, halo);
    dslash.apply(device::get_default_stream());
  }

} // namespace quda
