#include <instantiate_dslash.h>
#include <dslash_quda.h>

/**
   This is a staggered Dirac operator
*/

namespace quda
{

  template <typename Float, int nColor, typename DDArg, QudaReconstructType recon_l> struct ImprovedStaggeredApply {
    ImprovedStaggeredApply(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                           cvector_ref<const ColorSpinorField> &x, const GaugeField &L, const GaugeField &U, real_t a,
                           int parity, bool dagger, const int *comm_override, StaggeredLocalType local,
                           TimeProfile &profile);
  };

  void ApplyImprovedStaggered(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                              const GaugeField &U, const GaugeField &L, real_t a, cvector_ref<const ColorSpinorField> &x,
                              int parity, bool dagger, const int *comm_override, TimeProfile &profile)
  {
    if constexpr (is_enabled<QUDA_ASQTAD_DSLASH>()) {
      for (int i = 0; i < 4; i++) {
        if (comm_dim_partitioned(i) && (U.X()[i] < 6)) {
          errorQuda("partitioned dimension with local size less than 6 is not supported in improved staggered dslash");
        }
      }
      // L must be first gauge field argument since we template on long reconstruct
      instantiate<ImprovedStaggeredApply, ReconstructStaggered>(out, in, x, L, U, a, parity, dagger, comm_override,
                                                                StaggeredLocalType::NONE, profile);
    } else {
      errorQuda("Improved staggered operator has not been built");
    }
  }

  void ApplyImprovedStaggeredLocal(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                   const GaugeField &U, const GaugeField &L, real_t a,
                                   cvector_ref<const ColorSpinorField> &x, int parity, bool dagger,
                                   StaggeredLocalType local, TimeProfile &profile)
  {
    if constexpr (is_enabled<QUDA_ASQTAD_DSLASH>()) {
      if (local == StaggeredLocalType::NONE) errorQuda("Local improved staggered operator requires a local type");
      for (int i = 0; i < 4; i++) {
        if (comm_dim_partitioned(i) && (U.X()[i] < 6)) {
          errorQuda("partitioned dimension with local size less than 6 is not supported in improved staggered dslash");
        }
      }
      // the rank boundaries are set by the partitioning, regardless of any Schwarz comms override
      constexpr int comm_override[4] = {1, 1, 1, 1};
      // L must be first gauge field argument since we template on long reconstruct
      instantiate<ImprovedStaggeredApply, ReconstructStaggered>(out, in, x, L, U, a, parity, dagger, comm_override,
                                                                local, profile);
    } else {
      errorQuda("Improved staggered operator has not been built");
    }
  }

} // namespace quda
