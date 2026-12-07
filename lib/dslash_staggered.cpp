#include <instantiate_dslash.h>
#include <dslash_quda.h>

/**
   This is a staggered Dirac operator
*/

namespace quda
{

  template <typename Float, int nColor, typename DDArg, QudaReconstructType recon_u> struct StaggeredApply {
    StaggeredApply(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                   cvector_ref<const ColorSpinorField> &x, const GaugeField &U, real_t a, int parity, bool dagger,
                   const int *comm_override, StaggeredLocalType local, TimeProfile &profile);
  };

  void ApplyStaggered(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in, const GaugeField &U,
                      real_t a, cvector_ref<const ColorSpinorField> &x, int parity, bool dagger,
                      const int *comm_override, TimeProfile &profile)
  {
    if constexpr (is_enabled<QUDA_STAGGERED_DSLASH>()) {
      instantiate<StaggeredApply, ReconstructStaggered>(out, in, x, U, a, parity, dagger, comm_override,
                                                        StaggeredLocalType::NONE, profile);
    } else {
      errorQuda("Staggered operator has not been built");
    }
  }

  void ApplyStaggeredLocal(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                           const GaugeField &U, real_t a, cvector_ref<const ColorSpinorField> &x, int parity,
                           bool dagger, StaggeredLocalType local, TimeProfile &profile)
  {
    if constexpr (is_enabled<QUDA_STAGGERED_DSLASH>()) {
      if (local == StaggeredLocalType::NONE) errorQuda("Local staggered operator requires a local type");
      // the rank boundaries are set by the partitioning, regardless of any Schwarz comms override
      constexpr int comm_override[4] = {1, 1, 1, 1};
      instantiate<StaggeredApply, ReconstructStaggered>(out, in, x, U, a, parity, dagger, comm_override, local,
                                                        profile);
    } else {
      errorQuda("Staggered operator has not been built");
    }
  }

} // namespace quda
