#include <quda_internal.h>
#include <resident_gauge_state.h>

namespace quda
{

  static ResidentGaugeState state;

  const ResidentGaugeState &residentGaugeState() { return state; }

  uint64_t bumpResidentGaugeVersion() { return ++state.u_version; }

  bool residentHisqAuxCurrent() { return state.vw_version != 0 && state.vw_version == state.u_version; }

  bool residentHisqAuxCurrent(const std::vector<double> &coeff)
  { return residentHisqAuxCurrent() && state.vw_coeff == coeff; }

  void setResidentHisqAuxBuilt(const std::vector<double> &coeff)
  {
    if (state.u_version == 0) errorQuda("No resident gauge field to build the HISQ auxiliary links from");
    state.vw_version = state.u_version;
    state.vw_coeff = coeff;
  }

  void invalidateResidentHisqAux()
  {
    state.vw_version = 0;
    state.vw_coeff.clear();
  }

  bool residentKSLinkCurrent(const std::vector<double> &coeff, double naik_epsilon)
  {
    return state.x_version != 0 && state.x_version == state.u_version && state.x_naik_epsilon == naik_epsilon
      && state.x_coeff == coeff;
  }

  void setResidentKSLinkBuilt(const std::vector<double> &coeff, double naik_epsilon)
  {
    if (state.u_version == 0) errorQuda("No resident gauge field to build the fat/long links from");
    state.x_version = state.u_version;
    state.x_naik_epsilon = naik_epsilon;
    state.x_coeff = coeff;
  }

  void invalidateResidentKSLink()
  {
    state.x_version = 0;
    state.x_naik_epsilon = 0.0;
    state.x_coeff.clear();
  }

  void resetResidentGaugeState() { state = ResidentGaugeState(); }

} // namespace quda
