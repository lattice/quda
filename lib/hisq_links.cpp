#include <gauge_field.h>
#include <llfat.h>
#include <unitarization_links.h>
#include <malloc_quda.h>

namespace quda
{

  void computeHisqLinks(GaugeField *fat, GaugeField *lng, const GaugeField &w, const double coeff[6])
  {
    // the link kernels read W in its own reconstruct (18 or 13), so it is not unpacked
    if (lng) longKSLink(*lng, w, coeff);
    if (fat) fatKSLink(*fat, w, coeff);
  }

  void changeHisqLinksNaik(GaugeField &fat, GaugeField &lng, const GaugeField &w, double one_link_delta,
                           double long_ratio, const double coeff[6])
  {
    if (fat.Reconstruct() != QUDA_RECONSTRUCT_NO || fat.Precision() != w.Precision())
      errorQuda("Fat links must be reconstruct 18 in W's precision (have reconstruct %d precision %d, W precision %d)",
                fat.Reconstruct(), fat.Precision(), w.Precision());
    if (lng.Reconstruct() == QUDA_RECONSTRUCT_NO && lng.Precision() != w.Precision())
      errorQuda("Reconstruct-18 long links must be in W's precision (have precision %d, W precision %d)",
                lng.Precision(), w.Precision());

    addOneLink(fat, w, one_link_delta);
    // A compressed long link does not store the third row a rescale needs, nor its phase
    // separately from the rows, so it is recomputed from W, as computeHisqLinks computes it
    if (lng.Reconstruct() == QUDA_RECONSTRUCT_NO)
      ax(long_ratio, lng);
    else
      longKSLink(lng, w, coeff);
  }

  std::pair<GaugeField, GaugeField> computeHisqAuxLinks(GaugeField &&u, const GaugeFieldParam &v_param,
                                                        const GaugeFieldParam &w_param, const double fat7_coeff[6])
  {
    bool v_extended = false;
    for (int d = 0; d < 4; d++) v_extended = v_extended || v_param.r[d] > 0;

    // V is computed on the unextended lattice; if it is kept extended, it is copied into place
    // once W is unitarized from it
    GaugeFieldParam fat_param(v_param);
    if (v_extended) {
      for (int d = 0; d < 4; d++) {
        fat_param.x[d] = v_param.x[d] - 2 * v_param.r[d];
        fat_param.r[d] = 0;
      }
      fat_param.ghostExchange = QUDA_GHOST_EXCHANGE_NO;
    }
    fat_param.create = QUDA_ZERO_FIELD_CREATE;
    GaugeField fat(fat_param);

    fatKSLink(fat, u, fat7_coeff);
    u = GaugeField(); // release U before allocating W and V

    const double unitarize_eps = 1e-14;
    const double max_error = 1e-10;
    const int reunit_allow_svd = 1;
    const int reunit_svd_only = 0;
    const double svd_rel_error = 1e-6;
    const double svd_abs_error = 1e-6;
    setUnitarizeLinksConstants(unitarize_eps, max_error, reunit_allow_svd, reunit_svd_only, svd_rel_error,
                               svd_abs_error);

    GaugeField w(w_param);
    int *fails_h = static_cast<int *>(host_pinned_malloc(sizeof(int)));
    int *fails_d = static_cast<int *>(get_mapped_device_pointer(fails_h));
    *fails_h = 0;
    unitarizeLinks(w, fat, fails_d);
    int fails = *fails_h;
    host_free(fails_h);
    if (fails > 0) errorQuda("Error in unitarization component of the hisq fattening: %d failures", fails);
    if (w.GhostExchange() == QUDA_GHOST_EXCHANGE_EXTENDED) w.exchangeExtendedGhost(w.R());

    if (!v_extended) return {std::move(fat), std::move(w)};

    GaugeField v(v_param);
    v.copy(fat);
    v.exchangeExtendedGhost(v.R());
    return {std::move(v), std::move(w)};
  }

} // namespace quda
