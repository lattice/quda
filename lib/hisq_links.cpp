#include <gauge_field.h>
#include <llfat.h>
#include <unitarization_links.h>
#include <malloc_quda.h>

namespace quda
{

  /**
     @brief The link kernels read reconstruct 18 or 12; W in any other reconstruct is unpacked
     into w_unpacked
     @param[out] w_unpacked Holds the unpacked W, if one is needed
     @param[in] w W
     @param[in] exchange Whether the unpacked W's extended ghosts are needed
     @return W as the link kernels read it
   */
  static const GaugeField &readableW(GaugeField &w_unpacked, const GaugeField &w, bool exchange)
  {
    if (w.Reconstruct() == QUDA_RECONSTRUCT_NO || w.Reconstruct() == QUDA_RECONSTRUCT_12) return w;
    GaugeFieldParam param(w);
    param.create = QUDA_NULL_FIELD_CREATE;
    param.reconstruct = QUDA_RECONSTRUCT_NO;
    w_unpacked = GaugeField(param);
    w_unpacked.copy(w);
    if (exchange) w_unpacked.exchangeExtendedGhost(w_unpacked.R());
    return w_unpacked;
  }

  void computeHisqLinks(GaugeField *fat, GaugeField *lng, const GaugeField &w, const double coeff[6])
  {
    GaugeField w_unpacked;
    const GaugeField &in = readableW(w_unpacked, w, true);

    if (lng) longKSLink(*lng, in, coeff);
    if (fat) fatKSLink(*fat, in, coeff);
  }

  void changeHisqLinksNaik(GaugeField &fat, GaugeField &lng, const GaugeField &w, double one_link_delta,
                           double long_ratio)
  {
    for (auto f : {&fat, &lng})
      if (f->Reconstruct() != QUDA_RECONSTRUCT_NO || f->Precision() != w.Precision())
        errorQuda("Links must be reconstruct 18 in W's precision (have reconstruct %d precision %d, W precision %d)",
                  f->Reconstruct(), f->Precision(), w.Precision());

    // the one-link term reads only the interior of W, so no ghosts are needed
    GaugeField w_unpacked;
    addOneLink(fat, readableW(w_unpacked, w, false), one_link_delta);
    ax(long_ratio, lng);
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
