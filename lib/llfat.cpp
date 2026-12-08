#include <gauge_field.h>
#include <llfat.h>
#include <instantiate.h>
#include <cmath>
#include <algorithm>

#define MIN_COEFF 1e-7

namespace quda
{

  template <typename Float, QudaReconstructType recon>
  void applyLongLink(const GaugeField &u, GaugeField &lng, double coeff);

  template <typename Float, QudaReconstructType recon>
  void applyFatLink(const GaugeField &u, GaugeField &fat, GaugeField &s3, GaugeField &s5, const double *coeff);

  void computeLongLink(GaugeField &lng, const GaugeField &u, double coeff)
  {
    instantiatePrecReconNo12(u, [&]<typename Float, QudaReconstructType recon>() { // u first so we pick its recon
      applyLongLink<Float, recon>(u, lng, coeff);
    });
  }

  void longKSLink(GaugeField &lng, const GaugeField &u, const double *coeff)
  {
    if constexpr (is_enabled<QUDA_STAGGERED_DSLASH>()) {
      getProfile().TPSTART(QUDA_PROFILE_COMPUTE);
      // the long link is a product of three unitary input links (scaled by u.LinkMax() if that exceeds one)
      lng.setLinkBound(std::abs(coeff[1]) * std::pow(std::max(1.0, static_cast<double>(u.LinkMax())), 3));
      computeLongLink(lng, u, coeff[1]);
      getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);
    } else {
      errorQuda("Long-link computation requires staggered operator to be enabled");
    }
  }

  void fatKSLink(GaugeField &fat, const GaugeField &u, const double *coeff)
  {
    if constexpr (is_enabled<QUDA_STAGGERED_DSLASH>()) {
      getProfile().TPSTART(QUDA_PROFILE_COMPUTE);

      if (((fat.X()[0] % 2 != 0) || (fat.X()[1] % 2 != 0) || (fat.X()[2] % 2 != 0) || (fat.X()[3] % 2 != 0))
          && (u.Reconstruct() != QUDA_RECONSTRUCT_NO)) {
        errorQuda("Reconstruct %d and odd dimension size is not supported by link fattening code (yet)", u.Reconstruct());
      }

      // drop negligible staple coefficients
      double c[6];
      for (int i = 0; i < 6; i++) c[i] = coeff[i];
      if (fabs(c[2]) < MIN_COEFF && fabs(c[3]) < MIN_COEFF && fabs(c[4]) < MIN_COEFF && fabs(c[5]) < MIN_COEFF)
        c[2] = c[3] = c[4] = c[5] = 0.0;
      if (fabs(c[4]) <= MIN_COEFF) c[4] = 0.0;
      c[0] = coeff[0] - 6.0 * coeff[5] + 6.0 * c[5]; // the one-link coefficient is c[0] - 6 c[5] (see FatLinkArg)

      // The 3-staples of one direction (slot nu) and its 5-staples (slot (nu, rho) pair, tensor geometry), over the
      // extended volume.  A priori bounds assume unitary input links (scaled by u.LinkMax() if that exceeds one), so
      // a product of k links has elements bounded by m^k with m >= 1; each staple sums a forward and backward path.
      GaugeFieldParam sParam(u);
      sParam.reconstruct = QUDA_RECONSTRUCT_NO;
      sParam.setPrecision(sParam.Precision());
      sParam.create = QUDA_NULL_FIELD_CREATE;
      sParam.link_type = QUDA_GENERAL_LINKS;
      GaugeField s3(sParam);
      sParam.geometry = QUDA_TENSOR_GEOMETRY;
      sParam.ghostExchange = QUDA_GHOST_EXCHANGE_NO;
      for (int d = 0; d < 4; d++) sParam.r[d] = 0;
      GaugeField s5(sParam);
      const double m = std::max(1.0, static_cast<double>(u.LinkMax()));
      s3.setLinkBound(2 * m * m * m);
      s5.setLinkBound(4 * std::pow(m, 5));

      // Each fat link is summed in registers and stored once, so only the final value needs a bound: the one-link
      // term (whose coefficient cancels the 6 retraced paths in the Lepage term), and the 6 3-staple, 24 5-staple,
      // 48 7-staple and 12 Lepage paths
      fat.setLinkBound(std::abs(c[0] - 6.0 * c[5]) * m + 6 * std::abs(c[2]) * std::pow(m, 3)
                       + 24 * std::abs(c[3]) * std::pow(m, 5) + 48 * std::abs(c[4]) * std::pow(m, 7)
                       + 12 * std::abs(c[5]) * std::pow(m, 5));

      instantiatePrecReconNo12(
        u, [&]<typename Float, QudaReconstructType recon>() { applyFatLink<Float, recon>(u, fat, s3, s5, c); });

      getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);
    } else {
      errorQuda("Fat-link computation requires staggered oprator to be enabled");
    }
  }

} // namespace quda

#undef MIN_COEFF
