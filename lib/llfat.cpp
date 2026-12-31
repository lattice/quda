#include <gauge_field.h>
#include <llfat.h>
#include <instantiate.h>
#include <cmath>
#include <device.h>

#define MIN_COEFF 1e-7

namespace quda
{

  template <typename Float, QudaReconstructType recon>
  void applyLongLink(const GaugeField &u, GaugeField &lng, double coeff);

  template <typename Float, QudaReconstructType recon>
  void applyOneLink(const GaugeField &u, GaugeField &fat, double coeff, bool accumulate);

  template <typename Float, QudaReconstructType recon>
  void applyStaple(const GaugeField &u, GaugeField &fat, GaugeField &staple, const GaugeField &mulink, int nu, int dir1,
                   int dir2, double coeff, bool save_staple);

  template <typename Float, QudaReconstructType recon>
  void applyFatLinkStaged(const GaugeField &u, GaugeField &fat, GaugeField &s3, GaugeField &s5, const double *coeff);

  template <typename Float, QudaReconstructType recon>
  void applyFatLinkPerSite(const GaugeField &u, GaugeField &fat, const double *coeff);
  template <typename Float, QudaReconstructType recon>
  void applyFatLinkPerSiteShared(const GaugeField &u, GaugeField &fat, const double *coeff);

  /**
     QUDA_HISQ_FAT7 selects the fat-link (fat7 + Lepage) algorithm:
     0: the staple kernels, accumulating into the fat link (two lattice-wide staple temporaries)
     1: staged, the design of lattice/quda#1677: the 3- and 5-staples of one direction are stored, and
        each fat link is summed in registers and stored once (3- and 5-staple temporaries)
     2: per-site, every path of a fat link computed by one thread, no temporaries
     3: per-site with the inner staples shared: each distinct 3-staple inside the 7-staples is computed once, and
        the partial sums are kept in shared memory (no temporaries)
     The default is 3 where a block can have more than 128 KiB of shared memory, which leaves room for enough
     threads per SM alongside the partial sums, and 2 otherwise.
  */
  static int fat7Mode()
  {
    static const int mode = [] {
      const int default_mode = device::max_dynamic_shared_memory() > 128 * 1024 ? 3 : 2;
      char *env = getenv("QUDA_HISQ_FAT7");
      int m = env ? atoi(env) : default_mode;
      if (m < 0 || m > 3) errorQuda("Invalid QUDA_HISQ_FAT7=%d (0, 1, 2 or 3)", m);
      if (m != default_mode) logQuda(QUDA_SUMMARIZE, "HISQ fat link: QUDA_HISQ_FAT7=%d\n", m);
      return m;
    }();
    return mode;
  }

  /**
     @brief Dispatch on the input links' precision and reconstruct: 18 and 12 as for the other
     smearing kernels, and 13 for links that store their phase, such as the resident W, so they
     are read without unpacking them into a reconstruct-18 copy
  */
  template <typename Fn> void instantiateLlfat(const GaugeField &u, Fn &&fn)
  {
    if (u.Reconstruct() == QUDA_RECONSTRUCT_13) {
      if constexpr (is_enabled<QUDA_RECONSTRUCT_13>())
        instantiatePrecisionDS(u, [&]<typename Float>() { fn.template operator()<Float, QUDA_RECONSTRUCT_13>(); });
      else
        errorQuda("QUDA_RECONSTRUCT=%d does not enable %d", QUDA_RECONSTRUCT, QUDA_RECONSTRUCT_13);
    } else {
      instantiatePrecReconNo12(u, fn);
    }
  }

  void computeLongLink(GaugeField &lng, const GaugeField &u, double coeff)
  {
    instantiateLlfat(u, [&]<typename Float, QudaReconstructType recon>() { // u first so we pick its recon
      applyLongLink<Float, recon>(u, lng, coeff);
    });
  }

  void computeOneLink(GaugeField &fat, const GaugeField &u, double coeff, bool accumulate = false)
  {
    instantiateLlfat(
      u, [&]<typename Float, QudaReconstructType recon>() { applyOneLink<Float, recon>(u, fat, coeff, accumulate); });
  }

  // Compute the staple field for direction nu, excluding the directions dir1 and dir2.
  void computeStaple(GaugeField &fat, GaugeField &staple, const GaugeField &mulink, const GaugeField &u, int nu,
                     int dir1, int dir2, double coeff, bool save_staple)
  {
    instantiateLlfat(u, [&]<typename Float, QudaReconstructType recon>() {
      applyStaple<Float, recon>(u, fat, staple, mulink, nu, dir1, dir2, coeff, save_staple);
    });
  }

  /** the staple-kernel fat-link build (QUDA_HISQ_FAT7=0) */
  static void fatKSLinkStaples(GaugeField &fat, const GaugeField &u, const double *coeff)
  {
    GaugeFieldParam gParam(u);
    gParam.reconstruct = QUDA_RECONSTRUCT_NO;
    gParam.setPrecision(gParam.Precision());
    gParam.create = QUDA_NULL_FIELD_CREATE;
    GaugeField staple(gParam);
    GaugeField staple1(gParam);

    computeOneLink(fat, u, coeff[0] - 6.0 * coeff[5]);

    // Check the coefficients. If all of the following are zero, return.
    if (fabs(coeff[2]) >= MIN_COEFF || fabs(coeff[3]) >= MIN_COEFF || fabs(coeff[4]) >= MIN_COEFF
        || fabs(coeff[5]) >= MIN_COEFF) {

      for (int nu = 0; nu < 4; nu++) {
        computeStaple(fat, staple, u, u, nu, -1, -1, coeff[2], 1);

        if (coeff[5] != 0.0) computeStaple(fat, staple, staple, u, nu, -1, -1, coeff[5], 0);

        for (int rho = 0; rho < 4; rho++) {
          if (rho != nu) {

            computeStaple(fat, staple1, staple, u, rho, nu, -1, coeff[3], 1);

            if (fabs(coeff[4]) > MIN_COEFF) {
              for (int sig = 0; sig < 4; sig++) {
                if (sig != nu && sig != rho) { computeStaple(fat, staple, staple1, u, sig, nu, rho, coeff[4], 0); }
              } // sig
            }   // MIN_COEFF
          }
        } // rho
      }   // nu
    }
  }

  /**
     @brief The coefficients the fused kernels (QUDA_HISQ_FAT7=1, 2) take: negligible staple
     coefficients dropped as the staple kernels drop them, and c[0] set so that the kernels' one-link
     coefficient c[0] - 6 c[5] is coeff[0] - 6 coeff[5]
  */
  static void fusedFat7Coeff(double c[6], const double *coeff)
  {
    for (int i = 0; i < 6; i++) c[i] = coeff[i];
    if (fabs(c[2]) < MIN_COEFF && fabs(c[3]) < MIN_COEFF && fabs(c[4]) < MIN_COEFF && fabs(c[5]) < MIN_COEFF)
      c[2] = c[3] = c[4] = c[5] = 0.0;
    if (fabs(c[4]) <= MIN_COEFF) c[4] = 0.0;
    c[0] = coeff[0] - 6.0 * coeff[5] + 6.0 * c[5];
  }

  /** the staged fat-link build (QUDA_HISQ_FAT7=1) */
  static void fatKSLinkStaged(GaugeField &fat, const GaugeField &u, const double *coeff)
  {
    double c[6];
    fusedFat7Coeff(c, coeff);
    // the 3-staples of one direction (slot nu, over the extended volume) and its 5-staples (one slot per (nu, rho))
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
    instantiateLlfat(
      u, [&]<typename Float, QudaReconstructType recon>() { applyFatLinkStaged<Float, recon>(u, fat, s3, s5, c); });
  }

  /** the per-site fat-link build (QUDA_HISQ_FAT7=2) */
  static void fatKSLinkPerSite(GaugeField &fat, const GaugeField &u, const double *coeff)
  {
    double c[6];
    fusedFat7Coeff(c, coeff);
    instantiateLlfat(u,
                     [&]<typename Float, QudaReconstructType recon>() { applyFatLinkPerSite<Float, recon>(u, fat, c); });
  }

  /** the per-site fat-link build with shared inner staples (QUDA_HISQ_FAT7=3) */
  static void fatKSLinkPerSiteShared(GaugeField &fat, const GaugeField &u, const double *coeff)
  {
    double c[6];
    fusedFat7Coeff(c, coeff);
    instantiateLlfat(
      u, [&]<typename Float, QudaReconstructType recon>() { applyFatLinkPerSiteShared<Float, recon>(u, fat, c); });
  }

  void longKSLink(GaugeField &lng, const GaugeField &u, const double *coeff)
  {
    if constexpr (is_enabled<QUDA_STAGGERED_DSLASH>()) {
      getProfile().TPSTART(QUDA_PROFILE_COMPUTE);
      computeLongLink(lng, u, coeff[1]);
      getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);
    } else {
      errorQuda("Long-link computation requires staggered operator to be enabled");
    }
  }

  void addOneLink(GaugeField &fat, const GaugeField &u, double coeff)
  {
    if constexpr (is_enabled<QUDA_STAGGERED_DSLASH>()) {
      getProfile().TPSTART(QUDA_PROFILE_COMPUTE);
      computeOneLink(fat, u, coeff, true);
      getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);
    } else {
      errorQuda("Fat-link computation requires staggered operator to be enabled");
    }
  }

  void fatKSLink(GaugeField &fat, const GaugeField &u, const double *coeff)
  {
    if constexpr (is_enabled<QUDA_STAGGERED_DSLASH>()) {
      getProfile().TPSTART(QUDA_PROFILE_COMPUTE);

      // reconstruct 12 derives the MILC phases from the coordinates, which needs even dimensions
      if (((fat.X()[0] % 2 != 0) || (fat.X()[1] % 2 != 0) || (fat.X()[2] % 2 != 0) || (fat.X()[3] % 2 != 0))
          && (u.Reconstruct() == QUDA_RECONSTRUCT_12)) {
        errorQuda("Reconstruct %d and odd dimension size is not supported by link fattening code (yet)", u.Reconstruct());
      }

      switch (fat7Mode()) {
      case 0: fatKSLinkStaples(fat, u, coeff); break;
      case 1: fatKSLinkStaged(fat, u, coeff); break;
      case 3: fatKSLinkPerSiteShared(fat, u, coeff); break;
      default: fatKSLinkPerSite(fat, u, coeff); break;
      }

      getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);
    } else {
      errorQuda("Fat-link computation requires staggered oprator to be enabled");
    }
  }

} // namespace quda

#undef MIN_COEFF
