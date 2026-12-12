#include <cmath>
#include <multigrid_check.h>
#include <blas_quda.h>
#include <util_quda.h>

namespace quda
{

  namespace multigrid_check
  {

    using namespace blas;

    double tolerance(QudaPrecision prec)
    {
      // may want to revisit this---these were relaxed for cases where ghost_precision < precision
      // these were set while hacking in tests of quarter precision ghosts
      // moreover, we can improve the precision of block ortho with a tighter max than 1.0
      switch (prec) {
      case QUDA_QUARTER_PRECISION: return 5e-2;
      case QUDA_HALF_PRECISION: return 5e-2;
      case QUDA_SINGLE_PRECISION: return 2e-3;
      default: return 1e-8;
      }
    }

    bool exceeds(double deviation, double tol)
    {
      return (deviation > tol || std::isnan(deviation) || std::isinf(deviation));
    }

    std::vector<deviation> projector(const Transfer &T, cvector_ref<const ColorSpinorField> &B,
                                     cvector_ref<ColorSpinorField> &fine, cvector_ref<ColorSpinorField> &coarse)
    {
      if (fine.size() != B.size() || coarse.size() != B.size())
        errorQuda("Workspace sizes (fine %lu, coarse %lu) do not match the number of vectors %lu", fine.size(),
                  coarse.size(), B.size());

      // change fine to match B basis to allow comparison
      auto basis = fine[0].GammaBasis();
      for (auto i = 0u; i < fine.size(); i++) fine[i].GammaBasis(B[0].GammaBasis());
      T.R(coarse, B);
      T.P(fine, coarse);

      auto B_norm = norm2(B);
      auto max_deviation = blas::max_deviation(B, fine);
      auto l2 = xmyNorm(B, fine);
      auto coarse_norm = norm2(coarse);
      auto fine_norm = norm2(fine);

      std::vector<deviation> dev(B.size());
      for (auto i = 0u; i < B.size(); i++) {
        dev[i].l2 = sqrt(l2[i]) / B_norm[i];
        dev[i].max = max_deviation[i][0];
        logQuda(QUDA_VERBOSE,
                "Vector %u: L2 norms v_k = %e P^\\dagger v_k = %e (1 - P P^\\dagger) v_k = %e; Deviations: L2 relative "
                "= %e, max = %e\n",
                i, B_norm[i], coarse_norm[i], fine_norm[i], dev[i].l2, dev[i].max);
      }
      for (auto i = 0u; i < fine.size(); i++) fine[i].GammaBasis(basis); // restore basis

      return dev;
    }

    deviation restrict_prolong(const Transfer &T, const ColorSpinorField &eta, ColorSpinorField &fine,
                               ColorSpinorField &coarse)
    {
      T.P(fine, eta);
      T.R(coarse, fine);
      auto r2 = norm2(coarse);
      deviation dev;
      dev.max = blas::max_deviation(coarse, eta)[0];
      dev.l2 = sqrt(xmyNorm(eta, coarse) / norm2(eta));
      logQuda(QUDA_VERBOSE, "L2 norms %e %e (fine tmp %e); Deviations: L2 relative = %e, max = %e\n", norm2(eta), r2,
              norm2(fine), dev.l2, dev.max);
      return dev;
    }

    bool can_check_coarse_op(QudaTransferType transfer_type, QudaDiracType dirac_type, const int geo_block_size[4],
                             std::string *reason)
    {
      auto set_reason = [&](const std::string &r) {
        if (reason) *reason = r;
      };

      if ((transfer_type == QUDA_TRANSFER_OPTIMIZED_KD || transfer_type == QUDA_TRANSFER_OPTIMIZED_KD_DROP_LONG)
          && (dirac_type == QUDA_STAGGERED_DIRAC || dirac_type == QUDA_STAGGEREDPC_DIRAC
              || dirac_type == QUDA_ASQTAD_DIRAC || dirac_type == QUDA_ASQTADPC_DIRAC)) {
        // If we're doing an optimized build with the staggered operator, we need to skip the verify on level 0
        set_reason("staggered -> staggered KD is not a \"real\" coarsen");
        return false;
      }

      // If we're doing anything with the asqtad operator, the long links can make verification difficult
      if (dirac_type == QUDA_ASQTAD_DIRAC || dirac_type == QUDA_ASQTADKD_DIRAC || dirac_type == QUDA_ASQTADPC_DIRAC) {
        if (transfer_type == QUDA_TRANSFER_COARSE_KD || transfer_type == QUDA_TRANSFER_OPTIMIZED_KD_DROP_LONG) {
          set_reason("the naively coarsened KD operator with asqtad long links");
          return false;
        } else if (transfer_type == QUDA_TRANSFER_AGGREGATE || transfer_type == QUDA_TRANSFER_OPTIMIZED_KD) {
          // need to see if the aggregate is smaller than 3 in any direction
          for (int d = 0; d < 4; d++) {
            if (geo_block_size[d] < 3) {
              set_reason("aggregation geo_block_size[" + std::to_string(d) + "] = " + std::to_string(geo_block_size[d])
                         + " is less than 3 for asqtad coarsen");
              return false;
            }
          }
        }
      }

      return true;
    }

    deviation coarse_op(const Transfer &T, const DiracMatrix &mat_residual, const Dirac &smoother,
                        const DiracCoarse &coarse, bool preconditioned, int level, double delta_mu_factor,
                        const ColorSpinorField &eta, ColorSpinorField &fine_in, ColorSpinorField &fine_out,
                        ColorSpinorField &emulated, ColorSpinorField &native)
    {
      const Dirac &residual = *mat_residual.Expose();

      // put a non-trivial vector on the fine level
      T.P(fine_in, eta);

      if (preconditioned) {
        real_t kappa = residual.Kappa();
        real_t mass = residual.Mass();
        if (level == 0) {
          if (fine_in.Nspin() == 4) {
            smoother.DslashXpay(fine_out.Even(), fine_in.Odd(), QUDA_EVEN_PARITY, fine_in.Even(), -kappa);
            smoother.DslashXpay(fine_out.Odd(), fine_in.Even(), QUDA_ODD_PARITY, fine_in.Odd(), -kappa);
          } else if (fine_in.Nspin() == 2) { // if the coarse op is on top
            smoother.DslashXpay(fine_out.Even(), fine_in.Odd(), QUDA_EVEN_PARITY, fine_in.Even(), 1.0);
            smoother.DslashXpay(fine_out.Odd(), fine_in.Even(), QUDA_ODD_PARITY, fine_in.Odd(), 1.0);
          } else { // staggered
            smoother.DslashXpay(fine_out.Even(), fine_in.Odd(), QUDA_EVEN_PARITY, fine_in.Even(),
                                2.0 * mass); // stag convention
            smoother.DslashXpay(fine_out.Odd(), fine_in.Even(), QUDA_ODD_PARITY, fine_in.Odd(),
                                2.0 * mass); // stag convention
          }
        } else { // this is a hack since the coarse Dslash doesn't properly use the same xpay conventions yet
          smoother.DslashXpay(fine_out.Even(), fine_in.Odd(), QUDA_EVEN_PARITY, fine_in.Even(), 1.0);
          smoother.DslashXpay(fine_out.Odd(), fine_in.Even(), QUDA_ODD_PARITY, fine_in.Odd(), 1.0);
        }
      } else {
        mat_residual(fine_out, fine_in);
      }

      T.R(emulated, fine_out);
      coarse.M(native, eta);

      real_t native_nrm = norm2(native);
      deviation dev;
      dev.max = blas::max_deviation(native, emulated)[0];
      dev.l2 = sqrt(xmyNorm(emulated, native) / norm2(emulated));

      if (residual.Mu() != 0.0 && delta_mu_factor != 0.0) {
        // When the mu is shifted on the coarse level; we can compute exactly the error we introduce in the check:
        //  it is given by 2*kappa*delta_mu || eta ||; where eta is the random vector generated for the test
        real_t delta_a = delta_mu_factor * 2.0 * residual.Kappa() * residual.Mu()
          * static_cast<real_t>(static_cast<int>(T.Vectors().TwistFlavor()));
        dev.l2 -= quda::fabs(delta_a) * sqrt(norm2(eta) / norm2(emulated));
        dev.l2 = quda::fabs(dev.l2);
        dev.max -= quda::fabs(delta_a);
      }
      logQuda(QUDA_VERBOSE, "L2 norms: Emulated = %e, Native = %e; Deviations: L2 relative = %e, max = %e\n",
              norm2(emulated), native_nrm, dev.l2, dev.max);

      return dev;
    }

    deviation coarse_pc_dslash(const DiracCoarse &coarse, const DiracCoarsePC &coarse_pc, const ColorSpinorField &eta,
                               ColorSpinorField &emulated, ColorSpinorField &native, QudaParity parity)
    {
      auto &emulated_p = parity == QUDA_EVEN_PARITY ? emulated.Even() : emulated.Odd();
      auto &native_p = parity == QUDA_EVEN_PARITY ? native.Even() : native.Odd();
      auto &eta_other = parity == QUDA_EVEN_PARITY ? eta.Odd() : eta.Even();

      coarse.Dslash(native_p, eta_other, parity);
      coarse.CloverInv(emulated_p, native_p, parity);
      coarse_pc.Dslash(native_p, eta_other, parity);

      real_t native_nrm = norm2(native_p);
      deviation dev;
      dev.max = blas::max_deviation(native_p, emulated_p)[0];
      dev.l2 = sqrt(xmyNorm(emulated_p, native_p) / norm2(emulated_p));
      logQuda(QUDA_VERBOSE, "L2 norms: Emulated = %e, Native = %e; Deviations: L2 relative = %e, max = %e\n",
              norm2(emulated_p), native_nrm, dev.l2, dev.max);
      return dev;
    }

    double normality(const Dirac &dirac, bool normal_op, const ColorSpinorField &eta, ColorSpinorField &tmp)
    {
      if (normal_op)
        dirac.MdagM(tmp, eta);
      else
        dirac.M(tmp, eta);
      complex_t dot = cDotProduct(eta, tmp);
      double dev = quda::fabs(dot.imag()) / quda::fabs(dot.real());
      logQuda(QUDA_VERBOSE,
              "Normal operator test (eta^dag M^dag M eta): real=%e imag=%e, relative imaginary deviation=%e\n",
              (double)real(dot), (double)imag(dot), dev);
      return dev;
    }

  } // namespace multigrid_check

} // namespace quda
