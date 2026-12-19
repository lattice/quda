#pragma once

#include <string>
#include <vector>
#include <color_spinor_field.h>
#include <transfer.h>
#include <dirac_quda.h>

/**
   @file multigrid_check.h

   @brief Consistency checks of the multigrid building blocks (the
   transfer operator and the coarse-grid operators).  Each check
   returns the deviations it measures rather than erroring, so it can
   be used both by MG::verify (which decides what is fatal) and by
   unit tests.  The individual checks only use their arguments;
   workspace fields are supplied by the caller.  check_level runs the
   whole sequence on one level.
*/

namespace quda
{

  struct MGParam;
  class RNG;

  namespace multigrid_check
  {

    /**
       @brief Deviation between two fields: the L2 norm of the
       difference relative to the L2 norm of the reference, and the
       maximum absolute deviation of any element
    */
    struct deviation {
      double l2 = 0.0;
      double max = 0.0;
    };

    /**
       @brief Tolerance used for the multigrid checks at a given
       precision (the minimum of the null-space and sloppy precisions
       in MG::verify)
       @param[in] prec Precision
       @return The tolerance
    */
    double tolerance(QudaPrecision prec);

    /**
       @brief Whether a deviation fails a tolerance: it exceeds it, or
       is NaN or Inf
       @param[in] deviation The deviation
       @param[in] tol The tolerance
       @return Whether the check fails
    */
    bool exceeds(double deviation, double tol);

    /**
       @brief Check that each near-null vector lies in the span of the
       prolongator, 0 = (1 - P R) v_k, i.e., that the block
       orthonormalization preserved it.  Only meaningful for
       aggregation transfer.
       @param[in] T The transfer operator
       @param[in] B The near-null vectors v_k
       @param[out] fine Fine workspace (one per vector); its gamma
       basis is temporarily set to that of B
       @param[out] coarse Coarse workspace (one per vector)
       @return The deviation for each vector
    */
    std::vector<deviation> projector(const Transfer &T, cvector_ref<const ColorSpinorField> &B,
                                     cvector_ref<ColorSpinorField> &fine, cvector_ref<ColorSpinorField> &coarse);

    /**
       @brief Check that restriction undoes prolongation, 0 = (1 - R P) eta_c
       @param[in] T The transfer operator
       @param[in] eta A (typically random) coarse vector
       @param[out] fine Fine workspace
       @param[out] coarse Coarse workspace, holds eta - R P eta on return
       @return The deviation
    */
    deviation restrict_prolong(const Transfer &T, const ColorSpinorField &eta, ColorSpinorField &fine,
                               ColorSpinorField &coarse);

    /**
       @brief Whether the coarse operator can be compared with its
       emulation R D P.  It cannot for the level-0 optimized KD
       transfer (not a true coarsening), or for asqtad with long links
       where the aggregate is smaller than 3 in a direction or the
       long links are dropped.
       @param[in] transfer_type The transfer type
       @param[in] dirac_type The fine (smoother) Dirac type
       @param[in] geo_block_size The aggregate size
       @param[out] reason If non-null, set to the reason when the check is not possible
       @return Whether the check is possible
    */
    bool can_check_coarse_op(QudaTransferType transfer_type, QudaDiracType dirac_type, const int geo_block_size[4],
                             std::string *reason = nullptr);

    /**
       @brief Check the native coarse operator against its emulation,
       0 = (D_c - R D P) eta_c.  If the fine level is even/odd
       preconditioned (MATPC coarse-grid solution with a DIRECT_PC
       smoother), the emulated operator is built from the smoother's
       DslashXpay with the coarse-operator conventions, else from the
       residual matrix.
       @param[in] T The transfer operator
       @param[in] mat_residual The fine residual matrix
       @param[in] smoother The fine smoother Dirac operator
       @param[in] coarse The coarse (residual) Dirac operator
       @param[in] preconditioned Whether the fine level is preconditioned (see above)
       @param[in] level The fine level
       @param[in] delta_mu_factor Difference in mu_factor between the
       coarse and fine levels (pass 0 if negligible); the known shift
       this introduces is removed from the deviations
       @param[in] eta A (typically random) coarse vector
       @param[out] fine_in Fine workspace, holds P eta on return
       @param[out] fine_out Fine workspace, holds D P eta on return
       @param[out] emulated Coarse workspace, holds R D P eta on return
       @param[out] native Coarse workspace, holds (R D P - D_c) eta on return
       @return The deviation of the native operator from the emulated operator
    */
    deviation coarse_op(const Transfer &T, const DiracMatrix &mat_residual, const Dirac &smoother,
                        const DiracCoarse &coarse, bool preconditioned, int level, double delta_mu_factor,
                        const ColorSpinorField &eta, ColorSpinorField &fine_in, ColorSpinorField &fine_out,
                        ColorSpinorField &emulated, ColorSpinorField &native);

    /**
       @brief Check the hopping term of the preconditioned coarse
       operator on one parity, 0 = (\hat{D}_c - A^{-1} D_c) eta_c,
       where \hat{D}_c uses the precomputed Yhat links
       @param[in] coarse The coarse Dirac operator
       @param[in] coarse_pc The preconditioned coarse Dirac operator
       @param[in] eta A (typically random) full-parity coarse vector
       @param[out] emulated Full-parity coarse workspace, its parity
       half holds A^{-1} D_c eta on return
       @param[out] native Full-parity coarse workspace, its parity
       half holds (A^{-1} D_c - \hat{D}_c) eta on return
       @param[in] parity The output parity
       @return The deviation
    */
    deviation coarse_pc_dslash(const DiracCoarse &coarse, const DiracCoarsePC &coarse_pc, const ColorSpinorField &eta,
                               ColorSpinorField &emulated, ColorSpinorField &native, QudaParity parity);

    /**
       @brief Check that an operator is Hermitian positive (semi-)
       definite, by measuring the relative imaginary part of
       eta^dag A eta, where A = M^dag M (or M if normal_op is false,
       for operators that are already normal, e.g., the staggered
       preconditioned operator)
       @param[in] dirac The Dirac operator
       @param[in] normal_op Whether to apply M^dag M (else M)
       @param[in] eta The vector
       @param[out] tmp Workspace, holds A eta on return
       @return |Im(eta^dag A eta)| / |Re(eta^dag A eta)|
    */
    double normality(const Dirac &dirac, bool normal_op, const ColorSpinorField &eta, ColorSpinorField &tmp);

    /**
       @brief The outcome of one check in check_level
    */
    struct result {
      std::string name;     /** Which check, e.g. "coarse span (L2 relative deviation)" */
      double deviation = 0; /** The measured deviation */
      double tol = 0;       /** The tolerance it is compared against */
      bool required = true; /** Whether exceeding tol is a failure; if false it is diagnostic only */
    };

    /**
       @brief Run the full sequence of consistency checks on one
       multigrid level, using the checks above: the near-null vector
       projector (aggregation only), the coarse span, the coarse
       operator (where possible, see can_check_coarse_op), the coarse
       preconditioned hopping terms (if the coarse level is
       preconditioned), and the normality of the smoother and residual
       operators.  All checks run; nothing is fatal here, the caller
       decides what to do with the results.  Workspace is allocated
       internally and released on return.
       @param[in] param The level's parameters
       @param[in] T The level's transfer operator
       @param[in] residual The fine residual Dirac operator
       @param[in] smoother The fine smoother Dirac operator
       @param[in] coarse The coarse residual Dirac operator (a DiracCoarse)
       @param[in] coarse_smoother The coarse smoother Dirac operator
       (a DiracCoarsePC if the coarse level is preconditioned)
       @param[in,out] rng Random number generator for the test vectors
       @return The result of each check, in the order run
    */
    std::vector<result> check_level(const MGParam &param, const Transfer &T, const Dirac &residual,
                                    const Dirac &smoother, const Dirac &coarse, const Dirac &coarse_smoother, RNG &rng);

  } // namespace multigrid_check

} // namespace quda
