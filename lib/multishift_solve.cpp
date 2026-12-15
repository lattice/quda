#include <algorithm>
#include <cmath>

#include "invert_quda.h"

namespace quda
{

  void massRescale(cvector_ref<ColorSpinorField> &b, QudaInvertParam &param, bool for_multishift);

  /**
     @brief Return the tolerance a shift with no requested tolerance
     is refined to.

     In the case where the shifted systems have zero tolerance
     specified, we refine these systems until either the limit of
     precision is reached (prec_tol) or until the tolerance reaches
     the iterated residual tolerance of the previous multi-shift
     solver (iter_res_offset[i]), which ever is greater.
     @param[in] param The solver parameters, after the multi-shift solve
     @param[in] i The shift index
     @return The refinement tolerance of shift i
   */
  static double iterTolerance(const QudaInvertParam &param, int i)
  {
    const double prec_tol = std::pow(10., (-2 * (int)param.cuda_prec + 4)); // implicit refinment limit of 1e-12
    return (param.iter_res_offset[i] < prec_tol ? prec_tol : (param.iter_res_offset[i] * 1.1));
  }

  /**
     @brief Refine the shifts that need it together, as one multi-RHS
     CG in which each shift is a per-RHS shift of the operator relative
     to shift 0 (the mass of dirac).  The shifts are ordered lightest
     first, so the heaviest remaining shift drives the reliable updates
     as each retires from the batch on convergence.  The batch is
     solved to the tightest of the refinement tolerances of its shifts.
     @param[in,out] x The solution for each shift, refined in place
     @param[in] b The source
     @param[in] p The final search directions of the multi-shift solver
     @param[in] r2_old The final residual norms of the multi-shift solver
     @param[in] dirac The precise operator, with the mass of shift 0
     @param[in] diracSloppy The operator in the refinement precision, with the mass of shift 0
     @param[in] refineparam The solver parameters for the refinement solves
     @param[in,out] param The solver parameters, updated with the refined residuals and iteration count
   */
  static void refineBatched(std::vector<ColorSpinorField> &x, const ColorSpinorField &b,
                            const std::vector<ColorSpinorField> &p, const std::vector<real_t> &r2_old, Dirac &dirac,
                            Dirac &diracSloppy, const QudaInvertParam &refineparam, QudaInvertParam &param)
  {
    std::vector<int> idx;
    double tol = 1.0;
    for (int i = 0; i < param.num_offset; i++) {
      const double refine_tol = (param.tol_offset[i] == 0.0 ? iterTolerance(param, i) : param.tol_offset[i]);
      if (param.true_res_offset[i] > refine_tol) {
        logQuda(QUDA_SUMMARIZE, "Refining shift %d: L2 residual %e / %e (actual / requested)\n", i,
                param.true_res_offset[i], refine_tol);
        idx.push_back(i);
        tol = std::min(tol, refine_tol);
      }
    }
    std::stable_sort(idx.begin(), idx.end(), [&](int i, int j) { return param.offset[i] < param.offset[j]; });

    if (idx.empty()) return;

    vector_ref<ColorSpinorField> x_refine;
    vector_ref<const ColorSpinorField> b_refine, p_refine;
    vector<real_t> r2_old_refine(idx.size(), 0.0);
    ColorSpinorField empty;
    SolverParam solverParam(refineparam);
    solverParam.iter = 0;
    solverParam.use_init_guess = QUDA_USE_INIT_GUESS_YES;
    solverParam.tol = tol;
    solverParam.delta = param.reliable_delta_refinement;
    solverParam.rhs_dropout = true;
    solverParam.true_res.resize(idx.size(), 0.0);
    solverParam.true_res_hq.resize(idx.size(), 0.0);
    for (auto j = 0u; j < idx.size(); j++) {
      x_refine.push_back(x[idx[j]]);
      b_refine.push_back(b);
      // shift 0 continues from the final search direction of the multi-shift solver
      p_refine.push_back(idx[j] == 0 ? p[0] : empty);
      if (idx[j] == 0) r2_old_refine[j] = r2_old[0];
      solverParam.rhs_shift.push_back(param.offset[idx[j]] - param.offset[0]);
    }

    {
      DiracM m(dirac), mSloppy(diracSloppy);
      CG cg(m, mSloppy, mSloppy, mSloppy, solverParam);
      cg(x_refine, b_refine, p_refine, r2_old_refine);
    }

    for (auto j = 0u; j < idx.size(); j++) {
      param.true_res_offset[idx[j]] = solverParam.true_res[j];
      param.true_res_hq_offset[idx[j]] = solverParam.true_res_hq[j];
    }
    param.iter += solverParam.iter;
  }

  /**
     @brief Refine the shifts that need it one after another, each
     with its own CG solve.
     @param[in,out] x The solution for each shift, refined in place
     @param[in] b The source
     @param[in,out] p The final search directions of the multi-shift solver
     @param[in,out] r2_old The final residual norms of the multi-shift solver
     @param[in,out] dirac The precise operator, with the mass of shift 0 (changed during each staggered solve)
     @param[in,out] diracSloppy The operator in the refinement precision, with the mass of shift 0 (changed during
     each staggered solve)
     @param[in] refineparam The solver parameters for the refinement solves
     @param[in,out] param The solver parameters, updated with the refined residuals and iteration count
   */
  static void refineSequential(std::vector<ColorSpinorField> &x, const ColorSpinorField &b,
                               std::vector<ColorSpinorField> &p, std::vector<real_t> &r2_old, Dirac &dirac,
                               Dirac &diracSloppy, const QudaInvertParam &refineparam, QudaInvertParam &param)
  {
    const bool staggered = param.dslash_type == QUDA_ASQTAD_DSLASH || param.dslash_type == QUDA_STAGGERED_DSLASH;

#define REFINE_INCREASING_MASS
#ifdef REFINE_INCREASING_MASS
    for (int i = 0; i < param.num_offset; i++) {
#else
    for (int i = param.num_offset - 1; i >= 0; i--) {
#endif
      double rsd_hq = param.residual_type & QUDA_HEAVY_QUARK_RESIDUAL ? param.true_res_hq_offset[i] : 0;
      double tol_hq = param.residual_type & QUDA_HEAVY_QUARK_RESIDUAL ? param.tol_hq_offset[i] : 0;

      const double iter_tol = iterTolerance(param, i);
      const double refine_tol = (param.tol_offset[i] == 0.0 ? iter_tol : param.tol_offset[i]);
      // refine if either L2 or heavy quark residual tolerances have not been met, only if desired residual is > 0
      if (param.true_res_offset[i] > refine_tol || rsd_hq > tol_hq) {
        logQuda(QUDA_SUMMARIZE, "Refining shift %d: L2 residual %e / %e, heavy quark %e / %e (actual / requested)\n", i,
                param.true_res_offset[i], param.tol_offset[i], rsd_hq, tol_hq);

        // for staggered the shift is just a change in mass term (FIXME: for twisted mass also)
        if (staggered) {
          dirac.setMass(sqrt(param.offset[i] / 4));
          diracSloppy.setMass(sqrt(param.offset[i] / 4));
        }

        DiracMatrix *m, *mSloppy;

        if (staggered) {
          m = new DiracM(dirac);
          mSloppy = new DiracM(diracSloppy);
        } else {
          m = new DiracMdagM(dirac);
          mSloppy = new DiracMdagM(diracSloppy);
        }

        // need to curry in the shift if we are not doing staggered
        if (!staggered) {
          m->shift = param.offset[i];
          mSloppy->shift = param.offset[i];
        }

        if (false) { // experimenting with Minimum residual extrapolation
                     // only perform MRE using current and previously refined solutions
#ifdef REFINE_INCREASING_MASS
          const int nRefine = i + 1;
#else
          const int nRefine = param.num_offset - i + 1;
#endif

          ColorSpinorParam csParam(b);
          csParam.create = QUDA_NULL_FIELD_CREATE;
          std::vector<ColorSpinorField> q(nRefine, csParam);
          std::vector<ColorSpinorField> z(nRefine, csParam);

          z[0] = x[0]; // zero solution already solved
#ifdef REFINE_INCREASING_MASS
          for (int j = 1; j < nRefine; j++) z[j] = x[j];
#else
          for (int j = 1; j < nRefine; j++) z[j] = x[param.num_offset - j];
#endif

          bool orthogonal = false;
          bool apply_mat = true;
          bool hermitian = true;
          MinResExt mre(*m, orthogonal, apply_mat, hermitian);
          mre(x[i], b, z, q);
        }

        SolverParam solverParam(refineparam);
        solverParam.iter = 0;
        solverParam.use_init_guess = QUDA_USE_INIT_GUESS_YES;
        solverParam.tol = (param.tol_offset[i] > 0.0 ? param.tol_offset[i] : iter_tol); // set L2 tolerance
        solverParam.tol_hq = param.tol_hq_offset[i];                                    // set heavy quark tolerance
        solverParam.delta = param.reliable_delta_refinement;

        {
          CG cg(*m, *mSloppy, *mSloppy, *mSloppy, solverParam);
          if (i == 0)
            cg(x[i], b, p[i], r2_old[i]);
          else
            cg(x[i], b);
        }

        solverParam.true_res_offset[i] = solverParam.true_res[i];
        solverParam.true_res_hq_offset[i] = solverParam.true_res_hq[i];
        solverParam.updateInvertParam(param, i);

        if (staggered) {
          dirac.setMass(sqrt(param.offset[0] / 4));       // restore just in case
          diracSloppy.setMass(sqrt(param.offset[0] / 4)); // restore just in case
        }

        delete m;
        delete mSloppy;
      }
    }
#undef REFINE_INCREASING_MASS
  }

  /**
     @brief Multi-shift solver driver: solves for all the shifts in param with the multi-shift CG solver, then
     refines the shifts that need it with CG, either one after another or together as one multi-RHS solve
     (param.multishift_refine_batched)
     @param[out] x The solution for each shift
     @param[in,out] b The source, which is rescaled in place
     @param[in,out] param The solver parameters, updated with the iteration count, residuals and action
  */
  void solveMultiShift(std::vector<ColorSpinorField> &x, ColorSpinorField &b, QudaInvertParam &param)
  {
    const bool pc_solve = (param.solve_type == QUDA_DIRECT_PC_SOLVE) || (param.solve_type == QUDA_NORMOP_PC_SOLVE);
    const bool staggered = param.dslash_type == QUDA_ASQTAD_DSLASH || param.dslash_type == QUDA_STAGGERED_DSLASH;

    // for staggered the lightest shift is folded into the mass of the operator
    if (staggered) param.mass = sqrt(param.offset[0] / 4);

    Dirac *d = nullptr;
    Dirac *dSloppy = nullptr;
    Dirac *dPre = nullptr;
    Dirac *dRefine = nullptr;

    // Create the dirac operator and a sloppy, precon, and refine.
    createDiracWithRefine(d, dSloppy, dPre, dRefine, param, pc_solve);
    Dirac &dirac = *d;
    Dirac &diracSloppy = *dSloppy;
    dirac.prefetch(QUDA_CUDA_FIELD_LOCATION);
    diracSloppy.prefetch(QUDA_CUDA_FIELD_LOCATION);

    std::vector<real_t> r2_old(param.num_offset);
    std::vector<ColorSpinorField> p;

    getProfile().TPSTART(QUDA_PROFILE_PREAMBLE);

    // Check source norms
    real_t nb = blas::norm2(b);
    if (nb == 0.0) errorQuda("Source has zero norm");
    logQuda(QUDA_VERBOSE, "Source: %g\n", nb);

    // rescale the source vector to help prevent the onset of underflow
    if (param.solver_normalization == QUDA_SOURCE_NORMALIZATION) { blas::ax(1.0 / quda::sqrt(nb), b); }

    // backup shifts
    double unscaled_shifts[QUDA_MAX_MULTI_SHIFT];
    for (int i = 0; i < param.num_offset; i++) { unscaled_shifts[i] = param.offset[i]; }

    // rescale
    massRescale(b, param, true);
    getProfile().TPSTOP(QUDA_PROFILE_PREAMBLE);

    DiracMatrix *m, *mSloppy, *mRefine = nullptr;
    // the multi-shift solve may continue in the refinement precision once the shifts are close to retiring
    const bool ms_switch = param.compute_true_res && param.multishift_switch_decades > 0.0
      && param.cuda_prec_refinement_sloppy < param.cuda_prec_sloppy;

    if (staggered) {
      m = new DiracM(dirac);
      mSloppy = new DiracM(diracSloppy);
      if (ms_switch) mRefine = new DiracM(*dRefine);
    } else {
      m = new DiracMdagM(dirac);
      mSloppy = new DiracMdagM(diracSloppy);
      if (ms_switch) mRefine = new DiracMdagM(*dRefine);
    }

    SolverParam solverParam(param);
    {
      auto cg_m = mRefine ? MultiShiftCG(*m, *mSloppy, *mRefine, solverParam) : MultiShiftCG(*m, *mSloppy, solverParam);
      cg_m(x, b, p, r2_old);
    }
    solverParam.updateInvertParam(param);

    delete m;
    delete mSloppy;
    delete mRefine;

    if (param.compute_true_res) {
      // check each shift has the desired tolerance and use CG to refine
      QudaInvertParam refineparam = param;
      refineparam.cuda_prec_sloppy = param.cuda_prec_refinement_sloppy;
      dRefine->prefetch(QUDA_CUDA_FIELD_LOCATION);

      bool batched = param.multishift_refine_batched;
      if (batched
          && (!staggered || (param.residual_type & QUDA_HEAVY_QUARK_RESIDUAL) || param.use_alternative_reliable
              || param.pipeline || param.solution_accumulator_pipeline > 1)) {
        warningQuda("Batched multi-shift refinement requires a staggered operator without heavy-quark residual, "
                    "alternative reliable updates or pipelining; refining the shifts one after another");
        batched = false;
      }

      if (batched)
        refineBatched(x, b, p, r2_old, dirac, *dRefine, refineparam, param);
      else
        refineSequential(x, b, p, r2_old, dirac, *dRefine, refineparam, param);
    }

    // restore shifts
    for (int i = 0; i < param.num_offset; i++) param.offset[i] = unscaled_shifts[i];

    if (param.compute_action) {
      complex_t action(0);
      for (int i = 0; i < param.num_offset; i++) action += real_t(param.residue[i]) * blas::cDotProduct(b, x[i]);
      param.action[0] = static_cast<double>(action.real());
      param.action[1] = static_cast<double>(action.imag());
    }

    for (int i = 0; i < param.num_offset; i++) {
      if (param.solver_normalization == QUDA_SOURCE_NORMALIZATION) { // rescale the solution
        blas::ax(quda::sqrt(nb), x[i]);
      }
      logQuda(QUDA_VERBOSE, "Solution %d = %g\n", i, blas::norm2(x[i]));
    }

    delete d;
    delete dSloppy;
    delete dPre;
    delete dRefine;
  }

} // namespace quda
