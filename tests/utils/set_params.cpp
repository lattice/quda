#include <algorithm>
#include <command_line_params.h>
#include <host_utils.h>
#include <domain_decomposition.h>
#include "misc.h"

void setGaugeSmearParam(QudaGaugeSmearParam &smear_param)
{
  smear_param.smear_type = gauge_smear_type;
  smear_param.alpha = gauge_smear_alpha;
  smear_param.rho = gauge_smear_rho;
  smear_param.epsilon = gauge_smear_epsilon;
  smear_param.n_steps = gauge_smear_steps;
  smear_param.meas_interval = measurement_interval;
  smear_param.alpha1 = gauge_smear_alpha1;
  smear_param.alpha2 = gauge_smear_alpha2;
  smear_param.alpha3 = gauge_smear_alpha3;
  smear_param.smear_anisotropy = gauge_smear_anisotropy;
  smear_param.rk_order = gauge_smear_rk_order;
  smear_param.dir_ignore = gauge_smear_dir_ignore;
  smear_param.struct_size = sizeof(smear_param);
}

void setGaugeParam(QudaGaugeParam &gauge_param)
{
  gauge_param.type = QUDA_SU3_LINKS;

  gauge_param.X[0] = xdim;
  gauge_param.X[1] = ydim;
  gauge_param.X[2] = zdim;
  gauge_param.X[3] = tdim;

  gauge_param.cpu_prec = cpu_prec;
  gauge_param.cuda_prec = cuda_prec;
  gauge_param.cuda_prec_sloppy = cuda_prec;
  gauge_param.cuda_prec_precondition = cuda_prec;
  gauge_param.cuda_prec_eigensolver = cuda_prec;

  gauge_param.reconstruct = link_recon;
  gauge_param.reconstruct_sloppy = link_recon;
  gauge_param.reconstruct_precondition = link_recon;
  gauge_param.reconstruct_eigensolver = link_recon;
  gauge_param.reconstruct_refinement_sloppy = link_recon;

  gauge_param.anisotropy = 1.0;
  gauge_param.tadpole_coeff = 1.0;

  gauge_param.gauge_fix = QUDA_GAUGE_FIXED_NO;

  gauge_param.struct_size = sizeof(gauge_param);
}

void setWilsonGaugeParam(QudaGaugeParam &gauge_param)
{
  setGaugeParam(gauge_param);
  gauge_param.anisotropy = anisotropy;
  gauge_param.type = QUDA_WILSON_LINKS;
  gauge_param.gauge_order = QUDA_QDP_GAUGE_ORDER;
  gauge_param.t_boundary = fermion_t_boundary;

  gauge_param.cuda_prec_sloppy = cuda_prec_sloppy;
  gauge_param.cuda_prec_precondition = cuda_prec_precondition;
  gauge_param.cuda_prec_eigensolver = cuda_prec_eigensolver;
  gauge_param.cuda_prec_refinement_sloppy = cuda_prec_refinement_sloppy;

  gauge_param.reconstruct_sloppy = link_recon_sloppy;
  gauge_param.reconstruct_precondition = link_recon_precondition;
  gauge_param.reconstruct_eigensolver = link_recon_eigensolver;
  gauge_param.reconstruct_refinement_sloppy = link_recon_sloppy;

  gauge_param.struct_size = sizeof(gauge_param);
}

void setStaggeredGaugeParam(QudaGaugeParam &gauge_param)
{
  setGaugeParam(gauge_param);

  gauge_param.cuda_prec_sloppy = prec_sloppy;
  gauge_param.cuda_prec_refinement_sloppy = prec_refinement_sloppy;
  gauge_param.cuda_prec_precondition = prec_precondition;
  gauge_param.cuda_prec_eigensolver = prec_eigensolver;
  gauge_param.reconstruct_sloppy = link_recon_sloppy;
  gauge_param.reconstruct_precondition = link_recon_precondition;
  gauge_param.reconstruct_eigensolver = link_recon_eigensolver;
  gauge_param.reconstruct_refinement_sloppy = link_recon_sloppy;

  // For HISQ, this must always be set to 1.0, since the tadpole
  // correction is baked into the coefficients for the first fattening.
  // The tadpole doesn't mean anything for the second fattening
  // since the input fields are unitarized.
  gauge_param.tadpole_coeff = 1.0;

  if (dslash_type == QUDA_ASQTAD_DSLASH) {
    gauge_param.scale = -1.0 / 24.0;
    if (eps_naik != 0) { gauge_param.scale *= (1.0 + eps_naik); }
  } else {
    gauge_param.scale = 1.0;
  }

  gauge_param.gauge_order = QUDA_MILC_GAUGE_ORDER;
  gauge_param.t_boundary = fermion_t_boundary;
  gauge_param.staggered_phase_type = QUDA_STAGGERED_PHASE_MILC;
  gauge_param.type = QUDA_WILSON_LINKS;

  gauge_param.struct_size = sizeof(gauge_param);
}

void setInvertParam(QudaInvertParam &inv_param)
{
  // Set dslash type
  inv_param.dslash_type = dslash_type;
  int dimension = laplace3D < 4 ? 3 : 4;

  // Use kappa or mass normalisation
  if (kappa == -1.0) {
    inv_param.mass = mass;
    inv_param.kappa = 1.0 / (2.0 * (1 + 3 / anisotropy + mass));
    if (dslash_type == QUDA_LAPLACE_DSLASH) inv_param.kappa = 1.0 / (2 * dimension + mass);
  } else {
    inv_param.kappa = kappa;
    inv_param.mass = 0.5 / kappa - (1.0 + 3.0 / anisotropy);
    if (dslash_type == QUDA_LAPLACE_DSLASH) inv_param.mass = 1.0 / kappa - 2 * dimension;
  }
  if (getVerbosity() >= QUDA_DEBUG_VERBOSE)
    printfQuda("Kappa = %.8f Mass = %.8f\n", inv_param.kappa, inv_param.mass);

  // Use 3D or 4D laplace
  inv_param.laplace3D = laplace3D;

  if (Nsrc < Nsrc_tile || Nsrc % Nsrc_tile != 0)
    errorQuda("Invalid combination Nsrc = %d Nsrc_tile = %d", Nsrc, Nsrc_tile);

  // Some fermion specific parameters
  if (dslash_type == QUDA_TWISTED_MASS_DSLASH || dslash_type == QUDA_TWISTED_CLOVER_DSLASH) {
    inv_param.mu = mu;
    inv_param.epsilon = epsilon;
    inv_param.twist_flavor = twist_flavor;
    inv_param.Ls = (inv_param.twist_flavor == QUDA_TWIST_NONDEG_DOUBLET) ? 2 : 1;
  } else if (dslash_type == QUDA_DOMAIN_WALL_DSLASH || dslash_type == QUDA_DOMAIN_WALL_4D_DSLASH
             || dslash_type == QUDA_MOBIUS_DWF_DSLASH || dslash_type == QUDA_MOBIUS_DWF_EOFA_DSLASH) {
    inv_param.m5 = m5;
    kappa5 = 0.5 / (5 + inv_param.m5);
    inv_param.Ls = Lsdim;
    for (int k = 0; k < Lsdim; k++) { // for mobius only
      // b5[k], c[k] values are chosen for arbitrary values,
      // but the difference of them are same as 1.0
      inv_param.b_5[k] = b5;
      inv_param.c_5[k] = c5;
    }
    inv_param.eofa_pm = eofa_pm;
    inv_param.eofa_shift = eofa_shift;
    inv_param.mq1 = eofa_mq1;
    inv_param.mq2 = eofa_mq2;
    inv_param.mq3 = eofa_mq3;
  } else {
    inv_param.Ls = 1;
  }

  // Set clover specific parameters
  if (dslash_type == QUDA_CLOVER_WILSON_DSLASH || dslash_type == QUDA_TWISTED_CLOVER_DSLASH
      || dslash_type == QUDA_CLOVER_HASENBUSCH_TWIST_DSLASH) {
    inv_param.clover_cpu_prec = cpu_prec;
    inv_param.clover_cuda_prec = cuda_prec;
    inv_param.clover_cuda_prec_sloppy = cuda_prec_sloppy;
    inv_param.clover_cuda_prec_precondition = cuda_prec_precondition;
    inv_param.clover_cuda_prec_eigensolver = cuda_prec_eigensolver;
    inv_param.clover_cuda_prec_refinement_sloppy = cuda_prec_refinement_sloppy;
    inv_param.clover_order = QUDA_PACKED_CLOVER_ORDER;
    // Use kappa * csw or supplied clover_coeff
    inv_param.clover_csw = clover_csw;
    if (clover_coeff == 0.0) {
      inv_param.clover_coeff = clover_csw * inv_param.kappa;
    } else {
      inv_param.clover_coeff = clover_coeff;
    }
    inv_param.compute_clover_trlog = compute_clover_trlog ? 1 : 0;
  }

  // General parameter setup
  inv_param.inv_type = inv_type;
  inv_param.solution_type = solution_type;
  inv_param.solve_type = solve_type;
  inv_param.matpc_type = matpc_type;
  inv_param.dagger = QUDA_DAG_NO;
  inv_param.mass_normalization = normalization;
  inv_param.solver_normalization = QUDA_DEFAULT_NORMALIZATION;
  inv_param.pipeline = pipeline;
  inv_param.Nsteps = 10;
  inv_param.gcrNkrylov = gcrNkrylov;
  inv_param.ca_basis = ca_basis;
  inv_param.ca_lambda_min = ca_lambda_min;
  inv_param.ca_lambda_max = ca_lambda_max;
  inv_param.tol = tol;
  inv_param.tol_restart = tol_restart;
  if (tol_hq == 0 && tol == 0) errorQuda("qudaInvert: requesting zero residual");

  // require both L2 relative and heavy quark residual to determine convergence
  inv_param.residual_type = static_cast<QudaResidualType_s>(0);
  inv_param.residual_type = (tol != 0) ?
    static_cast<QudaResidualType_s>(inv_param.residual_type | QUDA_L2_RELATIVE_RESIDUAL) :
    inv_param.residual_type;
  inv_param.residual_type = (tol_hq != 0) ?
    static_cast<QudaResidualType_s>(inv_param.residual_type | QUDA_HEAVY_QUARK_RESIDUAL) :
    inv_param.residual_type;

  inv_param.tol_hq = tol_hq; // specify a tolerance for the residual for heavy quark residual

  // Offsets used only by multi-shift solver
  // These should be set in the application code. We set the them here by way of
  // example
  inv_param.num_offset = multishift;
  for (int i = 0; i < inv_param.num_offset; i++) inv_param.offset[i] = 0.06 + i * i * 0.1;
  // these can be set individually
  for (int i = 0; i < inv_param.num_offset; i++) {
    inv_param.tol_offset[i] = inv_param.tol;
    inv_param.tol_hq_offset[i] = inv_param.tol_hq;
  }
  inv_param.maxiter = niter;
  inv_param.reliable_delta = reliable_delta;
  inv_param.use_alternative_reliable = alternative_reliable;
  inv_param.use_sloppy_partial_accumulator = 0;
  inv_param.solution_accumulator_pipeline = solution_accumulator_pipeline;
  inv_param.max_res_increase = max_res_increase;
  inv_param.max_res_increase_total = max_res_increase_total;

  // domain decomposition preconditioner parameters
  inv_param.inv_type_precondition = precon_type;

  inv_param.schwarz_type = precon_schwarz_type;
  inv_param.accelerator_type_precondition = precon_accelerator_type;

  // Only the GCR and the PCG solvers build the inner solver of --precon-type: their
  // constructors call Solver::createPreconditioner (every other constructor ignores
  // QudaInvertParam::inv_type_precondition), and that factory only knows the CG,
  // CA-CG, MR, SD and CA-GCR inner solvers (see Solver::createPreconditioner in
  // lib/solver.cpp, whose MADWF accelerator case in front of it knows only the first
  // two).  Another type aborts there with "Unknown inner solver", once the outer
  // solver has been constructed and its preconditioner operator has been prepared,
  // i.e. with no hint of what to change - e.g. --precon-type gcr, the type the
  // block-Schwarz documentation recommends as the preconditioner of a decomposed
  // solve: the cycles are the CA-GCR and the MR inner solvers, while the GCR is no
  // inner solver at all (it is the outer solver of a block-Schwarz solve, see the
  // --dd-schwarz-block check below).  MG is no inner solver either: the accelerator
  // marks the multigrid preconditioner with QudaInvertParam::preconditioner (see the
  // GCR and the PCG cases of Solver::create), which the drivers set up with
  // --inv-multigrid and setMultigridInvertParam instead of this function, so a
  // --precon-type mg here is a request no factory builds.
  auto builds_inner_solver = [](QudaInverterType t) {
    return t == QUDA_GCR_INVERTER || t == QUDA_PCG_INVERTER;
  };
  auto inner_solver_of_preconditioner = [](QudaInverterType t) {
    return t == QUDA_CG_INVERTER || t == QUDA_CA_CG_INVERTER || t == QUDA_MR_INVERTER || t == QUDA_SD_INVERTER
      || t == QUDA_CA_GCR_INVERTER;
  };
  if (builds_inner_solver(inv_type) && precon_type != QUDA_INVALID_INVERTER
      && !inner_solver_of_preconditioner(precon_type))
    errorQuda("--inv-type %s with --precon-type %s: the outer solver builds its inner solver with "
              "Solver::createPreconditioner, which only knows the CG, CA-CG, MR, SD and CA-GCR inner solvers, and the "
              "library aborts with \"Unknown inner solver\" for any other type, e.g. for the GCR, which is no inner "
              "solver at all; use --precon-type cg|ca-cg|mr|sd|ca-gcr (CA-GCR and MR are the block-Schwarz cycles of "
              "--dd-schwarz-block)",
              get_solver_str(inv_type), get_solver_str(precon_type));

  // The Schwarz preconditioner of a normal-operator solve is formed with
  // MdagMLocal: an inner solver applies the preconditioner operator to its Krylov
  // vectors, and solve() swaps DiracMdagMLocal in for that operator when the solve
  // is a normal-operator one whose preconditioner is a Schwarz one (see solve() in
  // lib/solve.cpp).  Only the Mobius operator implements MdagMLocal
  // (DiracMobiusPC::MdagMLocal, which itself needs half or quarter precision),
  // every other operator falls back to the base class, whose apply aborts with
  // "Not implemented!" (see Dirac::MdagMLocal in dirac_quda.h) - once the inner
  // solver has been applied, i.e. after the operator has been prepared and its
  // kernels tuned, with no hint of what to change.  An inner solver is only built
  // by the GCR and the PCG solvers, i.e. by the outer solvers the builds_inner_solver
  // predicate above is true for (see GCR::GCR and PCG::PCG, which call
  // Solver::createPreconditioner, while every other constructor ignores
  // QudaInvertParam::inv_type_precondition), so the three parameters that follow
  // are the case: a normal-operator solve, one of those two solvers and a Schwarz
  // type, as the condition in solve() reads them.  Say what to change instead of
  // letting the run abort, the more so as the two fixes are the ones the solve
  // type suggests: the direct system (whose Schwarz preconditioner is the usual
  // MdagM one, see solve(), i.e. the direct branches of the solvers) or the
  // operator that implements MdagMLocal.
  const bool normal_solve = solve_type == QUDA_NORMOP_SOLVE || solve_type == QUDA_NORMOP_PC_SOLVE;
  if (normal_solve && builds_inner_solver(inv_type) && precon_type != QUDA_INVALID_INVERTER
      && precon_schwarz_type != QUDA_INVALID_SCHWARZ && dslash_type != QUDA_MOBIUS_DWF_DSLASH)
    errorQuda("--solve-type %s with --precon-type %s and --precon-schwarz-type %s forms the Schwarz preconditioner "
              "of the normal system with MdagMLocal, which the %s operator does not implement (only the Mobius one "
              "does, see DiracMobiusPC::MdagMLocal): the inner %s solver applies it and would abort with \"Not "
              "implemented!\" (see Dirac::MdagMLocal in dirac_quda.h); solve the direct system instead "
              "(--solve-type direct|direct-pc, whose Schwarz preconditioner is the usual MdagM one), or use "
              "--dslash-type mobius",
              get_solve_str(solve_type), get_solver_str(precon_type),
              precon_schwarz_type == QUDA_ADDITIVE_SCHWARZ ? "additive" : "multiplicative", get_dslash_str(dslash_type),
              get_solver_str(precon_type));

  // Block-Schwarz domain decomposition (see DDParam in domain_decomposition.h):
  // a positive block size requests the decomposition and schwarz_blocks selects
  // which domains are inverted (0 = all active domains, 1 = even/red, 2 =
  // odd/black, and - for the time-based DD only - 3 = omega0, 4 = omega1, i.e.
  // the even/odd regions together with the adjacent frozen regions, which
  // overlap on the frozen regions and hence are additive-Schwarz cases).
  // Both default to "disabled" (0), in which case a Schwarz-type solve uses the
  // legacy red-black preconditioning only.  A block decomposition is only used
  // together with a Schwarz preconditioner (see SolverParam::do_block_schwarz),
  // so without one the block sizes would be silently ignored and the solve would
  // not be decomposed at all: reject that combination instead.
  //
  // The type of the decomposition is the one of --dd-schwarz-type: the default
  // (auto, i.e. QUDA_DD_NO) leaves it to the solvers, which infer it from the
  // block sizes (see SolverParam::do_time_schwarz), where a positive time entry
  // selects the time-based DD and hence cannot be combined with spatial blocks,
  // while positive spatial entries with a zero time entry select the red-black
  // one.  An explicit type (red-black, time) removes that ambiguity, i.e. a
  // red-black decomposition may then also split the time direction
  // (--dd-schwarz-block 4 4 4 4).  Since the legacy description has no member for
  // the type, an explicit request is handed to the solvers as the decomposition
  // of the interface (QudaInvertParam::dd, see block_schwarz_dd_request) instead
  // of through the legacy fields.
  //
  // These are the options of a solve, not of the operator: the decomposition of
  // the operator of a dslash test is requested with --dd-time / --dd-red-black /
  // --dd-block-size (see add_dd_operator_option_group), which needs no
  // preconditioner.  The two descriptions are set separately, so that a
  // decomposition of the operator does not leak into the (unused) solver
  // description through the region selector the two option groups share.
  //
  // The frozen width of the time-based decomposition (--dd-frozen-width) is not a
  // member of the legacy fields either: a positive value selects the time-based
  // decomposition, so a request without one is rejected below instead of being
  // ignored (see block_schwarz_dd_request).
  //
  // dd_schwarz_block is a four-dimensional block size (std::array<int, 4>): the
  // loop must not run to QUDA_MAX_DIM (6), since its entries beyond the fourth
  // are the neighbouring globals of this translation unit
  bool decomposed = false;
  for (int i = 0; i < 4; i++) decomposed = decomposed || dd_schwarz_block[i] > 0;
  // --dd-frozen-width belongs to both option groups (see add_dd_operator_option_group
  // and add_dd_solver_option_group), while --dd-time is the operator-level request of
  // the time-based decomposition (test_domain_decomposition in dslash_test_utils.h,
  // whose fields take the decomposition from time_schwarz_dd_param with this frozen
  // width): a dslash test with --dd-time is not a solver whose block-Schwarz
  // description this block completes, so it must not be rejected as one here - the
  // operator decomposition carries the frozen width itself.  Every other driver does
  // not register --dd-time (so it is false there) and keeps the check below.
  if (decomposed || dd_schwarz_type != QUDA_DD_NO || (dd_frozen_width > 0 && !dd_time)) {
    if (precon_schwarz_type == QUDA_INVALID_SCHWARZ)
      errorQuda("--dd-schwarz-block/--dd-schwarz-type/--dd-frozen-width request the block-Schwarz decomposition, "
                "which is only used together with --precon-schwarz-type additive|multiplicative by a GCR, CA-GCR or "
                "MR solver, either as the solve itself (--inv-type gcr|ca-gcr|mr, a block-only solve) or as the "
                "preconditioner of a GCR or PCG solve (--inv-type gcr|pcg with --precon-type ca-gcr|mr, the two "
                "inner solvers the block-Schwarz cycles exist for): without a Schwarz type the blocks are ignored "
                "(the decomposition of the operator, e.g. of dslash_test, is requested with --dd-time / "
                "--dd-red-black / --dd-block-size instead)");

    // The block-Schwarz cycles are implemented by the GCR, CA-GCR and MR solvers
    // (lib/inv_gcr_quda.cpp, lib/inv_ca_gcr.cpp and lib/inv_mr_quda.cpp), in two
    // roles the check below has to tell apart, since only they make the request a
    // used one:
    //   * as the solve itself: the three solvers attach the decomposition to their
    //     own fields (the block-only solve of solve(), see lib/solve.cpp), so the
    //     blocks are used as soon as one of them is the outer solver, whatever
    //     --precon-type requests, and
    //   * as the preconditioner: only the GCR and the PCG solvers build one at all
    //     (GCR::GCR and PCG::PCG call Solver::createPreconditioner, while every
    //     other constructor ignores QudaInvertParam::inv_type_precondition), and
    //     of the inner solvers that factory knows (CG, CA-CG, MR, SD and CA-GCR,
    //     i.e. --precon-type gcr is no inner solver at all, which the check above
    //     rejects) only the CA-GCR and the MR ones form block-Schwarz cycles.
    // If neither role can act on the blocks, the whole request is silently
    // ignored - e.g. --inv-type cg with --precon-type mr, where the CG solver
    // ignores the inner solver it does not build: the solve would run
    // undecomposed and without a preconditioner - so reject that combination.
    // The two roles do not share a predicate: the GCR forms the cycles of a solve
    // (they are its own preconditioner, see GCR), but it is no inner solver, so
    // --inv-type gcr|pcg with --precon-type gcr is not a request any role can use
    // (it aborts in Solver::createPreconditioner, see the check above).
    auto block_schwarz_solver = [](QudaInverterType t) {
      return t == QUDA_GCR_INVERTER || t == QUDA_CA_GCR_INVERTER || t == QUDA_MR_INVERTER;
    };
    auto block_schwarz_inner_solver = [](QudaInverterType t) {
      return t == QUDA_CA_GCR_INVERTER || t == QUDA_MR_INVERTER;
    };
    const bool cycles_of_solve = block_schwarz_solver(inv_type);
    const bool cycles_of_preconditioner = builds_inner_solver(inv_type) && block_schwarz_inner_solver(precon_type);
    if (!cycles_of_solve && !cycles_of_preconditioner) {
      // the names of the two roles: get_solver_str rejects the invalid type, which
      // is the one of a role the command line does not set at all
      const char *outer = inv_type == QUDA_INVALID_INVERTER ? "none" : get_solver_str(inv_type);
      const char *inner = precon_type == QUDA_INVALID_INVERTER ? "none" : get_solver_str(precon_type);
      errorQuda("--dd-schwarz-block is only used by the block-Schwarz cycles of the GCR, CA-GCR and MR solvers, "
                "either as the solve itself (--inv-type gcr|ca-gcr|mr, a block-only solve) or as the preconditioner "
                "of a GCR or PCG solve (--inv-type gcr|pcg with --precon-type ca-gcr|mr): the current combination "
                "(--inv-type %s, --precon-type %s) would ignore the blocks, i.e. the solve would run undecomposed "
                "and without the requested preconditioner (the inner solver of the preconditioner is only built by "
                "the GCR and PCG outer solvers, and --precon-type gcr is no inner solver at all, see "
                "Solver::createPreconditioner)",
                outer, inner);
    }

    // --precon-schwarz-type sets QudaInvertParam::schwarz_type, i.e. the Schwarz
    // type of the solve itself, and the block-Schwarz cycles are the preconditioner
    // of such a solve only if an inner solver is requested: without --precon-type,
    // inv_type_precondition stays invalid and no preconditioner is built (see
    // Solver::createPreconditioner, which returns no solver for it), so the
    // decomposition below is attached to the solve itself: the solve becomes the
    // decomposed (block-only) solve of the block-diagonal operator instead of the
    // undecomposed solve preconditioned by the block-Schwarz cycles.  The two solve
    // different systems (the red-black decomposition drops every hop across a block
    // boundary, see DDRedBlack::doHopping), which is a common trap: the
    // decomposition is requested, the solve runs, but neither the residual of the
    // undecomposed solve nor its host-side reference (invert_test --verify) is what
    // the solve computes.  Say so instead of letting it be discovered through a
    // residual that cannot reach the tolerance of an undecomposed solve.
    if (precon_schwarz_type != QUDA_INVALID_SCHWARZ && precon_type == QUDA_INVALID_INVERTER) {
      warningQuda("--precon-schwarz-type without --precon-type builds no preconditioner: the Schwarz type it sets "
                  "applies to the solve itself (QudaInvertParam::schwarz_type), so --dd-schwarz-block describes the "
                  "solve (a block-only solve of the decomposed operator) and not the block-Schwarz preconditioner of "
                  "an undecomposed solve; add --inv-type gcr|pcg with --precon-type ca-gcr|mr (only the GCR and PCG "
                  "outer solvers build an inner solver, and only CA-GCR and MR among them form the cycles), "
                  "--precon-schwarz-cycle N, --tol-precondition and --maxiter-precondition to precondition the "
                  "undecomposed solve with the block-Schwarz cycles");

      // The solve is the decomposed (block-only) one, so the whole-lattice host
      // reference --verify forms of the solution_type system is not a measure of it:
      // it applies the undecomposed operator to a solution that is zero outside of
      // the active domain and misses the dropped hops, i.e. it is of the order of the
      // square root of the inactive fraction of the source by construction.  --verify
      // therefore forms the system the solve actually inverted itself - A x = P b over
      // the active domain, or its normal system A^dag A x = A^dag (P b) for a normop
      // solve, with its host operator on the projected fields (see
      // verifyWilsonTypeInversion) - and reports that residual in its "host" column,
      // which is what its assertions check, together with the heavy-quark residual of
      // the same domain.  Point at the one selection of this test whose operator is
      // the undecomposed one, where the whole-lattice reference and the checked
      // residual are the same system.
      //
      // --dd-regions 0 with a zero frozen width keeps every slice active, since the
      // even and the odd regions are then adjacent and every hop is kept (see
      // time_schwarz_dd_param): that is the one selection of this test whose operator
      // is the undecomposed one (--verify forms the residual of such a solve with the
      // projector of the decomposition all the same, see verifyWilsonTypeInversion: it
      // is a decomposed solve, which projects its source and keeps its solution in the
      // domain, and the projector removes nothing here, so its host value is the
      // whole-lattice residual of the same system).  A positive frozen width leaves the
      // frozen slices inactive for every region selection, and the red-black
      // decomposition always drops the hopping between its blocks (see
      // block_schwarz_dd_request).
      const bool time_dd = dd_schwarz_type == QUDA_DD_TIME_EVEN_ODD
        || (dd_schwarz_type == QUDA_DD_NO && dd_schwarz_block[3] > 0);
      const bool identity = time_dd && dd_regions == 0 && dd_frozen_width == 0;
      const char *active;
      if (identity) {
        active = dd_schwarz_type == QUDA_DD_NO
          ? "--dd-regions 0 with the inferred time-based decomposition (whose frozen regions are empty) keeps every "
            "slice active and every hop, so the operator is the undecomposed one"
          : "--dd-regions 0 leaves every time slice active and keeps every hop (the pattern has no frozen region), so "
            "the operator is the undecomposed one";
      } else if (time_dd) {
        active = "every region selection of this (time-based) decomposition leaves the frozen slices inactive and "
                 "drops the hops into them, so the operator is decomposed: only --dd-frozen-width 0 with "
                 "--dd-regions 0 keeps every slice active";
      } else {
        active = "the red-black decomposition always switches the hopping between its blocks off (see "
                 "block_schwarz_dd_request), so no region selection of it leaves the operator undecomposed";
      }
      // NB: printfQuda and warningQuda format the message into a fixed buffer in a
      // multi-GPU build (MAX_BUFFER_SIZE, see getPrintBufferSize), so the note is
      // split over two calls: as a single message it would overrun that buffer.
      warningQuda("the solve is the decomposed (block-only) solve: it inverts the operator of its decomposition, i.e. "
                  "the operator of the solution_type system restricted to the active domain of the decomposition; %s",
                  active);
      warningQuda("--verify forms the residual of the system the solve inverted itself - the solution_type operator "
                  "restricted to the active domain, or its normal system for a normop solve, applied by the host "
                  "reference to the fields projected onto the same domain (see verifyWilsonTypeInversion) - and not the "
                  "whole-lattice residual of the solution_type system, which is of the order of the square root of the "
                  "inactive fraction of the source and not a measure of the solve; the decomposition-aware counterpart "
                  "is tests/dd_invert_test, which checks ||P(b - M x)||/||b|| with the same operator");
    }

    // The frozen width is the pattern parameter of the time-based decomposition
    // (QudaDDParam::time_frozen_width, see time_schwarz_dd_param): the inferred
    // type (--dd-schwarz-type auto) is built from the legacy fields, which have no
    // member for it, so the solvers would build that decomposition with a zero
    // frozen width, and the red-black decomposition has no frozen region at all.
    // Require the explicit time type instead of building a decomposition other
    // than the requested one.
    if (dd_frozen_width > 0 && dd_schwarz_type != QUDA_DD_TIME_EVEN_ODD)
      errorQuda("--dd-frozen-width %d requests the frozen regions of the time-based decomposition, which only "
                "--dd-schwarz-type time describes: the inferred type (auto) is built from the legacy fields "
                "(--dd-schwarz-block/--dd-regions), which have no member for the frozen width, and the red-black "
                "decomposition has no frozen region at all; add --dd-schwarz-type time with "
                "--dd-schwarz-block 0 0 0 T0, or drop --dd-frozen-width",
                dd_frozen_width);

    if (dd_schwarz_type == QUDA_DD_NO) {
      // The inferred type: the solvers derive it from the block sizes, so the
      // legacy fields are all that is needed (see SolverParam::do_time_schwarz and
      // time_schwarz_dd_param)
      for (int i = 0; i < QUDA_MAX_DIM; i++) inv_param.schwarz_block[i] = (i < 4) ? dd_schwarz_block[i] : 0;
      inv_param.schwarz_blocks = dd_regions;
    } else {
      // An explicit type: the legacy fields cannot describe it, so the
      // decomposition is requested through the interface (QudaInvertParam::dd),
      // which SolverParam prefers over them.  The legacy fields stay zero, i.e.
      // the two descriptions are not mixed (SolverParam rejects a mix).
      if (!decomposed)
        errorQuda("--dd-schwarz-type without a positive --dd-schwarz-block describes no decomposition: set the block "
                  "size per direction of the requested decomposition, e.g. --dd-schwarz-block 4 4 4 4 for a red-black "
                  "or --dd-schwarz-block 0 0 0 4 for a time-based one");
      int block_dim[QUDA_MAX_DIM] = {};
      for (int i = 0; i < 4; i++) block_dim[i] = dd_schwarz_block[i];
      // The frozen width is the pattern parameter of the time-based request: the
      // legacy fields cannot express it (see the check above), so it is the one
      // knob the interface request adds to the block sizes, the region selection
      // and the type
      inv_param.dd = quda::block_schwarz_dd_request(dd_schwarz_type, block_dim, dd_regions, dd_frozen_width);
    }
  }

  inv_param.madwf_diagonal_suppressor = madwf_diagonal_suppressor;
  inv_param.madwf_ls = madwf_ls;

  inv_param.madwf_null_miniter = madwf_null_miniter;
  inv_param.madwf_null_tol = madwf_null_tol;
  inv_param.madwf_train_maxiter = madwf_train_maxiter;

  inv_param.madwf_param_load = madwf_param_load ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
  inv_param.madwf_param_save = madwf_param_save ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;

  safe_strcpy(inv_param.madwf_param_infile, madwf_param_infile, 256, "madwf_param_infile");
  safe_strcpy(inv_param.madwf_param_outfile, madwf_param_outfile, 256, "madwf_param_outfile");

  inv_param.precondition_cycle = precon_schwarz_cycle;
  inv_param.tol_precondition = tol_precondition;
  inv_param.maxiter_precondition = maxiter_precondition;
  inv_param.ca_basis_precondition = ca_basis_precondition;
  inv_param.ca_lambda_min_precondition = ca_lambda_min_precondition;
  inv_param.ca_lambda_max_precondition = ca_lambda_max_precondition;
  inv_param.verbosity_precondition = verbosity_precondition;
  inv_param.cuda_prec_precondition = cuda_prec_precondition;
  inv_param.cuda_prec_eigensolver = cuda_prec_eigensolver;
  inv_param.omega = 1.0;

  inv_param.cpu_prec = cpu_prec;
  inv_param.cuda_prec = cuda_prec;
  inv_param.cuda_prec_sloppy = cuda_prec_sloppy;
  inv_param.cuda_prec_refinement_sloppy = cuda_prec_refinement_sloppy;
  inv_param.gamma_basis = QUDA_DEGRAND_ROSSI_GAMMA_BASIS;
  inv_param.dirac_order = QUDA_DIRAC_ORDER;

  inv_param.input_location = QUDA_CPU_FIELD_LOCATION;
  inv_param.output_location = QUDA_CPU_FIELD_LOCATION;

  inv_param.verbosity = verbosity;

  inv_param.extlib_type = solver_ext_lib;

  // Whether or not to use native BLAS LAPACK
  inv_param.native_blas_lapack = (native_blas_lapack ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE);

  // Whether or not use fused kernels for Mobius
  inv_param.use_mobius_fused_kernel = use_mobius_fused_kernel ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;

  inv_param.struct_size = sizeof(inv_param);
}

void setFermionSmearParam(QudaInvertParam &smear_param, double omega, int steps)
{
  // Construct a copy of the current invert parameters
  setInvertParam(smear_param);

  // Construct 4D smearing parameters.
  smear_param.dslash_type = QUDA_LAPLACE_DSLASH;
  double smear_coeff = -1.0 * omega * omega / (4 * steps);
  smear_param.mass_normalization = QUDA_KAPPA_NORMALIZATION; // Enforce kappa normalisation
  smear_param.mass = 1.0;
  smear_param.kappa = smear_coeff;
  smear_param.laplace3D = laplace3D; // Omit this dim
  smear_param.solution_type = QUDA_MAT_SOLUTION;
  smear_param.solve_type = QUDA_DIRECT_SOLVE;
}

// Parameters defining the eigensolver
void setEigParam(QudaEigParam &eig_param)
{
  eig_param.eig_type = eig_type;
  eig_param.spectrum = eig_spectrum;
  if ((eig_type == QUDA_EIG_TR_LANCZOS || eig_type == QUDA_EIG_BLK_TR_LANCZOS)
      && !(eig_spectrum == QUDA_SPECTRUM_LR_EIG || eig_spectrum == QUDA_SPECTRUM_SR_EIG)) {
    errorQuda("Only real spectrum type (LR or SR) can be passed to Lanczos type solver.");
  }

  // The solver will exit when n_conv extremal eigenpairs have converged
  if (eig_n_conv < 0) {
    eig_param.n_conv = eig_n_ev;
    eig_n_conv = eig_n_ev;
  } else {
    eig_param.n_conv = eig_n_conv;
  }

  // Inverters will deflate only this number of vectors.
  if (eig_n_ev_deflate < 0) {
    eig_param.n_ev_deflate = eig_n_conv;
    eig_n_ev_deflate = eig_n_conv;
  } else {
    if (eig_n_ev_deflate > eig_n_conv) errorQuda("Can not deflate more that eig_n_conv eigenvectors.");
    eig_param.n_ev_deflate = eig_n_ev_deflate;
  }

  eig_param.ortho_block_size = eig_ortho_block_size;
  eig_param.compute_evals_batch_size = eig_evals_batch_size;
  eig_param.block_size
    = (eig_param.eig_type == QUDA_EIG_TR_LANCZOS || eig_param.eig_type == QUDA_EIG_IR_ARNOLDI) ? 1 : eig_block_size;
  eig_param.n_ev = eig_n_ev;
  eig_param.n_kr = eig_n_kr;
  eig_param.tol = eig_tol;
  eig_param.qr_tol = eig_qr_tol;
  eig_param.batched_rotate = eig_batched_rotate;
  eig_param.require_convergence = eig_require_convergence ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
  eig_param.check_interval = eig_check_interval;
  eig_param.max_restarts = eig_max_restarts;
  eig_param.max_ortho_attempts = eig_max_ortho_attempts;

  eig_param.use_norm_op = eig_use_normop ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
  eig_param.use_dagger = eig_use_dagger ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
  eig_param.use_pc = eig_use_pc ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
  eig_param.compute_gamma5 = eig_compute_gamma5 ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
  eig_param.compute_svd = eig_compute_svd ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
  if (eig_compute_svd) {
    eig_param.use_dagger = QUDA_BOOLEAN_FALSE;
    eig_param.use_norm_op = QUDA_BOOLEAN_TRUE;
  }

  eig_param.use_eigen_qr = eig_use_eigen_qr ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
  eig_param.use_poly_acc = eig_use_poly_acc ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
  eig_param.poly_deg = eig_poly_deg;
  eig_param.a_min = eig_amin;
  eig_param.a_max = eig_amax;

  eig_param.arpack_check = eig_arpack_check ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
  safe_strcpy(eig_param.arpack_logfile, eig_arpack_logfile, 512, "eig_arpack_logfile");

  safe_strcpy(eig_param.vec_infile, eig_vec_infile, 256, "eig_vec_infile");
  safe_strcpy(eig_param.vec_outfile, eig_vec_outfile, 256, "eig_vec_outfile");
  eig_param.save_prec = eig_save_prec;
  eig_param.io_parity_inflate = eig_io_parity_inflate ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
  eig_param.partfile = eig_partfile ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;

  eig_param.struct_size = sizeof(eig_param);
}

void setMultigridParam(QudaMultigridParam &mg_param)
{
  QudaInvertParam &inv_param = *mg_param.invert_param; // this will be used to setup SolverParam parent in MGParam class

  // Whether or not to use native BLAS LAPACK
  inv_param.native_blas_lapack = (native_blas_lapack ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE);

  inv_param.Ls = 1;

  inv_param.cpu_prec = cpu_prec;
  inv_param.cuda_prec = cuda_prec;
  inv_param.cuda_prec_sloppy = cuda_prec_sloppy;
  inv_param.cuda_prec_precondition = cuda_prec_precondition;
  inv_param.cuda_prec_eigensolver = cuda_prec_eigensolver;
  inv_param.gamma_basis = QUDA_DEGRAND_ROSSI_GAMMA_BASIS;
  inv_param.dirac_order = QUDA_DIRAC_ORDER;

  if (kappa == -1.0) {
    inv_param.mass = mass;
    inv_param.kappa = 1.0 / (2.0 * (1 + 3 / anisotropy + mass));
  } else {
    inv_param.kappa = kappa;
    inv_param.mass = 0.5 / kappa - (1 + 3 / anisotropy);
  }

  if (dslash_type == QUDA_CLOVER_WILSON_DSLASH || dslash_type == QUDA_TWISTED_CLOVER_DSLASH
      || dslash_type == QUDA_CLOVER_HASENBUSCH_TWIST_DSLASH) {
    inv_param.clover_cpu_prec = cpu_prec;
    inv_param.clover_cuda_prec = cuda_prec;
    inv_param.clover_cuda_prec_sloppy = cuda_prec_sloppy;
    inv_param.clover_cuda_prec_precondition = cuda_prec_precondition;
    inv_param.clover_cuda_prec_eigensolver = cuda_prec_eigensolver;
    inv_param.clover_cuda_prec_refinement_sloppy = cuda_prec_refinement_sloppy;
    inv_param.clover_order = QUDA_PACKED_CLOVER_ORDER;
    // Use kappa * csw or supplied clover_coeff
    inv_param.clover_csw = clover_csw;
    if (clover_coeff == 0.0) {
      inv_param.clover_coeff = clover_csw * inv_param.kappa;
    } else {
      inv_param.clover_coeff = clover_coeff;
    }
    inv_param.compute_clover_trlog = compute_clover_trlog ? 1 : 0;
  }

  inv_param.input_location = QUDA_CPU_FIELD_LOCATION;
  inv_param.output_location = QUDA_CPU_FIELD_LOCATION;

  inv_param.dslash_type = dslash_type;

  if (dslash_type == QUDA_TWISTED_MASS_DSLASH || dslash_type == QUDA_TWISTED_CLOVER_DSLASH) {
    inv_param.mu = mu;
    inv_param.epsilon = epsilon;
    inv_param.twist_flavor = twist_flavor;
    inv_param.Ls = (inv_param.twist_flavor == QUDA_TWIST_NONDEG_DOUBLET) ? 2 : 1;

    if (twist_flavor == QUDA_TWIST_NONDEG_DOUBLET) {
      printfQuda("Twisted-mass doublet non supported (yet)\n");
      exit(0);
    }
  }

  inv_param.dagger = QUDA_DAG_NO;
  inv_param.mass_normalization = QUDA_KAPPA_NORMALIZATION;

  inv_param.matpc_type = matpc_type;
  inv_param.solution_type = QUDA_MAT_SOLUTION;

  inv_param.solve_type = QUDA_DIRECT_SOLVE;

  mg_param.invert_param = &inv_param;
  mg_param.n_level = mg_levels;
  for (int i = 0; i < mg_param.n_level; i++) {
    for (int j = 0; j < 4; j++) {
      // if not defined use 4
      mg_param.geo_block_size[i][j] = geo_block_size[i][j] ? geo_block_size[i][j] : 4;
    }
    for (int j = 4; j < QUDA_MAX_DIM; j++) mg_param.geo_block_size[i][j] = 1;
    mg_param.use_eig_solver[i] = mg_eig[i] ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
    mg_param.verbosity[i] = mg_verbosity[i];
    mg_param.setup_use_mma[i] = mg_setup_use_mma[i] ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
    mg_param.dslash_use_mma[i] = mg_dslash_use_mma[i] ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
    mg_param.transfer_use_mma[i] = mg_transfer_use_mma[i] ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
    mg_param.setup_inv_type[i] = setup_inv[i];
    mg_param.num_setup_iter[i] = num_setup_iter[i];
    mg_param.setup_tol[i] = setup_tol[i];
    mg_param.setup_maxiter[i] = setup_maxiter[i];
    mg_param.setup_maxiter_refresh[i] = setup_maxiter_refresh[i];

    // Basis to use for CA solver setups
    mg_param.setup_ca_basis[i] = setup_ca_basis[i];

    // Basis size for CA solver setup
    mg_param.setup_ca_basis_size[i] = setup_ca_basis_size[i];

    // Minimum and maximum eigenvalue for Chebyshev CA basis setup
    mg_param.setup_ca_lambda_min[i] = setup_ca_lambda_min[i];
    mg_param.setup_ca_lambda_max[i] = setup_ca_lambda_max[i];

    mg_param.spin_block_size[i] = 1;
    mg_param.n_vec[i] = nvec[i] == 0 ? 24 : nvec[i]; // default to 24 vectors if not set
    mg_param.n_vec_batch[i] = nvec_batch[i] == 0 ? 1 : nvec_batch[i]; // default to batch size 1 if not set
    mg_param.n_block_ortho[i] = n_block_ortho[i];    // number of times to Gram-Schmidt
    mg_param.block_ortho_two_pass[i]
      = block_ortho_two_pass[i] ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE; // whether to use a two-pass block ortho
    mg_param.precision_null[i] = prec_null;                               // precision to store the null-space basis
    mg_param.smoother_halo_precision[i] = smoother_halo_prec; // precision of the halo exchange in the smoother
    mg_param.nu_pre[i] = nu_pre[i];
    mg_param.nu_post[i] = nu_post[i];
    mg_param.mu_factor[i] = mu_factor[i];

    mg_param.cycle_type[i] = QUDA_MG_CYCLE_RECURSIVE;

    // Is not a staggered solve, always aggregate
    mg_param.transfer_type[i] = QUDA_TRANSFER_AGGREGATE;

    // set the coarse solver wrappers including bottom solver
    mg_param.coarse_solver[i] = coarse_solver[i];
    mg_param.coarse_solver_tol[i] = coarse_solver_tol[i];
    mg_param.coarse_solver_maxiter[i] = coarse_solver_maxiter[i];

    // Basis to use for CA coarse solvers
    mg_param.coarse_solver_ca_basis[i] = coarse_solver_ca_basis[i];

    // Basis size for CA coarse solvers
    mg_param.coarse_solver_ca_basis_size[i] = coarse_solver_ca_basis_size[i];

    // Minimum and maximum eigenvalue for Chebyshev CA basis
    mg_param.coarse_solver_ca_lambda_min[i] = coarse_solver_ca_lambda_min[i];
    mg_param.coarse_solver_ca_lambda_max[i] = coarse_solver_ca_lambda_max[i];

    mg_param.smoother[i] = smoother_type[i];

    // set the smoother / bottom solver tolerance (for MR smoothing this will be ignored)
    mg_param.smoother_tol[i] = smoother_tol[i];

    // set to QUDA_DIRECT_SOLVE for no even/odd preconditioning on the smoother
    // set to QUDA_DIRECT_PC_SOLVE for to enable even/odd preconditioning on the smoother
    mg_param.smoother_solve_type[i] = smoother_solve_type[i];

    // set to QUDA_ADDITIVE_SCHWARZ for Additive Schwarz precondioned smoother (presently only impelemented for MR)
    mg_param.smoother_schwarz_type[i] = mg_schwarz_type[i];

    // if using Schwarz preconditioning then use local reductions only
    mg_param.global_reduction[i] = (mg_schwarz_type[i] == QUDA_INVALID_SCHWARZ) ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;

    // set number of Schwarz cycles to apply
    mg_param.smoother_schwarz_cycle[i] = mg_schwarz_cycle[i];

    // Basis to use for CA smoothers
    mg_param.smoother_solver_ca_basis[i] = smoother_solver_ca_basis[i];

    // Minimum and maximum eigenvalue for Chebyshev CA basis smoothers
    mg_param.smoother_solver_ca_lambda_min[i] = smoother_solver_ca_lambda_min[i];
    mg_param.smoother_solver_ca_lambda_max[i] = smoother_solver_ca_lambda_max[i];

    // Set set coarse_grid_solution_type: this defines which linear
    // system we are solving on a given level
    // * QUDA_MAT_SOLUTION - we are solving the full system and inject
    //   a full field into coarse grid
    // * QUDA_MATPC_SOLUTION - we are solving the e/o-preconditioned
    //   system, and only inject single parity field into coarse grid
    //
    // Multiple possible scenarios here
    //
    // 1. **Direct outer solver and direct smoother**: here we use
    // full-field residual coarsening, and everything involves the
    // full system so coarse_grid_solution_type = QUDA_MAT_SOLUTION
    //
    // 2. **Direct outer solver and preconditioned smoother**: here,
    // only the smoothing uses e/o preconditioning, so
    // coarse_grid_solution_type = QUDA_MAT_SOLUTION_TYPE.
    // We reconstruct the full residual prior to coarsening after the
    // pre-smoother, and then need to project the solution for post
    // smoothing.
    //
    // 3. **Preconditioned outer solver and preconditioned smoother**:
    // here we use single-parity residual coarsening throughout, so
    // coarse_grid_solution_type = QUDA_MATPC_SOLUTION.  This is a bit
    // questionable from a theoretical point of view, since we don't
    // coarsen the preconditioned operator directly, rather we coarsen
    // the full operator and preconditioned that, but it just works.
    // This is the optimal combination in general for Wilson-type
    // operators: although there is an occasional increase in
    // iteration or two), by working completely in the preconditioned
    // space, we save the cost of reconstructing the full residual
    // from the preconditioned smoother, and re-projecting for the
    // subsequent smoother, as well as reducing the cost of the
    // ancillary blas operations in the coarse-grid solve.
    //
    // Note, we cannot use preconditioned outer solve with direct
    // smoother
    //
    // Finally, we have to treat the top level carefully: for all
    // other levels the entry into and out of the grid will be a
    // full-field, which we can then work in Schur complement space or
    // not (e.g., freedom to choose coarse_grid_solution_type).  For
    // the top level, if the outer solver is for the preconditioned
    // system, then we must use preconditoning, e.g., option 3.) above.

    if (i == 0) { // top-level treatment
      if (coarse_solve_type[0] != solve_type)
        errorQuda("Mismatch between top-level MG solve type %d and outer solve type %d", coarse_solve_type[0],
                  solve_type);

      if (solve_type == QUDA_DIRECT_SOLVE) {
        mg_param.coarse_grid_solution_type[i] = QUDA_MAT_SOLUTION;
      } else if (solve_type == QUDA_DIRECT_PC_SOLVE) {
        mg_param.coarse_grid_solution_type[i] = QUDA_MATPC_SOLUTION;
      } else {
        errorQuda("Unexpected solve_type = %d\n", solve_type);
      }

    } else {

      if (coarse_solve_type[i] == QUDA_DIRECT_SOLVE) {
        mg_param.coarse_grid_solution_type[i] = QUDA_MAT_SOLUTION;
      } else if (coarse_solve_type[i] == QUDA_DIRECT_PC_SOLVE) {
        mg_param.coarse_grid_solution_type[i] = QUDA_MATPC_SOLUTION;
      } else {
        errorQuda("Unexpected solve_type = %d\n", coarse_solve_type[i]);
      }
    }

    mg_param.omega[i] = omega; // over/under relaxation factor

    mg_param.location[i] = solver_location[i];
    mg_param.setup_location[i] = setup_location[i];
  }

  // only coarsen the spin on the first restriction
  mg_param.spin_block_size[0] = 2;

  mg_param.setup_type = setup_type;
  mg_param.pre_orthonormalize = pre_orthonormalize ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
  mg_param.post_orthonormalize = post_orthonormalize ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;

  mg_param.compute_null_vector = generate_nullspace ? QUDA_COMPUTE_NULL_VECTOR_YES : QUDA_COMPUTE_NULL_VECTOR_NO;

  mg_param.generate_all_levels = generate_all_levels ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;

  mg_param.run_verify = verify_results ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
  mg_param.run_low_mode_check = low_mode_check ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
  mg_param.run_oblique_proj_check = oblique_proj_check ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;

  // Whether or not to use thin restarts in the evolve tests
  mg_param.thin_update_only = mg_evolve_thin_updates ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;

  // whether or not to let MG coarsening drop improvements
  // ex: for asqtad, dropping the long links for aggregation dimensions smaller than 3
  mg_param.allow_truncation = mg_allow_truncation ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;

  // whether or not to use the dagger approximation to Xinv, which is X^dagger
  mg_param.staggered_kd_dagger_approximation
    = mg_staggered_kd_dagger_approximation ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;

  // set file i/o parameters
  for (int i = 0; i < mg_param.n_level; i++) {
    safe_strcpy(mg_param.vec_infile[i], mg_vec_infile[i], 256, "mg_vec_infile[" + std::to_string(i) + "]");
    safe_strcpy(mg_param.vec_outfile[i], mg_vec_outfile[i], 256, "mg_vec_outfile[" + std::to_string(i) + "]");
    if (mg_vec_infile[i].size() > 0) mg_param.vec_load[i] = QUDA_BOOLEAN_TRUE;
    if (mg_vec_outfile[i].size() > 0) mg_param.vec_store[i] = QUDA_BOOLEAN_TRUE;
    mg_param.mg_vec_partfile[i] = mg_vec_partfile[i] ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
  }

  mg_param.coarse_guess = mg_eig_coarse_guess ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;

  mg_param.struct_size = sizeof(mg_param);

  // these need to tbe set for now but are actually ignored by the MG setup
  // needed to make it pass the initialization test
  inv_param.inv_type = QUDA_GCR_INVERTER;
  inv_param.tol = 1e-10;
  inv_param.maxiter = 1000;
  inv_param.reliable_delta = reliable_delta;
  inv_param.gcrNkrylov = 10;

  inv_param.verbosity = verbosity;
  inv_param.verbosity_precondition = verbosity;

  // Use kappa * csw or supplied clover_coeff
  inv_param.clover_csw = clover_csw;
  if (clover_coeff == 0.0) {
    inv_param.clover_coeff = clover_csw * inv_param.kappa;
  } else {
    inv_param.clover_coeff = clover_coeff;
  }
}

void setMultigridInvertParam(QudaInvertParam &inv_param)
{
  inv_param.Ls = 1;

  inv_param.cpu_prec = cpu_prec;
  inv_param.cuda_prec = cuda_prec;
  inv_param.cuda_prec_sloppy = cuda_prec_sloppy;

  inv_param.cuda_prec_precondition = cuda_prec_precondition;
  inv_param.cuda_prec_eigensolver = cuda_prec_eigensolver;
  inv_param.gamma_basis = QUDA_DEGRAND_ROSSI_GAMMA_BASIS;
  inv_param.dirac_order = QUDA_DIRAC_ORDER;

  if (kappa == -1.0) {
    inv_param.mass = mass;
    inv_param.kappa = 1.0 / (2.0 * (1 + 3 / anisotropy + mass));
  } else {
    inv_param.kappa = kappa;
    inv_param.mass = 0.5 / kappa - (1 + 3 / anisotropy);
  }

  if (dslash_type == QUDA_CLOVER_WILSON_DSLASH || dslash_type == QUDA_TWISTED_CLOVER_DSLASH
      || dslash_type == QUDA_CLOVER_HASENBUSCH_TWIST_DSLASH) {
    inv_param.clover_cpu_prec = cpu_prec;
    inv_param.clover_cuda_prec = cuda_prec;
    inv_param.clover_cuda_prec_sloppy = cuda_prec_sloppy;
    inv_param.clover_cuda_prec_precondition = cuda_prec_precondition;
    inv_param.clover_cuda_prec_eigensolver = cuda_prec_eigensolver;
    inv_param.clover_cuda_prec_refinement_sloppy = cuda_prec_refinement_sloppy;
    inv_param.clover_order = QUDA_PACKED_CLOVER_ORDER;
    // Use kappa * csw or supplied clover_coeff
    inv_param.clover_csw = clover_csw;
    if (clover_coeff == 0.0) {
      inv_param.clover_coeff = clover_csw * inv_param.kappa;
    } else {
      inv_param.clover_coeff = clover_coeff;
    }
    inv_param.compute_clover_trlog = compute_clover_trlog ? 1 : 0;
  }

  inv_param.input_location = QUDA_CPU_FIELD_LOCATION;
  inv_param.output_location = QUDA_CPU_FIELD_LOCATION;

  inv_param.dslash_type = dslash_type;

  if (dslash_type == QUDA_TWISTED_MASS_DSLASH || dslash_type == QUDA_TWISTED_CLOVER_DSLASH) {
    inv_param.mu = mu;
    inv_param.epsilon = epsilon;
    inv_param.twist_flavor = twist_flavor;
    inv_param.Ls = (inv_param.twist_flavor == QUDA_TWIST_NONDEG_DOUBLET) ? 2 : 1;

    if (twist_flavor == QUDA_TWIST_NONDEG_DOUBLET) {
      printfQuda("Twisted-mass doublet non supported (yet)\n");
      exit(0);
    }
  }

  inv_param.dagger = QUDA_DAG_NO;
  inv_param.mass_normalization = QUDA_KAPPA_NORMALIZATION;

  // do we want full solution or single-parity solution
  inv_param.solution_type = QUDA_MAT_SOLUTION;

  // do we want to use an even-odd preconditioned solve or not
  inv_param.solve_type = solve_type;
  inv_param.matpc_type = matpc_type;

  inv_param.inv_type = QUDA_GCR_INVERTER;

  inv_param.verbosity = verbosity;
  inv_param.verbosity_precondition = mg_verbosity[0];

  inv_param.inv_type_precondition = QUDA_MG_INVERTER;
  inv_param.pipeline = pipeline;
  inv_param.gcrNkrylov = gcrNkrylov;
  inv_param.tol = tol;

  // require both L2 relative and heavy quark residual to determine convergence
  inv_param.residual_type = static_cast<QudaResidualType>(QUDA_L2_RELATIVE_RESIDUAL);
  inv_param.tol_hq = tol_hq; // specify a tolerance for the residual for heavy quark residual

  // Offsets used only by multi-shift solver
  // should be set in application
  inv_param.num_offset = multishift;
  for (int i = 0; i < inv_param.num_offset; i++) inv_param.offset[i] = 0.06 + i * i * 0.1;
  // these can be set individually
  for (int i = 0; i < inv_param.num_offset; i++) {
    inv_param.tol_offset[i] = inv_param.tol;
    inv_param.tol_hq_offset[i] = inv_param.tol_hq;
  }
  inv_param.maxiter = niter;
  inv_param.reliable_delta = reliable_delta;

  // domain decomposition preconditioner is disabled when using MG
  inv_param.schwarz_type = QUDA_INVALID_SCHWARZ;
  inv_param.accelerator_type_precondition = precon_accelerator_type;
  inv_param.precondition_cycle = precon_schwarz_cycle;
  inv_param.tol_precondition = 1e-1;
  inv_param.maxiter_precondition = 1;
  inv_param.ca_basis_precondition = ca_basis_precondition;
  inv_param.ca_lambda_min_precondition = ca_lambda_min_precondition;
  inv_param.ca_lambda_max_precondition = ca_lambda_max_precondition;
  inv_param.omega = 1.0;

  // Whether or not to use native BLAS LAPACK
  inv_param.native_blas_lapack = (native_blas_lapack ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE);

  inv_param.struct_size = sizeof(inv_param);
}

// Parameters defining the eigensolver
void setMultigridEigParam(QudaEigParam &mg_eig_param, int level)
{
  mg_eig_param.eig_type = mg_eig_type[level];
  mg_eig_param.spectrum = mg_eig_spectrum[level];
  if ((mg_eig_type[level] == QUDA_EIG_TR_LANCZOS || mg_eig_type[level] == QUDA_EIG_BLK_TR_LANCZOS)
      && !(mg_eig_spectrum[level] == QUDA_SPECTRUM_LR_EIG || mg_eig_spectrum[level] == QUDA_SPECTRUM_SR_EIG)) {
    errorQuda("Only real spectrum type (LR or SR) can be passed to the a Lanczos type solver");
  }

  mg_eig_param.ortho_block_size = mg_eig_ortho_block_size[level];
  mg_eig_param.block_size
    = (mg_eig_param.eig_type == QUDA_EIG_TR_LANCZOS || mg_eig_param.eig_type == QUDA_EIG_IR_ARNOLDI) ?
    1 :
    mg_eig_block_size[level];
  mg_eig_param.n_ev = mg_eig_n_ev[level];
  mg_eig_param.n_kr = mg_eig_n_kr[level];
  mg_eig_param.n_conv = nvec[level];
  mg_eig_param.compute_evals_batch_size
    = mg_eig_evals_batch_size[level] ? mg_eig_evals_batch_size[level] : eig_evals_batch_size;

  // Inverters will deflate only this number of vectors.
  if (mg_eig_n_ev_deflate[level] > 0 && mg_eig_n_ev_deflate[level] < mg_eig_param.n_conv)
    mg_eig_param.n_ev_deflate = mg_eig_n_ev_deflate[level];
  else if (mg_eig_n_ev_deflate[level] > mg_eig_param.n_conv)
    errorQuda("Can not deflate more than nvec[%d] eigenvectors.", mg_eig_param.n_conv);
  else {
    mg_eig_param.n_ev_deflate = mg_eig_param.n_conv;
    mg_eig_n_ev_deflate[level] = mg_eig_param.n_conv;
  }

  mg_eig_param.batched_rotate = mg_eig_batched_rotate[level];
  mg_eig_param.require_convergence = mg_eig_require_convergence[level] ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;

  mg_eig_param.tol = mg_eig_tol[level];
  mg_eig_param.qr_tol = mg_eig_qr_tol[level];
  mg_eig_param.check_interval = mg_eig_check_interval[level];
  mg_eig_param.max_restarts = mg_eig_max_restarts[level];
  mg_eig_param.max_ortho_attempts = mg_eig_max_ortho_attempts[level];

  mg_eig_param.compute_svd = QUDA_BOOLEAN_FALSE;
  mg_eig_param.compute_gamma5 = QUDA_BOOLEAN_FALSE;
  mg_eig_param.use_norm_op = mg_eig_use_normop[level] ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
  mg_eig_param.use_dagger = mg_eig_use_dagger[level] ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;

  mg_eig_param.use_eigen_qr = mg_eig_use_eigen_qr[level] ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
  mg_eig_param.use_poly_acc = mg_eig_use_poly_acc[level] ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
  mg_eig_param.poly_deg = mg_eig_poly_deg[level];
  mg_eig_param.a_min = mg_eig_amin[level];
  mg_eig_param.a_max = mg_eig_amax[level];

  // set file i/o parameters
  // Give empty strings, Multigrid will handle IO.
  strcpy(mg_eig_param.vec_infile, "");
  strcpy(mg_eig_param.vec_outfile, "");
  mg_eig_param.save_prec = mg_eig_save_prec[level];
  mg_eig_param.io_parity_inflate = QUDA_BOOLEAN_FALSE;
  mg_eig_param.partfile = QUDA_BOOLEAN_FALSE; // ignored

  mg_eig_param.struct_size = sizeof(mg_eig_param);
}

void setContractInvertParam(QudaInvertParam &inv_param)
{
  inv_param.Ls = 1;
  inv_param.cpu_prec = cpu_prec;
  inv_param.cuda_prec = cuda_prec;
  inv_param.cuda_prec_sloppy = cuda_prec_sloppy;
  inv_param.cuda_prec_precondition = cuda_prec_precondition;
  inv_param.cuda_prec_eigensolver = cuda_prec_eigensolver;

  inv_param.dirac_order = QUDA_DIRAC_ORDER;
  // Quda performs contractions in Degrand-Rossi gamma basis,
  // but the user may suppy vectors in any supported order.
  inv_param.gamma_basis = QUDA_DEGRAND_ROSSI_GAMMA_BASIS;

  inv_param.input_location = QUDA_CPU_FIELD_LOCATION;
  inv_param.output_location = QUDA_CPU_FIELD_LOCATION;

  inv_param.struct_size = sizeof(inv_param);
}

void setStaggeredMGInvertParam(QudaInvertParam &inv_param)
{
  // Solver params
  inv_param.verbosity = QUDA_VERBOSE;
  inv_param.mass = mass;

  // outer solver parameters
  if (inv_type != QUDA_GCR_INVERTER && inv_type != QUDA_PCG_INVERTER)
    errorQuda("Invalid outer MG inverter %d\n", inv_type);
  inv_param.inv_type = inv_type;
  inv_param.tol = tol;
  inv_param.maxiter = niter;
  inv_param.reliable_delta = reliable_delta;
  inv_param.pipeline = pipeline;

  inv_param.Ls = 1;

  if (tol_hq == 0 && tol == 0) errorQuda("qudaInvert: requesting zero residual");

  // require both L2 relative and heavy quark residual to determine convergence
  inv_param.residual_type = static_cast<QudaResidualType>(QUDA_L2_RELATIVE_RESIDUAL);
  inv_param.tol_hq = tol_hq; // specify a tolerance for the residual for heavy quark residual

  /* ESW HACK: comment this out to do a non-MG solve. */
  inv_param.inv_type_precondition = QUDA_MG_INVERTER;
  inv_param.verbosity_precondition = mg_verbosity[0];
  inv_param.cuda_prec_precondition = cuda_prec_precondition;
  inv_param.cuda_prec_eigensolver = cuda_prec_eigensolver;

  // Specify Krylov sub-size for GCR, BICGSTAB(L)
  inv_param.gcrNkrylov = gcrNkrylov;

  // do we want full solution or single-parity solution
  inv_param.solution_type = QUDA_MAT_SOLUTION;

  // do we want to use an even-odd preconditioned solve or not
  inv_param.solve_type = solve_type;
  inv_param.matpc_type = matpc_type;
  inv_param.dagger = QUDA_DAG_NO;
  inv_param.mass_normalization = QUDA_MASS_NORMALIZATION;

  inv_param.cpu_prec = cpu_prec;
  inv_param.cuda_prec = cuda_prec;
  inv_param.cuda_prec_sloppy = cuda_prec_sloppy;
  inv_param.gamma_basis = QUDA_DEGRAND_ROSSI_GAMMA_BASIS;
  inv_param.dirac_order = QUDA_DIRAC_ORDER;

  inv_param.dslash_type = dslash_type;

  inv_param.input_location = QUDA_CPU_FIELD_LOCATION;
  inv_param.output_location = QUDA_CPU_FIELD_LOCATION;

  // these can be set individually
  for (int i = 0; i < inv_param.num_offset; i++) {
    inv_param.tol_offset[i] = inv_param.tol;
    inv_param.tol_hq_offset[i] = inv_param.tol_hq;
  }

  // domain decomposition preconditioner is disabled when using MG
  inv_param.schwarz_type = QUDA_INVALID_SCHWARZ;
  inv_param.accelerator_type_precondition = precon_accelerator_type;
  inv_param.precondition_cycle = 1;
  inv_param.tol_precondition = 1e-1;
  inv_param.maxiter_precondition = 1;
  inv_param.omega = 1.0;

  // Whether or not to use native BLAS LAPACK
  inv_param.native_blas_lapack = (native_blas_lapack ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE);

  inv_param.struct_size = sizeof(inv_param);
}

void setStaggeredInvertParam(QudaInvertParam &inv_param)
{
  // Solver params
  inv_param.verbosity = verbosity;
  inv_param.mass = mass;
  int dimension = laplace3D < 4 ? 3 : 4;
  inv_param.kappa = 1.0 / (2 * dimension + mass); // for Laplace operator
  inv_param.laplace3D = laplace3D;              // for Laplace operator

  if (Nsrc < Nsrc_tile || Nsrc % Nsrc_tile != 0)
    errorQuda("Invalid combination Nsrc = %d Nsrc_tile = %d", Nsrc, Nsrc_tile);

  // outer solver parameters
  inv_param.inv_type = inv_type;
  inv_param.tol = tol;
  inv_param.tol_restart = tol_restart;
  inv_param.maxiter = niter;
  inv_param.reliable_delta = reliable_delta;
  inv_param.use_alternative_reliable = alternative_reliable;
  inv_param.use_sloppy_partial_accumulator = false;
  inv_param.solution_accumulator_pipeline = solution_accumulator_pipeline;
  inv_param.pipeline = pipeline;
  inv_param.max_res_increase = max_res_increase;
  inv_param.max_res_increase_total = max_res_increase_total;

  inv_param.Ls = 1;

  if (tol_hq == 0 && tol == 0) {
    errorQuda("qudaInvert: requesting zero residual\n");
    exit(1);
  }
  // require both L2 relative and heavy quark residual to determine convergence
  inv_param.residual_type = static_cast<QudaResidualType_s>(0);
  inv_param.residual_type = (tol != 0) ?
    static_cast<QudaResidualType_s>(inv_param.residual_type | QUDA_L2_RELATIVE_RESIDUAL) :
    inv_param.residual_type;
  inv_param.residual_type = (tol_hq != 0) ?
    static_cast<QudaResidualType_s>(inv_param.residual_type | QUDA_HEAVY_QUARK_RESIDUAL) :
    inv_param.residual_type;
  inv_param.heavy_quark_check = (inv_param.residual_type & QUDA_HEAVY_QUARK_RESIDUAL ? 5 : 0);

  inv_param.tol_hq = tol_hq; // specify a tolerance for the residual for heavy quark residual

  inv_param.Nsteps = 10;

  // domain decomposition preconditioner parameters
  inv_param.inv_type_precondition = precon_type;
  inv_param.schwarz_type = precon_schwarz_type;
  inv_param.precondition_cycle = precon_schwarz_cycle;
  inv_param.tol_precondition = tol_precondition;
  inv_param.maxiter_precondition = maxiter_precondition;
  inv_param.verbosity_precondition = verbosity_precondition;
  inv_param.cuda_prec_precondition = prec_precondition;
  inv_param.cuda_prec_eigensolver = prec_eigensolver;

  // Specify Krylov sub-size for GCR, BICGSTAB(L), basis size for CA-CG, CA-GCR
  inv_param.gcrNkrylov = gcrNkrylov;

  // Specify basis for CA-CG, CA-GCR, lambda min/max for Chebyshev basis
  //   lambda_max < lambda_max . use power iters to generate
  inv_param.ca_basis = ca_basis;
  inv_param.ca_lambda_min = ca_lambda_min;
  inv_param.ca_lambda_max = ca_lambda_max;

  // Set preconditioner CA info
  inv_param.ca_basis_precondition = ca_basis_precondition;
  inv_param.ca_lambda_min_precondition = ca_lambda_min_precondition;
  inv_param.ca_lambda_max_precondition = ca_lambda_max_precondition;

  inv_param.solution_type = solution_type;
  inv_param.solve_type = solve_type;
  inv_param.matpc_type = matpc_type;
  inv_param.dagger = QUDA_DAG_NO;
  inv_param.mass_normalization = dslash_type == QUDA_LAPLACE_DSLASH ? QUDA_KAPPA_NORMALIZATION : QUDA_MASS_NORMALIZATION;

  inv_param.cpu_prec = cpu_prec;
  inv_param.cuda_prec = prec;
  inv_param.cuda_prec_sloppy = prec_sloppy;
  inv_param.cuda_prec_refinement_sloppy = prec_refinement_sloppy;
  inv_param.gamma_basis = QUDA_DEGRAND_ROSSI_GAMMA_BASIS; // this is meaningless, but must be thus set
  inv_param.dirac_order = QUDA_DIRAC_ORDER;

  inv_param.dslash_type = dslash_type;

  inv_param.input_location = QUDA_CPU_FIELD_LOCATION;
  inv_param.output_location = QUDA_CPU_FIELD_LOCATION;

  // Whether or not to use native BLAS LAPACK
  inv_param.native_blas_lapack = (native_blas_lapack ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE);

  inv_param.struct_size = sizeof(inv_param);
}

void setStaggeredMultigridParam(QudaMultigridParam &mg_param)
{
  QudaInvertParam &inv_param = *mg_param.invert_param; // this will be used to setup SolverParam parent in MGParam class

  // Whether or not to use native BLAS LAPACK
  inv_param.native_blas_lapack = (native_blas_lapack ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE);

  inv_param.Ls = 1;

  inv_param.cpu_prec = cpu_prec;
  inv_param.cuda_prec = cuda_prec;
  inv_param.cuda_prec_sloppy = cuda_prec_sloppy;
  inv_param.cuda_prec_precondition = cuda_prec_precondition;
  inv_param.cuda_prec_eigensolver = cuda_prec_eigensolver;
  inv_param.gamma_basis = QUDA_DEGRAND_ROSSI_GAMMA_BASIS;
  inv_param.dirac_order = QUDA_DIRAC_ORDER;

  inv_param.input_location = QUDA_CPU_FIELD_LOCATION;
  inv_param.output_location = QUDA_CPU_FIELD_LOCATION;

  inv_param.dslash_type = dslash_type;

  inv_param.mass = mass;
  inv_param.kappa = 1.0 / (2.0 * (4.0 + inv_param.mass));

  inv_param.dagger = QUDA_DAG_NO;
  inv_param.mass_normalization = QUDA_MASS_NORMALIZATION;

  inv_param.matpc_type = matpc_type;
  inv_param.solution_type = QUDA_MAT_SOLUTION;

  inv_param.solve_type = QUDA_DIRECT_SOLVE;

  // whether or not to allow dropping the long links for aggregation dimensions smaller than 3
  mg_param.allow_truncation = mg_allow_truncation ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;

  // whether or not to use the dagger approximation to Xinv, which is X^dagger
  mg_param.staggered_kd_dagger_approximation
    = mg_staggered_kd_dagger_approximation ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;

  mg_param.invert_param = &inv_param;
  mg_param.n_level = mg_levels;
  for (int i = 0; i < mg_param.n_level; i++) {
    for (int j = 0; j < 4; j++) {
      // if not defined use 4
      mg_param.geo_block_size[i][j] = geo_block_size[i][j] ? geo_block_size[i][j] : 4;
    }
    mg_param.use_eig_solver[i] = mg_eig[i] ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
    mg_param.verbosity[i] = mg_verbosity[i];
    mg_param.setup_use_mma[i] = mg_setup_use_mma[i] ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
    mg_param.dslash_use_mma[i] = mg_dslash_use_mma[i] ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
    mg_param.transfer_use_mma[i] = mg_transfer_use_mma[i] ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
    mg_param.setup_inv_type[i] = setup_inv[i];
    mg_param.num_setup_iter[i] = num_setup_iter[i];
    mg_param.setup_tol[i] = setup_tol[i];
    mg_param.setup_maxiter[i] = setup_maxiter[i];

    // Basis to use for CA solver setups
    mg_param.setup_ca_basis[i] = setup_ca_basis[i];

    // Basis size for CA solver setups
    mg_param.setup_ca_basis_size[i] = setup_ca_basis_size[i];

    // Minimum and maximum eigenvalue for Chebyshev CA basis setup
    mg_param.setup_ca_lambda_min[i] = setup_ca_lambda_min[i];
    mg_param.setup_ca_lambda_max[i] = setup_ca_lambda_max[i];

    mg_param.spin_block_size[i] = 1;
    mg_param.n_vec[i] = nvec[i] == 0 ? 64 : nvec[i]; // default to 64 vectors if not set
    mg_param.n_vec_batch[i] = nvec_batch[i] == 0 ? 1 : nvec_batch[i]; // default to batch size 1 if not set
    mg_param.n_block_ortho[i] = n_block_ortho[i];    // number of times to Gram-Schmidt
    mg_param.block_ortho_two_pass[i]
      = block_ortho_two_pass[i] ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE; // whether to use a two-pass block ortho
    mg_param.precision_null[i] = prec_null;                               // precision to store the null-space basis
    mg_param.smoother_halo_precision[i] = smoother_halo_prec; // precision of the halo exchange in the smoother
    mg_param.nu_pre[i] = nu_pre[i];
    mg_param.nu_post[i] = nu_post[i];
    mg_param.mu_factor[i] = mu_factor[i];

    mg_param.transfer_type[i] = (i == 0) ? staggered_transfer_type : QUDA_TRANSFER_AGGREGATE;

    mg_param.cycle_type[i] = QUDA_MG_CYCLE_RECURSIVE;

    // set the coarse solver wrappers including bottom solver
    mg_param.coarse_solver[i] = coarse_solver[i];
    mg_param.coarse_solver_tol[i] = coarse_solver_tol[i];
    mg_param.coarse_solver_maxiter[i] = coarse_solver_maxiter[i];

    // Basis to use for CA coarse solvers
    mg_param.coarse_solver_ca_basis[i] = coarse_solver_ca_basis[i];

    // Basis size for CA coarse solvers
    mg_param.coarse_solver_ca_basis_size[i] = coarse_solver_ca_basis_size[i];

    // Minimum and maximum eigenvalue for Chebyshev CA basis
    mg_param.coarse_solver_ca_lambda_min[i] = coarse_solver_ca_lambda_min[i];
    mg_param.coarse_solver_ca_lambda_max[i] = coarse_solver_ca_lambda_max[i];

    mg_param.smoother[i] = smoother_type[i];

    // set the smoother / bottom solver tolerance (for MR smoothing this will be ignored)
    mg_param.smoother_tol[i] = smoother_tol[i];

    // set to QUDA_DIRECT_SOLVE for no even/odd preconditioning on the smoother
    // set to QUDA_DIRECT_PC_SOLVE for to enable even/odd preconditioning on the smoother
    mg_param.smoother_solve_type[i] = smoother_solve_type[i];

    // set to QUDA_ADDITIVE_SCHWARZ for Additive Schwarz precondioned smoother (presently only impelemented for MR)
    mg_param.smoother_schwarz_type[i] = mg_schwarz_type[i];

    // if using Schwarz preconditioning then use local reductions only
    mg_param.global_reduction[i] = (mg_schwarz_type[i] == QUDA_INVALID_SCHWARZ) ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;

    // set number of Schwarz cycles to apply
    mg_param.smoother_schwarz_cycle[i] = mg_schwarz_cycle[i];

    // Basis to use for CA smoothers
    mg_param.smoother_solver_ca_basis[i] = smoother_solver_ca_basis[i];

    // Minimum and maximum eigenvalue for Chebyshev CA basis smoothers
    mg_param.smoother_solver_ca_lambda_min[i] = smoother_solver_ca_lambda_min[i];
    mg_param.smoother_solver_ca_lambda_max[i] = smoother_solver_ca_lambda_max[i];

    // Set set coarse_grid_solution_type: this defines which linear
    // system we are solving on a given level
    // * QUDA_MAT_SOLUTION - we are solving the full system and inject
    //   a full field into coarse grid
    // * QUDA_MATPC_SOLUTION - we are solving the e/o-preconditioned
    //   system, and only inject single parity field into coarse grid
    //
    // Multiple possible scenarios here
    //
    // 1. **Direct outer solver and direct smoother**: here we use
    // full-field residual coarsening, and everything involves the
    // full system so coarse_grid_solution_type = QUDA_MAT_SOLUTION
    //
    // 2. **Direct outer solver and preconditioned smoother**: here,
    // only the smoothing uses e/o preconditioning, so
    // coarse_grid_solution_type = QUDA_MAT_SOLUTION_TYPE.
    // We reconstruct the full residual prior to coarsening after the
    // pre-smoother, and then need to project the solution for post
    // smoothing.
    //
    // 3. **Preconditioned outer solver and preconditioned smoother**:
    // here we use single-parity residual coarsening throughout, so
    // coarse_grid_solution_type = QUDA_MATPC_SOLUTION.  This is a bit
    // questionable from a theoretical point of view, since we don't
    // coarsen the preconditioned operator directly, rather we coarsen
    // the full operator and preconditioned that, but it just works.
    // This is the optimal combination in general for Wilson-type
    // operators: although there is an occasional increase in
    // iteration or two), by working completely in the preconditioned
    // space, we save the cost of reconstructing the full residual
    // from the preconditioned smoother, and re-projecting for the
    // subsequent smoother, as well as reducing the cost of the
    // ancillary blas operations in the coarse-grid solve.
    //
    // Note, we cannot use preconditioned outer solve with direct
    // smoother
    //
    // Finally, we have to treat the top level carefully: for all
    // other levels the entry into and out of the grid will be a
    // full-field, which we can then work in Schur complement space or
    // not (e.g., freedom to choose coarse_grid_solution_type).  For
    // the top level, if the outer solver is for the preconditioned
    // system, then we must use preconditoning, e.g., option 3.) above.

    if (i == 0) { // top-level treatment
      if (coarse_solve_type[0] != solve_type)
        errorQuda("Mismatch between top-level MG solve type %s and outer solve type %s",
                  get_solve_str(coarse_solve_type[0]), get_solve_str(solve_type));

      if (solve_type == QUDA_DIRECT_SOLVE) {
        mg_param.coarse_grid_solution_type[i] = QUDA_MAT_SOLUTION;
      } else if (solve_type == QUDA_DIRECT_PC_SOLVE) {
        mg_param.coarse_grid_solution_type[i] = QUDA_MATPC_SOLUTION;
      } else {
        errorQuda("Unexpected solve_type = %s\n", get_solve_str(solve_type));
      }

    } else {

      if (coarse_solve_type[i] == QUDA_DIRECT_SOLVE) {
        mg_param.coarse_grid_solution_type[i] = QUDA_MAT_SOLUTION;
      } else if (coarse_solve_type[i] == QUDA_DIRECT_PC_SOLVE) {
        mg_param.coarse_grid_solution_type[i] = QUDA_MATPC_SOLUTION;
      } else {
        errorQuda("Unexpected solve_type = %s\n", get_solve_str(coarse_solve_type[i]));
      }
    }

    mg_param.omega[i] = omega; // over/under relaxation factor

    mg_param.location[i] = solver_location[i];
    mg_param.setup_location[i] = setup_location[i];
    nu_pre[i] = 2;
    nu_post[i] = 2;
  }

  // coarsening the spin on the first restriction is undefined for staggered fields.
  mg_param.spin_block_size[0] = 0;

  if (staggered_transfer_type == QUDA_TRANSFER_OPTIMIZED_KD
      || staggered_transfer_type == QUDA_TRANSFER_OPTIMIZED_KD_DROP_LONG) {
    mg_param.spin_block_size[1] = 0; // we're coarsening the optimized KD op
  }

  mg_param.setup_type = setup_type;
  mg_param.pre_orthonormalize = pre_orthonormalize ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
  mg_param.post_orthonormalize = post_orthonormalize ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;

  mg_param.compute_null_vector = generate_nullspace ? QUDA_COMPUTE_NULL_VECTOR_YES : QUDA_COMPUTE_NULL_VECTOR_NO;

  mg_param.generate_all_levels = generate_all_levels ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;

  mg_param.run_verify = verify_results ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
  mg_param.run_low_mode_check = low_mode_check ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
  mg_param.run_oblique_proj_check = oblique_proj_check ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;

  // set file i/o parameters
  for (int i = 0; i < mg_param.n_level; i++) {
    safe_strcpy(mg_param.vec_infile[i], mg_vec_infile[i], 256, "mg_vec_infile[" + std::to_string(i) + "]");
    safe_strcpy(mg_param.vec_outfile[i], mg_vec_outfile[i], 256, "mg_vec_outfile[" + std::to_string(i) + "]");
    if (mg_vec_infile[i].size() > 0) mg_param.vec_load[i] = QUDA_BOOLEAN_TRUE;
    if (mg_vec_outfile[i].size() > 0) mg_param.vec_store[i] = QUDA_BOOLEAN_TRUE;
    mg_param.mg_vec_partfile[i] = mg_vec_partfile[i] ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
  }

  mg_param.coarse_guess = mg_eig_coarse_guess ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;

  // these need to tbe set for now but are actually ignored by the MG setup
  // needed to make it pass the initialization test
  inv_param.inv_type = inv_type;
  inv_param.tol = 1e-10;
  inv_param.maxiter = 1000;
  inv_param.reliable_delta = reliable_delta;
  inv_param.gcrNkrylov = 10;

  inv_param.verbosity = verbosity;
  inv_param.verbosity_precondition = verbosity;

  inv_param.struct_size = sizeof(inv_param);
}

void setDeflatedInvertParam(QudaInvertParam &inv_param)
{
  inv_param.Ls = 1;

  inv_param.cpu_prec = cpu_prec;
  inv_param.cuda_prec = cuda_prec;
  inv_param.cuda_prec_sloppy = cuda_prec_sloppy;
  inv_param.cuda_prec_refinement_sloppy = cuda_prec_refinement_sloppy;

  inv_param.cuda_prec_precondition = cuda_prec_precondition;
  inv_param.cuda_prec_eigensolver = cuda_prec_eigensolver;
  inv_param.gamma_basis = QUDA_DEGRAND_ROSSI_GAMMA_BASIS;
  inv_param.dirac_order = QUDA_DIRAC_ORDER;

  if (dslash_type == QUDA_CLOVER_WILSON_DSLASH || dslash_type == QUDA_TWISTED_CLOVER_DSLASH
      || dslash_type == QUDA_CLOVER_HASENBUSCH_TWIST_DSLASH) {
    inv_param.clover_cpu_prec = cpu_prec;
    inv_param.clover_cuda_prec = cuda_prec;
    inv_param.clover_cuda_prec_sloppy = cuda_prec_sloppy;
    inv_param.clover_cuda_prec_precondition = cuda_prec_precondition;
    inv_param.clover_cuda_prec_eigensolver = cuda_prec_eigensolver;
    inv_param.clover_cuda_prec_refinement_sloppy = cuda_prec_refinement_sloppy;
    inv_param.clover_order = QUDA_PACKED_CLOVER_ORDER;
    inv_param.compute_clover_trlog = compute_clover_trlog ? 1 : 0;
  }

  inv_param.input_location = QUDA_CPU_FIELD_LOCATION;
  inv_param.output_location = QUDA_CPU_FIELD_LOCATION;

  inv_param.dslash_type = dslash_type;

  if (kappa == -1.0) {
    inv_param.mass = mass;
    inv_param.kappa = 1.0 / (2.0 * (1 + 3 / anisotropy + mass));
  } else {
    inv_param.kappa = kappa;
    inv_param.mass = 0.5 / kappa - (1 + 3 / anisotropy);
  }

  if (dslash_type == QUDA_TWISTED_MASS_DSLASH || dslash_type == QUDA_TWISTED_CLOVER_DSLASH) {
    inv_param.mu = mu;
    inv_param.twist_flavor = twist_flavor;
    inv_param.Ls = (inv_param.twist_flavor == QUDA_TWIST_NONDEG_DOUBLET) ? 2 : 1;

    if (twist_flavor == QUDA_TWIST_NONDEG_DOUBLET) {
      printfQuda("Twisted-mass doublet non supported (yet)\n");
      exit(0);
    }
  }

  // Use kappa * csw or supplied clover_coeff
  inv_param.clover_csw = clover_csw;
  if (clover_coeff == 0.0) {
    inv_param.clover_coeff = clover_csw * inv_param.kappa;
  } else {
    inv_param.clover_coeff = clover_coeff;
  }

  inv_param.dagger = QUDA_DAG_NO;
  inv_param.mass_normalization = normalization;

  // do we want full solution or single-parity solution
  inv_param.solution_type = QUDA_MAT_SOLUTION;
  // inv_param.solution_type = QUDA_MATPC_SOLUTION;

  // do we want to use an even-odd preconditioned solve or not
  inv_param.solve_type = solve_type;
  inv_param.matpc_type = matpc_type;

  if (inv_type != QUDA_EIGCG_INVERTER && inv_type != QUDA_INC_EIGCG_INVERTER && inv_type != QUDA_GMRESDR_INVERTER)
    errorQuda("Requested solver %s is not a deflated solver type", get_solver_str(inv_type));

  //! For deflated solvers only:
  inv_param.inv_type = inv_type;
  inv_param.tol = tol;
  inv_param.tol_hq = tol_hq; // specify a tolerance for the residual for heavy quark residual

  inv_param.rhs_idx = 0;

  inv_param.n_ev = n_ev;
  inv_param.max_search_dim = max_search_dim;
  inv_param.deflation_grid = deflation_grid;
  inv_param.tol_restart = tol_restart;
  inv_param.eigcg_max_restarts = eigcg_max_restarts;
  inv_param.max_restart_num = max_restart_num;
  inv_param.inc_tol = inc_tol;
  inv_param.eigenval_tol = eigenval_tol;

  if (inv_param.inv_type == QUDA_EIGCG_INVERTER || inv_param.inv_type == QUDA_INC_EIGCG_INVERTER) {
    inv_param.solve_type = QUDA_NORMOP_PC_SOLVE;
  } else if (inv_param.inv_type == QUDA_GMRESDR_INVERTER) {
    inv_param.solve_type = QUDA_DIRECT_PC_SOLVE;
    inv_param.tol_restart = 0.0; // restart is not requested...
  }

  inv_param.verbosity = verbosity;
  inv_param.verbosity_precondition = verbosity;

  inv_param.inv_type_precondition = precon_type;
  inv_param.gcrNkrylov = 6;

  // require both L2 relative and heavy quark residual to determine convergence
  inv_param.residual_type = static_cast<QudaResidualType>(QUDA_L2_RELATIVE_RESIDUAL);
  // Offsets used only by multi-shift solver
  // should be set in application
  inv_param.num_offset = multishift;
  for (int i = 0; i < inv_param.num_offset; i++) inv_param.offset[i] = 0.06 + i * i * 0.1;
  // these can be set individually
  for (int i = 0; i < inv_param.num_offset; i++) {
    inv_param.tol_offset[i] = inv_param.tol;
    inv_param.tol_hq_offset[i] = inv_param.tol_hq;
  }
  inv_param.maxiter = niter;
  inv_param.reliable_delta = reliable_delta;

  // domain decomposition preconditioner parameters
  inv_param.schwarz_type = precon_schwarz_type;
  inv_param.accelerator_type_precondition = precon_accelerator_type;
  inv_param.precondition_cycle = precon_schwarz_cycle;
  inv_param.tol_precondition = tol_precondition;
  inv_param.maxiter_precondition = maxiter_precondition;
  inv_param.omega = 1.0;

  inv_param.extlib_type = solver_ext_lib;

  // Whether or not to use native BLAS LAPACK
  inv_param.native_blas_lapack = (native_blas_lapack ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE);

  inv_param.struct_size = sizeof(inv_param);
}

void setDeflationParam(QudaEigParam &df_param)
{
  df_param.import_vectors = QUDA_BOOLEAN_FALSE;
  df_param.run_verify = QUDA_BOOLEAN_FALSE;

  df_param.nk = df_param.invert_param->n_ev;
  df_param.np = df_param.invert_param->n_ev * df_param.invert_param->deflation_grid;
  df_param.extlib_type = deflation_ext_lib;

  df_param.cuda_prec_ritz = prec_ritz;
  df_param.location = location_ritz;
  df_param.mem_type_ritz = mem_type_ritz;

  // set file i/o parameters
  safe_strcpy(df_param.vec_infile, eig_vec_infile, 256, "eig_vec_infile");
  safe_strcpy(df_param.vec_outfile, eig_vec_outfile, 256, "eig_vec_outfile");
  df_param.io_parity_inflate = eig_io_parity_inflate ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
  df_param.partfile = eig_partfile ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
}

/**********/
// The enumerated staggered tests have been removed, but for reference:
//
// Test 0:
//   solve_type = QUDA_DIRECT_SOLVE
//   matpc_type = QUDA_MATPC_EVEN_EVEN (doesn't matter)
//   solution_type = QUDA_MAT_SOLUTION
//
// Test 1:
//   solve_type = QUDA_DIRECT_PC_SOLVE
//   matpc_type = QUDA_MATPC_EVEN_EVEN
//   solution_type = QUDA_MAT_SOLUTION
//
// Test 2:
//   solve_type = QUDA_DIRECT_PC_SOLVE
//   matpc_type = QUDA_MATPC_ODD_ODD
//   solution_type = QUDA_MAT_SOLUTION
//
// Test 3:
//   solve_type = QUDA_DIRECT_PC_SOLVE
//   matpc_type = QUDA_MATPC_EVEN_EVEN
//   solution_type = QUDA_MATPC_SOLUTION
//
// Test 4:
//   solve_type = QUDA_DIRECT_PC_SOLVE
//   matpc_type = QUDA_MATPC_ODD_ODD
//   solution_type = QUDA_MATPC_SOLUTION
//
// Test 5: multi-shift
//   solve_type = QUDA_DIRECT_PC_SOLVE
//   matpc_type = QUDA_MATPC_EVEN_EVEN
//   solution_type = QUDA_MATPC_SOLUTION
//
// Test 6: multi-shift
//   solve_type = QUDA_DIRECT_PC_SOLVE
//   matpc_type = QUDA_MATPC_ODD_ODD
//   solution_type = QUDA_MATPC_SOLUTION
/**********/

void setQudaStaggeredDefaultInvTestParams()
{
  // Set some meaningful defaults for staggered tests

  // Default to the ASQTAD dslash
  dslash_type = QUDA_ASQTAD_DSLASH;

  // Default to a Schur-preconditioned CG solve
  solve_type = QUDA_DIRECT_PC_SOLVE;
  solution_type = QUDA_MATPC_SOLUTION;
  matpc_type = QUDA_MATPC_EVEN_EVEN;
  inv_type = QUDA_CG_INVERTER;

  // For an eigensolve, default to using the "regular" operator instead of the normal
  // operator because the Schur operator is already HPD
  eig_use_normop = QUDA_BOOLEAN_FALSE;
  eig_use_pc = true;
}
