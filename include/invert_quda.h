#pragma once

#include <vector>
#include <memory>
#include <quda.h>
#include <quda_internal.h>
#include <timer.h>
#include <dirac_quda.h>
#include <color_spinor_field.h>
#include <domain_decomposition.h>
#include <qio_field.h>
#include <eigensolve_quda.h>
#include <madwf_param.h>

namespace quda {

  /**
     SolverParam is the meta data used to define linear solvers.
   */
  struct SolverParam {

    /**
       Which linear solver to use
    */
    QudaInverterType inv_type = QUDA_INVALID_INVERTER;

    /**
     * The inner Krylov solver used in the preconditioner.  Set to
     * QUDA_INVALID_INVERTER to disable the preconditioner entirely.
     */
    QudaInverterType inv_type_precondition = QUDA_INVALID_INVERTER;

    /**
     * Preconditioner instance, e.g., multigrid
     */
    void *preconditioner = nullptr;

    /**
     * Deflation operator
     */
    void *deflation_op = nullptr;

    /**
     * Whether to use the L2 relative residual, L2 absolute residual
     * or Fermilab heavy-quark residual, or combinations therein to
     * determine convergence.  To require that multiple stopping
     * conditions are satisfied, use a bitwise OR as follows:
     *
     * p.residual_type = (QudaResidualType) (QUDA_L2_RELATIVE_RESIDUAL
     *                                     | QUDA_HEAVY_QUARK_RESIDUAL);
     */
    QudaResidualType residual_type = QUDA_INVALID_RESIDUAL;

    /**< Whether deflate the initial guess */
    bool deflate = false;

    /**< Used to define deflation */
    QudaEigParam eig_param;

    /**< Whether to use an initial guess in the solver or not */
    QudaUseInitGuess use_init_guess = QUDA_USE_INIT_GUESS_NO;

    /**< Whether to solve linear system with zero RHS */
    QudaComputeNullVector compute_null_vector = QUDA_COMPUTE_NULL_VECTOR_NO;

    /**< Reliable update tolerance */
    real_t delta = 0.0;

    /**< Whether to user alternative reliable updates (CG only at the moment) */
    bool use_alternative_reliable = false;

    /**< Whether to keep the partial solution accumulator in sloppy precision */
    bool use_sloppy_partial_accumulator = false;

    /**< This parameter determines how often we accumulate into the
       solution vector from the direction vectors in the solver.
       E.g., running with solution_accumulator_pipeline = 4, means we
       will update the solution vector every four iterations using the
       direction vectors from the prior four iterations.  This
       increases performance of mixed-precision solvers since it means
       less high-precision vector round-trip memory travel, but
       requires more low-precision memory allocation. */
    int solution_accumulator_pipeline = 0;

    /**< This parameter determines how many consecutive reliable update
    residual increases we tolerate before terminating the solver,
    i.e., how long do we want to keep trying to converge */
    int max_res_increase = 0;

    /**< This parameter determines how many total reliable update
    residual increases we tolerate before terminating the solver,
    i.e., how long do we want to keep trying to converge */
    int max_res_increase_total = 0;

    /**< This parameter determines how many consecutive heavy-quark
    residual increases we tolerate before terminating the solver,
    i.e., how long do we want to keep trying to converge */
    int max_hq_res_increase = 0;

    /**< This parameter determines how many total heavy-quark residual
       restarts we tolerate before terminating the solver, i.e., how long
    do we want to keep trying to converge */
    int max_hq_res_restart_total = 0;

    /**< After how many iterations shall the heavy quark residual be updated */
    int heavy_quark_check;

    /**< Enable pipeline solver */
    int pipeline = 0;

    /**< Solver tolerance in the L2 residual norm */
    real_t tol = 0.0;

    /**< Solver tolerance in the L2 residual norm */
    real_t tol_restart = 0.0;

    /**< Solver tolerance in the heavy quark residual norm */
    real_t tol_hq = 0.0;

    /**< Whether to compute the true residual post solve */
    bool compute_true_res = true;

    /** Whether to declare convergence without checking the true residual */
    bool sloppy_converge = false;

    /**< Actual L2 residual norm achieved in solver */
    vector<real_t> true_res;

    /**< Actual heavy quark residual norm achieved in solver */
    vector<real_t> true_res_hq;

    /**< Maximum number of iterations in the linear solver */
    int maxiter = 0;

    /**< The number of iterations performed by the solver */
    int iter = 0;

    /**< The precision used by the QUDA solver */
    QudaPrecision precision = QUDA_INVALID_PRECISION;

    /**< The precision used by the QUDA sloppy operator */
    QudaPrecision precision_sloppy = QUDA_INVALID_PRECISION;

    /**< The precision used by the QUDA sloppy operator for multishift refinement */
    QudaPrecision precision_refinement_sloppy = QUDA_INVALID_PRECISION;

    /**< The precision used by the QUDA preconditioner */
    QudaPrecision precision_precondition = QUDA_INVALID_PRECISION;

    /**< The precision used by the QUDA eigensolver */
    QudaPrecision precision_eigensolver = QUDA_INVALID_PRECISION;

    /**< Whether the source vector should contain the residual vector
       when the solver returns */
    bool return_residual = false;

    /**< Domain overlap to use in the preconditioning */
    int overlap_precondition = 0;

    /**< Number of sources in the multi-src solver */
    int num_src = 0;

    // Multi-shift solver parameters

    /**< Number of offsets in the multi-shift solver */
    int num_offset = 0;

    /** Offsets for multi-shift solver */
    array<real_t, QUDA_MAX_MULTI_SHIFT> offset = {};

    /** Solver tolerance for each offset */
    array<real_t, QUDA_MAX_MULTI_SHIFT> tol_offset = {};

    /** Solver tolerance for each shift when refinement is applied using the heavy-quark residual */
    array<real_t, QUDA_MAX_MULTI_SHIFT> tol_hq_offset = {};

    /** Actual L2 residual norm achieved in solver for each offset */
    array<real_t, QUDA_MAX_MULTI_SHIFT> true_res_offset = {};

    /** Iterated L2 residual norm achieved in multi shift solver for each offset */
    array<real_t, QUDA_MAX_MULTI_SHIFT> iter_res_offset = {};

    /** Actual heavy quark residual norm achieved in solver for each offset */
    array<real_t, QUDA_MAX_MULTI_SHIFT> true_res_hq_offset = {};

    /** Number of steps in s-step algorithms */
    int Nsteps = 0;

    /** Maximum size of Krylov space used by solver */
    int Nkrylov = 0;

    /** Number of preconditioner cycles to perform per iteration */
    int precondition_cycle = 0;

    /** Tolerance in the inner solver */
    real_t tol_precondition = 0.0;

    /** Maximum number of iterations allowed in the inner solver */
    int maxiter_precondition = 0;

    /** Relaxation parameter used in GCR-DD (default = 1.0) */
    real_t omega = 0.0;

    /** Basis for CA algorithms */
    QudaCABasis ca_basis = QUDA_INVALID_BASIS;

    /** Minimum eigenvalue for Chebyshev CA basis */
    real_t ca_lambda_min = 0.0;

    /** Maximum eigenvalue for Chebyshev CA basis */
    real_t ca_lambda_max = 0.0; // -1 -> power iter generate

    /** Basis for CA algorithms in a preconditioner */
    QudaCABasis ca_basis_precondition = QUDA_INVALID_BASIS;

    /** Minimum eigenvalue for Chebyshev CA basis in a preconditioner */
    real_t ca_lambda_min_precondition = 0.0;

    /** Maximum eigenvalue for Chebyshev CA basis in a preconditioner */
    real_t ca_lambda_max_precondition = 0.0; // -1 -> power iter generate

    /** Whether to use additive or multiplicative Schwarz preconditioning */
    QudaSchwarzType schwarz_type = QUDA_INVALID_SCHWARZ;

    /** The size of a block per direction in the Schwarz procedure
        (default = 0, i.e. local volume, old implementation) */
    int schwarz_block[QUDA_MAX_DIM] = {0};

    /** Which blocks to invert in Schwarz preconditioning:
        - red-black DD (see schwarz_block): 0 (default) = both red and black
          blocks (additive Schwarz), 1 = only red blocks, 2 = only black blocks
        - time-based DD (see do_time_schwarz): the region selection of the
          decomposition, i.e. 0 = even and odd, 1 = even, 2 = odd, 3 = omega0,
          4 = omega1 (see DDTimeCase and time_schwarz_dd_param).  The two omega
          cases overlap (they share the frozen regions), so they can only be used
          by additive Schwarz. */
    int schwarz_blocks = 0;

    /** The decomposition the user requested through the interface
        (QudaInvertParam::dd, see @ref domain_decomposition).  Unless it is not in
        use (`type == QUDA_DD_NO`, the default) it defines the decomposition of
        the block-Schwarz solvers and schwarz_block / schwarz_blocks are derived
        from it (see the constructor), so that the two descriptions of one
        decomposition agree.  Unlike the legacy description it also carries the
        frozen width, the pattern offset and the hopping flags of the
        decomposition, which the solvers pass on to their fields (see
        time_schwarz_dd), and for a 4D block mask (type QUDA_DD_BLOCK_MASK) the
        regions a call acts on (region_in and region_out with the hop rule of its
        selectors) and the coarse grid it labels (mask). */
    DDParam dd;

    /** The type of accelerator type to use for preconditioner */
    QudaAcceleratorType accelerator_type_precondition = QUDA_INVALID_ACCELERATOR;

    // Incremental EigCG solver parameters
    /**< The precision of the Ritz vectors */
    QudaPrecision precision_ritz = QUDA_INVALID_PRECISION; // also search space precision

    int n_ev = 0; // number of eigenvectors produced by EigCG
    int m = 0;    // Dimension of the search space
    int deflation_grid = 0;
    int rhs_idx = 0;

    int eigcg_max_restarts = 0;
    int max_restart_num = 0;
    real_t inc_tol = 0.0;
    real_t eigenval_tol = 0.0;

    QudaVerbosity verbosity_precondition = QUDA_SILENT; //! verbosity to use for preconditioner

    bool is_preconditioner = false; //! whether the solver acting as a preconditioner for another solver

    bool global_reduction = true; //! whether to use a global or local (node) reduction for this solver

    /** Whether the MG preconditioner (if any) is an instance of MG
        (used internally in MG) or of multigrid_solver (used in the
        interface)*/
    bool mg_instance = false;

    MadwfParam madwf_param = {};

    /** Whether to perform advanced features in a preconditioning inversion,
        including reliable updates, pipelining, and mixed precision. */
    bool precondition_no_advanced_feature = false;

    /** Which external lib to use in the solver */
    QudaExtLibType extlib_type = QUDA_EXTLIB_INVALID;

    /**
       Default constructor
     */
    SolverParam() = default;

    /**
       Constructor that matches the initial values to that of the
       QudaInvertParam instance

       A 4D block mask request (QudaInvertParam::dd, see DDParam::mask) needs the
       extent of the lattice the solve runs on: the label array of its coarse grid
       has prod(nb[d]) entries, and nb[d] = gDim[d]/block_dim[d] follows from the
       global extent comm_dim(d)*local_dim[d] (see dd_mask_from_request).  It is a
       property of the lattice rather than of the parameters, so it is passed in by
       the paths that build a solver from the fields of a call; a path that has no
       field cannot build a mask and a mask request through it is rejected.

       @param param The QudaInvertParam instance from which the values are copied
       @param local_dim Full local extent of the lattice the solve runs on, i.e. the
                        global extent is comm_dim(d)*local_dim[d] (a parity field
                        reports the full extent through
                        ColorSpinorField::full_dim), or nullptr if it is not known
                        (the mask request of @a param is then rejected; every other
                        decomposition ignores the extent)
     */
    SolverParam(const QudaInvertParam &param, const int local_dim[QUDA_MAX_DIM] = nullptr) :
      inv_type(param.inv_type),
      inv_type_precondition(param.inv_type_precondition),
      preconditioner(param.preconditioner),
      deflation_op(param.deflation_op),
      residual_type(param.residual_type),
      deflate(param.eig_param != 0),
      use_init_guess(param.use_init_guess),
      compute_null_vector(QUDA_COMPUTE_NULL_VECTOR_NO),
      delta(param.reliable_delta),
      use_alternative_reliable(param.use_alternative_reliable),
      use_sloppy_partial_accumulator(param.use_sloppy_partial_accumulator),
      solution_accumulator_pipeline(param.solution_accumulator_pipeline),
      max_res_increase(param.max_res_increase),
      max_res_increase_total(param.max_res_increase_total),
      max_hq_res_increase(param.max_hq_res_increase),
      max_hq_res_restart_total(param.max_hq_res_restart_total),
      heavy_quark_check(param.heavy_quark_check),
      pipeline(param.pipeline),
      tol(param.tol),
      tol_restart(param.tol_restart),
      tol_hq(param.tol_hq),
      compute_true_res(param.compute_true_res),
      true_res(param.num_src, 0.0),
      true_res_hq(param.num_src, 0.0),
      maxiter(param.maxiter),
      iter(param.iter),
      precision(param.cuda_prec),
      precision_sloppy(param.cuda_prec_sloppy),
      precision_refinement_sloppy(param.cuda_prec_refinement_sloppy),
      precision_precondition(param.cuda_prec_precondition),
      precision_eigensolver(param.cuda_prec_eigensolver),
      num_src(param.num_src),
      num_offset(param.num_offset),
      Nsteps(param.Nsteps),
      Nkrylov(param.gcrNkrylov),
      precondition_cycle(param.precondition_cycle),
      tol_precondition(param.tol_precondition),
      maxiter_precondition(param.maxiter_precondition),
      omega(param.omega),
      ca_basis(param.ca_basis),
      ca_lambda_min(param.ca_lambda_min),
      ca_lambda_max(param.ca_lambda_max),
      ca_basis_precondition(param.ca_basis_precondition),
      ca_lambda_min_precondition(param.ca_lambda_min_precondition),
      ca_lambda_max_precondition(param.ca_lambda_max_precondition),
      schwarz_type(param.schwarz_type),
      accelerator_type_precondition(param.accelerator_type_precondition),
      precision_ritz(param.cuda_prec_ritz),
      n_ev(param.n_ev),
      m(param.max_search_dim),
      deflation_grid(param.deflation_grid),
      eigcg_max_restarts(param.eigcg_max_restarts),
      max_restart_num(param.max_restart_num),
      inc_tol(param.inc_tol),
      eigenval_tol(param.eigenval_tol),
      verbosity_precondition(param.verbosity_precondition),
      precondition_no_advanced_feature(param.schwarz_type == QUDA_ADDITIVE_SCHWARZ),
      extlib_type(param.extlib_type)
    {
      if (deflate) { eig_param = *(static_cast<QudaEigParam *>(param.eig_param)); }
      for (int i=0; i<num_offset; i++) {
        offset[i] = param.offset[i];
        tol_offset[i] = param.tol_offset[i];
        tol_hq_offset[i] = param.tol_hq_offset[i];
      }

      if (param.rhs_idx != 0
          && (param.inv_type == QUDA_INC_EIGCG_INVERTER || param.inv_type == QUDA_GMRESDR_PROJ_INVERTER)) {
        rhs_idx = param.rhs_idx;
      }

      madwf_param.madwf_diagonal_suppressor = param.madwf_diagonal_suppressor;
      madwf_param.madwf_ls = param.madwf_ls;
      madwf_param.madwf_null_miniter = param.madwf_null_miniter;
      madwf_param.madwf_null_tol = param.madwf_null_tol;
      madwf_param.madwf_train_maxiter = param.madwf_train_maxiter;
      madwf_param.madwf_param_load = param.madwf_param_load == QUDA_BOOLEAN_TRUE;
      madwf_param.madwf_param_save = param.madwf_param_save == QUDA_BOOLEAN_TRUE;
      if (madwf_param.madwf_param_load) madwf_param.madwf_param_infile = std::string(param.madwf_param_infile);
      if (madwf_param.madwf_param_save) madwf_param.madwf_param_outfile = std::string(param.madwf_param_outfile);

      // The decomposition the interface requests (QudaInvertParam::dd or, if it is
      // switched on, the block-local request of QudaInvertParam::dd_enable; both
      // are turned into a QudaDDParam by dd_request, see @ref
      // domain_decomposition).  Unless there is none it defines the decomposition
      // of the solvers, and the legacy description that follows is derived from it,
      // so that both describe the same decomposition for the rest of the code.  The
      // two descriptions must not be mixed.
      const QudaDDParam request = quda::dd_request(param);
      if (request.type == QUDA_DD_BLOCK_MASK) {
        // A mask describes a solve as well: its region_out is the domain the solve
        // inverts, and the rule of its selectors is the piece of the operator the
        // solve acts on.  The two conditions of that are checked on the request,
        // i.e. host-side and before the labels are copied to the device (see
        // dd_param below), so that an invalid request is rejected without touching
        // anything.
        //
        // A solve inverts an operator of the domain it names, so the piece has to be
        // one: it has to read and write the same region set, i.e. its region_in and
        // region_out have to be the same set (a one-sided hop D_XY with X != Y maps
        // the domain Y into the domain X, which is a system of *two* domains and not
        // a square system of one, so it cannot be solved).  Both hop rules of the
        // mask describe such a piece (see §2.1 and §3.6 of
        // doc/DD4D_Schur_complement_plan.md):
        //
        //   * no_region_hopping = QUDA_BOOLEAN_TRUE (DDHopRule::within_region): the
        //     block-local piece, whose *regions* act on their own.  A hop
        //     contributes iff both of its ends lie in the same region, which has to
        //     be one the piece acts on: with one region R it is exactly P_R D P_R,
        //     while with several regions the hops *between* them are dropped, so it
        //     is the block-diagonal operator of the regions (the additive Schwarz
        //     operator of the set, which is the piece the DD checks of
        //     tests/dd_invert_test.cpp solve).  The *blocks* of one region stay
        //     connected either way: it is the region and not the block that is
        //     decomposed.
        //   * no_region_hopping = QUDA_BOOLEAN_FALSE (DDHopRule::in_to_out): a hop
        //     contributes iff both of its ends lie in the region set, i.e. the piece
        //     is exactly P_R D P_R - the domain R as *one* domain, with the hops
        //     between its regions kept.  This is the operator of the domain the
        //     Schur-complement pieces of the plan invert: the D_Ωi = [[D_ii, D_if],
        //     [D_fi, D_ff]] of §2 (Ωi = i ∪ f consists of two regions), whose
        //     inverse the ω coupling of the multi-level decomposition is built from
        //     (the identity det S_ii = det D_Ωi / det D_ff holds for the coupled
        //     piece, not for the block-diagonal one).  The two rules describe the
        //     same operator when the domain is one region.
        //
        // A mixed request (region_in != region_out) is left to the one-sided pieces,
        // which are applies and not solves (DDHopRule::in_to_out with two different
        // sets), and is the only case rejected here: check_dd_param has already
        // rejected a block-local request with two different sets (its region_in is
        // region_out) and an empty one.
        if (request.region_in != request.region_out)
          errorQuda("A 4D block mask solve needs a piece of the domain it inverts, i.e. the regions it reads and "
                    "the regions it writes have to be the same set (QudaDDParam::region_in = %d, "
                    "QudaDDParam::region_out = %d); a one-sided hop (region_in != region_out) maps the domain it "
                    "reads into the one it writes and is not a square system of one domain",
                    request.region_in, request.region_out);
        // The request names the domain of the solve as one region set, and its
        // regions are inverted together (an additive, overlapping Schwarz
        // decomposition of that domain), while a multiplicative cycle alternates
        // between two disjoint regions (see the MR solver): the request describes
        // the one piece the solve acts on, so there is nothing to alternate between.
        if (schwarz_type == QUDA_MULTIPLICATIVE_SCHWARZ)
          errorQuda("A 4D block mask cannot be used with multiplicative Schwarz: the request describes the domain "
                    "of the solve as one region set (QudaDDParam::region_out = %d), whose regions are inverted "
                    "together (see QudaDDParam::no_region_hopping and §3.6 of the DD plan)",
                    request.region_out);
        // The labels of the coarse grid are tied to the lattice the solve runs on
        // (prod(nb[d]) of them, see dd_mask_from_request), so a path that builds its
        // solver parameters without the fields of the solve cannot resolve a mask:
        // it has no lattice and no way to attach the decomposition to one either.
        if (local_dim == nullptr)
          errorQuda("A 4D block mask request needs the lattice of the solve (the label array of its coarse grid holds "
                    "prod(nb[d]) entries, see dd_mask_from_request), which this solver path does not describe: only a "
                    "solver built from the fields of the call (see SolverParam::SolverParam) can resolve one");
      }
      dd = quda::dd_param(request, local_dim);
      if (dd.type != QUDA_DD_NO && param.schwarz_blocks != 0)
        errorQuda("QudaInvertParam::dd and the legacy schwarz_blocks = %d describe different domain decompositions "
                  "(use one of the two)",
                  param.schwarz_blocks);

      // Copy schwarz_block, or derive it from the decomposition of the interface
      for (int i = 0; i < QUDA_MAX_DIM; i++) {
        if (dd.type != QUDA_DD_NO && param.schwarz_block[i] != 0)
          errorQuda("QudaInvertParam::dd and the legacy schwarz_block[%d] = %d describe different domain "
                    "decompositions (use one of the two)",
                    i, param.schwarz_block[i]);
        schwarz_block[i] = dd.type != QUDA_DD_NO ? dd.block_dim[i] : param.schwarz_block[i];
        if (schwarz_block[i] < 0) errorQuda("Invalid schwarz_block[%d] = %d (must be non-negative)", i, schwarz_block[i]);
      }

      // The region selector of the legacy description: for a decomposition of the
      // interface it is the one of the decomposition (the solvers use the
      // decomposition itself, but the legacy paths below and the solvers that
      // only know the legacy description act on the region selection it implies)
      if (dd.type == QUDA_DD_NO) {
        schwarz_blocks = param.schwarz_blocks;
      } else if (dd.type == QUDA_DD_RED_BLACK) {
        schwarz_blocks = dd.is(DD::red_active) && dd.is(DD::black_active) ? 0 : (dd.is(DD::red_active) ? 1 : 2);
      } else if (dd.type == QUDA_DD_BLOCK_MASK) {
        // A mask has no legacy region selector: a call acts on the regions of its
        // own selectors (region_in and region_out together with the hop rule they
        // imply, which the cycles take from the decomposition itself), and the
        // regions of region_out are inverted together rather than selected one by
        // one.  Zero is the legacy value of "every region" (see the two other
        // cases), i.e. the one a selector that does not apply to the call means.
        schwarz_blocks = 0;
      } else {
        // the region selection of the time-based DD is its case (see DDTimeCase);
        // the basic variant has every time slice active, i.e. no region to select
        schwarz_blocks = dd.type == QUDA_DD_TIME_BASIC ? 0 : static_cast<int>(dd.time_case);
      }
      // the region selector of the time-based DD has the four cases of DDTimeCase
      // plus the even-odd selection (see time_schwarz_dd_param), while the
      // red-black DD only knows the red and the black blocks
      if (do_time_schwarz()) {
        if (schwarz_blocks < 0 || schwarz_blocks > static_cast<int>(DDTimeCase::omega1))
          errorQuda("Invalid schwarz_blocks %d (for the time-based DD it must be 0 (even+odd), 1 (even), 2 (odd), "
                    "3 (omega0) or 4 (omega1))",
                    schwarz_blocks);
        // the omega cases overlap on the frozen regions, so they cannot be used by
        // a multiplicative cycle, which needs the two regions to be independent
        if (schwarz_blocks > 2 && schwarz_type == QUDA_MULTIPLICATIVE_SCHWARZ)
          errorQuda("Multiplicative Schwarz cannot invert the overlapping omega regions (schwarz_blocks = %d)",
                    schwarz_blocks);
      } else if (schwarz_blocks < 0 || schwarz_blocks > 2) {
        errorQuda("Invalid schwarz_blocks %d (must be 0 (red+black), 1 (red) or 2 (black))", schwarz_blocks);
      }
    }

    SolverParam(const SolverParam &param) = default;

    /**
       @brief Update the QudaInvertParam with the data from this
       instance (update the true residuals, and other observables).
       @param[in,out] param the QudaInvertParam to be updated
       @param[in] offset offset applied to the
     */
    void updateInvertParam(QudaInvertParam &param, int offset = -1);

    // for incremental eigCG:
    void updateRhsIndex(QudaInvertParam &param) { rhs_idx = param.rhs_idx; }

    /** @brief Whether the decomposition of the solve is the 4D block mask the
        interface requests (QudaInvertParam::dd, see DDParam::mask).

        The mask is a decomposition in itself - it carries its own regions and the
        piece of the operator a call acts on - so, unlike the legacy description
        below, it needs no Schwarz type to describe a decomposition.  A solve of one
        still is a Schwarz solve (the interface sets schwarz_type, see QudaInvertParam)
        and the cycles attach the decomposition to their fields. */
    inline bool do_mask_schwarz() const { return dd.type == QUDA_DD_BLOCK_MASK; }

    /** @brief Whether the solve acts on a block-Schwarz decomposition: the 4D block
        mask of the interface request (do_mask_schwarz) or, for the legacy
        description, a Schwarz type together with a block size (see schwarz_block,
        which the constructor derives from the decomposition of the interface, if
        there is one). */
    inline bool do_block_schwarz() const
    {
      if (do_mask_schwarz()) return true;
      if (schwarz_type == QUDA_INVALID_SCHWARZ) return false;
      for (int i = 0; i < QUDA_MAX_DIM; i++)
        if (schwarz_block[i] > 0) return true;
      return false;
    }

    /** @brief Whether the time-based decomposition is used: either the
        decomposition of the interface is time-based (DDParam dd) or, for the
        legacy description, the time direction is decomposed into blocks (in which
        case all the spatial block sizes must be zero). */
    inline bool do_time_schwarz() const
    {
      if (dd.type != QUDA_DD_NO) return dd.type == QUDA_DD_TIME_BASIC || dd.type == QUDA_DD_TIME_EVEN_ODD;
      return do_block_schwarz() && schwarz_block[DD_TIME_DIM] > 0;
    }

    /**
       @brief The time-based decomposition the block-Schwarz cycles of this solver
       act on; the decomposition is the one of the interface (DDParam dd) if it is
       set, otherwise the legacy one built from the time block size (see
       time_schwarz_dd, which is defined after time_schwarz_dd_param).

       @param[in] regions Which regions of the pattern the cycle inverts (see
                          DDTimeCase)
     */
    DDParam time_schwarz_dd(DDTimeCase regions) const;

    /**
       @brief The decomposition the block-Schwarz cycles of this solver act on, as
       the fields of the cycle carry it.

       It is the decomposition time_schwarz_dd describes for the time-based DD,
       with the region selection of the cycle: for multiplicative Schwarz the two
       regions are inverted one after the other, so the decomposition holds the two
       of them and the alternation is the job of the MR solver, while otherwise the
       region selection of the decomposition (schwarz_blocks) is the one being
       inverted.  For the red-black DD it is the flag-based decomposition the
       cycles request (the two block colours, no_block_hopping).  For the 4D block
       mask of the interface it is the request itself: a solve acts on the piece of
       its region set (the operator of that domain, see the constructor: the
       block-local rule with one region and the coupled rule describe P_R D P_R,
       while the block-local rule with several regions is the block-diagonal
       operator of them), which is the same piece in every step of every cycle.

       This is the decomposition an operator apply of the solve has to act on as
       well: an apply takes the decomposition of its fields, so a transform of the
       source (e.g. b = A^dag b for a normal-operator solve, see solve()) that acts
       on another decomposition gives a source the operator of the solve cannot
       reproduce (see solve()).

       @return The DDParam of the decomposition of the cycles; the default DDParam,
               i.e. no decomposition, if the solver acts on none
     */
    DDParam block_schwarz_dd() const;

    /**
       @brief Whether the decomposition the solver acts on leaves the ranks
       independent, i.e. whether the reductions of the solve can be rank-local
       (see SolverParam::global_reduction).

       The reductions of a decomposed solve can only be rank-local if every rank
       boundary is cut by the decomposition, i.e. if every hop across it is
       dropped: the Krylov coefficients of a solve whose operator still couples
       the ranks need the global sums, otherwise the solves of the ranks are
       inconsistent with each other and the iteration stalls at a non-zero
       residual.  A direction that is not decomposed at all is connected across
       the rank boundary (the block size of the red-black DD is zero there, and
       the time-based DD has no spatial blocks while its spatial hopping is on).

       A rank boundary is cut if every hop across it is dropped by the
       decomposition.  The red-black DD only hops within a block
       (no_block_hopping, which the solvers request), so a rank boundary is cut
       if a block border falls on it, i.e. if the block size divides the local
       extent.  The time-based DD only hops within an active region, so its rank
       boundary in time is cut if one of the two time slices that meet there is
       inactive (tested for every rank phase, see DDParam::time_slice_active);
       its spatial directions are not cut, since the solvers do not switch the
       spatial hopping off.  A 4D block mask keeps the hops within its regions
       (the block-local piece, see block_schwarz_dd), and a region is a set of
       blocks rather than a block: the hops between two blocks of one region are
       kept, so a rank boundary inside a region is not cut, and the test of
       whether the boundaries that fall on a region border are cut needs the
       labels of the two blocks that meet there (until that is worked out, a mask
       solve uses the global reductions, which are correct either way).

       @param[in] field A field of the solve (of the level the solver acts on)
       @return true if the reductions of the solve can be rank-local
     */
    bool local_reduction(const ColorSpinorField &field) const;
  };

  /**
     @brief Return the time-based DDParam used by the block-Schwarz solvers.

     The time direction is split into the active/frozen pattern described by
     DDTime: the active even and odd regions are block_dim[DD_TIME_DIM] slices
     wide, the frozen regions separating them are time_frozen_width slices wide,
     and the pattern starts at the global time time_offset, i.e. the pattern is
     [ even T0 ][ frozen T1 ][ odd T0 ][ frozen T1 ] with period 2*(T0 + T1),
     where T0 = block_dim[DD_TIME_DIM] and T1 = time_frozen_width.  The fields
     only carry data in the active time regions while the frozen slices hold zero
     (they are zeroed by the operator / projectDD).

     @a regions selects the case of the decomposition (see DDTimeCase), i.e.
     which of the regions of the pattern are active:

       - even_odd (0): the even and the odd regions, separated by the (inactive)
         frozen regions.  This is the block-diagonal selection the Schwarz cycles
         use: the two regions are independent (nothing hops between them), so N
         even and odd regions each give 2*N independent subsystems.
       - even (1) / odd (2): only one of the two regions.
       - omega0 (3) / omega1 (4): one of the active regions together with the
         frozen regions on either side of it (arXiv:1609.02419).  The two omega
         domains overlap on the frozen regions, so they are a decomposition for
         additive (overlapping) Schwarz: multiplicative Schwarz needs the
         disjoint even_odd (or even and odd) selection.  Note that the omega cases
         only differ from even/odd when time_frozen_width is positive.

     The numbers are the ones QudaInvertParam::schwarz_blocks takes (see
     SolverParam::schwarz_blocks), so the solvers pass their value through
     unchanged.  The frozen width and the pattern offset default to zero: the
     legacy decomposition the solvers derive from their block sizes has no member
     for them, so they have to be requested through the interface
     (QudaInvertParam::dd, see SolverParam::dd and time_schwarz_dd).  Without such
     a request the frozen regions of the solver-side decompositions are empty.

     @param[in] block_dim Block size per direction: block_dim[DD_TIME_DIM] is the
                          time block size, i.e. the active width T0 (which must be
                          positive, see DDParam::check), and all the spatial
                          entries must be zero
     @param[in] regions Which regions of the pattern are active: one of the
                        DDTimeCase values (0 = even and odd, 1 = even, 2 = odd,
                        3 = omega0, 4 = omega1)
     @param[in] time_frozen_width Width T1 of the frozen regions (default 0)
     @param[in] time_offset Global time the pattern starts at (default 0)
     @return DDParam of the time-based DD with the requested region selection
   */
  inline DDParam time_schwarz_dd_param(const int block_dim[QUDA_MAX_DIM], int regions, int time_frozen_width = 0,
                                      int time_offset = 0)
  {
    DDParam dd;
    for (int i = 0; i < QUDA_MAX_DIM; i++) dd.block_dim[i] = block_dim[i];

    if (dd.block_dim[DD_TIME_DIM] <= 0)
      errorQuda("Time-based DD needs a positive time block size, i.e. a positive time entry (block_dim[%d] = %d) (a "
                "block size is <x y z t> and the time entry selects the time-based decomposition, e.g. "
                "--dd-schwarz-block 0 0 0 4)",
                DD_TIME_DIM, dd.block_dim[DD_TIME_DIM]);
    for (int i = 0; i < QUDA_MAX_DIM; i++) {
      if (i != DD_TIME_DIM && dd.block_dim[i] > 0)
        errorQuda("Time-based DD cannot be combined with spatial blocks (block_dim[%d] = %d); a positive time entry "
                  "selects the time-based decomposition, so the red-black block DD needs a zero time entry instead, "
                  "e.g. --dd-schwarz-block 4 4 4 0 (or an explicit --dd-schwarz-type red-black)",
                  i, dd.block_dim[i]);
    }
    if (regions < static_cast<int>(DDTimeCase::even_odd) || regions > static_cast<int>(DDTimeCase::omega1))
      errorQuda("Invalid time region selection %d (must be 0 (even+odd), 1 (even), 2 (odd), 3 (omega0) or 4 (omega1))",
                regions);

    // the case is the region selector of the time-based DD (see DDTimeCase): it
    // also selects the variant, since only the even-odd pattern has a region
    // selection (the basic one has all its slices active and no frozen region)
    dd.set_time_case(static_cast<DDTimeCase>(regions));
    dd.time_frozen_width = time_frozen_width;
    dd.time_offset = time_offset;

    return dd;
  }

  /**
     @brief The time-based decomposition a block-Schwarz cycle acts on: the one the
     user requested through the interface (QudaInvertParam::dd, see
     SolverParam::dd) if there is one, otherwise the legacy one built from the time
     block size (time_schwarz_dd_param).

     A decomposition of the interface is taken as it is, i.e. with its pattern (the
     frozen width and the offset included) and its flags, since all of these define
     the decomposition the operator acts on (see DDParam::match).  Only the region
     selection has to be the one of the cycle: it is the selection the
     decomposition carries (the constructor derives SolverParam::schwarz_blocks
     from it) or, for the multiplicative cycles, the disjoint selection they
     alternate between.  Since the case is part of a decomposition of the
     interface, it is only overridden where the cycle needs it, i.e. for the
     even-odd variant (the basic variant has every slice active, see DDTimeCase).

     @param[in] regions Which regions of the pattern the cycle inverts (see
                        DDTimeCase)
     @return The DDParam of the decomposition the cycle acts on
  */
  inline DDParam SolverParam::time_schwarz_dd(DDTimeCase regions) const
  {
    if (dd.type == QUDA_DD_NO) return time_schwarz_dd_param(schwarz_block, static_cast<int>(regions));
    if (dd.type != QUDA_DD_TIME_BASIC && dd.type != QUDA_DD_TIME_EVEN_ODD)
      errorQuda("The domain decomposition the interface requests is not time-based (type %d)", static_cast<int>(dd.type));

    DDParam out = dd;
    if (out.type == QUDA_DD_TIME_EVEN_ODD && out.time_case != regions) out.set_time_case(regions);
    return out;
  }

  class Solver {

  protected:
    const DiracMatrix &mat;
    const DiracMatrix &matSloppy;
    const DiracMatrix &matPrecon;
    const DiracMatrix &matEig;

    SolverParam &param;
    int node_parity = 0;
    EigenSolver *eig_solve = nullptr; /** Eigensolver object. */
    bool deflate_init = false;        /** If true, the deflation space has been computed. */
    bool deflate_compute = false;     /** If true, instruct the solver to create a deflation space. */
    bool recompute_evals
      = false; /** If true, instruct the solver to recompute evals from an existing deflation space. */
    std::vector<ColorSpinorField> evecs = {}; /** Holds the eigenvectors. */
    std::vector<complex_t> evals = {};        /** Holds the eigenvalues. */

    bool mixed() { return param.precision != param.precision_sloppy; }

    /**
       @brief Check the support of each source field, and return true
       if all fields in the set have zero support.  If we are doing
       null-space finding, this function always returns false.  If a
       given source vector does have zero support, then we set the
       matching solution vector to match.
       @param[in] x Solution vector set
       @param[in] b Source vector set
       @param[in] b2 Vector of norms
       @return boolean if all vectors have zero support
    */
    bool is_zero_src(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b, cvector<real_t> &b2);

  public:
    Solver(const DiracMatrix &mat, const DiracMatrix &matSloppy, const DiracMatrix &matPrecon,
           const DiracMatrix &matEig, SolverParam &param);
    virtual ~Solver();

    /**
       @brief Naive loop over RHS, for solvers that are not yet multi-RHS aware
     */
    virtual void operator()(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) = 0;

    virtual void blocksolve(ColorSpinorField &out, ColorSpinorField &in);

    /**
       @return Return the residual vector from the prior solve
    */
    virtual cvector_ref<const ColorSpinorField> get_residual()
    {
      errorQuda("Not implemented");
      return cvector_ref<const ColorSpinorField>();
    }

    /**
      @brief a virtual method that performs the necessary training/preparation at the beginning of a solve.
        The default here is a no-op.
      @param Solver the solver to be used to collect the null space vectors.
      @param ColorSpinorField the vector used to perform the training.
     */
    virtual void train_param(Solver &, const ColorSpinorField &)
    {
      // Do nothing
    }

    /**
      @brief a virtual method that performs the inversion and collect some vectors.
        The default here is a no-op and should not be called.
     */
    virtual void solve_and_collect(cvector_ref<ColorSpinorField> &, cvector_ref<const ColorSpinorField> &,
                                   cvector_ref<ColorSpinorField> &, int, real_t)
    {
      errorQuda("Not implemented.");
    }

    void set_tol(real_t tol) { param.tol = tol; }
    void set_maxiter(int maxiter) { param.maxiter = maxiter; }

    const DiracMatrix &M() { return mat; }
    const DiracMatrix &Msloppy() { return matSloppy; }
    const DiracMatrix &Mprecon() { return matPrecon; }
    const DiracMatrix &Meig() { return matEig; }

    /**
       @return Whether the solver is only for Hermitian systems
     */
    virtual bool hermitian() const = 0;

    /**
       @return The inverter type
     */
    virtual QudaInverterType getInverterType() const = 0;

    /**
       @brief Generic solver setup and parameter checking
       @param[in] x Solution vector
       @param[in] b Source vector
     */
    void create(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b);

    /**
       @brief Solver factory
    */
    static Solver *create(SolverParam &param, const DiracMatrix &mat, const DiracMatrix &matSloppy,
                          const DiracMatrix &matPrecon, const DiracMatrix &matEig);

    /**
      @brief Create a preconditioning solver given the operators and parameters.
        Currently only a few solvers are instantiated, and only the MADWF accelerator is currently supported.
      @param[in] mat the "fine" matrix, generally outer matPrecon
      @param[in] matSloppy the "sloppy" matrix, generally outer matPrecon
      @param[in] matPrecon the preconditioner
      @param[in] matEig the eigen-space operator that is to be used to construct the solver
      @param[in] param the outer solver param
      @param[in] Kparam the inner solver param
      @return the created preconditioning solver, decorated by std::shared_ptr
    */
    std::shared_ptr<Solver> createPreconditioner(const DiracMatrix &mat, const DiracMatrix &matSloppy,
                                                 const DiracMatrix &matPrecon, const DiracMatrix &matEig,
                                                 SolverParam &param, SolverParam &Kparam);

    /**
     * @brief Set parameters for the inner solver
     * @param inner[out] Parameters for the preconditioner solver
     * @param outer[in] Parameters from the outer solver
     */
    virtual void fillInnerSolverParam(SolverParam &inner, const SolverParam &outer);

    /**
     * @brief Extract parameters determined while running the preconditioned solve
     * @param outer[out] Parameters for outer solver which also maintains preconditioned solver info
     * @param inner[in] Parameters from the preconditioned solver
     */
    virtual void extractInnerSolverParam(SolverParam &outer, const SolverParam &inner);

    /**
      @brief Wrap an external, existing, unmanaged preconditioner in a custom `std::shared_ptr` that
        doesn't deallocate when it falls out of scope. This is a temporary WAR for how MG solvers
        are managed and should be removed when they themselves are passed around via shared_ptr or
        potentially directly by reference.
        @param[in] K the externally allocated preconditioner
        @return the external preconditioner wrapped in a non-deallocating std::shared_ptr
     */
    std::shared_ptr<Solver> wrapExternalPreconditioner(const Solver &K);

    /**
       @brief Set the solver L2 stopping condition
       @param[in] Desired solver tolerance
       @param[in] b2 L2 norm squared of the source vector
       @param[in] residual_type The type of residual we want to solve for
       @return L2 stopping condition
    */
    static vector<real_t> stopping(real_t tol, cvector<real_t> &b2, QudaResidualType residual_type);

    static inline real_t stopping(real_t tol, real_t b2, QudaResidualType residual_type)
    {
      return stopping(tol, cvector<real_t>(b2), residual_type)[0];
    }

    /**
       @brief Test for solver convergence
       @param[in] r2 L2 norm squared of the residual
       @param[in] hq2 Heavy quark residual
       @param[in] r2_tol Solver L2 tolerance
       @param[in] hq_tol Solver heavy-quark tolerance
       @return Whether converged
     */
    bool convergence(cvector<real_t> &r2, cvector<real_t> &hq2, cvector<real_t> &r2_tol, cvector<real_t> &hq_tol);

    /**
       @brief Test for HQ solver convergence -- ignore L2 residual
       @param[in] r2 L2 norm squared of the residual
       @param[in] hq2 Heavy quark residual
       @param[in] r2_tol Solver L2 tolerance
       @param[in[ hq_tol Solver heavy-quark tolerance
       @return Whether converged
     */
    bool convergenceHQ(cvector<real_t> &hq2, cvector<real_t> &hq_tol);

    /**
       @brief Test for L2 solver convergence -- ignore HQ residual
       @param[in] r2 L2 norm squared of the residual
       @param[in] hq2 Heavy quark residual
       @param[in] r2_tol Solver L2 tolerance
       @param[in] hq_tol Solver heavy-quark tolerance
     */
    bool convergenceL2(cvector<real_t> &r2, cvector<real_t> &r2_tol);

    /**
       @brief Prints out the running statistics of the solver
       (requires a verbosity of QUDA_VERBOSE)
       @param[in] name Name of solver that called this
       @param[in] k iteration count
       @param[in] r2 L2 norm squared of the residual
       @param[in] hq2 Heavy quark residual
     */
    void PrintStats(const char *name, int k, cvector<real_t> &r2, cvector<real_t> &b2, cvector<real_t> &hq2 = {});

    /**
       @brief Prints out the summary of the solver convergence
       (requires a verbosity of QUDA_SUMMARIZE).  Assumes
       SolverParam.true_res and SolverParam.true_res_hq has been set
       @param[in] name Name of solver that called this
       @param[in] k iteration count
       @param[in] r2 L2 norm squared of the residual
       @param[in] hq2 Heavy quark residual
       @param[in] r2_tol Solver L2 tolerance
       @param[in] hq_tol Solver heavy-quark tolerance
    */
    void PrintSummary(const char *name, int k, cvector<real_t> &r2, cvector<real_t> &b2, cvector<real_t> &r2_tol,
                      cvector<real_t> &hq_tol = {});

    /**
       @brief Returns the epsilon tolerance for a given precision, by default returns
       the solver precision.
       @param[in] prec Input precision, default value is solver precision
    */
    double precisionEpsilon(QudaPrecision prec = QUDA_INVALID_PRECISION) const;

    /**
       @brief Constructs the deflation space and eigensolver
       @param[in] meta A sample ColorSpinorField with which to instantiate
       the eigensolver
       @param[in] mat The operator to eigensolve
       @param[in] Whether to compute the SVD
    */
    void constructDeflationSpace(const ColorSpinorField &meta, const DiracMatrix &mat);

    /**
       @brief Destroy the allocated deflation space
    */
    void destroyDeflationSpace();

    /**
       @brief Extends the deflation space to twice its size for SVD deflation
    */
    void extendSVDDeflationSpace();

    /**
       @brief Injects a deflation space into the solver from the
       vector argument.  Note the input space is reduced to zero size as a
       result of calling this function, with responsibility for the
       space transferred to the solver.
       @param[in,out] defl_space the deflation space we wish to
       transfer to the solver.
    */
    void injectDeflationSpace(std::vector<ColorSpinorField> &defl_space);

    /**
       @brief Extracts the deflation space from the solver to the
       vector argument.  Note the solver deflation space is reduced to
       zero size as a result of calling this function, with
       responsibility for the space transferred to the argument.
       @param[in,out] defl_space the extracted deflation space.  On
       input, this vector should have zero size.
    */
    void extractDeflationSpace(std::vector<ColorSpinorField> &defl_space);

    /**
       @brief Returns the size of deflation space
    */
    int deflationSpaceSize() const { return (int)evecs.size(); };

    /**
       @brief Sets the deflation compute boolean
       @param[in] flag Set to this boolean value
    */
    void setDeflateCompute(bool flag) { deflate_compute = flag; };

    /**
       @brief Sets the recompute evals boolean
       @param[in] flag Set to this boolean value
    */
    void setRecomputeEvals(bool flag) { recompute_evals = flag; };

    /**
       @brief Compute power iterations on a Dirac matrix
       @param[in] diracm Dirac matrix used for power iterations
       @param[in] start Starting rhs for power iterations; value preserved unless it aliases tempvec1 or tempvec2
       @param[in,out] tempvec1 Temporary vector used for power iterations
       @param[in,out] tempvec2 Temporary vector used for power iterations
       @param[in] niter Total number of power iteration iterations
       @param[in] normalize_freq Frequency with which intermediate vector gets normalized
       @param[in] args Parameter pack of ColorSpinorFields used as temporary passed to Dirac
       @return Norm of final power iteration result
    */
    template <typename... Args>
    static real_t performPowerIterations(const DiracMatrix &diracm, const ColorSpinorField &start,
                                         ColorSpinorField &tempvec1, ColorSpinorField &tempvec2, int niter,
                                         int normalize_freq, Args &&...args);

    /**
       @brief Generate a Krylov space in a given basis
       @param[in] diracm Dirac matrix used to generate the Krylov space
       @param[out] Ap dirac matrix times the Krylov basis vector sets
       @param[in,out] p Krylov basis vector sets; assumes p[0] is in place
       @param[in] n_krylov Size of krylov space
       @param[in] basis Basis type
       @param[in] m_map Slope mapping for Chebyshev basis; ignored for power basis
       @param[in] b_map Intercept mapping for Chebyshev basis; ignored for power basis
       @param[in] args Parameter pack of ColorSpinorFields used as temporary passed to Dirac
    */
    template <typename... Args>
    static void computeCAKrylovSpace(const DiracMatrix &diracm, std::vector<std::vector<ColorSpinorField>> &Ap,
                                     std::vector<std::vector<ColorSpinorField>> &p, int n_krylov, QudaCABasis basis,
                                     real_t m_map, real_t b_map, Args &&...args);

    // FIXME delete this variant once CA-CG is MRHS aware
    template <typename... Args>
    void computeCAKrylovSpace(const DiracMatrix &diracm, std::vector<ColorSpinorField> &Ap,
                              std::vector<ColorSpinorField> &p, int n_krylov, QudaCABasis basis, real_t m_map,
                              real_t b_map, Args &&...args)
    {
      std::vector<std::vector<ColorSpinorField>> p2(p.size());
      for (auto i = 0u; i < p.size(); i++) {
        p2[i].resize(1);
        p2[i][0] = std::move(p[i]);
      }
      std::vector<std::vector<ColorSpinorField>> Ap2(Ap.size());
      for (auto i = 0u; i < Ap.size(); i++) {
        Ap2[i].resize(1);
        Ap2[i][0] = std::move(Ap[i]);
      }

      computeCAKrylovSpace(diracm, Ap2, p2, n_krylov, basis, m_map, b_map, args...);

      for (auto i = 0u; i < p.size(); i++) p[i] = std::move(p2[i][0]);
      for (auto i = 0u; i < Ap.size(); i++) Ap[i] = std::move(Ap2[i][0]);
    }
  };

  /**
     @brief  Conjugate-Gradient Solver.
   */
  class CG : public Solver {

  private:
    std::vector<ColorSpinorField> y;
    std::vector<ColorSpinorField> r;
    std::vector<ColorSpinorField> rnew;
    std::vector<ColorSpinorField> p;
    std::vector<ColorSpinorField> Ap;
    std::vector<ColorSpinorField> r_sloppy;
    std::vector<ColorSpinorField> x_sloppy;
    bool init = false;

    /**
       @brief Initiate the fields needed by the solver
       @param[in] x Solution vector
       @param[in] b Source vector
    */
    void create(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b);

  public:
    CG(const DiracMatrix &mat, const DiracMatrix &matSloppy, const DiracMatrix &matPrecon, const DiracMatrix &matEig,
       SolverParam &param);
    virtual ~CG();

    /**
     * @brief Run CG.
     * @param out Solution vector.
     * @param in Right-hand side.
     */
    void operator()(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) override
    {
      std::vector<ColorSpinorField> tmp(in.size());
      operator()(out, in, tmp, vector<real_t>(in.size(), 0.0));
    }

    /**
     * @brief Solve re-using an initial Krylov space defined by an initial r2_old_init and search direction p_init.
     * @details This can be used when continuing a CG, e.g. as refinement step after a multi-shift solve.
     * @param out Solution-vector.
     * @param in Right-hand side.
     * @param p_init Initial-search direction.
     * @param r2_old_init [description]
     */
    void operator()(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                    cvector_ref<const ColorSpinorField> &p_init, cvector<real_t> &r2_old_init);

    void blocksolve(ColorSpinorField &out, ColorSpinorField &in) override;

    /**
       @return Return the residual vector from the prior solve
    */
    cvector_ref<const ColorSpinorField> get_residual() override;

    virtual bool hermitian() const override { return true; } /** CG is only for Hermitian systems */

    virtual QudaInverterType getInverterType() const override { return QUDA_CG_INVERTER; }

  protected:
    /**
     * @brief Separate codepath for performing a "simpler" CG solve when a heavy quark residual is requested.
     * @param out Solution-vector.
     * @param in Right-hand side.
     */
    void hqsolve(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in);
  };

  class CGNE : public Solver
  {

    DiracMMdag mmdag;
    DiracMMdag mmdagSloppy;
    DiracMMdag mmdagPrecon;
    DiracMMdag mmdagEig;
    std::unique_ptr<Solver> cg;
    std::vector<ColorSpinorField> xe;
    std::vector<ColorSpinorField> ye;
    bool init = false;

    /**
       @brief Initiate the fields needed by the solver
       @param[in] x Solution vector
       @param[in] b Source vector
    */
    void create(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b);

  public:
    CGNE(const DiracMatrix &mat, const DiracMatrix &matSloppy, const DiracMatrix &matPrecon, const DiracMatrix &matEig,
         SolverParam &param);

    void operator()(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) override;

    /**
       @return Return the residual vector from the prior solve
    */
    cvector_ref<const ColorSpinorField> get_residual() override;

    virtual bool hermitian() const final { return false; } /** CGNE is for any system */

    virtual QudaInverterType getInverterType() const final { return QUDA_CGNE_INVERTER; }
  };

  class CGNR : public Solver
  {

    DiracMdagM mdagm;
    DiracMdagM mdagmSloppy;
    DiracMdagM mdagmPrecon;
    DiracMdagM mdagmEig;
    std::unique_ptr<Solver> cg;
    std::vector<ColorSpinorField> br;
    bool init = false;

    /**
       @brief Initiate the fields needed by the solver
       @param[in] x Solution vector
       @param[in] b Source vector
    */
    void create(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b);

  public:
    CGNR(const DiracMatrix &mat, const DiracMatrix &matSloppy, const DiracMatrix &matPrecon, const DiracMatrix &matEig,
         SolverParam &param);

    void operator()(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) override;

    /**
       @return Return the residual vector from the prior solve
    */
    cvector_ref<const ColorSpinorField> get_residual() override;

    virtual bool hermitian() const final { return false; } /** CGNR is for any system */

    virtual QudaInverterType getInverterType() const final { return QUDA_CGNR_INVERTER; }
  };

  class CG3 : public Solver
  {

  private:
    std::vector<ColorSpinorField> y;
    std::vector<ColorSpinorField> r;
    std::vector<ColorSpinorField> tmp;
    std::vector<ColorSpinorField> ArS;
    std::vector<ColorSpinorField> rS;
    std::vector<ColorSpinorField> xS;
    std::vector<ColorSpinorField> xS_old;
    std::vector<ColorSpinorField> rS_old;
    bool init = false;

    /**
       @brief Initiate the fields needed by the solver
       @param[in] x Solution vector
       @param[in] b Source vector
    */
    void create(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b);

  public:
    CG3(const DiracMatrix &mat, const DiracMatrix &matSloppy, const DiracMatrix &matPrecon, SolverParam &param);

    void operator()(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) override;

    /**
       @return Return the residual vector from the prior solve
    */
    cvector_ref<const ColorSpinorField> get_residual() override;

    virtual bool hermitian() const override { return true; } /** CG is only for Hermitian systems */

    virtual QudaInverterType getInverterType() const override { return QUDA_CG3_INVERTER; }
  };

  class PCG : public Solver
  {
    std::shared_ptr<Solver> K;
    SolverParam Kparam; // parameters for preconditioner solve

    std::vector<ColorSpinorField> r;
    std::vector<ColorSpinorField> y;
    std::vector<ColorSpinorField> Ap;
    std::vector<ColorSpinorField> x_sloppy;
    std::vector<ColorSpinorField> r_sloppy;
    std::vector<ColorSpinorField> minvr_sloppy;
    std::vector<ColorSpinorField> minvr_pre;
    std::vector<ColorSpinorField> r_pre;
    int Np; /** the size of the accumulator pipeline */

    bool init = false;

    /**
       @brief Allocate persistent fields and parameter checking
       @param[in] x Solution vector
       @param[in] b Source vector
     */
    void create(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b);

  public:
    PCG(const DiracMatrix &mat, const DiracMatrix &matSloppy, const DiracMatrix &matPrecon, const DiracMatrix &matEig,
        SolverParam &param);

    /**
     * @brief Preconditioned CG supporting a pre-existing preconditioner K.
     * @param mat mat Fine (outer) Dirac matrix
     * @param K Preconditioner
     * @param matSloppy Sloppy precision Dirac matrix
     * @param matPrecon Preconditioner precision Dirac matrix
     * @param matEig Deflation precision Dirac matrix
     * @param param Solver parameters
     */
    PCG(const DiracMatrix &mat, Solver &K, const DiracMatrix &matSloppy, const DiracMatrix &matoPrecon,
        const DiracMatrix &matEig, SolverParam &param);

    virtual ~PCG();

    void operator()(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) override
    {
      solve_and_collect(out, in, {}, 0, 0);
    }

    /**
       @brief a virtual method that performs the inversion and collect the r vectors in PCG.
       @param out the output vector
       @param in the input vector
       @param v_r the series of vectors that is to be collected
       @param collect_miniter minimal iteration start from which the r vectors are to be collected
       @param collect_tol maxiter tolerance start from which the r vectors are to be collected
    */
    virtual void solve_and_collect(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                   cvector_ref<ColorSpinorField> &v_r, int collect_miniter, real_t collect_tol) override;

    virtual bool hermitian() const override { return true; } /** PCG is only Hermitian system */

    virtual QudaInverterType getInverterType() const final { return QUDA_PCG_INVERTER; }
  };

  class BiCGstab : public Solver {

  private:
    const DiracMdagM matMdagM; // used by the eigensolver

    std::vector<ColorSpinorField> y;        // Full precision solution accumulator
    std::vector<ColorSpinorField> r;        // Full precision residual vector
    std::vector<ColorSpinorField> p;        // Sloppy precision search direction
    std::vector<ColorSpinorField> v;        // Sloppy precision A * p
    std::vector<ColorSpinorField> t;        // Sloppy precision vector used for minres step
    std::vector<ColorSpinorField> r0;       // Bi-orthogonalization vector
    std::vector<ColorSpinorField> r_sloppy; // Slopy precision residual vector
    std::vector<ColorSpinorField> x_sloppy; // Sloppy solution accumulator vector
    bool init = false;

    /**
       @brief Initiate the fields needed by the solver
       @param[in] x Solution vector
       @param[in] b Source vector
    */
    void create(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b);

  public:
    BiCGstab(const DiracMatrix &mat, const DiracMatrix &matSloppy, const DiracMatrix &matPrecon,
             const DiracMatrix &matEig, SolverParam &param);
    virtual ~BiCGstab();

    void operator()(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) override;

    /**
       @return Return the residual vector from the prior solve
    */
    cvector_ref<const ColorSpinorField> get_residual() override;

    virtual bool hermitian() const override { return false; } /** BiCGStab is for any linear system */

    virtual QudaInverterType getInverterType() const final { return QUDA_BICGSTAB_INVERTER; }
  };

  /**
   * @brief Optimized version of the BiCGstabL solver described in
   * https://etna.math.kent.edu/vol.1.1993/pp11-32.dir/pp11-32.pdf
   */
  class BiCGstabL : public Solver {

    const DiracMdagM matMdagM; // used by the eigensolver

    /**
       The size of the Krylov space that BiCGstabL uses.
     */
    int n_krylov; // in the language of BiCGstabL, this is L.
    int pipeline; // pipelining factor for legacyGramSchmidt

    // Various coefficients and params needed on each iteration.
    vector<complex_t> rho0, rho1, alpha, omega, beta; // Various coefficients for the BiCG part of BiCGstab-L.
    vector<vector<complex_t>> gamma, gamma_prime,
      gamma_prime_prime; // Parameters for MR part of BiCGstab-L. (L+1) length.
    vector<vector<complex_t>>
      tau; // Parameters for MR part of BiCGstab-L. Tech. modified Gram-Schmidt coeffs. (L+1)x(L+1) length.
    vector<vector<real_t>>
      sigma; // Parameters for MR part of BiCGstab-L. Tech. the normalization part of Gram-Scmidt. (L+1) length.

    std::vector<ColorSpinorField> r_full; //! Full precision residual.
    std::vector<ColorSpinorField> y;      //! Full precision temporary.

    // sloppy precision fields
    std::vector<ColorSpinorField> temp;           //! Sloppy temporary vector.
    std::vector<std::vector<ColorSpinorField>> r; // Current residual + intermediate residual values, along the MR.
    std::vector<std::vector<ColorSpinorField>> u; // Search directions.

    std::vector<ColorSpinorField> x_sloppy; //! Sloppy solution vector.
    std::vector<ColorSpinorField> r0;       //! Shadow residual, in BiCG language.

    /**
       @brief Allocate persistent fields and parameter checking
       @param[in] x Solution vector set
       @param[in] b Source vector set
     */
    void create(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b);

    /**
       @brief Internal routine for reliable updates. Made to not conflict with BiCGstab's implementation.
     */
    int reliable(real_t &rNorm, real_t &maxrx, real_t &maxrr, const real_t &r2, const real_t &delta);

    /**
     * @brief Internal routine for performing the MR part of BiCGstab-L
     *
     * @param[in,out] x_sloppy sloppy accumulator for x
     * @param[in,out] u search directions
     * @param[in,out] residual vectors
     * @param[in] fixed_iteration whether or not this is for a fixed iteration solver
     * @param[in] src_idx which src we are presently working on
     */
    void computeMR(ColorSpinorField &x_sloppy, cvector_ref<ColorSpinorField> &u, cvector_ref<ColorSpinorField> &r,
                   bool fixed_iteration, int src_idx);

    /**
       Legacy routines that encapsulate the original pipelined Gram-Schmit.
       In theory these should be a bit more numerically stable than the
       fully fused version in computeMR, but in practice that seems to be
       lost in the noise, and the fused nature of computeMR wins in terms of
       time to solution.
     */

    /**
     * @brief Internal routine that comptues the "tau" matrix as described in
     *        the original BiCGstab-L paper, supporting pipelining
     *
     * @param[in] begin begin offset for pipelining
     * @param[in] size length of pipelining
     * @param[in] j row of tau being computed
     * @param[in] src_idx which src we are presently working on
     */
    void computeTau(int begin, int size, int j, cvector_ref<ColorSpinorField> &r, int src_idx);

    /**
     * @brief Internal routine that updates R as described in
     *        the original BiCGstab-L paper, supporting pipelining.
     *
     * @param[in] begin begin offset for pipelining
     * @param[in] size length of pipelining
     * @param[in] j row of tau being computed
     * @param[in,out] r Residual vector set
     * @param[in] src_idx which src we are presently working on
     */
    void updateR(int begin, int size, int j, cvector_ref<ColorSpinorField> &r, int src_idx);

    /**
     * @brief Internal legacy routine for performing the MR part of BiCGstab-L
     *        which more closely matches the paper
     *
     * @param[in,out] x_sloppy sloppy accumulator for x
     * @param[in,out] u Direction vector set
     * @param[in,out] r Residual vector set
     * @param[in] src_idx which src we are presently working on
     */
    void legacyComputeMR(ColorSpinorField &x_sloppy, cvector_ref<ColorSpinorField> &u, cvector_ref<ColorSpinorField> &r,
                         int src_idx);

    /**
       Solver uses lazy allocation: this flag determines whether we have allocated or not.
     */
    bool init = false;

    std::string solver_name; // holds BiCGstab-l, where 'l' literally equals n_krylov.

  public:
    BiCGstabL(const DiracMatrix &mat, const DiracMatrix &matSloppy, const DiracMatrix &matEig, SolverParam &param);
    virtual ~BiCGstabL();

    void operator()(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) override;

    virtual bool hermitian() const override { return false; } /** BiCGStab is for any linear system */

    virtual QudaInverterType getInverterType() const final { return QUDA_BICGSTABL_INVERTER; }
  };

  class GCR : public Solver {

  private:
    const DiracMdagM matMdagM; // used by the eigensolver

    std::shared_ptr<Solver> K;
    SolverParam Kparam; // parameters for preconditioner solve

    /**
       The size of the Krylov space that GCR uses
     */
    int n_krylov;

    std::vector<std::vector<complex_t>> alpha;
    std::vector<std::vector<complex_t>> beta;
    std::vector<std::vector<real_t>> gamma;

    /**
       Solver uses lazy allocation: this flag to determine whether we have allocated.
     */
    bool init = false;

    std::vector<ColorSpinorField> r;        //! residual vector
    std::vector<ColorSpinorField> r_sloppy; //! sloppy residual vector

    int k_break = 0;                               //! track when the solver converged
    std::vector<std::vector<ColorSpinorField>> p;  // GCR direction vectors
    std::vector<std::vector<ColorSpinorField>> Ap; // mat * direction vectors

    void computeBeta(std::vector<complex_t> &beta, cvector_ref<ColorSpinorField> &Ap, int i, int N, int k);
    void updateAp(std::vector<complex_t> &beta, cvector_ref<ColorSpinorField> &Ap, int begin, int size, int k);
    void orthoDir(std::vector<complex_t> &beta, cvector_ref<ColorSpinorField> &Ap, int k, int pipeline);
    void backSubs(const std::vector<complex_t> &alpha, const std::vector<complex_t> &beta,
                  const std::vector<real_t> &gamma, std::vector<complex_t> &delta, int n);
    void updateSolution(ColorSpinorField &x, const std::vector<complex_t> &alpha, const std::vector<complex_t> &beta,
                        std::vector<real_t> &gamma, int k, cvector_ref<ColorSpinorField> &p);

    /**
       @brief Initiate the fields needed by the solver
       @param[in] x Solution vector set
       @param[in] b Source vector set
    */
    void create(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b);

  public:
    GCR(const DiracMatrix &mat, const DiracMatrix &matSloppy, const DiracMatrix &matPrecon, const DiracMatrix &matEig,
        SolverParam &param);

    /**
       @param K Preconditioner
    */
    GCR(const DiracMatrix &mat, Solver &K, const DiracMatrix &matSloppy, const DiracMatrix &matPrecon,
        const DiracMatrix &matEig, SolverParam &param);
    virtual ~GCR();

    void operator()(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) override;

    /**
       @return Return the residual vector from the prior solve
    */
    cvector_ref<const ColorSpinorField> get_residual() override;

    virtual bool hermitian() const override { return false; } /** GCR is for any linear system */

    virtual QudaInverterType getInverterType() const final { return QUDA_GCR_INVERTER; }
  };

  class MR : public Solver {

  private:
    std::vector<ColorSpinorField> r;
    std::vector<ColorSpinorField> r_sloppy;
    std::vector<ColorSpinorField> Ar;
    std::vector<ColorSpinorField> x_sloppy;
    bool init = false;

    /**
       @brief Allocate persistent fields and parameter checking
       @param[in] x Solution vector
       @param[in] b Source vector
     */
    void create(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b);

  public:
    MR(const DiracMatrix &mat, const DiracMatrix &matSloppy, SolverParam &param);

    void operator()(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) override;

    /**
       @return Return the residual vector from the prior solve
    */
    cvector_ref<const ColorSpinorField> get_residual() override;

    virtual bool hermitian() const override { return false; } /** MR is for any linear system */

    virtual QudaInverterType getInverterType() const final { return QUDA_MR_INVERTER; }
  };

  /**
     @brief Communication-avoiding CG solver.  This solver does
     un-preconditioned CG, running in steps of n_krylov, build up a
     polynomial in the linear operator of length n_krylov, and then
     performs a steepest descent minimization on the resulting basis
     vectors.  For now only implemented using the power basis so is
     only useful as a preconditioner.
   */
  class CACG : public Solver {

  protected:
    bool init = false;

    bool lambda_init;
    QudaCABasis basis;

    std::vector<std::vector<real_t>> Q_AQandg; // Fused inner product matrix
    std::vector<std::vector<real_t>> Q_AS;     // inner product matrix
    std::vector<std::vector<real_t>> alpha;    // QAQ^{-1} g
    std::vector<std::vector<real_t>> beta;     // QAQ^{-1} QpolyS

    std::vector<ColorSpinorField> r;

    std::vector<std::vector<ColorSpinorField>> S;    // residual vectors
    std::vector<std::vector<ColorSpinorField>> AS;   // mat * residual vectors. Can be replaced by a single temporary.
    std::vector<std::vector<ColorSpinorField>> Q;    // CG direction vectors
    std::vector<std::vector<ColorSpinorField>> Qtmp; // CG direction vectors for pointer swap
    std::vector<std::vector<ColorSpinorField>> AQ;   // mat * CG direction vectors.
                                                     // it's possible to avoid carrying these
                                                     // around, but there's a stability penalty,
                                                     // and computing QAQ becomes a pain (though
                                                     // it does let you fuse the reductions...)

    /**
       @brief Initiate the fields needed by the solver
       @param[in] x Solution vector
       @param[in] b Source vector
    */
    void create(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b);

    /**
       @brief Compute the alpha coefficients
       @param[in] b batch number
    */
    void compute_alpha(int b);

    /**
       @brief Compute the beta coefficients
       @param[in] b batch number
    */
    void compute_beta(int b);

    /**
       @brief Check if it's time for a reliable update
    */
    int reliable(real_t &rNorm, real_t &maxrr, int &rUpdate, const real_t &r2, const real_t &delta);

  public:
    CACG(const DiracMatrix &mat, const DiracMatrix &matSloppy, const DiracMatrix &matPrecon, const DiracMatrix &matEig,
         SolverParam &param);
    virtual ~CACG();

    void operator()(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) override;

    /**
       @return Return the residual vector from the prior solve
    */
    cvector_ref<const ColorSpinorField> get_residual() override;

    virtual bool hermitian() const override { return true; } /** CG is only for Hermitian systems */

    virtual QudaInverterType getInverterType() const override { return QUDA_CA_CG_INVERTER; }
  };

  /**
     @brief Communication-avoiding GCR solver.  This solver does
     un-preconditioned GCR, first building up a polynomial in the
     linear operator of length n_krylov, and then performs a minimum
     residual extrapolation on the resulting basis vectors.  For use as
     a multigrid smoother with minimum global synchronization.
   */
  class CAGCR : public Solver {

  private:
    const DiracMdagM matMdagM; // used by the eigensolver
    bool init = false;

    bool lambda_init;  // whether or not lambda_max has been initialized
    QudaCABasis basis; // CA basis

    std::vector<std::vector<complex_t>> alpha; // Solution coefficient vectors

    std::vector<ColorSpinorField> r;

    std::vector<std::vector<ColorSpinorField>> p; // GCR direction vectors
    std::vector<std::vector<ColorSpinorField>> q; // mat * direction vectors

    /**
       @brief Initiate the fields needed by the solver
       @param[in] x Solution vector
       @param[in] b Source vector
    */
    void create(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b);

    /**
       @brief Solve the equation A p_k psi_k = q_k psi_k = b by minimizing the
       least square residual using Eigen's LDLT Cholesky for numerical stability
       @param[out] psi Array of coefficients
       @param[in] q Search direction vectors with the operator applied
       @param[in] b Source vector against which we are solving
    */
    void solve(std::vector<complex_t> &psi, cvector_ref<ColorSpinorField> &q, ColorSpinorField &b);

  public:
    CAGCR(const DiracMatrix &mat, const DiracMatrix &matSloppy, const DiracMatrix &matPrecon, const DiracMatrix &matEig,
          SolverParam &param);
    virtual ~CAGCR();

    void operator()(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) override;

    /**
       @return Return the residual vector from the prior solve
    */
    cvector_ref<const ColorSpinorField> get_residual() override;

    virtual bool hermitian() const override { return false; } /** GCR is for any linear system */

    virtual QudaInverterType getInverterType() const final { return QUDA_CA_GCR_INVERTER; }
  };

  // Steepest descent solver used as a preconditioner
  class SD : public Solver {
  private:
    std::vector<ColorSpinorField> Ar;
    std::vector<ColorSpinorField> r;
    bool init = false;

    /**
       @brief Initiate the fields needed by the solver
       @param[in] x Solution vector
       @param[in] b Source vector
    */
    void create(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b);

  public:
    SD(const DiracMatrix &mat, SolverParam &param);

    void operator()(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) override;

    /**
       @return Return the residual from the prior solve
     */
    cvector_ref<const ColorSpinorField> get_residual() override;

    virtual bool hermitian() const override { return false; } /** SD is for any linear system */

    virtual QudaInverterType getInverterType() const final { return QUDA_SD_INVERTER; }
  };

  class PreconditionedSolver : public Solver
  {
private:
    Solver *solver;
    const Dirac &dirac;
    const char *prefix;

public:
  PreconditionedSolver(Solver &solver, const Dirac &dirac, SolverParam &param, const char *prefix) :
    Solver(solver.M(), solver.Msloppy(), solver.Mprecon(), solver.Meig(), param),
    solver(&solver),
    dirac(dirac),
    prefix(prefix)
  {
  }

    virtual ~PreconditionedSolver() { delete solver; }

    void operator()(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b) override
    {
      if (x.size() != b.size()) errorQuda("Mismatched set sizes %lu != %lu", x.size(), b.size());
      pushOutputPrefix(prefix);

      QudaSolutionType solution_type = b.SiteSubset() == QUDA_FULL_SITE_SUBSET ? QUDA_MAT_SOLUTION : QUDA_MATPC_SOLUTION;

      std::vector<ColorSpinorField> out(b.size());
      std::vector<ColorSpinorField> in(b.size());

      if (dirac.hasSpecialMG()) {
        dirac.prepareSpecialMG(out, in, x, b, solution_type);
      } else {
        dirac.prepare(out, in, x, b, solution_type);
      }
      (*solver)(out, in);
      if (dirac.hasSpecialMG()) {
        dirac.reconstructSpecialMG(x, b, solution_type);
      } else {
        dirac.reconstruct(x, b, solution_type);
      }

      popOutputPrefix();
    }

    /**
     * @brief Return reference to the solver. Used when mass/mu
     *        rescaling an MG instance
     */
    Solver &ExposeSolver() const { return *solver; }

    virtual bool hermitian() const override { return solver->hermitian(); } /** Use the inner solver */

    virtual QudaInverterType getInverterType() const override { return solver->getInverterType(); }
  };

  class MultiShiftSolver {

  protected:
    const DiracMatrix &mat;
    const DiracMatrix &matSloppy;
    SolverParam &param;

    /**
       @brief Generic solver setup and parameter checking
       @param[in] x Solution vectors
       @param[in] b Source vector
     */
    void create(const std::vector<ColorSpinorField> &x, const ColorSpinorField &b);

  public:
    MultiShiftSolver(const DiracMatrix &mat, const DiracMatrix &matSloppy, SolverParam &param) :
      mat(mat), matSloppy(matSloppy), param(param)
    {
    }

    virtual void operator()(std::vector<ColorSpinorField> &out, ColorSpinorField &in) = 0;
    bool convergence(const std::vector<real_t> &r2, const std::vector<real_t> &r2_tol, int n) const;
  };

  /**
   * @brief Multi-Shift Conjugate Gradient Solver.
   */
  class MultiShiftCG : public MultiShiftSolver {

    bool init = false;
    bool mixed;        // whether we will be using mixed precision
    bool reliable;     // whether we will be using reliable updates or not
    bool group_update; // whether we will be using solution group updates
    int num_offset;
    ColorSpinorField r;
    ColorSpinorField r_sloppy;
    ColorSpinorField Ap;
    std::vector<ColorSpinorField> x_sloppy;

    void create(std::vector<ColorSpinorField> &x, const ColorSpinorField &b, std::vector<ColorSpinorField> &p);

  public:
    MultiShiftCG(const DiracMatrix &mat, const DiracMatrix &matSloppy, SolverParam &param);

    /**
     * @brief Run multi-shift and return Krylov-space at the end of the solve in p and r2_old_arry.
     *
     * @param out std::vector of pointer to solutions for all the shifts.
     * @param in right-hand side.
     * @param p std::vector of pointers to hold search directions. Note this will be resized as necessary.
     * @param r2_old_array pointer to last values of r2_old for old shifts. Needs to be large enough to hold r2_old for all shifts.
     */
    void operator()(std::vector<ColorSpinorField> &x, ColorSpinorField &b, std::vector<ColorSpinorField> &p,
                    std::vector<real_t> &r2_old_array);

    /**
     * @brief Run multi-shift and return Krylov-space at the end of the solve in p and r2_old_arry.
     *
     * @param out std::vector of pointer to solutions for all the shifts.
     * @param in right-hand side.
     */
    void operator()(std::vector<ColorSpinorField> &out, ColorSpinorField &in)
    {
      std::vector<real_t> r2_old(out.size());
      std::vector<ColorSpinorField> p;

      (*this)(out, in, p, r2_old);
    }
  };


  /**
     @brief This computes the optimum guess for the system Ax=b in the L2
     residual norm.  For use in the HMD force calculations using a
     minimal residual chronological method.  This computes the guess
     solution as a linear combination of a given number of previous
     solutions.  Following Brower et al, only the orthogonalised vector
     basis is stored to conserve memory.
  */
  class MinResExt {

  protected:
    const DiracMatrix &mat;
    bool orthogonal; //! Whether to construct an orthogonal basis or not
    bool apply_mat; //! Whether to compute q = Ap or assume it is provided
    bool hermitian; //! Whether A is hermitian or not

    /**
       @brief Solve the equation A p_k psi_k = q_k psi_k = b by minimizing the
       residual and using Eigen's SVD algorithm for numerical stability
       @param[out] psi Array of coefficients
       @param[in] p Search direction vectors
       @param[in] q Search direction vectors with the operator applied
       @param[in] hermitian Whether the linear system is Hermitian or not
    */
    void solve(std::vector<complex_t> &psi_, std::vector<ColorSpinorField> &p, std::vector<ColorSpinorField> &q,
               const ColorSpinorField &b, bool hermitian);

  public:
    /**
       @param mat The operator for the linear system we wish to solve
       @param orthogonal Whether to construct an orthogonal basis prior to constructing the linear system
       @param apply_mat Whether to apply the operator in place or assume q already contains this
    */
    MinResExt(const DiracMatrix &mat, bool orthogonal, bool apply_mat, bool hermitian);

    /**
       @param x The optimum for the solution vector.

       @param b The source vector in the equation to be solved. This is not preserved.
       @param p The basis vectors in which we are building the guess
       @param q The basis vectors multiplied by A
    */
    void operator()(ColorSpinorField &x, const ColorSpinorField &b, std::vector<ColorSpinorField> &p,
                    std::vector<ColorSpinorField> &q);
  };

  /**
     @brief Driver for using MinResExt from the context of molecular dynamics
     @param[out] x Construct solution prediction
     @param[in] b Source against which we are solving
     @param[in,out] basis Basis vectors (orthogonalized during the process)
     @param[in] m Linear operator we are solving against
     @param[in] hermitian Whether the operator is Hermitian or not
   */
  void chronoExtrapolate(ColorSpinorField &x, const ColorSpinorField &b, std::vector<ColorSpinorField> &basis,
                         DiracMatrix &m, bool hermitian);

  using ColorSpinorFieldSet = ColorSpinorField;

  //forward declaration
  class EigCGArgs;

  class IncEigCG : public Solver {

  private:
    Solver *K;
    SolverParam Kparam; // parameters for preconditioner solve

    ColorSpinorFieldSet *Vm;  //eigCG search vectors  (spinor matrix of size eigen_vector_length x m)

    ColorSpinorField *rp;       //! residual vector
    ColorSpinorField *yp;       //! high precision accumulator
    ColorSpinorField* p;  // conjugate vector
    ColorSpinorField* Ap; // mat * conjugate vector
    ColorSpinorField *Az;       // mat * conjugate vector from the previous iteration
    ColorSpinorField *r_pre;    //! residual passed to preconditioner
    ColorSpinorField *p_pre;    //! preconditioner result

    EigCGArgs *eigcg_args;

    bool init = false;

  public:
    IncEigCG(const DiracMatrix &mat, const DiracMatrix &matSloppy, const DiracMatrix &matPrecon, SolverParam &param);

    virtual ~IncEigCG();

    /**
       @brief Expands deflation space.
       @param V Composite field container of new eigenvectors
       @param n_ev number of vectors to load
     */
    void increment(ColorSpinorField &V, int n_ev);

    void RestartVT(const real_t beta, const real_t rho);
    void UpdateVm(ColorSpinorField &res, real_t beta, real_t sqrtr2);
    // EigCG solver:
    int eigCGsolve(ColorSpinorField &out, const ColorSpinorField &in);
    // InitCG solver:
    int initCGsolve(ColorSpinorField &out, const ColorSpinorField &in);
    // Incremental eigCG solver (for eigcg and initcg calls)
    void operator()(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) override
    {
      for (auto i = 0u; i < in.size(); i++) operator()(out[i], in[i]);
    }

    void operator()(ColorSpinorField &out, const ColorSpinorField &in);

    virtual bool hermitian() const final { return true; } // EigCG is only for Hermitian systems

    virtual QudaInverterType getInverterType() const final { return QUDA_INC_EIGCG_INVERTER; }
  };

//forward declaration
 class GMResDRArgs;

 class GMResDR : public Solver {

  private:
    Solver *K;
    SolverParam Kparam; // parameters for preconditioner solve

    ColorSpinorFieldSet *Vm;//arnoldi basis vectors, size (m+1)
    ColorSpinorFieldSet *Zm;//arnoldi basis vectors, size (m+1)

    ColorSpinorField *rp;       //! residual vector
    ColorSpinorField *yp;       //! high precision accumulator
    ColorSpinorField *r_sloppy; //! sloppy residual vector
    ColorSpinorField *r_pre;    //! residual passed to preconditioner
    ColorSpinorField *p_pre;    //! preconditioner result

    GMResDRArgs *gmresdr_args;

    bool init = false;

  public:
    GMResDR(const DiracMatrix &mat, const DiracMatrix &matSloppy, const DiracMatrix &matPrecon, SolverParam &param);
    GMResDR(const DiracMatrix &mat, Solver &K, const DiracMatrix &matSloppy, const DiracMatrix &matPrecon,
            SolverParam &param);

    virtual ~GMResDR();

    //GMRES-DR solver
    void operator()(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) override
    {
      for (auto i = 0u; i < in.size(); i++) operator()(out[i], in[i]);
    }

    void operator()(ColorSpinorField &out, const ColorSpinorField &in);
    //
    //GMRESDR method
    void RunDeflatedCycles(ColorSpinorField *out, ColorSpinorField *in, const real_t tol_threshold);
    //
    int FlexArnoldiProcedure (const int start_idx, const bool do_givens);

    void RestartVZH();

    void UpdateSolution(ColorSpinorField *x, ColorSpinorField *r, bool do_gels);

    virtual bool hermitian() const final { return false; } // GMRESDR for any linear system

    virtual QudaInverterType getInverterType() const final { return QUDA_GMRESDR_INVERTER; }
 };

 /**
    @brief This is an object that captures the state required for a
    deflated solver.
 */
 struct deflation_space : public Object {
   bool svd;                            /** Whether this space is for an SVD deflaton */
   std::vector<ColorSpinorField> evecs; /** Container for the eigenvectors */
   std::vector<complex_t> evals;        /** The eigenvalues */
 };

 /**
   @brief Returns if a solver is CA or not
   @return true if CA, false otherwise
 */
 bool is_ca_solver(QudaInverterType type);

 /**
    @brief Join the separate split-grid instances of
    QudaInvertParam.  This function places the computed residuals
    for each solve from the split grids in the expected order.
    This function expects we are using the default (global)
    communuicator.

    @param[in, out] out The global joined instance of QudaInvertParam
    @param[in] in The local split-grid instance of QudaInvertParam
    @param[in] comm_key The CommKey that defines the split grid used
    @param[in] split_rank The rank of the process when in split grid
 */
 void joinInvertParam(QudaInvertParam &out, const QudaInvertParam &in, const CommKey &comm_key, int split_rank);

} // namespace quda
