#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#include <quda_internal.h>
#include <blas_quda.h>
#include <dslash_quda.h>
#include <invert_quda.h>
#include <util_quda.h>
#include <color_spinor_field.h>

#include <sys/time.h>

namespace quda {

  double timeInterval(struct timeval start, struct timeval end) {
    long ds = end.tv_sec - start.tv_sec;
    long dus = end.tv_usec - start.tv_usec;
    return ds + 0.000001*dus;
  }

  void GCR::computeBeta(std::vector<complex_t> &beta, cvector_ref<ColorSpinorField> &Ap, int i, int N, int k)
  {
    std::vector<complex_t> Beta(N, 0.0);
    blas::block::cDotProduct(Beta, {Ap.begin() + i, Ap.begin() + i + N}, Ap[k]); // vectorized dot product

#if 0
    for (int j=0; j<N; j++) {
      printfQuda("%d/%d vectorized %e %e, regular %e %e\n", j+1, N, Beta[j].real(), Beta[j].imag(),
		 blas::cDotProduct(a[j], b[j]).real(), blas::cDotProduct(a[j], b[j]).imag());
      }
#endif

    for (int j = 0; j < N; j++) beta[(i + j) * n_krylov + k] = Beta[j];
  }

  void GCR::updateAp(std::vector<complex_t> &beta, cvector_ref<ColorSpinorField> &Ap, int begin, int size, int k)
  {
    std::vector<complex_t> beta_(size);
    for (int i = 0; i < size; i++) beta_[i] = -beta[(i + begin) * n_krylov + k];
    blas::block::caxpy(beta_, {Ap.begin() + begin, Ap.begin() + begin + size}, Ap[k]);
  }

  void GCR::orthoDir(std::vector<complex_t> &beta, cvector_ref<ColorSpinorField> &Ap, int k, int pipeline)
  {
    switch (pipeline) {
    case 0: // no kernel fusion
      for (int i=0; i<k; i++) { // 5 (k-1) memory transactions here
        beta[i * n_krylov + k] = blas::cDotProduct(Ap[i], Ap[k]);
        blas::caxpy(-beta[i * n_krylov + k], Ap[i], Ap[k]);
      }
      break;
    case 1: // basic kernel fusion
      if (k==0) break;
      beta[0 * n_krylov + k] = blas::cDotProduct(Ap[0], Ap[k]);
      for (int i=0; i<k-1; i++) { // 4 (k-1) memory transactions here
        beta[(i + 1) * n_krylov + k] = blas::caxpyDotzy(-beta[i * n_krylov + k], Ap[i], Ap[k], Ap[i + 1]);
      }
      blas::caxpy(-beta[(k - 1) * n_krylov + k], Ap[k - 1], Ap[k]);
      break;
    default:
      {
	const int N = pipeline;
	for (int i=0; i<k-(N-1); i+=N) {
          computeBeta(beta, Ap, i, N, k);
          updateAp(beta, Ap, i, N, k);
        }

	if (k%N != 0) { // need to update the remainder
	  for (int r = N-1; r>0; r--) {
	    if ((k%N) % r == 0) { // if true this is the remainder
	      computeBeta(beta, Ap, k-r, r, k);
	      updateAp(beta, Ap, k-r, r, k);
	      break;
	    }
	  }
	}
      }
      break;
    }
  }

  void GCR::backSubs(const std::vector<complex_t> &alpha, const std::vector<complex_t> &beta,
                     const std::vector<real_t> &gamma, std::vector<complex_t> &delta, int n)
  {
    for (int k=n-1; k>=0;k--) {
      delta[k] = alpha[k];
      for (int j = k + 1; j < n; j++) { delta[k] -= beta[k * n_krylov + j] * delta[j]; }
      delta[k] /= gamma[k];
    }
  }

  void GCR::updateSolution(ColorSpinorField &x, const std::vector<complex_t> &alpha, const std::vector<complex_t> &beta,
                           std::vector<real_t> &gamma, int k, cvector_ref<ColorSpinorField> &p)
  {
    std::vector<complex_t> delta(k);

    // Update the solution vector
    backSubs(alpha, beta, gamma, delta, k);

    blas::block::caxpy(delta, {p.begin(), p.begin() + k}, x);
  }

  GCR::GCR(const DiracMatrix &mat, const DiracMatrix &matSloppy, const DiracMatrix &matPrecon,
           const DiracMatrix &matEig, SolverParam &param) :
    Solver(mat, matSloppy, matPrecon, matEig, param),
    matMdagM(DiracMdagM(matEig.Expose())),
    K(0),
    Kparam(param),
    n_krylov(param.Nkrylov)
  {
    fillInnerSolverParam(Kparam, param);

    // Preconditioners do not need a deflation space (for now?) so we explicily set this here.
    Kparam.deflate = false;

    K = createPreconditioner(matSloppy, matPrecon, matPrecon, matEig, param, Kparam);
  }

  GCR::GCR(const DiracMatrix &mat, Solver &K_, const DiracMatrix &matSloppy, const DiracMatrix &matPrecon,
           const DiracMatrix &matEig, SolverParam &param) :
    Solver(mat, matSloppy, matPrecon, matEig, param),
    matMdagM(matEig.Expose()),
    K(nullptr),
    Kparam(param),
    n_krylov(param.Nkrylov)
  {
    fillInnerSolverParam(Kparam, param);
    K = wrapExternalPreconditioner(K_);
  }

  GCR::~GCR() {
    extractInnerSolverParam(param, Kparam);
    destroyDeflationSpace();
  }

  void GCR::create(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b)
  {
    Solver::create(x, b);

    if (!init || r.size() != b.size()) {
      getProfile().TPSTART(QUDA_PROFILE_INIT);
      ColorSpinorParam csParam(x[0]);
      csParam.create = QUDA_NULL_FIELD_CREATE;

      // Set domain decomposition block dimensions if using block Schwarz
      if (param.do_block_schwarz()) {
        for (int i = 0; i < QUDA_MAX_DIM; i++) csParam.dd.block_dim[i] = param.schwarz_block[i];
        // The reductions of a decomposed solve can only be rank-local if the
        // decomposition leaves the ranks independent, i.e. if it cuts every rank
        // boundary (see SolverParam::local_reduction): the Krylov coefficients of
        // a solve whose operator still couples the ranks need the global sums,
        // otherwise the solves of the ranks are inconsistent with each other and
        // the iteration stalls at a non-zero residual.  This is authoritative,
        // i.e. it also enables the global reductions where something else (e.g.
        // the block-Schwarz inner solver, see fillInnerSolverParam) requested
        // rank-local ones.
        param.global_reduction = !param.local_reduction(x[0]);
        logQuda(QUDA_VERBOSE, "Domain decomposition: using %s reductions\n",
                param.global_reduction ? "global" : "rank-local (the decomposition decouples the ranks)");
      }

      // create sloppy fields used for orthogonalization
      csParam.setPrecision(param.precision_sloppy);
      p.resize(n_krylov + 1);
      Ap.resize(n_krylov);
      for (auto &p_ : p) resize(p_, b.size(), QUDA_NULL_FIELD_CREATE, csParam);
      for (auto &ap : Ap) resize(ap, b.size(), QUDA_NULL_FIELD_CREATE, csParam);

      csParam.setPrecision(param.precision);
      if (K || mixed()) {
        resize(r, b.size(), csParam);
      } else {
        create_alias(r, p[0]);
      }

      csParam.setPrecision(param.precision_sloppy);
      if (!K) {
        create_alias(r_sloppy, p[0]);
      } else if (!mixed()) {
        create_alias(r_sloppy, r);
      } else {
        resize(r_sloppy, b.size(), csParam);
      }

      // note: p and Ap already carry the DD block dimensions through csParam,
      // and the DD flags are applied together with those of r / r_sloppy below
      // (the operator acts on (Ap, p) rather than on (r, r_sloppy))

      getProfile().TPSTOP(QUDA_PROFILE_INIT);

      alpha.resize(b.size());
      beta.resize(b.size());
      gamma.resize(b.size());
      for (auto i = 0u; i < b.size(); i++) {
        alpha[i].resize(n_krylov);
        beta[i].resize(n_krylov * n_krylov);
        gamma[i].resize(n_krylov);
      }

      init = true;
    }
  }

  cvector_ref<const ColorSpinorField> GCR::get_residual()
  {
    if (!init) errorQuda("No residual vector present");
    if (param.compute_true_res)
      return r;
    else
      return K ? r_sloppy : p[k_break];
  }

  void GCR::operator()(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b)
  {
    if (n_krylov == 0) {
      // Krylov space is zero-dimensional so return doing no work
      if (param.use_init_guess == QUDA_USE_INIT_GUESS_NO) blas::zero(x);
      return;
    }

    create(x, b);

    getProfile().TPSTART(QUDA_PROFILE_INIT);

    // The decomposition is attached to the fields below and taken off again by
    // this, whether the solve runs to the end or returns early (it also undoes
    // the reduction setting pushed below, so the two must not be separated).
    std::vector<DDParam> x_saved;
    auto reset_dd = [&]() {
      for (auto i = 0u; i < r.size(); i++) {
        r[i].DD(DD::reset);
        r_sloppy[i].DD(DD::reset);
        // the solution belongs to the caller (it is the solution of the solve
        // this one is a preconditioner of, say), so its decomposition is put
        // back rather than taken off
        x[i].DD(x_saved[i]);
      }
      for (auto &p_ : p)
        for (auto i = 0u; i < p_.size(); i++) p_[i].DD(DD::reset);
      for (auto &ap : Ap)
        for (auto i = 0u; i < ap.size(); i++) ap[i].DD(DD::reset);
      commGlobalReductionPop(); // re-enable global reductions
    };

    // Set domain decomposition flags for fields if using block Schwarz
    if (param.do_block_schwarz()) {
      commGlobalReductionPush(param.global_reduction); // use local reductions for DD solver

      // The decomposition the cycle acts on: the 4D block mask of the interface
      // (the request itself, see SolverParam::do_mask_schwarz), a positive time
      // block size selects the time-based decomposition (the active/frozen pattern
      // in the time direction, see DDTime), otherwise the red-black block
      // decomposition is used
      const bool time_dd = param.do_time_schwarz();

      if (param.do_mask_schwarz()) {
        // The cycle acts on the request as it is (its regions and the rule of its
        // selectors, see SolverParam::block_schwarz_dd), i.e. it inverts the operator
        // restricted to the region_out of the request (the block-local piece, whose
        // hops the operator keeps within a region).  A mask names the one piece the
        // solve acts on, so the piece is the same in every step of the cycle (unlike
        // the time regions of a multiplicative cycle, which the MR solver alternates
        // between) and it is attached once here.
        const DDParam dd = param.block_schwarz_dd();
        for (auto i = 0u; i < r.size(); i++) {
          r[i].DD(dd);
          r_sloppy[i].DD(dd);
        }
      } else if (time_dd) {
        // Which of the time regions are inverted: the region selection of the DD
        // (see DDTimeCase), i.e. schwarz_blocks 0 = even and odd (default),
        // 1 = even, 2 = odd, 3 = omega0, 4 = omega1; a decomposition the interface
        // requested brings its own selection, which time_schwarz_dd uses instead
        // (the constructor derives schwarz_blocks from it, so the two agree).  For
        // multiplicative Schwarz the two regions have to be independent, so the
        // even-odd selection is used for the decomposition of the Krylov vectors
        // here (the alternation between the two regions is implemented by the MR
        // solver, which reattaches the decomposition at every step, and the
        // overlapping omega cases are rejected by SolverParam).
        const DDTimeCase regions = param.schwarz_type == QUDA_MULTIPLICATIVE_SCHWARZ ?
          DDTimeCase::even_odd :
          static_cast<DDTimeCase>(param.schwarz_blocks);
        const DDParam dd = param.time_schwarz_dd(regions);
        for (auto i = 0u; i < r.size(); i++) {
          r[i].DD(dd);
          r_sloppy[i].DD(dd);
        }
      } else if (param.schwarz_type == QUDA_MULTIPLICATIVE_SCHWARZ) {
        // For multiplicative Schwarz, set DD flags (alternating is handled in operator)
        for (auto i = 0u; i < r.size(); i++) {
          r[i].DD(DD::reset, DD::red_black_type, DD::red_active, DD::black_active, DD::no_block_hopping);
          r_sloppy[i].DD(DD::reset, DD::red_black_type, DD::red_active, DD::black_active, DD::no_block_hopping);
        }
      } else {
        // For additive Schwarz, set DD flags based on schwarz_blocks
        if (param.schwarz_blocks == 1) {
          // Only red blocks active
          for (auto i = 0u; i < r.size(); i++) {
            r[i].DD(DD::reset, DD::red_black_type, DD::red_active, DD::no_block_hopping);
            r_sloppy[i].DD(DD::reset, DD::red_black_type, DD::red_active, DD::no_block_hopping);
          }
        } else if (param.schwarz_blocks == 2) {
          // Only black blocks active
          for (auto i = 0u; i < r.size(); i++) {
            r[i].DD(DD::reset, DD::red_black_type, DD::black_active, DD::no_block_hopping);
            r_sloppy[i].DD(DD::reset, DD::red_black_type, DD::black_active, DD::no_block_hopping);
          }
        } else {
          // Both red and black active but no hopping (default)
          for (auto i = 0u; i < r.size(); i++) {
            r[i].DD(DD::reset, DD::red_black_type, DD::red_active, DD::black_active, DD::no_block_hopping);
            r_sloppy[i].DD(DD::reset, DD::red_black_type, DD::red_active, DD::black_active, DD::no_block_hopping);
          }
        }
      }

      // The DD operator acts on (Ap, p) rather than on (r, r_sloppy), so the DD
      // configuration of the residual must be propagated to the Krylov vectors:
      // otherwise the dslash is instantiated without DD and left unrestrained.
      for (auto &p_ : p)
        for (auto i = 0u; i < p_.size(); i++) p_[i].DD(r[i].DD());
      for (auto &ap : Ap)
        for (auto i = 0u; i < ap.size(); i++) ap[i].DD(r[i].DD());

      // Zero the sites outside of the active domain.  The dslash zeroes its
      // output at the inactive sites and the (masked) BLAS only writes the active
      // sites, i.e. the decomposition is preserved once it is established; but
      // the fields are created uninitialized and hold the full-lattice data
      // (e.g. r_sloppy), so they must be projected when the decomposition is set.
      // BLAS operations that are not site-masked (e.g. the block/multi BLAS used
      // by the Krylov space) then also work on the correct domain.
      for (auto i = 0u; i < r.size(); i++) {
        r[i].projectDD();
        r_sloppy[i].projectDD();
      }
      for (auto &p_ : p)
        for (auto i = 0u; i < p_.size(); i++) p_[i].projectDD();
      for (auto &ap : Ap)
        for (auto i = 0u; i < ap.size(); i++) ap[i].projectDD();

      // The solution is an operator argument as well: the restarts and the true
      // residual below recompute r = b - A x, and the heavy quark residual acts
      // on x, so an untagged x would evaluate them with the undecomposed
      // operator (an apply takes the decomposition of its input field), while
      // the Krylov space is built from the decomposed one.  The inactive sites
      // are zeroed for the same reason as the ones of the fields above, and the
      // decomposition of the caller, which x belongs to, is put back by
      // reset_dd.
      x_saved.resize(x.size());
      for (auto i = 0u; i < x.size(); i++) {
        x_saved[i] = x[i].DD();
        x[i].DD(r[i].DD());
        x[i].projectDD();
      }
    }
    if (param.deflate) {
      // Construct the eigensolver and deflation space if requested.
      if (param.eig_param.eig_type == QUDA_EIG_TR_LANCZOS || param.eig_param.eig_type == QUDA_EIG_BLK_TR_LANCZOS) {
        constructDeflationSpace(b[0], matMdagM);
      } else {
        // Use Arnoldi to inspect the space only and turn off deflation
        constructDeflationSpace(b[0], mat);
        param.deflate = false;
      }
      if (deflate_compute) {
        // compute the deflation space.
        (*eig_solve)(evecs, evals);
        if (param.deflate) {
          // double the size of the Krylov space
          extendSVDDeflationSpace();
          // populate extra memory with L/R singular vectors
          eig_solve->computeSVD(evecs, evals);
        }
        deflate_compute = false;
      }
      if (recompute_evals) {
        eig_solve->computeEvals(evecs, evals);
        eig_solve->computeSVD(evecs, evals);
        recompute_evals = false;
      }
    }

    vector<real_t> b2 = blas::norm2(b); // norm sq of source
    vector<real_t> r2;                  // norm sq of residual

    // compute initial residual depending on whether we have an initial guess or not
    if (param.use_init_guess == QUDA_USE_INIT_GUESS_YES) {
      // Compute r = b - A * x
      mat(r, x);
      r2 = blas::xmyNorm(b, r);
      for (auto i = 0u; i < b.size(); i++)
        if (b2[i] == 0) b2[i] = r2[i];
      // x contains the original guess.
    } else {
      blas::copy(r, b);
      r2 = b2;
      blas::zero(x);
    }

    if (param.deflate && param.maxiter > 1) {
      // Deflate: Hardcoded to SVD. If maxiter == 1, this is a dummy solve
      eig_solve->deflateSVD(x, r, evecs, evals, true);

      // Compute r_defl = RHS - A * LHS
      mat(r, x);
      r2 = blas::xmyNorm(b, r);
    }

    // Check to see that we're not trying to invert on a zero-field source
    if (is_zero_src(x, b, b2)) {
      if (param.do_block_schwarz()) reset_dd();
      getProfile().TPSTOP(QUDA_PROFILE_INIT);
      return;
    }

    auto stop = stopping(param.tol, b2, param.residual_type); // stopping condition of solver
    auto stop_hq = vector(b.size(), param.tol_hq);

    const bool use_heavy_quark_res = 
      (param.residual_type & QUDA_HEAVY_QUARK_RESIDUAL) ? true : false;

    // this parameter determines how many consective reliable update
    // reisudal increases we tolerate before terminating the solver,
    // i.e., how long do we want to keep trying to converge
    const int maxResIncrease = param.max_res_increase; // check if we reached the limit of our tolerance
    const int maxResIncreaseTotal = param.max_res_increase_total;

    std::vector<real_t> heavy_quark_res(b.size()); // heavy quark residual
    if (use_heavy_quark_res) {
      auto hq = blas::HeavyQuarkResidualNorm(x, r);
      // A decomposed solve measures its heavy-quark residual on the active domain,
      // where its system lives: the inactive sites hold no solution, and their
      // hard-wired 1.0 would saturate the value at the inactive fraction whatever
      // the solve does there (see hq_residual_active)
      for (auto i = 0u; i < b.size(); i++) heavy_quark_res[i] = sqrt(hq_residual_active(x[i].DD(), hq[i][2]));
    }

    int resIncrease = 0;
    int resIncreaseTotal = 0;

    getProfile().TPSTOP(QUDA_PROFILE_INIT);
    getProfile().TPSTART(QUDA_PROFILE_PREAMBLE);

    blas::copy(r_sloppy, r);

    int total_iter = 0;
    int restart = 0;
    auto r2_old = r2;
    real_t maxr_deflate = sqrt(r2[0]);
    bool l2_converge = false;

    int pipeline = param.pipeline;
    if (pipeline > n_krylov) pipeline = n_krylov;

    getProfile().TPSTOP(QUDA_PROFILE_PREAMBLE);
    getProfile().TPSTART(QUDA_PROFILE_COMPUTE);

    int k = 0;
    k_break = 0;

    PrintStats("GCR", total_iter+k, r2, b2, heavy_quark_res);
    while (!convergence(r2, heavy_quark_res, stop, stop_hq) && total_iter < param.maxiter) {

      if (K) {
	pushVerbosity(param.verbosity_precondition);
	(*K)(p[k], r_sloppy);
	popVerbosity();
	// relaxation p = omega*p + (1-omega)*r
	//if (param.omega!=1.0) blas::axpby((1.0-param.omega), rPre, param.omega, pPre);
      }

      matSloppy(Ap[k], p[k]);

      auto get_i = [](std::vector<std::vector<ColorSpinorField>> &p, int i) {
        vector_ref<ColorSpinorField> p_i;
        p_i.reserve(p.size());
        for (auto &pi : p) p_i.push_back(pi[i]);
        return p_i;
      };

      for (auto i = 0u; i < b.size(); i++) orthoDir(beta[i], get_i(Ap, i), k, pipeline);

      auto Apr = blas::cDotProductNormA(Ap[k], K ? r_sloppy : p[k]);

      for (auto i = 0u; i < b.size(); i++) {
        gamma[i][k] = sqrt(Apr[i][2]); // gamma[k] = Ap[k]
        if (gamma[i][k] == 0.0) errorQuda("GCR breakdown");
        alpha[i][k] = complex_t(Apr[i][0], Apr[i][1]) / gamma[i][k]; // alpha = (1/|Ap|) * (Ap, r)
      }

      // r -= (1/|Ap|^2) * (Ap, r) r, Ap *= 1/|Ap|
      std::vector<real_t> gamma_k_inv(b.size());
      for (auto i = 0u; i < gamma_k_inv.size(); i++) gamma_k_inv[i] = 1.0 / gamma[i][k];
      std::vector<complex_t> alpha_k(b.size());
      for (auto i = 0u; i < alpha_k.size(); i++) alpha_k[i] = -alpha[i][k];
      r2 = blas::cabxpyzAxNorm(gamma_k_inv, alpha_k, Ap[k], K ? r_sloppy : p[k], K ? r_sloppy : p[k + 1]);

      k++;
      total_iter++;

      PrintStats("GCR", total_iter, r2, b2, heavy_quark_res);

      // update since n_krylov or maxiter reached, converged or reliable update required
      // note that the heavy quark residual will by definition only be checked every n_krylov steps
      if (k == n_krylov || total_iter == param.maxiter || (r2[0] < stop[0] && !l2_converge)
          || sqrt(r2[0] / r2_old[0]) < param.delta) {

        // update the solution vector
        for (auto i = 0u; i < b.size(); i++) updateSolution(x[i], alpha[i], beta[i], gamma[i], k, get_i(p, i));

        if ( (r2 < stop || total_iter==param.maxiter) && param.sloppy_converge) break;
        mat(r, x);
        r2 = blas::xmyNorm(b, r);

        if (param.deflate && sqrt(r2[0]) < maxr_deflate * param.tol_restart) {
          // Deflate: Hardcoded to SVD.
          eig_solve->deflateSVD(x, r, evecs, evals, true);

          // Compute r_defl = RHS - A * LHS
          mat(r, x);
          r2 = blas::xmyNorm(b, r);

          maxr_deflate = sqrt(r2[0]);
        }

        if (use_heavy_quark_res) {
          auto hq = blas::HeavyQuarkResidualNorm(x, r);
          // the same domain as the reported residual (see hq_residual_active)
          for (auto i = 0u; i < b.size(); i++) heavy_quark_res[i] = sqrt(hq_residual_active(x[i].DD(), hq[i][2]));
        }

        // break-out check if we have reached the limit of the precision
        if (r2 > r2_old) {
          resIncrease++;
          resIncreaseTotal++;
          warningQuda(
            "GCR: new reliable residual norm %e is greater than previous reliable residual norm %e (total #inc %i)",
            sqrt(r2[0]), sqrt(r2_old[0]), resIncreaseTotal);
          if (resIncrease > maxResIncrease or resIncreaseTotal > maxResIncreaseTotal) {
            warningQuda("GCR: solver exiting due to too many true residual norm increases");
            break;
          }
        } else {
          resIncrease = 0;
        }

        k_break = k;
        k = 0;

        if (!convergence(r2, heavy_quark_res, stop, stop_hq)) {
          restart++; // restarting if residual is still too great

          PrintStats("GCR (restart)", restart, r2, b2, heavy_quark_res);
          blas::copy(r_sloppy, r);

          r2_old = r2;

          // prevent ending the Krylov space prematurely if other convergence criteria not met 
          if (r2 < stop) l2_converge = true;
        }

        r2_old = r2;
      }
    }

    getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);

    getProfile().TPSTART(QUDA_PROFILE_EPILOGUE);

    if (k >= param.maxiter) warningQuda("Exceeded maximum iterations %d", param.maxiter);

    logQuda(QUDA_VERBOSE, "GCR: number of restarts = %d\n", restart);

    if (param.compute_true_res) {
      // Calculate the true residual
      mat(r, x);
      auto true_r2 = blas::xmyNorm(b, r);
      auto hq = blas::HeavyQuarkResidualNorm(x, r);
      for (auto i = 0u; i < b.size(); i++) {
        param.true_res[i] = sqrt(true_r2[i] / b2[i]);
        // the heavy-quark residual of the decomposed system, like the iterated one
        // (see hq_residual_active): x and r still carry the decomposition here
        param.true_res_hq[i] = sqrt(hq_residual_active(x[i].DD(), hq[i][2]));
      }
    }

    // The true residual above is the one of the decomposed solve (r and x still
    // carry the decomposition), so the decomposition is only taken off here.
    if (param.do_block_schwarz()) reset_dd();

    param.iter += total_iter;

    getProfile().TPSTOP(QUDA_PROFILE_EPILOGUE);

    PrintSummary("GCR", total_iter, r2, b2, stop, stop_hq);
  }

} // namespace quda
