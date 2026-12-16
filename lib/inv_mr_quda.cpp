#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#include <quda_internal.h>
#include <blas_quda.h>
#include <dslash_quda.h>
#include <invert_quda.h>
#include <util_quda.h>
#include <color_spinor_field.h>

namespace quda
{

  MR::MR(const DiracMatrix &mat, const DiracMatrix &matSloppy, SolverParam &param) :
    Solver(mat, matSloppy, matSloppy, matSloppy, param)
  {
    if (param.schwarz_type == QUDA_MULTIPLICATIVE_SCHWARZ && param.Nsteps % 2 == 1) {
      errorQuda("For multiplicative Schwarz, number of solver steps %d must be even", param.Nsteps);
    }
  }

  void MR::create(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b)
  {
    Solver::create(x, b);

    if (!init || r.size() != b.size()) {

      resize(r, b.size(), QUDA_NULL_FIELD_CREATE, b[0]);

      ColorSpinorParam csParam(b[0]);
      csParam.create = QUDA_NULL_FIELD_CREATE;
      csParam.setPrecision(param.precision_sloppy);

      // The fields of the solver are full-lattice work fields: the decomposition
      // of a step is attached to Ar and r_sloppy in operator() below (and to the
      // solution x, which the caller owns).  Copying b[0] would give the sloppy
      // accumulator x_sloppy the caller's decomposition (for a multiplicative
      // cycle the union of the alternating regions), whose time case differs from
      // the per-step case of Ar/r_sloppy and makes the BLAS consistency check
      // reject the caxpyxmaz update.  The site mask of those BLAS calls comes from
      // the tagged fields, so x_sloppy stays untagged and is still written only
      // on the active sites of the step.
      csParam.dd = DDParam();

      // Setting the value of block_dim and checking if the decomposition leaves
      // the ranks independent (see SolverParam::local_reduction)
      for (int i = 0; i < QUDA_MAX_DIM; i++) csParam.dd.block_dim[i] = param.schwarz_block[i];
      // The reductions of a decomposed solve can only be rank-local if the
      // decomposition cuts every rank boundary (see SolverParam::local_reduction):
      // the Krylov coefficients of a solve whose operator still couples the ranks
      // need the global sums, otherwise the solves of the ranks are inconsistent
      // with each other.  This is authoritative, i.e. it also enables the global
      // reductions where something else (e.g. the block-Schwarz inner solver, see
      // fillInnerSolverParam) requested rank-local ones.
      if (param.do_block_schwarz()) {
        param.global_reduction = !param.local_reduction(x[0]);
        logQuda(QUDA_VERBOSE, "Domain decomposition: using %s reductions\n",
                param.global_reduction ? "global" : "rank-local (the decomposition decouples the ranks)");
      }

      resize(Ar, b.size(), csParam);
      resize(x_sloppy, b.size(), csParam);

      if (param.precision != param.precision_sloppy) { // mixed precision
        resize(r_sloppy, b.size(), csParam);
      } else {
        create_alias(r_sloppy, r);
      }

      init = true;
    } // init
  }

  cvector_ref<const ColorSpinorField> MR::get_residual()
  {
    if (!init) errorQuda("No residual vector present");
    if (!param.return_residual) errorQuda("SolverParam::return_residual not enabled");
    if (param.precision != param.precision_sloppy && !param.compute_true_res) blas::copy(r, r_sloppy);
    return r;
  }

  void MR::operator()(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b)
  {
    if (param.maxiter == 0 || param.Nsteps == 0) {
      if (param.use_init_guess == QUDA_USE_INIT_GUESS_NO) blas::zero(x);
      return;
    }

    create(x, b); // allocate fields

    if (!param.is_preconditioner) getProfile().TPSTART(QUDA_PROFILE_COMPUTE);

    // The decomposition the cycles below act on, attached to the solution and to
    // the residual as well: both are operator arguments of the initial residual
    // and of the restarts (r = b - A x), so an untagged field would evaluate them
    // with the undecomposed operator while the Krylov space is built from the
    // decomposed one - an apply takes the decomposition of its input field (see
    // the DD operator documentation).  The decomposition of the solution is the
    // union of the regions a multiplicative cycle alternates (its steps act on
    // one region after the other); the residual carries the same one, i.e. the
    // one of the Krylov vectors.  A solve that a preconditioner's caller requests
    // has been handed the decomposition of that caller instead, so its own is put
    // back below.
    std::vector<DDParam> x_saved;
    DDParam cycle_dd;
    if (param.do_block_schwarz()) {
      // use local reductions for the DD solve below: the initial residual, its
      // norm and the restarts are part of the same solve, so they have to reduce
      // like the steps of the cycles do
      commGlobalReductionPush(param.global_reduction);

      if (param.do_mask_schwarz()) {
        // The 4D block mask of the interface is the decomposition itself (its
        // regions and the rule of its selectors, see SolverParam::block_schwarz_dd):
        // the cycle inverts the operator restricted to its region_out, and that piece
        // is the same in every step (a mask names one region set, so there is nothing
        // to alternate between, unlike the time regions of a multiplicative cycle)
        cycle_dd = param.block_schwarz_dd();
      } else if (param.do_time_schwarz()) {
        const DDTimeCase regions = param.schwarz_type == QUDA_MULTIPLICATIVE_SCHWARZ ?
          DDTimeCase::even_odd :
          static_cast<DDTimeCase>(param.schwarz_blocks);
        cycle_dd = param.time_schwarz_dd(regions);
      } else {
        // The block sizes are only described by the fields this solver created for
        // itself (see create), so they are taken from one of those.
        cycle_dd = Ar[0].DD();
        cycle_dd.set(DD::reset);
        cycle_dd.set(DD::red_black_type, DD::no_block_hopping);
        if (param.schwarz_type == QUDA_MULTIPLICATIVE_SCHWARZ || param.schwarz_blocks != 2)
          cycle_dd.set(DD::red_active);
        if (param.schwarz_type == QUDA_MULTIPLICATIVE_SCHWARZ || param.schwarz_blocks != 1)
          cycle_dd.set(DD::black_active);
      }
      x_saved.resize(x.size());
      for (auto i = 0u; i < x.size(); i++) {
        x_saved[i] = x[i].DD();
        x[i].DD(cycle_dd);
        // the solution is zero outside of the active domain (the updates below
        // only write the active sites), so it is projected to establish that
        x[i].projectDD();
        r[i].DD(cycle_dd);
      }
    }

    vector<real_t> b2 = blas::norm2(b); // Save norm of b
    vector<real_t> r2;

    if (param.use_init_guess == QUDA_USE_INIT_GUESS_YES) {
      mat(r, x);
      r2 = blas::xmyNorm(b, r); // r = b - Ax0
      for (auto i = 0u; i < b.size(); i++)
        if (b2[i] == 0) b2[i] = r2[i];
    } else {
      r2 = b2;
      blas::copy(r, b);
      blas::zero(x); // needed?
    }
    blas::copy(r_sloppy, r);

    // the residual was just formed: the apply above zeroes the inactive sites of
    // its output, but the copy of the full-lattice source does not, so the
    // residual is projected whenever it starts out as that source
    if (param.do_block_schwarz())
      for (auto i = 0u; i < r.size(); i++) r[i].projectDD();

    auto stop = stopping(param.tol, b2, param.residual_type);

    int iter = 0;
    int step = 0;
    bool is_done = false;

    PrintStats("MR", iter, r2, b2);
    while (!is_done) {

      int k = 0;

      vector<real_t> scale(b.size(), 1.0);
      vector<real_t> scale_inv(b.size(), 1.0);
      vector<real_t> delta2(b.size(), param.delta * param.delta);

      if (!param.do_block_schwarz() && param.schwarz_type == QUDA_MULTIPLICATIVE_SCHWARZ
          && (node_parity + step) % 2 == 0) {
        // for multiplicative Schwarz we alternate updates depending on node parity
      } else {

        commGlobalReductionPush(param.global_reduction); // use local reductions for DD solver

        if (param.do_block_schwarz()) {
          // The decomposition of the step: the 4D block mask of the interface (the
          // same piece at every step, see cycle_dd above), a positive time block size
          // selects the time-based decomposition (the active/frozen pattern in the
          // time direction, see DDTime), otherwise the red-black block decomposition
          // is used (whose colour alternates for multiplicative Schwarz)
          const bool time_dd = param.do_time_schwarz();

          if (param.do_mask_schwarz()) {
            // A mask names the one piece the solve acts on (see
            // SolverParam::block_schwarz_dd), so the decomposition of the step is the
            // one of the cycle: the end of a step takes it off Ar and r_sloppy again
            // (see below), so it is reattached here like the decompositions of the
            // other two branches.  Unlike those it is the same region set at both
            // ends of the step, so the alternation of a multiplicative cycle (and the
            // restrictions on it, e.g. the even number of steps) does not apply.
            const DDParam dd = param.block_schwarz_dd();
            for (auto i = 0u; i < b.size(); i++) {
              (Ar[i]).DD(dd);
              (r_sloppy[i]).DD(dd);
            }
          } else if (time_dd) {
            // the time regions are inverted alternately for multiplicative
            // Schwarz (mirroring the red/black alternation below), which needs
            // the two independent regions, i.e. the even and the odd one (the
            // overlapping omega cases are rejected by SolverParam), and are
            // selected by schwarz_blocks for additive Schwarz (see DDTimeCase).
            // A decomposition the interface requested brings its own selection,
            // which time_schwarz_dd uses instead (for the alternating cycle it
            // overrides it, since that one needs the disjoint regions)
            const DDTimeCase regions = param.schwarz_type == QUDA_MULTIPLICATIVE_SCHWARZ ?
              (step % 2 == 0 ? DDTimeCase::even : DDTimeCase::odd) :
              static_cast<DDTimeCase>(param.schwarz_blocks);
            const DDParam dd = param.time_schwarz_dd(regions);
            for (auto i = 0u; i < b.size(); i++) {
              (Ar[i]).DD(dd);
              (r_sloppy[i]).DD(dd);
            }
          } else if (param.schwarz_type == QUDA_MULTIPLICATIVE_SCHWARZ) {
            for (auto i = 0u; i < b.size(); i++) {
              // Red or black active - alternates based on step.  The flags are
              // reset first: setting one only adds it, so the region of the
              // previous step would stay active.
              (Ar[i]).DD(DD::reset, DD::red_black_type, step % 2 == 0 ? DD::red_active : DD::black_active);
              (r_sloppy[i]).DD(DD::reset, DD::red_black_type, step % 2 == 0 ? DD::red_active : DD::black_active);
            }
          } else {
            // Additive Schwarz - control which blocks are active
            if (param.schwarz_blocks == 1) {
              // Only red blocks active
              for (auto i = 0u; i < b.size(); i++) {
                (Ar[i]).DD(DD::reset, DD::red_black_type, DD::red_active, DD::no_block_hopping);
                (r_sloppy[i]).DD(DD::reset, DD::red_black_type, DD::red_active, DD::no_block_hopping);
              }
            } else if (param.schwarz_blocks == 2) {
              // Only black blocks active
              for (auto i = 0u; i < b.size(); i++) {
                (Ar[i]).DD(DD::reset, DD::red_black_type, DD::black_active, DD::no_block_hopping);
                (r_sloppy[i]).DD(DD::reset, DD::red_black_type, DD::black_active, DD::no_block_hopping);
              }
            } else {
              // Both red and black active but no hopping (default)
              for (auto i = 0u; i < b.size(); i++) {
                (Ar[i]).DD(DD::reset, DD::red_black_type, DD::red_active, DD::black_active, DD::no_block_hopping);
                (r_sloppy[i]).DD(DD::reset, DD::red_black_type, DD::red_active, DD::black_active, DD::no_block_hopping);
              }
            }
          }

          // The fields must be zero outside of their active domain: the operator
          // zeroes its output at the inactive sites and the (masked) BLAS only
          // writes the active sites, but the residual (and the solution
          // accumulator) start out on the full lattice, so they must be
          // projected whenever the decomposition is (re)set.  Subsequent
          // operations preserve the projection, and BLAS operations that are not
          // site-masked then also work on the correct domain.
          for (auto i = 0u; i < b.size(); i++) {
            Ar[i].projectDD();
            r_sloppy[i].projectDD();
          }
        }

        blas::zero(x_sloppy); // can get rid of this for a special first update kernel
        auto c2 = param.global_reduction == QUDA_BOOLEAN_TRUE ? r2 : blas::norm2(r); // c2 holds the initial r2
        for (auto i = 0u; i < b.size(); i++) {
          scale[i] = c2[i] > 0.0 ? sqrt(c2[i]) : 1.0;
          scale_inv[i] = 1.0 / scale[i];
          // domain-wise normalization of the initial residual to prevent underflow
          if (c2[i] > 0.0) r2[i] = 1.0; // by definition by this is now true
        }
        blas::ax(scale_inv, r_sloppy); // can merge this with the prior copy

        while (k < param.maxiter && r2 > delta2) {

          matSloppy(Ar, r_sloppy);

          if (param.global_reduction) {
            auto Ar4 = blas::cDotProductNormAB(Ar, r_sloppy);
            vector<complex_t> alpha(b.size());
            for (auto i = 0u; i < b.size(); i++) {
              alpha[i] = complex_t(Ar4[i][0], Ar4[i][1]) / Ar4[i][2];
              r2[i] = Ar4[i][3];
            }
            PrintStats("MR (inner)", iter, r2, b2);

            // x += omega*alpha*r, r -= omega*alpha*Ar, r2 = blas::norm2(r)
            blas::caxpyXmaz(param.omega * alpha, r_sloppy, x_sloppy, Ar);
          } else {
            // doing local reductions so can make it asynchronous
            commAsyncReductionSet(true);

            blas::cDotProductNormAB(Ar, r_sloppy);

            // omega*alpha is done in the kernel
            blas::caxpyXmazMR(param.omega, r_sloppy, x_sloppy, Ar);
            commAsyncReductionSet(false);
          }

          k++;
          iter++;
        }

        blas::axpy(scale, x_sloppy, x); // Scale and sum to accumulator

        if (param.do_block_schwarz()) {
          // Disable domain decomposition
          for (auto i = 0u; i < Ar.size(); i++) {
            (Ar[i]).DD(DD::reset);
            (r_sloppy[i]).DD(DD::reset);
          }
        }

        commGlobalReductionPop(); // renable global reductions for outer solver
      }

      step++;

      // FIXME - add over/under relaxation in outer loop
      bool compute_true_res = param.compute_true_res || param.Nsteps > 1;
      if (compute_true_res) {
        // the steps above attached the decomposition of the region they act on to
        // the residual, but the restart evaluates the whole cycle (r is also an
        // alias of r_sloppy whenever the two precisions agree)
        if (param.do_block_schwarz())
          for (auto i = 0u; i < r.size(); i++) r[i].DD(cycle_dd);
        mat(r, x);
        r2 = blas::xmyNorm(b, r);
        for (auto i = 0u; i < b2.size(); i++) param.true_res[i] = sqrt(r2[i] / b2[i]);
        is_done = (step >= param.Nsteps || r2 < stop);
        if (!is_done) blas::copy(r_sloppy, r);
        PrintStats("MR (restart)", iter, r2, b2);
      } else {
        blas::ax(scale, r_sloppy);
        r2 = blas::norm2(r_sloppy);
        is_done = (step >= param.Nsteps || r2 < stop);
        if (!is_done) blas::copy(r, r_sloppy);
      }
    }

    // The decomposition above was attached to the solution while the solve ran:
    // put the caller's back, and take it off the fields of this solve (the fields
    // are only handed to the operator in a decomposed form here)
    if (param.do_block_schwarz()) {
      for (auto i = 0u; i < x.size(); i++) {
        x[i].DD(x_saved[i]);
        r[i].DD(DD::reset);
      }
      commGlobalReductionPop(); // re-enable global reductions
    }

    PrintSummary("MR", iter, r2, b2, stopping(param.tol, b2, param.residual_type));

    if (!param.is_preconditioner) {
      getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);
      param.iter += iter;
    }
  }

} // namespace quda
