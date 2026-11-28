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

      // Setting the value of block_dim and checking if blocks are local
      bool local = true;
      for (int i = 0; i < QUDA_MAX_DIM; i++) {
        csParam.dd.block_dim[i] = param.schwarz_block[i];
        // a zero block size means the direction is not decomposed, i.e. the
        // local extent is a single block and hence trivially divisible
        local &= (csParam.dd.block_dim[i] == 0 || x.full_dim(i) % csParam.dd.block_dim[i] == 0);
      }
      // Disabling global_reduction if blocks are local and we do block_schwarz
      if (param.do_block_schwarz() && param.global_reduction) param.global_reduction = !local;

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
          // a positive time block size selects the time-based decomposition (the
          // active/frozen pattern in the time direction, see DDTime), otherwise
          // the red-black block decomposition is used
          const bool time_dd = param.do_time_schwarz();

          if (time_dd) {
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
              // Red or black active - alternates based on step
              (Ar[i]).DD(DD::reset, DD::red_black_type, step % 2 == 0 ? DD::red_active : DD::black_active);
              (r_sloppy[i]).DD(DD::red_black_type, step % 2 == 0 ? DD::red_active : DD::black_active);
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

    PrintSummary("MR", iter, r2, b2, stopping(param.tol, b2, param.residual_type));

    if (!param.is_preconditioner) {
      getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);
      param.iter += iter;
    }
  }

} // namespace quda
