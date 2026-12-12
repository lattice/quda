#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <iostream>

#include <blas_quda.h>
#include <invert_quda.h>
#include <util_quda.h>

namespace quda {

  SD::SD(const DiracMatrix &mat, SolverParam &param) : Solver(mat, mat, mat, mat, param) { }

  void SD::create(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b)
  {
    Solver::create(x, b);

    if (!init || r.size() != b.size() || !ColorSpinorField::are_compatible(r[0], b[0])) {
      resize(r, b.size(), QUDA_NULL_FIELD_CREATE, b[0]);
      resize(Ar, b.size(), QUDA_NULL_FIELD_CREATE, b[0]);
      init = true;
    }

    update_nvec_actual(b, r, Ar);
  }

  cvector_ref<const ColorSpinorField> SD::get_residual()
  {
    if (!init) errorQuda("No residual vector present");
    return r;
  }

  void SD::operator()(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b)
  {
    commGlobalReductionPush(param.global_reduction);

    create(x, b);

    vector<real_t> b2 = blas::norm2(b);
    vector<real_t> r2;

    // Check to see that we're not trying to invert on a zero-field source
    if (is_zero_src(x, b, b2)) return;

    if (use_init_guess) {
      // Compute the true residual
      mat(r, x);
      r2 = blas::xmyNorm(b, r);
      for (auto i = 0u; i < b.size(); i++)
        if (b2[i] == 0) b2[i] = r2[i];
    } else {
      blas::zero(x);
      blas::copy(r, b);
      r2 = b2;
    }

    auto stop = stopping(param.tol, b2, param.residual_type);

    int res_increase = 0;
    int k = 0;
    while (k < param.maxiter) {
      mat(Ar, r);
      auto rAr = blas::cDotProductNormA(r, Ar);
      vector<real_t> alpha(b.size());
      for (auto i = 0u; i < b.size(); i++) {
        alpha[i] = rAr[i][2] / rAr[i][0];
        r2[i] = rAr[i][2]; // this is r2 from the prior iteration
      }

      PrintStats("SD", k, r2, b2);

      if (r2 < stop) {
        mat(r, x);
        r2 = blas::xmyNorm(b, r);
        if (r2 < stop) break;
        if (++res_increase > param.max_res_increase) {
          warningQuda("SD: solver exiting due to too many residual increases");
          break;
        }
      } else {
        blas::axpy(alpha, r, x);
        blas::axpy(-alpha, Ar, r);
      }
      k++;
    }

    param.iter += k;
    if (compute_true_res) {
      // Compute the true residual
      mat(r, x);
      auto true_r2 = blas::xmyNorm(b, r);
      PrintSummary("SD", k, true_r2, b2, stop);
      for (auto i = 0u; i < b2.size(); i++) param.true_res[i] = sqrt(true_r2[i] / b2[i]);
    } else {
      PrintSummary("SD", k, r2, b2, stop);
    }

    commGlobalReductionPop();
  }

} // namespace quda
