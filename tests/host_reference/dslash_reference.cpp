// QUDA header (for HeavyQuarkResidualNorm)
#include <blas_quda.h>

// QUDA header (for SolverParam::do_block_schwarz and ::block_schwarz_dd, which
// decide whether a solve is decomposed)
#include <invert_quda.h>

// External headers
#include <cstring>
#include <misc.h>
#include <host_utils.h>
#include <dd_utils.h>
#include <dslash_reference.h>
#include <wilson_dslash_reference.h>
#include <domain_wall_dslash_reference.h>
#include <staggered_dslash_reference.h>
#include <command_line_params.h>

// Overload for workflows without multishift
std::array<double, 2> verifyInversion(void *spinorOut, void *spinorIn, void *spinorCheck, QudaGaugeParam &gauge_param,
                                      QudaInvertParam &inv_param, void **gauge, void *clover, void *clover_inv,
                                      int src_idx)
{
  void **spinorOutMulti = nullptr;
  return verifyInversion(spinorOut, spinorOutMulti, spinorIn, spinorCheck, gauge_param, inv_param, gauge, clover,
                         clover_inv, src_idx);
}

std::array<double, 2> verifyInversion(void *spinorOut, void **spinorOutMulti, void *spinorIn, void *spinorCheck,
                                      QudaGaugeParam &gauge_param, QudaInvertParam &inv_param, void **gauge,
                                      void *clover, void *clover_inv, int src_idx)
{
  std::array<double, 2> res = {std::numeric_limits<double>::max(), std::numeric_limits<double>::max()};
  if (dslash_type == QUDA_DOMAIN_WALL_DSLASH || dslash_type == QUDA_DOMAIN_WALL_4D_DSLASH
      || dslash_type == QUDA_MOBIUS_DWF_DSLASH || dslash_type == QUDA_MOBIUS_DWF_EOFA_DSLASH) {
    res = verifyDomainWallTypeInversion(spinorOut, spinorOutMulti, spinorIn, spinorCheck, gauge_param, inv_param, gauge,
                                        clover, clover_inv, src_idx);
  } else if (dslash_type == QUDA_WILSON_DSLASH || dslash_type == QUDA_CLOVER_WILSON_DSLASH
             || dslash_type == QUDA_TWISTED_MASS_DSLASH || dslash_type == QUDA_TWISTED_CLOVER_DSLASH) {
    res = verifyWilsonTypeInversion(spinorOut, spinorOutMulti, spinorIn, spinorCheck, gauge_param, inv_param, gauge,
                                    clover, clover_inv, src_idx);
  } else {
    errorQuda("Unsupported dslash_type=%s", get_dslash_str(dslash_type));
  }
  return res;
}

std::array<double, 2> verifyDomainWallTypeInversion(void *spinorOut, void **, void *spinorIn, void *spinorCheck,
                                                    QudaGaugeParam &gauge_param, QudaInvertParam &inv_param,
                                                    void **gauge, void *, void *, int src_idx)
{
  using complex = std::complex<double>;
  if (multishift > 1) errorQuda("Multishift not supported");

  if (inv_param.solution_type == QUDA_MAT_SOLUTION) {
    if (dslash_type == QUDA_DOMAIN_WALL_DSLASH) {
      dw_mat(spinorCheck, gauge, spinorOut, kappa5, inv_param.dagger, inv_param.cpu_prec, gauge_param, inv_param.mass);
    } else if (dslash_type == QUDA_DOMAIN_WALL_4D_DSLASH) {
      dw_4d_mat(spinorCheck, gauge, spinorOut, kappa5, inv_param.dagger, inv_param.cpu_prec, gauge_param, inv_param.mass);
    } else if (dslash_type == QUDA_MOBIUS_DWF_DSLASH) {
      std::vector<complex> kappa_b(Lsdim), kappa_c(Lsdim), b5(Lsdim), c5(Lsdim);
      for (int xs = 0; xs < Lsdim; xs++) {
        kappa_b[xs] = 1.0 / (2.0 * (static_cast<complex>(inv_param.b_5[xs]) * (4.0 + inv_param.m5) + 1.0));
        kappa_c[xs] = 1.0 / (2.0 * (static_cast<complex>(inv_param.c_5[xs]) * (4.0 + inv_param.m5) - 1.0));
        b5[xs] = static_cast<complex>(inv_param.b_5[xs]);
        c5[xs] = static_cast<complex>(inv_param.c_5[xs]);
      }
      mdw_mat(spinorCheck, gauge, spinorOut, kappa_b, kappa_c, inv_param.dagger, inv_param.cpu_prec, gauge_param,
              inv_param.mass, b5, c5);
    } else if (dslash_type == QUDA_MOBIUS_DWF_EOFA_DSLASH) {
      mdw_eofa_mat(spinorCheck, gauge, spinorOut, inv_param.dagger, inv_param.cpu_prec, gauge_param, inv_param.mass,
                   inv_param.m5, std::real(static_cast<complex>(inv_param.b_5[0])),
                   std::real(static_cast<complex>(inv_param.c_5[0])), inv_param.mq1, inv_param.mq2, inv_param.mq3,
                   inv_param.eofa_pm, inv_param.eofa_shift);
    } else {
      errorQuda("Unsupported dslash_type=%s", get_dslash_str(dslash_type));
    }

    if (inv_param.mass_normalization == QUDA_MASS_NORMALIZATION) {
      ax(0.5 / kappa5, spinorCheck, V * spinor_site_size * inv_param.Ls, inv_param.cpu_prec);
    }

  } else if (inv_param.solution_type == QUDA_MATPC_SOLUTION) {

    // DOMAIN_WALL START
    if (dslash_type == QUDA_DOMAIN_WALL_DSLASH) {
      dw_matpc(spinorCheck, gauge, spinorOut, kappa5, inv_param.matpc_type, 0, inv_param.cpu_prec, gauge_param,
               inv_param.mass);
    } else if (dslash_type == QUDA_DOMAIN_WALL_4D_DSLASH) {
      dw_4d_matpc(spinorCheck, gauge, spinorOut, kappa5, inv_param.matpc_type, 0, inv_param.cpu_prec, gauge_param,
                  inv_param.mass);
    } else if (dslash_type == QUDA_MOBIUS_DWF_DSLASH) {
      std::vector<complex> kappa_b(Lsdim), kappa_c(Lsdim), b5(Lsdim), c5(Lsdim);
      for (int xs = 0; xs < Lsdim; xs++) {
        kappa_b[xs] = 1.0 / (2.0 * (static_cast<complex>(inv_param.b_5[xs]) * (4.0 + inv_param.m5) + 1.0));
        kappa_c[xs] = 1.0 / (2.0 * (static_cast<complex>(inv_param.c_5[xs]) * (4.0 + inv_param.m5) - 1.0));
        b5[xs] = static_cast<complex>(inv_param.b_5[xs]);
        c5[xs] = static_cast<complex>(inv_param.c_5[xs]);
      }
      mdw_matpc(spinorCheck, gauge, spinorOut, kappa_b, kappa_c, inv_param.matpc_type, 0, inv_param.cpu_prec,
                gauge_param, inv_param.mass, b5, c5);
      // DOMAIN_WALL END
    } else if (dslash_type == QUDA_MOBIUS_DWF_EOFA_DSLASH) {
      mdw_eofa_matpc(spinorCheck, gauge, spinorOut, inv_param.matpc_type, 0, inv_param.cpu_prec, gauge_param,
                     inv_param.mass, inv_param.m5, std::real(static_cast<complex>(inv_param.b_5[0])),
                     std::real(static_cast<complex>(inv_param.c_5[0])), inv_param.mq1, inv_param.mq2, inv_param.mq3,
                     inv_param.eofa_pm, inv_param.eofa_shift);
    } else {
      errorQuda("Unsupported dslash_type=%s", get_dslash_str(dslash_type));
    }

    if (inv_param.mass_normalization == QUDA_MASS_NORMALIZATION) {
      ax(0.25 / (kappa5 * kappa5), spinorCheck, V * spinor_site_size * inv_param.Ls, inv_param.cpu_prec);
    }

  } else if (inv_param.solution_type == QUDA_MATPCDAG_MATPC_SOLUTION) {

    void *spinorTmp = safe_malloc(V * spinor_site_size * host_spinor_data_type_size * inv_param.Ls);
    ax(0, spinorCheck, V * spinor_site_size, inv_param.cpu_prec);

    // DOMAIN_WALL START
    if (dslash_type == QUDA_DOMAIN_WALL_DSLASH) {
      dw_matpc(spinorTmp, gauge, spinorOut, kappa5, inv_param.matpc_type, 0, inv_param.cpu_prec, gauge_param,
               inv_param.mass);
      dw_matpc(spinorCheck, gauge, spinorTmp, kappa5, inv_param.matpc_type, 1, inv_param.cpu_prec, gauge_param,
               inv_param.mass);
    } else if (dslash_type == QUDA_DOMAIN_WALL_4D_DSLASH) {
      dw_4d_matpc(spinorTmp, gauge, spinorOut, kappa5, inv_param.matpc_type, 0, inv_param.cpu_prec, gauge_param,
                  inv_param.mass);
      dw_4d_matpc(spinorCheck, gauge, spinorTmp, kappa5, inv_param.matpc_type, 1, inv_param.cpu_prec, gauge_param,
                  inv_param.mass);
    } else if (dslash_type == QUDA_MOBIUS_DWF_DSLASH) {
      std::vector<complex> kappa_b(Lsdim), kappa_c(Lsdim), b5(Lsdim), c5(Lsdim);
      for (int xs = 0; xs < Lsdim; xs++) {
        kappa_b[xs] = 1.0 / (2.0 * (static_cast<complex>(inv_param.b_5[xs]) * (4.0 + inv_param.m5) + 1.0));
        kappa_c[xs] = 1.0 / (2.0 * (static_cast<complex>(inv_param.c_5[xs]) * (4.0 + inv_param.m5) - 1.0));
        b5[xs] = static_cast<complex>(inv_param.b_5[xs]);
        c5[xs] = static_cast<complex>(inv_param.c_5[xs]);
      }
      mdw_matpc(spinorTmp, gauge, spinorOut, kappa_b, kappa_c, inv_param.matpc_type, 0, inv_param.cpu_prec, gauge_param,
                inv_param.mass, b5, c5);
      mdw_matpc(spinorCheck, gauge, spinorTmp, kappa_b, kappa_c, inv_param.matpc_type, 1, inv_param.cpu_prec,
                gauge_param, inv_param.mass, b5, c5);
      // DOMAIN_WALL END
    } else if (dslash_type == QUDA_MOBIUS_DWF_EOFA_DSLASH) {
      mdw_eofa_matpc(spinorTmp, gauge, spinorOut, inv_param.matpc_type, 0, inv_param.cpu_prec, gauge_param,
                     inv_param.mass, inv_param.m5, std::real(static_cast<complex>(inv_param.b_5[0])),
                     std::real(static_cast<complex>(inv_param.c_5[0])), inv_param.mq1, inv_param.mq2, inv_param.mq3,
                     inv_param.eofa_pm, inv_param.eofa_shift);
      mdw_eofa_matpc(spinorCheck, gauge, spinorTmp, inv_param.matpc_type, 1, inv_param.cpu_prec, gauge_param,
                     inv_param.mass, inv_param.m5, std::real(static_cast<complex>(inv_param.b_5[0])),
                     std::real(static_cast<complex>(inv_param.c_5[0])), inv_param.mq1, inv_param.mq2, inv_param.mq3,
                     inv_param.eofa_pm, inv_param.eofa_shift);

    } else {
      errorQuda("Unsupported dslash_type=%s", get_dslash_str(dslash_type));
    }

    if (inv_param.mass_normalization == QUDA_MASS_NORMALIZATION) {
      errorQuda("Mass normalization %s not implemented", get_mass_normalization_str(inv_param.mass_normalization));
    }

    host_free(spinorTmp);
  } else {
    errorQuda("Solution type %s not implemented", get_solution_str(inv_param.solution_type));
  }

  int vol = inv_param.solution_type == QUDA_MAT_SOLUTION ? V : Vh;
  mxpy(spinorIn, spinorCheck, vol * spinor_site_size * inv_param.Ls, inv_param.cpu_prec);
  auto nrm2 = norm_2(spinorCheck, vol * spinor_site_size * inv_param.Ls, inv_param.cpu_prec);
  auto src2 = norm_2(spinorIn, vol * spinor_site_size * inv_param.Ls, inv_param.cpu_prec);
  auto l2r = sqrt(nrm2 / src2);

  printfQuda("Residuals: (L2 relative) tol %9.6e, QUDA = %9.6e, host = %9.6e; (heavy-quark) tol %9.6e, QUDA = %9.6e\n",
             inv_param.tol, inv_param.true_res[src_idx], l2r, inv_param.tol_hq, inv_param.true_res_hq[src_idx]);

  return {l2r, inv_param.tol_hq};
  ;
}

/**
   @brief The MILC heavy-quark residual of a field pair on the host, i.e. the
   average over the sites of ||r||^2/||x||^2 with 1.0 at a site whose x is zero:
   exactly what the reduction of the solvers forms (HeavyQuarkResidualNorm_ in
   kernels/reduce_core.cuh, which the heavy-quark column of the solvers reports).
   It is not the ratio of the norms of the two fields: the ratio is formed per
   site, so the sites have to be walked over.

   @tparam real The floating-point type of the host fields
   @param[in] x_ The solution, a host field of @a real
   @param[in] r_ The residual of that solution, a host field of @a real
   @param[in] n_site The number of sites of the fields
   @param[in] site_size The number of real values of one site
   @return The (squared) heavy-quark residual
 */
template <typename real> static double hq_residual(const void *x_, const void *r_, int n_site, int site_size)
{
  const auto *x = static_cast<const real *>(x_);
  const auto *r = static_cast<const real *>(r_);

  double hq2 = 0.0;
  for (int s = 0; s < n_site; s++) {
    double x2 = 0.0, r2 = 0.0;
    for (int i = 0; i < site_size; i++) {
      const double x_i = x[s * site_size + i], r_i = r[s * site_size + i];
      x2 += x_i * x_i;
      r2 += r_i * r_i;
    }
    hq2 += x2 > 0.0 ? r2 / x2 : 1.0; // a site with no solution counts 1.0, as in the reduction
  }

  return hq2 / n_site; // the average over the sites the reduction forms
}

std::array<double, 2> verifyWilsonTypeInversion(void *spinorOut, void **spinorOutMulti, void *spinorIn, void *spinorCheck,
                                                QudaGaugeParam &gauge_param, QudaInvertParam &inv_param, void **gauge,
                                                void *clover, void *clover_inv, int src_idx)
{
  int vol
    = (inv_param.solution_type == QUDA_MAT_SOLUTION || inv_param.solution_type == QUDA_MATDAG_MAT_SOLUTION ? V : Vh);

  double l2r_max = 0.0;
  // The residual of the system the solve inverts and its heavy-quark residual (the
  // check at the end of the non-multishift workflow below): the values of the host
  // reference itself unless the solve acts on the active domain of a decomposition,
  // where that reference is not the one of the system the solve inverted.
  double l2r_solve = 0.0, hq_solve = inv_param.tol_hq;
  if (multishift > 1) {

    // ONLY WILSON/CLOVER/TWISTED TYPES
    if (inv_param.mass_normalization == QUDA_MASS_NORMALIZATION) {
      errorQuda("Mass normalization %s not implemented", get_mass_normalization_str(inv_param.mass_normalization));
    }

    void *spinorTmp = safe_malloc(vol * spinor_site_size * host_spinor_data_type_size * inv_param.Ls);
    printfQuda("Host residuum checks: \n");
    for (int i = 0; i < inv_param.num_offset; i++) {
      ax(0, spinorCheck, vol * spinor_site_size * inv_param.Ls, inv_param.cpu_prec);

      if (dslash_type == QUDA_TWISTED_MASS_DSLASH) {
        if (inv_param.twist_flavor != QUDA_TWIST_SINGLET) {
          tm_ndeg_matpc(spinorTmp, gauge, spinorOutMulti[i], inv_param.kappa, inv_param.mu, inv_param.epsilon,
                        inv_param.matpc_type, 0, inv_param.cpu_prec, gauge_param);
          tm_ndeg_matpc(spinorCheck, gauge, spinorTmp, inv_param.kappa, inv_param.mu, inv_param.epsilon,
                        inv_param.matpc_type, 1, inv_param.cpu_prec, gauge_param);
        } else {
          tm_matpc(spinorTmp, gauge, spinorOutMulti[i], inv_param.kappa, inv_param.mu, inv_param.twist_flavor,
                   inv_param.matpc_type, 0, inv_param.cpu_prec, gauge_param);
          tm_matpc(spinorCheck, gauge, spinorTmp, inv_param.kappa, inv_param.mu, inv_param.twist_flavor,
                   inv_param.matpc_type, 1, inv_param.cpu_prec, gauge_param);
        }
      } else if (dslash_type == QUDA_TWISTED_CLOVER_DSLASH) {
        if (inv_param.twist_flavor != QUDA_TWIST_SINGLET) {
          tmc_ndeg_matpc(spinorTmp, gauge, clover, clover_inv, spinorOutMulti[i], inv_param.kappa, inv_param.mu,
                         inv_param.epsilon, inv_param.matpc_type, 0, inv_param.cpu_prec, gauge_param);
          tmc_ndeg_matpc(spinorCheck, gauge, clover, clover_inv, spinorTmp, inv_param.kappa, inv_param.mu,
                         inv_param.epsilon, inv_param.matpc_type, 1, inv_param.cpu_prec, gauge_param);
        } else {
          tmc_matpc(spinorTmp, gauge, clover, clover_inv, spinorOutMulti[i], inv_param.kappa, inv_param.mu,
                    inv_param.twist_flavor, inv_param.matpc_type, 0, inv_param.cpu_prec, gauge_param);
          tmc_matpc(spinorCheck, gauge, clover, clover_inv, spinorTmp, inv_param.kappa, inv_param.mu,
                    inv_param.twist_flavor, inv_param.matpc_type, 1, inv_param.cpu_prec, gauge_param);
        }
      } else if (dslash_type == QUDA_WILSON_DSLASH) {
        wil_matpc(spinorTmp, gauge, spinorOutMulti[i], inv_param.kappa, inv_param.matpc_type, 0, inv_param.cpu_prec,
                  gauge_param);
        wil_matpc(spinorCheck, gauge, spinorTmp, inv_param.kappa, inv_param.matpc_type, 1, inv_param.cpu_prec,
                  gauge_param);
      } else if (dslash_type == QUDA_CLOVER_WILSON_DSLASH) {
        clover_matpc(spinorTmp, gauge, clover, clover_inv, spinorOutMulti[i], inv_param.kappa, inv_param.matpc_type, 0,
                     inv_param.cpu_prec, gauge_param);
        clover_matpc(spinorCheck, gauge, clover, clover_inv, spinorTmp, inv_param.kappa, inv_param.matpc_type, 1,
                     inv_param.cpu_prec, gauge_param);
      } else {
        printfQuda("Domain wall not supported for multi-shift\n");
        exit(-1);
      }

      axpy(inv_param.offset[i], spinorOutMulti[i], spinorCheck, vol * spinor_site_size * inv_param.Ls,
           inv_param.cpu_prec);
      mxpy(spinorIn, spinorCheck, vol * spinor_site_size * inv_param.Ls, inv_param.cpu_prec);
      auto nrm2 = norm_2(spinorCheck, vol * spinor_site_size * inv_param.Ls, inv_param.cpu_prec);
      auto src2 = norm_2(spinorIn, vol * spinor_site_size * inv_param.Ls, inv_param.cpu_prec);
      auto l2r = sqrt(nrm2 / src2);
      l2r_max = std::max(l2r, l2r_max);

      printfQuda("Shift %2d residuals: (L2 relative) tol %9.6e, QUDA = %9.6e, host = %9.6e; (heavy-quark) tol %9.6e, "
                 "QUDA = %9.6e\n",
                 i, inv_param.tol_offset[i], inv_param.true_res_offset[i], l2r, inv_param.tol_hq_offset[i],
                 inv_param.true_res_hq_offset[i]);
    }
    host_free(spinorTmp);

  } else {
    // Non-multishift workflow
    if (inv_param.solution_type == QUDA_MAT_SOLUTION) {
      if (dslash_type == QUDA_TWISTED_MASS_DSLASH) {
        if (inv_param.twist_flavor == QUDA_TWIST_SINGLET) {
          tm_mat(spinorCheck, gauge, spinorOut, inv_param.kappa, inv_param.mu, inv_param.twist_flavor, 0,
                 inv_param.cpu_prec, gauge_param);
        } else {
          tm_ndeg_mat(spinorCheck, gauge, spinorOut, inv_param.kappa, inv_param.mu, inv_param.epsilon, 0,
                      inv_param.cpu_prec, gauge_param);
        }
      } else if (dslash_type == QUDA_TWISTED_CLOVER_DSLASH) {
        if (inv_param.twist_flavor == QUDA_TWIST_SINGLET) {
          tmc_mat(spinorCheck, gauge, clover, spinorOut, inv_param.kappa, inv_param.mu, inv_param.twist_flavor, 0,
                  inv_param.cpu_prec, gauge_param);
        } else {
          tmc_ndeg_mat(spinorCheck, gauge, clover, spinorOut, inv_param.kappa, inv_param.mu, inv_param.epsilon, 0,
                       inv_param.cpu_prec, gauge_param);
        }
      } else if (dslash_type == QUDA_WILSON_DSLASH) {
        wil_mat(spinorCheck, gauge, spinorOut, inv_param.kappa, 0, inv_param.cpu_prec, gauge_param);
      } else if (dslash_type == QUDA_CLOVER_WILSON_DSLASH) {
        clover_mat(spinorCheck, gauge, clover, spinorOut, inv_param.kappa, 0, inv_param.cpu_prec, gauge_param);
      } else {
        errorQuda("Unsupported dslash_type=%s", get_dslash_str(dslash_type));
      }

      if (inv_param.mass_normalization == QUDA_MASS_NORMALIZATION) {
        ax(0.5 / inv_param.kappa, spinorCheck, vol * spinor_site_size * inv_param.Ls, inv_param.cpu_prec);
      }

    } else if (inv_param.solution_type == QUDA_MATDAG_MAT_SOLUTION) {
      void *spinorTmp = safe_malloc(vol * spinor_site_size * host_spinor_data_type_size * inv_param.Ls);
      ax(0, spinorCheck, vol * spinor_site_size * inv_param.Ls, inv_param.cpu_prec);

      if (dslash_type == QUDA_TWISTED_MASS_DSLASH) {
        if (inv_param.twist_flavor == QUDA_TWIST_SINGLET) {
          tm_mat(spinorTmp, gauge, spinorOut, inv_param.kappa, inv_param.mu, inv_param.twist_flavor, 0,
                 inv_param.cpu_prec, gauge_param);
          tm_mat(spinorCheck, gauge, spinorTmp, inv_param.kappa, inv_param.mu, inv_param.twist_flavor, 1,
                 inv_param.cpu_prec, gauge_param);
        } else {
          tm_ndeg_mat(spinorTmp, gauge, spinorOut, inv_param.kappa, inv_param.mu, inv_param.epsilon, 0,
                      inv_param.cpu_prec, gauge_param);
          tm_ndeg_mat(spinorCheck, gauge, spinorTmp, inv_param.kappa, inv_param.mu, inv_param.epsilon, 1,
                      inv_param.cpu_prec, gauge_param);
        }
      } else if (dslash_type == QUDA_TWISTED_CLOVER_DSLASH) {
        if (inv_param.twist_flavor == QUDA_TWIST_SINGLET) {
          tmc_mat(spinorTmp, gauge, clover, spinorOut, inv_param.kappa, inv_param.mu, inv_param.twist_flavor, 0,
                  inv_param.cpu_prec, gauge_param);
          tmc_mat(spinorCheck, gauge, clover, spinorTmp, inv_param.kappa, inv_param.mu, inv_param.twist_flavor, 1,
                  inv_param.cpu_prec, gauge_param);
        } else {
          tmc_ndeg_mat(spinorTmp, gauge, clover, spinorOut, inv_param.kappa, inv_param.mu, inv_param.epsilon, 0,
                       inv_param.cpu_prec, gauge_param);
          tmc_ndeg_mat(spinorCheck, gauge, clover, spinorTmp, inv_param.kappa, inv_param.mu, inv_param.epsilon, 1,
                       inv_param.cpu_prec, gauge_param);
        }
      } else if (dslash_type == QUDA_WILSON_DSLASH) {
        wil_mat(spinorTmp, gauge, spinorOut, inv_param.kappa, 0, inv_param.cpu_prec, gauge_param);
        wil_mat(spinorCheck, gauge, spinorTmp, inv_param.kappa, 1, inv_param.cpu_prec, gauge_param);
      } else if (dslash_type == QUDA_CLOVER_WILSON_DSLASH) {
        clover_mat(spinorTmp, gauge, clover, spinorOut, inv_param.kappa, 0, inv_param.cpu_prec, gauge_param);
        clover_mat(spinorCheck, gauge, clover, spinorTmp, inv_param.kappa, 1, inv_param.cpu_prec, gauge_param);
      } else {
        errorQuda("Unsupported dslash_type=%s", get_dslash_str(dslash_type));
      }

      if (inv_param.mass_normalization == QUDA_MASS_NORMALIZATION) {
        ax(0.25 / (inv_param.kappa * inv_param.kappa), spinorCheck, vol * spinor_site_size * inv_param.Ls,
           inv_param.cpu_prec);
      }
      host_free(spinorTmp);
    } else if (inv_param.solution_type == QUDA_MATPC_SOLUTION) {

      if (dslash_type == QUDA_TWISTED_MASS_DSLASH) {
        if (inv_param.twist_flavor != QUDA_TWIST_SINGLET) {
          tm_ndeg_matpc(spinorCheck, gauge, spinorOut, inv_param.kappa, inv_param.mu, inv_param.epsilon,
                        inv_param.matpc_type, 0, inv_param.cpu_prec, gauge_param);
        } else {
          tm_matpc(spinorCheck, gauge, spinorOut, inv_param.kappa, inv_param.mu, inv_param.twist_flavor,
                   inv_param.matpc_type, 0, inv_param.cpu_prec, gauge_param);
        }
      } else if (dslash_type == QUDA_TWISTED_CLOVER_DSLASH) {
        if (inv_param.twist_flavor != QUDA_TWIST_SINGLET) {
          tmc_ndeg_matpc(spinorCheck, gauge, clover, clover_inv, spinorOut, inv_param.kappa, inv_param.mu,
                         inv_param.epsilon, inv_param.matpc_type, 0, inv_param.cpu_prec, gauge_param);
        } else {
          tmc_matpc(spinorCheck, gauge, clover, clover_inv, spinorOut, inv_param.kappa, inv_param.mu,
                    inv_param.twist_flavor, inv_param.matpc_type, 0, inv_param.cpu_prec, gauge_param);
        }
      } else if (dslash_type == QUDA_WILSON_DSLASH) {
        wil_matpc(spinorCheck, gauge, spinorOut, inv_param.kappa, inv_param.matpc_type, 0, inv_param.cpu_prec,
                  gauge_param);
      } else if (dslash_type == QUDA_CLOVER_WILSON_DSLASH) {
        clover_matpc(spinorCheck, gauge, clover, clover_inv, spinorOut, inv_param.kappa, inv_param.matpc_type, 0,
                     inv_param.cpu_prec, gauge_param);
      } else {
        errorQuda("Unsupported dslash_type=%s", get_dslash_str(dslash_type));
      }

      if (inv_param.mass_normalization == QUDA_MASS_NORMALIZATION) {
        ax(0.25 / (inv_param.kappa * inv_param.kappa), spinorCheck, vol * spinor_site_size * inv_param.Ls,
           inv_param.cpu_prec);
      }

    } else if (inv_param.solution_type == QUDA_MATPCDAG_MATPC_SOLUTION) {

      void *spinorTmp = safe_malloc(vol * spinor_site_size * host_spinor_data_type_size * inv_param.Ls);
      ax(0, spinorCheck, vol * spinor_site_size * inv_param.Ls, inv_param.cpu_prec);

      if (dslash_type == QUDA_TWISTED_MASS_DSLASH) {
        if (inv_param.twist_flavor != QUDA_TWIST_SINGLET) {
          tm_ndeg_matpc(spinorTmp, gauge, spinorOut, inv_param.kappa, inv_param.mu, inv_param.epsilon,
                        inv_param.matpc_type, 0, inv_param.cpu_prec, gauge_param);
          tm_ndeg_matpc(spinorCheck, gauge, spinorTmp, inv_param.kappa, inv_param.mu, inv_param.epsilon,
                        inv_param.matpc_type, 1, inv_param.cpu_prec, gauge_param);
        } else {
          tm_matpc(spinorTmp, gauge, spinorOut, inv_param.kappa, inv_param.mu, inv_param.twist_flavor,
                   inv_param.matpc_type, 0, inv_param.cpu_prec, gauge_param);
          tm_matpc(spinorCheck, gauge, spinorTmp, inv_param.kappa, inv_param.mu, inv_param.twist_flavor,
                   inv_param.matpc_type, 1, inv_param.cpu_prec, gauge_param);
        }
      } else if (dslash_type == QUDA_TWISTED_CLOVER_DSLASH) {
        if (inv_param.twist_flavor != QUDA_TWIST_SINGLET) {
          tmc_ndeg_matpc(spinorTmp, gauge, clover, clover_inv, spinorOut, inv_param.kappa, inv_param.mu,
                         inv_param.epsilon, inv_param.matpc_type, 0, inv_param.cpu_prec, gauge_param);
          tmc_ndeg_matpc(spinorCheck, gauge, clover, clover_inv, spinorTmp, inv_param.kappa, inv_param.mu,
                         inv_param.epsilon, inv_param.matpc_type, 1, inv_param.cpu_prec, gauge_param);
        } else {
          tmc_matpc(spinorTmp, gauge, clover, clover_inv, spinorOut, inv_param.kappa, inv_param.mu,
                    inv_param.twist_flavor, inv_param.matpc_type, 0, inv_param.cpu_prec, gauge_param);
          tmc_matpc(spinorCheck, gauge, clover, clover_inv, spinorTmp, inv_param.kappa, inv_param.mu,
                    inv_param.twist_flavor, inv_param.matpc_type, 1, inv_param.cpu_prec, gauge_param);
        }
      } else if (dslash_type == QUDA_WILSON_DSLASH) {
        wil_matpc(spinorTmp, gauge, spinorOut, inv_param.kappa, inv_param.matpc_type, 0, inv_param.cpu_prec, gauge_param);
        wil_matpc(spinorCheck, gauge, spinorTmp, inv_param.kappa, inv_param.matpc_type, 1, inv_param.cpu_prec,
                  gauge_param);
      } else if (dslash_type == QUDA_CLOVER_WILSON_DSLASH) {
        clover_matpc(spinorTmp, gauge, clover, clover_inv, spinorOut, inv_param.kappa, inv_param.matpc_type, 0,
                     inv_param.cpu_prec, gauge_param);
        clover_matpc(spinorCheck, gauge, clover, clover_inv, spinorTmp, inv_param.kappa, inv_param.matpc_type, 1,
                     inv_param.cpu_prec, gauge_param);
      } else {
        errorQuda("Unsupported dslash_type=%s", get_dslash_str(dslash_type));
      }

      if (inv_param.mass_normalization == QUDA_MASS_NORMALIZATION) {
        errorQuda("Mass normalization %s not implemented", get_mass_normalization_str(inv_param.mass_normalization));
      }

      host_free(spinorTmp);
    } else {
      errorQuda("Solution type %s not implemented", get_solution_str(inv_param.solution_type));
    }

    mxpy(spinorIn, spinorCheck, vol * spinor_site_size * inv_param.Ls, inv_param.cpu_prec);
    auto nrm2 = norm_2(spinorCheck, vol * spinor_site_size * inv_param.Ls, inv_param.cpu_prec);
    auto src2 = norm_2(spinorIn, vol * spinor_site_size * inv_param.Ls, inv_param.cpu_prec);
    auto l2r = sqrt(nrm2 / src2);
    l2r_max = l2r;

    // The host residual above is the one of the system the solution_type describes,
    // over the whole lattice, which is what the host reference of the branches above
    // checks: it is formed from the solution the solve returned with the host operator
    // routines of the tests (see wil_matpc and the other host operator routines of the
    // branches), so it is a value the host code computed.  A solve does not always
    // invert that system, and never over the whole lattice when it is decomposed:
    //
    //   * a normop solve of a system A x = b inverts the normal system
    //     A^dag A x = A^dag b instead (the source is transformed first, see
    //     lib/solve.cpp), while the residual above is the one of A x = b, which the
    //     inverse of A^dag amplifies in the worst case (the tolerance of the tests
    //     allows for it, see the is_normal_residual factor of invert_test_gtest.hpp).
    //     The residual QUDA reports (QudaInvertParam::true_res, the value the host one
    //     is printed next to) is the one of the normal system, i.e. the two are not the
    //     same quantity for a normop solve: reproducing the normal system here would
    //     make the host column the residual of the operator of the solve itself, which
    //     the solve computes as well, i.e. the host check would agree with QUDA by
    //     construction instead of checking it with its own operator.  The check below
    //     therefore leaves the host value of a solve that carries no decomposition
    //     alone, while a normop solve that is decomposed is checked like any other
    //     decomposed solve (with the normal system of the restricted operator, see
    //     below), and
    //   * a decomposed solve inverts the operator restricted to the active domain of
    //     its decomposition, where the two systems differ as well: the solution of the
    //     restricted system is zero outside of the domain, so the whole-lattice
    //     residual of a decomposed solve is of the order of the inactive fraction of
    //     the source by construction (see set_params for the warning).
    //
    // Measure the residual of the system the solve did invert, on the domain it acted
    // on, with the operator of the solve: the host reference of the branches above is
    // that operator, since it drops no hop (see wil_dslash and the other host dslash
    // routines of the tests) while the operator of a decomposed solve drops the hops
    // that leave the active domain (see DDTime::doHopping and DDRedBlack::doHopping,
    // which the device kernels apply).  The two agree on the active domain when they
    // are applied to a field that is projected onto it, i.e. one that holds zero
    // outside: the hops the reference keeps that the solve drops then lead into zero.
    // This is what the projection of the fields of the check below is for, and it is
    // also how the operator of the solve reads its input: the hops it drops make the
    // inactive sites irrelevant.  A decomposed normop solve of a system A x = b takes
    // the two applies of its restricted operator, A^dag (P A (P x)) against A^dag (P b),
    // with the intermediate projected: the two applies of the solve form the restricted
    // composition by keeping their intermediate zero outside of the domain as well
    // (see lib/solve.cpp).
    //
    // The host reference is the operator of the solve there for every decomposition
    // the block-Schwarz solvers request except the red-black one whose two block
    // colours are active: its operator is block diagonal (it drops the hops between
    // the blocks, and they couple active sites there), so no single apply of the
    // coupled operator forms it.  The check forms that operator out of applies of the
    // host reference instead, one per block of the decomposition (see block_local and
    // apply_A below): the operator of the whole lattice, applied to a field that is
    // restricted to one block of the decomposition, is the operator of that block (the
    // hops the solve drops lead out of the block and back in from zero), and the
    // operator of the solve is the sum of the operators of its independent blocks.
    //
    // The fields of the check are restricted to the active domain with the projector
    // of the decomposition, applied on the host (projectDDHost, see dd_utils.h): it
    // zeroes the sites the solve holds no solution on (see lib/solve.cpp) with the
    // site test of the decomposition itself, i.e. the predicate the solvers and the
    // operators of a decomposed solve use (see DDTime::isZero and DDRedBlack::isZero
    // in domain_decomposition_helper.cuh), evaluated at the global coordinates of the
    // site.  The host source and the host residual are therefore restricted exactly
    // where the device projection of the solve restricts them, and the check needs no
    // device apply of the projector (projectDDQuda) to describe the system.
    const bool single_solve = inv_param.num_offset <= 1;
    const bool mat_solution
      = (inv_param.solution_type == QUDA_MAT_SOLUTION || inv_param.solution_type == QUDA_MATPC_SOLUTION);
    const bool normal_solve
      = (inv_param.solve_type == QUDA_NORMOP_SOLVE || inv_param.solve_type == QUDA_NORMOP_PC_SOLVE);
    // The decomposition the solve acts on, if it is a block-Schwarz solve: the
    // block-Schwarz cycles are implemented by the GCR, CA-GCR and MR solvers only
    // and act on a Schwarz-type decomposition only (see solve() in lib/solve.cpp,
    // which the three lines below mirror), whose fields - and therefore whose
    // operator and whose source - carry that decomposition.  Every other solve is
    // undecomposed, whatever the block sizes request (a preconditioner that is one
    // of the three decomposes itself, not the solve around it).  This is the
    // decomposition the solver projects its own fields with (see
    // SolverParam::block_schwarz_dd), i.e. the one the host projection below has to
    // reproduce and the one whose operator the check below forms: through the host
    // reference of the branches above wherever that is the operator of the solve on
    // the active domain (see host_operator), block by block where the operator of the
    // solve is block diagonal (see block_local), and through the interface otherwise,
    // which acts on the equivalent request of the solve (QudaInvertParam::dd, from
    // which the solver derives this decomposition, see SolverParam).
    const quda::SolverParam dparam(inv_param);
    const bool block_schwarz = (inv_param.inv_type == QUDA_GCR_INVERTER || inv_param.inv_type == QUDA_CA_GCR_INVERTER
                                || inv_param.inv_type == QUDA_MR_INVERTER)
      && dparam.do_block_schwarz();
    const quda::DDParam solve_dd = block_schwarz ? dparam.block_schwarz_dd() : quda::DDParam();
    // The system the check below describes, i.e. the one the host reference of the
    // branches above is not the one of: the system a decomposed solve inverts on the
    // active domain of its decomposition.  Every solve that carries no decomposition
    // keeps its host value, i.e. the value the branches formed with their host operator
    // from the solution the solve returned (the system of the solution_type over the
    // whole lattice, see above), while every solve that carries one is described below,
    // whatever its decomposition is.
    //
    // The check forms the residual of that system as
    //
    //   r_host = P (A x - b),
    //
    // the operator of the system applied by the host reference to the solution of the
    // solve, minus the source of that system (A^dag b for the normal system of a solve
    // of A x = b, see the comment above), of which the inactive sites of the
    // decomposition are taken out: P is the projector of the active domain, applied to
    // the two fields the check reads before the operator is (see projectDDHost below),
    // so that
    //
    //   x = P x    and    b = P b
    //
    // hold for them - as they do for the fields of the solve, which projects its source
    // onto the active domain and keeps its solution there, where the solution of the
    // restricted system is zero by definition (see solve() in lib/solve.cpp).  The
    // projection is idempotent, so the value of the check depends on neither what the
    // inactive sites hold nor on the region selection of the pattern: a decomposition
    // that keeps every site active (e.g. the time-based one whose pattern leaves no
    // slice inactive, see --dd-regions 0 without a frozen region) has the identity as
    // its projector, i.e. the check reduces to the whole-lattice residual of the system
    // of the solution_type there, which is the value the branches above form as well.
    const bool solve_check = single_solve && solve_dd.type != QUDA_DD_NO;

    // Whether the host reference of the branches above is the operator of the solve on
    // the active domain of its decomposition, i.e. whether the check below can form
    // the residual of the solve with it (see the comment above): the reference drops
    // no hop, so it is the operator of the solve wherever the hops it keeps that the
    // solve drops lead into the inactive sites, which hold zero (the fields of the
    // check are projected onto the domain, see projectDDHost below).  A decomposition
    // drops hops in three ways:
    //
    //   * a time-based one drops the hop into an inactive (frozen) slice and nothing
    //     else (see DDTime::doHopping: its spatial hops are kept and a time hop is
    //     dropped iff the slice it leads into is inactive): the reference is the
    //     operator of the solve
    //   * the red-black one with a single active block colour drops the hops between
    //     its blocks as well (no_block_hopping, which the block-Schwarz solvers
    //     request), but a hop changes the block index of one direction by one and the
    //     block colours alternate, so the block a hop from an active block leads into
    //     has the other colour, i.e. is inactive (see DDRedBlack::block_parity): the
    //     reference is the operator of the solve there as well
    //   * the red-black one with both block colours active drops the hops between its
    //     blocks too, i.e. between two active sites, so its operator is block
    //     diagonal: the check forms it block by block (see apply_A below), the sum of
    //     the operators of its blocks, each of which the host reference forms from a
    //     field restricted to that block - the hops the solve drops then lead out of
    //     that field and back in from zero
    //
    // The same holds for a decomposition that drops the spatial hopping (see
    // DD::no_spatial_hopping, which the block-Schwarz solvers do not request) and for
    // an operator the host reference does not implement (the distance
    // preconditioning, see useDistancePC, which enters the operator through the
    // distance weights the host dslash of the tests does not apply).
    //
    // The check applies the operator through the interface in those cases (MatQuda,
    // which attaches the decomposition of the solve to both of its fields, see
    // QudaInvertParam::dd, and forms one step of the operator of the solution type).
    // The operator is then the one of the solve, but it is formed on the device: the
    // check compares the solve against a residual the solve itself forms, i.e. it is
    // not independent of it (which is what the host reference is for).
    const bool block_decoupled
      = solve_dd.type == QUDA_DD_RED_BLACK && solve_dd.is(quda::DD::red_active) && solve_dd.is(quda::DD::black_active);
    const bool distance_pc = inv_param.distance_pc_alpha0 != 0.0 && inv_param.distance_pc_t0 >= 0;
    const bool host_operator = !solve_dd.is(quda::DD::no_spatial_hopping) && !distance_pc;
    // Whether the check below forms the operator of the solve block by block, i.e.
    // whether that operator hops within the blocks of the decomposition only and the
    // host reference forms it at all (see host_operator and the comment above): the
    // red-black decomposition whose blocks are independent (no_block_hopping, which
    // the block-Schwarz solvers request) with both of its block colours active.  A
    // decomposition with a single active block colour drops the same hops, but they
    // lead into the inactive blocks, where the fields of the solve hold zero (see
    // lib/solve.cpp): the projection of the fields of the check leaves the operator
    // of the solve there, and forming its blocks would give the same value (at the
    // cost of one apply per block), so the check keeps the single apply of the host
    // reference for that case.
    const bool block_local = host_operator && block_decoupled && solve_dd.is(quda::DD::no_block_hopping);

    if (solve_check) {
      // the parameters of the applies below: the ones of the solve, in place
      QudaInvertParam solve_param = inv_param;
      solve_param.num_offset = 0;
      solve_param.input_location = QUDA_CPU_FIELD_LOCATION;
      solve_param.output_location = QUDA_CPU_FIELD_LOCATION;
      // The decomposition the interface attaches to the fields of the applies that go
      // through it (see apply_A): the one of the parameters, unless the solve was
      // described by the legacy block sizes only.  set_params sets
      // QudaInvertParam::dd when the decomposition is requested through the interface
      // and leaves it unset otherwise, while the decomposition of the solve is the one
      // the legacy fields describe in that case as well (SolverParam derives the two
      // descriptions from each other, see its constructor): the equivalent request has
      // to be built from the decomposition of the solve then, otherwise the operator of
      // the interface would act on the undecomposed lattice (QudaInvertParam::dd is
      // turned into the site test of the operator, see dd_param and MatQuda).
      if (!host_operator && solve_param.dd.type == QUDA_DD_NO && solve_dd.type != QUDA_DD_NO) {
        int block_dim[QUDA_MAX_DIM];
        for (int i = 0; i < QUDA_MAX_DIM; i++) block_dim[i] = solve_dd.block_dim[i];
        if (solve_dd.type == QUDA_DD_RED_BLACK) {
          // the region selection of the red-black DD: which of the two block colours
          // are active (see block_schwarz_dd_request); its blocks are independent
          const int regions = solve_dd.is(quda::DD::red_active) && solve_dd.is(quda::DD::black_active) ? 0
            : (solve_dd.is(quda::DD::red_active) ? 1 : 2);
          solve_param.dd = quda::block_schwarz_dd_request(
            QUDA_DD_RED_BLACK, block_dim, regions, 0, 0,
            solve_dd.is(quda::DD::no_block_hopping) ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE);
        } else {
          // the region selection of the time-based DD is its case (see DDTimeCase); the
          // basic variant has every time slice active, i.e. no region to select, and
          // the even-odd case describes the same decomposition then (its frozen width
          // is zero for the basic variant)
          const int regions = solve_dd.type == QUDA_DD_TIME_BASIC ? static_cast<int>(quda::DDTimeCase::even_odd)
            : static_cast<int>(solve_dd.time_case);
          solve_param.dd = quda::block_schwarz_dd_request(QUDA_DD_TIME_EVEN_ODD, block_dim, regions,
                                                          solve_dd.time_frozen_width, solve_dd.time_offset);
        }
      }
      // the operator of the solve, A, and its adjoint, of which the normal system is
      // formed
      const QudaDagType dagger = inv_param.dagger;
      const QudaDagType dagger_adj = dagger == QUDA_DAG_NO ? QUDA_DAG_YES : QUDA_DAG_NO;
      // The operator of a preconditioned system is the preconditioned one, and that of
      // a MATDAG_MAT or MATPCDAG_MATPC system is the composition of two applies of it
      // (see apply_system).  These are the two things the interface reads from the
      // solution type as well (see setDiracParam and MatQuda), so the fallback of
      // apply_A describes the same operator.
      const bool pc = inv_param.solution_type == QUDA_MATPC_SOLUTION
        || inv_param.solution_type == QUDA_MATPCDAG_MATPC_SOLUTION;
      const bool composed = inv_param.solution_type == QUDA_MATDAG_MAT_SOLUTION
        || inv_param.solution_type == QUDA_MATPCDAG_MATPC_SOLUTION;

      // the fields of the check, in the layout of the fields of the solve
      quda::ColorSpinorParam cs_param;
      constructWilsonTestSpinorParam(&cs_param, &inv_param, &gauge_param);
      // the parity the sites of a preconditioned field have: a single-parity field
      // of a solve holds the sites of the parity its matpc_type implies (see
      // impliedParityFromMatPC, which the device fields the interface creates carry
      // as well), and the projection below classifies the sites with it
      cs_param.suggested_parity = quda::impliedParityFromMatPC(solve_param.matpc_type);
      // A x, the source of the system, a projected copy of either of the two (the
      // applies below take a projected field, see there) and the intermediate of the
      // two applies a composed system is formed of
      quda::ColorSpinorField spinorAx(cs_param), spinorSrc(cs_param), spinorProj(cs_param), spinorTmp(cs_param);
      // the input and the output of a block-local apply below: the input restricted to
      // a block of the decomposition and the operator applied to it, restricted to the
      // same block as well (see apply_A)
      quda::ColorSpinorField spinorBlock(cs_param), spinorBlockOut(cs_param);
      const int len = vol * spinor_site_size * inv_param.Ls;

      // One step of the operator of the solve as the host reference of the branches
      // above forms it: the host routine of the operator, applied in the normal
      // (QUDA_DAG_NO) and the daggered (QUDA_DAG_YES) form.  The routine drops no hop,
      // i.e. it is the operator of the whole lattice: apply_A below restricts it to
      // where the operator of the solve drops hops.
      auto apply_host = [&](void *out, const void *in, QudaDagType dag, bool pc_step) {
        const int d = dag == QUDA_DAG_YES ? 1 : 0;
        if (dslash_type == QUDA_TWISTED_MASS_DSLASH) {
          if (inv_param.twist_flavor == QUDA_TWIST_SINGLET) {
            if (pc_step)
              tm_matpc(out, gauge, in, inv_param.kappa, inv_param.mu, inv_param.twist_flavor, inv_param.matpc_type, d,
                       inv_param.cpu_prec, gauge_param);
            else
              tm_mat(out, gauge, in, inv_param.kappa, inv_param.mu, inv_param.twist_flavor, d, inv_param.cpu_prec,
                     gauge_param);
          } else if (pc_step) {
            tm_ndeg_matpc(out, gauge, in, inv_param.kappa, inv_param.mu, inv_param.epsilon, inv_param.matpc_type, d,
                          inv_param.cpu_prec, gauge_param);
          } else {
            tm_ndeg_mat(out, gauge, in, inv_param.kappa, inv_param.mu, inv_param.epsilon, d, inv_param.cpu_prec,
                        gauge_param);
          }
        } else if (dslash_type == QUDA_TWISTED_CLOVER_DSLASH) {
          if (inv_param.twist_flavor == QUDA_TWIST_SINGLET) {
            if (pc_step)
              tmc_matpc(out, gauge, clover, clover_inv, in, inv_param.kappa, inv_param.mu, inv_param.twist_flavor,
                        inv_param.matpc_type, d, inv_param.cpu_prec, gauge_param);
            else
              tmc_mat(out, gauge, clover, in, inv_param.kappa, inv_param.mu, inv_param.twist_flavor, d,
                      inv_param.cpu_prec, gauge_param);
          } else if (pc_step) {
            tmc_ndeg_matpc(out, gauge, clover, clover_inv, in, inv_param.kappa, inv_param.mu, inv_param.epsilon,
                           inv_param.matpc_type, d, inv_param.cpu_prec, gauge_param);
          } else {
            tmc_ndeg_mat(out, gauge, clover, in, inv_param.kappa, inv_param.mu, inv_param.epsilon, d,
                         inv_param.cpu_prec, gauge_param);
          }
        } else if (dslash_type == QUDA_WILSON_DSLASH) {
          if (pc_step)
            wil_matpc(out, gauge, in, inv_param.kappa, inv_param.matpc_type, d, inv_param.cpu_prec, gauge_param);
          else
            wil_mat(out, gauge, in, inv_param.kappa, d, inv_param.cpu_prec, gauge_param);
        } else if (dslash_type == QUDA_CLOVER_WILSON_DSLASH) {
          if (pc_step)
            clover_matpc(out, gauge, clover, clover_inv, in, inv_param.kappa, inv_param.matpc_type, d,
                         inv_param.cpu_prec, gauge_param);
          else
            clover_mat(out, gauge, clover, in, inv_param.kappa, d, inv_param.cpu_prec, gauge_param);
        } else {
          errorQuda("Unsupported dslash_type=%s", get_dslash_str(dslash_type));
        }
      };

      // One step of the operator of the solve, A for a MAT system and A_pc for a MATPC
      // one, applied to a host field in the normal (QUDA_DAG_NO) and the daggered
      // (QUDA_DAG_YES) form, with the mass normalization of the system applied.  The
      // host reference of the branches above forms it wherever that is the operator of
      // the solve on the active domain of its decomposition (see host_operator), block
      // by block where the operator hops within the blocks of the decomposition only
      // (see block_local), and the interface forms it otherwise: MatQuda applies one
      // step of the operator of the solution type as well (see setDiracParam, which
      // turns the two solution types into whether the fields are preconditioned) and
      // scales its output by the same factor (see MatQuda), so the two describe the
      // same operator.
      auto apply_A = [&](void *out, const void *in, QudaDagType dag, bool pc_step) {
        if (!host_operator) {
          QudaInvertParam param = solve_param;
          param.solution_type = pc_step ? QUDA_MATPC_SOLUTION : QUDA_MAT_SOLUTION;
          param.dagger = dag;
          // the interface reads its input, so the constness of the host fields of the
          // check is not part of its interface
          MatQuda(out, const_cast<void *>(in), &param);
          return;
        }

        if (block_local) {
          // The blocks of the decomposition, as the operator of the solve forms them
          // (see DDRedBlack::block_parity and DDRedBlack::on_border): the block of a
          // site is its coordinate divided by the block size, per direction, in the
          // global lattice the decomposition is defined in.  A rank therefore holds a
          // part of every block, and a direction whose block size is zero is not
          // decomposed at all, i.e. its whole extent is one block.
          int nblock[4], nblock_total = 1;
          for (int i = 0; i < 4; i++) {
            // the blocks of the direction: the last one is a partial block where the
            // block size does not divide the extent, which the integer division of
            // the block index of a site above does as well
            const int extent = Z[i] * comm_dim(i);
            nblock[i] = solve_dd.block_dim[i] > 0 ? (extent + solve_dd.block_dim[i] - 1) / solve_dd.block_dim[i] : 1;
            nblock_total *= nblock[i];
          }

          // The operator of the solve is the sum of the operators of its blocks: it
          // hops within a block only (no_block_hopping, see DDRedBlack::doHopping), so
          // the operator of the whole lattice applied to a field that is zero outside
          // of one block, taken on that block as well, is the operator of that block -
          // the hops the solve drops lead out of the block the apply acts on and back
          // in from zero, while the hops it keeps are the ones within the block.  The
          // blocks are independent of one another, so their sum is the operator of the
          // solve - and so is the composition of two of these applies, which the
          // normal system and the composed one are formed of: the summands of the two
          // applies do not mix the blocks (each one acts within one block).
          ax(0, out, len, inv_param.cpu_prec);
          for (int n = 0; n < nblock_total; n++) {
            // the block the apply acts on: its index per direction, decoded from the
            // number the loop enumerates the blocks with (the first direction is the
            // fastest one)
            int block[4];
            int rest = n;
            for (int i = 0; i < 4; i++) {
              block[i] = rest % nblock[i];
              rest /= nblock[i];
            }

            // the block-local apply: the input restricted to the block, the host
            // routine applied to it and its output restricted to that block as well
            memcpy(spinorBlock.data(), in, spinorAx.Bytes());
            projectDDBlockHost(spinorBlock, solve_dd, block);
            apply_host(spinorBlockOut.data(), spinorBlock.data(), dag, pc_step);
            projectDDBlockHost(spinorBlockOut, solve_dd, block);
            axpy(1.0, spinorBlockOut.data(), out, len, inv_param.cpu_prec);
          }
        } else {
          apply_host(out, in, dag, pc_step);
        }

        // the mass normalization of the system, as the branches above and MatQuda apply
        // it: A by 1/2kappa and the preconditioned A_pc by 1/(2kappa)^2, or by 1/2kappa
        // as well under the asymmetric normalization
        if (inv_param.mass_normalization == QUDA_MASS_NORMALIZATION) {
          ax(pc_step ? 0.25 / (inv_param.kappa * inv_param.kappa) : 0.5 / inv_param.kappa, out, len,
             inv_param.cpu_prec);
        } else if (inv_param.mass_normalization == QUDA_ASYMMETRIC_MASS_NORMALIZATION) {
          ax(0.5 / inv_param.kappa, out, len, inv_param.cpu_prec);
        }
      };

      // The operator of the solution_type system applied to a host field: A (MAT), A_pc
      // (MATPC) or the composition A^dag A (MATDAG_MAT) or A_pc^dag A_pc
      // (MATPCDAG_MATPC) of two applies of it, which the branches above form the same
      // way.  The composition is self-adjoint, i.e. its daggered form is the operator
      // itself (which is why the branches above form it whatever the dagger of the
      // parameters is), and its intermediate is projected: the operator the solve
      // applies is the two-step one (Dirac*::MdagM, which attaches the decomposition
      // of the solve to its temporary and whose two applies zero their inactive
      // output, see lib/dirac_wilson.cpp), so the reads of the daggered apply from
      // the inactive sites are the ones of zero, exactly as they are in that
      // operator.  Where the host reference forms the applies (host_operator) the
      // projection of the intermediate is what makes them the restricted operator.
      auto apply_system = [&](void *out, const void *in, QudaDagType dag) {
        if (composed) {
          apply_A(spinorTmp.data(), in, QUDA_DAG_NO, pc);
          projectDDHost(spinorTmp, solve_dd);
          apply_A(out, spinorTmp.data(), QUDA_DAG_YES, pc);
        } else {
          apply_A(out, in, dag, pc);
        }
      };

      // The source of the inverted system: A^dag b for the normal system of a solve of
      // A x = b, b itself otherwise, restricted to the active domain of the
      // decomposition (the solve holds no source outside of it, see lib/solve.cpp, and
      // the applies below take a projected field).
      memcpy(spinorSrc.data(), spinorIn, spinorAx.Bytes());
      projectDDHost(spinorSrc, solve_dd); // b = P b, see above
      if (normal_solve && mat_solution) {
        // A^dag (P b): the adjoint of the operator of the solve, applied to the
        // projected source, of which the operator zeroes the inactive sites as well
        memcpy(spinorProj.data(), spinorSrc.data(), spinorAx.Bytes());
        apply_A(spinorSrc.data(), spinorProj.data(), dagger_adj, pc);
        projectDDHost(spinorSrc, solve_dd);
      }

      // A x, and A^dag (A x) for the normal system: the operator acts on the projected
      // solution (the solve holds no solution outside of the active domain, see
      // lib/solve.cpp, and the operator does not read those sites either), and the
      // intermediate of the normal system is projected as well, exactly as the two
      // applies of the solve leave it
      memcpy(spinorProj.data(), spinorOut, spinorAx.Bytes());
      projectDDHost(spinorProj, solve_dd); // x = P x, see above
      apply_system(spinorAx.data(), spinorProj.data(), dagger);
      if (normal_solve && mat_solution) {
        projectDDHost(spinorAx, solve_dd);
        memcpy(spinorProj.data(), spinorAx.data(), spinorAx.Bytes());
        apply_system(spinorAx.data(), spinorProj.data(), dagger_adj);
      }

      // r = A x - source, of which the inactive sites of the decomposition are
      // taken out (the solve holds no solution there): both sides of the ratio
      // below are restricted to the active domain
      axpy(-1.0, spinorSrc.data(), spinorAx.data(), len, inv_param.cpu_prec);
      projectDDHost(spinorAx, solve_dd); // r = P (A x - b), see above

      auto nrm2_solve = norm_2(spinorAx.data(), len, inv_param.cpu_prec);
      auto src2_solve = norm_2(spinorSrc.data(), len, inv_param.cpu_prec);
      l2r_solve = sqrt(nrm2_solve / src2_solve);
      l2r_max = l2r_solve; // the residual of the system the solve inverted

      // its heavy-quark residual, in the convention of the solvers: the per-site
      // average of ||r||^2/||x||^2, of which the sites outside of the active domain
      // are taken out (see hq_residual), where the solve holds no solution and the
      // reduction counts the hard-wired 1.0 instead (see hq_residual_active)
      auto hq2 = inv_param.cpu_prec == QUDA_DOUBLE_PRECISION ?
        hq_residual<double>(spinorOut, spinorAx.data(), vol, static_cast<int>(spinor_site_size * inv_param.Ls)) :
        hq_residual<float>(spinorOut, spinorAx.data(), vol, static_cast<int>(spinor_site_size * inv_param.Ls));
      hq_solve = sqrt(quda::hq_residual_active(solve_dd, hq2));
    }

    // The residual of the system the solve inverts, which is the value the caller
    // checks against the tolerance (see l2r_max): the host reference of the branches
    // above for a solve that carries no decomposition, i.e. the solution_type system
    // over the whole lattice (its host value, computed with the host operator routines
    // from the solution the solve returned), and the check above for the system a solve
    // that carries a decomposition inverts on the active domain of that decomposition.
    printfQuda("Residuals: (L2 relative) tol %9.6e, QUDA = %9.6e, host = %9.6e; (heavy-quark) tol %9.6e, QUDA = %9.6e\n",
               inv_param.tol, inv_param.true_res[src_idx], l2r_max, inv_param.tol_hq, inv_param.true_res_hq[src_idx]);
  }

  return {l2r_max, hq_solve};
}

double verifyWilsonTypeEigenvector(void *spinor, double _Complex lambda, int i, QudaGaugeParam &gauge_param,
                                   QudaEigParam &eig_param, void **gauge, void *clover, void *clover_inv)
{
  using complex = std::complex<double>;
  bool use_pc = (eig_param.use_pc == QUDA_BOOLEAN_TRUE ? true : false);
  bool normop = (eig_param.use_norm_op == QUDA_BOOLEAN_TRUE ? true : false);
  int vol = (use_pc ? Vh : V);

  QudaInvertParam inv_param = *(eig_param.invert_param);
  int Ls = inv_param.Ls;
  double mass = inv_param.mass;
  double kappa = inv_param.kappa;
  double epsilon = inv_param.epsilon;
  double mu = inv_param.mu;
  QudaPrecision cpu_prec = inv_param.cpu_prec;
  QudaTwistFlavorType twist_flavor = inv_param.twist_flavor;
  QudaMatPCType matpc_type = inv_param.matpc_type;
  int dagger = inv_param.dagger == QUDA_DAG_YES ? 1 : 0;
  int dagger_opposite = dagger == 1 ? 0 : 1;

  int spinor_length = vol * spinor_site_size * Ls;

  // ONLY WILSON/CLOVER/TWISTED/DWF TYPES
  if (eig_param.invert_param->mass_normalization == QUDA_MASS_NORMALIZATION) {
    errorQuda("Mass normalization %s not implemented",
              get_mass_normalization_str(eig_param.invert_param->mass_normalization));
  }

  void *spinorTmp = safe_malloc(vol * spinor_site_size * host_spinor_data_type_size * Ls);
  void *spinorTmp2 = safe_malloc(vol * spinor_site_size * host_spinor_data_type_size * Ls);

  switch (dslash_type) {
  case QUDA_DOMAIN_WALL_DSLASH: {
    if (use_pc) {
      dw_matpc(spinorTmp, gauge, spinor, kappa5, matpc_type, dagger, cpu_prec, gauge_param, mass);
      if (normop)
        dw_matpc(spinorTmp2, gauge, spinorTmp, kappa5, matpc_type, dagger_opposite, cpu_prec, gauge_param, mass);
    } else {
      dw_mat(spinorTmp, gauge, spinor, kappa5, dagger, cpu_prec, gauge_param, mass);
      if (normop) dw_mat(spinorTmp2, gauge, spinorTmp, kappa5, dagger_opposite, cpu_prec, gauge_param, mass);
    }
    break;
  }
  case QUDA_DOMAIN_WALL_4D_DSLASH: {
    if (use_pc) {
      dw_4d_matpc(spinorTmp, gauge, spinor, kappa5, matpc_type, dagger, cpu_prec, gauge_param, mass);
      if (normop)
        dw_4d_matpc(spinorTmp, gauge, spinor, kappa5, matpc_type, dagger_opposite, cpu_prec, gauge_param, mass);
    } else {
      dw_4d_mat(spinorTmp, gauge, spinor, kappa5, dagger, cpu_prec, gauge_param, mass);
      if (normop) dw_4d_mat(spinorTmp, gauge, spinor, kappa5, dagger_opposite, cpu_prec, gauge_param, mass);
    }
    break;
  }
  case QUDA_MOBIUS_DWF_DSLASH: {
    std::vector<complex> kappa_b(Lsdim), kappa_c(Lsdim), b5(Lsdim), c5(Lsdim);
    for (int xs = 0; xs < Lsdim; xs++) {
      kappa_b[xs] = 1.0 / (2.0 * (static_cast<complex>(inv_param.b_5[xs]) * (4.0 + inv_param.m5) + 1.0));
      kappa_c[xs] = 1.0 / (2.0 * (static_cast<complex>(inv_param.c_5[xs]) * (4.0 + inv_param.m5) - 1.0));
      b5[xs] = static_cast<complex>(inv_param.b_5[xs]);
      c5[xs] = static_cast<complex>(inv_param.c_5[xs]);
    }
    if (use_pc) {
      mdw_matpc(spinorTmp, gauge, spinor, kappa_b, kappa_c, matpc_type, dagger, cpu_prec, gauge_param, mass, b5, c5);
      if (normop)
        mdw_matpc(spinorTmp2, gauge, spinorTmp, kappa_b, kappa_c, matpc_type, dagger_opposite, cpu_prec, gauge_param,
                  mass, b5, c5);
    } else {
      mdw_mat(spinorTmp, gauge, spinor, kappa_b, kappa_c, dagger, cpu_prec, gauge_param, mass, b5, c5);
      if (normop)
        mdw_mat(spinorTmp2, gauge, spinorTmp, kappa_b, kappa_c, dagger_opposite, cpu_prec, gauge_param, mass, b5, c5);
    }
    break;
  }
  case QUDA_MOBIUS_DWF_EOFA_DSLASH: {
    if (use_pc) {
      mdw_eofa_matpc(spinorTmp, gauge, spinor, matpc_type, dagger, cpu_prec, gauge_param, mass, inv_param.m5,
                     std::real(static_cast<complex>(inv_param.b_5[0])), std::real(static_cast<complex>(inv_param.c_5[0])),
                     inv_param.mq1, inv_param.mq2, inv_param.mq3, inv_param.eofa_pm, inv_param.eofa_shift);
      if (normop)
        mdw_eofa_matpc(spinorTmp2, gauge, spinorTmp, matpc_type, dagger_opposite, cpu_prec, gauge_param, mass,
                       inv_param.m5, std::real(static_cast<complex>(inv_param.b_5[0])),
                       std::real(static_cast<complex>(inv_param.c_5[0])), inv_param.mq1, inv_param.mq2, inv_param.mq3,
                       inv_param.eofa_pm, inv_param.eofa_shift);
    } else {
      mdw_eofa_mat(spinorTmp, gauge, spinor, dagger, cpu_prec, gauge_param, mass, inv_param.m5,
                   std::real(static_cast<complex>(inv_param.b_5[0])), std::real(static_cast<complex>(inv_param.c_5[0])),
                   inv_param.mq1, inv_param.mq2, inv_param.mq3, inv_param.eofa_pm, inv_param.eofa_shift);
      if (normop)
        mdw_eofa_mat(spinorTmp2, gauge, spinorTmp, dagger_opposite, cpu_prec, gauge_param, mass, inv_param.m5,
                     std::real(static_cast<complex>(inv_param.b_5[0])), std::real(static_cast<complex>(inv_param.c_5[0])),
                     inv_param.mq1, inv_param.mq2, inv_param.mq3, inv_param.eofa_pm, inv_param.eofa_shift);
    }
    break;
  }
  case QUDA_TWISTED_MASS_DSLASH: {
    if (twist_flavor != QUDA_TWIST_SINGLET) {
      if (use_pc) {
        tm_ndeg_matpc(spinorTmp, gauge, spinor, kappa, mu, epsilon, matpc_type, dagger, cpu_prec, gauge_param);
        if (normop)
          tm_ndeg_matpc(spinorTmp2, gauge, spinorTmp, kappa, mu, epsilon, matpc_type, dagger_opposite, cpu_prec,
                        gauge_param);
      } else {
        tm_ndeg_mat(spinorTmp, gauge, spinor, kappa, mu, epsilon, dagger, cpu_prec, gauge_param);
        if (normop)
          tm_ndeg_mat(spinorTmp2, gauge, spinorTmp, kappa, mu, epsilon, dagger_opposite, cpu_prec, gauge_param);
      }
    } else {
      if (use_pc) {
        tm_matpc(spinorTmp, gauge, spinor, kappa, mu, twist_flavor, matpc_type, dagger, cpu_prec, gauge_param);
        if (normop)
          tm_matpc(spinorTmp2, gauge, spinorTmp, kappa, mu, twist_flavor, matpc_type, dagger_opposite, cpu_prec,
                   gauge_param);
      } else {
        tm_mat(spinorTmp, gauge, spinor, kappa, mu, twist_flavor, dagger, cpu_prec, gauge_param);
        if (normop)
          tm_mat(spinorTmp2, gauge, spinorTmp, kappa, mu, twist_flavor, dagger_opposite, cpu_prec, gauge_param);
      }
    }
    break;
  }
  case QUDA_TWISTED_CLOVER_DSLASH: {
    if (twist_flavor != QUDA_TWIST_SINGLET) {
      if (use_pc) {
        tmc_ndeg_matpc(spinorTmp, gauge, clover, clover_inv, spinor, kappa, mu, epsilon, matpc_type, dagger, cpu_prec,
                       gauge_param);
        if (normop)
          tmc_ndeg_matpc(spinorTmp2, gauge, clover, clover_inv, spinorTmp, kappa, mu, epsilon, matpc_type,
                         dagger_opposite, cpu_prec, gauge_param);
      } else {
        tmc_ndeg_mat(spinorTmp, gauge, clover, spinor, kappa, mu, epsilon, dagger, cpu_prec, gauge_param);
        if (normop)
          tmc_ndeg_mat(spinorTmp2, gauge, clover, spinorTmp, kappa, mu, epsilon, dagger_opposite, cpu_prec, gauge_param);
      }
    } else {
      if (use_pc) {
        tmc_matpc(spinorTmp, gauge, clover, clover_inv, spinor, kappa, mu, twist_flavor, matpc_type, dagger, cpu_prec,
                  gauge_param);
        if (normop)
          tmc_matpc(spinorTmp2, gauge, clover, clover_inv, spinorTmp, kappa, mu, twist_flavor, matpc_type,
                    dagger_opposite, cpu_prec, gauge_param);
      } else {
        tmc_mat(spinorTmp, gauge, clover, spinor, kappa, mu, twist_flavor, dagger, cpu_prec, gauge_param);
        if (normop)
          tmc_mat(spinorTmp2, gauge, clover, spinorTmp, kappa, mu, twist_flavor, dagger_opposite, cpu_prec, gauge_param);
      }
    }
    break;
  }
  case QUDA_WILSON_DSLASH: {
    if (use_pc) {
      wil_matpc(spinorTmp, gauge, spinor, kappa, matpc_type, dagger, cpu_prec, gauge_param);
      if (normop) wil_matpc(spinorTmp2, gauge, spinorTmp, kappa, matpc_type, dagger_opposite, cpu_prec, gauge_param);
    } else {
      wil_mat(spinorTmp, gauge, spinor, kappa, dagger, cpu_prec, gauge_param);
      if (normop) wil_mat(spinorTmp2, gauge, spinorTmp, kappa, dagger_opposite, cpu_prec, gauge_param);
    }
    break;
  }
  case QUDA_CLOVER_WILSON_DSLASH: {
    if (use_pc) {
      clover_matpc(spinorTmp, gauge, clover, clover_inv, spinor, kappa, matpc_type, dagger, cpu_prec, gauge_param);
      if (normop)
        clover_matpc(spinorTmp2, gauge, clover, clover_inv, spinorTmp, kappa, matpc_type, dagger_opposite, cpu_prec,
                     gauge_param);
    } else {
      clover_mat(spinorTmp, gauge, clover, spinor, kappa, dagger, cpu_prec, gauge_param);
      if (normop) clover_mat(spinorTmp2, gauge, clover, spinorTmp, kappa, dagger_opposite, cpu_prec, gauge_param);
    }
    break;
  }
  default: errorQuda("Action not supported");
  }

  // Compute M * x - \lambda * x
  double nrm2, src2, l2r;
  if (normop) {
    caxpy(-lambda, spinor, spinorTmp2, spinor_length, cpu_prec);
    nrm2 = norm_2(spinorTmp2, spinor_length, cpu_prec);
  } else {
    caxpy(-lambda, spinor, spinorTmp, spinor_length, cpu_prec);
    nrm2 = norm_2(spinorTmp, spinor_length, cpu_prec);
  }

  src2 = norm_2(spinor, spinor_length, cpu_prec);
  l2r = sqrt(nrm2 / src2);

  printfQuda("Eigenvector %4d: tol %.2e, host residual = %.15e\n", i, eig_param.tol, l2r);

  host_free(spinorTmp);
  host_free(spinorTmp2);
  return l2r;
}

double verifyWilsonTypeSingularVector(void *spinor_left, void *spinor_right, double _Complex sigma, int i,
                                      QudaGaugeParam &gauge_param, QudaEigParam &eig_param, void **gauge, void *clover,
                                      void *clover_inv)
{
  using complex = std::complex<double>;
  bool use_pc = (eig_param.use_pc == QUDA_BOOLEAN_TRUE ? true : false);
  int vol = (use_pc ? Vh : V);

  QudaInvertParam inv_param = *(eig_param.invert_param);
  int Ls = inv_param.Ls;
  double mass = inv_param.mass;
  double kappa = inv_param.kappa;
  double epsilon = inv_param.epsilon;
  double mu = inv_param.mu;
  QudaPrecision cpu_prec = inv_param.cpu_prec;
  QudaTwistFlavorType twist_flavor = inv_param.twist_flavor;
  QudaMatPCType matpc_type = inv_param.matpc_type;
  int dagger = inv_param.dagger == QUDA_DAG_YES ? 1 : 0;

  int spinor_length = vol * spinor_site_size * Ls;

  // ONLY WILSON/CLOVER/TWISTED/DWF TYPES
  if (eig_param.invert_param->mass_normalization == QUDA_MASS_NORMALIZATION) {
    errorQuda("Mass normalization %s not implemented",
              get_mass_normalization_str(eig_param.invert_param->mass_normalization));
  }

  void *spinorTmp = safe_malloc(vol * spinor_site_size * host_spinor_data_type_size * Ls);

  switch (dslash_type) {
  case QUDA_DOMAIN_WALL_DSLASH: {
    if (use_pc)
      dw_matpc(spinorTmp, gauge, spinor_left, kappa5, matpc_type, dagger, cpu_prec, gauge_param, mass);
    else
      dw_mat(spinorTmp, gauge, spinor_left, kappa5, dagger, cpu_prec, gauge_param, mass);
    break;
  }
  case QUDA_DOMAIN_WALL_4D_DSLASH: {
    if (use_pc)
      dw_4d_matpc(spinorTmp, gauge, spinor_left, kappa5, matpc_type, dagger, cpu_prec, gauge_param, mass);
    else
      dw_4d_mat(spinorTmp, gauge, spinor_left, kappa5, dagger, cpu_prec, gauge_param, mass);
    break;
  }
  case QUDA_MOBIUS_DWF_DSLASH: {
    std::vector<complex> kappa_b(Lsdim), kappa_c(Lsdim), b5(Lsdim), c5(Lsdim);
    for (int xs = 0; xs < Lsdim; xs++) {
      kappa_b[xs] = 1.0 / (2.0 * (static_cast<complex>(inv_param.b_5[xs]) * (4.0 + inv_param.m5) + 1.0));
      kappa_c[xs] = 1.0 / (2.0 * (static_cast<complex>(inv_param.c_5[xs]) * (4.0 + inv_param.m5) - 1.0));
      b5[xs] = static_cast<complex>(inv_param.b_5[xs]);
      c5[xs] = static_cast<complex>(inv_param.c_5[xs]);
    }
    if (use_pc)
      mdw_matpc(spinorTmp, gauge, spinor_left, kappa_b, kappa_c, matpc_type, dagger, cpu_prec, gauge_param, mass, b5, c5);
    else
      mdw_mat(spinorTmp, gauge, spinor_left, kappa_b, kappa_c, dagger, cpu_prec, gauge_param, mass, b5, c5);
    break;
  }
  case QUDA_MOBIUS_DWF_EOFA_DSLASH: {
    if (use_pc)
      mdw_eofa_matpc(spinorTmp, gauge, spinor_left, matpc_type, dagger, cpu_prec, gauge_param, mass, inv_param.m5,
                     std::real(static_cast<complex>(inv_param.b_5[0])), std::real(static_cast<complex>(inv_param.c_5[0])),
                     inv_param.mq1, inv_param.mq2, inv_param.mq3, inv_param.eofa_pm, inv_param.eofa_shift);
    else
      mdw_eofa_mat(spinorTmp, gauge, spinor_left, dagger, cpu_prec, gauge_param, mass, inv_param.m5,
                   std::real(static_cast<complex>(inv_param.b_5[0])), std::real(static_cast<complex>(inv_param.c_5[0])),
                   inv_param.mq1, inv_param.mq2, inv_param.mq3, inv_param.eofa_pm, inv_param.eofa_shift);
    break;
  }
  case QUDA_TWISTED_MASS_DSLASH: {
    if (twist_flavor != QUDA_TWIST_SINGLET) {
      if (use_pc)
        tm_ndeg_matpc(spinorTmp, gauge, spinor_left, kappa, mu, epsilon, matpc_type, dagger, cpu_prec, gauge_param);
      else
        tm_ndeg_mat(spinorTmp, gauge, spinor_left, kappa, mu, epsilon, dagger, cpu_prec, gauge_param);
    } else {
      if (use_pc)
        tm_matpc(spinorTmp, gauge, spinor_left, kappa, mu, twist_flavor, matpc_type, dagger, cpu_prec, gauge_param);
      else
        tm_mat(spinorTmp, gauge, spinor_left, kappa, mu, twist_flavor, dagger, cpu_prec, gauge_param);
    }
    break;
  }
  case QUDA_TWISTED_CLOVER_DSLASH: {
    if (twist_flavor != QUDA_TWIST_SINGLET) {
      if (use_pc)
        tmc_ndeg_matpc(spinorTmp, gauge, clover, clover_inv, spinor_left, kappa, mu, epsilon, matpc_type, dagger,
                       cpu_prec, gauge_param);
      else
        tmc_ndeg_mat(spinorTmp, gauge, spinor_left, clover, kappa, mu, epsilon, dagger, cpu_prec, gauge_param);
    } else {
      if (use_pc)
        tmc_matpc(spinorTmp, gauge, clover, clover_inv, spinor_left, kappa, mu, twist_flavor, matpc_type, dagger,
                  cpu_prec, gauge_param);
      else
        tmc_mat(spinorTmp, gauge, spinor_left, clover, kappa, mu, twist_flavor, dagger, cpu_prec, gauge_param);
    }
    break;
  }
  case QUDA_WILSON_DSLASH: {
    if (use_pc)
      wil_matpc(spinorTmp, gauge, spinor_left, kappa, matpc_type, dagger, cpu_prec, gauge_param);
    else
      wil_mat(spinorTmp, gauge, spinor_left, kappa, dagger, cpu_prec, gauge_param);
    break;
  }
  case QUDA_CLOVER_WILSON_DSLASH: {
    if (use_pc)
      clover_matpc(spinorTmp, gauge, clover, clover_inv, spinor_left, kappa, matpc_type, dagger, cpu_prec, gauge_param);
    else
      clover_mat(spinorTmp, gauge, clover, spinor_left, kappa, dagger, cpu_prec, gauge_param);
    break;
  }
  default: errorQuda("Action not supported");
  }

  // Compute M * x_left - \sigma * x_right
  caxpy(-sigma, spinor_right, spinorTmp, spinor_length, cpu_prec);
  auto nrm2 = norm_2(spinorTmp, spinor_length, cpu_prec);
  auto src2 = norm_2(spinor_left, spinor_length, cpu_prec);
  auto l2r = sqrt(nrm2 / src2);

  printfQuda("Singular vector pair %4d: tol %.2e, host residual = %.15e\n", i, eig_param.tol, l2r);

  host_free(spinorTmp);
  return l2r;
}

std::array<real_t, 2> verifyStaggeredInversion(quda::ColorSpinorField &in, quda::ColorSpinorField &out,
                                               quda::GaugeField &fat_link, quda::GaugeField &long_link,
                                               QudaInvertParam &inv_param, int laplace3D, int src_idx)
{
  std::vector<quda::ColorSpinorField> out_vector(1);
  out_vector[0] = out;
  return verifyStaggeredInversion(in, out_vector, fat_link, long_link, inv_param, laplace3D, src_idx);
}

std::array<real_t, 2> verifyStaggeredInversion(quda::ColorSpinorField &in,
                                               std::vector<quda::ColorSpinorField> &out_vector,
                                               quda::GaugeField &fat_link, quda::GaugeField &long_link,
                                               QudaInvertParam &inv_param, int laplace3D, int src_idx)
{
  int dagger = inv_param.dagger == QUDA_DAG_YES ? 1 : 0;
  double l2r_max = 0.0;
  real_t hqr_max = 0.0;

  // Create temporary spinors
  quda::ColorSpinorParam csParam(in);
  quda::ColorSpinorField ref(csParam);

  if (multishift > 1) {
    if (dslash_type == QUDA_LAPLACE_DSLASH) errorQuda("Multishift solves do not support the laplace operator (yet)");

    if (inv_param.solution_type != QUDA_MATPC_SOLUTION)
      errorQuda("Invalid staggered multishift solution type %d, expected QUDA_MATPC_SOLUTION", inv_param.solution_type);

    // Check the mat_pc type and make sure it's sane
    QudaParity parity = QUDA_INVALID_PARITY;
    switch (inv_param.matpc_type) {
    case QUDA_MATPC_EVEN_EVEN: parity = QUDA_EVEN_PARITY; break;
    case QUDA_MATPC_ODD_ODD: parity = QUDA_ODD_PARITY; break;
    default: errorQuda("Unexpected matpc_type %s", get_matpc_str(inv_param.matpc_type)); break;
    }

    for (int i = 0; i < multishift; i++) {
      auto &out = out_vector[i];
      double mass = 0.5 * sqrt(inv_param.offset[i]);
      stag_matpc(ref, fat_link, long_link, out, mass, 0, parity, dslash_type, laplace3D);

      mxpy(in.data(), ref.data(), in.Volume() * stag_spinor_site_size, inv_param.cpu_prec);
      auto nrm2 = norm_2(ref.data(), ref.Volume() * stag_spinor_site_size, inv_param.cpu_prec);
      auto src2 = norm_2(in.data(), in.Volume() * stag_spinor_site_size, inv_param.cpu_prec);
      auto hq_norm = quda::blas::HeavyQuarkResidualNorm(out, ref);
      auto hqr = quda::sqrt(hq_norm[2]);
      auto l2r = sqrt(nrm2 / src2);

      printfQuda("%dth solution: mass=%f, ", i, mass);
      printfQuda("Shift %2d residuals: (L2 relative) tol %9.6e, QUDA = %9.6e, host = %9.6e; (heavy-quark) tol %9.6e, "
                 "QUDA = %9.6e, host = %9.6e\n",
                 i, inv_param.tol_offset[i], inv_param.true_res_offset[i], double(l2r), inv_param.tol_hq_offset[i],
                 inv_param.true_res_hq_offset[i], double(hqr));
      // Empirical: if the cpu residue is more than 1 order the target accuracy, then it fails to converge
      if (sqrt(nrm2 / src2) > 10 * inv_param.tol_offset[i]) {
        printfQuda("Shift %2d has empirically failed to converge\n", i);
      }

      l2r_max = std::max(l2r_max, l2r);
      hqr_max = std::max(hqr_max, hqr);
    }

  } else {
    auto &out = out_vector[0];
    double mass = inv_param.mass;
    if (inv_param.solution_type == QUDA_MAT_SOLUTION) {
      stag_mat(ref, fat_link, long_link, out, mass, dagger, dslash_type, laplace3D);
    } else if (inv_param.solution_type == QUDA_MATPC_SOLUTION) {
      QudaParity parity = QUDA_INVALID_PARITY;
      switch (inv_param.matpc_type) {
      case QUDA_MATPC_EVEN_EVEN: parity = QUDA_EVEN_PARITY; break;
      case QUDA_MATPC_ODD_ODD: parity = QUDA_ODD_PARITY; break;
      default: errorQuda("Unexpected matpc_type %s", get_matpc_str(inv_param.matpc_type)); break;
      }
      stag_matpc(ref, fat_link, long_link, out, mass, 0, parity, dslash_type, laplace3D);
    } else if (inv_param.solution_type == QUDA_MATDAG_MAT_SOLUTION) {
      stag_matdag_mat(ref, fat_link, long_link, out, mass, dagger, dslash_type, laplace3D);
    } else {
      errorQuda("Invalid staggered solution type %d", inv_param.solution_type);
    }

    mxpy(in.data(), ref.data(), in.Volume() * stag_spinor_site_size, inv_param.cpu_prec);
    auto nrm2 = norm_2(ref.data(), ref.Volume() * stag_spinor_site_size, inv_param.cpu_prec);
    auto src2 = norm_2(in.data(), in.Volume() * stag_spinor_site_size, inv_param.cpu_prec);
    auto hq_norm = quda::blas::HeavyQuarkResidualNorm(out, ref);
    auto hqr = quda::sqrt(hq_norm[2]);
    auto l2r = sqrt(nrm2 / src2);

    printfQuda("Residuals: (L2 relative) tol %9.6e, QUDA = %9.6e, host = %9.6e; (heavy-quark) tol %9.6e, QUDA = %9.6e, "
               "host = %9.6e\n",
               inv_param.tol, inv_param.true_res[src_idx], double(l2r), inv_param.tol_hq,
               inv_param.true_res_hq[src_idx], double(hqr));

    l2r_max = l2r;
    hqr_max = hqr;
  }

  return {l2r_max, hqr_max};
}

double verifyStaggeredTypeEigenvector(quda::ColorSpinorField &spinor, const std::vector<double _Complex> &lambda, int i,
                                      QudaEigParam &eig_param, quda::GaugeField &fat_link, quda::GaugeField &long_link,
                                      int laplace3D)
{
  QudaInvertParam &inv_param = *(eig_param.invert_param);
  int dagger = inv_param.dagger == QUDA_DAG_YES ? 1 : 0;
  bool use_pc = (eig_param.use_pc == QUDA_BOOLEAN_TRUE ? true : false);
  bool normop = (eig_param.use_norm_op == QUDA_BOOLEAN_TRUE ? true : false);
  double mass = inv_param.mass;

  // Reverse engineer a "solution_type" to help determine which host dslash needs to be applied
  QudaSolutionType sol_type = QUDA_INVALID_SOLUTION;
  if (normop) {
    if (use_pc)
      errorQuda("The normal preconditioned staggered op is not supported");
    else
      sol_type = QUDA_MATDAG_MAT_SOLUTION;
  } else {
    sol_type = use_pc ? QUDA_MATPC_SOLUTION : QUDA_MAT_SOLUTION;
  }

  // Create temporary spinors
  quda::ColorSpinorParam csParam(spinor);
  quda::ColorSpinorField ref(csParam);

  if (sol_type == QUDA_MAT_SOLUTION) {
    stag_mat(ref, fat_link, long_link, spinor, mass, dagger, dslash_type, laplace3D);
  } else if (sol_type == QUDA_MATPC_SOLUTION) {
    QudaParity parity = QUDA_INVALID_PARITY;
    switch (inv_param.matpc_type) {
    case QUDA_MATPC_EVEN_EVEN: parity = QUDA_EVEN_PARITY; break;
    case QUDA_MATPC_ODD_ODD: parity = QUDA_ODD_PARITY; break;
    default: errorQuda("Unexpected matpc_type %s", get_matpc_str(inv_param.matpc_type)); break;
    }
    stag_matpc(ref, fat_link, long_link, spinor, mass, 0, parity, dslash_type, laplace3D);
  } else if (sol_type == QUDA_MATDAG_MAT_SOLUTION) {
    stag_matdag_mat(ref, fat_link, long_link, spinor, mass, dagger, dslash_type, laplace3D);
  }

  if (laplace3D == 3) {
    auto batch_size = (spinor.VolumeCB() / spinor.X()[3]) * stag_spinor_site_size;
    auto t_offset = spinor.X()[3] * comm_coord(3);
    std::vector<double> nrm2(spinor.X()[3] * comm_dim(3), 0.0);
    std::vector<double> src2(spinor.X()[3] * comm_dim(3), 0.0);
    // Compute M * x - \lambda * x on each slice
    for (auto t = 0; t < spinor.X()[3]; t++) {
      auto t_global = t_offset + t;
      auto offset = t * batch_size * inv_param.cpu_prec;

      for (int parity = 0; parity < spinor.SiteSubset(); parity++) {
        caxpy(-lambda[t_global], static_cast<char *>(spinor.data()) + offset, static_cast<char *>(ref.data()) + offset,
              batch_size, inv_param.cpu_prec);

        nrm2[t_global] += norm_2(static_cast<char *>(ref.data()) + offset, batch_size, inv_param.cpu_prec, false);
        src2[t_global] += norm_2(static_cast<char *>(spinor.data()) + offset, batch_size, inv_param.cpu_prec, false);

        offset += spinor.VolumeCB() * stag_spinor_site_size * inv_param.cpu_prec;
      }
    }

    comm_allreduce_sum(nrm2);
    comm_allreduce_sum(src2);

    for (auto t = 0; t < spinor.X()[3] * comm_dim(3); t++) {
      auto l = ((double *)&(lambda[t]))[0];
      printfQuda("Eigenvector %4d, t = %d lambda = %15.14e: tol %.2e, host residual = %.15e\n", i, t, l, eig_param.tol,
                 sqrt(nrm2[t] / src2[t]));
    }
    auto total_nrm2 = std::accumulate(nrm2.begin(), nrm2.end(), 0.0);
    auto total_src2 = std::accumulate(src2.begin(), src2.end(), 0.0);

    return sqrt(total_nrm2 / total_src2);
  } else {
    // Compute M * x - \lambda * x
    caxpy(-lambda[0], spinor.data(), ref.data(), spinor.Volume() * stag_spinor_site_size, inv_param.cpu_prec);
    auto nrm2 = norm_2(ref.data(), ref.Volume() * stag_spinor_site_size, inv_param.cpu_prec);
    auto src2 = norm_2(spinor.data(), spinor.Volume() * stag_spinor_site_size, inv_param.cpu_prec);
    auto l2r = sqrt(nrm2 / src2);
    printfQuda("Eigenvector %4d: tol %.2e, host residual = %.15e\n", i, eig_param.tol, l2r);
    return l2r;
  }
}

double verifyStaggeredTypeSingularVector(quda::ColorSpinorField &spinor_left, quda::ColorSpinorField &spinor_right,
                                         const std::vector<double _Complex> &sigma, int i, QudaEigParam &eig_param,
                                         quda::GaugeField &fat_link, quda::GaugeField &long_link, int laplace3D)
{
  if (laplace3D == 3) errorQuda("3-d Laplace operator not supported");
  QudaInvertParam &inv_param = *(eig_param.invert_param);
  int dagger = inv_param.dagger == QUDA_DAG_YES ? 1 : 0;
  bool use_pc = (eig_param.use_pc == QUDA_BOOLEAN_TRUE ? true : false);
  double mass = inv_param.mass;

  if (use_pc) errorQuda("The SVD of the preconditioned staggered op is not supported");

  // Create temporary spinors
  quda::ColorSpinorParam csParam(spinor_left);
  quda::ColorSpinorField ref(csParam);

  // Only `mat` is used here
  stag_mat(ref, fat_link, long_link, spinor_left, mass, dagger, dslash_type, laplace3D);

  // Compute M * x_left - \sigma * x_right
  caxpy(-sigma[0], spinor_right.data(), ref.data(), spinor_right.Volume() * stag_spinor_site_size, inv_param.cpu_prec);
  auto nrm2 = norm_2(ref.data(), ref.Volume() * stag_spinor_site_size, inv_param.cpu_prec);
  auto src2 = norm_2(spinor_left.data(), spinor_left.Volume() * stag_spinor_site_size, inv_param.cpu_prec);
  auto l2r = sqrt(nrm2 / src2);

  printfQuda("Singular vector pair %4d: tol %.2e, host residual = %.15e\n", i, eig_param.tol, l2r);

  return l2r;
}

double verifySpinorDistanceReweight(quda::ColorSpinorField &spinor, double alpha0, int t0)
{
  if (spinor.Precision() != QUDA_DOUBLE_PRECISION) {
    errorQuda("Spinor distance reweighting should only apply to double precision field");
  }

  alpha0 = std::abs(alpha0);

  quda::ColorSpinorParam csParam(spinor);
  csParam.create = QUDA_COPY_FIELD_CREATE;
  quda::ColorSpinorField spinorTmp1(csParam);
  csParam.create = QUDA_NULL_FIELD_CREATE;
  quda::ColorSpinorField spinorTmp2(csParam);

  auto *in = spinor.data<double *>();
  auto *out = spinorTmp2.data<double *>();

  for (int parity = 0; parity < spinor.SiteSubset(); parity++) {
    for (int sid = 0; sid < Vh; sid++) {
      auto offset = (parity * Vh + sid) * spinor_site_size;
      int t = Z[3] * comm_coord(3) + (int)(sid / Vsh_t);
      int nt = Z[3] * comm_dim(3);
      double weight = cosh(alpha0 * (double)((t - t0 + nt) % nt - nt / 2));
      for (auto j = 0ul; j < spinor_site_size; j++) { out[offset + j] = in[offset + j] / weight; }
    }
  }

  spinorDistanceReweight(spinorTmp1, -alpha0, t0);

  mxpy(spinorTmp1.data(), spinorTmp2.data(), spinor.Volume() * spinor_site_size, spinor.Precision());
  auto nrm2 = norm_2(spinorTmp2.data(), spinor.Volume() * spinor_site_size, spinor.Precision());
  auto src2 = norm_2(spinorTmp1.data(), spinor.Volume() * spinor_site_size, spinor.Precision());
  auto l2r = sqrt(nrm2 / src2);
  printfQuda("Apply distance reweighting: alpha0 = %.2e, t0 = %d, host residual = %.15e\n", -alpha0, t0, l2r);

  spinorDistanceReweight(spinorTmp1, alpha0, t0);

  mxpy(spinor.data(), spinorTmp1.data(), spinor.Volume() * spinor_site_size, spinor.Precision());
  nrm2 = norm_2(spinorTmp1.data(), spinor.Volume() * spinor_site_size, spinor.Precision());
  src2 = norm_2(spinor.data(), spinor.Volume() * spinor_site_size, spinor.Precision());
  l2r = sqrt(nrm2 / src2);
  printfQuda("Remove distance reweighting: alpha0 = %.2e, t0 = %d, host residual = %.15e\n", alpha0, t0, l2r);

  return l2r;
}
