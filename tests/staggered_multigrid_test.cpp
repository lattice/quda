/**
   @file staggered_multigrid_test.cpp
   @brief gtest driver for staggered multigrid: hierarchy setup checks, solver convergence and parameter
   validation.  The default configuration is a small three-level Kahler-Dirac-optimized asqtad hierarchy; any of it
   can be overridden from the command line, which is how ctest adds variants.
*/

#include <array>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

#include <quda.h>
#include <color_spinor_field.h>
#include <gauge_field.h>
#include <host_utils.h>
#include <command_line_params.h>
#include <dslash_reference.h>
#include <staggered_gauge_utils.h>
#include <misc.h>

#include "test.h"
#include "multigrid_test_utils.h"

namespace
{

  QudaGaugeParam gauge_param;
  QudaInvertParam inv_param;
  QudaMultigridParam mg_param;
  QudaInvertParam mg_inv_param;
  std::array<QudaEigParam, QUDA_MAX_MG_LEVEL> mg_eig_param;

  quda::GaugeField cpuFatQDP;
  quda::GaugeField cpuLongQDP;
  quda::GaugeField cpuFatMILC;
  quda::GaugeField cpuLongMILC;

  /**
     @brief The canonical configuration: 8^4 asqtad on a heatbath gauge field (beta = 6.0), three levels, with a
     Kahler-Dirac-optimized first coarsening followed by 4^4 aggregation (of the fine lattice) to 24 null-space
     vectors.  Set before the command line is parsed, so everything here can be overridden.
  */
  void set_default_params()
  {
    setQudaDefaultMgTestParams();

    xdim = ydim = zdim = tdim = 8;
    dslash_type = QUDA_ASQTAD_DSLASH;
    compute_fatlong = true;
    mass = 0.1;

    prec = QUDA_DOUBLE_PRECISION;
    prec_sloppy = QUDA_SINGLE_PRECISION;
    prec_precondition = QUDA_SINGLE_PRECISION;
    prec_null = QUDA_SINGLE_PRECISION;

    inv_multigrid = true;
    inv_type = QUDA_GCR_INVERTER;
    solve_type = QUDA_DIRECT_SOLVE;
    solution_type = QUDA_MAT_SOLUTION;
    tol = 1e-10;
    tol_hq = 1e-10;
    niter = 1000;

    mg_levels = 3;
    staggered_transfer_type = QUDA_TRANSFER_OPTIMIZED_KD;

    // level 0 -> 1: the Kahler-Dirac transform (no null-space setup)
    geo_block_size[0] = {1, 1, 1, 1};
    nvec[0] = 3;
    mg_setup_use_mma[0] = false;
    smoother_solve_type[0] = QUDA_DIRECT_PC_SOLVE;

    // level 1 -> 2: aggregation.  With the optimized KD transfer, level 1 is the KD-preconditioned operator on the
    // fine lattice, so the blocking is in fine sites, and must be at least 3 for the asqtad long links
    geo_block_size[1] = {4, 4, 4, 4};
    nvec[1] = 24;
    setup_tol[1] = 1e-5;
    setup_maxiter[1] = 100;
    smoother_solve_type[1] = QUDA_DIRECT_SOLVE;
  }

  /**
     @brief (Re)build the invert and multigrid parameter structs from the command-line globals, so that each test
     starts from the same state and is free to modify them.
  */
  void set_params()
  {
    inv_param = newQudaInvertParam();
    mg_param = newQudaMultigridParam();
    mg_inv_param = newQudaInvertParam();

    setQudaMgSolveTypes();
    setStaggeredMGInvertParam(inv_param);
    mg_param.invert_param = &mg_inv_param;
    for (int i = 0; i < mg_levels; i++) {
      if (mg_eig[i]) {
        mg_eig_param[i] = newQudaEigParam();
        setMultigridEigParam(mg_eig_param[i], i);
        mg_param.eig_param[i] = &mg_eig_param[i];
      } else {
        mg_param.eig_param[i] = nullptr;
      }
    }
    setStaggeredMultigridParam(mg_param);
  }

  /**
     @brief Construct the host links (computing fat and long links for asqtad), load them to the device, and keep
     QDP-ordered copies for the host reference.  Follows staggered_invert_test.
  */
  void load_fields()
  {
    gauge_param = newQudaGaugeParam();
    setStaggeredGaugeParam(gauge_param);
    set_params();
    dw_setDims(gauge_param.X, 1);

    gauge_param.type = (dslash_type == QUDA_STAGGERED_DSLASH) ? QUDA_SU3_LINKS : QUDA_ASQTAD_FAT_LINKS;
    gauge_param.reconstruct = QUDA_RECONSTRUCT_NO;
    gauge_param.location = QUDA_CPU_FIELD_LOCATION;

    quda::GaugeFieldParam cpuParam(gauge_param);
    cpuParam.order = QUDA_QDP_GAUGE_ORDER;
    cpuParam.ghostExchange = QUDA_GHOST_EXCHANGE_PAD;
    cpuParam.create = QUDA_NULL_FIELD_CREATE;
    quda::GaugeField cpuIn(cpuParam);
    cpuFatQDP = quda::GaugeField(cpuParam);
    cpuParam.order = QUDA_MILC_GAUGE_ORDER;
    cpuFatMILC = quda::GaugeField(cpuParam);

    cpuParam.link_type = QUDA_ASQTAD_LONG_LINKS;
    cpuParam.nFace = dslash_type == QUDA_ASQTAD_DSLASH ? 3 : 1;
    cpuParam.order = QUDA_QDP_GAUGE_ORDER;
    cpuLongQDP = quda::GaugeField(cpuParam);
    cpuParam.order = QUDA_MILC_GAUGE_ORDER;
    cpuLongMILC = quda::GaugeField(cpuParam);

    void *qdp_inlink[4] = {cpuIn.data(0), cpuIn.data(1), cpuIn.data(2), cpuIn.data(3)};
    void *qdp_fatlink[4] = {cpuFatQDP.data(0), cpuFatQDP.data(1), cpuFatQDP.data(2), cpuFatQDP.data(3)};
    void *qdp_longlink[4] = {cpuLongQDP.data(0), cpuLongQDP.data(1), cpuLongQDP.data(2), cpuLongQDP.data(3)};
    // default to a thermalized field: --load-gauge, --unit-gauge or --gauge-input override this
    constructStaggeredHostGaugeField(qdp_inlink, qdp_longlink, qdp_fatlink, gauge_param, 0, nullptr, true,
                                     GaugeInputMode::HEATBATH);

    cpuFatMILC = cpuFatQDP;
    if (dslash_type == QUDA_ASQTAD_DSLASH) cpuLongMILC = cpuLongQDP;

    loadFatLongGaugeQuda(cpuFatMILC.data(), cpuLongMILC.data(), gauge_param);

    // copy back to the QDP-ordered fields used by the host reference
    cpuFatQDP = cpuFatMILC;
    cpuFatQDP.exchangeGhost();
    if (dslash_type == QUDA_ASQTAD_DSLASH) {
      cpuLongQDP = cpuLongMILC;
      cpuLongQDP.exchangeGhost();
    }
  }

  void free_fields()
  {
    freeGaugeQuda();
    cpuFatQDP = {};
    cpuLongQDP = {};
    cpuFatMILC = {};
    cpuLongMILC = {};
  }

  /**
     @brief RAII owner of an MG preconditioner created through the public interface
  */
  struct mg_handle {
    void *mg = nullptr;
    explicit mg_handle(QudaMultigridParam &param) : mg(newMultigridQuda(&param)) { }
    ~mg_handle()
    {
      if (mg) destroyMultigridQuda(mg);
    }
    mg_handle(const mg_handle &) = delete;
    mg_handle &operator=(const mg_handle &) = delete;
  };

  /**
     @brief Solve nsrc random sources with the MG preconditioner (one at a time with invertQuda if nsrc == 1,
     otherwise together with invertMultiSrcQuda) and verify each true residual on the host
  */
  void solve_and_verify(void *mg, int nsrc)
  {
    inv_param.preconditioner = mg;

    quda::ColorSpinorParam cs_param;
    constructStaggeredTestSpinorParam(&cs_param, &inv_param, &gauge_param);
    std::vector<quda::ColorSpinorField> in(nsrc), out(nsrc);
    for (int i = 0; i < nsrc; i++) {
      in[i] = quda::ColorSpinorField(cs_param);
      out[i] = quda::ColorSpinorField(cs_param);
    }
    quda::RNG rng(in[0], 1234);
    for (int i = 0; i < nsrc; i++) spinorNoise(in[i], rng, QUDA_NOISE_UNIFORM);

    // a Schur-preconditioned solve to a tolerance tol only gives a full-system residual of roughly tol / mass, so
    // solve the Schur system to mass * tol, and verify the full system against tol
    double tol = inv_param.tol;
    if (inv_param.solve_type == QUDA_DIRECT_PC_SOLVE && inv_param.solution_type == QUDA_MAT_SOLUTION)
      inv_param.tol *= inv_param.mass;

    if (nsrc == 1) {
      invertQuda(out[0].data(), in[0].data(), &inv_param);
      EXPECT_LT(inv_param.iter, inv_param.maxiter) << "solver did not converge";
    } else {
      std::vector<void *> x(nsrc), b(nsrc);
      for (int i = 0; i < nsrc; i++) {
        x[i] = out[i].data();
        b[i] = in[i].data();
      }
      inv_param.num_src = nsrc;
      inv_param.num_src_per_sub_partition = nsrc;
      invertMultiSrcQuda(x.data(), b.data(), &inv_param);
    }

    // account for summation error scaling with number of processors, as invert_test does
    auto dof = 6lu * dim[0] * dim[1] * dim[2] * dim[3];
    for (int i = 0; i < nsrc; i++) {
      SCOPED_TRACE("source " + std::to_string(i));
      auto res = verifyStaggeredInversion(in[i], out[i], cpuFatQDP, cpuLongQDP, inv_param, laplace3D, i);
      double expected = tol * (1 + log(quda::comm_size()) / log(dof));
      expected = checkReasonableHostDeviation(res[0], expected, inv_param.cuda_prec);
      EXPECT_FALSE(std::isnan(res[0])) << "NaN has propagated into the result";
      EXPECT_LE(res[0], expected);
    }
    inv_param.tol = tol;
  }


  /**
     The command-line globals a staggered_config may change.  They are saved before, and restored after, each
     configuration, so configurations are independent of each other and of the command line's other tests.
  */
#define STAGGERED_CONFIG_GLOBALS(X)                                                                                    \
  X(solve_type)                                                                                                        \
  X(niter)                                                                                                             \
  X(mg_levels)                                                                                                         \
  X(staggered_transfer_type)                                                                                           \
  X(mg_allow_truncation)                                                                                               \
  X(mg_staggered_kd_dagger_approximation)                                                                              \
  X(geo_block_size)                                                                                                    \
  X(nvec)                                                                                                              \
  X(coarse_solve_type)                                                                                                 \
  X(smoother_solve_type)                                                                                               \
  X(smoother_type)                                                                                                     \
  X(smoother_tol)                                                                                                      \
  X(nu_pre)                                                                                                            \
  X(nu_post)                                                                                                           \
  X(setup_inv)                                                                                                         \
  X(setup_tol)                                                                                                         \
  X(setup_maxiter)                                                                                                     \
  X(mg_setup_use_mma)                                                                                                  \
  X(n_block_ortho)                                                                                                     \
  X(coarse_solver)                                                                                                     \
  X(coarse_solver_tol)                                                                                                 \
  X(coarse_solver_maxiter)                                                                                             \
  X(prec_precondition)                                                                                                 \
  X(prec_null)                                                                                                         \
  X(smoother_halo_prec)                                                                                                \
  X(mg_eig)                                                                                                            \
  X(mg_eig_n_ev)                                                                                                       \
  X(mg_eig_n_kr)                                                                                                       \
  X(mg_eig_tol)                                                                                                        \
  X(mg_eig_max_restarts)                                                                                               \
  X(mg_eig_use_poly_acc)                                                                                               \
  X(mg_eig_use_normop)                                                                                                 \
  X(mg_eig_use_dagger)

  struct config_globals {
#define STAGGERED_CONFIG_DECLARE(g) std::remove_reference_t<decltype(g)> g##_;
    STAGGERED_CONFIG_GLOBALS(STAGGERED_CONFIG_DECLARE)
#undef STAGGERED_CONFIG_DECLARE

    void save()
    {
#define STAGGERED_CONFIG_SAVE(g) g##_ = g;
      STAGGERED_CONFIG_GLOBALS(STAGGERED_CONFIG_SAVE)
#undef STAGGERED_CONFIG_SAVE
    }

    void restore()
    {
#define STAGGERED_CONFIG_RESTORE(g) g = g##_;
      STAGGERED_CONFIG_GLOBALS(STAGGERED_CONFIG_RESTORE)
#undef STAGGERED_CONFIG_RESTORE
    }
  };

  /**
     @brief A named staggered multigrid configuration: a change to the command-line globals, relative to the
     defaults (set_default_params) and whatever the command line overrides
  */
  struct staggered_config {
    std::string name;
    std::function<void()> apply;
    bool needs_long_links = false; ///< whether the configuration only differs from the default for asqtad
  };

  void PrintTo(const staggered_config &config, std::ostream *os) { *os << config.name; }

  /**
     @brief The "typical" production settings for Kahler-Dirac-optimized staggered multigrid (CA-GCR smoothers, CGNR
     null-space setup and coarsest solver, two block-orthogonalization passes), at a given precondition and null-space
     precision
  */
  void apply_typical(QudaPrecision prec)
  {
    prec_precondition = prec;
    prec_null = prec;
    smoother_halo_prec = prec; // setQudaPrecisions derived this from prec_null at startup
    for (int i = 0; i < 3; i++) {
      smoother_type[i] = QUDA_CA_GCR_INVERTER;
      smoother_tol[i] = 1e-10;
      nu_pre[i] = 0;
    }
    nu_post[0] = 8;
    nu_post[1] = 2;
    smoother_solve_type[0] = QUDA_DIRECT_SOLVE;
    setup_inv[1] = QUDA_CGNR_INVERTER;
    setup_tol[1] = 1e-6;
    setup_maxiter[1] = 1000;
    n_block_ortho[1] = 2;
    coarse_solver[1] = QUDA_GCR_INVERTER;
    coarse_solver_tol[1] = 5e-2;
    coarse_solver_maxiter[1] = 16;
    coarse_solve_type[2] = QUDA_DIRECT_PC_SOLVE;
    coarse_solver[2] = QUDA_CGNR_INVERTER;
    coarse_solver_tol[2] = 2e-2;
    coarse_solver_maxiter[2] = 1024;
  }

  /**
     @brief Apply the typical settings (see apply_typical) for the lifetime of this object, restoring the command-line
     globals afterwards.  The batch solves and Update use these, as their multi-source solves converge in a handful of
     iterations, where the defaults take several tens (SetupIterations does not: its two setups cost more than that
     saves).  Single precision is used where the build enables it, else half.
  */
  struct typical_settings {
    config_globals saved;
    typical_settings()
    {
      saved.save();
      apply_typical(mg_test::precision_enabled(QUDA_SINGLE_PRECISION) ? QUDA_SINGLE_PRECISION : QUDA_HALF_PRECISION);
    }
    ~typical_settings() { saved.restore(); }
  };

  /**
     @brief The configurations StaggeredMultigridConfig tests, relative to the default three-level Kahler-Dirac
     optimized hierarchy on 8^4.  Those with "typical" in the name use apply_typical, once for each of half and
     single precision that the build enables.
  */
  std::vector<staggered_config> staggered_configs()
  {
    std::vector<staggered_config> configs = {
      // Schur-preconditioned coarsest level
      {"coarse_pc",
       [] {
         coarse_solve_type[2] = QUDA_DIRECT_PC_SOLVE;
         smoother_solve_type[2] = QUDA_DIRECT_PC_SOLVE;
       }},
      // Schur-preconditioned outer solve, with a full-parity system constructed for the coarse-grid correction
      {"outer_pc",
       [] {
         solve_type = QUDA_DIRECT_PC_SOLVE;
         coarse_solve_type[0] = QUDA_DIRECT_PC_SOLVE;
         smoother_solve_type[0] = QUDA_DIRECT_PC_SOLVE;
       }},
      // the KD-preconditioned naive staggered operator, dropping the asqtad long links
      {"kd_drop_long", [] { staggered_transfer_type = QUDA_TRANSFER_OPTIMIZED_KD_DROP_LONG; }, true},
      // an aggregate of 2 in t, too small for the long links, which are dropped in that direction
      {"allow_truncation",
       [] {
         geo_block_size[1] = {4, 4, 4, 2};
         mg_allow_truncation = true;
       }},
      // approximate the KD block inverse by its dagger
      {"kd_dagger_approximation", [] { mg_staggered_kd_dagger_approximation = true; }},
      // the explicit coarse KD operator on 2^4 super-sites, solved with Schur preconditioning
      {"kd_coarse",
       [] {
         staggered_transfer_type = QUDA_TRANSFER_COARSE_KD;
         geo_block_size[0] = {2, 2, 2, 2};
         nvec[0] = 24;
         smoother_solve_type[0] = QUDA_DIRECT_SOLVE;
         coarse_solve_type[1] = QUDA_DIRECT_PC_SOLVE;
         smoother_solve_type[1] = QUDA_DIRECT_PC_SOLVE;
         geo_block_size[1] = {2, 2, 2, 2};
         coarse_solve_type[2] = QUDA_DIRECT_PC_SOLVE;
       }},
      // direct Galerkin coarsening of the staggered operator (not recommended, but supported): two levels, since a
      // second 8^4 coarsening would leave an odd coarse lattice.  The coarse operator is badly conditioned, so MG
      // barely accelerates the solve (about 1100 iterations), hence the higher iteration limit.
      {"aggregate",
       [] {
         mg_levels = 2;
         niter = 2000;
         staggered_transfer_type = QUDA_TRANSFER_AGGREGATE;
         geo_block_size[0] = {4, 4, 4, 4};
         nvec[0] = 24;
         setup_tol[0] = 1e-5;
         setup_maxiter[0] = 100;
         smoother_solve_type[0] = QUDA_DIRECT_SOLVE;
         coarse_solve_type[1] = QUDA_DIRECT_PC_SOLVE;
         smoother_solve_type[1] = QUDA_DIRECT_PC_SOLVE;
       }},
      // deflate the coarsest solve with singular vectors from a thick-restarted Lanczos on the normal operator
      {"coarsest_deflation",
       [] {
         mg_eig[2] = true;
         nvec[2] = 16;
         mg_eig_n_ev[2] = 18;
         mg_eig_n_kr[2] = 48;
         mg_eig_tol[2] = 1e-4;
         mg_eig_max_restarts[2] = 1000;
         mg_eig_use_poly_acc[2] = false;
         mg_eig_use_normop[2] = true;
         mg_eig_use_dagger[2] = false;
       }},
    };
    for (auto prec : {QUDA_HALF_PRECISION, QUDA_SINGLE_PRECISION}) {
      if (!mg_test::precision_enabled(prec)) continue;
      configs.push_back({std::string("typical_") + (prec == QUDA_HALF_PRECISION ? "half" : "single"),
                         [prec] { apply_typical(prec); }});
    }
    return configs;
  }

} // namespace

/**
   Build the hierarchy and check every level.  The Kahler-Dirac level has no null-space projector to check, and
   the coarse operator check is skipped where long links cross an aggregate (see
   multigrid_check::can_check_coarse_op).
*/
TEST(StaggeredMultigridSetup, Verify)
{
  set_params();
  SKIP_UNLESS_INSTANTIATED(mg_param);
  mg_param.run_verify = QUDA_BOOLEAN_FALSE; // we run the checks ourselves
  mg_handle mg(mg_param);
  mg_test::expect_hierarchy_ok(mg.mg);
}

/**
   Solve a random source with MG-preconditioned GCR and verify the true residual on the host.
*/
TEST(StaggeredMultigridSolve, Converges)
{
  set_params();
  SKIP_UNLESS_INSTANTIATED(mg_param);
  mg_param.run_verify = QUDA_BOOLEAN_FALSE;
  mg_handle mg(mg_param);
  solve_and_verify(mg.mg, 1);
}

/**
   A collapsed (multi-rhs packed) level that is not the coarsest restricts packed fields, which only the MMA
   transfer supports, so this must be rejected up front.
*/
TEST(StaggeredMultigridParams, CollapseRequiresMmaTransfer)
{
  if (mg_levels < 3) MG_TEST_SKIP("needs at least three levels");
  set_params();
  // satisfy the general collapse requirements, so that only the coarser-level transfer check can fire
  mg_param.collapse_mrhs[1] = true;
  mg_param.dslash_use_mma[1] = QUDA_BOOLEAN_TRUE;
  mg_param.transfer_use_mma[0] = QUDA_BOOLEAN_TRUE;
  mg_param.transfer_use_mma[1] = QUDA_BOOLEAN_FALSE;
  EXPECT_QUDA_ERROR(newMultigridQuda(&mg_param), "on a level with a coarser level requires transfer_use_mma[1]");
}

/**
   Build the hierarchy with the MMA setup, transfer and dslash, and run the setup checks on it (these use the MMA
   transfer).
*/
TEST(StaggeredMultigridMma, Verify)
{
  SKIP_UNLESS_MMA();
  set_params();
  SKIP_UNLESS_INSTANTIATED(mg_param);
  mg_param.run_verify = QUDA_BOOLEAN_FALSE;
  mg_test::set_mma(mg_param, mg_test::mma_mode::mma);
  mg_handle mg(mg_param);
  mg_test::expect_hierarchy_ok(mg.mg);
}

/**
   The MMA prolongator and restrictor must match the native ones, on a single field and on batches of fields either
   side of each multi-rhs size the kernels are instantiated for (see mg_test::mrhs_batch_sizes).
*/
TEST(StaggeredMultigridMma, Transfer)
{
  SKIP_UNLESS_MMA();
  set_params();
  SKIP_UNLESS_INSTANTIATED(mg_param);
  mg_param.run_verify = QUDA_BOOLEAN_FALSE;
  mg_test::set_mma(mg_param, mg_test::mma_mode::mma);
  mg_handle mg(mg_param);
  mg_test::expect_mma_transfer_matches(mg.mg, mg_test::mrhs_batch_sizes(1));
}

/**
   The coarse operator applied to a batch of fields (the MMA dslash) must match it applied to each field in turn, for
   batch sizes either side of each instantiated multi-rhs size (see mg_test::mrhs_batch_sizes).
*/
TEST(StaggeredMultigridMma, Dslash)
{
  SKIP_UNLESS_MMA();
  set_params();
  SKIP_UNLESS_INSTANTIATED(mg_param);
  mg_param.run_verify = QUDA_BOOLEAN_FALSE;
  mg_test::set_mma(mg_param, mg_test::mma_mode::mma);
  mg_handle mg(mg_param);
  mg_test::expect_mma_dslash_matches(mg.mg, mg_test::mrhs_batch_sizes(2));
}

/**
   Regression: resetting the hierarchy (a full, non-thin, updateMultigridQuda) with the MMA transfer enabled used to
   abort, as the native-ordered null-space vectors were not reallocated, and the coarse operator was rebuilt from
   the MMA-ordered ones.
*/
TEST(StaggeredMultigridMma, Update)
{
  SKIP_UNLESS_MMA();
  typical_settings typical;
  set_params();
  SKIP_UNLESS_INSTANTIATED(mg_param);
  mg_param.run_verify = QUDA_BOOLEAN_FALSE;
  mg_test::set_mma(mg_param, mg_test::mma_mode::mma);
  mg_handle mg(mg_param);
  mg_param.thin_update_only = QUDA_BOOLEAN_FALSE;
  updateMultigridQuda(mg.mg, &mg_param);
  mg_test::expect_hierarchy_ok(mg.mg);
  solve_and_verify(mg.mg, 5);
}

/**
   Regression: as for Update, but the reset is from a second null-space setup iteration on the first coarse level,
   using the MG solver as the setup solver.
*/
TEST(StaggeredMultigridMma, SetupIterations)
{
  SKIP_UNLESS_MMA();
  if (mg_levels < 3) MG_TEST_SKIP("needs at least three levels");
  set_params();
  SKIP_UNLESS_INSTANTIATED(mg_param);
  mg_param.run_verify = QUDA_BOOLEAN_FALSE;
  mg_test::set_mma(mg_param, mg_test::mma_mode::mma);
  mg_param.setup_inv_type[1] = QUDA_MG_INVERTER;
  mg_param.num_setup_iter[1] = 2;
  mg_handle mg(mg_param);
  mg_test::expect_hierarchy_ok(mg.mg);
  solve_and_verify(mg.mg, 5);
}

using batch_solve_param = std::tuple<mg_test::mma_mode, size_t>;

class StaggeredMultigridBatchSolve : public ::testing::TestWithParam<batch_solve_param>
{
};

/**
   Solve one source, and batches either side of each instantiated multi-rhs size (see mg_test::mrhs_batch_sizes),
   without MMA, with the MMA dslash and transfer, and with the sources collapsed onto packed fields on the coarsest
   level or on every level that allows it, and verify each solution, with the typical settings.  A single source must
   not be collapsed, whatever the parameters say, and a batch one larger than a multi-rhs size is split unevenly over
   packed fields.  Without MMA the batch size does not change the path taken, so only the smallest batch is solved.
*/
TEST_P(StaggeredMultigridBatchSolve, Converges)
{
  auto [mode, nsrc] = GetParam();
  if (mode == mg_test::mma_mode::none && nsrc == 1) MG_TEST_SKIP("same as the single-source Converges test");
  if (mode == mg_test::mma_mode::none && nsrc != mg_test::mrhs_batch_sizes(2).front())
    MG_TEST_SKIP("without MMA, only the smallest batch is solved");
  if (mode != mg_test::mma_mode::none) SKIP_UNLESS_MMA();
  typical_settings typical;
  set_params();
  SKIP_UNLESS_INSTANTIATED(mg_param);
  mg_param.run_verify = QUDA_BOOLEAN_FALSE;
  if (!mg_test::set_mma(mg_param, mode)) MG_TEST_SKIP(to_string(mode) + " is redundant for this hierarchy");
  mg_handle mg(mg_param);
  solve_and_verify(mg.mg, nsrc);
}

INSTANTIATE_TEST_SUITE_P(StaggeredMultigrid, StaggeredMultigridBatchSolve,
                         ::testing::Combine(::testing::Values(mg_test::mma_mode::none, mg_test::mma_mode::mma,
                                                              mg_test::mma_mode::collapse_coarsest,
                                                              mg_test::mma_mode::collapse_all),
                                            ::testing::ValuesIn(mg_test::mrhs_batch_sizes(1))),
                         [](const ::testing::TestParamInfo<batch_solve_param> &info) {
                           return to_string(std::get<0>(info.param)) + "_nsrc" + std::to_string(std::get<1>(info.param));
                         });

/**
   Build and check the hierarchy, and solve a random source, for each of the staggered multigrid configurations
   (see staggered_configs): the Kahler-Dirac variants, Schur-preconditioned outer and coarse solves, direct
   aggregation, coarsest-level deflation, and typical production settings.
*/
class StaggeredMultigridConfig : public ::testing::TestWithParam<staggered_config>
{
  config_globals globals;

protected:
  void SetUp() override { globals.save(); }
  void TearDown() override { globals.restore(); }
};

TEST_P(StaggeredMultigridConfig, Converges)
{
  if (GetParam().needs_long_links && dslash_type != QUDA_ASQTAD_DSLASH)
    MG_TEST_SKIP("same as the default configuration without long links");
  GetParam().apply();
  set_params();
  SKIP_UNLESS_INSTANTIATED(mg_param);
  mg_param.run_verify = QUDA_BOOLEAN_FALSE;
  mg_handle mg(mg_param);
  mg_test::expect_hierarchy_ok(mg.mg);
  solve_and_verify(mg.mg, 1);
}

INSTANTIATE_TEST_SUITE_P(StaggeredMultigrid, StaggeredMultigridConfig, ::testing::ValuesIn(staggered_configs()),
                         [](const ::testing::TestParamInfo<staggered_config> &info) { return info.param.name; });

struct staggered_multigrid_test : quda_test {
  void add_command_line_group(std::shared_ptr<QUDAApp> app) const override
  {
    quda_test::add_command_line_group(app);
    add_multigrid_option_group(app);
    add_eigen_option_group(app);
  }

  void display_info() const override
  {
    quda_test::display_info();
    printfQuda("dslash %s, lattice %d %d %d %d, %d MG levels\n", get_dslash_str(dslash_type), xdim, ydim, zdim, tdim,
               mg_levels);
  }

  staggered_multigrid_test(int argc, char **argv) : quda_test("Staggered Multigrid Test", argc, argv)
  {
    set_default_params();
  }
};

int main(int argc, char **argv)
{
  staggered_multigrid_test test(argc, argv);
  test.init();

  if (dslash_type != QUDA_STAGGERED_DSLASH && dslash_type != QUDA_ASQTAD_DSLASH)
    errorQuda("dslash type %s not supported by staggered_multigrid_test", get_dslash_str(dslash_type));

  load_fields();
  int result = test.execute();
  free_fields();
  return result;
}
