/**
   @file multigrid_test.cpp
   @brief gtest driver for Wilson-type multigrid: hierarchy setup checks, solver convergence and parameter
   validation.  The default configuration is a small three-level hierarchy that every build with QUDA_MULTIGRID and
   Wilson fermions can run; any of it can be overridden from the command line, which is how ctest adds variants.
*/

#include <array>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

#include <quda.h>
#include <color_spinor_field.h>
#include <host_utils.h>
#include <gauge_utils.h>
#include <command_line_params.h>
#include <dslash_reference.h>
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

  std::vector<char> gauge_;
  std::array<void *, 4> gauge;
  std::vector<char> clover;
  std::vector<char> clover_inv;

  bool has_clover() { return dslash_type == QUDA_CLOVER_WILSON_DSLASH || dslash_type == QUDA_TWISTED_CLOVER_DSLASH; }

  bool is_twisted() { return dslash_type == QUDA_TWISTED_MASS_DSLASH || dslash_type == QUDA_TWISTED_CLOVER_DSLASH; }

  /**
     @brief The canonical configuration: 8^4 lattice with a heatbath gauge field (beta = 6.0), three levels with 2^4
     blocking and 24 null-space vectors on each coarsening, double outer / single sloppy, preconditioned solves
     throughout.  Set before the command line is parsed, so everything here can be overridden.
  */
  void set_default_params()
  {
    setQudaDefaultMgTestParams();

    xdim = ydim = zdim = tdim = 8;
    dslash_type = QUDA_WILSON_DSLASH;
    kappa = 0.12;

    prec = QUDA_DOUBLE_PRECISION;
    prec_sloppy = QUDA_SINGLE_PRECISION;
    prec_precondition = QUDA_SINGLE_PRECISION;
    prec_null = QUDA_SINGLE_PRECISION;

    inv_multigrid = true;
    inv_type = QUDA_GCR_INVERTER;
    solve_type = QUDA_DIRECT_PC_SOLVE;
    tol = 1e-10;
    niter = 1000;

    mg_levels = 3;
    for (int i = 0; i < mg_levels - 1; i++) {
      geo_block_size[i] = {2, 2, 2, 2};
      nvec[i] = 24;
      setup_tol[i] = 1e-5;
      setup_maxiter[i] = 100;
    }
    for (int i = 0; i < mg_levels; i++) {
      coarse_solve_type[i] = QUDA_DIRECT_PC_SOLVE;
      smoother_solve_type[i] = QUDA_DIRECT_PC_SOLVE;
    }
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
    setMultigridInvertParam(inv_param);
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
    setMultigridParam(mg_param);
  }

  void load_fields(int argc, char **argv)
  {
    gauge_param = newQudaGaugeParam();
    setWilsonGaugeParam(gauge_param);
    set_params();

    gauge_.resize(4 * V * gauge_site_size * host_gauge_data_type_size);
    for (int i = 0; i < 4; i++) gauge[i] = gauge_.data() + i * V * gauge_site_size * host_gauge_data_type_size;
    // default to a thermalized field: --load-gauge, --unit-gauge or --gauge-input override this
    constructHostGaugeInputField(gauge.data(), gauge_param, argc, argv, GaugeInputMode::HEATBATH);
    loadGaugeQuda(gauge.data(), &gauge_param);

    if (has_clover()) {
      clover.resize(V * clover_site_size * host_clover_data_type_size);
      clover_inv.resize(V * clover_site_size * host_spinor_data_type_size);
      constructHostCloverField(clover.data(), clover_inv.data(), inv_param);
      loadCloverQuda(clover.data(), clover_inv.data(), &inv_param);
    }
  }

  void free_fields()
  {
    freeGaugeQuda();
    if (has_clover()) freeCloverQuda();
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
    constructWilsonTestSpinorParam(&cs_param, &inv_param, &gauge_param);
    std::vector<quda::ColorSpinorField> in(nsrc), out(nsrc);
    quda::ColorSpinorField check(cs_param);
    quda::RNG rng(check, 1234);
    for (int i = 0; i < nsrc; i++) {
      in[i] = quda::ColorSpinorField(cs_param);
      out[i] = quda::ColorSpinorField(cs_param);
      spinorNoise(in[i], rng, QUDA_NOISE_GAUSS);
    }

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
    auto dof = 24lu * dim[0] * dim[1] * dim[2] * dim[3];
    for (int i = 0; i < nsrc; i++) {
      SCOPED_TRACE("source " + std::to_string(i));
      auto res = verifyInversion(out[i].data(), in[i].data(), check.data(), gauge_param, inv_param, gauge.data(),
                                 clover.data(), clover_inv.data(), i);
      double expected = inv_param.tol * (1 + log(quda::comm_size()) / log(dof));
      expected = checkReasonableHostDeviation(res[0], expected, inv_param.cuda_prec);
      EXPECT_FALSE(std::isnan(res[0])) << "NaN has propagated into the result";
      EXPECT_LE(res[0], expected);
    }
  }

  /**
     @brief A named Wilson multigrid configuration: a change to the command-line globals, relative to the defaults
     (set_default_params) and whatever the command line overrides
  */
  struct wilson_config {
    std::string name;
    std::function<void()> apply;
    bool needs_twist = false; ///< whether the configuration only differs from the default for twisted operators
    mg_test::mma_mode mma = mg_test::mma_mode::none; ///< the MMA features to enable
    int nsrc = 1;                                     ///< the number of sources to solve
  };

  void PrintTo(const wilson_config &config, std::ostream *os) { *os << config.name; }

  /**
     @brief The configurations MultigridConfig tests, relative to the default three-level hierarchy, which solves
     the even-even preconditioned system at every level, so restricts and prolongates a single parity throughout,
     with even-odd preconditioned smoothers.  set_params derives each level's coarse_grid_solution_type from the
     coarse (and outer) solve type: a direct solve restricts the full field, a preconditioned one a single parity.
  */
  std::vector<wilson_config> wilson_configs()
  {
    auto all_levels = [](auto &array, auto value) {
      for (int i = 0; i < mg_levels; i++) array[i] = value;
    };
    auto coarse_levels = [](auto &array, auto value) {
      for (int i = 1; i < mg_levels; i++) array[i] = value;
    };

    std::vector<wilson_config> configs = {
      // full outer solve and full smoothers throughout: full-field residual coarsening everywhere
      {"outer_direct",
       [=] {
         solve_type = QUDA_DIRECT_SOLVE;
         all_levels(coarse_solve_type, QUDA_DIRECT_SOLVE);
         all_levels(smoother_solve_type, QUDA_DIRECT_SOLVE);
       }},
      // full outer solve with even-odd preconditioned smoothers: the full residual is reconstructed after the
      // pre-smoother for restriction, and the correction projected back for the post-smoother
      {"outer_direct_pc_smoother",
       [=] {
         solve_type = QUDA_DIRECT_SOLVE;
         all_levels(coarse_solve_type, QUDA_DIRECT_SOLVE);
       }},
      // preconditioned outer solve, with full-field coarsening and even-odd smoothers on the coarse levels
      {"coarse_direct", [=] { coarse_levels(coarse_solve_type, QUDA_DIRECT_SOLVE); }},
      // preconditioned outer solve, with full-field coarsening and full smoothers on the coarse levels
      {"coarse_direct_smoother_direct",
       [=] {
         coarse_levels(coarse_solve_type, QUDA_DIRECT_SOLVE);
         coarse_levels(smoother_solve_type, QUDA_DIRECT_SOLVE);
       }},
      // the odd-odd preconditioned system, which changes the parity restricted on the fine level (the coarsening
      // supports only the symmetric preconditioned systems)
      {"matpc_odd", [] { matpc_type = QUDA_MATPC_ODD_ODD; }},
      // communication-avoiding GCR smoothers
      {"ca_gcr_smoother", [=] { all_levels(smoother_type, QUDA_CA_GCR_INVERTER); }},
      // communication-avoiding GCR on the coarsest level, as recommended for production: a basis as large as the
      // iteration limit, so each solve is a single CA-GCR cycle
      {"ca_gcr_coarsest",
       [] {
         coarse_solver[mg_levels - 1] = QUDA_CA_GCR_INVERTER;
         coarse_solver_maxiter[mg_levels - 1] = 16;
         coarse_solver_ca_basis_size[mg_levels - 1] = 16;
       }},
      // CG on the normal operator as the null-space setup solver, recommended for the twisted operators
      {"cg_setup",
       [] {
         for (int i = 0; i < mg_levels - 1; i++) setup_inv[i] = QUDA_CG_INVERTER;
       }},
      // communication-avoiding CGNR as the null-space setup solver, with a Chebyshev basis (whose spectral bounds
      // come from power iterations), which is stable at larger basis sizes than the power basis
      {"ca_cgnr_setup",
       [] {
         for (int i = 0; i < mg_levels - 1; i++) {
           setup_inv[i] = QUDA_CA_CGNR_INVERTER;
           setup_ca_basis[i] = QUDA_CHEBYSHEV_BASIS;
           setup_ca_basis_size[i] = 8;
           setup_ca_lambda_min[i] = 0.0;
           setup_ca_lambda_max[i] = -1.0;
         }
       }},
      // the lowest singular vectors of the fine operator as its null-space vectors, instead of inverse iteration
      {"eigenvector_null_space_fine", [] { mg_test::eigenvector_null_space(0); }},
      // the lowest singular vectors of the last coarse level that has a coarser level, as its null-space vectors
      {"eigenvector_null_space_coarse", [] { mg_test::eigenvector_null_space(mg_levels - 2); }},
      // additive Schwarz smoothing on the coarse levels: the smoother operator does not communicate between ranks
      {"coarse_schwarz", [=] { coarse_levels(mg_schwarz_type, QUDA_ADDITIVE_SCHWARZ); }},
      // deflate the coarsest solve with singular vectors from a thick-restarted Lanczos on the normal operator
      {"coarsest_deflation", mg_test::deflate_coarsest},
      // scale the twisted mass on the coarsest level, which pushes the coarsest operator's small eigenvalues away
      // from zero when its low modes are not deflated: the coarse operator is built with a shifted mu (the
      // difference in mu_factor from the next finer level), and the hierarchy check accounts for the shift
      {"coarsest_mu_factor", [] { mu_factor[mg_levels - 1] = 8.0; }, true},
      // scale the twisted mass on every coarse level, so each coarse operator is built with a different shift
      {"mu_factor_all_levels",
       [] {
         for (int i = 1; i < mg_levels; i++) mu_factor[i] = i == mg_levels - 1 ? 8.0 : 2.0;
       },
       true},
      // scale the twisted mass on the coarsest level, and deflate it too
      {"coarsest_mu_factor_deflated",
       [] {
         mg_test::deflate_coarsest();
         mu_factor[mg_levels - 1] = 8.0;
       },
       true},
      // scale the twisted mass on the coarsest level, and solve a batch collapsed onto packed fields there, split
      // over two of them
      {"coarsest_mu_factor_collapsed", [] { mu_factor[mg_levels - 1] = 8.0; }, true,
       mg_test::mma_mode::collapse_coarsest, static_cast<int>(mg_test::mrhs_batch_sizes(1).back())},
    };

    // half-precision coarse operators, null-space vectors and smoother halos, as recommended for production, then
    // with only one of the coarse operators and the null-space vectors (with the smoother halos) in half, each with
    // and without the MMA kernels; the sloppy precision stays single
    if (mg_test::precision_enabled(QUDA_HALF_PRECISION)) {
      const struct {
        std::string name;
        QudaPrecision precondition, null;
      } precs[] = {{"half_precision", QUDA_HALF_PRECISION, QUDA_HALF_PRECISION},
                   {"half_precondition", QUDA_HALF_PRECISION, QUDA_SINGLE_PRECISION},
                   {"half_null", QUDA_SINGLE_PRECISION, QUDA_HALF_PRECISION}};
      for (const auto &p : precs) {
        auto set = [p] { mg_test::set_precondition_precision(p.precondition, p.null); };
        configs.push_back({p.name, set});
        configs.push_back({p.name + "_mma", set, false, mg_test::mma_mode::mma});
      }
    }

    // null-space sizes other than the default 24, from those the build instantiates (see mg_test::nvec_pair):
    // increasing from the first to the second coarsening, as in production, with and without the MMA kernels, and
    // the larger size on both.  The names do not depend on the sizes, so results compare across builds.
    auto [base, larger] = mg_test::nvec_pair();
    if (base > 0) {
      auto increasing = [base = base, larger = larger] {
        printfQuda("nvec %d then %d\n", base, larger);
        nvec[0] = base;
        nvec[1] = larger;
      };
      configs.push_back({"nvec_increasing", increasing});
      configs.push_back({"nvec_increasing_mma", increasing, false, mg_test::mma_mode::mma});
      configs.push_back({"nvec_larger", [larger = larger] {
                           printfQuda("nvec %d\n", larger);
                           for (int i = 0; i < mg_levels - 1; i++) nvec[i] = larger;
                         }});
    }
    return configs;
  }

} // namespace

/**
   Build the hierarchy and check every level: the null-space projector, the span of the coarse space, the coarse
   operator against its emulation through the transfer, the coarse preconditioned operator, and the normality of
   the fine operators.
*/
TEST(MultigridSetup, Verify)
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
TEST(MultigridSolve, Converges)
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
TEST(MultigridParams, CollapseRequiresMmaTransfer)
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
TEST(MultigridMma, Verify)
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
TEST(MultigridMma, Transfer)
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
TEST(MultigridMma, Dslash)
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
TEST(MultigridMma, Update)
{
  SKIP_UNLESS_MMA();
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
TEST(MultigridMma, SetupIterations)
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

/**
   Regression: an iterative setup with the MG setup solver on the fine level, which has two levels below it.  Each
   setup iteration must rebuild every coarser level from the updated vectors, top down: previously, when generating
   on all levels, the first coarse level regenerated its vectors but never rebuilt its transfer operator from them.
   Run with null-vector and test-vector (DDalphaAMG) setups, generating the coarse vectors on each level or
   restricting them (the restricting cases cover the new code path; the hierarchy checks pass either way for them).
*/
class MultigridSetupSolver : public ::testing::TestWithParam<std::tuple<QudaSetupType, bool>>
{
};

TEST_P(MultigridSetupSolver, FineLevel)
{
  if (mg_levels < 3) MG_TEST_SKIP("needs at least three levels");
  set_params();
  SKIP_UNLESS_INSTANTIATED(mg_param);
  mg_param.run_verify = QUDA_BOOLEAN_FALSE; // we run the checks ourselves
  mg_param.setup_type = std::get<0>(GetParam());
  mg_param.generate_all_levels = std::get<1>(GetParam()) ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
  mg_param.setup_inv_type[0] = QUDA_MG_INVERTER;
  mg_param.num_setup_iter[0] = 2;
  mg_handle mg(mg_param);
  mg_test::expect_hierarchy_ok(mg.mg);
  solve_and_verify(mg.mg, 1);
}

INSTANTIATE_TEST_SUITE_P(, MultigridSetupSolver,
                         ::testing::Combine(::testing::Values(QUDA_NULL_VECTOR_SETUP, QUDA_TEST_VECTOR_SETUP),
                                            ::testing::Bool()),
                         [](const auto &info) {
                           std::string type = std::get<0>(info.param) == QUDA_NULL_VECTOR_SETUP ? "null" : "test";
                           return type + (std::get<1>(info.param) ? "_generate_all_levels" : "_restrict");
                         });

class MultigridBatchSolve : public ::testing::TestWithParam<mg_test::batch_solve_param>
{
  mg_test::config_globals globals;

protected:
  void SetUp() override { globals.save(); }
  void TearDown() override { globals.restore(); }
};

/**
   @return The source counts for MultigridBatchSolve: mg_test::mrhs_batch_sizes, and a batch larger than twice the
   largest instantiated multi-rhs size (16 when none is) and not a multiple of it, so the collapsed solve is split
   unevenly over more than two packed fields.  Only the Wilson driver solves this many, since its solves are cheap.
*/
std::vector<size_t> batch_solve_sizes()
{
  auto sizes = mg_test::mrhs_batch_sizes(1);
  sizes.push_back(2 * (mg_test::mrhs_list().empty() ? 16 : mg_test::mrhs_list().back()) + 8);
  return sizes;
}

/**
   @return The MultigridBatchSolve parameters: every MMA mode with every batch_solve_sizes source count, with and
   without coarsest-level deflation, except a single source without MMA, which the single-source Converges test and
   MultigridConfig's coarsest_deflation solve
*/
std::vector<mg_test::batch_solve_param> batch_solve_params()
{
  std::vector<mg_test::batch_solve_param> params;
  for (bool deflate : {false, true})
    for (auto mode : {mg_test::mma_mode::none, mg_test::mma_mode::mma, mg_test::mma_mode::collapse_coarsest,
                      mg_test::mma_mode::collapse_all})
      for (auto nsrc : batch_solve_sizes())
        if (!(mode == mg_test::mma_mode::none && nsrc == 1)) params.emplace_back(mode, nsrc, deflate);
  return params;
}

/**
   Solve one source, batches either side of each instantiated multi-rhs size (see mg_test::mrhs_batch_sizes), and
   one batch larger than twice the largest of them (see batch_solve_sizes), without MMA, with the MMA dslash and
   transfer, and with the sources collapsed onto packed fields on the coarsest level or on every level that allows it,
   with and without deflating the coarsest solve, and verify each solution (see batch_solve_params).  A single source
   must not be collapsed, whatever the parameters say, a batch one larger than a multi-rhs size is split unevenly over
   two packed fields, and the largest batch over more than two.  Deflating a collapsed batch expands the packed
   fields to native order and packs the result again.
*/
TEST_P(MultigridBatchSolve, Converges)
{
  auto [mode, nsrc, deflate] = GetParam();
  if (mode != mg_test::mma_mode::none) SKIP_UNLESS_MMA();
  if (deflate) mg_test::deflate_coarsest();
  set_params();
  SKIP_UNLESS_INSTANTIATED(mg_param);
  mg_param.run_verify = QUDA_BOOLEAN_FALSE;
  if (!mg_test::set_mma(mg_param, mode)) MG_TEST_SKIP(to_string(mode) + " is redundant for this hierarchy");
  mg_handle mg(mg_param);
  solve_and_verify(mg.mg, nsrc);
}

INSTANTIATE_TEST_SUITE_P(Multigrid, MultigridBatchSolve, ::testing::ValuesIn(batch_solve_params()),
                         mg_test::batch_solve_name);

/**
   Build and check the hierarchy, and solve a random source, for each of the Wilson multigrid configurations (see
   wilson_configs): full and even-odd preconditioned outer, coarse and smoother solves, and so full-field and
   single-parity restriction, the odd-odd system, CA-GCR and Schwarz smoothers, a CA-GCR coarsest solver, CG and
   CA-CGNR setup solvers, eigenvectors as null-space vectors, coarsest-level deflation, half-precision coarse
   operators, null-space vectors or both (with and without MMA), null-space sizes other than 24, and, for the
   twisted operators, scaling the twisted mass on the coarse levels.
*/
class MultigridConfig : public ::testing::TestWithParam<wilson_config>
{
  mg_test::config_globals globals;

protected:
  void SetUp() override { globals.save(); }
  void TearDown() override { globals.restore(); }
};

TEST_P(MultigridConfig, Converges)
{
  auto &config = GetParam();
  if (config.needs_twist && !is_twisted())
    MG_TEST_SKIP("only differs from the default for twisted mass and twisted clover");
  if (config.mma != mg_test::mma_mode::none) SKIP_UNLESS_MMA();
  config.apply();
  set_params();
  SKIP_UNLESS_INSTANTIATED(mg_param);
  mg_param.run_verify = QUDA_BOOLEAN_FALSE;
  if (!mg_test::set_mma(mg_param, config.mma))
    MG_TEST_SKIP(to_string(config.mma) + " is not possible for this hierarchy");
  mg_handle mg(mg_param);
  mg_test::expect_hierarchy_ok(mg.mg);
  solve_and_verify(mg.mg, config.nsrc);
}

INSTANTIATE_TEST_SUITE_P(Multigrid, MultigridConfig, ::testing::ValuesIn(wilson_configs()),
                         [](const ::testing::TestParamInfo<wilson_config> &info) { return info.param.name; });

/**
   A level that solves the preconditioned system (restricting a single parity) needs an even-odd preconditioned
   smoother, so a full smoother there must be rejected.
*/
TEST(MultigridParams, PreconditionedCoarseRequiresPreconditionedSmoother)
{
  set_params();
  mg_param.smoother_solve_type[0] = QUDA_DIRECT_SOLVE;
  EXPECT_QUDA_ERROR(newMultigridQuda(&mg_param),
                    "Cannot use preconditioned coarse grid solution without preconditioned smoother solve");
}

struct multigrid_test : quda_test {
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

  multigrid_test(int argc, char **argv) : quda_test("Multigrid Test", argc, argv) { set_default_params(); }
};

int main(int argc, char **argv)
{
  multigrid_test test(argc, argv);
  test.init();

  if (dslash_type != QUDA_WILSON_DSLASH && dslash_type != QUDA_CLOVER_WILSON_DSLASH
      && dslash_type != QUDA_TWISTED_MASS_DSLASH && dslash_type != QUDA_TWISTED_CLOVER_DSLASH)
    errorQuda("dslash type %s not supported by multigrid_test", get_dslash_str(dslash_type));

  load_fields(argc, argv);
  int result = test.execute();
  free_fields();
  return result;
}
