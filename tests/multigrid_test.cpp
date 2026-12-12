/**
   @file multigrid_test.cpp
   @brief gtest driver for Wilson-type multigrid: hierarchy setup checks, solver convergence and parameter
   validation.  The default configuration is a small three-level hierarchy that every build with QUDA_MULTIGRID and
   Wilson fermions can run; any of it can be overridden from the command line, which is how ctest adds variants.
*/

#include <array>
#include <cmath>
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

} // namespace

/**
   Build the hierarchy and check every level: the null-space projector, the span of the coarse space, the coarse
   operator against its emulation through the transfer, the coarse preconditioned operator, and the normality of
   the fine operators.
*/
TEST(MultigridSetup, Verify)
{
  set_params();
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
  mg_param.run_verify = QUDA_BOOLEAN_FALSE;
  mg_handle mg(mg_param);
  inv_param.preconditioner = mg.mg;

  quda::ColorSpinorParam cs_param;
  constructWilsonTestSpinorParam(&cs_param, &inv_param, &gauge_param);
  quda::ColorSpinorField in(cs_param);
  quda::ColorSpinorField out(cs_param);
  quda::ColorSpinorField check(cs_param);
  quda::RNG rng(check, 1234);
  spinorNoise(in, rng, QUDA_NOISE_GAUSS);

  invertQuda(out.data(), in.data(), &inv_param);
  EXPECT_LT(inv_param.iter, inv_param.maxiter) << "solver did not converge";

  auto res = verifyInversion(out.data(), in.data(), check.data(), gauge_param, inv_param, gauge.data(), clover.data(),
                             clover_inv.data(), 0);

  // account for summation error scaling with number of processors, as invert_test does
  auto dof = 24lu * dim[0] * dim[1] * dim[2] * dim[3];
  double expected = inv_param.tol * (1 + log(quda::comm_size()) / log(dof));
  expected = checkReasonableHostDeviation(res[0], expected, inv_param.cuda_prec);
  EXPECT_FALSE(std::isnan(res[0])) << "NaN has propagated into the result";
  EXPECT_LE(res[0], expected);
}

/**
   A collapsed (multi-rhs packed) level that is not the coarsest restricts packed fields, which only the MMA
   transfer supports, so this must be rejected up front.
*/
TEST(MultigridParams, CollapseRequiresMmaTransfer)
{
  if (mg_levels < 3) GTEST_SKIP() << "needs at least three levels";
  set_params();
  // satisfy the general collapse requirements, so that only the coarser-level transfer check can fire
  mg_param.collapse_mrhs[1] = true;
  mg_param.dslash_use_mma[1] = QUDA_BOOLEAN_TRUE;
  mg_param.transfer_use_mma[0] = QUDA_BOOLEAN_TRUE;
  mg_param.transfer_use_mma[1] = QUDA_BOOLEAN_FALSE;
  EXPECT_QUDA_ERROR(newMultigridQuda(&mg_param), "on a level with a coarser level requires transfer_use_mma[1]");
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
