/**
   @file staggered_multigrid_test.cpp
   @brief gtest driver for staggered multigrid: hierarchy setup checks, solver convergence and parameter
   validation.  The default configuration is a small three-level Kahler-Dirac-optimized asqtad hierarchy; any of it
   can be overridden from the command line, which is how ctest adds variants.
*/

#include <array>
#include <cmath>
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

} // namespace

/**
   Build the hierarchy and check every level.  The Kahler-Dirac level has no null-space projector to check, and
   the coarse operator check is skipped where long links cross an aggregate (see
   multigrid_check::can_check_coarse_op).
*/
TEST(StaggeredMultigridSetup, Verify)
{
  set_params();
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
  mg_param.run_verify = QUDA_BOOLEAN_FALSE;
  mg_handle mg(mg_param);
  inv_param.preconditioner = mg.mg;

  quda::ColorSpinorParam cs_param;
  constructStaggeredTestSpinorParam(&cs_param, &inv_param, &gauge_param);
  quda::ColorSpinorField in(cs_param);
  quda::ColorSpinorField out(cs_param);
  quda::RNG rng(in, 1234);
  spinorNoise(in, rng, QUDA_NOISE_UNIFORM);

  invertQuda(out.data(), in.data(), &inv_param);
  EXPECT_LT(inv_param.iter, inv_param.maxiter) << "solver did not converge";

  auto res = verifyStaggeredInversion(in, out, cpuFatQDP, cpuLongQDP, inv_param, laplace3D, 0);

  // account for summation error scaling with number of processors, as invert_test does
  auto dof = 6lu * dim[0] * dim[1] * dim[2] * dim[3];
  double expected = inv_param.tol * (1 + log(quda::comm_size()) / log(dof));
  expected = checkReasonableHostDeviation(res[0], expected, inv_param.cuda_prec);
  EXPECT_FALSE(std::isnan(res[0])) << "NaN has propagated into the result";
  EXPECT_LE(res[0], expected);
}

/**
   A collapsed (multi-rhs packed) level that is not the coarsest restricts packed fields, which only the MMA
   transfer supports, so this must be rejected up front.
*/
TEST(StaggeredMultigridParams, CollapseRequiresMmaTransfer)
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
