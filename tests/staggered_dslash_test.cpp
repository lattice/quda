#include "staggered_dslash_test_utils.h"
#include <communicator_quda.h>

using namespace quda;

class StaggeredDslashTest : public ::testing::Test
{
protected:
  StaggeredDslashTestWrapper dslash_test_wrapper;

  void display_test_info()
  {
    printfQuda("running the following test:\n");
    printfQuda("prec recon   test_type     dagger   S_dim         T_dimension\n");
    printfQuda("%s   %s       %s           %d       %d/%d/%d        %d \n", get_prec_str(prec),
               get_recon_str(link_recon), get_string(dtest_type_map, dtest_type).c_str(), dagger, xdim, ydim, zdim, tdim);
    printfQuda("Grid partition info:     X  Y  Z  T\n");
    printfQuda("                         %d  %d  %d  %d\n", dimPartitioned(0), dimPartitioned(1), dimPartitioned(2),
               dimPartitioned(3));

    if (dslash_test_wrapper.test_domain_decomposition) {
      if (dd_red_black)
        printfQuda("Testing DD Red Black with block: %d  %d  %d  %d\n", dd_block_size[0], dd_block_size[1],
                   dd_block_size[2], dd_block_size[3]);
    }
  }

public:
  virtual void SetUp()
  {
    dslash_test_wrapper.init_test();
    display_test_info();
  }

  virtual void TearDown() { dslash_test_wrapper.end(); }

  static void SetUpTestCase() { initQuda(device_ordinal); }

  // Per-test-case tear-down.
  // Called after the last test in this test case.
  // Can be omitted if not needed.
  static void TearDownTestCase()
  {
    StaggeredDslashTestWrapper::destroy();
    endQuda();
  }
};

TEST_F(StaggeredDslashTest, benchmark) { dslash_test_wrapper.run_test(niter, /**show_metrics =*/true); }

TEST_F(StaggeredDslashTest, verify)
{
  if (!verify_results) GTEST_SKIP();

  if (!dslash_test_wrapper.test_domain_decomposition) dslash_test_wrapper.staggeredDslashRef();
  dslash_test_wrapper.run_test(2);

  double deviation = dslash_test_wrapper.verify();
  double tol = getTolerance(dslash_test_wrapper.inv_param.cuda_prec);

  ASSERT_FALSE(std::isnan(deviation)) << "Nan has propagated into the result";
  tol = checkReasonableHostDeviation(deviation, tol, dslash_test_wrapper.inv_param.cuda_prec,
                                     dslash_test_wrapper.gauge_param.reconstruct);
  ASSERT_LE(deviation, tol) << "reference and QUDA implementations do not agree";
}

TEST_F(StaggeredDslashTest, communicator_halo_phase_restore)
{
  if (!verify_results || StaggeredDslashTestWrapper::test_split_grid || StaggeredDslashTestWrapper::test_domain_decomposition
      || !is_staggered(dslash_type) || dtest_type != dslash_test_type::Dslash || comm_size() < 2)
    GTEST_SKIP() << "Requires a global staggered Dslash test on multiple ranks";

  dslash_test_wrapper.staggeredDslashRef();
  // Populate the global tuning cache before switching. Check the very first
  // post-switch call below: repeated identical inputs can hide a wrong-slot
  // read once both buffers have eventually received the same halo data.
  dslash_test_wrapper.run_test(2);
  CommKey split = default_comm_key;
  int dim = 3;
  while (dim > 0 && comm_dim(dim) == 1) dim--;
  split[dim] = comm_dim(dim);
  push_communicator(split);
  // Model an odd/even difference in the number of dslashes executed by
  // independent subgrids, without swapping any resident gauge fields.
  LatticeField::bufferIndex = comm_coord_global(dim) % 2;
  push_communicator(default_comm_key);
  int unaligned = LatticeField::bufferIndex != 0;
  comm_allreduce_int(unaligned);

  dslash_test_wrapper.dslashCUDA(1);
  for (int i = 0; i < Nsrc; i++) dslash_test_wrapper.spinorOut[i] = dslash_test_wrapper.cudaSpinorOut[i];
  double deviation = dslash_test_wrapper.verify();
  comm_allreduce_max(deviation);
  EXPECT_EQ(unaligned, 0) << "Halo buffers remained out of phase after communicator restoration";
  ASSERT_TRUE(std::isfinite(deviation));
  double tol = checkReasonableHostDeviation(deviation, getTolerance(dslash_test_wrapper.inv_param.cuda_prec),
                                            dslash_test_wrapper.inv_param.cuda_prec,
                                            dslash_test_wrapper.gauge_param.reconstruct);
  ASSERT_LE(deviation, tol);
}

TEST_F(StaggeredDslashTest, split_grid_policy_restore)
{
  if (!verify_results || !StaggeredDslashTestWrapper::test_split_grid
      || StaggeredDslashTestWrapper::test_domain_decomposition || !is_staggered(dslash_type) || !getTuning())
    GTEST_SKIP() << "Requires staggered, a split grid and tuning";

  dslash_test_wrapper.staggeredDslashRef();
  // The split-grid API needs the fat/long links resident, so the first split run uses the
  // fields from SetUp. The global phase then rebuilds the gauge fields and operator, which
  // also leaves a fresh resident state for the split run of the next cycle.
  double deviation = 0.0;
  bool finite_results = true;
  for (int cycle = 0; cycle < 2; cycle++) {
    printfQuda("Split/global cycle %d: split-grid dslash\n", cycle);
    dslash_test_wrapper.run_test(2);
    double measured = dslash_test_wrapper.verify();
    finite_results &= std::isfinite(measured);
    deviation = std::max(deviation, measured);
    dslash_test_wrapper.end();
    dslash_test_wrapper.cudaSpinor.clear();
    dslash_test_wrapper.cudaSpinorOut.clear();
    dslash_test_wrapper.cudaSpinorTmp.clear();
    dslash_test_wrapper.init();
    StaggeredDslashTestWrapper::test_split_grid = false;
    printfQuda("Split/global cycle %d: restored global-grid dslash\n", cycle);
    dslash_test_wrapper.run_test(2);
    measured = dslash_test_wrapper.verify();
    finite_results &= std::isfinite(measured);
    deviation = std::max(deviation, measured);
    StaggeredDslashTestWrapper::test_split_grid = true;
  }

  bool found_global_policy = false;
  bool valid_policies = true;
  const int mask = comm_peer2peer_enabled_global();
  const bool force = comm_peer2peer_force();
  for (const auto &entry : getTuneCache()) {
    if (strncmp(entry.first.aux, "policy,", 7) != 0) continue;
    if (strstr(entry.first.aux, comm_config_string())) {
      found_global_policy = true;
      valid_policies &= ((!force || !mask) && entry.second.aux.y == 0)
        || (entry.second.aux.y == 1 && (mask & 1)) || (entry.second.aux.y == 2 && (mask & 2));
    }
    if (strstr(entry.first.aux, ",p2p=0,")) valid_policies &= entry.second.aux.y == 0;
  }
  EXPECT_TRUE(found_global_policy);
  EXPECT_TRUE(valid_policies) << "Policy set was not refreshed across split/global communicators";
  comm_allreduce_max(deviation);
  ASSERT_TRUE(finite_results);
  ASSERT_LE(deviation, getTolerance(dslash_test_wrapper.inv_param.cuda_prec));
}

int main(int argc, char **argv)
{
  // initalize google test
  ::testing::InitGoogleTest(&argc, argv);

  // override the default dslash from Wilson
  dslash_type = QUDA_ASQTAD_DSLASH;

  // command line options
  auto app = make_app();
  app->add_option("--test", dtest_type, "Test method")->transform(CLI::CheckedTransformer(dtest_type_map));
  add_dd_option_group(app);
  add_comms_option_group(app);

  try {
    app->parse(argc, argv);
  } catch (const CLI::ParseError &e) {
    return app->exit(e);
  }

  initComms(argc, argv, gridsize_from_cmdline);

  // Ensure gtest prints only from rank 0
  ::testing::TestEventListeners &listeners = ::testing::UnitTest::GetInstance()->listeners();
  if (comm_rank() != 0) { delete listeners.Release(listeners.default_result_printer()); }

  // Only these fermions are supported in this file
  if constexpr (is_enabled_laplace()) {
    if (!is_staggered(dslash_type) && !is_laplace(dslash_type))
      errorQuda("dslash_type %s not supported", get_dslash_str(dslash_type));
  } else {
    if (is_laplace(dslash_type))
      errorQuda("The Laplace dslash is not enabled, cmake configure with -DQUDA_DIRAC_LAPLACE=ON");
    if (!is_staggered(dslash_type)) errorQuda("dslash_type %s not supported", get_dslash_str(dslash_type));
  }

  // Sanity check: if you pass in a gauge field, want to test the asqtad/hisq dslash,
  // and don't ask to build the fat/long links... it doesn't make sense.
  if (latfile.size() > 0 && !compute_fatlong && dslash_type == QUDA_ASQTAD_DSLASH)
    errorQuda(
      "Cannot load a gauge field and test the ASQTAD/HISQ operator without setting \"--compute-fat-long true\".");

  // Set n_naiks to 2 if eps_naik != 0.0
  if (eps_naik != 0.0) {
    if (compute_fatlong)
      n_naiks = 2;
    else
      eps_naik = 0.0; // to avoid potential headaches
  }

  if (is_laplace(dslash_type) && dtest_type != dslash_test_type::Mat)
    errorQuda("Test type %s is not supported for the Laplace operator", get_string(dtest_type_map, dtest_type).c_str());

  int test_rc = RUN_ALL_TESTS();

  finalizeComms();
  return test_rc;
}
