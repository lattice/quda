#include "dslash_test_utils.h"

using namespace quda;

dslash_test_type dtest_type = dslash_test_type::Dslash;

int argc_copy;
char **argv_copy;

class DslashTest : public ::testing::Test
{
protected:
  DslashTestWrapper dslash_test_wrapper;

  void display_test_info()
  {
    printfQuda("running the following test:\n");

    printfQuda("prec    recon   dtest_type     matpc_type   dagger   S_dim         T_dimension   Ls_dimension "
               "dslash_type    niter\n");
    printfQuda("%6s   %2s       %s           %12s    %d    %3d/%3d/%3d        %3d             %2d   %14s   %d\n",
               get_prec_str(prec), get_recon_str(link_recon),
               get_string(dtest_type_map, dslash_test_wrapper.dtest_type).c_str(), get_matpc_str(matpc_type), dagger,
               xdim, ydim, zdim, tdim, Lsdim, get_dslash_str(dslash_type), niter);
    printfQuda("Grid partition info:     X  Y  Z  T\n");
    printfQuda("                         %d  %d  %d  %d\n", dimPartitioned(0), dimPartitioned(1), dimPartitioned(2),
               dimPartitioned(3));

    if (dslash_test_wrapper.test_split_grid) {
      printfQuda("Testing with split grid: %d  %d  %d  %d\n", grid_partition[0], grid_partition[1], grid_partition[2],
                 grid_partition[3]);
    }

    if (dslash_test_wrapper.test_domain_decomposition) {
      if (dd_time) {
        printfQuda("Testing DD time-based with block: %d (regions %d, frozen width %d, spatial hopping %s)\n",
                   dd_block_size[DD_TIME_DIM], dd_regions, dd_frozen_width, dd_no_spatial_hopping ? "off" : "on");
        if (dd_frozen_width == 0)
          printfQuda("Note: without a frozen width the even and odd regions are adjacent, so --dd-regions 0 keeps "
                     "every slice active (the decomposition is the identity) and 3/4 coincide with 1/2\n");
      } else {
        printfQuda("Testing DD Red Black with block: %d  %d  %d  %d\n", dd_block_size[0], dd_block_size[1],
                   dd_block_size[2], dd_block_size[3]);
      }
    }
  }

public:
  virtual void SetUp()
  {
    dslash_test_wrapper.init_test(argc_copy, argv_copy);
    display_test_info();
  }

  virtual void TearDown() { dslash_test_wrapper.end(); }

  static void SetUpTestCase()
  {
    initQuda(device_ordinal);
    DslashTestWrapper::dtest_type = dtest_type;
  }

  // Per-test-case tear-down.
  // Called after the last test in this test case.
  // Can be omitted if not needed.
  static void TearDownTestCase()
  {
    DslashTestWrapper::destroy();
    endQuda();
  }
};

TEST_F(DslashTest, benchmark) { dslash_test_wrapper.run_test(niter, /**show_metrics =*/true); }

TEST_F(DslashTest, verify)
{
  if (!verify_results) GTEST_SKIP();

  if (not dslash_test_wrapper.test_domain_decomposition) dslash_test_wrapper.dslashRef();
  dslash_test_wrapper.run_test(2);

  double deviation = dslash_test_wrapper.verify();
  double tol = getTolerance(dslash_test_wrapper.inv_param.cuda_prec);
  // If we are using tensor core we tolerate a greater deviation
  if (dslash_type == QUDA_MOBIUS_DWF_DSLASH && dslash_test_wrapper.dtest_type == dslash_test_type::MatPCDagMatPCLocal)
    tol *= 10;

  ASSERT_FALSE(std::isnan(deviation)) << "Nan has propagated into the result";
  tol = checkReasonableHostDeviation(deviation, tol, dslash_test_wrapper.inv_param.cuda_prec,
                                     dslash_test_wrapper.gauge_param.reconstruct);
  ASSERT_LE(deviation, tol) << "CPU and CUDA implementations do not agree";
}

int main(int argc, char **argv)
{
  // initalize google test, includes command line options
  ::testing::InitGoogleTest(&argc, argv);

  // return code for google test
  int test_rc = 0;
  // command line options
  auto app = make_app();
  app->add_option("--test", dtest_type, "Test method")->transform(CLI::CheckedTransformer(dtest_type_map));
  add_eofa_option_group(app);
  add_dd_operator_option_group(app);
  add_comms_option_group(app);

  try {
    app->parse(argc, argv);
  } catch (const CLI::ParseError &e) {
    return app->exit(e);
  }

  initComms(argc, argv, gridsize_from_cmdline);

  // The 'SetUp()' method of the Google Test class from which DslashTest
  // in derived has no arguments, but QUDA's implementation requires the
  // use of argc and argv to set up the test via the function 'init'.
  // As a workaround, we declare argc_copy and argv_copy as global pointers
  // so that they are visible inside the 'init' function.
  argc_copy = argc;
  argv_copy = argv;

  // Ensure gtest prints only from rank 0
  ::testing::TestEventListeners &listeners = ::testing::UnitTest::GetInstance()->listeners();
  if (comm_rank() != 0) { delete listeners.Release(listeners.default_result_printer()); }

  test_rc = RUN_ALL_TESTS();

  finalizeComms();
  return test_rc;
}
