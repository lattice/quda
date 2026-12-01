#include "test.h"
#include "staggered_gsmear_test_utils.h"

using namespace quda;

int argc_copy;
char **argv_copy;
bool ctest_all_partitions = false;

using ::testing::Combine;
using ::testing::Range;
using ::testing::Values;

/**
 * @brief Test parameters: device precision, test type, laplace3D (3 to leave t out of the smearing, 4 for a 4-d
 * smearing), the smearing time slice t0 (-1 for every time slice), and the partition layout forced with
 * commDimPartitionedSet.
 */
using test_t = ::testing::tuple<QudaPrecision, gsmear_test_type, int, int, int>;

/**
 * @brief Check the two-link construction and the two-link Gaussian smearing against their host references, over the
 * test parameters in test_t.
 */
class StaggeredGSmearTest : public ::testing::TestWithParam<test_t>
{
protected:
  StaggeredGSmearTestWrapper gsmear_test_wrapper;

  /**
   * @brief Whether to skip this test: its precision is not built, or its partition layout is not in the reduced set
   * and --all-partitions is not set.
   */
  bool skip()
  {
    const QudaPrecision prec = ::testing::get<0>(GetParam());
    if ((QUDA_PRECISION & prec) == 0) return true;

    const std::array<bool, 16> partition_enabled {true, true,  true,  false, true, false, false, false,
                                                  true, false, false, false, true, false, true,  true};
    if (!ctest_all_partitions && !partition_enabled[::testing::get<4>(GetParam())]) return true;

    return false;
  }

  void display_test_info()
  {
    printfQuda("running the following test:\n");
    printfQuda("prec     test_type     laplace3D   t0    S_dim         T_dimension\n");
    printfQuda("%s   %s       %d           %d    %d/%d/%d      %d \n",
               get_prec_str(gsmear_test_wrapper.inv_param.cuda_prec), get_string(gtest_type_map, gtest_type).c_str(),
               laplace3D, smear_t0, xdim, ydim, zdim, tdim);
    printfQuda("Grid partition info:     X  Y  Z  T\n");
    printfQuda("                         %d  %d  %d  %d\n", dimPartitioned(0), dimPartitioned(1), dimPartitioned(2),
               dimPartitioned(3));
  }

public:
  virtual void SetUp()
  {
    if (skip()) GTEST_SKIP();

    const int partition = ::testing::get<4>(GetParam());
    for (int d = 0; d < 4; d++) {
      if (partition & (1 << d)) commDimPartitionedSet(d);
    }
    updateR();

    // the wrapper reads these from the command-line globals
    gtest_type = ::testing::get<1>(GetParam());
    laplace3D = ::testing::get<2>(GetParam());
    smear_t0 = ::testing::get<3>(GetParam());

    gsmear_test_wrapper.init_ctest(argc_copy, argv_copy, ::testing::get<0>(GetParam()));
    display_test_info();
  }

  virtual void TearDown()
  {
    if (skip()) GTEST_SKIP();
    gsmear_test_wrapper.end();
    commDimPartitionedReset();
  }
};

TEST_P(StaggeredGSmearTest, benchmark) { gsmear_test_wrapper.run_test(niter, /**show_metrics =*/true); }

TEST_P(StaggeredGSmearTest, verify)
{
  gsmear_test_wrapper.staggeredGSmearRef();
  gsmear_test_wrapper.run_test(2);

  double deviation = gsmear_test_wrapper.verify();
  double tol = getTolerance(gsmear_test_wrapper.inv_param.cuda_prec);
  ASSERT_LE(deviation, tol) << "reference and QUDA implementations do not agree";
}

int main(int argc, char **argv)
{
  // initalize google test
  ::testing::InitGoogleTest(&argc, argv);

  // a smearing strong enough that an error in the hopping term exceeds the single-precision tolerance
  smear_coeff = 2.0;
  smear_n_steps = 5;

  auto app = make_app();
  app->add_option("--all-partitions", ctest_all_partitions, "Test all instead of reduced combination of partitions");
  add_quark_smear_option_group(app);
  add_su3_option_group(app);
  add_comms_option_group(app);
  try {
    app->parse(argc, argv);
  } catch (const CLI::ParseError &e) {
    return app->exit(e);
  }

  if (link_recon != QUDA_RECONSTRUCT_NO) errorQuda("Reconstruct %d is not supported", link_recon);

  initComms(argc, argv, gridsize_from_cmdline);
  // initialized once for all three test suites, since host reductions fail after QUDA is ended and reinitialized
  initQuda(device_ordinal);

  argc_copy = argc;
  argv_copy = argv;

  // Ensure gtest prints only from rank 0
  ::testing::TestEventListeners &listeners = ::testing::UnitTest::GetInstance()->listeners();
  if (comm_rank() != 0) { delete listeners.Release(listeners.default_result_printer()); }

  int test_rc = RUN_ALL_TESTS();

  endQuda();
  finalizeComms();
  return test_rc;
}

std::string getgsmeartestname(testing::TestParamInfo<test_t> param)
{
  const QudaPrecision prec = ::testing::get<0>(param.param);
  const gsmear_test_type type = ::testing::get<1>(param.param);
  const int t0 = ::testing::get<3>(param.param);
  const int partition = ::testing::get<4>(param.param);
  std::stringstream ss;
  ss << get_prec_str(prec);
  if (type == gsmear_test_type::GaussianSmear) {
    if (t0 >= 0)
      ss << "_t" << t0;
    else
      ss << "_all_t";
  }
  ss << "_partition" << partition;
  return ss.str();
}

constexpr int n_partitions = is_multi_gpu() ? 16 : 1;

INSTANTIATE_TEST_SUITE_P(TwoLink, StaggeredGSmearTest,
                         Combine(Values(QUDA_DOUBLE_PRECISION, QUDA_SINGLE_PRECISION),
                                 Values(gsmear_test_type::TwoLink), Values(4), Values(-1), Range(0, n_partitions)),
                         getgsmeartestname);

INSTANTIATE_TEST_SUITE_P(GaussianSmear3D, StaggeredGSmearTest,
                         Combine(Values(QUDA_DOUBLE_PRECISION, QUDA_SINGLE_PRECISION),
                                 Values(gsmear_test_type::GaussianSmear), Values(3), Values(1, -1),
                                 Range(0, n_partitions)),
                         getgsmeartestname);

INSTANTIATE_TEST_SUITE_P(GaussianSmear4D, StaggeredGSmearTest,
                         Combine(Values(QUDA_DOUBLE_PRECISION, QUDA_SINGLE_PRECISION),
                                 Values(gsmear_test_type::GaussianSmear), Values(4), Values(-1), Range(0, n_partitions)),
                         getgsmeartestname);
