#include <cstdlib> // setenv, unsetenv
#include <cstring> // strncmp, strchr, strlen
#include <string>
#include <vector>
#include <unistd.h> // environ
#include <util_quda.h>
#include <host_utils.h>
#include <gtest/gtest.h>
#include <command_line_params.h>
#include "asan.h"

extern char **environ;

struct quda_test {

  int argc;
  char **argv;
  const std::string test_name;

  virtual void display_info() const
  {
    printfQuda("running %s on %lu ranks:\n", test_name.c_str(), quda::comm_size());
    printfQuda("Grid partition info:     X  Y  Z  T\n");
    printfQuda("                         %d  %d  %d  %d\n", dimPartitioned(0), dimPartitioned(1), dimPartitioned(2),
               dimPartitioned(3));
  }

  virtual void add_command_line_group(std::shared_ptr<QUDAApp> app) const
  {
    add_comms_option_group(app);
    add_testing_option_group(app);
  }

  /**
     @brief Detach this process from the MPI job of its parent if it is the child
     of a gtest "threadsafe" death test.

     A "threadsafe" death test (the style the request checks of the DD tests use)
     re-executes the test binary from the beginning with
     `--gtest_internal_run_death_test=...`, so that the statement under test runs
     in a process of its own instead of inheriting the CUDA and MPI state of the
     parent (which would not survive a fork).  In an MPI build that child is not a
     process the job was launched with: Open MPI refuses to attach it to the job
     of the parent (`MPI_Init_thread` fails with "getting local rank failed" /
     "No permission"), so the child would die in `MPI_Init` instead of in the
     statement the death test checks.  The child therefore starts a job of its own:
     the rendezvous environment of the parent's job (Open MPI's `OMPI_*`, the PMIx
     server `PMIX*`, PMI `PMI_*`) is dropped, so `MPI_Init_thread` initialises the
     child as a singleton, and the comms grid is set to one rank
     (`QUDA_TEST_GRID_SIZE`), the death test bodies being host-side checks of how a
     request is validated that do not depend on the partition of the lattice.
     `dim_partitioned` is cleared after the command line is parsed for the same
     reason (see @ref init).

     @param[in] argc Number of command line arguments
     @param[in] argv Command line arguments
     @return Whether this process is the child of a death test
  */
  static bool prepare_death_test_child(int argc, char **argv)
  {
    const char *const death_test_flag = "--gtest_internal_run_death_test";
    bool death_test_child = false;
    for (int i = 1; i < argc; i++) {
      if (strncmp(argv[i], death_test_flag, strlen(death_test_flag)) == 0) {
        death_test_child = true;
        break;
      }
    }
    if (!death_test_child) { return false; }

    // the names are collected first: unsetenv() may move the entries of environ
    // while it is being walked
    std::vector<std::string> job_environment;
    for (char **entry = environ; *entry != nullptr; entry++) {
      const char *const equals = strchr(*entry, '=');
      if (equals == nullptr) { continue; }
      const std::string name(*entry, static_cast<size_t>(equals - *entry));
      if (name.rfind("OMPI_", 0) == 0 || name.rfind("PMIX", 0) == 0 || name.rfind("PMI_", 0) == 0)
        job_environment.push_back(name);
    }
    for (const auto &name : job_environment) { unsetenv(name.c_str()); }

    // the child works on a one-rank comms grid (initComms reads the grid from
    // this variable, see host_utils.cpp)
    setenv("QUDA_TEST_GRID_SIZE", "1,1,1,1", 1);

    return true;
  }

  quda_test(const std::string &test_name, int argc, char **argv) : argc(argc), argv(argv), test_name(test_name) { }

  void init()
  {
    // a death test child runs in a job of its own (see
    // prepare_death_test_child), so it has to be detached before MPI is started
    const bool death_test_child = prepare_death_test_child(argc, argv);

    // Start Google Test Suite
    ::testing::InitGoogleTest(&argc, argv);

    // Parse command line options
    auto app = make_app();
    add_command_line_group(app);
    try {
      app->parse(argc, argv);
    } catch (const CLI::ParseError &e) {
      exit(app->exit(e));
    }

    // the comms grid of a death test child is a single rank: no direction of it
    // is partitioned, whatever --partition asked for on the parent's command line
    if (death_test_child) { dim_partitioned = {0, 0, 0, 0}; }

    // initialize QMP/MPI, QUDA comms grid and RNG (host_utils.cpp)
    initComms(argc, argv, gridsize_from_cmdline);

    display_info();

    // Initialize the QUDA library
    initQuda(device_ordinal);

    setVerbosity(verbosity);
    setQudaPrecisions(); // Set values for precisions via the command line

    initRand(); // call srand() with a rank-dependent seed

    int X[4] = {xdim, ydim, zdim, tdim};
    setDims(X);
  }

  int execute()
  {
    ::testing::TestEventListeners &listeners = ::testing::UnitTest::GetInstance()->listeners();
    if (quda::comm_rank() != 0) { delete listeners.Release(listeners.default_result_printer()); }
    return RUN_ALL_TESTS();
  }

  virtual ~quda_test()
  {
    // finalize the QUDA library
    endQuda();
    finalizeComms();
  }
};
