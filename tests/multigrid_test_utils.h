#pragma once

/**
   @file multigrid_test_utils.h
   @brief Shared helpers for the multigrid gtest drivers (multigrid_test and staggered_multigrid_test)
*/

#include <functional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <comm_quda.h>
#include <multigrid.h>
#include <multigrid_check.h>
#include <random_quda.h>
#include <util_quda.h>

namespace quda
{

  /**
     @brief Test-only access to the internals of an MG level.  MG declares this struct a friend, so the tests can
     run the multigrid_check functions on a live hierarchy and report every deviation, rather than relying on
     MG::verify erroring out on the first failure.
  */
  struct mg_test_access {
    /** @return The top-level MG object owned by a handle returned from newMultigridQuda */
    static MG &top(void *mg_handle) { return *static_cast<multigrid_solver *>(mg_handle)->mg; }

    /** @return The next coarser MG level */
    static MG *coarse(MG &mg) { return mg.coarse; }

    static const MGParam &param(const MG &mg) { return mg.param; }

    /**
       @brief Run multigrid_check::check_level on one level, with the same operators MG::verify uses
       @param[in] mg The level to check
       @param[in,out] rng Random number generator for the test vectors
       @return The result of each check
    */
    static std::vector<multigrid_check::result> check_level(const MG &mg, RNG &rng)
    {
      return multigrid_check::check_level(mg.param, *mg.transfer, *mg.diracResidual, *mg.diracSmoother,
                                          *mg.diracCoarseResidual, *mg.diracCoarseSmoother, rng);
    }
  };

} // namespace quda

namespace mg_test
{

  /**
     @brief Run check_level on every level of an MG hierarchy, reporting each deviation through gtest
     @param[in] mg_handle Handle returned by newMultigridQuda
  */
  inline void expect_hierarchy_ok(void *mg_handle)
  {
    // the coarsest level is also an MG object, but has no transfer operator to check
    quda::MG *mg = &quda::mg_test_access::top(mg_handle);
    for (int level = 0; level < quda::mg_test_access::param(*mg).Nlevel - 1; level++) {
      if (level > 0) mg = quda::mg_test_access::coarse(*mg);
      const auto &param = quda::mg_test_access::param(*mg);
      SCOPED_TRACE("level " + std::to_string(level));
      quda::RNG rng(param.B[0], 1234); // as MG::verify uses
      for (const auto &r : quda::mg_test_access::check_level(*mg, rng)) {
        bool fail = quda::multigrid_check::exceeds(r.deviation, r.tol);
        if (r.required)
          EXPECT_FALSE(fail) << r.name << ": deviation " << r.deviation << " > " << r.tol;
        else if (fail)
          printfQuda("level %d %s: deviation %e > %e (informational)\n", level, r.name.c_str(), r.deviation, r.tol);
      }
    }
  }

  /**
     @brief Run a statement with errorQuda in throw mode and report whether it raised a quda::error whose message
     contains a given string (so a test cannot pass on an unrelated error).  All ranks must agree on the outcome:
     if they do not, a later collective could deadlock, so that is reported as a failure.  Only use this for
     errors that are raised identically on all ranks before any communication.

     Note that unwinding skips any pop of state pushed by the interface function (e.g., pushVerbosity), so the
     verbosity is restored here.
  */
  inline ::testing::AssertionResult raises_quda_error(const std::function<void()> &statement, const char *text,
                                                      const std::string &match)
  {
    bool prev = quda::get_error_throw();
    auto verbosity = getVerbosity();
    quda::set_error_throw(true);

    bool thrown = false;
    std::string what;
    try {
      statement();
    } catch (const quda::error &e) {
      thrown = true;
      what = e.what();
    }

    quda::set_error_throw(prev);
    setVerbosity(verbosity);

    int n_thrown = thrown ? 1 : 0;
    quda::comm_allreduce_int(n_thrown);
    int n_ranks = static_cast<int>(quda::comm_size());
    if (n_thrown != 0 && n_thrown != n_ranks)
      return ::testing::AssertionFailure() << text << " raised a quda::error on " << n_thrown << " of "
                                           << n_ranks << " ranks";
    if (!thrown) return ::testing::AssertionFailure() << text << " did not raise a quda::error";
    if (what.find(match) == std::string::npos)
      return ::testing::AssertionFailure() << text << " raised \"" << what << "\", expected one containing \"" << match
                                           << "\"";
    return ::testing::AssertionSuccess() << text << " raised: " << what;
  }

} // namespace mg_test

/**
   @brief Expect that statement raises a quda::error (via errorQuda) on all ranks, with a message containing match
*/
#define EXPECT_QUDA_ERROR(statement, match)                                                                            \
  EXPECT_TRUE(::mg_test::raises_quda_error([&]() { statement; }, #statement, match))
