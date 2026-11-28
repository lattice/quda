// Domain decomposition inverter checks.
//
// The time-based domain decomposition is used by the block-Schwarz variants of
// the GCR, CA-GCR and MR solvers (see inv_gcr_quda.cpp, inv_ca_gcr.cpp and
// inv_mr_quda.cpp): with a positive time block size in SolverParam::schwarz_block
// the solvers attach the DDTime pattern to their own fields, so that the solve
// becomes a solve of the block-diagonal (in time) system
//
//    P M P x = P b          (P the projector onto the active time regions)
//
// with M the full Wilson operator.  These checks drive such solves through the
// public interface (invertQuda) and verify the properties that define a
// decomposed solve:
//
//   * the solution lies in the range of P, i.e. it vanishes on the frozen slices
//     and in the time regions that are not inverted
//   * the solution reproduces the reference solution its source was built from:
//     every check builds its source as b = P M x_ref, so the projected system is
//     known to have x_ref as its unique solution
//   * the projected residual || P (b - M x) || / || b || is as small as the
//     tolerance of the solve requests
//
// TimeDDInverter.AdditiveSchwarzMR            additive Schwarz, MR inner solver
// TimeDDInverter.AdditiveSchwarzCAGCR         additive Schwarz, CA-GCR inner solver
// TimeDDInverter.MultiplicativeSchwarzMR      multiplicative Schwarz (the MR
//                                             solver alternates the regions)
// TimeDDInverter.AdditiveSchwarzEvenRegions   only the even regions are inverted
// TimeDDInverter.AdditiveSchwarzOddRegions    only the odd regions are inverted
// TimeDDInverter.NoDecomposition              the control: a time block size
//                                             without a Schwarz type does not
//                                             switch on the decomposition, so the
//                                             solve is not confined to the time
//                                             regions
//
// The checks need a GPU, the time-based DD to be compiled in
// (QUDA_DOMAIN_DECOMPOSITION & 2) and a gauge field, hence they live in their own
// binary rather than in the invert_test matrix (which compares against host
// reference solves that know nothing about domain decomposition).

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <string.h>

#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

// QUDA headers
#include <quda.h>
#include <color_spinor_field.h>
#include <blas_quda.h>
#include <domain_decomposition.h>
#include <invert_quda.h>
#include <instantiate.h>

// External headers
#include "misc.h"
#include "host_utils.h"
#include "gauge_utils.h"
#include "command_line_params.h"
#include "test.h"

namespace
{

  using quda::DD;
  using quda::DDParam;
  using quda::DD_TIME_DIM;

  /**
     @brief The smallest time block size whose even-odd pattern (a period of 2*T
     time slices, the frozen width of the solver-side decomposition being zero,
     see time_schwarz_dd_param) divides the global time extent.  This is the
     condition the solvers impose on the time decomposition (see DDParam::check)
     and using the smallest block gives the largest number of decomposition
     regions.  A return value of zero means that the lattice admits no time
     decomposition of this form.
  */
  int pick_time_block()
  {
    const int global_t = quda::comm_dim(DD_TIME_DIM) * tdim;

    // T0 >= 2: a block of a single slice would make the even and the odd regions
    // one slice wide, which the solves below do not exercise
    for (int t = 2; t <= global_t / 2; t++) {
      if (global_t % (2 * t) == 0) return t;
    }
    return 0;
  }

  /// @brief Whether the given solver attaches a block (e.g. time-based)
  /// decomposition to its fields: only the GCR, CA-GCR and MR solvers implement
  /// the decomposed cycles
  bool supports_time_schwarz(QudaInverterType type)
  {
    return type == QUDA_GCR_INVERTER || type == QUDA_CA_GCR_INVERTER || type == QUDA_MR_INVERTER;
  }

  /// @brief A deterministic pseudo random value in [0, 1)
  double deterministic_rand(int i) { return 0.5 * (1.0 + std::sin(12.9898 * i + 78.233)); }

} // namespace

/// gauge field and inverter parameters, shared by all the checks
QudaGaugeParam gauge_param;
QudaInvertParam inv_param;
std::vector<char> gauge_;
std::array<void *, 4> gauge;

/**
   @brief Load a gauge field: the solves below need the Wilson operator, which
   requires a gauge field to be present on the device.
*/
void init_dd_invert_test(int argc, char **argv)
{
  gauge_param = newQudaGaugeParam();
  setWilsonGaugeParam(gauge_param);

  // all the gauge precisions are fixed to double (the solves are run in double
  // precision, see the checks in the fixture), so that the gauge field does not
  // depend on the precisions left unset on the command line
  gauge_param.cuda_prec = QUDA_DOUBLE_PRECISION;
  gauge_param.cuda_prec_sloppy = QUDA_DOUBLE_PRECISION;
  gauge_param.cuda_prec_precondition = QUDA_DOUBLE_PRECISION;
  gauge_param.cuda_prec_refinement_sloppy = QUDA_DOUBLE_PRECISION;
  gauge_param.cuda_prec_eigensolver = QUDA_DOUBLE_PRECISION;

  // Allocate host side memory for the gauge field (as in invert_test.cpp)
  gauge_.resize(4 * V * gauge_site_size * host_gauge_data_type_size);
  for (int i = 0; i < 4; i++) gauge[i] = gauge_.data() + i * V * gauge_site_size * host_gauge_data_type_size;
  constructHostGaugeField(gauge.data(), gauge_param, argc, argv);

  loadGaugeQuda(gauge.data(), &gauge_param);

  double plaq[3];
  plaqQuda(plaq);
  printfQuda("Computed plaquette is %e (spatial = %e, temporal = %e)\n", plaq[0], plaq[1], plaq[2]);
}

/**
   @brief The time decomposition the checks use, together with the field and
   projection helpers shared by the checks.
*/
class TimeDDInverterTest : public ::testing::Test
{
protected:
  /// the time block size the solves use (the smallest valid one, i.e. the one
  /// with the most decomposition regions)
  int time_block = 0;
  /// the same block size in the form the solvers take it (one entry per direction)
  int block_dim[QUDA_MAX_DIM] = {};

  /// the tolerance of the solves, and the bounds the checks use: the bounds leave
  /// room for the difference between the solver's own convergence measure and the
  /// quantities measured here
  static constexpr double solve_tol = 1e-8;
  static constexpr double residual_bound = 1e-5;
  static constexpr double solution_bound = 1e-2;

  void SetUp() override
  {
    if (!quda::is_enabled(QUDA_DOUBLE_PRECISION)) {
      printfQuda("Skipping: the checks are run in double precision\n");
      GTEST_SKIP();
    }
    if (!quda::is_enabled(QUDA_DD_TIME_BASIC)) {
      printfQuda("Skipping: QUDA_DOMAIN_DECOMPOSITION = %d does not enable the time-based DD\n",
                 QUDA_DOMAIN_DECOMPOSITION);
      GTEST_SKIP();
    }
    if (dslash_type != QUDA_WILSON_DSLASH) {
      printfQuda("Skipping: the checks use the Wilson operator (dslash type %d)\n", dslash_type);
      GTEST_SKIP();
    }
    if (cpu_prec != QUDA_DOUBLE_PRECISION || cuda_prec != QUDA_DOUBLE_PRECISION
        || cuda_prec_sloppy != QUDA_DOUBLE_PRECISION || cuda_prec_precondition != QUDA_DOUBLE_PRECISION) {
      printfQuda("Skipping: the checks need the gauge field and the solver in double precision (CPU %d, CUDA %d, "
                 "sloppy %d, precondition %d)\n",
                 cpu_prec, cuda_prec, cuda_prec_sloppy, cuda_prec_precondition);
      GTEST_SKIP();
    }

    time_block = pick_time_block();
    if (time_block == 0) {
      printfQuda("Skipping: no valid time block size for a time extent of %d\n", tdim);
      GTEST_SKIP();
    }
    block_dim[DD_TIME_DIM] = time_block;

    printfQuda("Time-based DD solves: time block size %d (T0 = %d, T1 = 0, period %d) on a global time extent of %d\n",
               time_block, time_block, 2 * time_block, quda::comm_dim(DD_TIME_DIM) * tdim);
  }

  /// @brief The device field parameters matching the fields of the solve
  quda::ColorSpinorParam make_cuda_param()
  {
    quda::ColorSpinorParam cs_param;
    constructWilsonTestSpinorParam(&cs_param, &inv_param, &gauge_param);
    return quda::ColorSpinorParam(cs_param, inv_param, QUDA_CUDA_FIELD_LOCATION);
  }
  /// @brief The host field parameters matching the fields of the solve (the
  /// parameters constructWilsonTestSpinorParam returns are host parameters)
  quda::ColorSpinorParam make_host_param()
  {
    quda::ColorSpinorParam cs_param;
    constructWilsonTestSpinorParam(&cs_param, &inv_param, &gauge_param);
    return cs_param;
  }



  /// @brief Zero the sites of @a a that lie outside the active domain of @a dd
  void project(quda::ColorSpinorField &a, const DDParam &dd)
  {
    a.DD(dd);
    a.projectDD();
    a.DD(quda::DD::reset);
  }

  /// @brief || a ||^2 restricted to the time regions selected by @a regions
  double region_norm2(quda::ColorSpinorField &a, int regions)
  {
    quda::ColorSpinorField dev(make_cuda_param());
    dev.copy(a);
    project(dev, quda::time_schwarz_dd_param(block_dim, regions));
    return double(quda::blas::norm2(dev));
  }

  /// @brief || a - P a ||^2 / || a ||^2: the fraction of @a a lying outside the
  /// active domain of @a dd, zero for a solution confined to the domain
  double outside_domain(quda::ColorSpinorField &a, const DDParam &dd)
  {
    quda::ColorSpinorField dev(make_cuda_param());
    dev.copy(a);
    const double norm2 = double(quda::blas::norm2(dev));

    quda::ColorSpinorField projected(make_cuda_param());
    projected.copy(a);
    project(projected, dd);
    const double outside = double(quda::blas::xmyNorm(projected, dev));

    return norm2 > 0.0 ? outside / norm2 : 0.0;
  }

  /// @brief || x - x_ref || / || x_ref ||
  double relative_difference(quda::ColorSpinorField &x, quda::ColorSpinorField &x_ref)
  {
    quda::ColorSpinorField dev(make_cuda_param());
    dev.copy(x);
    quda::ColorSpinorField ref(make_cuda_param());
    ref.copy(x_ref);

    const double diff2 = double(quda::blas::xmyNorm(ref, dev)); // dev -= ref
    const double ref2 = double(quda::blas::norm2(ref));
    return ref2 > 0.0 ? std::sqrt(diff2 / ref2) : 0.0;
  }

  /**
     @brief || P (b - M x) || / || b ||: the residual of the solve, computed with
     the operator the solve inverted (MatQuda) and restricted to the active domain
     of @a dd.  Pass nullptr for the full-lattice residual of a solve without a
     decomposition.
  */
  double residual_norm(quda::ColorSpinorField &x, quda::ColorSpinorField &b, const DDParam *dd = nullptr)
  {
    // r = M x on the device, with the same operator the solve inverted
    quda::ColorSpinorField r_dev(make_cuda_param());
    MatQuda(r_dev.data(), x.data(), &inv_param);

    // r -= b on the host (both are double precision fields)
    quda::ColorSpinorField r_host(make_host_param());
    quda::ColorSpinorField b_host(make_host_param());
    r_host.copy(r_dev);
    b_host.copy(b);

    // both fields are created from the same parameters, so they must have the
    // same layout, which the element-wise subtraction below relies on.  The
    // check cannot be fatal here, since ASSERT_* requires a void function while
    // this one returns the residual: record the failure and return a residual
    // that fails the bound of the caller instead.
    if (r_host.Bytes() != b_host.Bytes()) {
      ADD_FAILURE() << "the fields of the check must have the same layout";
      return std::numeric_limits<double>::quiet_NaN();
    }

    auto *r = static_cast<double *>(r_host.data());
    auto *b_data = static_cast<double *>(b_host.data());
    for (size_t i = 0; i < r_host.Bytes() / sizeof(double); i++) r[i] -= b_data[i];
    r_dev.copy(r_host);

    if (dd) project(r_dev, *dd);
    const double residual2 = double(quda::blas::norm2(r_dev));
    const double b2 = double(quda::blas::norm2(b));

    return b2 > 0.0 ? std::sqrt(residual2 / b2) : 0.0;
  }

  /// @brief Fill the device field @a a with a deterministic pseudo random
  /// pattern (through a host copy: the pattern is defined on the host layout)
  void fill_random(quda::ColorSpinorField &a)
  {
    quda::ColorSpinorField host(make_host_param());
    auto *data = static_cast<double *>(host.data());
    for (size_t i = 0; i < host.Bytes() / sizeof(double); i++) data[i] = deterministic_rand(static_cast<int>(i));
    a.copy(host);
  }

  /**
     @brief The parameters of the solves: a GCR solve with an optional Schwarz
     inner solver, run in double precision.

     @param[in] inner Inner (Schwarz) solver, QUDA_INVALID_INVERTER for none
     @param[in] schwarz Schwarz type
     @param[in] regions The time regions to invert, i.e. the case of the
                        decomposition (see DDTimeCase): 0 = even and odd,
                        1 = even, 2 = odd, 3 = omega0, 4 = omega1
  */
  void set_solve_params(QudaInverterType inner, QudaSchwarzType schwarz, int regions)
  {
    inv_param = newQudaInvertParam();
    setInvertParam(inv_param); // parameters from the command line

    inv_param.inv_type = QUDA_GCR_INVERTER;
    inv_param.inv_type_precondition = inner;
    inv_param.solution_type = QUDA_MAT_SOLUTION;
    inv_param.solve_type = QUDA_DIRECT_SOLVE;
    inv_param.matpc_type = QUDA_MATPC_EVEN_EVEN;
    inv_param.residual_type = QUDA_L2_RELATIVE_RESIDUAL;
    inv_param.tol = solve_tol;
    inv_param.tol_hq = 0.0;
    inv_param.maxiter = 500;
    inv_param.gcrNkrylov = 32;
    inv_param.maxiter_precondition = 50;
    inv_param.tol_precondition = 1e-4;
    // an additive Schwarz cycle does several steps of the inner solver per
    // preconditioner application; the multiplicative cycle alternates the time
    // regions and needs an even number of steps (see the MR solver)
    inv_param.precondition_cycle = (schwarz == QUDA_MULTIPLICATIVE_SCHWARZ ? 2 : 10);
    inv_param.pipeline = 0;
    inv_param.compute_true_res = 1;
    inv_param.use_init_guess = QUDA_USE_INIT_GUESS_NO;
    inv_param.dslash_type = QUDA_WILSON_DSLASH;

    // the decomposition: a positive time block size switches on the time-based
    // DD (see SolverParam::do_time_schwarz), and all the spatial block sizes
    // stay zero (the spatial directions are not decomposed)
    inv_param.schwarz_type = schwarz;
    for (int d = 0; d < QUDA_MAX_DIM; d++) inv_param.schwarz_block[d] = 0;
    inv_param.schwarz_block[DD_TIME_DIM] = time_block;
    inv_param.schwarz_blocks = regions;

    inv_param.cpu_prec = QUDA_DOUBLE_PRECISION;
    inv_param.cuda_prec = QUDA_DOUBLE_PRECISION;
    inv_param.cuda_prec_sloppy = QUDA_DOUBLE_PRECISION;
    inv_param.cuda_prec_refinement_sloppy = QUDA_DOUBLE_PRECISION;
    inv_param.cuda_prec_precondition = QUDA_DOUBLE_PRECISION;
    inv_param.cuda_prec_eigensolver = QUDA_DOUBLE_PRECISION;
    inv_param.struct_size = sizeof(inv_param);
  }

  /**
     @brief Check the invariants of a solve that used the time decomposition
     @a dd: the solution is confined to the inverted time regions, it reproduces
     the reference solution, and the projected residual is as small as requested.

     @param[in] x Solution of the decomposed solve
     @param[in] b Source of the solve
     @param[in] x_ref Reference solution the source was built from
     @param[in] dd The decomposition the solve used
     @param[in] regions The time regions that were inverted, i.e. the case of the
                        decomposition (see DDTimeCase): 0 = even and odd,
                        1 = even, 2 = odd, 3 = omega0, 4 = omega1
     @param[in] iters Number of iterations the solve took
  */
  void check_solution(quda::ColorSpinorField &x, quda::ColorSpinorField &b, quda::ColorSpinorField &x_ref,
                      const DDParam &dd, int regions, int iters)
  {
    // the sites outside of the inverted regions hold no data: the masked updates
    // never write them, so this must hold to machine precision
    const double x2 = region_norm2(x, 0);
    EXPECT_GT(x2, 0.0) << "the solution must not vanish";
    EXPECT_LE(outside_domain(x, dd), 1e-20) << "the solution is not confined to the inverted regions";

    // which of the time regions carry a solution (the omega cases include their
    // active region; the frozen width is zero here, so they have no frozen slices)
    const double even2 = region_norm2(x, 1);
    const double odd2 = region_norm2(x, 2);
    const double min_content = 1e-6 * x2;
    if (regions == 0 || regions == 1 || regions == 3) {
      EXPECT_GT(even2, min_content) << "the even time regions must carry a solution";
    } else {
      EXPECT_LE(even2, 1e-20 * x2) << "the even time regions must be empty (they are not inverted)";
    }
    if (regions == 0 || regions == 2 || regions == 4) {
      EXPECT_GT(odd2, min_content) << "the odd time regions must carry a solution";
    } else {
      EXPECT_LE(odd2, 1e-20 * x2) << "the odd time regions must be empty (they are not inverted)";
    }

    // the solution of the projected system is the reference solution
    EXPECT_LT(iters, inv_param.maxiter) << "the solver did not converge in " << inv_param.maxiter << " iterations";
    const double solution_error = relative_difference(x, x_ref);
    EXPECT_LE(solution_error, solution_bound) << "the solution differs from the reference solution by "
                                              << solution_error;

    // and the projected residual is as small as the solver tolerance requests
    const double residual = residual_norm(x, b, &dd);
    EXPECT_LE(residual, residual_bound) << "the projected residual is " << residual;
  }

  /**
     @brief Solve M x = b with a time-based Schwarz decomposition and check the
     invariants of the decomposed solve.

     The source is built as b = P M x_ref, with the reference solution x_ref
     already restricted to the inverted regions.  Since x_ref lies in the domain,
     P M x_ref = P M P x_ref: the source is the right-hand side of the projected
     system and x_ref is its unique solution.  This is what makes the solution of
     the decomposed solve comparable to a known result.

     @param[in] inner Inner (Schwarz) solver
     @param[in] schwarz Schwarz type
     @param[in] regions The time regions to invert, i.e. the case of the
                        decomposition (see DDTimeCase): 0 = even and odd,
                        1 = even, 2 = odd, 3 = omega0, 4 = omega1
  */
  void run_case(QudaInverterType inner, QudaSchwarzType schwarz, int regions)
  {
    // the region selection of multiplicative Schwarz is implemented by the MR
    // solver, which alternates the two regions: the outer regions stay at 0
    ASSERT_TRUE(schwarz != QUDA_MULTIPLICATIVE_SCHWARZ || regions == 0)
      << "the solvers ignore the region selection for multiplicative Schwarz";
    ASSERT_TRUE(supports_time_schwarz(inner)) << "the inner solver does not implement the decomposed cycles";
    SCOPED_TRACE("inner solver " + std::to_string(inner) + ", schwarz type " + std::to_string(schwarz) + ", regions "
                 + std::to_string(regions));

    // the decomposition the solvers set up for the requested region selection
    const DDParam dd = quda::time_schwarz_dd_param(block_dim, regions);

    set_solve_params(inner, schwarz, regions);

    const quda::SolverParam params(inv_param);
    ASSERT_TRUE(params.do_time_schwarz()) << "the solve does not use the time-based decomposition";

    quda::ColorSpinorParam cs_param;
    constructWilsonTestSpinorParam(&cs_param, &inv_param, &gauge_param);
    ASSERT_EQ(cs_param.siteSubset, QUDA_FULL_SITE_SUBSET) << "the checks need a full-lattice solution";

    // the solve runs on device fields (the interface only works on those), i.e.
    // on the fields the invert_test drivers use
    const quda::ColorSpinorParam cuda_param = make_cuda_param();

    // the reference solution, restricted to the inverted regions
    quda::ColorSpinorField x_ref(cuda_param);
    fill_random(x_ref);
    project(x_ref, dd);

    // the source, i.e. the right-hand side of the projected system
    quda::ColorSpinorField b(cuda_param);
    MatQuda(b.data(), x_ref.data(), &inv_param);
    project(b, dd);

    // the solve, with a zero initial guess (use_init_guess = NO)
    quda::ColorSpinorField x(cuda_param);
    invertQuda(x.data(), b.data(), &inv_param);
    const int iters = inv_param.iter;

    check_solution(x, b, x_ref, dd, regions, iters);
  }

  /**
     @brief The control: with a time block size but without a Schwarz type the
     decomposition is not attached, so this is an ordinary solve of the full
     system, whose solution is not confined to the time regions.

     The source is built as b = M x_ref with an unrestricted reference solution,
     so the solve has a known solution which is not confined to the domain (unlike
     the solutions of the decomposed solves above).
  */
  void run_control()
  {
    // the block size is set, but without a Schwarz type the solvers do not
    // attach a decomposition (see SolverParam::do_block_schwarz)
    set_solve_params(QUDA_INVALID_INVERTER, QUDA_INVALID_SCHWARZ, 0);
    ASSERT_FALSE(quda::SolverParam(inv_param).do_block_schwarz()) << "the control must not use the DD";

    const quda::ColorSpinorParam cuda_param = make_cuda_param();

    quda::ColorSpinorField x_ref(cuda_param);
    fill_random(x_ref);

    quda::ColorSpinorField b(cuda_param);
    MatQuda(b.data(), x_ref.data(), &inv_param);

    quda::ColorSpinorField x(cuda_param);
    invertQuda(x.data(), b.data(), &inv_param);
    const int iters = inv_param.iter;

    // the plain solve reproduces the reference solution ...
    EXPECT_LT(iters, inv_param.maxiter) << "the solver did not converge in " << inv_param.maxiter << " iterations";
    const double solution_error = relative_difference(x, x_ref);
    EXPECT_LE(solution_error, solution_bound) << "the plain solve does not reproduce the reference solution";

    // ... with a small residual ...
    const double residual = residual_norm(x, b);
    EXPECT_LE(residual, residual_bound) << "the residual of the plain solve is " << residual;

    // ... but, unlike a decomposed solve, it is not confined to the time regions:
    // this is the control for the confinement checks of the tests above
    const double content = outside_domain(x, quda::time_schwarz_dd_param(block_dim, 0));
    EXPECT_GT(content, 0.1) << "an undecomposed solve must not be confined to the time regions";
  }
};

// -----------------------------------------------------------------------------
// The checks: each one solves the projected system with a different combination
// of decomposition and solver, and verifies the properties of the result
// -----------------------------------------------------------------------------

/// additive Schwarz: the two time regions are inverted independently (both are
/// active in the same cycle, see time_schwarz_dd_param)
TEST_F(TimeDDInverterTest, AdditiveSchwarzMR) { run_case(QUDA_MR_INVERTER, QUDA_ADDITIVE_SCHWARZ, 0); }
TEST_F(TimeDDInverterTest, AdditiveSchwarzCAGCR) { run_case(QUDA_CA_GCR_INVERTER, QUDA_ADDITIVE_SCHWARZ, 0); }

/// multiplicative Schwarz: the MR inner solver alternates the two time regions,
/// one region per step (see the DD setup in inv_mr_quda.cpp)
TEST_F(TimeDDInverterTest, MultiplicativeSchwarzMR) { run_case(QUDA_MR_INVERTER, QUDA_MULTIPLICATIVE_SCHWARZ, 0); }

/// the region selection: with additive Schwarz only the selected regions are
/// inverted, so the solution is confined to them (the outer solve uses the same
/// selection, see inv_gcr_quda.cpp)
TEST_F(TimeDDInverterTest, AdditiveSchwarzEvenRegions) { run_case(QUDA_MR_INVERTER, QUDA_ADDITIVE_SCHWARZ, 1); }
TEST_F(TimeDDInverterTest, AdditiveSchwarzOddRegions) { run_case(QUDA_MR_INVERTER, QUDA_ADDITIVE_SCHWARZ, 2); }

/// the omega cases (arXiv:1609.02419): the selected region together with the
/// frozen regions on either side of it.  The frozen width of the solver-side
/// decomposition is still zero (the solvers do not request one yet, see
/// time_schwarz_dd_param), so the omega cases coincide with even and odd here and
/// the checks are the ones of the two tests above; the omega pattern itself is
/// covered by the DD-level tests of dd_test.
TEST_F(TimeDDInverterTest, AdditiveSchwarzOmega0Regions) { run_case(QUDA_MR_INVERTER, QUDA_ADDITIVE_SCHWARZ, 3); }
TEST_F(TimeDDInverterTest, AdditiveSchwarzOmega1Regions) { run_case(QUDA_MR_INVERTER, QUDA_ADDITIVE_SCHWARZ, 4); }

/// the control: a time block size without a Schwarz type does not switch on the
/// decomposition, so the solve is not confined to the time regions
TEST_F(TimeDDInverterTest, NoDecomposition) { run_control(); }

/**
   @brief The test harness: the gauge field the solves need is loaded after the
   generic initialisation (command line, comms grid, QUDA itself).
*/
struct dd_invert_test : quda_test {
  void display_info() const override
  {
    quda_test::display_info();
    printfQuda("Solve checks for the time-based domain decomposition\n");
  }

  void init()
  {
    quda_test::init();
    init_dd_invert_test(argc, argv);
  }

  ~dd_invert_test() { freeGaugeQuda(); }

  dd_invert_test(int argc, char **argv) : quda_test("DD invert test", argc, argv) { }
};

int main(int argc, char **argv)
{
  dd_invert_test test(argc, argv);
  test.init();
  return test.execute();
}

