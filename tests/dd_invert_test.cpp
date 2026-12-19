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
//   * the solution lies in the range of P, i.e. it vanishes on the time slices the
//     inverted regions do not include (the frozen slices, unless the case is one
//     of the omega ones, which include them, see DDTimeCase)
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
// TimeDDInverter.AdditiveSchwarzEvenRegionsLegacy
//                                             the even regions on the legacy
//                                             description of the decomposition,
//                                             which has no frozen width
// TimeDDInverter.AdditiveSchwarzOmega0Regions omega0: the even regions and the
//                                             frozen ones on either side of them
// TimeDDInverter.AdditiveSchwarzOmega1Regions omega1: the odd regions and the
//                                             frozen ones on either side of them
// TimeDDInverter.NoDecomposition              the control: a time block size
//                                             without a Schwarz type does not
//                                             switch on the decomposition, so the
//                                             solve is not confined to the time
//                                             regions
//
// The 4D block mask (Phase 4 of doc/DD4D_Schur_complement_plan.md) is the second
// decomposition these checks cover: BlockMaskInverterTest drives the same solves
// with a mask of the interface (QudaInvertParam::dd) instead of the time pattern,
// i.e. it solves the region-restricted system
//
//    P_R D P_R x = P_R b    (R one region of the mask, D the full Wilson operator)
//
// and verifies the same properties (the solution confined to R, reproduced from the
// reference solution its source was built from, and the residual on R as small as
// requested), together with the control that a solve without the mask is not
// confined to R and the requests a mask solve rejects:
//
// BlockMaskInverterTest.BlockMaskRegionSolveMR    additive Schwarz, MR inner solver
// BlockMaskInverterTest.BlockMaskRegionSolveCAGCR additive Schwarz, CA-GCR inner
// BlockMaskInverterTest.BlockMaskRegionSolveGCR   no inner solver (the outer GCR
//                                                 acts on the restricted operator)
// BlockMaskInverterTest.BlockMaskRegionSolveWithoutSchwarzType
//                                                 the mask switches the
//                                                 decomposition on without a
//                                                 Schwarz type (see
//                                                 SolverParam::do_mask_schwarz)
// BlockMaskInverterTest.BlockMaskRegionSolveCoupled / ...CoupledMR
//                                                 the coupled piece of the
//                                                 domain (no_region_hopping =
//                                                 QUDA_BOOLEAN_FALSE), i.e. the
//                                                 operator of the region set as
//                                                 one domain
// BlockMaskInverterTest.BlockMaskRegionSolveCoupledOmega / ...CoupledOmegaMR
//                                                 the same on a domain of *two*
//                                                 regions (the Omega_i = i u f of
//                                                 the Schur complement, see run_
//                                                 mask_case), where the coupled
//                                                 and the block-local piece are
//                                                 different operators of that
//                                                 domain
// BlockMaskInverterTest.BlockMaskRegionSolveControl
//                                                 the control: without the mask
//                                                 the solve is not confined to R
// BlockMaskInverterTest.BlockMaskSolveRequestCheck
//                                                 the requests a mask solve
//                                                 rejects (a one-sided piece, a
//                                                 multiplicative cycle, and a path
//                                                 without the lattice)
//
// The checks pick the pattern they run on: the smallest time block size whose
// period divides the global time extent, and the width of the frozen regions of
// --dd-frozen-width if it is positive (one slice otherwise, so that the frozen
// regions and the omega cases are exercised by default; a lattice that admits no
// pattern with a frozen region uses a zero width for the default, and skips the
// checks when a frozen width was requested explicitly).  The region selection of
// each check is the one of its name, and a zero frozen width switches the checks
// to the legacy description of the decomposition, which is the one the solvers
// build while they have no interface request to take it from (see
// set_solve_params).
//
// The checks need a GPU, the decomposition they exercise to be compiled in
// (QUDA_DOMAIN_DECOMPOSITION & 2 for the time-based one, & 4 for the 4D block mask;
// a check skips when its decomposition is not compiled in) and a gauge field, hence
// they live in their own binary rather than in the invert_test matrix (which compares
// against host reference solves that know nothing about domain decomposition).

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
  using quda::DDTimeCase;
  using quda::DD_TIME_DIM;

  /**
     @brief The smallest time block size whose even-odd pattern (a period of
     2*(T + T1) time slices for the frozen width T1, see time_schwarz_dd_param)
     divides the global time extent.  This is the condition the solvers impose on
     the time decomposition (see DDParam::check) and using the smallest block
     gives the largest number of decomposition regions.  A return value of zero
     means that the lattice admits no time decomposition of this form.

     @param[in] time_frozen_width Width T1 of the frozen regions of the pattern
  */
  int pick_time_block(int time_frozen_width)
  {
    const int global_t = quda::comm_dim(DD_TIME_DIM) * tdim;

    // T0 >= 2: a block of a single slice would make the even and the odd regions
    // one slice wide, which the solves below do not exercise
    for (int t = 2; t <= global_t / 2 - time_frozen_width; t++) {
      if (global_t % (2 * (t + time_frozen_width)) == 0) return t;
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

  /// @brief The number of lattice directions a 4D block mask decomposes: the mask
  /// labels the coarse grid of the four directions a dslash works on (the directions
  /// beyond them are single blocks, their extent and their block size are zero, see
  /// DDRegionPattern)
  constexpr int dd_mask_dim = 4;

  /// @brief The global extent of the test lattice the mask of the checks labels: the
  /// extents of one rank times the ranks the lattice is split over (a mask labels the
  /// global coarse grid, see DDRegionPattern)
  void block_mask_lattice(int global_dim[QUDA_MAX_DIM])
  {
    const int local[QUDA_MAX_DIM] = {xdim, ydim, zdim, tdim};
    for (int d = 0; d < dd_mask_dim; d++) global_dim[d] = quda::comm_dim(d) * local[d];
    for (int d = dd_mask_dim; d < QUDA_MAX_DIM; d++) global_dim[d] = 0;
  }

  /// @brief A block size of a direction with @a extent sites that cuts it into a
  /// number of blocks which is a multiple of the period @a period of the
  /// alternation, i.e. satisfies the closure rule of DDRegionPattern (nb % P == 0):
  /// the smallest such number of blocks, i.e. the biggest block size
  /// @param[in] extent The global extent of the direction
  /// @param[in] period The period P of the alternation
  /// @return The block size (a divisor of @a extent)
  int block_size_for_period(int extent, int period)
  {
    for (int nb = period; nb <= extent; nb += period)
      if (extent % nb == 0) return extent / nb;
    errorQuda("The extent %d has no number of blocks that is a multiple of the period %d", extent, period);
    return 0;
  }

  /// @brief The bit a region has in a QudaDDParam selector: region_in and region_out
  /// are bitmasks over the regions of the mask, so the region r is selected by the
  /// bit 1 << r (see QudaDDParam)
  int region_bit(int region)
  {
    if (region < 0 || region >= quda::DD_MAX_INTERFACE_REGIONS)
      errorQuda("region_bit: the interface names the regions [0, %d), got %d", quda::DD_MAX_INTERFACE_REGIONS, region);
    return 1 << region;
  }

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
  /// the width T1 of the frozen regions of the pattern the solves use: the frozen
  /// width of the command line if it is positive, otherwise one slice, and zero
  /// only for a lattice that admits no pattern with a frozen region (see SetUp)
  int time_frozen_width = 0;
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

    // The frozen width of the pattern: the one of the command line if it is
    // positive, otherwise one slice, so that the checks exercise the frozen
    // regions - and the omega cases, which need a positive width to differ from
    // even and odd (see DDTimeCase) - by default.  A lattice that admits no
    // pattern with a frozen region (a small time extent) falls back to a zero
    // width for the default (where the omega cases coincide with even and odd),
    // while an explicit request the lattice cannot host skips the checks.
    if (dd_frozen_width > 0) {
      time_frozen_width = dd_frozen_width;
    } else {
      time_frozen_width = pick_time_block(1) != 0 ? 1 : 0;
    }
    time_block = pick_time_block(time_frozen_width);
    if (time_block == 0) {
      printfQuda("Skipping: no time block size whose pattern (T1 = %d) divides the global time extent of %d\n",
                 time_frozen_width, quda::comm_dim(DD_TIME_DIM) * tdim);
      GTEST_SKIP();
    }
    block_dim[DD_TIME_DIM] = time_block;

    printfQuda("Time-based DD solves: time block size %d (T0 = %d, T1 = %d, period %d) on a global time extent of %d\n",
               time_block, time_block, time_frozen_width, 2 * (time_block + time_frozen_width),
               quda::comm_dim(DD_TIME_DIM) * tdim);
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
    project(dev, quda::time_schwarz_dd_param(block_dim, regions, time_frozen_width));
    return double(quda::blas::norm2(dev));
  }

  /// @brief || a ||^2 restricted to the frozen slices of the pattern: omega0 is
  /// the even regions together with the frozen ones on either side of them, so
  /// the difference of the two norms below is the norm over the frozen slices
  /// (both domains are unions of whole time slices).  It is identically zero
  /// while the pattern has no frozen region (T1 = 0), where omega0 and even
  /// select the same slices (see DDTimeCase).  Note that the even_odd domain
  /// cannot be used for this difference: it holds the odd regions instead of the
  /// frozen ones, so the two differences differ by both of them.
  double frozen_norm2(quda::ColorSpinorField &a)
  {
    return region_norm2(a, static_cast<int>(DDTimeCase::omega0)) - region_norm2(a, static_cast<int>(DDTimeCase::even));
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
     @brief The parameters every check of the two decompositions solves with: a GCR
     solve with an optional Schwarz inner solver, run in double precision.

     The decomposition of the solve is left to the caller (see set_solve_params and
     set_mask_solve_params), which only adds the description of the decomposition of
     its checks: this clears the legacy fields of the decomposition and the request
     of the interface (which also clears whatever setInvertParam took from the
     command line).

     @param[in] inner Inner (Schwarz) solver, QUDA_INVALID_INVERTER for none
     @param[in] schwarz Schwarz type
  */
  void set_common_solve_params(QudaInverterType inner, QudaSchwarzType schwarz)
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

    // no decomposition yet: the caller adds the description of its own
    inv_param.schwarz_type = schwarz;
    for (int d = 0; d < QUDA_MAX_DIM; d++) inv_param.schwarz_block[d] = 0;
    inv_param.schwarz_blocks = 0;
    inv_param.dd = QudaDDParam();

    inv_param.cpu_prec = QUDA_DOUBLE_PRECISION;
    inv_param.cuda_prec = QUDA_DOUBLE_PRECISION;
    inv_param.cuda_prec_sloppy = QUDA_DOUBLE_PRECISION;
    inv_param.cuda_prec_refinement_sloppy = QUDA_DOUBLE_PRECISION;
    inv_param.cuda_prec_precondition = QUDA_DOUBLE_PRECISION;
    inv_param.cuda_prec_eigensolver = QUDA_DOUBLE_PRECISION;
    // The checks hand the interface fields on the device (MatQuda/invertQuda are
    // called with the device pointers of the fields make_cuda_param builds), so
    // the pointers it is given are device pointers and not the host ones
    // setInvertParam() assumes (see the constructor it feeds:
    // ColorSpinorParam(h_in, inv_param, ..., inv_param.input_location)), and
    // their layout is the internal one of a device field rather than the host
    // order QUDA_DIRAC_ORDER describes: the interface wraps the pointers in
    // fields of the order the parameters name, and a device field of any other
    // order is not a field the BLAS may read (see vector_ref::isNative).  This is
    // the combination invertMultiQuda uses when it hands its solves device
    // pointers (see the param_copy it builds there).
    inv_param.input_location = QUDA_CUDA_FIELD_LOCATION;
    inv_param.output_location = QUDA_CUDA_FIELD_LOCATION;
    inv_param.dirac_order = QUDA_INTERNAL_DIRAC_ORDER;
    inv_param.struct_size = sizeof(inv_param);
  }

  /**
     @brief The parameters of a time-based solve (see set_common_solve_params).

     @param[in] inner Inner (Schwarz) solver, QUDA_INVALID_INVERTER for none
     @param[in] schwarz Schwarz type
     @param[in] regions The time regions to invert, i.e. the case of the
                        decomposition (see DDTimeCase): 0 = even and odd,
                        1 = even, 2 = odd, 3 = omega0, 4 = omega1
  */
  void set_solve_params(QudaInverterType inner, QudaSchwarzType schwarz, int regions)
  {
    set_common_solve_params(inner, schwarz);

    // The decomposition: a positive time block size switches on the time-based DD
    // (see SolverParam::do_time_schwarz) and all the spatial block sizes stay zero
    // (the spatial directions are not decomposed).  A decomposed solve requests it
    // through the interface (QudaInvertParam::dd) while the pattern has a frozen
    // region, since that is the only description that carries the frozen width,
    // and through the legacy fields (the block size and the region selection)
    // while it has none: SolverParam prefers the interface over the legacy fields
    // and rejects a mix of the two descriptions, so exactly one of them is set.
    // The control is the one case without a decomposition: its block size alone
    // does not switch one on (see SolverParam::do_block_schwarz).
    if (schwarz != QUDA_ADDITIVE_SCHWARZ && schwarz != QUDA_MULTIPLICATIVE_SCHWARZ) {
      inv_param.schwarz_block[DD_TIME_DIM] = time_block;
    } else if (time_frozen_width > 0) {
      inv_param.dd = quda::block_schwarz_dd_request(QUDA_DD_TIME_EVEN_ODD, block_dim, regions, time_frozen_width);
    } else {
      inv_param.schwarz_block[DD_TIME_DIM] = time_block;
      inv_param.schwarz_blocks = regions;
    }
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

    // which of the time regions carry a solution: the even and the odd ones by
    // the region selection, and the frozen ones for the omega cases, which
    // include them in their domain (see DDTimeCase).  With T1 = 0 the pattern has
    // no frozen slices and the frozen norm below is identically zero.
    const double even2 = region_norm2(x, 1);
    const double odd2 = region_norm2(x, 2);
    const double frozen2 = frozen_norm2(x);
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
    if (time_frozen_width > 0) {
      // the frozen slices exist only while the pattern has a frozen region
      if (regions == 3 || regions == 4) {
        EXPECT_GT(frozen2, min_content) << "the frozen time regions must carry a solution (the omega case "
                                           "includes them in its domain)";
      } else {
        EXPECT_LE(frozen2, 1e-20 * x2) << "the frozen time regions must be empty (they are not inverted)";
      }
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
    const DDParam dd = quda::time_schwarz_dd_param(block_dim, regions, time_frozen_width);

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
     @brief Run a check on the pattern with @a frozen_width instead of the one of
     the fixture, i.e. on the description the solvers use for it (the legacy one
     for a zero width, the interface one otherwise, see set_solve_params).  A
     lattice that admits no such pattern is skipped.

     @param[in] inner Inner (Schwarz) solver
     @param[in] schwarz Schwarz type
     @param[in] regions The time regions to invert (see run_case)
     @param[in] frozen_width Width T1 of the frozen regions
  */
  void run_case_with_frozen_width(QudaInverterType inner, QudaSchwarzType schwarz, int regions, int frozen_width)
  {
    if (frozen_width == time_frozen_width) {
      run_case(inner, schwarz, regions);
      return;
    }

    const int block = pick_time_block(frozen_width);
    if (block == 0) {
      printfQuda("Skipping: no time block size whose pattern (T1 = %d) divides the global time extent of %d\n",
                 frozen_width, quda::comm_dim(DD_TIME_DIM) * tdim);
      GTEST_SKIP();
    }

    const int width_saved = time_frozen_width, block_saved = time_block, dim_saved = block_dim[DD_TIME_DIM];
    time_frozen_width = frozen_width;
    time_block = block;
    block_dim[DD_TIME_DIM] = block;
    run_case(inner, schwarz, regions);
    time_frozen_width = width_saved;
    time_block = block_saved;
    block_dim[DD_TIME_DIM] = dim_saved;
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
    // this is the control for the confinement checks of the tests above.  The
    // domain of the check has to be a proper subset of the lattice for every
    // pattern, which the even regions are (the even_odd domain is the whole
    // lattice while the frozen width is zero, see DDTimeCase, i.e. it would make
    // this check vacuous).
    const double content = outside_domain(x, quda::time_schwarz_dd_param(block_dim, 1, time_frozen_width));
    EXPECT_GT(content, 0.1) << "an undecomposed solve must not be confined to the time regions";
  }
};

// -----------------------------------------------------------------------------
// The checks of the 4D block mask solve (Phase 4 of the DD plan)
// -----------------------------------------------------------------------------

/**
   @brief The solve checks of the 4D block mask: the same solves as the time-based
   checks above, on the region-restricted operator of the mask of the interface
   (QudaInvertParam::dd) instead of a time pattern.

   The mask of a check is the regular pattern of §3.4 of the plan (DDRegionPattern):
   the coarse grid of the blocks of all four directions, labelled by the period-2
   alternation, i.e. the parity of the blocks (the level-1 labels of the pattern) -
   the pattern the operator checks of dd_test label as well.  It has two regions (the
   even and the odd blocks) and 16 blocks on the test lattice, so the domain of a
   solve, which is one of its regions, is a proper subset of the lattice (see
   run_mask_case).

   The domain of a solve is a region set of the mask of the fixture (one region by
   default, but a check may name several, see run_mask_case), and the checks that
   need a domain of several regions replace the pattern with one that has a frozen
   region (set_mask_frozen_pattern): its mask has three regions, so the even and the
   frozen one form the two-region domain Ωe = e ∪ f of the Schur complement (see
   BlockMaskRegionSolveCoupledOmega).

   Every check solves the restricted system

     P_R D P_R x = P_R b      (R one region of the mask, D the full Wilson operator)

   through the interface, where the request describes R as the domain of the solve
   and the piece of the mask as its operator (QudaDDParam::region_out with
   no_region_hopping, see SolverParam: the block-local rule and the coupled one are
   the two operators of that domain the mask offers, and they agree on the one
   region of these checks), and verifies the properties that define such a solve:

     * the solution lies in the range of P_R, i.e. it holds zero outside of R (the
       masked updates never write those sites, so this holds to machine precision)
     * the solution reproduces the reference solution its source was built from:
       every check builds its source as b = P_R D P_R x_ref (the operator of the
       solve, MatQuda with the request), so the restricted system is known to have
       x_ref as its unique solution
     * the residual P_R (b - D x) of the solve is as small as its tolerance requests

   and, as the control, that a solve without the mask is not confined to R: without
   that, a request the interface ignored would satisfy the checks above as well.

   The fixture derives from the time-based one to reuse its field and measurement
   helpers (make_cuda_param, project, outside_domain, relative_difference,
   residual_norm and fill_random), since a solution and a residual are measured the
   same way for either decomposition.  The decomposition of its checks is the mask, so
   it replaces the SetUp of the base fixture (the time pattern is neither chosen nor
   needed here) and sets the parameters of its own solves (set_mask_solve_params).

   The checks need a GPU, the block mask to be compiled in
   (QUDA_DOMAIN_DECOMPOSITION & 4) and a gauge field, i.e. they live in this binary
   for the same reason the time-based checks do.
*/
class BlockMaskInverterTest : public TimeDDInverterTest
{
protected:
  /// The coarse pattern the mask of the checks labels: the period-2 alternation of
  /// the blocks of all four directions, i.e. the parity of the blocks (see
  /// DDRegionPattern), so that every hopping direction of the operator is cut by a
  /// region border and the coarse grid has 16 blocks (see SetUp)
  quda::DDRegionPattern pattern;
  /// The number of regions of the mask, i.e. the number of labels of its coarse grid
  int regions = 0;
  /// The label of every block of the coarse grid, in dd_block_index() order: the
  /// array the request of a check borrows (QudaDDParam::region_label only borrows it,
  /// the decomposition copies it, see dd_mask_from_request)
  std::vector<uint8_t> label;
  /// The full local extent of the lattice the checks solve on: the global extent the
  /// coarse grid of the mask follows from is comm_dim(d)*local_dim[d] (see
  /// dd_mask_from_request)
  int local_dim[QUDA_MAX_DIM] = {};

  void SetUp() override
  {
    // the same skips as the fixture above: the checks of the two decompositions run
    // on the same lattice, the same fields and the same gauge field
    if (!quda::is_enabled(QUDA_DOUBLE_PRECISION)) {
      printfQuda("Skipping: the checks are run in double precision\n");
      GTEST_SKIP();
    }
    if (!quda::is_enabled(QUDA_DD_BLOCK_MASK)) {
      printfQuda("Skipping: QUDA_DOMAIN_DECOMPOSITION = %d does not enable the 4D block mask\n",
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

    // the coarse grid of the pattern: the blocks of every direction, each cut into a
    // number of blocks that is a multiple of the period 2 of the alternation (the
    // closure rule of DDRegionPattern), i.e. the alternation labels the blocks by
    // their parity
    int gDim[QUDA_MAX_DIM];
    block_mask_lattice(gDim);
    for (int d = 0; d < dd_mask_dim; d++) {
      pattern.gDim[d] = gDim[d];
      pattern.block_dim[d] = block_size_for_period(gDim[d], 2);
    }

    // The mask of the pattern and the labels of its coarse grid: the labels are the
    // host-side geometry (build_dd_block_labels) and the mask is the same coarse grid
    // with the device copy of them, which a request of the checks is turned into as
    // well.  The device has to be initialised for the mask, which the test binary
    // provides (the gauge field is loaded before the checks run).
    //
    // A check that solves on a domain of several regions replaces the pattern of the
    // fixture (see set_mask_frozen_pattern), so the mask of the checks is not built
    // here but by the helper the two use.
    set_mask_pattern(pattern);

    // The domain of a solve is one of the regions of the mask, so the mask has to
    // have more than one for the confinement checks to be meaningful, and a request
    // has to be able to name every region (the selector of the interface is a 32 bit
    // mask, see QudaDDParam::region_in).
    ASSERT_GE(regions, 2) << "the pattern of the checks must have at least two regions";
    ASSERT_LE(regions, quda::DD_MAX_INTERFACE_REGIONS) << "the interface names at most that many regions";

    // the local extent of the lattice: the coarse grid of the mask follows from its
    // global extent, comm_dim(d)*local_dim[d] (see dd_mask_from_request)
    local_dim[0] = xdim;
    local_dim[1] = ydim;
    local_dim[2] = zdim;
    local_dim[3] = tdim;
  }

  /**
     @brief Build the mask of @a p and the labels of its coarse grid, i.e. make @a p
     the pattern the checks of the fixture run on.

     The labels are the host-side geometry of the pattern
     (build_dd_block_labels), the region count is the K of its mask and the mask
     itself is the coarse grid with the device copy of the labels, which a request
     of the checks is turned into as well (dd_mask_from_request).  The device has
     to be initialised for the mask, which the test binary provides (the gauge
     field is loaded before the checks run).

     @param[in] p The pattern the checks run on (its gDim and block_dim have to
                  describe the coarse grid of the lattice of the checks)
  */
  void set_mask_pattern(const quda::DDRegionPattern &p)
  {
    pattern = p;
    const quda::DDMask mask = quda::build_dd_block_mask(pattern);
    regions = mask.region_count();
    label = quda::build_dd_block_labels(pattern);

    // the pattern a check of this fixture runs on, printed whenever it changes (the
    // checks that replace it report the one they use)
    printfQuda("Block mask solves: %d regions on a coarse grid of %d blocks (block size", regions,
               static_cast<int>(label.size()));
    for (int d = 0; d < dd_mask_dim; d++) printfQuda(" %d", pattern.block_dim[d]);
    printfQuda(") of the global lattice");
    for (int d = 0; d < dd_mask_dim; d++) printfQuda(" %d", pattern.gDim[d]);
    printfQuda("\n");
  }

  /**
     @brief Make the fixture run on a pattern *with* a frozen region, i.e. on the
     alternation [even][frozen][odd][frozen] of coarse blocks (l_active = 1,
     l_frozen = 1, period 4, see DDRegionPattern).  Its mask has K = 3 regions (the
     even, the odd and the frozen one), so a domain of the checks can consist of
     *two* regions - the Omega_e = e u f of the Schur complement of §2/-§3.6 of the
     plan - where the coupled and the block-local piece of that domain are
     different operators (see run_mask_case).

     The closure rule of the pattern (nb[d] % P == 0) needs a block size of every
     cut direction that divides its extent by four, which a lattice does not have
     to admit (the test lattice of the checks does): the pattern is not changed
     and false is returned where it does not, so that the caller can skip its
     check.

     @return Whether the fixture runs on the frozen pattern from here on
  */
  bool set_mask_frozen_pattern()
  {
    int gDim[QUDA_MAX_DIM];
    block_mask_lattice(gDim);
    for (int d = 0; d < dd_mask_dim; d++)
      if (gDim[d] % 4 != 0) return false; // no number of blocks that is a multiple of the period 4

    quda::DDRegionPattern p;
    for (int d = 0; d < QUDA_MAX_DIM; d++) p.gDim[d] = gDim[d];
    for (int d = 0; d < dd_mask_dim; d++) p.block_dim[d] = block_size_for_period(gDim[d], 4);
    p.l_active = 1;
    p.l_frozen = 1;
    set_mask_pattern(p);
    return true;
  }

  /**
     @brief The mask request of a piece of the mask of the fixture: the labels of its
     coarse grid (borrowed, see QudaDDParam::region_label) together with the selectors
     and the rule of the piece.

     @param[in] region_in The regions the piece reads, as a bitmask over the regions
                          (region r is the bit 1 << r, see region_bit)
     @param[in] region_out The regions the piece writes, as the same kind of bitmask
     @param[in] block_local Whether the piece is the block-local one
                            (no_region_hopping = QUDA_BOOLEAN_TRUE), i.e. every
                            region of the set acts on its own, or the coupled one
                            (QUDA_BOOLEAN_FALSE), which keeps the hops between the
                            regions of the set: with region_in == region_out the
                            two are the operator of one region for a single region
                            and the block-diagonal resp. the coupled operator of
                            the domain for several (see SolverParam)
     @return The request
  */
  QudaDDParam mask_request(int region_in, int region_out, bool block_local) const
  {
    QudaDDParam request = {};
    request.type = QUDA_DD_BLOCK_MASK;
    for (int d = 0; d < QUDA_MAX_DIM; d++) request.block_dim[d] = pattern.block_dim[d];
    request.region_label = const_cast<unsigned char *>(label.data());
    request.region_count = regions;
    request.region_in = region_in;
    request.region_out = region_out;
    request.no_region_hopping = block_local ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
    return request;
  }

  /**
     @brief The parameters of a mask solve (see set_common_solve_params): the request
     of the checks as the decomposition of the interface, i.e. the domain of the solve
     and the piece of the operator it inverts.

     @param[in] inner Inner (Schwarz) solver, QUDA_INVALID_INVERTER for none
     @param[in] request The 4D block mask request of the solve (QudaInvertParam::dd,
                        see mask_request)
     @param[in] schwarz Schwarz type of the solve (the additive one by default; the 4D
                        block mask is a decomposition in itself and needs no Schwarz
                        type to switch it on, see SolverParam::do_mask_schwarz, so the
                        checks can also run without one)
  */
  void set_mask_solve_params(QudaInverterType inner, const QudaDDParam &request,
                             QudaSchwarzType schwarz = QUDA_ADDITIVE_SCHWARZ)
  {
    set_common_solve_params(inner, schwarz);

    // The decomposition: the mask request, whose region_out is the domain the solve
    // inverts and whose block-local piece is the operator it acts on (see SolverParam
    // and run_mask_case).  The legacy fields of the decomposition stay at zero, since
    // SolverParam rejects a mix of the two descriptions.
    inv_param.dd = request;
  }

  /**
     @brief Solve the restricted system of the domain of the mask through the
     interface and check the invariants of the solve (see the fixture).

     The domain of the solve is the region set the request names (region 0 of the
     mask by default, see mask_request) and the piece is the one the request
     selects: with the block-local request it is the operator of the region set
     whose *regions* act on their own (with one region R it is P_R D P_R, which is
     the piece the DD checks of this fixture used before the coupled one was
     accepted as well), with the coupled request it is P_R D P_R of the set as
     *one* domain.  For a single region the two rules describe the same operator,
     so the checks of this function are the same for both; they differ once the
     domain consists of several regions, where the block-local rule drops the hops
     between them (see BlockMaskRegionSolveCoupledOmega).
     The source is built from a reference solution that lies in the domain, so the
     restricted system is known to have the reference as its unique solution.

     @param[in] inner Inner (Schwarz) solver, QUDA_INVALID_INVERTER for none
     @param[in] schwarz Schwarz type of the solve
     @param[in] block_local Whether the request is the block-local piece of the
                            domain (see mask_request)
     @param[in] domain The regions the domain of the solve consists of, as the
                       bitmask of the interface request (region r is the bit
                       1 << r, see region_bit); 0 selects region 0, the domain of
                       the checks that solve on one region
  */
  void run_mask_case(QudaInverterType inner, QudaSchwarzType schwarz = QUDA_ADDITIVE_SCHWARZ,
                     bool block_local = true, int domain = 0)
  {
    if (domain == 0) domain = region_bit(0); // the default: the first region of the mask

    SCOPED_TRACE("inner solver " + std::to_string(inner) + ", schwarz type " + std::to_string(schwarz)
                 + ", block-local piece " + std::to_string(block_local) + ", domain " + std::to_string(domain));

    const QudaDDParam request = mask_request(domain, domain, block_local);

    // the decomposition the request describes: the one the solve acts on and the one
    // the checks measure the solution and the residual with (region 0 is the domain,
    // the hop rule is the one of the request)
    const DDParam dd = quda::dd_param(request, local_dim);
    ASSERT_EQ(dd.type, QUDA_DD_BLOCK_MASK) << "the request did not build a block mask";
    ASSERT_EQ(dd.hop, block_local ? quda::DDHopRule::within_region : quda::DDHopRule::in_to_out)
      << "the request is not the piece it names (see mask_request)";
    ASSERT_EQ(dd.region_out, quda::dd_region_set(domain)) << "the domain of the solve is the region set of the request";

    set_mask_solve_params(inner, request, schwarz);

    // The solver parameters see the mask, i.e. the solve acts on the decomposition of
    // the request; without this the checks below would be the ones of a plain solve
    // (and they would be vacuous, see run_mask_control).
    const quda::SolverParam params(inv_param, local_dim);
    ASSERT_TRUE(params.do_mask_schwarz()) << "the solve does not act on the 4D block mask";
    ASSERT_TRUE(params.do_block_schwarz()) << "the mask did not switch the decomposition of the solve on";

    const quda::ColorSpinorParam cuda_param = make_cuda_param();

    // the reference solution, restricted to the domain of the solve
    quda::ColorSpinorField x_ref(cuda_param);
    fill_random(x_ref);
    project(x_ref, dd);

    // The source, i.e. the right-hand side of the restricted system: the operator of
    // the solve (MatQuda, which applies the decomposition its parameters request, see
    // the operator checks of dd_test) applied to the reference solution.  x_ref lies
    // in the domain, so the apply is P_R D P_R x_ref = P_R D x_ref, i.e. the source is
    // the right-hand side of the restricted system and x_ref is its unique solution.
    quda::ColorSpinorField b(cuda_param);
    MatQuda(b.data(), x_ref.data(), &inv_param);
    project(b, dd);

    // the solve, with a zero initial guess (use_init_guess = NO)
    quda::ColorSpinorField x(cuda_param);
    invertQuda(x.data(), b.data(), &inv_param);
    const int iters = inv_param.iter;

    // The solution is the solution of the restricted system: it is confined to the
    // domain (the masked updates never write the sites outside of it, so this holds
    // to machine precision) ...
    EXPECT_LT(iters, inv_param.maxiter) << "the solver did not converge in " << inv_param.maxiter << " iterations";
    EXPECT_LE(outside_domain(x, dd), 1e-20) << "the solution is not confined to the domain of the solve";
    // ... it reproduces the reference solution its source was built from ...
    const double solution_error = relative_difference(x, x_ref);
    EXPECT_LE(solution_error, solution_bound)
      << "the solution differs from the reference solution by " << solution_error;
    // ... and its residual on the domain is as small as the tolerance requests
    const double residual = residual_norm(x, b, &dd);
    EXPECT_LE(residual, residual_bound) << "the residual on the domain is " << residual;
  }

  /**
     @brief The control of the confinement checks above: the same solve without the
     mask, i.e. of the plain system, whose solution is not confined to the region of
     the mask.

     The source is built as b = D x_ref with an unrestricted reference solution, so
     the solve has a known solution which is not confined to region 0 (unlike the
     solutions of the restricted solves above).
  */
  void run_mask_control()
  {
    const QudaDDParam request = mask_request(region_bit(0), region_bit(0), true);
    const DDParam dd = quda::dd_param(request, local_dim);

    // the same solve, without the mask: the plain system
    set_mask_solve_params(QUDA_INVALID_INVERTER, QudaDDParam());
    ASSERT_FALSE(quda::SolverParam(inv_param, local_dim).do_block_schwarz())
      << "the control must not use a decomposition (a mask request is what switches one on)";

    const quda::ColorSpinorParam cuda_param = make_cuda_param();
    quda::ColorSpinorField x_ref(cuda_param);
    fill_random(x_ref);
    quda::ColorSpinorField b(cuda_param);
    MatQuda(b.data(), x_ref.data(), &inv_param);
    quda::ColorSpinorField x(cuda_param);
    invertQuda(x.data(), b.data(), &inv_param);

    // the plain solve reproduces the reference solution ...
    EXPECT_LT(inv_param.iter, inv_param.maxiter) << "the solver did not converge in " << inv_param.maxiter;
    EXPECT_LE(relative_difference(x, x_ref), solution_bound) << "the plain solve does not reproduce the reference";
    // ... and, unlike a restricted solve, it is not confined to the region of the mask
    const double content = outside_domain(x, dd);
    EXPECT_GT(content, 0.1) << "an undecomposed solve must not be confined to the region of the mask";
  }
};

/**
   @brief The checks of the 4D block mask solve: every check solves the restricted
   system of one region of the mask through the interface and verifies the properties
   of the solution (see the fixture above), with a different combination of the
   solvers.

   The requests a mask solve rejects are checked by the death test below, which also
   holds the control of the requests.
*/

/// the region-restricted operator is inverted by the inner (Schwarz) solver of the
/// GCR: the cycle acts on the one region set of the request, i.e. the additive
/// Schwarz decomposition of the domain (see SolverParam)
TEST_F(BlockMaskInverterTest, BlockMaskRegionSolveMR) { run_mask_case(QUDA_MR_INVERTER); }
TEST_F(BlockMaskInverterTest, BlockMaskRegionSolveCAGCR) { run_mask_case(QUDA_CA_GCR_INVERTER); }

/// the same solve without an inner solver: the outer GCR acts on the restricted
/// operator itself
TEST_F(BlockMaskInverterTest, BlockMaskRegionSolveGCR) { run_mask_case(QUDA_INVALID_INVERTER); }

/// The 4D block mask is a decomposition in itself: a solve acts on it without a
/// Schwarz type selecting the decomposition (see SolverParam::do_mask_schwarz), which
/// is what a driver that only requests the mask relies on.
TEST_F(BlockMaskInverterTest, BlockMaskRegionSolveWithoutSchwarzType)
{
  run_mask_case(QUDA_MR_INVERTER, QUDA_INVALID_SCHWARZ);
}

/// The coupled piece of the domain: no_region_hopping = QUDA_BOOLEAN_FALSE, i.e. a hop
/// contributes iff both of its ends lie in the region set of the request (see
/// SolverParam).  With the one region of the checks of this fixture it is the same
/// operator as the block-local piece, so they verify the same system - and the point
/// of the check is that the request is accepted and solved at all: the coupled piece
/// is the operator of a domain that consists of several regions, which is what the
/// Ω-solves of the Schur-complement pieces of the plan invert (D_Ωi with
/// Ωi = i ∪ f, see §2 of the plan and dd_solve of qcd_dd).  The block-local rule
/// describes the *other* operator of the same region set there (the block-diagonal
/// one), so a solve of the two must not be the same operator once the domain has
/// more than one region - the regression guard of this check.
TEST_F(BlockMaskInverterTest, BlockMaskRegionSolveCoupled)
{
  run_mask_case(QUDA_INVALID_INVERTER, QUDA_ADDITIVE_SCHWARZ, false);
}

/// the same solve with the region-restricted operator inverted by the inner
/// (Schwarz) solver of the GCR (see BlockMaskRegionSolveMR)
TEST_F(BlockMaskInverterTest, BlockMaskRegionSolveCoupledMR)
{
  run_mask_case(QUDA_MR_INVERTER, QUDA_ADDITIVE_SCHWARZ, false);
}

/// The coupled piece of a domain that consists of *two* regions: the Ωe = e ∪ f of
/// §2 of the plan (the even region and the frozen one), which is the domain the
/// Schur complement of the multi-level decomposition inverts (D_Ωe = [[D_ee, D_ef],
/// [D_fe, D_ff]], the block matrix the ω coupling of §2.2 is built from).  The
/// mask of the check has a frozen region for that (set_mask_frozen_pattern), i.e.
/// K = 3 regions, of which the region 2 is the frozen one (both frozen windows
/// carry the label frozen, see DDRegionLabel) and region 0 the even one.
///
/// This is the check that tells the two hop rules of a *multi-region* domain apart:
/// the coupled piece keeps the hops between its two regions (P_Ωe D P_Ωe, the
/// operator above), while the block-local one drops them (P_e D P_e ⊕ P_f D P_f).
/// The solve is built from a source the coupled operator maps the reference
/// solution to, so the solution of the *coupled* system is the reference - a solve
/// that acted on the block-local operator instead would not reproduce it (its two
/// blocks solve two independent systems), which is what makes this check a
/// regression guard for the coupled domain solve the qcd_dd driver needs.
TEST_F(BlockMaskInverterTest, BlockMaskRegionSolveCoupledOmega)
{
  if (!set_mask_frozen_pattern()) {
    printfQuda("Skipping: the lattice admits no pattern with a frozen region (see set_mask_frozen_pattern)\n");
    GTEST_SKIP();
  }
  run_mask_case(QUDA_INVALID_INVERTER, QUDA_ADDITIVE_SCHWARZ, false, region_bit(0) | region_bit(2));
}

/// the same multi-region domain with the inner (Schwarz) solver of the GCR
TEST_F(BlockMaskInverterTest, BlockMaskRegionSolveCoupledOmegaMR)
{
  if (!set_mask_frozen_pattern()) {
    printfQuda("Skipping: the lattice admits no pattern with a frozen region (see set_mask_frozen_pattern)\n");
    GTEST_SKIP();
  }
  run_mask_case(QUDA_MR_INVERTER, QUDA_ADDITIVE_SCHWARZ, false, region_bit(0) | region_bit(2));
}

/// the control of the confinement checks: a solve without the mask is not confined to
/// the region (without that, the checks above would pass for a request the interface
/// ignored)
TEST_F(BlockMaskInverterTest, BlockMaskRegionSolveControl) { run_mask_control(); }

/**
   @brief The mask requests a solve rejects: a mask that does not describe an operator
   of the domain it inverts, and a mask solve of a path that has no lattice to resolve
   its labels on.

   Every rejection is the one errorQuda of the SolverParam constructor, which is how
   the interface reports a solve it cannot describe (and how it stops before anything
   of the request is allocated on the device: the checks run on the request, not on
   the labels of its coarse grid).  The death tests re-execute the test binary (the
   death test style is raised to "threadsafe" below, so that the child initialises
   QUDA itself instead of inheriting the CUDA and MPI state of the parent, which would
   not survive a fork; in an MPI build the harness detaches the child from the job of
   the parent and runs it on a one-rank grid, see
   quda_test::prepare_death_test_child), and QUDA's output is routed to stderr so
   that the message of the rejection can be matched.  The control at the top is the
   request the checks above use, which is accepted.
*/
TEST_F(BlockMaskInverterTest, BlockMaskSolveRequestCheck)
{
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";

  // the control: the request of the checks above is accepted, i.e. a death below is
  // not a failure of the request they start from
  const QudaDDParam base = mask_request(region_bit(0), region_bit(0), true);
  set_mask_solve_params(QUDA_INVALID_INVERTER, base);
  EXPECT_TRUE(quda::SolverParam(inv_param, local_dim).do_mask_schwarz());

  // the coupled piece of the *same* region set is accepted as well: a solve inverts
  // the operator of its domain, and both rules of the mask describe one (they are the
  // same operator when the domain is a single region - here - and the coupled rule is
  // the operator of the domain as one region set when it is not, see SolverParam)
  {
    const QudaDDParam coupled = mask_request(region_bit(0), region_bit(0), false);
    set_mask_solve_params(QUDA_INVALID_INVERTER, coupled);
    const quda::SolverParam params(inv_param, local_dim);
    EXPECT_TRUE(params.do_mask_schwarz()) << "the coupled piece of a domain has to be a mask solve";
    EXPECT_EQ(params.dd.hop, quda::DDHopRule::in_to_out) << "the request is not the coupled piece of its domain";
  }

  // a piece that is not an operator of one domain: the one-sided hop reads one region
  // set and writes another, i.e. it maps the domain it reads into a different one, so
  // it is not a square system of a domain and cannot be solved.  The request is valid
  // as an *operator* request (the one-sided hops D_XY of §3.6 of the plan are exactly
  // this: the check_dd_param of the interface accepts it, see mask_request), so it is
  // the solve that rejects it - and only this case, the two rules of one region set
  // being the operators of that domain.
  {
    const QudaDDParam one_sided = mask_request(region_bit(0), region_bit(1), false);
    set_mask_solve_params(QUDA_INVALID_INVERTER, one_sided);
    EXPECT_DEATH(
      {
        setOutputFile(stderr);
        const quda::SolverParam params(inv_param, local_dim);
        (void)params;
      },
      "region_in = 1, QudaDDParam::region_out = 2")
      << "a solve of a one-sided piece of the mask has to be rejected";
  }

  // the request with a multiplicative Schwarz cycle: the cycle alternates between two
  // disjoint regions (see the MR solver), while a mask names the one region set the
  // solve acts on
  {
    set_mask_solve_params(QUDA_INVALID_INVERTER, base, QUDA_MULTIPLICATIVE_SCHWARZ);
    EXPECT_DEATH(
      {
        setOutputFile(stderr);
        const quda::SolverParam params(inv_param, local_dim);
        (void)params;
      },
      "multiplicative")
      << "a mask solve of a multiplicative cycle has to be rejected";
  }

  // the request of a path that has no lattice: the labels of the coarse grid are tied
  // to the lattice of the solve, so a path that does not describe one cannot resolve
  // a mask (this is the path of a solver that is not built from the fields of a call)
  {
    set_mask_solve_params(QUDA_INVALID_INVERTER, base);
    EXPECT_DEATH(
      {
        setOutputFile(stderr);
        const quda::SolverParam params(inv_param);
        (void)params;
      },
      "needs the lattice of the solve")
      << "a mask solve without the lattice of its labels has to be rejected";
  }
}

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

/// the same region selection on the legacy description of the decomposition,
/// i.e. without a frozen width: that is the description the solvers build while
/// they have no interface request to take the pattern from (see set_solve_params),
/// and the one the checks above left behind when they switched to the interface
/// description to carry a frozen width
TEST_F(TimeDDInverterTest, AdditiveSchwarzEvenRegionsLegacy)
{
  run_case_with_frozen_width(QUDA_MR_INVERTER, QUDA_ADDITIVE_SCHWARZ, 1, 0);
}

/// the omega cases (arXiv:1609.02419): the selected region together with the
/// frozen regions on either side of it.  The frozen width of the pattern is the
/// one of the checks (see the header): with a positive width the omega domains
/// are strictly larger than the even/odd ones, so these checks invert a
/// different system than the two tests above; with a zero one (the fallback of a
/// lattice that admits no frozen region) the omega cases coincide with even and
/// odd and the checks are the ones of those tests.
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
    printfQuda("Solve checks for the time-based domain decomposition and the 4D block mask\n");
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
