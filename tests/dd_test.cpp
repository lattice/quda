// Domain decomposition unit checks.
//
// This file covers the time-based domain decomposition and the 4D block mask of
// the Schur-complement decomposition: the parameter selection (DDParam::time_case,
// see DDTimeCase in domain_decomposition.h), the reference implementation of the
// active/frozen time pattern, the selection of the time regions the block-Schwarz
// solvers invert (SolverParam::do_block_schwarz and time_schwarz_dd_param, see
// invert_quda.h), the runtime check of a decomposition against a field
// (DDParam::check) and the label array of the regular block pattern
// (DDRegionPattern and build_dd_block_mask, see §3.4 of
// doc/DD4D_Schur_complement_plan.md):
//
//   DomainDecomposition.ParamSelection         type/case selection of a DDParam
//   DomainDecomposition.SlicePattern           the active/frozen pattern of the
//                                              reference implementation versus the
//                                              documented properties
//   DomainDecomposition.SlicePatternProperties properties of the pattern of the
//                                              Schwarz decompositions
//   DomainDecomposition.SchwarzSelection       the regions the block-Schwarz
//                                              solvers use, and the SolverParam
//                                              selection of the block-Schwarz path
//   DomainDecomposition.ExplicitSchwarzRequest the decomposition of a block-Schwarz
//                                              request whose type is explicit
//   DomainDecomposition.ParamCheck             DDParam::check against a field
//   DomainDecomposition.BlockMaskParity        the degenerate two-region case of
//                                              the block mask (the block parity of
//                                              DDRedBlack)
//   DomainDecomposition.BlockMaskTimeReduction the one-dimensional case of the block
//                                              mask versus the time-based DD
//   DomainDecomposition.BlockMaskCounts        the labels of the 4D block patterns
//   DomainDecomposition.BlockMaskHandle        the DDMask handle (its labels, its
//                                              geometry and its copies)
//   ProjectionTest.ProjectDD                   projectDD and the filtered BLAS
//                                              write zero exactly the inactive
//                                              sites (needs a GPU and the
//                                              time-based DD)
//   BlockMaskProjectionTest.BlockMaskProjectDD the same for the 4D block mask, and
//                                              the device projector versus the
//                                              production host projector
//   BlockMaskOperatorTest.BlockMaskDslash      a Wilson dslash whose input and
//                                              output carry a block mask
//                                              reproduces the host reference on
//                                              the active region and is exactly
//                                              zero outside it (needs a GPU, a
//                                              gauge field and the block mask)
//
// The checks are written as host code (as all the other test drivers) so they
// build and run without a device: the reference pattern below is written from
// the documented semantics (the DDTimeCase region selection together with the
// time block size) rather than from the DD code, and it is the expectation the
// device checks of ProjectionTest (and of dd_invert_test) are compared against.
// The device implementation of the time-based DD is exercised through the public
// API there, i.e. only where a GPU is available.
//
// The block mask is checked the same way: the mask of the degenerate two-region
// pattern has to be the parity labelling of the red-black block decomposition
// (DDRedBlack::block_parity) and a mask that cuts the time direction only has to
// be the pattern of the time-based DD, while the general 4D patterns are compared
// against a literal classification of the coarse grid.  Building a mask allocates
// the device copy of its labels, so these checks need a device as well (they do
// not launch a kernel).

#include <quda.h>
#include <comm_quda.h>
#include <color_spinor_field.h>
#include <blas_quda.h>
#include <dirac_quda.h>
#include <domain_decomposition.h>
#include <device_vector.h>
#include <invert_quda.h>
#include <instantiate.h>
#include <domain_decomposition_helper.cuh>

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

// External headers
#include <test.h>
#include <misc.h>
#include "dd_utils.h"
#include "gauge_utils.h"
#include "index_utils.hpp"
#include "wilson_dslash_reference.h"

namespace
{

  using quda::DD;
  using quda::DDBlockMask;
  using quda::DDHopRule;
  using quda::DDParam;
  using quda::DDRegionLabel;
  using quda::DDRegionLevel;
  using quda::DDRegionPattern;
  using quda::DDRegionSet;
  using quda::DDTimeCase;
  using quda::DD_TIME_DIM;

  /// @brief Whether @a type is one of the time-based decompositions
  bool is_time_decomposition(QudaDDType type)
  {
    return type == QUDA_DD_TIME_BASIC || type == QUDA_DD_TIME_EVEN_ODD;
  }

  /**
     @brief Independent host reference for the active/frozen pattern of the
     time-based domain decomposition.

     The pattern is

       [ even T0 ][ frozen T1 ][ odd T0 ][ frozen T1 ]

     with width T0 = block_dim[DD_TIME_DIM] for the active (even and odd) regions
     and width T1 = time_frozen_width for the frozen regions separating them
     (T1 = 0 for the basic variant, which has no frozen region).  The two widths
     are independent and the pattern repeats every
     pattern = 2*(T0 + T1) time slices; it starts at the global time time_offset.

     Which of the regions is active is selected by DDParam::time_case, whose four
     region cases (the values being the DDTimeCase / schwarz_blocks / --dd-regions
     region numbers) are

       even   (1) active [ even T0 ]
       odd    (2) active [ odd T0 ]
       omega0 (3) active [ frozen T1 ][ even T0 ][ frozen T1 ]
       omega1 (4) active [ frozen T1 ][ odd T0 ][ frozen T1 ]

     with the frozen regions of the omega domains being the ones on either side of
     the active region (so omega0 crosses the period boundary).  The two other
     cases of DDTimeCase are even_odd, i.e. the even and the odd regions with the
     frozen ones inactive (the case the block-Schwarz solvers use, see
     time_schwarz_dd_param), and all, i.e. every slice active (the basic variant).
  */
  struct TimeReference {

    int block_size = 1;         // block_dim[DD_TIME_DIM] (1 if the direction is not decomposed)
    int T0 = 0;                 // width of the even and the odd region (the block size)
    int T1 = 0;                 // width of the frozen regions
    int offset = 0;             // global time the pattern starts at
    int pattern = 0;            // 2*(T0 + T1)
    DDTimeCase time_case = DDTimeCase::all; // the region selection of the decomposition
    bool even_odd = false;      // even-odd (rather than basic) variant
    bool even_active = true;    // even regions active
    bool odd_active = true;     // odd regions active
    bool frozen_active = false; // frozen regions active
    bool spatial_hopping = true;

    explicit TimeReference(const DDParam &dd) :
      block_size(dd.block_dim[DD_TIME_DIM] > 0 ? dd.block_dim[DD_TIME_DIM] : 1),
      even_odd(dd.type == QUDA_DD_TIME_EVEN_ODD),
      spatial_hopping(dd.type == QUDA_DD_NO || !dd.is(DD::no_spatial_hopping))
    {
      T0 = dd.type == QUDA_DD_NO ? 0 : dd.block_dim[DD_TIME_DIM];
      // the frozen regions are absent (T1 = 0) for the basic variant
      T1 = even_odd ? dd.time_frozen_width : 0;
      offset = dd.type == QUDA_DD_NO ? 0 : dd.time_offset;
      pattern = 2 * (T0 + T1);

      const bool no_dd = dd.type == QUDA_DD_NO;
      // the regions the case selects (mirroring DDTime::even_active_case and
      // friends, written from the DDTimeCase documentation)
      time_case = no_dd ? DDTimeCase::all : dd.time_case;
      even_active = no_dd || (time_case != DDTimeCase::odd && time_case != DDTimeCase::omega1);
      odd_active = no_dd || (time_case != DDTimeCase::even && time_case != DDTimeCase::omega0);
      frozen_active = no_dd || time_case == DDTimeCase::omega0 || time_case == DDTimeCase::omega1
        || time_case == DDTimeCase::all;
    }

    /// @brief Whether the (global) time slice @a t belongs to the active domain
    bool slice_active(int t) const
    {
      // a pattern of zero width means that every slice is active (a field
      // without a time decomposition and the basic variant with T0 = 0)
      if (pattern <= 0) return true;

      // the region of a slice is given by its position relative to the start of
      // the pattern (the pattern starts at the global time @a offset)
      int relative_t = (t - offset) % pattern;
      if (relative_t < 0) relative_t += pattern;
      if (relative_t < T0) return even_active;
      if (relative_t < T0 + T1) return frozen_active;
      if (relative_t < 2 * T0 + T1) return odd_active;
      return frozen_active;
    }
  };

  /// @brief DDParam for a time decomposition with the given active width T0, frozen
  /// width T1, region selection (see DDTimeCase), pattern offset and spatial hopping
  DDParam time_dd_param(int T0, int T1, DDTimeCase c, int offset = 0, bool no_spatial_hopping = false)
  {
    DDParam dd;

    // the region selection also selects the variant (see DDParam::set_time_case):
    // only the basic variant (all time slices active) has no frozen region
    dd.set_time_case(c);
    if (no_spatial_hopping) dd.set(DD::no_spatial_hopping);
    dd.block_dim[DD_TIME_DIM] = T0;
    dd.time_frozen_width = T1;
    dd.time_offset = offset;

    return dd;
  }

  /**
     @brief Check the documented properties of the active/frozen pattern of @a dd:

       - the period is the one the parameters request: 2*T0 for the basic variant
         and 2*(T0 + T1) for the even-odd split, where T0 is the active width and
         T1 the frozen width,
       - the pattern is periodic (the operator hops over the periodic boundary,
         so the neighbours are classified in global time coordinates),
       - the even and the odd region are active exactly when the region selection
         (the case, see DDTimeCase) requests it, and the frozen slices only for the
         cases that select them,
       - the number of active slices of one period agrees with that selection.

     @param[in] dd Parameters of the decomposition
     @param[in,out] failures Description of the mismatches found (may be empty)
     @return The number of mismatches
  */
  long check_pattern_properties(const DDParam &dd, std::string &failures)
  {
    const TimeReference ref(dd);

    long mismatches = 0;
    auto check = [&](bool condition, const std::string &message) {
      if (condition) return;
      mismatches++;
      if (failures.size() < 4096) failures += "      " + message + "\n";
    };

    const int block = dd.block_dim[DD_TIME_DIM];

    if (dd.type == QUDA_DD_NO) {
      // without a decomposition no slice is ever inactive
      check(ref.pattern == 0, "the period of a field without a decomposition must be zero");
      for (int t = -4; t <= 4; t++) {
        check(ref.slice_active(t), "slice_active(" + std::to_string(t) + ")");
        // the pattern test the solvers use to decide whether the ranks are
        // decoupled (DDParam::time_slice_active, see SolverParam::local_reduction)
        // has to agree with the reference
        check(dd.time_slice_active(t), "time_slice_active(" + std::to_string(t) + ")");
      }
      return mismatches;
    }

    // the frozen width of the pattern (the basic variant has no frozen region)
    const int frozen = dd.type == QUDA_DD_TIME_EVEN_ODD ? dd.time_frozen_width : 0;
    // the period documented for the requested variant
    const int expected_pattern = 2 * (block + frozen);
    check(ref.pattern == expected_pattern,
          "period " + std::to_string(ref.pattern) + " (expected " + std::to_string(expected_pattern) + ")");

    // the regions the case requests (mirroring time_schwarz_dd_param and the
    // DDTimeCase documentation, i.e. written independently of the DD code)
    const bool even_active = dd.time_case != DDTimeCase::odd && dd.time_case != DDTimeCase::omega1;
    const bool odd_active = dd.time_case != DDTimeCase::even && dd.time_case != DDTimeCase::omega0;
    const bool frozen_active = dd.time_case == DDTimeCase::omega0 || dd.time_case == DDTimeCase::omega1
      || dd.time_case == DDTimeCase::all;
    check(ref.time_case == dd.time_case, "time case");
    check(ref.even_active == even_active, "even region");
    check(ref.odd_active == odd_active, "odd region");
    check(ref.frozen_active == frozen_active, "frozen region");

    // the widths and the pattern offset documented for the decomposition
    check(ref.T0 == block, "T0");
    check(ref.T1 == frozen, "T1");
    check(ref.offset == dd.time_offset, "offset");

    // periodicity, tested for more than one period and for negative times
    for (int t = -2 * expected_pattern; t <= 2 * expected_pattern; t++) {
      check(ref.slice_active(t) == ref.slice_active(t + expected_pattern), "periodicity at t = " + std::to_string(t));
      // the pattern test the solvers use to decide whether the ranks are
      // decoupled (DDParam::time_slice_active, see SolverParam::local_reduction)
      // has to agree with the reference
      check(dd.time_slice_active(t) == ref.slice_active(t), "time_slice_active(" + std::to_string(t) + ")");
    }

    // the number of active slices of one period
    int n_active = 0;
    for (int t = 0; t < expected_pattern; t++) n_active += ref.slice_active(t) ? 1 : 0;
    const int expected_active = (even_active ? block : 0) + (odd_active ? block : 0) + (frozen_active ? 2 * frozen : 0);
    check(n_active == expected_active, "number of active slices " + std::to_string(n_active) + " (expected "
                                        + std::to_string(expected_active) + ")");

    return mismatches;
  }

} // namespace

TEST(DomainDecomposition, ParamSelection)
{
  // no decomposition by default
  quda::DDParam dd;
  EXPECT_EQ(dd.type, QUDA_DD_NO);
  EXPECT_TRUE(!dd);

  // DD::time_slices selects the basic variant, i.e. all time slices active
  dd.set(DD::time_slices);
  EXPECT_EQ(dd.type, QUDA_DD_TIME_BASIC);
  EXPECT_TRUE(dd.is(DD::time_slices));
  EXPECT_TRUE(dd.time_case == DDTimeCase::all);
  EXPECT_FALSE(!dd);

  // the region selector selects the even-odd variant and stores the case
  for (DDTimeCase c :
       {DDTimeCase::even_odd, DDTimeCase::even, DDTimeCase::odd, DDTimeCase::omega0, DDTimeCase::omega1}) {
    quda::DDParam param;
    param.set_time_case(c);
    EXPECT_EQ(param.type, QUDA_DD_TIME_EVEN_ODD) << quda::to_string(c);
    EXPECT_TRUE(param.time_case == c) << quda::to_string(c);
  }

  // the cases are the region numbers of QudaInvertParam::schwarz_blocks, i.e. the
  // solver-side region selector (see time_schwarz_dd_param): 0 = even+odd,
  // 1 = even, 2 = odd, 3 = omega0, 4 = omega1, while all (5) is the basic variant
  EXPECT_EQ(static_cast<int>(DDTimeCase::even_odd), 0);
  EXPECT_EQ(static_cast<int>(DDTimeCase::even), 1);
  EXPECT_EQ(static_cast<int>(DDTimeCase::odd), 2);
  EXPECT_EQ(static_cast<int>(DDTimeCase::omega0), 3);
  EXPECT_EQ(static_cast<int>(DDTimeCase::omega1), 4);
  EXPECT_EQ(static_cast<int>(DDTimeCase::all), 5);

  // a time flag that is not a region selection keeps the case, but selects a time
  // variant if none has been selected yet
  quda::DDParam selected;
  selected.set_time_case(DDTimeCase::omega0);
  selected.set(DD::no_spatial_hopping);
  EXPECT_EQ(selected.type, QUDA_DD_TIME_EVEN_ODD);
  EXPECT_TRUE(selected.time_case == DDTimeCase::omega0);
  EXPECT_TRUE(selected.is(DD::no_spatial_hopping));

  // the red-black flags select the red-black variant
  quda::DDParam red_black;
  red_black.set(DD::reset, DD::red_active);
  EXPECT_EQ(red_black.type, QUDA_DD_RED_BLACK);
  EXPECT_TRUE(red_black.is(DD::red_active));
  EXPECT_FALSE(red_black.is(DD::black_active));

  // resetting clears the type and all the flags
  dd.set(DD::reset);
  EXPECT_EQ(dd.type, QUDA_DD_NO);
  EXPECT_TRUE(!dd);
  for (int i = 0; i < static_cast<int>(quda::DD::size); i++) EXPECT_FALSE(dd.flags[i]);

  // two time decompositions match when the active width, the frozen width, the
  // pattern offset, the region selection (the case) and the spatial hopping
  // agree: this is the check the BLAS uses to ensure that all the fields of an
  // operation describe the same decomposition (see updateDD)
  const quda::DDParam a = time_dd_param(6, 2, DDTimeCase::even, 1);
  const quda::DDParam b = time_dd_param(6, 2, DDTimeCase::even, 1);
  EXPECT_TRUE(a.match(b));
  EXPECT_TRUE(a == b);
  EXPECT_FALSE(a.match(time_dd_param(4, 2, DDTimeCase::even, 1)));       // active width
  EXPECT_FALSE(a.match(time_dd_param(6, 3, DDTimeCase::even, 1)));       // frozen width
  EXPECT_FALSE(a.match(time_dd_param(6, 2, DDTimeCase::even, 0)));       // pattern offset
  EXPECT_FALSE(a.match(time_dd_param(6, 2, DDTimeCase::odd, 1)));        // region selection
  EXPECT_FALSE(a.match(time_dd_param(6, 2, DDTimeCase::omega0, 1)));     // region selection
  EXPECT_FALSE(a.match(time_dd_param(6, 2, DDTimeCase::even, 1, true))); // spatial hopping
  EXPECT_FALSE(a.match(time_dd_param(6, 0, DDTimeCase::all, 1)));        // variant
  // a field without a decomposition matches everything
  const quda::DDParam none;
  EXPECT_TRUE(a.match(none));
  EXPECT_TRUE(none.match(a));
}

TEST(DomainDecomposition, InterfaceParam)
{
  // A decomposition can also be requested through the public parameters
  // (QudaInvertParam::dd, i.e. QudaDDParam), which the interface converts into the
  // internal description (see quda::dd_param): the members of the public struct
  // have to map onto the flags of the decomposition they name, so that a request
  // and the equivalent flag-built decomposition describe the same thing.

  // The default of newQudaInvertParam() requests no decomposition, and every
  // member is initialised: the block sizes are compared in full when two
  // decompositions are matched (see updateDD), so an uninitialised entry would
  // make the request describe a different decomposition than the intended one
  const QudaInvertParam defaults = newQudaInvertParam();
  EXPECT_EQ(defaults.dd.type, QUDA_DD_NO);
  EXPECT_TRUE(!quda::dd_param(defaults.dd));
  for (int i = 0; i < QUDA_MAX_DIM; i++) EXPECT_EQ(defaults.dd.block_dim[i], 0) << i;
  EXPECT_EQ(defaults.dd.time_case, QUDA_DD_TIME_CASE_ALL); // the case of the basic variant
  EXPECT_EQ(defaults.dd.time_frozen_width, 0);
  EXPECT_EQ(defaults.dd.time_offset, 0);
  EXPECT_EQ(defaults.dd.red_active, QUDA_BOOLEAN_TRUE);
  EXPECT_EQ(defaults.dd.black_active, QUDA_BOOLEAN_TRUE);
  EXPECT_EQ(defaults.dd.no_block_hopping, QUDA_BOOLEAN_FALSE);
  EXPECT_EQ(defaults.dd.no_spatial_hopping, QUDA_BOOLEAN_FALSE);

  // The case of the public time-based decomposition is the internal one: its
  // numbers are the region numbers the solvers pass through (see
  // time_schwarz_dd_param and DDTimeCase)
  for (DDTimeCase c : {DDTimeCase::even_odd, DDTimeCase::even, DDTimeCase::odd, DDTimeCase::omega0, DDTimeCase::omega1,
                       DDTimeCase::all}) {
    EXPECT_EQ(static_cast<int>(quda::quda_dd_time_case(c)), static_cast<int>(c)) << quda::to_string(c);
    EXPECT_TRUE(quda::dd_time_case(quda::quda_dd_time_case(c)) == c) << quda::to_string(c);
  }
  EXPECT_EQ(static_cast<int>(QUDA_DD_TIME_CASE_EVEN_ODD), 0);
  EXPECT_EQ(static_cast<int>(QUDA_DD_TIME_CASE_EVEN), 1);
  EXPECT_EQ(static_cast<int>(QUDA_DD_TIME_CASE_ODD), 2);
  EXPECT_EQ(static_cast<int>(QUDA_DD_TIME_CASE_OMEGA0), 3);
  EXPECT_EQ(static_cast<int>(QUDA_DD_TIME_CASE_OMEGA1), 4);
  EXPECT_EQ(static_cast<int>(QUDA_DD_TIME_CASE_ALL), 5);

  // A red-black request maps onto the flags of the red-black decomposition, i.e.
  // it is the decomposition the equivalent DD flags describe.  The request starts
  // from the defaults of newQudaInvertParam(), which activates both block colours;
  // a zero-initialised request has QUDA_BOOLEAN_FALSE (zero) in both of them, so it
  // has to name its active colours itself: a decomposition without an active colour
  // would project away the whole field, which check_dd_param rejects
  QudaDDParam red_black = newQudaInvertParam().dd;
  red_black.type = QUDA_DD_RED_BLACK;
  red_black.block_dim[0] = 4;
  red_black.block_dim[1] = 8;
  red_black.black_active = QUDA_BOOLEAN_FALSE; // red blocks only
  red_black.no_block_hopping = QUDA_BOOLEAN_TRUE;
  const quda::DDParam red_black_dd = quda::dd_param(red_black);
  EXPECT_EQ(red_black_dd.type, QUDA_DD_RED_BLACK);
  EXPECT_TRUE(red_black_dd.is(DD::red_active));
  EXPECT_FALSE(red_black_dd.is(DD::black_active));
  EXPECT_TRUE(red_black_dd.is(DD::no_block_hopping));
  EXPECT_EQ(red_black_dd.block_dim[0], 4);
  EXPECT_EQ(red_black_dd.block_dim[1], 8);
  EXPECT_EQ(red_black_dd.block_dim[DD_TIME_DIM], 0);

  quda::DDParam red_black_flags;
  red_black_flags.set(DD::reset, DD::red_black_type, DD::red_active, DD::no_block_hopping);
  red_black_flags.block_dim[0] = 4;
  red_black_flags.block_dim[1] = 8;
  EXPECT_TRUE(red_black_flags == red_black_dd);

  // the members of the other type are ignored, even if they are not valid: they
  // are no part of the requested (red-black) decomposition
  QudaDDParam ignored = red_black;
  ignored.time_case = static_cast<QudaDDTimeCase>(99);
  ignored.time_frozen_width = -1;
  ignored.time_offset = 7;
  EXPECT_TRUE(quda::dd_param(ignored) == red_black_dd);

  // A time-based request maps onto the pattern description, including the frozen
  // width and the pattern offset, i.e. the two members the legacy solver
  // description has no field for (see time_schwarz_dd_param)
  QudaDDParam time = {};
  time.type = QUDA_DD_TIME_EVEN_ODD;
  time.time_case = QUDA_DD_TIME_CASE_OMEGA0;
  time.block_dim[DD_TIME_DIM] = 4;
  time.time_frozen_width = 2;
  time.time_offset = 6;
  time.no_spatial_hopping = QUDA_BOOLEAN_TRUE;
  const quda::DDParam time_dd = quda::dd_param(time);
  EXPECT_EQ(time_dd.type, QUDA_DD_TIME_EVEN_ODD);
  EXPECT_TRUE(time_dd.time_case == DDTimeCase::omega0);
  EXPECT_EQ(time_dd.block_dim[DD_TIME_DIM], 4);
  EXPECT_EQ(time_dd.time_frozen_width, 2);
  EXPECT_EQ(time_dd.time_offset, 6);
  EXPECT_TRUE(time_dd.is(DD::no_spatial_hopping));
  EXPECT_TRUE(time_dd == time_dd_param(4, 2, DDTimeCase::omega0, 6, true));

  // the basic variant keeps every time slice active and has no frozen region
  QudaDDParam basic = {};
  basic.type = QUDA_DD_TIME_BASIC;
  basic.time_case = QUDA_DD_TIME_CASE_ALL;
  basic.block_dim[DD_TIME_DIM] = 4;
  const quda::DDParam basic_dd = quda::dd_param(basic);
  EXPECT_EQ(basic_dd.type, QUDA_DD_TIME_BASIC);
  EXPECT_TRUE(basic_dd.time_case == DDTimeCase::all);
  EXPECT_EQ(basic_dd.time_frozen_width, 0);
  EXPECT_TRUE(basic_dd == time_dd_param(4, 0, DDTimeCase::all));

  // The block-Schwarz solvers derive the legacy description from the request, so
  // that the blocks and the regions they invert are the ones of the decomposition,
  // and the cycle acts on the requested decomposition (see time_schwarz_dd)
  QudaInvertParam inv_param = newQudaInvertParam();
  inv_param.schwarz_type = QUDA_ADDITIVE_SCHWARZ;
  inv_param.dd = time;
  const quda::SolverParam solver(inv_param);
  EXPECT_TRUE(solver.do_block_schwarz());
  EXPECT_TRUE(solver.do_time_schwarz());
  EXPECT_TRUE(solver.dd == time_dd);
  EXPECT_EQ(solver.schwarz_block[DD_TIME_DIM], 4);
  EXPECT_EQ(solver.schwarz_blocks, static_cast<int>(DDTimeCase::omega0));
  EXPECT_TRUE(solver.time_schwarz_dd(DDTimeCase::omega0) == time_dd);
  // a multiplicative cycle alternates the two disjoint regions, which selects the
  // regions of the cycle but keeps the pattern of the decomposition
  const quda::DDParam alternating = solver.time_schwarz_dd(DDTimeCase::odd);
  EXPECT_TRUE(alternating.time_case == DDTimeCase::odd);
  EXPECT_EQ(alternating.block_dim[DD_TIME_DIM], 4);
  EXPECT_EQ(alternating.time_frozen_width, 2);
  EXPECT_EQ(alternating.time_offset, 6);
  EXPECT_TRUE(alternating == time_dd_param(4, 2, DDTimeCase::odd, 6, true));

  // The red-black request is carried through, and stays a red-black decomposition
  // (the type of the request decides, even for a block in the time direction, as
  // the legacy description does)
  inv_param.dd = red_black;
  inv_param.dd.block_dim[DD_TIME_DIM] = 8;
  const quda::SolverParam red_black_solver(inv_param);
  EXPECT_TRUE(red_black_solver.do_block_schwarz());
  EXPECT_FALSE(red_black_solver.do_time_schwarz());
  EXPECT_EQ(red_black_solver.dd.type, QUDA_DD_RED_BLACK);
  EXPECT_EQ(red_black_solver.schwarz_blocks, 1); // red blocks only

  // The legacy description is unchanged: without a request of the interface the
  // solvers act on the decomposition their block sizes describe, whose frozen
  // width and pattern offset are zero (they have no field in the legacy
  // description, which is what the interface request is for)
  QudaInvertParam legacy = newQudaInvertParam();
  legacy.schwarz_type = QUDA_ADDITIVE_SCHWARZ;
  legacy.schwarz_block[DD_TIME_DIM] = 4;
  legacy.schwarz_blocks = static_cast<int>(DDTimeCase::odd);
  const quda::SolverParam legacy_solver(legacy);
  EXPECT_TRUE(!legacy_solver.dd);
  EXPECT_TRUE(legacy_solver.do_time_schwarz());
  EXPECT_TRUE(legacy_solver.time_schwarz_dd(DDTimeCase::odd) == time_dd_param(4, 0, DDTimeCase::odd));
  EXPECT_EQ(legacy_solver.time_schwarz_dd(DDTimeCase::odd).time_frozen_width, 0);

  // as with the legacy block sizes, a request is only used by the solvers when a
  // Schwarz preconditioner is selected, and the conversion validates the request
  inv_param.dd = time;
  inv_param.schwarz_type = QUDA_INVALID_SCHWARZ;
  EXPECT_FALSE(quda::SolverParam(inv_param).do_block_schwarz());
}

TEST(DomainDecomposition, SlicePattern)
{
  // The pattern is a function of the decomposition parameters only, and the
  // operator classifies the neighbours in global time coordinates, so the
  // reference is tested for several periods, pattern offsets and negative times.
  // The active regions are T0 slices wide and the frozen ones T1 slices wide, so
  // neither width needs a particular parity.

  // no decomposition: every slice is active
  {
    std::string failures;
    EXPECT_EQ(check_pattern_properties(quda::DDParam(), failures), 0) << "no decomposition\n" << failures;
  }

  // every case, active/frozen width, offset and spatial hopping
  long n_tested = 0;
  long n_mismatched = 0;
  for (DDTimeCase c : {DDTimeCase::even_odd, DDTimeCase::even, DDTimeCase::odd, DDTimeCase::omega0,
                       DDTimeCase::omega1, DDTimeCase::all}) {
    // the basic variant has no frozen region, i.e. T1 must be zero for it
    const std::vector<int> frozen_widths
      = c == DDTimeCase::all ? std::vector<int> {0} : std::vector<int> {0, 1, 2, 3, 5};
    for (int T1 : frozen_widths) {
      for (int T0 : {1, 2, 3, 4, 6, 8}) {
        for (int offset : {0, 1, 3, 7}) {
          for (bool no_spatial_hopping : {false, true}) {
            const quda::DDParam dd = time_dd_param(T0, T1, c, offset, no_spatial_hopping);
            EXPECT_TRUE(is_time_decomposition(dd.type)) << "the time cases must select a time-based variant";
            std::string failures;
            if (check_pattern_properties(dd, failures)) {
              n_mismatched++;
              printfQuda("pattern mismatch: case = %s, T0 = %d, T1 = %d, offset = %d, no_spatial_hopping = %d\n",
                         quda::to_string(c).c_str(), T0, T1, offset, no_spatial_hopping);
              printfQuda("%s", failures.c_str());
            }
            n_tested++;
          }
        }
      }
    }
  }

  EXPECT_EQ(n_mismatched, 0) << "the reference pattern violates its documented properties in " << n_mismatched << " of "
                             << n_tested << " configurations";
}

TEST(DomainDecomposition, SlicePatternProperties)
{
  // the basic variant (the all case) has no frozen region and every slice active
  const TimeReference basic_ref(time_dd_param(8, 0, DDTimeCase::all));
  EXPECT_EQ(basic_ref.pattern, 16);
  EXPECT_EQ(basic_ref.T1, 0);
  EXPECT_EQ(basic_ref.time_case, DDTimeCase::all);
  for (int t = -16; t <= 16; t++) EXPECT_TRUE(basic_ref.slice_active(t));

  // a region on its own (T1 = 0 here): only the selected region is active
  const TimeReference even_only_ref(time_dd_param(8, 0, DDTimeCase::even));
  EXPECT_EQ(even_only_ref.pattern, 16);
  EXPECT_EQ(even_only_ref.T1, 0);
  EXPECT_EQ(even_only_ref.time_case, DDTimeCase::even);
  for (int t = 0; t < 16; t++) EXPECT_EQ(even_only_ref.slice_active(t), t < 8);

  // the even_odd case, i.e. the decomposition the block-Schwarz solvers use: the
  // frozen regions between the active ones are inactive, so one period is
  // [ even T0 ][ frozen T1 ][ odd T0 ][ frozen T1 ]
  const TimeReference even_odd_ref(time_dd_param(8, 8, DDTimeCase::even_odd));
  EXPECT_EQ(even_odd_ref.pattern, 32);
  EXPECT_EQ(even_odd_ref.T0, 8);
  EXPECT_EQ(even_odd_ref.T1, 8);
  EXPECT_EQ(even_odd_ref.time_case, DDTimeCase::even_odd);
  EXPECT_FALSE(even_odd_ref.frozen_active);
  int n_active = 0;
  for (int t = 0; t < 32; t++) {
    const bool expected = t < 8 || (t >= 16 && t < 24);
    EXPECT_EQ(even_odd_ref.slice_active(t), expected) << "the pattern at slice " << t;
    n_active += even_odd_ref.slice_active(t) ? 1 : 0;
  }
  EXPECT_EQ(n_active, 16) << "half of the slices of the even-odd pattern must be active";

  // the active and the frozen width are independent and the pattern can be
  // shifted: T0 = 4, T1 = 2 (period 12) with the pattern starting at offset = 3,
  // i.e. [3, 7) even, [7, 9) frozen, [9, 13) odd, [13, 15) frozen (modulo 12)
  {
    const TimeReference ref(time_dd_param(4, 2, DDTimeCase::even_odd, 3));
    EXPECT_EQ(ref.pattern, 12);
    EXPECT_EQ(ref.T0, 4);
    EXPECT_EQ(ref.T1, 2);
    EXPECT_EQ(ref.offset, 3);
    for (int t = -12; t <= 24; t++) {
      const int relative_t = ((t - 3) % 12 + 12) % 12;
      const bool expected = relative_t < 4 || (relative_t >= 6 && relative_t < 10);
      EXPECT_EQ(ref.slice_active(t), expected) << "the shifted pattern at slice " << t;
    }
  }

  // the omega cases (arXiv:1609.02419): one of the active regions together with
  // the frozen regions on either side of it, so the active domain spans three
  // regions in a row and the two omega domains overlap on the frozen regions
  {
    // omega0: [ frozen T1 ][ even T0 ][ frozen T1 ], i.e. an active interval that
    // crosses the period boundary, separated by the inactive odd regions
    const TimeReference omega0_ref(time_dd_param(8, 8, DDTimeCase::omega0));
    EXPECT_EQ(omega0_ref.pattern, 32);
    EXPECT_EQ(omega0_ref.time_case, DDTimeCase::omega0);
    EXPECT_TRUE(omega0_ref.even_active);
    EXPECT_FALSE(omega0_ref.odd_active);
    EXPECT_TRUE(omega0_ref.frozen_active);
    int n_omega0 = 0;
    for (int t = -32; t <= 32; t++) {
      const int relative_t = ((t % 32) + 32) % 32;
      const bool active = relative_t < 16 || relative_t >= 24;
      EXPECT_EQ(omega0_ref.slice_active(t), active) << "the omega0 domain at slice " << t;
    }
    // the number of active slices of one period (classified from time zero, since
    // the window has to be exactly one period)
    for (int t = 0; t < omega0_ref.pattern; t++) n_omega0 += omega0_ref.slice_active(t) ? 1 : 0;

    // omega1: [ frozen T1 ][ odd T0 ][ frozen T1 ], i.e. an active interval within
    // one period, separated by the inactive even regions
    const TimeReference omega1_ref(time_dd_param(8, 8, DDTimeCase::omega1));
    EXPECT_EQ(omega1_ref.pattern, 32);
    EXPECT_EQ(omega1_ref.time_case, DDTimeCase::omega1);
    EXPECT_FALSE(omega1_ref.even_active);
    EXPECT_TRUE(omega1_ref.odd_active);
    EXPECT_TRUE(omega1_ref.frozen_active);
    for (int t = -32; t <= 32; t++) {
      const int relative_t = ((t % 32) + 32) % 32;
      const bool active = relative_t >= 8 && relative_t < 32;
      EXPECT_EQ(omega1_ref.slice_active(t), active) << "the omega1 domain at slice " << t;
    }

    // the number of active slices of a period is T0 + 2*T1 for an omega (here 24)
    EXPECT_EQ(n_omega0, 24) << "the active slices of the omega0 domain";

    // the two omega domains overlap exactly on the frozen slices, and every slice
    // belongs to at least one of them
    for (int t = -32; t <= 32; t++) {
      const int relative_t = ((t % 32) + 32) % 32;
      const bool in_omega0 = omega0_ref.slice_active(t);
      const bool in_omega1 = omega1_ref.slice_active(t);
      const bool frozen_slice = (relative_t >= 8 && relative_t < 16) || relative_t >= 24;
      EXPECT_TRUE(in_omega0 || in_omega1) << "every slice must be in one of the omegas at slice " << t;
      EXPECT_EQ(in_omega0 && in_omega1, frozen_slice) << "the omegas must overlap on the frozen slices at " << t;
    }
  }

  // the decompositions the block-Schwarz solvers request (see
  // time_schwarz_dd_param): the region selection is the case of the DD and the
  // frozen width defaults to zero, where the omega cases coincide with even and
  // odd (requesting a frozen width must then also select the frozen regions).
  // The reference derives the widths from the decomposition itself, so the check
  // holds for whatever frozen width the helper is given.
  for (int regions = 0; regions < 5; regions++) {
    for (int T1 : {0, 4}) {
      int block_dim[QUDA_MAX_DIM] = {};
      block_dim[DD_TIME_DIM] = 4;
      const quda::DDParam dd = quda::time_schwarz_dd_param(block_dim, regions, T1);
      ASSERT_EQ(dd.type, QUDA_DD_TIME_EVEN_ODD);
      ASSERT_EQ(static_cast<int>(dd.time_case), regions);

      // the regions the case asks for
      const bool even_region_active = regions == 0 || regions == 1 || regions == 3;
      const bool odd_region_active = regions == 0 || regions == 2 || regions == 4;
      const bool frozen_region_active = regions == 3 || regions == 4;

      const TimeReference ref(dd);
      EXPECT_EQ(ref.T1, T1);
      EXPECT_EQ(ref.even_active, even_region_active) << quda::to_string(dd.time_case);
      EXPECT_EQ(ref.odd_active, odd_region_active) << quda::to_string(dd.time_case);
      EXPECT_EQ(ref.frozen_active, frozen_region_active) << quda::to_string(dd.time_case);

      int n = 0;
      for (int t = 0; t < ref.pattern; t++) {
        // the regions of one period [ even T0 ][ frozen T1 ][ odd T0 ][ frozen T1 ]
        const bool even_region = t < ref.T0;                            // [0, T0)
        const bool frozen_region = (t >= ref.T0 && t < ref.T0 + ref.T1) // [T0, T0 + T1)
          || t >= 2 * ref.T0 + ref.T1;                                  // [2*T0 + T1, 2*T0 + 2*T1)
        const bool expected = even_region ? even_region_active
          : (frozen_region               ? frozen_region_active
                                         : odd_region_active); // [T0 + T1, 2*T0 + T1)
        EXPECT_EQ(ref.slice_active(t), expected) << "the Schwarz pattern at slice " << t;
        n += ref.slice_active(t) ? 1 : 0;
      }
      const int expected_active = (even_region_active ? ref.T0 : 0) + (odd_region_active ? ref.T0 : 0)
        + (frozen_region_active ? 2 * ref.T1 : 0);
      EXPECT_EQ(n, expected_active) << "the active slices of the Schwarz decomposition";
    }
  }
}

TEST(DomainDecomposition, SchwarzSelection)
{
  // the time-based block-Schwarz solvers select the region case of the DD with
  // QudaInvertParam::schwarz_blocks, i.e. 0 = even+odd, 1 = even, 2 = odd,
  // 3 = omega0 and 4 = omega1 (see time_schwarz_dd_param and DDTimeCase)
  int block_dim[QUDA_MAX_DIM] = {};
  block_dim[DD_TIME_DIM] = 6;

  for (int regions = 0; regions < 5; regions++) {
    const quda::DDParam dd = quda::time_schwarz_dd_param(block_dim, regions);

    EXPECT_EQ(dd.type, QUDA_DD_TIME_EVEN_ODD);
    EXPECT_EQ(static_cast<int>(dd.time_case), regions) << "the region selection must be the case of the DD";
    EXPECT_EQ(dd.block_dim[DD_TIME_DIM], 6);
    for (int d = 0; d < QUDA_MAX_DIM; d++) {
      if (d != DD_TIME_DIM) EXPECT_EQ(dd.block_dim[d], 0) << "the spatial directions must not be decomposed";
    }
    // the solvers leave the frozen width and the pattern offset at their defaults,
    // so the frozen regions of the solver-side decompositions are empty (which
    // makes the omega cases coincide with even and odd) and the decomposition is
    // defined by the block size alone
    EXPECT_EQ(dd.time_frozen_width, 0);
    EXPECT_EQ(dd.time_offset, 0);

    // the inverted regions are the active regions of the case (see TimeReference);
    // the frozen slices are inactive for the even_odd/even/odd cases, which is
    // what makes the operator block diagonal in time, as required for the
    // Schwarz cycles
    const TimeReference ref(dd);
    EXPECT_EQ(ref.even_active, regions == 0 || regions == 1 || regions == 3) << quda::to_string(dd.time_case);
    EXPECT_EQ(ref.odd_active, regions == 0 || regions == 2 || regions == 4) << quda::to_string(dd.time_case);
    EXPECT_EQ(ref.frozen_active, regions == 3 || regions == 4) << quda::to_string(dd.time_case);
  }

  // SolverParam decides from the Schwarz type and the block sizes whether the
  // block-Schwarz path (and in particular the time-based one) is used
  quda::SolverParam param;
  EXPECT_FALSE(param.do_block_schwarz());
  EXPECT_FALSE(param.do_time_schwarz());

  param.schwarz_type = QUDA_ADDITIVE_SCHWARZ;
  param.schwarz_block[DD_TIME_DIM] = 6;
  EXPECT_TRUE(param.do_block_schwarz());
  EXPECT_TRUE(param.do_time_schwarz());

  // a spatial block size selects the red-black block decomposition instead
  quda::SolverParam red_black;
  red_black.schwarz_type = QUDA_ADDITIVE_SCHWARZ;
  red_black.schwarz_block[0] = 4;
  EXPECT_TRUE(red_black.do_block_schwarz());
  EXPECT_FALSE(red_black.do_time_schwarz());

  // without a Schwarz type no decomposition is requested, i.e. the block sizes
  // alone must not switch on the decomposition of the solver fields
  quda::SolverParam inactive;
  inactive.schwarz_block[DD_TIME_DIM] = 6;
  EXPECT_FALSE(inactive.do_block_schwarz());
  EXPECT_FALSE(inactive.do_time_schwarz());
}

TEST(DomainDecomposition, ExplicitSchwarzRequest)
{
  // The type of a block-Schwarz decomposition is normally inferred from the block
  // sizes, where a positive time entry selects the time-based DD, which cannot be
  // combined with spatial blocks (see SchwarzSelection).  A decomposition that the
  // inference misrepresents, i.e. a red-black one that also splits the time
  // direction into blocks, is built with block_schwarz_dd_request and handed to the
  // solvers through the interface (QudaInvertParam::dd, see @ref dd_interface).
  // The request has to describe the decomposition the corresponding legacy
  // description sets up, i.e. the same block sizes and the same region selection
  // with the type added, so that the two are interchangeable wherever the type is
  // unambiguous.

  // a red-black 4d block: the time direction is decomposed as well
  int block_dim[QUDA_MAX_DIM] = {};
  block_dim[0] = 4;
  block_dim[1] = 8;
  block_dim[2] = 8;
  block_dim[3] = 4;

  for (int regions = 0; regions < 3; regions++) {
    const QudaDDParam request = quda::block_schwarz_dd_request(QUDA_DD_RED_BLACK, block_dim, regions);
    const quda::DDParam dd = quda::dd_param(request);

    EXPECT_EQ(dd.type, QUDA_DD_RED_BLACK);
    for (int d = 0; d < QUDA_MAX_DIM; d++) EXPECT_EQ(dd.block_dim[d], block_dim[d]) << "the block size must be kept";
    // the region selection of the red-black DD is which of its two block colours
    // are part of the active domain, i.e. the numbers the legacy selector takes
    // (0 = red+black, 1 = red, 2 = black)
    EXPECT_EQ(dd.is(DD::red_active), regions == 0 || regions == 1) << "the red blocks of region selection " << regions;
    EXPECT_EQ(dd.is(DD::black_active), regions == 0 || regions == 2)
      << "the black blocks of region selection " << regions;
    // the blocks of a block-Schwarz cycle are independent, i.e. nothing hops
    // between the blocks of the two colours
    EXPECT_TRUE(dd.is(DD::no_block_hopping)) << "the cycles need independent blocks";
    // the red-black pattern has no frozen region, so the pattern parameters of the
    // time-based DD stay at their defaults (a non-zero value is rejected, see
    // block_schwarz_dd_request)
    EXPECT_EQ(dd.time_frozen_width, 0);
    EXPECT_EQ(dd.time_offset, 0);

    // the request must be the decomposition the red-black branch of the solvers
    // sets up for the same selection (see e.g. GCR::create)
    quda::DDParam expected;
    expected.set(DD::reset, DD::red_black_type, DD::no_block_hopping);
    if (regions == 0 || regions == 1) expected.set(DD::red_active);
    if (regions == 0 || regions == 2) expected.set(DD::black_active);
    for (int d = 0; d < QUDA_MAX_DIM; d++) expected.block_dim[d] = block_dim[d];
    EXPECT_TRUE(dd == expected) << "the request must match the red-black decomposition of the solvers";
  }

  // the time-based type: the request must be the decomposition the legacy
  // time-based description builds from the same block size and region selection
  // (time_schwarz_dd_param), whose pattern parameters the request carries as well:
  // the frozen width T1 and the global time the pattern starts at are the two
  // members the legacy fields cannot express (see --dd-frozen-width), and the
  // request must place them in the pattern the same way time_schwarz_dd_param does
  int time_block_dim[QUDA_MAX_DIM] = {};
  time_block_dim[DD_TIME_DIM] = 6;
  for (int regions = 0; regions < 5; regions++) {
    for (int T1 : {0, 1, 2}) {
      for (int offset : {0, 3, 6}) {
        const QudaDDParam request
          = quda::block_schwarz_dd_request(QUDA_DD_TIME_EVEN_ODD, time_block_dim, regions, T1, offset);
        const quda::DDParam dd = quda::dd_param(request);

        EXPECT_EQ(dd.type, QUDA_DD_TIME_EVEN_ODD);
        EXPECT_EQ(static_cast<int>(dd.time_case), regions) << "the region selection must be the case of the DD";
        EXPECT_EQ(dd.block_dim[DD_TIME_DIM], 6);
        EXPECT_EQ(dd.time_frozen_width, T1) << "the frozen width must be the one of the request";
        EXPECT_EQ(dd.time_offset, offset) << "the pattern must start at the global time of the request";
        EXPECT_TRUE(dd == quda::time_schwarz_dd_param(time_block_dim, regions, T1, offset))
          << "the request must match the legacy time-based decomposition (regions " << regions << ", T1 " << T1
          << ", offset " << offset << ")";
      }
    }
  }
}

TEST(DomainDecomposition, ParamCheck)
{
  // a field is needed to check a decomposition against the lattice; only its
  // metadata is used, so a host field suffices
  quda::ColorSpinorParam cs_param;
  cs_param.nColor = 3;
  cs_param.nSpin = 4;
  cs_param.nDim = 4;
  cs_param.x[0] = xdim;
  cs_param.x[1] = ydim;
  cs_param.x[2] = zdim;
  cs_param.x[3] = tdim;
  cs_param.siteSubset = QUDA_FULL_SITE_SUBSET;
  cs_param.siteOrder = QUDA_EVEN_ODD_SITE_ORDER;
  cs_param.fieldOrder = QUDA_SPACE_SPIN_COLOR_FIELD_ORDER;
  cs_param.gammaBasis = QUDA_DEGRAND_ROSSI_GAMMA_BASIS;
  cs_param.pc_type = QUDA_4D_PC;
  cs_param.setPrecision(cpu_prec, QUDA_INVALID_PRECISION, false); // force_native = false
  cs_param.location = QUDA_CPU_FIELD_LOCATION;
  cs_param.create = QUDA_ZERO_FIELD_CREATE;
  quda::ColorSpinorField field(cs_param);

  const int global_t = quda::comm_dim(DD_TIME_DIM) * field.full_dim(DD_TIME_DIM);
  ASSERT_EQ(global_t % 2, 0) << "the checks assume an even global time extent";

  const bool verbose = verbosity >= QUDA_DEBUG_VERBOSE;

  // a valid even-odd decomposition: T0 = global_t/4 active slices separated by
  // T1 = global_t/4 frozen ones (period global_t/2)
  const int quarter = global_t / 4;
  ASSERT_GT(quarter, 0) << "no valid time decomposition for a global time extent of " << global_t;

  quda::DDParam valid;
  valid.block_dim[DD_TIME_DIM] = quarter;
  valid.time_frozen_width = quarter;
  valid.set_time_case(DDTimeCase::even_odd);
  EXPECT_TRUE(valid.check(field, verbose)) << "a valid even-odd decomposition must be accepted";

  // the region selection does not change what a valid pattern is: every case is
  // checked the same way
  for (DDTimeCase c :
       {DDTimeCase::even_odd, DDTimeCase::even, DDTimeCase::odd, DDTimeCase::omega0, DDTimeCase::omega1}) {
    quda::DDParam case_dd = valid;
    case_dd.set_time_case(c);
    EXPECT_TRUE(case_dd.check(field, verbose)) << quda::to_string(c) << " must be accepted";
  }

  // the active width needs no particular parity (odd ones included) and the
  // frozen width is independent of it
  quda::DDParam narrow = valid;
  narrow.block_dim[DD_TIME_DIM] = 1;
  narrow.time_frozen_width = 0;
  EXPECT_TRUE(narrow.check(field, verbose)) << "an odd active width must be accepted";

  quda::DDParam wide_frozen = valid;
  wide_frozen.block_dim[DD_TIME_DIM] = 1;
  wide_frozen.time_frozen_width = 2 * quarter - 1; // period = 2*(1 + 2*quarter - 1) = global_t
  EXPECT_TRUE(wide_frozen.check(field, verbose)) << "the frozen width must be independent of the active width";

  // the active width must be positive and the frozen width non-negative
  quda::DDParam empty = valid;
  empty.block_dim[DD_TIME_DIM] = 0;
  EXPECT_FALSE(empty.check(field, verbose)) << "the active width must be positive";

  quda::DDParam negative_frozen = valid;
  negative_frozen.time_frozen_width = -1;
  EXPECT_FALSE(negative_frozen.check(field, verbose)) << "the frozen width must be non-negative";

  // the basic variant (the all case) has no frozen region, so its frozen width
  // must be zero, and all is the only case of that variant: a case that selects
  // regions is the even-odd one (see DDParam::set_time_case)
  quda::DDParam basic_frozen = valid;
  basic_frozen.set_time_case(DDTimeCase::all);
  EXPECT_FALSE(basic_frozen.check(field, verbose)) << "the basic variant must have a zero frozen width";

  quda::DDParam inconsistent = valid;
  inconsistent.type = QUDA_DD_TIME_BASIC; // the case still selects regions
  EXPECT_FALSE(inconsistent.check(field, verbose)) << "the variant and the region selection must agree";

  // the pattern must divide the global time extent: with T0 = global_t/2 the
  // basic pattern 2*T0 = global_t divides, but widening the pattern with a frozen
  // region does not
  quda::DDParam not_dividing = valid;
  not_dividing.block_dim[DD_TIME_DIM] = global_t / 2;
  not_dividing.time_frozen_width = 1;
  EXPECT_FALSE(not_dividing.check(field, verbose))
    << "a pattern that does not divide the global time extent must be rejected";

  // the spatial directions are not decomposed, i.e. their block size must be 0
  quda::DDParam spatial = valid;
  spatial.block_dim[0] = 2;
  EXPECT_FALSE(spatial.check(field, verbose));

  // the basic variant is checked the same way (its pattern is 2*T0)
  quda::DDParam basic;
  basic.block_dim[DD_TIME_DIM] = quarter;
  basic.set(DD::time_slices);
  EXPECT_EQ(basic.type, QUDA_DD_TIME_BASIC);
  EXPECT_TRUE(basic.check(field, verbose));

  // a field without a decomposition passes trivially
  EXPECT_TRUE(quda::DDParam().check(field, verbose));
}

// ---------------------------------------------------------------------------
// The 4D block mask of the Schur-complement decomposition (the mask layer, see §3
// of doc/DD4D_Schur_complement_plan.md).  The mask of a DDRegionPattern is checked
// against references written from the documented pattern rather than from the
// builder: the parity of the block indices (DDRedBlack::block_parity) for the
// degenerate two-region case, the reference of the time-based DD (TimeReference
// and the production host check DDParam::time_slice_active) for a pattern that
// cuts the time direction only, and a literal classification of the coarse grid
// for the general 4D patterns.
// ---------------------------------------------------------------------------

namespace
{

  /// @brief The number of lattice directions a 4D block mask decomposes: the mask
  /// labels the coarse grid of the four directions a dslash works on, and the
  /// directions beyond them are single blocks (their extent and their block size
  /// are zero, i.e. "not cut", see DDRegionPattern)
  constexpr int dd_mask_dim = 4;

  /// @brief The global extent of the test lattice: the extents of one rank times
  /// the ranks the lattice is split over (a mask labels the global coarse grid,
  /// see DDRegionPattern)
  void block_mask_lattice(int global_dim[QUDA_MAX_DIM])
  {
    const int local[QUDA_MAX_DIM] = {xdim, ydim, zdim, tdim};
    for (int d = 0; d < dd_mask_dim; d++) global_dim[d] = quda::comm_dim(d) * local[d];
    for (int d = dd_mask_dim; d < QUDA_MAX_DIM; d++) global_dim[d] = 0;
  }

  /// @brief The number of blocks per direction of the pattern @a p (1 if the
  /// direction is not cut)
  void block_mask_counts(const DDRegionPattern &p, int nb[QUDA_MAX_DIM])
  {
    for (int d = 0; d < QUDA_MAX_DIM; d++) nb[d] = p.block_dim[d] > 0 ? p.gDim[d] / p.block_dim[d] : 1;
  }

  /// @brief The number of blocks of the coarse grid of @a p
  long block_mask_size(const DDRegionPattern &p)
  {
    int nb[QUDA_MAX_DIM];
    block_mask_counts(p, nb);
    long blocks = 1;
    for (int d = 0; d < QUDA_MAX_DIM; d++) blocks *= nb[d];
    return blocks;
  }

  /// @brief Visit every block of the coarse grid of @a p in the order of
  /// quda::dd_block_index (x fastest) and hand its index and its block index per
  /// direction to @a visit
  template <typename Visitor> void for_each_block(const DDRegionPattern &p, Visitor &&visit)
  {
    int nb[QUDA_MAX_DIM];
    block_mask_counts(p, nb);

    int block[QUDA_MAX_DIM] = {};
    // the directions beyond t are not part of the pattern (a 4D mask has a single
    // block in each of them)
    for (int d = 4; d < QUDA_MAX_DIM; d++) {
      if (nb[d] != 1) errorQuda("A 4D block mask has a single block beyond direction 3 (nb[%d] = %d)", d, nb[d]);
    }

    for (int b3 = 0; b3 < nb[3]; b3++) {
      block[3] = b3;
      for (int b2 = 0; b2 < nb[2]; b2++) {
        block[2] = b2;
        for (int b1 = 0; b1 < nb[1]; b1++) {
          block[1] = b1;
          for (int b0 = 0; b0 < nb[0]; b0++) {
            block[0] = b0;
            visit(quda::dd_block_index(block, nb), block);
          }
        }
      }
    }
  }

  /// @brief The pattern of a mask that cuts the time direction only, with coarse
  /// blocks of @a T_coarse slices: the DDTime pattern [ even l_active ][ frozen
  /// l_frozen ][ odd l_active ][ frozen l_frozen ], counted in whole blocks
  DDRegionPattern time_only_pattern(int T_coarse, int l_active, int l_frozen, int offset = 0,
                                    DDRegionLevel level = DDRegionLevel::level1)
  {
    DDRegionPattern p;
    block_mask_lattice(p.gDim);
    // one block per spatial direction: the pattern advances along time only
    p.block_dim[DD_TIME_DIM] = T_coarse;
    p.offset[DD_TIME_DIM] = offset;
    p.l_active = l_active;
    p.l_frozen = l_frozen;
    p.level = level;
    return p;
  }

  /**
     @brief Independent host reference for the labels of a DDRegionPattern, written
     from the documented pattern (see DDRegionPattern and §3.4 of the plan) rather
     than from the builder.

     The position of a block in the pattern is the sum of its per-direction
     positions, each of them reduced modulo the period of the alternation on its
     own; the window that position falls into gives the label, and level 2 replaces
     the label of a block of one of the two active windows by the parity of its
     block indices (the checkerboard of the coarse grid).
  */
  struct BlockMaskReference {

    int nb[QUDA_MAX_DIM] = {};
    int offset[QUDA_MAX_DIM] = {};
    int period = 2;
    int l_active = 1;
    int l_frozen = 0;
    DDRegionLevel level = DDRegionLevel::level1;
    int K = 2; // the number of regions: there is a frozen one iff the pattern has a frozen window

    explicit BlockMaskReference(const DDRegionPattern &p) :
      period(2 * (p.l_active + p.l_frozen)),
      l_active(p.l_active),
      l_frozen(p.l_frozen),
      level(p.level),
      K(p.l_frozen > 0 ? quda::DD_REGION_LABELS : 2)
    {
      block_mask_counts(p, nb);
      for (int d = 0; d < QUDA_MAX_DIM; d++) {
        // the pattern starts at the given block of a direction it cuts (the
        // reference reduces the offset the way the builder does, modulo the number
        // of blocks, so that it stays a block of the coarse grid)
        offset[d] = p.block_dim[d] > 0 ? ((p.offset[d] % nb[d]) + nb[d]) % nb[d] : 0;
      }
    }

    /// @brief The position of the block @a block in the pattern, in [0, period)
    int phase(const int block[QUDA_MAX_DIM]) const
    {
      int position = 0;
      for (int d = 0; d < QUDA_MAX_DIM; d++) {
        int relative = (block[d] - offset[d]) % period;
        if (relative < 0) relative += period;
        position = (position + relative) % period;
      }
      return position;
    }

    /// @brief The label of the block @a block
    DDRegionLabel label(const int block[QUDA_MAX_DIM]) const
    {
      const int position = phase(block);
      // the windows of the alternation: [0, l_active) is the first active window,
      // then comes a frozen window, the second active window and the trailing
      // frozen one
      const bool active
        = position < l_active || (position >= l_active + l_frozen && position < 2 * l_active + l_frozen);
      if (!active) return DDRegionLabel::frozen;

      // level 1 labels the two active windows themselves, level 2 the two colours
      // of the checkerboard of the coarse grid
      if (level == DDRegionLevel::level1) return position < l_active ? DDRegionLabel::even : DDRegionLabel::odd;

      int parity = 0;
      for (int d = 0; d < QUDA_MAX_DIM; d++) parity += block[d];
      return parity % 2 == 0 ? DDRegionLabel::even : DDRegionLabel::odd;
    }
  };

  /**
     @brief Whether @a region is part of the active domain of the time case @a c,
     written from the documentation of DDTimeCase: the two omega domains are the
     even (odd) region together with the frozen regions on either side of it, and
     even_odd is the two active regions without the frozen ones.
  */
  bool time_case_active(DDTimeCase c, DDRegionLabel region)
  {
    switch (c) {
    case DDTimeCase::even: return region == DDRegionLabel::even;
    case DDTimeCase::odd: return region == DDRegionLabel::odd;
    case DDTimeCase::even_odd: return region != DDRegionLabel::frozen;
    case DDTimeCase::omega0: return region != DDRegionLabel::odd;
    case DDTimeCase::omega1: return region != DDRegionLabel::even;
    case DDTimeCase::all: return true;
    }
    return false;
  }

  /// @brief The coordinate the site test of a block mask is evaluated with: the
  /// global coordinates of a site and the global extent of the lattice, i.e. what
  /// the site test documents it reads (the kernels hand it a Coord of the same
  /// content, see DDBlockMask)
  struct SiteCoord {
    int gx[QUDA_MAX_DIM] = {};
    int gDim[QUDA_MAX_DIM] = {};
  };

  /// @brief A block size of a direction with @a extent sites that cuts it into a
  /// number of blocks which is a multiple of the period @a period of the
  /// alternation, i.e. satisfies the closure rule of DDRegionPattern
  /// (nb % P == 0): the smallest such number of blocks, i.e. the biggest block
  /// size, so that the mask has as many regions per block as the pattern asks for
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

  /// @brief The reference classification of a hop: whether the hop that reads the
  /// region @a read and writes the region @a written contributes, written from the
  /// documentation of DDHopRule (not from the site test)
  /// @param[in] hop The hop rule of the piece
  /// @param[in] region_in The regions the piece reads
  /// @param[in] region_out The regions the piece writes
  /// @param[in] read The region of the site the hop reads
  /// @param[in] written The region of the site the hop writes
  /// @return true if the hop contributes
  bool hop_contributes(DDHopRule hop, const DDRegionSet &region_in, const DDRegionSet &region_out, int read,
                       int written)
  {
    switch (hop) {
    case DDHopRule::all: return true;
    case DDHopRule::none: return false;
    case DDHopRule::within_region: return read == written && region_out.contains(written);
    case DDHopRule::in_to_out: return region_in.contains(read) && region_out.contains(written);
    case DDHopRule::size: break;
    }
    return false;
  }

  /// @brief The block a site lies in, from its global coordinates and the block
  /// sizes of the mask: the reference classification of the geometry, which the
  /// packed block index of the site test has to reproduce (a direction with a zero
  /// block size is not cut, i.e. it is a single block)
  /// @param[in] gx The global coordinates of the site
  /// @param[in] block_dim The block size per direction
  /// @param[out] block The block index of the site per direction
  void site_block(const int gx[QUDA_MAX_DIM], const int block_dim[QUDA_MAX_DIM], int block[QUDA_MAX_DIM])
  {
    for (int d = 0; d < QUDA_MAX_DIM; d++) block[d] = block_dim[d] > 0 ? gx[d] / block_dim[d] : 0;
  }

  /// @brief An operator piece of a block mask (§3.6): the hop rule and the regions
  /// it reads and writes
  struct BlockMaskPiece {
    DDHopRule hop = DDHopRule::all;
    DDRegionSet region_in;
    DDRegionSet region_out;
    /// The piece as written in §3.6 (for the failure messages)
    const char *what = "";
  };

} // namespace

namespace
{
  /**
     @brief The number of sites of @a a that hold one, i.e. the number of sites in
     the active domain of the field.  Every site must hold either one or zero in
     all of its components, otherwise the result is -1 to signal the failure.

     The count is done on a host copy: a BLAS reduction would sum over all the
     ranks, while the checks below count the sites of the local lattice (and the
     decomposition splits the lattice in the time direction, so the number of
     active sites of a rank depends on its time coordinate).

     @param[in] a Decomposed field (zero outside of its active domain)
     @param[in] sites Number of sites of the field (of the local lattice)
     @return The number of sites holding one, or -1 if a site holds neither
  */
  long count_ones(const quda::ColorSpinorField &a, long sites)
  {
    quda::ColorSpinorParam host_param(a);
    host_param.location = QUDA_CPU_FIELD_LOCATION;
    // the copy from the device field converts to the standard CPU layout, so the
    // per-site data is contiguous (see ColorSpinorField::copy)
    host_param.setPrecision(QUDA_DOUBLE_PRECISION, QUDA_INVALID_PRECISION, false);
    host_param.fieldOrder = QUDA_SPACE_SPIN_COLOR_FIELD_ORDER;
    host_param.create = QUDA_ZERO_FIELD_CREATE;

    quda::ColorSpinorField host(host_param);
    host.copy(a);

    if (host.Bytes() != static_cast<size_t>(sites) * spinor_site_size * sizeof(double)) {
      printfQuda("count_ones: unexpected host field size %lu (expected %lu for %ld sites)\n", host.Bytes(),
                 static_cast<size_t>(sites) * spinor_site_size * sizeof(double), sites);
      return -1;
    }

    const auto *data = static_cast<const double *>(host.data());
    long ones = 0;
    for (long s = 0; s < sites; s++) {
      const double *site = data + s * spinor_site_size;

      bool is_one = true;
      for (size_t c = 0; c < spinor_site_size; c++) is_one = is_one && site[c] == 1.0;
      if (is_one) {
        ones++;
        continue;
      }

      bool is_zero = true;
      for (size_t c = 0; c < spinor_site_size; c++) is_zero = is_zero && site[c] == 0.0;
      if (is_zero) continue;

      printfQuda("count_ones: site %ld is neither one nor zero (%ld sites are one)", s, ones);
      printfQuda(": its components are");
      for (size_t c = 0; c < spinor_site_size; c++) printfQuda(" %g", site[c]);
      printfQuda("\n");
      return -1; // the site holds neither one nor zero
    }
    return ones;
  }

} // namespace

TEST(DomainDecomposition, BlockMaskParity)
{
  // The degenerate two-region case of the pattern (§3.4 of the plan): with
  // l_active = 1 and no frozen window the period of the alternation is 2, so every
  // block of a period is active and a block is labelled by its coarse parity
  // alone.  That is the labelling of the red-black block decomposition:
  // DDRedBlack::block_parity is the parity of the sum of the block indices, 0 for
  // one of the two colours (red) and 1 for the other (black).  The two levels
  // agree on it, since neither of them has a frozen block to place.

  int gDim[QUDA_MAX_DIM];
  block_mask_lattice(gDim);

  DDRegionPattern p;
  for (int d = 0; d < QUDA_MAX_DIM; d++) {
    p.gDim[d] = gDim[d];
    // two blocks per direction (and none along a direction whose extent is odd):
    // the period of the degenerate pattern is 2, so it needs an even number of
    // blocks per cut direction (see DDRegionPattern)
    p.block_dim[d] = (d < 4 && gDim[d] % 2 == 0) ? gDim[d] / 2 : 0;
  }
  p.l_active = 1;
  p.l_frozen = 0;

  long cut = 0;
  for (int d = 0; d < QUDA_MAX_DIM; d++) cut += p.block_dim[d] > 0 ? 1 : 0;
  ASSERT_GT(cut, 0) << "the test lattice has no direction of even extent";

  for (DDRegionLevel level : {DDRegionLevel::level1, DDRegionLevel::level2}) {
    p.level = level;

    const std::vector<uint8_t> label = quda::build_dd_block_labels(p);
    ASSERT_EQ(long(label.size()), block_mask_size(p));

    long counts[3] = {};
    for_each_block(p, [&](int index, const int block[QUDA_MAX_DIM]) {
      // DDRedBlack::block_parity: the parity of the sum of the block indices of the
      // directions the decomposition cuts, i.e. red (even) or black (odd)
      int parity = 0;
      for (int d = 0; d < QUDA_MAX_DIM; d++)
        if (p.block_dim[d] > 0) parity += block[d];
      const uint8_t expected = static_cast<uint8_t>(parity % 2 == 0 ? DDRegionLabel::even : DDRegionLabel::odd);

      EXPECT_EQ(label[index], expected)
        << "block " << index << " of the degenerate pattern (" << quda::to_string(level)
        << ") must carry the parity of its block indices (DDRedBlack::block_parity)";
      counts[label[index]]++;
    });

    // both colours of the checkerboard occur (the coarse grid has several blocks
    // per direction) and the degenerate pattern has no frozen block
    EXPECT_GT(counts[static_cast<int>(DDRegionLabel::even)], 0) << quda::to_string(level);
    EXPECT_GT(counts[static_cast<int>(DDRegionLabel::odd)], 0) << quda::to_string(level);
    EXPECT_EQ(counts[static_cast<int>(DDRegionLabel::frozen)], 0)
      << "a pattern without a frozen window has no frozen block (" << quda::to_string(level) << ")";
  }
}

TEST(DomainDecomposition, BlockMaskTimeReduction)
{
  // The one-dimensional case of the pattern: a mask that cuts the time direction
  // only, into coarse blocks of T_coarse slices, is the pattern of the time-based
  // DD with the active width T0 = l_active * T_coarse and the frozen width
  // T1 = l_frozen * T_coarse slices.  The label of a block is therefore a region of
  // DDTime (even, odd or frozen) and the case selects which of the regions are
  // active (see DDTimeCase), so a slice is active exactly if the label of its block
  // is one of the regions the case selects — the reference pattern of the
  // time-based DD (TimeReference) and the production host check of it
  // (DDParam::time_slice_active) have to agree with the mask on every slice.

  int gDim[QUDA_MAX_DIM];
  block_mask_lattice(gDim);
  const int global_t = gDim[DD_TIME_DIM];

  for (int T_coarse : {1, 2, 4}) {
    if (T_coarse > global_t || global_t % T_coarse != 0) continue;
    const int nb_time = global_t / T_coarse;

    for (int l_active : {1, 2}) {
      for (int l_frozen : {0, 1, 2}) {
        // the pattern has to close over the periodic boundary (see DDRegionPattern)
        const int period = 2 * (l_active + l_frozen);
        if (nb_time % period != 0) continue;

        for (int offset : {0, 1}) {
          if (offset >= nb_time) continue;

          const DDRegionPattern p = time_only_pattern(T_coarse, l_active, l_frozen, offset);
          const std::vector<uint8_t> label = quda::build_dd_block_labels(p);
          ASSERT_EQ(long(label.size()), nb_time);

          // the time-based DD of the same pattern: T0 and T1 in slices, with the
          // pattern starting at the same global time
          const int T0 = l_active * T_coarse;
          const int T1 = l_frozen * T_coarse;

          for (DDTimeCase c : {DDTimeCase::even_odd, DDTimeCase::even, DDTimeCase::odd, DDTimeCase::omega0,
                               DDTimeCase::omega1, DDTimeCase::all}) {
            // the basic variant has every slice active, i.e. it has no frozen region
            if (c == DDTimeCase::all && T1 != 0) continue;

            const DDParam dd = time_dd_param(T0, T1, c, offset * T_coarse);
            const TimeReference ref(dd);

            for (int b = 0; b < nb_time; b++) {
              const auto region = static_cast<DDRegionLabel>(label[b]);
              const bool active = time_case_active(c, region);

              for (int dt = 0; dt < T_coarse; dt++) {
                const int t = b * T_coarse + dt;
                const std::string what = "slice " + std::to_string(t) + " (block " + std::to_string(b) + ", "
                  + quda::to_string(region) + ") of the mask of T_coarse = " + std::to_string(T_coarse)
                  + ", l_active = " + std::to_string(l_active) + ", l_frozen = " + std::to_string(l_frozen)
                  + ", offset = " + std::to_string(offset) + " for " + quda::to_string(c);

                EXPECT_EQ(ref.slice_active(t), active)
                  << what << " must be " << (active ? "active" : "inactive") << " in the reference of DDTime";
                EXPECT_EQ(dd.time_slice_active(t), active)
                  << what << " must be " << (active ? "active" : "inactive") << " for DDParam::time_slice_active";
              }
            }
          }
        }
      }
    }
  }
}

TEST(DomainDecomposition, BlockMaskCounts)
{
  // The 4D patterns: every block carries the label the documented alternation
  // gives it, the labels partition the coarse grid, and the species of the two
  // levels are the ones §3.6 of the plan names — the two active windows of the
  // alternation (level 1) resp. the two colours of the checkerboard of the coarse
  // grid inside them (level 2), with the frozen region between them.

  int gDim[QUDA_MAX_DIM];
  block_mask_lattice(gDim);

  // the patterns to check: the number of blocks per direction, the two window
  // widths, the level, and the coarse block the pattern starts at
  struct PatternCase {
    int blocks;
    int l_active;
    int l_frozen;
    DDRegionLevel level;
    int offset;
  };
  const PatternCase cases[] = {
    // the degenerate two-region patterns of the parity check (no frozen window)
    {2, 1, 0, DDRegionLevel::level1, 0},
    {2, 1, 0, DDRegionLevel::level2, 1},
    // a frozen window between the two active ones (period 4)
    {4, 1, 1, DDRegionLevel::level1, 0},
    {4, 1, 1, DDRegionLevel::level2, 1},
    {4, 2, 0, DDRegionLevel::level1, 2},
    // wider windows: they need a lattice that splits into that many blocks, since
    // the period has to divide the number of blocks of a cut direction
    {8, 2, 2, DDRegionLevel::level1, 0},
    {8, 2, 2, DDRegionLevel::level2, 0},
    {8, 2, 2, DDRegionLevel::level2, 5},
    {8, 1, 3, DDRegionLevel::level2, 3},
    {8, 3, 1, DDRegionLevel::level1, 1},
  };

  long tested = 0;
  for (const PatternCase &c : cases) {
    if (c.blocks % (2 * (c.l_active + c.l_frozen)) != 0) continue;

    DDRegionPattern p;
    for (int d = 0; d < QUDA_MAX_DIM; d++) {
      p.gDim[d] = gDim[d];
      // every direction the lattice can split into that many blocks is cut
      p.block_dim[d] = (d < 4 && gDim[d] % c.blocks == 0) ? gDim[d] / c.blocks : 0;
      p.offset[d] = d == DD_TIME_DIM ? c.offset : 0;
    }
    p.l_active = c.l_active;
    p.l_frozen = c.l_frozen;
    p.level = c.level;

    long cut = 0;
    for (int d = 0; d < QUDA_MAX_DIM; d++) cut += p.block_dim[d] > 0 ? 1 : 0;
    if (cut == 0) continue; // the test lattice cannot be split into that many blocks

    tested++;
    const std::string what = "the pattern of " + std::to_string(c.blocks) + " blocks per direction with l_active = "
      + std::to_string(c.l_active) + ", l_frozen = " + std::to_string(c.l_frozen) + ", offset = "
      + std::to_string(c.offset) + " (" + quda::to_string(c.level) + ")";

    const std::vector<uint8_t> label = quda::build_dd_block_labels(p);
    const long blocks = block_mask_size(p);
    ASSERT_EQ(long(label.size()), blocks) << what;

    // the first block whose label is not the one the documented pattern gives it
    // (the loop below must not report one line per block)
    std::string first_mismatch;
    long mismatches = 0;
    long counts[3] = {};
    const BlockMaskReference ref(p);
    for_each_block(p, [&](int index, const int block[QUDA_MAX_DIM]) {
      const uint8_t expected = static_cast<uint8_t>(ref.label(block));
      if (label[index] != expected) {
        mismatches++;
        if (first_mismatch.empty())
          first_mismatch = "the block " + std::to_string(index) + " = (" + std::to_string(block[0]) + ", "
            + std::to_string(block[1]) + ", " + std::to_string(block[2]) + ", " + std::to_string(block[3]) + ") is "
            + quda::to_string(static_cast<DDRegionLabel>(label[index])) + ", the documented pattern gives it "
            + quda::to_string(static_cast<DDRegionLabel>(expected));
      }
      counts[label[index]]++;
    });
    EXPECT_EQ(mismatches, 0) << what << ": the labels must be the documented alternation (" << first_mismatch << ")";

    // §6.1 of the plan: the labels partition the coarse grid (every block carries
    // exactly one of them), a frozen block is a block of a frozen window, and the
    // two species of the level are the active blocks
    EXPECT_EQ(counts[0] + counts[1] + counts[2], blocks) << what << ": the labels must partition the coarse grid";
    EXPECT_EQ(counts[2] > 0, p.l_frozen > 0) << what << ": a frozen block is a block of a frozen window";
    EXPECT_EQ(ref.K, p.l_frozen > 0 ? 3 : 2) << what << ": K is 2 without a frozen window and 3 with one";

    // Both species occur: a level-1 pattern has two non-empty active windows, and a
    // level-2 window of two or more consecutive blocks holds both colours of the
    // checkerboard.  A level-2 pattern whose active windows hold a single block
    // each can have no block of one of its colours — the two active blocks of a
    // period are then l_active + l_frozen blocks apart in the pattern, so they
    // carry the same colour when that distance is even.  The dedicated check below
    // covers that case.
    if (p.level == DDRegionLevel::level1 || p.l_active >= 2) {
      EXPECT_GT(counts[0], 0) << what;
      EXPECT_GT(counts[1], 0) << what;
    }
  }

  EXPECT_GT(tested, 0) << "none of the patterns fits the test lattice";

  // The level-2 pattern whose active windows hold a single block each: the two
  // active blocks of a period are l_active + l_frozen = 1 + l_frozen blocks apart
  // in the pattern, so they carry both colours of the checkerboard iff that
  // distance is odd, and the same colour (the even one: the pattern starts at the
  // origin of the checkerboard) otherwise — a mask of K = 3 regions one of which
  // holds no block at all.
  for (int l_frozen : {1, 2, 3}) {
    const int period = 2 * (1 + l_frozen);
    if (gDim[DD_TIME_DIM] % period != 0) continue; // the pattern has to close over the boundary

    const DDRegionPattern p = time_only_pattern(1, 1, l_frozen, 0, DDRegionLevel::level2);
    const std::vector<uint8_t> label = quda::build_dd_block_labels(p);

    int colours = 0;
    for (uint8_t region : label) {
      if (region == static_cast<uint8_t>(DDRegionLabel::even)) colours |= 1;
      if (region == static_cast<uint8_t>(DDRegionLabel::odd)) colours |= 2;
    }
    EXPECT_EQ(colours, (1 + l_frozen) % 2 == 1 ? 3 : 1)
      << "the two active blocks of a period are " << (1 + l_frozen) << " blocks apart (l_frozen = " << l_frozen << ")";
  }
}

TEST(DomainDecomposition, BlockMaskHandle)
{
  // The handle: build_dd_block_mask adds the device copy of the labels (the site
  // test of the kernels reads them, see §3.2/§3.3 of the plan) and the geometry a
  // decomposition carries, so its labels have to be the ones of the host geometry
  // (build_dd_block_labels) and its copies — a decomposition is copied by value
  // into every field — have to stay valid and compare equal.

  // no mask: every accessor reports that the decomposition is not in use
  const quda::DDMask none;
  EXPECT_TRUE(none.empty());
  EXPECT_EQ(none.region_count(), 0);
  EXPECT_EQ(none.size(), 0);
  EXPECT_TRUE(none.to_host().empty());
  EXPECT_TRUE(none == quda::DDMask()); // two masks that are not in use are the same
  EXPECT_FALSE(none != quda::DDMask());

  int gDim[QUDA_MAX_DIM];
  block_mask_lattice(gDim);

  // a mask of the test lattice: the time direction cut into single slices, with a
  // frozen slice between the active ones
  const int period = 4; // 2*(l_active + l_frozen) with l_active = l_frozen = 1
  if (gDim[DD_TIME_DIM] % period != 0) GTEST_SKIP() << "the test lattice has no pattern with a frozen slice";

  const DDRegionPattern p = time_only_pattern(1, 1, 1);
  const std::vector<uint8_t> label = quda::build_dd_block_labels(p);
  const quda::DDMask mask = quda::build_dd_block_mask(p);

  EXPECT_FALSE(mask.empty());
  EXPECT_EQ(mask.size(), int(label.size()));
  EXPECT_EQ(mask.size(), int(block_mask_size(p)));
  EXPECT_EQ(mask.region_count(), 3) << "a pattern with a frozen window has three regions (the e/o/f of level 1)";
  EXPECT_EQ(mask.block_size(DD_TIME_DIM), 1);
  EXPECT_EQ(mask.blocks(DD_TIME_DIM), int(label.size()));

  // the spatial directions are not cut: a single block each, as in the red-black DD
  for (int d = 0; d < 4; d++) {
    if (d == DD_TIME_DIM) continue;
    EXPECT_EQ(mask.block_size(d), 0);
    EXPECT_EQ(mask.blocks(d), 1);
  }

  // the labels of the handle are the geometry of the pattern: on the host (the
  // master copy to_host() reads) and on the device (the copy the kernels read,
  // which the device_vector's own to_host() brings back)
  EXPECT_EQ(mask.to_host(), label);
  EXPECT_EQ(mask.label->size(), label.size());
  EXPECT_EQ(mask.label->to_host(), label);
  for_each_block(p, [&](int index, const int block[QUDA_MAX_DIM]) {
    EXPECT_EQ(mask.block_index(block), index);
    EXPECT_EQ(mask.label_at(index), label[index]);
    EXPECT_EQ(mask.region_of(block), label[index]);
  });

  // A copy shares the label storage but is the same mask — the decomposition is
  // copied by value into every field and the tune key of the operators is built
  // from it — and so is a mask rebuilt from the same pattern, while a mask of
  // another pattern is not.
  const quda::DDMask copy = mask;
  EXPECT_TRUE(copy == mask);
  EXPECT_FALSE(copy != mask);
  EXPECT_EQ(copy.to_host(), label);
  EXPECT_EQ(copy.label.get(), mask.label.get()); // the copy shares the label storage
  EXPECT_TRUE(quda::build_dd_block_mask(p) == mask) << "a mask rebuilt from the same pattern must compare equal";
  EXPECT_FALSE(none == mask);

  // the labels of the interface path (§4.2 of the plan: the labels a caller hands
  // over are copied, the mask owns them)
  int nb[QUDA_MAX_DIM];
  block_mask_counts(p, nb);
  const quda::DDMask borrowed = quda::DDMask::from_labels(mask.region_count(), p.block_dim, nb, label.data());
  EXPECT_TRUE(borrowed == mask);
  EXPECT_EQ(borrowed.to_host(), label);
  EXPECT_EQ(borrowed.label->to_host(), label);
  EXPECT_NE(borrowed.label.get(), mask.label.get()); // from_labels owns its own storage
  EXPECT_EQ(borrowed.region_count(), mask.region_count());
  EXPECT_EQ(borrowed.blocks(DD_TIME_DIM), mask.blocks(DD_TIME_DIM));

  // a pattern without a frozen window has two regions, i.e. it is the two-region
  // case of the parity check
  const quda::DDMask two = quda::build_dd_block_mask(time_only_pattern(1, 1, 0));
  EXPECT_EQ(two.region_count(), 2);
  EXPECT_FALSE(two == mask);
}

/**
   @brief The site test of the 4D block mask (DDBlockMask): the predicates the
   kernels evaluate have to agree with the classification the mask stores and with
   the documented hop rules (§3.3 and §3.6 of the plan).

   The test runs on the host, where the site test reads the host master copy of the
   labels (see DDMask and DDBlockMask::labels) — the same source the device branch
   of the predicates is built from.  It exercises the packed block index, the
   periodic wrap of the neighbour, the region selectors and all four hop rules:
   every site of the local lattice is classified in global coordinates, and the
   reference is computed from those coordinates and the block sizes (site_block),
   not from the packed index of the site test.
*/
TEST(DomainDecomposition, BlockMaskSiteTest)
{
  int gDim[QUDA_MAX_DIM];
  block_mask_lattice(gDim);

  // the patterns the site test is checked on: the two-region parity pattern (level
  // 1 without a frozen window), the level-1 and level-2 patterns with one frozen
  // block per period, and a pattern that cuts the time direction only (its spatial
  // directions are single blocks, i.e. the "direction not cut" cases)
  std::vector<DDRegionPattern> patterns;
  {
    DDRegionPattern p;
    for (int d = 0; d < dd_mask_dim; d++) {
      p.gDim[d] = gDim[d];
      p.block_dim[d] = block_size_for_period(gDim[d], 2);
    }
    patterns.push_back(p);
  }
  for (DDRegionLevel level : {DDRegionLevel::level1, DDRegionLevel::level2}) {
    DDRegionPattern p;
    for (int d = 0; d < dd_mask_dim; d++) {
      p.gDim[d] = gDim[d];
      p.block_dim[d] = block_size_for_period(gDim[d], 4);
    }
    p.l_active = 1;
    p.l_frozen = 1;
    p.level = level;
    patterns.push_back(p);
  }
  {
    DDRegionPattern p;
    for (int d = 0; d < dd_mask_dim; d++) p.gDim[d] = gDim[d];
    p.block_dim[DD_TIME_DIM] = block_size_for_period(gDim[DD_TIME_DIM], 4);
    p.l_active = 1;
    p.l_frozen = 1;
    patterns.push_back(p);
  }

  for (const DDRegionPattern &p : patterns) {
    const quda::DDMask mask = quda::build_dd_block_mask(p);
    const int K = mask.region_count();

    // the pieces of §3.6: the block-local piece of every region (D_RR), pieces
    // that act on two regions (the omega domain V_Ωe = e ∪ f, which reaches over
    // the frozen region), the one-sided hops between two regions (D_XY, which read
    // in one and write in the other), the pure projector and the full operator
    std::vector<BlockMaskPiece> pieces;
    for (int r = 0; r < K; r++)
      pieces.push_back({DDHopRule::within_region, DDRegionSet::of(r), DDRegionSet::of(r), "block-local"});
    if (K >= 2) {
      DDRegionSet both = DDRegionSet::of(0);
      both.insert(1);
      pieces.push_back({DDHopRule::within_region, both, both, "two-region domain"});
      pieces.push_back({DDHopRule::in_to_out, DDRegionSet::of(0), DDRegionSet::of(1), "one-sided hop"});
      pieces.push_back({DDHopRule::in_to_out, DDRegionSet::of(1), DDRegionSet::of(0), "one-sided hop"});
    }
    if (K >= 3) {
      DDRegionSet omega = DDRegionSet::of(0);
      omega.insert(2);
      pieces.push_back({DDHopRule::within_region, omega, omega, "omega domain"});
      pieces.push_back({DDHopRule::in_to_out, DDRegionSet::of(2), DDRegionSet::of(0), "one-sided hop"});
    }
    pieces.push_back({DDHopRule::none, DDRegionSet::of(0), DDRegionSet::of(0), "projector"});
    pieces.push_back({DDHopRule::all, DDRegionSet(), DDRegionSet(), "full operator"});

    for (const BlockMaskPiece &piece : pieces) {
      DDParam dd;
      dd.type = QUDA_DD_BLOCK_MASK;
      for (int d = 0; d < QUDA_MAX_DIM; d++) dd.block_dim[d] = p.block_dim[d];
      dd.mask = mask;
      dd.region_in = piece.region_in;
      dd.region_out = piece.region_out;
      dd.hop = piece.hop;

      // The mismatches are counted and reported once per predicate, so that the
      // whole lattice is checked in one run of the loops below: an assertion per
      // site and hop would dominate the runtime without adding information.
      const quda::DDBlockMask site_test(dd);
      long bad_region = 0, bad_index = 0, bad_zero = 0, bad_neighbour = 0, bad_hop = 0, hops = 0;

      const int local[QUDA_MAX_DIM] = {xdim, ydim, zdim, tdim};
      for (int t = 0; t < tdim; t++) {
        for (int z = 0; z < zdim; z++) {
          for (int y = 0; y < ydim; y++) {
            for (int x = 0; x < xdim; x++) {
              // the global coordinate of the site: the mask labels the global
              // coarse grid, so a rank classifies its local sites (which sit at
              // its global origin) in global coordinates
              SiteCoord coord;
              const int site[QUDA_MAX_DIM] = {x, y, z, t};
              for (int d = 0; d < QUDA_MAX_DIM; d++) {
                coord.gx[d] = quda::comm_coord(d) * local[d] + site[d];
                coord.gDim[d] = gDim[d];
              }

              int block[QUDA_MAX_DIM];
              site_block(coord.gx, p.block_dim, block);
              const int region = mask.region_of(block);

              bad_region += site_test.region_of(coord) != region;
              bad_index += site_test.block_index(coord) != mask.block_index(block);
              bad_zero
                += site_test.isZero(coord) != (piece.hop != DDHopRule::all && !piece.region_out.contains(region));

              for (int mu = 0; mu < QUDA_MAX_DIM; mu++) {
                for (int dist : {-1, 1}) {
                  // the global coordinate of the site the hop reads, wrapped over
                  // the periodic boundary (the reference does the wrap itself)
                  int gx[QUDA_MAX_DIM];
                  for (int d = 0; d < QUDA_MAX_DIM; d++) gx[d] = coord.gx[d];
                  gx[mu] += dist;
                  if (gx[mu] < 0) gx[mu] += gDim[mu];
                  if (gx[mu] >= gDim[mu]) gx[mu] -= gDim[mu];

                  int neighbour[QUDA_MAX_DIM];
                  site_block(gx, p.block_dim, neighbour);
                  const int read = mask.region_of(neighbour);
                  hops++;

                  bad_neighbour += site_test.neighbour_region(coord, mu, dist) != read;
                  bad_hop += site_test.doHopping(coord, mu, dist)
                    != hop_contributes(piece.hop, piece.region_in, piece.region_out, read, region);
                }
              }
            }
          }
        }
      }

      EXPECT_EQ(bad_region, 0) << "region_of (" << piece.what << ", hop " << to_string(piece.hop) << ", K = " << K
                               << ")";
      EXPECT_EQ(bad_index, 0) << "block_index (" << piece.what << ", K = " << K << ")";
      EXPECT_EQ(bad_zero, 0) << "isZero (" << piece.what << ", hop " << to_string(piece.hop) << ", K = " << K << ")";
      EXPECT_EQ(bad_neighbour, 0) << "neighbour_region (" << piece.what << ", " << bad_neighbour << " hops of " << hops
                                  << ", K = " << K << ")";
      EXPECT_EQ(bad_hop, 0) << "doHopping (" << piece.what << ", hop " << to_string(piece.hop) << ", " << bad_hop
                            << " hops of " << hops << ", K = " << K << ")";
    }
  }
}

/**
   @brief The projection checks run on a device field, so they need a GPU and a
   build that instantiates the time-based DD
 */
class ProjectionTest : public ::testing::Test
{
protected:
  void SetUp() override
  {
    if (!quda::is_enabled(QUDA_DOUBLE_PRECISION)) {
      printfQuda("Skipping: double precision is not enabled\n");
      GTEST_SKIP();
    }
    if (!quda::is_enabled(QUDA_DD_TIME_BASIC)) {
      printfQuda("Skipping: QUDA_DOMAIN_DECOMPOSITION = %d does not enable the time-based DD\n",
                 QUDA_DOMAIN_DECOMPOSITION);
      GTEST_SKIP();
    }
  }

  /// @brief The number of active sites of the local lattice, from the reference pattern
  long expected_active_sites(const quda::DDParam &dd, long sites_per_slice)
  {
    const TimeReference ref(dd);

    long expected_active = 0;
    for (int t = 0; t < tdim; t++) {
      // the classification is a function of the global time coordinate: the
      // operator hops over the periodic boundary, so the neighbours are
      // classified in global coordinates too
      if (ref.slice_active(quda::comm_coord(DD_TIME_DIM) * tdim + t)) expected_active += sites_per_slice;
    }
    return expected_active;
  }
};

TEST_F(ProjectionTest, ProjectDD)
{
  // The field is one everywhere, so the projection and the filtered BLAS write
  // can be checked by counting the sites that still hold one: the count is done
  // on a host copy (see count_ones), which does not depend on the parallel
  // layout, and the expectation comes from the reference pattern (see
  // TimeReference).  This is where the device implementation of the time-based
  // DD (projectDD and the BLAS site test) is validated: the checks of dd_test
  // are host code and cannot exercise it.

  // the decompositions to test: the four cases of the region selection (plus
  // even_odd) for every pattern whose active and frozen regions are as wide as
  // the block size, the basic (all slice) variant, and two patterns that do not
  // start at time zero (the offset must be honoured by the device code too)
  std::vector<quda::DDParam> configs;
  for (int T0 : {2, 4, 6}) {
    if (tdim % (2 * (T0 + T0)) == 0) {
      for (DDTimeCase c : {DDTimeCase::even_odd, DDTimeCase::even, DDTimeCase::odd, DDTimeCase::omega0,
                           DDTimeCase::omega1})
        configs.push_back(time_dd_param(T0, T0, c));
      configs.push_back(time_dd_param(T0, T0, DDTimeCase::even_odd, T0 + 1));
      configs.push_back(time_dd_param(T0, T0, DDTimeCase::omega0, T0 + 1));
    }
    if (tdim % (2 * T0) == 0) {
      configs.push_back(time_dd_param(T0, 0, DDTimeCase::all));
    }
  }
  ASSERT_FALSE(configs.empty()) << "no valid time block size for a time extent of " << tdim;

  for (bool full : {true, false}) {
    quda::ColorSpinorParam cs_param;
    cs_param.nColor = 3;
    cs_param.nSpin = 4;
    cs_param.nDim = 4;
    cs_param.x[0] = xdim;
    cs_param.x[1] = ydim;
    cs_param.x[2] = zdim;
    cs_param.x[3] = tdim;
    cs_param.siteSubset = full ? QUDA_FULL_SITE_SUBSET : QUDA_PARITY_SITE_SUBSET;
    if (!full) {
      ASSERT_EQ(xdim % 2, 0) << "a parity field needs an even x extent";
      cs_param.x[0] /= 2;
    }
    cs_param.siteOrder = QUDA_EVEN_ODD_SITE_ORDER;
    cs_param.fieldOrder = QUDA_SPACE_SPIN_COLOR_FIELD_ORDER;
    cs_param.gammaBasis = QUDA_DEGRAND_ROSSI_GAMMA_BASIS;
    cs_param.pc_type = QUDA_4D_PC;
    // force_native = true: the device fields use the native field order (as the
    // fields the interface creates do)
    cs_param.setPrecision(QUDA_DOUBLE_PRECISION, QUDA_DOUBLE_PRECISION, true);
    cs_param.location = QUDA_CUDA_FIELD_LOCATION;
    cs_param.create = QUDA_NULL_FIELD_CREATE;

    // the sites of one time slice of the local lattice: a single-parity field
    // holds the sites of one parity, i.e. half of the sites of a slice
    const long sites_per_slice
      = full ? static_cast<long>(xdim) * ydim * zdim : static_cast<long>(xdim / 2) * ydim * zdim;
    const long local_sites = sites_per_slice * tdim;

    // the source, filled with ones on the host (in field order, which does not
    // matter since every component is set to one): a host field keeps the
    // standard CPU layout, whatever the layout of the device field is
    quda::ColorSpinorParam host_param(cs_param);
    host_param.location = QUDA_CPU_FIELD_LOCATION;
    host_param.fieldOrder = QUDA_SPACE_SPIN_COLOR_FIELD_ORDER;
    host_param.setPrecision(QUDA_DOUBLE_PRECISION, QUDA_INVALID_PRECISION, false);
    host_param.create = QUDA_ZERO_FIELD_CREATE;
    quda::ColorSpinorField ones_host(host_param);
    auto *host_data = static_cast<double *>(ones_host.data());
    for (size_t i = 0; i < ones_host.Bytes() / sizeof(double); i++) host_data[i] = 1.0;

    quda::ColorSpinorField ones(cs_param);
    ones.copy(ones_host);
    EXPECT_EQ(count_ones(ones, local_sites), local_sites) << "control: the source field must be one everywhere";

    for (const auto &dd : configs) {
      const long expected_active = expected_active_sites(dd, sites_per_slice);
      if (dd.type == QUDA_DD_TIME_EVEN_ODD)
        EXPECT_LT(expected_active, local_sites) << "the decomposition must leave some sites inactive";

      // projectDD must zero exactly the sites the reference calls inactive
      quda::ColorSpinorField projected(cs_param);
      projected.copy(ones);
      projected.DD(dd);
      projected.projectDD();
      projected.DD(quda::DD::reset);
      EXPECT_EQ(count_ones(projected, local_sites), expected_active) << "projectDD zeroed the wrong sites";

      // a kernel-based BLAS write is filtered by the same site test: rescaled by
      // a factor of one, a field of ones (whose inactive sites have not been
      // zeroed yet) must come out of the BLAS with the inactive sites zeroed and
      // the active ones untouched.  Note that a plain field copy is not
      // filtered: only the BLAS kernels apply the site test.
      quda::ColorSpinorField filtered(cs_param);
      filtered.copy(ones); // ones everywhere, including the inactive sites
      filtered.DD(dd);
      quda::blas::ax(1.0, filtered);
      filtered.DD(quda::DD::reset);
      EXPECT_EQ(count_ones(filtered, local_sites), expected_active) << "the filtered BLAS write zeroed the wrong sites";

      // ... and both must project onto the same domain.  xmyNorm computes
      // y -= x, i.e. it destroys its second argument, so the comparison is made
      // on a copy and `projected` is left untouched for the checks below
      quda::ColorSpinorField difference(cs_param);
      difference.copy(projected);
      EXPECT_EQ(double(quda::blas::xmyNorm(filtered, difference)), 0.0)
        << "projectDD and the BLAS write path disagree on the active domain";

      // projectDD is a projector: applying it to its own result must not change
      // the field
      projected.DD(dd);
      projected.projectDD();
      projected.DD(quda::DD::reset);
      EXPECT_EQ(count_ones(projected, local_sites), expected_active) << "projectDD is not idempotent";

      // the DD flag must not change a reduction: the inactive sites hold zero,
      // i.e. no reduction kernel needs to be DD aware
      projected.DD(dd);
      const double norm_dd = double(quda::blas::norm2(projected));
      projected.DD(quda::DD::reset);
      const double norm_no_dd = double(quda::blas::norm2(projected));
      EXPECT_NEAR(norm_dd, norm_no_dd, 1e-12 * norm_no_dd) << "the norm of a decomposed field must not change";
    }
  }
}

namespace
{

  /// @brief Hand the global coordinates of every local site of @a field to @a
  /// visit, with the checkerboard mapping of the host projector
  /// (tests/utils/dd_utils.cpp::
  /// project_dd_sites, see getCoordsCB): the sites of a full field are the ones of
  /// the two parities one after the other and a single-parity field holds the sites
  /// of a single parity, with the colour parity the field suggests
  /// (ColorSpinorField::SuggestedParity).  The device projector classifies its
  /// sites in global coordinates as well, so the reference below visits exactly the
  /// sites the device projector and the projector kernel agree on.
  template <typename Visitor> void for_each_local_site(const quda::ColorSpinorField &field, Visitor &&visit)
  {
    const bool full = field.SiteSubset() == QUDA_FULL_SITE_SUBSET;
    const size_t volume_cb = field.VolumeCB();
    const size_t sites = full ? 2 * volume_cb : volume_cb;
    const int field_parity = field.SuggestedParity() == QUDA_ODD_PARITY ? 1 : 0;

    int X[QUDA_MAX_DIM];
    for (int d = 0; d < QUDA_MAX_DIM; d++) X[d] = field.full_dim(d);

    for (size_t s = 0; s < sites; s++) {
      const int parity = full ? (s >= volume_cb ? 1 : 0) : field_parity;
      const int x_cb = full ? static_cast<int>(s - parity * volume_cb) : static_cast<int>(s);

      int x[QUDA_MAX_DIM] = {};
      getCoordsCB(x, x_cb, X, X[0] / 2, parity); // the tests' own host copy of the checkerboard mapping

      SiteCoord coord;
      for (int d = 0; d < QUDA_MAX_DIM; d++) coord.gx[d] = quda::comm_coord(d) * X[d] + x[d];
      visit(coord);
    }
  }

  /// @brief The number of local sites of @a field whose block carries one of the
  /// regions of @a active, with the labels taken from the reference of the
  /// documented pattern (BlockMaskReference) rather than from the mask: this is the
  /// expectation of a projection, independent of the site test the device code
  /// evaluates (which the site-test check above validates on its own)
  /// @param[in] field A field of the layout of the test fields (it is only read for
  /// its geometry)
  /// @param[in] dd The block-mask decomposition
  /// @param[in] ref The reference of the pattern the mask was built from
  /// @param[in] active The regions the projection keeps
  long reference_active_sites(const quda::ColorSpinorField &field, const quda::DDParam &dd,
                             const BlockMaskReference &ref, const DDRegionSet &active)
  {
    long expected = 0;
    for_each_local_site(field, [&](const SiteCoord &coord) {
      int block_dim[QUDA_MAX_DIM];
      for (int d = 0; d < QUDA_MAX_DIM; d++) block_dim[d] = dd.block_dim[d];
      int block[QUDA_MAX_DIM];
      site_block(coord.gx, block_dim, block);
      if (active.contains(static_cast<int>(ref.label(block)))) expected++;
    });
    return expected;
  }

  /// @brief The number of sites where the device field @a a and the host field
  /// @a b differ, comparing the raw data of a site (a field of ones projected by
  /// the device and by the host projector is compared with this)
  /// @param[in] a The device field (it is copied to a host field of the layout of
  /// @a b, see count_ones)
  /// @param[in] b The host field
  /// @param[in] sites Number of sites of the fields
  /// @return The number of sites holding different data, or -1 if the host copy
  /// does not have the expected size
  long count_site_mismatches(const quda::ColorSpinorField &a, const quda::ColorSpinorField &b, long sites)
  {
    quda::ColorSpinorParam host_param(a);
    host_param.location = QUDA_CPU_FIELD_LOCATION;
    host_param.setPrecision(QUDA_DOUBLE_PRECISION, QUDA_INVALID_PRECISION, false);
    host_param.fieldOrder = QUDA_SPACE_SPIN_COLOR_FIELD_ORDER;
    host_param.create = QUDA_ZERO_FIELD_CREATE;

    quda::ColorSpinorField host(host_param);
    host.copy(a);

    if (host.Bytes() != b.Bytes()) {
      printfQuda("count_site_mismatches: the fields have different sizes (%lu and %lu)\n", host.Bytes(), b.Bytes());
      return -1;
    }

    const auto *data = static_cast<const double *>(host.data());
    const auto *ref = static_cast<const double *>(b.data());
    long mismatches = 0;
    for (long s = 0; s < sites; s++) {
      for (size_t c = 0; c < spinor_site_size; c++) {
        if (data[s * spinor_site_size + c] != ref[s * spinor_site_size + c]) {
          mismatches++;
          break;
        }
      }
    }
    return mismatches;
  }

} // namespace

/**
   @brief The projection checks of the 4D block mask: they project a device field
   and compare the result with the production host projector
   (tests/utils/dd_utils.cpp::projectDDHost), which is the projector the --verify
   check of the test drivers uses as well.  They need a GPU and a build that
   instantiates the block mask (bit 2 of QUDA_DOMAIN_DECOMPOSITION).
*/
class BlockMaskProjectionTest : public ::testing::Test
{
protected:
  void SetUp() override
  {
    if (!quda::is_enabled(QUDA_DOUBLE_PRECISION)) {
      printfQuda("Skipping: double precision is not enabled\n");
      GTEST_SKIP();
    }
    if (!quda::is_enabled(QUDA_DD_BLOCK_MASK)) {
      printfQuda("Skipping: QUDA_DOMAIN_DECOMPOSITION = %d does not enable the 4D block mask\n",
                 QUDA_DOMAIN_DECOMPOSITION);
      GTEST_SKIP();
    }
  }
};

TEST_F(BlockMaskProjectionTest, BlockMaskProjectDD)
{
  // The field is one everywhere, so a projection can be checked by counting the
  // sites that still hold one (see count_ones, which reads a host copy and is
  // therefore independent of the parallel layout), and the expectation comes from
  // the reference classification of the documented pattern (BlockMaskReference and
  // reference_active_sites), not from the site test of the mask.  The device
  // projector (projectDD) and the filtered BLAS write (blas::ax) have to zero
  // exactly those sites, agree with each other, and produce the field the
  // production host projector (projectDDHost) produces, which is the reference the
  // --verify check of the test drivers uses.

  int gDim[QUDA_MAX_DIM];
  block_mask_lattice(gDim);

  // the patterns: the two-region parity pattern and the level-1 pattern with a
  // frozen block per period (three regions)
  std::vector<DDRegionPattern> patterns;
  {
    DDRegionPattern p;
    for (int d = 0; d < dd_mask_dim; d++) {
      p.gDim[d] = gDim[d];
      p.block_dim[d] = block_size_for_period(gDim[d], 2);
    }
    patterns.push_back(p);
  }
  {
    DDRegionPattern p;
    for (int d = 0; d < dd_mask_dim; d++) {
      p.gDim[d] = gDim[d];
      p.block_dim[d] = block_size_for_period(gDim[d], 4);
    }
    p.l_active = 1;
    p.l_frozen = 1;
    patterns.push_back(p);
  }

  for (bool full : {true, false}) {
    quda::ColorSpinorParam cs_param;
    cs_param.nColor = 3;
    cs_param.nSpin = 4;
    cs_param.nDim = 4;
    cs_param.x[0] = xdim;
    cs_param.x[1] = ydim;
    cs_param.x[2] = zdim;
    cs_param.x[3] = tdim;
    cs_param.siteSubset = full ? QUDA_FULL_SITE_SUBSET : QUDA_PARITY_SITE_SUBSET;
    if (!full) {
      ASSERT_EQ(xdim % 2, 0) << "a parity field needs an even x extent";
      cs_param.x[0] /= 2;
    }
    cs_param.siteOrder = QUDA_EVEN_ODD_SITE_ORDER;
    cs_param.fieldOrder = QUDA_SPACE_SPIN_COLOR_FIELD_ORDER;
    cs_param.gammaBasis = QUDA_DEGRAND_ROSSI_GAMMA_BASIS;
    cs_param.pc_type = QUDA_4D_PC;
    cs_param.setPrecision(QUDA_DOUBLE_PRECISION, QUDA_DOUBLE_PRECISION, true);
    cs_param.location = QUDA_CUDA_FIELD_LOCATION;
    cs_param.create = QUDA_NULL_FIELD_CREATE;

    // the sites of the local lattice: a single-parity field holds the sites of one
    // parity, i.e. half of the sites of a slice
    const long sites_per_slice
      = full ? static_cast<long>(xdim) * ydim * zdim : static_cast<long>(xdim / 2) * ydim * zdim;
    const long local_sites = sites_per_slice * tdim;

    // the source, filled with ones on the host (the host field keeps the standard
    // CPU layout, whatever the layout of the device field is)
    quda::ColorSpinorParam host_param(cs_param);
    host_param.location = QUDA_CPU_FIELD_LOCATION;
    host_param.fieldOrder = QUDA_SPACE_SPIN_COLOR_FIELD_ORDER;
    host_param.setPrecision(QUDA_DOUBLE_PRECISION, QUDA_INVALID_PRECISION, false);
    host_param.create = QUDA_ZERO_FIELD_CREATE;
    quda::ColorSpinorField ones_host(host_param);
    auto *host_data = static_cast<double *>(ones_host.data());
    for (size_t i = 0; i < ones_host.Bytes() / sizeof(double); i++) host_data[i] = 1.0;

    quda::ColorSpinorField ones(cs_param);
    ones.copy(ones_host);
    EXPECT_EQ(count_ones(ones, local_sites), local_sites) << "control: the source field must be one everywhere";

    for (const DDRegionPattern &p : patterns) {
      const quda::DDMask mask = quda::build_dd_block_mask(p);
      const BlockMaskReference ref(p);

      for (int region = 0; region < mask.region_count(); region++) {
        // the block-local piece of the region (D_RR of §3.6): it writes the region
        // and keeps the hops inside it
        DDParam dd;
        dd.type = QUDA_DD_BLOCK_MASK;
        for (int d = 0; d < QUDA_MAX_DIM; d++) dd.block_dim[d] = p.block_dim[d];
        dd.mask = mask;
        dd.region_in = DDRegionSet::of(region);
        dd.region_out = DDRegionSet::of(region);
        dd.hop = DDHopRule::within_region;

        const std::string what = std::string(full ? "full" : "parity") + " field, region " + std::to_string(region)
          + " (K = " + std::to_string(mask.region_count()) + ")";

        // the validation of the decomposition: a block mask carries the labels of
        // its coarse grid, so a decomposition without them (or with a block size the
        // mask does not describe) is rejected on the host before an operator runs
        EXPECT_TRUE(dd.check(ones)) << what << ": the decomposition of its own pattern must pass the check";
        DDParam no_labels = dd;
        no_labels.mask = quda::DDMask();
        EXPECT_FALSE(no_labels.check(ones)) << what << ": a block mask without a label array has to be rejected";
        DDParam wrong_block = dd;
        wrong_block.block_dim[0] = 2 * dd.block_dim[0] + 1;
        EXPECT_FALSE(wrong_block.check(ones)) << what << ": a block size the mask does not describe is rejected";
        DDParam bad_region = dd;
        bad_region.region_out = DDRegionSet::of(mask.region_count());
        EXPECT_FALSE(bad_region.check(ones)) << what << ": a region beyond K has to be rejected";

        // the expectation: the sites whose block carries the region, classified
        // with the labels of the documented pattern
        const long expected = reference_active_sites(ones, dd, ref, dd.region_out);
        EXPECT_GT(expected, 0) << what << ": the region must hold some sites of the local lattice";
        EXPECT_LT(expected, local_sites) << what << ": the region must leave some sites inactive (K > 1)";

        // projectDD must zero exactly the sites of the other regions
        quda::ColorSpinorField projected(cs_param);
        projected.copy(ones);
        projected.DD(dd);
        projected.projectDD();
        projected.DD(quda::DD::reset);
        EXPECT_EQ(count_ones(projected, local_sites), expected) << what << ": projectDD zeroed the wrong sites";

        // a kernel-based BLAS write is filtered by the same site test: rescaled by
        // a factor of one, a field of ones (whose inactive sites have not been
        // zeroed yet) must come out of the BLAS with the inactive sites zeroed and
        // the active ones untouched.  The count is per site, and a work item of the
        // BLAS covers one vector of a single site at a time — the site index has to
        // be recovered from the index of the work item (see BlasDDArg) — so a write
        // that filters the complexes of a site inconsistently is caught here too.
        quda::ColorSpinorField filtered(cs_param);
        filtered.copy(ones); // ones everywhere, including the inactive sites
        filtered.DD(dd);
        quda::blas::ax(1.0, filtered);
        filtered.DD(quda::DD::reset);

        EXPECT_EQ(count_ones(filtered, local_sites), expected) << what << ": the filtered BLAS write zeroed wrongly";

        // the same write on a host field runs the CPU kernels, which read the AoS
        // order: there the complexes of a site are contiguous (and not the sites of
        // a vector), so the site index is recovered from the index of the work item
        // differently (see BlasDDArg).  The count is per site as above, so this
        // checks the recovery on the other storage order as well.
        quda::ColorSpinorField host_filtered(host_param);
        host_filtered.copy(ones); // device -> host
        host_filtered.DD(dd);
        quda::blas::ax(1.0, host_filtered);
        host_filtered.DD(quda::DD::reset);
        EXPECT_EQ(count_ones(host_filtered, local_sites), expected)
          << what << ": the filtered host BLAS write zeroed wrongly";

        // ... and both must project onto the same domain (xmyNorm destroys its
        // second argument, so the comparison is made on a copy)
        quda::ColorSpinorField difference(cs_param);
        difference.copy(projected);
        EXPECT_EQ(double(quda::blas::xmyNorm(filtered, difference)), 0.0)
          << what << ": projectDD and the BLAS write path disagree on the active domain";

        // the host projector has to zero the same sites as the device projector:
        // its classification is the one the host reference of a decomposed solve
        // uses, so the two must produce the same field
        quda::ColorSpinorField host_projected(host_param);
        host_projected.copy(ones); // device -> host, as count_ones does it
        projectDDHost(host_projected, dd);
        EXPECT_EQ(count_site_mismatches(projected, host_projected, local_sites), 0)
          << what << ": the device projector and the host projector disagree on the active domain";

        // projectDD is a projector: applying it to its own result must not change
        // the field
        projected.DD(dd);
        projected.projectDD();
        projected.DD(quda::DD::reset);
        EXPECT_EQ(count_ones(projected, local_sites), expected) << what << ": projectDD is not idempotent";

        // the DD flag must not change a reduction: the inactive sites hold zero,
        // i.e. no reduction kernel needs to be DD aware
        projected.DD(dd);
        const double norm_dd = double(quda::blas::norm2(projected));
        projected.DD(quda::DD::reset);
        const double norm_no_dd = double(quda::blas::norm2(projected));
        EXPECT_NEAR(norm_dd, norm_no_dd, 1e-12 * norm_no_dd) << what << ": the norm of a decomposed field changed";
      }
    }
  }
}

namespace
{

  /// The bound of the operator check below: the device and the host reference
  /// evaluate the same linear operator in double precision, so they differ only in
  /// the order of the sums and in the fused multiply-adds, i.e. by a relative
  /// deviation of the order of 1e-14.  A hop that one of them drops while the other
  /// keeps it changes the result by the order of the source, which this bound
  /// catches with a wide margin.
  constexpr double dslash_deviation_bound = 1e-10;

  /**
     @brief The host field the host reference of the Wilson dslash (wil_dslash, see
     tests/host_reference/wilson_dslash_reference.cpp) reads and writes: the parity
     layout, the site order and the gamma basis of the reference, i.e. the layout
     the Dslash test builds its host fields with (dslash_test_utils.h).  A copy
     between a device field and this host field converts the layout and the gamma
     basis, so the same physical spinor reaches the kernel and the reference.

     @param[in] device The device field the reference is compared with
     @return The parameters of the matching host field
  */
  quda::ColorSpinorParam reference_host_param(const quda::ColorSpinorField &device)
  {
    quda::ColorSpinorParam host(device);
    host.location = QUDA_CPU_FIELD_LOCATION;
    host.fieldOrder = QUDA_SPACE_SPIN_COLOR_FIELD_ORDER;
    host.siteOrder = QUDA_EVEN_ODD_SITE_ORDER;
    host.gammaBasis = QUDA_DEGRAND_ROSSI_GAMMA_BASIS;
    host.setPrecision(QUDA_DOUBLE_PRECISION, QUDA_INVALID_PRECISION, false);
    host.create = QUDA_ZERO_FIELD_CREATE;
    // the decomposition is a property of the operation, not of the field data: it
    // is attached to the device fields explicitly (and the host projector takes it
    // as an argument), so the host fields carry none
    host.dd = quda::DDParam();
    return host;
  }

  /**
     @brief The number of sites of @a a that hold a nonzero component: the dslash
     writes the sites of the regions of its piece and leaves the others as they are,
     and the test zeroes the output field before the apply, so the count is the
     number of sites the operator touched.  The count is made on a host copy, as
     count_ones does, which does not depend on the parallel layout.

     @param[in] a The field (of a device or a host location)
     @param[in] sites Number of sites of the field (of the local lattice)
     @return The number of sites holding a nonzero component, or -1 if the host copy
     does not have the expected size
  */
  long count_nonzero_sites(const quda::ColorSpinorField &a, long sites)
  {
    quda::ColorSpinorParam host_param(a);
    host_param.location = QUDA_CPU_FIELD_LOCATION;
    host_param.setPrecision(QUDA_DOUBLE_PRECISION, QUDA_INVALID_PRECISION, false);
    host_param.fieldOrder = QUDA_SPACE_SPIN_COLOR_FIELD_ORDER;
    host_param.create = QUDA_ZERO_FIELD_CREATE;

    quda::ColorSpinorField host(host_param);
    host.copy(a);

    if (host.Bytes() != static_cast<size_t>(sites) * spinor_site_size * sizeof(double)) {
      printfQuda("count_nonzero_sites: unexpected host field size %lu (expected %lu for %ld sites)\n", host.Bytes(),
                 static_cast<size_t>(sites) * spinor_site_size * sizeof(double), sites);
      return -1;
    }

    const auto *data = static_cast<const double *>(host.data());
    long nonzero = 0;
    for (long s = 0; s < sites; s++) {
      for (size_t c = 0; c < spinor_site_size; c++) {
        if (data[s * spinor_site_size + c] != 0.0) {
          nonzero++;
          break;
        }
      }
    }
    return nonzero;
  }

  /**
     @brief The largest deviation of the device field @a a from the host reference
     @a b, relative to the largest component of the reference.

     @param[in] a The device field (copied to a host field of the layout and the
     gamma basis of @a b, see reference_host_param)
     @param[in] b The host field the deviation is measured against
     @param[in] sites Number of sites of the fields
     @return The relative deviation, or -1 if the host copy does not have the
     expected size
  */
  double max_relative_deviation(const quda::ColorSpinorField &a, const quda::ColorSpinorField &b, long sites)
  {
    quda::ColorSpinorParam host_param(b);
    host_param.location = QUDA_CPU_FIELD_LOCATION;
    host_param.setPrecision(QUDA_DOUBLE_PRECISION, QUDA_INVALID_PRECISION, false);
    host_param.fieldOrder = QUDA_SPACE_SPIN_COLOR_FIELD_ORDER;
    host_param.create = QUDA_ZERO_FIELD_CREATE;

    quda::ColorSpinorField host(host_param);
    host.copy(a);

    if (host.Bytes() != b.Bytes() || b.Bytes() != static_cast<size_t>(sites) * spinor_site_size * sizeof(double)) {
      printfQuda("max_relative_deviation: unexpected field sizes %lu, %lu (expected %lu for %ld sites)\n", host.Bytes(),
                 b.Bytes(), static_cast<size_t>(sites) * spinor_site_size * sizeof(double), sites);
      return -1.0;
    }

    const auto *data = static_cast<const double *>(host.data());
    const auto *ref = static_cast<const double *>(b.data());
    double deviation = 0.0, scale = 0.0;
    for (size_t i = 0; i < sites * spinor_site_size; i++) {
      deviation = std::max(deviation, std::fabs(data[i] - ref[i]));
      scale = std::max(scale, std::fabs(ref[i]));
    }
    return scale > 0.0 ? deviation / scale : deviation;
  }

  /**
     @brief Add the host field @a b to the host field @a a, component by component:
     the reference of a piece that sums the operators of several regions forms the
     sum of the fields of its terms (both are host fields of the layout of the
     reference, see reference_host_param, i.e. of the same site size).

     @param[in,out] a The field to accumulate into
     @param[in] b The field to add
     @param[in] sites Number of sites of the fields
  */
  void accumulate_host(quda::ColorSpinorField &a, const quda::ColorSpinorField &b, long sites)
  {
    auto *data = static_cast<double *>(a.data());
    const auto *add = static_cast<const double *>(b.data());
    if (a.Bytes() != b.Bytes() || b.Bytes() < static_cast<size_t>(sites) * spinor_site_size * sizeof(double)) {
      printfQuda("accumulate_host: unexpected field sizes %lu, %lu (expected at least %lu for %ld sites)\n", a.Bytes(),
                 b.Bytes(), static_cast<size_t>(sites) * spinor_site_size * sizeof(double), sites);
      return;
    }
    for (size_t i = 0; i < static_cast<size_t>(sites) * spinor_site_size; i++) data[i] += add[i];
  }

} // namespace

/**
   @brief The operator check of the 4D block mask: a Wilson dslash whose input and
   output fields carry a decomposition of the mask has to reproduce the host
   reference

     P_out D P_in x

   where P_in and P_out are the projections onto the regions the piece reads and
   writes.  The input is nonzero on the whole lattice, so the check covers the
   dropping of the hops that leave the region as well: a hop the operator keeps
   while the reference drops it (or the other way round) shows up as a deviation of
   the order of the source.  The piece with the hop rule DDHopRule::all is the
   control: the undecomposed operator has to reproduce the reference of the full
   (unprojected) operator.

   The checks need a GPU, the block mask to be compiled in
   (QUDA_DOMAIN_DECOMPOSITION & 4), a Wilson --dslash-type and a gauge field, which
   they construct themselves (as dd_invert_test does for its solves, which need one
   as well).
*/
class BlockMaskOperatorTest : public ::testing::Test
{
protected:
  /// the parameters of the gauge field and of the operator the check runs with
  QudaGaugeParam gauge_param;
  QudaInvertParam inv_param;
  /// the host gauge field and its per-direction pointers (as hostGauge in the
  /// other drivers)
  std::vector<char> gauge_host;
  std::array<void *, 4> gauge;
  /// the operator and whether the interface has a gauge field loaded
  quda::Dirac *dirac = nullptr;
  bool gauge_loaded = false;

  void SetUp() override
  {
    if (!quda::is_enabled(QUDA_DOUBLE_PRECISION)) {
      printfQuda("Skipping: the check is run in double precision\n");
      GTEST_SKIP();
    }
    if (!quda::is_enabled(QUDA_DD_BLOCK_MASK)) {
      printfQuda("Skipping: QUDA_DOMAIN_DECOMPOSITION = %d does not enable the 4D block mask\n",
                 QUDA_DOMAIN_DECOMPOSITION);
      GTEST_SKIP();
    }
    // the host reference is the Wilson one (wil_dslash of
    // tests/host_reference/wilson_dslash_reference.cpp)
    if (dslash_type != QUDA_WILSON_DSLASH) {
      printfQuda("Skipping: the host reference of the check is the Wilson dslash and --dslash-type is %d\n",
                 static_cast<int>(dslash_type));
      GTEST_SKIP();
    }
    // the check builds its own gauge field: constructHostGaugeField reads a field
    // from a file through the command line, which this fixture does not keep
    if (!latfile.empty()) {
      printfQuda("Skipping: the check builds its own gauge field and cannot load %s\n", latfile.c_str());
      GTEST_SKIP();
    }
    // the fields of the check are parity fields in checkerboard coordinates, which
    // need an even x extent
    if (xdim % 2 != 0) {
      printfQuda("Skipping: a parity field needs an even x extent, --dim asks for %d\n", xdim);
      GTEST_SKIP();
    }

    // the gauge field of the device: the operator needs one (the Dirac that
    // setDiracParam builds takes the field the interface has loaded)
    gauge_param = newQudaGaugeParam();
    setWilsonGaugeParam(gauge_param);
    gauge_param.cpu_prec = QUDA_DOUBLE_PRECISION;
    gauge_param.cuda_prec = QUDA_DOUBLE_PRECISION;
    gauge_param.cuda_prec_sloppy = QUDA_DOUBLE_PRECISION;
    gauge_param.cuda_prec_precondition = QUDA_DOUBLE_PRECISION;
    gauge_param.cuda_prec_eigensolver = QUDA_DOUBLE_PRECISION;
    gauge_param.cuda_prec_refinement_sloppy = QUDA_DOUBLE_PRECISION;
    gauge_param.struct_size = sizeof(gauge_param);

    gauge_host.resize(4 * V * gauge_site_size * host_gauge_data_type_size);
    for (int i = 0; i < 4; i++) gauge[i] = gauge_host.data() + i * V * gauge_site_size * host_gauge_data_type_size;
    constructHostGaugeField(gauge.data(), gauge_param, 0, nullptr);
    loadGaugeQuda(gauge.data(), &gauge_param);
    gauge_loaded = true;

    // the operator: the Wilson dslash on the parity fields of the check
    inv_param = newQudaInvertParam();
    setInvertParam(inv_param); // the parameters of the command line (kappa, ...)
    inv_param.dslash_type = QUDA_WILSON_DSLASH;
    inv_param.solution_type = QUDA_MATPC_SOLUTION; // the dslash acts on parity fields
    inv_param.solve_type = QUDA_DIRECT_PC_SOLVE;
    inv_param.matpc_type = QUDA_MATPC_EVEN_EVEN;
    inv_param.dagger = QUDA_DAG_NO;
    inv_param.gamma_basis = QUDA_DEGRAND_ROSSI_GAMMA_BASIS; // the basis of the host reference
    inv_param.cpu_prec = QUDA_DOUBLE_PRECISION;
    inv_param.cuda_prec = QUDA_DOUBLE_PRECISION;
    inv_param.cuda_prec_sloppy = QUDA_DOUBLE_PRECISION;
    inv_param.cuda_prec_precondition = QUDA_DOUBLE_PRECISION;
    inv_param.cuda_prec_eigensolver = QUDA_DOUBLE_PRECISION;
    inv_param.cuda_prec_refinement_sloppy = QUDA_DOUBLE_PRECISION;
    inv_param.struct_size = sizeof(inv_param);

    quda::DiracParam dirac_param;
    quda::setDiracParam(dirac_param, &inv_param, /*pc=*/true);
    dirac = quda::Dirac::create(dirac_param);
  }

  void TearDown() override
  {
    // the Dirac holds the gauge field the interface has loaded (see setDiracParam),
    // so it goes first
    if (dirac) {
      delete dirac;
      dirac = nullptr;
    }
    if (gauge_loaded) {
      freeGaugeQuda();
      gauge_loaded = false;
    }
  }
};

TEST_F(BlockMaskOperatorTest, BlockMaskDslash)
{
  int gDim[QUDA_MAX_DIM];
  block_mask_lattice(gDim);

  // the pattern: the two-region pattern of the coarsest grid, which cuts every
  // direction, so that the hops of all four directions are exercised by the check
  // (the pattern the site-test check above uses as well)
  DDRegionPattern pattern;
  for (int d = 0; d < dd_mask_dim; d++) {
    pattern.gDim[d] = gDim[d];
    pattern.block_dim[d] = block_size_for_period(gDim[d], 2);
  }
  const quda::DDMask mask = quda::build_dd_block_mask(pattern);
  const int regions = mask.region_count();
  ASSERT_GE(regions, 2) << "the pattern must have at least two regions";
  const BlockMaskReference ref_pattern(pattern);

  // The fields are single-parity fields, as the fields of a preconditioned dslash
  // are, and the parity argument below selects the parity of the plane the dslash
  // computes, so the input field holds the other plane.  A field is created with
  // the plane it suggests (ColorSpinorField::SuggestedParity), which is the plane
  // the host projector of the decomposition classifies its sites as (see
  // tests/utils/dd_utils.cpp).  The layout is the one of the Dslash test
  // (dslash_test_utils.h): the host fields keep the parity layout and the gamma
  // basis the host reference works on, and the device fields are created from the
  // host fields in the native (UKQCD) basis, the basis the Dirac requires.
  const QudaParity parity = QUDA_EVEN_PARITY;
  const QudaParity input_plane = parity == QUDA_EVEN_PARITY ? QUDA_ODD_PARITY : QUDA_EVEN_PARITY;

  auto host_field_param = [&](QudaParity plane) {
    quda::ColorSpinorParam p;
    p.nColor = 3;
    p.nSpin = 4;
    p.nDim = 4;
    p.x[0] = xdim / 2; // the checkerboarded extent of a parity field
    p.x[1] = ydim;
    p.x[2] = zdim;
    p.x[3] = tdim;
    p.siteSubset = QUDA_PARITY_SITE_SUBSET;
    p.siteOrder = QUDA_EVEN_ODD_SITE_ORDER;
    p.fieldOrder = QUDA_SPACE_SPIN_COLOR_FIELD_ORDER;
    p.gammaBasis = QUDA_DEGRAND_ROSSI_GAMMA_BASIS;
    p.pc_type = QUDA_4D_PC;
    p.suggested_parity = plane;
    p.setPrecision(QUDA_DOUBLE_PRECISION, QUDA_INVALID_PRECISION, false);
    p.location = QUDA_CPU_FIELD_LOCATION;
    p.create = QUDA_ZERO_FIELD_CREATE;
    return p;
  };

  // the device field of a host field: the same geometry and parity in the native
  // basis (as the fields the interface creates from a host field)
  auto device_field_param = [&](const quda::ColorSpinorField &host) {
    quda::ColorSpinorParam p(host);
    p.location = QUDA_CUDA_FIELD_LOCATION;
    p.gammaBasis = QUDA_UKQCD_GAMMA_BASIS;
    p.setPrecision(QUDA_DOUBLE_PRECISION, QUDA_DOUBLE_PRECISION, true);
    return p;
  };

  quda::ColorSpinorField in_host(host_field_param(input_plane));
  quda::ColorSpinorField ref_host(host_field_param(parity));
  in_host.Source(QUDA_RANDOM_SOURCE); // nonzero everywhere: see the check below
  const long sites = in_host.Volume(); // the sites of one parity plane

  quda::ColorSpinorField in_dev(device_field_param(in_host));
  quda::ColorSpinorField out_dev(device_field_param(ref_host));
  in_dev.copy(in_host);

  // the pieces to check: the block-local piece of every region (D_RR of §3.6), the
  // two-region domain (V_Omega_e = e u f, which reaches over the frozen region),
  // the one-sided hops between two regions (D_XY), the projector (which must write
  // nothing) and the full operator (the control, which has to reproduce the
  // undecomposed reference)
  std::vector<BlockMaskPiece> pieces;
  for (int r = 0; r < regions; r++)
    pieces.push_back({DDHopRule::within_region, DDRegionSet::of(r), DDRegionSet::of(r), "block-local"});
  if (regions >= 2) {
    DDRegionSet both = DDRegionSet::of(0);
    both.insert(1);
    pieces.push_back({DDHopRule::within_region, both, both, "two-region domain"});
    pieces.push_back({DDHopRule::in_to_out, DDRegionSet::of(0), DDRegionSet::of(1), "one-sided hop"});
    pieces.push_back({DDHopRule::in_to_out, DDRegionSet::of(1), DDRegionSet::of(0), "one-sided hop"});
  }
  if (regions >= 3) {
    DDRegionSet omega = DDRegionSet::of(0);
    omega.insert(2);
    pieces.push_back({DDHopRule::within_region, omega, omega, "omega domain"});
    pieces.push_back({DDHopRule::in_to_out, DDRegionSet::of(2), DDRegionSet::of(0), "one-sided hop"});
  }
  pieces.push_back({DDHopRule::none, DDRegionSet::of(0), DDRegionSet::of(0), "projector"});
  pieces.push_back({DDHopRule::all, DDRegionSet(), DDRegionSet(), "full operator"});

  for (const BlockMaskPiece &piece : pieces) {
    DDParam dd;
    dd.type = QUDA_DD_BLOCK_MASK;
    for (int d = 0; d < QUDA_MAX_DIM; d++) dd.block_dim[d] = pattern.block_dim[d];
    dd.mask = mask;
    dd.region_in = piece.region_in;
    dd.region_out = piece.region_out;
    dd.hop = piece.hop;
    const std::string what = std::string(piece.what) + " (hop " + quda::to_string(piece.hop) + ")";

    // The host reference of the piece, which is the operator its hop rule makes
    // (§3.6):
    //   hop = all          : D (every hop)
    //   hop = none         : 0
    //   hop = in_to_out    : P_out D P_in, since a hop contributes iff it reads in
    //                        region_in and writes in region_out, and the projector
    //                        of the input (whose active domain is region_in) kills
    //                        exactly the hops that start elsewhere
    //   hop = within_region: the sum over the regions R of the piece's set of
    //                        P_R D P_R, since a hop contributes iff both of its ends
    //                        lie in the same region of the set: the input projector
    //                        kills the hops that start outside R and the output
    //                        projector the ones that end outside it, so each region
    //                        of the set contributes on its own (which is what makes
    //                        the operator of a multi-region domain the sum of its
    //                        block operators)
    // The reference uses the production host projector (see
    // tests/utils/dd_utils.cpp), which applies the same decomposition the device
    // fields carry below.  Its input is a copy, since the projector zeroes the
    // sites it is handed.
    quda::ColorSpinorField ref(reference_host_param(ref_host));
    if (piece.hop == DDHopRule::none) {
      // no hop contributes: the reference stays zero
    } else if (piece.hop == DDHopRule::within_region) {
      for (int r = 0; r < regions; r++) {
        if (!piece.region_out.contains(r)) continue;
        DDParam dd_r = dd;
        dd_r.region_in = DDRegionSet::of(r);
        dd_r.region_out = DDRegionSet::of(r);
        quda::ColorSpinorField x_r(reference_host_param(in_host));
        x_r.copy(in_host);
        projectDDHost(x_r, dd_r); // P_R
        quda::ColorSpinorField dslash_r(reference_host_param(ref_host));
        wil_dslash(dslash_r.data(), gauge.data(), x_r.data(), parity, QUDA_DAG_NO, inv_param.cpu_prec, gauge_param);
        projectDDHost(dslash_r, dd_r); // P_R
        accumulate_host(ref, dslash_r, sites);
      }
    } else {
      // all and in_to_out: the input projector is the one of region_in (the
      // projector of a decomposition keeps the regions the fields it is handed
      // write, so the input carries a decomposition whose region_out is region_in),
      // and the plain dslash takes exactly the hops that read there
      DDParam dd_in = dd;
      dd_in.region_out = piece.region_in;
      quda::ColorSpinorField x_host(reference_host_param(in_host));
      x_host.copy(in_host);
      if (piece.hop != DDHopRule::all) projectDDHost(x_host, dd_in); // P_in
      wil_dslash(ref.data(), gauge.data(), x_host.data(), parity, QUDA_DAG_NO, inv_param.cpu_prec, gauge_param);
      if (piece.hop != DDHopRule::all) projectDDHost(ref, dd); // P_out
    }

    // The device: the same decomposition on the input and the output of a dslash of
    // the plane `parity`.  The output is zeroed first, with no decomposition
    // attached, so that the zeroing is not filtered and what the dslash does not
    // write stays zero.
    out_dev.DD(quda::DD::reset);
    out_dev.zero();
    in_dev.DD(dd);
    out_dev.DD(dd);
    dirac->Dslash(out_dev, in_dev, parity);
    in_dev.DD(quda::DD::reset);
    out_dev.DD(quda::DD::reset);

    // The operator has to reproduce the reference: a hop it keeps while the
    // reference drops it (or the other way round) shows up here as a deviation of
    // the order of the source, since the reference is exactly zero on the sites the
    // decomposition keeps out of the piece.
    const double deviation = max_relative_deviation(out_dev, ref, sites);
    EXPECT_GE(deviation, 0.0) << what << ": the fields must have the expected size";
    EXPECT_LT(deviation, dslash_deviation_bound) << what << ": the device dslash and the host reference disagree";

    // ... and it has to write the same sites: the sites the dslash does not write
    // hold zero (the output was zeroed first), so counting the sites that hold data
    // counts the sites the piece writes, which has to be the one of the reference
    const long nonzero_dev = count_nonzero_sites(out_dev, sites);
    const long nonzero_ref = count_nonzero_sites(ref, sites);
    EXPECT_GE(nonzero_dev, 0) << what << ": the device field must have the expected size";
    EXPECT_EQ(nonzero_dev, nonzero_ref) << what << ": the device dslash wrote another set of sites than the host reference";

    // the two ends of the range of pieces: the projector writes nothing, the full
    // operator writes every site of the plane (the source is nonzero everywhere and
    // every site has a hop in every direction), and a piece in between has to leave
    // some sites of the plane empty
    if (piece.hop == DDHopRule::none) {
      EXPECT_EQ(nonzero_ref, 0) << what << ": a projector piece must not write a site";
    } else if (piece.hop == DDHopRule::all) {
      EXPECT_EQ(nonzero_ref, sites) << what << ": the full operator must write every site of the plane";
    } else {
      EXPECT_GT(nonzero_ref, 0) << what << ": the piece must write some sites";
      // ... and unless its regions cover the whole coarse grid (the two-region
      // domain of a two-region pattern) it must leave some sites of the plane empty
      bool covers_all = true;
      for (int r = 0; r < regions; r++) covers_all = covers_all && piece.region_out.contains(r);
      if (!covers_all) EXPECT_LT(nonzero_ref, sites) << what << ": the piece must leave some sites of the plane empty";
    }

    // A block-local piece writes exactly the sites of the region it selects (the
    // reference classification, see reference_active_sites), which is what makes
    // that region the domain of its operator: no hop of the piece reaches out of
    // the region, and every site of the region has a neighbour in its block, since
    // the block covers more than one site in every direction here (this is the
    // "block-local, region 0" piece of the construction above)
    const bool wide_blocks = pattern.block_dim[0] > 1 && pattern.block_dim[1] > 1 && pattern.block_dim[2] > 1
      && pattern.block_dim[3] > 1;
    if (wide_blocks && std::string(piece.what) == "block-local") {
      const long expected = reference_active_sites(ref_host, dd, ref_pattern, dd.region_out);
      EXPECT_EQ(nonzero_ref, expected) << what << ": the reference must write exactly the sites of its region";
    }
  }
}

// ---------------------------------------------------------------------------
// The public interface of the 4D block mask (Phase 3 of the plan,
// doc/DD4D_Schur_complement_plan.md): a QudaDDParam mask request — the label
// array of the coarse grid plus the (region_in, region_out) pair of one piece —
// has to describe the same decomposition as the internal DDParam, and an operator
// the interface drives with it has to act exactly as the internal request does.
// ---------------------------------------------------------------------------

namespace
{

  /// @brief One piece of §3.6 as a QudaDDParam request: the (region_in,
  /// region_out) pair as bitmasks over the regions of the mask (see QudaDDParam)
  /// and whether the hopping between the regions is switched off, together with
  /// the hop rule the internal decomposition of the piece carries
  struct DDMaskRequestPiece {
    unsigned int region_in = 0;
    unsigned int region_out = 0;
    bool no_region_hopping = true;
    DDHopRule hop = DDHopRule::within_region;
    std::string what;
  };

  /// @brief The bit a region has in a QudaDDParam selector: region_in and
  /// region_out are bitmasks over the regions of the mask, so region r is
  /// selected by the bit 1 << r (see QudaDDParam)
  unsigned int region_bit(int region)
  {
    if (region < 0 || region >= quda::DD_MAX_INTERFACE_REGIONS)
      errorQuda("region_bit: the interface names the regions [0, %d), got %d", quda::DD_MAX_INTERFACE_REGIONS, region);
    return 1u << region;
  }

  /// @brief The QudaDDParam request of @a piece: the mask of @a label (borrowed,
  /// the request only names it) and the selectors of the piece
  QudaDDParam dd_mask_request(const DDMaskRequestPiece &piece, const int block_dim[QUDA_MAX_DIM], int regions,
                              const unsigned char *label)
  {
    QudaDDParam request = {};
    request.type = QUDA_DD_BLOCK_MASK;
    for (int d = 0; d < QUDA_MAX_DIM; d++) request.block_dim[d] = block_dim[d];
    request.region_label = const_cast<unsigned char *>(label);
    request.region_count = regions;
    request.region_in = static_cast<int>(piece.region_in);
    request.region_out = static_cast<int>(piece.region_out);
    request.no_region_hopping = piece.no_region_hopping ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
    return request;
  }

} // namespace

/**
   @brief The interface round trip of the 4D block mask (Checkpoint 3 of the plan):
   a QudaDDParam mask request has to describe exactly the internal decomposition of
   the same piece, and a dslash the interface drives with it has to reproduce the
   dslash of the fields that carry the internal decomposition.

   The requests cover the pieces of §3.6: the block-local piece of a region (and of
   a set of regions, which acts on them on its own), the piece whose hopping between
   the regions is kept (P_out D P_in, the one-sided hop included) and the full
   operator, which is the coupled piece of every region (its hop rule degenerates to
   DDHopRule::all, see QudaDDParam::no_region_hopping).

   The check needs a GPU, the block mask to be compiled in and a Wilson dslash with a
   gauge field: the fixture of the operator check above provides them.
*/
TEST_F(BlockMaskOperatorTest, BlockMaskInterfaceRoundTrip)
{
  int gDim[QUDA_MAX_DIM];
  block_mask_lattice(gDim);

  // the coarse pattern of the operator check above: it cuts every direction, so all
  // four hopping directions are exercised
  DDRegionPattern pattern;
  for (int d = 0; d < dd_mask_dim; d++) {
    pattern.gDim[d] = gDim[d];
    pattern.block_dim[d] = block_size_for_period(gDim[d], 2);
  }
  const quda::DDMask mask = quda::build_dd_block_mask(pattern);
  const int regions = mask.region_count();
  ASSERT_GE(regions, 2) << "the pattern must have at least two regions";
  ASSERT_LE(regions, quda::DD_MAX_INTERFACE_REGIONS) << "the interface names at most that many regions";
  const std::vector<uint8_t> label = quda::build_dd_block_labels(pattern);

  // the full local extent the interface derives the coarse grid from (the global
  // extent is comm_dim(d) * local_dim[d], see dd_mask_from_request)
  int local_dim[QUDA_MAX_DIM] = {};
  local_dim[0] = xdim;
  local_dim[1] = ydim;
  local_dim[2] = zdim;
  local_dim[3] = tdim;

  // the same extent as the lattice-dimension object the field parameters take (the
  // fixture already has a member called gauge, the host pointers of the gauge
  // field, so the field itself is not in scope here)
  quda::lat_dim_t X = {};
  for (int d = 0; d < dd_mask_dim; d++) X[d] = local_dim[d];

  unsigned int all_regions = 0;
  for (int r = 0; r < regions; r++) all_regions |= region_bit(r);

  std::vector<DDMaskRequestPiece> pieces;
  for (int r = 0; r < regions; r++)
    pieces.push_back({region_bit(r), region_bit(r), true, DDHopRule::within_region,
                      "block-local, region " + std::to_string(r)});
  pieces.push_back({all_regions, all_regions, true, DDHopRule::within_region, "block-local, every region"});
  pieces.push_back({all_regions, all_regions, false, DDHopRule::in_to_out, "coupled, every region (the full operator)"});
  pieces.push_back({region_bit(0), region_bit(1), false, DDHopRule::in_to_out, "one-sided hop, 0 -> 1"});
  pieces.push_back({region_bit(1), region_bit(0), false, DDHopRule::in_to_out, "one-sided hop, 1 -> 0"});
  {
    const unsigned int two = region_bit(0) | region_bit(1);
    pieces.push_back({two, two, false, DDHopRule::in_to_out, "coupled, regions 0 and 1"});
  }

  // The host fields of the interface call, built the way the interface builds its
  // own (ColorSpinorParam(void *, QudaInvertParam &, ...), see dslashQuda), so the
  // two agree on the layout of the memory they describe.  The source is nonzero
  // everywhere, so a hop one of the two paths drops shows up as a deviation of the
  // order of the source.
  quda::ColorSpinorParam host_param(nullptr, inv_param, X, /*pc_solution=*/true, QUDA_CPU_FIELD_LOCATION);
  host_param.create = QUDA_ZERO_FIELD_CREATE;
  quda::ColorSpinorField in_h(host_param);
  quda::ColorSpinorField out_h(host_param);
  in_h.Source(QUDA_RANDOM_SOURCE);
  const long sites = in_h.Volume(); // the sites of one parity plane

  // the device fields of the internal path, created from the same host fields, so
  // that the only difference between the two paths is the decomposition
  quda::ColorSpinorParam dev_param(host_param, inv_param, QUDA_CUDA_FIELD_LOCATION);
  dev_param.create = QUDA_NULL_FIELD_CREATE;
  quda::ColorSpinorField in_dev(dev_param);
  quda::ColorSpinorField out_dev(dev_param);
  in_dev.copy(in_h); // the source the interface call is handed as well

  // the interface reads its input and writes its output on the host
  inv_param.input_location = QUDA_CPU_FIELD_LOCATION;
  inv_param.output_location = QUDA_CPU_FIELD_LOCATION;

  // the sites the dslash of each piece writes, by the index of the piece in the
  // list above (the mask has to restrict the operator, see the check below)
  std::vector<long> written(pieces.size(), -1);

  for (size_t piece_index = 0; piece_index < pieces.size(); piece_index++) {
    const DDMaskRequestPiece &piece = pieces[piece_index];
    const std::string what = piece.what;

    // the internal decomposition the request has to describe (the construction of
    // the operator check above)
    DDParam expected;
    expected.type = QUDA_DD_BLOCK_MASK;
    for (int d = 0; d < QUDA_MAX_DIM; d++) expected.block_dim[d] = pattern.block_dim[d];
    expected.mask = mask;
    expected.region_in = quda::dd_region_set(static_cast<int>(piece.region_in));
    expected.region_out = quda::dd_region_set(static_cast<int>(piece.region_out));
    expected.hop = piece.hop;

    const QudaDDParam request = dd_mask_request(piece, pattern.block_dim, regions, label.data());

    // (1) The round trip of the request: it describes exactly the internal
    // decomposition.  operator== is the map the tune key of the operators is built
    // from (it compares the mask by value and the selectors as well), and match is
    // what the two fields of a call have to agree on.
    const quda::DDParam got = quda::dd_param(request, local_dim);
    EXPECT_EQ(got.type, QUDA_DD_BLOCK_MASK) << what << ": the request did not build a block mask";
    EXPECT_TRUE(got == expected) << what << ": the request does not describe the internal decomposition";
    EXPECT_TRUE(got.match(expected)) << what << ": the fields of a call would carry different decompositions";
    EXPECT_EQ(got.region_in, expected.region_in) << what << ": region_in round-tripped wrongly";
    EXPECT_EQ(got.region_out, expected.region_out) << what << ": region_out round-tripped wrongly";
    EXPECT_EQ(got.hop, expected.hop) << what << ": the hop rule round-tripped wrongly";
    EXPECT_EQ(got.mask.region_count(), regions) << what << ": the mask lost its number of regions";
    // the copy is deep: DDMask owns the labels the request only borrows, so the
    // decomposition built from the request compares equal to the one of the pattern
    EXPECT_TRUE(got.mask == mask) << what << ": the request did not copy the labels of its coarse grid";

    // (2) The interface drives the same kernel: a dslash through dslashQuda with
    // the request on the parameters has to reproduce the dslash of the fields that
    // carry the internal decomposition.  The output is zeroed first, with no
    // decomposition attached, so that the sites the operator does not write stay
    // zero in both paths.
    out_h.zero();
    inv_param.dd = request; // the request the call acts on (QudaInvertParam::dd)
    dslashQuda(out_h.data(), in_h.data(), &inv_param, QUDA_EVEN_PARITY);

    out_dev.DD(quda::DD::reset);
    out_dev.zero();
    in_dev.DD(expected);
    out_dev.DD(expected);
    dirac->Dslash(out_dev, in_dev, QUDA_EVEN_PARITY);
    in_dev.DD(quda::DD::reset);
    out_dev.DD(quda::DD::reset);

    const double deviation = max_relative_deviation(out_dev, out_h, sites);
    EXPECT_GE(deviation, 0.0) << what << ": the fields must have the expected size";
    EXPECT_LT(deviation, dslash_deviation_bound)
      << what << ": the interface request and the internal request drove different operators";
    written[piece_index] = count_nonzero_sites(out_h, sites);
    EXPECT_GE(written[piece_index], 0) << what << ": the fields must have the expected size";
    EXPECT_EQ(count_nonzero_sites(out_dev, sites), written[piece_index])
      << what << ": the interface request and the internal request wrote different sites";
  }

  // The mask has to restrict the operator: this is what makes the comparisons above
  // meaningful.  If the requests were ignored, both paths would drive the plain
  // red-black dslash and agree all the same.  The block-local piece of one region
  // writes some sites of the plane but not all of them (the coarse grid has more
  // than one region), while the coupled piece of every region is the full operator
  // and writes them all — the same two ends the operator test above checks.
  const size_t full_operator = static_cast<size_t>(regions) + 1; // "coupled, every region", see the list above
  EXPECT_GT(written[0], 0) << "the block-local piece of a region must write some sites";
  EXPECT_LT(written[0], static_cast<long>(sites)) << "the block-local piece must leave some sites of the plane empty";
  EXPECT_LT(written[0], written[full_operator]) << "the block-local piece must write fewer sites than the full operator";
  EXPECT_EQ(written[full_operator], sites) << "the coupled piece of every region is the full operator";
}

/**
   @brief The validation of a 4D block mask request (Checkpoint 3 of the plan): a
   request that cannot describe a decomposition is rejected with the member that is
   wrong, instead of building a decomposition that acts on another domain.

   check_dd_param reports a rejected request through errorQuda, which aborts the
   process — that is how the interface reports every invalid parameter — so the
   checks run in a child process.  gtest re-executes the test binary for them (the
   death test style is raised to "threadsafe" below, so that the child initialises
   QUDA itself instead of inheriting the CUDA and MPI state of the parent, which
   would not survive a fork; in an MPI build the harness detaches the child from
   the job of the parent and runs it on a one-rank grid, see
   quda_test::prepare_death_test_child), and QUDA's output is routed to stderr so
   that the message of the rejection can be matched.  The control at the top is
   the request the checks start from, which is accepted.
*/
TEST_F(BlockMaskOperatorTest, BlockMaskInterfaceRequestCheck)
{
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";

  int gDim[QUDA_MAX_DIM];
  block_mask_lattice(gDim);

  DDRegionPattern pattern;
  for (int d = 0; d < dd_mask_dim; d++) {
    pattern.gDim[d] = gDim[d];
    pattern.block_dim[d] = block_size_for_period(gDim[d], 2);
  }
  const quda::DDMask mask = quda::build_dd_block_mask(pattern);
  const int regions = mask.region_count();
  ASSERT_GE(regions, 2) << "the pattern must have at least two regions";
  const std::vector<uint8_t> label = quda::build_dd_block_labels(pattern);

  int local_dim[QUDA_MAX_DIM] = {};
  local_dim[0] = xdim;
  local_dim[1] = ydim;
  local_dim[2] = zdim;
  local_dim[3] = tdim;

  // the request the checks start from: the block-local piece of the region 0
  const DDMaskRequestPiece block_local {region_bit(0), region_bit(0), true, DDHopRule::within_region, "block-local"};
  const QudaDDParam base = dd_mask_request(block_local, pattern.block_dim, regions, label.data());

  // the control: the request above is accepted and describes the block-local piece
  // of the region 0 on the coarse grid the lattice provides, so a death below is
  // not a failure of the request the checks start from
  const quda::DDParam control = quda::dd_param(base, local_dim);
  EXPECT_EQ(control.type, QUDA_DD_BLOCK_MASK);
  EXPECT_EQ(control.region_out, quda::DDRegionSet::of(0));
  EXPECT_EQ(control.hop, DDHopRule::within_region);

  // a request without the label array of its coarse grid
  {
    QudaDDParam no_labels = base;
    no_labels.region_label = nullptr;
    EXPECT_DEATH(
      {
        setOutputFile(stderr);
        quda::check_dd_param(no_labels);
      },
      "region_label")
      << "a mask request without its labels has to be rejected";
  }

  // a number of regions the 32-bit selectors cannot name
  {
    QudaDDParam too_many = base;
    too_many.region_count = quda::DD_MAX_INTERFACE_REGIONS + 1;
    EXPECT_DEATH(
      {
        setOutputFile(stderr);
        quda::check_dd_param(too_many);
      },
      "region_count")
      << "a region count outside of [1, 32] has to be rejected";
  }

  // a block size the lattice has no whole number of blocks for
  {
    QudaDDParam bad_block = base;
    bad_block.block_dim[0] = 2 * pattern.block_dim[0] + 1;
    EXPECT_DEATH(
      {
        setOutputFile(stderr);
        quda::dd_mask_from_request(bad_block, local_dim);
      },
      "divide")
      << "a block size that does not divide the global extent has to be rejected";
  }

  // a selector that names a region the mask does not have (the bit is set in
  // region_out alone: with both set, check_dd_param reports region_in first)
  {
    QudaDDParam stray_bit = base;
    stray_bit.region_out = static_cast<int>(region_bit(regions));
    EXPECT_DEATH(
      {
        setOutputFile(stderr);
        quda::check_dd_param(stray_bit);
      },
      "region_out")
      << "a selector bit outside of [0, region_count) has to be rejected";
  }

  // the block-local rule acts on one region set, so two different sets are rejected
  {
    QudaDDParam two_sets = base;
    two_sets.region_out = static_cast<int>(region_bit(regions - 1));
    EXPECT_DEATH(
      {
        setOutputFile(stderr);
        quda::check_dd_param(two_sets);
      },
      "no_region_hopping")
      << "the block-local rule with two different region sets has to be rejected";
  }

  // a piece whose hopping between the regions is kept needs the regions it reads
  {
    QudaDDParam no_in = base;
    no_in.no_region_hopping = QUDA_BOOLEAN_FALSE;
    no_in.region_in = 0;
    EXPECT_DEATH(
      {
        setOutputFile(stderr);
        quda::check_dd_param(no_in);
      },
      "region_in")
      << "a coupled piece without the regions it reads has to be rejected";
  }

  // a piece without the regions it acts on has no active domain at all
  {
    QudaDDParam no_out = base;
    no_out.region_out = 0;
    EXPECT_DEATH(
      {
        setOutputFile(stderr);
        quda::check_dd_param(no_out);
      },
      "region_out")
      << "a piece without an active domain has to be rejected";
  }
}

struct dd_test : quda_test {
  void display_info() const override
  {
    quda_test::display_info();
    printfQuda("Domain decomposition unit checks\n");
    printfQuda("S_dimension T_dimension\n");
    printfQuda("%3d/%3d/%3d     %3d\n", xdim, ydim, zdim, tdim);
  }

  dd_test(int argc, char **argv) : quda_test("DD test", argc, argv) { }
};

int main(int argc, char **argv)
{
  dd_test test(argc, argv);
  test.init();
  return test.execute();
}
