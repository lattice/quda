// Domain decomposition unit checks.
//
// This file covers the time-based domain decomposition: the parameter selection
// (DDParam::time_case, see DDTimeCase in domain_decomposition.h), the reference
// implementation of the active/frozen time pattern, the selection of the time
// regions the block-Schwarz solvers invert (SolverParam::do_block_schwarz and
// time_schwarz_dd_param, see invert_quda.h) and the runtime check of a
// decomposition against a field (DDParam::check):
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
//   ProjectionTest.ProjectDD                   projectDD and the filtered BLAS
//                                              write zero exactly the inactive
//                                              sites (needs a GPU and the
//                                              time-based DD)
//
// The checks are written as host code (as all the other test drivers) so they
// build and run without a device: the reference pattern below is written from
// the documented semantics (the DDTimeCase region selection together with the
// time block size) rather than from the DD code, and it is the expectation the
// device checks of ProjectionTest (and of dd_invert_test) are compared against.
// The device implementation of the time-based DD is exercised through the public
// API there, i.e. only where a GPU is available.

#include <quda.h>
#include <comm_quda.h>
#include <color_spinor_field.h>
#include <blas_quda.h>
#include <domain_decomposition.h>
#include <invert_quda.h>
#include <instantiate.h>

#include <string>
#include <vector>

// External headers
#include <test.h>
#include <misc.h>

namespace
{

  using quda::DD;
  using quda::DDParam;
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

      for (size_t c = 0; c < spinor_site_size; c++) {
        if (site[c] != 0.0) return -1; // the site holds neither one nor zero
      }
    }
    return ones;
  }

} // namespace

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
