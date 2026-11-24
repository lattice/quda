// Domain decomposition unit checks.
//
// This file covers the time-based domain decomposition: the parameter selection
// (DDParam::type from the DD flags, see domain_decomposition.h), the reference
// implementation of the active/frozen time pattern, the selection of the time
// regions the block-Schwarz solvers invert (SolverParam::do_block_schwarz and
// time_schwarz_dd_param, see invert_quda.h) and the runtime check of a
// decomposition against a field (DDParam::check):
//
//   DomainDecomposition.ParamSelection         type/flag selection of a DDParam
//   DomainDecomposition.SlicePattern           the active/frozen pattern of the
//                                              reference implementation versus the
//                                              documented properties
//   DomainDecomposition.SlicePatternProperties properties of the pattern of the
//                                              Schwarz decompositions
//   DomainDecomposition.SchwarzSelection       the regions the block-Schwarz
//                                              solvers use, and the SolverParam
//                                              selection of the block-Schwarz path
//   DomainDecomposition.ParamCheck             DDParam::check against a field
//   ProjectionTest.ProjectDD                   projectDD and the filtered BLAS
//                                              write zero exactly the inactive
//                                              sites (needs a GPU and the
//                                              time-based DD)
//
// The checks are written as host code (as all the other test drivers) so they
// build and run without a device: the reference pattern below is written from
// the documented semantics (the DD:: region flags together with the time block
// size) rather than from the DD code, and it is the expectation the device
// checks of ProjectionTest (and of dd_invert_test) are compared against.  The
// device implementation of the time-based DD is exercised through the public
// API there, i.e. only where a GPU is available.

#include <quda.h>
#include <comm_quda.h>
#include <color_spinor_field.h>
#include <blas_quda.h>
#include <domain_decomposition.h>
#include <invert_quda.h>
#include <instantiate.h>

#include <array>
#include <string>
#include <vector>

// External headers
#include <test.h>
#include <misc.h>

namespace
{

  using quda::DD;
  using quda::DDParam;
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

       [ T0 even ][ T1 frozen ][ T0 odd ][ T1 frozen ]

     with T0 = T1 = block_dim[DD_TIME_DIM]/2 for the even-odd split and T1 = 0
     for the basic variant, i.e. a period of pattern = 2*T0 + 2*T1 time slices.
     The even and the odd regions are active unless the other one has been
     singled out with a DD flag, and the frozen regions are active only when
     explicitly requested (they are always inactive for the region sets used by
     the block-Schwarz solvers, see time_schwarz_dd_param).
  */
  struct TimeReference {

    int block_size = 1;         // block_dim[DD_TIME_DIM] (1 if the direction is not decomposed)
    int T0 = 0;                 // width of the even and the odd region
    int T1 = 0;                 // width of the frozen regions
    int pattern = 0;            // 2*T0 + 2*T1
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
      T0 = block_size / 2;
      T1 = even_odd ? block_size / 2 : 0;
      pattern = 2 * T0 + 2 * T1;

      const bool no_dd = dd.type == QUDA_DD_NO;
      even_active = no_dd || dd.is(DD::even_slices) || !dd.is(DD::odd_slices);
      odd_active = no_dd || dd.is(DD::odd_slices) || !dd.is(DD::even_slices);
      frozen_active = no_dd || dd.is(DD::frozen_slices);
    }

    /// @brief Whether the (global) time slice @a t belongs to the active domain
    bool slice_active(int t) const
    {
      // a pattern of zero width means that every slice is active (a field
      // without a time decomposition and the basic variant with T0 = 0)
      if (pattern <= 0) return true;

      const int relative_t = t % pattern + (t % pattern < 0 ? pattern : 0);
      if (relative_t < T0) return even_active;
      if (relative_t < T0 + T1) return frozen_active;
      if (relative_t < 2 * T0 + T1) return odd_active;
      return frozen_active;
    }
  };

  /// @brief DDParam for a time decomposition with the given variant, block size and regions
  DDParam time_dd_param(QudaDDType type, int block_size, bool even, bool odd, bool frozen,
                        bool no_spatial_hopping = false)
  {
    DDParam dd;

    // the region flags also select the variant (see DDParam::set), so they are
    // set first and the requested variant is imposed explicitly afterwards:
    // this also allows the basic variant with a region singled out to be tested
    dd.set(DD::even_odd_split);
    if (even) dd.set(DD::even_slices);
    if (odd) dd.set(DD::odd_slices);
    if (frozen) dd.set(DD::frozen_slices);
    if (no_spatial_hopping) dd.set(DD::no_spatial_hopping);
    dd.type = type;
    dd.block_dim[DD_TIME_DIM] = block_size;

    return dd;
  }

  /**
     @brief Check the documented properties of the active/frozen pattern of @a dd:

       - the period is the one the variant requests: block_dim[DD_TIME_DIM] for
         the basic variant and twice that for the even-odd split,
       - the pattern is periodic (the operator hops over the periodic boundary,
         so the neighbours are classified in global time coordinates),
       - the even and the odd region are active exactly when the region flags
         request it, and the frozen slices only when explicitly requested,
       - the number of active slices of one period agrees with the region flags.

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
      for (int t = -4; t <= 4; t++) check(ref.slice_active(t), "slice_active(" + std::to_string(t) + ")");
      return mismatches;
    }

    // the period documented for the requested variant
    const int expected_pattern = (dd.type == QUDA_DD_TIME_EVEN_ODD ? 2 : 1) * block;
    check(ref.pattern == expected_pattern,
          "period " + std::to_string(ref.pattern) + " (expected " + std::to_string(expected_pattern) + ")");

    // the regions the flags request (the same selection time_schwarz_dd_param does)
    const bool even_active = dd.is(DD::even_slices) || !dd.is(DD::odd_slices);
    const bool odd_active = dd.is(DD::odd_slices) || !dd.is(DD::even_slices);
    const bool frozen_active = dd.is(DD::frozen_slices);
    check(ref.even_active == even_active, "even region");
    check(ref.odd_active == odd_active, "odd region");
    check(ref.frozen_active == frozen_active, "frozen region");

    // the region widths documented for the variant
    check(ref.T0 == block / 2, "T0");
    check(ref.T1 == (dd.type == QUDA_DD_TIME_EVEN_ODD ? block / 2 : 0), "T1");

    // periodicity, tested for more than one period and for negative times
    for (int t = -2 * expected_pattern; t <= 2 * expected_pattern; t++) {
      check(ref.slice_active(t) == ref.slice_active(t + expected_pattern), "periodicity at t = " + std::to_string(t));
    }

    // the number of active slices of one period
    int n_active = 0;
    for (int t = 0; t < expected_pattern; t++) n_active += ref.slice_active(t) ? 1 : 0;
    const int expected_active = (even_active ? block / 2 : 0) + (odd_active ? block / 2 : 0)
      + (frozen_active ? (dd.type == QUDA_DD_TIME_EVEN_ODD ? block : 0) : 0);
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

  // a time flag selects the basic variant, the region flags the even-odd one
  dd.set(DD::time_slices);
  EXPECT_EQ(dd.type, QUDA_DD_TIME_BASIC);
  EXPECT_TRUE(dd.is(DD::time_slices));
  EXPECT_FALSE(!dd);

  quda::DDParam even;
  even.set(DD::even_slices);
  EXPECT_EQ(even.type, QUDA_DD_TIME_EVEN_ODD);
  EXPECT_TRUE(even.is(DD::even_slices));

  quda::DDParam frozen;
  frozen.set(DD::frozen_slices);
  EXPECT_EQ(frozen.type, QUDA_DD_TIME_EVEN_ODD);
  EXPECT_TRUE(frozen.is(DD::frozen_slices));

  quda::DDParam split;
  split.set(DD::even_odd_split);
  EXPECT_EQ(split.type, QUDA_DD_TIME_EVEN_ODD);

  // a time flag must not downgrade an already selected even-odd variant
  quda::DDParam selected;
  selected.set(DD::even_odd_split);
  selected.set(DD::time_slices);
  EXPECT_EQ(selected.type, QUDA_DD_TIME_EVEN_ODD);
  EXPECT_TRUE(selected.is(DD::even_odd_split));
  EXPECT_TRUE(selected.is(DD::time_slices));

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

  // two time decompositions match when the time block size, the regions and the
  // spatial hopping agree: this is the check the BLAS uses to ensure that all
  // the fields of an operation describe the same decomposition (see updateDD)
  const quda::DDParam a = time_dd_param(QUDA_DD_TIME_EVEN_ODD, 6, true, false, false);
  const quda::DDParam b = time_dd_param(QUDA_DD_TIME_EVEN_ODD, 6, true, false, false);
  EXPECT_TRUE(a.match(b));
  EXPECT_TRUE(a == b);
  EXPECT_FALSE(a.match(time_dd_param(QUDA_DD_TIME_EVEN_ODD, 4, true, false, false)));
  EXPECT_FALSE(a.match(time_dd_param(QUDA_DD_TIME_EVEN_ODD, 6, true, true, false)));
  EXPECT_FALSE(a.match(time_dd_param(QUDA_DD_TIME_BASIC, 6, true, false, false)));
  // a field without a decomposition matches everything
  const quda::DDParam none;
  EXPECT_TRUE(a.match(none));
  EXPECT_TRUE(none.match(a));
}

TEST(DomainDecomposition, SlicePattern)
{
  // The pattern is a function of the decomposition parameters only, and the
  // operator classifies the neighbours in global time coordinates, so the
  // reference is tested for several periods and for negative times.  Only even
  // block sizes are used: an even time block size is what the decompositions
  // accept (T0 = T1 = block_size/2 must be integral, see DDParam::check and
  // time_schwarz_dd_param).

  // no decomposition: every slice is active
  {
    std::string failures;
    EXPECT_EQ(check_pattern_properties(quda::DDParam(), failures), 0) << "no decomposition\n" << failures;
  }

  // every variant, block size, region selection and spatial hopping
  const std::vector<std::array<bool, 3>> regions
    = {{false, false, false}, {true, false, false}, {false, true, false}, {true, true, false},
       {false, false, true}, {true, false, true}, {false, true, true}, {true, true, true}};

  long n_tested = 0;
  long n_mismatched = 0;
  for (QudaDDType type : {QUDA_DD_TIME_BASIC, QUDA_DD_TIME_EVEN_ODD}) {
    for (int block : {2, 4, 6, 8}) {
      for (const auto &region : regions) {
        for (bool no_spatial_hopping : {false, true}) {
          const quda::DDParam dd = time_dd_param(type, block, region[0], region[1], region[2], no_spatial_hopping);
          EXPECT_TRUE(is_time_decomposition(dd.type)) << "the time flags must select a time-based variant";
          std::string failures;
          if (check_pattern_properties(dd, failures)) {
            n_mismatched++;
            printfQuda("pattern mismatch: type = %d, block size = %d, regions = %d%d%d, no_spatial_hopping = %d\n",
                       type, block, region[0], region[1], region[2], no_spatial_hopping);
            printfQuda("%s", failures.c_str());
          }
          n_tested++;
        }
      }
    }
  }

  EXPECT_EQ(n_mismatched, 0) << "the reference pattern violates its documented properties in " << n_mismatched << " of "
                             << n_tested << " configurations";
}

TEST(DomainDecomposition, SlicePatternProperties)
{
  // the basic variant has no frozen region, so nothing is ever inactive: a
  // decomposition with both regions active leaves the full lattice untouched
  const quda::DDParam basic = time_dd_param(QUDA_DD_TIME_BASIC, 8, true, true, false);
  const TimeReference basic_ref(basic);
  EXPECT_EQ(basic_ref.pattern, 8);
  EXPECT_EQ(basic_ref.T1, 0);
  for (int t = -16; t <= 16; t++) EXPECT_TRUE(basic_ref.slice_active(t));

  // ... unless a region has been singled out
  const TimeReference basic_even_ref(time_dd_param(QUDA_DD_TIME_BASIC, 8, true, false, false));
  EXPECT_EQ(basic_even_ref.pattern, 8);
  EXPECT_EQ(basic_even_ref.T1, 0);
  for (int t = 0; t < 8; t++) EXPECT_EQ(basic_even_ref.slice_active(t), t < 4);

  // the even-odd split has an inactive frozen region between the active ones
  // (unless the frozen slices are explicitly requested, which the block-Schwarz
  // solvers never do): one period is [ even ][ frozen ][ odd ][ frozen ]
  const TimeReference even_odd_ref(time_dd_param(QUDA_DD_TIME_EVEN_ODD, 8, true, true, false));
  EXPECT_EQ(even_odd_ref.pattern, 16);
  EXPECT_EQ(even_odd_ref.T0, 4);
  EXPECT_EQ(even_odd_ref.T1, 4);
  EXPECT_FALSE(even_odd_ref.frozen_active);
  int n_active = 0;
  for (int t = 0; t < 16; t++) {
    const bool expected = t < 4 || (t >= 8 && t < 12);
    EXPECT_EQ(even_odd_ref.slice_active(t), expected) << "the pattern at slice " << t;
    n_active += even_odd_ref.slice_active(t) ? 1 : 0;
  }
  EXPECT_EQ(n_active, 8) << "half of the slices of the even-odd pattern must be active";

  // the decomposition the block-Schwarz solvers use: the frozen slices are
  // always inactive, so only the selected regions carry the solution
  for (int regions = 0; regions < 3; regions++) {
    int block_dim[QUDA_MAX_DIM] = {};
    block_dim[DD_TIME_DIM] = 8;
    const quda::DDParam dd = quda::time_schwarz_dd_param(block_dim, regions);
    ASSERT_EQ(dd.type, QUDA_DD_TIME_EVEN_ODD);

    const TimeReference ref(dd);
    EXPECT_FALSE(ref.frozen_active) << "the frozen slices must be inactive for the Schwarz decompositions";

    int n = 0;
    for (int t = 0; t < 16; t++) {
      const bool even_region = t < 4;  // [0, T0)
      const bool odd_region = t >= 8;  // [2*T0, 2*T0 + T0)
      const bool expected = even_region ? (regions != 2) : (odd_region ? (regions != 1) : false);
      EXPECT_EQ(ref.slice_active(t), expected) << "the Schwarz pattern at slice " << t;
      n += ref.slice_active(t) ? 1 : 0;
    }
    EXPECT_EQ(n, regions == 0 ? 8 : 4) << "the active slices of the Schwarz decomposition";
  }

  // requesting no region at all degenerates to every slice being active (the
  // "the other region is not singled out" fallback of the flags), so the
  // even-odd variant must always be requested together with the regions it
  // inverts: this is what time_schwarz_dd_param does
  const TimeReference neither_ref(time_dd_param(QUDA_DD_TIME_EVEN_ODD, 8, false, false, false));
  for (int t = 0; t < 16; t++) EXPECT_TRUE(neither_ref.slice_active(t));
}

TEST(DomainDecomposition, SchwarzSelection)
{
  // the time-based block-Schwarz solvers use exactly one pattern period
  int block_dim[QUDA_MAX_DIM] = {};
  block_dim[DD_TIME_DIM] = 6;

  for (int regions = 0; regions < 3; regions++) {
    const quda::DDParam dd = quda::time_schwarz_dd_param(block_dim, regions);

    EXPECT_EQ(dd.type, QUDA_DD_TIME_EVEN_ODD);
    EXPECT_EQ(dd.block_dim[DD_TIME_DIM], 6);
    for (int d = 0; d < QUDA_MAX_DIM; d++) {
      if (d != DD_TIME_DIM) EXPECT_EQ(dd.block_dim[d], 0) << "the spatial directions must not be decomposed";
    }

    // the inverted regions are the active regions of the pattern, and the frozen
    // slices are always inactive: this is what makes the operator block diagonal
    // in time, as required for the Schwarz cycles
    const TimeReference ref(dd);
    EXPECT_FALSE(ref.frozen_active);
    EXPECT_EQ(ref.even_active, regions == 0 || regions == 1);
    EXPECT_EQ(ref.odd_active, regions == 0 || regions == 2);
    // one period of the pattern: the frozen slices between the regions are
    // inactive, so the active slices are exactly the inverted regions
    for (int t = 0; t < 12; t++) {
      const bool even_region = t < 3;   // [0, T0)
      const bool odd_region = t >= 6;   // [2*T0, 2*T0 + T0)
      const bool expected = even_region ? (regions != 2) : (odd_region ? (regions != 1) : false);
      EXPECT_EQ(ref.slice_active(t), expected) << "the Schwarz pattern at slice " << t;
    }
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

  // the largest even block size whose pattern (2*T for the even-odd split)
  // divides the global time extent
  int block = 0;
  for (int candidate = 2; candidate <= global_t / 2; candidate += 2) {
    if (global_t % (2 * candidate) == 0) block = candidate;
  }
  ASSERT_GT(block, 0) << "no valid time block size for a global time extent of " << global_t;

  const bool verbose = verbosity >= QUDA_DEBUG_VERBOSE;

  quda::DDParam valid;
  valid.block_dim[DD_TIME_DIM] = block;
  valid.set(DD::even_odd_split);
  EXPECT_TRUE(valid.check(field, verbose));

  // the block size must be positive and even (T0 = T1 = T/2 must be integral)
  quda::DDParam odd = valid;
  odd.block_dim[DD_TIME_DIM] = block + 1;
  EXPECT_FALSE(odd.check(field, verbose));

  quda::DDParam empty = valid;
  empty.block_dim[DD_TIME_DIM] = 0;
  EXPECT_FALSE(empty.check(field, verbose));

  // the pattern must divide the global time extent
  quda::DDParam too_wide = valid;
  too_wide.block_dim[DD_TIME_DIM] = global_t;
  EXPECT_FALSE(too_wide.check(field, verbose));

  // the spatial directions are not decomposed, i.e. their block size must be 0
  quda::DDParam spatial = valid;
  spatial.block_dim[0] = 2;
  EXPECT_FALSE(spatial.check(field, verbose));

  // the basic variant is checked the same way (its pattern is the block itself)
  quda::DDParam basic;
  basic.block_dim[DD_TIME_DIM] = block;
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

  // the decompositions to test: every region selection of every block size whose
  // pattern divides the time extent, plus the basic (all slice) variant
  std::vector<quda::DDParam> configs;
  int block_dim[QUDA_MAX_DIM] = {};
  for (int block : {2, 4, 6}) {
    if (tdim % (2 * block) == 0) {
      block_dim[DD_TIME_DIM] = block;
      for (int regions = 0; regions < 3; regions++) configs.push_back(quda::time_schwarz_dd_param(block_dim, regions));
    }
    if (tdim % block == 0) {
      quda::DDParam basic;
      basic.block_dim[DD_TIME_DIM] = block;
      basic.set(DD::time_slices);
      configs.push_back(basic);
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

      // ... and both must project onto the same domain
      EXPECT_EQ(double(quda::blas::xmyNorm(filtered, projected)), 0.0)
        << "projectDD and the BLAS write path disagree on the active domain";

      // projectDD is a projector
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
