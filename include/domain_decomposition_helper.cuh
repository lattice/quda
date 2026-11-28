#pragma once

#include <fast_intdiv.h>
#include <color_spinor_field.h>

namespace quda
{

  // No DD (use also as a template for required functions)
  struct DDNo {

    // Initialization of input parameters from ColorSpinorField
    DDNo(const DDParam &dd)
    {
      if (dd.type != QUDA_DD_NO) { errorQuda("Unsupported type %d\n", dd.type); }
    }

    // Only DDNo returns true. All others return false
    constexpr bool operator!() const { return true; }

    // Whether comms are required along given direction
    template <typename DDArg, typename Arg> constexpr bool commDim(int, const DDArg &, const Arg &) const
    {
      return true;
    }

    // Whether field at given coord is zero
    template <typename Coord> constexpr bool isZero(const Coord &) const { return false; }

    // Whether do hopping with field at neighboring coord
    template <typename Coord> constexpr bool doHopping(const Coord &, int, int) const { return true; }
  };

  inline std::ostream &operator<<(std::ostream &out, const DDNo &)
  {
    out << "Domain decomposition not in use " << std::endl;

    return out;
  }

  // Red-black Block DD
  struct DDRedBlack {

    const int_fastdiv block_dim[QUDA_MAX_DIM]; // the size of the block per direction
    const bool red_active;                     // if red blocks are active
    const bool black_active;                   // if black blocks are active
    const bool block_hopping;                  // if hopping between red and black is allowed

    DDRedBlack(const DDParam &dd) :
      block_dim {dd.block_dim[0], dd.block_dim[1], dd.block_dim[2], dd.block_dim[3]},
      red_active(dd.type == QUDA_DD_NO || dd.is(DD::red_active)),
      black_active(dd.type == QUDA_DD_NO || dd.is(DD::black_active)),
      block_hopping(dd.type == QUDA_DD_NO || !dd.is(DD::no_block_hopping))
    {
      if (dd.type != QUDA_DD_NO && dd.type != QUDA_DD_RED_BLACK) { errorQuda("Unsupported type %d", dd.type); }
    }

    constexpr bool operator!() const { return false; }

    // Whether comms are required along given direction
    //
    // Note: these predicates must not be constexpr since int_fastdiv's operators
    // (the int conversion and /, %) are not constant expressions.  They are
    // __host__ __device__ instead: the predicates are evaluated both on the host
    // (when the dslash argument struct is constructed, see DslashArg) and in the
    // device kernels.
    template <typename DDArg, typename Arg> __host__ __device__ bool commDim(int d, const DDArg &dd, const Arg &arg) const
    {
      if (!red_active && !black_active) return false;
      if (!dd.red_active && !dd.black_active) return false;
      if (arg.dim[d] % block_dim[d] == 0) {
        if (!red_active && !dd.red_active) return false;
        if (!black_active && !dd.black_active) return false;
        if (!block_hopping && !dd.block_hopping) return false;
      }
      return true;
    }

    // Computes block_parity: 0 = red, 1 = black
    template <typename Coord> __host__ __device__ bool block_parity(const Coord &x) const
    {
      int block_parity = 0;
      for (int i = 0; i < x.size(); i++) {
        if (block_dim[i] > 0) block_parity += x.gx[i] / block_dim[i];
      }
      return block_parity % 2 == 1;
    }

    template <typename Coord> __host__ __device__ bool on_border(const Coord &x, int mu, int dist) const
    {
      if (block_dim[mu] == 0) return false;
      int x_mu = x.gx[mu] + dist;
      if (x_mu < 0) x_mu += x.gDim[mu];
      if (x_mu >= x.gDim[mu]) x_mu -= x.gDim[mu];
      return x.gx[mu] / block_dim[mu] != x_mu / block_dim[mu];
    }

    template <typename Coord> __host__ __device__ bool isZero(const Coord &x) const
    {
      bool is_black = block_parity(x);
      bool is_red = !is_black;

      if (is_red && red_active) return false;
      if (is_black && black_active) return false;
      return true;
    }

    template <typename Coord> __host__ __device__ bool doHopping(const Coord &x, int mu, int dist) const
    {
      bool is_black = block_parity(x);
      bool is_red = !is_black;
      bool is_border = on_border(x, mu, dist);

      if (!is_border) { // Within block
        if (is_red && red_active) return true;
        if (is_black && black_active) return true;
      } else if (block_hopping) { // Between blocks
        if (is_red && black_active) return true;
        if (is_black && red_active) return true;
      }
      return false;
    }
  };

  inline std::ostream &operator<<(std::ostream &out, const DDRedBlack &arg)
  {
    out << "Domain decomposition is set: red active: " << arg.red_active << " black active: " << arg.black_active;
    out << " Domain[0] " << arg.block_dim[0] << " Domain[1] " << arg.block_dim[1];
    out << " Domain[2] " << arg.block_dim[2] << " Domain[3] " << arg.block_dim[3] << std::endl;

    return out;
  }

  // Time-based Block DD (see arXiv:1609.02419 and arXiv:1601.04587)
  //
  // The decomposition acts on the time direction (direction DD_TIME_DIM, i.e.
  // the slowest lattice direction).  The active/frozen pattern is
  //
  //   [ even T0 ][ frozen T1 ][ odd T0 ][ frozen T1 ]
  //
  // i.e. it repeats every pattern_size = 2*(T0 + T1) time slices, where the
  // active (even and odd) regions are T0 slices wide and the frozen regions are
  // T1 slices wide.  The two widths are independent (see DDParam):
  //
  //   T0 = block_dim[DD_TIME_DIM] (the time block size)
  //   T1 = time_frozen_width (0 for QUDA_DD_TIME_BASIC, which has no frozen
  //        region; arbitrary for QUDA_DD_TIME_EVEN_ODD)
  //
  // and the pattern starts at the global time t_position = time_offset (the
  // slices are classified in global time coordinates, so a non-zero offset just
  // shifts where the even region begins).
  //
  // Which of the regions belongs to the active domain is selected by
  // DDParam::time_case, the region selector of the time-based DD (see
  // DDTimeCase).  Its six cases are
  //
  //   0. even_odd: [ even T0 ][ odd T0 ]                            (the default)
  //   1. even:     [ even T0 ]
  //   2. odd:      [ odd T0 ]
  //   3. omega0:   [ frozen T1 ][ even T0 ][ frozen T1 ]
  //   4. omega1:   [ frozen T1 ][ odd T0 ][ frozen T1 ]
  //   5. all:      every time slice is active (the basic variant, T1 = 0)
  //
  // i.e. the four cases are the even and the odd regions, and the omega domains
  // (arXiv:1609.02419) which add the two frozen regions adjacent to one of them.
  // The frozen region that precedes the even (odd) region of a period belongs to
  // the previous (same) period, so the omega domains cross the period boundary;
  // they also overlap on the frozen regions, which belong to both omegas.  The
  // regions that a case does not list are the inactive ones.
  //
  // The frozen slices hold zero (they are zeroed by the operator through isZero,
  // by projectDD and by the domain-decomposed BLAS), which is what decouples the
  // active regions from each other: a hop into a frozen slice contributes
  // nothing.  For the same reason doHopping drops the hops that lead into an
  // inactive slice, so the result does not depend on what the inactive sites
  // happen to hold.  Hence time hopping can always be left enabled.
  struct DDTime {

    // Which regions of the pattern the given case makes active (see DDTimeCase);
    // these are static so that they can be used to initialise the members below
    static constexpr bool even_active_case(DDTimeCase c)
    {
      return c != DDTimeCase::odd && c != DDTimeCase::omega1;
    }
    static constexpr bool odd_active_case(DDTimeCase c)
    {
      return c != DDTimeCase::even && c != DDTimeCase::omega0;
    }
    static constexpr bool frozen_active_case(DDTimeCase c)
    {
      return c == DDTimeCase::omega0 || c == DDTimeCase::omega1 || c == DDTimeCase::all;
    }

    const int block_size;       // block_dim[DD_TIME_DIM] = T0: width of the active time regions
    const bool spatial_hopping; // whether hopping in the spatial directions is enabled
    const QudaDDType dd_type;   // the specific time-based DD type
    const int T0;               // width of the even/odd active regions (the block size)
    const int T1;               // width of the frozen regions (0 for the basic variant)
    const int t_position;       // global time at which the pattern starts (the even region)
    const int_fastdiv pattern_size; // total pattern size = 2*(T0 + T1) (fast modulo)
    const DDTimeCase time_case; // which regions of the pattern are active (see DDTimeCase)
    const bool even_active;     // whether the even regions are active
    const bool odd_active;      // whether the odd regions are active
    const bool frozen_active;   // whether the frozen regions are active

    DDTime(const DDParam &dd) :
      block_size(dd.block_dim[DD_TIME_DIM] > 0 ? dd.block_dim[DD_TIME_DIM] : 1),
      spatial_hopping(dd.type == QUDA_DD_NO || !dd.is(DD::no_spatial_hopping)),
      dd_type(dd.type),
      // the active (even and odd) regions are the time block size wide and the
      // frozen regions are time_frozen_width wide (the basic variant has no
      // frozen region, i.e. T1 = 0).  The pattern starts at time_offset.  A
      // decomposition that is not in use keeps a zero pattern, which
      // slice_active reads as "everything active".
      T0(dd.type == QUDA_DD_NO ? 0 : dd.block_dim[DD_TIME_DIM]),
      T1(dd.type == QUDA_DD_TIME_EVEN_ODD ? dd.time_frozen_width : 0),
      t_position(dd.type == QUDA_DD_NO ? 0 : dd.time_offset),
      pattern_size(2 * (T0 + T1)),
      // the case selects which of the regions of the pattern are active; a field
      // without a time decomposition keeps every slice active
      time_case(dd.type == QUDA_DD_NO ? DDTimeCase::all : dd.time_case),
      even_active(even_active_case(time_case)),
      odd_active(odd_active_case(time_case)),
      frozen_active(frozen_active_case(time_case))
    {
      // Support all time-based types
      if (dd.type != QUDA_DD_NO && dd.type != QUDA_DD_TIME_BASIC && dd.type != QUDA_DD_TIME_EVEN_ODD) {
        errorQuda("Unsupported time-based DD type %d", dd.type);
      }
    }

    constexpr bool operator!() const { return false; }

    // Check if a time slice is active, i.e. whether it belongs to the domain of
    // the decomposed operator.  Relative to the start of the pattern (t_position)
    // and with period pattern_size, the pattern is split as
    //
    //   [0, T0)                  even region
    //   [T0, T0+T1)              frozen region
    //   [T0+T1, 2*T0+T1)         odd region
    //   [2*T0+T1, 2*T0+2*T1)     frozen region
    //
    // and the activity of each region is set from the case (see DDParam::time_case
    // and the constructor above), so the active domain of a period is one of
    //
    //   [ even T0 ]                            (0, even_odd without the odd regions)
    //   [ odd T0 ]                             (0, even_odd without the even regions)
    //   [ frozen T1 ][ even T0 ][ frozen T1 ]  (omega0)
    //   [ frozen T1 ][ odd T0 ][ frozen T1 ]   (omega1)
    //
    // (the case names are the ones of DDTimeCase).  For the basic variant
    // time_case is all and T1 = 0, hence every time slice is active.
    //
    // %pattern_size is an int_fastdiv since this test is on the hot path: it is
    // evaluated once per site of a domain-decomposed BLAS operation (see
    // %BlasDD) and twice per site and time hop in the dslash (see doHopping).
    // Note this cannot be constexpr: int_fastdiv's operators (the int conversion
    // used by the comparison and %) are not constant expressions.  __host__ __device__
    // is what is required, since the predicate is evaluated both on the host (in
    // the dslash argument construction) and in the device kernels.
    __host__ __device__ bool slice_active(int t) const
    {
      // pattern_size is zero for a field without a time decomposition, which the
      // DD kernels use as the "everything active" default
      if (pattern_size <= 0) return true;

      // the modulo maps any time coordinate onto the pattern period, including
      // the neighbours across the periodic boundary (see doHopping); the pattern
      // starts at t_position, so the region of a slice is given by its position
      // relative to the start of the pattern
      int relative_t = (t - t_position) % pattern_size;
      if (relative_t < 0) relative_t += pattern_size;

      if (relative_t < T0) return even_active;         // even region
      if (relative_t < T0 + T1) return frozen_active;  // frozen region
      if (relative_t < 2 * T0 + T1) return odd_active; // odd region
      return frozen_active;                            // frozen region
    }

    // Whether the site is inside the active domain
    template <typename Coord> __host__ __device__ bool isActive(const Coord &x) const
    { return slice_active(x.gx[DD_TIME_DIM]); }

    // Whether comms are required along given direction
    template <typename DDArg, typename Arg> constexpr bool commDim(int d, const DDArg &dd, const Arg &) const
    {
      // the time direction carries the decomposition and (the active parts of)
      // it are always connected across the periodic boundary (see doHopping), so
      // the time halo is always required
      if (d == DD_TIME_DIM) return true;
      // the spatial directions are not decomposed for time-based DD (each is a
      // single, fully connected block); their comms are only skipped if spatial
      // hopping is switched off for both fields (conservatively)
      return spatial_hopping || dd.spatial_hopping;
    }

    // Compute the time block index the given site belongs to.  Together with
    // getOmegaType this describes the pattern for the omega-type splitting of the
    // operator (arXiv:1609.02419), which the default dslash path does not use:
    // the operator is applied once to the active domain as a whole.
    template <typename Coord> constexpr int time_block_index(const Coord &x) const
    { return block_size > 0 ? x.gx[DD_TIME_DIM] / block_size : 0; }

    // Which of the two omega domains of the pattern (arXiv:1609.02419) a time
    // slice belongs to, as a bit mask: bit 0 (1) for omega_0, bit 1 (2) for
    // omega_1, so 3 means the slice is in both and 0 that it is in neither.
    //
    // The omega domains are the omega0 and omega1 cases of DDTimeCase, i.e.
    //
    //   omega_0: [ frozen T1 ][ even T0 ][ frozen T1 ]
    //   omega_1: [ frozen T1 ][ odd T0 ][ frozen T1 ]
    //
    // (the frozen region that precedes the even region is the last region of the
    // previous period, so both omega domains cross the period boundary).  They
    // overlap on the frozen slices, which belong to both omegas, hence the mask.
    // The classification is a property of the pattern alone, i.e. it does not
    // depend on the case the decomposition was given.
    template <typename Coord> __host__ __device__ int getOmegaType(const Coord &x) const
    {
      if (dd_type != QUDA_DD_TIME_EVEN_ODD || pattern_size <= 0) return 0; // no omega splitting for basic

      int relative_t = (x.gx[DD_TIME_DIM] - t_position) % pattern_size;
      if (relative_t < 0) relative_t += pattern_size;

      // omega_0 = [ pattern - T1, pattern ) [0, T0 + T1), i.e. the even region
      // with the frozen regions on either side of it, and omega_1 = [T0, pattern)
      // = the odd region with the frozen regions on either side of it
      int omega = 0;
      if (relative_t < T0 + T1 || relative_t >= 2 * T0 + T1) omega |= 1; // omega_0
      if (relative_t >= T0) omega |= 2;                                  // omega_1
      return omega;
    }

    // Whether field at given coord is zero
    template <typename Coord> __host__ __device__ bool isZero(const Coord &x) const
    { return !isActive(x); }

    // Whether do hopping with field at given coord, i.e. whether the hop to the
    // site at coord + dist * e_mu contributes
    template <typename Coord> __host__ __device__ bool doHopping(const Coord &x, int mu, int dist) const
    {
      // A hop in the time direction is allowed unless it leads into an inactive
      // (frozen) slice: the frozen slices decouple the active regions and a hop
      // into one of them contributes nothing (the frozen slices are zero, see
      // isZero and projectDD).  Skipping the hop outright makes the operator
      // independent of whatever the inactive sites happen to hold.
      //
      // The spatial directions are not decomposed (a single, fully connected
      // block); they are controlled by no_spatial_hopping: with it set the
      // operator only acts in the time direction, i.e. it solves a set of
      // independent time-slab problems.
      if (mu == DD_TIME_DIM) return slice_active(x.gx[DD_TIME_DIM] + dist);
      return spatial_hopping;
    }
  };

  inline std::ostream &operator<<(std::ostream &out, const DDTime &arg)
  {
    const char *type_str = "unknown";
    switch (arg.dd_type) {
    case QUDA_DD_NO: type_str = "no"; break;
    case QUDA_DD_TIME_BASIC: type_str = "time_basic"; break;
    case QUDA_DD_TIME_EVEN_ODD: type_str = "time_even_odd"; break;
    default: break; // a DDTime is only ever constructed for the time-based types
    }
    out << "Time-based domain decomposition (" << type_str << ") in direction " << DD_TIME_DIM;
    out << ": block = " << arg.block_size << ", spatial = " << (arg.spatial_hopping ? "on" : "off");
    out << ", T0=" << arg.T0 << ", T1=" << arg.T1 << ", t_position=" << arg.t_position
        << ", pattern=" << arg.pattern_size;
    out << ", case = " << to_string(arg.time_case) << std::endl;
    return out;
  }

} // namespace quda
