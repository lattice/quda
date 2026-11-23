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

  // Time-based Block DD (see arXiv:1609.02419)
  //
  // The decomposition acts on the time direction (direction DD_TIME_DIM, i.e.
  // the slowest lattice direction) and the active/frozen pattern is
  //
  //   [ T0 even active ][ T1 frozen ][ T0 odd active ][ T1 frozen ]
  //
  // i.e. it repeats every pattern_size = 2*T0 + 2*T1 time slices.  There is no
  // separate user parameter for the frozen width, so T0 and T1 are derived from
  // the time block size block_dim[DD_TIME_DIM] (which must be even, see
  // DDParam::check):
  //
  //   QUDA_DD_TIME_EVEN_ODD: T0 = T1 = block_dim[DD_TIME_DIM]/2 (period 2*T)
  //   QUDA_DD_TIME_BASIC:    T0 = block_dim[DD_TIME_DIM]/2, T1 = 0 (period T)
  //
  // Which of the three regions belongs to the active domain is controlled by the
  // DD flags, mirroring DDRedBlack:
  //
  //   even region   active if DD::even_slices is set, or if neither
  //                 DD::even_slices nor DD::odd_slices is set (both regions)
  //   odd region    active if DD::odd_slices is set, or if neither
  //                 DD::even_slices nor DD::odd_slices is set (both regions)
  //   frozen region active only if DD::frozen_slices is set
  //
  // The frozen slices hold zero (they are zeroed by the operator through isZero,
  // by projectDD and by the domain-decomposed BLAS), which is what decouples the
  // active regions from each other: a hop into a frozen slice contributes
  // nothing.  For the same reason doHopping drops the hops that lead into an
  // inactive slice, so the result does not depend on what the inactive sites
  // happen to hold.  Hence time hopping can always be left enabled.
  struct DDTime {

    const int block_size;       // block_dim[DD_TIME_DIM]: fundamental time scale
    const bool spatial_hopping; // whether hopping in the spatial directions is enabled
    const QudaDDType dd_type;   // the specific time-based DD type
    const int T0;               // width of the even/odd active regions
    const int T1;               // width of the frozen regions
    const int_fastdiv pattern_size; // total pattern size = 2*T0 + 2*T1 (fast modulo)
    const bool even_active;     // whether the even regions are active
    const bool odd_active;      // whether the odd regions are active
    const bool frozen_active;   // whether the frozen regions are active

    DDTime(const DDParam &dd) :
      block_size(dd.block_dim[DD_TIME_DIM] > 0 ? dd.block_dim[DD_TIME_DIM] : 1),
      spatial_hopping(dd.type == QUDA_DD_NO || !dd.is(DD::no_spatial_hopping)),
      dd_type(dd.type),
      T0(block_size / 2),
      // the frozen regions are as wide as the active ones (T1 is zero for the
      // basic variant, which has no inactive region at all)
      T1(dd.type == QUDA_DD_TIME_EVEN_ODD ? block_size / 2 : 0),
      pattern_size(2 * T0 + 2 * T1),
      // both the even and the odd region are active when neither of them has
      // been singled out
      even_active(dd.type == QUDA_DD_NO || dd.is(DD::even_slices) || !dd.is(DD::odd_slices)),
      odd_active(dd.type == QUDA_DD_NO || dd.is(DD::odd_slices) || !dd.is(DD::even_slices)),
      frozen_active(dd.type == QUDA_DD_NO || dd.is(DD::frozen_slices))
    {
      // Support all time-based types
      if (dd.type != QUDA_DD_NO && dd.type != QUDA_DD_TIME_BASIC && dd.type != QUDA_DD_TIME_EVEN_ODD) {
        errorQuda("Unsupported time-based DD type %d", dd.type);
      }
    }

    constexpr bool operator!() const { return false; }

    // Check if a time slice is active, i.e. whether it belongs to the domain of
    // the decomposed operator.  The pattern (period pattern_size) is split as
    //
    //   [0, T0)                  even region
    //   [T0, T0+T1)              frozen region
    //   [T0+T1, 2*T0+T1)         odd region
    //   [2*T0+T1, 2*T0+2*T1)     frozen region
    //
    // and the activity of each region is set from the DD flags (see the
    // constructor above).  For the basic variant T1 = 0, so the block is split
    // into its even and odd halves, both of which are active by default, hence
    // all time slices are active.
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
      // the neighbours across the periodic boundary (see doHopping)
      int relative_t = t % pattern_size;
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

    // Get the "omega" type for a given time slice: the two active regions of the
    // pattern, each together with the frozen slices that follow it
    // omega_0: even + frozen regions (relative_t in [0, T0+T1))
    // omega_1: odd + frozen regions (relative_t in [T0+T1, pattern_size))
    template <typename Coord> __host__ __device__ int getOmegaType(const Coord &x) const
    {
      if (dd_type != QUDA_DD_TIME_EVEN_ODD || pattern_size <= 0) return 0; // no omega splitting for basic

      int relative_t = x.gx[DD_TIME_DIM] % pattern_size;
      if (relative_t < 0) relative_t += pattern_size;

      if (relative_t < T0 + T1) return 0; // omega_0: even + frozen
      return 1;                           // omega_1: odd + frozen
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
    out << ", T0=" << arg.T0 << ", T1=" << arg.T1 << ", pattern=" << arg.pattern_size;
    out << ", active regions: even=" << (arg.even_active ? "yes" : "no") << " odd=" << (arg.odd_active ? "yes" : "no")
        << " frozen=" << (arg.frozen_active ? "yes" : "no") << std::endl;
    return out;
  }

} // namespace quda
