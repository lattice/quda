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
    template <typename DDArg, typename Arg> constexpr bool commDim(int d, const DDArg &dd, const Arg &arg) const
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
    template <typename Coord> constexpr bool block_parity(const Coord &x) const
    {
      int block_parity = 0;
      for (int i = 0; i < x.size(); i++) {
        if (block_dim[i] > 0) block_parity += x.gx[i] / block_dim[i];
      }
      return block_parity % 2 == 1;
    }

    template <typename Coord> constexpr bool on_border(const Coord &x, int mu, int dist) const
    {
      if (block_dim[mu] == 0) return false;
      int x_mu = x.gx[mu] + dist;
      if (x_mu < 0) x_mu += x.gDim[mu];
      if (x_mu >= x.gDim[mu]) x_mu -= x.gDim[mu];
      return x.gx[mu] / block_dim[mu] != x_mu / block_dim[mu];
    }

    template <typename Coord> constexpr bool isZero(const Coord &x) const
    {
      bool is_black = block_parity(x);
      bool is_red = !is_black;

      if (is_red && red_active) return false;
      if (is_black && black_active) return false;
      return true;
    }

    template <typename Coord> constexpr bool doHopping(const Coord &x, int mu, int dist) const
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

  // Time-based Block DD (arXiv:1609.02419)
  // Decomposition: T0 (even) + T1 (frozen) + T0 (odd) + T1 (frozen) = 2*T0 + 2*T1
  // Supports:
  // - TIME_BASIC: All time slices active (simpler case)
  // - TIME_EVEN_ODD: Even+odd regions separated by frozen regions (omega_0, omega_1)
  struct DDTime {

    const int_fastdiv block_dim[QUDA_MAX_DIM];
    const int num_time_blocks;
    const int time_block_size;
    const bool spatial_hopping;
    const QudaDDType dd_type;  // Store the specific DD type
    const int T0;              // Width of even/odd active regions
    const int T1;              // Width of frozen regions
    const int pattern_size;    // Total pattern size = 2*T0 + 2*T1

    DDTime(const DDParam &dd) :
      block_dim {dd.block_dim[0], dd.block_dim[1], dd.block_dim[2], dd.block_dim[3]},
      num_time_blocks(dd.block_dim[0] > 0 ? (comm_dim(0) * dd.block_dim[0]) / dd.block_dim[0] : 1),
      time_block_size(dd.block_dim[0] > 0 ? dd.block_dim[0] : 1),
      spatial_hopping(dd.type == QUDA_DD_NO || !dd.is(DD::no_spatial_hopping)),
      dd_type(dd.type),
      T0(dd.block_dim[0] > 0 ? dd.block_dim[0] / 2 : 0),  // T0 is half the block size for even/odd pattern
      T1(0),  // T1 will be set based on pattern requirements
      pattern_size(2 * T0 + 2 * T1)
    {
      // Support all time-based types
      if (dd.type != QUDA_DD_NO && dd.type != QUDA_DD_TIME_BASIC
          && dd.type != QUDA_DD_TIME_EVEN_ODD) {
        errorQuda("Unsupported time-based DD type %d", dd.type);
      }

      // For TIME_EVEN_ODD, verify the pattern 2*T0 + 2*T1 divides time extent
      if (dd.type == QUDA_DD_TIME_EVEN_ODD) {
        int global_t = comm_dim(0) * dd.block_dim[0];
        if (global_t % pattern_size != 0) {
          errorQuda("Pattern size %d (2*T0+2*T1) must divide global time %d", pattern_size, global_t);
        }
      }
    }

    constexpr bool operator!() const { return false; }

    // Check if a time slice is active based on DD type
    // For TIME_EVEN_ODD: 
    // - T0 even slices (active)
    // - T1 frozen slices (inactive)  
    // - T0 odd slices (active)
    // - T1 frozen slices (inactive)
    template <typename Coord> constexpr bool isActive(const Coord &x) const
    {
      int t = x.gx[0];
      int global_t = x.gDim[0] * comm_dim(0);
      int relative_t = t % pattern_size;

      switch (dd_type) {
      case QUDA_DD_TIME_BASIC:
        // Basic: all time slices active
        return true;

      case QUDA_DD_TIME_EVEN_ODD:
        // Even+odd regions are active, frozen regions are inactive
        // Pattern: [0..T0-1] even active, [T0..T0+T1-1] frozen, [T0+T1..2*T0+T1-1] odd active, [2*T0+T1..2*T0+2*T1-1] frozen
        if (relative_t < T0) return true;          // Even active region
        if (relative_t < T0 + T1) return false;    // Frozen region
        if (relative_t < 2*T0 + T1) return true;   // Odd active region
        return false;                              // Frozen region

      default:
        return true;
      }
    }

    // Whether comms are required along given direction
    template <typename DDArg, typename Arg> constexpr bool commDim(int d, const DDArg &dd, const Arg &arg) const
    {
      if (d == 0) {
        // Time direction communication needed
        return true;
      } else {
        // Spatial directions
        if (block_dim[d] == 0 || !spatial_hopping) return false;
        return arg.dim[d] % block_dim[d] == 0;
      }
    }

    // Compute time block index (for block decomposition)
    template <typename Coord> constexpr int time_block_index(const Coord &x) const
    { return time_block_size > 0 ? x.gx[0] / time_block_size : 0; }

    // Get the "omega" type for a given time slice
    // omega_0: even slices + frozen (t % pattern_size in [0, T0) or [T0, T0+T1))
    // omega_1: odd slices + frozen (t % pattern_size in [T0+T1, 2*T0+T1) or [2*T0+T1, 2*T0+2*T1))
    template <typename Coord> constexpr int getOmegaType(const Coord &x) const
    {
      int t = x.gx[0];
      int relative_t = t % pattern_size;

      if (dd_type != QUDA_DD_TIME_EVEN_ODD) return 0;  // No omega splitting for basic

      if (relative_t < T0 + T1) return 0;  // omega_0: even + frozen
      return 1;                             // omega_1: odd + frozen
    }

    // Whether field at given coord is zero
    template <typename Coord> constexpr bool isZero(const Coord &x) const
    { return !isActive(x); }

    // Whether do hopping with field at neighboring coord
    template <typename Coord> constexpr bool doHopping(const Coord &x, int mu, int dist) const
    {
      if (mu > 0) return spatial_hopping;

      if (time_block_size <= 0) return true;

      int current = x.gx[0] / time_block_size;
      int next = x.gx[0] + dist;
      int global_t = comm_dim(0) * x.gDim[0];
      if (next < 0) next += global_t;
      if (next >= global_t) next -= global_t;
      int next_block = next / time_block_size;

      // Allow hopping within same block or to adjacent blocks
      bool within_block = (next_block == current);
      bool adjacent_block = (next_block == current + 1) || (next_block == current - 1);

      // Check if both blocks have active slices
      if (within_block || adjacent_block) {
        if (isActive(x)) return true;
      }

      return false;
    }
  };

  inline std::ostream &operator<<(std::ostream &out, const DDTime &arg)
  {
    const char* type_str = "unknown";
    switch (arg.dd_type) {
    case QUDA_DD_TIME_BASIC: type_str = "time_basic"; break;
    case QUDA_DD_TIME_EVEN_ODD: type_str = "time_even_odd"; break;
    }
    out << "Time-based domain decomposition (" << type_str << "): block = " << arg.time_block_size;
    out << ", blocks = " << arg.num_time_blocks;
    out << ", spatial = " << (arg.spatial_hopping ? "on" : "off");
    out << ", T0=" << arg.T0 << ", T1=" << arg.T1 << ", pattern=" << arg.pattern_size << std::endl;
    return out;
  }

} // namespace quda
