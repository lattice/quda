#pragma once

#include "declare_enum.h"

/**
   @file domain_decomposition.h
   @brief The domain decomposition (DD) of the lattice: DDParam, the DD flags and
   the helpers used by the DD-aware operators and by the block-Schwarz solvers of
   the GCR, CA-GCR and MR preconditioners.

   See @ref domain_decomposition for the user-facing documentation.
*/

namespace quda
{

  /// The lattice direction that the time-based domain decomposition acts on.
  /// QUDA orders the lattice coordinates as x, y, z, t (see Coord and the
  /// dslash kernels, e.g. dslash_wilson.cuh), hence time is direction 3.
  constexpr int DD_TIME_DIM = 3;

  DECLARE_ENUM(DD, // name of the enum class

               reset, // No domain decomposition. It sets all flags to zero.

               red_black_type,   // Flags used by red_black
               red_active,       // if red blocks are active
               black_active,     // if black blocks are active
               no_block_hopping, // if hopping between red and black is allowed

               time_type,        // Flags used by time-based DD
               time_slices,      // number of time slices per block
               no_spatial_hopping, // if spatial hopping is disabled
               even_slices,      // if even time slices are active
               odd_slices,       // if odd time slices are active
               frozen_slices,    // if frozen time slices are active
               even_odd_split,   // if even-odd splitting is enabled
  );

  // Params for domain decompation
  struct DDParam {

    QudaDDType type = QUDA_DD_NO;
    array<bool, static_cast<int>(DD::size)> flags = {}; // the default value of all flags is 0
    array<int, QUDA_MAX_DIM> block_dim = {};            // the size of the block per direction

    // Default constructor
    DDParam() = default;

    // returns false if in use
    constexpr bool operator!() const { return type == QUDA_DD_NO; }

    // returns value of given flag
    constexpr bool is(const DD &flag) const { return flags[(int)flag]; }

    // sets given flag to true
    constexpr void set(const DD &flag)
    {
      const int f = static_cast<int>(flag);
      flags[f] = true;

      if (f == static_cast<int>(DD::reset)) {
        flags = {};
        type = QUDA_DD_NO;
      } else if (f >= static_cast<int>(DD::time_type)) {
        // Time flags have larger enum values than the red-black ones, so this
        // test must come first.  Requesting the even-odd (or frozen) split
        // selects QUDA_DD_TIME_EVEN_ODD, otherwise the basic time variant is
        // selected (never downgrading an already selected type).
        const bool even_odd = f == static_cast<int>(DD::even_odd_split) || f == static_cast<int>(DD::even_slices)
          || f == static_cast<int>(DD::odd_slices) || f == static_cast<int>(DD::frozen_slices);
        if (even_odd)
          type = QUDA_DD_TIME_EVEN_ODD;
        else if (type < QUDA_DD_TIME_BASIC)
          type = QUDA_DD_TIME_BASIC;
      } else if (f >= static_cast<int>(DD::red_black_type)) {
        type = QUDA_DD_RED_BLACK;
      }
    }

    template <typename... Args> constexpr void set(const DD &flag, const Args &...args)
    {
      set(flag);
      set(args...);
    }

    // Pretty print the args struct
    void print() const
    {
      if (not *this) {
        printfQuda("DD not in use\n");
        return;
      }
      printfQuda("Printing DDParam\n");
      const char* type_str = "unknown";
      switch (type) {
      case QUDA_DD_NO: type_str = "no"; break;
      case QUDA_DD_RED_BLACK: type_str = "red_black"; break;
      case QUDA_DD_TIME_BASIC: type_str = "time_basic"; break;
      case QUDA_DD_TIME_EVEN_ODD: type_str = "time_even_odd"; break;
      }
      printfQuda("type = %d (%s)\n", type, type_str);
      for (int i = 0; i < (int)DD::size; i++)
        printfQuda("flags[DD::%s] = %s\n", to_string((DD)i).c_str(), flags[i] ? "true" : "false");
      for (int i = 0; i < QUDA_MAX_DIM; i++) printfQuda("block_dim[%d] = %d\n", i, static_cast<int>(block_dim[i]));
    }

    // Checks if this matches to given DDParam
    template <typename F> inline bool check(const F &field, bool verbose = false) const
    {
      if (not *this) return true;

      if (type == QUDA_DD_RED_BLACK) {
        for (int i = 0; i < field.Ndim(); i++) {
          if (block_dim[i] < 0) {
            if (verbose) printfQuda("block_dim[%d] = %d is negative\n", i, block_dim[i]);
            return false;
          }
          if (block_dim[i] > 0) {
            int globalDim = comm_dim(i) * field.full_dim(i);
            if (globalDim % block_dim[i] != 0) {
              if (verbose) printfQuda("block_dim[%d] = %d does not divide %d \n", i, block_dim[i], globalDim);
              return false;
            }
            if ((globalDim / block_dim[i]) % 2 != 0) {
              if (verbose)
                printfQuda("block_dim[%d] = %d does not divide %d **evenly** \n", i, block_dim[i], globalDim);
              return false;
            }
          }
        }
        if (block_dim[0] % 2) {
          if (verbose) printfQuda("block_dim[0] = %d must be even \n", block_dim[0]);
          return false;
        }
      } else if (type == QUDA_DD_TIME_BASIC || type == QUDA_DD_TIME_EVEN_ODD) {
        // For time-based DD the operator is restricted in the time direction
        // (direction DD_TIME_DIM): the active/frozen pattern
        //
        //   [ T0 even active ][ T1 frozen ][ T0 odd active ][ T1 frozen ]
        //
        // repeats every pattern_size = 2*T0 + 2*T1 time slices.  Since there is
        // only a single user parameter, T0 and T1 are derived from it (see
        // DDTime): T0 = T1 = block_dim[DD_TIME_DIM]/2 for the even-odd split and
        // T1 = 0 for the basic variant, i.e. the pattern period is
        // 2*block_dim[DD_TIME_DIM] and block_dim[DD_TIME_DIM], respectively.
        const int T = block_dim[DD_TIME_DIM];
        if (T <= 0) {
          if (verbose) printfQuda("block_dim[%d] (time) = %d must be positive for time-based DD\n", DD_TIME_DIM, T);
          return false;
        }
        // the pattern splits the block into regions of width T0 = T1 = T/2
        if (T % 2 != 0) {
          if (verbose)
            printfQuda("block_dim[%d] (time) = %d must be even (T0 = T1 = T/2 must be integral)\n", DD_TIME_DIM, T);
          return false;
        }
        const int global_t = comm_dim(DD_TIME_DIM) * field.full_dim(DD_TIME_DIM);
        const int pattern_size = (type == QUDA_DD_TIME_EVEN_ODD ? 2 : 1) * T;
        if (global_t % pattern_size != 0) {
          if (verbose)
            printfQuda("block_dim[%d] (time) = %d does not divide global time %d (pattern size %d)\n", DD_TIME_DIM, T,
                       global_t, pattern_size);
          return false;
        }
        // Spatial dimensions must be fully connected: they are not decomposed
        // for time-based DD (a single block per direction), which is signalled
        // by a zero block size
        for (int i = 0; i < field.Ndim(); i++) {
          if (i == DD_TIME_DIM) continue;
          if (block_dim[i] > 0) {
            if (verbose)
              printfQuda("block_dim[%d] = %d should be 0 for time-based DD (spatial fully connected)\n", i,
                         block_dim[i]);
            return false;
          }
        }
      }

      return true;
    }

    // Checks if this matches to given DDParam
    inline bool match(const DDParam &dd, bool verbose = false) const
    {
      // if one of the two is not in use we return true, i.e. one of the two is a full field
      if (not *this or not dd) return true;

      // false if type does not match
      if (type != dd.type) {
        if (verbose) printfQuda("DD type do not match (%d != %d)\n", type, dd.type);
        return false;
      }

      if (type == QUDA_DD_RED_BLACK) {
        for (int i = 0; i < QUDA_MAX_DIM; i++)
          if (block_dim[i] != dd.block_dim[i]) {
            if (verbose) printfQuda("block_dim[%d] = %d != %d \n", i, block_dim[i], dd.block_dim[i]);
            return false;
          }
        if (is(DD::no_block_hopping) != dd.is(DD::no_block_hopping)) {
          if (verbose) printfQuda("no_block_hopping do not match.\n");
          return false;
        }
      } else if (type == QUDA_DD_TIME_BASIC || type == QUDA_DD_TIME_EVEN_ODD) {
        // the time decomposition is defined by the time block size, which
        // regions of the pattern are active, and whether spatial hopping is
        // enabled
        if (block_dim[DD_TIME_DIM] != dd.block_dim[DD_TIME_DIM]) {
          if (verbose) printfQuda("block_dim[%d] = %d != %d \n", DD_TIME_DIM, block_dim[DD_TIME_DIM], dd.block_dim[DD_TIME_DIM]);
          return false;
        }
        if (is(DD::no_spatial_hopping) != dd.is(DD::no_spatial_hopping)) {
          if (verbose) printfQuda("no_spatial_hopping do not match.\n");
          return false;
        }
        if (is(DD::even_slices) != dd.is(DD::even_slices) || is(DD::odd_slices) != dd.is(DD::odd_slices)
            || is(DD::frozen_slices) != dd.is(DD::frozen_slices)) {
          if (verbose) printfQuda("active/frozen time regions do not match.\n");
          return false;
        }
      }

      return true;
    }

    // Checks if this is equal to given DDParam
    inline bool operator==(const DDParam &dd) const
    {
      // if both are not in use we return true
      if (not *this and not dd) return true;

      // false if type does not match
      if (type != dd.type) return false;

      // checking all flags matches (note this should be actually type-wise)
      for (int i = 0; i < (int)DD::size; i++)
        if (flags[i] != dd.flags[i]) return false;

      // checking block_dim matches when needed
      if (type == QUDA_DD_RED_BLACK || type == QUDA_DD_TIME_BASIC || type == QUDA_DD_TIME_EVEN_ODD)
        for (int i = 0; i < QUDA_MAX_DIM; i++)
          if (block_dim[i] != dd.block_dim[i]) return false;

      return true;
    }

    inline bool operator!=(const DDParam &dd) const { return !(*this == dd); }
  };

} // namespace quda
