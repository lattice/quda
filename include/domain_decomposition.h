#pragma once

#include <limits>

#include <quda.h>

#include "declare_enum.h"

/**
   @file domain_decomposition.h
   @brief The domain decomposition (DD) of the lattice: DDParam, the DD flags, the
   helpers used by the DD-aware operators and by the block-Schwarz solvers of the
   GCR, CA-GCR and MR preconditioners, and the conversion of the decomposition as
   the public interface describes it (QudaDDParam, see QudaInvertParam::dd).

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

               time_type,          // Flags used by time-based DD
               time_slices,        // if the basic time variant (all slices active) is requested
               no_spatial_hopping, // if spatial hopping is disabled
  );

  /**
     @brief Which regions of the time-based DD pattern

       [ even T0 ][ frozen T1 ][ odd T0 ][ frozen T1 ]

     belong to the decomposed domain, i.e. the "cases" of the time-based DD (see
     DDParam::time_case).  The first four are the cases the block-Schwarz solvers
     invert (see time_schwarz_dd_param); even_odd and all are the two selections
     that are not one of those four cases.

     The values are the numbers the solvers and the command line use to select the
     time regions (see QudaInvertParam::schwarz_blocks and --dd-regions), i.e.
     0 = even_odd, 1 = even, 2 = odd, 3 = omega0 and 4 = omega1; only all (the
     basic variant, which has no frozen region) has no solver-side equivalent.

     The cases are named after the regions of the pattern: even and odd are its
     active regions and omega0/omega1 are its omega splitting (arXiv:1609.02419),
     i.e. one active region together with the frozen regions on either side of it.
     Since the two omega domains overlap (they share the frozen regions), omega0
     and omega1 are a decomposition for additive (overlapping) cycles only: a
     multiplicative cycle needs disjoint regions, i.e. even_odd (or even and odd
     one after the other, see time_schwarz_dd_param).

     Note that omega0 coincides with even (and omega1 with odd) when the frozen
     width is zero: the omega cases need a positive DDParam::time_frozen_width to
     differ from them.
  */
  DECLARE_ENUM(DDTimeCase, // the region selection of the time-based DD
               even_odd,   // 0: the even and the odd regions (the frozen ones are inactive)
               even,       // 1: only the even regions: active [ even T0 ]
               odd,        // 2: only the odd regions: active [ odd T0 ]
               omega0,     // 3: omega_0 = [ frozen T1 ][ even T0 ][ frozen T1 ]
               omega1,     // 4: omega_1 = [ frozen T1 ][ odd T0 ][ frozen T1 ]
               all,        // 5: all time slices (the basic variant, which has T1 = 0)
  );

  // Params for domain decompation
  struct DDParam {

    QudaDDType type = QUDA_DD_NO;
    array<bool, static_cast<int>(DD::size)> flags = {}; // the default value of all flags is 0
    array<int, QUDA_MAX_DIM> block_dim = {};            // the size of the block per direction

    // Additional parameters of the time-based DD (ignored by the other types).
    // The pattern is
    //
    //   [ even T0 ][ frozen T1 ][ odd T0 ][ frozen T1 ]
    //
    // with period 2*(T0 + T1), where the active (even and odd) regions are
    // T0 = block_dim[DD_TIME_DIM] slices wide and the frozen regions are
    // T1 = time_frozen_width slices wide (T1 = 0 for the basic variant, which has
    // no frozen region).  The pattern starts at the global time time_offset.
    int time_frozen_width = 0; // T1: width of the frozen regions (even-odd variant only)
    int time_offset = 0;       // t_position: global time the pattern starts at

    // Which regions of the pattern are part of the decomposed domain: this is the
    // region selector of the time-based DD and the only place the region selection
    // is stored (use set_time_case to select a case, which also selects the
    // variant: DDTimeCase::all is the basic one, every other case the even-odd
    // one).  The solvers select the case through QudaInvertParam::schwarz_blocks
    // (see time_schwarz_dd_param) and DDTime turns it into the active/frozen
    // region flags of the pattern.
    DDTimeCase time_case = DDTimeCase::all;

    // Default constructor
    DDParam() = default;

    // returns false if in use
    constexpr bool operator!() const { return type == QUDA_DD_NO; }

    // returns value of given flag
    constexpr bool is(const DD &flag) const { return flags[(int)flag]; }

    // selects which regions of the time-based DD pattern are part of the
    // decomposed domain and the variant that goes with the selection
    constexpr void set_time_case(DDTimeCase c)
    {
      time_case = c;
      // the region selection selects the variant: the basic variant has no frozen
      // region (all of its time slices are active), the even-odd one is the
      // pattern described by DDParam
      type = c == DDTimeCase::all ? QUDA_DD_TIME_BASIC : QUDA_DD_TIME_EVEN_ODD;
    }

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
        // test must come first.  DD::time_slices requests the basic variant, i.e.
        // all time slices active (the region selection of the time-based DD is
        // DDParam::time_case, which the other time flags leave untouched)
        if (f == static_cast<int>(DD::time_slices)) {
          set_time_case(DDTimeCase::all);
        } else if (type < QUDA_DD_TIME_BASIC) {
          // a time flag was set without a region selection: keep the case the
          // decomposition was given (the default is all slices active)
          set_time_case(time_case);
        }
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
      case QUDA_DD_INVALID: type_str = "invalid"; break;
      }
      printfQuda("type = %d (%s)\n", type, type_str);
      for (int i = 0; i < (int)DD::size; i++)
        printfQuda("flags[DD::%s] = %s\n", to_string((DD)i).c_str(), flags[i] ? "true" : "false");
      for (int i = 0; i < QUDA_MAX_DIM; i++) printfQuda("block_dim[%d] = %d\n", i, static_cast<int>(block_dim[i]));
      if (type == QUDA_DD_TIME_BASIC || type == QUDA_DD_TIME_EVEN_ODD)
        printfQuda("time_case = %d (%s), T0 = %d, T1 = %d, time_offset = %d\n", static_cast<int>(time_case),
                   to_string(time_case).c_str(), block_dim[DD_TIME_DIM], time_frozen_width, time_offset);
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
        //   [ even T0 ][ frozen T1 ][ odd T0 ][ frozen T1 ]
        //
        // repeats every pattern_size = 2*(T0 + T1) time slices, where the width of
        // the active (even and odd) regions is the time block size
        // T0 = block_dim[DD_TIME_DIM] and the width of the frozen regions is the
        // independent parameter T1 = time_frozen_width.  The basic variant has no
        // frozen region (T1 = 0) and therefore has to keep time_frozen_width at
        // zero.  The pattern starts at the global time time_offset.  The pattern
        // must divide the global time extent: the region labels are period labels,
        // so a consistent labelling across the periodic boundary requires the
        // period to divide the extent.
        // the region selection and the variant must agree: the basic variant is
        // the one with all time slices active, every other case is the even-odd
        // pattern (see set_time_case)
        if ((type == QUDA_DD_TIME_BASIC) != (time_case == DDTimeCase::all)) {
          if (verbose) printfQuda("type %d does not match the time case %s\n", type, to_string(time_case).c_str());
          return false;
        }
        const int T0 = block_dim[DD_TIME_DIM];
        if (T0 <= 0) {
          if (verbose) printfQuda("block_dim[%d] (time) = %d must be positive for time-based DD\n", DD_TIME_DIM, T0);
          return false;
        }
        if (time_frozen_width < 0) {
          if (verbose) printfQuda("time_frozen_width = %d must be non-negative\n", time_frozen_width);
          return false;
        }
        if (type == QUDA_DD_TIME_BASIC && time_frozen_width != 0) {
          if (verbose)
            printfQuda("time_frozen_width = %d must be zero for the basic variant (it has no frozen region)\n",
                       time_frozen_width);
          return false;
        }
        const int T1 = type == QUDA_DD_TIME_EVEN_ODD ? time_frozen_width : 0;
        const int global_t = comm_dim(DD_TIME_DIM) * field.full_dim(DD_TIME_DIM);
        const int pattern_size = 2 * (T0 + T1);
        if (global_t % pattern_size != 0) {
          if (verbose)
            printfQuda("time block size %d with frozen width %d (pattern size %d) does not divide global time %d\n", T0,
                       T1, pattern_size, global_t);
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

    /**
       @brief Whether the time slice at global time @a t belongs to the active
       domain of this time-based decomposition.

       This is the host-side counterpart of the site test the time-based DD
       kernels use (DDTime::slice_active, see domain_decomposition_helper.cuh):
       relative to the start of the pattern (time_offset) and with period
       2*(T0 + T1), the pattern is split as

         [0, T0)                  even region
         [T0, T0+T1)              frozen region
         [T0+T1, 2*T0+T1)         odd region
         [2*T0+T1, 2*T0+2*T1)     frozen region

       where T0 = block_dim[DD_TIME_DIM] is the width of the active regions and
       T1 = time_frozen_width the width of the frozen ones (T1 = 0 for the basic
       variant, which has no frozen region).  The case selects which of the
       regions are active (see DDTimeCase): the even, the odd or (for the omega
       cases) one of the two together with the frozen regions on either side of
       it.

       A decomposition that is not time-based (or not in use) has every slice
       active.

       @param[in] t Global time coordinate
       @return true if the slice is inside the active domain
     */
    bool time_slice_active(int t) const
    {
      if (type != QUDA_DD_TIME_BASIC && type != QUDA_DD_TIME_EVEN_ODD) return true; // no time decomposition
      const int T0 = block_dim[DD_TIME_DIM];
      const int T1 = type == QUDA_DD_TIME_EVEN_ODD ? time_frozen_width : 0;
      const int pattern_size = 2 * (T0 + T1);
      if (pattern_size <= 0) return true;

      const bool even_active = time_case != DDTimeCase::odd && time_case != DDTimeCase::omega1;
      const bool odd_active = time_case != DDTimeCase::even && time_case != DDTimeCase::omega0;
      const bool frozen_active
        = time_case == DDTimeCase::omega0 || time_case == DDTimeCase::omega1 || time_case == DDTimeCase::all;

      // the modulo maps any time coordinate onto the pattern period, including
      // the neighbours across the periodic boundary (see DDTime::doHopping)
      int relative_t = (t - time_offset) % pattern_size;
      if (relative_t < 0) relative_t += pattern_size;

      if (relative_t < T0) return even_active;         // even region
      if (relative_t < T0 + T1) return frozen_active;  // frozen region
      if (relative_t < 2 * T0 + T1) return odd_active; // odd region
      return frozen_active;                            // frozen region
    }

    /**
       @brief The fraction of the lattice this decomposition leaves active.

       It is the fraction of the *sites*: the pattern of the time-based DD is a
       union of whole time slices, so it is the width-weighted fraction of the
       slices of one period (see time_slice_active), while the blocks of the
       red-black DD alternate in colour (see DDParam::check), i.e. an active block
       colour holds half of the sites each.  A decomposition that is not in use,
       or keeps every site active, returns 1.

       This is the fraction the inactive sites contribute to the MILC heavy-quark
       residual (see hq_residual_active) and the one the full-lattice residual of a
       decomposed solve is of the order of the square root of (the inactive sites
       hold the source and no solution, see solve() in lib/solve.cpp).

       @return The active fraction of the sites, in [0, 1]
     */
    double active_fraction() const
    {
      if (type == QUDA_DD_TIME_BASIC || type == QUDA_DD_TIME_EVEN_ODD) {
        const int T0 = block_dim[DD_TIME_DIM];
        const int T1 = type == QUDA_DD_TIME_EVEN_ODD ? time_frozen_width : 0;
        const int pattern_size = 2 * (T0 + T1);
        if (pattern_size <= 0) return 1.0; // no pattern: every slice is active

        // the region selection, classified as in time_slice_active
        const bool even_active = time_case != DDTimeCase::odd && time_case != DDTimeCase::omega1;
        const bool odd_active = time_case != DDTimeCase::even && time_case != DDTimeCase::omega0;
        const bool frozen_active
          = time_case == DDTimeCase::omega0 || time_case == DDTimeCase::omega1 || time_case == DDTimeCase::all;

        int active = 0;
        if (even_active) active += T0;
        if (frozen_active) active += 2 * T1;
        if (odd_active) active += T0;
        return static_cast<double>(active) / pattern_size;
      }

      if (type == QUDA_DD_RED_BLACK) {
        // the two block colours alternate, so each of them holds half of the sites
        const int colours = (is(DD::red_active) ? 1 : 0) + (is(DD::black_active) ? 1 : 0);
        return 0.5 * colours;
      }

      return 1.0; // no decomposition
    }

    /**
       @brief Whether the operator of this decomposition differs from the
       undecomposed one, i.e. whether it drops hops.

       Every hop out of the active domain is dropped (the operator only hops within
       its active regions, see DDTime::doHopping and DDRedBlack::doHopping) and so
       is the hopping between the blocks of the red-black DD (no_block_hopping,
       which the solvers request).  Only a decomposition that keeps every site
       active *and* every hop is the undecomposed operator: the time-based pattern
       that leaves no slice inactive (the basic variant, or the even-odd one whose
       selection keeps both regions with an empty frozen region) has adjacent
       active regions, so a hop between two active slices is never dropped, and a
       red-black decomposition whose both block colours are active keeps every hop
       unless no_block_hopping is set.  Spatial hopping that is switched off
       (DD::no_spatial_hopping) drops hops by definition.

       @return true if the operator drops at least one hop
     */
    bool drops_hopping() const
    {
      if (is(DD::no_spatial_hopping)) return true; // the spatial hopping is off

      if (type == QUDA_DD_RED_BLACK) return is(DD::no_block_hopping) || active_fraction() < 1.0;

      // the time-based DD (and a decomposition that is not in use, whose fraction
      // is 1) drops a hop iff a time slice is inactive
      return (type == QUDA_DD_TIME_BASIC || type == QUDA_DD_TIME_EVEN_ODD) && active_fraction() < 1.0;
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
        // the time decomposition is defined by the active width (the time block
        // size), the frozen width and the pattern offset, which regions of the
        // pattern are active (the case), and whether spatial hopping is enabled
        if (block_dim[DD_TIME_DIM] != dd.block_dim[DD_TIME_DIM]) {
          if (verbose) printfQuda("block_dim[%d] = %d != %d \n", DD_TIME_DIM, block_dim[DD_TIME_DIM], dd.block_dim[DD_TIME_DIM]);
          return false;
        }
        if (time_frozen_width != dd.time_frozen_width) {
          if (verbose) printfQuda("time_frozen_width = %d != %d \n", time_frozen_width, dd.time_frozen_width);
          return false;
        }
        if (time_offset != dd.time_offset) {
          if (verbose) printfQuda("time_offset = %d != %d \n", time_offset, dd.time_offset);
          return false;
        }
        if (is(DD::no_spatial_hopping) != dd.is(DD::no_spatial_hopping)) {
          if (verbose) printfQuda("no_spatial_hopping do not match.\n");
          return false;
        }
        if (time_case != dd.time_case) {
          if (verbose)
            printfQuda("time case %s != %s\n", to_string(time_case).c_str(), to_string(dd.time_case).c_str());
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

      // checking the additional time-based DD parameters matches when needed
      if (type == QUDA_DD_TIME_BASIC || type == QUDA_DD_TIME_EVEN_ODD)
        if (time_frozen_width != dd.time_frozen_width || time_offset != dd.time_offset || time_case != dd.time_case)
          return false;

      return true;
    }

    inline bool operator!=(const DDParam &dd) const { return !(*this == dd); }
  };

  /**
     @brief The MILC heavy-quark residual of a decomposed solve, measured on the
     active domain of its decomposition.

     HeavyQuarkResidualNorm reduces the per-site ratio ||r(x)||^2/||x(x)||^2 to its
     average over the sites of the lattice (see HeavyQuarkResidualNorm_ in
     kernels/reduce_core.cuh).  The ratio is not defined on a site whose solution
     is zero, where it contributes a hard-wired 1.0 instead, and the fields of a
     decomposed solve are zero on every inactive site (the operator zeroes its
     output there and so does every BLAS write, see @ref domain_decomposition):
     the inactive sites therefore add their fraction of the lattice to the
     average, i.e. the value a solve of the decomposed operator reports saturates
     at the square root of the inactive fraction - exactly that for a converged
     solve, whose active sites contribute nothing - whatever the solve did on the
     active domain.  Take the inactive sites out and average over the active ones:

       hq_active^2 = (hq^2 - (1 - f)) / f

     with f = DDParam::active_fraction: the sum the average is formed of is the one
     of the active sites plus the hard-wired 1.0 of every inactive site, so
     removing the latter and dividing by the active fraction gives the residual of
     the system the solve inverted.  The subtraction is a difference of two numbers
     of order 1 - f, so it resolves the squared residual of the active sites,
     f * hq_active^2, only down to the rounding of that difference, eps * (1 - f)
     (see the floor below): a converged solve, whose active residual is below it,
     has no measurable one and is reported as zero, i.e. as converged on the active
     domain.  Above the floor the arithmetic is accurate to eps / (f * hq_active^2)
     relative, e.g. to eight digits for an active residual of 1e-8.

     @param[in] dd Decomposition the solve acted on
     @param[in] hq2 Squared heavy-quark residual of the whole lattice, i.e. the
                    third entry of quda::blas::HeavyQuarkResidualNorm
     @return The squared heavy-quark residual of the active domain
   */
  inline double hq_residual_active(const DDParam &dd, double hq2)
  {
    const double active = dd.active_fraction();
    if (active >= 1.0) return hq2; // every site is active: nothing to take out
    if (active <= 0.0) return 0.0; // no active site: no system to measure

    // The rounding of the subtraction is a relative eps of the terms it is formed
    // of, the inactive fraction of the average and f * hq_active^2, i.e. of order
    // 1 - f: the difference resolves the active contribution only if it is larger
    // than eps * (1 - f).  Since hq2 >= 1 - f (the hard-wired 1.0 of the inactive
    // sites) and the difference is divided by f, this is the floor below: a
    // converged solve is reported as zero instead of as the rounding noise of the
    // difference.
    const double floor = 2.0 * std::numeric_limits<double>::epsilon() * (1.0 - active) / active;

    const double residual = (hq2 - (1.0 - active)) / active;
    return residual > floor ? residual : 0.0; // the inactive sites can hold the whole average
  }

  // ---------------------------------------------------------------------------
  // The decomposition as the public interface describes it (QudaDDParam in
  // quda.h, see @ref domain_decomposition)
  // ---------------------------------------------------------------------------

  /// QudaDDTimeCase mirrors DDTimeCase: its values are the region numbers the
  /// solvers, the command line and the interface use (see DDTimeCase), so the two
  /// have to agree.  These assertions keep them in sync.
  static_assert(static_cast<int>(QUDA_DD_TIME_CASE_EVEN_ODD) == static_cast<int>(DDTimeCase::even_odd));
  static_assert(static_cast<int>(QUDA_DD_TIME_CASE_EVEN) == static_cast<int>(DDTimeCase::even));
  static_assert(static_cast<int>(QUDA_DD_TIME_CASE_ODD) == static_cast<int>(DDTimeCase::odd));
  static_assert(static_cast<int>(QUDA_DD_TIME_CASE_OMEGA0) == static_cast<int>(DDTimeCase::omega0));
  static_assert(static_cast<int>(QUDA_DD_TIME_CASE_OMEGA1) == static_cast<int>(DDTimeCase::omega1));
  static_assert(static_cast<int>(QUDA_DD_TIME_CASE_ALL) == static_cast<int>(DDTimeCase::all));

  /// @brief DDTimeCase of the public QudaDDTimeCase @a c (the values agree, see
  /// the assertions above)
  constexpr DDTimeCase dd_time_case(QudaDDTimeCase c) { return static_cast<DDTimeCase>(c); }

  /// @brief QudaDDTimeCase of the DDTimeCase @a c
  constexpr QudaDDTimeCase quda_dd_time_case(DDTimeCase c) { return static_cast<QudaDDTimeCase>(c); }

  /**
     @brief Validate the decomposition a user requested through the interface
     (QudaDDParam, i.e. QudaInvertParam::dd), erroring out if QUDA cannot build it.

     This checks what can be checked without a lattice: that the type is known and
     that the type and the case agree (the basic variant has every time slice
     active, see set_time_case) for the time-based types, whose members the other
     types ignore, that the block sizes are non-negative and describe a
     decomposition (a time-based one acts on the time direction only, a red-black
     one needs at least one positive block size and an active block colour), and
     that the frozen width of the time-based decomposition is consistent with its
     variant.  Whether a decomposition fits the lattice (i.e. whether the block
     sizes and the pattern divide the extents, including the MPI partition) is
     checked by DDParam::check, which needs a field.

     A QudaDDParam with `type == QUDA_DD_NO` is always valid: it is the request for
     no decomposition, in which case the remaining members are ignored.

     @param[in] dd Decomposition as the interface describes it
  */
  inline void check_dd_param(const QudaDDParam &dd)
  {
    if (dd.type == QUDA_DD_NO) return; // no decomposition: the other members are ignored

    if (dd.type != QUDA_DD_RED_BLACK && dd.type != QUDA_DD_TIME_BASIC && dd.type != QUDA_DD_TIME_EVEN_ODD)
      errorQuda("Invalid domain decomposition type %d (see QudaDDType)", static_cast<int>(dd.type));

    if (dd.type == QUDA_DD_RED_BLACK) {
      if (dd.red_active != QUDA_BOOLEAN_TRUE && dd.black_active != QUDA_BOOLEAN_TRUE)
        errorQuda("A red-black domain decomposition needs an active block colour, i.e. red_active and/or black_active "
                  "set to QUDA_BOOLEAN_TRUE (a zero-initialised request has QUDA_BOOLEAN_FALSE in both members; "
                  "newQudaInvertParam() sets both)");
      bool decomposed = false;
      for (int i = 0; i < QUDA_MAX_DIM; i++) {
        if (dd.block_dim[i] < 0) errorQuda("Invalid block_dim[%d] = %d (must be non-negative)", i, dd.block_dim[i]);
        decomposed = decomposed || dd.block_dim[i] > 0;
      }
      if (!decomposed) errorQuda("A red-black domain decomposition needs a positive block size");
      return;
    }

    // the time-based decomposition is the one of DDTime: its pattern has to be
    // well defined (a positive active width T0), it acts on the time direction
    // only (the spatial directions are fully connected) and its variant has to
    // agree with the region selection (the basic variant has every time slice
    // active, while the even-odd one selects a region set)
    if ((dd.type == QUDA_DD_TIME_BASIC) != (dd.time_case == QUDA_DD_TIME_CASE_ALL))
      errorQuda("The time case %d does not match the variant of the time-based domain decomposition (the basic variant is "
                "QUDA_DD_TIME_CASE_ALL, while the even-odd one needs one of the four region cases)",
                static_cast<int>(dd.time_case));
    switch (dd.time_case) {
    case QUDA_DD_TIME_CASE_EVEN_ODD:
    case QUDA_DD_TIME_CASE_EVEN:
    case QUDA_DD_TIME_CASE_ODD:
    case QUDA_DD_TIME_CASE_OMEGA0:
    case QUDA_DD_TIME_CASE_OMEGA1:
    case QUDA_DD_TIME_CASE_ALL: break;
    default: errorQuda("Invalid time region selection %d (see QudaDDTimeCase)", static_cast<int>(dd.time_case));
    }
    if (dd.block_dim[DD_TIME_DIM] <= 0)
      errorQuda("The time-based domain decomposition needs a positive time block size, i.e. a positive time entry "
                "(block_dim[%d] = %d) (a block size is <x y z t> and the time entry selects the time-based "
                "decomposition)",
                DD_TIME_DIM, dd.block_dim[DD_TIME_DIM]);
    for (int i = 0; i < QUDA_MAX_DIM; i++) {
      if (i == DD_TIME_DIM) continue;
      if (dd.block_dim[i] != 0)
        errorQuda("The time-based domain decomposition cannot be combined with spatial blocks (block_dim[%d] = %d); "
                  "the red-black block decomposition needs a zero time entry instead",
                  i, dd.block_dim[i]);
    }
    if (dd.time_frozen_width < 0)
      errorQuda("Invalid time_frozen_width %d (must be non-negative)", dd.time_frozen_width);
    if (dd.type == QUDA_DD_TIME_BASIC && dd.time_frozen_width != 0)
      errorQuda("The basic domain decomposition has no frozen region, so time_frozen_width must be zero (got %d)",
                dd.time_frozen_width);
  }

  /**
     @brief The DDParam of the decomposition a user requested through the
     interface (QudaDDParam, i.e. QudaInvertParam::dd).

     The flags of the DDParam are derived from the public members, so that a
     decomposition given through the interface and one set up from the flags are
     the same thing (DDParam::match and DDParam::operator== compare them member by
     member).  check_dd_param() validates the request first.

     @param[in] dd Decomposition as the interface describes it
     @return The DDParam of the request (the default DDParam if none was requested)
  */
  inline DDParam dd_param(const QudaDDParam &dd)
  {
    check_dd_param(dd);
    if (dd.type == QUDA_DD_NO) return DDParam(); // no decomposition was requested

    DDParam out;
    for (int i = 0; i < QUDA_MAX_DIM; i++) out.block_dim[i] = dd.block_dim[i];

    if (dd.type == QUDA_DD_RED_BLACK) {
      out.set(DD::reset, DD::red_black_type);
      // which block colours are active is the region selection of the red-black DD
      if (dd.red_active == QUDA_BOOLEAN_TRUE) out.set(DD::red_active);
      if (dd.black_active == QUDA_BOOLEAN_TRUE) out.set(DD::black_active);
      if (dd.no_block_hopping == QUDA_BOOLEAN_TRUE) out.set(DD::no_block_hopping);
    } else if (dd.type == QUDA_DD_TIME_BASIC || dd.type == QUDA_DD_TIME_EVEN_ODD) {
      // the region selection also selects the variant, so setting the case is all
      // that is needed for the type (see set_time_case); the pattern parameters of
      // the basic variant are zero (see check_dd_param)
      out.set(DD::reset);
      out.set_time_case(dd_time_case(dd.time_case));
      if (dd.no_spatial_hopping == QUDA_BOOLEAN_TRUE) out.set(DD::no_spatial_hopping);
      out.time_frozen_width = dd.time_frozen_width;
      out.time_offset = dd.time_offset;
    }

    return out;
  }

  /**
     @brief The decomposition an interface call acts on: the request of
     QudaInvertParam::dd or, if it is switched on, the block-local red-black request
     of QudaInvertParam::dd_enable (see the two descriptions in quda.h and
     @ref domain_decomposition).

     The block-local request is the shorthand the domain-decomposed operators of
     the qcd library use (see _setQudaDD of that library): the block size is
     dd_block_size, the hopping between the blocks of the two colours is switched
     off (so that the blocks are independent, i.e. the operator is the one of the
     block-local, Schwarz, problem) and both block colours are part of the
     decomposition, since which of them the input is read from and the output is
     written to is a property of the two fields of the call and not of the request
     itself (QudaDDParam describes one domain, see dd_field_request).

     The block-local request therefore describes the same decomposition as a
     QudaDDParam with `type = QUDA_DD_RED_BLACK`, `block_dim = dd_block_size`,
     `no_block_hopping = QUDA_BOOLEAN_TRUE` and both block colours active, which is
     what the solvers act on; the operators additionally restrict the input and the
     output to the two colours of dd_color (see dd_field_request).

     @param[in] param Parameters of the call
     @return The request of the call, as a QudaDDParam (the default request, i.e.
             no decomposition, if neither member requests one)
   */
  inline QudaDDParam dd_request(const QudaInvertParam &param)
  {
    if (!param.dd_enable) return param.dd; // no block-local request: QudaInvertParam::dd

    // the block sizes of the block-local request: the same checks the interface
    // applies to QudaDDParam::block_dim, but named after the members that carry
    // them here, so that a request without a block size is rejected with the
    // member that is missing
    bool decomposed = false;
    for (int i = 0; i < QUDA_MAX_DIM; i++) {
      if (param.dd_block_size[i] < 0)
        errorQuda("Invalid QudaInvertParam::dd_block_size[%d] = %d (must be non-negative)", i, param.dd_block_size[i]);
      decomposed = decomposed || param.dd_block_size[i] > 0;
    }
    if (!decomposed)
      errorQuda("QudaInvertParam::dd_enable is set, but QudaInvertParam::dd_block_size has no positive entry (a "
                "block-local decomposition needs a block size)");
    if (param.dd_color != QUDA_DD_COLOR_RED_RED && param.dd_color != QUDA_DD_COLOR_RED_BLACK
        && param.dd_color != QUDA_DD_COLOR_BLACK_RED && param.dd_color != QUDA_DD_COLOR_BLACK_BLACK)
      errorQuda("Invalid QudaInvertParam::dd_color %d (see QudaDomainDecompositionColor)",
                static_cast<int>(param.dd_color));

    QudaDDParam out = {};
    out.type = QUDA_DD_RED_BLACK;
    for (int i = 0; i < QUDA_MAX_DIM; i++) out.block_dim[i] = param.dd_block_size[i];
    // both colours are part of the decomposition: which of them the input comes
    // from and the output goes to is selected per field (see dd_field_request)
    out.red_active = QUDA_BOOLEAN_TRUE;
    out.black_active = QUDA_BOOLEAN_TRUE;
    // the block-local operator: the hopping between the blocks of the two colours
    // is switched off, so that the blocks are independent (see DDRedBlack)
    out.no_block_hopping = QUDA_BOOLEAN_TRUE;
    return out;
  }

  /**
     @brief The decomposition of one field of an interface call, i.e. dd_request()
     restricted to the blocks of the colour that field has (see
     QudaDomainDecompositionColor): the input is read in the blocks of the first
     colour of the pair and the output is written in the blocks of the second, so
     that the same-colour pairs act on the blocks of that colour only.

     A request of QudaInvertParam::dd describes one decomposition, which both the
     input and the output carry, so it is returned unchanged; only the block-local
     request of QudaInvertParam::dd_enable has a colour per field.

     @param[in] param Parameters of the call
     @param[in] input Whether the field is the input (true) or the output (false)
     @return The request of the field (the default request for no request)
   */
  inline QudaDDParam dd_field_request(const QudaInvertParam &param, bool input)
  {
    QudaDDParam out = dd_request(param);
    if (!param.dd_enable) return out; // one decomposition for both fields

    const bool red = input ? (param.dd_color == QUDA_DD_COLOR_RED_RED || param.dd_color == QUDA_DD_COLOR_RED_BLACK) :
                             (param.dd_color == QUDA_DD_COLOR_RED_RED || param.dd_color == QUDA_DD_COLOR_BLACK_RED);
    out.red_active = red ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
    out.black_active = red ? QUDA_BOOLEAN_FALSE : QUDA_BOOLEAN_TRUE;
    return out;
  }

  /**
     @brief The decomposition request (QudaDDParam) of a block-Schwarz
     decomposition whose type is selected explicitly.

     The legacy description of the block-Schwarz solvers (SolverParam::schwarz_block
     together with schwarz_blocks) has no member for the type of the decomposition:
     SolverParam::do_time_schwarz infers it from the block sizes, where a positive
     time entry selects the time-based decomposition, which cannot be combined with
     spatial blocks (see time_schwarz_dd_param).  A decomposition that the
     inference misrepresents, i.e. a red-black one that also splits the time
     direction into blocks (e.g. `4 4 4 4`), can therefore only be requested through
     the interface (QudaInvertParam::dd, see @ref dd_interface).  This helper builds
     such a request from the knobs the legacy description has: the block size per
     direction, the region selection and the type.

     The pattern parameters of a time-based request - the frozen width T1 and the
     global time the pattern starts at - default to zero, i.e. the request then
     describes the same decomposition the legacy description does, and they are the
     two members the legacy description cannot express at all (see
     QudaDDParam::time_frozen_width): a non-zero value has to be requested through
     the interface, which the solver-side test driver does with the
     --dd-frozen-width option (see add_dd_solver_option_group and
     time_schwarz_dd_param, whose frozen width the solvers derive from the legacy
     fields and which is therefore always zero for them).

     @param[in] type The type of the decomposition: QUDA_DD_RED_BLACK or
                     QUDA_DD_TIME_EVEN_ODD (the basic time variant has every time
                     slice active, i.e. it selects no region and is therefore not a
                     block-Schwarz decomposition; QUDA_DD_NO requests no
                     decomposition at all)
     @param[in] block_dim Block size per direction (see QudaDDParam::block_dim): a
                          red-black one may decompose any direction (the time one
                          included), a time-based one the time direction only
     @param[in] regions The region selection, i.e. the numbers the legacy selector
                        (QudaInvertParam::schwarz_blocks) takes: for the red-black
                        DD 0 (red and black), 1 (red) or 2 (black), for the
                        time-based DD the DDTimeCase region cases 0 (even and odd),
                        1 (even), 2 (odd), 3 (omega0) and 4 (omega1)
     @param[in] time_frozen_width Width T1 of the frozen regions of the time-based
                                  decomposition (default 0, i.e. the even and the odd
                                  regions are adjacent), see
                                  QudaDDParam::time_frozen_width; a red-black
                                  request has no frozen region, so its value has to
                                  be zero there
     @param[in] time_offset Global time the pattern of the time-based decomposition
                            starts at (default 0); it is reduced modulo the period,
                            so any value is accepted, see QudaDDParam::time_offset
     @param[in] no_block_hopping Whether the blocks of the red-black decomposition
                                 are independent, i.e. whether the hopping between
                                 the blocks of the two colours is switched off
                                 (QUDA_BOOLEAN_TRUE, the selection the
                                 block-Schwarz cycles need), see
                                 QudaDDParam::no_block_hopping
     @return The request, suitable for QudaInvertParam::dd; it is validated with
             check_dd_param
  */
  inline QudaDDParam block_schwarz_dd_request(QudaDDType type, const int block_dim[QUDA_MAX_DIM], int regions,
                                              int time_frozen_width = 0, int time_offset = 0,
                                              QudaBoolean no_block_hopping = QUDA_BOOLEAN_TRUE)
  {
    QudaDDParam out = {};
    out.type = type;
    for (int i = 0; i < QUDA_MAX_DIM; i++) out.block_dim[i] = block_dim[i];

    if (type == QUDA_DD_RED_BLACK) {
      // the region selection of the red-black DD is which of its two block colours
      // are part of the active domain
      if (regions < 0 || regions > 2)
        errorQuda("Invalid red-black region selection %d (must be 0 (red+black), 1 (red) or 2 (black))", regions);
      // the frozen width and the offset are the pattern parameters of the
      // time-based DD: a red-black request has no pattern to place them in, so a
      // non-zero value would be ignored (see dd_param) instead of building the
      // decomposition the request describes
      if (time_frozen_width != 0 || time_offset != 0)
        errorQuda("A red-black domain decomposition has no frozen region, so time_frozen_width (%d) and time_offset "
                  "(%d) have to be zero (they are the pattern parameters of the time-based DD)",
                  time_frozen_width, time_offset);
      out.red_active = (regions == 0 || regions == 1) ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
      out.black_active = (regions == 0 || regions == 2) ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
      out.no_block_hopping = no_block_hopping;
    } else if (type == QUDA_DD_TIME_EVEN_ODD) {
      // the region selection of the time-based DD is its case (see DDTimeCase)
      if (regions < static_cast<int>(DDTimeCase::even_odd) || regions > static_cast<int>(DDTimeCase::omega1))
        errorQuda("Invalid time region selection %d (must be 0 (even+odd), 1 (even), 2 (odd), 3 (omega0) or 4 "
                  "(omega1))",
                  regions);
      out.time_case = quda_dd_time_case(static_cast<DDTimeCase>(regions));
      // the pattern parameters: the active regions are T0 = block_dim[DD_TIME_DIM]
      // slices wide and the frozen ones T1 = time_frozen_width, and the pattern
      // starts at the global time time_offset, see QudaDDParam and DDTime
      out.time_frozen_width = time_frozen_width;
      out.time_offset = time_offset;
    } else {
      errorQuda("Invalid type %d of an explicitly typed block-Schwarz decomposition (must be QUDA_DD_RED_BLACK or "
                "QUDA_DD_TIME_EVEN_ODD)",
                static_cast<int>(type));
    }

    check_dd_param(out);
    return out;
  }

} // namespace quda
