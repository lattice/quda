#pragma once

#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include <quda.h>

// The header uses the fixed-size array (DDParam::flags and the block sizes), the
// printfQuda/errorQuda of the library and the DECLARE_ENUM macro, so it includes
// them itself rather than relying on the order its includers use them in.
#include <array.h>
#include <util_quda.h>

#include "declare_enum.h"

/**
   @file domain_decomposition.h
   @brief The domain decomposition (DD) of the lattice: DDParam, the DD flags, the
   helpers used by the DD-aware operators and by the block-Schwarz solvers of the
   GCR, CA-GCR and MR preconditioners, the 4D block mask (DDMask, DDRegionPattern,
   build_dd_block_mask, see doc/DD4D_Schur_complement_plan.md) and the conversion
   of the decomposition as the public interface describes it (QudaDDParam, see
   QudaInvertParam::dd).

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

  // ---------------------------------------------------------------------------
  // The 4D block mask: the region of every block of the coarse grid as an
  // explicit per-block label.  This is "the mask layer" of the 4D
  // Schur-complement decomposition (doc/DD4D_Schur_complement_plan.md, §3): it
  // generalises the functional 2-valued label of DDRedBlack (the parity of the
  // block indices) and the time-slice pattern of DDTime (see
  // domain_decomposition_helper.cuh) to arbitrarily many regions of whole 4D
  // blocks, which the operators, the projectors and the block-Schwarz solvers of
  // the Schur complement are built from.
  // ---------------------------------------------------------------------------

  /// The number of regions a DDMask can hold: its per-block label is a uint8_t
  /// (§3.2 of the plan, K <= 256).
  constexpr int DD_MASK_MAX_REGIONS = 256;

  /// The number of labels the regular pattern of §3.4 uses: the two active
  /// species and the frozen blocks between them.
  constexpr int DD_REGION_LABELS = 3;

  /// The number of regions a QudaDDParam names at most (§4.2 of the plan): its
  /// region_in/region_out pair is a 32-bit mask, one bit per region, while a
  /// DDMask itself holds up to DD_MASK_MAX_REGIONS regions (the patterns of the
  /// host builder use DD_REGION_LABELS of them).
  constexpr int DD_MAX_INTERFACE_REGIONS = 32;

  /**
     @brief The level of the pattern a DDRegionPattern describes (§3.4 of the
     plan).

     Both levels label the same three regions; they differ in how the two active
     species are derived from the coarse grid: level 1 labels the two active
     windows of the alternation itself (the even and the odd region of the
     DDTime-like pattern), level 2 labels the two colours of the checkerboard the
     active blocks form (the same checkerboard DDRedBlack builds).
  */
  enum class DDRegionLevel : int {
    level1 = 1, ///< e/o/f: the two active windows of the pattern and the frozen blocks between them
    level2 = 2, ///< r/b/w: one active region of level 1, its blocks split by the coarse checkerboard
  };

  /// @brief The level @a level as a string (the names the plan uses)
  inline std::string to_string(DDRegionLevel level)
  {
    switch (level) {
    case DDRegionLevel::level1: return "level1";
    case DDRegionLevel::level2: return "level2";
    }
    return "unknown";
  }

  /**
     @brief The label of one region of a DDRegionPattern, i.e. the value a DDMask
     carries per block and the site test of the kernels reads (§3.2/§3.3 of the
     plan).

     The two levels name the same three regions differently (§3.4/§3.6): level 1
     calls the two active windows of its pattern even and odd and the frozen
     blocks between them frozen (e/o/f), level 2 calls the two checkerboard
     colours of its active blocks red and blue and the frozen blocks white
     (r/b/w).  The regions of level 2 are therefore the relabelling of the level-1
     ones inside one active region, which is all to_string() can report.

     This is not a DECLARE_ENUM: the label is stored per block as a uint8_t (see
     DDMask), so its underlying type is the storage type and K <= 256.
  */
  enum class DDRegionLabel : uint8_t {
    even = 0,   ///< level 1: e — level 2: red (r)
    odd = 1,    ///< level 1: o — level 2: blue (b)
    frozen = 2, ///< level 1: f — level 2: white (w)
  };

  /// @brief The label @a label as a string (the level-1 names, see DDRegionLabel)
  inline std::string to_string(DDRegionLabel label)
  {
    switch (label) {
    case DDRegionLabel::even: return "even";
    case DDRegionLabel::odd: return "odd";
    case DDRegionLabel::frozen: return "frozen";
    }
    return "unknown";
  }

  /**
     @brief The hop rule of an operator piece of a block mask (§3.6 of the plan):
     which hops of the lattice contribute to the action of the piece on its region.

     Every piece is a triple (mask_in, mask_out, hop rule), i.e. the regions it
     reads (DDParam::region_in), the regions it writes (DDParam::region_out) and
     the rule below.  Which hops the rule keeps is evaluated by the site test of
     the piece (DDBlockMask::doHopping); the sites outside of the regions a piece
     writes are zeroed whatever the rule is (DDBlockMask::isZero).
  */
  enum class DDHopRule {
    /// every hop contributes: the piece acts on the whole lattice.  This is the
    /// undecomposed (full) operator, which is what a field without a mask carries
    all,
    /// a hop contributes iff both of its ends lie in the same region, which has to
    /// be one of the regions the piece acts on: the block-local (Schwarz) piece,
    /// whose regions are independent (D_ee, D_ff, ... of §3.6).  This is the
    /// generalisation of DDRedBlack::doHopping with the hopping between the blocks
    /// switched off
    within_region,
    /// a hop contributes iff the end it reads lies in region_in and the end it
    /// writes lies in region_out: the one-sided hop D_XY of §3.6 (e.g. D_ef, the
    /// hop from the frozen blocks into the even ones)
    in_to_out,
    /// no hop contributes: the piece is a pure projector, i.e. only isZero acts
    none,
    /// the number of rules (for iterating over all of them)
    size
  };

  /// @brief The hop rule @a rule as a string
  inline std::string to_string(DDHopRule rule)
  {
    switch (rule) {
    case DDHopRule::all: return "all";
    case DDHopRule::within_region: return "within_region";
    case DDHopRule::in_to_out: return "in_to_out";
    case DDHopRule::none: return "none";
    case DDHopRule::size: break;
    }
    return "unknown";
  }

  /**
     @brief A set of regions of a block mask: which regions of the coarse grid an
     operator piece reads resp. writes (its mask_in resp. mask_out).

     A region is a label of the mask (see DDMask and DDRegionLabel), i.e. a value
     in [0, K).  The set is stored as a bitset of DD_MASK_MAX_REGIONS bits, so that
     an argument struct can carry one by value: the site test of a piece is copied
     to the device (see DDBlockMask) and has to stay trivially copyable, which is
     why the set has no storage of its own beyond the bitset.

     A set that holds no region is empty (see empty).  Only labels of the mask a
     piece belongs to are meaningful: a label beyond K selects a region the mask
     does not label, which the piece never matches (DDParam::check rejects such a
     selector).
  */
  struct DDRegionSet {
    /// The words of the bitset: DD_MASK_MAX_REGIONS bits (a multiple of 64)
    static constexpr int n_words = DD_MASK_MAX_REGIONS / 64;

    uint64_t word[n_words] = {};

    DDRegionSet() = default;

    /// @param[in] region Region to hold
    /// @return The set that holds the single region @a region (the mask_in ==
    /// mask_out set of a block-local piece)
    static constexpr DDRegionSet of(int region)
    {
      DDRegionSet set;
      set.insert(region);
      return set;
    }

    /// @brief Adds @a region to the set (a region outside of [0, DD_MASK_MAX_REGIONS) is ignored)
    constexpr void insert(int region)
    {
      if (region >= 0 && region < DD_MASK_MAX_REGIONS) word[region / 64] |= uint64_t(1) << (region % 64);
    }

    /// @brief Removes @a region from the set
    constexpr void erase(int region)
    {
      if (region >= 0 && region < DD_MASK_MAX_REGIONS) word[region / 64] &= ~(uint64_t(1) << (region % 64));
    }

    /// @param[in] region Region to test
    /// @return Whether @a region is one of the regions of the set
    constexpr bool contains(int region) const
    {
      return region >= 0 && region < DD_MASK_MAX_REGIONS && ((word[region / 64] >> (region % 64)) & uint64_t(1));
    }

    /// @return Whether the set holds no region
    constexpr bool empty() const
    {
      for (int i = 0; i < n_words; i++)
        if (word[i]) return false;
      return true;
    }

    /// @return The number of regions of the set
    constexpr int count() const
    {
      int n = 0;
      for (int i = 0; i < n_words; i++) {
        uint64_t w = word[i];
        while (w) {
          n += static_cast<int>(w & uint64_t(1));
          w >>= 1;
        }
      }
      return n;
    }

    /// @param[in] count Number of regions of the mask the set has to belong to
    /// @return Whether every region of the set is in [0, @a count)
    constexpr bool within(int count) const
    {
      for (int region = count; region < DD_MASK_MAX_REGIONS; region++)
        if (contains(region)) return false;
      return true;
    }

    constexpr bool operator==(const DDRegionSet &other) const
    {
      for (int i = 0; i < n_words; i++)
        if (word[i] != other.word[i]) return false;
      return true;
    }

    constexpr bool operator!=(const DDRegionSet &other) const { return !(*this == other); }

    /// @return The set as a string, e.g. "{0 (even), 2 (frozen)}"
    std::string str() const
    {
      std::string out = "{";
      bool first = true;
      for (int region = 0; region < DD_MASK_MAX_REGIONS; region++) {
        if (!contains(region)) continue;
        if (!first) out += ", ";
        first = false;
        out += std::to_string(region);
        // the first three labels are the level-1 regions of the regular pattern
        if (region <= static_cast<int>(DDRegionLabel::frozen))
          out += " (" + to_string(static_cast<DDRegionLabel>(region)) + ")";
      }
      return out + "}";
    }
  };

  /**
     @brief The pattern a 4D block mask is built from: the geometry of the coarse
     grid and the alternation of active and frozen windows, which
     build_dd_block_mask() turns into the explicit per-block labels of a DDMask
     (§3.4 of the plan).

     The (global) lattice @a gDim is tiled into uniform 4D blocks of size
     @a block_dim — the same block sizes the red-black block decomposition uses —
     so that the coarse grid of blocks has nb[d] = gDim[d]/block_dim[d] blocks per
     direction (1 if the direction is not cut, i.e. block_dim[d] = 0).  The blocks
     are labelled by the alternation

       [ even l_active ][ frozen l_frozen ][ odd l_active ][ frozen l_frozen ]

     along the coarse index

       s(b) = sum_d (b_d - offset[d]),

     i.e. the generalisation of the DDTime pattern [ even T0 ][ frozen T1 ][ odd
     T0 ][ frozen T1 ] to whole blocks of any of the four directions, with the
     period P = 2*(l_active + l_frozen) of the alternation and a per-direction
     offset (the coarse block the pattern starts at, the analogue of
     DDParam::time_offset).  The coarse index is the parity argument of the
     red-black decomposition: for l_active = 1 and l_frozen = 0 (no frozen region,
     period 2) the alternation labels every block by that parity alone, which is
     exactly DDRedBlack::block_parity.

     The level selects the two active species of the pattern: level 1 labels the
     two active windows of the alternation (even = the first window, odd = the
     second), level 2 splits the active blocks by the parity

       parity(b) = (sum_d b_d) % 2

     of the coarse block itself (§3.4: the same checkerboard reused on the active
     sub-grid), the frozen blocks being the ones the alternation leaves out.  A
     pattern without a frozen window (l_frozen = 0) has the two species and no
     frozen blocks, i.e. it labels the whole coarse grid with K = 2 regions.

     Only the four lattice directions can be cut (a block mask labels a 4D coarse
     grid): block_dim[d] has to be zero for d >= 4, which build_dd_block_labels()
     validates.

     The coarse grid has to close over the (anti-)periodic boundary: the period of
     the alternation must divide the number of blocks of every cut direction
     (nb[d] % P == 0, which implies that nb[d] is even, see §3.4).  It is the same
     condition the time-based DD applies to its pattern
     (global_t % 2*(T0 + T1) == 0, see DDParam::check): the label of a block is a
     function of its global coordinates, so the pattern has to repeat consistently
     around the boundary, otherwise the alternation has a phase jump there.
  */
  struct DDRegionPattern {
    int gDim[QUDA_MAX_DIM] = {};      // the global extent per direction (the lattice the pattern tiles)
    int block_dim[QUDA_MAX_DIM] = {}; // the block size per direction (0 = direction not cut)
    int offset[QUDA_MAX_DIM] = {};    // the coarse block the pattern starts at, per direction
    int l_active = 1;                 // the width of an active window, in coarse blocks
    int l_frozen = 0;                 // the width of a frozen window, in coarse blocks
    DDRegionLevel level = DDRegionLevel::level1; // what the two active species are derived from

    // Prints the pattern
    void print() const
    {
      printfQuda("Printing DDRegionPattern (%s)\n", to_string(level).c_str());
      for (int d = 0; d < QUDA_MAX_DIM; d++)
        printfQuda("gDim[%d] = %d, block_dim[%d] = %d, offset[%d] = %d\n", d, gDim[d], d, block_dim[d], d, offset[d]);
      printfQuda("l_active = %d, l_frozen = %d, period = %d\n", l_active, l_frozen, 2 * (l_active + l_frozen));
    }
  };

  /// The device copy of the label array of a DDMask is a device_vector (see
  /// device_vector.h).  It is only declared here: the header of the decomposition
  /// is included by every translation unit of the library (device code included),
  /// so it must not pull in the allocation helpers of the library, and only the
  /// builder (lib/domain_decomposition_mask.cpp) constructs one.
  template <class real> class device_vector;

  /**
     @brief The packed index of the block (b0..b3) of a coarse grid with @a nb
     blocks per direction, with x the fastest varying direction.

     This is the linearisation the label array of a DDMask uses; it is the same
     order the lattice uses, and the accumulation order of
     DDRedBlack::block_parity, so the two agree on the degenerate two-region case
     (§3.2 of the plan).

     @param[in] block The block index per direction
     @param[in] nb The number of blocks per direction (1 for a direction the
                   pattern does not cut)
     @return The index of the block, in [0, prod nb)
  */
  constexpr int dd_block_index(const int block[QUDA_MAX_DIM], const int nb[QUDA_MAX_DIM])
  {
    int index = 0;
    for (int d = QUDA_MAX_DIM - 1; d >= 0; d--) index = index * nb[d] + block[d];
    return index;
  }

  /**
     @brief The mask of the 4D DD: the region of every block of the coarse grid,
     as an explicit per-block label (§3.2 of the plan).

     The mask is a *value member* of the decomposition that uses it (DDParam),
     since a decomposition is copied by value into every field: the label storage
     is therefore owned here, through two shared owners — the host master copy
     (host_label, which is what the host-side lookups and the comparison read) and
     the device copy the kernels read (label, see the site test of §3.3).  The
     storage is immutable once the mask has been built, so the copies share it and
     copying a decomposition stays cheap (an internal owner is explicitly allowed
     by §3.2/§7 of the plan).

     A mask that is not in use (a QUDA_DD_NO request, or one of the other DD
     types) is empty: K = 0 and no label storage, i.e. every accessor reports "no
     mask" (see empty).  K is the number of regions the label array stores values
     of, i.e. a label is in [0, K) with K <= DD_MASK_MAX_REGIONS.
  */
  struct DDMask {

    int block_dim[QUDA_MAX_DIM] = {}; // the block size per direction (0 = direction not cut)
    int nb[QUDA_MAX_DIM] = {};        // the number of blocks per direction (1 if the direction is not cut)
    int nblocks = 0;                  // the number of blocks of the coarse grid, prod nb[d]
    int K = 0;                        // the number of regions of the mask (0 if it is not in use)

    /// The label of every block of the coarse grid, in dd_block_index() order, on
    /// the host: the master copy of the mask
    std::shared_ptr<std::vector<uint8_t>> host_label;

    /// The device copy of host_label, which the site test of the kernels reads
    std::shared_ptr<device_vector<uint8_t>> label;

    // The label storage is shared and immutable, so the implicit copy and move of
    // the two owners is what the by-value copies of a decomposition need; they are
    // stated explicitly because the tune key of the operators is built from a
    // decomposition and has to stay stable (see operator==)
    DDMask() = default;
    DDMask(const DDMask &) = default;
    DDMask(DDMask &&) = default;
    DDMask &operator=(const DDMask &) = default;
    DDMask &operator=(DDMask &&) = default;
    ~DDMask() = default;

    /// @return Whether this is a mask that is not in use (no label storage)
    bool empty() const { return nblocks <= 0 || !host_label || !label; }

    /// @return The number of regions of the mask (0 if it is not in use)
    int region_count() const { return K; }

    /// @return The number of blocks of the coarse grid the mask labels
    int size() const { return nblocks; }

    /// @param[in] d Direction
    /// @return The block size of direction @a d (0 if the direction is not cut)
    int block_size(int d) const { return block_dim[d]; }

    /// @param[in] d Direction
    /// @return The number of blocks of direction @a d (1 if the direction is not cut)
    int blocks(int d) const { return nb[d]; }

    // Prints the mask
    void print() const
    {
      if (empty()) {
        printfQuda("Block mask not in use\n");
        return;
      }
      printfQuda("Printing DDMask: %d regions, %d blocks\n", K, nblocks);
      for (int d = 0; d < QUDA_MAX_DIM; d++)
        printfQuda("block_dim[%d] = %d, nb[%d] = %d\n", d, block_dim[d], d, nb[d]);
    }

    /**
       @brief The packed index of the block @a block of the coarse grid
       (see dd_block_index)

       @param[in] block The block index per direction
       @return The index of the block, in [0, size())
    */
    int block_index(const int block[QUDA_MAX_DIM]) const { return dd_block_index(block, nb); }

    /**
       @brief The label of the block of the coarse grid with the packed index
       @a index.

       This is the host-side lookup: it reads the host master copy of the label
       array, so it neither needs a device nor synchronises with one (the hot path
       is the site test of the kernels, which reads the device copy, see §3.3).

       @param[in] index The index of the block, in [0, size())
       @return The region of the block (a DDRegionLabel value, < K)
    */
    uint8_t label_at(int index) const
    {
      if (index < 0 || index >= nblocks) errorQuda("Block index %d is out of range [0, %d)", index, nblocks);
      return (*host_label)[index];
    }

    /**
       @brief The region of the block @a block of the coarse grid, i.e. the label
       region_of() of the site test evaluates for the sites of that block (§3.3 of
       the plan).

       @param[in] block The block index per direction (a direction the pattern does
                        not cut has a zero entry)
       @return The region of the block (a DDRegionLabel value, < K)
    */
    uint8_t region_of(const int block[QUDA_MAX_DIM]) const { return label_at(dd_block_index(block, nb)); }

    /// @return The label array of the mask on the host (empty if it is not in use)
    std::vector<uint8_t> to_host() const { return empty() ? std::vector<uint8_t>() : *host_label; }

    /**
       @brief The device copy of the label array, i.e. the pointer the site test of
       the kernels reads (DDBlockMask::region_of), or nullptr if the mask is not in
       use.

       This is what an argument struct takes over, so it is a raw pointer (the
       structs are copied to the device and have to stay trivially copyable).  The
       definition is out of line (lib/domain_decomposition_mask.cpp), because it
       needs the definition of the device copy (device_vector), which this header
       must not pull into every translation unit of the library (see above).

       @return The device copy of the label array, or nullptr
    */
    const uint8_t *device_label() const;

    /**
       @brief Whether @a other is the same mask: the geometry and the label array,
       compared by value.

       Copying a decomposition shares the label storage, but a mask rebuilt from
       the same pattern has to compare equal as well, since the tune key of the
       operators is built from the decomposition (see §3.2/§7 of the plan).

       @param[in] other The mask to compare with
       @return true if the two masks describe the same decomposition
    */
    bool operator==(const DDMask &other) const
    {
      if (empty() || other.empty()) return empty() == other.empty();
      if (nblocks != other.nblocks || K != other.K) return false;
      for (int d = 0; d < QUDA_MAX_DIM; d++)
        if (block_dim[d] != other.block_dim[d] || nb[d] != other.nb[d]) return false;
      return *host_label == *other.host_label;
    }

    bool operator!=(const DDMask &other) const { return !(*this == other); }

    /**
       @brief A mask with the given label array.

       This is how a mask that is not built from a regular pattern is made, and how
       the labels the public interface hands over are taken over (§4.2 of the plan:
       the array is copied, so the caller's one only has to live for the duration of
       the call).  The device copy is allocated here, i.e. the device has to be
       initialised when this is called.

       @param[in] K The number of regions, in [1, DD_MASK_MAX_REGIONS]
       @param[in] block_dim The block size per direction (0 = the direction is not cut)
       @param[in] nb The number of blocks per direction (1 if the direction is not cut)
       @param[in] host_label The label of every block of the coarse grid, in
                             dd_block_index() order, with prod nb[d] entries, each
                             of them a region (< K)
       @return The mask
    */
    static DDMask from_labels(int K, const int block_dim[QUDA_MAX_DIM], const int nb[QUDA_MAX_DIM],
                              const uint8_t *host_label);
  };

  /**
     @brief The label array of the pattern @a p, i.e. the host-side geometry of a
     4D block mask (§3.4 of the plan), without a device.

     Every block of the coarse grid is labelled by the alternation of the pattern
     (see DDRegionPattern): the block is in the *even window* if its position in
     the pattern is in [0, l_active), in a *frozen window* if it is in [l_active,
     l_active + l_frozen) or in [2*l_active + l_frozen, 2*(l_active + l_frozen)),
     and in the *odd window* if it is in [l_active + l_frozen, 2*l_active +
     l_frozen).  The level selects what the two active windows are labelled with
     (the windows themselves for level 1, the checkerboard of the coarse grid for
     level 2), and a pattern without a frozen window labels every block with one of
     its two active species (K = 2).

     The pattern is validated here and errorQuda is called if it does not describe
     a mask: no cut direction (every block_dim entry is zero), a block size that is
     negative, that cuts a direction beyond t (block_dim[d] != 0 for d >= 4) or
     that does not divide the extent of its direction, and a period that does not
     divide the number of blocks of a cut direction, i.e. a pattern that does not
     close over the periodic boundary (see DDRegionPattern).

     @param[in] p The pattern
     @return The label of every block, in dd_block_index() order (prod nb[d]
             entries, each of them < K)
  */
  std::vector<uint8_t> build_dd_block_labels(const DDRegionPattern &p);

  /**
     @brief The mask of the pattern @a p: build_dd_block_labels together with the
     device copy of the label array that the kernels read.

     The device copy is allocated here, i.e. the device has to be initialised when
     this is called.

     @param[in] p The pattern
     @return The mask (its labels are the ones of build_dd_block_labels)
  */
  DDMask build_dd_block_mask(const DDRegionPattern &p);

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

    // Additional parameters of the 4D block mask (ignored by the other types).
    // The mask labels every block of the coarse grid of the decomposition (see
    // DDMask, and build_dd_block_mask for how a regular pattern is turned into
    // it); the three selectors below describe the operator piece of §3.6 that
    // acts on it, i.e. which regions of the mask the piece reads (region_in, its
    // mask_in) and writes (region_out, its mask_out) and which of the hops of the
    // lattice contribute (hop, see DDHopRule).  A decomposition whose type is not
    // QUDA_DD_BLOCK_MASK keeps the mask empty, in which case the selectors are
    // ignored (a field without a mask is the full operator, i.e. no site is zero
    // and every hop contributes).
    DDMask mask;                              // the region of every block of the coarse grid
    DDRegionSet region_in;                    // the regions the piece reads
    DDRegionSet region_out;                   // the regions the piece writes
    DDHopRule hop = DDHopRule::within_region; // the hop rule of the piece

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
      case QUDA_DD_BLOCK_MASK: type_str = "block_mask"; break;
      case QUDA_DD_INVALID: type_str = "invalid"; break;
      }
      printfQuda("type = %d (%s)\n", type, type_str);
      for (int i = 0; i < (int)DD::size; i++)
        printfQuda("flags[DD::%s] = %s\n", to_string((DD)i).c_str(), flags[i] ? "true" : "false");
      for (int i = 0; i < QUDA_MAX_DIM; i++) printfQuda("block_dim[%d] = %d\n", i, static_cast<int>(block_dim[i]));
      if (type == QUDA_DD_TIME_BASIC || type == QUDA_DD_TIME_EVEN_ODD)
        printfQuda("time_case = %d (%s), T0 = %d, T1 = %d, time_offset = %d\n", static_cast<int>(time_case),
                   to_string(time_case).c_str(), block_dim[DD_TIME_DIM], time_frozen_width, time_offset);
      if (type == QUDA_DD_BLOCK_MASK) {
        printfQuda("hop = %s, region_in = %s, region_out = %s\n", to_string(hop).c_str(), region_in.str().c_str(),
                   region_out.str().c_str());
        mask.print();
      }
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
      } else if (type == QUDA_DD_BLOCK_MASK) {
        // The 4D block mask: the label array of the mask describes the coarse grid
        // of the decomposition (a decomposition of this type without a mask has no
        // regions, i.e. nothing to act on) and the block sizes of the
        // decomposition have to tile the lattice with the same grid.  A direction
        // with a positive block size is cut into gDim[d]/block_dim[d] blocks,
        // while one with a zero block size is a single block of the whole extent
        // (the convention the red-black DD uses as well, see DDRegionPattern); the
        // mask labels the four lattice directions only.
        if (mask.empty()) {
          if (verbose) printfQuda("the block mask of the decomposition is empty (its label array is missing)\n");
          return false;
        }
        for (int i = 0; i < QUDA_MAX_DIM; i++) {
          if (block_dim[i] < 0) {
            if (verbose) printfQuda("block_dim[%d] = %d is negative\n", i, block_dim[i]);
            return false;
          }
          if (i >= 4 && block_dim[i] != 0) {
            if (verbose)
              printfQuda("block_dim[%d] = %d has to be zero (a block mask labels a 4D coarse grid)\n", i, block_dim[i]);
            return false;
          }
          // the number of blocks the block size and the lattice make (1 for a
          // direction that is not cut, i.e. a single block of the whole extent)
          if (i < 4 && block_dim[i] > 0) {
            const int globalDim = comm_dim(i) * field.full_dim(i);
            if (globalDim % block_dim[i] != 0) {
              if (verbose) printfQuda("block_dim[%d] = %d does not divide %d \n", i, block_dim[i], globalDim);
              return false;
            }
            if (mask.blocks(i) != globalDim / block_dim[i]) {
              if (verbose)
                printfQuda("the mask has nb[%d] = %d blocks while block_dim[%d] = %d makes %d \n", i, mask.blocks(i), i,
                           block_dim[i], globalDim / block_dim[i]);
              return false;
            }
          } else if (mask.blocks(i) != 1) {
            if (verbose)
              printfQuda("the direction %d is not cut, so the mask has to hold a single block (nb[%d] = %d) \n", i, i,
                         mask.blocks(i));
            return false;
          }
        }
        // the selectors of the piece can only name regions the mask labels
        if (!region_in.within(mask.region_count()) || !region_out.within(mask.region_count())) {
          if (verbose)
            printfQuda("the region selectors (%s and %s) can only name the %d regions of the mask\n",
                       region_in.str().c_str(), region_out.str().c_str(), mask.region_count());
          return false;
        }
        // a piece that keeps hops needs the regions to hop between: which of the
        // two sets it reads from is what the rule says (see DDHopRule)
        if (hop != DDHopRule::all && region_out.empty()) {
          if (verbose) printfQuda("the hop rule %s needs a region_out \n", to_string(hop).c_str());
          return false;
        }
        if (hop == DDHopRule::in_to_out && region_in.empty()) {
          if (verbose) printfQuda("the hopping from region_in into region_out needs a region_in \n");
          return false;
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

      if (type == QUDA_DD_BLOCK_MASK) {
        // the active domain of a piece is the union of the blocks it writes
        // (region_out): every block holds the same number of sites, so the
        // fraction of the sites is the fraction of the blocks.  The labels of the
        // mask are read on the host (an empty mask keeps the whole lattice).
        if (mask.empty()) return 1.0;
        int active = 0;
        for (int b = 0; b < mask.size(); b++)
          if (region_out.contains(mask.label_at(b))) active++;
        return static_cast<double>(active) / mask.size();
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

      // the block mask keeps every hop only for the full operator (HOP_ALL, e.g.
      // a field without a mask); every other rule drops at least the hops that
      // would leave the regions of the piece (see DDHopRule and doHopping)
      if (type == QUDA_DD_BLOCK_MASK) return hop != DDHopRule::all;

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
      } else if (type == QUDA_DD_BLOCK_MASK) {
        // The block sizes and the label array of the mask describe the coarse grid
        // the piece acts on: two masks that label it differently are different
        // decompositions (the region selectors of the piece are not compared here,
        // just as the active block colours of the red-black DD are not: they pick
        // the active domain of one operation, which its callers check, see updateDD
        // of the BLAS).
        for (int i = 0; i < QUDA_MAX_DIM; i++)
          if (block_dim[i] != dd.block_dim[i]) {
            if (verbose) printfQuda("block_dim[%d] = %d != %d \n", i, block_dim[i], dd.block_dim[i]);
            return false;
          }
        if (!(mask == dd.mask)) {
          if (verbose) printfQuda("the masks of the two decompositions do not match\n");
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
      if (type == QUDA_DD_RED_BLACK || type == QUDA_DD_TIME_BASIC || type == QUDA_DD_TIME_EVEN_ODD
          || type == QUDA_DD_BLOCK_MASK)
        for (int i = 0; i < QUDA_MAX_DIM; i++)
          if (block_dim[i] != dd.block_dim[i]) return false;

      // checking the additional time-based DD parameters matches when needed
      if (type == QUDA_DD_TIME_BASIC || type == QUDA_DD_TIME_EVEN_ODD)
        if (time_frozen_width != dd.time_frozen_width || time_offset != dd.time_offset || time_case != dd.time_case)
          return false;

      // checking the mask and the region selectors of a block mask matches when
      // needed: the tune key of the operators is built from a decomposition, so
      // two pieces that act on different regions (or that keep different hops)
      // must not compare equal.  The mask is compared by value (see
      // DDMask::operator==), so a mask rebuilt from the same pattern compares
      // equal to the stored one.
      if (type == QUDA_DD_BLOCK_MASK)
        if (!(mask == dd.mask) || region_in != dd.region_in || region_out != dd.region_out || hop != dd.hop)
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

    if (dd.type != QUDA_DD_RED_BLACK && dd.type != QUDA_DD_TIME_BASIC && dd.type != QUDA_DD_TIME_EVEN_ODD
        && dd.type != QUDA_DD_BLOCK_MASK)
      errorQuda("Invalid domain decomposition type %d (see QudaDDType)", static_cast<int>(dd.type));

    if (dd.type == QUDA_DD_BLOCK_MASK) {
      // The 4D block mask carries the label array of its own coarse grid and the
      // (region_in, region_out) pair of one operation (§4.2 of the plan).  The
      // request is validated here as far as the interface can: the *length* of
      // the label array is prod(nb[d]), with nb[d] the number of blocks a
      // direction is cut into, which follows from the extents of the lattice the
      // call runs on and is therefore checked where the decomposition is built
      // (see dd_mask_from_request); DDParam::check then validates the built
      // decomposition against the field of the call.
      if (dd.region_label == nullptr)
        errorQuda("A 4D block mask request needs the label array of its coarse grid (QudaDDParam::region_label): a "
                  "zero-initialised request names none (see build_dd_block_labels)");
      if (dd.region_count < 1 || dd.region_count > DD_MAX_INTERFACE_REGIONS)
        errorQuda("Invalid number of regions %d of a 4D block mask (QudaDDParam::region_count must be in [1, %d]: "
                  "region_in/region_out name a region by a bit of a 32-bit mask, while the decomposition itself holds "
                  "up to %d regions)",
                  dd.region_count, DD_MAX_INTERFACE_REGIONS, DD_MASK_MAX_REGIONS);
      if (dd.no_region_hopping != QUDA_BOOLEAN_TRUE && dd.no_region_hopping != QUDA_BOOLEAN_FALSE)
        errorQuda("Invalid QudaDDParam::no_region_hopping %d (must be QUDA_BOOLEAN_TRUE or QUDA_BOOLEAN_FALSE)",
                  static_cast<int>(dd.no_region_hopping));

      bool decomposed = false;
      for (int i = 0; i < QUDA_MAX_DIM; i++) {
        if (dd.block_dim[i] < 0) errorQuda("Invalid block_dim[%d] = %d (must be non-negative)", i, dd.block_dim[i]);
        if (i >= 4 && dd.block_dim[i] != 0)
          errorQuda("A 4D block mask labels a 4D coarse grid, so block_dim[%d] = %d has to be zero", i, dd.block_dim[i]);
        decomposed = decomposed || dd.block_dim[i] > 0;
      }
      if (!decomposed) errorQuda("A 4D block mask needs a positive block size (every block_dim entry is zero)");

      // The selectors are bitmasks over the regions of the mask, so a bit outside
      // of [0, region_count) names no region: it is rejected instead of silently
      // acting on nothing.
      const unsigned int in = static_cast<unsigned int>(dd.region_in);
      const unsigned int out = static_cast<unsigned int>(dd.region_out);
      for (int r = dd.region_count; r < DD_MAX_INTERFACE_REGIONS; r++) {
        if (((in >> r) & 1u) != 0)
          errorQuda("QudaDDParam::region_in names the region %d, but the mask has only %d regions (a bit outside of "
                    "[0, region_count) names no region)",
                    r, dd.region_count);
        if (((out >> r) & 1u) != 0)
          errorQuda("QudaDDParam::region_out names the region %d, but the mask has only %d regions (a bit outside of "
                    "[0, region_count) names no region)",
                    r, dd.region_count);
      }

      // The rule of the piece: the block-local one (no_region_hopping) acts on the
      // regions of region_out on their own, so its two sets are the same, while
      // the coupled one keeps the hops between the sets and therefore needs both.
      if (dd.region_out == 0)
        errorQuda("A 4D block mask request needs the regions the piece acts on (QudaDDParam::region_out); a request "
                  "that names none has no active domain");
      if (dd.no_region_hopping == QUDA_BOOLEAN_TRUE) {
        if (dd.region_in != dd.region_out)
          errorQuda("The block-local 4D block mask (no_region_hopping) acts on one region set, so region_in and "
                    "region_out have to name the same regions (got %d and %d); a one-sided piece sets "
                    "no_region_hopping to QUDA_BOOLEAN_FALSE",
                    dd.region_in, dd.region_out);
      } else if (dd.region_in == 0) {
        errorQuda("A 4D block mask whose hopping between the regions is kept (no_region_hopping = QUDA_BOOLEAN_FALSE) "
                  "needs the regions the piece reads (QudaDDParam::region_in): a hop contributes iff it reads there");
      }
      return;
    }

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
     @brief The DDRegionSet of a QudaDDParam region selector, i.e. of the bitmask
     that names the regions of a 4D block mask request (QudaDDParam::region_in /
     region_out): bit r of @a regions is the region r of the set.

     @param[in] regions Selector of the request
     @return The set of the regions the selector names
  */
  inline DDRegionSet dd_region_set(int regions)
  {
    DDRegionSet set;
    const unsigned int mask = static_cast<unsigned int>(regions);
    for (int r = 0; r < DD_MAX_INTERFACE_REGIONS; r++)
      if (((mask >> r) & 1u) != 0) set.insert(r);
    return set;
  }

  /**
     @brief The mask of a 4D block mask request: the DDMask handle of its label
     array, i.e. the labels of the coarse grid together with the device copy the
     site test of the kernels reads (§3.2 of the plan).

     The coarse grid of the mask is the one the request describes: a direction
     with a positive block size is cut into gDim[d]/block_dim[d] blocks, with
     gDim[d] = comm_dim(d)*local_dim[d] the *global* extent of the lattice the call
     runs on, while a zero block size is a single block of the whole extent.  The
     request's label array has to hold prod(nb[d]) entries, which is why the
     extent is needed here (check_dd_param validates the rest of the request, and
     DDMask::from_labels validates the labels themselves).

     The label array is *copied* — the request only borrows it (see
     QudaDDParam::region_label) — and the device copy is allocated here, i.e. the
     device has to be initialised when this is called.

     @param[in] dd Decomposition as the interface describes it (its type has to be
                    QUDA_DD_BLOCK_MASK)
     @param[in] local_dim Full local extent of the lattice the call runs on (a
                          parity field reports the full extent through
                          ColorSpinorField::full_dim), or nullptr if it is not
                          known
     @return The mask of the request
  */
  inline DDMask dd_mask_from_request(const QudaDDParam &dd, const int local_dim[QUDA_MAX_DIM])
  {
    check_dd_param(dd); // validates region_label, region_count, block_dim and the selectors
    if (dd.type != QUDA_DD_BLOCK_MASK)
      errorQuda("A decomposition of type %d has no block mask to build (see QudaDDType)", static_cast<int>(dd.type));
    if (local_dim == nullptr)
      errorQuda("A 4D block mask needs the global extent of the lattice it labels: the label array of its coarse grid "
                "holds prod(nb[d]) entries, with nb[d] = gDim[d]/block_dim[d] and gDim[d] the global extent of direction "
                "d (see dd_param, through which the interface passes the parameters of the field of the call)");

    // the number of blocks per direction: a positive block size cuts its direction
    // into gDim[d]/block_dim[d] blocks, a zero one is a single block of the whole
    // extent (the convention the red-black DD uses as well, see DDRegionPattern)
    int nb[QUDA_MAX_DIM] = {};
    for (int d = 0; d < QUDA_MAX_DIM; d++) {
      nb[d] = 1;
      if (dd.block_dim[d] > 0) {
        const long global_dim = static_cast<long>(comm_dim(d)) * local_dim[d];
        if (global_dim <= 0 || global_dim % dd.block_dim[d] != 0)
          errorQuda("block_dim[%d] = %d does not divide the global extent %ld of direction %d (comm_dim[%d] = %d "
                    "ranks of %d sites)",
                    d, dd.block_dim[d], global_dim, d, d, comm_dim(d), local_dim[d]);
        nb[d] = static_cast<int>(global_dim / dd.block_dim[d]);
      }
    }

    // the labels are copied and their device copy is allocated here (the mask owns
    // both, see DDMask::from_labels)
    return DDMask::from_labels(dd.region_count, dd.block_dim, nb, dd.region_label);
  }

  /**
     @brief The DDParam of the decomposition a user requested through the
     interface (QudaDDParam, i.e. QudaInvertParam::dd).

     The flags of the DDParam are derived from the public members, so that a
     decomposition given through the interface and one set up from the flags are
     the same thing (DDParam::match and DDParam::operator== compare them member by
     member).  check_dd_param() validates the request first.

     A request of the 4D block mask additionally needs the extent of the lattice
     the call runs on, since the label array of its coarse grid has prod(nb[d])
     entries and nb[d] = gDim[d]/block_dim[d] follows from the global extent (see
     dd_mask_from_request); every other type ignores @a local_dim.

     @param[in] dd Decomposition as the interface describes it
     @param[in] local_dim Full local extent of the lattice the call runs on, i.e.
                          the global extent is comm_dim(d)*local_dim[d] (a parity
                          field reports the full extent through
                          ColorSpinorField::full_dim); required for a 4D block
                          mask, ignored by the other types
     @return The DDParam of the request (the default DDParam if none was requested)
  */
  inline DDParam dd_param(const QudaDDParam &dd, const int local_dim[QUDA_MAX_DIM] = nullptr)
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
    } else if (dd.type == QUDA_DD_BLOCK_MASK) {
      // The piece of the request: the labels of its coarse grid (deep-copied into
      // the mask the decomposition owns, see dd_mask_from_request) and its
      // (region_in, region_out) pair with the rule the two ends of a hop are
      // selected by (see QudaDDParam::no_region_hopping): the block-local rule
      // acts on the regions of region_out on their own, while the coupled one
      // keeps a hop iff it reads in region_in and writes in region_out.  The type
      // is set directly: the flags of the red-black and the time-based DD select
      // theirs, but a mask has no flag (it is described by the members below).
      out.type = QUDA_DD_BLOCK_MASK;
      out.mask = dd_mask_from_request(dd, local_dim);
      out.region_in = dd_region_set(dd.region_in);
      out.region_out = dd_region_set(dd.region_out);
      out.hop = dd.no_region_hopping == QUDA_BOOLEAN_TRUE ? DDHopRule::within_region : DDHopRule::in_to_out;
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
