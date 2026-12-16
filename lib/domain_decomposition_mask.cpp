/**
   @file domain_decomposition_mask.cpp
   @brief The host builder of the 4D block mask of the domain decomposition: the
   labels of the regular pattern of DDRegionPattern (§3.4 of
   doc/DD4D_Schur_complement_plan.md), as build_dd_block_labels (the geometry, on
   the host) and build_dd_block_mask (its device copy, as a DDMask).

   The mask itself — the DDMask handle and the pattern it is built from — is
   declared in include/domain_decomposition.h, since a decomposition (DDParam) owns
   one (§3.2).  The device side, which reads the labels through DDParam, is the site
   test of the kernels (domain_decomposition_helper.cuh).
*/

#include <domain_decomposition.h>
#include <device_vector.h>
#include <util_quda.h>

#include <cstdint>
#include <vector>

namespace quda
{

  namespace
  {

    /**
       @brief The geometry of a validated DDRegionPattern: its coarse grid and the
       alternation the blocks of that grid are labelled by (see DDRegionPattern)
    */
    struct DDBlockGeometry {
      int nb[QUDA_MAX_DIM] = {};     // the number of blocks per direction (1 if the direction is not cut)
      int offset[QUDA_MAX_DIM] = {}; // the coarse block the pattern starts at, per direction
      int nblocks = 0;               // the number of blocks of the coarse grid, prod nb[d]
      int period = 0;                // the period of the alternation, 2*(l_active + l_frozen)
      int l_active = 0;              // the width of an active window, in coarse blocks
      int l_frozen = 0;              // the width of a frozen window, in coarse blocks
      int K = 0;                     // the number of regions of the mask
      DDRegionLevel level = DDRegionLevel::level1;
    };

    /**
       @brief Validate the pattern @a p and compute the geometry of its coarse grid.

       A valid pattern cuts at least one direction, cuts only the four lattice
       directions (block_dim[d] = 0 for d >= 4), each block size divides the extent
       of its direction, and the period of the alternation divides the number of
       blocks of every cut direction, so that the labels close over the
       (anti-)periodic boundary (see DDRegionPattern).  errorQuda is called
       otherwise, with the pattern entry that does not describe a mask.

       @param[in] p The pattern
       @return The geometry of the pattern
    */
    DDBlockGeometry dd_block_geometry(const DDRegionPattern &p)
    {
      if (p.l_active <= 0) errorQuda("A block mask needs a positive active window (l_active = %d)", p.l_active);
      if (p.l_frozen < 0) errorQuda("A block mask needs a non-negative frozen window (l_frozen = %d)", p.l_frozen);

      DDBlockGeometry g;
      g.l_active = p.l_active;
      g.l_frozen = p.l_frozen;
      g.period = 2 * (p.l_active + p.l_frozen);
      g.level = p.level;
      // the number of regions: the two active species of the level, and the frozen
      // region between them if the pattern has a frozen window (see DDRegionLabel)
      g.K = p.l_frozen > 0 ? DD_REGION_LABELS : 2;

      int cut = 0;
      g.nblocks = 1;
      for (int d = 0; d < QUDA_MAX_DIM; d++) {
        if (p.block_dim[d] < 0) errorQuda("Invalid block_dim[%d] = %d (must be non-negative)", d, p.block_dim[d]);
        if (d >= 4 && p.block_dim[d] != 0)
          errorQuda("A block mask labels a 4D coarse grid, so block_dim[%d] = %d has to be zero: a direction beyond "
                    "the time one cannot be cut",
                    d, p.block_dim[d]);
        if (p.block_dim[d] == 0) {
          // the direction is not cut: it is a single block (the whole direction),
          // which neither advances the pattern nor is shifted by its offset
          g.nb[d] = 1;
        } else {
          cut++;
          if (p.gDim[d] <= 0)
            errorQuda("gDim[%d] = %d must be positive for a block size of %d", d, p.gDim[d], p.block_dim[d]);
          if (p.gDim[d] % p.block_dim[d] != 0)
            errorQuda("block_dim[%d] = %d does not divide gDim[%d] = %d", d, p.block_dim[d], d, p.gDim[d]);
          g.nb[d] = p.gDim[d] / p.block_dim[d];
          if (g.nb[d] % g.period != 0)
            errorQuda("The period %d of the block mask does not divide the %d blocks of direction %d, so the pattern "
                      "does not close over its periodic boundary",
                      g.period, g.nb[d], d);
          // the pattern starts at offset[d]: any value is accepted (as for the
          // pattern of the time-based DD) and reduced modulo the number of blocks
          g.offset[d] = ((p.offset[d] % g.nb[d]) + g.nb[d]) % g.nb[d];
        }
        g.nblocks *= g.nb[d];
      }

      if (cut == 0) errorQuda("A block mask needs at least one block size (every block_dim entry is zero)");

      return g;
    }

    /**
       @brief The label of the block @a block of the coarse grid of @a g.

       The block is classified by its position in the pattern, i.e. by the coarse
       index s(b) = sum_d (b_d - offset[d]) taken modulo the period of the
       alternation: the first l_active positions of a period are the even window,
       the next l_frozen the leading frozen window, the next l_active the odd window
       and the remaining l_frozen the trailing frozen window (see
       DDRegionPattern).  The level selects what the blocks of the two active
       windows are labelled with: the window itself (level 1) or the checkerboard of
       the coarse grid (level 2).

       @param[in] g The geometry of the pattern
       @param[in] block The block index per direction
       @return The label of the block
    */
    uint8_t dd_block_label(const DDBlockGeometry &g, const int block[QUDA_MAX_DIM])
    {
      int phase = 0;
      for (int d = 0; d < QUDA_MAX_DIM; d++) phase += block[d] - g.offset[d];
      phase %= g.period;
      if (phase < 0) phase += g.period;

      const bool even_window = phase < g.l_active;
      const bool odd_window = phase >= g.l_active + g.l_frozen && phase < 2 * g.l_active + g.l_frozen;
      if (!even_window && !odd_window) return static_cast<uint8_t>(DDRegionLabel::frozen);

      // level 1: the two active windows of the pattern are its even and its odd
      // region, i.e. the generalisation of the DDTime pattern to whole blocks
      if (g.level == DDRegionLevel::level1)
        return static_cast<uint8_t>(even_window ? DDRegionLabel::even : DDRegionLabel::odd);

      // level 2: the active blocks carry the checkerboard of the coarse grid, i.e.
      // DDRedBlack::block_parity of the block (§3.4)
      int parity = 0;
      for (int d = 0; d < QUDA_MAX_DIM; d++) parity += block[d];
      return static_cast<uint8_t>(parity % 2 == 0 ? DDRegionLabel::even : DDRegionLabel::odd);
    }

    /**
       @brief The label of every block of the coarse grid of @a g

       @param[in] g The geometry of the pattern
       @return The label of every block, in dd_block_index() order
    */
    std::vector<uint8_t> dd_block_labels(const DDBlockGeometry &g)
    {
      std::vector<uint8_t> label(g.nblocks);

      // the blocks are visited in the order of dd_block_index, i.e. with x the
      // fastest varying direction (and t the slowest of the four)
      int block[QUDA_MAX_DIM] = {};
      for (int b3 = 0; b3 < g.nb[3]; b3++) {
        block[3] = b3;
        for (int b2 = 0; b2 < g.nb[2]; b2++) {
          block[2] = b2;
          for (int b1 = 0; b1 < g.nb[1]; b1++) {
            block[1] = b1;
            for (int b0 = 0; b0 < g.nb[0]; b0++) {
              block[0] = b0;
              label[dd_block_index(block, g.nb)] = dd_block_label(g, block);
            }
          }
        }
      }

      return label;
    }

  } // namespace

  std::vector<uint8_t> build_dd_block_labels(const DDRegionPattern &p)
  {
    return dd_block_labels(dd_block_geometry(p));
  }

  DDMask DDMask::from_labels(int K, const int block_dim[QUDA_MAX_DIM], const int nb[QUDA_MAX_DIM],
                             const uint8_t *host_label)
  {
    if (K < 1 || K > DD_MASK_MAX_REGIONS)
      errorQuda("Invalid number of regions %d of a block mask (must be in [1, %d])", K, DD_MASK_MAX_REGIONS);
    if (!host_label) errorQuda("The label array of a block mask must not be null");

    DDMask mask;
    mask.nblocks = 1;
    for (int d = 0; d < QUDA_MAX_DIM; d++) {
      if (block_dim[d] < 0) errorQuda("Invalid block_dim[%d] = %d (must be non-negative)", d, block_dim[d]);
      if (d >= 4 && block_dim[d] != 0)
        errorQuda("A block mask labels a 4D coarse grid, so block_dim[%d] = %d has to be zero", d, block_dim[d]);
      if (nb[d] < 1) errorQuda("Invalid nb[%d] = %d (must be positive)", d, nb[d]);
      mask.block_dim[d] = block_dim[d];
      mask.nb[d] = nb[d];
      mask.nblocks *= nb[d];
    }
    mask.K = K;

    // the labels are copied: the mask owns them (a decomposition is copied by
    // value into every field, see DDMask) while the caller's array is only borrowed
    mask.host_label = std::make_shared<std::vector<uint8_t>>(host_label, host_label + mask.nblocks);
    for (uint8_t region : *mask.host_label)
      if (region >= K) errorQuda("Invalid region %d of a block mask (must be < K = %d)", static_cast<int>(region), K);

    mask.label = std::make_shared<device_vector<uint8_t>>(*mask.host_label);

    return mask;
  }

  DDMask build_dd_block_mask(const DDRegionPattern &p)
  {
    const DDBlockGeometry g = dd_block_geometry(p);
    const std::vector<uint8_t> label = dd_block_labels(g);
    return DDMask::from_labels(g.K, p.block_dim, g.nb, label.data());
  }

  const uint8_t *DDMask::device_label() const
  {
    // The definition needs the device copy of the labels (device_vector), which
    // the header of the decomposition only forward-declares: it is included by
    // every translation unit of the library and must not pull the allocation
    // helpers of the library into device code (see above).
    return label ? label->data() : nullptr;
  }

} // namespace quda
