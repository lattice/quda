#pragma once

/**
 * @file blas_domain_decomposition.cuh
 *
 * @brief Domain decomposition support for the BLAS kernels.
 *
 * A field that is domain decomposed only carries data inside its active domain:
 * the operator zeroes its output at the inactive sites (see the dslash kernels,
 * e.g. DDTime::isZero / dslash_wilson.cuh), and so do projectDD and the BLAS
 * kernels here.  Hence the inactive sites are guaranteed to hold zero, which has
 * two consequences:
 *
 *  - BLAS operations that write a field (axpy, copy, ...) must not write to the
 *    inactive sites; they are written as zero instead, so that a decomposed
 *    field stays zero outside of its active domain.  (This also removes stale
 *    data from a field that has not been projected yet.)  The sites to process
 *    are filtered out here.
 *  - Reductions (norm2, dot products, ...) need no masking, since the inactive
 *    sites contribute zero to the sum.  This matches the (pre-existing) red-black
 *    decomposition, whose solvers likewise rely on the operator zeroing the
 *    output outside of the active domain (no reduction kernel is DD aware).
 */

#include <type_traits>
#include <domain_decomposition_helper.cuh>
#include <index_helper.cuh>

namespace quda
{

  namespace blas
  {

    /**
       @brief Site-activity test for domain-decomposed BLAS.

       The DDArg classes themselves cannot be used here since their constructors
       are host-only (they may call errorQuda), so the values needed by the site
       test are derived from the DDParam on the host (see %BlasDD) and the test
       itself mirrors DDRedBlack::isZero / DDTime::isZero.
    */
    struct BlasDD {

      bool enabled = false;                            // whether any field is domain decomposed
      QudaDDType type = QUDA_DD_NO;                    // decomposition type
      int_fastdiv block_dim[QUDA_MAX_DIM] = {};        // block size per direction
      bool red_active = true;                          // red-black DD: red blocks active
      bool black_active = true;                        // red-black DD: black blocks active
      int T0 = 0;                                      // time DD: width of the active regions
      int T1 = 0;                                      // time DD: width of the frozen regions
      int pattern_size = 0;                            // time DD: 2*T0 + 2*T1
      int t_position = 0;                              // time DD: global time the pattern starts at
      bool even_active = true;                         // time DD: even regions active
      bool odd_active = true;                          // time DD: odd regions active
      bool frozen_active = false;                      // time DD: frozen regions active
      const uint8_t *mask_label = nullptr;             // block mask: the device copy of the labels
      const uint8_t *mask_host_label = nullptr;        // block mask: the host master copy of the labels
      int mask_stride[4] = {};                         // block mask: index stride of the block index
      uint64_t mask_active[DDRegionSet::n_words] = {}; // block mask: the regions the fields write (region_out)

      BlasDD() = default;

      /// @return The label array to read where the site test runs: the device copy
      /// in device code and the host master copy in host code, which are the two
      /// owners of the labels (see DDBlockMask and DDMask)
      __device__ __host__ inline const uint8_t *labels() const
      {
#ifdef __CUDA_ARCH__
        return mask_label;
#else
        return mask_host_label;
#endif
      }

      /**
         @brief Prepare the site test from the DDParam of a field (host only).

         @param[in] dd Domain decomposition parameters of the field
       */
      BlasDD(const DDParam &dd) :
        enabled(dd.type != QUDA_DD_NO),
        type(dd.type),
        block_dim {dd.block_dim[0], dd.block_dim[1], dd.block_dim[2], dd.block_dim[3]}
      {
        switch (dd.type) {
        case QUDA_DD_RED_BLACK: {
          DDRedBlack h(dd);
          red_active = h.red_active;
          black_active = h.black_active;
          break;
        }
        case QUDA_DD_TIME_BASIC:
        case QUDA_DD_TIME_EVEN_ODD: {
          DDTime h(dd);
          T0 = h.T0;
          T1 = h.T1;
          pattern_size = h.pattern_size;
          t_position = h.t_position;
          even_active = h.even_active;
          odd_active = h.odd_active;
          frozen_active = h.frozen_active;
          break;
        }
        case QUDA_DD_BLOCK_MASK: {
          // the site test of the mask is the lookup of the label of the block a
          // site lies in (see BlasDD::isZero), so the geometry of the coarse grid
          // and the labels are carried here: the block sizes describe the same grid
          // as DDParam::block_dim (see DDParam::check) and the strides are the ones
          // of the packed block index (see dd_block_index)
          mask_label = dd.mask.device_label();
          mask_host_label = dd.mask.host_label ? dd.mask.host_label->data() : nullptr;
          if (!mask_label || !mask_host_label)
            errorQuda("A block-mask decomposition needs the label array of its coarse grid: the mask is empty (see "
                      "build_dd_block_mask)");
          int stride = 1;
          for (int d = 0; d < 4; d++) {
            block_dim[d] = dd.mask.block_size(d);
            mask_stride[d] = stride;
            stride *= dd.mask.blocks(d);
          }
          // the active domain of the operation is the union of the regions the
          // fields write (the same set DDBlockMask::isZero uses)
          for (int i = 0; i < DDRegionSet::n_words; i++) mask_active[i] = dd.region_out.word[i];
          break;
        }
        default: break; // no decomposition
        }
      }

      /**
         @brief Whether the field is zero at the site @a coord, i.e. whether the
         site is outside of the active domain.

         @param[in] coord Site coordinate (local, global and global dimension)
         @return true if the site is inactive and must be skipped
       */
      template <typename Coord> __device__ __host__ inline bool isZero(const Coord &coord) const
      {
        switch (type) {
        case QUDA_DD_RED_BLACK: {
          // mirrors DDRedBlack::isZero
          const int nDim = coord.size() < QUDA_MAX_DIM ? coord.size() : QUDA_MAX_DIM;
          int block_parity = 0;
          for (int i = 0; i < nDim; i++) {
            if (block_dim[i] > 0) block_parity += coord.gx[i] / block_dim[i];
          }
          return block_parity % 2 == 1 ? !black_active : !red_active;
        }
        case QUDA_DD_TIME_EVEN_ODD:
        case QUDA_DD_TIME_BASIC: {
          // mirrors DDTime::slice_active (the basic variant has T1 = 0 and every
          // region active, hence no inactive site).  The pattern starts at
          // t_position, so the region of a site is given by its position relative
          // to the start of the pattern (which is why the offset is carried here).
          if (pattern_size <= 0) return false;
          int relative_t = (coord.gx[DD_TIME_DIM] - t_position) % pattern_size;
          if (relative_t < 0) relative_t += pattern_size;
          if (relative_t < T0) return !even_active;
          if (relative_t < T0 + T1) return !frozen_active;
          if (relative_t < 2 * T0 + T1) return !odd_active;
          return !frozen_active;
        }
        case QUDA_DD_BLOCK_MASK: {
          // mirrors DDBlockMask::isZero: the site is classified by the label of the
          // block it lies in, which the label array of the mask holds (the host
          // master copy when the BLAS runs on the host, see BlasDD::labels), and
          // the site is skipped iff its region is not one the fields write
          int index = 0;
          for (int i = 0; i < 4; i++) {
            if (block_dim[i] > 0) index += (coord.gx[i] / block_dim[i]) * mask_stride[i];
          }
          const int region = labels()[index];
          return !((mask_active[region / 64] >> (region % 64)) & uint64_t(1));
        }
        default: return false; // QUDA_DD_NO: no inactive sites
        }
      }
    };

    /**
       @brief The domain-decomposition meta data carried by the BLAS kernel
       arguments.

       It bundles the site test (%BlasDD) with the geometry needed to
       reconstruct the global coordinate of a site (see isActiveSite).  The
       representative DDParam that is used to check that all fields of a BLAS
       operation share the same decomposition (see updateDD) is *not* part of it:
       a DDParam owns the label array of a block mask and is therefore not
       trivially copyable, while this struct is copied to the device.  The check
       runs on the host, so the accumulator is a local of the argument constructor.

       Bundling these members allows their size to be used verbatim when sizing
       the kernel argument struct: the meta data is not part of the fields or of
       the coefficients, so it has to be added explicitly to the size model of
       max_YW_size (see dd_arg_size), otherwise the argument struct exceeds
       device::max_constant_size().
    */
    struct BlasDDArg {
      BlasDD dd;                       // site test (which sites are active)
      int site_subset;                 // site subset of the fields (QUDA_PARITY_/FULL_)
      int field_parity;                // parity of a single-parity field
      int_fastdiv X0h;                 // half of the local x-extent
      int_fastdiv dim[QUDA_MAX_DIM];   // full local lattice dimensions
      int gDim[QUDA_MAX_DIM];          // global lattice dimensions
      int commCoord[QUDA_MAX_DIM];     // global coordinate of the local origin

      // The index a work item carries is the index of a site only when a whole
      // site is unrolled onto it (the site-unrolled BLAS instantiations, whose
      // work item covers the nSpin*nColor complexes of a site).  The work item of
      // a field that is not site-unrolled covers a single vector of the field,
      // i.e. its index is the index of that vector in the storage order of the
      // field, and the site index has to be recovered from it (see isActiveSite):
      //
      //   site = (i / item_site_divisor) % sites_per_parity
      //
      // sites_per_parity is the number of sites of one parity subset (i.e.
      // ColorSpinorField::VolumeCB), and the storage order decides where the
      // complexes of a site are: the native order the GPU kernels read keeps the
      // sites of a vector contiguous, so the site index is the remainder modulo
      // the number of sites (item_site_divisor = 1), while the AoS order the CPU
      // kernels read keeps the complexes of a site contiguous, so it is the
      // quotient by the number of work items one site is made of.  A work item
      // that covers a whole site carries the site index itself, which the mapping
      // above leaves unchanged (such an index is smaller than sites_per_parity).
      // Both members are set by updateItemSite.
      int_fastdiv sites_per_parity = 1;
      int_fastdiv item_site_divisor = 1;
    };

    // the argument structs are copied to the device (constant memory or by
    // value), so the meta data must be trivially copyable
    static_assert(std::is_trivially_copyable_v<BlasDDArg>);

    /**
       @brief Set the meta data the site test needs to recover the site a work
       item belongs to from the index the work item carries (see BlasDDArg).

       A work item carries the index of a site only when the fields are
       site-unrolled, i.e. when it covers the nSpin*nColor complexes of a site
       (the site-unrolled instantiations).  A work item of a field that is not
       site-unrolled covers a single vector of it, so the site test has to recover
       the site index from the index of that vector, which the storage order of the
       field decides how to do (see BlasDDArg::item_site_divisor).

       @param[in,out] dd_arg The meta data of the operation
       @param[in] item_real The number of real components a work item covers
                            (Arg::n of the kernel argument)
       @param[in] field A field of the operation
    */
    template <typename Field> inline void updateItemSite(BlasDDArg &dd_arg, int item_real, const Field &field)
    {
      const int complexes_per_item = item_real / 2;
      const int complexes_per_site = field.Nspin() * field.Ncolor();

      dd_arg.sites_per_parity = static_cast<int>(field.VolumeCB());
      // the native order keeps the sites of a vector contiguous, so the site index
      // is the remainder of the index modulo the number of sites (divisor 1),
      // while the AoS order keeps the complexes of a site contiguous, so it is the
      // quotient by the number of work items one site is made of.  A work item
      // that covers a whole site (both orders) has divisor 1 then, since the site
      // index it carries is smaller than the number of sites
      dd_arg.item_site_divisor = field.isNative() ? 1 : complexes_per_site / complexes_per_item;
    }

    /**
       @brief Update the representative domain decomposition from a vector of
       fields, checking that all fields describe the same decomposition.

       Fields without a decomposition (full fields) are ignored, so a mix of full
       and decomposed fields is allowed: the decomposition of the latter then
       defines the sites that are processed.  This is what makes it possible to
       use BLAS to copy a full field into a decomposed one (or vice versa) and
       have the inactive sites correctly zeroed.

       A decomposed field must not be composite: the site index of a composite
       field enumerates the composite components along the parity kernel
       dimension, which the coordinate reconstruction below does not account for.

       @param[in,out] dd_param Representative DDParam (QUDA_DD_NO until set)
       @param[in,out] dd Site test derived from dd_param
       @param[in] fields Vector of fields taking part in the BLAS operation
     */
    template <typename V>
    inline void updateDD(DDParam &dd_param, BlasDD &dd, const V &fields)
    {
      for (auto i = 0u; i < fields.size(); i++) {
        const DDParam &fdd = fields[i].DD();
        if (fdd.type == QUDA_DD_NO) continue; // full fields do not take part
        if (fields[i].IsComposite()) errorQuda("Domain decomposition is not supported for composite fields");
        if (dd_param.type == QUDA_DD_NO) {
          dd_param = fdd;
          dd = BlasDD(fdd);
        } else if (!dd_param.match(fdd)) {
          errorQuda("Inconsistent domain decomposition in BLAS: the fields describe different decompositions "
                    "(type %d vs %d; block sizes, widths, offsets or cases differ)",
                    fdd.type, dd_param.type);
        } else if (dd_param.type == QUDA_DD_RED_BLACK &&
                   (dd_param.is(DD::red_active) != fdd.is(DD::red_active) ||
                    dd_param.is(DD::black_active) != fdd.is(DD::black_active))) {
          // DDParam::match does not compare the active block colours (upstream
          // semantics): they define the active domain, so two fields that differ
          // in them would make the skipped sites ill-defined
          errorQuda("Inconsistent block colours in BLAS (red_active %d vs %d, black_active %d vs %d)",
                    dd_param.is(DD::red_active), fdd.is(DD::red_active), dd_param.is(DD::black_active),
                    fdd.is(DD::black_active));
        } else if (dd_param.type == QUDA_DD_BLOCK_MASK
                   && (dd_param.region_in != fdd.region_in || dd_param.region_out != fdd.region_out
                       || dd_param.hop != fdd.hop)) {
          // the region selectors define the active domain of the operation, so two
          // fields that differ in them would make the skipped sites ill-defined
          // (DDParam::match compares the mask itself, but not the selectors, just as
          // it does not compare the active block colours above)
          errorQuda("Inconsistent block-mask regions in BLAS (region_in %s vs %s, region_out %s vs %s, hop %s vs %s)",
                    dd_param.region_in.str().c_str(), fdd.region_in.str().c_str(), dd_param.region_out.str().c_str(),
                    fdd.region_out.str().c_str(), to_string(dd_param.hop).c_str(), to_string(fdd.hop).c_str());
        }
      }
    }

    /**
       @brief Whether the site with the given checkerboard index and parity is
       inside the active domain.

       The coordinates are reconstructed exactly as the dslash kernels do (see
       getCoords in dslash_helper.cuh), i.e. from the full local lattice
       dimensions, the rank offset and the site parity, so that the sites
       skipped here are precisely the sites the domain-decomposed operator
       leaves untouched.  The site index is recovered from the index the work item
       carries first, since a work item only carries the index of a site when a
       whole site is unrolled onto it (see BlasDDArg).

       @tparam Arg BLAS argument type (provides the domain decomposition meta
                   data in dd_arg, see BlasDDArg)
       @param[in] arg BLAS argument
       @param[in] i Index the work item carries: the checkerboard index of the site
                    within the parity subset when a whole site is unrolled onto it,
                    and the index of the vector it covers otherwise (see BlasDDArg)
       @param[in] parity Parity/subset index of the site
       @return true if the site is active, i.e. must be processed
    */
    template <typename Arg>
    __device__ __host__ inline bool isActiveSite(const Arg &arg, int i, int parity)
    {
      const auto &dd_arg = arg.dd_arg;
      if (!dd_arg.dd.enabled) return true;

      // for a full field the kernel's parity dimension selects the subset, while
      // a single-parity field has a single subset whose parity is the stored
      // (suggested) parity of the field
      const int site_parity = dd_arg.site_subset == QUDA_FULL_SITE_SUBSET ? parity : dd_arg.field_parity;

      // the index a work item carries is the checkerboard index of the site only
      // when a whole site is unrolled onto it; otherwise it indexes one vector of
      // the field and the site index has to be recovered from it (see
      // BlasDDArg::sites_per_parity and BlasDDArg::item_site_divisor)
      const int site_index = (i / dd_arg.item_site_divisor) % dd_arg.sites_per_parity;

      Coord<4> coord;
      coord.X = getCoordsCB(coord, site_index, dd_arg.dim, dd_arg.X0h, site_parity);
      for (int d = 0; d < 4; d++) {
        coord.gx[d] = dd_arg.commCoord[d] + coord.x[d];
        coord.gDim[d] = dd_arg.gDim[d];
      }

      return !dd_arg.dd.isZero(coord);
    }

  } // namespace blas

} // namespace quda