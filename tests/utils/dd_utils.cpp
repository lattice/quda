// Host projector of a domain decomposition: see dd_utils.h.  The site test is the
// one of the DD framework (DDTime::isZero and DDRedBlack::isZero, see
// domain_decomposition_helper.cuh), i.e. the predicate the dslash test, the
// operators of a decomposed solve and the projector kernel of the framework use.

// QUDA headers (the decomposition and its site test)
#include <comm_quda.h>
#include <color_spinor_field.h>
#include <domain_decomposition.h>
#include <domain_decomposition_helper.cuh>
#include <instantiate.h>

// External headers
#include <dd_utils.h>
#include <index_utils.hpp>

#include <cstring>

namespace
{

  /**
     @brief The global coordinates of a site, i.e. the coordinates the site test of
     a domain decomposition classifies its sites by.

     The site test of the framework only reads these coordinates and how many of
     them there are (see DDTime::isActive and DDRedBlack::block_parity), so this is
     all a host caller has to provide (the device code uses the framework's own
     coordinate type).
   */
  struct DDHostCoord {
    int gx[4] = {}; ///< the four global lattice coordinates of the site
    /// @brief The number of coordinates of a site
    constexpr int size() const { return 4; }
  };

  /// @brief The checks both host projectors of this file share: the field has to be
  /// a host field of the layout of the test fields (see dd_utils.h) and a single
  /// vector per site (the projectors of the framework are per-site ones, see
  /// ProjectDDArg in domain_decomposition_helper.cuh)
  void check_project_field(const quda::ColorSpinorField &a)
  {
    if (a.Location() != QUDA_CPU_FIELD_LOCATION)
      errorQuda("The host projector of the domain decomposition needs a host field");
    if (a.Nvec() != 1)
      errorQuda("Nvec = %d is not supported by the host projector of the domain decomposition", a.Nvec());
  }

  /// @brief Whether the site of the global coordinates @a x lies in the block
  /// @a block of the decomposition @a dd, i.e. whether its per-direction block
  /// indices gx[d] / dd.block_dim[d] are the ones of that block.  A direction whose
  /// block size is zero is not decomposed at all: its whole extent is one block,
  /// with the index zero (see DDRedBlack::block_parity, which indexes the blocks of
  /// a site the same way, and DDRedBlack::on_border, which drops a hop iff its two
  /// sites lie in blocks that differ in one of these indices).
  bool in_dd_block(const DDHostCoord &x, const quda::DDParam &dd, const int *block)
  {
    for (int d = 0; d < 4; d++) {
      const int index = dd.block_dim[d] > 0 ? x.gx[d] / dd.block_dim[d] : 0;
      if (index != block[d]) return false;
    }
    return true;
  }

  /**
     @brief Zero every site of the host field @a a that @a outside calls a site
     outside of the domain of the projection, i.e. apply the projector the predicate
     stands for to it.

     @param[in,out] a The field to project
     @param[in] outside The predicate of the projection: it is called with the
                        global coordinates of a site and returns whether the site
                        lies outside of the domain the projector keeps (see
                        DDRedBlack::isZero, DDTime::isZero and in_dd_block)
   */
  template <typename Predicate> void project_dd_sites(quda::ColorSpinorField &a, const Predicate &outside)
  {
    // The sites of the host layout: a full field holds the sites of the two
    // parities one after the other and a single-parity field the ones of a single
    // parity (see SiteSubset, and the site offset of SpaceSpinorColorOrder, which
    // is parity * VolumeCB + x_cb).  This is the layout of the projector kernel as
    // well, which pairs a checkerboard index with a parity (see ProjectDDArg), so
    // the coordinates below are the ones the device projector classifies on a
    // device field of the same decomposition and layout.
    const bool full = a.SiteSubset() == QUDA_FULL_SITE_SUBSET;
    const size_t volume_cb = a.VolumeCB();
    const size_t sites = full ? 2 * volume_cb : volume_cb;
    // the colour parity the sites of a single-parity field have, i.e. the parity
    // the checkerboard index below is packed with (a full field stores the even
    // sites first, see the kernel)
    const int field_parity = a.SuggestedParity() == QUDA_ODD_PARITY ? 1 : 0;

    // the local lattice of the field: a single-parity field stores half of the x
    // extent (see the host ColorSpinorParam), which is the half a checkerboard
    // index is packed with
    int X[4];
    for (int d = 0; d < 4; d++) X[d] = a.full_dim(d);

    // the data of a site: a color-spinor of complex numbers, of the precision of
    // the host fields (which the test fields are stored in, see
    // host_spinor_data_type_size)
    const size_t real_size = a.Precision() == QUDA_DOUBLE_PRECISION ? sizeof(double) : sizeof(float);
    const size_t site_size = 2 * a.Nspin() * a.Ncolor() * real_size;
    char *data = static_cast<char *>(a.data());

    for (size_t s = 0; s < sites; s++) {
      // the colour parity of the site and its checkerboard index
      const int parity = full ? (s >= volume_cb ? 1 : 0) : field_parity;
      const int x_cb = full ? static_cast<int>(s - parity * volume_cb) : static_cast<int>(s);

      // The global coordinates of the site: the two parities of the lattice share
      // a checkerboard index (see getCoordsCB), while a decomposition classifies
      // the sites in global coordinates, i.e. the local ones shifted by the origin
      // of the rank (that origin is the start of the pattern of the time-based DD
      // and of the blocks of the red-black DD).
      int x[4] = {};
      getCoordsCB(x, x_cb, X, X[0] / 2, parity);
      DDHostCoord coord;
      for (int d = 0; d < 4; d++) coord.gx[d] = quda::comm_coord(d) * X[d] + x[d];

      if (outside(coord)) memset(data + s * site_size, 0, site_size);
    }
  }

} // namespace

void projectDDHost(quda::ColorSpinorField &a, const quda::DDParam &dd)
{
  if (dd.type == QUDA_DD_NO) return; // no decomposition: no site is outside of the domain

  check_project_field(a);

  switch (dd.type) {
  case QUDA_DD_RED_BLACK:
    // The red-black framework of the dslash test: a site is in the active domain if
    // its block has one of the two colours the decomposition makes active (the
    // blocks alternate with the parity of the sum of their global block indices,
    // see DDRedBlack::block_parity).  The active domain is therefore a union of
    // whole blocks, and the block projector below drops and keeps exactly those
    // blocks (the two projectors of this file both classify a site by the block it
    // lies in, the one by its colour and the other by its index).
    if constexpr (quda::is_enabled(QUDA_DD_RED_BLACK)) {
      const quda::DDRedBlack site_test(dd);
      // the predicate the device code projects with, i.e. the one the projector
      // kernel of the framework and the operators of a decomposed solve use
      project_dd_sites(a, [&](const DDHostCoord &x) { return site_test.isZero(x); });
    } else {
      errorQuda("QUDA_DOMAIN_DECOMPOSITION = %d does not enable the red-black DD", QUDA_DOMAIN_DECOMPOSITION);
    }
    break;
  case QUDA_DD_TIME_BASIC:
  case QUDA_DD_TIME_EVEN_ODD:
    // The time-based decomposition in every case of its region selection: the even
    // and the odd region, the two omega domains (which add the frozen regions
    // around one of them) and the basic variant, i.e. the case DDParam::time_case
    // selects (see DDTimeCase and DDTime::slice_active, which classifies a site by
    // its global time coordinate).
    if constexpr (quda::is_enabled(QUDA_DD_TIME_BASIC)) {
      const quda::DDTime site_test(dd);
      project_dd_sites(a, [&](const DDHostCoord &x) { return site_test.isZero(x); });
    } else {
      errorQuda("QUDA_DOMAIN_DECOMPOSITION = %d does not enable the time-based DD", QUDA_DOMAIN_DECOMPOSITION);
    }
    break;
  case QUDA_DD_BLOCK_MASK:
    // The 4D block mask: a site is in the active domain iff the label of the block
    // it lies in is one of the regions the piece writes (DDParam::region_out, see
    // DDHopRule).  The classification is the one of the site test the device
    // projector and the operators of a masked call use (DDBlockMask::isZero): its
    // host branch reads the host master copy of the labels (see DDMask), so the
    // sites zeroed here are exactly the ones the device zeroes.
    if constexpr (quda::is_enabled(QUDA_DD_BLOCK_MASK)) {
      const quda::DDBlockMask site_test(dd);
      project_dd_sites(a, [&](const DDHostCoord &x) { return site_test.isZero(x); });
    } else {
      errorQuda("QUDA_DOMAIN_DECOMPOSITION = %d does not enable the 4D block mask", QUDA_DOMAIN_DECOMPOSITION);
    }
    break;
  default: errorQuda("DD type %d is not implemented by the host projector", static_cast<int>(dd.type));
  }
}

void projectDDBlockHost(quda::ColorSpinorField &a, const quda::DDParam &dd, const int *block)
{
  if (dd.type != QUDA_DD_RED_BLACK)
    errorQuda("The block projector of the domain decomposition needs a red-black decomposition");

  check_project_field(a);

  project_dd_sites(a, [&](const DDHostCoord &x) { return !in_dd_block(x, dd, block); });
}
