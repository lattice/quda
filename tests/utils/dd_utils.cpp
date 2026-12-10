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

  /**
     @brief Zero every site of the host field @a a that @a site_test calls
     inactive, i.e. apply the projector of the decomposition of @a site_test to it.

     @param[in,out] a The field to project
     @param[in] site_test The site test of the decomposition (see
                          DDRedBlack::isZero and DDTime::isZero)
   */
  template <typename DDArg> void project_dd_sites(quda::ColorSpinorField &a, const DDArg &site_test)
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

      if (site_test.isZero(coord)) memset(data + s * site_size, 0, site_size);
    }
  }

} // namespace

void projectDDHost(quda::ColorSpinorField &a, const quda::DDParam &dd)
{
  if (dd.type == QUDA_DD_NO) return; // no decomposition: no site is outside of the domain

  if (a.Location() != QUDA_CPU_FIELD_LOCATION)
    errorQuda("The host projector of the domain decomposition needs a host field");
  if (a.Nvec() != 1) errorQuda("Nvec = %d is not supported by the host projector of the domain decomposition", a.Nvec());

  switch (dd.type) {
  case QUDA_DD_RED_BLACK:
    // The red-black framework of the dslash test: a site is in the active domain if
    // its block has one of the two colours the decomposition makes active (the
    // blocks alternate with the parity of the sum of their global block indices,
    // see DDRedBlack::block_parity).
    if constexpr (quda::is_enabled(QUDA_DD_RED_BLACK))
      project_dd_sites(a, quda::DDRedBlack(dd));
    else
      errorQuda("QUDA_DOMAIN_DECOMPOSITION = %d does not enable the red-black DD", QUDA_DOMAIN_DECOMPOSITION);
    break;
  case QUDA_DD_TIME_BASIC:
  case QUDA_DD_TIME_EVEN_ODD:
    // The time-based decomposition in every case of its region selection: the even
    // and the odd region, the two omega domains (which add the frozen regions
    // around one of them) and the basic variant, i.e. the case DDParam::time_case
    // selects (see DDTimeCase and DDTime::slice_active, which classifies a site by
    // its global time coordinate).
    if constexpr (quda::is_enabled(QUDA_DD_TIME_BASIC))
      project_dd_sites(a, quda::DDTime(dd));
    else
      errorQuda("QUDA_DOMAIN_DECOMPOSITION = %d does not enable the time-based DD", QUDA_DOMAIN_DECOMPOSITION);
    break;
  default: errorQuda("DD type %d is not implemented by the host projector", static_cast<int>(dd.type));
  }
}
