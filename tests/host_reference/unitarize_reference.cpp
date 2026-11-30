#include <complex>
#include <limits>

#include "force_utils.hpp"
#include "instantiate_host.hpp"
#include "unitarize_reference.h"

template <typename real> using matrix = Matrix<3, std::complex<real>>;

/**
 * @brief Return a pointer to a link of a MILC- or QDP-ordered host gauge field.
 *
 * @tparam real Floating-point type of the field.
 * @param[in] u Host gauge field.
 * @param[in] i Site index, in [0, u.Volume()).
 * @param[in] dir Direction of the link.
 * @return Pointer to the link at site i in direction dir.
 */
template <typename real> matrix<real> *get_link(quda::GaugeField &u, size_t i, int dir)
{
  switch (u.Order()) {
  case QUDA_QDP_GAUGE_ORDER: return u.data<matrix<real> *>(dir) + i;
  case QUDA_MILC_GAUGE_ORDER: return u.data<matrix<real> *>() + 4 * i + dir;
  default: errorQuda("Unsupported gauge order %d", u.Order());
  }
  return nullptr;
}

/**
 * @brief Return a pointer to a link of a MILC- or QDP-ordered host gauge field.
 *
 * @tparam real Floating-point type of the field.
 * @param[in] u Host gauge field.
 * @param[in] i Site index, in [0, u.Volume()).
 * @param[in] dir Direction of the link.
 * @return Pointer to the link at site i in direction dir.
 */
template <typename real> const matrix<real> *get_link(const quda::GaugeField &u, size_t i, int dir)
{
  switch (u.Order()) {
  case QUDA_QDP_GAUGE_ORDER: return u.data<const matrix<real> *>(dir) + i;
  case QUDA_MILC_GAUGE_ORDER: return u.data<const matrix<real> *>() + 4 * i + dir;
  default: errorQuda("Unsupported gauge order %d", u.Order());
  }
  return nullptr;
}

template <typename real> struct UnitarizeLinksReference {
  void operator()(quda::GaugeField &out, const quda::GaugeField &in)
  {
    constexpr double tol = 100 * std::numeric_limits<double>::epsilon();
    int failures = 0;

#pragma omp parallel for reduction(+ : failures)
    for (size_t i = 0; i < in.Volume(); i++) {
      for (int dir = 0; dir < 4; dir++) {
        const auto &v = *get_link<real>(in, i, dir);
        auto &w = *get_link<real>(out, i, dir);

        matrix<double> link;
        for (int r = 0; r < 3; r++)
          for (int c = 0; c < 3; c++) link(r, c) = v(r, c);

        if (!polar_u3(link, tol)) failures++;

        for (int r = 0; r < 3; r++)
          for (int c = 0; c < 3; c++) w(r, c) = std::complex<real>(link(r, c));
      }
    }

    if (failures) errorQuda("Unitarization of %d links did not converge", failures);
  }
};

void unitarize_links_reference(quda::GaugeField &out, const quda::GaugeField &in)
{
  if (out.Location() != QUDA_CPU_FIELD_LOCATION || in.Location() != QUDA_CPU_FIELD_LOCATION)
    errorQuda("Fields must be on the host");
  if (out.Precision() != in.Precision())
    errorQuda("Precisions %d and %d do not match", out.Precision(), in.Precision());
  if (out.Reconstruct() != QUDA_RECONSTRUCT_NO || in.Reconstruct() != QUDA_RECONSTRUCT_NO)
    errorQuda("Fields must not be reconstructed");
  if (out.Volume() != in.Volume()) errorQuda("Volumes %zu and %zu do not match", out.Volume(), in.Volume());

  instantiate_host<UnitarizeLinksReference>(in.Precision(), out, in);
}
