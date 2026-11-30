#include <complex>
#include <limits>

#include <Eigen/Dense>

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

/**
 * @brief Check that two gauge fields are unreconstructed host fields of the same precision and volume.
 *
 * @param[in] a First gauge field.
 * @param[in] b Second gauge field.
 */
static void check_host_fields(const quda::GaugeField &a, const quda::GaugeField &b)
{
  if (a.Location() != QUDA_CPU_FIELD_LOCATION || b.Location() != QUDA_CPU_FIELD_LOCATION)
    errorQuda("Fields must be on the host");
  if (a.Precision() != b.Precision()) errorQuda("Precisions %d and %d do not match", a.Precision(), b.Precision());
  if (a.Reconstruct() != QUDA_RECONSTRUCT_NO || b.Reconstruct() != QUDA_RECONSTRUCT_NO)
    errorQuda("Fields must not be reconstructed");
  if (a.Volume() != b.Volume()) errorQuda("Volumes %zu and %zu do not match", a.Volume(), b.Volume());
}

void unitarize_links_reference(quda::GaugeField &out, const quda::GaugeField &in)
{
  check_host_fields(out, in);
  instantiate_host<UnitarizeLinksReference>(in.Precision(), out, in);
}

template <typename real> Eigen::Matrix3cd to_eigen(const matrix<real> &a)
{
  Eigen::Matrix3cd b;
  for (int r = 0; r < 3; r++)
    for (int c = 0; c < 3; c++) b(r, c) = a(r, c);
  return b;
}

template <typename real> struct UnitarizeForceReference {
  void operator()(quda::GaugeField &out, const quda::GaugeField &oprod, const quda::GaugeField &v_field,
                  double force_filter)
  {
#pragma omp parallel for
    for (size_t i = 0; i < v_field.Volume(); i++) {
      for (int dir = 0; dir < 4; dir++) {
        const Eigen::Matrix3cd v = to_eigen(*get_link<real>(v_field, i, dir));
        const Eigen::Matrix3cd x = to_eigen(*get_link<real>(oprod, i, dir));

        // Q = V^dagger V = U diag(lambda) U^dagger, shifted by the force filter if nearly singular
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3cd> eigen(v.adjoint() * v);
        Eigen::Array3d lambda = eigen.eigenvalues().array();
        if (lambda.minCoeff() < force_filter) lambda += force_filter;
        const Eigen::Matrix3cd &u = eigen.eigenvectors();
        const Eigen::Array3d s = lambda.sqrt();

        const Eigen::Matrix3cd q_rsqrt = u * s.inverse().matrix().cast<std::complex<double>>().asDiagonal() * u.adjoint();

        // Daleckii-Krein divided differences of lambda^{-1/2}
        Eigen::Matrix3cd gamma;
        for (int a = 0; a < 3; a++)
          for (int b = 0; b < 3; b++) gamma(a, b) = -1.0 / (s(a) * s(b) * (s(a) + s(b)));

        const Eigen::Matrix3cd m = x * v;
        const Eigen::Matrix3cd h = (u.adjoint() * (m + m.adjoint()) * u).cwiseProduct(gamma);
        const Eigen::Matrix3cd r = q_rsqrt * x + u * h * u.adjoint() * v.adjoint();

        auto &result = *get_link<real>(out, i, dir);
        for (int a = 0; a < 3; a++)
          for (int b = 0; b < 3; b++) result(a, b) = std::complex<real>(r(a, b));
      }
    }
  }
};

void unitarize_force_reference(quda::GaugeField &out, const quda::GaugeField &oprod, const quda::GaugeField &v,
                               double force_filter)
{
  check_host_fields(out, oprod);
  check_host_fields(out, v);
  instantiate_host<UnitarizeForceReference>(v.Precision(), out, oprod, v, force_filter);
}
