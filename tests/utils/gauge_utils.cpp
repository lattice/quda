#include <cmath>
#include <complex>
#include <quda.h>
#include <comm_quda.h>
#include <gauge_field.h>
#include <io/gauge_io.h>

#include "command_line_params.h"
#include "host_utils.h"
#include "rng_utils.hpp"
#include "force_utils.hpp"
#include "gauge_utils.h"
#include "index_utils.hpp"
#include "instantiate_host.hpp"

/**
 * @brief Apply spatial anisotropic scaling
 *
 * @tparam real Floating point type of the gauge field
 * @param[out] gauge Generated QDP-ordered gauge field
 * @param[in] Vh One-half of the local volume
 * @param[in] anisotropy Spatial anisotropy factor
 */
template <typename real> struct ApplyGaugeSpatialAnisotropy {
  void operator()(void *const *gauge_, int Vh, double anisotropy)
  {
    const auto gauge = typed_ptr_array<real *>(gauge_);
    auto inv_anisotropy = 1.0 / anisotropy;
    for (int d = 0; d < 3; d++) {
#pragma omp parallel for
      for (auto i = 0lu; i < gauge_site_size * Vh * 2; i++) { gauge[d][i] *= inv_anisotropy; }
    }
  }
};

/**
 * @brief Apply spatial anisotropic scaling
 *
 * @param[out] gauge Generated QDP-ordered gauge field
 * @param[in] Vh One-half of the local volume
 * @param[in] anisotropy Spatial anisotropy factor
 * @param[in] precision Floating-point precision of the field
 */
template <typename real>
void applyGaugeSpatialAnisotropy(real *const *gauge, int Vh, double anisotropy, QudaPrecision precision)
{
  instantiate_host<ApplyGaugeSpatialAnisotropy>(precision, gauge, Vh, anisotropy);
}

/**
 * @brief Apply temporal boundary conditions
 *
 * @tparam real Floating point type of the gauge field
 * @param[out] gauge Generated QDP-ordered gauge field
 * @param[in] Vh One-half of the local volume
 * @param[in] t_boundary Temporal boundary conditions
 * @param[in] three_link Whether or not this is for the asqtad long links, default false
 */
template <typename real> struct ApplyGaugeTemporalBCs {
  void operator()(void *const *gauge_, int Vh, QudaTboundary t_boundary, bool three_link = false)
  {
    const auto gauge = typed_ptr_array<real *>(gauge_);
    if (t_boundary == QUDA_ANTI_PERIODIC_T && last_node_in_t()) {
      // the last three global time slices of long links must all be on the last rank in t
      if (three_link && Z[3] < 3) errorQuda("Long links need a local t extent of at least 3, not %d", Z[3]);
      int lower_bound = (Z[0] / 2) * Z[1] * Z[2];
      lower_bound *= three_link ? (Z[3] - 3) : (Z[3] - 1);
#pragma omp parallel for
      for (int j = lower_bound; j < Vh; j++) {
        for (auto i = 0lu; i < gauge_site_size; i++) {
          gauge[3][j * gauge_site_size + i] *= -1.0;
          gauge[3][(Vh + j) * gauge_site_size + i] *= -1.0;
        }
      }
    }
  }
};

/**
 * @brief Apply temporal boundary conditions
 *
 * @param[out] gauge Generated QDP-ordered gauge field
 * @param[in] Vh One-half of the local volume
 * @param[in] t_boundary Temporal boundary conditions
 * @param[in] precision Floating-point precision of the field
 * @param[in] three_link Whether or not this is for the asqtad long links, default false
 */
void applyGaugeTemporalBCs(void *const *gauge, int Vh, QudaTboundary t_boundary, QudaPrecision precision, bool three_link)
{
  instantiate_host<ApplyGaugeTemporalBCs>(precision, gauge, Vh, t_boundary, three_link);
}

void applyGaugeTemporalBCs(quda::GaugeField &gauge, QudaTboundary t_boundary)
{
  if (gauge.Location() != QUDA_CPU_FIELD_LOCATION) errorQuda("applyGaugeTemporalBCs needs a host gauge field");
  if (gauge.GhostExchange() == QUDA_GHOST_EXCHANGE_EXTENDED)
    errorQuda("applyGaugeTemporalBCs does not support extended gauge fields");
  const bool three_link = gauge.LinkType() == QUDA_THREE_LINKS;
  // not raw_pointer(): it returns a static buffer that every later call overwrites
  if (gauge.Order() == QUDA_QDP_GAUGE_ORDER) {
    auto arrays = gauge.data_array();
    applyGaugeTemporalBCs(arrays.data, static_cast<int>(gauge.VolumeCB()), t_boundary, gauge.Precision(), three_link);
  } else {
    GaugeFieldParam param(gauge);
    param.order = QUDA_QDP_GAUGE_ORDER;
    param.create = QUDA_NULL_FIELD_CREATE;
    GaugeField u(param);
    u.copy(gauge);
    auto arrays = u.data_array();
    applyGaugeTemporalBCs(arrays.data, static_cast<int>(u.VolumeCB()), t_boundary, u.Precision(), three_link);
    gauge.copy(u);
  }
}

/**
 * @brief Apply an imaginary chemical potential, as QUDA's staggered phases do
 *
 * @tparam real Floating point type of the gauge field
 * @param[in,out] gauge QDP-ordered gauge field
 * @param[in] Vh One-half of the local volume
 * @param[in] i_mu The imaginary chemical potential
 */
template <typename real> struct ApplyGaugeImaginaryChemicalPotential {
  void operator()(void *const *gauge_, int Vh, double i_mu)
  {
    const auto gauge = typed_ptr_array<real *>(gauge_);
    const double angle = M_PI * i_mu / (quda::comm_dim(3) * Z[3]);
    const std::complex<real> phase(std::cos(angle), std::sin(angle));
    const auto links = reinterpret_cast<std::complex<real> *>(gauge[3]);
#pragma omp parallel for
    for (auto i = 0lu; i < 2 * Vh * (gauge_site_size / 2); i++) links[i] *= phase;
  }
};

void applyGaugeImaginaryChemicalPotential(void *const *gauge, int Vh, double i_mu, QudaPrecision precision)
{
  instantiate_host<ApplyGaugeImaginaryChemicalPotential>(precision, gauge, Vh, i_mu);
}

/**
 * @brief Emulate imposing the temporal gauge.
 *
 * Emulate imposing the temporal gauge by setting all gauge links
 * except for the last Z[0]*Z[1]*Z[2]/2 to the identity.
 *
 * @tparam real Floating point type of the gauge field
 * @param[out] gauge Generated QDP-ordered gauge field
 * @param[in] Vh One-half of the local volume
 */
template <typename real> struct EmulateGaugeTemporalGauge {
  void operator()(void *const *gauge_, int Vh)
  {
    const auto gauge = typed_ptr_array<real *>(gauge_);

    int iMax = (last_node_in_t() ? (Z[0] / 2) * Z[1] * Z[2] * (Z[3] - 1) : Vh);
    int dir = 3; // time direction only
    real *gaugeEven = gauge[dir];
    real *gaugeOdd = gauge[dir] + Vh * gauge_site_size;
#pragma omp parallel for
    for (int i = 0; i < iMax; i++) {
      for (int m = 0; m < 3; m++) {
        for (int n = 0; n < 3; n++) {
          gaugeEven[i * (3 * 3 * 2) + m * (3 * 2) + n * (2) + 0] = (m == n) ? 1 : 0;
          gaugeEven[i * (3 * 3 * 2) + m * (3 * 2) + n * (2) + 1] = 0.0;
          gaugeOdd[i * (3 * 3 * 2) + m * (3 * 2) + n * (2) + 0] = (m == n) ? 1 : 0;
          gaugeOdd[i * (3 * 3 * 2) + m * (3 * 2) + n * (2) + 1] = 0.0;
        }
      }
    }
  }
};

/**
 * @brief Emulate imposing the temporal gauge.
 *
 * Emulate imposing the temporal gauge by setting all gauge links
 * except for the last Z[0]*Z[1]*Z[2]/2 to the identity.
 *
 * @param[out] gauge Generated QDP-ordered gauge field
 * @param[in] Vh One-half of the local volume
 * @param[in] precision Floating-point precision of the field
 */
void emulateGaugeTemporalGauge(void *const *gauge, int Vh, QudaPrecision precision)
{
  instantiate_host<EmulateGaugeTemporalGauge>(precision, gauge, Vh);
}

/**
 * @brief Rescale long links by the appropriate coefficient, 1/(24 * tadpole^2)
 *
 * @tparam real Floating point type of the gauge field
 * @param[out] gauge Generated QDP-ordered gauge field
 * @param[in] Vh One-half of the local volume
 * @param[in] tadpole Tadpole coefficient
 */
template <typename real> struct ApplyGaugeLongLinkScaling {
  void operator()(void *const *gauge_, int Vh, double tadpole_coeff)
  {
    const auto gauge = typed_ptr_array<real *>(gauge_);

    real inv_scale = -1.0 / (24.0 * tadpole_coeff * tadpole_coeff);
    for (int d = 0; d < 4; d++) {
#pragma omp parallel for
      for (auto i = 0lu; i < gauge_site_size * Vh * 2; i++) { gauge[d][i] *= inv_scale; }
    }
  }
};

/**
 * @brief Rescale long links by the appropriate coefficient, 1/(24 * tadpole^2)
 *
 * @param[out] gauge Generated QDP-ordered gauge field
 * @param[in] Vh One-half of the local volume
 * @param[in] tadpole Tadpole coefficient
 * @param[in] precision Floating-point precision of the field
 */
void applyGaugeLongLinkScaling(void *const *gauge, int Vh, double tadpole_coeff, QudaPrecision precision)
{
  instantiate_host<ApplyGaugeLongLinkScaling>(precision, gauge, Vh, tadpole_coeff);
}

/**
 * @brief Get the staggered phase for a given coordinate and phase type, evaluated at the site's global coordinates
 *
 * @tparam real Floating point type of the gauge field
 * @param[in] x Local x coordinate
 * @param[in] y Local y coordinate
 * @param[in] z Local z coordinate
 * @param[in] t Local t coordinate
 * @param[in] X Full-parity local dimensions
 * @param[in] dim Gauge link direction
 * @param[in] t_boundary Temporal boundary conditions
 * @param[in] phase_type Staggered phase type
 */
template <typename real>
real getStaggeredPhase(int x, int y, int z, int t, const int X[], int dim,
                       QudaTboundary t_boundary = QUDA_ANTI_PERIODIC_T,
                       QudaStaggeredPhase phase_type = QUDA_STAGGERED_PHASE_MILC)
{
  real t_boundary_factor = (last_node_in_t() && t == (X[3] - 1)) ? t_boundary : 1;

  // the phases differ between local and global coordinates when a partitioned local dimension is odd
  x += quda::comm_coord(0) * X[0];
  y += quda::comm_coord(1) * X[1];
  z += quda::comm_coord(2) * X[2];
  t += quda::comm_coord(3) * X[3];

  real phase = 1.0;
  if (phase_type == QUDA_STAGGERED_PHASE_NO) {
    if (dim == 3) phase = t_boundary_factor;
  } else if (phase_type == QUDA_STAGGERED_PHASE_MILC) {
    if (dim == 0) {
      phase = (1.0 - 2.0 * (t % 2));
    } else if (dim == 1) {
      phase = (1.0 - 2.0 * ((t + x) % 2));
    } else if (dim == 2) {
      phase = (1.0 - 2.0 * ((t + x + y) % 2));
    } else if (dim == 3) {
      phase = t_boundary_factor;
    }
  } else if (phase_type == QUDA_STAGGERED_PHASE_TIFR) {
    if (dim == 0) {
      phase = (1.0 - 2.0 * ((3 + t + z + y) % 2));
    } else if (dim == 1) {
      phase = (1.0 - 2.0 * ((2 + t + z) % 2));
    } else if (dim == 2) {
      phase = (1.0 - 2.0 * ((1 + t) % 2));
    } else if (dim == 3) {
      phase = t_boundary_factor;
    }
  } else if (phase_type == QUDA_STAGGERED_PHASE_CHROMA) {
    // Chroma follows CPS convention, but uses -Dslash instead of Dslash compared to QUDA
    if (dim == 0) {
      phase = -1.0;
    } else if (dim == 1) {
      phase = (1.0 - 2.0 * ((1 + x) % 2));
    } else if (dim == 2) {
      phase = (1.0 - 2.0 * ((1 + x + y) % 2));
    } else if (dim == 3) {
      phase = t_boundary_factor * (1.0 - 2 * ((1 + x + y + z) % 2));
    }
  } else {
    errorQuda("Invalid phase %d", phase_type);
  }
  return phase;
}

/**
 * @brief Apply staggered phases to a gauge field, in all four directions, without the t boundary sign
 *
 * @tparam real Floating point type of the gauge field
 * @param[out] gauge Generated QDP-ordered gauge field
 * @param[in] Vh One-half of the local volume
 * @param[in] X Full-parity local dimensions
 * @param[in] phase_type Staggered phase type
 */
template <typename real> struct ApplyGaugeStaggeredPhase {
  void operator()(void *const *gauge_, int Vh, const int X[], QudaStaggeredPhase phase_type)
  {
    const auto gauge = typed_ptr_array<real *>(gauge_);

    int dims[4] = {X[0], X[1], X[2], X[3]};
    int X1 = X[0];
    int X2 = X[1];
    int X3 = X[2];

    // the t boundary sign is applyGaugeTemporalBCs's, so the phases are taken with a periodic t
    for (int d = 0; d < 4; d++) {
#pragma omp parallel for
      for (int i = 0; i < Vh; i++) {
        for (int parity = 0; parity < 2; parity++) {
          int index = fullLatticeIndex(dims, i, parity);
          int i4 = index / (X3 * X2 * X1);
          int i3 = (index - i4 * (X3 * X2 * X1)) / (X2 * X1);
          int i2 = (index - i4 * (X3 * X2 * X1) - i3 * (X2 * X1)) / X1;
          int i1 = index - i4 * (X3 * X2 * X1) - i3 * (X2 * X1) - i2 * X1;

          real sign = getStaggeredPhase<real>(i1, i2, i3, i4, X, d, QUDA_PERIODIC_T, phase_type);

          for (int j = 0; j < 18; j++) { gauge[d][(parity * Vh + i) * gauge_site_size + j] *= sign; }
        }
      }
    }
  }
};

void applyGaugeStaggeredPhase(void *const *gauge, int Vh, const int X[], QudaPrecision precision,
                              QudaStaggeredPhase phase_type)
{
  instantiate_host<ApplyGaugeStaggeredPhase>(precision, gauge, Vh, X, phase_type);
}

void applyGaugeStaggeredPhase(quda::GaugeField &gauge, QudaStaggeredPhase phase_type)
{
  if (gauge.Location() != QUDA_CPU_FIELD_LOCATION) errorQuda("applyGaugeStaggeredPhase needs a host gauge field");
  if (gauge.GhostExchange() == QUDA_GHOST_EXCHANGE_EXTENDED)
    errorQuda("applyGaugeStaggeredPhase does not support extended gauge fields");
  const int X[4] = {gauge.X()[0], gauge.X()[1], gauge.X()[2], gauge.X()[3]};
  // not raw_pointer(): it returns a static buffer that every later call overwrites
  if (gauge.Order() == QUDA_QDP_GAUGE_ORDER) {
    auto arrays = gauge.data_array();
    applyGaugeStaggeredPhase(arrays.data, static_cast<int>(gauge.VolumeCB()), X, gauge.Precision(), phase_type);
  } else {
    GaugeFieldParam param(gauge);
    param.order = QUDA_QDP_GAUGE_ORDER;
    param.create = QUDA_NULL_FIELD_CREATE;
    GaugeField u(param);
    u.copy(gauge);
    auto arrays = u.data_array();
    applyGaugeStaggeredPhase(arrays.data, static_cast<int>(u.VolumeCB()), X, u.Precision(), phase_type);
    gauge.copy(u);
  }
}

void applyGaugeFieldScaling(void *const *gauge, int Vh, const QudaGaugeParam &param, QudaPrecision precision)
{
  if (param.anisotropy != 1) applyGaugeSpatialAnisotropy(gauge, Vh, param.anisotropy, precision);

  applyGaugeTemporalBCs(gauge, Vh, param.t_boundary, precision);

  if (param.gauge_fix) emulateGaugeTemporalGauge(gauge, Vh, precision);
}

/**
 * @brief Constructs a 3x3 identity gauge field
 *
 * @tparam real Floating point type of the gauge field
 * @param[out] gauge Generated QDP-ordered gauge field
 */
template <typename real> struct ConstructIdentityGaugeField {
  void operator()(void *const *gauge_)
  {
    const auto gauge = typed_ptr_array<real *>(gauge_);

    real *gaugeOdd[4], *gaugeEven[4];
    for (int dir = 0; dir < 4; dir++) {
      gaugeEven[dir] = gauge[dir];
      gaugeOdd[dir] = gauge[dir] + Vh * gauge_site_size;
    }

    for (int dir = 0; dir < 4; dir++) {
#pragma omp parallel for
      for (int i = 0; i < Vh; i++) {
        for (int m = 0; m < 3; m++) {
          for (int n = 0; n < 3; n++) {
            gaugeEven[dir][i * (3 * 3 * 2) + m * (3 * 2) + n * (2) + 0] = (m == n) ? 1 : 0;
            gaugeEven[dir][i * (3 * 3 * 2) + m * (3 * 2) + n * (2) + 1] = 0.0;
            gaugeOdd[dir][i * (3 * 3 * 2) + m * (3 * 2) + n * (2) + 0] = (m == n) ? 1 : 0;
            gaugeOdd[dir][i * (3 * 3 * 2) + m * (3 * 2) + n * (2) + 1] = 0.0;
          }
        }
      }
    }
  }
};

void constructIdentityGaugeField(void *const *gauge, QudaPrecision precision)
{
  instantiate_host<ConstructIdentityGaugeField>(precision, gauge);
}

/**
 * @brief Constructs a random unitary gauge field
 *
 * @tparam real Floating point type of the gauge field
 * @param[out] gauge Generated QDP-ordered gauge field
 */
template <typename real> struct ConstructRandomSU3GaugeField {
  void operator()(void *const *gauge_)
  {
    using complex = std::complex<real>;

    const auto gauge = typed_ptr_array<real *>(gauge_);

    real *gaugeOdd[4], *gaugeEven[4];
    for (int dir = 0; dir < 4; dir++) {
      gaugeEven[dir] = gauge[dir];
      gaugeOdd[dir] = gauge[dir] + Vh * gauge_site_size;
    }

    // Define normalize, orthogonalize, and accumulateConjugateProduct locally since they aren't
    // used anywhere else

    // normalize the vector a
    auto normalize = [](complex *a, int len) -> void {
      double sum = 0.0;
      for (int i = 0; i < len; i++) sum += norm(a[i]);
      for (int i = 0; i < len; i++) a[i] /= sqrt(sum);
    };

    // orthogonalize vector b to vector a
    auto orthogonalize = [](complex *a, complex *b, int len) -> void {
      std::complex<double> dot = 0.0;
      for (int i = 0; i < len; i++) dot += conj(a[i]) * b[i];
      for (int i = 0; i < len; i++) b[i] -= static_cast<complex>(dot) * a[i];
    };

    // accumulate a conjugate product
    auto accumulateConjugateProduct = [](real *a, real *b, real *c, int sign) -> void {
      a[0] += sign * (b[0] * c[0] - b[1] * c[1]);
      a[1] -= sign * (b[0] * c[1] + b[1] * c[0]);
    };

    for (int dir = 0; dir < 4; dir++) {
#pragma omp parallel for
      for (int i = 0; i < Vh; i++) {
        for (int m = 1; m < 3; m++) {   // last 2 rows
          for (int n = 0; n < 3; n++) { // 3 columns
            gaugeEven[dir][i * (3 * 3 * 2) + m * (3 * 2) + n * (2) + 0] = random_uniform_host<real>(i, 0);
            gaugeEven[dir][i * (3 * 3 * 2) + m * (3 * 2) + n * (2) + 1] = random_uniform_host<real>(i, 0);
            gaugeOdd[dir][i * (3 * 3 * 2) + m * (3 * 2) + n * (2) + 0] = random_uniform_host<real>(i, 1);
            gaugeOdd[dir][i * (3 * 3 * 2) + m * (3 * 2) + n * (2) + 1] = random_uniform_host<real>(i, 1);
          }
        }
        normalize(reinterpret_cast<complex *>(gaugeEven[dir] + (i * 3 + 1) * 3 * 2), 3);
        orthogonalize(reinterpret_cast<complex *>(gaugeEven[dir] + (i * 3 + 1) * 3 * 2),
                      reinterpret_cast<complex *>(gaugeEven[dir] + (i * 3 + 2) * 3 * 2), 3);
        normalize(reinterpret_cast<complex *>(gaugeEven[dir] + (i * 3 + 2) * 3 * 2), 3);

        normalize(reinterpret_cast<complex *>(gaugeOdd[dir] + (i * 3 + 1) * 3 * 2), 3);
        orthogonalize(reinterpret_cast<complex *>(gaugeOdd[dir] + (i * 3 + 1) * 3 * 2),
                      reinterpret_cast<complex *>(gaugeOdd[dir] + (i * 3 + 2) * 3 * 2), 3);
        normalize(reinterpret_cast<complex *>(gaugeOdd[dir] + (i * 3 + 2) * 3 * 2), 3);

        {
          real *w = gaugeEven[dir] + (i * 3 + 0) * 3 * 2;
          real *u = gaugeEven[dir] + (i * 3 + 1) * 3 * 2;
          real *v = gaugeEven[dir] + (i * 3 + 2) * 3 * 2;

          for (int n = 0; n < 6; n++) w[n] = 0.0;
          accumulateConjugateProduct(w + 0 * (2), u + 1 * (2), v + 2 * (2), +1);
          accumulateConjugateProduct(w + 0 * (2), u + 2 * (2), v + 1 * (2), -1);
          accumulateConjugateProduct(w + 1 * (2), u + 2 * (2), v + 0 * (2), +1);
          accumulateConjugateProduct(w + 1 * (2), u + 0 * (2), v + 2 * (2), -1);
          accumulateConjugateProduct(w + 2 * (2), u + 0 * (2), v + 1 * (2), +1);
          accumulateConjugateProduct(w + 2 * (2), u + 1 * (2), v + 0 * (2), -1);
        }

        {
          real *w = gaugeOdd[dir] + (i * 3 + 0) * 3 * 2;
          real *u = gaugeOdd[dir] + (i * 3 + 1) * 3 * 2;
          real *v = gaugeOdd[dir] + (i * 3 + 2) * 3 * 2;

          for (int n = 0; n < 6; n++) w[n] = 0.0;
          accumulateConjugateProduct(w + 0 * (2), u + 1 * (2), v + 2 * (2), +1);
          accumulateConjugateProduct(w + 0 * (2), u + 2 * (2), v + 1 * (2), -1);
          accumulateConjugateProduct(w + 1 * (2), u + 2 * (2), v + 0 * (2), +1);
          accumulateConjugateProduct(w + 1 * (2), u + 0 * (2), v + 2 * (2), -1);
          accumulateConjugateProduct(w + 2 * (2), u + 0 * (2), v + 1 * (2), +1);
          accumulateConjugateProduct(w + 2 * (2), u + 1 * (2), v + 0 * (2), -1);
        }
      }
    }
  }
};

void constructRandomSU3GaugeField(void *const *gauge, QudaPrecision precision)
{
  instantiate_host<ConstructRandomSU3GaugeField>(precision, gauge);
}

/**
 * @brief Construct independent Gaussian SU(3) links by algebra projection and exponentiation.
 *
 * @tparam real Floating point type of the gauge field.
 * @param[out] gauge Generated QDP-ordered gauge field.
 * @param[in] width Gaussian width sigma applied to each matrix component.
 */
template <typename real> struct ConstructGaussianSU3GaugeField {
  void operator()(void *const *gauge_, double width)
  {
    using complex = std::complex<real>;
    const auto gauge = typed_ptr_array<real *>(gauge_);

    for (int dir = 0; dir < 4; dir++) {
#pragma omp parallel for
      for (int i = 0; i < Vh; i++) {
        for (int parity = 0; parity < 2; parity++) {
          Matrix<3, complex> matrix;
          for (int row = 0; row < 3; row++) {
            for (int col = 0; col < 3; col++) {
              const real re = random_gaussian_host<real>(i, parity, 0, width);
              const real im = random_gaussian_host<real>(i, parity, 0, width);
              matrix(row, col) = complex(re, im);
            }
          }
          make_herm(matrix);
          const auto link = exponentiate_iQ(matrix);

          auto out = reinterpret_cast<complex *>(gauge[dir] + (parity * Vh + i) * gauge_site_size);
          for (int row = 0; row < 3; row++) {
            for (int col = 0; col < 3; col++) { out[row * 3 + col] = link(row, col); }
          }
        }
      }
    }
  }
};

void constructGaussianSU3GaugeField(void *const *gauge, QudaPrecision precision, double width)
{
  instantiate_host<ConstructGaussianSU3GaugeField>(precision, gauge, width);
}

const char *getGaugeInputStr(GaugeInputMode mode)
{
  switch (mode) {
  case GaugeInputMode::HAAR: return "haar";
  case GaugeInputMode::UNIT: return "unit";
  case GaugeInputMode::GAUSSIAN_SU3: return "gaussian-su3";
  case GaugeInputMode::LOAD: return "load";
  }
  errorQuda("Invalid gauge input mode %d", static_cast<int>(mode));
  return "invalid";
}

HostGaugeInput::HostGaugeInput(const QudaGaugeParam &gauge_param, int argc, char **argv, GaugeInputMode default_mode,
                               QudaStaggeredPhase phase)
{
  quda::GaugeFieldParam field_param(gauge_param);
  field_param.location = QUDA_CPU_FIELD_LOCATION;
  field_param.order = QUDA_QDP_GAUGE_ORDER;
  field_param.create = QUDA_NULL_FIELD_CREATE;
  input = quda::GaugeField(field_param);
  constructHostGaugeInputField(input, gauge_param, argc, argv, default_mode, phase);
}

GaugeInputMode resolveGaugeInputMode(GaugeInputMode default_mode)
{
  const bool explicit_input = !gauge_input.empty();
  const bool has_load = !latfile.empty();

  if (explicit_input) {
    GaugeInputMode mode = GaugeInputMode::HAAR;
    if (gauge_input == "unit")
      mode = GaugeInputMode::UNIT;
    else if (gauge_input == "gaussian-su3")
      mode = GaugeInputMode::GAUSSIAN_SU3;
    else if (gauge_input == "load")
      mode = GaugeInputMode::LOAD;

    if (mode != GaugeInputMode::GAUSSIAN_SU3 && gauge_input_width_explicit) {
      errorQuda("--gauge-input-width requires --gauge-input gaussian-su3");
    }
    if (mode != GaugeInputMode::LOAD && has_load) {
      errorQuda("--load-gauge conflicts with explicit --gauge-input %s", gauge_input.c_str());
    }
    if (mode == GaugeInputMode::LOAD && !has_load) { errorQuda("--gauge-input load requires --load-gauge"); }
    if (mode == GaugeInputMode::GAUSSIAN_SU3 && (!std::isfinite(gauge_input_width) || gauge_input_width < 0)) {
      errorQuda("--gauge-input-width must be finite and nonnegative");
    }
    return mode;
  }

  if (has_load) errorQuda("--load-gauge %s needs --gauge-input load to load it", latfile.c_str());
  return default_mode;
}

quda::GaugeField plainHostGaugeFieldReference(const std::array<void *, 4> &gauge, QudaPrecision precision,
                                              const int (&X)[4])
{
  QudaGaugeParam gauge_param = newQudaGaugeParam();
  for (int d = 0; d < 4; d++) gauge_param.X[d] = X[d];
  gauge_param.type = QUDA_GENERAL_LINKS;
  gauge_param.gauge_order = QUDA_QDP_GAUGE_ORDER;
  gauge_param.cpu_prec = precision;
  gauge_param.t_boundary = QUDA_PERIODIC_T;
  gauge_param.anisotropy = 1.0;
  gauge_param.gauge_fix = QUDA_GAUGE_FIXED_NO;
  GaugeFieldParam param(gauge_param, const_cast<void **>(gauge.data()));
  param.ghostExchange = QUDA_GHOST_EXCHANGE_NO;
  return GaugeField(param);
}

quda::GaugeField plainHostGaugeFieldReference(const quda::GaugeField &host)
{
  if (host.Location() != QUDA_CPU_FIELD_LOCATION || host.Order() != QUDA_QDP_GAUGE_ORDER
      || host.Geometry() != QUDA_VECTOR_GEOMETRY)
    errorQuda("Expected a host gauge field in QDP order of vector geometry, not location %d, order %d and geometry %d",
              host.Location(), host.Order(), host.Geometry());
  auto arrays = host.data_array();
  const auto &x = host.X();
  const int X[4] = {x[0], x[1], x[2], x[3]};
  return plainHostGaugeFieldReference({arrays[0], arrays[1], arrays[2], arrays[3]}, host.Precision(), X);
}

void loadPlainHostGaugeField(const std::string &file, void *const *gauge, const QudaGaugeParam &gauge_param)
{
  auto u = plainHostGaugeFieldReference({gauge[0], gauge[1], gauge[2], gauge[3]}, gauge_param.cpu_prec, gauge_param.X);
  quda::GaugeIO(file, quda::FileIOParam(gauge_param.file_io_param)).load(u);
}

void constructHostGaugeInputField(void *const *gauge, const QudaGaugeParam &gauge_param, int, char **,
                                  GaugeInputMode default_mode, QudaStaggeredPhase phase)
{
  // the tests' gauge input takes MILC's phases or none
  if (phase != QUDA_STAGGERED_PHASE_NO && phase != QUDA_STAGGERED_PHASE_MILC)
    errorQuda("Unsupported staggered phase type %d for gauge input", phase);

  switch (resolveGaugeInputMode(default_mode)) {
  case GaugeInputMode::HAAR: constructRandomSU3GaugeField(gauge, gauge_param.cpu_prec); break;
  case GaugeInputMode::UNIT: constructIdentityGaugeField(gauge, gauge_param.cpu_prec); break;
  case GaugeInputMode::GAUSSIAN_SU3:
    constructGaussianSU3GaugeField(gauge, gauge_param.cpu_prec, gauge_input_width);
    break;
  case GaugeInputMode::LOAD:
    logQuda(QUDA_VERBOSE, "Loading the gauge field in %s\n", latfile.c_str());
    loadPlainHostGaugeField(latfile, gauge, gauge_param);
    break;
  }

  applyGaugeFieldScaling(gauge, Vh, gauge_param, gauge_param.cpu_prec);
  if (phase != QUDA_STAGGERED_PHASE_NO) applyGaugeStaggeredPhase(gauge, Vh, gauge_param.X, gauge_param.cpu_prec, phase);
}

void constructHostGaugeInputField(quda::GaugeField &gauge, const QudaGaugeParam &gauge_param, int argc, char **argv,
                                  GaugeInputMode default_mode, QudaStaggeredPhase phase)
{
  if (gauge.Order() == QUDA_QDP_GAUGE_ORDER) {
    constructHostGaugeInputField(static_cast<void *const *>(gauge.raw_pointer()), gauge_param, argc, argv, default_mode,
                                 phase);
  } else {
    GaugeFieldParam param(gauge);
    param.order = QUDA_QDP_GAUGE_ORDER;
    param.create = QUDA_NULL_FIELD_CREATE;
    GaugeField u(param);
    constructHostGaugeInputField(static_cast<void *const *>(u.raw_pointer()), gauge_param, argc, argv, default_mode,
                                 phase);
    gauge = u;
  }
}

/**
 * @brief Multiplies each link of a gauge field by a random U(1) phase
 *
 * @tparam real Floating point type of the gauge field
 * @param[in,out] gauge QDP-ordered gauge field
 * @param[in] distribution Distribution of the phase angles: uniform in [0, 2 pi), or Gaussian of the given width
 * @param[in] width Width of a Gaussian distribution; unused for a uniform one
 */
template <typename real> struct ApplyRandomU1Phase {
  void operator()(void *const *gauge_, RandomDistribution distribution, double width)
  {
    const auto gauge = typed_ptr_array<real *>(gauge_);

    for (int dir = 0; dir < 4; dir++) {
#pragma omp parallel for
      for (int i = 0; i < Vh; i++) {
        for (int parity = 0; parity < 2; parity++) {
          // create a random phase
          double phase = distribution == RandomDistribution::UNIFORM ?
            random_uniform_host<double>(i, parity, 0, 2 * M_PI) :
            random_gaussian_host<double>(i, parity, 0, width);
          std::complex<double> u1 = std::polar(1.0, phase);

          // rescale the whole link
          auto link = reinterpret_cast<std::complex<real> *>(gauge[dir] + (parity * Vh + i) * gauge_site_size);
          for (auto j = 0lu; j < gauge_site_size / 2; j++) link[j] *= u1;
        }
      }
    }
  }
};

void applyRandomU1Phase(void *const *gauge, QudaPrecision precision, RandomDistribution distribution, double width)
{
  instantiate_host<ApplyRandomU1Phase>(precision, gauge, distribution, width);
}

/**
 * @brief Constructs a "gauge field" of random (sane, invertable) matrices
 *
 * @tparam real Floating point type of the gauge field
 * @param[out] gauge Generated QDP-ordered gauge field
 */
template <typename real> struct ConstructRandomMatrixGaugeField {
  void operator()(void *const *gauge_)
  {
    const auto gauge = typed_ptr_array<real *>(gauge_);

    // Encapsulate creating a random matrix in a lambda to simplify making sure
    // the matrix is invertable
    auto randomMatrix = [](real *link, int i, int parity) -> void {
      for (int m = 0; m < 3; m++) {   // 3 rows
        for (int n = 0; n < 3; n++) { // 3 columns
          link[m * (3 * 2) + n * (2) + 0] = 0.8 * random_uniform_host<real>(i, parity, -1, 1);
          link[m * (3 * 2) + n * (2) + 1] = 1.3 * random_uniform_host<real>(i, parity, -1, 1);
        }
      }
    };

    auto isReasonable = [](real *link) -> bool {
      auto mat = reinterpret_cast<std::complex<real> *>(link);

      auto det = mat[0 * 3 + 0] * (mat[1 * 3 + 1] * mat[2 * 3 + 2] - mat[1 * 3 + 2] * mat[2 * 3 + 1])
        - mat[0 * 3 + 1] * (mat[1 * 3 + 0] * mat[2 * 3 + 2] - mat[1 * 3 + 2] * mat[2 * 3 + 0])
        + mat[0 * 3 + 2] * (mat[1 * 3 + 0] * mat[2 * 3 + 1] - mat[1 * 3 + 1] * mat[2 * 3 + 0]);

      // the 1e-3 is arbitrary
      if (std::abs(det) > 1e-3)
        return true;
      else
        return false;
    };

    for (int dir = 0; dir < 4; dir++) {
#pragma omp parallel for
      for (int i = 0; i < Vh; i++) {
        for (int parity = 0; parity < 2; parity++) {
          real *link = gauge[dir] + (parity * Vh + i) * gauge_site_size;
          do {
            randomMatrix(link, i, parity);
          } while (!isReasonable(link));
        }
      }
    }
  }
};

void constructRandomMatrixGaugeField(void *const *gauge, QudaPrecision precision)
{
  instantiate_host<ConstructRandomMatrixGaugeField>(precision, gauge);
}

/**
 * @brief Adds some non-unitary noise to each real component of a gauge field
 *
 * @tparam real Floating point type of the gauge field
 * @param[in,out] gauge Generated QDP-ordered gauge field
 * @param[in] scale Scale of the noise: the half-width of a uniform distribution, or the width of a Gaussian one
 * @param[in] distribution Distribution of the noise
 */
template <typename real> struct AddNoiseToGaugeField {
  void operator()(void *const *gauge_, double scale, RandomDistribution distribution)
  {
    const auto gauge = typed_ptr_array<real *>(gauge_);
    // originally in createNoisyLinkCPU in tests/hisq_unitarize_force_test.cpp
    for (int dir = 0; dir < 4; ++dir) {
#pragma omp parallel for
      for (int i = 0; i < Vh; ++i) {
        for (int parity = 0; parity < 2; parity++) {
          for (size_t c = 0lu; c < gauge_site_size; c++) {
            real *link = gauge[dir] + (parity * Vh + i) * gauge_site_size + c;
            *link += distribution == RandomDistribution::UNIFORM ? random_uniform_host<real>(i, parity, -scale, scale) :
                                                                   random_gaussian_host<real>(i, parity, 0, scale);
          }
        }
      }
    }
  }
};

void addNoiseToGaugeField(void *const *gauge, double scale, QudaPrecision precision, RandomDistribution distribution)
{
  instantiate_host<AddNoiseToGaugeField>(precision, gauge, scale, distribution);
}

void constructRandomGaugeField(void *const *gauge, const QudaGaugeParam &param, QudaPrecision precision,
                               QudaDslashType dslash_type)
{

  // Next set boundary conditions, phases, scalings, etc based on what the dslash_type may dictate wanting
  if (param.type == QUDA_WILSON_LINKS) {
    // Generate a random SU3 field, apply boundary conditions, scalings, etc
    constructRandomSU3GaugeField(gauge, precision);
    applyGaugeFieldScaling(gauge, Vh, param, precision);
  } else if (param.type == QUDA_ASQTAD_LONG_LINKS) {
    // Generate a random SU3 field, apply staggered phases, boundary conditions,
    // scalings, etc, depending on if we're actually requesting staggered or
    // hisq long links
    constructRandomSU3GaugeField(gauge, precision);
    applyGaugeFieldScaling_long(gauge, Vh, param, dslash_type, precision);
  } else if (param.type == QUDA_ASQTAD_FAT_LINKS) {
    // Generate an invertable and sane but otherwise random 3x3 matrix field
    constructRandomMatrixGaugeField(gauge, precision);
  } else {
    errorQuda("Invalid dslash_type %d", dslash_type);
  }
}

void constructQudaGaugeField(void *const *gauge, GaugeFieldConstructionType type, const QudaGaugeParam &param,
                             QudaPrecision precision)
{
  if (type == GaugeFieldConstructionType::UNIT_GAUGE) {
    // populate an identity gauge field
    constructIdentityGaugeField(gauge, precision);

    // apply anisotropy, boundary conditions
    applyGaugeFieldScaling(gauge, Vh, param, precision);
  } else if (type == GaugeFieldConstructionType::RANDOM_GAUGE) {
    constructRandomGaugeField(gauge, param, precision);
  } else {
    // Loaded a field, apply anisotropy, boundary conditions
    applyGaugeFieldScaling(gauge, Vh, param, precision);
  }
}

void applyGaugeFieldScaling_long(void *const *gauge, int Vh, const QudaGaugeParam &param, QudaDslashType dslash_type,
                                 QudaPrecision precision)
{
  // rescale long links by the appropriate coefficient
  if (dslash_type == QUDA_ASQTAD_DSLASH) applyGaugeLongLinkScaling(gauge, Vh, param.tadpole_coeff, precision);

  // apply staggered phases WITHOUT the temporal boundary conditions
  // The temporal boundary conditions are (carefully) applied in
  // applyGaugeTemporalBCs
  applyGaugeStaggeredPhase(gauge, Vh, param.X, precision, QUDA_STAGGERED_PHASE_MILC);

  applyGaugeTemporalBCs(gauge, Vh, param.t_boundary, precision, dslash_type == QUDA_ASQTAD_DSLASH);
}
