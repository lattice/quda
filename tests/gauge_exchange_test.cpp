#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include <quda.h>
#include <comm_quda.h>
#include <gauge_field.h>

#include <gtest/gtest.h>

#include "host_utils.h"
#include "command_line_params.h"
#include "force_utils.hpp"
#include "host_rng.hpp"
#include "index_utils.hpp"
#include "misc.h"
#include "test.h"

using namespace quda;

using matrix = Matrix<3, std::complex<double>>;

/** Whether to test all 16 partition layouts instead of the reduced set, set by --all-partitions */
static bool ctest_all_partitions = false;

/**
 * @brief Return the link of a global site in a direction: a Gaussian SU(3) matrix of width 1, built as in
 * constructGaussianSU3GaugeField from a generator seeded from the link's global index and direction, in the manner
 * initRand seeds its per-site generators. Every rank gets the same link for the same global site, so the test can
 * compute what a neighbouring rank holds. Unless su3 is true, the link is also multiplied by a U(1) phase, which
 * reconstruct-13 and -9 store separately.
 *
 * @param[in] global_index Global lexicographic index of the site
 * @param[in] dir Direction of the link, in [0, geometry)
 * @param[in] geometry Number of links per site
 * @param[in] su3 Whether the link must be in SU(3)
 * @return The link
 */
static matrix linkValue(uint64_t global_index, int dir, int geometry, bool su3)
{
  host_rng_t rng(17 * (global_index * geometry + dir) + 137);
  std::normal_distribution<double> gaussian;
  matrix q;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) q(i, j) = std::complex<double>(gaussian(rng), gaussian(rng));
  make_herm(q);
  matrix u = exponentiate_iQ(q);
  if (!su3) u = std::polar(1.0, 2.0 * M_PI * std::uniform_real_distribution<double>()(rng)) * u;
  return u;
}

/**
 * @brief Write a link into a QDP- or MILC-ordered host gauge field.
 *
 * @param[out] field Host gauge field, in double or single precision
 * @param[in] i Site index, in [0, field.Volume())
 * @param[in] dir Direction of the link
 * @param[in] u Link to write, converted to the precision of field
 */
static void setLink(GaugeField &field, size_t i, int dir, const matrix &u)
{
  auto set = [&](auto &out) {
    using complex = std::remove_reference_t<decltype(out(0, 0))>;
    for (int r = 0; r < 3; r++)
      for (int c = 0; c < 3; c++) out(r, c) = static_cast<complex>(u(r, c));
  };
  if (field.Precision() == QUDA_DOUBLE_PRECISION)
    set(*get_link<double>(field, i, dir));
  else
    set(*get_link<float>(field, i, dir));
}

/**
 * @brief Return the largest absolute difference between the elements of a link in two QDP- or MILC-ordered host gauge
 * fields of the same order, precision and dimensions.
 *
 * @param[in] a First host gauge field, in double or single precision
 * @param[in] b Second host gauge field
 * @param[in] i Site index, in [0, a.Volume())
 * @param[in] dir Direction of the link
 * @return Largest absolute difference
 */
static double linkDeviation(const GaugeField &a, const GaugeField &b, size_t i, int dir)
{
  auto deviation = [](const auto &u, const auto &v) {
    double max = 0.0;
    for (int r = 0; r < 3; r++)
      for (int c = 0; c < 3; c++) max = std::max(max, static_cast<double>(std::abs(u(r, c) - v(r, c))));
    return max;
  };
  if (a.Precision() == QUDA_DOUBLE_PRECISION)
    return deviation(*get_link<double>(a, i, dir), *get_link<double>(b, i, dir));
  return deviation(*get_link<float>(a, i, dir), *get_link<float>(b, i, dir));
}

/**
 * @brief Test parameters, in order: the precision of the field under test; the location of the field under test; the
 * order of the host fields; the reconstruct type of the field under test, always QUDA_RECONSTRUCT_NO on the host; the
 * geometry; the extension radius in each dimension that is extended; whether all dimensions are extended rather than
 * only the partitioned ones; no_comms_fill; whether the interior is filled with copyExtendedGauge from a regular field
 * rather than directly; and the partition layout, a bit mask of the dimensions to partition.
 */
using test_t = ::testing::tuple<QudaPrecision, QudaFieldLocation, QudaGaugeFieldOrder, QudaReconstructType,
                                QudaFieldGeometry, std::array<int, 4>, bool, bool, bool, int>;

/**
 * @brief Test of GaugeField::exchangeExtendedGhost: fill the interior of an extended field with links that depend only
 * on their global coordinates and its halo with a sentinel, exchange, and check every site against a host reference
 * built from the same links.
 */
class GaugeExchangeTest : public ::testing::TestWithParam<test_t>
{
protected:
  QudaPrecision test_prec;        /** Precision of the field under test */
  QudaFieldLocation location;     /** Location of the field under test */
  QudaGaugeFieldOrder host_order; /** Order of the host fields */
  QudaReconstructType recon;      /** Reconstruct type of the field under test */
  QudaFieldGeometry geometry;     /** Geometry of all fields */
  std::array<int, 4> radius;      /** Extension radius in each dimension that is extended */
  bool extend_all;                /** Whether every dimension is extended, rather than only the partitioned ones */
  bool no_comms_fill;             /** Argument of exchangeExtendedGhost */
  bool copy_extended;             /** Whether the interior is filled with copyExtendedGauge */
  int partition;                  /** Bit mask of the dimensions to partition */

  lat_dim_t X = {}; /** Local lattice dimensions */
  lat_dim_t R = {}; /** Extension radius in each dimension */

  /**
   * @brief Return whether the links must be in SU(3): reconstruct-12 and -8 need it, while the other types also store a
   * U(1) phase.
   *
   * @return Whether the links must be in SU(3)
   */
  bool su3() const { return recon == QUDA_RECONSTRUCT_12 || recon == QUDA_RECONSTRUCT_8; }

  /**
   * @brief Return the precision of the host fields: the test precision, except single for half-precision device fields.
   *
   * @return Precision of the host fields
   */
  QudaPrecision hostPrecision() const { return test_prec == QUDA_HALF_PRECISION ? QUDA_SINGLE_PRECISION : test_prec; }

  /**
   * @brief Return whether to skip this case before setting up the partitioning: if its precision or reconstruct type
   * is not built, it duplicates another case, or its partition layout is not in the reduced set.
   *
   * @return Whether to skip the case
   */
  bool skipParams() const
  {
    if ((QUDA_PRECISION & test_prec) == 0 || (QUDA_RECONSTRUCT & getReconstructNibble(recon)) == 0) return true;
    // no_comms_fill only affects dimensions that are extended but not partitioned
    if (!extend_all && no_comms_fill) return true;
    const std::array<bool, 16> partition_enabled {true, true,  true,  false, true, false, false, false,
                                                  true, false, false, false, true, false, true,  true};
    return !ctest_all_partitions && !partition_enabled[partition];
  }

  /**
   * @brief Return whether to skip this case once its extension radius is known: if nothing is extended or a radius
   * exceeds the local dimension.
   *
   * @return Whether to skip the case
   */
  bool skipRadius() const
  {
    bool extended = false;
    for (int d = 0; d < 4; d++) {
      if (R[d] > X[d]) return true;
      extended = extended || R[d] > 0;
    }
    return !extended;
  }

  /**
   * @brief Return the parameters of a host or device gauge field with the local dimensions extended by r, in the test
   * geometry, with periodic boundary conditions, in the test precision on the device and hostPrecision() on the host.
   *
   * @param[in] location Location of the field
   * @param[in] order Order of the field if it is on the host; device fields use the native order
   * @param[in] recon Reconstruct type
   * @param[in] r Extension radius in each dimension
   * @param[in] ghost_exchange Ghost exchange type, QUDA_GHOST_EXCHANGE_EXTENDED or QUDA_GHOST_EXCHANGE_NO
   * @return The field parameters
   */
  GaugeFieldParam fieldParam(QudaFieldLocation location, QudaGaugeFieldOrder order, QudaReconstructType recon,
                             const lat_dim_t &r, QudaGhostExchange ghost_exchange) const
  {
    lat_dim_t x = {};
    for (int d = 0; d < 4; d++) x[d] = X[d] + 2 * r[d];
    const QudaPrecision precision = location == QUDA_CUDA_FIELD_LOCATION ? test_prec : hostPrecision();
    GaugeFieldParam param(x, precision, recon, 0, geometry, ghost_exchange);
    param.location = location;
    param.order = order;
    if (location == QUDA_CUDA_FIELD_LOCATION) param.setPrecision(precision, true);
    param.link_type = su3() ? QUDA_SU3_LINKS : QUDA_GENERAL_LINKS;
    param.t_boundary = QUDA_PERIODIC_T;
    param.siteSubset = QUDA_FULL_SITE_SUBSET;
    param.nFace = 1;
    param.create = QUDA_NULL_FIELD_CREATE;
    for (int d = 0; d < 4; d++) param.r[d] = r[d];
    return param;
  }

  /**
   * @brief Return the global lexicographic index of the site with local coordinates x, wrapped periodically.
   *
   * @param[in] x Local coordinates, which may lie outside [0, X) in the halo
   * @return Global lexicographic index
   */
  uint64_t globalIndex(const int x[4]) const
  {
    uint64_t index = 0;
    for (int d = 3; d >= 0; d--) {
      const int global_dim = comm_dim(d) * X[d];
      const int g = ((comm_coord(d) * X[d] + x[d]) % global_dim + global_dim) % global_dim;
      index = index * global_dim + g;
    }
    return index;
  }

  /**
   * @brief Compute the local coordinates of a site of an extended field. In the halo they lie outside [0, X). Sites
   * are labelled by the parity of their local coordinates, the convention of copyExtendedGauge and getIndexExtended,
   * which differs from the parity of the extended coordinates when the sum of the radii is odd.
   *
   * @param[out] x Local coordinates
   * @param[in] cb Checkerboard index within the parity
   * @param[in] parity Parity label of the site
   * @param[in] field Extended gauge field
   */
  void localCoords(int x[4], size_t cb, int parity, const GaugeField &field) const
  {
    const auto &ext = field.X();
    const auto &r = field.R();
    getCoords(x, static_cast<int>(cb), ext, (parity + r[0] + r[1] + r[2] + r[3]) & 1);
    for (int d = 0; d < 4; d++) x[d] -= r[d];
  }

  /**
   * @brief Return whether the exchange fills the halo in a dimension: it must be extended, and either partitioned or
   * filled locally because no_comms_fill is set.
   *
   * @param[in] d Dimension
   * @return Whether the halo in dimension d is filled
   */
  bool filled(int d) const { return R[d] > 0 && (comm_dim_partitioned(d) || no_comms_fill); }

  /**
   * @brief Return whether a site is in the interior of the extended field.
   *
   * @param[in] x Local coordinates of the site
   * @return Whether the site is in the interior
   */
  bool interior(const int x[4]) const
  {
    for (int d = 0; d < 4; d++)
      if (x[d] < 0 || x[d] >= X[d]) return false;
    return true;
  }

  /**
   * @brief Return whether a site should hold its own link after the exchange: interior sites always do, and a halo
   * site does if the halo is filled in every dimension it lies outside the interior in. Otherwise it should still hold
   * the sentinel.
   *
   * @param[in] x Local coordinates of the site
   * @return Whether the site should hold its own link
   */
  bool expectLink(const int x[4]) const
  {
    for (int d = 0; d < 4; d++)
      if ((x[d] < 0 || x[d] >= X[d]) && !filled(d)) return false;
    return true;
  }

public:
  /**
   * @brief Read the test parameters, force the partitioning, set the extension radius, and skip the case if needed.
   */
  void SetUp() override
  {
    test_prec = ::testing::get<0>(GetParam());
    location = ::testing::get<1>(GetParam());
    host_order = ::testing::get<2>(GetParam());
    recon = ::testing::get<3>(GetParam());
    geometry = ::testing::get<4>(GetParam());
    radius = ::testing::get<5>(GetParam());
    extend_all = ::testing::get<6>(GetParam());
    no_comms_fill = ::testing::get<7>(GetParam());
    copy_extended = ::testing::get<8>(GetParam());
    partition = ::testing::get<9>(GetParam());
    if (skipParams()) GTEST_SKIP();

    commDimPartitionedReset();
    for (int d = 0; d < 4; d++)
      if (partition & (1 << d)) commDimPartitionedSet(d);
    updateR();

    X = {xdim, ydim, zdim, tdim};
    for (int d = 0; d < 4; d++) R[d] = (extend_all || comm_dim_partitioned(d)) ? radius[d] : 0;
    if (skipRadius()) GTEST_SKIP();
  }

  /**
   * @brief Restore the partitioning set by the command line.
   */
  void TearDown() override
  {
    commDimPartitionedReset();
    updateR();
  }

  /**
   * @brief Run the test case: build the staging field and the reference on the host, copy the staging field into the
   * field under test (optionally refilling its interior with copyExtendedGauge), exchange, put the result and the
   * reference through the same storage round trip, and compare every link.
   */
  void run();
};

void GaugeExchangeTest::run()
{
  const lat_dim_t zero = {};

  uint64_t global_volume = 1;
  for (int d = 0; d < 4; d++) global_volume *= comm_dim(d) * X[d];
  // the halo starts out holding a sentinel, which any reconstruct type can store; its seed, one past the last global
  // site, differs from that of every link
  const matrix sentinel = linkValue(global_volume, 0, geometry, su3());
  auto link = [&](const int x[4], int dir) { return linkValue(globalIndex(x), dir, geometry, su3()); };

  // host staging field, with links in the interior and the sentinel in the halo, and host reference, with links where
  // expectLink holds and the sentinel elsewhere
  GaugeField staging(
    fieldParam(QUDA_CPU_FIELD_LOCATION, host_order, QUDA_RECONSTRUCT_NO, R, QUDA_GHOST_EXCHANGE_EXTENDED));
  GaugeField reference(
    fieldParam(QUDA_CPU_FIELD_LOCATION, host_order, QUDA_RECONSTRUCT_NO, R, QUDA_GHOST_EXCHANGE_EXTENDED));
  for (int parity = 0; parity < 2; parity++) {
    for (size_t cb = 0; cb < staging.VolumeCB(); cb++) {
      int x[4];
      localCoords(x, cb, parity, staging);
      const size_t i = parity * staging.VolumeCB() + cb;
      for (int dir = 0; dir < geometry; dir++) {
        setLink(staging, i, dir, interior(x) ? link(x, dir) : sentinel);
        setLink(reference, i, dir, expectLink(x) ? link(x, dir) : sentinel);
      }
    }
  }

  GaugeField field(fieldParam(location, host_order, recon, R, QUDA_GHOST_EXCHANGE_EXTENDED));
  field.copy(staging);

  if (copy_extended) {
    // refill the interior from a regular field, which relabels the parity of each site when sum(R) is odd
    GaugeField regular_host(
      fieldParam(QUDA_CPU_FIELD_LOCATION, host_order, QUDA_RECONSTRUCT_NO, zero, QUDA_GHOST_EXCHANGE_NO));
    for (int parity = 0; parity < 2; parity++) {
      for (size_t cb = 0; cb < regular_host.VolumeCB(); cb++) {
        int x[4];
        localCoords(x, cb, parity, regular_host);
        const size_t i = parity * regular_host.VolumeCB() + cb;
        for (int dir = 0; dir < geometry; dir++) setLink(regular_host, i, dir, link(x, dir));
      }
    }
    GaugeField regular(fieldParam(location, host_order, recon, zero, QUDA_GHOST_EXCHANGE_NO));
    regular.copy(regular_host);
    copyExtendedGauge(field, regular, location);
  }

  field.exchangeExtendedGhost(R, no_comms_fill);

  // reconstructed storage rounds links, so put the reference through the same round trip as the result
  staging.copy(field);
  GaugeField reference_stored(fieldParam(location, host_order, recon, R, QUDA_GHOST_EXCHANGE_EXTENDED));
  reference_stored.copy(reference);
  reference.copy(reference_stored);

  // the exchange unpacks and repacks each halo link twice, which loses precision for reconstruct-13, -9 and -8
  const bool lossy = recon == QUDA_RECONSTRUCT_13 || recon == QUDA_RECONSTRUCT_9 || recon == QUDA_RECONSTRUCT_8;
  const double tol = (lossy ? 10.0 : 1.0) * getTolerance(test_prec);
  int failures = 0;
  for (int parity = 0; parity < 2; parity++) {
    for (size_t cb = 0; cb < staging.VolumeCB(); cb++) {
      int x[4];
      localCoords(x, cb, parity, staging);
      const size_t i = parity * staging.VolumeCB() + cb;
      for (int dir = 0; dir < geometry; dir++) {
        const double deviation = linkDeviation(staging, reference, i, dir);
        if (deviation <= tol) continue;
        if (failures++ < 8) {
          std::stringstream ss;
          ss << "rank " << comm_rank() << ": link " << dir << " at local coordinates (" << x[0] << ", " << x[1] << ", "
             << x[2] << ", " << x[3] << ") deviates by " << deviation << " from "
             << (expectLink(x) ? "its link" : "the sentinel");
          // only rank 0 prints gtest failures
          if (comm_rank() == 0)
            ADD_FAILURE() << ss.str();
          else
            printf("%s\n", ss.str().c_str());
        }
      }
    }
  }
  comm_allreduce_int(failures);
  EXPECT_EQ(failures, 0) << failures << " links differ from the reference after the exchange";
}

TEST_P(GaugeExchangeTest, extended) { run(); }

/**
 * @brief Test of GaugeField::applyTBoundary on an extended, possibly reconstructed field: fill and exchange an extended
 * field as GaugeExchangeTest does, put the antiperiodic t sign into its links, and check every site, halo included,
 * against the host links with the sign of the last global t slice.  Run with --tdim 2 to make the halo wrap around the
 * global lattice more than once.
 */
class GaugeTBoundaryExchangeTest : public GaugeExchangeTest
{
};

TEST_P(GaugeTBoundaryExchangeTest, apply_extended)
{
  uint64_t global_volume = 1;
  for (int d = 0; d < 4; d++) global_volume *= comm_dim(d) * X[d];
  const matrix sentinel = linkValue(global_volume, 0, geometry, su3());
  const int global_t = comm_dim(3) * X[3];
  auto link = [&](const int x[4], int dir) { return linkValue(globalIndex(x), dir, geometry, su3()); };
  // the t links of the last global time slice carry the sign
  auto sign = [&](const int x[4], int dir) {
    const int t = ((comm_coord(3) * X[3] + x[3]) % global_t + global_t) % global_t;
    return dir == 3 && t == global_t - 1 ? -1.0 : 1.0;
  };

  GaugeField staging(
    fieldParam(QUDA_CPU_FIELD_LOCATION, host_order, QUDA_RECONSTRUCT_NO, R, QUDA_GHOST_EXCHANGE_EXTENDED));
  GaugeField reference(
    fieldParam(QUDA_CPU_FIELD_LOCATION, host_order, QUDA_RECONSTRUCT_NO, R, QUDA_GHOST_EXCHANGE_EXTENDED));
  for (int parity = 0; parity < 2; parity++) {
    for (size_t cb = 0; cb < staging.VolumeCB(); cb++) {
      int x[4];
      localCoords(x, cb, parity, staging);
      const size_t i = parity * staging.VolumeCB() + cb;
      for (int dir = 0; dir < geometry; dir++) {
        setLink(staging, i, dir, interior(x) ? link(x, dir) : sentinel);
        setLink(reference, i, dir, expectLink(x) ? sign(x, dir) * link(x, dir) : sentinel);
      }
    }
  }

  GaugeField field(fieldParam(location, host_order, recon, R, QUDA_GHOST_EXCHANGE_EXTENDED));
  field.copy(staging);
  field.exchangeExtendedGhost(R, no_comms_fill);
  field.applyTBoundary();
  EXPECT_EQ(field.TBoundary(), QUDA_ANTI_PERIODIC_T);

  // the host copy reconstructs the links under the field's antiperiodic label
  auto result_param = fieldParam(QUDA_CPU_FIELD_LOCATION, host_order, QUDA_RECONSTRUCT_NO, R, QUDA_GHOST_EXCHANGE_EXTENDED);
  result_param.t_boundary = QUDA_ANTI_PERIODIC_T;
  GaugeField result(result_param);
  result.copy(field);

  const double tol = (recon == QUDA_RECONSTRUCT_NO ? 1.0 : 10.0) * getTolerance(test_prec);
  std::vector<int> bad_per_slice(X[3] + 2 * R[3], 0);
  int failures = 0;
  for (int parity = 0; parity < 2; parity++) {
    for (size_t cb = 0; cb < result.VolumeCB(); cb++) {
      int x[4];
      localCoords(x, cb, parity, result);
      const size_t i = parity * result.VolumeCB() + cb;
      for (int dir = 0; dir < geometry; dir++) {
        if (linkDeviation(result, reference, i, dir) <= tol) continue;
        failures++;
        bad_per_slice[x[3] + R[3]]++;
      }
    }
  }
  if (failures) {
    std::stringstream ss;
    ss << "rank " << comm_rank() << ": links that differ per extended t slice:";
    for (size_t t = 0; t < bad_per_slice.size(); t++) ss << " " << bad_per_slice[t];
    printf("%s\n", ss.str().c_str());
  }
  comm_allreduce_int(failures);
  EXPECT_EQ(failures, 0) << failures << " links differ from the reference after applyTBoundary";
}

/**
 * @brief Return the name of a test case, built from its parameters.
 *
 * @param[in] param Test parameters
 * @return Test case name
 */
static std::string getGaugeExchangeTestName(testing::TestParamInfo<test_t> param)
{
  std::stringstream ss;
  ss << get_prec_str(::testing::get<0>(param.param));
  if (::testing::get<1>(param.param) == QUDA_CPU_FIELD_LOCATION)
    ss << (::testing::get<2>(param.param) == QUDA_MILC_GAUGE_ORDER ? "_milc" : "_qdp");
  else
    ss << "_r" << ::testing::get<3>(param.param);
  ss << (::testing::get<4>(param.param) == QUDA_VECTOR_GEOMETRY ? "_vector" : "_scalar");
  ss << "_R";
  for (int r : ::testing::get<5>(param.param)) ss << r;
  ss << (::testing::get<6>(param.param) ? "_all" : "_partitioned");
  ss << (::testing::get<7>(param.param) ? "_fill" : "_nofill");
  ss << (::testing::get<8>(param.param) ? "_copy" : "_direct");
  ss << "_partition" << ::testing::get<9>(param.param);
  return ss.str();
}

constexpr int n_partitions = is_multi_gpu() ? 16 : 1;

// host fields are never half precision, so only the device suites test it
const auto host_precisions = ::testing::Values(QUDA_DOUBLE_PRECISION, QUDA_SINGLE_PRECISION);
const auto device_precisions = ::testing::Values(QUDA_DOUBLE_PRECISION, QUDA_SINGLE_PRECISION, QUDA_HALF_PRECISION);

// the radii the library uses: 1 and 2 in every extended dimension, and 2 in x and 1 elsewhere for clover
const auto radii
  = ::testing::Values(std::array<int, 4> {1, 1, 1, 1}, std::array<int, 4> {2, 2, 2, 2}, std::array<int, 4> {2, 1, 1, 1});

// host fields are never reconstructed, and device fields are filled from QDP-ordered host fields
INSTANTIATE_TEST_SUITE_P(Host, GaugeExchangeTest,
                         ::testing::Combine(host_precisions, ::testing::Values(QUDA_CPU_FIELD_LOCATION),
                                            ::testing::Values(QUDA_QDP_GAUGE_ORDER, QUDA_MILC_GAUGE_ORDER),
                                            ::testing::Values(QUDA_RECONSTRUCT_NO),
                                            ::testing::Values(QUDA_VECTOR_GEOMETRY), radii, ::testing::Bool(),
                                            ::testing::Bool(), ::testing::Values(false),
                                            ::testing::Range(0, n_partitions)),
                         getGaugeExchangeTestName);

INSTANTIATE_TEST_SUITE_P(Device, GaugeExchangeTest,
                         ::testing::Combine(device_precisions, ::testing::Values(QUDA_CUDA_FIELD_LOCATION),
                                            ::testing::Values(QUDA_QDP_GAUGE_ORDER),
                                            ::testing::Values(QUDA_RECONSTRUCT_NO, QUDA_RECONSTRUCT_13,
                                                              QUDA_RECONSTRUCT_12, QUDA_RECONSTRUCT_9, QUDA_RECONSTRUCT_8),
                                            ::testing::Values(QUDA_VECTOR_GEOMETRY), radii, ::testing::Bool(),
                                            ::testing::Bool(), ::testing::Values(false),
                                            ::testing::Range(0, n_partitions)),
                         getGaugeExchangeTestName);

// the direct cases already label sites as copyExtendedGauge does, so check that convention once per location
INSTANTIATE_TEST_SUITE_P(HostCopy, GaugeExchangeTest,
                         ::testing::Combine(host_precisions, ::testing::Values(QUDA_CPU_FIELD_LOCATION),
                                            ::testing::Values(QUDA_QDP_GAUGE_ORDER),
                                            ::testing::Values(QUDA_RECONSTRUCT_NO),
                                            ::testing::Values(QUDA_VECTOR_GEOMETRY), radii, ::testing::Bool(),
                                            ::testing::Bool(), ::testing::Values(true), ::testing::Range(0, n_partitions)),
                         getGaugeExchangeTestName);

INSTANTIATE_TEST_SUITE_P(DeviceCopy, GaugeExchangeTest,
                         ::testing::Combine(device_precisions, ::testing::Values(QUDA_CUDA_FIELD_LOCATION),
                                            ::testing::Values(QUDA_QDP_GAUGE_ORDER),
                                            ::testing::Values(QUDA_RECONSTRUCT_NO),
                                            ::testing::Values(QUDA_VECTOR_GEOMETRY), radii, ::testing::Bool(),
                                            ::testing::Bool(), ::testing::Values(true), ::testing::Range(0, n_partitions)),
                         getGaugeExchangeTestName);

// scalar geometry only changes the number of links per site, so test it with one storage type per location and with
// the interior filled directly
INSTANTIATE_TEST_SUITE_P(HostScalar, GaugeExchangeTest,
                         ::testing::Combine(host_precisions, ::testing::Values(QUDA_CPU_FIELD_LOCATION),
                                            ::testing::Values(QUDA_QDP_GAUGE_ORDER),
                                            ::testing::Values(QUDA_RECONSTRUCT_NO),
                                            ::testing::Values(QUDA_SCALAR_GEOMETRY), radii, ::testing::Bool(),
                                            ::testing::Bool(), ::testing::Values(false),
                                            ::testing::Range(0, n_partitions)),
                         getGaugeExchangeTestName);

INSTANTIATE_TEST_SUITE_P(DeviceScalar, GaugeExchangeTest,
                         ::testing::Combine(device_precisions, ::testing::Values(QUDA_CUDA_FIELD_LOCATION),
                                            ::testing::Values(QUDA_QDP_GAUGE_ORDER),
                                            ::testing::Values(QUDA_RECONSTRUCT_NO),
                                            ::testing::Values(QUDA_SCALAR_GEOMETRY), radii, ::testing::Bool(),
                                            ::testing::Bool(), ::testing::Values(false),
                                            ::testing::Range(0, n_partitions)),
                         getGaugeExchangeTestName);

// only time is partitioned (forced loopback on one rank), so the halo is a time halo; reconstruct NO is the control
INSTANTIATE_TEST_SUITE_P(TBoundaryExtended, GaugeTBoundaryExchangeTest,
                         ::testing::Combine(::testing::Values(QUDA_SINGLE_PRECISION),
                                            ::testing::Values(QUDA_CUDA_FIELD_LOCATION),
                                            ::testing::Values(QUDA_QDP_GAUGE_ORDER),
                                            ::testing::Values(QUDA_RECONSTRUCT_NO, QUDA_RECONSTRUCT_12,
                                                              QUDA_RECONSTRUCT_8),
                                            ::testing::Values(QUDA_VECTOR_GEOMETRY), radii, ::testing::Values(false),
                                            ::testing::Values(false), ::testing::Values(false),
                                            ::testing::Values(8)),
                         getGaugeExchangeTestName);

int main(int argc, char **argv)
{
  ::testing::InitGoogleTest(&argc, argv);

  // default to a small lattice with a different extent in each dimension
  xdim = 4;
  ydim = 6;
  zdim = 8;
  tdim = 10;

  auto app = make_app();
  app->add_option("--all-partitions", ctest_all_partitions, "Test all instead of reduced combination of partitions");
  try {
    app->parse(argc, argv);
  } catch (const CLI::ParseError &e) {
    return app->exit(e);
  }

  setVerbosity(verbosity);
  initComms(argc, argv, gridsize_from_cmdline);
  initQuda(device_ordinal);

  ::testing::TestEventListeners &listeners = ::testing::UnitTest::GetInstance()->listeners();
  if (comm_rank() != 0) { delete listeners.Release(listeners.default_result_printer()); }

  int test_rc = RUN_ALL_TESTS();
  if (test_rc != 0) warningQuda("Tests failed");

  endQuda();
  finalizeComms();

  return test_rc;
}
