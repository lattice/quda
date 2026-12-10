#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include <comm_quda.h>
#include <instantiate.h>
#include <color_spinor_field.h>
#include <gauge_field.h>
#include <io/gauge_io.h>
#include <io/vector_io.h>
#include <blas_quda.h>
#include <quda.h>

#include "gauge_utils.h"
#include "test.h"
#include "misc.h"

namespace
{
  // file formats that can be written and read back in this build, for each field type
  std::vector<QudaFileFormat> gauge_formats()
  {
    return {QUDA_FILE_FORMAT_AUTO, QUDA_FILE_FORMAT_QIO, QUDA_FILE_FORMAT_QIO_EXTERNAL};
  }

  std::vector<QudaFileFormat> vector_formats()
  {
    return {QUDA_FILE_FORMAT_AUTO, QUDA_FILE_FORMAT_QIO, QUDA_FILE_FORMAT_QIO_EXTERNAL};
  }

  const char *get_io_mode_str(QudaFileIOMode io_mode)
  {
    switch (io_mode) {
    case QUDA_FILE_IO_PARALLEL: return "parallel";
    case QUDA_FILE_IO_SERIAL: return "serial";
    default: return "unknown";
    }
  }
} // namespace

// the conversion from the public QudaFileIOParam is the single place defaults and validation are applied
TEST(FileIOParamTest, conversion)
{
  using namespace quda;

  auto expect_equal = [](const FileIOParam &a, const FileIOParam &b) {
    EXPECT_EQ(a.format, b.format);
    EXPECT_EQ(a.external_qio, b.external_qio);
    EXPECT_EQ(a.io_mode, b.io_mode);
    EXPECT_EQ(a.partfile, b.partfile);
    EXPECT_EQ(a.parity_inflate, b.parity_inflate);
  };

  const FileIOParam defaults;
  expect_equal(FileIOParam(nullptr), defaults);

  QudaFileIOParam param = newQudaFileIOParam();
  expect_equal(FileIOParam(&param), defaults);

  param.struct_size = sizeof(param);
  param.format = QUDA_FILE_FORMAT_MILC;
  param.io_mode = QUDA_FILE_IO_SERIAL;

  FileIOParam expected;
  expected.format = QUDA_FILE_FORMAT_MILC;
  expected.io_mode = QUDA_FILE_IO_SERIAL;
  expect_equal(FileIOParam(&param), expected);

  // the _EXTERNAL formats become the plain format and the external QIO backend
  for (auto f : {QUDA_FILE_FORMAT_QIO, QUDA_FILE_FORMAT_ILDG}) {
    param.format = f;
    expected.format = f;
    expected.external_qio = false;
    expect_equal(FileIOParam(&param), expected);
    param.format = f == QUDA_FILE_FORMAT_QIO ? QUDA_FILE_FORMAT_QIO_EXTERNAL : QUDA_FILE_FORMAT_ILDG_EXTERNAL;
    expected.external_qio = true;
    expect_equal(FileIOParam(&param), expected);
  }
}

// tuple types: precision, file format, io mode
using gauge_test_t = ::testing::tuple<QudaPrecision, QudaFileFormat, QudaFileIOMode>;

class GaugeIOTest : public ::testing::TestWithParam<gauge_test_t>
{
protected:
  gauge_test_t param;

public:
  GaugeIOTest() : param(GetParam()) { }
};

// test write/read of a gauge field yields identical lattice
TEST_P(GaugeIOTest, verify)
{
  using namespace quda;
  if (!is_enabled(prec)) GTEST_SKIP();

  QudaGaugeParam gauge_param = newQudaGaugeParam();
  setWilsonGaugeParam(gauge_param);

  gauge_param.cpu_prec = ::testing::get<0>(param);
  if (!quda::is_enabled(gauge_param.cpu_prec)) GTEST_SKIP();
  gauge_param.cuda_prec = gauge_param.cpu_prec;
  gauge_param.cuda_prec_sloppy = gauge_param.cpu_prec;
  gauge_param.cuda_prec_precondition = gauge_param.cpu_prec;
  gauge_param.cuda_prec_eigensolver = gauge_param.cpu_prec;
  gauge_param.t_boundary = QUDA_PERIODIC_T;

  // the file options go through the public interface struct
  QudaFileIOParam io_param = newQudaFileIOParam();
  io_param.struct_size = sizeof(io_param);
  io_param.format = ::testing::get<1>(param);
  io_param.io_mode = ::testing::get<2>(param);
  gauge_param.file_io_param = &io_param;

  // Allocate host side memory for the gauge field.
  //----------------------------------------------------------------------------
  std::array<void *, 4> gauge;
  // Allocate space on the host (always best to allocate and free in the same scope)
  for (int dir = 0; dir < 4; dir++) gauge[dir] = safe_malloc(V * gauge_site_size * host_gauge_data_type_size);
  constructHostGaugeInputField(gauge.data(), gauge_param, 0, nullptr);

  auto get_plaq = [&]() {
    // Load the gauge field to the device
    loadGaugeQuda(gauge.data(), &gauge_param);
    std::array<double, 3> plaq;
    plaqQuda(plaq.data());
    freeGaugeQuda();
    return plaq;
  };

  auto plaq_old = get_plaq();

  auto file = "dummy.lat";
  GaugeIO io(file, FileIOParam(gauge_param.file_io_param));
  auto u = plainHostGaugeFieldReference(gauge, gauge_param.cpu_prec, gauge_param.X);

  // write out the gauge field
  io.save(u);

  // read it back
  io.load(u);

  auto plaq_new = get_plaq();

  // test the plaquette is identical
  for (int i = 0; i < 3; i++) EXPECT_EQ(plaq_old[i], plaq_new[i]);

  // cleanup after ourselves and delete the dummy lattice
  if (::quda::comm_rank() == 0 && remove(file) != 0) errorQuda("Error deleting file");

  // release memory
  for (int dir = 0; dir < 4; dir++) { host_free(gauge[dir]); }
}

namespace
{
  // gauge parameters for a host field of the given precision, with every device precision set to match
  QudaGaugeParam gauge_param_for(QudaPrecision prec)
  {
    QudaGaugeParam gauge_param = newQudaGaugeParam();
    setWilsonGaugeParam(gauge_param);
    gauge_param.cpu_prec = prec;
    gauge_param.cuda_prec = prec;
    gauge_param.cuda_prec_sloppy = prec;
    gauge_param.cuda_prec_precondition = prec;
    gauge_param.cuda_prec_eigensolver = prec;
    gauge_param.t_boundary = QUDA_PERIODIC_T;
    return gauge_param;
  }

  // parameters for a new host gauge field of SU(3) links in QDP order without a ghost zone
  GaugeFieldParam host_param(QudaPrecision prec)
  {
    QudaGaugeParam gauge_param = gauge_param_for(prec);
    gauge_param.type = QUDA_SU3_LINKS;
    GaugeFieldParam param(gauge_param);
    param.create = QUDA_NULL_FIELD_CREATE;
    param.ghostExchange = QUDA_GHOST_EXCHANGE_NO;
    return param;
  }

  // a field like another in a location, precision, reconstruct and (on the host) order; device fields are native
  GaugeFieldParam field_param_like(const GaugeField &u, QudaFieldLocation location, QudaPrecision prec,
                                   QudaReconstructType recon, QudaGaugeFieldOrder order = QUDA_QDP_GAUGE_ORDER)
  {
    GaugeFieldParam param(u);
    param.location = location;
    param.create = QUDA_NULL_FIELD_CREATE;
    param.reconstruct = recon;
    param.setPrecision(prec, location == QUDA_CUDA_FIELD_LOCATION);
    if (location == QUDA_CPU_FIELD_LOCATION) param.order = order;
    param.ghostExchange = location == QUDA_CUDA_FIELD_LOCATION ? QUDA_GHOST_EXCHANGE_PAD : QUDA_GHOST_EXCHANGE_NO;
    return param;
  }

  // whether two host fields in QDP order hold the same bytes, on every rank
  bool same_bytes(const GaugeField &a, const GaugeField &b)
  {
    auto check = [](const GaugeField &u) {
      if (u.Location() != QUDA_CPU_FIELD_LOCATION || u.Order() != QUDA_QDP_GAUGE_ORDER
          || u.Geometry() != QUDA_VECTOR_GEOMETRY)
        errorQuda(
          "Expected a host gauge field in QDP order of vector geometry, not location %d, order %d and geometry %d",
          u.Location(), u.Order(), u.Geometry());
    };
    check(a);
    check(b);
    int differ = a.Precision() != b.Precision() || a.Volume() != b.Volume() ? 1 : 0;
    const size_t bytes = a.Volume() * gauge_site_size * a.Precision();
    for (int dir = 0; dir < 4 && !differ; dir++)
      if (memcmp(a.data(dir), b.data(dir), bytes) != 0) differ = 1;
    quda::comm_allreduce_int(differ);
    return differ == 0;
  }

  // whether two fields hold the same links, bit for bit as double-precision host copies, on every rank
  bool same_links(const GaugeField &a, const GaugeField &b)
  {
    GaugeField host_a(host_param(QUDA_DOUBLE_PRECISION)), host_b(host_param(QUDA_DOUBLE_PRECISION));
    host_a.copy(a);
    host_b.copy(b);
    return same_bytes(host_a, host_b);
  }

  quda::FileIOParam file_io_param(QudaFileFormat format)
  {
    QudaFileIOParam param = newQudaFileIOParam();
    param.struct_size = sizeof(param);
    param.format = format;
    return quda::FileIOParam(&param);
  }
} // namespace

class GaugeFieldIOTest : public ::testing::TestWithParam<QudaFileFormat>
{
};

// a field in any location, precision, reconstruct and order saves the links of its host QDP copy, and loads the
// links that loading into that host copy gives
TEST_P(GaugeFieldIOTest, layouts)
{
  using namespace quda;
  if (!is_enabled(QUDA_DOUBLE_PRECISION) || !is_enabled(QUDA_SINGLE_PRECISION)) GTEST_SKIP();

  GaugeField ref(host_param(QUDA_DOUBLE_PRECISION));
  constructHostGaugeInputField(ref, gauge_param_for(QUDA_DOUBLE_PRECISION), 0, nullptr);
  const auto param = file_io_param(GetParam());

  struct Layout {
    std::string name;
    QudaFieldLocation location;
    QudaPrecision prec;
    QudaReconstructType recon;
    QudaGaugeFieldOrder order;
  };
  std::vector<Layout> layouts
    = {{"device double", QUDA_CUDA_FIELD_LOCATION, QUDA_DOUBLE_PRECISION, QUDA_RECONSTRUCT_NO, QUDA_QDP_GAUGE_ORDER},
       {"device single", QUDA_CUDA_FIELD_LOCATION, QUDA_SINGLE_PRECISION, QUDA_RECONSTRUCT_NO, QUDA_QDP_GAUGE_ORDER},
       {"host MILC order", QUDA_CPU_FIELD_LOCATION, QUDA_DOUBLE_PRECISION, QUDA_RECONSTRUCT_NO, QUDA_MILC_GAUGE_ORDER},
       {"host QDP single", QUDA_CPU_FIELD_LOCATION, QUDA_SINGLE_PRECISION, QUDA_RECONSTRUCT_NO, QUDA_QDP_GAUGE_ORDER}};
  if (is_enabled(QUDA_HALF_PRECISION))
    layouts.push_back(
      {"device half", QUDA_CUDA_FIELD_LOCATION, QUDA_HALF_PRECISION, QUDA_RECONSTRUCT_NO, QUDA_QDP_GAUGE_ORDER});
  if constexpr (is_enabled<QUDA_RECONSTRUCT_12>())
    layouts.push_back(
      {"device double 12", QUDA_CUDA_FIELD_LOCATION, QUDA_DOUBLE_PRECISION, QUDA_RECONSTRUCT_12, QUDA_QDP_GAUGE_ORDER});
  if constexpr (is_enabled<QUDA_RECONSTRUCT_8>())
    layouts.push_back(
      {"device double 8", QUDA_CUDA_FIELD_LOCATION, QUDA_DOUBLE_PRECISION, QUDA_RECONSTRUCT_8, QUDA_QDP_GAUGE_ORDER});

  const std::string file = "field_io.lat";
  for (auto &l : layouts) {
    SCOPED_TRACE(l.name);
    GaugeField u(field_param_like(ref, l.location, l.prec, l.recon, l.order));
    u.copy(ref);
    const QudaPrecision host_prec = l.prec < QUDA_SINGLE_PRECISION ? QUDA_SINGLE_PRECISION : l.prec;
    GaugeField host(host_param(host_prec));
    host.copy(u);

    GaugeIO(file, param).save(u);
    GaugeField host_loaded(host_param(host_prec));
    GaugeIO(file, param).load(host_loaded);
    EXPECT_TRUE(same_bytes(host_loaded, host));

    GaugeField loaded(field_param_like(ref, l.location, l.prec, l.recon, l.order));
    GaugeIO(file, param).load(loaded);
    GaugeField expected(field_param_like(ref, l.location, l.prec, l.recon, l.order));
    expected.copy(host_loaded);
    EXPECT_TRUE(same_links(loaded, expected));

    if (comm_rank() == 0 && remove(file.c_str()) != 0) errorQuda("Error deleting file");
  }

  // an extended field saves its interior
  {
    SCOPED_TRACE("extended");
    GaugeField u(field_param_like(ref, QUDA_CUDA_FIELD_LOCATION, QUDA_DOUBLE_PRECISION, QUDA_RECONSTRUCT_NO));
    u.copy(ref);
    lat_dim_t R = {1, 1, 1, 1};
    std::unique_ptr<GaugeField> extended(createExtendedGauge(u, R));
    GaugeIO(file, param).save(*extended);
    GaugeField host_loaded(host_param(QUDA_DOUBLE_PRECISION));
    GaugeIO(file, param).load(host_loaded);
    EXPECT_TRUE(same_bytes(host_loaded, ref));
    if (comm_rank() == 0 && remove(file.c_str()) != 0) errorQuda("Error deleting file");
  }
}

using cs_test_t = ::testing::tuple<QudaSiteSubset, QudaSiteSubset, QudaParity, bool, QudaPrecision, QudaPrecision, int,
                                   bool, QudaFieldLocation, int, QudaFileFormat, QudaFileIOMode>;

class ColorSpinorIOTest : public ::testing::TestWithParam<cs_test_t>
{
protected:
  QudaSiteSubset site_subset_saved;
  QudaSiteSubset site_subset_loaded;
  QudaParity parity;
  bool inflate;
  QudaPrecision prec;
  QudaPrecision prec_io;
  int nSpin;
  bool partfile;
  QudaFieldLocation location;
  int Ls;
  QudaFileFormat format;
  QudaFileIOMode io_mode;

public:
  ColorSpinorIOTest() :
    site_subset_saved(::testing::get<0>(GetParam())),
    site_subset_loaded(::testing::get<1>(GetParam())),
    parity(::testing::get<2>(GetParam())),
    inflate(::testing::get<3>(GetParam())),
    prec(::testing::get<4>(GetParam())),
    prec_io(::testing::get<5>(GetParam())),
    nSpin(::testing::get<6>(GetParam())),
    partfile(::testing::get<7>(GetParam())),
    location(::testing::get<8>(GetParam())),
    Ls(::testing::get<9>(GetParam())),
    format(::testing::get<10>(GetParam())),
    io_mode(::testing::get<11>(GetParam()))
  {
  }
};

constexpr double get_tolerance(QudaPrecision prec, QudaPrecision prec_io)
{
  // converting half precision field to float field and back doesn't
  // seem to be exactly area preserving
  if (prec == QUDA_HALF_PRECISION && prec_io > prec) return 3 * std::numeric_limits<float>::epsilon();
  switch (prec_io) {
  case QUDA_DOUBLE_PRECISION: return std::numeric_limits<double>::epsilon();
  case QUDA_SINGLE_PRECISION: return std::numeric_limits<float>::epsilon();
  default: return 0.0;
  }
}

TEST_P(ColorSpinorIOTest, verify)
{
  using namespace quda;
  if ((!is_enabled(prec)) || (!is_enabled_spin(nSpin))
      || (prec < QUDA_SINGLE_PRECISION && location == QUDA_CPU_FIELD_LOCATION)
      || (prec < QUDA_SINGLE_PRECISION && nSpin == 2))
    GTEST_SKIP();

  // There's no meaningful way to save a full parity spinor field and load a
  // single-parity field
  if (site_subset_saved == QUDA_FULL_SITE_SUBSET && site_subset_loaded == QUDA_PARITY_SITE_SUBSET) GTEST_SKIP();

  // Site subsets must be the same except for inflation tests
  if (site_subset_saved != site_subset_loaded && !inflate) GTEST_SKIP();

  // Unique test: saving an inflated single-parity field and loading the full-parity field
  bool mixed_inflated_full_test
    = (site_subset_saved == QUDA_PARITY_SITE_SUBSET && site_subset_loaded == QUDA_FULL_SITE_SUBSET && inflate);

  QudaGaugeParam gauge_param = newQudaGaugeParam();
  QudaInvertParam inv_param = newQudaInvertParam();
  setWilsonGaugeParam(gauge_param);
  setInvertParam(inv_param);

  // We create a separate parameter struct for saved and loaded ColorSpinorFields
  ColorSpinorParam param_save, param_load;

  // Saved
  constructWilsonTestSpinorParam(&param_save, &inv_param, &gauge_param);
  param_save.siteSubset = site_subset_saved;
  param_save.suggested_parity = parity; // ignored for full parity
  param_save.nSpin = nSpin;
  param_save.setPrecision(prec, prec, true); // change order to native order
  param_save.location = location;
  if (location == QUDA_CPU_FIELD_LOCATION) param_save.fieldOrder = QUDA_SPACE_SPIN_COLOR_FIELD_ORDER;
  param_save.create = QUDA_NULL_FIELD_CREATE;
  if (Ls > 1) {
    param_save.nDim = 5;
    param_save.x[4] = Ls;
  }

  // Loaded
  param_load = param_save;
  param_load.siteSubset = site_subset_loaded;

  // Update ColorSpinorField size appropriately depending on the site subset
  if (site_subset_saved == QUDA_PARITY_SITE_SUBSET) param_save.x[0] /= 2;
  if (site_subset_loaded == QUDA_PARITY_SITE_SUBSET) param_load.x[0] /= 2;

  // create some random vectors
  auto n_vector = 1;
  std::vector<ColorSpinorField> v(n_vector, param_save);
  std::vector<ColorSpinorField> u(n_vector, param_load);

  RNG rng(v[0], 1234);
  for (auto &vi : v) spinorNoise(vi, rng, QUDA_NOISE_GAUSS);

  auto file = "dummy.cs";

  // the file options go through the public interface struct
  QudaFileIOParam public_param = newQudaFileIOParam();
  public_param.struct_size = sizeof(public_param);
  public_param.format = format;
  public_param.io_mode = io_mode;
  FileIOParam io_param(&public_param);
  io_param.parity_inflate = inflate;
  io_param.partfile = partfile;

  // create a separate VectorIO for saving and loading
  // this lets us test saving a single-parity field with inflation
  // then loading the full parity field.
  VectorIO io_save(file, io_param);
  VectorIO io_load(file, io_param);

  io_save.save({v.begin(), v.end()}, prec_io, n_vector);
  io_load.load(u);

  // This lambda simplifies returning the correct subset of `u` by reference if we're doing
  // tests where we save an inflated single-parity vector and load a full-parity vector.
  auto get_u_subset = [&](int i) -> const ColorSpinorField & {
    if (mixed_inflated_full_test)
      if (this->parity == QUDA_EVEN_PARITY) // lambdas don't automatically capture `this`
        return u[i].Even();
      else
        return u[i].Odd();
    else
      return u[i];
  };

  for (auto i = 0u; i < v.size(); i++) {
    // grab the correct subset of u if we're doing mixed parity/full tests
    const ColorSpinorField &u_subset = get_u_subset(i);

    auto dev = blas::max_deviation(u_subset, v[i]);
    if (prec == prec_io)
      EXPECT_EQ(dev[0], 0.0);
    else
      EXPECT_LE(dev[0], get_tolerance(prec, prec_io));
  }

  // cleanup after ourselves and delete the dummy lattice
  if (partfile && ::quda::comm_size() > 1) {
    // each rank created its own file, we need to generate the custom filename
    // an exception is single-rank runs where QIO skips appending the volume string
    char volstr[9];
    sprintf(volstr, ".vol%04d", ::quda::comm_rank());
    std::string part_filename = std::string(file) + volstr;
    if (remove(part_filename.c_str()) != 0) errorQuda("Error deleting file");
  } else {
    if (::quda::comm_rank() == 0 && remove(file) != 0) errorQuda("Error deleting file");
  }
}

int main(int argc, char **argv)
{
  quda_test test("IO Test", argc, argv);
  test.init();
  return test.execute();
}

using ::testing::Combine;
using ::testing::Values;
using ::testing::ValuesIn;

// gauge IO test
INSTANTIATE_TEST_SUITE_P(Gauge, GaugeIOTest,
                         Combine(Values(QUDA_DOUBLE_PRECISION, QUDA_SINGLE_PRECISION), ValuesIn(gauge_formats()),
                                 Values(QUDA_FILE_IO_PARALLEL, QUDA_FILE_IO_SERIAL)),
                         [](testing::TestParamInfo<gauge_test_t> param) {
                           std::string name;
                           name += get_prec_str(::testing::get<0>(param.param)) + std::string("_");
                           name += quda::get_file_format_str(::testing::get<1>(param.param)) + std::string("_");
                           name += get_io_mode_str(::testing::get<2>(param.param));
                           return name;
                         });

// gauge field layouts IO test
INSTANTIATE_TEST_SUITE_P(Gauge, GaugeFieldIOTest, Values(QUDA_FILE_FORMAT_QIO, QUDA_FILE_FORMAT_QIO_EXTERNAL),
                         [](testing::TestParamInfo<QudaFileFormat> param) {
                           return std::string(quda::get_file_format_str(param.param));
                         });

std::string full_test_name(const testing::TestParamInfo<cs_test_t> &param)
{
  std::string name;
  name += get_prec_str(::testing::get<4>(param.param)) + std::string("_");
  name += get_prec_str(::testing::get<5>(param.param)) + std::string("_");
  name += std::string("spin") + std::to_string(::testing::get<6>(param.param));
  name += ::testing::get<7>(param.param) ? "_partfile" : "_singlefile";
  name += ::testing::get<8>(param.param) == QUDA_CUDA_FIELD_LOCATION ? "_device" : "_host";
  if (::testing::get<9>(param.param) > 1) name += std::string("_Ls") + std::to_string(::testing::get<9>(param.param));
  name += std::string("_") + quda::get_file_format_str(::testing::get<10>(param.param));
  name += std::string("_") + get_io_mode_str(::testing::get<11>(param.param));
  return name;
}

std::string parity_test_name(const testing::TestParamInfo<cs_test_t> &param)
{
  std::string name;
  name += ::testing::get<1>(param.param) == QUDA_PARITY_SITE_SUBSET ? "load_parity_" : "load_full_";
  name += ::testing::get<2>(param.param) == QUDA_EVEN_PARITY ? "even_" : "odd_";
  if (::testing::get<3>(param.param)) name += std::string("inflate_");
  return name + full_test_name(param);
}

// colorspinor full field IO test
INSTANTIATE_TEST_SUITE_P(Full, ColorSpinorIOTest,
                         Combine(Values(QUDA_FULL_SITE_SUBSET), Values(QUDA_FULL_SITE_SUBSET),
                                 Values(QUDA_INVALID_PARITY), Values(false),
                                 Values(QUDA_DOUBLE_PRECISION, QUDA_SINGLE_PRECISION, QUDA_HALF_PRECISION),
                                 Values(QUDA_DOUBLE_PRECISION, QUDA_SINGLE_PRECISION), Values(1, 2, 4),
                                 Values(false, true), Values(QUDA_CUDA_FIELD_LOCATION, QUDA_CPU_FIELD_LOCATION), Values(1),
                                 ValuesIn(vector_formats()), Values(QUDA_FILE_IO_PARALLEL, QUDA_FILE_IO_SERIAL)),
                         full_test_name);

// colorspinor parity field IO test
INSTANTIATE_TEST_SUITE_P(Parity, ColorSpinorIOTest,
                         Combine(Values(QUDA_PARITY_SITE_SUBSET), Values(QUDA_PARITY_SITE_SUBSET, QUDA_FULL_SITE_SUBSET),
                                 Values(QUDA_EVEN_PARITY, QUDA_ODD_PARITY), Values(false, true),
                                 Values(QUDA_DOUBLE_PRECISION, QUDA_SINGLE_PRECISION, QUDA_HALF_PRECISION),
                                 Values(QUDA_DOUBLE_PRECISION, QUDA_SINGLE_PRECISION), Values(1, 2, 4),
                                 Values(false, true), Values(QUDA_CUDA_FIELD_LOCATION, QUDA_CPU_FIELD_LOCATION), Values(1),
                                 ValuesIn(vector_formats()), Values(QUDA_FILE_IO_PARALLEL, QUDA_FILE_IO_SERIAL)),
                         parity_test_name);

// 5-d colorspinor full field IO test: each 4-d slice is saved as a vector of its own
INSTANTIATE_TEST_SUITE_P(FiveDFull, ColorSpinorIOTest,
                         Combine(Values(QUDA_FULL_SITE_SUBSET), Values(QUDA_FULL_SITE_SUBSET),
                                 Values(QUDA_INVALID_PARITY), Values(false),
                                 Values(QUDA_DOUBLE_PRECISION, QUDA_SINGLE_PRECISION, QUDA_HALF_PRECISION),
                                 Values(QUDA_DOUBLE_PRECISION, QUDA_SINGLE_PRECISION), Values(4), Values(false, true),
                                 Values(QUDA_CUDA_FIELD_LOCATION, QUDA_CPU_FIELD_LOCATION), Values(4),
                                 Values(QUDA_FILE_FORMAT_QIO), Values(QUDA_FILE_IO_PARALLEL)),
                         full_test_name);

// 5-d colorspinor parity field IO test
INSTANTIATE_TEST_SUITE_P(FiveDParity, ColorSpinorIOTest,
                         Combine(Values(QUDA_PARITY_SITE_SUBSET), Values(QUDA_PARITY_SITE_SUBSET, QUDA_FULL_SITE_SUBSET),
                                 Values(QUDA_EVEN_PARITY, QUDA_ODD_PARITY), Values(false, true),
                                 Values(QUDA_DOUBLE_PRECISION, QUDA_SINGLE_PRECISION, QUDA_HALF_PRECISION),
                                 Values(QUDA_DOUBLE_PRECISION, QUDA_SINGLE_PRECISION), Values(4), Values(false, true),
                                 Values(QUDA_CUDA_FIELD_LOCATION, QUDA_CPU_FIELD_LOCATION), Values(4),
                                 Values(QUDA_FILE_FORMAT_QIO), Values(QUDA_FILE_IO_PARALLEL)),
                         parity_test_name);
