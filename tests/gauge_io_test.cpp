#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>
#include <unistd.h>

#include <comm_quda.h>
#include <instantiate.h>
#include <io/gauge_io.h>
#include <io/site_io.h>
#include <quda.h>

#include "gauge_utils.h"
#include "test.h"
#include "misc.h"
#include "io_test_utils.h"

namespace
{
  // file formats that gauge fields can be written in and read back from in this build
  std::vector<QudaFileFormat> gauge_formats()
  {
    std::vector<QudaFileFormat> formats = {QUDA_FILE_FORMAT_AUTO, QUDA_FILE_FORMAT_QIO, QUDA_FILE_FORMAT_ILDG};
#ifdef HAVE_QIO
    formats.insert(formats.end(), {QUDA_FILE_FORMAT_QIO_EXTERNAL, QUDA_FILE_FORMAT_ILDG_EXTERNAL});
#endif
    return formats;
  }

  // the format a file is saved in: AUTO saves as QIO, and the external backend writes the same formats
  QudaFileFormat saved_format(QudaFileFormat format)
  {
    switch (format) {
    case QUDA_FILE_FORMAT_AUTO:
    case QUDA_FILE_FORMAT_QIO_EXTERNAL: return QUDA_FILE_FORMAT_QIO;
    case QUDA_FILE_FORMAT_ILDG_EXTERNAL: return QUDA_FILE_FORMAT_ILDG;
    default: return format;
    }
  }

  // change the stored checksum of a gauge file, keeping its size, so that it no longer matches the data
  void corrupt_checksum(const std::string &file)
  {
    if (quda::comm_rank() == 0) {
      auto contents = read_file(file);
      const std::string tag = "<suma>";
      auto it = std::find_end(contents.begin(), contents.end(), tag.begin(), tag.end());
      EXPECT_NE(it, contents.end()) << "no checksum record in " << file;
      if (it != contents.end()) {
        auto &digit = *(it + tag.size());
        digit = digit == '1' ? '2' : '1';
        EXPECT_TRUE(write_file(file, contents)) << "could not change the checksum in " << file;
      }
    }
    quda::comm_barrier();
  }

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

  // parameters for a host gauge field in QDP order without a ghost zone, of a link type and recording a t boundary
  // and staggered phases: a new field, or a reference field on the arrays given (a host field's data_array(), which
  // must outlive the field's construction)
  GaugeFieldParam host_param(QudaPrecision prec, QudaLinkType type = QUDA_SU3_LINKS,
                             QudaTboundary t_boundary = QUDA_PERIODIC_T,
                             QudaStaggeredPhase phase = QUDA_STAGGERED_PHASE_NO, bool applied = false,
                             void **arrays = nullptr)
  {
    QudaGaugeParam gauge_param = gauge_param_for(prec);
    gauge_param.type = type;
    gauge_param.t_boundary = t_boundary;
    gauge_param.staggered_phase_type = phase;
    gauge_param.staggered_phase_applied = applied;
    GaugeFieldParam param(gauge_param, arrays);
    param.create = arrays ? QUDA_REFERENCE_FIELD_CREATE : QUDA_NULL_FIELD_CREATE;
    param.ghostExchange = QUDA_GHOST_EXCHANGE_NO;
    return param;
  }

  // whether two host fields in QDP order hold the same bytes on this rank
  bool same_bytes(const GaugeField &a, const GaugeField &b)
  {
    if (a.Precision() != b.Precision()) return false;
    const size_t bytes = V * gauge_site_size * a.Precision();
    for (int dir = 0; dir < 4; dir++)
      if (memcmp(a.data(dir), b.data(dir), bytes) != 0) return false;
    return true;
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
    EXPECT_EQ(a.ildg_lfn, b.ildg_lfn);
    EXPECT_EQ(a.write_usqcd_info, b.write_usqcd_info);
    EXPECT_EQ(a.allow_checksum_mismatch, b.allow_checksum_mismatch);
    EXPECT_EQ(a.io_partition_grid, b.io_partition_grid);
  };

  const FileIOParam defaults;
  expect_equal(FileIOParam(nullptr), defaults);

  QudaFileIOParam param = newQudaFileIOParam();
  EXPECT_EQ(param.partfile, QUDA_BOOLEAN_FALSE);
  expect_equal(FileIOParam(&param), defaults);

  param.struct_size = sizeof(param);
  param.format = QUDA_FILE_FORMAT_MILC;
  param.io_mode = QUDA_FILE_IO_SERIAL;
  strcpy(param.ildg_lfn, "lfn://test");
  param.write_usqcd_info = QUDA_BOOLEAN_FALSE;
  param.allow_checksum_mismatch = QUDA_BOOLEAN_TRUE;
  const int grid[4] = {1, 2, 1, 4};
  for (int d = 0; d < 4; d++) param.io_partition_grid[d] = grid[d];
  param.partfile = QUDA_BOOLEAN_TRUE;

  FileIOParam expected;
  expected.format = QUDA_FILE_FORMAT_MILC;
  expected.io_mode = QUDA_FILE_IO_SERIAL;
  expected.ildg_lfn = "lfn://test";
  expected.write_usqcd_info = false;
  expected.allow_checksum_mismatch = true;
  expected.io_partition_grid = {1, 2, 1, 4};
  expected.partfile = true;
  expect_equal(FileIOParam(&param), expected);

  // the _EXTERNAL formats become the plain format and the external QIO backend
  for (auto f : {QUDA_FILE_FORMAT_QIO, QUDA_FILE_FORMAT_ILDG}) {
    param.format = f;
    expected.format = f;
    expected.external_qio = false;
    expect_equal(FileIOParam(&param), expected);
#ifdef HAVE_QIO
    param.format = f == QUDA_FILE_FORMAT_QIO ? QUDA_FILE_FORMAT_QIO_EXTERNAL : QUDA_FILE_FORMAT_ILDG_EXTERNAL;
    expected.external_qio = true;
    expect_equal(FileIOParam(&param), expected);
#endif
  }
}

// the CRC-32 used in SciDAC checksums is that of zlib
TEST(CRC32Test, check_value)
{
  const char data[] = "123456789";
  EXPECT_EQ(quda::io::crc32(data, 9), 0xcbf43926u);
  EXPECT_EQ(quda::io::crc32(data + 4, 5, quda::io::crc32(data, 4)), 0xcbf43926u);
  EXPECT_EQ(quda::io::crc32(data, 0), 0u);
}

// strings and vectors broadcast from rank 0 take rank 0's contents and size on every rank
TEST(BroadcastTest, resize)
{
  using namespace quda;
  const bool root = comm_rank() == 0;

  std::string expected_string(1000, '\0');
  for (auto i = 0u; i < expected_string.size(); i++) expected_string[i] = static_cast<char>(i * 7);
  std::string s = root ? expected_string : std::string(5, 'x');
  io::broadcast(s);
  EXPECT_EQ(s, expected_string);

  std::vector<int64_t> expected_vector(333);
  for (auto i = 0u; i < expected_vector.size(); i++) expected_vector[i] = (int64_t(1) << 40) + i;
  std::vector<int64_t> v = root ? expected_vector : std::vector<int64_t>(5000, -1);
  io::broadcast(v);
  EXPECT_EQ(v, expected_vector);

  s = root ? std::string() : expected_string;
  io::broadcast(s);
  EXPECT_TRUE(s.empty());
  v = root ? std::vector<int64_t>() : expected_vector;
  io::broadcast(v);
  EXPECT_TRUE(v.empty());
}

// tuple types: precision, file format, io mode, whether to write the usqcdInfo record
using gauge_test_t = ::testing::tuple<QudaPrecision, QudaFileFormat, QudaFileIOMode, bool>;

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

  QudaGaugeParam gauge_param = gauge_param_for(::testing::get<0>(param));
  if (!quda::is_enabled(gauge_param.cpu_prec)) GTEST_SKIP();

  // the file options go through the public interface struct
  QudaFileIOParam io_param = newQudaFileIOParam();
  io_param.struct_size = sizeof(io_param);
  io_param.format = ::testing::get<1>(param);
  io_param.io_mode = ::testing::get<2>(param);
  io_param.write_usqcd_info = ::testing::get<3>(param) ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
  gauge_param.file_io_param = &io_param;

  GaugeField gauge(host_param(gauge_param.cpu_prec));
  constructHostGaugeInputField(gauge, gauge_param, 0, nullptr);

  auto get_plaq = [&]() {
    // Load the gauge field to the device
    auto gauge_ptrs = gauge.data_array<void *>();
    loadGaugeQuda(gauge_ptrs.data, &gauge_param);
    std::array<double, 3> plaq;
    plaqQuda(plaq.data());
    freeGaugeQuda();
    return plaq;
  };

  auto plaq_old = get_plaq();

  GaugeField original(host_param(gauge_param.cpu_prec));
  original.copy(gauge);

  auto format = saved_format(io_param.format);

  auto file = "dummy.lat";
  GaugeIO io(file, FileIOParam(gauge_param.file_io_param));

  // write out the gauge field
  io.save(gauge);

  // read it back
  auto info = io.load(gauge);

  // test the links and the plaquette are identical
  EXPECT_TRUE(compare_link_fields(gauge, "loaded", original, "saved", 0.0).first);

  auto plaq_new = get_plaq();
  for (int i = 0; i < 3; i++) EXPECT_EQ(plaq_old[i], plaq_new[i]);

  // test what the load found in the file
  EXPECT_EQ(info.format, format);
  EXPECT_EQ(info.file_prec, gauge_param.cpu_prec);
  EXPECT_EQ(info.ildg, format == QUDA_FILE_FORMAT_ILDG);
  EXPECT_EQ(info.has_plaq_linktr, ::testing::get<3>(param));
  if (info.has_plaq_linktr) {
    EXPECT_TRUE(info.plaq_linktr_matches);
    auto tol = gauge_param.cpu_prec == QUDA_DOUBLE_PRECISION ? 1e-12 : 1e-6;
    EXPECT_NEAR(info.plaq, plaq_new[0], tol);
  }
  EXPECT_TRUE(info.has_checksum);
  EXPECT_TRUE(info.checksum_matches);

  // a file whose stored checksum is wrong still loads when that is allowed
  corrupt_checksum(file);
  FileIOParam allow(gauge_param.file_io_param);
  allow.allow_checksum_mismatch = true;
  auto corrupt_info = GaugeIO(file, allow).load(gauge);
  EXPECT_FALSE(corrupt_info.checksum_matches);
  EXPECT_EQ(corrupt_info.sum29, info.sum29);
  EXPECT_EQ(corrupt_info.sum31, info.sum31);

  // cleanup after ourselves and delete the dummy lattice
  if (::quda::comm_rank() == 0 && remove(file) != 0) errorQuda("Error deleting file");
}

// tuple types: precision, file format
using partition_test_t = ::testing::tuple<QudaPrecision, QudaFileFormat>;

class GaugePartitionTest : public ::testing::TestWithParam<partition_test_t>
{
};

// the I/O partition grid changes which ranks access a file, never the file or the loaded links
TEST_P(GaugePartitionTest, grids)
{
  using namespace quda;
  auto prec = ::testing::get<0>(GetParam());
  auto format = ::testing::get<1>(GetParam());
  if (!is_enabled(prec)) GTEST_SKIP();
  const bool external = format == QUDA_FILE_FORMAT_QIO_EXTERNAL || format == QUDA_FILE_FORMAT_ILDG_EXTERNAL;

  QudaGaugeParam gauge_param = gauge_param_for(prec);
  GaugeField original(host_param(prec)), reference(host_param(prec)), loaded(host_param(prec));
  constructHostGaugeInputField(original, gauge_param, 0, nullptr);

  auto param = [&](QudaFileFormat f, QudaFileIOMode io_mode, const std::array<int, 4> &grid) {
    auto p = file_io_param(f, io_mode, grid);
    p.ildg_lfn = "lfn://quda/partition_test"; // the default, the file name, differs between files
    return p;
  };
  auto save = [&](const std::string &file, const FileIOParam &p) { GaugeIO(file, p).save(original); };
  auto load = [&](const std::string &file, const FileIOParam &p, GaugeField &gauge) {
    gauge.zero();
    return GaugeIO(file, p).load(gauge);
  };

  const std::string ref_file = "partition_ref.lat", serial_ref_file = "partition_serial_ref.lat";
  const std::string file = "partition.lat", serial_file = "partition_serial.lat", other_file = "partition_other.lat";
  save(ref_file, param(format, QUDA_FILE_IO_PARALLEL, {}));
  save(serial_ref_file, param(format, QUDA_FILE_IO_SERIAL, {}));
  auto ref_info = load(ref_file, param(format, QUDA_FILE_IO_PARALLEL, {}), reference);
  EXPECT_TRUE(ref_info.checksum_matches);

  // a file equal to the reference loads as the reference does, so each grid's file need not be loaded
  const auto grids = partition_grids();
  for (auto grid : grids) {
    SCOPED_TRACE("I/O partition grid " + grid_str(grid));
    auto parallel = param(format, QUDA_FILE_IO_PARALLEL, grid);
    save(file, parallel);
    if (comm_rank() == 0) expect_same_saved_file(ref_file, file);

    auto info = load(ref_file, parallel, loaded);
    EXPECT_TRUE(same_bytes(loaded, reference));
    EXPECT_TRUE(info.checksum_matches);
    EXPECT_EQ(info.sum29, ref_info.sum29);
    EXPECT_EQ(info.sum31, ref_info.sum31);

    // the native backend with the same grid writes the same file as the external one
    if (external) {
      save(other_file, param(saved_format(format), QUDA_FILE_IO_PARALLEL, grid));
      if (comm_rank() == 0) expect_same_saved_file(file, other_file);
    }
  }

  // serial I/O goes through rank 0 whatever the grid
  auto serial = param(format, QUDA_FILE_IO_SERIAL, grids.back());
  save(serial_file, serial);
  if (comm_rank() == 0) expect_same_saved_file(serial_ref_file, serial_file);
  load(ref_file, serial, loaded);
  EXPECT_TRUE(same_bytes(loaded, reference));

  if (comm_rank() == 0) {
    std::vector<std::string> files = {ref_file, serial_ref_file, file, serial_file};
    if (external) files.push_back(other_file);
    for (auto &f : files)
      if (remove(f.c_str()) != 0) errorQuda("Error deleting file %s", f.c_str());
  }
}

class GaugePartfileTest : public ::testing::TestWithParam<QudaPrecision>
{
};

// SciDAC gauge partfiles, saved through QudaFileIOParam::partfile, load natively with any grid and rank layout; the
// external backend saves the same volumes, loads the native ones with the grid that saved them, and the native backend
// loads its partfiles
TEST_P(GaugePartfileTest, grids)
{
  using namespace quda;
  auto prec = GetParam();
  if (!is_enabled(prec)) GTEST_SKIP();

  QudaGaugeParam gauge_param = gauge_param_for(prec);
  GaugeField original(host_param(prec)), loaded(host_param(prec));
  constructHostGaugeInputField(original, gauge_param, 0, nullptr);
  auto save = [&](const std::string &file, const FileIOParam &p) { GaugeIO(file, p).save(original); };
  auto expect_load = [&](const std::string &file, const FileIOParam &p, bool usqcd_info = false) {
    loaded.zero();
    auto info = GaugeIO(file, p).load(loaded);
    EXPECT_TRUE(same_bytes(loaded, original));
    EXPECT_TRUE(info.checksum_matches);
    EXPECT_EQ(info.has_plaq_linktr, usqcd_info);
    if (usqcd_info) { EXPECT_TRUE(info.plaq_linktr_matches); }
  };
#ifdef HAVE_QIO
  // on one rank a partfile is a single file
  auto expect_same = [](const std::string &a, const std::string &b) {
    if (comm_rank() != 0) return;
    if (comm_size() == 1)
      expect_same_saved_file(a, b);
    else
      expect_same_partfile(a, b);
  };
#endif

  const std::string file = "partfile.lat", external_file = "partfile_external.lat";
  const auto grids = partition_grids();
  for (auto i = 0u; i < grids.size(); i++) {
    const auto &grid = grids[i];
    const auto &next_grid = grids[(i + 1) % grids.size()];
    SCOPED_TRACE("I/O partition grid " + grid_str(grid));
    save(file, partfile_param(QUDA_FILE_FORMAT_QIO, QUDA_FILE_IO_PARALLEL, grid));
    const bool single = comm_size() == 1;
    const auto volumes = single ? std::vector<std::string>() : expected_volumes(file, grid);
    if (comm_rank() == 0) {
      EXPECT_EQ(access(file.c_str(), F_OK) == 0, single) << file;
      EXPECT_EQ(saved_volumes(file), volumes);
    }
    expect_load(file, file_io_param(QUDA_FILE_FORMAT_QIO, QUDA_FILE_IO_PARALLEL, next_grid));
#ifdef HAVE_QIO
    save(external_file, partfile_param(QUDA_FILE_FORMAT_QIO_EXTERNAL, QUDA_FILE_IO_PARALLEL, grid));
    expect_same(file, external_file);
    {
      SCOPED_TRACE("native load of the external partfile with I/O partition grid " + grid_str(next_grid));
      expect_load(external_file, file_io_param(QUDA_FILE_FORMAT_QIO, QUDA_FILE_IO_PARALLEL, next_grid));
    }
    {
      // QIO reads partfiles only with the rank layout and grid that saved them
      SCOPED_TRACE("external load of the native partfile");
      expect_load(file, file_io_param(QUDA_FILE_FORMAT_QIO_EXTERNAL, QUDA_FILE_IO_PARALLEL, grid));
    }
    remove_saved_file(external_file);
#endif
    remove_saved_file(file);
  }

  {
    // the usqcdInfo record goes in the first volume, with the record's other metadata
    SCOPED_TRACE("with the usqcdInfo record");
    auto with_info = [](QudaFileFormat format) {
      auto p = partfile_param(format, QUDA_FILE_IO_PARALLEL);
      p.write_usqcd_info = true;
      return p;
    };
    save(file, with_info(QUDA_FILE_FORMAT_QIO));
    expect_load(file, file_io_param(QUDA_FILE_FORMAT_QIO, QUDA_FILE_IO_PARALLEL), true);
#ifdef HAVE_QIO
    save(external_file, with_info(QUDA_FILE_FORMAT_QIO_EXTERNAL));
    expect_same(file, external_file);
    expect_load(external_file, file_io_param(QUDA_FILE_FORMAT_QIO, QUDA_FILE_IO_PARALLEL), true);
    expect_load(file, file_io_param(QUDA_FILE_FORMAT_QIO_EXTERNAL, QUDA_FILE_IO_PARALLEL), true);
    remove_saved_file(external_file);
#endif
    remove_saved_file(file);
  }

  // volumes as if saved by another rank layout, crossing this layout's rank boundaries where the lattice allows
  auto p = partfile_param(QUDA_FILE_FORMAT_QIO, QUDA_FILE_IO_PARALLEL);
  for (int d = 0; d < 4; d++) {
    const int N = gauge_param.X[d] * comm_dim(d);
    p.partfile_grid[d] = N % 3 == 0 ? 3 : N % 2 == 0 ? 2 : 1;
  }
  SCOPED_TRACE("volumes " + grid_str(p.partfile_grid));
  save(file, p);
  expect_load(file, file_io_param(QUDA_FILE_FORMAT_QIO, QUDA_FILE_IO_PARALLEL));
  expect_load(file, file_io_param(QUDA_FILE_FORMAT_QIO, QUDA_FILE_IO_SERIAL));
  remove_saved_file(file);
}

namespace
{
  // links of a type on the device at the host precision, without reconstruction, so they hold the host's exactly
  QudaGaugeParam read_gauge_param(QudaPrecision prec, QudaLinkType type = QUDA_WILSON_LINKS)
  {
    QudaGaugeParam gauge_param = gauge_param_for(prec);
    gauge_param.type = type;
    gauge_param.cuda_prec_refinement_sloppy = prec;
    gauge_param.reconstruct = QUDA_RECONSTRUCT_NO;
    gauge_param.reconstruct_sloppy = QUDA_RECONSTRUCT_NO;
    gauge_param.reconstruct_precondition = QUDA_RECONSTRUCT_NO;
    gauge_param.reconstruct_eigensolver = QUDA_RECONSTRUCT_NO;
    gauge_param.reconstruct_refinement_sloppy = QUDA_RECONSTRUCT_NO;
    return gauge_param;
  }

  // readGaugeQuda of a file, copied back to the host, gives the links GaugeIO loads from it with the same options
  void expect_read_as_loaded(const std::string &file, QudaGaugeParam gauge_param, QudaFileIOParam io_param)
  {
    using namespace quda;
    const auto prec = gauge_param.cpu_prec;
    GaugeField expected(host_param(prec)), read(host_param(prec));
    GaugeIO(file, FileIOParam(&io_param)).load(expected);

    gauge_param.file_io_param = &io_param;
    readGaugeQuda(file.c_str(), &gauge_param);
    read.zero();
    auto read_ptrs = read.data_array<void *>();
    saveGaugeQuda(read_ptrs.data, &gauge_param);
    freeGaugeQuda();
    EXPECT_TRUE(same_bytes(read, expected));
  }
} // namespace

// tuple types: file format, io mode
using read_gauge_test_t = ::testing::tuple<QudaFileFormat, QudaFileIOMode>;

class ReadGaugeQudaTest : public ::testing::TestWithParam<read_gauge_test_t>
{
};

// readGaugeQuda loads a file into the resident gauge field as GaugeIO loads it, for every format, single files and
// partfiles
TEST_P(ReadGaugeQudaTest, load)
{
  using namespace quda;
  auto format = ::testing::get<0>(GetParam());
  auto io_mode = ::testing::get<1>(GetParam());
  const auto prec = QUDA_DOUBLE_PRECISION;
  if (!is_enabled(prec)) GTEST_SKIP();

  auto gauge_param = read_gauge_param(prec);
  GaugeField original(host_param(prec));
  constructHostGaugeInputField(original, gauge_param, 0, nullptr);
  auto save
    = [&](const std::string &file, QudaFileIOParam io_param) { GaugeIO(file, FileIOParam(&io_param)).save(original); };

  const std::string file = "read_gauge.lat";
  const auto io_param = quda_file_io_param(format, io_mode);
  save(file, io_param);
  expect_read_as_loaded(file, gauge_param, io_param);
  remove_saved_file(file);

  if (saved_format(format) == QUDA_FILE_FORMAT_QIO) {
    const auto grid = partition_grids().back();
    SCOPED_TRACE("partfile with I/O partition grid " + grid_str(grid));
    const auto partfile = quda_file_io_param(format, io_mode, grid, true);
    save(file, partfile);
    expect_read_as_loaded(file, gauge_param, partfile);
    remove_saved_file(file);
  }
}

// writeGaugeQuda then readGaugeQuda gives back the resident links exactly, for each type of links, in single files and
// partfiles; writeGaugeQuda saves the same file or partfile as GaugeIO saves from the host links
TEST(ReadGaugeQudaWriteTest, round_trip)
{
  using namespace quda;
  const auto prec = QUDA_DOUBLE_PRECISION;
  if (!is_enabled(prec)) GTEST_SKIP();

  GaugeField original(host_param(prec)), read(host_param(prec));
  constructHostGaugeInputField(original, read_gauge_param(prec), 0, nullptr);
  auto original_ptrs = original.data_array<void *>(), read_ptrs = read.data_array<void *>();
  const std::string file = "write_gauge.lat", internal_file = "write_gauge_internal.lat";
  for (auto type : {QUDA_WILSON_LINKS, QUDA_ASQTAD_FAT_LINKS, QUDA_ASQTAD_LONG_LINKS, QUDA_SMEARED_LINKS}) {
    SCOPED_TRACE("link type " + std::to_string(type));
    auto gauge_param = read_gauge_param(prec, type);
    for (bool partfile : {false, true}) {
      SCOPED_TRACE(partfile ? "partfile" : "single file");
      auto io_param = quda_file_io_param(QUDA_FILE_FORMAT_QIO, QUDA_FILE_IO_PARALLEL, {}, partfile);
      gauge_param.file_io_param = &io_param;
      loadGaugeQuda(original_ptrs.data, &gauge_param);
      writeGaugeQuda(file.c_str(), &gauge_param);
      freeGaugeQuda();

      readGaugeQuda(file.c_str(), &gauge_param);
      read.zero();
      saveGaugeQuda(read_ptrs.data, &gauge_param);
      freeGaugeQuda();
      EXPECT_TRUE(same_bytes(read, original));

      {
        GaugeIO(internal_file, FileIOParam(&io_param)).save(original);
        if (comm_rank() == 0) {
          if (!partfile || comm_size() == 1)
            expect_same_saved_file(file, internal_file);
          else
            expect_same_partfile(file, internal_file);
        }
        remove_saved_file(internal_file);
      }
      remove_saved_file(file);
    }
  }
}

namespace
{
  // the backends that save and load a LIME format (QIO or ILDG) in this build
  std::vector<QudaFileFormat> lime_backends(QudaFileFormat format)
  {
    std::vector<QudaFileFormat> formats = {format};
#ifdef HAVE_QIO
    formats.push_back(format == QUDA_FILE_FORMAT_ILDG ? QUDA_FILE_FORMAT_ILDG_EXTERNAL : QUDA_FILE_FORMAT_QIO_EXTERNAL);
#endif
    return formats;
  }

  // QUDA's record XML of a gauge field, without usqcdInfo, written out here rather than with the library's builders
  std::string expected_gauge_record_xml(const std::string &version_and_type)
  {
    return "<?xml version=\"1.0\" encoding=\"UTF-8\"?><qudaGaugeFieldFile>" + version_and_type
      + "<info><subset>full</subset><parity>full</parity><nColor>3</nColor><nSpin>0</nSpin></info>"
        "</qudaGaugeFieldFile>";
  }

  // the private record XML of a gauge field holds these values
  void expect_gauge_private_record(const std::string &xml, const std::string &datatype, QudaPrecision prec)
  {
    using quda::scidac::xml_value;
    EXPECT_EQ(xml_value(xml, "datatype").value_or(""), datatype) << xml;
    EXPECT_EQ(xml_value(xml, "colors").value_or(""), "3") << xml;
    EXPECT_FALSE(xml_value(xml, "spins")) << xml;
    EXPECT_EQ(xml_value(xml, "typesize").value_or(""), std::to_string(18 * prec)) << xml;
    EXPECT_EQ(xml_value(xml, "datacount").value_or(""), "4") << xml;
  }
} // namespace

class GaugeStringsTest : public ::testing::TestWithParam<QudaFileFormat>
{
};

// QUDA's strings in gauge files, against literals, for both backends: its file XML, USQCD's datatype for SciDAC and
// ILDG files, and its record XML without usqcdInfo, in single files and in the first volume of partfiles
TEST_P(GaugeStringsTest, saved)
{
  using namespace quda;
  auto format = GetParam();
  const std::string file = "strings.lat";
  for (auto prec : {QUDA_DOUBLE_PRECISION, QUDA_SINGLE_PRECISION}) {
    if (!is_enabled(prec)) continue;
    QudaGaugeParam gauge_param = gauge_param_for(prec);
    GaugeField gauge(host_param(prec));
    constructHostGaugeInputField(gauge, gauge_param, 0, nullptr);
    const std::string datatype = prec == QUDA_DOUBLE_PRECISION ? "USQCD_D3_ColorMatrix" : "USQCD_F3_ColorMatrix";
    for (auto backend : lime_backends(format)) {
      const char *kinds[] = {"single file", "partfile", "single file with usqcdInfo"};
      for (int k = 0; k < (format == QUDA_FILE_FORMAT_QIO ? 3 : 1); k++) {
        const bool partfile = k == 1, usqcd_info = k == 2;
        SCOPED_TRACE(std::string(get_file_format_str(backend)) + ", " + get_prec_str(prec) + ", " + kinds[k]);
        auto p = file_io_param(backend, QUDA_FILE_IO_PARALLEL, {}, partfile);
        p.write_usqcd_info = usqcd_info;
        GaugeIO(file, p).save(gauge);
        if (comm_rank() == 0) {
          const auto s = saved_strings(partfile && comm_size() > 1 ? volume_file(file, 0) : file);
          EXPECT_EQ(s.user_file, expected_file_xml("gauge field"));
          EXPECT_EQ(s.private_record.size(), 1u);
          if (!s.private_record.empty()) {
            expect_gauge_private_record(s.private_record[0], datatype, prec);
            if (usqcd_info)
              EXPECT_TRUE(scidac::xml_value(s.user_record[0], "usqcdInfo")) << s.user_record[0];
            else
              EXPECT_EQ(s.user_record[0], expected_gauge_record_xml("<version>1.0</version>"));
          }
        }
        remove_saved_file(file);
      }
    }
  }
}

class GaugeLegacyStringsTest : public ::testing::TestWithParam<QudaFileFormat>
{
};

// gauge files with the strings QUDA saved before (FileIOParam::legacy_strings), single files and partfiles, are
// the same from both backends and load exactly with both
TEST_P(GaugeLegacyStringsTest, load)
{
  using namespace quda;
  auto format = GetParam();
  const auto prec = QUDA_DOUBLE_PRECISION;
  if (!is_enabled(prec)) GTEST_SKIP();
  QudaGaugeParam gauge_param = gauge_param_for(prec);
  GaugeField original(host_param(prec)), loaded(host_param(prec));
  constructHostGaugeInputField(original, gauge_param, 0, nullptr);
  // QIO only writes the ILDG records with USQCD's datatype
  const std::string datatype = format == QUDA_FILE_FORMAT_ILDG ? "USQCD_D3_ColorMatrix" : "QUDA_DNc3_GaugeField";

  // ILDG files have no partfiles
  for (bool partfile : {false, true}) {
    if (partfile && format == QUDA_FILE_FORMAT_ILDG) continue;
    SCOPED_TRACE(partfile ? "partfile" : "single file");
    const bool volumes = partfile && comm_size() > 1;
    std::vector<std::string> files;
    for (auto backend : lime_backends(format)) {
      const std::string file = std::string("legacy_") + get_file_format_str(backend) + ".lat";
      files.push_back(file);
      auto p = file_io_param(backend, QUDA_FILE_IO_PARALLEL, {}, partfile);
      p.legacy_strings = true;
      p.ildg_lfn = "lfn://quda/io_test"; // the default, the file name, differs between the files
      GaugeIO(file, p).save(original);
      if (comm_rank() == 0) {
        SCOPED_TRACE(file);
        const auto s = saved_strings(volumes ? volume_file(file, 0) : file);
        EXPECT_EQ(s.user_file, "Dummy user file XML");
        EXPECT_EQ(s.private_record.size(), 1u);
        if (!s.private_record.empty()) {
          expect_gauge_private_record(s.private_record[0], datatype, prec);
          EXPECT_EQ(s.user_record[0], expected_gauge_record_xml("<version>BETA</version><type>" + datatype + "</type>"));
        }
      }
    }
#ifdef HAVE_QIO
    if (comm_rank() == 0) {
      if (volumes)
        expect_same_partfile(files[0], files[1]);
      else
        expect_same_saved_file(files[0], files[1]);
    }
#endif
    for (auto &file : files) {
      for (auto backend : lime_backends(format)) {
        SCOPED_TRACE("loading " + file + " with " + get_file_format_str(backend));
        loaded.zero();
        auto info = GaugeIO(file, file_io_param(backend, QUDA_FILE_IO_PARALLEL)).load(loaded);
        EXPECT_TRUE(same_bytes(loaded, original));
        EXPECT_TRUE(info.checksum_matches);
        EXPECT_EQ(info.ildg, format == QUDA_FILE_FORMAT_ILDG);
      }
    }
    for (auto &file : files) remove_saved_file(file);
  }
}

namespace
{
  // keep only the ILDG records of a LIME file, in one message, as in ILDG files from other codes (rank 0)
  void keep_ildg_records(const std::string &in, const std::string &out)
  {
    using namespace quda;
    const auto contents = read_file(in);
    std::vector<lime::Record> kept;
    for (auto &r : local_records(in))
      if (r.type == scidac::ildg_format || r.type == scidac::ildg_data_lfn || r.type == scidac::ildg_binary_data)
        kept.push_back(r);
    EXPECT_EQ(kept.size(), 3u);
    std::vector<char> result;
    for (auto i = 0u; i < kept.size(); i++) {
      const auto &r = kept[i];
      const auto start = contents.begin() + (r.data_offset - lime::header_bytes);
      const auto end = contents.begin() + (r.data_offset + r.data_bytes + lime::padding(r.data_bytes));
      const auto header = result.size();
      result.insert(result.end(), start, end);
      result[header + 6] = static_cast<char>((i == 0 ? 0x80 : 0) | (i + 1 == kept.size() ? 0x40 : 0));
    }
    EXPECT_TRUE(write_file(out, result));
  }
} // namespace

// an ILDG file from another code, with only the ILDG records (no SciDAC records, so no checksum), loads with both
// backends
TEST(GaugeILDGTest, other_codes)
{
  using namespace quda;
  const auto prec = QUDA_DOUBLE_PRECISION;
  if (!is_enabled(prec)) GTEST_SKIP();
  QudaGaugeParam gauge_param = gauge_param_for(prec);
  GaugeField gauge(host_param(prec)), loaded(host_param(prec));
  constructHostGaugeInputField(gauge, gauge_param, 0, nullptr);
  const std::string saved = "ildg_saved.lat", file = "ildg_only.lat";
  auto p = file_io_param(QUDA_FILE_FORMAT_ILDG, QUDA_FILE_IO_PARALLEL);
  p.ildg_lfn = "lfn://other/ildg_only";
  GaugeIO(saved, p).save(gauge);
  if (comm_rank() == 0) keep_ildg_records(saved, file);
  comm_barrier();

  for (auto backend : lime_backends(QUDA_FILE_FORMAT_QIO)) {
    SCOPED_TRACE(std::string("loaded with ") + get_file_format_str(backend));
    loaded.zero();
    auto info = GaugeIO(file, file_io_param(backend, QUDA_FILE_IO_PARALLEL)).load(loaded);
    EXPECT_TRUE(same_bytes(loaded, gauge));
    EXPECT_TRUE(info.ildg);
    EXPECT_FALSE(info.has_checksum);
  }
  remove_saved_file(saved);
  remove_saved_file(file);
}

#ifdef HAVE_QIO
class GaugeIOBackendTest : public ::testing::TestWithParam<gauge_test_t>
{
};

// the native and external QIO backends write the same file, apart from the date in the private record XML, and
// each reads the other's file
TEST_P(GaugeIOBackendTest, compare)
{
  using namespace quda;
  auto prec = ::testing::get<0>(GetParam());
  if (!is_enabled(prec)) GTEST_SKIP();

  QudaGaugeParam gauge_param = gauge_param_for(prec);

  const size_t bytes = V * gauge_site_size * prec;
  GaugeField gauge(host_param(prec)), loaded(host_param(prec));
  constructHostGaugeInputField(gauge, gauge_param, 0, nullptr);

  FileIOParam native;
  native.format = ::testing::get<1>(GetParam());
  native.io_mode = ::testing::get<2>(GetParam());
  native.write_usqcd_info = ::testing::get<3>(GetParam());
  native.ildg_lfn = "lfn://quda/io_test"; // the default, the file name, differs between the two files
  FileIOParam external = native;
  external.external_qio = true;

  const std::string native_file = "native.lat", external_file = "external.lat";
  GaugeIO(native_file, native).save(gauge);
  GaugeIO(external_file, external).save(gauge);

  if (comm_rank() == 0) expect_same_saved_file(native_file, external_file);

  std::vector<GaugeFileInfo> infos;
  for (auto [file, param] : {std::make_pair(native_file, external), std::make_pair(external_file, native)}) {
    loaded.zero();
    infos.push_back(GaugeIO(file, param).load(loaded));
    for (int dir = 0; dir < 4; dir++)
      EXPECT_EQ(memcmp(loaded.data(dir), gauge.data(dir), bytes), 0) << file << " direction " << dir;
    EXPECT_TRUE(infos.back().has_checksum);
    EXPECT_TRUE(infos.back().checksum_matches);
    EXPECT_EQ(infos.back().ildg, native.format == QUDA_FILE_FORMAT_ILDG);
    EXPECT_EQ(infos.back().has_plaq_linktr, native.write_usqcd_info);
  }
  EXPECT_EQ(infos[0].sum29, infos[1].sum29);
  EXPECT_EQ(infos[0].sum31, infos[1].sum31);

  if (comm_rank() == 0 && (remove(native_file.c_str()) != 0 || remove(external_file.c_str()) != 0))
    errorQuda("Error deleting file");
}
#endif

namespace
{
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

  // the links of a field in a double-precision host field
  GaugeField host_links(const GaugeField &u)
  {
    auto param
      = host_param(QUDA_DOUBLE_PRECISION, u.LinkType(), u.TBoundary(), u.StaggeredPhase(), u.StaggeredPhaseApplied());
    param.anisotropy = u.Anisotropy();
    param.tadpole = u.Tadpole();
    param.fixed = u.GaugeFixed();
    GaugeField host(param);
    host.copy(u);
    return host;
  }

  // whether two fields hold the same links, bit for bit as double-precision host copies, on every rank
  bool same_links(const GaugeField &a, const GaugeField &b)
  {
    int differ = same_bytes(host_links(a), host_links(b)) ? 0 : 1;
    quda::comm_allreduce_int(differ);
    return differ == 0;
  }

  // the formats of GaugeFieldIOTest: native SciDAC and ILDG, and the external backend with QIO
  std::vector<QudaFileFormat> field_io_formats()
  {
    std::vector<QudaFileFormat> formats = {QUDA_FILE_FORMAT_QIO, QUDA_FILE_FORMAT_ILDG};
#ifdef HAVE_QIO
    formats.push_back(QUDA_FILE_FORMAT_QIO_EXTERNAL);
#endif
    return formats;
  }
} // namespace

class GaugeFieldIOTest : public ::testing::TestWithParam<QudaFileFormat>
{
};

// a field in any location, precision, reconstruct and order saves the file its host QDP copy saves, and loads the
// links that loading into that host copy gives
TEST_P(GaugeFieldIOTest, layouts)
{
  using namespace quda;
  const auto format = GetParam();
  if (!is_enabled(QUDA_DOUBLE_PRECISION) || !is_enabled(QUDA_SINGLE_PRECISION)) GTEST_SKIP();

  GaugeField ref(host_param(QUDA_DOUBLE_PRECISION));
  constructHostGaugeInputField(ref, gauge_param_for(QUDA_DOUBLE_PRECISION), 0, nullptr);
  auto param = file_io_param(format, QUDA_FILE_IO_PARALLEL);
  param.ildg_lfn = "lfn://quda/io_test"; // the default, the file name, differs between the files compared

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

  const std::string file = "field_io.lat", host_file = "field_io_host.lat";
  for (auto &l : layouts) {
    SCOPED_TRACE(l.name);
    GaugeField u(field_param_like(ref, l.location, l.prec, l.recon, l.order));
    u.copy(ref);
    const QudaPrecision host_prec = l.prec < QUDA_SINGLE_PRECISION ? QUDA_SINGLE_PRECISION : l.prec;
    GaugeField host(host_param(host_prec));
    host.copy(u);

    GaugeIO(file, param).save(u);
    GaugeIO(host_file, param).save(host);
    if (comm_rank() == 0) expect_same_saved_file(file, host_file);

    GaugeField loaded(field_param_like(ref, l.location, l.prec, l.recon, l.order));
    GaugeIO(host_file, param).load(loaded);
    GaugeField host_loaded(host_param(host_prec));
    GaugeIO(host_file, param).load(host_loaded);
    GaugeField expected(field_param_like(ref, l.location, l.prec, l.recon, l.order));
    expected.copy(host_loaded);
    EXPECT_TRUE(same_links(loaded, expected));

    remove_saved_file(file);
    remove_saved_file(host_file);
  }

  // an extended field saves its interior
  if (saved_format(format) == QUDA_FILE_FORMAT_QIO) {
    SCOPED_TRACE("extended");
    GaugeField u(field_param_like(ref, QUDA_CUDA_FIELD_LOCATION, QUDA_DOUBLE_PRECISION, QUDA_RECONSTRUCT_NO));
    u.copy(ref);
    lat_dim_t R = {1, 1, 1, 1};
    std::unique_ptr<GaugeField> extended(createExtendedGauge(u, R));
    GaugeIO(file, param).save(*extended);
    GaugeIO(host_file, param).save(ref);
    if (comm_rank() == 0) expect_same_saved_file(file, host_file);
    remove_saved_file(file);
    remove_saved_file(host_file);
  }
}

// a double field saved in single precision saves the file of its single-precision copy
TEST_P(GaugeFieldIOTest, save_precision)
{
  using namespace quda;
  const auto format = GetParam();
  if (!is_enabled(QUDA_DOUBLE_PRECISION) || !is_enabled(QUDA_SINGLE_PRECISION)) GTEST_SKIP();

  GaugeField ref(host_param(QUDA_DOUBLE_PRECISION));
  constructHostGaugeInputField(ref, gauge_param_for(QUDA_DOUBLE_PRECISION), 0, nullptr);
  GaugeField single_copy(host_param(QUDA_SINGLE_PRECISION));
  single_copy.copy(ref);
  GaugeField device(field_param_like(ref, QUDA_CUDA_FIELD_LOCATION, QUDA_DOUBLE_PRECISION, QUDA_RECONSTRUCT_NO));
  device.copy(ref);
  auto param = file_io_param(format, QUDA_FILE_IO_PARALLEL);
  param.ildg_lfn = "lfn://quda/io_test"; // the default, the file name, differs between the files compared

  const std::string file = "save_prec.lat", single_file = "save_prec_single.lat", device_file = "save_prec_dev.lat";
  GaugeIO(file, param).save(ref, QUDA_SINGLE_PRECISION);
  GaugeIO(device_file, param).save(device, QUDA_SINGLE_PRECISION);
  GaugeIO(single_file, param).save(single_copy);
  if (comm_rank() == 0) {
    expect_same_saved_file(file, single_file);
    expect_same_saved_file(device_file, single_file);
  }
  for (auto &f : {file, single_file, device_file}) remove_saved_file(f);
}

INSTANTIATE_TEST_SUITE_P(Gauge, GaugeFieldIOTest, ::testing::ValuesIn(field_io_formats()),
                         [](testing::TestParamInfo<QudaFileFormat> param) {
                           return std::string(quda::get_file_format_str(param.param));
                         });

namespace
{
  QudaGaugeParam plain_write_param()
  {
    auto gauge_param = read_gauge_param(QUDA_DOUBLE_PRECISION);
    return gauge_param;
  }

  void write_with(void (*change)(QudaGaugeParam &), bool read)
  {
    GaugeField original(host_param(QUDA_DOUBLE_PRECISION));
    auto gauge_param = plain_write_param();
    constructHostGaugeInputField(original, gauge_param, 0, nullptr);
    const std::string file = "error.lat";
    if (read) {
      quda::GaugeIO(file, quda::FileIOParam()).save(original);
      change(gauge_param);
      readGaugeQuda(file.c_str(), &gauge_param);
    } else {
      auto original_ptrs = original.data_array<void *>();
      loadGaugeQuda(original_ptrs.data, &gauge_param);
      change(gauge_param);
      writeGaugeQuda(file.c_str(), &gauge_param);
    }
  }
} // namespace

TEST(GaugeErrorTest, DISABLED_write_antiperiodic)
{
  write_with([](QudaGaugeParam &p) { p.t_boundary = QUDA_ANTI_PERIODIC_T; }, false);
}
TEST(GaugeErrorTest, DISABLED_write_phases)
{
  write_with([](QudaGaugeParam &p) { p.staggered_phase_applied = 1; }, false);
}
TEST(GaugeErrorTest, DISABLED_write_i_mu)
{
  write_with([](QudaGaugeParam &p) { p.i_mu = 0.1; }, false);
}
TEST(GaugeErrorTest, DISABLED_write_resident_antiperiodic)
{
  GaugeField original(host_param(QUDA_DOUBLE_PRECISION));
  auto gauge_param = plain_write_param();
  constructHostGaugeInputField(original, gauge_param, 0, nullptr);
  gauge_param.t_boundary = QUDA_ANTI_PERIODIC_T;
  auto original_ptrs = original.data_array<void *>();
  loadGaugeQuda(original_ptrs.data, &gauge_param);
  gauge_param.t_boundary = QUDA_PERIODIC_T;
  writeGaugeQuda("error.lat", &gauge_param);
}
TEST(GaugeErrorTest, DISABLED_read_antiperiodic)
{
  write_with([](QudaGaugeParam &p) { p.t_boundary = QUDA_ANTI_PERIODIC_T; }, true);
}
TEST(GaugeErrorTest, DISABLED_read_phases)
{
  write_with([](QudaGaugeParam &p) { p.staggered_phase_applied = 1; }, true);
}
TEST(GaugeErrorTest, DISABLED_read_i_mu)
{
  write_with([](QudaGaugeParam &p) { p.i_mu = 0.1; }, true);
}
TEST(GaugeErrorTest, DISABLED_momentum)
{
  auto param = host_param(QUDA_DOUBLE_PRECISION);
  param.link_type = QUDA_ASQTAD_MOM_LINKS;
  const GaugeField u(param);
  quda::GaugeIO("error.lat", file_io_param(QUDA_FILE_FORMAT_QIO, QUDA_FILE_IO_PARALLEL)).save(u);
}
TEST(GaugeErrorTest, DISABLED_load_extended)
{
  using namespace quda;
  GaugeField ref(host_param(QUDA_DOUBLE_PRECISION));
  constructHostGaugeInputField(ref, gauge_param_for(QUDA_DOUBLE_PRECISION), 0, nullptr);
  GaugeField u(field_param_like(ref, QUDA_CUDA_FIELD_LOCATION, QUDA_DOUBLE_PRECISION, QUDA_RECONSTRUCT_NO));
  u.copy(ref);
  std::unique_ptr<GaugeField> extended(createExtendedGauge(u, lat_dim_t {1, 1, 1, 1}));
  quda::GaugeIO("error.lat", file_io_param(QUDA_FILE_FORMAT_QIO, QUDA_FILE_IO_PARALLEL)).save(ref);
  quda::GaugeIO("error.lat", file_io_param(QUDA_FILE_FORMAT_QIO, QUDA_FILE_IO_PARALLEL)).load(*extended);
}

int main(int argc, char **argv)
{
  quda_test test("Gauge IO Test", argc, argv);
  test.init();
  return test.execute();
}

using ::testing::Combine;
using ::testing::Values;
using ::testing::ValuesIn;

// gauge IO test
INSTANTIATE_TEST_SUITE_P(Gauge, GaugeIOTest,
                         Combine(Values(QUDA_DOUBLE_PRECISION, QUDA_SINGLE_PRECISION), ValuesIn(gauge_formats()),
                                 Values(QUDA_FILE_IO_PARALLEL, QUDA_FILE_IO_SERIAL), Values(true, false)),
                         [](testing::TestParamInfo<gauge_test_t> param) {
                           std::string name;
                           name += get_prec_str(::testing::get<0>(param.param)) + std::string("_");
                           name += quda::get_file_format_str(::testing::get<1>(param.param)) + std::string("_");
                           name += get_io_mode_str(::testing::get<2>(param.param));
                           name += ::testing::get<3>(param.param) ? "_usqcd_info" : "_no_usqcd_info";
                           return name;
                         });

// I/O partition grids, with every format but AUTO
INSTANTIATE_TEST_SUITE_P(Gauge, GaugePartitionTest,
                         Combine(Values(QUDA_DOUBLE_PRECISION, QUDA_SINGLE_PRECISION), ValuesIn([] {
                                   auto formats = gauge_formats();
                                   formats.erase(std::find(formats.begin(), formats.end(), QUDA_FILE_FORMAT_AUTO));
                                   return formats;
                                 }())),
                         [](testing::TestParamInfo<partition_test_t> param) {
                           std::string name;
                           name += get_prec_str(::testing::get<0>(param.param)) + std::string("_");
                           name += quda::get_file_format_str(::testing::get<1>(param.param));
                           return name;
                         });

// SciDAC gauge partfiles
INSTANTIATE_TEST_SUITE_P(Gauge, GaugePartfileTest, Values(QUDA_DOUBLE_PRECISION, QUDA_SINGLE_PRECISION),
                         [](testing::TestParamInfo<QudaPrecision> param) {
                           return std::string(get_prec_str(param.param));
                         });

// readGaugeQuda
INSTANTIATE_TEST_SUITE_P(Gauge, ReadGaugeQudaTest,
                         Combine(ValuesIn(gauge_formats()), Values(QUDA_FILE_IO_PARALLEL, QUDA_FILE_IO_SERIAL)),
                         [](testing::TestParamInfo<read_gauge_test_t> param) {
                           std::string name;
                           name += quda::get_file_format_str(::testing::get<0>(param.param)) + std::string("_");
                           name += get_io_mode_str(::testing::get<1>(param.param));
                           return name;
                         });

// QUDA's strings, and those it saved before
INSTANTIATE_TEST_SUITE_P(Gauge, GaugeStringsTest, Values(QUDA_FILE_FORMAT_QIO, QUDA_FILE_FORMAT_ILDG),
                         [](testing::TestParamInfo<QudaFileFormat> param) {
                           return std::string(quda::get_file_format_str(param.param));
                         });

INSTANTIATE_TEST_SUITE_P(Gauge, GaugeLegacyStringsTest, Values(QUDA_FILE_FORMAT_QIO, QUDA_FILE_FORMAT_ILDG),
                         [](testing::TestParamInfo<QudaFileFormat> param) {
                           return std::string(quda::get_file_format_str(param.param));
                         });

#ifdef HAVE_QIO
// comparison of the native and external QIO backends
INSTANTIATE_TEST_SUITE_P(Gauge, GaugeIOBackendTest,
                         Combine(Values(QUDA_DOUBLE_PRECISION, QUDA_SINGLE_PRECISION),
                                 Values(QUDA_FILE_FORMAT_QIO, QUDA_FILE_FORMAT_ILDG),
                                 Values(QUDA_FILE_IO_PARALLEL, QUDA_FILE_IO_SERIAL), Values(true, false)),
                         [](testing::TestParamInfo<gauge_test_t> param) {
                           std::string name;
                           name += get_prec_str(::testing::get<0>(param.param)) + std::string("_");
                           name += quda::get_file_format_str(::testing::get<1>(param.param)) + std::string("_");
                           name += get_io_mode_str(::testing::get<2>(param.param));
                           name += ::testing::get<3>(param.param) ? "_usqcd_info" : "_no_usqcd_info";
                           return name;
                         });
#endif
