#pragma once

// Helpers shared by the file IO tests

#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <comm_quda.h>
#include <enum_quda.h>
#include <quda.h>
#include <io/field_io.h>
#include <io/lime.h>
#include <io/scidac_io.h>
#include <io/site_io.h>

// the git version of the QUDA library (lib/version.cpp), null if it was built without one
extern const char *gitversion;

inline const char *get_io_mode_str(QudaFileIOMode io_mode)
{
  return io_mode == QUDA_FILE_IO_SERIAL ? "serial" : "parallel";
}

/**
   @brief The public file options for a format, mode and I/O
   partition grid, without the usqcdInfo record
 */
inline QudaFileIOParam quda_file_io_param(QudaFileFormat format, QudaFileIOMode io_mode,
                                          const std::array<int, 4> &io_partition_grid = {})
{
  QudaFileIOParam param = newQudaFileIOParam();
  param.struct_size = sizeof(param);
  param.format = format;
  param.io_mode = io_mode;
  param.write_usqcd_info = QUDA_BOOLEAN_FALSE;
  for (int d = 0; d < 4; d++) param.io_partition_grid[d] = io_partition_grid[d];
  return param;
}

/**
   @brief File options as quda_file_io_param, through the public
   interface struct (which splits the _EXTERNAL formats)
 */
inline quda::FileIOParam file_io_param(QudaFileFormat format, QudaFileIOMode io_mode,
                                       const std::array<int, 4> &io_partition_grid = {})
{
  auto param = quda_file_io_param(format, io_mode, io_partition_grid);
  return quda::FileIOParam(&param);
}

/**
   @brief The I/O partition grids to test: every grid whose values
   divide the process grid if there are at most 8; otherwise a single
   partition, a partition spanning each split dimension alone, and
   two 2-d blocks
 */
inline std::vector<std::array<int, 4>> partition_grids()
{
  std::vector<std::array<int, 4>> all = {{1, 1, 1, 1}};
  for (int d = 0; d < 4; d++) {
    std::vector<std::array<int, 4>> more;
    for (auto grid : all) {
      for (int n = 1; n <= quda::comm_dim(d); n++) {
        if (quda::comm_dim(d) % n != 0) continue;
        grid[d] = n;
        more.push_back(grid);
      }
    }
    all = more;
  }
  if (all.size() <= 8) return all;

  const std::array<int, 4> full = {quda::comm_dim(0), quda::comm_dim(1), quda::comm_dim(2), quda::comm_dim(3)};
  std::vector<std::array<int, 4>> grids = {{1, 1, 1, 1}};
  auto add = [&](const std::array<int, 4> &grid) {
    if (grid != full && std::find(grids.begin(), grids.end(), grid) == grids.end()) grids.push_back(grid);
  };
  for (int d = 0; d < 4; d++) {
    if (full[d] == 1) continue;
    auto grid = full;
    grid[d] = 1;
    add(grid);
  }
  add({1, 1, full[2], full[3]});
  add({full[0], full[1], 1, 1});
  return grids;
}

inline std::string grid_str(const std::array<int, 4> &grid)
{
  return std::to_string(grid[0]) + " " + std::to_string(grid[1]) + " " + std::to_string(grid[2]) + " "
    + std::to_string(grid[3]);
}

/**
   @brief Delete a saved file once every rank is done with it
 */
inline void remove_saved_file(const std::string &file)
{
  quda::comm_barrier();
  if (quda::comm_rank() == 0) EXPECT_EQ(std::remove(file.c_str()), 0) << "no saved file " << file;
}

inline std::vector<char> read_file(const std::string &file)
{
  std::ifstream in(file, std::ios::binary);
  return std::vector<char>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

inline bool write_file(const std::string &file, const std::vector<char> &contents)
{
  std::ofstream out(file, std::ios::binary | std::ios::trunc);
  out.write(contents.data(), contents.size());
  return static_cast<bool>(out);
}

/**
   @brief The records of a LIME file, listed on the calling rank alone
 */
inline std::vector<quda::lime::Record> local_records(const std::string &file)
{
  quda::io::File f(file, quda::io::File::Mode::READ);
  return quda::lime::list_records(f, file);
}

/**
   @brief The data of a record, in a file's contents, without its trailing NULs
 */
inline std::string record_string(const std::vector<char> &contents, const quda::lime::Record *r)
{
  if (!r) return "";
  std::string s(contents.data() + r->data_offset, r->data_bytes);
  while (!s.empty() && s.back() == '\0') s.pop_back();
  return s;
}

/**
   @brief The user file XML of a SciDAC file, and the private and user
   record XML of each of its binary records
 */
struct SavedStrings {
  std::string user_file;
  std::vector<std::string> private_record;
  std::vector<std::string> user_record;
};

/**
   @brief The strings of a SciDAC file, read on the calling rank alone
 */
inline SavedStrings saved_strings(const std::string &file)
{
  using namespace quda::scidac;
  const auto contents = read_file(file);
  const auto records = local_records(file);
  SavedStrings s;
  s.user_file = record_string(contents, find_record(records, file_xml));
  for (auto &m : group_messages(records)) {
    if (!find_record(m, binary_data) && !find_record(m, ildg_binary_data)) continue;
    s.private_record.push_back(record_string(contents, find_record(m, private_record_xml)));
    s.user_record.push_back(record_string(contents, find_record(m, record_xml)));
  }
  return s;
}

/**
   @brief QUDA's user file XML, written out here rather than with the library's builder
   @param[in] content What the file holds
 */
inline std::string expected_file_xml(const std::string &content)
{
  const std::string commit = gitversion ? std::string("<commit>") + gitversion + "</commit>" : "";
  return "<?xml version=\"1.0\" encoding=\"UTF-8\"?><qudaFile><version>1.0</version>" + commit + "<content>" + content
    + "</content></qudaFile>";
}

/**
   @brief Overwrite the time of writing in a saved file's contents: the
   content of every <date> element of a LIME file (in the SciDAC
   private record XML)
   @return Whether there was a time to overwrite
 */
inline bool mask_write_time(std::vector<char> &contents)
{
  const std::string open = "<date>", close = "</date>";
  bool found = false;
  for (auto it = contents.begin();;) {
    auto start = std::search(it, contents.end(), open.begin(), open.end());
    auto end = std::search(start, contents.end(), close.begin(), close.end());
    if (end == contents.end()) break;
    std::fill(start + open.size(), end, '#');
    found = true;
    it = end;
  }
  return found;
}

/**
   @brief Expect two files to be the same, byte for byte
 */
inline void expect_same_file(const std::string &a, const std::string &b)
{
  auto x = read_file(a), y = read_file(b);
  EXPECT_FALSE(x.empty()) << "no file " << a;
  EXPECT_EQ(x.size(), y.size()) << a << " and " << b << " differ in size";
  auto n = std::min(x.size(), y.size());
  auto diff = std::mismatch(x.begin(), x.begin() + n, y.begin()).first - x.begin();
  EXPECT_EQ(diff, static_cast<std::ptrdiff_t>(n)) << a << " and " << b << " first differ at byte " << diff;
}

/**
   @brief Expect two saved files to be the same apart from the time of writing
 */
inline void expect_same_saved_file(const std::string &a, const std::string &b)
{
  auto x = read_file(a), y = read_file(b);
  EXPECT_TRUE(mask_write_time(x)) << "no time of writing in " << a;
  EXPECT_TRUE(mask_write_time(y)) << "no time of writing in " << b;
  EXPECT_EQ(x.size(), y.size()) << a << " and " << b << " differ in size";
  auto n = std::min(x.size(), y.size());
  auto diff = std::mismatch(x.begin(), x.begin() + n, y.begin()).first - x.begin();
  EXPECT_EQ(diff, static_cast<std::ptrdiff_t>(n)) << a << " and " << b << " first differ at byte " << diff;
}
