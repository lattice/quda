#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include <string>
#include <type_traits>

#include <sys/mman.h>

#include <quda.h>
#include <gauge_field.h>
#include <color_spinor_field.h>
#include <clover_field.h>
#include <gauge_field_order.h>
#include <color_spinor_field_order.h>
#include <clover_field_order.h>
#include <register_traits.h>

#include <gtest/gtest.h>

#include "host_utils.h"
#include "command_line_params.h"
#include "misc.h"
#include "test.h"

using namespace quda;

/**
 * Sparse indexing tests of the native gauge, color-spinor and clover accessors at volumes where the field holds
 * more than 2^32 real elements.
 *
 * The accessors are instantiated on the host over a reference field whose storage is a lazily-committed anonymous
 * mapping (MAP_NORESERVE), so only the pages that are actually touched consume memory: fields of tens or hundreds
 * of GB can be tested with a few MB of resident memory, and without any GPU.  A set of sites spread over the whole
 * field (including the last ones in each parity) is written through the accessor with distinct values, and then
 *   1. the values read back through the accessor must be the ones that were written (a wrapped index aliases the
 *      tail of the field onto its start, so a later write overwrites an earlier one), and
 *   2. where the layout is simple enough (gauge, color-spinor) the elements must be at the offsets we expect from
 *      the documented layout, computed here in 64-bit arithmetic independently of the accessor.
 * The accessor constructors must also refuse a field that index_t cannot address (checked by the constructor guard,
 * not tested here since errorQuda aborts).
 *
 * Run with a lattice large enough that the field exceeds 2^32 reals in the build of interest, e.g. for a 32-bit
 * build "--dim 192 52 100 68" (extended gauge), "--dim 256 256 128 96" (staggered colorspinor, single).  The sizes
 * that exceed what index_t can address (32-bit build with fewer than 2^32 vectors) fail the guard rather than
 * silently aliasing, so the test only requests the field if the build can address it.
 */

/** Extension radius of the gauge field in each dimension, set by --radius */
static std::vector<int> radius_opt = {0, 2, 2, 2};

/** Number of real elements that can be addressed with a 32-bit index */
static constexpr size_t limit32 = size_t(1) << 32;

/** An anonymous lazily-committed mapping that is released on destruction */
struct SparseMemory {
  void *ptr = nullptr;
  size_t bytes = 0;

  explicit SparseMemory(size_t bytes) : bytes(bytes)
  {
    void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) errorQuda("Unable to map %lu bytes of virtual memory", static_cast<unsigned long>(bytes));
    ptr = p;
  }
  ~SparseMemory()
  {
    if (ptr) munmap(ptr, bytes);
  }
  SparseMemory(const SparseMemory &) = delete;
  SparseMemory &operator=(const SparseMemory &) = delete;
};

/** The sites we test: the start, the end, and points in between, of a single parity */
static std::vector<size_t> sample_sites(size_t volumeCB)
{
  std::vector<size_t> x = {0,
                           1,
                           2,
                           volumeCB / 7,
                           volumeCB / 3,
                           volumeCB / 2,
                           volumeCB / 2 + 1,
                           (2 * volumeCB) / 3,
                           (5 * volumeCB) / 6,
                           volumeCB - 3,
                           volumeCB - 2,
                           volumeCB - 1};
  std::sort(x.begin(), x.end());
  x.erase(std::unique(x.begin(), x.end()), x.end());
  x.erase(std::remove_if(x.begin(), x.end(), [=](size_t s) { return s >= volumeCB; }), x.end());
  return x;
}

/** The QUDA precision corresponding to a storage type */
template <typename Float> constexpr QudaPrecision precision_of()
{
  if constexpr (std::is_same_v<Float, double>)
    return QUDA_DOUBLE_PRECISION;
  else if constexpr (std::is_same_v<Float, float>)
    return QUDA_SINGLE_PRECISION;
  else if constexpr (std::is_same_v<Float, short>)
    return QUDA_HALF_PRECISION;
  else
    return QUDA_QUARTER_PRECISION;
}

/**
 * A distinct value for element r of sample k.  Floating-point types get an exactly-representable integer; the
 * fixed-point integer types get a pseudo-random value in the representable range
 */
template <typename T> static double value(size_t k, size_t r)
{
  if constexpr (std::is_integral_v<T>)
    return static_cast<double>(static_cast<int>((k * 131 + r * 7919) % 251) - 125);
  else
    return static_cast<double>(1 + r + 128 * k);
}

/**
 * Whether the build's index_t can address a field of this many bytes with accessors that index in vectors of
 * vector_bytes bytes (the constructors check this and error)
 *
 * @param[in] bytes Size of the field
 * @param[in] vector_bytes Size of the vectors used for indexing
 * @param[in] scalar_bytes Size of the scalars used for the parity offset
 * @param[in] scalar_limit Whether the whole field must also be addressable in scalars (the gauge phase or the
 * fixed-point norms)
 */
static bool addressable(size_t bytes, size_t vector_bytes, size_t scalar_bytes, bool scalar_limit = false)
{
  const size_t max_index = std::numeric_limits<index_t>::max();
  // the vector index and the offset of the second parity (in scalars) must both fit
  bool ok = bytes / vector_bytes <= max_index && bytes / (2 * scalar_bytes) <= max_index;
  if (scalar_limit) ok = ok && bytes / scalar_bytes <= max_index;
  return ok;
}

static void describe(const char *name, size_t bytes, size_t elements)
{
  printfQuda("%s: %.4g bytes, %.4g elements (%s 2^32), index_t is %zu bits\n", name, static_cast<double>(bytes),
             static_cast<double>(elements), elements > limit32 ? "beyond" : "within", 8 * sizeof(index_t));
}

template <typename Float, QudaReconstructType recon> static void test_gauge()
{
  using Order = gauge::FloatNOrder<Float, 18, recon>;
  constexpr int N = Order::N;
  constexpr int M = Order::M;
  constexpr int Nrem = Order::Nrem;
  constexpr int hasPhase = Order::hasPhase;
  constexpr int reconLen = Order::reconLen;

  lat_dim_t x = {};
  for (int d = 0; d < 4; d++) x[d] = (d == 0 ? xdim : d == 1 ? ydim : d == 2 ? zdim : tdim) + 2 * radius_opt[d];

  GaugeFieldParam param(x, precision_of<Float>(), recon, 0, QUDA_VECTOR_GEOMETRY, QUDA_GHOST_EXCHANGE_EXTENDED);
  param.location = QUDA_CPU_FIELD_LOCATION;
  param.order = QUDA_NATIVE_GAUGE_ORDER;
  param.setPrecision(precision_of<Float>(), true);
  param.link_type = recon == QUDA_RECONSTRUCT_NO ? QUDA_GENERAL_LINKS : QUDA_SU3_LINKS;
  param.t_boundary = QUDA_PERIODIC_T;
  param.siteSubset = QUDA_FULL_SITE_SUBSET;
  param.nFace = 1;
  param.create = QUDA_REFERENCE_FIELD_CREATE;
  for (int d = 0; d < 4; d++) param.r[d] = radius_opt[d];

  // the field size is only known once the field exists, so first create it over a placeholder
  SparseMemory placeholder(1 << 20);
  param.gauge = placeholder.ptr;
  const size_t bytes = GaugeField(param).Bytes();
  describe("extended gauge field", bytes, bytes / sizeof(Float));
  if (!addressable(bytes, sizeof(Float) * N, sizeof(Float), hasPhase))
    GTEST_SKIP() << "Field cannot be addressed with this build's index_t";

  SparseMemory mem(bytes);
  param.gauge = mem.ptr;
  GaugeField U(param);
  Order order(U);
  auto *base = static_cast<Float *>(mem.ptr);
  const size_t offset = bytes / (2 * sizeof(Float)); // scalars per parity
  const size_t stride = U.Stride();
  const size_t volumeCB = U.VolumeCB();
  const size_t geometry = U.Geometry();
  const size_t phaseOffset = U.PhaseOffset() / sizeof(Float);

  auto sites = sample_sites(volumeCB);
  auto id = [&](size_t k, int dir, int parity) { return k + sites.size() * (dir + 4 * parity); };

  for (int dir = 0; dir < static_cast<int>(geometry); dir++)
    for (int parity = 0; parity < 2; parity++)
      for (size_t k = 0; k < sites.size(); k++) {
        array<native_store_t<Float>, reconLen> v;
        for (int r = 0; r < reconLen; r++)
          v[r] = static_cast<native_store_t<Float>>(value<Float>(id(k, dir, parity), r));
        order.raw_save(v, sites[k], dir, parity);
      }

  size_t bad = 0;
  for (int dir = 0; dir < static_cast<int>(geometry); dir++)
    for (int parity = 0; parity < 2; parity++)
      for (size_t k = 0; k < sites.size(); k++) {
        array<native_store_t<Float>, reconLen> v;
        order.raw_load(v, sites[k], dir, parity);
        for (int r = 0; r < reconLen; r++) {
          // independent computation of the location of element r: the main part is M vectors of length N, each
          // with its own slab of stride sites, followed (for all directions) by the remainder vectors, and then
          // (recon 9 and 13) the phase, which is a scalar per site
          size_t pos;
          if (r < M * N) {
            const size_t i = r / N, j = r % N;
            pos = parity * offset + ((dir * M + i) * stride + sites[k]) * N + j;
          } else if (r < M * N + Nrem) {
            pos = parity * offset + geometry * M * N * stride + (dir * stride + sites[k]) * Nrem + (r - M * N);
          } else {
            pos = parity * offset + phaseOffset + dir * stride + sites[k];
          }
          const double expect = value<Float>(id(k, dir, parity), r);
          if (static_cast<double>(v[r]) != expect || static_cast<double>(base[pos]) != expect) {
            if (bad++ < 10)
              printfQuda(
                "  mismatch dir %d parity %d site %zu element %d: loaded %g, raw %g (offset %zu), expected %g\n", dir,
                parity, sites[k], r, static_cast<double>(v[r]), static_cast<double>(base[pos]), pos, expect);
          }
        }
      }
  EXPECT_EQ(bad, 0u) << bad << " elements are not where expected";
}

/**
 * @brief Test a legacy (host interface) gauge order with a layout that is contiguous in links, checking the
 * location of every real in the raw memory.  These orders index the field in links.
 * @tparam Float Storage type (single or double)
 * @tparam Order The legacy order
 * @tparam gauge_order The QudaGaugeFieldOrder of the field
 * @tparam transposed Whether the order stores each link transposed
 * @param[in] name Name of the order, for reporting
 * @param[in] link_index Function returning the link index in memory given (parity, dir, x, volumeCB, exVolumeCB)
 */
template <typename Float, typename Order, QudaGaugeFieldOrder gauge_order, bool transposed, typename F>
static void test_legacy_gauge(const char *name, F link_index)
{
  constexpr int length = 18;
  lat_dim_t x = {xdim, ydim, zdim, tdim};
  GaugeFieldParam param(x, precision_of<Float>(), QUDA_RECONSTRUCT_NO, 0, QUDA_VECTOR_GEOMETRY, QUDA_GHOST_EXCHANGE_NO);
  param.location = QUDA_CPU_FIELD_LOCATION;
  param.order = gauge_order;
  param.setPrecision(precision_of<Float>(), true);
  param.link_type = QUDA_GENERAL_LINKS;
  param.t_boundary = QUDA_PERIODIC_T;
  param.siteSubset = QUDA_FULL_SITE_SUBSET;
  param.create = QUDA_REFERENCE_FIELD_CREATE;
  param.scale = 1.0;

  SparseMemory placeholder(1 << 20);
  param.gauge = placeholder.ptr;
  GaugeField U(param);
  const size_t volumeCB = U.VolumeCB();
  const size_t geometry = U.Geometry();
  const size_t exVolumeCB = (static_cast<size_t>(xdim) / 2 + 2) * (ydim + 2) * (zdim + 2) * (tdim + 2);
  const size_t reals
    = (gauge_order == QUDA_BQCD_GAUGE_ORDER ? 2 * geometry * exVolumeCB : 2 * geometry * volumeCB) * length;
  const size_t links = reals / length;
  printfQuda("%s gauge field: %.4g bytes, %.4g links, index_t is %zu bits\n", name,
             static_cast<double>(reals * sizeof(Float)), static_cast<double>(links), 8 * sizeof(index_t));
  if (links > std::numeric_limits<index_t>::max())
    GTEST_SKIP() << "Field cannot be addressed with this build's index_t";

  SparseMemory mem(reals * sizeof(Float));
  auto *base = static_cast<Float *>(mem.ptr);
  // QDP order uses a pointer per direction
  std::vector<Float *> dir_ptr(geometry);
  for (size_t d = 0; d < geometry; d++) dir_ptr[d] = base + d * (reals / geometry);
  // the QDP order takes the array of per-direction pointers in place of the base pointer
  Float *gauge_ptr = gauge_order == QUDA_QDP_GAUGE_ORDER ? reinterpret_cast<Float *>(dir_ptr.data()) : base;
  Order order(U, gauge_ptr, nullptr);

  auto sites = sample_sites(volumeCB);
  auto id = [&](size_t k, int dir, int parity) { return k + sites.size() * (dir + 4 * parity); };

  size_t bad = 0;
  for (int dir = 0; dir < static_cast<int>(geometry); dir++)
    for (int parity = 0; parity < 2; parity++)
      for (size_t k = 0; k < sites.size(); k++) {
        quda::complex<Float> v[9];
        for (int c = 0; c < 9; c++)
          v[c] = quda::complex<Float>(static_cast<Float>(value<Float>(id(k, dir, parity), 2 * c)),
                                      static_cast<Float>(value<Float>(id(k, dir, parity), 2 * c + 1)));
        order.save(v, sites[k], dir, parity);

        typename Order::complex w[9];
        order.load(w, sites[k], dir, parity);

        Float *link = (gauge_order == QUDA_QDP_GAUGE_ORDER ? dir_ptr[dir] : base)
          + link_index(parity, dir, sites[k], volumeCB, exVolumeCB, geometry) * length;
        for (int c = 0; c < 9; c++) {
          // logical element c = (i, j) lives at (j, i) in a transposed order
          const int raw = transposed ? (c % 3) * 3 + c / 3 : c;
          const double re = value<Float>(id(k, dir, parity), 2 * c);
          const double im = value<Float>(id(k, dir, parity), 2 * c + 1);
          if (static_cast<double>(w[c].real()) != re || static_cast<double>(w[c].imag()) != im
              || static_cast<double>(link[2 * raw]) != re || static_cast<double>(link[2 * raw + 1]) != im) {
            if (bad++ < 10)
              printfQuda(
                "  mismatch dir %d parity %d site %zu element %d: loaded (%g,%g), raw (%g,%g), expected (%g,%g)\n", dir,
                parity, sites[k], c, static_cast<double>(w[c].real()), static_cast<double>(w[c].imag()),
                static_cast<double>(link[2 * raw]), static_cast<double>(link[2 * raw + 1]), re, im);
          }
        }
      }
  EXPECT_EQ(bad, 0u) << bad << " elements are not where expected";
}

/**
 * @brief Test the ghost zone of a native gauge field, checking the location of every real in the raw ghost buffer.
 * The ghost zone is small compared to the bulk field, so this checks that the layout is unchanged rather than
 * the limits of index_t.
 * @tparam Float Storage type (single or double)
 */
template <typename Float> static void test_gauge_ghost()
{
  using Order = gauge::FloatNOrder<Float, 18, QUDA_RECONSTRUCT_NO>;
  constexpr int N = Order::N;
  constexpr int M = Order::M;
  constexpr int Nrem = Order::Nrem;
  constexpr int reconLen = Order::reconLen;

  lat_dim_t x = {xdim, ydim, zdim, tdim};
  GaugeFieldParam param(x, precision_of<Float>(), QUDA_RECONSTRUCT_NO, 0, QUDA_VECTOR_GEOMETRY, QUDA_GHOST_EXCHANGE_PAD);
  param.location = QUDA_CPU_FIELD_LOCATION;
  param.order = QUDA_NATIVE_GAUGE_ORDER;
  param.setPrecision(precision_of<Float>(), true);
  param.link_type = QUDA_GENERAL_LINKS;
  param.t_boundary = QUDA_PERIODIC_T;
  param.siteSubset = QUDA_FULL_SITE_SUBSET;
  param.nFace = 3;
  param.create = QUDA_REFERENCE_FIELD_CREATE;

  // creating the field with a padded ghost exchanges the ghost, which reads the bulk field, so first size the
  // bulk field (without a ghost exchange) and back it with (sparse) memory of that size
  param.ghostExchange = QUDA_GHOST_EXCHANGE_NO;
  SparseMemory probe_mem(1 << 20);
  param.gauge = probe_mem.ptr;
  const size_t bytes = GaugeField(param).Bytes();
  param.ghostExchange = QUDA_GHOST_EXCHANGE_PAD;
  SparseMemory placeholder(2 * bytes + (1 << 20));
  param.gauge = placeholder.ptr;
  GaugeField U(param);

  std::vector<std::unique_ptr<SparseMemory>> ghost_mem;
  Float *ghost[4];
  size_t faceCB[4];
  for (int d = 0; d < 4; d++) {
    faceCB[d] = static_cast<size_t>(U.SurfaceCB(d)) * U.Nface();
    ghost_mem.emplace_back(new SparseMemory(2 * faceCB[d] * reconLen * sizeof(Float)));
    ghost[d] = static_cast<Float *>(ghost_mem.back()->ptr);
  }
  Order order(U, static_cast<Float *>(placeholder.ptr), ghost);

  size_t bad = 0;
  for (int dim = 0; dim < 4; dim++) {
    auto sites = sample_sites(faceCB[dim]);
    for (int parity = 0; parity < 2; parity++)
      for (size_t k = 0; k < sites.size(); k++) {
        array<native_store_t<Float>, reconLen> v;
        for (int r = 0; r < reconLen; r++)
          v[r] = static_cast<native_store_t<Float>>(value<Float>(k + sites.size() * (dim + 4 * parity), r));
        order.raw_save_ghost(v, sites[k], dim, parity);

        array<native_store_t<Float>, reconLen> w;
        order.raw_load_ghost(w, sites[k], dim, parity);
        for (int r = 0; r < reconLen; r++) {
          size_t pos;
          if (r < M * N) {
            pos = ((static_cast<size_t>(r / N) * 2 + parity) * faceCB[dim] + sites[k]) * N + r % N;
          } else {
            pos = 2 * faceCB[dim] * M * N + (parity * faceCB[dim] + sites[k]) * Nrem + (r - M * N);
          }
          const double expect = value<Float>(k + sites.size() * (dim + 4 * parity), r);
          if (static_cast<double>(w[r]) != expect || static_cast<double>(ghost[dim][pos]) != expect) {
            if (bad++ < 10)
              printfQuda("  mismatch dim %d parity %d site %zu element %d: loaded %g, raw %g, expected %g\n", dim,
                         parity, sites[k], r, static_cast<double>(w[r]), static_cast<double>(ghost[dim][pos]), expect);
          }
        }
      }
  }
  EXPECT_EQ(bad, 0u) << bad << " elements are not where expected";
}

/**
 * @brief Test a color-spinor field
 * @tparam Float Storage type
 * @tparam nSpin Number of spin components
 * @param[in] five_d Whether to make a 5D field with extent Lsdim
 * @param[in] parity_field Whether to make a single-parity field (which is how the solvers see even-odd preconditioned
 * fields)
 */
template <typename Float, int nSpin> static void test_colorspinor(bool five_d, bool parity_field)
{
  constexpr int nColor = 3;
  using Order = colorspinor::FloatNOrder<Float, nSpin, nColor>;
  constexpr int length = Order::length;
  constexpr bool fixed = isFixed<Float>::value;
  // the half-precision staggered field uses a dedicated layout: 16-byte vectors with the norm packed in
  constexpr bool packed = std::is_same_v<Float, short> && nSpin == 1;

  ColorSpinorParam param;
  param.nColor = nColor;
  param.nSpin = nSpin;
  param.nDim = five_d ? 5 : 4;
  for (int d = 0; d < 4; d++) param.x[d] = (d == 0 ? xdim : d == 1 ? ydim : d == 2 ? zdim : tdim);
  if (five_d) param.x[4] = Lsdim;
  param.pc_type = five_d ? QUDA_5D_PC : QUDA_4D_PC;
  param.siteSubset = parity_field ? QUDA_PARITY_SITE_SUBSET : QUDA_FULL_SITE_SUBSET;
  if (parity_field) param.x[0] /= 2; // single-parity dimensions
  param.siteOrder = QUDA_EVEN_ODD_SITE_ORDER;
  param.setPrecision(precision_of<Float>(), precision_of<Float>(), true);
  param.location = QUDA_CPU_FIELD_LOCATION;
  param.gammaBasis = nSpin == 4 ? QUDA_UKQCD_GAMMA_BASIS : QUDA_DEGRAND_ROSSI_GAMMA_BASIS;
  param.create = QUDA_REFERENCE_FIELD_CREATE;
  param.fieldOrder = QUDA_NATIVE_FIELD_ORDER;

  SparseMemory placeholder(1 << 20);
  param.v = placeholder.ptr;
  const size_t bytes = ColorSpinorField(param).Bytes();
  char name[128];
  snprintf(name, sizeof(name), "%s%s %s color-spinor field", five_d ? "5D " : "", parity_field ? "parity" : "full",
           nSpin == 4 ? "Wilson" : "staggered");
  describe(name, bytes, bytes / sizeof(Float));
  size_t vector_bytes = sizeof(Float);
  if constexpr (packed)
    vector_bytes = 16;
  else
    vector_bytes = sizeof(Float) * Order::N;
  if (!addressable(bytes, vector_bytes, packed ? 16 : sizeof(Float), fixed))
    GTEST_SKIP() << "Field cannot be addressed with this build's index_t";

  SparseMemory mem(bytes);
  param.v = mem.ptr;
  ColorSpinorField a(param);
  Order order(a);
  auto *base = static_cast<Float *>(mem.ptr);
  const size_t offset = bytes / (2 * sizeof(Float)); // scalars per parity
  const size_t volumeCB = a.VolumeCB();
  const int nparity = parity_field ? 1 : 2;

  auto sites = sample_sites(volumeCB);
  auto id = [&](size_t k, int parity) { return k + sites.size() * parity; };

  for (int parity = 0; parity < nparity; parity++)
    for (size_t k = 0; k < sites.size(); k++) {
      typename Order::complex v[length / 2];
      for (int r = 0; r < length / 2; r++)
        v[r] = typename Order::complex(value<Float>(id(k, parity), 2 * r), value<Float>(id(k, parity), 2 * r + 1));
      order.save(v, sites[k], parity);
    }

  size_t bad = 0;
  for (int parity = 0; parity < nparity; parity++)
    for (size_t k = 0; k < sites.size(); k++) {
      typename Order::complex v[length / 2];
      order.load(v, sites[k], parity);
      double max_abs = 0.0;
      for (int r = 0; r < length; r++) max_abs = std::max(max_abs, std::abs(value<Float>(id(k, parity), r)));

      for (int r = 0; r < length; r++) {
        const double expect = value<Float>(id(k, parity), r);
        const double loaded = (r % 2 == 0) ? static_cast<double>(v[r / 2].real()) : static_cast<double>(v[r / 2].imag());
        if constexpr (fixed) {
          // the elements are scaled by the site maximum, so allow for one quantum of the fixed-point format
          const double quantum = max_abs / fixedMaxValue<Float>::value;
          if (std::abs(loaded - expect) > 1.001 * quantum) {
            if (bad++ < 10)
              printfQuda("  mismatch parity %d site %zu element %d: loaded %g, expected %g\n", parity, sites[k], r,
                         loaded, expect);
          }
        } else {
          constexpr int N = Order::N;
          constexpr int M = Order::M;
          constexpr int Nrem = Order::Nrem;
          size_t pos;
          if (r < M * N) {
            const size_t i = r / N, j = r % N;
            pos = parity * offset + (volumeCB * i + sites[k]) * N + j;
          } else {
            pos = parity * offset + volumeCB * M * N + sites[k] * Nrem + (r - M * N);
          }
          if (loaded != expect || static_cast<double>(base[pos]) != expect) {
            if (bad++ < 10)
              printfQuda("  mismatch parity %d site %zu element %d: loaded %g, raw %g (offset %zu), expected %g\n",
                         parity, sites[k], r, loaded, static_cast<double>(base[pos]), pos, expect);
          }
        }
      }

      if constexpr (fixed) {
        // the norm of the site must be where we expect it
        float nrm;
        if constexpr (packed) {
          // the norm sits in the last two shorts of the 16-byte vector of the site
          const size_t byte = (parity * (bytes / 32) + sites[k]) * 16 + 12;
          memcpy(&nrm, static_cast<char *>(mem.ptr) + byte, sizeof(float));
        } else {
          // the norms of each parity follow its elements
          const size_t byte = (parity * offset + volumeCB * length) * sizeof(Float) + sites[k] * sizeof(float);
          memcpy(&nrm, static_cast<char *>(mem.ptr) + byte, sizeof(float));
        }
        const double expect = max_abs / fixedMaxValue<Float>::value;
        if (std::abs(nrm - expect) > 1e-5 * expect) {
          if (bad++ < 10)
            printfQuda("  norm mismatch parity %d site %zu: raw %g, expected %g\n", parity, sites[k],
                       static_cast<double>(nrm), expect);
        }
      }
    }
  EXPECT_EQ(bad, 0u) << bad << " elements are not where expected";
}

/** A clover field for which we can set the fixed-point scale, which a reference field does not have */
struct ScaledCloverField : CloverField {
  using CloverField::CloverField;
  void set_max_element(real_t m) { max = {m, m}; }
};

template <typename Float> static void test_clover()
{
  constexpr bool reconstruct = false;
  using Order = clover::FloatNOrder<Float, 72, false, reconstruct>;
  using real = typename Order::real;
  constexpr int compressed_block = Order::compressed_block;

  CloverFieldParam param;
  param.nDim = 4;
  param.x = {xdim, ydim, zdim, tdim};
  param.pad = 0;
  param.siteSubset = QUDA_FULL_SITE_SUBSET;
  param.reconstruct = reconstruct;
  param.inverse = false;
  param.setPrecision(precision_of<Float>(), true);
  param.location = QUDA_CPU_FIELD_LOCATION;
  param.create = QUDA_REFERENCE_FIELD_CREATE;
  param.twist_flavor = QUDA_TWIST_NO;
  param.csw = 1.0;
  param.coeff = 1.0;

  SparseMemory placeholder(1 << 20);
  param.clover = placeholder.ptr;
  const size_t bytes = CloverField(param).Bytes();
  describe("clover field", bytes, bytes / sizeof(Float));
  if (!addressable(bytes, sizeof(Float) * (Order::Nrem > 0 ? Order::Nrem : Order::N), sizeof(Float) * Order::N))
    GTEST_SKIP() << "Field cannot be addressed with this build's index_t";

  SparseMemory mem(bytes);
  param.clover = mem.ptr;
  ScaledCloverField c(param);
  // for fixed point the accessor scales by max / (2 * fixedMax): choose the maximum so that this is one, in which
  // case the (integer-valued) elements are stored and loaded unchanged
  if constexpr (isFixed<Float>::value) c.set_max_element(2 * fixedMaxValue<Float>::value);
  Order order(c, false);
  const size_t volumeCB = c.VolumeCB();

  auto sites = sample_sites(volumeCB);
  for (int parity = 0; parity < 2; parity++)
    for (int chirality = 0; chirality < 2; chirality++)
      for (size_t k = 0; k < sites.size(); k++) {
        real v[compressed_block];
        for (int r = 0; r < compressed_block; r++)
          v[r] = static_cast<real>(value<Float>(k + sites.size() * (chirality + 2 * parity), r));
        order.raw_save(v, sites[k], parity, chirality);
      }

  size_t bad = 0;
  for (int parity = 0; parity < 2; parity++)
    for (int chirality = 0; chirality < 2; chirality++)
      for (size_t k = 0; k < sites.size(); k++) {
        real v[compressed_block];
        order.raw_load(v, sites[k], parity, chirality);
        for (int r = 0; r < compressed_block; r++) {
          const double expect = value<Float>(k + sites.size() * (chirality + 2 * parity), r);
          if (static_cast<double>(v[r]) != expect) {
            if (bad++ < 10)
              printfQuda("  mismatch parity %d chirality %d site %zu element %d: loaded %g, expected %g\n", parity,
                         chirality, sites[k], r, static_cast<double>(v[r]), expect);
          }
        }
      }
  EXPECT_EQ(bad, 0u) << bad << " elements were overwritten or misplaced";
}

// The tests are typed over (storage type, configuration) pairs: the cross product of the precisions with the
// configurations being tested, so that each combination is its own named test.  The lists are built with our own
// variadic list type since testing::Types has a fixed maximum number of (defaulted) parameters.
template <typename... Ts> struct types {
};

template <typename... Ts> using gtest_types = testing::Types<Ts...>;

/** The row of pairs (P, C) for a single precision P */
template <typename P, typename... Cs> using precision_row = types<std::pair<P, Cs>...>;

template <typename... Rows> struct concat;
template <typename... As> struct concat<types<As...>> {
  using type = types<As...>;
};
template <typename... As, typename... Bs, typename... Rest>
struct concat<types<As...>, types<Bs...>, Rest...> : concat<types<As..., Bs...>, Rest...> {
};

template <typename List> struct to_gtest;
template <typename... Ts> struct to_gtest<types<Ts...>> {
  using type = gtest_types<Ts...>;
};

/** The gtest type list of all pairs (P, C) from a list of precisions and a list of configurations */
template <typename Precisions, typename Configs> struct cross_product;
template <typename... Ps, typename... Cs> struct cross_product<types<Ps...>, types<Cs...>> {
  using type = typename to_gtest<typename concat<precision_row<Ps, Cs...>...>::type>::type;
};

using AllPrecisions = types<double, float, short, int8_t>;
using FloatingPrecisions = types<double, float>;

/** Name of a (precision, configuration) test */
struct TestName {
  template <typename T> static std::string GetName(int)
  {
    return std::string(get_prec_str(precision_of<typename T::first_type>())) + "_" + T::second_type::name();
  }
};

// Native gauge field: one typed test per reconstruct type
template <QudaReconstructType R> struct recon_t {
  static constexpr QudaReconstructType value = R;
  static std::string name() { return std::string("recon") + get_recon_str(R); }
};

using Recons = types<recon_t<QUDA_RECONSTRUCT_NO>, recon_t<QUDA_RECONSTRUCT_12>, recon_t<QUDA_RECONSTRUCT_13>,
                     recon_t<QUDA_RECONSTRUCT_9>>;

template <typename T> struct NativeIndexingGauge : testing::Test {
};
using NativeIndexingGaugeTypes = cross_product<AllPrecisions, Recons>::type;
TYPED_TEST_SUITE(NativeIndexingGauge, NativeIndexingGaugeTypes, TestName);

TYPED_TEST(NativeIndexingGauge, native) { test_gauge<typename TypeParam::first_type, TypeParam::second_type::value>(); }

// Legacy (host interface) gauge orders: the traits give the order, whether it is transposed, and the link index
struct MILCLegacy {
  template <typename Float> using order = gauge::MILCOrder<Float, 18>;
  static constexpr QudaGaugeFieldOrder gauge_order = QUDA_MILC_GAUGE_ORDER;
  static constexpr bool transposed = false;
  static std::string name() { return "MILC"; }
  static size_t link_index(size_t p, size_t d, size_t x, size_t v, size_t, size_t g) { return (p * v + x) * g + d; }
};

struct QDPLegacy {
  template <typename Float> using order = gauge::QDPOrder<Float, 18>;
  static constexpr QudaGaugeFieldOrder gauge_order = QUDA_QDP_GAUGE_ORDER;
  static constexpr bool transposed = false;
  static std::string name() { return "QDP"; }
  static size_t link_index(size_t p, size_t, size_t x, size_t v, size_t, size_t) { return p * v + x; }
};

struct TIFRLegacy {
  template <typename Float> using order = gauge::TIFROrder<Float, 18>;
  static constexpr QudaGaugeFieldOrder gauge_order = QUDA_TIFR_GAUGE_ORDER;
  static constexpr bool transposed = true;
  static std::string name() { return "TIFR"; }
  static size_t link_index(size_t p, size_t d, size_t x, size_t v, size_t, size_t) { return (d * 2 + p) * v + x; }
};

struct BQCDLegacy {
  template <typename Float> using order = gauge::BQCDOrder<Float, 18>;
  static constexpr QudaGaugeFieldOrder gauge_order = QUDA_BQCD_GAUGE_ORDER;
  static constexpr bool transposed = true;
  static std::string name() { return "BQCD"; }
  static size_t link_index(size_t p, size_t d, size_t x, size_t, size_t ev, size_t) { return (d * 2 + p) * ev + x; }
};

using LegacyOrders = types<MILCLegacy, QDPLegacy, TIFRLegacy, BQCDLegacy>;

// the legacy orders are only tested in single and double precision
template <typename T> struct NativeIndexingLegacyGauge : testing::Test {
};
using NativeIndexingLegacyGaugeTypes = cross_product<FloatingPrecisions, LegacyOrders>::type;
TYPED_TEST_SUITE(NativeIndexingLegacyGauge, NativeIndexingLegacyGaugeTypes, TestName);

TYPED_TEST(NativeIndexingLegacyGauge, legacy)
{
  using Float = typename TypeParam::first_type;
  using Config = typename TypeParam::second_type;
  test_legacy_gauge<Float, typename Config::template order<Float>, Config::gauge_order, Config::transposed>(
    Config::name().c_str(), Config::link_index);
}

// Gauge ghost zone and clover: no configuration
struct NoConfig {
  static std::string name() { return "native"; }
};

template <typename T> struct NativeIndexingGaugeGhost : testing::Test {
};
using NativeIndexingGaugeGhostTypes = cross_product<FloatingPrecisions, types<NoConfig>>::type;
TYPED_TEST_SUITE(NativeIndexingGaugeGhost, NativeIndexingGaugeGhostTypes, TestName);

TYPED_TEST(NativeIndexingGaugeGhost, ghost) { test_gauge_ghost<typename TypeParam::first_type>(); }

template <typename T> struct NativeIndexingClover : testing::Test {
};
using NativeIndexingCloverTypes = cross_product<AllPrecisions, types<NoConfig>>::type;
TYPED_TEST_SUITE(NativeIndexingClover, NativeIndexingCloverTypes, TestName);

TYPED_TEST(NativeIndexingClover, clover) { test_clover<typename TypeParam::first_type>(); }

// Color-spinor fields: one typed test per (number of spins, 5-d or 4-d, full or single parity)
template <int nSpin_, bool five_d_, bool parity_field_> struct colorspinor_t {
  static constexpr int nSpin = nSpin_;
  static constexpr bool five_d = five_d_;
  static constexpr bool parity_field = parity_field_;
  static std::string name()
  {
    return std::string(nSpin == 4 ? "wilson" : "staggered") + (five_d ? "_5d" : "") + (parity_field ? "_parity" : "");
  }
};

using ColorSpinors = types<colorspinor_t<4, false, false>, colorspinor_t<4, false, true>, colorspinor_t<4, true, false>,
                           colorspinor_t<4, true, true>, colorspinor_t<1, false, false>, colorspinor_t<1, false, true>>;

template <typename T> struct NativeIndexingColorSpinor : testing::Test {
};
using NativeIndexingColorSpinorTypes = cross_product<AllPrecisions, ColorSpinors>::type;
TYPED_TEST_SUITE(NativeIndexingColorSpinor, NativeIndexingColorSpinorTypes, TestName);

TYPED_TEST(NativeIndexingColorSpinor, colorspinor)
{
  using Config = typename TypeParam::second_type;
  test_colorspinor<typename TypeParam::first_type, Config::nSpin>(Config::five_d, Config::parity_field);
}

int main(int argc, char **argv)
{
  ::testing::InitGoogleTest(&argc, argv);

  // default to a small lattice
  xdim = 4;
  ydim = 6;
  zdim = 8;
  tdim = 10;

  auto app = make_app();
  app->add_option("--radius", radius_opt, "Gauge field extension radius in each dimension (default 0 2 2 2)")->expected(4);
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
