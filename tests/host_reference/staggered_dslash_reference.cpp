#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <memory>
#include <vector>

#include <gauge_field.h>
#include <color_spinor_field.h>
#include <blas_quda.h>

#include "instantiate_host.hpp"
#include "host_utils.h"
#include "index_utils.hpp"
#include "util_quda.h"
#include "staggered_dslash_reference.h"
#include "dslash_reference.h"
//#include "command_line_params.h"
//#include "misc.h"

/**
 * @brief Perform a staggered Dslash operation on a spinor field
 * @tparam real The data type of the fields (e.g., float or double)
 * @param[out] res The result spinor field
 * @param[in] fatlink The fat gauge links
 * @param[in] longlink The long gauge links (only used for ASQTAD Dslash)
 * @param[in] ghostFatlink The ghost fat gauge links (only used in multi-GPU mode)
 * @param[in] ghostLonglink The ghost long gauge links (only used in multi-GPU mode and for ASQTAD Dslash)
 * @param[in] spinorField The input spinor field
 * @param[in] fwd_nbr_spinor The forward neighbor spinor fields (only used in multi-GPU mode)
 * @param[in] back_nbr_spinor The backward neighbor spinor fields (only used in multi-GPU mode)
 * @param[in] oddBit The odd/even bit for the site index
 * @param[in] daggerBit Perform the ordinary dslash (0) or Hermitian conjugate (1)
 * @param[in] dslash_type The type of Dslash operation
 * @param[in] laplace3D Whether we applying the 3-d laplace operator
 * (in the case of dslash_type being QUDA_LAPLACE_DSLASH)
 */
template <typename real> struct StaggeredDslashReference {
  void operator()(ColorSpinorField &res_, const GaugeField &fatlink_, const GaugeField &longlink_,
                  const ColorSpinorField &spinorField_, int oddBit, int daggerBit, QudaDslashType dslash_type,
                  int laplace3D)
  {
    if (laplace3D < 4 && dslash_type != QUDA_LAPLACE_DSLASH)
      errorQuda("laplace3D = %d only supported for Laplace dslash (%d requested)", laplace3D, dslash_type);

    const auto res = res_.data<real *>();
    const auto fatlinkArray = fatlink_.data_array<const real *>();
    const auto fatlink = fatlinkArray.data;
    const auto longlinkArray = longlink_.data_array<const real *>();
    const auto longlink = longlinkArray.data;
    const auto ghostFatlink = typed_ptr_array<const real *>(fatlink_.Ghost());
    const auto ghostLonglink = typed_ptr_array<const real *>(longlink_.Ghost());
    const auto spinorField = spinorField_.data<const real *>();
    const auto fwd_nbr_spinor = typed_ptr_array<const real *>(spinorField_.fwdGhostFaceBuffer);
    const auto back_nbr_spinor = typed_ptr_array<const real *>(spinorField_.backGhostFaceBuffer);

#pragma omp parallel for
    for (auto i = 0lu; i < Vh * stag_spinor_site_size; i++) res[i] = 0.0;

    const real *fatlinkEven[4], *fatlinkOdd[4];
    const real *longlinkEven[4], *longlinkOdd[4];

    const real *ghostFatlinkEven[4] = {nullptr, nullptr, nullptr, nullptr};
    const real *ghostFatlinkOdd[4] = {nullptr, nullptr, nullptr, nullptr};
    const real *ghostLonglinkEven[4] = {nullptr, nullptr, nullptr, nullptr};
    const real *ghostLonglinkOdd[4] = {nullptr, nullptr, nullptr, nullptr};

    for (int dir = 0; dir < 4; dir++) {
      fatlinkEven[dir] = fatlink[dir];
      fatlinkOdd[dir] = fatlink[dir] + Vh * gauge_site_size;
      longlinkEven[dir] = longlink[dir];
      longlinkOdd[dir] = longlink[dir] + Vh * gauge_site_size;

      if (is_multi_gpu()) {
        ghostFatlinkEven[dir] = ghostFatlink[dir];
        ghostFatlinkOdd[dir] = ghostFatlink[dir] + (faceVolume[dir] / 2) * gauge_site_size;
        ghostLonglinkEven[dir] = ghostLonglink[dir];
        ghostLonglinkOdd[dir] = ghostLonglink[dir] + 3 * (faceVolume[dir] / 2) * gauge_site_size;
      }
    }

#pragma omp parallel for
    for (int sid = 0; sid < Vh; sid++) {
      int offset = stag_spinor_site_size * sid;

      for (int dir = 0; dir < 8; dir++) {
        if (laplace3D == dir / 2) continue; // skip dimensions if needed
        const int nFace = dslash_type == QUDA_ASQTAD_DSLASH ? 3 : 1;
        const real *fatlnk
          = gaugeLink(sid, dir, oddBit, fatlinkEven, fatlinkOdd, ghostFatlinkEven, ghostFatlinkOdd, 1, 1);
        const real *longlnk = dslash_type == QUDA_ASQTAD_DSLASH ?
          gaugeLink(sid, dir, oddBit, longlinkEven, longlinkOdd, ghostLonglinkEven, ghostLonglinkOdd, 3, 3) :
          nullptr;
        const real *first_neighbor_spinor = spinorNeighbor(sid, dir, oddBit, spinorField, fwd_nbr_spinor.data(),
                                                           back_nbr_spinor.data(), 1, nFace, stag_spinor_site_size);
        const real *third_neighbor_spinor = dslash_type == QUDA_ASQTAD_DSLASH ?
          spinorNeighbor(sid, dir, oddBit, spinorField, fwd_nbr_spinor.data(), back_nbr_spinor.data(), 3, nFace,
                         stag_spinor_site_size) :
          nullptr;

        real gaugedSpinor[stag_spinor_site_size];

        if (dir % 2 == 0) {
          su3Mul(gaugedSpinor, fatlnk, first_neighbor_spinor);
          sum(&res[offset], &res[offset], gaugedSpinor, stag_spinor_site_size);

          if (dslash_type == QUDA_ASQTAD_DSLASH) {
            su3Mul(gaugedSpinor, longlnk, third_neighbor_spinor);
            sum(&res[offset], &res[offset], gaugedSpinor, stag_spinor_site_size);
          }
        } else {
          su3Tmul(gaugedSpinor, fatlnk, first_neighbor_spinor);
          if (dslash_type == QUDA_LAPLACE_DSLASH) {
            sum(&res[offset], &res[offset], gaugedSpinor, stag_spinor_site_size);
          } else {
            sub(&res[offset], &res[offset], gaugedSpinor, stag_spinor_site_size);
          }

          if (dslash_type == QUDA_ASQTAD_DSLASH) {
            su3Tmul(gaugedSpinor, longlnk, third_neighbor_spinor);
            sub(&res[offset], &res[offset], gaugedSpinor, stag_spinor_site_size);
          }
        }
      } // forward/backward in all four directions

      if (daggerBit) negx(&res[offset], stag_spinor_site_size);
    } // 4-d volume
  }
};

void stag_dslash(ColorSpinorField &out, const GaugeField &fat_link, const GaugeField &long_link,
                 const ColorSpinorField &in, int oddBit, int daggerBit, QudaDslashType dslash_type, int laplace3D)
{
  // assert sPrecision and gPrecision must be the same
  if (in.Precision() != fat_link.Precision()) {
    errorQuda("The spinor precision and gauge precision are not the same");
  }

  // assert we have single-parity spinors
  if (out.SiteSubset() != QUDA_PARITY_SITE_SUBSET || in.SiteSubset() != QUDA_PARITY_SITE_SUBSET)
    errorQuda("Unexpected site subsets for stag_dslash, out %d in %d", out.SiteSubset(), in.SiteSubset());

  QudaParity otherparity = QUDA_INVALID_PARITY;
  if (oddBit == QUDA_EVEN_PARITY) {
    otherparity = QUDA_ODD_PARITY;
  } else if (oddBit == QUDA_ODD_PARITY) {
    otherparity = QUDA_EVEN_PARITY;
  } else {
    errorQuda("ERROR: full parity not supported");
  }
  const int nFace = dslash_type == QUDA_ASQTAD_DSLASH ? 3 : 1;

  in.exchangeGhost(otherparity, nFace, daggerBit);

  instantiate_host<StaggeredDslashReference>(in.Precision(), out, fat_link, long_link, in, oddBit, daggerBit,
                                             dslash_type, laplace3D);
}

void stag_mat(ColorSpinorField &out, const GaugeField &fat_link, const GaugeField &long_link,
              const ColorSpinorField &in, double mass, int daggerBit, QudaDslashType dslash_type, int laplace3D)
{
  checkPrecision(in, fat_link);

  // assert we have full-parity spinors
  if (out.SiteSubset() != QUDA_FULL_SITE_SUBSET || in.SiteSubset() != QUDA_FULL_SITE_SUBSET)
    errorQuda("Unexpected site subsets for stag_mat, out %d in %d", out.SiteSubset(), in.SiteSubset());

  // In QUDA, the full staggered operator has the sign convention
  // {{m, -D_eo},{-D_oe,m}}, while the CPU verify function does not
  // have the minus sign. Inverting the expected dagger convention
  // solves this discrepancy.
  stag_dslash(out.Even(), fat_link, long_link, in.Odd(), QUDA_EVEN_PARITY, 1 - daggerBit, dslash_type, laplace3D);
  stag_dslash(out.Odd(), fat_link, long_link, in.Even(), QUDA_ODD_PARITY, 1 - daggerBit, dslash_type, laplace3D);

  if (dslash_type == QUDA_LAPLACE_DSLASH) {
    int dimension = laplace3D < 4 ? 3 : 4;
    double kappa = 1.0 / (2 * dimension + mass);
    xpay(in.data(), kappa, out.data(), out.Length(), out.Precision());
  } else {
    axpy(2 * mass, in.data(), out.data(), out.Length(), out.Precision());
  }
}

void stag_matdag_mat(ColorSpinorField &out, const GaugeField &fat_link, const GaugeField &long_link,
                     const ColorSpinorField &in, double mass, int daggerBit, QudaDslashType dslash_type, int laplace3D)
{
  checkPrecision(in, fat_link);

  // assert we have full-parity spinors
  if (out.SiteSubset() != QUDA_FULL_SITE_SUBSET || in.SiteSubset() != QUDA_FULL_SITE_SUBSET)
    errorQuda("Unexpected site subsets for stag_matdagmat, out %d in %d", out.SiteSubset(), in.SiteSubset());

  // Create temporary spinors
  quda::ColorSpinorParam csParam(in);
  quda::ColorSpinorField tmp(csParam);

  // Apply mat in sequence
  stag_mat(tmp, fat_link, long_link, in, mass, daggerBit, dslash_type, laplace3D);
  stag_mat(out, fat_link, long_link, tmp, mass, 1 - daggerBit, dslash_type, laplace3D);
}

void stag_matpc(ColorSpinorField &out, const GaugeField &fat_link, const GaugeField &long_link,
                const ColorSpinorField &in, double mass, int, QudaParity parity, QudaDslashType dslash_type,
                int laplace3D)
{
  if (laplace3D < 4) errorQuda("Cannot use 3-d operator with e/o preconditioning");
  checkPrecision(in, fat_link);

  // assert we have single-parity spinors
  if (out.SiteSubset() != QUDA_PARITY_SITE_SUBSET || in.SiteSubset() != QUDA_PARITY_SITE_SUBSET)
    errorQuda("Unexpected site subsets for stag_matpc, out %d in %d", out.SiteSubset(), in.SiteSubset());

  QudaParity otherparity = QUDA_INVALID_PARITY;
  if (parity == QUDA_EVEN_PARITY) {
    otherparity = QUDA_ODD_PARITY;
  } else if (parity == QUDA_ODD_PARITY) {
    otherparity = QUDA_EVEN_PARITY;
  } else {
    errorQuda("full parity not supported in function");
  }

  // Create temporary spinors
  quda::ColorSpinorParam csParam(in);
  quda::ColorSpinorField tmp(csParam);

  // dagger bit does not matter
  stag_dslash(tmp, fat_link, long_link, in, otherparity, 0, dslash_type, laplace3D);
  stag_dslash(out, fat_link, long_link, tmp, parity, 0, dslash_type, laplace3D);

  double msq_x4 = mass * mass * 4;
  if (in.Precision() == QUDA_DOUBLE_PRECISION) {
    axmy(static_cast<double *>(in.data()), msq_x4, static_cast<double *>(out.data()), Vh * stag_spinor_site_size);
  } else {
    axmy(static_cast<float *>(in.data()), static_cast<float>(msq_x4), static_cast<float *>(out.data()),
         Vh * stag_spinor_site_size);
  }
}

/**
 * @brief Rank-local staggered operator on the host. The local lattice is embedded in the lattice of the extended
 * gauge fields, padded by R[d] sites in each partitioned dimension, with the input zero outside the local lattice.
 * With n_hop = 1 this computes out = a in - d_sign D in, and with n_hop = 2 out = a in - d_sign D D in, which keeps
 * the out-and-back paths through the padded sites. Hops wrap periodically in the dimensions that are not
 * partitioned.
 * @tparam real The data type of the fields (e.g., float or double)
 */
template <typename real> struct StaggeredLocalReference {
  /**
   * @param[out] out_ Result, on parity parity for a single-parity field
   * @param[in] fat_ext Extended fat links, or the gauge links for the naive operator
   * @param[in] long_ext Extended long links, ignored for the naive operator
   * @param[in] in_ Input, on parity parity for a single-parity field
   * @param[in] a Coefficient of the identity term
   * @param[in] d_sign Sign of the D term, -1 for the daggered one-hop operator and 1 otherwise
   * @param[in] n_hop Number of applications of D
   * @param[in] parity Parity of single-parity fields
   * @param[in] dslash_type Dslash type
   */
  void operator()(ColorSpinorField &out_, const GaugeField &fat_ext, const GaugeField &long_ext,
                  const ColorSpinorField &in_, double a, double d_sign, int n_hop, int parity, QudaDslashType dslash_type)
  {
    const bool improved = dslash_type == QUDA_ASQTAD_DSLASH;
    const bool full = in_.SiteSubset() == QUDA_FULL_SITE_SUBSET;
    constexpr int site = stag_spinor_site_size;

    int R[4], W[4];
    int R_sum = 0;
    long V_pad = 1;
    for (int d = 0; d < 4; d++) {
      R[d] = fat_ext.R()[d];
      W[d] = Z[d] + 2 * R[d];
      R_sum += R[d];
      V_pad *= W[d];
    }

    const auto fat_array = fat_ext.data_array<const real *>();
    const auto long_array = long_ext.data_array<const real *>();

    auto index = [&](const int y[4]) { return ((y[3] * W[2] + y[2]) * W[1] + y[1]) * W[0] + y[0]; };
    auto coords = [&](long idx, int y[4]) {
      for (int d = 0; d < 4; d++) {
        y[d] = idx % W[d];
        idx /= W[d];
      }
    };
    // number of partitioned dimensions in which the padded site lies outside the local lattice
    auto depth = [&](const int y[4]) {
      int n = 0;
      for (int d = 0; d < 4; d++) n += (y[d] < R[d] || y[d] >= R[d] + Z[d]);
      return n;
    };
    // extended fields label sites by the parity of their local coordinates
    auto link = [&](const real *const *U, int mu, const int y[4]) {
      const int y_parity = (y[0] + y[1] + y[2] + y[3] + R_sum) & 1;
      return U[mu] + (y_parity * (V_pad / 2) + index(y) / 2) * gauge_site_size;
    };
    auto shift = [&](const int y[4], int mu, int n, int z[4]) {
      for (int d = 0; d < 4; d++) z[d] = y[d];
      z[mu] += n;
      if (R[mu] == 0) {
        z[mu] = (z[mu] + W[mu]) % W[mu];
        return true;
      }
      return z[mu] >= 0 && z[mu] < W[mu];
    };

    // dst = D src on the padded sites of depth at most target_depth, reading src at depth at most source_depth
    auto apply = [&](std::vector<real> &dst, const std::vector<real> &src, int target_depth, int source_depth) {
#pragma omp parallel for
      for (long idx = 0; idx < V_pad; idx++) {
        int y[4], z[4];
        coords(idx, y);
        real *acc = &dst[idx * site];
        for (int c = 0; c < site; c++) acc[c] = 0.0;
        if (depth(y) > target_depth) continue;

        real tmp[site];
        for (int mu = 0; mu < 4; mu++) {
          for (int hop : {1, 3}) {
            if (hop == 3 && !improved) continue;
            const auto U = hop == 1 ? fat_array.data : long_array.data;
            if (shift(y, mu, +hop, z) && depth(z) <= source_depth) {
              su3Mul(tmp, link(U, mu, y), &src[index(z) * site]);
              sum(acc, acc, tmp, site);
            }
            if (shift(y, mu, -hop, z) && depth(z) <= source_depth) {
              su3Tmul(tmp, link(U, mu, z), &src[index(z) * site]);
              sub(acc, acc, tmp, site);
            }
          }
        }
      }
    };

    // local site and its offset in a host field
    auto local_site = [&](int x_lex, int x[4]) {
      int rem = x_lex;
      for (int d = 0; d < 4; d++) {
        x[d] = rem % Z[d];
        rem /= Z[d];
      }
      const int x_parity = (x[0] + x[1] + x[2] + x[3]) & 1;
      if (!full && x_parity != parity) return -1;
      return (full ? x_parity * Vh : 0) + x_lex / 2;
    };

    const auto in = in_.data<const real *>();
    const auto out = out_.data<real *>();

    std::vector<real> psi(V_pad * site, 0.0);
#pragma omp parallel for
    for (int x_lex = 0; x_lex < V; x_lex++) {
      int x[4], y[4];
      const int offset = local_site(x_lex, x);
      if (offset < 0) continue;
      for (int d = 0; d < 4; d++) y[d] = x[d] + R[d];
      for (int c = 0; c < site; c++) psi[index(y) * site + c] = in[offset * site + c];
    }

    std::vector<real> Dpsi(V_pad * site);
    if (n_hop == 1) {
      apply(Dpsi, psi, 0, 0);
    } else if (n_hop == 2) {
      std::vector<real> tmp(V_pad * site);
      apply(tmp, psi, 1, 0);
      apply(Dpsi, tmp, 0, 1);
    } else {
      errorQuda("Unsupported number of hops %d", n_hop);
    }

#pragma omp parallel for
    for (int x_lex = 0; x_lex < V; x_lex++) {
      int x[4], y[4];
      const int offset = local_site(x_lex, x);
      if (offset < 0) continue;
      for (int d = 0; d < 4; d++) y[d] = x[d] + R[d];
      for (int c = 0; c < site; c++)
        out[offset * site + c] = a * in[offset * site + c] - d_sign * Dpsi[index(y) * site + c];
    }
  }
};

/**
 * @brief Apply a rank-local staggered operator on the host, extending the links by the stencil depth in each
 * partitioned dimension
 */
static void stag_local(ColorSpinorField &out, const GaugeField &fat_link, const GaugeField &long_link,
                       const ColorSpinorField &in, double a, double d_sign, int n_hop, QudaParity parity,
                       QudaDslashType dslash_type)
{
  checkPrecision(in, fat_link);
  if (dslash_type != QUDA_STAGGERED_DSLASH && dslash_type != QUDA_ASQTAD_DSLASH)
    errorQuda("Unsupported dslash type %d for the local staggered operator", dslash_type);

  const int nFace = dslash_type == QUDA_ASQTAD_DSLASH ? 3 : 1;
  lat_dim_t R;
  for (int d = 0; d < 4; d++) R[d] = nFace * quda::comm_dim_partitioned(d);

  std::unique_ptr<GaugeField> fat_ext(createExtendedGauge(fat_link, R));
  std::unique_ptr<GaugeField> long_ext(dslash_type == QUDA_ASQTAD_DSLASH ? createExtendedGauge(long_link, R) : nullptr);

  instantiate_host<StaggeredLocalReference>(in.Precision(), out, *fat_ext, long_ext ? *long_ext : *fat_ext, in, a,
                                            d_sign, n_hop, parity, dslash_type);
}

void stag_mat_local(ColorSpinorField &out, const GaugeField &fat_link, const GaugeField &long_link,
                    const ColorSpinorField &in, double mass, int daggerBit, QudaDslashType dslash_type)
{
  if (out.SiteSubset() != QUDA_FULL_SITE_SUBSET || in.SiteSubset() != QUDA_FULL_SITE_SUBSET)
    errorQuda("Unexpected site subsets for stag_mat_local, out %d in %d", out.SiteSubset(), in.SiteSubset());
  stag_local(out, fat_link, long_link, in, 2 * mass, daggerBit ? -1.0 : 1.0, 1, QUDA_INVALID_PARITY, dslash_type);
}

void stag_matdag_mat_local(ColorSpinorField &out, const GaugeField &fat_link, const GaugeField &long_link,
                           const ColorSpinorField &in, double mass, QudaDslashType dslash_type)
{
  if (out.SiteSubset() != QUDA_FULL_SITE_SUBSET || in.SiteSubset() != QUDA_FULL_SITE_SUBSET)
    errorQuda("Unexpected site subsets for stag_matdag_mat_local, out %d in %d", out.SiteSubset(), in.SiteSubset());
  // D D is unchanged by the dagger, so the sign of the D D term is always 1
  stag_local(out, fat_link, long_link, in, 4 * mass * mass, 1.0, 2, QUDA_INVALID_PARITY, dslash_type);
}

void stag_matpc_local(ColorSpinorField &out, const GaugeField &fat_link, const GaugeField &long_link,
                      const ColorSpinorField &in, double mass, QudaParity parity, QudaDslashType dslash_type)
{
  if (out.SiteSubset() != QUDA_PARITY_SITE_SUBSET || in.SiteSubset() != QUDA_PARITY_SITE_SUBSET)
    errorQuda("Unexpected site subsets for stag_matpc_local, out %d in %d", out.SiteSubset(), in.SiteSubset());
  if (parity != QUDA_EVEN_PARITY && parity != QUDA_ODD_PARITY) errorQuda("Invalid parity %d", parity);
  // D_eo D_oe is unchanged by the dagger, so the sign of the D D term is always 1
  stag_local(out, fat_link, long_link, in, 4 * mass * mass, 1.0, 2, parity, dslash_type);
}

/**
 * @brief Ghost depth of the input spinor for the two-link hops. Two would suffice, but the ghost packer only handles
 * depths 1 and 3 (see indexFromFaceIndex in color_spinor_pack.cuh) and packs the wrong sites for a depth of 2.
 */
constexpr int stag_two_link_nface = 3;

/**
 * @brief Apply the two-link hopping term of the staggered Gaussian smearing operator to one parity: at each site x,
 * the sum over the smeared dimensions mu of W_mu(x) in(x + 2 mu) + W_mu(x - 2 mu)^dagger in(x - 2 mu), where W is the
 * two-link field. Two hops connect sites of the same parity.
 *
 * @tparam real The data type of the fields (e.g., float or double)
 */
template <typename real> struct StaggeredTwoLinkHopReference {
  /**
   * @param[out] res_ Result on parity oddBit; zero at sites skipped because of the time slice
   * @param[in] twolink_ QDP-ordered host two-link field, with its backward ghost zone exchanged in multi-GPU builds
   * @param[in] in_ Input on parity oddBit, with its ghost zone exchanged to depth stag_two_link_nface
   * @param[in] oddBit Parity of res_ and in_
   * @param[in] laplace3D Dimension left out of the smearing, or 4 to smear in all four dimensions
   * @param[in] time_slice Whether to compute only the sites on global time slice t0
   * @param[in] t0 Global time slice computed when time_slice is set
   */
  void operator()(ColorSpinorField &res_, const GaugeField &twolink_, const ColorSpinorField &in_, int oddBit,
                  int laplace3D, bool time_slice, int t0)
  {
    const auto res = res_.data<real *>();
    const auto twolinkArray = twolink_.data_array<const real *>();
    const auto twolink = twolinkArray.data;
    const auto ghostTwolink = typed_ptr_array<const real *>(twolink_.Ghost());
    const auto in = in_.data<const real *>();
    const auto fwd_nbr_spinor = typed_ptr_array<const real *>(in_.fwdGhostFaceBuffer);
    const auto back_nbr_spinor = typed_ptr_array<const real *>(in_.backGhostFaceBuffer);
    const int nFace = twolink_.Nface();

    const real *twolinkEven[4], *twolinkOdd[4];
    const real *ghostTwolinkEven[4] = {nullptr, nullptr, nullptr, nullptr};
    const real *ghostTwolinkOdd[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int dir = 0; dir < 4; dir++) {
      twolinkEven[dir] = twolink[dir];
      twolinkOdd[dir] = twolink[dir] + Vh * gauge_site_size;
      if (is_multi_gpu()) {
        ghostTwolinkEven[dir] = ghostTwolink[dir];
        ghostTwolinkOdd[dir] = ghostTwolink[dir] + nFace * (faceVolume[dir] / 2) * gauge_site_size;
      }
    }

#pragma omp parallel for
    for (int sid = 0; sid < Vh; sid++) {
      const int offset = stag_spinor_site_size * sid;
      for (auto s = 0lu; s < stag_spinor_site_size; s++) res[offset + s] = 0.0;

      const int t = fullLatticeIndex(sid, oddBit) / (Z[2] * Z[1] * Z[0]);
      if (time_slice && quda::comm_coord(3) * Z[3] + t != t0) continue;

      for (int dir = 0; dir < 8; dir++) {
        if (laplace3D == dir / 2) continue;
        // gaugeLink assumes an odd hop distance, for which the backward link sits on the opposite parity; the link at
        // x - 2 mu has the same parity as x, so backward hops get the parity arrays swapped
        const bool fwd = dir % 2 == 0;
        const real *twolnk
          = gaugeLink(sid, dir, oddBit, fwd ? twolinkEven : twolinkOdd, fwd ? twolinkOdd : twolinkEven,
                      fwd ? ghostTwolinkEven : ghostTwolinkOdd, fwd ? ghostTwolinkOdd : ghostTwolinkEven, nFace, 2);
        const real *nbr = spinorNeighbor(sid, dir, oddBit, in, fwd_nbr_spinor.data(), back_nbr_spinor.data(), 2,
                                         stag_two_link_nface, stag_spinor_site_size);

        real gaugedSpinor[stag_spinor_site_size];
        if (fwd)
          su3Mul(gaugedSpinor, twolnk, nbr);
        else
          su3Tmul(gaugedSpinor, twolnk, nbr);
        sum(&res[offset], &res[offset], gaugedSpinor, stag_spinor_site_size);
      }
    }
  }
};

void stag_two_link_gaussian_smear(ColorSpinorField &out, const GaugeField &two_link, const ColorSpinorField &in,
                                  double width, int n_steps, int t0, int laplace3D)
{
  checkPrecision(in, two_link);
  if (out.SiteSubset() != QUDA_FULL_SITE_SUBSET || in.SiteSubset() != QUDA_FULL_SITE_SUBSET)
    errorQuda("Unexpected site subsets for stag_two_link_gaussian_smear, out %d in %d", out.SiteSubset(),
              in.SiteSubset());
  if (two_link.Location() != QUDA_CPU_FIELD_LOCATION || two_link.Order() != QUDA_QDP_GAUGE_ORDER)
    errorQuda("Two-link field must be a QDP-ordered host field (location %d, order %d)", two_link.Location(),
              two_link.Order());
  if (is_multi_gpu() && (two_link.GhostExchange() != QUDA_GHOST_EXCHANGE_PAD || two_link.Nface() < 2))
    errorQuda("Two-link field needs a ghost zone of depth at least 2 (ghost exchange %d, nFace %d)",
              two_link.GhostExchange(), two_link.Nface());
  if (laplace3D != 3 && laplace3D != 4) errorQuda("Unsupported laplace3D = %d (must be 3 or 4)", laplace3D);

  out = in;
  if (n_steps == 0) return;

  const bool time_slice = laplace3D == 3 && t0 >= 0 && t0 < quda::comm_dim(3) * Z[3];
  const double ftmp = -(width * width) / (4.0 * n_steps * 4.0);
  const double a = laplace3D * 2.0 + 1.0 / ftmp;

  quda::ColorSpinorParam param(in);
  param.create = QUDA_NULL_FIELD_CREATE;
  quda::ColorSpinorField hop(param);

  for (int step = 0; step < n_steps; step++) {
    for (int parity = 0; parity < 2; parity++) {
      const auto &x = parity == 0 ? out.Even() : out.Odd();
      x.exchangeGhost(static_cast<QudaParity>(parity), stag_two_link_nface, 0);
      instantiate_host<StaggeredTwoLinkHopReference>(in.Precision(), parity == 0 ? hop.Even() : hop.Odd(), two_link, x,
                                                     parity, laplace3D, time_slice, t0);
    }
    ax(-ftmp, hop.data(), hop.Length(), hop.Precision());
    axpy(a * ftmp, out.data(), hop.data(), hop.Length(), hop.Precision());
    out = hop;
  }
}
