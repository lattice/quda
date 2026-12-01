#include <array>
#include <complex>
#include <cstring>
#include <vector>

#include "force_utils.hpp"
#include "host_utils.h"
#include "index_utils.hpp"
#include "instantiate_host.hpp"
#include "misc.h"
#include "unitarize_reference.h"
#include "llfat_reference.h"

/**
 * @brief Return the local, non-extended lattice dimensions of an extended field.
 *
 * @param[in] field Extended gauge field
 * @return Local lattice dimensions, X() - 2 R() in each dimension
 */
static std::array<int, 4> localDims(const quda::GaugeField &field)
{
  std::array<int, 4> dim;
  for (int d = 0; d < 4; d++) dim[d] = field.X()[d] - 2 * field.R()[d];
  return dim;
}

/**
 * @brief Host fat-link computation, instantiated on the host precision real by instantiate_host.
 */
template <typename real> struct ComputeFatLink {
  using matrix = Matrix<3, std::complex<real>>;

  /**
   * @brief Compute the upper plus lower staple of mulink in direction nu at a site, store it in staple if given, and
   * add coeff times it to fat_mu. Sites whose staple would reach outside the extended lattice are skipped.
   *
   * @tparam oddBit Parity of the site
   * @param[in] half_lattice_index Checkerboard index of the site within its parity, in the extended lattice
   * @param[in] dim Local, non-extended lattice dimensions
   * @param[in] mu Direction of the fat link being built
   * @param[in] nu Direction of the staple, different from mu
   * @param[in] mulink Extended field in direction mu that the staple is built around: the links in direction mu, or a
   * lower-order staple
   * @param[in] link Per-direction pointers to the extended links
   * @param[in] coeff Coefficient of the staple in the fat link
   * @param[in] ls Accessor for the extended fields
   * @param[out] staple Extended field for the staple, or nullptr to not store it
   * @param[in,out] fat_mu Extended fat link in direction mu, which coeff times the staple is added to
   */
  template <int oddBit>
  void computeStapleSite(int half_lattice_index, const int dim[4], int mu, int nu, const matrix *const mulink,
                         const matrix *const *const link, real coeff, const LoadStore<real> &ls, matrix *const staple,
                         matrix *const fat_mu)
  {
    Locator<oddBit> locator(dim);
    int err = 0, any_err = 0;
    const int x = locator.getFullFromHalfIndex(half_lattice_index);
    const int x_nu = locator.getNeighborFromFullIndex(x, nu, &err);
    any_err |= err;
    const int x_mu = locator.getNeighborFromFullIndex(x, mu, &err);
    any_err |= err;
    const int x_mnu = locator.getNeighborFromFullIndex(x, OPP_DIR(nu), &err);
    any_err |= err;
    const int x_mnu_mu = locator.getNeighborFromFullIndex(x_mnu, mu, &err);
    any_err |= err;
    if (any_err) return;

    matrix a, b, c;

    // upper staple: U_nu(x) M(x + nu) U_nu(x + mu)^dagger
    ls.loadMatrixFromField(link, oddBit, nu, half_lattice_index, &a);
    ls.loadMatrixFromField(mulink, 1 - oddBit, x_nu >> 1, &b);
    ls.loadMatrixFromField(link, 1 - oddBit, nu, x_mu >> 1, &c);
    matrix s = a * b * conj(c);

    // lower staple: U_nu(x - nu)^dagger M(x - nu) U_nu(x - nu + mu)
    ls.loadMatrixFromField(link, 1 - oddBit, nu, x_mnu >> 1, &a);
    ls.loadMatrixFromField(mulink, 1 - oddBit, x_mnu >> 1, &b);
    ls.loadMatrixFromField(link, oddBit, nu, x_mnu_mu >> 1, &c);
    s += conj(a) * b * c;

    if (staple) ls.storeMatrixToField(s, oddBit, half_lattice_index, staple);
    ls.addMatrixToField(s, oddBit, half_lattice_index, coeff, fat_mu);
  }

  /**
   * @brief Compute the staple of mulink in direction nu at every site of both parities, as in computeStapleSite.
   *
   * @param[in] dim Local, non-extended lattice dimensions
   * @param[in] mu Direction of the fat link being built
   * @param[in] nu Direction of the staple, different from mu
   * @param[in] mulink Extended field in direction mu that the staple is built around
   * @param[in] link Per-direction pointers to the extended links
   * @param[in] coeff Coefficient of the staple in the fat link
   * @param[out] staple Extended field for the staple, or nullptr to not store it
   * @param[in,out] fat_mu Extended fat link in direction mu, which coeff times the staple is added to
   */
  void computeStapleField(const int dim[4], int mu, int nu, const matrix *const mulink, const matrix *const *const link,
                          real coeff, matrix *const staple, matrix *const fat_mu)
  {
    int volume = 1;
    for (int d = 0; d < 4; d++) volume *= dim[d];
    const int loop_count = is_multi_gpu() ? Vh_ex : volume / 2;
    LoadStore<real> ls(volume);

#pragma omp parallel for
    for (int site = 0; site < loop_count; ++site) {
      computeStapleSite<0>(site, dim, mu, nu, mulink, link, coeff, ls, staple, fat_mu);
    }
#pragma omp parallel for
    for (int site = 0; site < loop_count; ++site) {
      computeStapleSite<1>(site, dim, mu, nu, mulink, link, coeff, ls, staple, fat_mu);
    }
  }

  /**
   * @brief Compute the fat links: the one-link term plus the three-, five- and seven-staple and Lepage terms.
   *
   * @param[in] path_coeff Path coefficients: one-link, Naik (unused here), three-, five- and seven-staple, Lepage
   * @param[in] link_ QDP-ordered host links, extended by host_ref_r with their halo filled
   * @param[out] fat_ QDP-ordered host fat links, extended by host_ref_r; only their interior is valid
   */
  void operator()(const double *path_coeff, const quda::GaugeField &link_, quda::GaugeField &fat_)
  {
    const auto dimArray = localDims(link_);
    const auto dim = dimArray.data();
    const auto linkArray = link_.data_array<const matrix *>();
    const auto link = linkArray.data;
    const auto fatArray = fat_.data_array<matrix *>();
    const auto fat = fatArray.data;

    // the Lepage term is included by a trick that also modifies the one-link coefficient
    const real one_link = path_coeff[0] - 6.0 * path_coeff[5];
    const real three = path_coeff[2];
    const real five = path_coeff[3];
    const real seven = path_coeff[4];
    const real lepage = path_coeff[5];

    int volume = 1;
    for (int d = 0; d < 4; d++) volume *= dim[d];
    const size_t length = is_multi_gpu() ? 2 * static_cast<size_t>(Vh_ex) : volume;
    std::vector<matrix> staple3(length);
    std::vector<matrix> staple5(length);

    for (int mu = 0; mu < 4; mu++) {
#pragma omp parallel for
      for (size_t i = 0; i < length; i++) fat[mu][i] = one_link * link[mu][i];
    }

    for (int mu = 0; mu < 4; mu++) {
      for (int nu = 0; nu < 4; nu++) {
        if (nu == mu) continue;
        computeStapleField(dim, mu, nu, link[mu], link, three, staple3.data(), fat[mu]);
        computeStapleField(dim, mu, nu, staple3.data(), link, lepage, nullptr, fat[mu]);

        for (int rho = 0; rho < 4; rho++) {
          if (rho == mu || rho == nu) continue;
          computeStapleField(dim, mu, rho, staple3.data(), link, five, staple5.data(), fat[mu]);

          for (int sig = 0; sig < 4; sig++) {
            if (sig == mu || sig == nu || sig == rho) continue;
            computeStapleField(dim, mu, sig, staple5.data(), link, seven, nullptr, fat[mu]);
          }
        }
      }
    }
  }
};

/**
 * @brief Host long-link computation, instantiated on the host precision real by instantiate_host.
 */
template <typename real> struct ComputeLongLink {
  using matrix = Matrix<3, std::complex<real>>;

  /**
   * @brief Compute coeff U_mu(x) U_mu(x + mu) U_mu(x + 2 mu) at a site. Sites whose long link would reach outside the
   * extended lattice are skipped.
   *
   * @tparam oddBit Parity of the site
   * @param[in] half_lattice_index Checkerboard index of the site within its parity, in the extended lattice
   * @param[in] dim Local, non-extended lattice dimensions
   * @param[in] mu Direction of the long link
   * @param[in] link Per-direction pointers to the extended links
   * @param[in] coeff Naik coefficient
   * @param[in] ls Accessor for the extended fields
   * @param[out] lng Per-direction pointers to the extended long links
   */
  template <int oddBit>
  void computeLongLinkSite(int half_lattice_index, const int dim[4], int mu, const matrix *const *const link,
                           real coeff, const LoadStore<real> &ls, matrix *const *const lng)
  {
    Locator<oddBit> locator(dim);
    int err = 0, any_err = 0;
    const int x = locator.getFullFromHalfIndex(half_lattice_index);
    const int x_mu = locator.getNeighborFromFullIndex(x, mu, &err);
    any_err |= err;
    const int x_2mu = locator.getNeighborFromFullIndex(x_mu, mu, &err);
    any_err |= err;
    if (any_err) return;

    matrix a, b, c;
    ls.loadMatrixFromField(link, oddBit, mu, half_lattice_index, &a);
    ls.loadMatrixFromField(link, 1 - oddBit, mu, x_mu >> 1, &b);
    ls.loadMatrixFromField(link, oddBit, mu, x_2mu >> 1, &c);
    ls.storeMatrixToField((coeff * a) * b * c, oddBit, half_lattice_index, lng[mu]);
  }

  /**
   * @brief Compute the long links in every direction at every site of the extended lattice whose long link stays
   * inside it.
   *
   * @param[in] path_coeff Path coefficients, of which only the Naik coefficient path_coeff[1] is used
   * @param[in] link_ QDP-ordered host links, extended by host_ref_r with their halo filled
   * @param[out] lng_ QDP-ordered host long links, extended by host_ref_r
   */
  void operator()(const double *path_coeff, const quda::GaugeField &link_, quda::GaugeField &lng_)
  {
    const auto dimArray = localDims(link_);
    const auto dim = dimArray.data();
    const auto linkArray = link_.data_array<const matrix *>();
    const auto link = linkArray.data;
    const auto lngArray = lng_.data_array<matrix *>();
    const auto lng = lngArray.data;
    const real coeff = path_coeff[1];

    int volume = 1;
    for (int d = 0; d < 4; d++) volume *= dim[d];
    const int loop_count = is_multi_gpu() ? Vh_ex : volume / 2;
    LoadStore<real> ls(volume);

    for (int mu = 0; mu < 4; mu++) {
#pragma omp parallel for
      for (int site = 0; site < loop_count; ++site) { computeLongLinkSite<0>(site, dim, mu, link, coeff, ls, lng); }
#pragma omp parallel for
      for (int site = 0; site < loop_count; ++site) { computeLongLinkSite<1>(site, dim, mu, link, coeff, ls, lng); }
    }
  }
};

/**
 * @brief Host two-link computation, instantiated on the host precision real by instantiate_host.
 */
template <typename real> struct ComputeTwoLink {
  using matrix = Matrix<3, std::complex<real>>;

  /**
   * @brief Compute U_mu(x) U_mu(x + mu) at a site. Sites whose two-link would reach outside the extended lattice are
   * skipped.
   *
   * @tparam oddBit Parity of the site
   * @param[in] half_lattice_index Checkerboard index of the site within its parity, in the extended lattice
   * @param[in] dim Local, non-extended lattice dimensions
   * @param[in] mu Direction of the two-link
   * @param[in] link Per-direction pointers to the extended links
   * @param[in] ls Accessor for the extended fields
   * @param[out] twolink Per-direction pointers to the extended two-links
   */
  template <int oddBit>
  void computeTwoLinkSite(int half_lattice_index, const int dim[4], int mu, const matrix *const *const link,
                          const LoadStore<real> &ls, matrix *const *const twolink)
  {
    Locator<oddBit> locator(dim);
    int err = 0;
    const int x = locator.getFullFromHalfIndex(half_lattice_index);
    const int x_mu = locator.getNeighborFromFullIndex(x, mu, &err);
    if (err) return;

    matrix a, b;
    ls.loadMatrixFromField(link, oddBit, mu, half_lattice_index, &a);
    ls.loadMatrixFromField(link, 1 - oddBit, mu, x_mu >> 1, &b);
    ls.storeMatrixToField(a * b, oddBit, half_lattice_index, twolink[mu]);
  }

  /**
   * @brief Compute the two-links in every direction at every site of the extended lattice whose two-link stays inside
   * it.
   *
   * @param[in] link_ QDP-ordered host links, extended by host_ref_r with their halo filled
   * @param[out] twolink_ QDP-ordered host two-links, extended by host_ref_r
   */
  void operator()(const quda::GaugeField &link_, quda::GaugeField &twolink_)
  {
    const auto dimArray = localDims(link_);
    const auto dim = dimArray.data();
    const auto linkArray = link_.data_array<const matrix *>();
    const auto link = linkArray.data;
    const auto twolinkArray = twolink_.data_array<matrix *>();
    const auto twolink = twolinkArray.data;

    int volume = 1;
    for (int d = 0; d < 4; d++) volume *= dim[d];
    const int loop_count = is_multi_gpu() ? Vh_ex : volume / 2;
    LoadStore<real> ls(volume);

    for (int mu = 0; mu < 4; mu++) {
#pragma omp parallel for
      for (int site = 0; site < loop_count; ++site) { computeTwoLinkSite<0>(site, dim, mu, link, ls, twolink); }
#pragma omp parallel for
      for (int site = 0; site < loop_count; ++site) { computeTwoLinkSite<1>(site, dim, mu, link, ls, twolink); }
    }
  }
};

/**
 * @brief Check that an output and an input link field fit the references in this file.
 *
 * @param[in] out Output field: QDP-ordered, on the host, and extended by host_ref_r
 * @param[in] in Input field: QDP-ordered, on the host, extended by host_ref_r, and in the same precision as out
 */
static void checkLinkFields(const quda::GaugeField &out, const quda::GaugeField &in)
{
  checkHostRefRadius(out, "out");
  checkHostRefRadius(in, "link");
  for (const auto *f : {&out, &in}) {
    if (f->Location() != QUDA_CPU_FIELD_LOCATION) errorQuda("Fields must be on the host");
    if (f->Order() != QUDA_QDP_GAUGE_ORDER) errorQuda("Unsupported gauge order %d", f->Order());
  }
  if (out.Precision() != in.Precision())
    errorQuda("Precisions %d and %d do not match", out.Precision(), in.Precision());
}

/**
 * @brief Compute the fat links of the asqtad/HISQ fattening on the host: the one-link, three-, five- and seven-staple
 * and Lepage terms, CPU version of the fat-link part of fatLongKSLink.
 *
 * @param[out] fat QDP-ordered host gauge field for the fat links, extended by host_ref_r; only its interior is valid
 * @param[in] link QDP-ordered host gauge field of the links to fatten, extended by host_ref_r with its halo filled
 * @param[in] path_coeff Path coefficients: one-link, Naik (unused here), three-, five- and seven-staple, Lepage
 */
static void computeFatLinkCPU(quda::GaugeField &fat, const quda::GaugeField &link, const double *path_coeff)
{
  checkLinkFields(fat, link);
  instantiate_host<ComputeFatLink>(link.Precision(), path_coeff, link, fat);
}

/**
 * @brief Compute the long (Naik) links on the host, CPU version of the long-link part of fatLongKSLink.
 *
 * @param[out] lng QDP-ordered host gauge field for the long links, extended by host_ref_r; only its interior is valid
 * @param[in] link QDP-ordered host gauge field of the links, extended by host_ref_r with its halo filled
 * @param[in] path_coeff Path coefficients, of which only the Naik coefficient path_coeff[1] is used
 */
static void computeLongLinkCPU(quda::GaugeField &lng, const quda::GaugeField &link, const double *path_coeff)
{
  checkLinkFields(lng, link);
  instantiate_host<ComputeLongLink>(link.Precision(), path_coeff, link, lng);
}

/**
 * @brief Compute the two-links U_mu(x) U_mu(x + mu) used by two-link Gaussian smearing on the host, CPU version of
 * computeTwoLink.
 *
 * @param[out] twolink QDP-ordered host gauge field for the two-links, extended by host_ref_r; only its interior is valid
 * @param[in] link QDP-ordered host gauge field of the links, extended by host_ref_r with its halo filled
 */
static void computeTwoLinkCPU(quda::GaugeField &twolink, const quda::GaugeField &link)
{
  checkLinkFields(twolink, link);
  instantiate_host<ComputeTwoLink>(link.Precision(), link, twolink);
}

/**
 * @brief Set up the parameters of QDP-ordered, unreconstructed host link fields for the references in this file:
 * param for fields with the local dimensions of gauge_param, and param_ex for the same fields extended by host_ref_r.
 *
 * @param[in] gauge_param QudaGaugeParam with the local dimensions and host precision
 * @param[out] param Parameters of the non-extended host link fields
 * @param[out] param_ex Parameters of the same fields extended by host_ref_r
 */
static void setHostRefLinkParams(const QudaGaugeParam &gauge_param, quda::GaugeFieldParam &param,
                                 quda::GaugeFieldParam &param_ex)
{
  // the link type must be given to the constructor, which derives nFace from it
  param = quda::GaugeFieldParam(gauge_param, nullptr, QUDA_GENERAL_LINKS);
  param.location = QUDA_CPU_FIELD_LOCATION;
  param.ghostExchange = QUDA_GHOST_EXCHANGE_NO;
  param.create = QUDA_NULL_FIELD_CREATE;
  param.order = QUDA_QDP_GAUGE_ORDER;
  param.reconstruct = QUDA_RECONSTRUCT_NO;

  param_ex = param;
  param_ex.ghostExchange = QUDA_GHOST_EXCHANGE_EXTENDED;
  for (int d = 0; d < 4; d++) {
    param_ex.r[d] = host_ref_R[d];
    param_ex.x[d] = param.x[d] + 2 * param_ex.r[d];
  }
}

/**
 * @brief Copy a non-extended host gauge field into the interior of an extended one, and fill its halo.
 *
 * @param[out] out_ex Host gauge field extended by host_ref_r, for example created with setHostRefLinkParams
 * @param[in] in Non-extended host gauge field with the same local dimensions
 */
static void extendHostRefLinks(quda::GaugeField &out_ex, const quda::GaugeField &in)
{
  copyExtendedGauge(out_ex, in, QUDA_CPU_FIELD_LOCATION);
  out_ex.exchangeExtendedGhost(out_ex.R(), true);
}

/**
 * @brief Compute the fat and, if lng is not nullptr, the long links of the extended links w_ex, and copy them into
 * QDP-ordered arrays.
 *
 * @param[out] fat QDP-ordered arrays for the fat links
 * @param[out] lng QDP-ordered arrays for the long links, or nullptr to skip them
 * @param[in] w_ex Links to fatten, extended by host_ref_r with their halo filled
 * @param[out] tmp Non-extended scratch field with the precision and local dimensions of w_ex, overwritten
 * @param[out] tmp_ex Scratch field with the same parameters as w_ex, overwritten
 * @param[in] path_coeff Path coefficients, as for computeFatLinkCPU
 */
static void computeFatLongLinksCPU(void **fat, void **lng, const quda::GaugeField &w_ex, quda::GaugeField &tmp,
                                   quda::GaugeField &tmp_ex, const double *path_coeff)
{
  const size_t bytes = V * gauge_site_size * tmp.Precision();

  computeFatLinkCPU(tmp_ex, w_ex, path_coeff);
  copyExtendedGauge(tmp, tmp_ex, QUDA_CPU_FIELD_LOCATION);
  for (int d = 0; d < 4; d++) memcpy(fat[d], tmp.data(d), bytes);

  if (lng) {
    computeLongLinkCPU(tmp_ex, w_ex, path_coeff);
    copyExtendedGauge(tmp, tmp_ex, QUDA_CPU_FIELD_LOCATION);
    for (int d = 0; d < 4; d++) memcpy(lng[d], tmp.data(d), bytes);
  }
}

void computeHISQLinksCPU(void **fatlink, void **longlink, void **fatlink_eps, void **longlink_eps, void **vlink,
                         void **wlink, void **sitelink, void *qudaGaugeParamPtr,
                         std::array<std::array<double, 6>, 3> &act_path_coeffs, double eps_naik)
{
  const QudaGaugeParam &gauge_param = *static_cast<QudaGaugeParam *>(qudaGaugeParamPtr);
  const QudaPrecision prec = gauge_param.cpu_prec;
  const int n_naiks = eps_naik == 0.0 ? 1 : 2;

  quda::GaugeFieldParam param, param_ex;
  setHostRefLinkParams(gauge_param, param, param_ex);

  quda::GaugeField u(param), v(param), w(param), tmp(param);
  quda::GaugeField u_ex(param_ex), v_ex(param_ex), w_ex(param_ex), tmp_ex(param_ex);
  const size_t bytes = V * gauge_site_size * prec;

  // V links: fat7 links of U with the first path table
  for (int d = 0; d < 4; d++) memcpy(u.data(d), sitelink[d], bytes);
  extendHostRefLinks(u_ex, u);
  computeFatLinkCPU(v_ex, u_ex, act_path_coeffs[0].data());
  copyExtendedGauge(v, v_ex, QUDA_CPU_FIELD_LOCATION);

  // W links: unitarized V links
  unitarize_links_reference(w, v);
  extendHostRefLinks(w_ex, w);

  // Naik-corrected fat and long links of W with the third path table, scaled by eps_naik
  if (n_naiks > 1) {
    computeFatLongLinksCPU(fatlink, longlink, w_ex, tmp, tmp_ex, act_path_coeffs[2].data());
    for (int d = 0; d < 4; d++) {
      cpu_axy(prec, eps_naik, fatlink[d], fatlink_eps[d], V * gauge_site_size);
      if (longlink) cpu_axy(prec, eps_naik, longlink[d], longlink_eps[d], V * gauge_site_size);
    }
  }

  // fat and long links of W with the second path table
  computeFatLongLinksCPU(fatlink, longlink, w_ex, tmp, tmp_ex, act_path_coeffs[1].data());

  if (n_naiks > 1) {
    for (int d = 0; d < 4; d++) {
      cpu_xpy(prec, fatlink[d], fatlink_eps[d], V * gauge_site_size);
      if (longlink) cpu_xpy(prec, longlink[d], longlink_eps[d], V * gauge_site_size);
    }
  }

  if (vlink)
    for (int d = 0; d < 4; d++) memcpy(vlink[d], v.data(d), bytes);
  if (wlink)
    for (int d = 0; d < 4; d++) memcpy(wlink[d], w.data(d), bytes);
}

void computeTwoLinkCPU(void **twolink, void **sitelink, const QudaGaugeParam &gauge_param)
{
  quda::GaugeFieldParam param, param_ex;
  setHostRefLinkParams(gauge_param, param, param_ex);

  quda::GaugeField u(param), tmp(param);
  quda::GaugeField u_ex(param_ex), tmp_ex(param_ex);
  const size_t bytes = V * gauge_site_size * gauge_param.cpu_prec;

  for (int d = 0; d < 4; d++) memcpy(u.data(d), sitelink[d], bytes);
  extendHostRefLinks(u_ex, u);
  computeTwoLinkCPU(tmp_ex, u_ex);
  copyExtendedGauge(tmp, tmp_ex, QUDA_CPU_FIELD_LOCATION);
  for (int d = 0; d < 4; d++) memcpy(twolink[d], tmp.data(d), bytes);
}
