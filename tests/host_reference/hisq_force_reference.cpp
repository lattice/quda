#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <type_traits>

#include "host_utils.h"
#include "dslash_reference.h"
#include "force_utils.hpp"
#include "index_utils.hpp"
#include "instantiate_host.hpp"
#include "misc.h"
#include "hisq_force_reference.h"

extern int Z[4];
extern int V;
extern int Vh;

template <typename real> struct ComputeLinkOrderedOuterProduct {
  void operator()(const quda::ColorSpinorField &src, quda::GaugeField &dest, int nhops)
  {
    for (int parity = 0; parity < 2; ++parity) {
      // nhops is odd, so the forward neighbor of a site lives on the opposite parity
      const int nbr_parity = 1 - parity;
      const auto &site_field = parity == 0 ? src.Even() : src.Odd();
      const auto &nbr_field = nbr_parity == 0 ? src.Even() : src.Odd();
      nbr_field.exchangeGhost(static_cast<QudaParity>(nbr_parity), nhops, 0);

      const auto site = site_field.data<const su3_vector<real> *>();
      const auto nbr = nbr_field.data<const real *>();
      const auto fwd_ghost = typed_ptr_array<const real *>(nbr_field.fwdGhostFaceBuffer);
      const auto back_ghost = typed_ptr_array<const real *>(nbr_field.backGhostFaceBuffer);

#pragma omp parallel for
      for (int i = 0; i < Vh; ++i) {
        for (int dir = 0; dir < 4; ++dir) {
          auto hw = reinterpret_cast<const su3_vector<real> *>(spinorNeighbor(
            i, 2 * dir, parity, nbr, fwd_ghost.data(), back_ghost.data(), nhops, nhops, stag_spinor_site_size));
          auto p = get_su3_matrix<real>(dest, parity * Vh + i, dir);
          su3_projector(hw, &site[i], p);
        } // dir
      } // i
    } // parity
  }
};

void computeLinkOrderedOuterProduct(const quda::ColorSpinorField &src, quda::GaugeField &dst, int nhops)
{
  if (src.SiteSubset() != QUDA_FULL_SITE_SUBSET) errorQuda("Expected a full-parity spinor field");
  if (nhops % 2 == 0) errorQuda("Outer product separation %d must be odd", nhops);
  instantiate_host<ComputeLinkOrderedOuterProduct>(src.Precision(), src, dst, nhops);
}

template <typename real> struct AccumulateByParity {
  void operator()(quda::GaugeField &y, const quda::GaugeField &x, double a_even, double a_odd)
  {
    const size_t half = x.VolumeCB() * gauge_site_size;
    for (int d = 0; d < 4; d++) {
      auto yd = y.data<real *>(d);
      auto xd = x.data<const real *>(d);
      for (size_t i = 0; i < half; i++) {
        yd[i] += a_even * xd[i];
        yd[half + i] += a_odd * xd[half + i];
      }
    }
  }
};

void computeStaggeredOprodCPU(std::array<quda::GaugeField, 2> &out, const quda::ColorSpinorField &in,
                              const double coeff[], int nFace)
{
  if (nFace != 1 && nFace != 3) errorQuda("Invalid nFace=%d", nFace);
  for (int i = 0; i < (nFace == 3 ? 2 : 1); i++) {
    if (out[i].Order() != QUDA_QDP_GAUGE_ORDER) errorQuda("Unsupported gauge order %d", out[i].Order());
    if (out[i].Precision() != in.Precision())
      errorQuda("Outer product precision %d does not match quark precision %d", out[i].Precision(), in.Precision());
  }

  quda::GaugeFieldParam param(out[0]);
  param.create = QUDA_NULL_FIELD_CREATE;
  quda::GaugeField oprod(param);

  computeLinkOrderedOuterProduct(in, oprod, 1);
  instantiate_host<AccumulateByParity>(in.Precision(), out[0], oprod, coeff[0], nFace == 1 ? -coeff[0] : coeff[0]);

  if (nFace == 3) {
    computeLinkOrderedOuterProduct(in, oprod, 3);
    instantiate_host<AccumulateByParity>(in.Precision(), out[1], oprod, coeff[1], coeff[1]);
  }
}

#define RETURN_IF_ERR                                                                                                  \
  if (err) return;

template <class real> struct PathCoefficients {
  real one;
  real three;
  real five;
  real seven;
  real naik;
  real lepage;
};

template <typename real> struct HisqStaplesForce {
  using complex = std::complex<real>;
  using matrix = Matrix<3, complex>;

  template <int oddBit>
  void computeOneLinkSite(const int dim[4], int half_lattice_index, const matrix *const *const oprod, int sig,
                          real coeff, const LoadStore<real> &ls, matrix *const *const output)
  {
    if (GOES_FORWARDS(sig)) {
      matrix colorMatW;

      int idx = getIndexExtended(half_lattice_index, dim, oddBit, host_ref_R);

      ls.loadMatrixFromField(oprod, oddBit, sig, idx, &colorMatW);
      ls.addMatrixToField(colorMatW, oddBit, sig, idx, coeff, output);
    }
  }

  void computeOneLinkField(const int dim[4], const matrix *const *const oprod, int sig, real coeff,
                           matrix *const *const output)
  {
    int volume = 1;
    for (int dir = 0; dir < 4; ++dir) volume *= dim[dir];
    const int half_volume = volume / 2;
    LoadStore<real> ls(volume);

#pragma omp parallel for
    for (int site = 0; site < half_volume; ++site) { computeOneLinkSite<0>(dim, site, oprod, sig, coeff, ls, output); }
// Loop over odd lattice sites
#pragma omp parallel for
    for (int site = 0; site < half_volume; ++site) { computeOneLinkSite<1>(dim, site, oprod, sig, coeff, ls, output); }
  }

  template <int oddBit>
  void computeMiddleLinkSite(int half_lattice_index, const int dim[4], const matrix *const oprod,
                             const matrix *const Qprev, const matrix *const *const link, int sig, int mu, real coeff,
                             const LoadStore<real> &ls, matrix *const Pmu, matrix *const P3, matrix *const Qmu,
                             matrix *const *const newOprod)
  {
    const bool mu_positive = (GOES_FORWARDS(mu)) ? true : false;
    const bool sig_positive = (GOES_FORWARDS(sig)) ? true : false;

    Locator<oddBit> locator(dim);
    int point_b, point_c, point_d;
    int ad_link_nbr_idx, ab_link_nbr_idx, bc_link_nbr_idx;
    int X = locator.getFullFromHalfIndex(half_lattice_index);

    int err;
    int new_mem_idx = locator.getNeighborFromFullIndex(X, OPP_DIR(mu), &err);
    RETURN_IF_ERR;
    point_d = new_mem_idx >> 1;
    // getNeighborFromFullIndex will work on any site on the lattice, odd or even
    new_mem_idx = locator.getNeighborFromFullIndex(new_mem_idx, sig, &err);
    RETURN_IF_ERR;
    point_c = new_mem_idx >> 1;

    new_mem_idx = locator.getNeighborFromFullIndex(X, sig);
    RETURN_IF_ERR;
    point_b = new_mem_idx >> 1;

    ad_link_nbr_idx = (mu_positive) ? point_d : half_lattice_index;
    bc_link_nbr_idx = (mu_positive) ? point_c : point_b;
    ab_link_nbr_idx = (sig_positive) ? half_lattice_index : point_b;

    matrix ab_link, bc_link, ad_link;
    matrix colorMatW, colorMatX, colorMatY, colorMatZ;

    if (sig_positive) {
      ls.loadMatrixFromField(link, oddBit, sig, ab_link_nbr_idx, &ab_link);
    } else {
      ls.loadMatrixFromField(link, 1 - oddBit, OPP_DIR(sig), ab_link_nbr_idx, &ab_link);
    }

    if (mu_positive) {
      ls.loadMatrixFromField(link, oddBit, mu, bc_link_nbr_idx, &bc_link);
    } else {
      ls.loadMatrixFromField(link, 1 - oddBit, OPP_DIR(mu), bc_link_nbr_idx, &bc_link);
    }

    if (Qprev == NULL) {
      if (sig_positive) {
        ls.loadMatrixFromField(reinterpret_cast<const matrix *const *>(oprod), 1 - oddBit, sig, point_d, &colorMatY);
      } else {
        ls.loadMatrixFromField(reinterpret_cast<const matrix *const *>(oprod), oddBit, OPP_DIR(sig), point_c, &colorMatY);
        colorMatY = conj(colorMatY);
      }
    } else { // Qprev != NULL
      ls.loadMatrixFromField(oprod, oddBit, point_c, &colorMatY);
    }

    colorMatW = (!mu_positive) ? bc_link * colorMatY : conj(bc_link) * colorMatY;
    if (Pmu) ls.storeMatrixToField(colorMatW, 1 - oddBit, point_b, Pmu);

    colorMatY = (sig_positive) ? ab_link * colorMatW : conj(ab_link) * colorMatW;
    ls.storeMatrixToField(colorMatY, oddBit, half_lattice_index, P3);

    if (mu_positive) {
      ls.loadMatrixFromField(link, 1 - oddBit, mu, ad_link_nbr_idx, &ad_link);
    } else {
      ls.loadMatrixFromField(link, oddBit, OPP_DIR(mu), ad_link_nbr_idx, &ad_link);
      ad_link = conj(ad_link);
    }

    if (Qprev == NULL) {
      if (sig_positive) colorMatY = colorMatW * ad_link;
      if (Qmu) ls.storeMatrixToField(ad_link, oddBit, half_lattice_index, Qmu);
    } else { // Qprev != NULL
      if (Qmu || sig_positive) {
        ls.loadMatrixFromField(Qprev, 1 - oddBit, point_d, &colorMatY);
        colorMatX = colorMatY * ad_link;
      }
      if (Qmu) ls.storeMatrixToField(colorMatX, oddBit, half_lattice_index, Qmu);
      if (sig_positive) colorMatY = colorMatW * colorMatX;
    }

    if (sig_positive) ls.addMatrixToField(colorMatY, oddBit, sig, half_lattice_index, coeff, newOprod);
  } // computeMiddleLinkSite

  void computeMiddleLinkField(const int dim[4], const matrix *const oprod, const matrix *const Qprev,
                              const matrix *const *const link, int sig, int mu, real coeff, matrix *const Pmu,
                              matrix *const P3, matrix *const Qmu, matrix *const *const newOprod)
  {

    int volume = 1;
    for (int dir = 0; dir < 4; ++dir) volume *= dim[dir];
    const int loop_count = is_multi_gpu() ? Vh_ex : volume / 2;

    // loop over the lattice volume
    // To keep the code as close to the GPU code as possible, we'll
    // loop over the even sites first and then the odd sites
    LoadStore<real> ls(volume);
#pragma omp parallel for
    for (int site = 0; site < loop_count; ++site) {
      computeMiddleLinkSite<0>(site, dim, oprod, Qprev, link, sig, mu, coeff, ls, Pmu, P3, Qmu, newOprod);
    }
    // Loop over odd lattice sites
#pragma omp parallel for
    for (int site = 0; site < loop_count; ++site) {
      computeMiddleLinkSite<1>(site, dim, oprod, Qprev, link, sig, mu, coeff, ls, Pmu, P3, Qmu, newOprod);
    }
  }

  template <int oddBit>
  void computeSideLinkSite(int half_lattice_index, const int dim[4], const matrix *const P3, const matrix *const Qprod,
                           const matrix *const *const link, int sig, int mu, real coeff, real accumu_coeff,
                           const LoadStore<real> &ls, matrix *const shortP, matrix *const *const newOprod)
  {

    const bool mu_positive = (GOES_FORWARDS(mu)) ? true : false;
    const bool sig_positive = (GOES_FORWARDS(sig)) ? true : false;

    Locator<oddBit> locator(dim);
    int point_d;
    int ad_link_nbr_idx;
    int X = locator.getFullFromHalfIndex(half_lattice_index);

    int err;
    int new_mem_idx = locator.getNeighborFromFullIndex(X, OPP_DIR(mu), &err);
    RETURN_IF_ERR;
    point_d = new_mem_idx >> 1;
    ad_link_nbr_idx = (mu_positive) ? point_d : half_lattice_index;

    matrix ad_link;
    matrix colorMatW, colorMatX, colorMatY;

    ls.loadMatrixFromField(P3, oddBit, half_lattice_index, &colorMatY);

    if (shortP) {
      if (mu_positive) {
        ad_link_nbr_idx = point_d;
        ls.loadMatrixFromField(link, 1 - oddBit, mu, ad_link_nbr_idx, &ad_link);
      } else {
        ad_link_nbr_idx = half_lattice_index;
        ls.loadMatrixFromField(link, oddBit, OPP_DIR(mu), ad_link_nbr_idx, &ad_link);
      }
      colorMatW = (mu_positive) ? ad_link * colorMatY : conj(ad_link) * colorMatY;
      ls.addMatrixToField(colorMatW, 1 - oddBit, point_d, accumu_coeff, shortP);
    } // if(shortP)

    real mycoeff = ((sig_positive && oddBit) || (!sig_positive && !oddBit)) ? coeff : -coeff;

    if (Qprod) {
      ls.loadMatrixFromField(Qprod, 1 - oddBit, point_d, &colorMatX);
      if (mu_positive) {
        colorMatW = colorMatY * colorMatX;
        if (!oddBit) { mycoeff = -mycoeff; }
        ls.addMatrixToField(colorMatW, 1 - oddBit, mu, point_d, mycoeff, newOprod);
      } else {
        colorMatW = conj(colorMatX) * conj(colorMatY);
        if (oddBit) { mycoeff = -mycoeff; }
        ls.addMatrixToField(colorMatW, oddBit, OPP_DIR(mu), half_lattice_index, mycoeff, newOprod);
      }
    }

    if (!Qprod) {
      if (mu_positive) {
        if (!oddBit) { mycoeff = -mycoeff; }
        ls.addMatrixToField(colorMatY, 1 - oddBit, mu, point_d, mycoeff, newOprod);
      } else {
        if (oddBit) { mycoeff = -mycoeff; }
        colorMatW = conj(colorMatY);
        ls.addMatrixToField(colorMatW, oddBit, OPP_DIR(mu), half_lattice_index, mycoeff, newOprod);
      }
    } // if !(Qprod)

  } // computeSideLinkSite

  void computeSideLinkField(const int dim[4], const matrix *const P3, const matrix *const Qprod,
                            const matrix *const *const link, int sig, int mu, real coeff, real accumu_coeff,
                            matrix *const shortP, matrix *const *const newOprod)
  {
    // Need some way of setting half_volume
    int volume = 1;
    for (int dir = 0; dir < 4; ++dir) volume *= dim[dir];
    const int loop_count = is_multi_gpu() ? Vh_ex : volume / 2;
    LoadStore<real> ls(volume);

#pragma omp parallel for
    for (int site = 0; site < loop_count; ++site) {
      computeSideLinkSite<0>(site, dim, P3, Qprod, link, sig, mu, coeff, accumu_coeff, ls, shortP, newOprod);
    }

#pragma omp parallel for
    for (int site = 0; site < loop_count; ++site) {
      computeSideLinkSite<1>(site, dim, P3, Qprod, link, sig, mu, coeff, accumu_coeff, ls, shortP, newOprod);
    }
  }

  template <int oddBit>
  void computeAllLinkSite(int half_lattice_index, const int dim[4], const matrix *const oprod, const matrix *const Qprev,
                          const matrix *const *const link, int sig, int mu, real coeff, real accumu_coeff,
                          const LoadStore<real> &ls, matrix *const shortP, matrix *const *const newOprod)
  {
    const bool mu_positive = (GOES_FORWARDS(mu)) ? true : false;
    const bool sig_positive = (GOES_FORWARDS(sig)) ? true : false;

    matrix ab_link, bc_link, ad_link;
    matrix colorMatW, colorMatX, colorMatY, colorMatZ;

    int ab_link_nbr_idx, point_b, point_c, point_d;

    Locator<oddBit> locator(dim);
    int X = locator.getFullFromHalfIndex(half_lattice_index);

    int err;
    int new_mem_idx = locator.getNeighborFromFullIndex(X, OPP_DIR(mu), &err);
    RETURN_IF_ERR;
    point_d = new_mem_idx >> 1;

    new_mem_idx = locator.getNeighborFromFullIndex(new_mem_idx, sig, &err);
    RETURN_IF_ERR;
    point_c = new_mem_idx >> 1;

    new_mem_idx = locator.getNeighborFromFullIndex(X, sig, &err);
    RETURN_IF_ERR;
    point_b = new_mem_idx >> 1;
    ab_link_nbr_idx = (sig_positive) ? half_lattice_index : point_b;

    real mycoeff = ((sig_positive && oddBit) || (!sig_positive && !oddBit)) ? coeff : -coeff;

    if (mu_positive) {
      ls.loadMatrixFromField(Qprev, 1 - oddBit, point_d, &colorMatX);
      ls.loadMatrixFromField(link, 1 - oddBit, mu, point_d, &ad_link);
      // compute point_c
      ls.loadMatrixFromField(oprod, oddBit, point_c, &colorMatY);
      ls.loadMatrixFromField(link, oddBit, mu, point_c, &bc_link);
      colorMatZ = conj(bc_link) * colorMatY; // okay

      if (sig_positive) {
        colorMatY = colorMatX * ad_link;
        colorMatW = colorMatZ * colorMatY;
        ls.addMatrixToField(colorMatW, oddBit, sig, half_lattice_index, Sign<oddBit>::result * mycoeff, newOprod);
      }

      if (sig_positive) {
        ls.loadMatrixFromField(link, oddBit, sig, ab_link_nbr_idx, &ab_link);
      } else {
        ls.loadMatrixFromField(link, 1 - oddBit, OPP_DIR(sig), ab_link_nbr_idx, &ab_link);
      }
      colorMatY = (sig_positive) ? ab_link * colorMatZ : conj(ab_link) * colorMatZ; // okay
      colorMatW = colorMatY * colorMatX;
      ls.addMatrixToField(colorMatW, 1 - oddBit, mu, point_d, -Sign<oddBit>::result * mycoeff, newOprod);
      colorMatW = ad_link * colorMatY;
      ls.addMatrixToField(colorMatW, 1 - oddBit, point_d, accumu_coeff, shortP); // Warning! Need to check this!
    } else {                                                                     // negative mu
      mu = OPP_DIR(mu);
      ls.loadMatrixFromField(Qprev, 1 - oddBit, point_d, &colorMatX);
      ls.loadMatrixFromField(link, oddBit, mu, half_lattice_index, &ad_link);
      ls.loadMatrixFromField(oprod, oddBit, point_c, &colorMatY);
      ls.loadMatrixFromField(link, 1 - oddBit, mu, point_b, &bc_link);

      if (sig_positive) colorMatW = colorMatX * conj(ad_link);
      colorMatZ = bc_link * colorMatY;
      if (sig_positive) {
        colorMatY = colorMatZ * colorMatW;
        ls.addMatrixToField(colorMatY, oddBit, sig, half_lattice_index, Sign<oddBit>::result * mycoeff, newOprod);
      }

      if (sig_positive) {
        ls.loadMatrixFromField(link, oddBit, sig, ab_link_nbr_idx, &ab_link);
      } else {
        ls.loadMatrixFromField(link, 1 - oddBit, OPP_DIR(sig), ab_link_nbr_idx, &ab_link);
      }

      colorMatY = (sig_positive) ? ab_link * colorMatZ : conj(ab_link) * colorMatZ; // 611
      colorMatW = conj(colorMatX) * conj(colorMatY);

      ls.addMatrixToField(colorMatW, oddBit, mu, half_lattice_index, Sign<oddBit>::result * mycoeff, newOprod);
      colorMatW = conj(ad_link) * colorMatY;
      ls.addMatrixToField(colorMatW, 1 - oddBit, point_d, accumu_coeff, shortP);
    } // end mu
  }   // allLinkKernel

  void computeAllLinkField(const int dim[4], const matrix *const oprod, const matrix *const Qprev,
                           const matrix *const *const link, int sig, int mu, real coeff, real accumu_coeff,
                           matrix *const shortP, matrix *const *const newOprod)
  {
    int volume = 1;
    for (int dir = 0; dir < 4; ++dir) volume *= dim[dir];
    const int loop_count = is_multi_gpu() ? Vh_ex : volume / 2;

    LoadStore<real> ls(volume);
#pragma omp parallel for
    for (int site = 0; site < loop_count; ++site) {
      computeAllLinkSite<0>(site, dim, oprod, Qprev, link, sig, mu, coeff, accumu_coeff, ls, shortP, newOprod);
    }
#pragma omp parallel for
    for (int site = 0; site < loop_count; ++site) {
      computeAllLinkSite<1>(site, dim, oprod, Qprev, link, sig, mu, coeff, accumu_coeff, ls, shortP, newOprod);
    }
  }

  void operator()(PathCoefficients<double> staple_coeff, const quda::GaugeField &oprod_, const quda::GaugeField &link_,
                  quda::GaugeField &newOprod_)
  {
    const auto dimArray = localDims(oprod_);
    const auto dim = dimArray.data();
    const auto oprodArray = oprod_.data_array<const matrix *>();
    const auto oprod = oprodArray.data;
    const auto linkArray = link_.data_array<const matrix *>();
    const auto link = linkArray.data;
    const auto newOprodArray = newOprod_.data_array<matrix *>();
    const auto newOprod = newOprodArray.data;

    real OneLink, ThreeSt, FiveSt, SevenSt, Lepage, coeff;
    OneLink = staple_coeff.one;
    ThreeSt = staple_coeff.three;
    FiveSt = staple_coeff.five;
    SevenSt = staple_coeff.seven;
    Lepage = staple_coeff.lepage;

    matrix *tempmat[6];
    uint64_t len = is_multi_gpu() ? (2 * Vh_ex) : (dim[0] * dim[1] * dim[2] * dim[3]);
    for (int i = 0; i < 6; i++) { tempmat[i] = static_cast<matrix *>(safe_malloc(len * sizeof(matrix))); }
    const auto Pmu = tempmat[0];
    const auto P3 = tempmat[1];
    const auto P5 = tempmat[2];
    const auto Pnumu = tempmat[3];
    const auto Qmu = tempmat[4];
    const auto Qnumu = tempmat[5];

    for (int sig = 0; sig < 4; ++sig) { computeOneLinkField(dim, oprod, sig, OneLink, newOprod); }

    // sig labels the net displacement of the staple
    for (int sig = 0; sig < 8; ++sig) {
      for (int mu = 0; mu < 8; ++mu) {
        if (mu == sig || mu == OPP_DIR(sig)) continue;

        // no, that first cast isn't a typo.
        computeMiddleLinkField(dim, reinterpret_cast<const matrix *const>(oprod), static_cast<matrix *>(NULL), link,
                               sig, mu, -ThreeSt, Pmu, P3, Qmu, newOprod);

        for (int nu = 0; nu < 8; ++nu) {
          if (nu == mu || nu == OPP_DIR(mu) || nu == sig || nu == OPP_DIR(sig)) continue;

          computeMiddleLinkField(dim, Pmu, Qmu, link, sig, nu, staple_coeff.five, Pnumu, P5, Qnumu, newOprod);

          for (int rho = 0; rho < 8; ++rho) {
            if (rho == sig || rho == OPP_DIR(sig) || rho == mu || rho == OPP_DIR(mu) || rho == nu || rho == OPP_DIR(nu)) {
              continue;
            }

            if (FiveSt != 0)
              coeff = SevenSt / FiveSt;
            else
              coeff = 0;
            computeAllLinkField(dim, Pnumu, Qnumu, link, sig, rho, staple_coeff.seven, coeff, P5, newOprod);

          } // rho

          // 5-staple: side link
          if (ThreeSt != 0)
            coeff = FiveSt / ThreeSt;
          else
            coeff = 0;
          computeSideLinkField(dim, P5, Qmu, link, sig, nu, -FiveSt, coeff, P3, newOprod);

        } // nu

        // lepage
        if (staple_coeff.lepage != 0.) {
          computeMiddleLinkField(dim, Pmu, Qmu, link, sig, mu, Lepage, static_cast<matrix *>(NULL), P5,
                                 static_cast<matrix *>(NULL), newOprod);

          if (ThreeSt != 0)
            coeff = Lepage / ThreeSt;
          else
            coeff = 0;
          computeSideLinkField(dim, P5, Qmu, link, sig, mu, -Lepage, coeff, P3, newOprod);
        } // lepage != 0

        computeSideLinkField(dim, P3, static_cast<matrix *>(NULL), link, sig, mu, ThreeSt, 0.,
                             static_cast<matrix *>(NULL), newOprod);
      } // mu
    }   // sig
    for (int i = 0; i < 6; ++i) { host_free(tempmat[i]); }

    // Need also to compute the one-link contribution
  }
};

void hisqStaplesForceCPU(const double *path_coeff, const quda::GaugeField &oprod, const quda::GaugeField &link,
                         quda::GaugeField &newOprod)
{
  checkHostRefRadius(oprod, "oprod");
  checkHostRefRadius(link, "link");
  checkHostRefRadius(newOprod, "newOprod");

  QudaPrecision precision = oprod.Precision();

  PathCoefficients<double> act_path_coeff;
  act_path_coeff.one = path_coeff[0];
  act_path_coeff.naik = path_coeff[1];
  act_path_coeff.three = path_coeff[2];
  act_path_coeff.five = path_coeff[3];
  act_path_coeff.seven = path_coeff[4];
  act_path_coeff.lepage = path_coeff[5];

  instantiate_host<HisqStaplesForce>(precision, act_path_coeff, oprod, link, newOprod);
}

template <class real> struct ComputeLongLinkField {
  using complex = std::complex<real>;
  using matrix = Matrix<3, complex>;

  template <int oddBit>
  void computeLongLinkSite(int half_lattice_index, const int dim[4], const matrix *const *const oprod,
                           const matrix *const *const link, int sig, real coeff, const LoadStore<real> &ls,
                           matrix *const *const output)
  {
    if (GOES_FORWARDS(sig)) {

      Locator<oddBit> locator(dim);

      matrix ab_link, bc_link, de_link, ef_link;
      matrix colorMatU, colorMatV, colorMatW, colorMatX, colorMatY, colorMatZ;

      int point_a, point_b, point_c, point_d, point_e;
      int idx = getIndexExtended(half_lattice_index, dim, oddBit, host_ref_R);

      int X = locator.getFullFromHalfIndex(idx);
      point_c = idx;

      int new_mem_idx = locator.getNeighborFromFullIndex(X, sig);
      point_d = new_mem_idx >> 1;

      new_mem_idx = locator.getNeighborFromFullIndex(new_mem_idx, sig);
      point_e = new_mem_idx >> 1;

      new_mem_idx = locator.getNeighborFromFullIndex(X, OPP_DIR(sig));
      point_b = new_mem_idx >> 1;

      new_mem_idx = locator.getNeighborFromFullIndex(new_mem_idx, OPP_DIR(sig));
      point_a = new_mem_idx >> 1;

      ls.loadMatrixFromField(link, oddBit, sig, point_a, &ab_link);
      ls.loadMatrixFromField(link, 1 - oddBit, sig, point_b, &bc_link);
      ls.loadMatrixFromField(link, 1 - oddBit, sig, point_d, &de_link);
      ls.loadMatrixFromField(link, oddBit, sig, point_e, &ef_link);

      ls.loadMatrixFromField(oprod, oddBit, sig, point_c, &colorMatZ);
      ls.loadMatrixFromField(oprod, 1 - oddBit, sig, point_b, &colorMatY);
      ls.loadMatrixFromField(oprod, oddBit, sig, point_a, &colorMatX);

      colorMatV = de_link * ef_link * colorMatZ - de_link * colorMatY * bc_link + colorMatX * ab_link * bc_link;

      ls.addMatrixToField(colorMatV, oddBit, sig, point_c, coeff, output);
    }
  }

  void operator()(const quda::GaugeField &oprod_, const quda::GaugeField &link_, int sig, real coeff,
                  quda::GaugeField &output_)
  {
    const auto dimArray = localDims(oprod_);
    const auto dim = dimArray.data();
    const auto oprodArray = oprod_.data_array<const matrix *>();
    const auto oprod = oprodArray.data;
    const auto linkArray = link_.data_array<const matrix *>();
    const auto link = linkArray.data;
    const auto outputArray = output_.data_array<matrix *>();
    const auto output = outputArray.data;

    int volume = 1;
    for (int dir = 0; dir < 4; ++dir) volume *= dim[dir];
    const int half_volume = volume / 2;

    LoadStore<real> ls(volume);
#pragma omp parallel for
    for (int site = 0; site < half_volume; ++site) {
      computeLongLinkSite<0>(site, dim, oprod, link, sig, coeff, ls, output);
    }
    // Loop over odd lattice sites
#pragma omp parallel for
    for (int site = 0; site < half_volume; ++site) {
      computeLongLinkSite<1>(site, dim, oprod, link, sig, coeff, ls, output);
    }
  }
};

void hisqLongLinkForceCPU(double coeff, const quda::GaugeField &oprod, const quda::GaugeField &link,
                          quda::GaugeField &newOprod)
{
  checkHostRefRadius(oprod, "oprod");
  checkHostRefRadius(link, "link");
  checkHostRefRadius(newOprod, "newOprod");

  QudaPrecision precision = oprod.Precision();

  for (int sig = 0; sig < 4; ++sig) {
    instantiate_host<ComputeLongLinkField>(precision, oprod, link, sig, coeff, newOprod);
  } // sig
}

template <class real> struct CompleteForceField {
  using complex = std::complex<real>;
  using matrix = Matrix<3, complex>;

  template <int oddBit>
  void completeForceSite(int half_lattice_index, const int dim[4], const matrix *const *const oprod,
                         const matrix *const *const link, int sig, const LoadStore<real> &ls, real *const mom)
  {
    matrix colorMatX, colorMatY, linkW;

    int idx = getIndexExtended(half_lattice_index, dim, oddBit, host_ref_R);

    ls.loadMatrixFromField(link, oddBit, sig, idx, &linkW);
    ls.loadMatrixFromField(oprod, oddBit, sig, idx, &colorMatX);

    const real coeff = (oddBit) ? -1 : 1;
    colorMatY = linkW * colorMatX;

    ls.storeMatrixToMomentumField(colorMatY, oddBit, sig, half_lattice_index, coeff, mom);
  }

  void operator()(const quda::GaugeField &oprod_, const quda::GaugeField &link_, int sig, quda::GaugeField &mom_)
  {
    const auto dimArray = localDims(oprod_);
    const auto dim = dimArray.data();
    const auto oprodArray = oprod_.data_array<const matrix *>();
    const auto oprod = oprodArray.data;
    const auto linkArray = link_.data_array<const matrix *>();
    const auto link = linkArray.data;
    const auto mom = mom_.data<real *>();

    int volume = dim[0] * dim[1] * dim[2] * dim[3];
    const int half_volume = volume / 2;
    LoadStore<real> ls(volume);

#pragma omp parallel for
    for (int site = 0; site < half_volume; ++site) { completeForceSite<0>(site, dim, oprod, link, sig, ls, mom); }
#pragma omp parallel for
    for (int site = 0; site < half_volume; ++site) { completeForceSite<1>(site, dim, oprod, link, sig, ls, mom); }
  }
};

void hisqCompleteForceCPU(const quda::GaugeField &oprod, const quda::GaugeField &link, quda::GaugeField &mom)
{
  checkHostRefRadius(oprod, "oprod");
  checkHostRefRadius(link, "link");

  QudaPrecision precision = oprod.Precision();

  for (int sig = 0; sig < 4; ++sig) {
    instantiate_host<CompleteForceField>(precision, oprod, link, sig, mom);
  } // loop over sig
}
