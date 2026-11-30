#include <complex>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <short.h>

// QUDA headers
#include <gauge_field.h>
#include <qio_field.h>

// External headers
#include "llfat_utils.h"
#include "gauge_utils.h"
#include "staggered_gauge_utils.h"
#include "host_utils.h"
#include "command_line_params.h"
#include "dslash_reference.h"

#define XUP 0
#define YUP 1
#define ZUP 2
#define TUP 3

template <typename T> using complex = std::complex<T>;

using quda::lat_dim_t;

// Staggered gauge field utils
//------------------------------------------------------

void constructStaggeredHostDeviceGaugeField(void **qdp_inlink, void **qdp_longlink_cpu, void **qdp_longlink_gpu,
                                            void **qdp_fatlink_cpu, void **qdp_fatlink_gpu, QudaGaugeParam &gauge_param,
                                            int argc, char **argv)
{
  constructStaggeredHostGaugeField(qdp_inlink, qdp_longlink_cpu, qdp_fatlink_cpu, gauge_param, argc, argv, false);

  // QUDA_STAGGERED_DSLASH follows the same codepath whether or not you
  // "compute" the fat/long links or not.
  if (dslash_type == QUDA_STAGGERED_DSLASH || dslash_type == QUDA_LAPLACE_DSLASH) {
    for (int dir = 0; dir < 4; dir++) {
      memcpy(qdp_fatlink_gpu[dir], qdp_inlink[dir], V * gauge_site_size * host_gauge_data_type_size);
      memset(qdp_longlink_gpu[dir], 0, V * gauge_site_size * host_gauge_data_type_size);
    }
  } else {
    // QUDA_ASQTAD_DSLASH
    if (compute_fatlong) {
      computeFatLongGPU(qdp_fatlink_gpu, qdp_longlink_gpu, qdp_inlink, gauge_param, host_gauge_data_type_size, n_naiks,
                        eps_naik);
    } else {
      // Not computing FatLong
      for (int dir = 0; dir < 4; dir++) {
        memcpy(qdp_fatlink_gpu[dir], qdp_inlink[dir], V * gauge_site_size * host_gauge_data_type_size);
        memcpy(qdp_longlink_gpu[dir], qdp_longlink_cpu[dir], V * gauge_site_size * host_gauge_data_type_size);
      }
    }
  }
}

void loadFatLongGaugeQuda(void *milc_fatlink, void *milc_longlink, QudaGaugeParam &gauge_param)
{
  gauge_param.type = (dslash_type == QUDA_STAGGERED_DSLASH || dslash_type == QUDA_LAPLACE_DSLASH) ?
    QUDA_SU3_LINKS :
    QUDA_ASQTAD_FAT_LINKS;

  if (dslash_type == QUDA_STAGGERED_DSLASH || dslash_type == QUDA_LAPLACE_DSLASH) {
    gauge_param.reconstruct = link_recon;
    gauge_param.reconstruct_sloppy = link_recon_sloppy;
    gauge_param.reconstruct_refinement_sloppy = link_recon_sloppy;
  } else {
    gauge_param.reconstruct = QUDA_RECONSTRUCT_NO;
    gauge_param.reconstruct_sloppy = QUDA_RECONSTRUCT_NO;
    gauge_param.reconstruct_refinement_sloppy = QUDA_RECONSTRUCT_NO;
  }
  gauge_param.reconstruct_precondition = QUDA_RECONSTRUCT_NO;

  loadGaugeQuda(milc_fatlink, &gauge_param);

  if (dslash_type == QUDA_ASQTAD_DSLASH) {
    gauge_param.type = QUDA_ASQTAD_LONG_LINKS;
    gauge_param.staggered_phase_type = QUDA_STAGGERED_PHASE_NO;
    gauge_param.reconstruct = link_recon;
    gauge_param.reconstruct_sloppy = link_recon_sloppy;
    gauge_param.reconstruct_refinement_sloppy = link_recon_sloppy;
    gauge_param.reconstruct_precondition = link_recon_precondition;
    loadGaugeQuda(milc_longlink, &gauge_param);
  }
}

template <typename su3_matrix>
void computeTwoLinkCPU(void **twolink, su3_matrix **sitelinkEx)
{
  int E[4];
  for (int dir = 0; dir < 4; ++dir) E[dir] = Z[dir] + 4;
  const int extended_volume = E[3] * E[2] * E[1] * E[0];

#pragma omp parallel for
  for (int t = 0; t < Z[3]; ++t) {
    for (int z = 0; z < Z[2]; ++z) {
      for (int y = 0; y < Z[1]; ++y) {
        for (int x = 0; x < Z[0]; ++x) {
          const int oddBit = (x + y + z + t) & 1;
          int little_index = ((((t * Z[2] + z) * Z[1] + y) * Z[0] + x) / 2) + oddBit * Vh;
          int large_index
            = (((((t + 2) * E[2] + (z + 2)) * E[1] + (y + 2)) * E[0] + x + 2) / 2) + oddBit * (extended_volume / 2);

          for (int dir = XUP; dir <= TUP; ++dir) {
            int dx[4] = {0, 0, 0, 0};
            su3_matrix *llink = ((su3_matrix *)twolink[dir]) + little_index;
            dx[dir] = 1;
            int nbr_index = neighborIndexFullLattice(E, large_index, dx);
            llfat_mult_su3_nn(sitelinkEx[dir] + large_index, sitelinkEx[dir] + nbr_index, llink);
          }
        } // x
      }   // y
    }     // z
  }       // t
  return;
}

void computeTwoLinkCPU(void **twolink, void **sitelink, QudaGaugeParam *qudaGaugeParam)
{
  lat_dim_t R = {2, 2, 2, 2};

  lat_dim_t X = {qudaGaugeParam->X[0], qudaGaugeParam->X[1], qudaGaugeParam->X[2], qudaGaugeParam->X[3]};

  exchange_cpu_sitelink_ex(X, R, sitelink, QUDA_QDP_GAUGE_ORDER, qudaGaugeParam->cpu_prec, 0, 4);

  switch (qudaGaugeParam->cpu_prec) {
  case QUDA_DOUBLE_PRECISION: {
    auto link = typed_ptr_array<su3_matrix<double> *>(sitelink);
    computeTwoLinkCPU(twolink, link.data());
    break;
  }
  case QUDA_SINGLE_PRECISION: {
    auto link = typed_ptr_array<su3_matrix<float> *>(sitelink);
    computeTwoLinkCPU(twolink, link.data());
    break;
  }
  default:
    fprintf(stderr, "ERROR: unsupported precision(%d)\n", qudaGaugeParam->cpu_prec);
    exit(1);
    break;
  }
}

#ifdef MULTI_GPU
template <typename sFloat, typename gFloat>
void staggeredTwoLinkGaussianSmear(sFloat *res, gFloat **twolink, gFloat **ghostTwolink, sFloat *spinorField,
                                   sFloat **fwd_nbr_spinor, sFloat **back_nbr_spinor, int t0, int oddBit)
{
  for (auto i = 0lu; i < Vh * stag_spinor_site_size; i++) res[i] = 0.0;

  gFloat *twolinkEven[4], *twolinkOdd[4];

  gFloat *ghostTwolinkEven[4], *ghostTwolinkOdd[4];

  for (int dir = 0; dir < 4; dir++) {
    twolinkEven[dir] = twolink[dir];
    twolinkOdd[dir]  = twolink[dir] + Vh * gauge_site_size;

    ghostTwolinkEven[dir] = ghostTwolink ? ghostTwolink[dir] : nullptr;
    ghostTwolinkOdd[dir]  = ghostTwolink ? ghostTwolink[dir] + 3 * (faceVolume[dir] / 2) * gauge_site_size : nullptr;
  }

  {
#pragma omp parallel for
    for (int i = 0; i < Vh; i++) {
      // Get local time-slice index:
      const int local_t = i / Vsh_t;
      const int glob_t = quda::comm_coord(3) * Z[3] + local_t;

      if (glob_t != t0) continue;

      int offset = stag_spinor_site_size * i;

      for (int dir = 0; dir < 8; dir++) {

        const int nFace = 3;//3->2??
        const gFloat *twolnk
          = gaugeLink(i, dir, oddBit, twolinkEven, twolinkOdd, ghostTwolinkEven, ghostTwolinkOdd, 3, 2); //?

        const sFloat *second_neighbor_spinor = spinorNeighbor_5d<QUDA_4D_PC>(
          i, dir, oddBit, spinorField, fwd_nbr_spinor, back_nbr_spinor, 2, nFace, stag_spinor_site_size);

        sFloat gaugedSpinor[stag_spinor_site_size];

        if (dir % 2 == 0) {
        
          su3Mul(gaugedSpinor, twolnk, second_neighbor_spinor);
          sum(&res[offset], &res[offset], gaugedSpinor, stag_spinor_site_size);
         
        } else {
          su3Tmul(gaugedSpinor,twolnk, second_neighbor_spinor);
          
          sum(&res[offset], &res[offset], gaugedSpinor, stag_spinor_site_size);
          
        }
      }
    } // 4-d volume
  }   // right-hand-side
  return;
}

void staggeredTwoLinkGaussianSmear(quda::ColorSpinorField &out, void *qdp_twolnk[], const quda::GaugeField &twolnk,
                                   quda::ColorSpinorField &in, QudaGaugeParam * /*qudaGaugeParam*/,
                                   QudaInvertParam * /*inv_param*/, const int oddBit, const double /*width*/,
                                   const int t0, QudaPrecision prec)
{
  QudaParity otherparity = QUDA_INVALID_PARITY;
  if (oddBit == QUDA_EVEN_PARITY) {
    otherparity = QUDA_ODD_PARITY;
  } else if (oddBit == QUDA_ODD_PARITY) {
    otherparity = QUDA_EVEN_PARITY;
  } else {
    errorQuda("Full parity not supported");
  }
  const int nFace = 3;

  in.exchangeGhost(otherparity, nFace, 0/*daggerBit*/);

  if (prec == QUDA_DOUBLE_PRECISION) {
    auto link = typed_ptr_array<double *>(qdp_twolnk);
    auto ghost = typed_ptr_array<double *>(twolnk.Ghost());
    auto fwd_nbr_spinor = typed_ptr_array<double *>(in.fwdGhostFaceBuffer);
    auto back_nbr_spinor = typed_ptr_array<double *>(in.backGhostFaceBuffer);
    staggeredTwoLinkGaussianSmear((double *)out.data(), link.data(), ghost.data(), (double *)in.data(),
                                  fwd_nbr_spinor.data(), back_nbr_spinor.data(), t0, oddBit);
  } else {
    auto link = typed_ptr_array<float *>(qdp_twolnk);
    auto ghost = typed_ptr_array<float *>(twolnk.Ghost());
    auto fwd_nbr_spinor = typed_ptr_array<float *>(in.fwdGhostFaceBuffer);
    auto back_nbr_spinor = typed_ptr_array<float *>(in.backGhostFaceBuffer);
    staggeredTwoLinkGaussianSmear((float *)out.data(), link.data(), ghost.data(), (float *)in.data(),
                                  fwd_nbr_spinor.data(), back_nbr_spinor.data(), t0, oddBit);
  }
  return;
}
#else
void staggeredTwoLinkGaussianSmear(quda::ColorSpinorField &, void **, const quda::GaugeField &, quda::ColorSpinorField &,
                                   QudaGaugeParam *, QudaInvertParam *, const int, const double, const int, QudaPrecision)
{}
#endif

void constructStaggeredTestSpinorParam(quda::ColorSpinorParam *cs_param, const QudaInvertParam *inv_param,
                                       const QudaGaugeParam *gauge_param)
{
  // Lattice vector spacetime/colour/spin/parity properties
  cs_param->nColor = 3;
  cs_param->nSpin = 1;
  cs_param->nDim = 4;
  for (int d = 0; d < 4; d++) cs_param->x[d] = gauge_param->X[d];
  bool pc = is_pc_solution(inv_param->solution_type);
  if (pc) cs_param->x[0] /= 2;
  cs_param->pc_type = QUDA_4D_PC;
  cs_param->siteSubset = pc ? QUDA_PARITY_SITE_SUBSET : QUDA_FULL_SITE_SUBSET;

  // Lattice vector data properties
  cs_param->setPrecision(inv_param->cpu_prec);
  cs_param->siteOrder = QUDA_EVEN_ODD_SITE_ORDER;
  cs_param->fieldOrder = QUDA_SPACE_SPIN_COLOR_FIELD_ORDER;
  cs_param->gammaBasis = inv_param->gamma_basis;
  cs_param->create = QUDA_ZERO_FIELD_CREATE;
  cs_param->location = QUDA_CPU_FIELD_LOCATION;
}

// data reordering routines
template <typename Out, typename In> void reorderQDPtoMILC(Out *milc_out, void *const *qdp_in_, int V, int siteSize)
{
  const auto qdp_in = typed_ptr_array<const In *>(qdp_in_);
#pragma omp parallel for
  for (int i = 0; i < V; i++) {
    for (int dir = 0; dir < 4; dir++) {
      for (int j = 0; j < siteSize; j++) {
        milc_out[(i * 4 + dir) * siteSize + j] = static_cast<Out>(qdp_in[dir][i * siteSize + j]);
      }
    }
  }
}

void reorderQDPtoMILC(void *milc_out, void **qdp_in, int V, int siteSize, QudaPrecision out_precision,
                      QudaPrecision in_precision)
{
  if (out_precision == QUDA_SINGLE_PRECISION) {
    if (in_precision == QUDA_SINGLE_PRECISION) {
      reorderQDPtoMILC<float, float>((float *)milc_out, qdp_in, V, siteSize);
    } else if (in_precision == QUDA_DOUBLE_PRECISION) {
      reorderQDPtoMILC<float, double>((float *)milc_out, qdp_in, V, siteSize);
    }
  } else if (out_precision == QUDA_DOUBLE_PRECISION) {
    if (in_precision == QUDA_SINGLE_PRECISION) {
      reorderQDPtoMILC<double, float>((double *)milc_out, qdp_in, V, siteSize);
    } else if (in_precision == QUDA_DOUBLE_PRECISION) {
      reorderQDPtoMILC<double, double>((double *)milc_out, qdp_in, V, siteSize);
    }
  }
}

template <typename Out, typename In> void reorderMILCtoQDP(void *const *qdp_out_, In *milc_in, int V, int siteSize)
{
  const auto qdp_out = typed_ptr_array<Out *>(qdp_out_);
#pragma omp parallel for
  for (int i = 0; i < V; i++) {
    for (int dir = 0; dir < 4; dir++) {
      for (int j = 0; j < siteSize; j++) {
        qdp_out[dir][i * siteSize + j] = static_cast<Out>(milc_in[(i * 4 + dir) * siteSize + j]);
      }
    }
  }
}

void reorderMILCtoQDP(void **qdp_out, void *milc_in, int V, int siteSize, QudaPrecision out_precision,
                      QudaPrecision in_precision)
{
  if (out_precision == QUDA_SINGLE_PRECISION) {
    if (in_precision == QUDA_SINGLE_PRECISION) {
      reorderMILCtoQDP<float, float>(qdp_out, (float *)milc_in, V, siteSize);
    } else if (in_precision == QUDA_DOUBLE_PRECISION) {
      reorderMILCtoQDP<float, double>(qdp_out, (double *)milc_in, V, siteSize);
    }
  } else if (out_precision == QUDA_DOUBLE_PRECISION) {
    if (in_precision == QUDA_SINGLE_PRECISION) {
      reorderMILCtoQDP<double, float>(qdp_out, (float *)milc_in, V, siteSize);
    } else if (in_precision == QUDA_DOUBLE_PRECISION) {
      reorderMILCtoQDP<double, double>(qdp_out, (double *)milc_in, V, siteSize);
    }
  }
}
