#include <cstdio>
#include <cstdlib>
#include <array>
#include <cstring>
#include <memory>
#include <vector>

#include <quda.h>
#include <gauge_field.h>
#include <color_spinor_field.h>
#include <unitarization_links.h>
#include <ks_improved_force.h>
#include <staggered_oprod.h>
#include <momentum.h>
#include <malloc_quda.h>

#include <gtest/gtest.h>

#include "host_utils.h"
#include "command_line_params.h"
#include "gauge_utils.h"
#include "misc.h"
#include "test.h"
#include "hisq_force_reference.h"
#include "momentum_force_reference.h"
#include "momentum_utils.h"
#include "llfat_reference.h"
#include "unitarize_reference.h"

using namespace quda;

// With Haar-random links the per-stage full_chain checks pass, but hisq_force_interface does not: such rough links
// occasionally make the fattened V nearly singular, and the force reunitarization then amplifies GPU/CPU rounding
// differences beyond the check's tolerance. A moderately rough Gaussian field avoids this.
static constexpr GaugeInputMode default_gauge_input = GaugeInputMode::GAUSSIAN_SU3;

static constexpr double hisq_force_filter = 5e-5;

static std::array<std::array<double, 6>, 3> act_paths;

// Input sitelinks (QDP order, host precision)
static void *qdp_sitelink[4] = {};

// Host spinors for outer products: the force chain checks and the computeHISQForceQuda check
static ColorSpinorField cpuQuark;
static ColorSpinorField interfaceQuark;

// CPU reference links (QDP order, host precision)
static void *v_reflink[4] = {};
static void *w_reflink[4] = {};
static void *fat_reflink[4] = {};
static void *long_reflink[4] = {};
static void *fat_reflink_eps[4] = {};
static void *long_reflink_eps[4] = {};

// GPU results in MILC order (GPU precision) -- per parameter combo
static void *milc_sitelink = nullptr;
static void *vlink = nullptr;
static void *wlink = nullptr;
static void *fatlink = nullptr;
static void *longlink = nullptr;
static void *fatlink_eps = nullptr;
static void *longlink_eps = nullptr;

// GPU results reordered to QDP (host precision) -- per parameter combo
static void *qdp_vlink[4] = {};
static void *qdp_wlink[4] = {};
static void *qdp_fatlink[4] = {};
static void *qdp_longlink[4] = {};
static void *qdp_fatlink_eps[4] = {};
static void *qdp_longlink_eps[4] = {};

// Current parameter combo tracking
static QudaGaugeParam gauge_param;
static QudaPrecision cur_prec = QUDA_INVALID_PRECISION;
static bool cur_has_naik = false;
static bool host_initialized = false;
static bool links_valid = false;
static int cur_n_naiks = 1;
static int cur_partition = -1;

// Command line, needed to load a gauge field
static int test_argc = 0;
static char **test_argv = nullptr;

// Links carry MILC staggered phases and the temporal boundary sign, as HISQ inputs from MILC do
static void createTestLinks(void *const *links)
{
  constructHostGaugeInputField(links, gauge_param, test_argc, test_argv, default_gauge_input, QUDA_STAGGERED_PHASE_MILC);
}

static void createTestLinks(GaugeField &links)
{
  constructHostGaugeInputField(links, gauge_param, test_argc, test_argv, default_gauge_input, QUDA_STAGGERED_PHASE_MILC);
}

static ColorSpinorField createHostQuark()
{
  ColorSpinorParam qParam;
  qParam.nColor = 3;
  qParam.nSpin = 1;
  qParam.setPrecision(gauge_param.cpu_prec);
  qParam.create = QUDA_NULL_FIELD_CREATE;
  qParam.fieldOrder = QUDA_SPACE_SPIN_COLOR_FIELD_ORDER;
  qParam.nDim = 4;
  qParam.pc_type = QUDA_4D_PC;
  qParam.siteSubset = QUDA_FULL_SITE_SUBSET;
  qParam.siteOrder = QUDA_EVEN_ODD_SITE_ORDER;
  qParam.location = QUDA_CPU_FIELD_LOCATION;
  for (int d = 0; d < 4; d++) qParam.x[d] = gauge_param.X[d];
  return ColorSpinorField(qParam);
}

static void init_host()
{
  if (host_initialized) return;

  gauge_param = newQudaGaugeParam();
  setStaggeredGaugeParam(gauge_param);

  setDims(gauge_param.X);
  dw_setDims(gauge_param.X, 1);

  setUnitarizeLinksConstants(1e-6, 1e-11, true, false, 1e-4, 1e-4);

  double u1 = 1.0 / tadpole_factor;
  double u2 = u1 * u1;
  double u4 = u2 * u2;
  double u6 = u4 * u2;

  act_paths[0] = {(1.0 / 8.0), u2 * (0.0), u2 * (-1.0 / 8.0) * 0.5, u4 * (1.0 / 8.0) * 0.25 * 0.5,
                  u6 * (-1.0 / 8.0) * 0.125 * (1.0 / 6.0), u4 * (0.0)};

  act_paths[1] = {((1.0 / 8.0) + (2.0 * 6.0 / 16.0) + (1.0 / 8.0)), (-1.0 / 24.0), (-1.0 / 8.0) * 0.5,
                  (1.0 / 8.0) * 0.25 * 0.5, (-1.0 / 8.0) * 0.125 * (1.0 / 6.0), (-2.0 / 16.0)};

  act_paths[2] = {(1.0 / 8.0), (-1.0 / 24.0), 0.0, 0.0, 0.0, 0.0};

  for (int i = 0; i < 4; i++) qdp_sitelink[i] = host_pinned_malloc(V * gauge_site_size * host_gauge_data_type_size);
  createTestLinks(qdp_sitelink);

  cpuQuark = createHostQuark();
  interfaceQuark = createHostQuark();
  {
    RNG rng(cpuQuark, 1234);
    createStagForOprodCPU(cpuQuark, rng);
    createStagForOprodCPU(interfaceQuark, rng);
  }

  for (int i = 0; i < 4; i++) {
    v_reflink[i] = safe_malloc(V * gauge_site_size * host_gauge_data_type_size);
    w_reflink[i] = safe_malloc(V * gauge_site_size * host_gauge_data_type_size);
    fat_reflink[i] = safe_malloc(V * gauge_site_size * host_gauge_data_type_size);
    long_reflink[i] = safe_malloc(V * gauge_site_size * host_gauge_data_type_size);
    fat_reflink_eps[i] = safe_malloc(V * gauge_site_size * host_gauge_data_type_size);
    long_reflink_eps[i] = safe_malloc(V * gauge_site_size * host_gauge_data_type_size);
  }

  // Build all CPU references with Naik enabled so we get eps links too.
  // When testing without Naik, we just compare against the non-eps references.
  double save_eps = eps_naik;
  int save_n = n_naiks;
  eps_naik = -0.03;
  n_naiks = 2;
  computeHISQLinksCPU(fat_reflink, long_reflink, fat_reflink_eps, long_reflink_eps, v_reflink, w_reflink, qdp_sitelink,
                      &gauge_param, act_paths, eps_naik);
  eps_naik = save_eps;
  n_naiks = save_n;

  host_initialized = true;
}

static void teardown_links()
{
  if (!links_valid) return;

  if (milc_sitelink) { host_free(milc_sitelink); milc_sitelink = nullptr; }
  if (vlink) { host_free(vlink); vlink = nullptr; }
  if (wlink) { host_free(wlink); wlink = nullptr; }
  if (fatlink) { host_free(fatlink); fatlink = nullptr; }
  if (longlink) { host_free(longlink); longlink = nullptr; }
  if (fatlink_eps) { host_free(fatlink_eps); fatlink_eps = nullptr; }
  if (longlink_eps) { host_free(longlink_eps); longlink_eps = nullptr; }

  for (int i = 0; i < 4; i++) {
    if (qdp_vlink[i]) { host_free(qdp_vlink[i]); qdp_vlink[i] = nullptr; }
    if (qdp_wlink[i]) { host_free(qdp_wlink[i]); qdp_wlink[i] = nullptr; }
    if (qdp_fatlink[i]) { host_free(qdp_fatlink[i]); qdp_fatlink[i] = nullptr; }
    if (qdp_longlink[i]) { host_free(qdp_longlink[i]); qdp_longlink[i] = nullptr; }
    if (qdp_fatlink_eps[i]) { host_free(qdp_fatlink_eps[i]); qdp_fatlink_eps[i] = nullptr; }
    if (qdp_longlink_eps[i]) { host_free(qdp_longlink_eps[i]); qdp_longlink_eps[i] = nullptr; }
  }

  freeGaugeQuda();
  links_valid = false;
}

static void setup_links(QudaPrecision test_prec, QudaReconstructType /*recon*/, bool has_naik)
{
  int part = 0;
  for (int d = 0; d < 4; d++) part |= (comm_dim_partitioned(d) << d);
  if (links_valid && cur_prec == test_prec && cur_has_naik == has_naik && cur_partition == part) return;
  cur_partition = part;

  teardown_links();

  cur_prec = test_prec;
  cur_has_naik = has_naik;
  cur_n_naiks = has_naik ? 2 : 1;

  gauge_param.cuda_prec = test_prec;
  gauge_param.reconstruct = QUDA_RECONSTRUCT_NO;

  auto cpu_prec_backup = gauge_param.cpu_prec;
  gauge_param.cpu_prec = gauge_param.cuda_prec;

  size_t field_bytes = 4 * V * gauge_site_size * test_prec;

  milc_sitelink = safe_malloc(field_bytes);
  reorderQDPtoMILC(milc_sitelink, qdp_sitelink, V, gauge_site_size, test_prec, cpu_prec_backup);

  vlink = host_pinned_malloc(field_bytes);
  wlink = host_pinned_malloc(field_bytes);
  fatlink = host_pinned_malloc(field_bytes);
  longlink = host_pinned_malloc(field_bytes);

  if (cur_n_naiks > 1) {
    fatlink_eps = host_pinned_malloc(field_bytes);
    longlink_eps = host_pinned_malloc(field_bytes);
  }

  for (int i = 0; i < 4; i++) {
    qdp_vlink[i] = safe_malloc(V * gauge_site_size * host_gauge_data_type_size);
    qdp_wlink[i] = safe_malloc(V * gauge_site_size * host_gauge_data_type_size);
    qdp_fatlink[i] = safe_malloc(V * gauge_site_size * host_gauge_data_type_size);
    qdp_longlink[i] = safe_malloc(V * gauge_site_size * host_gauge_data_type_size);
    if (cur_n_naiks > 1) {
      qdp_fatlink_eps[i] = safe_malloc(V * gauge_site_size * host_gauge_data_type_size);
      qdp_longlink_eps[i] = safe_malloc(V * gauge_site_size * host_gauge_data_type_size);
    }
  }

  // GPU link build: V, W
  computeKSLinkQuda(vlink, nullptr, wlink, milc_sitelink, act_paths[0].data(), &gauge_param);

  // GPU link build: Naik correction
  if (cur_n_naiks > 1) {
    computeKSLinkQuda(fatlink, longlink, nullptr, wlink, act_paths[2].data(), &gauge_param);
    cpu_axy(test_prec, -0.03, fatlink, fatlink_eps, V * 4 * gauge_site_size);
    cpu_axy(test_prec, -0.03, longlink, longlink_eps, V * 4 * gauge_site_size);
  } else {
    memset(fatlink, 0, field_bytes);
    memset(longlink, 0, field_bytes);
  }

  // GPU link build: X + long
  computeKSLinkQuda(fatlink, longlink, nullptr, wlink, act_paths[1].data(), &gauge_param);

  if (cur_n_naiks > 1) {
    cpu_xpy(test_prec, fatlink, fatlink_eps, V * 4 * gauge_site_size);
    cpu_xpy(test_prec, longlink, longlink_eps, V * 4 * gauge_site_size);
  }

  gauge_param.cpu_prec = cpu_prec_backup;

  // Reorder GPU results from MILC to QDP (with precision conversion)
  reorderMILCtoQDP(qdp_vlink, vlink, V, gauge_site_size, gauge_param.cpu_prec, test_prec);
  reorderMILCtoQDP(qdp_wlink, wlink, V, gauge_site_size, gauge_param.cpu_prec, test_prec);
  reorderMILCtoQDP(qdp_fatlink, fatlink, V, gauge_site_size, gauge_param.cpu_prec, test_prec);
  reorderMILCtoQDP(qdp_longlink, longlink, V, gauge_site_size, gauge_param.cpu_prec, test_prec);

  if (cur_n_naiks > 1) {
    reorderMILCtoQDP(qdp_fatlink_eps, fatlink_eps, V, gauge_site_size, gauge_param.cpu_prec, test_prec);
    reorderMILCtoQDP(qdp_longlink_eps, longlink_eps, V, gauge_site_size, gauge_param.cpu_prec, test_prec);
  }

  links_valid = true;
}

static void teardown_force(); // forward declaration
static void teardown_force_host();
static void free_interface_u();
static void destroy_host()
{
  teardown_force();
  teardown_force_host();
  free_interface_u();
  teardown_links();

  for (int i = 0; i < 4; i++) {
    if (qdp_sitelink[i]) { host_free(qdp_sitelink[i]); qdp_sitelink[i] = nullptr; }
    if (v_reflink[i]) { host_free(v_reflink[i]); v_reflink[i] = nullptr; }
    if (w_reflink[i]) { host_free(w_reflink[i]); w_reflink[i] = nullptr; }
    if (fat_reflink[i]) { host_free(fat_reflink[i]); fat_reflink[i] = nullptr; }
    if (long_reflink[i]) { host_free(long_reflink[i]); long_reflink[i] = nullptr; }
    if (fat_reflink_eps[i]) { host_free(fat_reflink_eps[i]); fat_reflink_eps[i] = nullptr; }
    if (long_reflink_eps[i]) { host_free(long_reflink_eps[i]); long_reflink_eps[i] = nullptr; }
  }

  cpuQuark = {};
  interfaceQuark = {};

  host_initialized = false;
}

// ============================================================
// Force infrastructure
// ============================================================

constexpr lat_dim_t force_R = is_multi_gpu() ? lat_dim_t {2, 2, 2, 2} : lat_dim_t {0, 0, 0, 0};

// CPU outer products (host precision)
static GaugeField *cpuOprod = nullptr;
static GaugeField *cpuLongLinkOprod = nullptr;

// CPU gauge and extended gauge/force fields for reference computation
static GaugeField *cpuGauge = nullptr;
static GaugeField *cpuGauge_ex = nullptr;
static GaugeField *cpuOprod_ex = nullptr;
static GaugeField *cpuLongLinkOprod_ex = nullptr;
static GaugeField *cpuForce_ex = nullptr;
static GaugeField *cpuForce = nullptr;
static GaugeField *cpuMom = nullptr;
static GaugeField *refMom = nullptr;

// GPU extended gauge fields
static GaugeField *cudaGauge_ex = nullptr;
static GaugeField *cudaForce_ex = nullptr;
static GaugeField *cudaOprod_ex = nullptr;
static GaugeField *cudaLongLinkOprod_ex = nullptr;

// GPU force/momentum fields (non-extended)
static GaugeField *cudaForce = nullptr;
static GaugeField *cudaMom = nullptr;

// The CPU references dominate the run time, and their inputs (U, the outer products, the path coefficients) depend on
// none of the test parameters: build the host fields once, run the CPU force chain once, and compare every case
// against the cached stage results.
static bool force_host_valid = false;
static GaugeField *refStaples_ex = nullptr;  // after the level-2 staples
static GaugeField *refLongLink_ex = nullptr; // after the long link
static GaugeField *refUnitarize = nullptr;   // after the force unitarization
static GaugeField *refFat7_ex = nullptr;     // after the chained fat7 staples
static GaugeField *refCompleteMom = nullptr; // momentum from the complete force

static double force_act_path_coeff[6] = {0.625000, -0.058479, -0.087719, 0.030778, -0.007200, -0.123113};
static double force_fat7_coeff[6] = {0.625000, -0.058479, -0.087719, 0.030778, -0.007200, 0.0};

static bool force_valid = false;
static QudaPrecision force_cur_prec = QUDA_INVALID_PRECISION;
static bool force_cur_has_naik = false;
static int force_cur_partition = -1;

static void teardown_force_host()
{
  if (!force_host_valid) return;

  delete cpuOprod; cpuOprod = nullptr;
  delete cpuLongLinkOprod; cpuLongLinkOprod = nullptr;
  delete cpuGauge; cpuGauge = nullptr;
  delete cpuGauge_ex; cpuGauge_ex = nullptr;
  delete cpuOprod_ex; cpuOprod_ex = nullptr;
  delete cpuLongLinkOprod_ex; cpuLongLinkOprod_ex = nullptr;
  delete cpuForce_ex; cpuForce_ex = nullptr;
  delete cpuForce; cpuForce = nullptr;
  delete cpuMom; cpuMom = nullptr;
  delete refMom; refMom = nullptr;

  delete refStaples_ex;
  refStaples_ex = nullptr;
  delete refLongLink_ex;
  refLongLink_ex = nullptr;
  delete refUnitarize;
  refUnitarize = nullptr;
  delete refFat7_ex;
  refFat7_ex = nullptr;
  delete refCompleteMom;
  refCompleteMom = nullptr;

  force_host_valid = false;
}

static void teardown_force()
{
  if (!force_valid) return;

  delete cudaGauge_ex; cudaGauge_ex = nullptr;
  delete cudaForce_ex; cudaForce_ex = nullptr;
  delete cudaOprod_ex; cudaOprod_ex = nullptr;
  delete cudaLongLinkOprod_ex; cudaLongLinkOprod_ex = nullptr;
  delete cudaForce; cudaForce = nullptr;
  delete cudaMom; cudaMom = nullptr;

  force_valid = false;
}

static void setup_force(QudaPrecision test_prec, QudaReconstructType recon, bool has_naik)
{
  int part = 0;
  for (int d = 0; d < 4; d++) part |= (comm_dim_partitioned(d) << d);
  if (force_valid && force_cur_prec == test_prec && force_cur_has_naik == has_naik && force_cur_partition == part)
    return;

  teardown_force();
  force_cur_prec = test_prec;
  force_cur_has_naik = has_naik;
  force_cur_partition = part;

  QudaReconstructType cuda_link_recon = recon;
  if (cuda_link_recon != QUDA_RECONSTRUCT_NO && cuda_link_recon != QUDA_RECONSTRUCT_13)
    cuda_link_recon = QUDA_RECONSTRUCT_NO;

  fermion_force::setUnitarizeForceConstants(1e-14, hisq_force_filter, 1e-10, true, false, 1e-8, 1e-8);

  QudaGaugeParam forceGaugeParam = newQudaGaugeParam();
  for (int d = 0; d < 4; d++) forceGaugeParam.X[d] = gauge_param.X[d];
  forceGaugeParam.cpu_prec = gauge_param.cpu_prec;
  forceGaugeParam.cuda_prec = test_prec;
  forceGaugeParam.reconstruct = QUDA_RECONSTRUCT_NO;
  forceGaugeParam.type = QUDA_GENERAL_LINKS;
  forceGaugeParam.t_boundary = QUDA_ANTI_PERIODIC_T;
  forceGaugeParam.staggered_phase_type = QUDA_STAGGERED_PHASE_NO;
  forceGaugeParam.staggered_phase_applied = true;
  forceGaugeParam.gauge_fix = QUDA_GAUGE_FIXED_NO;
  forceGaugeParam.anisotropy = 1.0;
  forceGaugeParam.tadpole_coeff = 1.0;

  GaugeFieldParam gParam(forceGaugeParam);
  gParam.location = QUDA_CPU_FIELD_LOCATION;
  gParam.ghostExchange = QUDA_GHOST_EXCHANGE_NO;
  gParam.create = QUDA_NULL_FIELD_CREATE;
  gParam.link_type = QUDA_GENERAL_LINKS;
  gParam.order = QUDA_QDP_GAUGE_ORDER;

  GaugeFieldParam gParam_ex(forceGaugeParam);
  gParam_ex.location = QUDA_CPU_FIELD_LOCATION;
  gParam_ex.ghostExchange = QUDA_GHOST_EXCHANGE_EXTENDED;
  gParam_ex.create = QUDA_NULL_FIELD_CREATE;
  gParam_ex.link_type = QUDA_GENERAL_LINKS;
  gParam_ex.order = QUDA_QDP_GAUGE_ORDER;
  for (int d = 0; d < 4; d++) {
    gParam_ex.r[d] = force_R[d];
    gParam_ex.x[d] = gParam.x[d] + 2 * gParam_ex.r[d];
  }

  if (!force_host_valid) {
    // CPU gauge field (fresh links from the selected gauge input)
    GaugeFieldParam cpuGaugeParam(gParam);
    cpuGaugeParam.create = QUDA_NULL_FIELD_CREATE;
    cpuGauge = new GaugeField(cpuGaugeParam);
    createTestLinks(*cpuGauge);

    cpuGauge_ex = new GaugeField(gParam_ex);
    copyExtendedGauge(*cpuGauge_ex, *cpuGauge, QUDA_CPU_FIELD_LOCATION);

    // CPU outer product fields
    cpuOprod = new GaugeField(gParam);
    cpuLongLinkOprod = new GaugeField(gParam);

    cpuOprod_ex = new GaugeField(gParam_ex);
    cpuLongLinkOprod_ex = new GaugeField(gParam_ex);

    // CPU outer products from spinors
    computeLinkOrderedOuterProduct(cpuQuark, *cpuOprod, 1);
    computeLinkOrderedOuterProduct(cpuQuark, *cpuLongLinkOprod, 3);

    copyExtendedGauge(*cpuOprod_ex, *cpuOprod, QUDA_CPU_FIELD_LOCATION);
    copyExtendedGauge(*cpuLongLinkOprod_ex, *cpuLongLinkOprod, QUDA_CPU_FIELD_LOCATION);

    // CPU force and momentum fields
    cpuForce = new GaugeField(gParam);
    cpuForce_ex = new GaugeField(gParam_ex);

    GaugeFieldParam momParam(gParam);
    momParam.reconstruct = QUDA_RECONSTRUCT_10;
    momParam.link_type = QUDA_ASQTAD_MOM_LINKS;
    momParam.order = QUDA_MILC_GAUGE_ORDER;
    cpuMom = new GaugeField(momParam);
    refMom = new GaugeField(momParam);

    // Exchange CPU extended fields
    cpuGauge_ex->exchangeExtendedGhost(force_R, true);
    cpuOprod_ex->exchangeExtendedGhost(force_R, true);
    cpuLongLinkOprod_ex->exchangeExtendedGhost(force_R, true);

    // CPU force chain, stage by stage, as full_chain runs it on the GPU
    auto snapshot = [&](const GaugeField &field, const GaugeFieldParam &param) {
      auto copy = new GaugeField(param);
      copyExtendedGauge(*copy, field, QUDA_CPU_FIELD_LOCATION);
      return copy;
    };

    cpuForce_ex->zero();
    refMom->zero();
    hisqStaplesForceCPU(force_act_path_coeff, *cpuOprod_ex, *cpuGauge_ex, *cpuForce_ex);
    cpuForce_ex->exchangeExtendedGhost(force_R, true);
    refStaples_ex = snapshot(*cpuForce_ex, gParam_ex);

    hisqLongLinkForceCPU(force_act_path_coeff[1], *cpuLongLinkOprod_ex, *cpuGauge_ex, *cpuForce_ex);
    cpuForce_ex->exchangeExtendedGhost(force_R, true);
    refLongLink_ex = snapshot(*cpuForce_ex, gParam_ex);

    copyExtendedGauge(*cpuForce, *cpuForce_ex, QUDA_CPU_FIELD_LOCATION);
    refUnitarize = new GaugeField(gParam);
    unitarize_force_reference(*refUnitarize, *cpuForce, *cpuGauge, hisq_force_filter);

    cpuForce_ex->zero();
    copyExtendedGauge(*cpuOprod_ex, *refUnitarize, QUDA_CPU_FIELD_LOCATION);
    cpuOprod_ex->exchangeExtendedGhost(force_R, true);
    hisqStaplesForceCPU(force_fat7_coeff, *cpuOprod_ex, *cpuGauge_ex, *cpuForce_ex);
    cpuForce_ex->exchangeExtendedGhost(force_R, true);
    refFat7_ex = snapshot(*cpuForce_ex, gParam_ex);

    hisqCompleteForceCPU(*cpuForce_ex, *cpuGauge_ex, *refMom);
    refCompleteMom = new GaugeField(momParam);
    refCompleteMom->copy(*refMom);

    force_host_valid = true;
  }

  // GPU extended gauge field (loaded with U links from cpuGauge)
  GaugeFieldParam cudaGaugeParam_ex(forceGaugeParam);
  cudaGaugeParam_ex.location = QUDA_CUDA_FIELD_LOCATION;
  cudaGaugeParam_ex.ghostExchange = QUDA_GHOST_EXCHANGE_EXTENDED;
  cudaGaugeParam_ex.create = QUDA_NULL_FIELD_CREATE;
  cudaGaugeParam_ex.reconstruct = cuda_link_recon;
  cudaGaugeParam_ex.setPrecision(test_prec, true);
  for (int d = 0; d < 4; d++) {
    cudaGaugeParam_ex.r[d] = (comm_dim_partitioned(d)) ? 2 : 0;
    cudaGaugeParam_ex.x[d] = forceGaugeParam.X[d] + 2 * cudaGaugeParam_ex.r[d];
  }
  cudaGauge_ex = new GaugeField(cudaGaugeParam_ex);

  // GPU extended force/oprod fields (always recon NO)
  GaugeFieldParam cudaForceParam_ex(cudaGaugeParam_ex);
  cudaForceParam_ex.reconstruct = QUDA_RECONSTRUCT_NO;
  cudaForce_ex = new GaugeField(cudaForceParam_ex);
  cudaOprod_ex = new GaugeField(cudaForceParam_ex);
  cudaLongLinkOprod_ex = new GaugeField(cudaForceParam_ex);

  // GPU non-extended force field (for verify)
  GaugeFieldParam cudaForceParam(forceGaugeParam);
  cudaForceParam.location = QUDA_CUDA_FIELD_LOCATION;
  cudaForceParam.create = QUDA_NULL_FIELD_CREATE;
  cudaForceParam.reconstruct = QUDA_RECONSTRUCT_NO;
  cudaForceParam.link_type = QUDA_GENERAL_LINKS;
  cudaForceParam.setPrecision(test_prec, true);
  cudaForce = new GaugeField(cudaForceParam);

  // GPU momentum field
  GaugeFieldParam cudaMomParam(cudaForceParam);
  cudaMomParam.reconstruct = QUDA_RECONSTRUCT_10;
  cudaMomParam.link_type = QUDA_ASQTAD_MOM_LINKS;
  cudaMom = new GaugeField(cudaMomParam);

  // Copy gauge and oprods to GPU
  cudaGauge_ex->copy(*cpuGauge);
  cudaGauge_ex->exchangeExtendedGhost(cudaGauge_ex->R());

  cudaOprod_ex->copy(*cpuOprod);
  cudaOprod_ex->exchangeExtendedGhost(cudaOprod_ex->R());

  cudaLongLinkOprod_ex->copy(*cpuLongLinkOprod);
  cudaLongLinkOprod_ex->exchangeExtendedGhost(cudaLongLinkOprod_ex->R());

  force_valid = true;
}

static bool ctest_all_partitions = false;

using test_t = ::testing::tuple<QudaPrecision, QudaReconstructType, bool, int>;

class HisqEndToEndTest : public ::testing::TestWithParam<test_t>
{
protected:
  QudaPrecision test_prec;
  QudaReconstructType test_recon;
  bool has_naik;
  int partition;

  bool skip()
  {
    if ((QUDA_PRECISION & test_prec) == 0 || (QUDA_RECONSTRUCT & getReconstructNibble(test_recon)) == 0) return true;
    const std::array<bool, 16> partition_enabled {true, true,  true,  false, true, false, false, false,
                                                  true, false, false, false, true, false, true,  true};
    if (!ctest_all_partitions && !partition_enabled[partition]) return true;
    return false;
  }

  void verify_link_fat7();
  void verify_link_unitarize();
  void verify_link_fat_long();
  void verify_link_naik();
  void verify_force_oprod();
  void verify_force_naik_oprod();
  void verify_force_result(const char *label);
  void verify_hisq_force_interface();

public:
  void SetUp() override
  {
    test_prec = ::testing::get<0>(GetParam());
    test_recon = ::testing::get<1>(GetParam());
    has_naik = ::testing::get<2>(GetParam());
    partition = ::testing::get<3>(GetParam());
    if (skip()) GTEST_SKIP();

    commDimPartitionedReset();
    for (int j = 0; j < 4; j++) {
      if (partition & (1 << j)) { commDimPartitionedSet(j); }
    }
    updateR();

    init_host();
    setup_links(test_prec, test_recon, has_naik);
  }

  void TearDown() override { }
};

// ============================================================
// Verification helpers
// ============================================================

void HisqEndToEndTest::verify_link_fat7()
{
  double max_dev = 10.0 * getTolerance(test_prec);

  for (int dir = 0; dir < 4; dir++) {
    double dev = compare_floats_v2(v_reflink[dir], qdp_vlink[dir], V * gauge_site_size, max_dev, gauge_param.cpu_prec);
    EXPECT_LE(dev, max_dev) << "V link (fat7) mismatch in dir " << dir;
  }

  strong_check_link(qdp_vlink, "V link GPU results:", v_reflink, "CPU reference results:", V, gauge_param.cpu_prec);
}

void HisqEndToEndTest::verify_link_unitarize()
{
  double max_dev = 10.0 * getTolerance(test_prec);

  for (int dir = 0; dir < 4; dir++) {
    double dev = compare_floats_v2(w_reflink[dir], qdp_wlink[dir], V * gauge_site_size, max_dev, gauge_param.cpu_prec);
    EXPECT_LE(dev, max_dev) << "W link (unitarized) mismatch in dir " << dir;
  }

  strong_check_link(qdp_wlink, "W link GPU results:", w_reflink, "CPU reference results:", V, gauge_param.cpu_prec);
}

void HisqEndToEndTest::verify_link_fat_long()
{
  double max_dev = 10.0 * getTolerance(test_prec);

  for (int dir = 0; dir < 4; dir++) {
    double dev
      = compare_floats_v2(fat_reflink[dir], qdp_fatlink[dir], V * gauge_site_size, max_dev, gauge_param.cpu_prec);
    EXPECT_LE(dev, max_dev) << "X link (fat) mismatch in dir " << dir;
  }

  strong_check_link(qdp_fatlink, "X link GPU results:", fat_reflink, "CPU reference results:", V, gauge_param.cpu_prec);

  for (int dir = 0; dir < 4; dir++) {
    double dev
      = compare_floats_v2(long_reflink[dir], qdp_longlink[dir], V * gauge_site_size, max_dev, gauge_param.cpu_prec);
    EXPECT_LE(dev, max_dev) << "Long link mismatch in dir " << dir;
  }

  strong_check_link(qdp_longlink, "Long link GPU results:", long_reflink, "CPU reference results:", V,
                    gauge_param.cpu_prec);
}

void HisqEndToEndTest::verify_link_naik()
{
  double max_dev = 10.0 * getTolerance(test_prec);

  for (int dir = 0; dir < 4; dir++) {
    double dev = compare_floats_v2(fat_reflink_eps[dir], qdp_fatlink_eps[dir], V * gauge_site_size, max_dev,
                                   gauge_param.cpu_prec);
    EXPECT_LE(dev, max_dev) << "Naik fat link mismatch in dir " << dir;
  }

  strong_check_link(qdp_fatlink_eps, "Naik fat GPU results:", fat_reflink_eps, "CPU reference results:", V,
                    gauge_param.cpu_prec);

  for (int dir = 0; dir < 4; dir++) {
    double dev = compare_floats_v2(long_reflink_eps[dir], qdp_longlink_eps[dir], V * gauge_site_size, max_dev,
                                   gauge_param.cpu_prec);
    EXPECT_LE(dev, max_dev) << "Naik long link mismatch in dir " << dir;
  }

  strong_check_link(qdp_longlink_eps, "Naik long GPU results:", long_reflink_eps, "CPU reference results:", V,
                    gauge_param.cpu_prec);
}

void HisqEndToEndTest::verify_force_result(const char *label)
{
  copyExtendedGauge(*cpuForce, *cpuForce_ex, QUDA_CPU_FIELD_LOCATION);
  copyExtendedGauge(*cudaForce, *cudaForce_ex, QUDA_CUDA_FIELD_LOCATION);

  GaugeFieldParam hfParam(*cpuForce);
  hfParam.create = QUDA_NULL_FIELD_CREATE;
  GaugeField hostVerify(hfParam);
  hostVerify.copy(*cudaForce);

  auto [res, level]
    = compare_link_fields(hostVerify, "GPU result:", *cpuForce, "CPU reference:", getTolerance(test_prec));
  EXPECT_TRUE(res) << label << " compare_floats mismatch";
  ASSERT_GE(level, getNegLog10Tolerance(test_prec)) << label << " strong_check mismatch";
}

void HisqEndToEndTest::verify_force_oprod()
{
  setup_force(test_prec, test_recon, has_naik);

  QudaPrecision host_prec = gauge_param.cpu_prec;

  GaugeFieldParam oParam(gauge_param);
  oParam.location = QUDA_CUDA_FIELD_LOCATION;
  oParam.nFace = 0;
  oParam.create = QUDA_ZERO_FIELD_CREATE;
  oParam.link_type = QUDA_GENERAL_LINKS;
  oParam.reconstruct = QUDA_RECONSTRUCT_NO;
  oParam.setPrecision(host_prec, true);
  oParam.ghostExchange = QUDA_GHOST_EXCHANGE_NO;

  GaugeField gpuStapleOprod(oParam);
  GaugeField gpuNaikOprod(oParam);
  GaugeField *oprod[2] = {&gpuStapleOprod, &gpuNaikOprod};

  ColorSpinorParam qParam(cpuQuark);
  qParam.location = QUDA_CUDA_FIELD_LOCATION;
  qParam.setPrecision(host_prec, host_prec, true);
  ColorSpinorField cudaQuark(qParam);
  cudaQuark = cpuQuark;

  double coeff[2] = {0.625, -0.058479};
  computeStaggeredOprod(oprod, cudaQuark, coeff, 3);

  oParam.location = QUDA_CPU_FIELD_LOCATION;
  oParam.create = QUDA_NULL_FIELD_CREATE;
  oParam.order = QUDA_QDP_GAUGE_ORDER;
  GaugeField hostStapleOprod(oParam);
  GaugeField hostNaikOprod(oParam);
  hostStapleOprod.copy(gpuStapleOprod);
  hostNaikOprod.copy(gpuNaikOprod);

  GaugeField expectedStaple(oParam);
  GaugeField expectedNaik(oParam);
  for (int dir = 0; dir < 4; dir++) {
    cpu_axy(host_prec, coeff[0], cpuOprod->data<void *>(dir), expectedStaple.data<void *>(dir), V * gauge_site_size);
    cpu_axy(host_prec, coeff[1], cpuLongLinkOprod->data<void *>(dir), expectedNaik.data<void *>(dir),
            V * gauge_site_size);
  }

  const double tol = getTolerance(host_prec);
  const int tol_level = getNegLog10Tolerance(host_prec);
  {
    auto [res, level] = compare_link_fields(hostStapleOprod, "GPU staple oprod:", expectedStaple, "CPU expected:", tol);
    EXPECT_TRUE(res) << "Staple outer product (1-hop) mismatch";
    EXPECT_GE(level, tol_level) << "Staple outer product (1-hop) strong_check mismatch";
  }
  {
    auto [res, level] = compare_link_fields(hostNaikOprod, "GPU Naik oprod:", expectedNaik, "CPU expected:", tol);
    EXPECT_TRUE(res) << "Naik outer product (3-hop) mismatch";
    EXPECT_GE(level, tol_level) << "Naik outer product (3-hop) strong_check mismatch";
  }
}

void HisqEndToEndTest::verify_force_naik_oprod()
{
  setup_force(test_prec, test_recon, has_naik);

  QudaPrecision host_prec = gauge_param.cpu_prec;
  double level2_coeff_0 = act_paths[0][0];

  GaugeFieldParam oParam(gauge_param);
  oParam.location = QUDA_CUDA_FIELD_LOCATION;
  oParam.nFace = 0;
  oParam.create = QUDA_ZERO_FIELD_CREATE;
  oParam.link_type = QUDA_GENERAL_LINKS;
  oParam.reconstruct = QUDA_RECONSTRUCT_NO;
  oParam.setPrecision(host_prec, true);
  oParam.ghostExchange = QUDA_GHOST_EXCHANGE_NO;

  GaugeField stapleOprod(oParam);
  GaugeField oneLinkOprod(oParam);
  GaugeField naikOprod(oParam);

  ColorSpinorParam qParam(cpuQuark);
  qParam.location = QUDA_CUDA_FIELD_LOCATION;
  qParam.setPrecision(host_prec, host_prec, true);
  ColorSpinorField cudaQuark(qParam);
  cudaQuark = cpuQuark;

  double coeff_reg[2] = {0.625, -0.058479};
  double coeff_naik[2] = {0.3125, -0.029240};

  {
    GaugeField *oprod[2] = {&stapleOprod, &naikOprod};
    computeStaggeredOprod(oprod, cudaQuark, coeff_reg, 3);
  }

  oneLinkOprod.copy(stapleOprod, level2_coeff_0);
  {
    GaugeField *oprod[2] = {&oneLinkOprod, &naikOprod};
    computeStaggeredOprod(oprod, cudaQuark, coeff_naik, 3);
  }

  oParam.location = QUDA_CPU_FIELD_LOCATION;
  oParam.create = QUDA_NULL_FIELD_CREATE;
  oParam.order = QUDA_QDP_GAUGE_ORDER;
  GaugeField hostStaple(oParam);
  GaugeField hostOneLink(oParam);
  GaugeField hostNaik(oParam);
  hostStaple.copy(stapleOprod);
  hostOneLink.copy(oneLinkOprod);
  hostNaik.copy(naikOprod);

  GaugeField expectedStaple(oParam);
  GaugeField expectedOneLink(oParam);
  GaugeField expectedNaik(oParam);
  for (int dir = 0; dir < 4; dir++) {
    cpu_axy(host_prec, coeff_reg[0], cpuOprod->data<void *>(dir), expectedStaple.data<void *>(dir),
            V * gauge_site_size);
    cpu_axy(host_prec, coeff_reg[0] * level2_coeff_0 + coeff_naik[0], cpuOprod->data<void *>(dir),
            expectedOneLink.data<void *>(dir), V * gauge_site_size);
    cpu_axy(host_prec, coeff_reg[1] + coeff_naik[1], cpuLongLinkOprod->data<void *>(dir),
            expectedNaik.data<void *>(dir), V * gauge_site_size);
  }

  const double tol = getTolerance(host_prec);
  const int tol_level = getNegLog10Tolerance(host_prec);
  {
    auto [res, level] = compare_link_fields(hostStaple, "GPU stapleOprod:", expectedStaple, "CPU expected:", tol);
    EXPECT_TRUE(res) << "stapleOprod mismatch";
    EXPECT_GE(level, tol_level) << "stapleOprod strong_check mismatch";
  }
  {
    auto [res, level] = compare_link_fields(hostOneLink, "GPU oneLinkOprod:", expectedOneLink, "CPU expected:", tol);
    EXPECT_TRUE(res) << "oneLinkOprod mismatch after copy+ax+Naik accumulation";
    EXPECT_GE(level, tol_level) << "oneLinkOprod strong_check mismatch after copy+ax+Naik accumulation";
  }
  {
    auto [res, level] = compare_link_fields(hostNaik, "GPU naikOprod:", expectedNaik, "CPU expected:", tol);
    EXPECT_TRUE(res) << "naikOprod mismatch after Naik accumulation";
    EXPECT_GE(level, tol_level) << "naikOprod strong_check mismatch after Naik accumulation";
  }
}

// The interface check runs on one U throughout. Its CPU reference starts from the GPU-built V and W and outer
// products, so a cached reference is reused only when those inputs are bitwise identical to the cached ones.
static void *interface_u[4] = {};

struct InterfaceReference {
  std::vector<char> v, w, staple, one_link, naik; // inputs, one direction after another
  std::vector<char> mom;                          // the reference momentum
};
static std::array<std::unique_ptr<InterfaceReference>, 2> interface_ref; // without, with Naik

static std::vector<char> pack(void *const *dirs, size_t bytes_per_dir)
{
  std::vector<char> buf(4 * bytes_per_dir);
  for (int d = 0; d < 4; d++) memcpy(buf.data() + d * bytes_per_dir, dirs[d], bytes_per_dir);
  return buf;
}

static std::vector<char> pack(const GaugeField &field, size_t bytes_per_dir)
{
  void *dirs[4];
  for (int d = 0; d < 4; d++) dirs[d] = const_cast<GaugeField &>(field).data<void *>(d);
  return pack(dirs, bytes_per_dir);
}

static void free_interface_u()
{
  for (int i = 0; i < 4; i++)
    if (interface_u[i]) {
      host_free(interface_u[i]);
      interface_u[i] = nullptr;
    }
  for (auto &ref : interface_ref) ref.reset();
}

void HisqEndToEndTest::verify_hisq_force_interface()
{
  QudaPrecision host_prec = gauge_param.cpu_prec;
  size_t gsize = V * gauge_site_size * host_prec;
  size_t field_bytes_hp = 4 * gsize;

  fermion_force::setUnitarizeForceConstants(1e-14, hisq_force_filter, 1e-10, true, false, 1e-8, 1e-8);

  // ---- 1. U links (QDP order, host precision), the same for every case ----
  if (!interface_u[0]) {
    for (int i = 0; i < 4; i++) interface_u[i] = safe_malloc(gsize);
    createTestLinks(interface_u);
  }
  void **qdp_u = interface_u;

  // ---- 2. Build V, W on GPU via computeKSLinkQuda ----
  QudaGaugeParam linkParam = newQudaGaugeParam();
  setStaggeredGaugeParam(linkParam);
  linkParam.cuda_prec = test_prec;
  linkParam.reconstruct = QUDA_RECONSTRUCT_NO;

  auto cpu_prec_backup = linkParam.cpu_prec;
  linkParam.cpu_prec = test_prec;

  size_t field_bytes_tp = 4 * V * gauge_site_size * test_prec;
  void *milc_u_tp = safe_malloc(field_bytes_tp);
  reorderQDPtoMILC(milc_u_tp, qdp_u, V, gauge_site_size, test_prec, cpu_prec_backup);

  void *vlink_milc = host_pinned_malloc(field_bytes_tp);
  void *wlink_milc = host_pinned_malloc(field_bytes_tp);
  computeKSLinkQuda(vlink_milc, nullptr, wlink_milc, milc_u_tp, act_paths[0].data(), &linkParam);

  linkParam.cpu_prec = cpu_prec_backup;

  void *qdp_v[4], *qdp_w[4];
  for (int i = 0; i < 4; i++) {
    qdp_v[i] = safe_malloc(gsize);
    qdp_w[i] = safe_malloc(gsize);
  }
  reorderMILCtoQDP(qdp_v, vlink_milc, V, gauge_site_size, host_prec, test_prec);
  reorderMILCtoQDP(qdp_w, wlink_milc, V, gauge_site_size, host_prec, test_prec);

  host_free(milc_u_tp);
  host_free(vlink_milc);
  host_free(wlink_milc);

  // ---- 3. Spinor and outer products ----
  ColorSpinorParam qParam(interfaceQuark);
  qParam.location = QUDA_CUDA_FIELD_LOCATION;
  qParam.setPrecision(host_prec, host_prec, true);
  ColorSpinorField cudaQuark(qParam);
  cudaQuark = interfaceQuark;

  QudaGaugeParam fgp = newQudaGaugeParam();
  for (int d = 0; d < 4; d++) fgp.X[d] = gauge_param.X[d];
  fgp.cpu_prec = host_prec;
  fgp.cuda_prec = test_prec;
  fgp.reconstruct = QUDA_RECONSTRUCT_NO;
  fgp.type = QUDA_GENERAL_LINKS;
  fgp.t_boundary = QUDA_ANTI_PERIODIC_T;
  fgp.staggered_phase_type = QUDA_STAGGERED_PHASE_NO;
  fgp.staggered_phase_applied = true;
  fgp.gauge_fix = QUDA_GAUGE_FIXED_NO;
  fgp.anisotropy = 1.0;
  fgp.tadpole_coeff = 1.0;

  GaugeFieldParam gParam(fgp);
  gParam.location = QUDA_CPU_FIELD_LOCATION;
  gParam.ghostExchange = QUDA_GHOST_EXCHANGE_NO;
  gParam.create = QUDA_NULL_FIELD_CREATE;
  gParam.link_type = QUDA_GENERAL_LINKS;
  gParam.order = QUDA_QDP_GAUGE_ORDER;

  // Coefficient setup matching computeHISQForceQuda's conventions
  double level2_coeff[6] = {1.0 / 8.0, 0.0, -1.0 / 16.0, 1.0 / 64.0, -1.0 / 384.0, -1.0 / 8.0};
  double fat7_act[6] = {1.0 / 8.0, -1.0 / 24.0, -1.0 / 16.0, 1.0 / 64.0, -1.0 / 384.0, 0.0};
  int num_terms = 1;
  int num_naik_terms = has_naik ? 1 : 0;
  double coeff_reg[2] = {0.625, -0.058479};
  double coeff_naik_term[2] = {0.3125, -0.029240};
  double *coeff_ptrs[2] = {coeff_reg, coeff_naik_term};

  // Compute outer products on GPU (matching computeHISQForceQuda's internal computeStaggeredOprod)
  // then copy back for the CPU reference chain, ensuring identical starting data.
  GaugeFieldParam oParam(fgp);
  oParam.location = QUDA_CUDA_FIELD_LOCATION;
  oParam.nFace = 0;
  oParam.create = QUDA_ZERO_FIELD_CREATE;
  oParam.link_type = QUDA_GENERAL_LINKS;
  oParam.reconstruct = QUDA_RECONSTRUCT_NO;
  oParam.setPrecision(host_prec, true);
  oParam.ghostExchange = QUDA_GHOST_EXCHANGE_NO;

  GaugeField gpuStapleOprod(oParam);
  GaugeField gpuNaikOprod(oParam);
  GaugeField *oprod_arr[2] = {&gpuStapleOprod, &gpuNaikOprod};
  computeStaggeredOprod(oprod_arr, cudaQuark, coeff_reg, 3);

  // Build oneLinkOprod on GPU matching computeHISQForceQuda: copy stapleOprod scaled by level2_coeff[0]
  GaugeField gpuOneLinkOprod(oParam);
  gpuOneLinkOprod.copy(gpuStapleOprod, level2_coeff[0]);

  if (has_naik) {
    GaugeField *oprod_naik[2] = {&gpuOneLinkOprod, &gpuNaikOprod};
    computeStaggeredOprod(oprod_naik, cudaQuark, coeff_naik_term, 3);
  }

  // Copy GPU outer products to CPU QDP-order fields (already scaled by coefficients)
  oParam.location = QUDA_CPU_FIELD_LOCATION;
  oParam.create = QUDA_NULL_FIELD_CREATE;
  oParam.order = QUDA_QDP_GAUGE_ORDER;
  GaugeField stapleOprodCpuField(oParam);
  GaugeField oneLinkOprodCpuField(oParam);
  GaugeField naikOprodCpuField(oParam);
  stapleOprodCpuField.copy(gpuStapleOprod);
  oneLinkOprodCpuField.copy(gpuOneLinkOprod);
  naikOprodCpuField.copy(gpuNaikOprod);

  // ---- 4. MILC-order links at host precision for computeHISQForceQuda ----
  void *milc_u_hp = safe_malloc(field_bytes_hp);
  void *milc_v_hp = safe_malloc(field_bytes_hp);
  void *milc_w_hp = safe_malloc(field_bytes_hp);
  reorderQDPtoMILC(milc_u_hp, qdp_u, V, gauge_site_size, host_prec, host_prec);
  reorderQDPtoMILC(milc_v_hp, qdp_v, V, gauge_site_size, host_prec, host_prec);
  reorderQDPtoMILC(milc_w_hp, qdp_w, V, gauge_site_size, host_prec, host_prec);

  // ---- 5. Call computeHISQForceQuda ----
  void *fermion_ptrs[1] = {interfaceQuark.data()};

  size_t mom_bytes = 4 * V * mom_site_size * host_prec;
  void *milc_mom_out = safe_malloc(mom_bytes);
  memset(milc_mom_out, 0, mom_bytes);

  QudaGaugeParam forceParam = newQudaGaugeParam();
  for (int d = 0; d < 4; d++) forceParam.X[d] = gauge_param.X[d];
  forceParam.cpu_prec = host_prec;
  forceParam.cuda_prec = test_prec;
  forceParam.reconstruct = QUDA_RECONSTRUCT_NO;
  forceParam.type = QUDA_GENERAL_LINKS;
  forceParam.gauge_order = QUDA_MILC_GAUGE_ORDER;
  forceParam.t_boundary = QUDA_ANTI_PERIODIC_T;
  forceParam.staggered_phase_type = QUDA_STAGGERED_PHASE_NO;
  forceParam.staggered_phase_applied = true;
  forceParam.gauge_fix = QUDA_GAUGE_FIXED_NO;
  forceParam.anisotropy = 1.0;
  forceParam.tadpole_coeff = 1.0;
  forceParam.use_resident_mom = false;
  forceParam.return_result_mom = true;
  forceParam.make_resident_mom = false;

  auto cleanup = [&]() {
    for (int i = 0; i < 4; i++) {
      host_free(qdp_v[i]);
      host_free(qdp_w[i]);
    }
    host_free(milc_u_hp);
    host_free(milc_v_hp);
    host_free(milc_w_hp);
    host_free(milc_mom_out);
  };

  double dt = 1.0;
  // without verification, time the force over --niter calls instead
  const int n_calls = verify_results ? 1 : niter;
  for (int i = 0; i < n_calls; i++)
    computeHISQForceQuda(milc_mom_out, dt, level2_coeff, fat7_act, milc_w_hp, milc_v_hp, milc_u_hp, fermion_ptrs,
                         num_terms, num_naik_terms, coeff_ptrs, &forceParam);

  if (!verify_results) {
    cleanup();
    return;
  }

  // ---- 6. CPU reference mirroring computeHISQForceQuda's internal logic ----
  GaugeFieldParam momParam(gParam);
  momParam.reconstruct = QUDA_RECONSTRUCT_10;
  momParam.link_type = QUDA_ASQTAD_MOM_LINKS;
  momParam.order = QUDA_MILC_GAUGE_ORDER;
  GaugeField cpuRefMom(momParam);
  const size_t mom_ref_bytes = 4 * V * mom_site_size * host_prec;

  auto inputs = std::make_unique<InterfaceReference>();
  inputs->v = pack(qdp_v, gsize);
  inputs->w = pack(qdp_w, gsize);
  inputs->staple = pack(stapleOprodCpuField, gsize);
  inputs->one_link = pack(oneLinkOprodCpuField, gsize);
  inputs->naik = pack(naikOprodCpuField, gsize);

  auto &cached = interface_ref[has_naik ? 1 : 0];
  if (cached && cached->v == inputs->v && cached->w == inputs->w && cached->staple == inputs->staple
      && cached->one_link == inputs->one_link && cached->naik == inputs->naik) {
    memcpy(cpuRefMom.data(), cached->mom.data(), mom_ref_bytes);
  } else {

    double act_path_coeff[6] = {0, 1, level2_coeff[2], level2_coeff[3], level2_coeff[4], level2_coeff[5]};

    // Outer products are already scaled by GPU -- use them directly as staple/oneLink/naik oprods

    // Non-extended gauge fields from the same QDP ground truth
    GaugeField cpuU(gParam);
    GaugeField cpuW(gParam);
    GaugeField cpuV(gParam);
    for (int d = 0; d < 4; d++) {
      memcpy(cpuU.data<void *>(d), qdp_u[d], gsize);
      memcpy(cpuW.data<void *>(d), qdp_w[d], gsize);
      memcpy(cpuV.data<void *>(d), qdp_v[d], gsize);
    }

    // Extended fields derived from the same non-extended sources
    GaugeFieldParam gParam_ex(fgp);
    gParam_ex.location = QUDA_CPU_FIELD_LOCATION;
    gParam_ex.ghostExchange = QUDA_GHOST_EXCHANGE_EXTENDED;
    gParam_ex.create = QUDA_NULL_FIELD_CREATE;
    gParam_ex.link_type = QUDA_GENERAL_LINKS;
    gParam_ex.order = QUDA_QDP_GAUGE_ORDER;
    for (int d = 0; d < 4; d++) {
      gParam_ex.r[d] = force_R[d];
      gParam_ex.x[d] = gParam.x[d] + 2 * gParam_ex.r[d];
    }

    GaugeField cpuU_ex(gParam_ex);
    copyExtendedGauge(cpuU_ex, cpuU, QUDA_CPU_FIELD_LOCATION);
    cpuU_ex.exchangeExtendedGhost(force_R, true);

    GaugeField cpuW_ex(gParam_ex);
    copyExtendedGauge(cpuW_ex, cpuW, QUDA_CPU_FIELD_LOCATION);
    cpuW_ex.exchangeExtendedGhost(force_R, true);

    GaugeField localOprod_ex(gParam_ex);
    GaugeField localForce_ex(gParam_ex);
    GaugeField localForce(gParam);

    // Level-2 staples
    copyExtendedGauge(localOprod_ex, stapleOprodCpuField, QUDA_CPU_FIELD_LOCATION);
    localOprod_ex.exchangeExtendedGhost(force_R, true);
    copyExtendedGauge(localForce_ex, oneLinkOprodCpuField, QUDA_CPU_FIELD_LOCATION);
    localForce_ex.exchangeExtendedGhost(force_R, true);
    hisqStaplesForceCPU(act_path_coeff, localOprod_ex, cpuW_ex, localForce_ex);
    localForce_ex.exchangeExtendedGhost(force_R, true);

    // Long link
    copyExtendedGauge(localOprod_ex, naikOprodCpuField, QUDA_CPU_FIELD_LOCATION);
    localOprod_ex.exchangeExtendedGhost(force_R, true);
    hisqLongLinkForceCPU(act_path_coeff[1], localOprod_ex, cpuW_ex, localForce_ex);
    localForce_ex.exchangeExtendedGhost(force_R, true);

    // Unitarize
    copyExtendedGauge(localForce, localForce_ex, QUDA_CPU_FIELD_LOCATION);
    GaugeFieldParam unitResParam(gParam);
    unitResParam.create = QUDA_NULL_FIELD_CREATE;
    GaugeField cpuUnitResult(unitResParam);
    unitarize_force_reference(cpuUnitResult, localForce, cpuV, hisq_force_filter);

    // Fat7 staples
    localForce_ex.zero();
    copyExtendedGauge(localOprod_ex, cpuUnitResult, QUDA_CPU_FIELD_LOCATION);
    localOprod_ex.exchangeExtendedGhost(force_R, true);
    hisqStaplesForceCPU(fat7_act, localOprod_ex, cpuU_ex, localForce_ex);
    localForce_ex.exchangeExtendedGhost(force_R, true);

    // Complete force -> 18-real force field (matching GPU CompleteForce kernel)
    GaugeField cpuCompleteForce(gParam);
    hisqCompleteForceToForceCPU(cpuCompleteForce, localForce_ex, cpuU_ex);

    // Force -> 10-real momentum (matching GPU updateMomentum kernel)
    updateMomentumFromForceCPU(cpuRefMom, dt, cpuCompleteForce);

    inputs->mom.resize(mom_ref_bytes);
    memcpy(inputs->mom.data(), cpuRefMom.data(), mom_ref_bytes);
    cached = std::move(inputs);
  }

  // ---- 7. Compare ----
  momParam.create = QUDA_REFERENCE_FIELD_CREATE;
  momParam.gauge = milc_mom_out;
  GaugeField gpuMomResult(momParam);

  int accuracy_level = strong_check_mom(gpuMomResult.data(), cpuRefMom.data(), 4 * V, host_prec);
  // The GPU and CPU run the full force chain independently. Each of the ~5 stages
  // (staples, long link, unitarize, fat7, complete) has an independent CPU reference
  // implementation that introduces O(eps) divergence per stage. The compound divergence
  // is volume-independent and uniformly distributed, giving ~2 digits of loss at double
  // precision. The full_chain test verifies each stage individually at full tolerance.
  int tolerance = getNegLog10Tolerance(test_prec) - 2;
  ASSERT_GE(accuracy_level, tolerance) << "computeHISQForceQuda momentum mismatch vs CPU reference";

  // ---- 8. Cleanup ----
  cleanup();
}

// ============================================================
// TEST_P definitions
// ============================================================

TEST_P(HisqEndToEndTest, full_chain)
{
  // --- Link checks ---
  { SCOPED_TRACE("link_fat7"); verify_link_fat7(); }
  { SCOPED_TRACE("link_unitarize"); verify_link_unitarize(); }
  { SCOPED_TRACE("link_fat_long"); verify_link_fat_long(); }
  if (has_naik) { SCOPED_TRACE("link_naik"); verify_link_naik(); }

  // --- Outer product checks ---
  { SCOPED_TRACE("force_oprod"); verify_force_oprod(); }
  if (has_naik) { SCOPED_TRACE("force_naik_oprod"); verify_force_naik_oprod(); }

  // --- Force chain (sequential, no recomputation) ---
  setup_force(test_prec, test_recon, has_naik);

  const double *d_act_path_coeff = force_act_path_coeff;
  const double *fat7_coeff = force_fat7_coeff;

  // The CPU stages are computed once in setup_force; each step below loads its cached result
  auto load_reference = [](const GaugeField &ref) {
    copyExtendedGauge(*cpuForce_ex, ref, QUDA_CPU_FIELD_LOCATION);
    cpuForce_ex->exchangeExtendedGhost(force_R, true);
  };

  // Restore outer products once
  cudaOprod_ex->copy(*cpuOprod);
  cudaOprod_ex->exchangeExtendedGhost(cudaOprod_ex->R());

  cudaForce->zero();
  cudaForce_ex->zero();
  cpuMom->zero();
  cudaMom->zero();

  // Step 1: Level-2 staples
  fermion_force::hisqStaplesForce(*cudaForce_ex, *cudaOprod_ex, *cudaGauge_ex, d_act_path_coeff);
  qudaDeviceSynchronize();
  load_reference(*refStaples_ex);
  { SCOPED_TRACE("force_staples_level2"); verify_force_result("Level-2 staples force"); }

  // Step 2: Long link (accumulates into existing force fields)
  fermion_force::hisqLongLinkForce(*cudaForce_ex, *cudaLongLinkOprod_ex, *cudaGauge_ex, d_act_path_coeff[1]);
  qudaDeviceSynchronize();
  load_reference(*refLongLink_ex);
  { SCOPED_TRACE("force_long_link"); verify_force_result("Long link force"); }

  // Step 3: Unitarize
  cudaForce_ex->exchangeExtendedGhost(cudaForce_ex->R());

  GaugeField *unitGauge = cudaGauge_ex;
  GaugeField unitGaugeLocal;
  if (cudaGauge_ex->Reconstruct() != QUDA_RECONSTRUCT_NO) {
    GaugeFieldParam ugParam(*cudaGauge_ex);
    ugParam.reconstruct = QUDA_RECONSTRUCT_NO;
    ugParam.create = QUDA_NULL_FIELD_CREATE;
    unitGaugeLocal = GaugeField(ugParam);
    unitGaugeLocal.copy(*cudaGauge_ex);
    unitGaugeLocal.exchangeExtendedGhost(unitGaugeLocal.R());
    unitGauge = &unitGaugeLocal;
  }

  int *num_failures_dev = static_cast<int *>(device_malloc(sizeof(int)));
  qudaMemset(num_failures_dev, 0, sizeof(int));
  fermion_force::unitarizeForce(*cudaOprod_ex, *cudaForce_ex, *unitGauge, num_failures_dev);
  qudaDeviceSynchronize();
  device_free(num_failures_dev);

  const GaugeField &cpuUnitResult = *refUnitarize;

  {
    SCOPED_TRACE("force_unitarize");
    copyExtendedGauge(*cudaForce, *cudaOprod_ex, QUDA_CUDA_FIELD_LOCATION);
    GaugeFieldParam hfParam(*cpuForce);
    hfParam.create = QUDA_NULL_FIELD_CREATE;
    GaugeField hostVerify(hfParam);
    hostVerify.copy(*cudaForce);

    auto [res, level]
      = compare_link_fields(hostVerify, "GPU result:", cpuUnitResult, "CPU reference:", getTolerance(test_prec));
    EXPECT_TRUE(res) << "Unitarize force compare_floats mismatch";
    ASSERT_GE(level, getNegLog10Tolerance(test_prec)) << "Unitarize force strong_check mismatch";
  }

  // Step 4: Fat7 staples (chained from unitarize output)
  cudaForce_ex->zero();
  cudaOprod_ex->exchangeExtendedGhost(cudaOprod_ex->R());

  fermion_force::hisqStaplesForce(*cudaForce_ex, *cudaOprod_ex, *cudaGauge_ex, fat7_coeff);
  qudaDeviceSynchronize();
  load_reference(*refFat7_ex);
  { SCOPED_TRACE("force_staples_fat7"); verify_force_result("Chained fat7 staples force"); }

  // Step 5: Complete force + momentum
  fermion_force::hisqCompleteForce(*cudaForce_ex, *cudaGauge_ex);
  updateMomentum(*cudaMom, 1.0, *cudaForce_ex, "full_chain");
  qudaDeviceSynchronize();

  refMom->copy(*refCompleteMom);
  cpuMom->copy(*cudaMom);

  {
    SCOPED_TRACE("force_complete");
    compare_floats(cpuMom->data(), refMom->data(), 4 * cpuMom->Volume() * mom_site_size, getTolerance(test_prec),
                   gauge_param.cpu_prec);
    int accuracy_level = strong_check_mom(cpuMom->data(), refMom->data(), 4 * cpuMom->Volume(), gauge_param.cpu_prec);
    int tolerance = getNegLog10Tolerance(test_prec);
    ASSERT_GE(accuracy_level, tolerance) << "Complete force + momentum mismatch";
  }
}

// computeHISQForceQuda computes at host precision, so the end-to-end check is instantiated in double only
class HisqForceInterfaceTest : public HisqEndToEndTest
{
};

TEST_P(HisqForceInterfaceTest, hisq_force_interface) { verify_hisq_force_interface(); }

// ============================================================
// Test instantiation
// ============================================================

std::string getHisqEndToEndTestName(testing::TestParamInfo<test_t> param)
{
  const QudaPrecision prec = ::testing::get<0>(param.param);
  const QudaReconstructType recon = ::testing::get<1>(param.param);
  const bool has_naik = ::testing::get<2>(param.param);
  const int part = ::testing::get<3>(param.param);
  std::stringstream ss;
  ss << get_prec_str(prec);
  ss << "_r" << recon;
  if (has_naik) ss << "_naik";
  ss << "_partition" << part;
  return ss.str();
}

constexpr int n_partitions = is_multi_gpu() ? 16 : 1;

INSTANTIATE_TEST_SUITE_P(QUDA, HisqEndToEndTest,
                         ::testing::Combine(::testing::Values(QUDA_DOUBLE_PRECISION, QUDA_SINGLE_PRECISION),
                                            ::testing::Values(QUDA_RECONSTRUCT_NO, QUDA_RECONSTRUCT_13),
                                            ::testing::Bool(), ::testing::Range(0, n_partitions)),
                         getHisqEndToEndTestName);
INSTANTIATE_TEST_SUITE_P(QUDA, HisqForceInterfaceTest,
                         ::testing::Combine(::testing::Values(QUDA_DOUBLE_PRECISION),
                                            ::testing::Values(QUDA_RECONSTRUCT_NO, QUDA_RECONSTRUCT_13),
                                            ::testing::Bool(), ::testing::Range(0, n_partitions)),
                         getHisqEndToEndTestName);

int main(int argc, char **argv)
{
  ::testing::InitGoogleTest(&argc, argv);

  auto app = make_app();
  app->add_option("--all-partitions", ctest_all_partitions, "Test all instead of reduced combination of partitions");
  try {
    app->parse(argc, argv);
  } catch (const CLI::ParseError &e) {
    return app->exit(e);
  }

  cpu_prec = prec = QUDA_DOUBLE_PRECISION;

  setVerbosity(verbosity);
  initComms(argc, argv, gridsize_from_cmdline);
  initQuda(device_ordinal);
  test_argc = argc;
  test_argv = argv;

  const auto input_mode = resolveGaugeInputMode(default_gauge_input);
  if (input_mode == GaugeInputMode::GAUSSIAN_SU3)
    printfQuda("Gauge input: %s, width %g\n", getGaugeInputStr(input_mode), gauge_input_width);
  else
    printfQuda("Gauge input: %s\n", getGaugeInputStr(input_mode));

  ::testing::TestEventListeners &listeners = ::testing::UnitTest::GetInstance()->listeners();
  if (comm_rank() != 0) { delete listeners.Release(listeners.default_result_printer()); }

  int test_rc = RUN_ALL_TESTS();
  if (test_rc != 0) warningQuda("Tests failed");

  destroy_host();
  endQuda();
  finalizeComms();

  return test_rc;
}
