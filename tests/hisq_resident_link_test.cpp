// Checks the resident HISQ link build (computeHisqAuxResidentQuda + loadKSLinkResidentQuda) against
// the host path it replaces (computeKSLinkQuda + loadGaugeQuda), comparing the solver's installed fat
// and long links in every precision.  With W uncompressed and no Naik correction the two paths run
// the same kernels on the same data, so they must agree bitwise.  With W in recon 13 or a Naik
// correction (built here as one coefficient set instead of the host's fn0 + epsilon * fn_deps) they
// agree to rounding.  Also checks the HISQ fermion force from the resident links against the force
// from host links, which must agree bitwise, and that after the resident gauge field changes (gauge
// force, update, reunitarization, as an MD step runs them) the links, force and gauge observables are
// those of the new field.

#include <cstring>
#include <memory>
#include <vector>

#include <quda.h>
#include <gauge_field.h>
#include <dirac_quda.h>
#include <invert_quda.h>
#include <malloc_quda.h>
#include <resident_gauge_state.h>

#include <gtest/gtest.h>

#include "host_utils.h"
#include "command_line_params.h"
#include "gauge_utils.h"
#include "misc.h"

using namespace quda;

// the solver's installed links (interface_quda.cpp)
extern GaugeField *gaugeFatPrecise, *gaugeFatSloppy, *gaugeFatPrecondition, *gaugeFatRefinement, *gaugeFatEigensolver;
extern GaugeField *gaugeLongPrecise, *gaugeLongSloppy, *gaugeLongPrecondition, *gaugeLongRefinement,
  *gaugeLongEigensolver;
// what a solve calls to have the links it uses, creating the copies of links with solve lifetime
GaugeField *checkGauge(QudaInvertParam *param);

static QudaGaugeParam gauge_param;
static QudaHisqCoeffs coeffs;
static void *milc_sitelink = nullptr;
static int test_argc = 0;
static char **test_argv = nullptr;
static const double u0 = 0.89;

// each installed slot downloaded to double MILC order, plus the metadata that shapes its copies
struct Slot {
  std::vector<double> data;
  QudaPrecision prec;
  QudaReconstructType recon;
  double link_max;
  double scale;
};

static Slot download(const GaugeField *f)
{
  if (!f) errorQuda("Missing installed link field");
  GaugeFieldParam p(*f);
  p.location = QUDA_CPU_FIELD_LOCATION;
  p.order = QUDA_MILC_GAUGE_ORDER;
  p.reconstruct = QUDA_RECONSTRUCT_NO;
  p.setPrecision(QUDA_DOUBLE_PRECISION);
  p.create = QUDA_NULL_FIELD_CREATE;
  p.ghostExchange = QUDA_GHOST_EXCHANGE_NO;
  GaugeField h(p);
  h.copy(*f);
  size_t n = h.Volume() * 4 * gauge_site_size;
  Slot s;
  s.data.assign(static_cast<double *>(h.data()), static_cast<double *>(h.data()) + n);
  s.prec = f->Precision();
  s.recon = f->Reconstruct();
  s.link_max = f->LinkMax();
  s.scale = f->Scale();
  return s;
}

// each installed slot, after a solve in the precisions the links were installed with has the copies it uses: links
// with solve lifetime have none until then
static std::vector<Slot> downloadInstalled(const QudaGaugeParam &fat_param)
{
  QudaInvertParam inv_param = newQudaInvertParam();
  inv_param.dslash_type = QUDA_ASQTAD_DSLASH;
  inv_param.cuda_prec = fat_param.cuda_prec;
  inv_param.cuda_prec_sloppy = fat_param.cuda_prec_sloppy;
  inv_param.cuda_prec_precondition = fat_param.cuda_prec_precondition;
  inv_param.cuda_prec_refinement_sloppy = fat_param.cuda_prec_refinement_sloppy;
  inv_param.cuda_prec_eigensolver = fat_param.cuda_prec_eigensolver;
  checkGauge(&inv_param);

  return {download(gaugeFatPrecise),     download(gaugeFatSloppy),        download(gaugeFatPrecondition),
          download(gaugeFatRefinement),  download(gaugeFatEigensolver),   download(gaugeLongPrecise),
          download(gaugeLongSloppy),     download(gaugeLongPrecondition), download(gaugeLongRefinement),
          download(gaugeLongEigensolver)};
}

static const char *slot_name[]
  = {"fat precise",  "fat sloppy",  "fat precondition",  "fat refinement",  "fat eigensolver",
     "long precise", "long sloppy", "long precondition", "long refinement", "long eigensolver"};

static void setLinkParams(QudaGaugeParam &fat, QudaGaugeParam &lng, QudaReconstructType long_recon, double eps)
{
  // as the MILC interface sets them for the solver
  fat = gauge_param;
  fat.type = QUDA_ASQTAD_FAT_LINKS;
  fat.cpu_prec = QUDA_DOUBLE_PRECISION;
  fat.cuda_prec = QUDA_DOUBLE_PRECISION;
  fat.cuda_prec_sloppy = QUDA_SINGLE_PRECISION;
  fat.cuda_prec_precondition = QUDA_HALF_PRECISION;
  fat.cuda_prec_refinement_sloppy = QUDA_HALF_PRECISION;
  fat.cuda_prec_eigensolver = QUDA_SINGLE_PRECISION;
  fat.reconstruct = fat.reconstruct_sloppy = fat.reconstruct_precondition = QUDA_RECONSTRUCT_NO;
  fat.reconstruct_refinement_sloppy = fat.reconstruct_eigensolver = QUDA_RECONSTRUCT_NO;
  fat.t_boundary = QUDA_PERIODIC_T;
  fat.staggered_phase_type = QUDA_STAGGERED_PHASE_NO;
  fat.staggered_phase_applied = 0;
  fat.gauge_order = QUDA_MILC_GAUGE_ORDER;
  fat.scale = 1.0;
  fat.tadpole_coeff = 1.0;

  lng = fat;
  lng.type = QUDA_ASQTAD_LONG_LINKS;
  lng.tadpole_coeff = u0;
  lng.scale = -(1.0 + eps) / (24.0 * u0 * u0);
  lng.reconstruct = lng.reconstruct_sloppy = lng.reconstruct_precondition = long_recon;
  lng.reconstruct_refinement_sloppy = lng.reconstruct_eigensolver = long_recon;
}

static void init()
{
  gauge_param = newQudaGaugeParam();
  setStaggeredGaugeParam(gauge_param);
  gauge_param.cpu_prec = gauge_param.cuda_prec = QUDA_DOUBLE_PRECISION;
  gauge_param.reconstruct = QUDA_RECONSTRUCT_NO;
  setDims(gauge_param.X);

  double u1 = 1.0 / u0, u2 = u1 * u1, u4 = u2 * u2, u6 = u4 * u2;
  double fat7[6]
    = {1.0 / 8.0, 0.0, u2 * (-1.0 / 8.0) * 0.5, u4 * (1.0 / 8.0) * 0.25 * 0.5, u6 * (-1.0 / 8.0) * 0.125 * (1.0 / 6.0),
       0.0};
  double level2[6] = {(1.0 / 8.0) + (2.0 * 6.0 / 16.0) + (1.0 / 8.0),
                      -1.0 / 24.0,
                      (-1.0 / 8.0) * 0.5,
                      (1.0 / 8.0) * 0.25 * 0.5,
                      (-1.0 / 8.0) * 0.125 * (1.0 / 6.0),
                      -2.0 / 16.0};
  double naik[6] = {1.0 / 8.0, -1.0 / 24.0, 0.0, 0.0, 0.0, 0.0};
  memcpy(coeffs.fat7_coeff, fat7, sizeof(fat7));
  memcpy(coeffs.level2_coeff, level2, sizeof(level2));
  memcpy(coeffs.naik_coeff, naik, sizeof(naik));

  // links carry the MILC staggered phases, as HISQ inputs from MILC do
  void *qdp[4];
  for (int d = 0; d < 4; d++) qdp[d] = safe_malloc(V * gauge_site_size * sizeof(double));
  constructHostGaugeInputField(qdp, gauge_param, test_argc, test_argv, GaugeInputMode::GAUSSIAN_SU3,
                               QUDA_STAGGERED_PHASE_MILC);
  milc_sitelink = safe_malloc(4 * V * gauge_site_size * sizeof(double));
  reorderQDPtoMILC(milc_sitelink, qdp, V, gauge_site_size, QUDA_DOUBLE_PRECISION, QUDA_DOUBLE_PRECISION);
  for (int d = 0; d < 4; d++) host_free(qdp[d]);
}

// the host links, as MILC computes them today: V, W and X built on the device and returned
static void hostLinks(std::vector<double> &fat, std::vector<double> &lng, double eps, void *u = milc_sitelink)
{
  size_t bytes = 4 * V * gauge_site_size * sizeof(double);
  std::vector<double> v(bytes / sizeof(double)), w(v.size());
  std::vector<double> fat_eps(v.size()), lng_eps(v.size());
  fat.assign(v.size(), 0.0);
  lng.assign(v.size(), 0.0);

  QudaGaugeParam p = gauge_param;
  p.type = QUDA_GENERAL_LINKS;
  computeKSLinkQuda(v.data(), nullptr, w.data(), u, coeffs.fat7_coeff, &p);
  p.staggered_phase_applied = 1;
  computeKSLinkQuda(fat.data(), lng.data(), nullptr, w.data(), coeffs.level2_coeff, &p);
  if (eps != 0.0) {
    computeKSLinkQuda(fat_eps.data(), lng_eps.data(), nullptr, w.data(), coeffs.naik_coeff, &p);
    for (size_t i = 0; i < v.size(); i++) {
      fat[i] += eps * fat_eps[i];
      lng[i] += eps * lng_eps[i];
    }
  }
}

// host path, as MILC runs it today: the host links loaded back
static std::vector<Slot> hostPath(QudaReconstructType long_recon, double eps, void *u = milc_sitelink)
{
  std::vector<double> fat, lng;
  hostLinks(fat, lng, eps, u);

  QudaGaugeParam fat_param, long_param;
  setLinkParams(fat_param, long_param, long_recon, eps);
  loadGaugeQuda(fat.data(), &fat_param);
  loadGaugeQuda(lng.data(), &long_param);
  auto slots = downloadInstalled(fat_param);
  freeGaugeQuda();
  return slots;
}

// parameters of the resident gauge field as MILC loads it: phases applied, double, uncompressed unless
// u_recon says otherwise
static QudaGaugeParam residentUParam(QudaReconstructType u_recon = QUDA_RECONSTRUCT_NO)
{
  QudaGaugeParam u_param = gauge_param;
  u_param.type = QUDA_WILSON_LINKS;
  u_param.staggered_phase_type = QUDA_STAGGERED_PHASE_MILC;
  u_param.staggered_phase_applied = 1;
  u_param.reconstruct = u_param.reconstruct_sloppy = u_param.reconstruct_precondition = u_recon;
  u_param.reconstruct_refinement_sloppy = u_param.reconstruct_eigensolver = u_recon;
  u_param.cuda_prec_sloppy = u_param.cuda_prec_precondition = QUDA_DOUBLE_PRECISION;
  u_param.cuda_prec_refinement_sloppy = u_param.cuda_prec_eigensolver = QUDA_DOUBLE_PRECISION;
  return u_param;
}

// resident path: U loaded once, V and W kept on the device, X installed from there.  With
// eps_from, X is first installed for that Naik epsilon and then changed to eps.
static std::vector<Slot> residentPath(QudaReconstructType w_recon, QudaReconstructType long_recon, double eps,
                                      const double *eps_from = nullptr)
{
  QudaGaugeParam u_param = residentUParam();
  loadGaugeQuda(milc_sitelink, &u_param);

  QudaGaugeParam aux_param = gauge_param;
  aux_param.reconstruct = w_recon;
  computeHisqAuxResidentQuda(&coeffs, &aux_param);

  QudaGaugeParam fat_param, long_param;
  if (eps_from) {
    setLinkParams(fat_param, long_param, long_recon, *eps_from);
    loadKSLinkResidentQuda(&coeffs, *eps_from, &fat_param, &long_param);
    // double reconstruct-18 links are changed in place, so an unchanged pointer shows the installed X
    // was changed rather than rebuilt
    GaugeField *fat_from = gaugeFatPrecise, *long_from = gaugeLongPrecise;
    setLinkParams(fat_param, long_param, long_recon, eps);
    loadKSLinkResidentQuda(&coeffs, eps, &fat_param, &long_param);
    EXPECT_EQ(fat_from, gaugeFatPrecise) << "installed fat links were rebuilt for a Naik epsilon change";
    if (long_recon == QUDA_RECONSTRUCT_NO)
      EXPECT_EQ(long_from, gaugeLongPrecise) << "installed long links were rebuilt for a Naik epsilon change";
  } else {
    setLinkParams(fat_param, long_param, long_recon, eps);
    loadKSLinkResidentQuda(&coeffs, eps, &fat_param, &long_param);
  }

  // a second request with the same key must keep the installed links
  GaugeField *fat_before = gaugeFatPrecise, *long_before = gaugeLongPrecise;
  loadKSLinkResidentQuda(&coeffs, eps, &fat_param, &long_param);
  EXPECT_EQ(fat_before, gaugeFatPrecise) << "installed fat links were rebuilt for an unchanged key";
  EXPECT_EQ(long_before, gaugeLongPrecise) << "installed long links were rebuilt for an unchanged key";

  // the copies exist only for solves
  for (auto f : {gaugeFatSloppy, gaugeFatPrecondition, gaugeFatRefinement, gaugeFatEigensolver, gaugeLongSloppy,
                 gaugeLongPrecondition, gaugeLongRefinement, gaugeLongEigensolver})
    EXPECT_EQ(f, nullptr) << "installed links have copies outside a solve";

  auto slots = downloadInstalled(fat_param);
  freeGaugeQuda();
  return slots;
}

using test_t = std::tuple<QudaReconstructType, QudaReconstructType, double, bool>;

class HisqResidentLinkTest : public ::testing::TestWithParam<test_t>
{
};

TEST_P(HisqResidentLinkTest, installed_links)
{
  auto [w_recon, long_recon, eps, switched] = GetParam();
  // a switched X is first installed for the other tested epsilon
  const double eps_from = eps == 0.0 ? -0.1 : 0.0;
  auto ref = hostPath(long_recon, eps);
  auto res = residentPath(w_recon, long_recon, eps, switched ? &eps_from : nullptr);
  const bool bitwise = w_recon == QUDA_RECONSTRUCT_NO && eps == 0.0 && !switched;

  for (size_t i = 0; i < ref.size(); i++) {
    SCOPED_TRACE(slot_name[i]);
    EXPECT_EQ(ref[i].prec, res[i].prec);
    EXPECT_EQ(ref[i].recon, res[i].recon);
    EXPECT_EQ(ref[i].scale, res[i].scale);
    double max_diff = 0.0, max_ref = 0.0;
    size_t n_diff = 0;
    for (size_t j = 0; j < ref[i].data.size(); j++) {
      double d = std::abs(ref[i].data[j] - res[i].data[j]);
      if (memcmp(&ref[i].data[j], &res[i].data[j], sizeof(double)) != 0) n_diff++;
      max_diff = std::max(max_diff, d);
      max_ref = std::max(max_ref, std::abs(ref[i].data[j]));
    }
    comm_allreduce_max(max_diff);
    comm_allreduce_max(max_ref);
    double n = n_diff;
    comm_allreduce_sum(n);
    printfQuda("%-18s prec %d recon %2d: %8.0f values differ, max |diff| / max |x| = %.3e\n", slot_name[i], res[i].prec,
               res[i].recon, n, max_diff / max_ref);
    if (bitwise) {
      EXPECT_EQ(ref[i].link_max, res[i].link_max);
      EXPECT_EQ(n, 0.0) << "resident and host links differ";
    } else {
      // rounding in the coefficient combination, the Naik epsilon change or the recon-13 W, amplified
      // by recon-9 reconstruction and by reduced-precision storage
      double tol = res[i].prec == QUDA_HALF_PRECISION ? 2e-3 :
        res[i].prec == QUDA_SINGLE_PRECISION          ? 1e-6 :
        res[i].recon == QUDA_RECONSTRUCT_9            ? 1e-12 :
                                                        1e-13;
      EXPECT_LE(max_diff / max_ref, tol);
    }
  }
}

std::string getName(testing::TestParamInfo<test_t> param)
{
  auto [w_recon, long_recon, eps, switched] = param.param;
  std::stringstream ss;
  ss << "w" << w_recon << "_long" << long_recon << (eps != 0.0 ? "_naik" : "") << (switched ? "_switched" : "");
  return ss.str();
}

INSTANTIATE_TEST_SUITE_P(QUDA, HisqResidentLinkTest,
                         ::testing::Combine(::testing::Values(QUDA_RECONSTRUCT_NO, QUDA_RECONSTRUCT_13),
                                            ::testing::Values(QUDA_RECONSTRUCT_NO, QUDA_RECONSTRUCT_13, QUDA_RECONSTRUCT_9),
                                            ::testing::Values(0.0, -0.1), ::testing::Bool()),
                         getName);

// Batched and split-grid solves: a split grid copies the links with all their copies, and swaps copies of them back
// in, so the resident links need their copies for it, and those swapped back must again have none between solves.
// The solves on the resident links must give what they give on the host links, bitwise.
static QudaInvertParam multiSrcParam(const QudaGaugeParam &fat, int num_src, int parts)
{
  QudaInvertParam inv = newQudaInvertParam();
  setStaggeredInvertParam(inv);
  inv.dslash_type = QUDA_ASQTAD_DSLASH;
  inv.inv_type = QUDA_CG_INVERTER;
  inv.solution_type = QUDA_MATPC_SOLUTION;
  inv.solve_type = QUDA_DIRECT_PC_SOLVE;
  inv.matpc_type = QUDA_MATPC_EVEN_EVEN;
  inv.mass = 0.1;
  inv.mass_normalization = QUDA_MASS_NORMALIZATION;
  inv.cpu_prec = inv.cuda_prec = fat.cuda_prec;
  inv.cuda_prec_sloppy = fat.cuda_prec_sloppy;
  inv.cuda_prec_precondition = fat.cuda_prec_precondition;
  inv.cuda_prec_refinement_sloppy = fat.cuda_prec_refinement_sloppy;
  inv.cuda_prec_eigensolver = fat.cuda_prec_eigensolver;
  inv.tol = 1e-10;
  inv.tol_hq = 0.0;
  inv.residual_type = QUDA_L2_RELATIVE_RESIDUAL;
  inv.heavy_quark_check = 0;
  inv.maxiter = 2000;
  inv.reliable_delta = 0.1;
  inv.num_src = num_src;
  inv.num_src_per_sub_partition = num_src / parts;
  for (int d = 0; d < 4; d++) inv.split_grid[d] = d == 3 ? parts : 1;
  return inv;
}

static void multiSrcSolve(std::vector<ColorSpinorField> &x, std::vector<ColorSpinorField> &b, QudaInvertParam inv)
{
  std::vector<void *> hx(x.size()), hb(b.size());
  for (auto i = 0u; i < x.size(); i++) hx[i] = x[i].data();
  for (auto i = 0u; i < b.size(); i++) hb[i] = b[i].data();
  invertMultiSrcQuda(hx.data(), hb.data(), &inv);
}

class HisqResidentMultiSrcTest : public ::testing::TestWithParam<bool>
{
};

TEST_P(HisqResidentMultiSrcTest, solutions)
{
  const bool split = GetParam();
  const int parts = split ? comm_dim(3) : 1;
  if (split && parts == 1) GTEST_SKIP() << "a split grid needs more than one rank in t";
  const int num_src = 2 * parts;

  QudaGaugeParam fat_param, long_param;
  setLinkParams(fat_param, long_param, QUDA_RECONSTRUCT_NO, 0.0);
  QudaInvertParam inv = multiSrcParam(fat_param, num_src, parts);
  ColorSpinorParam cs_param;
  constructStaggeredTestSpinorParam(&cs_param, &inv, &gauge_param);
  std::vector<ColorSpinorField> b, x_host;
  for (int i = 0; i < num_src; i++) {
    b.emplace_back(cs_param);
    x_host.emplace_back(cs_param);
    auto *d = static_cast<double *>(b[i].data());
    for (size_t j = 0; j < b[i].Bytes() / sizeof(double); j++)
      d[j] = 2.0 * rand() / RAND_MAX - 1.0 + 0.001 * (comm_rank() + 1) * (i + 1);
  }

  std::vector<double> fat, lng;
  hostLinks(fat, lng, 0.0);
  loadGaugeQuda(fat.data(), &fat_param);
  loadGaugeQuda(lng.data(), &long_param);
  multiSrcSolve(x_host, b, inv);
  freeGaugeQuda();

  QudaGaugeParam u_param = residentUParam();
  loadGaugeQuda(milc_sitelink, &u_param);
  QudaGaugeParam aux_param = gauge_param;
  computeHisqAuxResidentQuda(&coeffs, &aux_param);
  loadKSLinkResidentQuda(&coeffs, 0.0, &fat_param, &long_param);

  // twice: the second solve is given the links the first swapped back
  for (int call = 0; call < 2; call++) {
    SCOPED_TRACE(call == 0 ? "first solve" : "second solve");
    std::vector<ColorSpinorField> x;
    for (int i = 0; i < num_src; i++) x.emplace_back(cs_param);
    multiSrcSolve(x, b, inv);
    for (auto f : {gaugeFatSloppy, gaugeFatPrecondition, gaugeFatRefinement, gaugeFatEigensolver, gaugeLongSloppy,
                   gaugeLongPrecondition, gaugeLongRefinement, gaugeLongEigensolver})
      EXPECT_EQ(f, nullptr) << "installed links have copies outside a solve";
    double n = 0.0, max_diff = 0.0;
    for (int i = 0; i < num_src; i++) {
      n += memcmp(x[i].data(), x_host[i].data(), x[i].Bytes()) != 0;
      auto *a = static_cast<double *>(x[i].data()), *r = static_cast<double *>(x_host[i].data());
      for (size_t j = 0; j < x[i].Bytes() / sizeof(double); j++) max_diff = std::max(max_diff, std::abs(a[j] - r[j]));
    }
    comm_allreduce_sum(n);
    comm_allreduce_max(max_diff);
    printfQuda("%s, call %d: %.0f of %d solutions differ from those on the host links, max |diff| = %.3e\n",
               split ? "split grid" : "batched", call, n, num_src, max_diff);
    EXPECT_EQ(n, 0.0) << "solutions on the resident links differ from those on the host links";
  }
  freeGaugeQuda();
}

INSTANTIATE_TEST_SUITE_P(QUDA, HisqResidentMultiSrcTest, ::testing::Bool(),
                         [](const testing::TestParamInfo<bool> &info) { return info.param ? "split" : "batched"; });

// Deflated solves: the eigensolver links of the resident links exist only during a solve, while the deflation space a
// solve preserves outlives it.  Deflated CG on the resident links, computing the space and then reusing it, must give
// what it gives on the host links, bitwise.  So must an operator built on the eigensolver links outside a solve, as
// MILC builds one to make a deflation space from that of the other parity.
static QudaEigParam deflationParam(QudaInvertParam &inv)
{
  QudaEigParam eig = newQudaEigParam();
  eig.eig_type = QUDA_EIG_TR_LANCZOS;
  eig.spectrum = QUDA_SPECTRUM_SR_EIG;
  eig.n_ev = eig.n_conv = eig.n_ev_deflate = 8;
  eig.n_kr = 32;
  eig.block_size = 1;
  eig.tol = 1e-8;
  eig.qr_tol = 1e-12;
  eig.max_restarts = 100;
  eig.require_convergence = QUDA_BOOLEAN_TRUE;
  eig.check_interval = 10;
  eig.use_pc = QUDA_BOOLEAN_TRUE;
  eig.use_norm_op = QUDA_BOOLEAN_FALSE;
  eig.use_dagger = QUDA_BOOLEAN_FALSE;
  eig.compute_gamma5 = QUDA_BOOLEAN_FALSE;
  eig.compute_svd = QUDA_BOOLEAN_FALSE;
  eig.use_eigen_qr = QUDA_BOOLEAN_TRUE;
  eig.use_poly_acc = QUDA_BOOLEAN_FALSE;
  eig.compute_evals_batch_size = 8;
  eig.preserve_deflation = QUDA_BOOLEAN_TRUE;
  eig.vec_infile[0] = eig.vec_outfile[0] = '\0';
  eig.invert_param = &inv;
  return eig;
}

// the solutions of two deflated solves, the second reusing the space the first preserved, and M applied to the first
// source by an operator built on the eigensolver links outside the solves
struct Deflated {
  std::vector<std::vector<char>> x;
  std::vector<int> iter;
  std::vector<char> mb;
};

bool createSolveLinksQuda(const QudaInvertParam &);
void freeSolveLinksQuda();
namespace quda
{
  void setDiracEigParam(DiracParam &, QudaInvertParam *, bool, bool);
}

static Deflated deflatedSolves(std::vector<ColorSpinorField> &b, const ColorSpinorParam &cs_param, QudaInvertParam inv,
                               bool resident)
{
  Deflated out;
  QudaEigParam eig = deflationParam(inv);
  inv.eig_param = &eig;
  for (int call = 0; call < 2; call++) {
    ColorSpinorField x(cs_param);
    invertQuda(x.data(), b[call].data(), &inv);
    out.x.emplace_back(static_cast<char *>(x.data()), static_cast<char *>(x.data()) + x.Bytes());
    out.iter.push_back(inv.iter);
    EXPECT_NE(eig.preserve_deflation_space, nullptr) << "the deflated solve preserved no deflation space";
    if (resident)
      for (auto f : {gaugeFatSloppy, gaugeFatPrecondition, gaugeFatRefinement, gaugeFatEigensolver, gaugeLongSloppy,
                     gaugeLongPrecondition, gaugeLongRefinement, gaugeLongEigensolver})
        EXPECT_EQ(f, nullptr) << "installed links have copies outside a solve";
  }
  delete reinterpret_cast<deflation_space *>(eig.preserve_deflation_space);

  // an operator on the eigensolver links outside a solve
  const bool created = createSolveLinksQuda(inv);
  EXPECT_EQ(created, resident) << "eigensolver links created other than for the resident links";
  EXPECT_NE(gaugeFatEigensolver, nullptr);
  EXPECT_EQ(gaugeFatEigensolver->Precision(), inv.cuda_prec_eigensolver);
  {
    DiracParam dirac_param;
    setDiracEigParam(dirac_param, &inv, true, false);
    std::unique_ptr<Dirac> dirac(Dirac::create(dirac_param));
    ColorSpinorParam param(b[0]);
    param.location = QUDA_CUDA_FIELD_LOCATION;
    param.setPrecision(inv.cuda_prec_eigensolver, inv.cuda_prec_eigensolver, true);
    ColorSpinorField in(param), mb(param);
    in = b[0];
    dirac->M(mb, in);
    ColorSpinorParam host_param(param);
    host_param.location = QUDA_CPU_FIELD_LOCATION;
    host_param.setPrecision(QUDA_DOUBLE_PRECISION);
    ColorSpinorField h(host_param);
    h = mb;
    out.mb.assign(static_cast<char *>(h.data()), static_cast<char *>(h.data()) + h.Bytes());
  }
  if (created) freeSolveLinksQuda();
  if (resident) EXPECT_EQ(gaugeFatEigensolver, nullptr) << "eigensolver links kept after the operator";
  return out;
}

class HisqResidentDeflationTest : public ::testing::Test
{
};

TEST_F(HisqResidentDeflationTest, solutions)
{
  QudaGaugeParam fat_param, long_param;
  setLinkParams(fat_param, long_param, QUDA_RECONSTRUCT_NO, 0.0);
  QudaInvertParam inv = multiSrcParam(fat_param, 1, 1);
  inv.tol_restart = 1e-4;
  ColorSpinorParam cs_param;
  constructStaggeredTestSpinorParam(&cs_param, &inv, &gauge_param);
  std::vector<ColorSpinorField> b;
  for (int i = 0; i < 2; i++) {
    b.emplace_back(cs_param);
    auto *d = static_cast<double *>(b[i].data());
    for (size_t j = 0; j < b[i].Bytes() / sizeof(double); j++)
      d[j] = 2.0 * rand() / RAND_MAX - 1.0 + 0.001 * (comm_rank() + 1) * (i + 1);
  }

  std::vector<double> fat, lng;
  hostLinks(fat, lng, 0.0);
  loadGaugeQuda(fat.data(), &fat_param);
  loadGaugeQuda(lng.data(), &long_param);
  auto host = deflatedSolves(b, cs_param, inv, false);
  freeGaugeQuda();

  QudaGaugeParam u_param = residentUParam();
  loadGaugeQuda(milc_sitelink, &u_param);
  QudaGaugeParam aux_param = gauge_param;
  computeHisqAuxResidentQuda(&coeffs, &aux_param);
  loadKSLinkResidentQuda(&coeffs, 0.0, &fat_param, &long_param);
  auto res = deflatedSolves(b, cs_param, inv, true);
  freeGaugeQuda();

  for (int call = 0; call < 2; call++) {
    double n = res.x[call] != host.x[call];
    comm_allreduce_sum(n);
    printfQuda("deflated solve %d: %d iterations on the resident links, %d on the host links, solutions %s\n", call,
               res.iter[call], host.iter[call], n == 0.0 ? "bitwise equal" : "differ");
    EXPECT_EQ(n, 0.0) << "deflated solve " << call << " on the resident links differs from that on the host links";
    EXPECT_EQ(res.iter[call], host.iter[call]);
  }
  double n = res.mb != host.mb;
  comm_allreduce_sum(n);
  EXPECT_EQ(n, 0.0) << "operator on the resident eigensolver links differs from that on the host links";
}

// HISQ fermion force: host links (V and W returned by computeKSLinkQuda, U from the host) against the
// resident links (V and W from computeHisqAuxResidentQuda, U the resident gauge field).  Both paths
// read the same data in the same layouts, so the momenta must agree bitwise.
static const int num_terms = 3;
static const int num_naik_terms = 1;

static std::vector<std::vector<double>> makeQuarks()
{
  std::vector<std::vector<double>> quarks(num_terms, std::vector<double>(V * stag_spinor_site_size));
  for (int i = 0; i < num_terms; i++)
    for (size_t j = 0; j < quarks[i].size(); j++)
      quarks[i][j] = 2.0 * rand() / RAND_MAX - 1.0 + 0.001 * (comm_rank() + 1) * (i + 1);
  return quarks;
}

static QudaGaugeParam forceParam(QudaReconstructType recon)
{
  QudaGaugeParam p = gauge_param;
  p.type = QUDA_GENERAL_LINKS;
  p.cpu_prec = p.cuda_prec = QUDA_DOUBLE_PRECISION;
  p.reconstruct = recon;
  p.gauge_order = QUDA_MILC_GAUGE_ORDER;
  p.use_resident_mom = false;
  p.make_resident_mom = false;
  p.return_result_mom = true;
  return p;
}

static std::vector<double> hostForce(QudaReconstructType recon, std::vector<std::vector<double>> &quarks,
                                     double **coeff, void *u = milc_sitelink)
{
  std::vector<double> v(4 * V * gauge_site_size), w(v.size()), mom(4 * V * mom_site_size, 0.0);
  QudaGaugeParam p = gauge_param;
  p.type = QUDA_GENERAL_LINKS;
  computeKSLinkQuda(v.data(), nullptr, w.data(), u, coeffs.fat7_coeff, &p);

  void *fermion[num_terms];
  for (int i = 0; i < num_terms; i++) fermion[i] = quarks[i].data();
  QudaGaugeParam f = forceParam(recon);
  computeHISQForceQuda(mom.data(), 0.37, coeffs.level2_coeff, coeffs.fat7_coeff, w.data(), v.data(), u, fermion,
                       num_terms, num_naik_terms, coeff, &f);
  return mom;
}

static std::vector<double> residentForce(QudaReconstructType recon, std::vector<std::vector<double>> &quarks,
                                         double **coeff)
{
  QudaGaugeParam u_param = residentUParam();
  loadGaugeQuda(milc_sitelink, &u_param);

  QudaGaugeParam aux_param = gauge_param;
  aux_param.reconstruct = recon;
  computeHisqAuxResidentQuda(&coeffs, &aux_param);

  std::vector<double> mom(4 * V * mom_site_size, 0.0);
  void *fermion[num_terms];
  for (int i = 0; i < num_terms; i++) fermion[i] = quarks[i].data();
  QudaGaugeParam f = forceParam(recon);
  computeHISQForceResidentQuda(mom.data(), 0.37, &coeffs, fermion, num_terms, num_naik_terms, coeff, &f, nullptr);

  freeGaugeQuda();
  return mom;
}

class HisqResidentForceTest : public ::testing::TestWithParam<QudaReconstructType>
{
};

TEST_P(HisqResidentForceTest, momentum)
{
  auto recon = GetParam();
  auto quarks = makeQuarks();
  double c[num_terms + num_naik_terms][2] = {{0.625, -0.058}, {0.21, 0.013}, {-0.44, 0.087}, {0.3125, -0.029}};
  double *coeff[num_terms + num_naik_terms] = {c[0], c[1], c[2], c[3]};

  auto ref = hostForce(recon, quarks, coeff);
  auto res = residentForce(recon, quarks, coeff);

  double max_diff = 0.0, max_ref = 0.0, n = 0.0;
  for (size_t j = 0; j < ref.size(); j++) {
    if (memcmp(&ref[j], &res[j], sizeof(double)) != 0) n++;
    max_diff = std::max(max_diff, std::abs(ref[j] - res[j]));
    max_ref = std::max(max_ref, std::abs(ref[j]));
  }
  comm_allreduce_max(max_diff);
  comm_allreduce_max(max_ref);
  comm_allreduce_sum(n);
  printfQuda("force recon %2d: %8.0f of %zu momentum values differ, max |diff| / max |x| = %.3e (max |x| = %.3e)\n",
             recon, n, ref.size(), max_diff / max_ref, max_ref);
  EXPECT_GT(max_ref, 0.0) << "zero force";
  EXPECT_EQ(n, 0.0) << "resident and host forces differ";
}

INSTANTIATE_TEST_SUITE_P(QUDA, HisqResidentForceTest, ::testing::Values(QUDA_RECONSTRUCT_NO, QUDA_RECONSTRUCT_13),
                         [](testing::TestParamInfo<QudaReconstructType> info) {
                           return std::string("recon") + std::to_string(info.param);
                         });

// HISQ fermion force on resident multi-shift solutions of two Naik epsilons, solved with links installed for
// epsilon 0 and then for epsilon -0.23 as MILC loads them, so the links of epsilon 0 are rebuilt by the force.  Against
// the force on the same solutions returned to the host, with the other parity of each made by the Dslash on the links
// installed for its epsilon, built afresh.  Each epsilon's long links have their own scale, which a reconstruct-13 field is
// reconstructed with, so they must be rebuilt with that of their own epsilon, not that of the epsilon loaded last.
// The rebuilt links agree with those installed to rounding only, as installed_links checks.
class HisqResidentForceSolutionsTest : public ::testing::TestWithParam<QudaReconstructType>
{
};

TEST_P(HisqResidentForceSolutionsTest, naik_epsilons)
{
  const auto recon = GetParam();
  const double eps[2] = {0.0, -0.23};
  const int num_offset = 2;
  const int num = 2 * num_offset;
  const int naik = num_offset; // the solutions of the nonzero epsilon, last

  QudaGaugeParam u_param = residentUParam();
  loadGaugeQuda(milc_sitelink, &u_param);
  QudaGaugeParam aux_param = gauge_param;
  aux_param.reconstruct = recon;
  computeHisqAuxResidentQuda(&coeffs, &aux_param);

  QudaGaugeParam fat_param, long_param;
  setLinkParams(fat_param, long_param, recon, 0.0);
  QudaInvertParam inv = multiSrcParam(fat_param, 1, 1);
  inv.num_offset = num_offset;
  for (int i = 0; i < num_offset; i++) {
    inv.offset[i] = 0.06 + i * 0.1;
    inv.tol_offset[i] = inv.tol;
    inv.tol_hq_offset[i] = 0.0;
  }
  ColorSpinorParam cs_param;
  constructStaggeredTestSpinorParam(&cs_param, &inv, &gauge_param);
  ColorSpinorField b(cs_param);
  auto *bd = static_cast<double *>(b.data());
  for (size_t j = 0; j < b.Bytes() / sizeof(double); j++)
    bd[j] = 2.0 * rand() / RAND_MAX - 1.0 + 0.001 * (comm_rank() + 1);

  // full-parity host quarks: each solution on the even parity, its Dslash on the odd
  const size_t half = b.Bytes() / sizeof(double);
  std::vector<std::vector<double>> quarks(num, std::vector<double>(2 * half));
  inv.make_resident_solution = 0;
  for (int e = 0; e < 2; e++) {
    // built afresh, so that both solves of an epsilon run on the same links
    freeKSLinkResidentQuda();
    setLinkParams(fat_param, long_param, recon, eps[e]);
    loadKSLinkResidentQuda(&coeffs, eps[e], &fat_param, &long_param);
    std::vector<ColorSpinorField> x, dx;
    std::vector<void *> hx;
    for (int i = 0; i < num_offset; i++) {
      x.emplace_back(cs_param);
      dx.emplace_back(cs_param);
      hx.push_back(x[i].data());
    }
    invertMultiShiftQuda(hx.data(), b.data(), &inv);
    for (int i = 0; i < num_offset; i++) {
      dslashQuda(dx[i].data(), x[i].data(), &inv, QUDA_ODD_PARITY);
      auto &q = quarks[e * num_offset + i];
      memcpy(q.data(), x[i].data(), half * sizeof(double));
      memcpy(q.data() + half, dx[i].data(), half * sizeof(double));
    }
  }

  // the same solves again, their solutions kept resident (a solve that does not keep its solutions releases those
  // resident, so these come after all the others)
  std::vector<void *> none(num_offset, nullptr);
  inv.make_resident_solution = 1;
  for (int e = 0; e < 2; e++) {
    // built afresh, so that both solves of an epsilon run on the same links
    freeKSLinkResidentQuda();
    setLinkParams(fat_param, long_param, recon, eps[e]);
    loadKSLinkResidentQuda(&coeffs, eps[e], &fat_param, &long_param);
    inv.append_resident_solution = e > 0;
    invertMultiShiftQuda(none.data(), b.data(), &inv);
  }

  double c[num + naik][2] = {{0.625, -0.058}, {0.21, 0.013}, {-0.44, 0.087}, {0.17, -0.021}, {0.3125, -0.029},
                             {-0.12, 0.041}};
  double *coeff[num + naik];
  for (int i = 0; i < num + naik; i++) coeff[i] = c[i];
  QudaGaugeParam f = forceParam(recon);

  std::vector<double> ref(4 * V * mom_site_size, 0.0), res(ref.size(), 0.0);
  void *fermion[num];
  for (int i = 0; i < num; i++) fermion[i] = quarks[i].data();
  computeHISQForceResidentQuda(ref.data(), 0.37, &coeffs, fermion, num, naik, coeff, &f, nullptr);

  inv.make_resident_solution = 0;
  inv.append_resident_solution = 0;
  inv.use_resident_solution = 1;
  computeHISQForceResidentQuda(res.data(), 0.37, &coeffs, nullptr, num, naik, coeff, &f, &inv);
  for (auto fld : {gaugeFatPrecise, gaugeLongPrecise}) EXPECT_EQ(fld, nullptr) << "fat and long links were not freed";

  double max_diff = 0.0, max_ref = 0.0;
  for (size_t j = 0; j < ref.size(); j++) {
    max_diff = std::max(max_diff, std::abs(ref[j] - res[j]));
    max_ref = std::max(max_ref, std::abs(ref[j]));
  }
  comm_allreduce_max(max_diff);
  comm_allreduce_max(max_ref);
  printfQuda("force on resident solutions, recon %2d: max |diff| / max |x| = %.3e (max |x| = %.3e)\n", recon,
             max_diff / max_ref, max_ref);
  EXPECT_GT(max_ref, 0.0) << "zero force";
  EXPECT_LE(max_diff / max_ref, 1e-13) << "force on resident solutions differs from that on the host solutions";

  freeGaugeQuda();
}

INSTANTIATE_TEST_SUITE_P(QUDA, HisqResidentForceSolutionsTest,
                         ::testing::Values(QUDA_RECONSTRUCT_NO, QUDA_RECONSTRUCT_13),
                         [](testing::TestParamInfo<QudaReconstructType> info) {
                           return std::string("recon") + std::to_string(info.param);
                         });

// The resident gauge field changing, in the order an MD step runs it: the gauge force (which keeps an
// extended copy of U with the staggered phases removed), the update of U, its reunitarization, then the
// HISQ links and force rebuilt for the new U.  The installed links and the force must be bitwise those
// of the host path on the new U, and the gauge observables computed from the resident field, whatever
// extended copy of it is held, must be bitwise those of a freshly loaded field.
static const double force_coeff[num_terms + num_naik_terms][2]
  = {{0.625, -0.058}, {0.21, 0.013}, {-0.44, 0.087}, {0.3125, -0.029}};

static int opp(int d) { return 7 - d; }

struct Observables {
  double ploop[2];
  std::vector<double> traces; // complex, interleaved
};

// the Polyakov loop and the traces of the six plaquettes at each site, from the resident field
static Observables residentObservables()
{
  const int num_paths = 6, length = 4;
  std::vector<std::vector<int>> loops;
  for (int mu = 0; mu < 4; mu++)
    for (int nu = mu + 1; nu < 4; nu++) loops.push_back({mu, nu, opp(mu), opp(nu)});
  int *paths[num_paths], lengths[num_paths];
  double loop_coeff[num_paths];
  for (int i = 0; i < num_paths; i++) {
    paths[i] = loops[i].data();
    lengths[i] = length;
    loop_coeff[i] = 1.0;
  }

  Observables o;
  polyakovLoopQuda(o.ploop, 3);
  o.traces.resize(2 * num_paths);
  computeGaugeLoopTraceQuda(reinterpret_cast<double _Complex *>(o.traces.data()), paths, lengths, loop_coeff, num_paths,
                            length, 1.0);
  return o;
}

static void expectSameObservables(const Observables &ref, const Observables &res, const char *when)
{
  SCOPED_TRACE(when);
  EXPECT_EQ(ref.ploop[0], res.ploop[0]) << "Polyakov loop";
  EXPECT_EQ(ref.ploop[1], res.ploop[1]) << "Polyakov loop";
  for (size_t i = 0; i < ref.traces.size(); i++) EXPECT_EQ(ref.traces[i], res.traces[i]) << "loop trace " << i / 2;
}

static Observables freshObservables(void *u, QudaReconstructType u_recon)
{
  QudaGaugeParam u_param = residentUParam(u_recon);
  loadGaugeQuda(u, &u_param);
  auto o = residentObservables();
  freeGaugeQuda();
  return o;
}

static size_t countDiffs(const std::vector<double> &a, const std::vector<double> &b)
{
  double n = 0;
  for (size_t j = 0; j < a.size(); j++)
    if (memcmp(&a[j], &b[j], sizeof(double)) != 0) n++;
  comm_allreduce_sum(n);
  return static_cast<size_t>(n);
}

// the reconstruct of W and the long links, of the resident U, and of the extended copy of U without its
// phases (INVALID: none unless U's reconstruct needs one)
using UpdateParam = std::tuple<QudaReconstructType, QudaReconstructType, QudaReconstructType>;

class HisqResidentUpdateTest : public ::testing::TestWithParam<UpdateParam>
{
protected:
  void TearDown() override { quda::setResidentExtendedGaugeReconstruct(QUDA_RECONSTRUCT_INVALID); }
};

TEST_P(HisqResidentUpdateTest, u_changes)
{
  const auto [recon, u_recon, ex_recon] = GetParam();
  quda::setResidentExtendedGaugeReconstruct(ex_recon);
  auto quarks = makeQuarks();
  double c[num_terms + num_naik_terms][2];
  memcpy(c, force_coeff, sizeof(c));
  double *coeff[num_terms + num_naik_terms] = {c[0], c[1], c[2], c[3]};
  void *fermion[num_terms];
  for (int i = 0; i < num_terms; i++) fermion[i] = quarks[i].data();

  // the gauge field the step starts from, with HISQ links built and installed from it
  const size_t n_link = 4 * V * gauge_site_size;
  std::vector<double> u(static_cast<double *>(milc_sitelink), static_cast<double *>(milc_sitelink) + n_link);
  QudaGaugeParam u_param = residentUParam(u_recon);
  loadGaugeQuda(u.data(), &u_param);
  QudaGaugeParam aux_param = gauge_param;
  aux_param.reconstruct = recon;
  computeHisqAuxResidentQuda(&coeffs, &aux_param);
  QudaGaugeParam fat_param, long_param;
  setLinkParams(fat_param, long_param, recon, 0.0);
  loadKSLinkResidentQuda(&coeffs, 0.0, &fat_param, &long_param);

  // gauge force from the resident field, as the MILC interface runs it with a resident field: it keeps
  // its extended copy of U, with the phases removed
  const int num_paths = 6, max_length = 3;
  std::vector<int> path_data(4 * num_paths * max_length);
  int *path_ptr[4][num_paths], **input_path_buf[4], length[num_paths];
  double loop_coeff[num_paths];
  for (int dir = 0; dir < 4; dir++) {
    int index = 0;
    for (int i = 0; i < num_paths; i++) path_ptr[dir][i] = &path_data[(dir * num_paths + i) * max_length];
    for (int i = 0; i < 4; ++i) {
      if (i == dir) continue;
      int *p = path_ptr[dir][index++];
      p[0] = i, p[1] = opp(dir), p[2] = opp(i);
      p = path_ptr[dir][index++];
      p[0] = opp(i), p[1] = opp(dir), p[2] = i;
    }
    input_path_buf[dir] = path_ptr[dir];
  }
  for (int i = 0; i < num_paths; i++) {
    length[i] = max_length;
    loop_coeff[i] = 1.0;
  }

  QudaGaugeParam step_param = residentUParam(u_recon);
  step_param.use_resident_gauge = 1;
  step_param.make_resident_gauge = 1;
  // the momentum is kept resident, as MILC keeps it across a step
  step_param.use_resident_mom = 0;
  step_param.make_resident_mom = 1;
  step_param.return_result_mom = 0;
  step_param.overwrite_mom = 1;
  computeGaugeForceQuda(nullptr, nullptr, input_path_buf, length, loop_coeff, num_paths, max_length, 0.1, &step_param);
  step_param.use_resident_mom = 1;

  // observables from the resident field with that extended copy held
  auto before = residentObservables();

  // the resident field's links, force and observables after a change of U, with the field as returned
  // to the host to compute their references from
  struct Stage {
    const char *name;
    std::vector<double> u;
    Observables obs;
    std::vector<Slot> links;
    std::vector<double> force;
  };
  std::vector<Stage> stages;
  auto measure = [&](const char *name) {
    Stage st {name, u, residentObservables(), {}, std::vector<double>(4 * V * mom_site_size, 0.0)};
    // V and W for the new U: the links installed from the previous U are freed before they are built
    computeHisqAuxResidentQuda(&coeffs, &aux_param);
    EXPECT_EQ(nullptr, gaugeFatPrecise) << name << ": fat links of the previous U still held";
    EXPECT_EQ(nullptr, gaugeLongPrecise) << name << ": long links of the previous U still held";
    loadKSLinkResidentQuda(&coeffs, 0.0, &fat_param, &long_param);
    st.links = downloadInstalled(fat_param);
    QudaGaugeParam f = forceParam(recon);
    computeHISQForceResidentQuda(st.force.data(), 0.37, &coeffs, fermion, num_terms, num_naik_terms, coeff, &f, nullptr);
    stages.push_back(std::move(st));
  };

  // update U with that momentum, then reunitarize it, each result returned to the host as MILC has it.
  // The links are rebuilt after each: MILC rebuilds them after updates that are not followed by a
  // reunitarization too.
  step_param.return_result_gauge = 1;
  updateGaugeFieldQuda(u.data(), nullptr, 0.05, 0, 0, &step_param);
  ASSERT_NE(0,
            countDiffs(
              u, std::vector<double>(static_cast<double *>(milc_sitelink), static_cast<double *>(milc_sitelink) + n_link)))
    << "the update left U unchanged";
  measure("after the update");
  projectSU3Quda(u.data(), 1e-6, &step_param);
  measure("after the reunitarization");
  freeGaugeQuda();

  // references from freshly loaded fields and the host path
  expectSameObservables(freshObservables(milc_sitelink, u_recon), before, "before the update");
  for (auto &st : stages) {
    SCOPED_TRACE(st.name);
    expectSameObservables(freshObservables(st.u.data(), u_recon), st.obs, st.name);

    auto ref_links = hostPath(recon, 0.0, st.u.data());
    for (size_t i = 0; i < ref_links.size(); i++) {
      SCOPED_TRACE(slot_name[i]);
      const auto &res = st.links[i];
      auto n = countDiffs(ref_links[i].data, res.data);
      double max_diff = 0.0, max_ref = 0.0;
      for (size_t j = 0; j < ref_links[i].data.size(); j++) {
        max_diff = std::max(max_diff, std::abs(ref_links[i].data[j] - res.data[j]));
        max_ref = std::max(max_ref, std::abs(ref_links[i].data[j]));
      }
      comm_allreduce_max(max_diff);
      comm_allreduce_max(max_ref);
      printfQuda("%s, %-18s prec %d recon %2d: %8zu values differ, max |diff| / max |x| = %.3e\n", st.name,
                 slot_name[i], res.prec, res.recon, n, max_diff / max_ref);
      if (recon == QUDA_RECONSTRUCT_NO && u_recon == QUDA_RECONSTRUCT_NO)
        EXPECT_EQ(0u, n) << "links differ from the host path on the new U";
      else // W in recon 13, or V and W built from U in recon 13, round differently from the host path's recon 18
        EXPECT_LE(max_diff / max_ref,
                  res.prec == QUDA_HALF_PRECISION     ? 2e-3 :
                    res.prec == QUDA_SINGLE_PRECISION ? 1e-6 :
                                                        1e-13)
          << "links differ from the host path on the new U";
    }

    auto ref_force = hostForce(recon, quarks, coeff, st.u.data());
    auto n = countDiffs(ref_force, st.force);
    double max_diff = 0.0, max_ref = 0.0;
    for (size_t j = 0; j < ref_force.size(); j++) {
      max_diff = std::max(max_diff, std::abs(ref_force[j] - st.force[j]));
      max_ref = std::max(max_ref, std::abs(ref_force[j]));
    }
    comm_allreduce_max(max_diff);
    comm_allreduce_max(max_ref);
    printfQuda("%s, force recon %2d: %zu of %zu momentum values differ, max |diff| / max |x| = %.3e\n", st.name, recon,
               n, ref_force.size(), max_diff / max_ref);
    if (u_recon == QUDA_RECONSTRUCT_NO)
      EXPECT_EQ(0u, n) << "force differs from the host path on the new U";
    else // V and W from U in recon 13
      EXPECT_LE(max_diff / max_ref, 1e-13) << "force differs from the host path on the new U";
  }
}

INSTANTIATE_TEST_SUITE_P(
  QUDA, HisqResidentUpdateTest,
  ::testing::Values(UpdateParam {QUDA_RECONSTRUCT_NO, QUDA_RECONSTRUCT_NO, QUDA_RECONSTRUCT_INVALID},
                    UpdateParam {QUDA_RECONSTRUCT_13, QUDA_RECONSTRUCT_NO, QUDA_RECONSTRUCT_INVALID},
                    UpdateParam {QUDA_RECONSTRUCT_13, QUDA_RECONSTRUCT_NO, QUDA_RECONSTRUCT_12},
                    UpdateParam {QUDA_RECONSTRUCT_13, QUDA_RECONSTRUCT_13, QUDA_RECONSTRUCT_12},
                    UpdateParam {QUDA_RECONSTRUCT_NO, QUDA_RECONSTRUCT_13, QUDA_RECONSTRUCT_INVALID}),
  [](testing::TestParamInfo<UpdateParam> info) {
    auto name = [](QudaReconstructType r) { return r == QUDA_RECONSTRUCT_INVALID ? std::string("none") : std::to_string(r); };
    return "recon" + name(std::get<0>(info.param)) + "_u" + name(std::get<1>(info.param)) + "_ex"
      + name(std::get<2>(info.param));
  });

int main(int argc, char **argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  auto app = make_app();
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

  ::testing::TestEventListeners &listeners = ::testing::UnitTest::GetInstance()->listeners();
  if (comm_rank() != 0) { delete listeners.Release(listeners.default_result_printer()); }

  init();
  int test_rc = RUN_ALL_TESTS();

  host_free(milc_sitelink);
  endQuda();
  finalizeComms();
  return test_rc;
}
