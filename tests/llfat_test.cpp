#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/time.h>

#include <gtest/gtest.h>

#include "quda.h"
#include "host_utils.h"
#include <command_line_params.h>
#include "index_utils.hpp"
#include "llfat_reference.h"
#include "misc.h"
#include "util_quda.h"
#include "malloc_quda.h"

#define TDIFF(a, b) (b.tv_sec - a.tv_sec + 0.000001 * (b.tv_usec - a.tv_usec))

static QudaGaugeFieldOrder gauge_order = QUDA_MILC_GAUGE_ORDER;

TEST(llfat, verify)
{
  cpu_prec = prec;
  host_gauge_data_type_size = cpu_prec;
  QudaGaugeParam qudaGaugeParam = newQudaGaugeParam();

  qudaGaugeParam.anisotropy = 1.0;

  qudaGaugeParam.X[0] = xdim;
  qudaGaugeParam.X[1] = ydim;
  qudaGaugeParam.X[2] = zdim;
  qudaGaugeParam.X[3] = tdim;

  setDims(qudaGaugeParam.X);
  setVerbosity(verbosity);

  qudaGaugeParam.cpu_prec = cpu_prec;
  qudaGaugeParam.cuda_prec = qudaGaugeParam.cuda_prec_sloppy = prec;
  qudaGaugeParam.gauge_order = gauge_order;
  qudaGaugeParam.type = QUDA_WILSON_LINKS;
  qudaGaugeParam.reconstruct = qudaGaugeParam.reconstruct_sloppy = link_recon;
  qudaGaugeParam.t_boundary = QUDA_ANTI_PERIODIC_T;
  qudaGaugeParam.staggered_phase_type = QUDA_STAGGERED_PHASE_MILC;
  qudaGaugeParam.gauge_fix = QUDA_GAUGE_FIXED_NO;

  const size_t bytes = V * gauge_site_size * host_gauge_data_type_size;

  void *fatlink = host_pinned_malloc(4 * bytes);
  void *longlink = host_pinned_malloc(4 * bytes);

  void *sitelink[4];
  for (int i = 0; i < 4; i++) sitelink[i] = host_pinned_malloc(bytes);
  createSiteLinkCPU(sitelink, qudaGaugeParam.cpu_prec, SiteLinkType::SITELINK_PHASE_MILC);

  void *milc_sitelink = safe_malloc(4 * bytes);
  if (gauge_order == QUDA_MILC_GAUGE_ORDER)
    reorderQDPtoMILC(milc_sitelink, sitelink, V, gauge_site_size, qudaGaugeParam.cpu_prec, qudaGaugeParam.cpu_prec);

  double act_path_coeff[6];
  for (int i = 0; i < 6; i++) { act_path_coeff[i] = 0.1 * i; }

  // only record the last call's performance
  // the first one is for creating the cpu/cuda data structures
  struct timeval t0, t1;

  printfQuda("Tuning...\n");
  computeKSLinkQuda(fatlink, longlink, NULL, milc_sitelink, act_path_coeff, &qudaGaugeParam);

  printfQuda("Running %d iterations of computation\n", niter);
  gettimeofday(&t0, NULL);
  for (int i = 0; i < niter; i++)
    computeKSLinkQuda(fatlink, longlink, NULL, milc_sitelink, act_path_coeff, &qudaGaugeParam);
  gettimeofday(&t1, NULL);

  double secs = TDIFF(t0, t1);

  if (verify_results) {
    quda::GaugeFieldParam param(qudaGaugeParam, nullptr, QUDA_GENERAL_LINKS);
    param.location = QUDA_CPU_FIELD_LOCATION;
    param.ghostExchange = QUDA_GHOST_EXCHANGE_NO;
    param.create = QUDA_NULL_FIELD_CREATE;
    param.order = QUDA_QDP_GAUGE_ORDER;
    param.reconstruct = QUDA_RECONSTRUCT_NO;

    quda::GaugeFieldParam param_ex(param);
    param_ex.ghostExchange = QUDA_GHOST_EXCHANGE_EXTENDED;
    for (int d = 0; d < 4; d++) {
      param_ex.r[d] = host_ref_R[d];
      param_ex.x[d] = param.x[d] + 2 * param_ex.r[d];
    }

    quda::GaugeField link(param), reference(param), result(param);
    quda::GaugeField link_ex(param_ex), reference_ex(param_ex);
    for (int d = 0; d < 4; d++) memcpy(link.data(d), sitelink[d], bytes);
    copyExtendedGauge(link_ex, link, QUDA_CPU_FIELD_LOCATION);
    link_ex.exchangeExtendedGhost(link_ex.R(), true);

    const double tol = getTolerance(prec);
    auto result_array = result.data_array<void *>();

    computeFatLinkCPU(reference_ex, link_ex, act_path_coeff);
    copyExtendedGauge(reference, reference_ex, QUDA_CPU_FIELD_LOCATION);
    reorderMILCtoQDP(result_array.data, fatlink, V, gauge_site_size, qudaGaugeParam.cpu_prec, qudaGaugeParam.cpu_prec);
    auto [fat_pass, fat_level] = compare_link_fields(result, "GPU results: ", reference, "CPU reference results:", tol);
    EXPECT_TRUE(fat_pass) << "Fat links do not agree with the CPU reference (accuracy level " << fat_level << ")";

    computeLongLinkCPU(reference_ex, link_ex, act_path_coeff);
    copyExtendedGauge(reference, reference_ex, QUDA_CPU_FIELD_LOCATION);
    reorderMILCtoQDP(result_array.data, longlink, V, gauge_site_size, qudaGaugeParam.cpu_prec, qudaGaugeParam.cpu_prec);
    auto [long_pass, long_level] = compare_link_fields(result, "GPU results: ", reference, "CPU reference results:", tol);
    EXPECT_TRUE(long_pass) << "Long links do not agree with the CPU reference (accuracy level " << long_level << ")";
  }

  int volume = qudaGaugeParam.X[0] * qudaGaugeParam.X[1] * qudaGaugeParam.X[2] * qudaGaugeParam.X[3];
  long long flops = 61632 * (long long)niter;
  flops += (252 * 4) * (long long)niter; // long-link contribution

  double perf = flops * volume / (secs * 1024 * 1024 * 1024);
  printfQuda("link computation time =%.2f ms, flops= %.2f Gflops\n", (secs * 1000) / niter, perf);

  for (int i = 0; i < 4; i++) host_free(sitelink[i]);
  host_free(fatlink);
  host_free(longlink);
  host_free(milc_sitelink);
}

static void display_test_info()
{
  printfQuda("running the following test:\n");

  printfQuda("link_precision           link_reconstruct           space_dimension        T_dimension       Ordering\n");
  printfQuda("%s                       %s                         %d/%d/%d/                  %d             %s \n",
             get_prec_str(prec), get_recon_str(link_recon), xdim, ydim, zdim, tdim, get_gauge_order_str(gauge_order));

  printfQuda("Grid partition info:     X  Y  Z  T\n");
  printfQuda("                         %d  %d  %d  %d\n", dimPartitioned(0), dimPartitioned(1), dimPartitioned(2),
             dimPartitioned(3));
}

int main(int argc, char **argv)
{
  ::testing::InitGoogleTest(&argc, argv);

  // default to 18 reconstruct, 8^3 x 8
  link_recon = QUDA_RECONSTRUCT_NO;
  xdim = ydim = zdim = tdim = 8;
  cpu_prec = prec = QUDA_DOUBLE_PRECISION;

  auto app = make_app();
  CLI::TransformPairs<QudaGaugeFieldOrder> gauge_order_map {{"milc", QUDA_MILC_GAUGE_ORDER},
                                                            {"qdp", QUDA_QDP_GAUGE_ORDER}};
  app->add_option("--gauge-order", gauge_order, "")->transform(CLI::QUDACheckedTransformer(gauge_order_map));
  try {
    app->parse(argc, argv);
  } catch (const CLI::ParseError &e) {
    return app->exit(e);
  }

  initComms(argc, argv, gridsize_from_cmdline);
  initQuda(device_ordinal);
  display_test_info();

  ::testing::TestEventListeners &listeners = ::testing::UnitTest::GetInstance()->listeners();
  if (quda::comm_rank() != 0) { delete listeners.Release(listeners.default_result_printer()); }

  int test_rc = RUN_ALL_TESTS();

  endQuda();
  finalizeComms();
  return test_rc;
}
