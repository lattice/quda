#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <quda.h>
#include "host_utils.h"
#include <command_line_params.h>
#include "gauge_field.h"
#include "misc.h"
#include "test.h"
#include "hisq_force_reference.h"
#include "ks_improved_force.h"
#include "unitarize_reference.h"
#include <sys/time.h>
#include <gtest/gtest.h>

quda::GaugeField *cudaFatLink = NULL;
quda::GaugeField *cpuFatLink = NULL;

quda::GaugeField *cudaOprod = NULL;
quda::GaugeField *cpuOprod = NULL;

quda::GaugeField *cudaResult = NULL;
quda::GaugeField *cpuResult = NULL;

quda::GaugeField *cpuReference = NULL;

static QudaGaugeParam gaugeParam;

// allocate memory
// set the layout, etc.
static void hisq_force_init()
{
  gaugeParam.X[0] = xdim;
  gaugeParam.X[1] = ydim;
  gaugeParam.X[2] = zdim;
  gaugeParam.X[3] = tdim;

  setDims(gaugeParam.X);

  gaugeParam.location = QUDA_CPU_FIELD_LOCATION;
  gaugeParam.cpu_prec = QUDA_DOUBLE_PRECISION;
  gaugeParam.cuda_prec = prec;
  gaugeParam.reconstruct = link_recon;
  gaugeParam.gauge_order = QUDA_QDP_GAUGE_ORDER;
  quda::GaugeFieldParam gParam(gaugeParam);
  gParam.create = QUDA_ZERO_FIELD_CREATE;
  gParam.link_type = QUDA_GENERAL_LINKS;
  gParam.ghostExchange = QUDA_GHOST_EXCHANGE_NO;
  gParam.anisotropy = 1;

  cpuFatLink = new quda::GaugeField(gParam);
  cpuOprod = new quda::GaugeField(gParam);
  cpuResult = new quda::GaugeField(gParam);
  cpuReference = new quda::GaugeField(gParam);

  // create "gauge fields"
  createSiteLinkCPU(*cpuFatLink, gaugeParam.cpu_prec, SiteLinkType::SITELINK_NOISY);
  createSiteLinkCPU(*cpuOprod, gaugeParam.cpu_prec, SiteLinkType::SITELINK_NOISY);

  gParam.location = QUDA_CUDA_FIELD_LOCATION;
  gParam.setPrecision(gaugeParam.cuda_prec, true);

  cudaFatLink = new quda::GaugeField(gParam);
  gParam.per_link_scale = true; // the input force carries per-link scales (bit-packed fp32)
  cudaOprod = new quda::GaugeField(gParam);
  gParam.per_link_scale = false; // the unitarized force has a global scale
  cudaResult = new quda::GaugeField(gParam);

  gParam.order = QUDA_QDP_GAUGE_ORDER;

  cudaFatLink->copy(*cpuFatLink);
  cudaOprod->copy(*cpuOprod);

  // The device copies round to the storage format (e.g., bit-packed fp32 fixed point). Hand the reference exactly
  // the inputs the device holds, so the comparison measures the kernel alone rather than that rounding amplified
  // by the unitarization.
  cpuFatLink->copy(*cudaFatLink);
  cpuOprod->copy(*cudaOprod);
}

static void hisq_force_end()
{
  delete cpuFatLink;
  delete cpuOprod;
  delete cpuResult;

  delete cudaFatLink;
  delete cudaOprod;
  delete cudaResult;

  delete cpuReference;
}

TEST(hisq_force_unitarize, verify)
{
  setVerbosity(verbosity);
  hisq_force_init();

  double unitarize_eps = 1e-5;
  const double hisq_force_filter = 5e-5;
  const double max_det_error = 1e-12;
  const bool allow_svd = true;
  const bool svd_only = false;
  const double svd_rel_err = 1e-8;
  const double svd_abs_err = 1e-8;

  quda::fermion_force::setUnitarizeForceConstants(unitarize_eps, hisq_force_filter, max_det_error, allow_svd, svd_only,
                                                  svd_rel_err, svd_abs_err);

  int *num_failures_dev = (int *)device_malloc(sizeof(int));
  qudaMemset(num_failures_dev, 0, sizeof(int));

  printfQuda("Calling unitarizeForce\n");
  quda::fermion_force::unitarizeForce(*cudaResult, *cudaOprod, *cudaFatLink, num_failures_dev);

  device_free(num_failures_dev);

  int res[4] = {1, 1, 1, 1};
  if (verify_results) {
    printfQuda("Calling unitarize_force_reference\n");
    unitarize_force_reference(*cpuResult, *cpuOprod, *cpuFatLink, hisq_force_filter);

    cpuReference->copy(*cudaResult);

    printfQuda("Comparing CPU and GPU results\n");
    double accuracy = prec == QUDA_DOUBLE_PRECISION ? 1e-10 : 1e-5;
    for (int dir = 0; dir < 4; ++dir) {
      res[dir] = compare_floats(cpuReference->data<void *>(dir), cpuResult->data<void *>(dir),
                                cpuReference->Volume() * gauge_site_size, accuracy, gaugeParam.cpu_prec);

      quda::comm_allreduce_int(res[dir]);
      res[dir] /= quda::comm_size();
    }

    // report the actual largest deviation, not just pass/fail against accuracy
    double max_dev = 0.0;
    for (int dir = 0; dir < 4; ++dir)
      max_dev = std::max(max_dev,
                         compare_floats_v2(cpuReference->data<void *>(dir), cpuResult->data<void *>(dir),
                                           cpuReference->Volume() * gauge_site_size, INFINITY, gaugeParam.cpu_prec));
    quda::comm_allreduce_max(max_dev);
    printfQuda("Max deviation: %.6e (tolerance %g)\n", max_dev, accuracy);
  }

  hisq_force_end();

  for (int dir = 0; dir < 4; ++dir) { ASSERT_EQ(res[dir], 1) << "Dir:" << dir; }
}

static void display_test_info()
{
  printfQuda("running the following fermion force computation test:\n");

  printfQuda("link_precision           link_reconstruct           space_dim(x/y/z)         T_dimension\n");
  printfQuda("%s                       %s                         %d/%d/%d                  %d \n", get_prec_str(prec),
             get_recon_str(link_recon), xdim, ydim, zdim, tdim);
}

int main(int argc, char **argv)
{
  // initalize google test
  ::testing::InitGoogleTest(&argc, argv);

  auto app = make_app();
  try {
    app->parse(argc, argv);
  } catch (const CLI::ParseError &e) {
    return app->exit(e);
  }

  initComms(argc, argv, gridsize_from_cmdline);
  // this test builds its own gauge links
  if (!gauge_input.empty() || !latfile.empty()) errorQuda("This test doesn't take --gauge-input or --load-gauge");
  initQuda(device_ordinal);

  display_test_info();

  int test_rc = RUN_ALL_TESTS();

  endQuda();
  finalizeComms();

  return test_rc;
}
