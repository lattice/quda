#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <quda.h>
#include <quda_internal.h>
#include <gauge_field.h>
#include <instantiate.h>

#include <misc.h>
#include <timer.h>
#include <gauge_tools.h>
#include <tune_quda.h>

#include <pgauge_monte.h>
#include <random_quda.h>
#include <unitarization_links.h>

#include <io/gauge_io.h>

#include "test.h"
#include "gauge_utils.h"

using namespace quda;

//***********************************************************//
// This boolean controls whether or not the full Google test //
// is done. If the user passes a value of 1 or 2 to --test   //
// then a single instance of OVR or FFT gauge fixing is done //
// and the value of this bool is set to false. Otherwise the //
// Google tests are performed.                               //
//***********************************************************//
bool execute = true;

bool host_gauge_input;
bool gauge_store;

std::array<std::vector<char>, 4> host_gauge;

using test_t = ::testing::tuple<QudaPrecision>;

struct GaugeAlgTest : public ::testing::TestWithParam<test_t> {
  QudaPrecision precision;
  QudaGaugeParam param;
  Timer<false> a0, a1;
  GaugeField *U;
  array<real_t, 3> plaq;

  GaugeAlgTest() : precision(::testing::get<0>(GetParam())) { }

  void SetReunitarizationConsts()
  {
    const double unitarize_eps = 1e-14;
    const double max_error = 1e-10;
    const int reunit_allow_svd = 1;
    const int reunit_svd_only = 0;
    const double svd_rel_error = 1e-6;
    const double svd_abs_error = 1e-6;
    setUnitarizeLinksConstants(unitarize_eps, max_error, reunit_allow_svd, reunit_svd_only, svd_rel_error, svd_abs_error);
  }

  bool comparePlaquette(array<real_t, 3> &a, array<real_t, 3> &b)
  {
    auto a0 = std::abs(a[0] - b[0]);
    auto a1 = std::abs(a[1] - b[1]);
    auto a2 = std::abs(a[2] - b[2]);
    // gauge fixing rounds every link on each of up to gf_maxiter iterations
    real_t prec_val = U->toleranceSU3() * std::sqrt(static_cast<double>(gf_maxiter));
    return ((a0 < prec_val) && (a1 < prec_val) && (a2 < prec_val));
  }

  bool CheckDeterminant(complex_t &detu)
  {
    real_t prec_val = U->toleranceSU3();
    return (std::abs(real_t(1.0) - detu.real()) < prec_val && std::abs(detu.imag()) < prec_val);
  }

  virtual void SetUp()
  {
#ifndef QUDA_BUILD_NATIVE_FFT // skip FFT tests if FFT not available
    const ::testing::TestInfo *const test_info = ::testing::UnitTest::GetInstance()->current_test_info();
    const char *name = test_info->name();
    if (strncmp(name, "Landau_FFT", 10) == 0 || strncmp(name, "Coulomb_FFT", 11) == 0) {
      execute = false;
      GTEST_SKIP();
    }
#endif
    if (!is_enabled(precision)) {
      execute = false;
      GTEST_SKIP();
    }

    if (execute) {
      setVerbosity(verbosity);
      param = newQudaGaugeParam();

      // Setup gauge container.
      setWilsonGaugeParam(param);
      param.cuda_prec = precision;
      param.t_boundary = QUDA_PERIODIC_T;

      // Reunitarization setup
      int *num_failures_h = (int *)host_pinned_malloc(sizeof(int));
      int *num_failures_d = (int *)get_mapped_device_pointer(num_failures_h);
      SetReunitarizationConsts();

      a0.start();

      // If no field is given on the command line, create a physical quenched field on the device
      if (!host_gauge_input) {
        GaugeFieldParam gParam(param);
        gParam.location = QUDA_CUDA_FIELD_LOCATION;
        gParam.ghostExchange = QUDA_GHOST_EXCHANGE_EXTENDED;
        gParam.create = QUDA_NULL_FIELD_CREATE;
        gParam.reconstruct = link_recon;
        gParam.setPrecision(precision, true);
        for (int d = 0; d < 4; d++) {
          if (comm_dim_partitioned(d)) gParam.r[d] = 2;
          gParam.x[d] += 2 * gParam.r[d];
        }

        U = new GaugeField(gParam);

        RNG randstates(*U, 1234);

        int nsteps = heatbath_num_steps;
        int nhbsteps = heatbath_num_heatbath_per_step;
        int novrsteps = heatbath_num_overrelax_per_step;
        double beta_value = heatbath_beta_value;
        a1.start();

        InitGaugeField(*U, randstates);

        for (int step = 1; step <= nsteps; ++step) {
          printfQuda("Step %d\n", step);
          Monte(*U, randstates, beta_value, nhbsteps, novrsteps);

          // Reunitarization
          *num_failures_h = 0;
          unitarizeLinks(*U, num_failures_d);
          qudaDeviceSynchronize();
          if (*num_failures_h > 0) errorQuda("Error in the unitarization (%d errors)", *num_failures_h);
          plaq = plaquette(*U);
          printfQuda("Plaq: %.16e, %.16e, %.16e\n", double(plaq[0]), double(plaq[1]), double(plaq[2]));
        }

        a1.stop();
        printfQuda("Time Monte -> %.6f s\n", a1.last());
      } else {

        // If a field is loaded, create a device field and copy
        printfQuda("Copying gauge field from host\n");
        param.location = QUDA_CPU_FIELD_LOCATION;
        void *h_gauge[] = {host_gauge[0].data(), host_gauge[1].data(), host_gauge[2].data(), host_gauge[3].data()};
        GaugeFieldParam gauge_field_param(param, h_gauge);
        gauge_field_param.ghostExchange = QUDA_GHOST_EXCHANGE_NO;
        GaugeField *host = GaugeField::Create(gauge_field_param);

        // switch the parameters for creating the mirror precise cuda gauge field
        gauge_field_param.location = QUDA_CUDA_FIELD_LOCATION;
        gauge_field_param.create = QUDA_NULL_FIELD_CREATE;
        gauge_field_param.reconstruct = param.reconstruct;
        gauge_field_param.setPrecision(param.cuda_prec, true);

        if (comm_partitioned()) {
          lat_dim_t R = {0, 0, 0, 0};
          for (int d = 0; d < 4; d++)
            if (comm_dim_partitioned(d)) R[d] = 2;
          static TimeProfile GaugeFix("GaugeFix");
          GaugeField *tmp = new GaugeField(gauge_field_param);
          tmp->copy(*host);
          U = createExtendedGauge(*tmp, R, GaugeFix);
          delete tmp;
        } else {
          U = new GaugeField(gauge_field_param);
          U->copy(*host);
        }

        delete host;

        // Reunitarization
        *num_failures_h = 0;
        unitarizeLinks(*U, num_failures_d);
        qudaDeviceSynchronize();
        if (*num_failures_h > 0) errorQuda("Error in the unitarization (%d errors)", *num_failures_h);

        plaq = plaquette(*U);
        printfQuda("Plaq: %.16e, %.16e, %.16e\n", double(plaq[0]), double(plaq[1]), double(plaq[2]));
      }

      // If a specific test type is requested, perfrom it now and then
      // turn off all Google tests in the tear down.
      switch (test_type) {
      case 0:
        // Do the Google testing
        break;
      case 1: run_ovr(); break;
      case 2: run_fft(); break;
      default: errorQuda("Invalid test type %d", test_type);
      }

      host_free(num_failures_h);
    }
  }

  virtual void TearDown()
  {
    if (execute) {
      auto detu = getLinkDeterminant(*U);
      auto tru = getLinkTrace(*U);
      printfQuda("Det: %.16e:%.16e\n", double(detu.real()), double(detu.imag()));
      printfQuda("Tr: %.16e:%.16e\n", double(tru.real()) / 3.0, double(tru.imag()) / 3.0);

      delete U;
      // Release all temporary memory used for data exchange between GPUs in multi-GPU mode
      PGaugeExchangeFree();

      a0.stop();
      printfQuda("Time -> %.6f s\n", a0.last());
    }
    // Reset execute.  If we performed a specific instance, switch off the Google testing.
    execute = (test_type == 0);
  }

  virtual void run_ovr()
  {
    if (execute) {
      gaugeFixingOVR(*U, gf_gauge_dir, gf_maxiter, gf_verbosity_interval, gf_ovr_relaxation_boost, gf_tolerance,
                     gf_reunit_interval, gf_theta_condition);
      auto plaq_gf = plaquette(*U);
      printfQuda("Plaq:    %.16e, %.16e, %.16e\n", double(plaq[0]), double(plaq[1]), double(plaq[2]));
      printfQuda("Plaq GF: %.16e, %.16e, %.16e\n", double(plaq_gf[0]), double(plaq_gf[1]), double(plaq_gf[2]));
      ASSERT_TRUE(comparePlaquette(plaq, plaq_gf));
      // Save if output string is specified
      if (gauge_store) save_gauge();
    }
  }
  virtual void run_fft()
  {
    if (execute) {
      if (!comm_partitioned()) {
        printfQuda("Landau gauge fixing with steepest descent method with FFTs\n");
        gaugeFixingFFT(*U, gf_gauge_dir, gf_maxiter, gf_verbosity_interval, gf_fft_alpha, gf_fft_autotune, gf_tolerance,
                       gf_theta_condition);

        auto plaq_gf = plaquette(*U);
        printfQuda("Plaq:    %.16e, %.16e, %.16e\n", double(plaq[0]), double(plaq[1]), double(plaq[2]));
        printfQuda("Plaq GF: %.16e, %.16e, %.16e\n", double(plaq_gf[0]), double(plaq_gf[1]), double(plaq_gf[2]));
        ASSERT_TRUE(comparePlaquette(plaq, plaq_gf));
        // Save if output string is specified
        if (gauge_store) save_gauge();
      } else {
        errorQuda("Cannot perform FFT gauge fixing with MPI partitions.");
      }
    }
  }

  virtual void save_gauge()
  {
    printfQuda("Saving the gauge field to file %s\n", gauge_outfile.c_str());

    QudaGaugeParam gauge_param = newQudaGaugeParam();
    setWilsonGaugeParam(gauge_param);
    gauge_param.t_boundary = QUDA_PERIODIC_T;

    std::array<void *, 4> cpu_gauge;
    for (int dir = 0; dir < 4; dir++) { cpu_gauge[dir] = safe_malloc(V * gauge_site_size * gauge_param.cpu_prec); }

    GaugeFieldParam gParam(param);
    gParam.location = QUDA_CUDA_FIELD_LOCATION;
    gParam.ghostExchange = QUDA_GHOST_EXCHANGE_NO;
    gParam.create = QUDA_NULL_FIELD_CREATE;
    gParam.link_type = param.type;
    gParam.reconstruct = param.reconstruct;
    gParam.setPrecision(gParam.Precision(), true);

    GaugeField *gauge = new GaugeField(gParam);

    // copy into regular field
    copyExtendedGauge(*gauge, *U, QUDA_CUDA_FIELD_LOCATION);
    saveGaugeFieldQuda(cpu_gauge.data(), (void *)gauge, &gauge_param);

    // Write to disk
    GaugeIO(gauge_outfile, FileIOParam(gauge_param.file_io_param))
      .save(plainHostGaugeFieldReference(cpu_gauge, gauge_param.cpu_prec, gauge_param.X));

    for (int dir = 0; dir < 4; dir++) host_free(cpu_gauge[dir]);
    delete gauge;
  }
};

TEST_P(GaugeAlgTest, Generation)
{
  if (execute && !host_gauge_input) {
    auto detu = getLinkDeterminant(*U);
    ASSERT_TRUE(CheckDeterminant(detu));
  }
}

TEST_P(GaugeAlgTest, Landau_Overrelaxation)
{
  if (execute) {
    printfQuda("Landau gauge fixing with overrelaxation\n");
    gaugeFixingOVR(*U, 4, gf_maxiter, gf_verbosity_interval, gf_ovr_relaxation_boost, gf_tolerance, gf_reunit_interval,
                   gf_theta_condition);
    auto plaq_gf = plaquette(*U);
    printfQuda("Plaq:    %.16e, %.16e, %.16e\n", double(plaq[0]), double(plaq[1]), double(plaq[2]));
    printfQuda("Plaq GF: %.16e, %.16e, %.16e\n", double(plaq_gf[0]), double(plaq_gf[1]), double(plaq_gf[2]));
    ASSERT_TRUE(comparePlaquette(plaq, plaq_gf));
  }
}

TEST_P(GaugeAlgTest, Coulomb_Overrelaxation)
{
  if (execute) {
    printfQuda("Coulomb gauge fixing with overrelaxation\n");
    gaugeFixingOVR(*U, 3, gf_maxiter, gf_verbosity_interval, gf_ovr_relaxation_boost, gf_tolerance, gf_reunit_interval,
                   gf_theta_condition);
    auto plaq_gf = plaquette(*U);
    printfQuda("Plaq:    %.16e, %.16e, %.16e\n", double(plaq[0]), double(plaq[1]), double(plaq[2]));
    printfQuda("Plaq GF: %.16e, %.16e, %.16e\n", double(plaq_gf[0]), double(plaq_gf[1]), double(plaq_gf[2]));
    ASSERT_TRUE(comparePlaquette(plaq, plaq_gf));
  }
}

TEST_P(GaugeAlgTest, Landau_FFT)
{
  if (execute) {
    if (!comm_partitioned()) {
      printfQuda("Landau gauge fixing with steepest descent method with FFTs\n");
      gaugeFixingFFT(*U, 4, gf_maxiter, gf_verbosity_interval, gf_fft_alpha, gf_fft_autotune, gf_tolerance,
                     gf_theta_condition);
      auto plaq_gf = plaquette(*U);
      printfQuda("Plaq:    %.16e, %.16e, %.16e\n", double(plaq[0]), double(plaq[1]), double(plaq[2]));
      printfQuda("Plaq GF: %.16e, %.16e, %.16e\n", double(plaq_gf[0]), double(plaq_gf[1]), double(plaq_gf[2]));
      ASSERT_TRUE(comparePlaquette(plaq, plaq_gf));
    }
  }
}

TEST_P(GaugeAlgTest, Coulomb_FFT)
{
  if (execute) {
    if (!comm_partitioned()) {
      printfQuda("Coulomb gauge fixing with steepest descent method with FFTs\n");
      gaugeFixingFFT(*U, 4, gf_maxiter, gf_verbosity_interval, gf_fft_alpha, gf_fft_autotune, gf_tolerance,
                     gf_theta_condition);
      auto plaq_gf = plaquette(*U);
      printfQuda("Plaq:    %.16e, %.16e, %.16e\n", double(plaq[0]), double(plaq[1]), double(plaq[2]));
      printfQuda("Plaq GF: %.16e, %.16e, %.16e\n", double(plaq_gf[0]), double(plaq_gf[1]), double(plaq_gf[2]));
      ASSERT_TRUE(comparePlaquette(plaq, plaq_gf));
    }
  }
}

struct gauge_alg_test : quda_test {

  void display_info() const override
  {
    quda_test::display_info();

    switch (test_type) {
    case 0: printfQuda("\n Google testing\n"); break;
    case 1: printfQuda("\nOVR gauge fix\n"); break;
    case 2: printfQuda("\nFFT gauge fix\n"); break;
    default: errorQuda("Undefined test type %d given", test_type);
    }

    printfQuda("prec    sloppy_prec    link_recon  sloppy_link_recon S_dimension T_dimension Ls_dimension\n");
    printfQuda("%s   %s             %s            %s            %d/%d/%d          %d         %d\n", get_prec_str(prec),
               get_prec_str(prec_sloppy), get_recon_str(link_recon), get_recon_str(link_recon_sloppy), xdim, ydim, zdim,
               tdim, Lsdim);
  }

  void add_command_line_group(std::shared_ptr<QUDAApp> app) const override
  {
    quda_test::add_command_line_group(app);
    add_gaugefix_option_group(app);
    add_heatbath_option_group(app);

    test_type = 0;
    CLI::TransformPairs<int> test_type_map {{"Google", 0}, {"OVR", 1}, {"FFT", 2}};
    app->add_option("--test", test_type, "Test method")->transform(CLI::CheckedTransformer(test_type_map));
  }

  gauge_alg_test(int argc, char **argv) : quda_test("Gauge Alg Test", argc, argv) { }
};

INSTANTIATE_TEST_SUITE_P(GaugeAlgTest, GaugeAlgTest,
                         testing::Combine(testing::Values(QUDA_SINGLE_PRECISION, QUDA_DOUBLE_PRECISION)),
                         [](testing::TestParamInfo<test_t> param) {
                           return std::string(get_prec_str(testing::get<0>(param.param)));
                         });

int main(int argc, char **argv)
{
  gauge_alg_test test(argc, argv);
  test.init();

  QudaGaugeParam gauge_param = newQudaGaugeParam();
  setWilsonGaugeParam(gauge_param);
  gauge_param.t_boundary = QUDA_PERIODIC_T;

  // a bare --load-gauge also takes the host path, so that constructHostGaugeInputField reports it
  host_gauge_input = !gauge_input.empty() || !latfile.empty();
  gauge_store = (gauge_outfile.size() > 0);

  // If a gauge field is given on the command line, we must allocate host memory.
  // Otherwise we generate a quenched field on the device.
  if (host_gauge_input) {
    printfQuda("Constructing the gauge field on the host\n");
    for (int dir = 0; dir < 4; dir++) { host_gauge[dir].resize(V * gauge_site_size * host_gauge_data_type_size); }
    void *h_gauge[] = {host_gauge[0].data(), host_gauge[1].data(), host_gauge[2].data(), host_gauge[3].data()};
    constructHostGaugeInputField(h_gauge, gauge_param, argc, argv);
  }

  return test.execute(); // run tests
}
