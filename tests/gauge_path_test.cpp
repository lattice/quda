#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <quda.h>
#include <gauge_field.h>
#include <instantiate.h>
#include <gtest/gtest.h>
#include <timer.h>
#include <gauge_path_quda.h>

#include "command_line_params.h"
#include "host_utils.h"
#include "momentum_utils.h"
#include "misc.h"
#include "gauge_force_reference.h"
#include "test.h"

static QudaGaugeFieldOrder gauge_order = QUDA_QDP_GAUGE_ORDER;

int length[] = {
  3, 3, 3, 3, 3, 3, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
  5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
};

float loop_coeff_f[] = {
  1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0, 3.1, 3.2, 3.3, 3.4,
  3.5, 3.6, 3.7, 3.8, 3.9, 4.0, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9, 5.0,
  5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 5.9, 5.0, 6.1, 6.2, 6.3, 6.4, 6.5, 6.6,
};

int path_dir_x[][5] = {
  {1, 7, 6},       {6, 7, 1},       {2, 7, 5},       {5, 7, 2},       {3, 7, 4},       {4, 7, 3},       {0, 1, 7, 7, 6},
  {1, 7, 7, 6, 0}, {6, 7, 7, 1, 0}, {0, 6, 7, 7, 1}, {0, 2, 7, 7, 5}, {2, 7, 7, 5, 0}, {5, 7, 7, 2, 0}, {0, 5, 7, 7, 2},
  {0, 3, 7, 7, 4}, {3, 7, 7, 4, 0}, {4, 7, 7, 3, 0}, {0, 4, 7, 7, 3}, {6, 6, 7, 1, 1}, {1, 1, 7, 6, 6}, {5, 5, 7, 2, 2},
  {2, 2, 7, 5, 5}, {4, 4, 7, 3, 3}, {3, 3, 7, 4, 4}, {1, 2, 7, 6, 5}, {5, 6, 7, 2, 1}, {1, 5, 7, 6, 2}, {2, 6, 7, 5, 1},
  {6, 2, 7, 1, 5}, {5, 1, 7, 2, 6}, {6, 5, 7, 1, 2}, {2, 1, 7, 5, 6}, {1, 3, 7, 6, 4}, {4, 6, 7, 3, 1}, {1, 4, 7, 6, 3},
  {3, 6, 7, 4, 1}, {6, 3, 7, 1, 4}, {4, 1, 7, 3, 6}, {6, 4, 7, 1, 3}, {3, 1, 7, 4, 6}, {2, 3, 7, 5, 4}, {4, 5, 7, 3, 2},
  {2, 4, 7, 5, 3}, {3, 5, 7, 4, 2}, {5, 3, 7, 2, 4}, {4, 2, 7, 3, 5}, {5, 4, 7, 2, 3}, {3, 2, 7, 4, 5},
};

int path_dir_y[][5] = {
  {2, 6, 5},       {5, 6, 2},       {3, 6, 4},       {4, 6, 3},       {0, 6, 7},       {7, 6, 0},       {1, 2, 6, 6, 5},
  {2, 6, 6, 5, 1}, {5, 6, 6, 2, 1}, {1, 5, 6, 6, 2}, {1, 3, 6, 6, 4}, {3, 6, 6, 4, 1}, {4, 6, 6, 3, 1}, {1, 4, 6, 6, 3},
  {1, 0, 6, 6, 7}, {0, 6, 6, 7, 1}, {7, 6, 6, 0, 1}, {1, 7, 6, 6, 0}, {5, 5, 6, 2, 2}, {2, 2, 6, 5, 5}, {4, 4, 6, 3, 3},
  {3, 3, 6, 4, 4}, {7, 7, 6, 0, 0}, {0, 0, 6, 7, 7}, {2, 3, 6, 5, 4}, {4, 5, 6, 3, 2}, {2, 4, 6, 5, 3}, {3, 5, 6, 4, 2},
  {5, 3, 6, 2, 4}, {4, 2, 6, 3, 5}, {5, 4, 6, 2, 3}, {3, 2, 6, 4, 5}, {2, 0, 6, 5, 7}, {7, 5, 6, 0, 2}, {2, 7, 6, 5, 0},
  {0, 5, 6, 7, 2}, {5, 0, 6, 2, 7}, {7, 2, 6, 0, 5}, {5, 7, 6, 2, 0}, {0, 2, 6, 7, 5}, {3, 0, 6, 4, 7}, {7, 4, 6, 0, 3},
  {3, 7, 6, 4, 0}, {0, 4, 6, 7, 3}, {4, 0, 6, 3, 7}, {7, 3, 6, 0, 4}, {4, 7, 6, 3, 0}, {0, 3, 6, 7, 4}};

int path_dir_z[][5] = {
  {3, 5, 4},       {4, 5, 3},       {0, 5, 7},       {7, 5, 0},       {1, 5, 6},       {6, 5, 1},       {2, 3, 5, 5, 4},
  {3, 5, 5, 4, 2}, {4, 5, 5, 3, 2}, {2, 4, 5, 5, 3}, {2, 0, 5, 5, 7}, {0, 5, 5, 7, 2}, {7, 5, 5, 0, 2}, {2, 7, 5, 5, 0},
  {2, 1, 5, 5, 6}, {1, 5, 5, 6, 2}, {6, 5, 5, 1, 2}, {2, 6, 5, 5, 1}, {4, 4, 5, 3, 3}, {3, 3, 5, 4, 4}, {7, 7, 5, 0, 0},
  {0, 0, 5, 7, 7}, {6, 6, 5, 1, 1}, {1, 1, 5, 6, 6}, {3, 0, 5, 4, 7}, {7, 4, 5, 0, 3}, {3, 7, 5, 4, 0}, {0, 4, 5, 7, 3},
  {4, 0, 5, 3, 7}, {7, 3, 5, 0, 4}, {4, 7, 5, 3, 0}, {0, 3, 5, 7, 4}, {3, 1, 5, 4, 6}, {6, 4, 5, 1, 3}, {3, 6, 5, 4, 1},
  {1, 4, 5, 6, 3}, {4, 1, 5, 3, 6}, {6, 3, 5, 1, 4}, {4, 6, 5, 3, 1}, {1, 3, 5, 6, 4}, {0, 1, 5, 7, 6}, {6, 7, 5, 1, 0},
  {0, 6, 5, 7, 1}, {1, 7, 5, 6, 0}, {7, 1, 5, 0, 6}, {6, 0, 5, 1, 7}, {7, 6, 5, 0, 1}, {1, 0, 5, 6, 7}};

int path_dir_t[][5] = {
  {0, 4, 7},       {7, 4, 0},       {1, 4, 6},       {6, 4, 1},       {2, 4, 5},       {5, 4, 2},       {3, 0, 4, 4, 7},
  {0, 4, 4, 7, 3}, {7, 4, 4, 0, 3}, {3, 7, 4, 4, 0}, {3, 1, 4, 4, 6}, {1, 4, 4, 6, 3}, {6, 4, 4, 1, 3}, {3, 6, 4, 4, 1},
  {3, 2, 4, 4, 5}, {2, 4, 4, 5, 3}, {5, 4, 4, 2, 3}, {3, 5, 4, 4, 2}, {7, 7, 4, 0, 0}, {0, 0, 4, 7, 7}, {6, 6, 4, 1, 1},
  {1, 1, 4, 6, 6}, {5, 5, 4, 2, 2}, {2, 2, 4, 5, 5}, {0, 1, 4, 7, 6}, {6, 7, 4, 1, 0}, {0, 6, 4, 7, 1}, {1, 7, 4, 6, 0},
  {7, 1, 4, 0, 6}, {6, 0, 4, 1, 7}, {7, 6, 4, 0, 1}, {1, 0, 4, 6, 7}, {0, 2, 4, 7, 5}, {5, 7, 4, 2, 0}, {0, 5, 4, 7, 2},
  {2, 7, 4, 5, 0}, {7, 2, 4, 0, 5}, {5, 0, 4, 2, 7}, {7, 5, 4, 0, 2}, {2, 0, 4, 5, 7}, {1, 2, 4, 6, 5}, {5, 6, 4, 2, 1},
  {1, 5, 4, 6, 2}, {2, 6, 4, 5, 1}, {6, 2, 4, 1, 5}, {5, 1, 4, 2, 6}, {6, 5, 4, 1, 2}, {2, 1, 4, 5, 6}};

// for gauge loop trace tests; plaquette + rectangle only
// do not change---these are used for a verification relative
// to the plaquette as well
int trace_loop_length[] = {4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6};

double trace_loop_coeff_d[]
  = {1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 3.1, 3.2, 3.3, 3.4, 3.5, 3.6};

int trace_path[][6] {{0, 1, 7, 6},       {0, 2, 7, 5},       {0, 3, 7, 4},       {1, 2, 6, 5},       {1, 3, 6, 4},
                     {2, 3, 5, 4},       {0, 0, 1, 7, 7, 6}, {0, 1, 1, 7, 6, 6}, {0, 0, 2, 7, 7, 5}, {0, 2, 2, 7, 5, 5},
                     {0, 0, 3, 7, 7, 4}, {0, 3, 3, 7, 4, 4}, {1, 1, 2, 6, 6, 5}, {1, 2, 2, 6, 5, 5}, {1, 1, 3, 6, 6, 4},
                     {1, 3, 3, 6, 4, 4}, {2, 2, 3, 5, 5, 4}, {2, 3, 3, 5, 4, 4}};

static int force_check;
static int path_check;
static double force_deviation;
static double loop_deviation;
static double plaq_deviation;

// precision, whether to compute the force (else a path), whether to use the resident momentum
using force_test_t = ::testing::tuple<QudaPrecision, bool, bool>;

// The same function is used to test computePath.
// If compute_force is false then a path is computed
// If resident is true then the force is applied to the resident momentum
// (use_resident_mom), which is then downloaded for verification
void gauge_force_test(force_test_t test_param)
{
  int max_length = 6;

  QudaGaugeParam gauge_param = newQudaGaugeParam();
  setGaugeParam(gauge_param);

  gauge_param.cuda_prec = ::testing::get<0>(test_param);
  bool compute_force = ::testing::get<1>(test_param);
  bool resident = ::testing::get<2>(test_param);
  if (resident && !compute_force) errorQuda("The resident momentum test requires compute_force");

  gauge_param.gauge_order = gauge_order;
  gauge_param.t_boundary = QUDA_PERIODIC_T;

  setDims(gauge_param.X);

  double loop_coeff_d[sizeof(loop_coeff_f) / sizeof(float)];
  for (unsigned int i = 0; i < sizeof(loop_coeff_f) / sizeof(float); i++) { loop_coeff_d[i] = loop_coeff_f[i]; }

  void *loop_coeff;
  if (gauge_param.cpu_prec == QUDA_SINGLE_PRECISION) {
    loop_coeff = (void *)&loop_coeff_f[0];
  } else {
    loop_coeff = loop_coeff_d;
  }
  double eb3 = 0.3;
  int num_paths = sizeof(path_dir_x) / sizeof(path_dir_x[0]);

  int **input_path_buf[4];
  for (int dir = 0; dir < 4; dir++) {
    input_path_buf[dir] = (int **)safe_malloc(num_paths * sizeof(int *));
    for (int i = 0; i < num_paths; i++) {
      input_path_buf[dir][i] = (int *)safe_malloc(length[i] * sizeof(int));
      if (dir == 0)
        memcpy(input_path_buf[dir][i], path_dir_x[i], length[i] * sizeof(int));
      else if (dir == 1)
        memcpy(input_path_buf[dir][i], path_dir_y[i], length[i] * sizeof(int));
      else if (dir == 2)
        memcpy(input_path_buf[dir][i], path_dir_z[i], length[i] * sizeof(int));
      else if (dir == 3)
        memcpy(input_path_buf[dir][i], path_dir_t[i], length[i] * sizeof(int));
    }
  }

  quda::GaugeFieldParam param(gauge_param);
  param.location = QUDA_CPU_FIELD_LOCATION;
  param.create = QUDA_NULL_FIELD_CREATE;
  param.order = QUDA_QDP_GAUGE_ORDER;
  param.location = QUDA_CPU_FIELD_LOCATION;
  quda::GaugeField U_qdp(param);

  // fills the gauge field with random numbers
  createSiteLinkCPU(U_qdp, gauge_param.cpu_prec, SiteLinkType::SITELINK_PHASE_NO);

  param.order = QUDA_MILC_GAUGE_ORDER;
  quda::GaugeField U_milc(param);
  if (gauge_order == QUDA_MILC_GAUGE_ORDER) U_milc.copy(U_qdp);
  if (compute_force) {
    param.reconstruct = QUDA_RECONSTRUCT_10;
    param.link_type = QUDA_ASQTAD_MOM_LINKS;
  } else {
    param.reconstruct = QUDA_RECONSTRUCT_NO;
  }
  param.create = QUDA_ZERO_FIELD_CREATE;
  quda::GaugeField Mom_milc(param);
  quda::GaugeField Mom_ref_milc(param);

  param.order = QUDA_QDP_GAUGE_ORDER;
  quda::GaugeField Mom_qdp(param);

  // initialize some data in cpuMom
  if (compute_force) {
    createMomCPU(Mom_ref_milc.data(), gauge_param.cpu_prec);
    if (gauge_order == QUDA_MILC_GAUGE_ORDER) Mom_milc.copy(Mom_ref_milc);
    if (gauge_order == QUDA_QDP_GAUGE_ORDER) Mom_qdp.copy(Mom_ref_milc);
  }
  void *mom = nullptr;
  void *sitelink = nullptr;
  void *sitelink_array[QUDA_MAX_DIM];
  void *mom_array[QUDA_MAX_DIM];

  if (gauge_order == QUDA_MILC_GAUGE_ORDER) {
    sitelink = U_milc.data();
    mom = Mom_milc.data();
  } else if (gauge_order == QUDA_QDP_GAUGE_ORDER) {
    for (int d = 0; d < 4; d++) sitelink_array[d] = U_qdp.data(d);
    sitelink = reinterpret_cast<void *>(sitelink_array);
    for (int d = 0; d < 4; d++) mom_array[d] = Mom_qdp.data(d);
    mom = reinterpret_cast<void *>(mom_array);
  } else {
    errorQuda("Unsupported gauge order %d", gauge_order);
  }

  if (getTuning()) {
    if (compute_force)
      computeGaugeForceQuda(mom, sitelink, input_path_buf, length, loop_coeff_d, num_paths, max_length, eb3,
                            &gauge_param);
    else
      computeGaugePathQuda(mom, sitelink, input_path_buf, length, loop_coeff_d, num_paths, max_length, eb3, &gauge_param);
  }

  quda::host_timer_t host_timer;
  double time_sec = 0.0;
  // Multiple execution to exclude warmup time in the first run

  auto &Mom_ = gauge_order == QUDA_MILC_GAUGE_ORDER ? Mom_milc : Mom_qdp;
  for (int i = 0; i < niter; i++) {
    Mom_.copy(Mom_ref_milc); // restore initial momentum for correctness
    host_timer.start();
    if (compute_force)
      computeGaugeForceQuda(mom, sitelink, input_path_buf, length, loop_coeff_d, num_paths, max_length, eb3,
                            &gauge_param);
    else
      computeGaugePathQuda(mom, sitelink, input_path_buf, length, loop_coeff_d, num_paths, max_length, eb3, &gauge_param);
    host_timer.stop();
    time_sec += host_timer.last();
  }
  if (resident) {
    // Repeat the update on the resident momentum: upload it, apply the force through
    // use_resident_mom (which operates on an alias of the resident field), then download it.
    // This checks that an update applied to the resident field through its alias is the one returned.
    Mom_.copy(Mom_ref_milc);
    QudaGaugeParam mom_param = gauge_param;
    mom_param.make_resident_mom = 1;
    mom_param.return_result_mom = 0;
    momResidentQuda(mom, &mom_param);

    QudaGaugeParam force_param = gauge_param;
    force_param.use_resident_mom = 1;
    force_param.make_resident_mom = 1;
    force_param.return_result_mom = 0;
    computeGaugeForceQuda(mom, sitelink, input_path_buf, length, loop_coeff_d, num_paths, max_length, eb3, &force_param);

    mom_param.make_resident_mom = 0;
    mom_param.return_result_mom = 1;
    momResidentQuda(mom, &mom_param);
  }
  if (gauge_order == QUDA_QDP_GAUGE_ORDER) Mom_milc.copy(Mom_qdp);

  // The number comes from CPU implementation in MILC, gauge_force_imp.c
  int flops = 153004;

  void *refmom = Mom_ref_milc.data();
  int *check_out = compute_force ? &force_check : &path_check;
  if (verify_results) {
    quda::host_timer_t verify_timer;
    verify_timer.start();
    gauge_force_reference(refmom, eb3, U_qdp, input_path_buf, length, loop_coeff, num_paths, compute_force);
    // the force updates a reconstruct-10 momentum, whereas a path is a full link
    const auto site_size = compute_force ? mom_site_size : gauge_site_size;
    *check_out
      = compare_floats(Mom_milc.data(), refmom, 4 * V * site_size, getTolerance(cuda_prec), gauge_param.cpu_prec);
    if (compute_force) strong_check_mom(Mom_milc.data(), refmom, 4 * V, gauge_param.cpu_prec);
    verify_timer.stop();
    printfQuda("Verification time = %.2f ms\n", verify_timer.last());
  }

  if (compute_force) {
    logQuda(QUDA_VERBOSE, "\nComputing momentum action\n");
    auto action_quda = momActionQuda(mom, &gauge_param);
    auto action_ref = momentumActionCPU(refmom, 4 * V, gauge_param.cpu_prec);
    force_deviation = std::abs(action_quda - action_ref) / std::abs(action_ref);
    logQuda(QUDA_VERBOSE, "QUDA action = %e, reference = %e relative deviation = %e\n", action_quda, action_ref,
            force_deviation);
  }

  double perf = 1.0 * niter * flops * V / (time_sec * 1e+9);
  if (compute_force) {
    printfQuda("Force calculation total time = %.2f ms ; overall performance : %.2f GFLOPS\n", time_sec * 1e+3, perf);
  } else {
    printfQuda("Gauge path calculation total time = %.2f ms ; overall performance : %.2f GFLOPS\n", time_sec * 1e+3,
               perf);
  }
  for (int dir = 0; dir < 4; dir++) {
    for (int i = 0; i < num_paths; i++) host_free(input_path_buf[dir][i]);
    host_free(input_path_buf[dir]);
  }

  if (compute_force) {
    ASSERT_EQ(force_check, 1) << "CPU and QUDA force implementations do not agree";
    ASSERT_LE(force_deviation, getTolerance(cuda_prec)) << "CPU and QUDA momentum action implementations do not agree";
  } else {
    // path check
    ASSERT_EQ(path_check, 1) << "CPU and QUDA path implementations do not agree";
  }
}

using loop_test_t = ::testing::tuple<QudaPrecision>;

void gauge_loop_test(loop_test_t loop_param)
{
  int max_length = 6;

  QudaGaugeParam gauge_param = newQudaGaugeParam();
  setWilsonGaugeParam(gauge_param);

  gauge_param.cuda_prec = ::testing::get<0>(loop_param);
  gauge_param.gauge_order = gauge_order;
  gauge_param.t_boundary = QUDA_PERIODIC_T;

  setDims(gauge_param.X);

  double *trace_loop_coeff_p = &trace_loop_coeff_d[0];
  int num_paths = sizeof(trace_path) / sizeof(trace_path[0]);
  int *trace_loop_length_p = &trace_loop_length[0];

  // b/c we can't cast int*[6] -> int**
  int **trace_path_p = new int *[num_paths];
  for (int i = 0; i < num_paths; i++) {
    trace_path_p[i] = new int[max_length];
    for (int j = 0; j < trace_loop_length[i]; j++) trace_path_p[i][j] = trace_path[i][j];
  }

  quda::GaugeFieldParam param(gauge_param);
  param.create = QUDA_NULL_FIELD_CREATE;
  param.order = QUDA_QDP_GAUGE_ORDER;
  param.location = QUDA_CPU_FIELD_LOCATION;
  quda::GaugeField U_qdp(param);

  // fills the gauge field with random numbers
  createSiteLinkCPU(U_qdp, gauge_param.cpu_prec, SiteLinkType::SITELINK_PHASE_NO);

  param.order = QUDA_MILC_GAUGE_ORDER;
  quda::GaugeField U_milc(param);
  if (gauge_order == QUDA_MILC_GAUGE_ORDER) U_milc.copy(U_qdp);

  void *sitelink = nullptr;
  void *sitelink_array[QUDA_MAX_DIM];

  if (gauge_order == QUDA_MILC_GAUGE_ORDER) {
    sitelink = U_milc.data();
  } else if (gauge_order == QUDA_QDP_GAUGE_ORDER) {
    for (int d = 0; d < 4; d++) sitelink_array[d] = U_qdp.data(d);
    sitelink = reinterpret_cast<void *>(sitelink_array);
  } else {
    errorQuda("Unsupported gauge order %d", gauge_order);
  }

  // upload gauge field
  loadGaugeQuda(sitelink, &gauge_param);

  // storage for traces
  using double_complex = double _Complex;
  std::vector<double_complex> traces(num_paths);
  double scale_factor = 2.0;

  // compute various observables
  QudaGaugeObservableParam obsParam = newQudaGaugeObservableParam();
  obsParam.compute_gauge_loop_trace = QUDA_BOOLEAN_TRUE;
  obsParam.traces = traces.data();
  obsParam.input_path_buff = trace_path_p;
  obsParam.path_length = trace_loop_length_p;
  obsParam.loop_coeff = trace_loop_coeff_p;
  obsParam.num_paths = num_paths;
  obsParam.max_length = max_length;
  obsParam.factor = scale_factor;

  // compute the plaquette as part of validation
  obsParam.compute_plaquette = QUDA_BOOLEAN_TRUE;

  if (getTuning()) { gaugeObservablesQuda(&obsParam); }

  quda::host_timer_t host_timer;
  // Multiple execution to exclude warmup time in the first run

  host_timer.start();
  for (int i = 0; i < niter; i++) { gaugeObservablesQuda(&obsParam); }
  host_timer.stop();

  // 6 loops of length 4, 12 loops of length 6 + 18 paths worth of traces and rescales
  int flops = (4 * 6 + 6 * 12) * 198 + 18 * 8;

  std::vector<quda::complex_t> traces_ref(num_paths);

  if (verify_results) {
    quda::host_timer_t verify_timer;
    verify_timer.start();

    gauge_loop_trace_reference(U_qdp, traces_ref, scale_factor, trace_path_p, trace_loop_length_p, trace_loop_coeff_p,
                               num_paths);

    loop_deviation = 0;
    for (int i = 0; i < num_paths; i++) {
      std::complex<double> traces_(__real__(traces[i]), __imag__(traces[i]));
      std::complex<double> ref_d(double(traces_ref[i].real()), double(traces_ref[i].imag()));
      auto diff = std::abs(ref_d - traces_);
      auto norm = std::abs(ref_d);
      loop_deviation += diff / norm;
      logQuda(QUDA_VERBOSE, "Loop %d QUDA trace %e + I %e Reference trace %e + I %e Deviation %e\n", i, traces_.real(),
              traces_.imag(), double(traces_ref[i].real()), double(traces_ref[i].imag()), diff / norm);
    }

    // Second check: reconstruct plaquette from the first six 1x1 loop traces.
    // Undo path coeff and global scale, then apply 1/(Nc^2*V*comm) as in GaugePlaq. Sum the
    // Nc-1 oriented plaquettes per component (equivalent to develop's mean with 1/(V*Nc*comm)).
    const auto Nc = U_qdp.Ncolor();
    const double plaq_factor = 1. / (Nc * Nc * V * quda::comm_size());
    std::vector<std::complex<double>> plaq_components(6);
    for (int i = 0; i < 6; i++) {
      std::complex<double> trace_quda(__real__(traces[i]), __imag__(traces[i]));
      plaq_components[i] = trace_quda / trace_loop_coeff_d[i] / scale_factor * plaq_factor;
    }

    double plaq_loop[3];
    // spatial: xy, xz, yz — sum (not average) matches GaugePlaq spatial sum before normalization
    plaq_loop[1] = (plaq_components[0] + plaq_components[1] + plaq_components[3]).real();
    // temporal: xt, yt, zt
    plaq_loop[2] = (plaq_components[2] + plaq_components[4] + plaq_components[5]).real();
    plaq_loop[0] = 0.5 * (plaq_loop[1] + plaq_loop[2]);

    const double plaq_diff = obsParam.plaquette[0] - plaq_loop[0];
    const double plaq_ratio = (std::abs(obsParam.plaquette[0]) > 0) ? plaq_loop[0] / obsParam.plaquette[0] : 0.0;
    plaq_deviation = std::abs(plaq_diff) / std::abs(obsParam.plaquette[0]);

    printfQuda("Plaquette cross-check (absolute values):\n");
    printfQuda("  dedicated plaquette: total % .16e  spatial % .16e  temporal % .16e\n", obsParam.plaquette[0],
               obsParam.plaquette[1], obsParam.plaquette[2]);
    printfQuda("  from loop traces:    total % .16e  spatial % .16e  temporal % .16e\n", plaq_loop[0], plaq_loop[1],
               plaq_loop[2]);
    printfQuda("  difference (dedicated - loop): % .16e\n", plaq_diff);
    printfQuda("  ratio (loop / dedicated):      % .16e\n", plaq_ratio);
    printfQuda("  relative deviation:              % .16e  (tolerance % .16e)\n", plaq_deviation,
               getTolerance(cuda_prec));
    printfQuda("  plaq_factor = % .16e  (1 / (Nc^2 * V * comm_size), Nc = %d, V = %d)\n", plaq_factor, Nc, V);
    for (int i = 0; i < 6; i++) {
      printfQuda("  loop %d: trace % .16e + I % .16e  -> component % .16e + I % .16e\n", i, __real__(traces[i]),
                 __imag__(traces[i]), plaq_components[i].real(), plaq_components[i].imag());
    }

    verify_timer.stop();
    printfQuda("Verification time = %.2f ms\n", verify_timer.last());
  }

  double perf = 1.0 * niter * flops * V / (host_timer.last() * 1e+9);
  printfQuda("Gauge loop trace total time = %.2f ms ; overall performance : %.2f GFLOPS\n", host_timer.last() * 1e+3,
             perf);

  freeGaugeQuda();

  for (int i = 0; i < num_paths; i++) delete[] trace_path_p[i];
  delete[] trace_path_p;

  ASSERT_LE(loop_deviation, getTolerance(cuda_prec)) << "CPU and QUDA loop trace implementations do not agree";
  ASSERT_LE(plaq_deviation, getTolerance(cuda_prec))
    << "Plaquette from QUDA loop trace and QUDA dedicated plaquette function do not agree";
}

struct GaugePathTest : public ::testing::TestWithParam<force_test_t>
{
  force_test_t param;
  GaugePathTest() : param(GetParam()) { }
};

TEST_P(GaugePathTest, verify)
{
  QudaPrecision prec= ::testing::get<0>(param);
  if (!quda::is_enabled(prec)) GTEST_SKIP();
  gauge_force_test(param);
}

struct GaugeLoopTest : public ::testing::TestWithParam<loop_test_t>
{
  loop_test_t param;
  GaugeLoopTest() : param(GetParam()) { }
};

TEST_P(GaugeLoopTest, verify)
{
  QudaPrecision prec= ::testing::get<0>(param);
  if (!quda::is_enabled(prec)) GTEST_SKIP();
  gauge_loop_test(param);
}

// host precision, largest |element| of the momentum
using mom_upload_test_t = ::testing::tuple<QudaPrecision, double>;

/**
   Round trip a host momentum through the resident (device) momentum at
   the device precision.  A fixed-point device field must take its scale
   from the uploaded values, so the error is relative to their largest
   magnitude, whether that is below or above one.
*/
void mom_upload_test(mom_upload_test_t test_param)
{
  QudaGaugeParam gauge_param = newQudaGaugeParam();
  setGaugeParam(gauge_param);
  gauge_param.cpu_prec = ::testing::get<0>(test_param);
  gauge_param.cuda_prec = prec;
  gauge_param.gauge_order = QUDA_MILC_GAUGE_ORDER;
  gauge_param.t_boundary = QUDA_PERIODIC_T;
  setDims(gauge_param.X);
  const double target = ::testing::get<1>(test_param);

  const size_t n = 4 * V * mom_site_size;
  std::vector<double> ref(n);
  {
    // random momentum, rescaled so that its largest |element| is the target
    std::vector<char> tmp(n * sizeof(double));
    createMomCPU(tmp.data(), gauge_param.cpu_prec);
    for (size_t i = 0; i < n; i++)
      ref[i] = gauge_param.cpu_prec == QUDA_DOUBLE_PRECISION ? reinterpret_cast<double *>(tmp.data())[i] :
                                                               reinterpret_cast<float *>(tmp.data())[i];
    double max = 0.0;
    for (auto v : ref) max = std::max(max, std::abs(v));
    for (auto &v : ref) v *= target / max;
  }

  auto to_host = [&](std::vector<char> &h) {
    h.resize(n * gauge_param.cpu_prec);
    for (size_t i = 0; i < n; i++) {
      if (gauge_param.cpu_prec == QUDA_DOUBLE_PRECISION)
        reinterpret_cast<double *>(h.data())[i] = ref[i];
      else
        reinterpret_cast<float *>(h.data())[i] = ref[i];
    }
  };
  std::vector<char> mom_in, mom_out;
  to_host(mom_in);
  mom_out.resize(mom_in.size());

  QudaGaugeParam mom_param = gauge_param;
  mom_param.make_resident_mom = 1;
  mom_param.return_result_mom = 0;
  momResidentQuda(mom_in.data(), &mom_param);
  mom_param.make_resident_mom = 0;
  mom_param.return_result_mom = 1;
  momResidentQuda(mom_out.data(), &mom_param);

  // the host values themselves, which are what was uploaded
  double max_dev = 0.0;
  for (size_t i = 0; i < n; i++) {
    const double in = gauge_param.cpu_prec == QUDA_DOUBLE_PRECISION ? reinterpret_cast<double *>(mom_in.data())[i] :
                                                                      reinterpret_cast<float *>(mom_in.data())[i];
    const double out = gauge_param.cpu_prec == QUDA_DOUBLE_PRECISION ? reinterpret_cast<double *>(mom_out.data())[i] :
                                                                       reinterpret_cast<float *>(mom_out.data())[i];
    max_dev = std::max(max_dev, std::abs(out - in));
  }

  // the resolution of the device storage relative to the largest |element|, and at least that of the host format:
  // a bit-packed device field stores each element as a 31-bit fixed-point fraction of a power-of-two scale at most
  // twice the largest |element| of its link (the lowest bit holds the scale's exponent), so its rounding error is at
  // most 2^-30 of the largest |element|; otherwise half an ulp of the storage format
#ifdef BITPACK_GAUGE
  const double device_eps = std::ldexp(1.0, -30);
#else
  const double device_eps = std::ldexp(1.0, -24);
#endif
  const double host_eps = gauge_param.cpu_prec == QUDA_DOUBLE_PRECISION ? std::ldexp(1.0, -53) : std::ldexp(1.0, -24);
  const double device_res = gauge_param.cuda_prec == QUDA_DOUBLE_PRECISION ? std::ldexp(1.0, -53) : device_eps;
  const double tol = 2.0 * std::max(device_res, host_eps) * target;
  printfQuda("Momentum upload: max |element| %e, max deviation %e (tolerance %e)\n", target, max_dev, tol);
  ASSERT_LE(max_dev, tol) << "momentum upload and download does not preserve the momentum to the device resolution";
}

struct MomUploadTest : public ::testing::TestWithParam<mom_upload_test_t>
{
  mom_upload_test_t param;
  MomUploadTest() : param(GetParam()) { }
};

TEST_P(MomUploadTest, verify)
{
  if (!quda::is_enabled(::testing::get<0>(param)) || !quda::is_enabled(prec)) GTEST_SKIP();
  mom_upload_test(param);
}

using ::testing::Combine;
using ::testing::Values;

static std::string gauge_path_test_name(testing::TestParamInfo<force_test_t> param)
{
  return std::string(get_prec_str(testing::get<0>(param.param))) + "_"
    + (::testing::get<1>(param.param) ? "force" : "path") + (::testing::get<2>(param.param) ? "_resident" : "");
}

INSTANTIATE_TEST_SUITE_P(GaugePathTest, GaugePathTest,
                         Combine(Values(QUDA_SINGLE_PRECISION, QUDA_DOUBLE_PRECISION), Values(true, false), Values(false)),
                         gauge_path_test_name);

INSTANTIATE_TEST_SUITE_P(GaugeForceResidentTest, GaugePathTest,
                         Combine(Values(QUDA_SINGLE_PRECISION, QUDA_DOUBLE_PRECISION), Values(true), Values(true)),
                         gauge_path_test_name);

INSTANTIATE_TEST_SUITE_P(MomUploadTest, MomUploadTest,
                         Combine(Values(QUDA_DOUBLE_PRECISION, QUDA_SINGLE_PRECISION), Values(0.01, 10.0)),
                         [](testing::TestParamInfo<mom_upload_test_t> param) {
                           return std::string("host_") + get_prec_str(testing::get<0>(param.param))
                             + (testing::get<1>(param.param) < 1.0 ? "_small" : "_large");
                         });

INSTANTIATE_TEST_SUITE_P(GaugeLoopTest, GaugeLoopTest,
                         Combine(Values(QUDA_SINGLE_PRECISION, QUDA_DOUBLE_PRECISION)),
                         [](testing::TestParamInfo<loop_test_t> param)
                         { return std::string(get_prec_str(testing::get<0>(param.param))); });

static void display_test_info()
{
  printfQuda("running the following test:\n");

  printfQuda("link_precision           link_reconstruct           space_dim(x/y/z)              T_dimension        "
             "Gauge_order    niter\n");
  printfQuda("%s                       %s                         %d/%d/%d                       %d                  "
             "%s           %d\n",
             get_prec_str(prec), get_recon_str(link_recon), xdim, ydim, zdim, tdim, get_gauge_order_str(gauge_order),
             niter);
}

int main(int argc, char **argv)
{
  // initalize google test
  ::testing::InitGoogleTest(&argc, argv);
  // return code for google test
  int test_rc = 0;

  // command line options
  auto app = make_app();
  CLI::TransformPairs<QudaGaugeFieldOrder> gauge_order_map {{"milc", QUDA_MILC_GAUGE_ORDER},
                                                            {"qdp", QUDA_QDP_GAUGE_ORDER}};
  app->add_option("--gauge-order", gauge_order, "")->transform(CLI::QUDACheckedTransformer(gauge_order_map));
  add_testing_option_group(app);
  try {
    app->parse(argc, argv);
  } catch (const CLI::ParseError &e) {
    return app->exit(e);
  }

  initComms(argc, argv, gridsize_from_cmdline);
  // this test builds its own gauge links
  if (!gauge_input.empty() || !latfile.empty()) errorQuda("This test doesn't take --gauge-input or --load-gauge");
  initQuda(device_ordinal);

  setVerbosity(verbosity);

  display_test_info();

  if (enable_testing) {
    // Ensure gtest prints only from rank 0
    ::testing::TestEventListeners &listeners = ::testing::UnitTest::GetInstance()->listeners();
    if (quda::comm_rank() != 0) { delete listeners.Release(listeners.default_result_printer()); }

    test_rc = RUN_ALL_TESTS();
    if (test_rc != 0) warningQuda("Tests failed");
  } else {
    gauge_force_test({prec, true, false});
    gauge_force_test({prec, false, false});
    gauge_force_test({prec, true, true});
    gauge_loop_test({prec});
  }

  endQuda();
  finalizeComms();
  return test_rc;
}
