#pragma once

#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <cassert>

#include <quda.h>
#include <tune_quda.h>
#include <gauge_field.h>
#include <dirac_quda.h>

#include <gtest/gtest.h>

#include <misc.h>
#include <host_utils.h>
#include "gauge_utils.h"
#include "command_line_params.h"
#include "index_utils.hpp"
#include "llfat_reference.h"
#include "staggered_dslash_reference.h"

using namespace quda;

enum class gsmear_test_type {
  TwoLink = 0,
  GaussianSmear
};

gsmear_test_type gtest_type = gsmear_test_type::TwoLink;

CLI::TransformPairs<gsmear_test_type> gtest_type_map {{"TwoLink", gsmear_test_type::TwoLink},
                                                      {"GaussianSmear", gsmear_test_type::GaussianSmear}};

struct GSmearTime { // DslashTime
  double event_time;
  double cpu_time;
  double cpu_min;
  double cpu_max;

  GSmearTime() : event_time(0.0), cpu_time(0.0), cpu_min(DBL_MAX), cpu_max(0.0) { }
};

struct StaggeredGSmearTestWrapper { //

  bool is_ctest = false;

  // Allocate host staggered gauge fields
  void *qdp_inlink[4] = {nullptr, nullptr, nullptr, nullptr};
  void *qdp_twolnk[4] = {nullptr, nullptr, nullptr, nullptr};
  void *qdp_ref_twolnk[4] = {nullptr, nullptr, nullptr, nullptr};

  void *milc_inlink = nullptr;
  void *milc_twolnk = nullptr;

  GaugeField *cpuTwoLink = nullptr;

  QudaGaugeParam gauge_param;
  QudaGaugeSmearParam smear_param;
  QudaInvertParam inv_param;

  ColorSpinorField source;
  ColorSpinorField spinor;
  ColorSpinorField spinorRef;

  /**
   * @brief Zero every site of a full-parity host spinor that is off global time slice t.
   *
   * @param[in,out] v Host spinor
   * @param[in] t Global time slice to keep
   */
  static void restrictToTimeSlice(ColorSpinorField &v, int t)
  {
    const size_t site_bytes = stag_spinor_site_size * v.Precision();
    for (int parity = 0; parity < 2; parity++) {
      auto data = static_cast<char *>(parity == 0 ? v.Even().data() : v.Odd().data());
      for (int i = 0; i < Vh; i++) {
        const int local_t = fullLatticeIndex(i, parity) / (Z[2] * Z[1] * Z[0]);
        if (comm_coord(3) * Z[3] + local_t != t) memset(data + i * site_bytes, 0, site_bytes);
      }
    }
  }

  void staggeredGSmearRef()
  {
    // compare to dslash reference implementation
    printfQuda("Calculating reference implementation...\n");
    switch (gtest_type) {
    case gsmear_test_type::TwoLink: {
      printfQuda("Doing Twolink..\n");
      computeTwoLinkCPU(qdp_twolnk, qdp_inlink, gauge_param);
      break;
    }
    case gsmear_test_type::GaussianSmear: {
      stag_two_link_gaussian_smear(spinorRef, *cpuTwoLink, source, smear_coeff, smear_n_steps, smear_t0,
                                   inv_param.laplace3D);
      break;
    }
    default: errorQuda("Test type not defined");
    }
  }

  void init_ctest_once()
  {
    static bool has_been_called = false;
    if (has_been_called) { errorQuda("This function is not supposed to be called twice.\n"); }
    is_ctest = true; // Is being used in dslash_ctest.
    has_been_called = true;
  }

  void end_ctest_once()
  {
    static bool has_been_called = false;
    if (has_been_called) { errorQuda("This function is not supposed to be called twice.\n"); }
    has_been_called = true;
  }

  /**
   * @brief Set up a test case of staggered_gsmear_ctest, with the device precision of the case and the remaining
   * options from the command-line globals.
   *
   * @param[in] argc Command-line argument count
   * @param[in] argv Command-line arguments
   * @param[in] prec Device precision
   */
  void init_ctest(int argc, char **argv, QudaPrecision prec)
  {
    gauge_param = newQudaGaugeParam();
    inv_param = newQudaInvertParam();

    setStaggeredGaugeParam(gauge_param);
    if (gauge_smear) {
      smear_param = newQudaGaugeSmearParam();
      setGaugeSmearParam(smear_param);
    }

    setStaggeredInvertParam(inv_param);

    gauge_param.cuda_prec = prec;
    gauge_param.cuda_prec_sloppy = prec;
    gauge_param.cuda_prec_precondition = prec;
    gauge_param.cuda_prec_refinement_sloppy = prec;

    inv_param.cuda_prec = prec;

    init(argc, argv);
  }

  void init_test(int argc, char **argv)
  {
    gauge_param = newQudaGaugeParam();
    inv_param = newQudaInvertParam();

    setStaggeredGaugeParam(gauge_param);
    if (gauge_smear) {
      smear_param = newQudaGaugeSmearParam();
      setGaugeSmearParam(smear_param);
    }
    setStaggeredInvertParam(inv_param);

    init(argc, argv);
  }

  void init(int argc, char **argv)
  {
    setVerbosity(verbosity);
    inv_param.split_grid[0] = grid_partition[0];
    inv_param.split_grid[1] = grid_partition[1];
    inv_param.split_grid[2] = grid_partition[2];
    inv_param.split_grid[3] = grid_partition[3];

    setDims(gauge_param.X);
    dw_setDims(gauge_param.X, 1);
    // Allocate a lot of memory because I'm very confused
    for (int dir = 0; dir < 4; dir++) {
      qdp_inlink[dir] = safe_malloc(V * gauge_site_size * host_gauge_data_type_size);
      qdp_twolnk[dir] = safe_malloc(V * gauge_site_size * host_gauge_data_type_size);
      qdp_ref_twolnk[dir] = safe_malloc(V * gauge_site_size * host_gauge_data_type_size);
    }
    //
    milc_inlink = safe_malloc(4 * V * gauge_site_size * host_gauge_data_type_size);
    milc_twolnk = safe_malloc(4 * V * gauge_site_size * host_gauge_data_type_size);

    gauge_param.reconstruct = QUDA_RECONSTRUCT_NO;

    constructHostGaugeField(qdp_inlink, gauge_param, argc, argv);
    if (verify_results) computeTwoLinkCPU(qdp_twolnk, qdp_inlink, gauge_param);

    // QUDA always builds the two-links from the thin links; smear_compute_two_link = false only reuses the two-links
    // left on the device by a previous smearing with smear_delete_two_link = false
    reorderQDPtoMILC(milc_inlink, qdp_inlink, V, gauge_site_size, gauge_param.cpu_prec, gauge_param.cpu_prec);

    if (gtest_type == gsmear_test_type::GaussianSmear) {
      // Specific gauge parameters for MILC
      gauge_param.reconstruct = QUDA_RECONSTRUCT_NO;
      gauge_param.reconstruct_sloppy = QUDA_RECONSTRUCT_NO;
      gauge_param.reconstruct_refinement_sloppy = QUDA_RECONSTRUCT_NO;

      gauge_param.type = QUDA_WILSON_LINKS; // QUDA_ASQTAD_LONG_LINKS;
      gauge_param.staggered_phase_type = QUDA_STAGGERED_PHASE_NO;
    }
    //
    loadGaugeQuda(milc_inlink, &gauge_param);
    //
    if (gtest_type == gsmear_test_type::GaussianSmear) {
      // QUDA_ASQTAD_LONG_LINKS gives the host two-links a ghost zone of depth 3, filled on creation
      gauge_param.type = QUDA_ASQTAD_LONG_LINKS;
      gauge_param.location = QUDA_CPU_FIELD_LOCATION;

      GaugeFieldParam cpuTwoLinkParam(gauge_param, qdp_twolnk);
      cpuTwoLinkParam.order = QUDA_QDP_GAUGE_ORDER;
      cpuTwoLinkParam.ghostExchange = QUDA_GHOST_EXCHANGE_PAD;
      cpuTwoLink = GaugeField::Create(cpuTwoLinkParam);

      ColorSpinorParam cs_param;

      constructStaggeredTestSpinorParam(&cs_param, &inv_param, &gauge_param);

      source = ColorSpinorField(cs_param);
      spinor = ColorSpinorField(cs_param);
      spinorRef = ColorSpinorField(cs_param);

      source.Source(QUDA_RANDOM_SOURCE);
      // the GPU only smears time slice t0 of a 3-d smearing, and only agrees with the reference off t0 for a source
      // that vanishes there
      if (inv_param.laplace3D == 3 && smear_t0 >= 0 && smear_t0 < comm_dim(3) * Z[3])
        restrictToTimeSlice(source, smear_t0);
    }
  }

  void end()
  {
    // Clean up gauge fields
    for (int dir = 0; dir < 4; dir++) {
      host_free(qdp_inlink[dir]);
      host_free(qdp_twolnk[dir]);
      host_free(qdp_ref_twolnk[dir]);
    }

    host_free(milc_inlink);
    host_free(milc_twolnk);

    if (cpuTwoLink != nullptr) {
      delete cpuTwoLink;
      cpuTwoLink = nullptr;
    }

    freeGaugeQuda();
  }

  GSmearTime gsmearQUDA(int niter)
  {
    GSmearTime gsmear_time;

    host_timer_t host_timer;
    device_timer_t device_timer;

    comm_barrier();
    device_timer.start();

    for (int i = 0; i < niter; i++) {

      // the smearing is done in place, so every call starts again from the unsmeared source
      if (gtest_type == gsmear_test_type::GaussianSmear) spinor = source;

      host_timer.start();

      switch (gtest_type) {
      case gsmear_test_type::TwoLink: {
        computeTwoLinkQuda((void *)milc_twolnk, nullptr, &gauge_param);
        break;
      }
      case gsmear_test_type::GaussianSmear: {
        QudaQuarkSmearParam qsm_param;
        qsm_param.inv_param = &inv_param;

        qsm_param.n_steps = smear_n_steps;
        qsm_param.width = smear_coeff;

        qsm_param.compute_2link = smear_compute_two_link;
        qsm_param.delete_2link = smear_delete_two_link;
        qsm_param.t0 = smear_t0;

        performTwoLinkGaussianSmearNStep(spinor.data(), &qsm_param);
        break;
      }
      default: errorQuda("Test type not defined");
      }

      host_timer.stop();

      gsmear_time.cpu_time += host_timer.last();

      // skip first and last iterations since they may skew these metrics if comms are not synchronous
      if (i > 0 && i < niter) {
        gsmear_time.cpu_min = std::min(gsmear_time.cpu_min, host_timer.last());
        gsmear_time.cpu_max = std::max(gsmear_time.cpu_max, host_timer.last());
      }
    }

    device_timer.stop();
    gsmear_time.event_time = device_timer.last();

    return gsmear_time;
  }

  void run_test(int niter, bool print_metrics = false)
  {
    gsmearQUDA(1);

    auto flops0 = quda::Tunable::flops_global();
    GSmearTime gsmear_time = gsmearQUDA(niter);
    auto flops = (quda::Tunable::flops_global() - flops0);

    if (print_metrics) {
      printfQuda("%fus per kernel call\n", 1e6 * gsmear_time.event_time / niter);

      double gflops = 1.0e-9 * flops / gsmear_time.event_time;
      printfQuda("GFLOPS = %f\n", gflops);
      ::testing::Test::RecordProperty("Gflops", std::to_string(gflops));

      size_t ghost_bytes = spinor.GhostBytes();
      if (gtest_type == gsmear_test_type::GaussianSmear && ghost_bytes > 0) {
        ::testing::Test::RecordProperty("Halo_bidirectitonal_BW_GPU",
                                        1.0e-9 * 2 * ghost_bytes * niter / gsmear_time.event_time);
        ::testing::Test::RecordProperty("Halo_bidirectitonal_BW_CPU",
                                        1.0e-9 * 2 * ghost_bytes * niter / gsmear_time.cpu_time);
        ::testing::Test::RecordProperty("Halo_bidirectitonal_BW_CPU_min", 1.0e-9 * 2 * ghost_bytes / gsmear_time.cpu_max);
        ::testing::Test::RecordProperty("Halo_bidirectitonal_BW_CPU_max", 1.0e-9 * 2 * ghost_bytes / gsmear_time.cpu_min);
        ::testing::Test::RecordProperty("Halo_message_size_bytes", 2 * ghost_bytes);

        printfQuda("Effective halo bi-directional bandwidth (GB/s) GPU = %f ( CPU = %f, min = %f , max = %f ) for "
                   "aggregate message size %lu bytes\n",
                   1.0e-9 * 2 * ghost_bytes * niter / gsmear_time.event_time,
                   1.0e-9 * 2 * ghost_bytes * niter / gsmear_time.cpu_time,
                   1.0e-9 * 2 * ghost_bytes / gsmear_time.cpu_max, 1.0e-9 * 2 * ghost_bytes / gsmear_time.cpu_min,
                   2 * ghost_bytes);
      }
    }
  }

  double verify()
  {
    double deviation = 0.0;

    if (gtest_type == gsmear_test_type::GaussianSmear) {
      auto spinor_ref_norm = blas::norm2(spinorRef);
      auto spinor_out_norm = blas::norm2(spinor);
      auto max_deviation = blas::max_deviation(spinorRef, spinor);
      printfQuda("Results: reference = %f, QUDA = %f, max deviation = %e\n", double(spinor_ref_norm),
                 double(spinor_out_norm), double(max_deviation[0]));
      if (std::isnan(double(spinor_ref_norm)) || std::isnan(double(spinor_out_norm))) return 1.0;
      return std::pow(10, -(double)(ColorSpinorField::Compare(spinorRef, spinor)));
    }

    for (int i = 0; i < V; i++) {
      for (int dir = 0; dir < 4; dir++) {
        char *src = ((char *)milc_twolnk) + (4 * i + dir) * gauge_site_size * host_gauge_data_type_size;
        char *dst = ((char *)qdp_ref_twolnk[dir]) + i * gauge_site_size * host_gauge_data_type_size;
        memcpy(dst, src, gauge_site_size * host_gauge_data_type_size);
      }
    }

    for (int dir = 0; dir < 4; ++dir) {
      double deviation_per_dir
        = compare_floats_v2(qdp_twolnk[dir], qdp_ref_twolnk[dir], V * gauge_site_size, 1e-3, gauge_param.cpu_prec);
      deviation = std::max(deviation, deviation_per_dir);
    }

    return deviation;
  }
};
