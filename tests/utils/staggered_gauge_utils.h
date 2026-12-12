#pragma once
#include <quda_internal.h>
#include <color_spinor_field.h>
#include "gauge_utils.h"

extern int Z[4];
extern int Vh;
extern int V;

void setDims(int *);

/**
 * @brief Construct the host staggered links: the thin links (loaded, generated or unit/random), and from them the
 * fat and long links
 *
 * @param[out] qdp_inlink Thin links, without phases
 * @param[out] qdp_longlink Long links
 * @param[out] qdp_fatlink Fat links
 * @param[in,out] gauge_param Gauge parameters
 * @param[in] argc Command-line argument count, used when loading a file
 * @param[in] argv Command-line arguments, used when loading a file
 * @param[in] compute_on_gpu Whether to compute the fat and long links on the GPU
 * @param[in] default_mode Gauge input mode used when none is requested on the command line.  Generated modes
 * (heatbath, gaussian-su3) produce thin links that are treated like a loaded field; otherwise the legacy
 * --load-gauge / --unit-gauge selection applies.
 */
void constructStaggeredHostGaugeField(void **qdp_inlink, void **qdp_longlink, void **qdp_fatlink,
                                      QudaGaugeParam &gauge_param, int argc, char **argv, bool compute_on_gpu,
                                      GaugeInputMode default_mode = GaugeInputMode::HAAR);

// Wrap everything for the GPU construction of fat/long links here
void computeHISQLinksGPU(void **qdp_fatlink, void **qdp_longlink, void **qdp_fatlink_eps, void **qdp_longlink_eps,
                         void **qdp_inlink, QudaGaugeParam &gauge_param, double **act_path_coeffs, double eps_naik,
                         size_t gSize, int n_naiks);

void computeFatLongGPU(void **qdp_fatlink, void **qdp_longlink, void **qdp_inlink, QudaGaugeParam &gauge_param,
                       size_t gSize, int n_naiks, double eps_naik);

void computeFatLongCPU(void **qdp_fatlink, void **qdp_longlink, void **qdp_inlink, QudaGaugeParam &gauge_param,
                       size_t gSize, int n_naiks, double eps_naik);

void computeFatLongGPUandCPU(void **qdp_fatlink_gpu, void **qdp_longlink_gpu, void **qdp_fatlink_cpu,
                             void **qdp_longlink_cpu, void **qdp_inlink, QudaGaugeParam &gauge_param, size_t gSize,
                             int n_naiks, double eps_naik);

// Routine that takes in a QDP-ordered field and outputs the plaquette.
// Assumes the gauge fields already have phases on them (unless it's the Laplace op),
// so it corrects the sign as appropriate.
void computeStaggeredPlaquetteQDPOrder(void **qdp_link, double plaq[3], const QudaGaugeParam &gauge_param_in,
                                       const QudaDslashType dslash_type);
