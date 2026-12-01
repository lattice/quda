#pragma once

#include <array>

#include <quda.h>

/**
 * @brief Compute the full HISQ stencil on the host, CPU version of computeKSLinkQuda: the fat7 links V of the site
 * links U with act_path_coeffs[0], their unitarization W, and the fat and long links of W with act_path_coeffs[1]. If
 * eps_naik is non-zero, also the epsilon-corrected fat and long links, which add eps_naik times the fat and long links
 * of W with act_path_coeffs[2].
 *
 * @param[out] fatlink QDP-ordered fat links
 * @param[out] longlink QDP-ordered long links, or nullptr to skip them
 * @param[out] fatlink_eps QDP-ordered epsilon-corrected fat links, used only if eps_naik is non-zero
 * @param[out] longlink_eps QDP-ordered epsilon-corrected long links, used only if eps_naik is non-zero
 * @param[out] vlink QDP-ordered fat7 links V, or nullptr to skip them
 * @param[out] wlink QDP-ordered unitarized links W, or nullptr to skip them
 * @param[in] sitelink QDP-ordered site links U
 * @param[in] qudaGaugeParamPtr Pointer to the QudaGaugeParam with the local dimensions and host precision
 * @param[in] act_path_coeffs Path coefficients for V, for the fat and long links, and for the Naik correction
 * @param[in] eps_naik Naik epsilon correction, or 0 for none
 */
void computeHISQLinksCPU(void **fatlink, void **longlink, void **fatlink_eps, void **longlink_eps, void **vlink,
                         void **wlink, void **sitelink, void *qudaGaugeParamPtr,
                         std::array<std::array<double, 6>, 3> &act_path_coeffs, double eps_naik);

/**
 * @brief Compute the two-links of the site links on the host, CPU version of computeTwoLinkQuda.
 *
 * @param[out] twolink QDP-ordered two-links
 * @param[in] sitelink QDP-ordered site links
 * @param[in] gauge_param QudaGaugeParam with the local dimensions and host precision
 */
void computeTwoLinkCPU(void **twolink, void **sitelink, const QudaGaugeParam &gauge_param);
