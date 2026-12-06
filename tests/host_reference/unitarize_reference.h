#pragma once

#include <gauge_field.h>

/**
 * @brief Project every link of a host gauge field onto U(3), W = V (V^dagger V)^{-1/2}, using the Newton
 * iteration for the polar decomposition, in double precision regardless of the field precision.
 *
 * @param[out] out MILC- or QDP-ordered host gauge field for the unitarized links W.
 * @param[in] in MILC- or QDP-ordered host gauge field of links V to unitarize.
 */
void unitarize_links_reference(quda::GaugeField &out, const quda::GaugeField &in);

/**
 * @brief Compute the HISQ unitarization force on the host: the derivative R of F = 2 Re Tr(X W) with respect to the
 * links V, with W = V (V^dagger V)^{-1/2} and V and V^dagger treated as independent, so that dF = 2 Re Tr(R dV).
 * The derivative of (V^dagger V)^{-1/2} comes from an eigendecomposition of V^dagger V, in double precision regardless
 * of the field precision.
 *
 * @param[out] out MILC- or QDP-ordered host gauge field for the force R.
 * @param[in] oprod MILC- or QDP-ordered host gauge field of the outer products X, the derivative with respect to W.
 * @param[in] v MILC- or QDP-ordered host gauge field of the links V.
 * @param[in] force_filter Shift added to every eigenvalue of V^dagger V when the smallest one is below it.
 */
void unitarize_force_reference(quda::GaugeField &out, const quda::GaugeField &oprod, const quda::GaugeField &v,
                               double force_filter);
