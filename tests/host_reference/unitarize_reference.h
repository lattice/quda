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
