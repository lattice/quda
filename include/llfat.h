#pragma once

#include "quda.h"
#include "quda_internal.h"
#include "gauge_field.h"
#include <utility>

namespace quda {

  /**
     @brief Compute the fat links for an improved staggered (Kogut-Susskind) fermions.
     @param fat[out] The computed fat link
     @param u[in] The input gauge field
     @param coeff[in] Array of path coefficients
  */
  void fatKSLink(GaugeField &fat, const GaugeField &u, const double *coeff);

  /**
     @brief Compute the long links for an improved staggered (Kogut-Susskind) fermions.
     @param lng[out] The computed long link (only computed if lng!=0)
     @param u[in] The input gauge field
     @param coeff[in] Array of path coefficients
  */
  void longKSLink(GaugeField &lng, const GaugeField &u, const double *coeff);

  /**
     @brief Compute the HISQ auxiliary links: V, the fat7 smearing of U, and W, its
     unitarization, with the unitarization settings of the HISQ link fattening.  U is released
     once V is computed, before W and any copy of V are allocated, to lower the memory high-water
     mark.
     @param[in] u The gauge field, extended for the smearing; released
     @param[in] v_param Layout of V: reconstruct 18, on U's interior lattice, or extended (its
     extended ghosts are then exchanged)
     @param[in] w_param Layout of W: as unitarizeLinks writes it from an unextended reconstruct-18
     field, i.e. on U's interior lattice or extended, in reconstruct 18 or 13 (its extended ghosts
     are then exchanged)
     @param[in] fat7_coeff Path coefficients of the fat7 smearing
     @return V and W
  */
  std::pair<GaugeField, GaugeField> computeHisqAuxLinks(GaugeField &&u, const GaugeFieldParam &v_param,
                                                        const GaugeFieldParam &w_param, const double fat7_coeff[6]);

  /**
     @brief Compute the HISQ fat and long links, X, from W.  W is read as it is when in
     reconstruct 18 or 12; otherwise it is first unpacked into a reconstruct-18 copy.  Each link
     is computed into the field it is given, in that field's reconstruct (long links: 18, 13 or
     9; fat links: 18), in W's precision.
     @param[out] fat The fat links, or nullptr to skip them
     @param[out] lng The long links, or nullptr to skip them
     @param[in] w W, extended for the smearing
     @param[in] coeff Path coefficients of the second level of smearing (with any Naik
     correction included)
  */
  void computeHisqLinks(GaugeField *fat, GaugeField *lng, const GaugeField &w, const double coeff[6]);

} // namespace quda
