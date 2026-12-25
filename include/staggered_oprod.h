#pragma once
#include <gauge_field.h>
#include <color_spinor_field.h>

namespace quda {

  /**
     @brief Compute the outer-product field between the staggered quark
     field's one and (for HISQ and ASQTAD) three hop sites.  E.g.,

     out[0][d](x) = (in(x+1_d) x conj(in(x)))
     out[1][d](x) = (in(x+3_d) x conj(in(x)))

     where 1_d and 3_d represent a relative shift of magnitude 1 and 3 in dimension d, respectively

     Note out[1] is only computed if nFace=3

     @param[out] out Array of nFace outer-product matrix fields, added to.  They may be extended
     (with an even total extension), in which case their interior is updated and the halo is left
     as it is
     @param[in] in Input quark field
     @param[in] coeff Coefficient
     @param[in] nFace Number of faces (1 or 3)
  */
  void computeStaggeredOprod(GaugeField *out[], ColorSpinorField& in, const double coeff[], int nFace);

  /**
     @brief Compute the outer products of a set of staggered quark fields, as above, added to out
     together: field i with the coefficients coeff[i].  Each output link is read and written once
     for a batch of fields of up to the maximum number of right-hand sides, and the fields' halos
     are exchanged together.  The result is the same as that of a call for each field in turn.

     @param[out] out Array of nFace outer-product matrix fields, added to
     @param[in] in Input quark fields
     @param[in] coeff Coefficients of the one- and three-hop terms of each field
     @param[in] nFace Number of faces (1 or 3)
  */
  void computeStaggeredOprod(GaugeField *out[], cvector_ref<const ColorSpinorField> &in,
                             const std::vector<std::array<double, 2>> &coeff, int nFace);

} // namespace quda
