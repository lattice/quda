#pragma once

#include <quda_internal.h>
#include <quda.h>
#include <gauge_field.h>
#include <color_spinor_field.h>
#include <array>
#include <functional>
#include <vector>

namespace quda {
  namespace fermion_force {

    /**
       @brief Compute the fat-link contribution to the fermion force
       @param[out] newOprod The computed force output
       @param[in] oprod The previously computed input force
       @param[in] link Thin-link gauge field
       @param[in] path_coeff Coefficients of the contributions to the operator
    */
    void hisqStaplesForce(GaugeField &newOprod,
                          const GaugeField& oprod,
                          const GaugeField& link,
                          const double path_coeff[6]);

    /**
       @brief Compute the long-link contribution to the fermion force
       @param[out] newOprod The computed force output
       @param[in] oprod The previously computed input force
       @param[in] link Thin-link gauge field
       @param[in] coeff Long-link Coefficient
    */
    void hisqLongLinkForce(GaugeField &newOprod,
                           const GaugeField &oprod,
                           const GaugeField &link,
                           double coeff);

    /**
       @brief Multiply the computed the force matrix by the gauge
       field and perform traceless anti-hermitian projection
       @param[in,out] oprod The previously computed force, overwritten
       with new projection
       @param[in] link Thin-link gauge field
    */
    void hisqCompleteForce(GaugeField &oprod,
                           const GaugeField &link);

    /**
       @brief Set the constant parameters for the force unitarization
    */
    void setUnitarizeForceConstants(double unitarize_eps, double hisq_force_filter, double max_det_error,
                                    bool allow_svd, bool svd_only,
                                    double svd_rel_error,
                                    double svd_abs_error);

    /**
       @brief Unitarize the fermion force
       @param[in] newForce Unitarized output
       @param[in] oldForce Input force
       @param[in] gauge Gauge field
       @param[out] unitarization_failed Whether the unitarization failed (number of failures)
    */
    void unitarizeForce(GaugeField &newForce, const GaugeField &oldForce, const GaugeField &gauge,
                        int *unitarization_failed);

    /**
       The links the HISQ fermion force reads
    */
    enum class HisqForceLink { W, V, U };

    /**
       Returns a link the HISQ force reads, on the device with its extended ghosts exchanged.  It is
       given the parameters of the field the force would load the link into: the force's extended
       lattice and precision, and the reconstruct it asks for.
    */
    using HisqForceLinkLoader = std::function<GaugeField(HisqForceLink, const GaugeFieldParam &)>;

    /**
       Returns quark field i on the device.  It is given the parameters of the device field the force
       would load it into: a full-parity staggered field in the force's precision.
    */
    using HisqForceQuarkLoader = std::function<ColorSpinorField(int i, const ColorSpinorParam &)>;

    /**
       @brief Compute the HISQ fermion force, in the force's extended layout, before it is multiplied
       by the step size and added to the momentum
       @param[in] param The links' lattice, precision and metadata (general links with the
       staggered phases applied), unextended
       @param[in] level2_coeff Path coefficients of the second level of smearing
       @param[in] fat7_coeff Path coefficients of the fat7 smearing
       @param[in] num_terms Number of quark fields
       @param[in] num_naik_terms Number of those quark fields, the last ones, with a Naik correction
       @param[in] coeff Outer-product coefficients (even and odd parity) of the quark fields,
       followed by those of the Naik terms
       @param[in] link_recon Reconstruct to ask the loader for W and U in (18 or 13; 9 is read as 13)
       @param[in] load_quark Loader for the quark fields, called for each term in order
       @param[in] load_link Loader for the links, called once each in the order W, V, U, each only
       once the previous link is released
       @return The force
    */
    GaugeField computeHisqForce(const GaugeFieldParam &param, const double level2_coeff[6],
                                const double fat7_coeff[6], int num_terms, int num_naik_terms,
                                const std::vector<std::array<double, 2>> &coeff, QudaReconstructType link_recon,
                                const HisqForceQuarkLoader &load_quark, const HisqForceLinkLoader &load_link);

 } // namespace fermion_force
}  // namespace quda
