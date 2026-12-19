#include <gauge_field.h>
#include <instantiate.h>
#include <gauge_tools.h>
#include <algorithm>

namespace quda
{

  template <typename Float, QudaReconstructType recon>
  void applyGaugeWFlowStep(GaugeField &out, GaugeField &temp, const GaugeField &in, real_t epsilon, real_t anisotropy,
                           QudaGaugeSmearType wflow_type, QudaWFlowStepType step_type);

  void applyGaugeWFlowStep(GaugeField &out, GaugeField &temp, const GaugeField &in, real_t epsilon, real_t anisotropy,
                           QudaGaugeSmearType wflow_type, QudaWFlowStepType step_type)
  {
    instantiatePrecReconNo12(out, [&]<typename Float, QudaReconstructType recon>() {
      applyGaugeWFlowStep<Float, recon>(out, temp, in, epsilon, anisotropy, wflow_type, step_type);
    });
  }

  /**
     @brief A priori bound on the flow temporary Z = (staple sum) U^dagger: 6 unit plaquette
     staples per link (Wilson), plus 18 rectangles for Symanzik with coefficients 5/3 and
     -1/12, with the temporal staples weighted by the squared anisotropy.  The Runge-Kutta
     stages accumulate Z_k = S_k - a_k Z_{k-1}, so the bound grows as b_k = B + |a_k| b_{k-1};
     for the coefficients used (RK3 49/36, RK4 max(a) ~ 2.81) the largest stored stage is < 7 B.
  */
  static void setFlowTempBound(GaugeField &temp, QudaGaugeSmearType smear_type, real_t smear_anisotropy)
  {
    double B = smear_type == QUDA_GAUGE_SMEAR_WILSON_FLOW ? 6.0 : (5.0 / 3.0) * 6.0 + (1.0 / 12.0) * 18.0;
    const double anisotropy = static_cast<double>(smear_anisotropy);
    B *= std::max(1.0, anisotropy * anisotropy);
    temp.setLinkBound(7.0 * B);
  }

  void WFlowStep(GaugeField &out, GaugeField &temp, GaugeField &in, real_t epsilon, QudaGaugeSmearType smear_type,
                 real_t smear_anisotropy, int rk_order)
  {
    checkPrecision(out, temp, in);
    checkReconstruct(out, in);
    checkNative(out, in);
    if (temp.Reconstruct() != QUDA_RECONSTRUCT_NO) errorQuda("Temporary vector must not use reconstruct");
    if (!(smear_type == QUDA_GAUGE_SMEAR_WILSON_FLOW || smear_type == QUDA_GAUGE_SMEAR_SYMANZIK_FLOW))
      errorQuda("Gauge smear type %d not supported for flow kernels", smear_type);

    setFlowTempBound(temp, smear_type, smear_anisotropy);

    // Set each step type as an arg parameter, update halos if needed
    switch (rk_order) {
    case 3: // Use 3-stage third-order Runga-Kutta integration
      applyGaugeWFlowStep(out, temp, in, epsilon, smear_anisotropy, smear_type, WFLOW_STEP_W1);
      out.exchangeExtendedGhost(out.R(), false);

      applyGaugeWFlowStep(in, temp, out, epsilon, smear_anisotropy, smear_type, WFLOW_STEP_W2);
      in.exchangeExtendedGhost(in.R(), false);

      applyGaugeWFlowStep(out, temp, in, epsilon, smear_anisotropy, smear_type, WFLOW_STEP_VT);
      out.exchangeExtendedGhost(out.R(), false);
      break;
    case 4: // Use 6-stage fourth-order Runga-Kutta integration
      applyGaugeWFlowStep(out, temp, in, epsilon, smear_anisotropy, smear_type, WFLOW_FOURTH_ORDER_STEP_1);
      out.exchangeExtendedGhost(out.R(), false);

      applyGaugeWFlowStep(in, temp, out, epsilon, smear_anisotropy, smear_type, WFLOW_FOURTH_ORDER_STEP_2);
      in.exchangeExtendedGhost(in.R(), false);

      applyGaugeWFlowStep(out, temp, in, epsilon, smear_anisotropy, smear_type, WFLOW_FOURTH_ORDER_STEP_3);
      out.exchangeExtendedGhost(out.R(), false);

      applyGaugeWFlowStep(in, temp, out, epsilon, smear_anisotropy, smear_type, WFLOW_FOURTH_ORDER_STEP_4);
      in.exchangeExtendedGhost(in.R(), false);

      applyGaugeWFlowStep(out, temp, in, epsilon, smear_anisotropy, smear_type, WFLOW_FOURTH_ORDER_STEP_5);
      out.exchangeExtendedGhost(out.R(), false);

      applyGaugeWFlowStep(in, temp, out, epsilon, smear_anisotropy, smear_type, WFLOW_FOURTH_ORDER_STEP_6);
      in.exchangeExtendedGhost(in.R(), false);

      out = in;
      break;
    default: errorQuda("Unsupported Runga-Kutta order %d", rk_order);
    }
  }

  void GFlowStep(GaugeField &out, GaugeField &temp, GaugeField &in, real_t epsilon, QudaGaugeSmearType smear_type,
                 QudaWFlowStepType step_type)
  {
    checkPrecision(out, temp, in);
    checkReconstruct(out, in);
    checkNative(out, in);
    if (temp.Reconstruct() != QUDA_RECONSTRUCT_NO) errorQuda("Temporary vector must not use reconstruct");
    if (!(smear_type == QUDA_GAUGE_SMEAR_WILSON_FLOW || smear_type == QUDA_GAUGE_SMEAR_SYMANZIK_FLOW))
      errorQuda("Gauge smear type %d not supported for flow kernels", smear_type);
    setFlowTempBound(temp, smear_type, 1.0);

    applyGaugeWFlowStep(out, temp, in, epsilon, static_cast<real_t>(1.0), smear_type, step_type);
    out.exchangeExtendedGhost(out.R(), false);
  }

} // namespace quda
