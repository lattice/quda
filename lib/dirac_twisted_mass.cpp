#include <dirac_quda.h>
#include <dslash_quda.h>
#include <blas_quda.h>
#include <iostream>
#include <multigrid.h>

namespace quda {

  DiracTwistedMass::DiracTwistedMass(const DiracParam &param, const int nDim) :
      DiracWilson(param, nDim),
      mu(param.mu),
      epsilon(param.epsilon)
  {
  }

  DiracTwistedMass::DiracTwistedMass(const DiracTwistedMass &dirac) :
      DiracWilson(dirac),
      mu(dirac.mu),
      epsilon(dirac.epsilon)
  {
  }

  DiracTwistedMass::~DiracTwistedMass() { }

  DiracTwistedMass& DiracTwistedMass::operator=(const DiracTwistedMass &dirac)
  {
    if (&dirac != this) {
      DiracWilson::operator=(dirac);
    }
    return *this;
  }

  // Protected method for applying twist
  void DiracTwistedMass::twistedApply(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                      const QudaTwistGamma5Type twistType) const
  {
    checkParitySpinor(out, in);
    ApplyTwistGamma(out, in, 4, kappa, mu, epsilon, dagger, twistType);
  }

  // Public method to apply the twist
  void DiracTwistedMass::Twist(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) const
  {
    twistedApply(out, in, QUDA_TWIST_GAMMA5_DIRECT);
  }

  void DiracTwistedMass::Dslash(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                QudaParity parity) const
  {

    if (in.TwistFlavor() == QUDA_TWIST_SINGLET) {
      // this would really just be a Wilson dslash (not actually instantiated at present)
      ApplyTwistedMass(out, in, *gauge, 0.0, 2 * mu * kappa, in, parity, dagger, commDim.data, profile);
    } else {
      // this would really just be a 2-way vectorized Wilson dslash (not actually instantiated at present)
      ApplyNdegTwistedMass(out, in, *gauge, 0.0, 2 * mu * kappa, -2 * kappa * epsilon, in, parity, dagger, commDim.data,
                           profile);
    }
  }

  void DiracTwistedMass::DslashXpay(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                    QudaParity parity, cvector_ref<const ColorSpinorField> &x, real_t k) const
  {

    if (in.TwistFlavor() == QUDA_TWIST_SINGLET) {
      // k * D * in + (1 + i*2*mu*kappa*gamma_5) *x
      ApplyTwistedMass(out, in, *gauge, k, 2 * mu * kappa, x, parity, dagger, commDim.data, profile);
    } else {
      // k * D * in + (1 + i*2*mu*kappa*gamma_5*tau_3 - 2*epsilon*kappa*tau_1) * x
      ApplyNdegTwistedMass(out, in, *gauge, k, 2 * mu * kappa, -2 * kappa * epsilon, x, parity, dagger, commDim.data,
                           profile);
    }
  }

  // apply full operator  / (-kappa * D + (1 + i*2*mu*kappa*gamma_5*tau_3 - 2*epsilon*kappa*tau_1)) * in
  void DiracTwistedMass::M(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) const
  {
    checkFullSpinor(out, in);
    if (in.TwistFlavor() != out.TwistFlavor())
      errorQuda("Twist flavors %d %d don't match", in.TwistFlavor(), out.TwistFlavor());

    if (in.TwistFlavor() == QUDA_TWIST_NO || in.TwistFlavor() == QUDA_TWIST_INVALID) {
      errorQuda("Twist flavor not set %d\n", in.TwistFlavor());
    }

    if (in.TwistFlavor() == QUDA_TWIST_SINGLET) {
      ApplyTwistedMass(out, in, *gauge, -kappa, 2 * mu * kappa, in, QUDA_INVALID_PARITY, dagger, commDim.data, profile);
    } else {
      ApplyNdegTwistedMass(out, in, *gauge, -kappa, 2 * mu * kappa, -2 * kappa * epsilon, in, QUDA_INVALID_PARITY,
                           dagger, commDim.data, profile);
    }
  }

  void DiracTwistedMass::MdagM(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) const
  {
    // The two-step MdagM is DD-safe: both steps are single DD-capable dslash
    // applies, and the DD kernels zero the output at inactive sites, so the
    // intermediate tmp field is fully defined (zero-Dirichlet boundary values).
    // The temporary comes from the field cache, whose key only holds the field
    // shape, so it can still carry the decomposition of whichever field used it
    // last: the decomposition has to be attached here.  The second apply takes
    // the decomposition of its input, i.e. of tmp, so without this the two
    // applies would act on different domains and the result would be the MdagM
    // of neither of them.
    checkFullSpinor(out, in);
    auto tmp = getFieldTmp(out);
    // tmp holds field-cache handles, so the field has to be taken out of the handle
    // explicitly to attach the decomposition to it
    for (auto i = 0u; i < tmp.size(); i++) static_cast<ColorSpinorField &>(tmp[i]).DD(out[i].DD());

    M(tmp, in);
    Mdag(out, tmp);
  }

  void DiracTwistedMass::prepare(cvector_ref<ColorSpinorField> &sol, cvector_ref<ColorSpinorField> &src,
                                 cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b,
                                 const QudaSolutionType solType) const
  {
    if (solType == QUDA_MATPC_SOLUTION || solType == QUDA_MATPCDAG_MATPC_SOLUTION) {
      errorQuda("Preconditioned solution requires a preconditioned solve_type");
    }

    create_alias(src, b);
    create_alias(sol, x);
  }

  void DiracTwistedMass::reconstruct(cvector_ref<ColorSpinorField> &, cvector_ref<const ColorSpinorField> &,
                                     const QudaSolutionType) const
  {
    // do nothing
  }

  void DiracTwistedMass::createCoarseOp(GaugeField &Y, GaugeField &X, const Transfer &T, real_t kappa, real_t,
                                        real_t mu, real_t mu_factor, bool) const
  {
    if (T.getTransferType() != QUDA_TRANSFER_AGGREGATE)
      errorQuda("Wilson-type operators only support aggregation coarsening");

    real_t a = 2.0 * kappa * mu;
    CloverField *c = nullptr;
    CoarseOp(Y, X, T, *gauge, c, kappa, mass, a, mu_factor, QUDA_TWISTED_MASS_DIRAC, QUDA_MATPC_INVALID);
  }

  DiracTwistedMassPC::DiracTwistedMassPC(const DiracTwistedMassPC &dirac) : DiracTwistedMass(dirac) { }

  DiracTwistedMassPC::DiracTwistedMassPC(const DiracParam &param, const int nDim) : DiracTwistedMass(param, nDim){ }

  DiracTwistedMassPC::~DiracTwistedMassPC()
  {

  }

  DiracTwistedMassPC& DiracTwistedMassPC::operator=(const DiracTwistedMassPC &dirac)
  {
    if (&dirac != this) {
      DiracTwistedMass::operator=(dirac);
    }
    return *this;
  }

  // Public method to apply the inverse twist
  void DiracTwistedMassPC::TwistInv(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) const
  {
    twistedApply(out, in,  QUDA_TWIST_GAMMA5_INVERSE);
  }

  // apply hopping term, then inverse twist: (A_ee^-1 D_eo) or (A_oo^-1 D_oe),
  // and likewise for dagger: (D^dagger_eo A_ee^-1) or (D^dagger_oe A_oo^-1)
  void DiracTwistedMassPC::Dslash(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                  QudaParity parity) const
  {
    checkParitySpinor(in, out);
    checkSpinorAlias(in, out);

    if (in.TwistFlavor() != out.TwistFlavor())
      errorQuda("Twist flavors %d %d don't match", in.TwistFlavor(), out.TwistFlavor());
    if (in.TwistFlavor() == QUDA_TWIST_NO || in.TwistFlavor() == QUDA_TWIST_INVALID)
      errorQuda("Twist flavor not set %d", in.TwistFlavor());

    if (in.TwistFlavor() == QUDA_TWIST_SINGLET) {
      real_t a = -2.0 * kappa * mu; // for inverse twist
      real_t b = 1.0 / (1.0 + a * a);

      bool asymmetric
        = (matpcType == QUDA_MATPC_EVEN_EVEN_ASYMMETRIC || matpcType == QUDA_MATPC_ODD_ODD_ASYMMETRIC) && dagger;
      ApplyTwistedMassPreconditioned(out, in, *gauge, b, a, false, in, parity, dagger, asymmetric, commDim.data, profile);
    } else { // TWIST doublet
      real_t a = 2.0 * kappa * mu;
      real_t b = 2.0 * kappa * epsilon;
      real_t c = 1.0 / (1.0 + a * a - b * b);

      bool asymmetric
        = (matpcType == QUDA_MATPC_EVEN_EVEN_ASYMMETRIC || matpcType == QUDA_MATPC_ODD_ODD_ASYMMETRIC) && dagger;
      ApplyNdegTwistedMassPreconditioned(out, in, *gauge, c, -2.0 * mu * kappa, 2.0 * kappa * epsilon, false, in,
                                         parity, dagger, asymmetric, commDim.data, profile);
    }
  }

  // xpay version of the above
  void DiracTwistedMassPC::DslashXpay(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                      QudaParity parity, cvector_ref<const ColorSpinorField> &x, real_t k) const
  {
    checkParitySpinor(in, out);
    checkSpinorAlias(in, out);
    if (in.TwistFlavor() != out.TwistFlavor())
      errorQuda("Twist flavors %d %d don't match", in.TwistFlavor(), out.TwistFlavor());
    if (in.TwistFlavor() == QUDA_TWIST_NO || in.TwistFlavor() == QUDA_TWIST_INVALID)
      errorQuda("Twist flavor not set %d\n", in.TwistFlavor());

    if (in.TwistFlavor() == QUDA_TWIST_SINGLET) {
      real_t a = -2.0 * kappa * mu; // for inverse twist
      real_t b = k / (1.0 + a * a);
      // asymmetric should never be false here since we never need to apply 1 + k * A^{-1} D^\dagger
      bool asymmetric
        = (matpcType == QUDA_MATPC_EVEN_EVEN_ASYMMETRIC || matpcType == QUDA_MATPC_ODD_ODD_ASYMMETRIC) && dagger;
      ApplyTwistedMassPreconditioned(out, in, *gauge, b, a, true, x, parity, dagger, asymmetric, commDim.data, profile);
    } else { // TWIST_DOUBLET
      real_t a = 2.0 * kappa * mu;
      real_t b = 2.0 * kappa * epsilon;
      real_t c = 1.0 / (1.0 + a * a - b * b);

      bool asymmetric
        = (matpcType == QUDA_MATPC_EVEN_EVEN_ASYMMETRIC || matpcType == QUDA_MATPC_ODD_ODD_ASYMMETRIC) && dagger;
      ApplyNdegTwistedMassPreconditioned(out, in, *gauge, k * c, -2 * mu * kappa, 2 * kappa * epsilon, true, x, parity,
                                         dagger, asymmetric, commDim.data, profile);
    }
  }

  void DiracTwistedMassPC::M(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) const
  {
    assertNoDD(out, in); // TODO: DD not supported yet
    real_t kappa2 = -kappa * kappa;
    auto tmp = getFieldTmp(out);

    if (symmetric) {
      Dslash(tmp, in, other_parity);
      DslashXpay(out, tmp, this_parity, in, kappa2);
    } else { // asymmetric preconditioning
      Dslash(tmp, in, other_parity);
      DiracTwistedMass::DslashXpay(out, tmp, this_parity, in, kappa2);
    }
  }

  void DiracTwistedMassPC::MdagM(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) const
  {
    assertNoDD(out, in); // TODO: DD not supported yet
    // need extra temporary because of symmetric preconditioning dagger
    auto tmp = getFieldTmp(out);
    M(tmp, in);
    Mdag(out, tmp);
  }

  void DiracTwistedMassPC::prepare(cvector_ref<ColorSpinorField> &sol, cvector_ref<ColorSpinorField> &src,
                                   cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b,
                                   const QudaSolutionType solType) const
  {
    // we desire solution to preconditioned system
    if (solType == QUDA_MATPC_SOLUTION || solType == QUDA_MATPCDAG_MATPC_SOLUTION) {
      create_alias(src, b);
      create_alias(sol, x);
      return;
    }

    // we desire solution to full system
    auto tmp = getFieldTmp(x.Even());
    create_alias(src, x(other_parity));
    create_alias(sol, x(this_parity));

    TwistInv(symmetric ? src : tmp, b(other_parity));

    if (b.TwistFlavor() == QUDA_TWIST_SINGLET) {

      if (symmetric) {
        // src = A_ee^-1 (b_e + k D_eo A_oo^-1 b_o)
        DiracWilson::DslashXpay(tmp, src, this_parity, b(this_parity), kappa);
      } else {
        // src = b_e + k D_eo A_oo^-1 b_o
        DiracWilson::DslashXpay(src, tmp, this_parity, b(this_parity), kappa);
      }

    } else { // real_tt:

      // repurpose the preconditioned dslash as a vectorized operator: 1+kappa*D
      real_t mu_ = mu;
      mu = 0.0;
      real_t epsilon_ = epsilon;
      epsilon = 0.0;

      if (symmetric) {
        // src = A_ee^-1(b_e + k D_eo A_oo^-1 b_o)
        DslashXpay(tmp, src, this_parity, b(this_parity), kappa);
      } else {
        // src = b_e + k D_eo A_oo^-1 b_o
        DslashXpay(src, tmp, this_parity, b(this_parity), kappa);
      }

      mu = mu_;
      epsilon = epsilon_;

    } // end of real_tt

    if (symmetric) TwistInv(src, tmp);
  }

  void DiracTwistedMassPC::reconstruct(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b,
                                       const QudaSolutionType solType) const
  {
    if (solType == QUDA_MATPC_SOLUTION || solType == QUDA_MATPCDAG_MATPC_SOLUTION) return;

    auto tmp = getFieldTmp(x.Even());
    checkFullSpinor(x, b);

    // create full solution
    if (b.TwistFlavor() == QUDA_TWIST_SINGLET) {
      // x_o = A_oo^-1 (b_o + k D_oe x_e)
      DiracWilson::DslashXpay(tmp, x(this_parity), other_parity, b(other_parity), kappa);
    } else { // twist doublet:
      real_t mu_ = mu;
      mu = 0.0;
      real_t epsilon_ = epsilon;
      epsilon = 0.0;

      // x_o = A_oo^-1 (b_o + k D_oe x_e)
      DslashXpay(tmp, x(this_parity), other_parity, b(other_parity), kappa);

      mu = mu_;
      epsilon = epsilon_;
    }

    TwistInv(x(other_parity), tmp);
  }

  void DiracTwistedMassPC::createCoarseOp(GaugeField &Y, GaugeField &X, const Transfer &T, real_t kappa, real_t,
                                          real_t mu, real_t mu_factor, bool) const
  {
    if (T.getTransferType() != QUDA_TRANSFER_AGGREGATE)
      errorQuda("Wilson-type operators only support aggregation coarsening");

    real_t a = -2.0 * kappa * mu;
    CloverField *c = nullptr;
    CoarseOp(Y, X, T, *gauge, c, kappa, mass, a, -mu_factor, QUDA_TWISTED_MASSPC_DIRAC, matpcType);
  }
} // namespace quda
