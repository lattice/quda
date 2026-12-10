#include <dirac_quda.h>
#include <dslash_quda.h>
#include <blas_quda.h>
#include <multigrid.h>

namespace quda {

  DiracClover::DiracClover(const DiracParam &param) : DiracWilson(param), clover(param.clover) {}

  DiracClover::DiracClover(const DiracClover &dirac) : DiracWilson(dirac), clover(dirac.clover) {}

  DiracClover::~DiracClover() { }

  DiracClover& DiracClover::operator=(const DiracClover &dirac)
  {
    if (&dirac != this) {
      DiracWilson::operator=(dirac);
      clover = dirac.clover;
    }
    return *this;
  }

  void DiracClover::checkParitySpinor(cvector_ref<const ColorSpinorField> &out,
                                      cvector_ref<const ColorSpinorField> &in) const
  {
    Dirac::checkParitySpinor(out, in);

    for (auto i = 0u; i < out.size(); i++) {
      if (out[i].Volume() != clover->VolumeCB())
        errorQuda("Parity spinor volume %lu doesn't match clover checkboard volume %lu", out.Volume(),
                  clover->VolumeCB());
    }
  }

  /** Applies the operator (A + k D) */
  void DiracClover::DslashXpay(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                               QudaParity parity, cvector_ref<const ColorSpinorField> &x, real_t k) const
  {
    checkParitySpinor(in, out);
    checkSpinorAlias(in, out);

    if (useDistancePC()) {
      ApplyWilsonCloverDistance(out, in, *gauge, *clover, k, distance_pc_alpha0, distance_pc_t0, x, parity, dagger,
                                commDim.data, profile);
    } else {
      ApplyWilsonClover(out, in, *gauge, *clover, k, x, parity, dagger, commDim.data, profile);
    }
  }

  // Public method to apply the clover term only
  void DiracClover::Clover(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                           QudaParity parity) const
  {
    checkParitySpinor(in, out);
    ApplyClover(out, in, *clover, false, parity);
  }

  void DiracClover::M(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) const
  {
    if (useDistancePC()) {
      ApplyWilsonCloverDistance(out, in, *gauge, *clover, -kappa, distance_pc_alpha0, distance_pc_t0, in,
                                QUDA_INVALID_PARITY, dagger, commDim.data, profile);
    } else {
      ApplyWilsonClover(out, in, *gauge, *clover, -kappa, in, QUDA_INVALID_PARITY, dagger, commDim.data, profile);
    }
  }

  void DiracClover::MdagM(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) const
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

  void DiracClover::prepare(cvector_ref<ColorSpinorField> &sol, cvector_ref<ColorSpinorField> &src,
                            cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b,
                            const QudaSolutionType solType) const
  {
    if (solType == QUDA_MATPC_SOLUTION || solType == QUDA_MATPCDAG_MATPC_SOLUTION) {
      errorQuda("Preconditioned solution requires a preconditioned solve_type");
    }

    create_alias(src, b);
    create_alias(sol, x);
  }

  void DiracClover::reconstruct(cvector_ref<ColorSpinorField> &, cvector_ref<const ColorSpinorField> &,
                                const QudaSolutionType) const
  {
  }

  void DiracClover::createCoarseOp(GaugeField &Y, GaugeField &X, const Transfer &T, real_t kappa, real_t, real_t mu,
                                   real_t mu_factor, bool) const
  {
    if (T.getTransferType() != QUDA_TRANSFER_AGGREGATE)
      errorQuda("Wilson-type operators only support aggregation coarsening");

    real_t a = 2.0 * kappa * mu * static_cast<real_t>(static_cast<int>(T.Vectors().TwistFlavor()));
    CoarseOp(Y, X, T, *gauge, clover, kappa, mass, a, mu_factor, QUDA_CLOVER_DIRAC, QUDA_MATPC_INVALID);
  }

  void DiracClover::prefetch(QudaFieldLocation mem_space, qudaStream_t stream) const
  {
    Dirac::prefetch(mem_space, stream);
    clover->prefetch(mem_space, stream, CloverPrefetchType::CLOVER_CLOVER_PREFETCH_TYPE);
  }

  /*******
   * DiracCloverPC Starts here
   *******/
  DiracCloverPC::DiracCloverPC(const DiracParam &param) : 
    DiracClover(param)
  {
    // For the preconditioned operator, we need to check that the inverse of the clover term is present
    if (!clover->Inverse() && !clover::dynamic_inverse()) errorQuda("Clover inverse required for DiracCloverPC");
  }

  DiracCloverPC::DiracCloverPC(const DiracCloverPC &dirac) : DiracClover(dirac) { }

  DiracCloverPC::~DiracCloverPC() { }

  DiracCloverPC& DiracCloverPC::operator=(const DiracCloverPC &dirac)
  {
    if (&dirac != this) {
      DiracClover::operator=(dirac);
    }
    return *this;
  }

  // Public method
  void DiracCloverPC::CloverInv(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                QudaParity parity) const
  {
    checkParitySpinor(in, out);
    ApplyClover(out, in, *clover, true, parity);
  }

  // apply hopping term, then clover: (A_ee^-1 D_eo) or (A_oo^-1 D_oe),
  // and likewise for dagger: (A_ee^-1 D^dagger_eo) or (A_oo^-1 D^dagger_oe)
  // NOTE - this isn't Dslash dagger since order should be reversed!
  void DiracCloverPC::Dslash(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                             QudaParity parity) const
  {
    checkParitySpinor(in, out);
    checkSpinorAlias(in, out);

    if (useDistancePC()) {
      ApplyWilsonCloverPreconditionedDistance(out, in, *gauge, *clover, 0.0, distance_pc_alpha0, distance_pc_t0, in,
                                              parity, dagger, commDim.data, profile);
    } else {
      ApplyWilsonCloverPreconditioned(out, in, *gauge, *clover, 0.0, in, parity, dagger, commDim.data, profile);
    }
  }

  // xpay version of the above
  void DiracCloverPC::DslashXpay(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                 QudaParity parity, cvector_ref<const ColorSpinorField> &x, real_t k) const
  {
    checkParitySpinor(in, out);
    checkSpinorAlias(in, out);

    if (useDistancePC()) {
      ApplyWilsonCloverPreconditionedDistance(out, in, *gauge, *clover, k, distance_pc_alpha0, distance_pc_t0, x,
                                              parity, dagger, commDim.data, profile);
    } else {
      ApplyWilsonCloverPreconditioned(out, in, *gauge, *clover, k, x, parity, dagger, commDim.data, profile);
    }
  }

  // Apply the even-odd preconditioned clover-improved Dirac operator
  void DiracCloverPC::M(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) const
  {
    assertNoDD(out, in); // TODO: DD not supported yet
    real_t kappa2 = -kappa * kappa;
    auto tmp = getFieldTmp(out);

    if (!symmetric) {

      // No need to change order of calls for dagger
      // because the asymmetric operator is actually symmetric
      // A_oo -D_oe A^{-1}_ee D_eo -> A_oo -D^\dag_oe A^{-1}_ee D^\dag_eo
      // the pieces in Dslash and DslashXPay respect the dagger

      // DiracCloverPC::Dslash applies A^{-1}Dslash
      Dslash(tmp, in, other_parity);
      // DiracClover::DslashXpay applies (A - kappa^2 D)
      DiracClover::DslashXpay(out, tmp, this_parity, in, kappa2);
    } else if (!dagger) { // symmetric preconditioning
      // We need two cases because M = 1-ADAD and M^\dag = 1-D^\dag A D^dag A
      // where A is actually a clover inverse.

      // This is the non-dag case: AD
      Dslash(tmp, in, other_parity);

      // Then x + AD (AD)
      DslashXpay(out, tmp, this_parity, in, kappa2);
    } else { // symmetric preconditioning, dagger

      // This is the dagger: 1 - DADA
      //  i) Apply A
      CloverInv(out, in, this_parity);
      // ii) Apply A D => ADA
      Dslash(tmp, out, other_parity);
      // iii) Apply  x + D(ADA)
      DiracWilson::DslashXpay(out, tmp, this_parity, in, kappa2);
    }
  }

  void DiracCloverPC::MdagM(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) const
  {
    assertNoDD(out, in); // TODO: DD not supported yet
    // need extra temporary because of symmetric preconditioning dagger
    // and for multi-gpu the input and output fields cannot alias
    auto tmp = getFieldTmp(out);

    M(tmp, in);
    Mdag(out, tmp);
  }

  void DiracCloverPC::prepare(cvector_ref<ColorSpinorField> &sol, cvector_ref<ColorSpinorField> &src,
                              cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b,
                              const QudaSolutionType solType) const
  {
    // we desire solution to preconditioned system
    if (solType == QUDA_MATPC_SOLUTION || solType == QUDA_MATPCDAG_MATPC_SOLUTION) {
      create_alias(src, b);
      create_alias(sol, x);
      return;
    }

    create_alias(src, x(other_parity));
    create_alias(sol, x(this_parity));

    // we desire solution to full system
    auto tmp = getFieldTmp(x.Even());
    if (symmetric) {
      // src = A_ee^-1 (b_e + k D_eo A_oo^-1 b_o)
      CloverInv(src, b(other_parity), other_parity);
      DiracWilson::DslashXpay(tmp, src, this_parity, b(this_parity), kappa);
      CloverInv(src, tmp, this_parity);
    } else {
      // src = b_e + k D_eo A_oo^-1 b_o
      CloverInv(tmp, b(other_parity), other_parity); // safe even when tmp = b.odd
      DiracWilson::DslashXpay(src, tmp, this_parity, b(this_parity), kappa);
    }
  }

  void DiracCloverPC::reconstruct(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b,
                                  const QudaSolutionType solType) const
  {
    if (solType == QUDA_MATPC_SOLUTION || solType == QUDA_MATPCDAG_MATPC_SOLUTION) return;

    auto tmp = getFieldTmp(x.Even());
    checkFullSpinor(x, b);
    // x_o = A_oo^-1 (b_o + k D_oe x_e)
    DiracWilson::DslashXpay(tmp, x(this_parity), other_parity, b(other_parity), kappa);
    CloverInv(x(other_parity), tmp, other_parity);
  }

  void DiracCloverPC::createCoarseOp(GaugeField &Y, GaugeField &X, const Transfer &T, real_t kappa, real_t, real_t mu,
                                     real_t mu_factor, bool) const
  {
    if (T.getTransferType() != QUDA_TRANSFER_AGGREGATE)
      errorQuda("Wilson-type operators only support aggregation coarsening");

    real_t a = -2.0 * kappa * mu * static_cast<real_t>(static_cast<int>(T.Vectors().TwistFlavor()));
    CoarseOp(Y, X, T, *gauge, clover, kappa, mass, a, -mu_factor, QUDA_CLOVERPC_DIRAC, matpcType);
  }

  void DiracCloverPC::prefetch(QudaFieldLocation mem_space, qudaStream_t stream) const
  {
    Dirac::prefetch(mem_space, stream);

    if (symmetric) {
      clover->prefetch(mem_space, stream, CloverPrefetchType::INVERSE_CLOVER_PREFETCH_TYPE);
    } else {
      clover->prefetch(mem_space, stream, CloverPrefetchType::INVERSE_CLOVER_PREFETCH_TYPE, other_parity);
      clover->prefetch(mem_space, stream, CloverPrefetchType::CLOVER_CLOVER_PREFETCH_TYPE, this_parity);
    }
  }

} // namespace quda
