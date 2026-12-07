#include <dirac_quda.h>
#include <dslash_quda.h>
#include <blas_quda.h>
#include <multigrid.h>

namespace quda {

  DiracStaggered::DiracStaggered(const DiracParam &param) : Dirac(param) { }

  DiracStaggered::DiracStaggered(const DiracStaggered &dirac) : Dirac(dirac) { }

  DiracStaggered::~DiracStaggered() { }

  DiracStaggered& DiracStaggered::operator=(const DiracStaggered &dirac)
  {
    if (&dirac != this) {
      Dirac::operator=(dirac);
    }
    return *this;
  }

  void DiracStaggered::Dslash(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                              QudaParity parity) const
  {
    checkParitySpinor(in, out);

    ApplyStaggered(out, in, *gauge, 0., in, parity, dagger, commDim.data, profile);
  }

  void DiracStaggered::DslashXpay(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                  QudaParity parity, cvector_ref<const ColorSpinorField> &x, real_t k) const
  {    
    checkParitySpinor(in, out);

    // Need to catch the zero mass case.
    if (k == 0.0) {
      // There's a sign convention difference for Dslash vs DslashXpay, which is
      // triggered by looking for k == 0. We need to hack around this.
      if (dagger == QUDA_DAG_YES) {
        ApplyStaggered(out, in, *gauge, 0., x, parity, QUDA_DAG_NO, commDim.data, profile);
      } else {
        ApplyStaggered(out, in, *gauge, 0., x, parity, QUDA_DAG_YES, commDim.data, profile);
      }
    } else {
      ApplyStaggered(out, in, *gauge, k, x, parity, dagger, commDim.data, profile);
    }
  }

  // Full staggered operator
  void DiracStaggered::M(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) const
  {
    // Due to the staggered convention, this is applying
    // (  2m     -D_eo ) (x_e) = (b_e)
    // ( -D_oe   2m    ) (x_o) = (b_o)
    // ... but under the hood we need to catch the zero mass case.

    checkFullSpinor(out, in);

    if (mass == 0.) {
      if (dagger == QUDA_DAG_YES) {
        ApplyStaggered(out, in, *gauge, 0., in, QUDA_INVALID_PARITY, QUDA_DAG_NO, commDim.data, profile);
      } else {
        ApplyStaggered(out, in, *gauge, 0., in, QUDA_INVALID_PARITY, QUDA_DAG_YES, commDim.data, profile);
      }
    } else {
      ApplyStaggered(out, in, *gauge, 2. * mass, in, QUDA_INVALID_PARITY, dagger, commDim.data, profile);
    }
  }

  void DiracStaggered::MdagM(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) const
  {
    assertNoDD(out, in); // TODO: DD not supported yet
    auto tmp = getFieldTmp(out.Even());

    //even
    Dslash(tmp, in.Even(), QUDA_ODD_PARITY);
    DslashXpay(out.Even(), tmp, QUDA_EVEN_PARITY, in.Even(), 4 * mass * mass);

    // odd
    Dslash(tmp, in.Odd(), QUDA_EVEN_PARITY);
    DslashXpay(out.Odd(), tmp, QUDA_ODD_PARITY, in.Odd(), 4 * mass * mass);
  }

  // Apply k x - D in rank-locally, catching k == 0 by flipping the dagger as in DslashXpay
  static void localXpay(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                        const GaugeField &U, real_t k, cvector_ref<const ColorSpinorField> &x, QudaParity parity,
                        bool dagger, StaggeredLocalType local, TimeProfile &profile)
  {
    ApplyStaggeredLocal(out, in, U, k, x, parity, k == 0.0 ? !dagger : dagger, local, profile);
  }

  void DiracStaggered::MLocal(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) const
  {
    assertNoDD(out, in); // TODO: DD not supported yet
    checkFullSpinor(out, in);
    localXpay(out, in, *gauge, 2. * mass, in, QUDA_INVALID_PARITY, dagger, StaggeredLocalType::DIRICHLET, profile);
  }

  void DiracStaggered::MdagMLocal(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) const
  {
    assertNoDD(out, in); // TODO: DD not supported yet
    checkFullSpinor(out, in);
    auto tmp = getFieldTmp(out.Even());

    // the operator is Hermitian, so the dagger setting is ignored
    // even
    ApplyStaggeredLocal(tmp, in.Even(), *gauge, 0., in.Even(), QUDA_ODD_PARITY, QUDA_DAG_NO,
                        StaggeredLocalType::DIRICHLET, profile);
    localXpay(out.Even(), tmp, *gauge, 4 * mass * mass, in.Even(), QUDA_EVEN_PARITY, QUDA_DAG_NO,
              StaggeredLocalType::LOCAL_HALO, profile);

    // odd
    ApplyStaggeredLocal(tmp, in.Odd(), *gauge, 0., in.Odd(), QUDA_EVEN_PARITY, QUDA_DAG_NO,
                        StaggeredLocalType::DIRICHLET, profile);
    localXpay(out.Odd(), tmp, *gauge, 4 * mass * mass, in.Odd(), QUDA_ODD_PARITY, QUDA_DAG_NO,
              StaggeredLocalType::LOCAL_HALO, profile);
  }

  void DiracStaggered::prepare(cvector_ref<ColorSpinorField> &sol, cvector_ref<ColorSpinorField> &src,
                               cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b,
                               const QudaSolutionType solType) const
  {
    if (solType == QUDA_MATPC_SOLUTION || solType == QUDA_MATPCDAG_MATPC_SOLUTION) {
      errorQuda("Preconditioned solution requires a preconditioned solve_type");
    }

    create_alias(src, b);
    create_alias(sol, x);
  }

  void DiracStaggered::reconstruct(cvector_ref<ColorSpinorField> &, cvector_ref<const ColorSpinorField> &,
                                   const QudaSolutionType) const
  {
    // do nothing
  }

  void DiracStaggered::createCoarseOp(GaugeField &Y, GaugeField &X, const Transfer &T, real_t, real_t mass, real_t,
                                      real_t, bool) const
  {
    if (T.getTransferType() == QUDA_TRANSFER_OPTIMIZED_KD || T.getTransferType() == QUDA_TRANSFER_OPTIMIZED_KD_DROP_LONG)
      errorQuda("The optimized Kahler-Dirac operator is not built through createCoarseOp");

    // Irrelevant for naive staggered operator
    constexpr bool allow_truncation = false;

    StaggeredCoarseOp(Y, X, T, *gauge, *gauge, *gauge, mass, allow_truncation, QUDA_STAGGERED_DIRAC, QUDA_MATPC_INVALID);
  }
  void DiracStaggered::SmearOp(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in, real_t,
                               real_t, int t0, QudaParity parity) const
  {
    checkSpinorAlias(in, out);

    bool is_time_slice = t0 >= 0 && t0 < comm_dim(3) * in.X(3) ? true : false;
    if( is_time_slice && laplace3D > 3 )
    {
      logQuda(QUDA_DEBUG_VERBOSE, "t0 will be ignored for d>3 dimensional Laplacian");
      is_time_slice = false;
    }

    int t0_local = t0 - comm_coord(3) * in.X(3);
    if (is_time_slice && (t0_local < 0 || t0_local >= in.X(3)))
      t0_local = -1; // when source is not in this local lattice

    int comm_dim[4] = {};
    // only switch on comms needed for directions with a derivative
    for (int i = 0; i < 4; i++) {
      comm_dim[i] = comm_dim_partitioned(i);
      if (laplace3D == i) comm_dim[i] = 0;
    }

    if (in.SiteSubset() == QUDA_PARITY_SITE_SUBSET) {
      errorQuda("Single parity site smearing not supported");
    } else {
      ApplyStaggeredQSmear(out, in, *gauge, t0_local, is_time_slice, parity, laplace3D, dagger, comm_dim, profile);
    }
  }  
  

  DiracStaggeredPC::DiracStaggeredPC(const DiracParam &param)
    : DiracStaggered(param)
  {

  }

  DiracStaggeredPC::DiracStaggeredPC(const DiracStaggeredPC &dirac) 
    : DiracStaggered(dirac)
  {

  }

  DiracStaggeredPC::~DiracStaggeredPC()
  {

  }

  DiracStaggeredPC& DiracStaggeredPC::operator=(const DiracStaggeredPC &dirac)
  {
    if (&dirac != this) {
      DiracStaggered::operator=(dirac);
    }
 
    return *this;
  }

  // Unlike with clover, for ex, we don't need a custom Dslash or DslashXpay.
  // That's because the convention for preconditioned staggered is to
  // NOT divide out the factor of "2m", i.e., for the even system we invert
  // (4m^2 - D_eo D_oe), not (1 - (1/(4m^2)) D_eo D_oe).

  void DiracStaggeredPC::M(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) const
  {
    assertNoDD(out, in); // TODO: DD not supported yet
    auto tmp = getFieldTmp(out);

    QudaParity parity = QUDA_INVALID_PARITY;
    QudaParity other_parity = QUDA_INVALID_PARITY;
    if (matpcType == QUDA_MATPC_EVEN_EVEN) {
      parity = QUDA_EVEN_PARITY;
      other_parity = QUDA_ODD_PARITY;
    } else if (matpcType == QUDA_MATPC_ODD_ODD) {
      parity = QUDA_ODD_PARITY;
      other_parity = QUDA_EVEN_PARITY;
    } else {
      errorQuda("Invalid matpcType(%d) in function\n", matpcType);    
    }

    // Convention note: Dslash applies D_eo, DslashXpay applies 4m^2 - D_oe!
    // Note the minus sign convention in the Xpay version.
    // This applies equally for the e <-> o permutation.

    Dslash(tmp, in, other_parity);
    DslashXpay(out, tmp, parity, in, 4 * mass * mass);
  }

  void DiracStaggeredPC::MdagM(cvector_ref<ColorSpinorField> &, cvector_ref<const ColorSpinorField> &) const
  {
    errorQuda("MdagM is no longer defined for DiracStaggeredPC. Use M instead");
  }

  void DiracStaggeredPC::MLocal(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in) const
  {
    assertNoDD(out, in); // TODO: DD not supported yet
    checkParitySpinor(in, out);
    auto tmp = getFieldTmp(out);

    // the operator is Hermitian, so the dagger setting is ignored
    ApplyStaggeredLocal(tmp, in, *gauge, 0., in, other_parity, QUDA_DAG_NO, StaggeredLocalType::DIRICHLET, profile);
    localXpay(out, tmp, *gauge, 4 * mass * mass, in, this_parity, QUDA_DAG_NO, StaggeredLocalType::LOCAL_HALO, profile);
  }

  void DiracStaggeredPC::MdagMLocal(cvector_ref<ColorSpinorField> &, cvector_ref<const ColorSpinorField> &) const
  {
    errorQuda("MdagMLocal is not defined for DiracStaggeredPC. Use MLocal instead");
  }

  void DiracStaggeredPC::prepare(cvector_ref<ColorSpinorField> &sol, cvector_ref<ColorSpinorField> &src,
                                 cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b,
                                 const QudaSolutionType solType) const
  {
    if (solType == QUDA_MATPC_SOLUTION || solType == QUDA_MATPCDAG_MATPC_SOLUTION) {
      // we desire solution to preconditioned system
      create_alias(src, b);
      create_alias(sol, x);
      return;
    }

    create_alias(src, x(other_parity));
    create_alias(sol, x(this_parity));

    // we desire solution to full system.
    // With the convention given in DiracStaggered::M(),
    // the source is src = 2m b_e + D_eo b_o
    // But remember, DslashXpay actually applies
    // -D_eo. Flip the sign on 2m to compensate, and
    // then flip the overall sign.
    DslashXpay(src, b(other_parity), this_parity, b(this_parity), -2.0 * mass);
    blas::ax(-1.0, src);
  }

  void DiracStaggeredPC::reconstruct(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b,
                                     const QudaSolutionType solType) const
  {
    if (solType == QUDA_MATPC_SOLUTION || solType == QUDA_MATPCDAG_MATPC_SOLUTION) {
      return;
    }

    checkFullSpinor(x, b);

    // create full solution
    // With the convention given in DiracStaggered::M(),
    // the reconstruct is x_o = 1/(2m) (b_o + D_oe x_e)
    // But remember: DslashXpay actually applies -D_oe,
    // so just like above we need to flip the sign
    // on b_o. We then correct this by applying an additional
    // minus sign when we rescale by 2m.
    DslashXpay(x(other_parity), x(this_parity), other_parity, b(other_parity), -1.0);
    blas::ax(-0.5 / mass, x(other_parity));
  }

  void DiracStaggeredPC::createCoarseOp(GaugeField &Y, GaugeField &X, const Transfer &T, real_t, real_t mass, real_t,
                                        real_t, bool) const
  {
    if (T.getTransferType() == QUDA_TRANSFER_OPTIMIZED_KD || T.getTransferType() == QUDA_TRANSFER_OPTIMIZED_KD_DROP_LONG)
      errorQuda("The optimized Kahler-Dirac operator is not built through createCoarseOp");

    // Irrelevant for naive staggered operator
    constexpr bool allow_truncation = false;

    StaggeredCoarseOp(Y, X, T, *gauge, *gauge, *gauge, mass, allow_truncation, QUDA_STAGGEREDPC_DIRAC,
                      QUDA_MATPC_INVALID);
  }

} // namespace quda
