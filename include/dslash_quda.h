#pragma once

#include <quda_internal.h>
#include <color_spinor_field.h>
#include <gauge_field.h>
#include <clover_field.h>
#include <worker.h>
#include <domain_wall_helper.h>
#include <fast_intdiv.h>

namespace quda
{

  /**
     @brief Interior / exterior / fused halo region for coarse dslash.
     Shared by the host launch policy and the coarse kernels.
   */
  enum DslashType { DSLASH_INTERIOR, DSLASH_EXTERIOR, DSLASH_FULL };

  /**
     @brief Constants used by dslash and packing kernels
   */
  struct DslashConstant {
    int Vh;
    int_fastdiv X[QUDA_MAX_DIM];
    int Ls;

    int_fastdiv volume_4d;
    int_fastdiv volume_4d_cb;

    int_fastdiv face_X[4];
    int_fastdiv face_Y[4];
    int_fastdiv face_Z[4];
    int_fastdiv face_T[4];
    int_fastdiv face_XY[4];
    int_fastdiv face_XYZ[4];
    int_fastdiv face_XYZT[4];

    int ghostFaceCB[QUDA_MAX_DIM + 1];

    int X2X1;
    int X3X2X1;
    int X4X3X2X1;
    int X5X4X3X2X1;
  };

  /**
     @brief Helper function that sets which dimensions the packing
     kernel should be packing for.
     @param[in] dim_pack Array that specifies which dimenstions need
     to be packed.
  */
  void setPackComms(const int *dim_pack);

  bool getDslashLaunch();

  /**
     @brief Initialize dslash events and reset the dslash policy state
     (policy lists, P2P mask/force bookkeeping and policy string)
  */
  void createDslashEvents();
  void destroyDslashEvents();

  /**
     @brief Driver for applying the Wilson stencil

     out = D * in

     where D is the gauged Wilson linear operator.

     If kappa is non-zero, the operation is given by out = x + kappa * D in.
     This operator can be applied to both single parity
     (checker-boarded) fields, or to full fields.

     @param[out] out The output result field set
     @param[in] in The input field set
     @param[in] U The gauge field used for the operator
     @param[in] kappa Scale factor applied
     @param[in] x Vector field set we accumulate onto to
     @param[in] parity Destination parity
     @param[in] dagger Whether this is for the dagger operator
     @param[in] comm_override Override for which dimensions are partitioned
     @param[in] profile The TimeProfile used for profiling the dslash
  */
  void ApplyWilson(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in, const GaugeField &U,
                   real_t kappa, cvector_ref<const ColorSpinorField> &x, int parity, bool dagger,
                   const int *comm_override, TimeProfile &profile);

  /**
     @brief Driver for applying the Wilson stencil with distance preconditioning

     out = D' * in

     where D' is the gauged Wilson linear operator with distance preconditioning.

     If kappa is non-zero, the operation is given by out = x + kappa * D in.
     This operator can be applied to both single parity
     (checker-boarded) fields, or to full fields.

     @param[out] out The output result field set
     @param[in] in The input field set
     @param[in] U The gauge field used for the operator
     @param[in] kappa Scale factor applied
     @param[in] alpha0 Distance preconditioning parameter
     @param[in] t0 Distance preconditioning parameter
     @param[in] x Vector field set we accumulate onto to
     @param[in] parity Destination parity
     @param[in] dagger Whether this is for the dagger operator
     @param[in] comm_override Override for which dimensions are partitioned
     @param[in] profile The TimeProfile used for profiling the dslash
  */
  void ApplyWilsonDistance(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                           const GaugeField &U, real_t kappa, real_t alpha0, int t0,
                           cvector_ref<const ColorSpinorField> &x, int parity, bool dagger, const int *comm_override,
                           TimeProfile &profile);

  /**
     @brief Driver for applying the Wilson-clover stencil

     out = A * x + kappa * D * in

     where D is the gauged Wilson linear operator.

     This operator can be applied to both single parity
     (checker-boarded) fields, or to full fields.

     @param[out] out The output result field set
     @param[in] in Input field set that D is applied to
     @param[in] x Input field set that A is applied to
     @param[in] U The gauge field used for the operator
     @param[in] A The clover field used for the operator
     @param[in] kappa Scale factor applied
     @param[in] x Vector field we accumulate onto to
     @param[in] parity Destination parity
     @param[in] dagger Whether this is for the dagger operator
     @param[in] comm_override Override for which dimensions are partitioned
     @param[in] profile The TimeProfile used for profiling the dslash
  */
  void ApplyWilsonClover(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                         const GaugeField &U, const CloverField &A, real_t kappa, cvector_ref<const ColorSpinorField> &x,
                         int parity, bool dagger, const int *comm_override, TimeProfile &profile);

  /**
     @brief Driver for applying the Wilson-clover stencil with distance preconditioning

     out = A * x + kappa * D' * in

     where D' is the gauged Wilson linear operator with distance preconditioning.

     This operator can be applied to both single parity
     (checker-boarded) fields, or to full fields.

     @param[out] out The output result field set
     @param[in] in Input field set that D is applied to
     @param[in] U The gauge field used for the operator
     @param[in] A The clover field used for the operator
     @param[in] kappa Scale factor applied
     @param[in] alpha0 Distance preconditioning parameter
     @param[in] t0 Distance preconditioning parameter
     @param[in] x Vector field set we accumulate onto to
     @param[in] parity Destination parity
     @param[in] dagger Whether this is for the dagger operator
     @param[in] comm_override Override for which dimensions are partitioned
     @param[in] profile The TimeProfile used for profiling the dslash
  */
  void ApplyWilsonCloverDistance(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                 const GaugeField &U, const CloverField &A, real_t kappa, real_t alpha0, int t0,
                                 cvector_ref<const ColorSpinorField> &x, int parity, bool dagger,
                                 const int *comm_override, TimeProfile &profile);

  /**
       @brief Driver for applying the Wilson-clover stencil

       out = A * x + kappa * D * in

       where D is the gauged Wilson linear operator.

       This operator can be applied to both single parity
       (checker-boarded) fields, or to full fields.

       @param[out] out The output result field set
       @param[in] in Input field set that D is applied to
       @param[in] x Input field set that A is applied to
       @param[in] U The gauge field used for the operator
       @param[in] A The clover field used for the operator
       @param[in] kappa Scale factor applied
       @param[in] mu Twist factor
       @param[in] x Vector field set we accumulate onto to
       @param[in] parity Destination parity
       @param[in] dagger Whether this is for the dagger operator
       @param[in] comm_override Override for which dimensions are partitioned
       @param[in] profile The TimeProfile used for profiling the dslash
    */
  void ApplyWilsonCloverHasenbuschTwist(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                        const GaugeField &U, const CloverField &A, real_t kappa, real_t mu,
                                        cvector_ref<const ColorSpinorField> &x, int parity, bool dagger,
                                        const int *comm_override, TimeProfile &profile);

  /**
     @brief Driver for applying the preconditioned Wilson-clover stencil

     out = A^{-1} * D * in + x

     where D is the gauged Wilson linear operator and A is the clover
     field.  This operator can (at present) be applied to only single
     parity (checker-boarded) fields.  When the dagger operator is
     requested, we do not transpose the order of operations, e.g.

     out = A^{-\dagger} D^\dagger  (no xpay term)

     Although not a conjugate transpose of the regular operator, this
     variant is used to enable kernel fusion between the application
     of D and the subsequent application of A, e.g., in the symmetric
     dagger operator we need to apply

     M = (1 - kappa^2 D^{\dagger} A^{-1} D^{\dagger} A^{-1} )

     and since cannot fuse D^{\dagger} A^{-\dagger}, we instead fused
     A^{-\dagger} D^{\dagger}.

     If kappa is non-zero, the operation is given by out = x + kappa * A^{-1} D in.
     This operator can (at present) be applied to only single parity
     (checker-boarded) fields.

     @param[out] out The output result field set
     @param[in] in The input field set
     @param[in] U The gauge field used for the operator
     @param[in] A The clover field used for the operator
     @param[in] kappa Scale factor applied
     @param[in] x Vector field set we accumulate onto to
     @param[in] parity Destination parity
     @param[in] dagger Whether this is for the dagger operator
     @param[in] comm_override Override for which dimensions are partitioned
     @param[in] profile The TimeProfile used for profiling the dslash
  */
  void ApplyWilsonCloverPreconditioned(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                       const GaugeField &U, const CloverField &A, real_t kappa,
                                       cvector_ref<const ColorSpinorField> &x, int parity, bool dagger,
                                       const int *comm_override, TimeProfile &profile);

  /**
     @brief Driver for applying the Wilson-clover with twist for Hasenbusch

     out = (1 +/- ig5 b A) * x + kappa * A^{-1}D * in

     where D is the gauged Wilson linear operator.

     This operator can be applied to both single parity
     (checker-boarded) fields, or to full fields.

     @param[out] out The output result field set
     @param[in] in Input field that D is applied to
     @param[in] x Input field that A is applied to
     @param[in] U The gauge field used for the operator
     @param[in] A The clover field used for the operator
     @param[in] kappa Scale factor applied
     @param[in] b Twist factor applied
     @param[in] x Vector field we accumulate onto to
     @param[in] parity Destination parity
     @param[in] dagger Whether this is for the dagger operator
     @param[in] comm_override Override for which dimensions are partitioned
     @param[in] profile The TimeProfile used for profiling the dslash
  */
  void ApplyWilsonCloverHasenbuschTwistPCClovInv(cvector_ref<ColorSpinorField> &out,
                                                 cvector_ref<const ColorSpinorField> &in, const GaugeField &U,
                                                 const CloverField &A, real_t kappa, real_t mu,
                                                 cvector_ref<const ColorSpinorField> &x, int parity, bool dagger,
                                                 const int *comm_override, TimeProfile &profile);

  /**
     @brief Driver for applying the Wilson-clover stencil with thist for Hasenbusch

     out = (1 +/- ig5 b A) * x + kappa * D * in

     where D is the gauged Wilson linear operator.

     This operator can be applied to both single parity
     (checker-boarded) fields, or to full fields.

     @param[out] out The output result field set
     @param[in] in Input field that D is applied to
     @param[in] x Input field that A is applied to
     @param[in] U The gauge field used for the operator
     @param[in] A The clover field used for the operator
     @param[in] kappa Scale factor applied
     @param[in] b Twist factor applied
     @param[in] x Vector field we accumulate onto to
     @param[in] parity Destination parity
     @param[in] dagger Whether this is for the dagger operator
     @param[in] comm_override Override for which dimensions are partitioned
     @param[in] profile The TimeProfile used for profiling the dslash
  */
  void ApplyWilsonCloverHasenbuschTwistPCNoClovInv(cvector_ref<ColorSpinorField> &out,
                                                   cvector_ref<const ColorSpinorField> &in, const GaugeField &U,
                                                   const CloverField &A, real_t kappa, real_t mu,
                                                   cvector_ref<const ColorSpinorField> &x, int parity, bool dagger,
                                                   const int *comm_override, TimeProfile &profile);

  /**
     @brief Driver for applying the preconditioned Wilson-clover stencil with distance preconditioning

     out = A^{-1} * D' * in + x

     where D' is the gauged Wilson linear operator with distance preconditioning and A is the clover
     field.  This operator can (at present) be applied to only single
     parity (checker-boarded) fields.  When the dagger operator is
     requested, we do not transpose the order of operations, e.g.

     out = A^{-\dagger} D^{\prime\dagger}  (no xpay term)

     Although not a conjugate transpose of the regular operator, this
     variant is used to enable kernel fusion between the application
     of D and the subsequent application of A, e.g., in the symmetric
     dagger operator we need to apply

     M = (1 - kappa^2 D^{\prime\dagger} A^{-1} D^{\prime\dagger} A^{-1} )

     and since cannot fuse D^{\prime\dagger} A^{-\dagger}, we instead fused
     A^{-\dagger} D^{\prime\dagger}.

     If kappa is non-zero, the operation is given by out = x + kappa * A^{-1} D' in.
     This operator can (at present) be applied to only single parity
     (checker-boarded) fields.

     @param[out] out The output result field set
     @param[in] in The input field set
     @param[in] U The gauge field used for the operator
     @param[in] A The clover field used for the operator
     @param[in] kappa Scale factor applied
     @param[in] alpha0 Distance preconditioning parameter
     @param[in] t0 Distance preconditioning parameter
     @param[in] x Vector field set we accumulate onto to
     @param[in] parity Destination parity
     @param[in] dagger Whether this is for the dagger operator
     @param[in] comm_override Override for which dimensions are partitioned
     @param[in] profile The TimeProfile used for profiling the dslash
  */
  void ApplyWilsonCloverPreconditionedDistance(cvector_ref<ColorSpinorField> &out,
                                               cvector_ref<const ColorSpinorField> &in, const GaugeField &U,
                                               const CloverField &A, real_t kappa, real_t alpha0, int t0,
                                               cvector_ref<const ColorSpinorField> &x, int parity, bool dagger,
                                               const int *comm_override, TimeProfile &profile);

  /**
     @brief Driver for applying the twisted-mass stencil

     out = a * D * in + (1 + i*b*gamma_5) * x

     where D is the gauged Wilson linear operator.

     This operator can be applied to both single parity
     (checker-boarded) fields, or to full fields.

     @param[out] out The output result field set
     @param[in] in The input field set
     @param[in] U The gauge field used for the operator
     @param[in] a Scale factor applied to Wilson term (typically -kappa)
     @param[in] b Twist factor applied (typically 2*mu*kappa)
     @param[in] x Vector field we accumulate onto to
     @param[in] parity Destination parity
     @param[in] dagger Whether this is for the dagger operator
     @param[in] comm_override Override for which dimensions are partitioned
     @param[in] profile The TimeProfile used for profiling the dslash
  */
  void ApplyTwistedMass(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                        const GaugeField &U, real_t a, real_t b, cvector_ref<const ColorSpinorField> &x, int parity,
                        bool dagger, const int *comm_override, TimeProfile &profile);

  /**
     @brief Driver for applying the preconditioned twisted-mass stencil

     out = a*(1 + i*b*gamma_5) * D * in + x

     where D is the gauged Wilson linear operator.  This operator can
     (at present) be applied to only single parity (checker-boarded)
     fields.  For the dagger operator, we generally apply the
     conjugate transpose operator

     out = x + D^\dagger A^{-\dagger}

     with the additional asymmetric special case, where we apply do not
     transpose the order of operations

     out = A^{-\dagger} D^\dagger  (no xpay term)

     This variant is required when have the asymmetric preconditioned
     operator and require the preconditioned twist term to remain in
     between the applications of D.  This would be combined with a
     subsequent non-preconditioned dagger operator, A*x - kappa^2 D, to
     form the full operator.

     @param[out] out The output result field set
     @param[in] in The input field set
     @param[in] U The gauge field used for the operator
     @param[in] a Scale factor applied to Wilson term ( typically kappa^2 / (1 + b*b) )
     @param[in] b Twist factor applied (typically -2*kappa*mu)
     @param[in] xpay Whether to do xpay or not
     @param[in] x Vector field we accumulate onto to when xpay is true
     @param[in] parity Destination parity
     @param[in] dagger Whether this is for the dagger operator
     @param[in] asymmetric Whether this is for the asymmetric preconditioned dagger operator (a*(1 - i*b*gamma_5) * D^dagger * in)
     @param[in] comm_override Override for which dimensions are partitioned
     @param[in] profile The TimeProfile used for profiling the dslash
  */
  void ApplyTwistedMassPreconditioned(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                      const GaugeField &U, real_t a, real_t b, bool xpay,
                                      cvector_ref<const ColorSpinorField> &x, int parity, bool dagger, bool asymmetric,
                                      const int *comm_override, TimeProfile &profile);

  /**
     @brief Driver for applying the non-degenerate twisted-mass
     stencil

     out = a * D * in + (1 + i*b*gamma_5*tau_3 + c*tau_1) * x

     where D is the gauged Wilson linear operator.  The quark fields
     out, in and x are five dimensional, with the fifth dimension
     corresponding to the flavor dimension.  The convention is that
     the first 4-d slice (s=0) corresponds to the positive twist and
     the second slice (s=1) corresponds to the negative twist.

     This operator can be applied to both single parity
     (4d checker-boarded) fields, or to full fields.

     @param[out] out The output result field set
     @param[in] in The input field set
     @param[in] U The gauge field used for the operator
     @param[in] a Scale factor applied to Wilson term (typically -kappa)
     @param[in] b Chiral twist factor applied (typically 2*mu*kappa)
     @param[in] c Flavor twist factor applied (typically -2*epsilon*kappa)
     @param[in] x Vector field we accumulate onto to
     @param[in] parity Destination parity
     @param[in] dagger Whether this is for the dagger operator
     @param[in] comm_override Override for which dimensions are partitioned
     @param[in] profile The TimeProfile used for profiling the dslash
  */
  void ApplyNdegTwistedMass(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                            const GaugeField &U, real_t a, real_t b, real_t c, cvector_ref<const ColorSpinorField> &x,
                            int parity, bool dagger, const int *comm_override, TimeProfile &profile);

  /**
     @brief Driver for applying the preconditioned non-degenerate
     twisted-mass stencil

     out = a * (1 + i*b*gamma_5*tau_3 + c*tau_1) * D * in + x

     where D is the gauged Wilson linear operator.  The quark fields
     out, in and x are five dimensional, with the fifth dimension
     corresponding to the flavor dimension.  The convention is that
     the first 4-d slice (s=0) corresponds to the positive twist and
     the second slice (s=1) corresponds to the negative twist.

     This operator can (at present) be applied to only single parity
     (checker-boarded) fields.

     For the dagger operator, we generally apply the
     conjugate transpose operator

     out = x + D^\dagger A^{-\dagger}

     with the additional asymmetric special case, where we apply do not
     transpose the order of operations

     out = A^{-\dagger} D^\dagger  (no xpay term)

     This variant is required when have the asymmetric preconditioned
     operator and require the preconditioned twist term to remain in
     between the applications of D.  This would be combined with a
     subsequent non-preconditioned dagger operator, A*x - kappa^2 D, to
     form the full operator.

     @param[out] out The output result field set
     @param[in] in The input field set
     @param[in] U The gauge field used for the operator
     @param[in] a Scale factor applied to Wilson term (typically -kappa^2/(1 + b*b -c*c) )
     @param[in] b Chiral twist factor applied (typically -2*mu*kappa)
     @param[in] c Flavor twist factor applied (typically 2*epsilon*kappa)
     @param[in] xpay Whether to do xpay or not
     @param[in] x Vector field we accumulate onto to
     @param[in] parity Destination parity
     @param[in] dagger Whether this is for the dagger operator
     @param[in] asymmetric Whether this is for the asymmetric preconditioned dagger operator (a*(1 - i*b*gamma_5*tau3 +
     c*tau1) * D^dagger * in)
     @param[in] comm_override Override for which dimensions are partitioned
     @param[in] profile The TimeProfile used for profiling the dslash
  */
  void ApplyNdegTwistedMassPreconditioned(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                          const GaugeField &U, real_t a, real_t b, real_t c, bool xpay,
                                          cvector_ref<const ColorSpinorField> &x, int parity, bool dagger,
                                          bool asymmetric, const int *comm_override, TimeProfile &profile);

  /**
       @brief Driver for applying the twisted-clover stencil

       out = a * D * in + (C + i*b*gamma_5) * x

       where D is the gauged Wilson linear operator, and C is the clover
       field.

       This operator can be applied to both single parity
       (4d checker-boarded) fields, or to full fields.

       @param[out] out The output result field set
       @param[in] in The input field set
       @param[in] U The gauge field used for the operator
       @param[in] C The clover field used for the operator
       @param[in] a Scale factor applied to Wilson term (typically -kappa)
       @param[in] b Chiral twist factor applied (typically 2*mu*kappa)
       @param[in] x Vector field we accumulate onto to
       @param[in] parity Destination parity
       @param[in] dagger Whether this is for the dagger operator
       @param[in] comm_override Override for which dimensions are partitioned
       @param[in] profile The TimeProfile used for profiling the dslash
    */
  void ApplyTwistedClover(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                          const GaugeField &U, const CloverField &C, real_t a, real_t b,
                          cvector_ref<const ColorSpinorField> &x, int parity, bool dagger, const int *comm_override,
                          TimeProfile &profile);

  /**
     @brief Driver for applying the preconditioned twisted-clover stencil

     out = a * (C + i*b*gamma_5)^{-1} * D * in + x
         = a * (C - i*b*gamma_5)/(C^2 + b^2) * D * in + x
         = A^{-1} * D * in + x

     where D is the gauged Wilson linear operator and C is the clover
     field.  This operator can (at present) be applied to only single
     parity (checker-boarded) fields.  When the dagger operator is
     requested, we do not transpose the order of operations, e.g.

     out = A^{-\dagger} D^\dagger  (no xpay term)

     Although not a conjugate transpose of the regular operator, this
     variant is used to enable kernel fusion between the application
     of D and the subsequent application of A, e.g., in the symmetric
     dagger operator we need to apply

     M = (1 - kappa^2 D^{\dagger} A^{-\dagger} D{^\dagger} A^{-\dagger} )

     and since cannot fuse D{^\dagger} A^{-\dagger}, we instead fused
     A^{-\dagger} D{^\dagger}.

     @param[out] out The output result field set
     @param[in] in The input field set
     @param[in] U The gauge field used for the operator
     @param[in] C The clover field used for the operator
     @param[in] a Scale factor applied to Wilson term ( typically 1 / (1 + b*b) or kappa^2 / (1 + b*b) )
     @param[in] b Twist factor applied (typically -2*kappa*mu)
     @param[in] xpay Whether to do xpay or not
     @param[in] x Vector field we accumulate onto to when xpay is true
     @param[in] parity Destination parity
     @param[in] dagger Whether this is for the dagger operator
     @param[in] comm_override Override for which dimensions are partitioned
     @param[in] profile The TimeProfile used for profiling the dslash
  */
  void ApplyTwistedCloverPreconditioned(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                        const GaugeField &U, const CloverField &C, real_t a, real_t b, bool xpay,
                                        cvector_ref<const ColorSpinorField> &x, int parity, bool dagger,
                                        const int *comm_override, TimeProfile &profile);

  /**
     @brief Driver for applying the non-degenerate twisted-clover
     stencil

     out = a * D * in + (C + i*b*gamma_5*tau_3 + c*tau_1) * x

     where D is the gauged Wilson linear operator. The quark fields
     out, in and x are five dimensional, with the fifth dimension
     corresponding to the flavor dimension.  The convention is that
     the first 4-d slice (s=0) corresponds to the positive twist and
     the second slice (s=1) corresponds to the negative twist.

     This operator can be applied to both single parity
     (4d checker-boarded) fields, or to full fields.

     @param[out] out The output result field set
     @param[in] in The input field set
     @param[in] U The gauge field used for the operator
     @param[in] C The clover field used for the operator
     @param[in] a Scale factor applied to Wilson term (typically -kappa)
     @param[in] b Chiral twist factor applied (typically 2*mu*kappa)
     @param[in] c Flavor twist factor applied (typically -2*epsilon*kappa)
     @param[in] x Vector field we accumulate onto to
     @param[in] parity Destination parity
     @param[in] dagger Whether this is for the dagger operator
     @param[in] comm_override Override for which dimensions are partitioned
     @param[in] profile The TimeProfile used for profiling the dslash
  */
  void ApplyNdegTwistedClover(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                              const GaugeField &U, const CloverField &C, real_t a, real_t b, real_t c,
                              cvector_ref<const ColorSpinorField> &x, int parity, bool dagger, const int *comm_override,
                              TimeProfile &profile);

  /**
     @brief Driver for applying the non-degenerate preconditioned twisted-clover stencil

     out = a * (C + i*b*gamma_5*tau_3 - c*tau_1)^{-1} * D * in + x
         = a * (C - i*b*gamma_5*tau_3 + c*tau_1)/(C^2 + b^2 - c^2) * D * in + x
         = A^{-1} * D * in + x

     where D is the gauged Wilson linear operator and C is the clover
     field.  This operator can (at present) be applied to only single
     parity (checker-boarded) fields.  When the dagger operator is
     requested, we do not transpose the order of operations, e.g.

     out = A^{-\dagger} D^\dagger  (no xpay term)

     Although not a conjugate transpose of the regular operator, this
     variant is used to enable kernel fusion between the application
     of D and the subsequent application of A, e.g., in the symmetric
     dagger operator we need to apply

     M = (1 - kappa^2 D^{\dagger} A^{-\dagger} D{^\dagger} A^{-\dagger} )

     and since cannot fuse D{^\dagger} A^{-\dagger}, we instead fused
     A^{-\dagger} D{^\dagger}.

     @param[out] out The output result field set
     @param[in] in The input field set
     @param[in] U The gauge field used for the operator
     @param[in] C The clover field used for the operator
     @param[in] a Scale factor applied to Wilson term ( typically 1.0)
     @param[in] b chiral twist factor applied (typically -2*kappa*mu)
     @param[in] c flavor twist factor applied (typically 2*kappa*epsilon)
     @param[in] xpay Whether to do xpay or not
     @param[in] x Vector field we accumulate onto to when xpay is true
     @param[in] parity Destination parity
     @param[in] dagger Whether this is for the dagger operator
     @param[in] comm_override Override for which dimensions are partitioned
     @param[in] profile The TimeProfile used for profiling the dslash
  */
  void ApplyNdegTwistedCloverPreconditioned(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                            const GaugeField &U, const CloverField &C, real_t a, real_t b, real_t c,
                                            bool xpay, cvector_ref<const ColorSpinorField> &x, int parity, bool dagger,
                                            const int *comm_override, TimeProfile &profile);

  /**
     @brief Driver for applying the Domain-wall 5-d stencil to a
     5-d vector with 5-d preconditioned data order

     out = D_5 * in

     where D_5 is the 5-d wilson linear operator with fifth dimension
     boundary condition set by the fermion mass.

     If a is non-zero, the operation is given by out = x + a * D_5 in.
     This operator can be applied to both single parity
     (checker-boarded) fields, or to full fields.

     @param[out] out The output result field set
     @param[in] in The input field set
     @param[in] U The gauge field used for the operator
     @param[in] a Scale factor applied (typically -kappa_5)
     @param[in] m_f Fermion mass parameter
     @param[in] x Vector field set we accumulate onto to
     @param[in] parity Destination parity
     @param[in] dagger Whether this is for the dagger operator
     @param[in] comm_override Override for which dimensions are partitioned
     @param[in] profile The TimeProfile used for profiling the dslash
  */
  void ApplyDomainWall5D(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                         const GaugeField &U, real_t a, real_t m_f, cvector_ref<const ColorSpinorField> &x, int parity,
                         bool dagger, const int *comm_override, TimeProfile &profile);

  /**
     @brief Driver for applying the batched Wilson 4-d stencil to a
     5-d vector with 4-d preconditioned data order

     out = D * in

     where D is the gauged Wilson linear operator.

     If a is non-zero, the operation is given by out = x + a * D in.
     This operator can be applied to both single parity
     (checker-boarded) fields, or to full fields.

     @param[out] out The output result field set
     @param[in] in The input field set
     @param[in] U The gauge field used for the operator
     @param[in] a Scale factor applied
     @param[in] m_5 Wilson mass shift
     @param[in] b_5 Mobius coefficient array (length Ls)
     @param[in] c_5 Mobius coefficient array (length Ls)
     @param[in] x Vector field set we accumulate onto to
     @param[in] parity Destination parity
     @param[in] dagger Whether this is for the dagger operator
     @param[in] comm_override Override for which dimensions are partitioned
     @param[in] profile The TimeProfile used for profiling the dslash
  */

  void ApplyDomainWall4D(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                         const GaugeField &U, real_t a, real_t m_5, const complex_t *b_5, const complex_t *c_5,
                         cvector_ref<const ColorSpinorField> &x, int parity, bool dagger, const int *comm_override,
                         TimeProfile &profile);

  void ApplyDomainWall4DM5inv(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                              const GaugeField &U, real_t a, real_t m_5, const complex_t *b_5, const complex_t *c_5,
                              cvector_ref<const ColorSpinorField> &x, cvector_ref<ColorSpinorField> &y, int parity,
                              bool dagger, const int *comm_override, real_t m_f, TimeProfile &profile);

  void ApplyDomainWall4DM5pre(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                              const GaugeField &U, real_t a, real_t m_5, const complex_t *b_5, const complex_t *c_5,
                              cvector_ref<const ColorSpinorField> &x, cvector_ref<ColorSpinorField> &y, int parity,
                              bool dagger, const int *comm_override, real_t m_f, TimeProfile &profile);

  void ApplyDomainWall4DM5invM5pre(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                   const GaugeField &U, real_t a, real_t m_5, const complex_t *b_5, const complex_t *c_5,
                                   cvector_ref<const ColorSpinorField> &x, cvector_ref<ColorSpinorField> &y, int parity,
                                   bool dagger, const int *comm_override, real_t m_f, TimeProfile &profile);

  void ApplyDomainWall4DM5preM5inv(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                   const GaugeField &U, real_t a, real_t m_5, const complex_t *b_5, const complex_t *c_5,
                                   cvector_ref<const ColorSpinorField> &x, cvector_ref<ColorSpinorField> &y, int parity,
                                   bool dagger, const int *comm_override, real_t m_f, TimeProfile &profile);

  void ApplyDomainWall4DM5invM5inv(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                   const GaugeField &U, real_t a, real_t m_5, const complex_t *b_5, const complex_t *c_5,
                                   cvector_ref<const ColorSpinorField> &x, cvector_ref<ColorSpinorField> &y, int parity,
                                   bool dagger, const int *comm_override, real_t m_f, TimeProfile &profile);

  void ApplyDomainWall4DM5mob(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                              const GaugeField &U, real_t a, real_t m_5, const complex_t *b_5, const complex_t *c_5,
                              cvector_ref<const ColorSpinorField> &x, cvector_ref<ColorSpinorField> &y, int parity,
                              bool dagger, const int *comm_override, real_t m_f, TimeProfile &profile);

  void ApplyDomainWall4DM5preM5mob(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                   const GaugeField &U, real_t a, real_t m_5, const complex_t *b_5, const complex_t *c_5,
                                   cvector_ref<const ColorSpinorField> &x, cvector_ref<ColorSpinorField> &y, int parity,
                                   bool dagger, const int *comm_override, real_t m_f, TimeProfile &profile);
  /**
     @brief Apply either the domain-wall / mobius Dslash5 operator or
     the M5 inverse operator.  In the current implementation, it is
     expected that the color-spinor fields are 4-d preconditioned.
     @param[out] out Result color-spinor field set
     @param[in] in Input color-spinor field set
     @param[in] x Auxilary input color-spinor field set
     @param[in] m_f Fermion mass parameter
     @param[in] m_5 Wilson mass shift
     @param[in] b_5 Mobius coefficient array (length Ls)
     @param[in] c_5 Mobius coefficient array (length Ls)
     @param[in] a Scale factor use in xpay operator
     @param[in] dagger Whether this is for the dagger operator
     @param[in] type Type of dslash we are applying
  */
  void ApplyDslash5(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                    cvector_ref<const ColorSpinorField> &x, real_t m_f, real_t m_5, const complex_t *b_5,
                    const complex_t *c_5, real_t a, bool dagger, Dslash5Type type);

  // The EOFA stuff
  namespace mobius_eofa
  {
    void apply_dslash5(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                       cvector_ref<const ColorSpinorField> &x, real_t m_f, real_t m_5, const complex_t *b_5,
                       const complex_t *c_5, real_t a, int eofa_pm, real_t inv, real_t kappa, const real_t *eofa_u,
                       const real_t *eofa_x, const real_t *eofa_y, real_t sherman_morrison, bool dagger,
                       Dslash5Type type);
  }

  /**
     @brief Driver for applying the Laplace stencil

     out = - kappa * A * in

     where A is the gauge laplace linear operator.

     If x is defined, the operation is given by out = x - kappa * A in.
     This operator can be applied to both single parity
     (checker-boarded) fields, or to full fields.

     @param[out] out The output result field set
     @param[in] in The input field set
     @param[in] U The gauge field used for the gauge Laplace
     @param[in] dir Direction of the derivative 0,1,2,3 to omit (-1 is full 4D)
     @param[in] a Scale factor applied to derivative
     @param[in] b Scale factor applied to aux field
     @param[in] x Vector field we accumulate onto to
     @param[in] parity Destination parity
     @param[in] comm_override Override for which dimensions are partitioned
     @param[in] profile The TimeProfile used for profiling the dslash
  */
  void ApplyLaplace(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in, const GaugeField &U,
                    int dir, real_t a, real_t b, cvector_ref<const ColorSpinorField> &x, int parity,
                    const int *comm_override, TimeProfile &profile);

  /**
     @brief Driver for applying the covariant derivative

     out = U * in

     where U is the gauge field in a particular direction.

     This operator can be applied to both single parity
     (checker-boarded) fields, or to full fields.

     @param[out] out The output result field set
     @param[in] in The input field set
     @param[in] U The gauge field used for the covariant derivative
     @param[in] mu Direction of the derivative. For mu > 3 it goes backwards
     @param[in] parity Destination parity
     @param[in] dagger Whether this is for the dagger operator
     @param[in] comm_override Override for which dimensions are partitioned
     @param[in] profile The TimeProfile used for profiling the dslash
  */
  void ApplyCovDev(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in, const GaugeField &U,
                   int mu, int parity, bool dagger, const int *comm_override, TimeProfile &profile);

  /**
     @brief Apply clover-matrix field to a color-spinor field
     @param[out] out Result color-spinor field
     @param[in] in Input color-spinor field
     @param[in] clover Clover-matrix field
     @param[in] inverse Whether we are applying the inverse or not
     @param[in] Field parity (if color-spinor field is single parity)
  */
  void ApplyClover(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                   const CloverField &clover, bool inverse, int parity);

  /**
     @brief Apply the staggered dslash operator to a color-spinor field.
     @param[out] out Result color-spinor field
     @param[in] in Input color-spinor field
     @param[in] U Gauge-Link (1-link or fat-link)
     @param[in] a xpay parameter (set to 0.0 for non-xpay version)
     @param[in] x Vector field we accumulate onto to
     @param[in] parity parity parameter
     @param[in] dagger Whether we are applying the dagger or not
     @param[in] improved whether to apply the standard-staggered (false) or asqtad (true) operator
  */
  void ApplyStaggered(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in, const GaugeField &U,
                      real_t a, cvector_ref<const ColorSpinorField> &x, int parity, bool dagger,
                      const int *comm_override, TimeProfile &profile);

  /**
     @brief Apply the improved staggered dslash operator to a color-spinor field.
     @param[out] out Result color-spinor field
     @param[in] in Input color-spinor field
     @param[in] U Gauge-Link (1-link or fat-link)
     @param[in] L Long-Links for asqtad
     @param[in] a xpay parameter (set to 0.0 for non-xpay version)
     @param[in] x Vector field we accumulate onto to
     @param[in] parity parity parameter
     @param[in] dagger Whether we are applying the dagger or not
     @param[in] improved whether to apply the standard-staggered (false) or asqtad (true) operator
  */
  void ApplyImprovedStaggered(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                              const GaugeField &U, const GaugeField &L, real_t a, cvector_ref<const ColorSpinorField> &x,
                              int parity, bool dagger, const int *comm_override, TimeProfile &profile);

  /**
     @brief How a staggered dslash treats hops that leave the rank:
     NONE exchanges the halo as usual, DIRICHLET drops these hops,
     and LOCAL_HALO replaces the received halo with D applied to the
     local sites of x, so that out-and-back paths are included.  The
     LOCAL_HALO halo always uses the undaggered D, since the sign
     flip of the dagger setting is used to catch zero xpay.
  */
  enum class StaggeredLocalType { NONE, DIRICHLET, LOCAL_HALO };

  /**
     @brief Apply the staggered dslash operator to a color-spinor
     field with zero Dirichlet boundaries on each rank.
     @param[out] out Result color-spinor field
     @param[in] in Input color-spinor field
     @param[in] U Gauge-Link (1-link or fat-link)
     @param[in] a xpay parameter (set to 0.0 for non-xpay version)
     @param[in] x Vector field we accumulate onto to, and from which the local halo is built
     @param[in] parity parity parameter
     @param[in] dagger Whether we are applying the dagger or not
     @param[in] local Whether to build the halo from x (LOCAL_HALO) or drop it (DIRICHLET)
     @param[in] profile Timer used to profile operator application
  */
  void ApplyStaggeredLocal(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                           const GaugeField &U, real_t a, cvector_ref<const ColorSpinorField> &x, int parity,
                           bool dagger, StaggeredLocalType local, TimeProfile &profile);

  /**
     @brief Apply the improved staggered dslash operator to a
     color-spinor field with zero Dirichlet boundaries on each rank.
     @param[out] out Result color-spinor field
     @param[in] in Input color-spinor field
     @param[in] U Gauge-Link (1-link or fat-link)
     @param[in] L Long-Links for asqtad
     @param[in] a xpay parameter (set to 0.0 for non-xpay version)
     @param[in] x Vector field we accumulate onto to, and from which the local halo is built
     @param[in] parity parity parameter
     @param[in] dagger Whether we are applying the dagger or not
     @param[in] local Whether to build the halo from x (LOCAL_HALO) or drop it (DIRICHLET)
     @param[in] profile Timer used to profile operator application
  */
  void ApplyImprovedStaggeredLocal(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                   const GaugeField &U, const GaugeField &L, real_t a,
                                   cvector_ref<const ColorSpinorField> &x, int parity, bool dagger,
                                   StaggeredLocalType local, TimeProfile &profile);

  /**
     @brief Apply the 2-link staggered operator to a color-spinor field.
     @param[out] out Result color-spinor field set
     @param[in] in Input color-spinor field set
     @param[in] U the 2-link field
     @param[in] t0 time-slice index
     @param[in] compute_time_slice whether we apply the operator to a single time-slice
     @param[in] parity parity parameter
     @param[in] dir Direction of the derivative 0,1,2,3 to omit (-1 is full 4D)
     @param[in] dagger (not used)
     @param[in] comm_override Overrides for communication directions
     @param[in] profile Timer used to profile operator application
  */
  void ApplyStaggeredQSmear(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                            const GaugeField &U, int t0, bool compute_time_slice, int parity, int dir, bool dagger,
                            const int *comm_override, TimeProfile &profile);

  /**
     @brief Apply the (improved) staggered Kahler-Dirac inverse block to a color-spinor field.
     @param[out] out Result color-spinor field set
     @param[in] in Input color-spinor field set
     @param[in] Xinv Kahler-Dirac inverse field
     @param[in] dagger Whether we are applying the dagger or not
  */
  void ApplyStaggeredKahlerDiracInverse(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                                        const GaugeField &Xinv, bool dagger);

  /**
     @brief Apply the twisted-mass gamma operator to a color-spinor field.
     @param[out] out Result color-spinor field set
     @param[in] in Input color-spinor field set
     @param[in] d Which gamma matrix we are applying (C counting, so gamma_5 has d=4)
     @param[in] kappa kappa parameter
     @param[in] mu mu parameter
     @param[in] epsilon epsilon parameter
     @param[in] dagger Whether we are applying the dagger or not
     @param[in] twist The type of kernel we are doing
  */
  void ApplyTwistGamma(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in, int d, real_t kappa,
                       real_t mu, real_t epsilon, int dagger, QudaTwistGamma5Type type);

  /**
     @brief Apply twisted clover-matrix field to a color-spinor field
     @param[out] out Result color-spinor field
     @param[in] in Input color-spinor field
     @param[in] clover Clover-matrix field
     @param[in] kappa kappa parameter
     @param[in] mu mu parameter
     @param[in] epsilon epsilon parameter
     @param[in] Field parity (if color-spinor field is single parity)
     @param[in] dagger Whether we are applying the dagger or not
     @param[in] twist The type of kernel we are doing
       if (twist == QUDA_TWIST_GAMMA5_DIRECT) apply (Clover + i*a*gamma_5) to the input spinor
       else if (twist == QUDA_TWIST_GAMMA5_INVERSE) apply (Clover + i*a*gamma_5)/(Clover^2 + a^2) to the input spinor
  */
  void ApplyTwistClover(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in,
                        const CloverField &clover, real_t kappa, real_t mu, real_t epsilon, int parity, int dagger,
                        QudaTwistGamma5Type twist);

  /**
     @brief Dslash face packing routine
     @param[out] ghost_buf Array of packed halos, order is [2*dim+dir]
     @param[in] halo ColorSpinorField container for the resulting ghost
     @param[in] field Set of ColorSpinorFields to be packed
     @param[in] location Locations where the packed fields are (Device, Host and/or Remote)
     @param[in] nFace Depth of halo
     @param[in] dagger Whether this is for the dagger operator
     @param[in] parity Field parity
     @param[in] spin_project Whether to spin_project when packing
     @param[in] a Twisted mass scale factor (for preconditioned twisted-mass dagger operator)
     @param[in] b Twisted mass chiral twist factor (for preconditioned twisted-mass dagger operator)
     @param[in] c Twisted mass flavor twist factor (for preconditioned non degenerate twisted-mass dagger operator)
     @param[in] stream Which stream are we executing in
  */
  void PackGhost(void *ghost[2 * QUDA_MAX_DIM], const ColorSpinorField &halo, cvector_ref<const ColorSpinorField> &in,
                 MemoryLocation location, int nFace, bool dagger, int parity, bool spin_project, real_t a, real_t b,
                 real_t c, int shmem, const qudaStream_t &stream);

  /**
     @brief Applies a gamma5 matrix to a spinor (wrapper to ApplyGamma)
     @param[out] out Output field
     @param[in] in Input field
  */
  void gamma5(ColorSpinorField &out, const ColorSpinorField &in);

  /**
     @brief Applies a (1 \pm gamma5)/2 projection matrix to a spinor
     @param[out] out Output field
     @param[in] in Input field
     @param[in] proj Sign of \pm projection
  */
  void ApplyChiralProj(ColorSpinorField &out, const ColorSpinorField &in, const int proj);

  /**
     @brief Constructs the mid-point 4D propagator from a 5D domain wall propagator
     @param[out] out Output field
     @param[in] in Input field
  */
  void make4DMidPointProp(ColorSpinorField &out, ColorSpinorField &in);

  /**
     @brief Constructs the chiral 4D propagator from a 5D domain wall propagator
     @param[out] out Output field
     @param[in] in Input field
  */
  void make4DChiralProp(ColorSpinorField &out, ColorSpinorField &in);

} // namespace quda
