#pragma once

#include <quda_internal.h>
#include <color_spinor_field.h>

extern int Z[4];
extern int Vh;
extern int V;

using namespace quda;

void setDims(int *);

/**
 * @brief Apply even-odd or odd-even component of a staggered-type dslash
 *
 * @param[out] out Host output rhs
 * @param[in] fat_link Fat links for an asqtad dslash, or the gauge links for a staggered or Laplace dslash
 * @param[in] long_link Long links for an asqtad dslash, or an empty GaugeField for staggered or Laplace dslash
 * @param[in] in Host input spinor
 * @param[in] oddBit 0 for D_eo, 1 for D_oe
 * @param[in] daggerBit 0 for the regular operator, 1 for the dagger operator
 * @param[in] dslash_type Dslash type
 * @param[in] laplace3D Whether we applying the 3-d variant of the
 * Laplace operator.  A value of 4 is the regular 4-d operator, and a
 * value < 4 implies a 3-d operator with the value designating the
 * orthogonal dimension (e.g., the dimension not enabled).
 */
void stag_dslash(ColorSpinorField &out, const GaugeField &fat_link, const GaugeField &long_link,
                 const ColorSpinorField &in, int oddBit, int daggerBit, QudaDslashType dslash_type, int laplace3D);

/**
 * @brief Apply the full parity staggered-type dslash
 *
 * @param[out] out Host output rhs
 * @param[in] fat_link Fat links for an asqtad dslash, or the gauge links for a staggered or Laplace dslash
 * @param[in] long_link Long links for an asqtad dslash, or an empty GaugeField for staggered or Laplace dslash
 * @param[in] in Host input spinor
 * @param[in] mass Mass for the dslash operator
 * @param[in] daggerBit 0 for the regular operator, 1 for the dagger operator
 * @param[in] dslash_type Dslash type
 * @param[in] laplace3D Whether we applying the 3-d variant of the
 * Laplace operator.  A value of 4 is the regular 4-d operator, and a
 * value < 4 implies a 3-d operator with the value designating the
 * orthogonal dimension (e.g., the dimension not enabled).
 */
void stag_mat(ColorSpinorField &out, const GaugeField &fat_link, const GaugeField &long_link,
              const ColorSpinorField &in, double mass, int daggerBit, QudaDslashType dslash_type, int laplace3D);

/**
 * @brief Apply the full parity staggered-type matdag_mat
 *
 * @param[out] out Host output rhs
 * @param[in] fat_link Fat links for an asqtad dslash, or the gauge links for a staggered or Laplace dslash
 * @param[in] long_link Long links for an asqtad dslash, or an empty GaugeField for staggered or Laplace dslash
 * @param[in] in Host input spinor
 * @param[in] mass Mass for the dslash operator
 * @param[in] daggerBit 0 for the regular operator, 1 for the dagger operator
 * @param[in] dslash_type Dslash type
 * @param[in] laplace3D Whether we applying the 3-d variant of the
 * Laplace operator.  A value of 4 is the regular 4-d operator, and a
 * value < 4 implies a 3-d operator with the value designating the
 * orthogonal dimension (e.g., the dimension not enabled).
 */
void stag_matdag_mat(ColorSpinorField &out, const GaugeField &fat_link, const GaugeField &long_link,
                     const ColorSpinorField &in, double mass, int daggerBit, QudaDslashType dslash_type, int laplace3D);

/**
 * @brief Apply the even-even or odd-odd preconditioned staggered dslash
 *
 * @param[out] out Host output rhs
 * @param[in] fat_link Fat links for an asqtad dslash, or the gauge links for a staggered or Laplace dslash
 * @param[in] long_link Long links for an asqtad dslash, or an empty GaugeField for staggered or Laplace dslash
 * @param[in] in Host input spinor
 * @param[in] mass Mass for the dslash operator
 * @param[in] dagger_bit 0 for the regular operator, 1 for the dagger operator --- irrelevant for the HPD preconditioned operator
 * @param[in] parity Parity of preconditioned dslash
 * @param[in] dslash_type Dslash type
 * @param[in] laplace3D Whether we applying the 3-d variant of the
 * Laplace operator.  A value of 4 is the regular 4-d operator, and a
 * value < 4 implies a 3-d operator with the value designating the
 * orthogonal dimension (e.g., the dimension not enabled).
 */
void stag_matpc(ColorSpinorField &out, const GaugeField &fat_link, const GaugeField &long_link,
                const ColorSpinorField &in, double mass, int dagger_bit, QudaParity parity, QudaDslashType dslash_type,
                int laplace3D);

/**
 * @brief Apply the rank-local full parity staggered-type operator, 2m - D with zero Dirichlet boundaries in the
 * partitioned dimensions
 *
 * @param[out] out Host output rhs
 * @param[in] fat_link Fat links for an asqtad dslash, or the gauge links for a staggered dslash
 * @param[in] long_link Long links for an asqtad dslash, ignored for a staggered dslash
 * @param[in] in Host input spinor
 * @param[in] mass Mass for the dslash operator
 * @param[in] daggerBit 0 for the regular operator, 1 for the dagger operator
 * @param[in] dslash_type Dslash type
 */
void stag_mat_local(ColorSpinorField &out, const GaugeField &fat_link, const GaugeField &long_link,
                    const ColorSpinorField &in, double mass, int daggerBit, QudaDslashType dslash_type);

/**
 * @brief Apply the rank-local full parity staggered-type matdag_mat, 4m^2 - D D restricted to the local lattice,
 * keeping the paths that hop out of the local lattice and back in the partitioned dimensions
 *
 * @param[out] out Host output rhs
 * @param[in] fat_link Fat links for an asqtad dslash, or the gauge links for a staggered dslash
 * @param[in] long_link Long links for an asqtad dslash, ignored for a staggered dslash
 * @param[in] in Host input spinor
 * @param[in] mass Mass for the dslash operator
 * @param[in] dslash_type Dslash type
 */
void stag_matdag_mat_local(ColorSpinorField &out, const GaugeField &fat_link, const GaugeField &long_link,
                           const ColorSpinorField &in, double mass, QudaDslashType dslash_type);

/**
 * @brief Apply the rank-local even-even or odd-odd preconditioned staggered dslash, 4m^2 - D_eo D_oe restricted to
 * the local lattice, keeping the paths that hop out of the local lattice and back in the partitioned dimensions
 *
 * @param[out] out Host output rhs
 * @param[in] fat_link Fat links for an asqtad dslash, or the gauge links for a staggered dslash
 * @param[in] long_link Long links for an asqtad dslash, ignored for a staggered dslash
 * @param[in] in Host input spinor
 * @param[in] mass Mass for the dslash operator
 * @param[in] parity Parity of preconditioned dslash
 * @param[in] dslash_type Dslash type
 */
void stag_matpc_local(ColorSpinorField &out, const GaugeField &fat_link, const GaugeField &long_link,
                      const ColorSpinorField &in, double mass, QudaParity parity, QudaDslashType dslash_type);

/**
 * @brief Apply the two-link Gaussian smearing of performTwoLinkGaussianSmearNStep. Each of the n_steps steps maps
 * the field x to x + f (H x - 2 d x), where f = width^2 / (16 n_steps), H is the two-link hopping term
 * sum_mu [W_mu(x) x(x + 2 mu) + W_mu(x - 2 mu)^dagger x(x - 2 mu)] over the d smeared dimensions, and W is the two-link
 * field. When laplace3D is 3 and t0 is a valid global time slice, H is only computed on time slice t0 and is zero
 * elsewhere. Off that slice, performTwoLinkGaussianSmearNStep's result also depends on its scratch fields, so the two
 * only agree there when the input vanishes off time slice t0.
 *
 * @param[out] out Host output spinor, full parity
 * @param[in] two_link QDP-ordered host two-link field, as from computeTwoLinkCPU; in multi-GPU builds it needs a
 * QUDA_GHOST_EXCHANGE_PAD ghost zone of depth at least 2 with its backward links exchanged
 * @param[in] in Host input spinor, full parity
 * @param[in] width Smearing width
 * @param[in] n_steps Number of smearing steps
 * @param[in] t0 Global time slice to smear for a 3-d smearing, or a negative value to smear every time slice
 * @param[in] laplace3D Dimension left out of the smearing (only 3 is supported), or 4 to smear in all four dimensions
 */
void stag_two_link_gaussian_smear(ColorSpinorField &out, const GaugeField &two_link, const ColorSpinorField &in,
                                  double width, int n_steps, int t0, int laplace3D);
