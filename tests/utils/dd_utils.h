#pragma once

/**
   @file dd_utils.h

   @brief Host projector of a domain decomposition, for the host references of the
   tests.

   The fields of a block-Schwarz solve hold zero outside of the active domain of
   its decomposition (the solvers project every field they work with, see
   lib/solve.cpp), and so do the source and the residual of the system such a solve
   inverts.  A host reference of that system therefore has to restrict itself to
   the active domain as well, which is what the projector below does: it zeroes the
   sites outside of the active domain using the site test of the DD framework
   (DDTime::isZero and DDRedBlack::isZero, see domain_decomposition_helper.cuh),
   i.e. the predicate the dslash test, the operators of a decomposed solve and the
   projector kernel of the framework (see
   kernels/color_spinor_project_domain_decomp.cuh) classify their sites with.  On a
   host field this is the counterpart of the device projector
   (ColorSpinorField::projectDD, which projectDDQuda applies to the fields of the
   interface).

   A solve whose decomposition drops the hops between its blocks needs more than
   that projection: its operator hops within a block only, i.e. it is block
   diagonal, so the host reference of such a solve forms it block by block (see
   projectDDBlockHost below).
 */

#include <color_spinor_field.h>
#include <domain_decomposition.h>

/**
   @brief Zero every site of the host field @a a that is outside of the active
   domain of the decomposition @a dd, i.e. apply the projector of @a dd to it.

   The sites are classified with the site test of the decomposition itself
   (DDTime::isZero or DDRedBlack::isZero, see domain_decomposition_helper.cuh),
   evaluated at the global coordinates of the site: a decomposition is defined in
   global coordinates (the pattern of the time-based DD starts at
   DDParam::time_offset and the blocks of the red-black DD alternate over the
   global lattice), which is what the projector kernel of the framework computes as
   well (the local coordinates of a site shifted by the origin of the rank).  The
   sites this zeroes are therefore the ones the device projector zeroes on a device
   field of the same layout, and in particular the sites of a decomposed solve
   where the solve holds no solution.

   The field has to be a host field of the layout of the test fields (see
   constructWilsonTestSpinorParam): the sites of the two parities of a full field
   are stored one after the other and the sites of a single-parity field are the
   ones of the parity the field suggests (see SuggestedParity, which the fields of
   a preconditioned solve carry, see impliedParityFromMatPC).  A decomposition that
   is not in use (QUDA_DD_NO) projects nothing, and neither does one that keeps
   every site active (the site test then returns false for every site).

   This is the projector the host check of `invert_test --verify` applies to the
   solution and to the source of every solve that carries a decomposition, whatever
   its region selection is (see verifyWilsonTypeInversion): the fields of such a
   solve hold zero outside of the active domain (see lib/solve.cpp), i.e. x = P x
   and b = P b hold for the two fields the check reads, and the residual of the
   check is P (A x - b).

   @param[in,out] a The host field to project
   @param[in] dd The decomposition of the solve whose system is referenced
 */
void projectDDHost(quda::ColorSpinorField &a, const quda::DDParam &dd);

/**
   @brief Zero every site of the host field @a a that lies outside of the block
   @a block of the decomposition @a dd, i.e. apply the projector of that block to
   it.

   The block of a site is the tuple of its global block indices,
   gx[d] / dd.block_dim[d], i.e. the block of the global lattice the site lies in
   (a direction whose block size is zero is not decomposed at all: its whole extent
   is one block, and its index is zero).  This is the classification of
   DDRedBlack::block_parity and DDRedBlack::on_border, which are the predicates the
   device code and the solvers form the decomposition with: a hop crosses a block
   border iff the two sites it connects lie in different blocks, so a site lies in
   the block @a block iff every hop between it and its neighbours stays in that
   block.  The block @a block selects the sites whose tuple is the one given, and a
   rank projects the part of the block its fields hold.

   This is the projector the host reference of a solve forms the operator of a
   decomposition whose blocks are independent with (see
   verifyWilsonTypeInversion): the operator of such a solve hops within a block
   only, so it is the sum of the operators of its blocks, each of which is the
   operator of the whole lattice applied to a field restricted to that block (the
   hops the solve drops lead out of the block the apply acts on and back in from
   zero).  The field has to be a host field of the layout of the test fields, as
   for projectDDHost, whose site classification this projector shares.

   @param[in,out] a The host field to project
   @param[in] dd The red-black decomposition the block belongs to
   @param[in] block The global block indices of the block, one per lattice
                    direction of the decomposition
 */
void projectDDBlockHost(quda::ColorSpinorField &a, const quda::DDParam &dd, const int *block);
