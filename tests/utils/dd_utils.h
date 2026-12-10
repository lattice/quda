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

   @param[in,out] a The host field to project
   @param[in] dd The decomposition of the solve whose system is referenced
 */
void projectDDHost(quda::ColorSpinorField &a, const quda::DDParam &dd);
