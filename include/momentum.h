#pragma once
#include <gauge_field.h>

namespace quda {

  /**
     @brief Compute and return global the momentum action 1/2 mom^2
     @param mom Momentum field
     @return Momentum action contribution
   */
  double computeMomAction(const GaugeField &mom);

  /**
     @brief Compute the global largest magnitude of the real and
     imaginary parts of the elements of a reconstruct-10 momentum
     field, in any order supported by the momentum copies (native,
     MILC, MILC site, QDP) and at either location
     @param mom Momentum field
     @param d Direction to reduce over (-1 for all directions)
     @return The largest magnitude
   */
  double momAbsMax(const GaugeField &mom, int d = -1);

  /**
     Update the momentum field from the force field

     mom = mom - coeff * [force]_TA

     where [A]_TA means the traceless anti-hermitian projection of A

     @param mom Momentum field
     @param coeff Integration stepsize
     @param force Force field
     @param func The function calling this (fname will be printed if force monitoring is enabled)
   */
  void updateMomentum(GaugeField &mom, double coeff, GaugeField &force, const char *fname);

  /**
     Left multiply the force field by the gauge field

     force = U * force

     @param force Force field
     @param U Gauge field
   */
  void applyU(GaugeField &force, GaugeField &U);

  /**
     @brief Whether we are monitoring the force or not
     @return Boolean whether we are monitoring the force
  */
  bool forceMonitor();

  /**
     @brief Flush any outstanding force monitoring information
  */
  void flushForceMonitor();

} // namespace quda
