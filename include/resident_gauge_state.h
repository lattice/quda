#pragma once

#include <cstdint>
#include <vector>
#include <quda.h>

/**
   @file resident_gauge_state.h

   Version tracking for the device-resident gauge field U (gaugePrecise)
   and the fields derived from it.  Every write to U changes u_version.
   A derived field records the u_version it was built from, so it is
   current exactly when its recorded version equals u_version.  A version
   of 0 means "never built" (u_version itself is 0 only before the first
   resident U).

   The derived fields tracked so far are the HISQ ones: the auxiliary
   links V and W, and the fat/long links X installed in the solver's
   fields.  Other derived fields (e.g., clover, smeared links) can add
   their own versions here.

   This is internal state; it is not part of quda.h.
 */

namespace quda
{

  struct ResidentGaugeState {
    uint64_t u_version = 0; /** Changes on every write to, or free of, gaugePrecise */

    // HISQ derived fields
    uint64_t vw_version = 0;      /** u_version that V and W were built from (0: none) */
    std::vector<double> vw_coeff; /** Path coefficients V was built with */
    uint64_t x_version = 0;       /** u_version that the installed X was built from (0: none) */
    double x_naik_epsilon = 0.0;  /** Naik epsilon of the installed X */
    std::vector<double> x_coeff;  /** Path coefficients of the installed X */
  };

  /**
     @return The current resident gauge state (read only)
   */
  const ResidentGaugeState &residentGaugeState();

  /**
     @brief Record a write to the resident gauge field.  Called whenever
     gaugePrecise is replaced, modified in place or freed, so every field
     derived from the previous U is no longer current.
     @return The new u_version
   */
  uint64_t bumpResidentGaugeVersion();

  /**
     @return Whether V and W were built from the current resident U
   */
  bool residentHisqAuxCurrent();

  /**
     @param[in] coeff Path coefficients V would be built with
     @return Whether V and W were built from the current resident U with
     exactly these coefficients
   */
  bool residentHisqAuxCurrent(const std::vector<double> &coeff);

  /**
     @brief Record that V and W were just built from the current resident
     U with these coefficients
   */
  void setResidentHisqAuxBuilt(const std::vector<double> &coeff);

  /**
     @brief Record that V and W are no longer held
   */
  void invalidateResidentHisqAux();

  /**
     @param[in] coeff Path coefficients X would be built with
     @param[in] naik_epsilon Naik epsilon X would be built with
     @return Whether the installed X was built from the current resident
     U with exactly these coefficients and Naik epsilon
   */
  bool residentKSLinkCurrent(const std::vector<double> &coeff, double naik_epsilon);

  /**
     @brief Record that X was just installed, built from the current
     resident U with these coefficients and Naik epsilon
   */
  void setResidentKSLinkBuilt(const std::vector<double> &coeff, double naik_epsilon);

  /**
     @brief Record that the installed X no longer matches any resident
     build, e.g. because the fat or long fields were freed or loaded from
     the host
   */
  void invalidateResidentKSLink();

  /**
     @return Whether a resident momentum field is held
   */
  bool residentMomPresent();

  /**
     @return Whether a copy of the resident gauge field is saved
     (saveResidentGaugeQuda) and not yet restored
   */
  bool residentGaugeSaved();

  /**
     @param[in] param Parameters of a load of U from the host
     @return Whether the resident U has the precision, reconstruct and
     staggered phase state that loading U with param would give it
   */
  bool residentGaugeMatches(const QudaGaugeParam &param);

  /**
     @brief Set the reconstruct of the extended copy of U that the gauge
     observables and the gauge force use.  With 12, and a resident U that
     carries static staggered phases (which reconstruct 12 cannot
     represent), the copy is stored with the phases removed.  (8 is not
     supported: the gauge force, Polyakov loop and loop trace kernels
     are not instantiated for it.)  QUDA_RECONSTRUCT_INVALID, the
     default, keeps the copy in U's own reconstruct.
     @param[in] recon The reconstruct
   */
  void setResidentExtendedGaugeReconstruct(QudaReconstructType recon);

  /**
     @brief Free the extended copy of U.  Its users rebuild it on demand,
     so this only lowers the memory held until the next one.
   */
  void freeResidentExtendedGauge();

  /**
     @brief Reset all versions, e.g. at endQuda
   */
  void resetResidentGaugeState();

} // namespace quda
