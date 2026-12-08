#include <quda_internal.h>
#include <quda_matrix.h>
#include <tune_quda.h>
#include <gauge_field_order.h>
#include <reduce_helper.h>
#include <instantiate.h>
#include <fstream>

#include <tunable_reduction.h>
#include <tunable_nd.h>
#include <kernels/momentum.cuh>
#include "timer.h"

namespace quda {

  bool forceMonitor() {
    static bool init = false;
    static bool monitor = false;
    if (!init) {
      char *path = getenv("QUDA_RESOURCE_PATH");
      char *enable_force_monitor = getenv("QUDA_ENABLE_FORCE_MONITOR");
      if (path && enable_force_monitor && strcmp(enable_force_monitor, "1") == 0) monitor = true;
      init = true;
    }
    return monitor;
  }

  static std::stringstream force_stream;
  static long long force_count = 0;
  static long long force_flush = 1000; // how many force samples we accumulate before flushing

  void flushForceMonitor() {
    if (!forceMonitor() || comm_rank() != 0) return;

    static std::string path = std::string(getenv("QUDA_RESOURCE_PATH"));
    static char *profile_fname = getenv("QUDA_PROFILE_OUTPUT_BASE");

    std::ofstream force_file;
    static long long count = 0;
    if (count == 0) {
      path += (profile_fname ? std::string("/") + profile_fname + "_force.tsv" : std::string("/force.tsv"));
      force_file.open(path.c_str());
      force_file << "Force\tL1\tL2\tdt" << std::endl;
    } else {
      force_file.open(path.c_str(), std::ios_base::app);
    }
    if (getVerbosity() >= QUDA_VERBOSE) printfQuda("Flushing force monitor data to %s\n", path.c_str());
    force_file << force_stream.str();

    force_file.flush();
    force_file.close();

    // empty the stream buffer
    force_stream.clear();
    force_stream.str(std::string());

    count++;
  }

  void forceRecord(array<reduction_t, 2> &force, double dt, const char *fname)
  {
    if (comm_rank()==0) {
      force_stream << fname << "\t" << std::setprecision(5) << double(force[0]) << "\t" << std::setprecision(5)
                   << double(force[1]) << "\t" << std::setprecision(5) << dt << std::endl;
      if (++force_count % force_flush == 0) flushForceMonitor();
    }
  }

  template <typename Float, int nColor, QudaReconstructType recon>
  class ActionMom : TunableReduction2D {
    const GaugeField &mom;
    double &action;

  public:
    ActionMom(const GaugeField &mom, double &action) :
      TunableReduction2D(mom),
      mom(mom),
      action(action)
    {
      apply(device::get_default_stream());
    }

    void apply(const qudaStream_t &stream)
    {
      TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
      MomActionArg<Float, nColor, recon> arg(mom);
      launch<MomAction>(action, tp, stream, arg);
    }

    long long flops() const { return mom.Geometry()*mom.Volume()*23; }
    long long bytes() const { return mom.Bytes(); }
  };

  double computeMomAction(const GaugeField& mom) {
    getProfile().TPSTART(QUDA_PROFILE_COMPUTE);
    if (!mom.isNative()) errorQuda("Unsupported output ordering: %d\n", mom.Order());
    double action = 0.0;
    instantiate<ActionMom, Reconstruct10>(mom, action);
    getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);
    return action;
  }

  template <typename Order> class AbsMaxMom : TunableReduction2D
  {
    const GaugeField &mom;
    const Order &order;
    const int d;
    double &max;

  public:
    AbsMaxMom(const GaugeField &mom, const Order &order, int d, double &max) :
      TunableReduction2D(mom), mom(mom), order(order), d(d), max(max)
    {
      strcat(aux, ",dim=");
      i32toa(aux + strlen(aux), d);
      apply(device::get_default_stream());
    }

    void apply(const qudaStream_t &stream)
    {
      TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
      MomAbsMaxArg<Order> arg(mom, order, d);
      launch<MomAbsMax, true>(max, tp, stream, arg);
    }

    long long flops() const { return 0; }
    long long bytes() const { return d < 0 ? mom.Bytes() : mom.Bytes() / mom.Geometry(); }
  };

  template <typename Float> double momAbsMax(const GaugeField &mom, int d)
  {
    double max = 0.0;
    if (mom.isNative()) {
      using G = typename gauge_mapper<Float, QUDA_RECONSTRUCT_10>::type;
      AbsMaxMom<G>(mom, G(mom), d, max);
    } else if (mom.Order() == QUDA_MILC_GAUGE_ORDER) {
      if constexpr (is_enabled<QUDA_MILC_GAUGE_ORDER>()) {
        using G = gauge::MILCOrder<Float, 10>;
        AbsMaxMom<G>(mom, G(mom), d, max);
      } else {
        errorQuda("MILC interface has not been built");
      }
    } else if (mom.Order() == QUDA_MILC_SITE_GAUGE_ORDER) {
      if constexpr (is_enabled<QUDA_MILC_SITE_GAUGE_ORDER>()) {
        using G = gauge::MILCSiteOrder<Float, 10>;
        AbsMaxMom<G>(mom, G(mom), d, max);
      } else {
        errorQuda("MILC interface has not been built");
      }
    } else if (mom.Order() == QUDA_QDP_GAUGE_ORDER) {
      if constexpr (is_enabled<QUDA_QDP_GAUGE_ORDER>()) {
        using G = gauge::QDPOrder<Float, 10>;
        AbsMaxMom<G>(mom, G(mom), d, max);
      } else {
        errorQuda("QDP interface has not been built");
      }
    } else {
      errorQuda("Unsupported momentum order %d", mom.Order());
    }
    return max;
  }

  double momAbsMax(const GaugeField &mom, int d)
  {
    if (mom.Reconstruct() != QUDA_RECONSTRUCT_10) errorQuda("Unsupported reconstruct %d", mom.Reconstruct());
    if (mom.Ncolor() != 3) errorQuda("Unsupported number of colors %d", mom.Ncolor());
    switch (mom.Precision()) {
    case QUDA_DOUBLE_PRECISION: return momAbsMax<double>(mom, d);
    case QUDA_SINGLE_PRECISION:
      if constexpr (is_enabled(QUDA_SINGLE_PRECISION)) return momAbsMax<float>(mom, d);
      [[fallthrough]];
    default: errorQuda("Unsupported precision %d", mom.Precision());
    }
    return 0.0;
  }

  template <typename Float, int nColor, QudaReconstructType recon, bool per_link = false>
  class UpdateMom : TunableReduction2D {
    using Arg = UpdateMomArg<Float, nColor, recon, per_link>;
    const GaugeField &force;
    GaugeField &mom;
    const GaugeField &mom_in;
    double coeff;
    double *max;
    array<reduction_t, 2> force_max;

  public:
    /**
       @param[in] force Force field
       @param[in,out] mom Momentum field
       @param[in] mom_in Alias of mom holding the scale it was last written with
       @param[in] coeff Force coefficient
       @param[in] fname Name recorded by the force monitor
       @param[out] max If set, only compute the largest element of the updated momentum
    */
    UpdateMom(const GaugeField &force, GaugeField &mom, const GaugeField &mom_in, double coeff, const char *fname,
              double *max) :
      TunableReduction2D(mom),
      force(force),
      mom(mom),
      mom_in(mom_in),
      coeff(coeff),
      max(max)
    {
      if (max) strcat(aux, ",max_pass");
      apply(device::get_default_stream());
      if (max)
        *max = force_max[0];
      else if (forceMonitor())
        forceRecord(force_max, coeff, fname);
    }

    void apply(const qudaStream_t &stream)
    {
      TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
      Arg arg(mom, mom_in, coeff, force, max != nullptr);
      launch<MomUpdate>(force_max, tp, stream, arg);
    }

    void preTune()
    {
      if (!max) mom.backup();
    }
    void postTune()
    {
      if (!max) mom.restore();
    }
    long long flops() const { return 4 * mom.Volume() * (36+42); }
    long long bytes() const { return (max ? 1 : 2) * mom.Bytes() + force.Bytes(); }
  };

  /** UpdateMom for a force field whose links carry their own scales (GaugeField::PerLinkScale) */
  template <typename Float, int nColor, QudaReconstructType recon>
  using UpdateMomPerLink = UpdateMom<Float, nColor, recon, true>;

  template <template <typename, int, QudaReconstructType> class Apply, typename Recon>
  void updateMomentum(GaugeField &mom, double coeff, GaugeField &force, const char *fname)
  {
    if (mom.fixedPointStorage()) {
      // Two passes, so the fixed-point scale tracks the actual momentum rather than an a priori
      // bound that would grow with every update over a trajectory: the first computes the largest
      // element of the updated momentum without storing it, the second reads mom with its prior
      // scale (through an alias) and writes it with the scale set from that maximum.  Since every
      // site is rewritten no separate re-encode is needed, and the scale may shrink as well as grow.
      GaugeField mom_in = mom.create_alias();
      double max = 0.0;
      instantiate<Apply, Recon>(force, mom, mom_in, coeff, fname, &max);
      comm_allreduce_max(max);
      mom.setLinkBound(max > 0.0 ? max : 1.0);
      instantiate<Apply, Recon>(force, mom, mom_in, coeff, fname, static_cast<double *>(nullptr));
    } else {
      instantiate<Apply, Recon>(force, mom, mom, coeff, fname, static_cast<double *>(nullptr));
    }
  }

  void updateMomentum(GaugeField &mom, double coeff, GaugeField &force, const char *fname)
  {
    getProfile().TPSTART(QUDA_PROFILE_COMPUTE);
    if (mom.Reconstruct() != QUDA_RECONSTRUCT_10)
      errorQuda("Momentum field with reconstruct %d not supported", mom.Reconstruct());

    checkPrecision(mom, force);
    if (force.PerLinkScale()) // only fields without reconstruction carry per-link scales
      updateMomentum<UpdateMomPerLink, ReconstructNone>(mom, coeff, force, fname);
    else
      updateMomentum<UpdateMom, ReconstructMom>(mom, coeff, force, fname);
    getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);
  }

  template <typename Float, int nColor, QudaReconstructType recon>
  class UApply : TunableKernel2D {
    const GaugeField &U;
    GaugeField &force;
    unsigned int minThreads() const { return U.LocalVolumeCB(); }

  public:
    UApply(const GaugeField &U, GaugeField &force) :
      TunableKernel2D(U, 2),
      U(U),
      force(force)
    {
      apply(device::get_default_stream());
    }

    void apply(const qudaStream_t &stream)
    {
      TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
      ApplyUArg<Float, nColor, recon> arg(force, U);
      launch<ApplyU>(tp, stream, arg);
    }

    void preTune() { force.backup(); }
    void postTune() { force.restore(); }
    long long flops() const
    {
      int Nc = U.Ncolor();
      return 4 * U.Volume() * (8 * Nc * Nc * Nc - 2 * Nc * Nc);
    }
    long long bytes() const { return 2 * force.Bytes() + U.Bytes(); }
  };

  void applyU(GaugeField &force, GaugeField &U)
  {
    getProfile().TPSTART(QUDA_PROFILE_COMPUTE);
    if (!force.isNative()) errorQuda("Unsupported output ordering: %d\n", force.Order());
    checkPrecision(force, U);
    instantiate<UApply, ReconstructNo12>(U, force);
    getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);
  }

} // namespace quda
