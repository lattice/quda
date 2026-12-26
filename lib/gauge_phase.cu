#include <comm_quda.h>
#include <tunable_nd.h>
#include <instantiate.h>
#include <kernels/gauge_phase.cuh>

namespace quda {

  template <typename Float, int nColor, QudaReconstructType recon>
  class GaugePhase_ : TunableKernel2D {
    GaugeField &u; // used for meta data only
    unsigned int minThreads() const { return u.VolumeCB(); }

  public:
    GaugePhase_(GaugeField &u) :
      TunableKernel2D(u, 2),
      u(u)
    {
      strcat(aux, ",phase=");
      apply(device::get_default_stream());
    }

    void apply(const qudaStream_t &stream)
    {
      TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
      if (u.StaggeredPhase() == QUDA_STAGGERED_PHASE_MILC) {
        GaugePhaseArg<Float, nColor, recon, QUDA_STAGGERED_PHASE_MILC> arg(u);
        launch<GaugePhase>(tp, stream, arg);
      } else if (u.StaggeredPhase() == QUDA_STAGGERED_PHASE_CHROMA) {
        GaugePhaseArg<Float, nColor, recon, QUDA_STAGGERED_PHASE_CHROMA> arg(u);
        launch<GaugePhase>(tp, stream, arg);
      } else if (u.StaggeredPhase() == QUDA_STAGGERED_PHASE_TIFR) {
        GaugePhaseArg<Float, nColor, recon, QUDA_STAGGERED_PHASE_TIFR> arg(u);
        launch<GaugePhase>(tp, stream, arg);
      } else {
        errorQuda("Undefined phase type %d", u.StaggeredPhase());
      }
    }

    void preTune() { u.backup(); }
    void postTune() { u.restore(); }

    long long flops() const { return 0; }
    long long bytes() const { return 2 * u.Bytes(); }
  };

  void applyGaugePhase(GaugeField &u)
  {
    if (u.LinkType() == QUDA_THREE_LINKS && u.iMu() != 0.0)
      errorQuda("The imaginary chemical potential (i_mu = %g) is not supported on long links",
                static_cast<double>(u.iMu()));
    getProfile().TPSTART(QUDA_PROFILE_COMPUTE);
    instantiate<GaugePhase_, ReconstructNo13>(u);
    // ensure that ghosts are updated if needed
    if (u.GhostExchange() == QUDA_GHOST_EXCHANGE_PAD) u.exchangeGhost();
    getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);
  }

  template <typename Float, int nColor, QudaReconstructType recon_in> class CopyUnphased_ : TunableKernel2D
  {
    const GaugeField &in;
    GaugeField &out;
    unsigned int minThreads() const { return in.VolumeCB(); }

    template <QudaReconstructType recon_out, QudaStaggeredPhase phase>
    void launch_(const TuneParam &tp, const qudaStream_t &stream)
    {
      launch<CopyUnphased>(tp, stream, CopyUnphasedArg<Float, nColor, recon_out, recon_in, phase>(out, in));
    }

    template <QudaReconstructType recon_out> void launch_(const TuneParam &tp, const qudaStream_t &stream)
    {
      switch (in.StaggeredPhase()) {
      case QUDA_STAGGERED_PHASE_MILC: launch_<recon_out, QUDA_STAGGERED_PHASE_MILC>(tp, stream); break;
      case QUDA_STAGGERED_PHASE_CHROMA: launch_<recon_out, QUDA_STAGGERED_PHASE_CHROMA>(tp, stream); break;
      case QUDA_STAGGERED_PHASE_TIFR: launch_<recon_out, QUDA_STAGGERED_PHASE_TIFR>(tp, stream); break;
      default: errorQuda("Undefined phase type %d", in.StaggeredPhase());
      }
    }

  public:
    CopyUnphased_(const GaugeField &in, GaugeField &out) : TunableKernel2D(in, 2), in(in), out(out)
    {
      strcat(aux, ",unphased_copy,out_recon=");
      strcat(aux, out.Reconstruct() == QUDA_RECONSTRUCT_12 ? "12," : "18,");
      strcat(aux, out.VolString().c_str());
      apply(device::get_default_stream());
    }

    void apply(const qudaStream_t &stream)
    {
      TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
      if (out.Reconstruct() == QUDA_RECONSTRUCT_12) {
        if constexpr (is_enabled<QUDA_RECONSTRUCT_12>()) launch_<QUDA_RECONSTRUCT_12>(tp, stream);
      } else {
        launch_<QUDA_RECONSTRUCT_NO>(tp, stream);
      }
    }

    void preTune() { out.backup(); }
    void postTune() { out.restore(); }

    long long bytes() const { return in.Bytes() + out.Bytes() * in.Volume() / out.Volume(); }
  };

  void copyRemoveStaggeredPhase(GaugeField &out, const GaugeField &in)
  {
    if (!in.StaggeredPhaseApplied()) errorQuda("The input field does not carry staggered phases");
    if (in.iMu() != 0.0)
      errorQuda("The imaginary chemical potential (i_mu = %g) is not supported", static_cast<double>(in.iMu()));
    if (out.StaggeredPhaseApplied()) errorQuda("The output field is labelled as carrying staggered phases");
    if (out.TBoundary() != QUDA_PERIODIC_T) errorQuda("The output field must have a periodic t boundary");
    if (out.Reconstruct() != QUDA_RECONSTRUCT_NO && out.Reconstruct() != QUDA_RECONSTRUCT_12)
      errorQuda("Output reconstruct %d not supported", out.Reconstruct());
    checkPrecision(out, in);
    for (int d = 0; d < 4; d++) {
      if (in.R()[d] != 0) errorQuda("The input field must not be extended");
      if (out.X()[d] - 2 * out.R()[d] != in.X()[d])
        errorQuda("Output interior %d does not match the input lattice %d in dimension %d",
                  out.X()[d] - 2 * out.R()[d], in.X()[d], d);
    }
    getProfile().TPSTART(QUDA_PROFILE_COMPUTE);
    instantiate<CopyUnphased_, ReconstructNo13>(in, out);
    getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);
  }

  template <typename Float, int nColor, QudaReconstructType recon> class GaugeTBoundary_ : TunableKernel2D
  {
    GaugeField &u; // used for meta data only
    long long boundary_bytes;
    unsigned int minThreads() const { return u.VolumeCB(); }

  public:
    GaugeTBoundary_(GaugeField &u) :
      TunableKernel2D(u, 2),
      u(u),
      boundary_bytes(2 * (u.Bytes() / 4) * GaugePhaseGeometry(u).boundaryTimeSlices() / u.X()[3])
    {
      strcat(aux, ",t_boundary");
      apply(device::get_default_stream());
    }

    void apply(const qudaStream_t &stream)
    {
      TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
      launch<GaugeTBoundary>(tp, stream, GaugeTBoundaryArg<Float, nColor, recon>(u));
    }

    void preTune() { u.backup(); }
    void postTune() { u.restore(); }

    long long bytes() const { return boundary_bytes; }
  };

  void applyGaugeTBoundary(GaugeField &u)
  {
    const bool recon_12_8 = u.Reconstruct() == QUDA_RECONSTRUCT_12 || u.Reconstruct() == QUDA_RECONSTRUCT_8;
    if (u.LinkType() == QUDA_THREE_LINKS && recon_12_8)
      errorQuda("Reconstruct %d rebuilds the t boundary sign on one time slice, not the three of long links",
                u.Reconstruct());
    // a field without phases holds i_mu only if its links were given the potential's U(1) phase, which reconstruct 12
    // and 8 cannot represent
    if (recon_12_8 && u.iMu() != 0.0)
      errorQuda("Reconstruct %d cannot hold the imaginary chemical potential (i_mu = %g)", u.Reconstruct(),
                static_cast<double>(u.iMu()));
    getProfile().TPSTART(QUDA_PROFILE_COMPUTE);
    instantiate<GaugeTBoundary_, ReconstructGauge>(u);
    getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);
  }

} // namespace quda
