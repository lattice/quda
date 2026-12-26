#include <gauge_field.h>
#include <unitarization_links.h>
#include <tunable_nd.h>
#include <instantiate.h>
#include <kernels/unitarize_links.cuh>

namespace quda {

  static const int max_iter = 20;

  static double unitarize_eps = 1e-14;
  static double max_error = 1e-10;
  static int reunit_allow_svd = 1;
  static int reunit_svd_only  = 0;
  static double svd_rel_error = 1e-6;
  static double svd_abs_error = 1e-6;

  void setUnitarizeLinksConstants(double unitarize_eps_, double max_error_,
				  bool reunit_allow_svd_, bool reunit_svd_only_,
				  double svd_rel_error_, double svd_abs_error_)
  {
    unitarize_eps = unitarize_eps_;
    max_error = max_error_;
    reunit_allow_svd = reunit_allow_svd_;
    reunit_svd_only = reunit_svd_only_;
    svd_rel_error = svd_rel_error_;
    svd_abs_error = svd_abs_error_;
  }

  template <typename Float, int nColor, QudaReconstructType recon>
  class UnitarizeLinks : TunableKernel3D {
    GaugeField &out;
    const GaugeField &in;
    int *fails;
    unsigned int minThreads() const { return in.VolumeCB(); }

    bool extended_out;

    template <QudaReconstructType recon_out, bool extended> void launch_(const TuneParam &tp, const qudaStream_t &stream)
    {
      launch<Unitarize>(tp, stream,
                        UnitarizeArg<Float, nColor, recon, recon_out, extended>(
                          out, in, fails, max_iter, unitarize_eps, max_error, reunit_allow_svd, reunit_svd_only,
                          svd_rel_error, svd_abs_error));
    }

  public:
    /**
       @param[in] in The links to unitarize
       @param[out] out The unitarized links: either on the same lattice as in, with the same
       reconstruct, or an extended field whose interior is in's lattice, with reconstruct 18 or 13
       when in is reconstruct 18
     */
    UnitarizeLinks(const GaugeField &in, GaugeField &out, int *fails) :
      TunableKernel3D(in, 2, 4),
      out(out),
      in(in),
      fails(fails),
      extended_out(false)
    {
      for (int d = 0; d < 4; d++) {
        if (out.X()[d] != in.X()[d]) extended_out = true;
        if (out.X()[d] - out.R()[d] * 2 != in.X()[d] - in.R()[d] * 2)
          errorQuda("Output lattice %d does not contain the input lattice %d in dimension %d", out.X()[d], in.X()[d], d);
      }
      if (out.Reconstruct() != in.Reconstruct() || extended_out) {
        if (in.Reconstruct() != QUDA_RECONSTRUCT_NO)
          errorQuda("Unitarizing reconstruct %d input into a different layout is not supported", in.Reconstruct());
        if (in.R()[0] || in.R()[1] || in.R()[2] || in.R()[3])
          errorQuda("Unitarizing an extended input into a different layout is not supported");
        if (out.Reconstruct() != QUDA_RECONSTRUCT_NO && out.Reconstruct() != QUDA_RECONSTRUCT_13)
          errorQuda("Unitarizing into reconstruct %d is not supported", out.Reconstruct());
        if (out.Reconstruct() == QUDA_RECONSTRUCT_13 && !is_enabled<QUDA_RECONSTRUCT_13>())
          errorQuda("QUDA_RECONSTRUCT=%d does not enable reconstruct-13", QUDA_RECONSTRUCT);
        if (out.Reconstruct() != in.Reconstruct())
          strcat(aux, out.Reconstruct() == QUDA_RECONSTRUCT_13 ? ",out_recon=13" : ",out_recon=18");
        if (extended_out) strcat(aux, ",extended_out");
      }
      apply(device::get_default_stream());
      qudaDeviceSynchronize(); // need to synchronize to ensure failure write has completed
    }

    void apply(const qudaStream_t &stream)
    {
      TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
      if (out.Reconstruct() == recon && !extended_out) {
        launch_<recon, false>(tp, stream);
      } else if constexpr (recon == QUDA_RECONSTRUCT_NO) {
        if (out.Reconstruct() == QUDA_RECONSTRUCT_NO) {
          if (extended_out) launch_<QUDA_RECONSTRUCT_NO, true>(tp, stream);
        } else if (out.Reconstruct() == QUDA_RECONSTRUCT_13) {
          if constexpr (is_enabled<QUDA_RECONSTRUCT_13>()) {
            if (extended_out)
              launch_<QUDA_RECONSTRUCT_13, true>(tp, stream);
            else
              launch_<QUDA_RECONSTRUCT_13, false>(tp, stream);
          }
        }
      }
    }

    void preTune()
    {
      if (in.data() == out.data()) out.backup();
    }
    void postTune() {
      if (in.data() == out.data()) out.restore();
      qudaMemset(fails, 0, sizeof(int)); // reset fails counter
    }

    // Accounted only the minimum flops for the case reunitarize_svd_only=0
    long long flops() const { return 4ll * in.Volume() * 1147; }
    long long bytes() const { return in.Bytes() + out.Bytes(); }
  };

  void unitarizeLinks(GaugeField& out, const GaugeField &in, int* fails)
  {
    getProfile().TPSTART(QUDA_PROFILE_COMPUTE);
    checkPrecision(out, in);
    // dispatch on in, whose reconstruct out shares unless out is written in a different layout
    instantiate<UnitarizeLinks, ReconstructNo12>(in, out, fails);
    getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);
  }

  void unitarizeLinks(GaugeField &links, int* fails) { unitarizeLinks(links, links, fails); }

  template <typename Float, int nColor, QudaReconstructType recon> class ProjectSU3 : TunableKernel3D {
    GaugeField &u;
    real_t tol;
    int *fails;
    unsigned int minThreads() const { return u.VolumeCB(); }

  public:
    ProjectSU3(GaugeField &u, real_t tol, int *fails) : TunableKernel3D(u, 2, 4), u(u), tol(tol), fails(fails)
    {
      apply(device::get_default_stream());
      qudaDeviceSynchronize();
    }

    void apply(const qudaStream_t &stream) {
      TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
      launch<Projector>(tp, stream, ProjectSU3Arg<Float, nColor, recon>(u, tol, fails));
    }

    void preTune() { u.backup(); }
    void postTune() {
      u.restore();
      qudaMemset(fails, 0, sizeof(int)); // reset fails counter
    }

    long long flops() const { return 0; } // depends on number of iterations
    long long bytes() const { return 2 * u.Bytes(); }
  };

  void projectSU3(GaugeField &u, real_t tol, int *fails)
  {
    getProfile().TPSTART(QUDA_PROFILE_COMPUTE);
    // check the the field doesn't have staggered phases applied
    if (u.StaggeredPhaseApplied())
      errorQuda("Cannot project gauge field with staggered phases applied");

    instantiate<ProjectSU3, ReconstructNo12_13>(u, tol, fails);
    getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);
  }

} // namespace quda
