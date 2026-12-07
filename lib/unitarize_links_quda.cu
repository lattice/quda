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

  public:
    UnitarizeLinks(GaugeField &out, const GaugeField &in, int* fails) :
      TunableKernel3D(in, 2, 4),
      out(out),
      in(in),
      fails(fails)
    {
      apply(device::get_default_stream());
      qudaDeviceSynchronize(); // need to synchronize to ensure failure write has completed
    }

    void apply(const qudaStream_t &stream)
    {
      TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
      launch<Unitarize>(tp, stream,
                        UnitarizeArg<Float, nColor, recon>(out, in, fails, max_iter, unitarize_eps, max_error, reunit_allow_svd, reunit_svd_only, svd_rel_error, svd_abs_error));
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
    // output is unitary, so elements are bounded by unity (only reset
    // the scale if out-of-place, since in-place the input scale must be preserved)
    if (out.data() != in.data()) out.setLinkBound(1.0);
    instantiate<UnitarizeLinks, ReconstructNo12>(out, in, fails);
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

    instantiate<ProjectSU3>(u, tol, fails);
    getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);
  }

} // namespace quda
