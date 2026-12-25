#include <cstdlib>
#include <cstdio>

#include <gauge_field.h>
#include <instantiate.h>
#include <tunable_nd.h>
#include <kernels/unitarize_force.cuh>

namespace quda {

  namespace fermion_force {

    void setUnitarizeForceConstants(double unitarize_eps_, double force_filter_,
				    double max_det_error_, bool allow_svd_, bool svd_only_,
				    double svd_rel_error_, double svd_abs_error_)
    {
      unitarize_eps = unitarize_eps_;
      force_filter = force_filter_;
      max_det_error = max_det_error_;
      allow_svd = allow_svd_;
      svd_only = svd_only_;
      svd_rel_error = svd_rel_error_;
      svd_abs_error = svd_abs_error_;
    }

    template <typename Float, int nColor, QudaReconstructType recon> class ForceUnitarize : TunableKernel2D
    {
      UnitarizeForceArg<Float, nColor, recon> arg;
      const GaugeField &meta;
      unsigned int minThreads() const { return arg.threads.x; }

    public:
      ForceUnitarize(GaugeField &newForce, const GaugeField &oldForce, const GaugeField &u, int* fails) :
        TunableKernel2D(u, 2),
        arg(newForce, oldForce, u, fails, unitarize_eps, force_filter,
            max_det_error, allow_svd, svd_only, svd_rel_error, svd_abs_error),
        meta(u)
      {
        apply(device::get_default_stream());
        qudaDeviceSynchronize(); // need to synchronize to ensure failure write has completed
      }

      void apply(const qudaStream_t &stream) {
	TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
	launch<UnitarizeForce>(tp, stream, arg);
      }

      void preTune() { ; }
      void postTune() { qudaMemset(arg.fails, 0, sizeof(int)); } // reset fails counter

      long long flops() const { return 4ll*4528*meta.Volume(); }
      long long bytes() const { return 4ll * meta.Volume() * (arg.force.Bytes() + arg.force_old.Bytes() + arg.u.Bytes()); }
    }; // UnitarizeForce

    void unitarizeForce(GaugeField &newForce, const GaugeField &oldForce, const GaugeField &u,
			int* fails)
    {
      if constexpr (is_enabled<QUDA_STAGGERED_DSLASH>()) {
        getProfile().TPSTART(QUDA_PROFILE_COMPUTE);
        checkReconstruct(u, oldForce, newForce);
        checkPrecision(u, oldForce, newForce);

        if (!u.isNative() || !oldForce.isNative() || !newForce.isNative()) errorQuda("Only native order supported");
        // the kernel runs over u's sites, which the force fields hold at the same place or within an
        // extended border
        for (int d = 0; d < 4; d++) {
          if (oldForce.X()[d] != newForce.X()[d] || oldForce.R()[d] != newForce.R()[d])
            errorQuda("Force fields have different layouts");
          if (newForce.X()[d] - 2 * newForce.R()[d] != u.X()[d] - 2 * u.R()[d] || u.R()[d] > newForce.R()[d])
            errorQuda("Link field dimension %d (%d, border %d) does not fit the force fields (%d, border %d)", d,
                      u.X()[d], u.R()[d], newForce.X()[d], newForce.R()[d]);
          if ((newForce.R()[d] - u.R()[d]) % 2 != 0) errorQuda("Odd border difference in dimension %d", d);
        }

        instantiate<ForceUnitarize, ReconstructNone>(newForce, oldForce, u, fails);
        getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);
      } else {
        errorQuda("HISQ force requires staggered operator to be enabled");
      }
    }

  } // namespace fermion_force

} // namespace quda
