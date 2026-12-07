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
      ForceUnitarize(GaugeField &newForce, const GaugeField &oldForce, const GaugeField &u, int *fails,
                     float *max = nullptr) :
        TunableKernel2D(u, 2),
        arg(newForce, oldForce, u, fails, max, unitarize_eps, force_filter, max_det_error, allow_svd, svd_only,
            svd_rel_error, svd_abs_error),
        meta(u)
      {
        if (max) strcat(aux, ",max_pass");
        apply(device::get_default_stream());
        qudaDeviceSynchronize(); // need to synchronize to ensure failure write has completed
      }

      void apply(const qudaStream_t &stream) {
	TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
	launch<UnitarizeForce>(tp, stream, arg);
      }

      void preTune() { ; }
      // reset the fails counter (the max is idempotent, so tuning trials leave it correct)
      void postTune()
      {
        if (arg.fails) qudaMemset(arg.fails, 0, sizeof(int));
      }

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

        if (newForce.fixedPointStorage()) {
          // The unitarization force has no a priori bound, but the kernel is cheap (~1% of the HISQ force),
          // so use two passes: the first computes the largest element of the result without storing it
          // (and counts failures), the second stores it with the link bound set to exactly that maximum.
          auto *max_d = static_cast<float *>(pool_device_malloc(sizeof(float)));
          qudaMemsetAsync(max_d, 0, sizeof(float), device::get_default_stream());
          instantiate<ForceUnitarize, ReconstructNone>(newForce, oldForce, u, fails, max_d);
          float max_h = 0.0f;
          qudaMemcpy(&max_h, max_d, sizeof(float), qudaMemcpyDeviceToHost);
          pool_device_free(max_d);
          double max = max_h;
          comm_allreduce_max(max); // all ranks must share the scale (ghost zones are exchanged in fixed point)
          // the float maximum may round down; link_bound_headroom covers that
          newForce.setLinkBound(max > 0.0 ? max : 1.0);
          instantiate<ForceUnitarize, ReconstructNone>(newForce, oldForce, u, static_cast<int *>(nullptr));
        } else {
          instantiate<ForceUnitarize, ReconstructNone>(newForce, oldForce, u, fails);
        }
        getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);
      } else {
        errorQuda("HISQ force requires staggered operator to be enabled");
      }
    }

  } // namespace fermion_force

} // namespace quda
