#include <tunable_nd.h>
#include <instantiate.h>
#include <gauge_path_quda.h>
#include <kernels/gauge_force.cuh>

namespace quda {

  template <typename Float, int nColor, QudaReconstructType recon_u, bool compute_force=true> class ForceGauge : public TunableKernel3D
  {
    const GaugeField &u;
    GaugeField &mom;
    real_t epsilon;
    const paths<4> &p;
    const GaugeField &mom_in;
    float *max;
    unsigned int minThreads() const { return mom.VolumeCB(); }

  public:
    /**
       @param[in] u Gauge field
       @param[in,out] mom Output field
       @param[in] epsilon Overall scale factor
       @param[in] p Paths
       @param[in] mom_in Alias of mom holding the scale it was last written with (default: mom itself)
       @param[out] max If set, only compute the largest element of the result
    */
    ForceGauge(const GaugeField &u, GaugeField &mom, real_t epsilon, const paths<4> &p,
               const GaugeField *mom_in = nullptr, float *max = nullptr) :
      TunableKernel3D(u, 2, 4), u(u), mom(mom), epsilon(epsilon), p(p), mom_in(mom_in ? *mom_in : mom), max(max)
    {
      strcat(aux, ",num_paths=");
      strcat(aux, std::to_string(p.num_paths).c_str());
      strcat(aux, comm_dim_partitioned_string());
      if (max) strcat(aux, ",max_pass");
      apply(device::get_default_stream());
    }

    void apply(const qudaStream_t &stream)
    {
      TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
      launch<GaugeForce>(
        tp, stream,
        GaugeForceArg<Float, nColor, recon_u, compute_force ? QUDA_RECONSTRUCT_10 : QUDA_RECONSTRUCT_NO, compute_force>(
          mom, mom_in, u, epsilon, p, max));
    }

    // the max pass does not write mom (and the max is idempotent over tuning trials)
    void preTune()
    {
      if (!max) mom.backup();
    }
    void postTune()
    {
      if (!max) mom.restore();
    }

    long long flops() const { return (p.count - p.num_paths + 1) * 198ll * mom.Volume() * 4; }
    long long bytes() const { return (p.count + 1ll) * u.Bytes() + (max ? 1 : 2) * mom.Bytes(); }
  };

  template<typename Float, int nColor, QudaReconstructType recon_u> using GaugeForce_ = ForceGauge<Float,nColor,recon_u,true>;

  template<typename Float, int nColor, QudaReconstructType recon_u> using GaugePath = ForceGauge<Float,nColor,recon_u,false>;

  /**
     @brief Apply the paths to out (out -= the force, or out += the path), in two passes if out is
     stored in fixed point: the first computes the largest element of the updated field without
     storing it, the second reads out with its prior scale (through an alias) and writes it with
     the link bound set from that maximum, which may shrink as well as grow.
     @param[in,out] out Output field
     @param[in] u Gauge field (passed first to the kernel so we peel off its reconstruct type)
     @param[in] coeff Overall scale factor
     @param[in] p Paths
  */
  template <template <typename, int, QudaReconstructType> class Kernel>
  void applyPaths(GaugeField &out, const GaugeField &u, real_t coeff, const paths<4> &p)
  {
    if (!out.fixedPointStorage()) {
      instantiate<Kernel>(u, out, coeff, p);
      return;
    }

    GaugeField out_in = out.create_alias();
    auto *max_d = static_cast<float *>(pool_device_malloc(sizeof(float)));
    qudaMemsetAsync(max_d, 0, sizeof(float), device::get_default_stream());
    instantiate<Kernel>(u, out, coeff, p, &out_in, max_d);
    float max_h = 0.0f;
    qudaMemcpy(&max_h, max_d, sizeof(float), qudaMemcpyDeviceToHost);
    pool_device_free(max_d);
    double max = max_h;
    comm_allreduce_max(max); // all ranks must share the scale
    // the float maximum may round down; link_bound_headroom covers that
    out.setLinkBound(max > 0.0 ? max : 1.0);
    instantiate<Kernel>(u, out, coeff, p, &out_in, static_cast<float *>(nullptr));
  }

  void gaugeForce(GaugeField &mom, const GaugeField &u, real_t epsilon, std::vector<int **> &input_path,
                  std::vector<int> &length, std::vector<real_t> &path_coeff, int num_paths, int path_max_length)
  {
    getProfile().TPSTART(QUDA_PROFILE_COMPUTE);
    checkPrecision(mom, u);
    checkLocation(mom, u);
    if (mom.Reconstruct() != QUDA_RECONSTRUCT_10) errorQuda("Reconstruction type %d not supported", mom.Reconstruct());

    paths<4> p(input_path, length, path_coeff, num_paths, path_max_length);

    // mom -= epsilon * antiherm(U * sum_i c_i P_i).  The a priori bound on the update (4/3 |epsilon|
    // sum_i |c_i| for unitary links) is loose, since the anti-hermitian part of U P is small for
    // smooth fields, and would compound over the many gauge force updates of a trajectory, so use
    // two passes (the kernel is ~2.5% of the HISQ fermion force)
    applyPaths<GaugeForce_>(mom, u, epsilon, p);
    p.free();
    getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);
  }

  void gaugePath(GaugeField &out, const GaugeField &u, real_t coeff, std::vector<int **> &input_path,
                 std::vector<int> &length, std::vector<real_t> &path_coeff, int num_paths, int path_max_length)
  {
    getProfile().TPSTART(QUDA_PROFILE_COMPUTE);
    checkPrecision(out, u);
    checkLocation(out, u);
    if (out.Reconstruct() != QUDA_RECONSTRUCT_NO) errorQuda("Reconstruction type %d not supported", out.Reconstruct());

    paths<4> p(input_path, length, path_coeff, num_paths, path_max_length);

    // out += coeff * U * sum_i c_i P_i.  The a priori bound on the update (|coeff| sum_i |c_i| for
    // unitary links) assumes all paths add coherently, so it is loose, and would compound over
    // repeated accumulation into out, so use two passes
    applyPaths<GaugePath>(out, u, coeff, p);
    p.free();
    getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);
  }

} // namespace quda
