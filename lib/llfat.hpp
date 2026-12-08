#pragma once

#include <quda_internal.h>
#include <gauge_field.h>
#include <instantiate.h>
#include <tunable_nd.h>
#include <kernels/llfat.cuh>

namespace quda
{

  template <typename Float, int nColor, QudaReconstructType recon> class LongLink : public TunableKernel3D
  {
    LinkArg<Float, nColor, recon> arg;
    unsigned int minThreads() const { return arg.threads.x; }

  public:
    LongLink(const GaugeField &u, GaugeField &lng, double coeff) : TunableKernel3D(lng, 2, 4), arg(lng, u, coeff)
    {
      strcat(aux, comm_dim_partitioned_string());
      apply(device::get_default_stream());
    }

    void apply(const qudaStream_t &stream)
    {
      TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
      launch<ComputeLongLink>(tp, stream, arg);
    }

    long long flops() const { return 2 * 4 * arg.threads.x * 198; }
    long long bytes() const { return 2 * 4 * arg.threads.x * (3 * arg.u.Bytes() + arg.link.Bytes()); }
  };

  template <typename Float, QudaReconstructType recon>
  void applyLongLink(const GaugeField &u, GaugeField &lng, double coeff)
  {
    LongLink<Float, 3, recon>(u, lng, coeff);
  }

  template <typename Float, int nColor, QudaReconstructType recon, int stage>
  class FatLinkStage : public TunableKernel3D
  {
    FatLinkArg<Float, nColor, recon, stage> arg;
    const GaugeField &u;
    unsigned int minThreads() const { return arg.threads.x; }

  public:
    FatLinkStage(const GaugeField &u, GaugeField &fat, GaugeField &s3, GaugeField &s5, int mu, const double *coeff) :
      TunableKernel3D(fat, 2, fatLinkStageWidth(stage)), arg(fat, s3, s5, u, mu, coeff), u(u)
    {
      strcat(aux, comm_dim_partitioned_string());
      std::stringstream aux_;
      aux_ << ",stage=" << stage << ",mu=" << mu;
      if (stage == 2) aux_ << ",lepage=" << (coeff[5] != 0.0) << ",seven=" << (coeff[4] != 0.0);
      strcat(aux, aux_.str().c_str());
      apply(device::get_default_stream());
    }

    void apply(const qudaStream_t &stream)
    {
      TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
      launch<ComputeFatLink>(tp, stream, arg);
    }

    // each stage overwrites its output, so tuning needs no backup
    long long flops() const
    {
      const long long staple = 4 * 198 + 18;
      const long long n = 2ll * arg.threads.x;
      if (stage == 0) return n * 3 * staple;
      if (stage == 1) return n * 6 * staple;
      return n * (9 * staple + 10 * 36);
    }
    long long bytes() const
    {
      const long long n = 2ll * arg.threads.x;
      const long long link = 18 * sizeof(Float), ulink = u.Reconstruct() * sizeof(Float);
      if (stage == 0) return n * 3 * (4 * ulink + 2 * ulink + link);
      if (stage == 1) return n * 6 * (4 * ulink + 2 * link + link);
      return n * (ulink + 3 * link + 6 * link + 9 * (4 * ulink + 2 * link) + link);
    }
  };

  template <typename Float, QudaReconstructType recon>
  void applyFatLink(const GaugeField &u, GaugeField &fat, GaugeField &s3, GaugeField &s5, const double *coeff)
  {
    const bool staples = coeff[2] != 0.0 || coeff[3] != 0.0 || coeff[4] != 0.0 || coeff[5] != 0.0;
    const bool five = coeff[3] != 0.0 || coeff[4] != 0.0;
    for (int mu = 0; mu < 4; mu++) {
      if (staples) FatLinkStage<Float, 3, recon, 0>(u, fat, s3, s5, mu, coeff);
      if (five) FatLinkStage<Float, 3, recon, 1>(u, fat, s3, s5, mu, coeff);
      FatLinkStage<Float, 3, recon, 2>(u, fat, s3, s5, mu, coeff);
    }
  }

} // namespace quda
