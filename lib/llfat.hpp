#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <vector>
#include <quda_internal.h>
#include <gauge_field.h>
#include <instantiate.h>
#include <tunable_nd.h>
#include <kernels/llfat.cuh>

namespace quda
{

  template <typename Float, int nColor, QudaReconstructType recon,
            QudaReconstructType recon_out = QUDA_RECONSTRUCT_NO, QudaStaggeredPhase phase_out = QUDA_STAGGERED_PHASE_NO>
  class LongLink : public TunableKernel3D
  {
    LinkArg<Float, nColor, recon, recon_out, phase_out> arg;
    unsigned int minThreads() const { return arg.threads.x; }

  public:
    LongLink(const GaugeField &u, GaugeField &lng, double coeff) : TunableKernel3D(lng, 2, 4), arg(lng, u, coeff)
    {
      strcat(aux, comm_dim_partitioned_string());
      if constexpr (recon_out != QUDA_RECONSTRUCT_NO)
        strcat(aux, recon_out == QUDA_RECONSTRUCT_13 ? ",out_recon=13" : ",out_recon=9");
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

  /**
     @brief Compute the long links into lng, in lng's reconstruct: 18, or 13 or 9 when the input
     is reconstruct 18 or 13.  The compressed outputs are written through the accessors copyGauge uses
  */
  template <typename Float, QudaReconstructType recon>
  void applyLongLink(const GaugeField &u, GaugeField &lng, double coeff)
  {
    if (lng.Reconstruct() == QUDA_RECONSTRUCT_NO) {
      LongLink<Float, 3, recon>(u, lng, coeff);
      return;
    }
    if constexpr (recon == QUDA_RECONSTRUCT_NO || recon == QUDA_RECONSTRUCT_13) {
      if (lng.Reconstruct() == QUDA_RECONSTRUCT_13) {
        if constexpr (is_enabled<QUDA_RECONSTRUCT_13>()) {
          LongLink<Float, 3, recon, QUDA_RECONSTRUCT_13>(u, lng, coeff);
          return;
        }
      } else if (lng.Reconstruct() == QUDA_RECONSTRUCT_9) {
        if constexpr (is_enabled<QUDA_RECONSTRUCT_9>()) {
          if (lng.StaggeredPhase() == QUDA_STAGGERED_PHASE_MILC) {
            LongLink<Float, 3, recon, QUDA_RECONSTRUCT_9, QUDA_STAGGERED_PHASE_MILC>(u, lng, coeff);
            return;
          } else if (lng.StaggeredPhase() == QUDA_STAGGERED_PHASE_NO) {
            LongLink<Float, 3, recon, QUDA_RECONSTRUCT_9>(u, lng, coeff);
            return;
          }
          errorQuda("Staggered phase type %d not supported for reconstruct-9 long links", lng.StaggeredPhase());
        }
      }
    }
    errorQuda("Long-link reconstruct %d not supported for input reconstruct %d", lng.Reconstruct(), u.Reconstruct());
  }

  template <typename Float, int nColor, QudaReconstructType recon> class OneLink : public TunableKernel3D
  {
    LinkArg<Float, nColor, recon> arg;
    GaugeField &fat;
    unsigned int minThreads() const { return arg.threads.x; }

  public:
    OneLink(const GaugeField &u, GaugeField &fat, double coeff, bool accumulate) :
      TunableKernel3D(fat, 2, 4), arg(fat, u, coeff), fat(fat)
    {
      arg.accumulate = accumulate;
      strcat(aux, comm_dim_partitioned_string());
      if (accumulate) strcat(aux, ",accumulate");
      apply(device::get_default_stream());
    }

    void apply(const qudaStream_t &stream)
    {
      TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
      launch<ComputeOneLink>(tp, stream, arg);
    }

    // tuning launches the kernel repeatedly, so an accumulating launch must start from the same fat links
    void preTune()
    {
      if (arg.accumulate) fat.backup();
    }
    void postTune()
    {
      if (arg.accumulate) fat.restore();
    }

    long long flops() const { return 2 * 4 * arg.threads.x * 18; }
    long long bytes() const
    {
      return 2 * 4 * arg.threads.x * (arg.u.Bytes() + (arg.accumulate ? 2 : 1) * arg.link.Bytes());
    }
  };

  template <typename Float, QudaReconstructType recon>
  void applyOneLink(const GaugeField &u, GaugeField &fat, double coeff, bool accumulate)
  {
    OneLink<Float, 3, recon>(u, fat, coeff, accumulate);
  }

  template <typename Float, int nColor, QudaReconstructType recon> class Staple : public TunableKernel3D
  {
    GaugeField &fat;
    GaugeField &staple;
    const GaugeField &mulink;
    const GaugeField &u;
    int nu;
    int mu_map[4];
    int dir1;
    int dir2;
    Float coeff;
    bool save_staple;

    dim3 threads() const
    {
      dim3 t(1, 2, 1);
      for (int d = 0; d < 4; d++) t.x *= (fat.X()[d] + u.X()[d]) / 2;
      t.x /= 2; // account for parity in y dimension
      t.z = (3 - ((dir1 > -1) ? 1 : 0) - ((dir2 > -1) ? 1 : 0));
      return t;
    }
    unsigned int minThreads() const { return threads().x; }

  public:
    Staple(const GaugeField &u, GaugeField &fat, GaugeField &staple, const GaugeField &mulink, int nu, int dir1,
           int dir2, double coeff, bool save_staple) :
      TunableKernel3D(fat, 2, (3 - ((dir1 > -1) ? 1 : 0) - ((dir2 > -1) ? 1 : 0))),
      fat(fat),
      staple(staple),
      mulink(mulink),
      u(u),
      nu(nu),
      dir1(dir1),
      dir2(dir2),
      coeff(static_cast<Float>(coeff)),
      save_staple(save_staple)
    {
      // compute the map for z thread index to mu index in the kernel
      // mu != nu 3 -> n_mu = 3
      // mu != nu != rho 2 -> n_mu = 2
      // mu != nu != rho != sig 1 -> n_mu = 1
      int j = 0;
      for (int i = 0; i < 4; i++) {
        if (i == nu || i == dir1 || i == dir2) continue; // skip these dimensions
        mu_map[j++] = i;
      }
      assert((unsigned)j == threads().z);

      if (mulink.Reconstruct() != QUDA_RECONSTRUCT_12) strcat(aux, ",mulink_recon=12");
      strcat(aux, comm_dim_partitioned_string());
      std::stringstream aux_;
      aux_ << ",nu=" << nu << ",dir1=" << dir1 << ",dir2=" << dir2 << ",save=" << save_staple;
      strcat(aux, aux_.str().c_str());

      apply(device::get_default_stream());
    }

    void apply(const qudaStream_t &stream)
    {
      TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
      if (mulink.Reconstruct() == QUDA_RECONSTRUCT_NO) {
        if (save_staple) {
          StapleArg<Float, nColor, recon, QUDA_RECONSTRUCT_NO, true> arg(fat, staple, mulink, u, coeff, nu, mu_map);
          launch<ComputeStaple>(tp, stream, arg);
        } else {
          StapleArg<Float, nColor, recon, QUDA_RECONSTRUCT_NO, false> arg(fat, staple, mulink, u, coeff, nu, mu_map);
          launch<ComputeStaple>(tp, stream, arg);
        }
      } else if (mulink.Reconstruct() == recon) {
        if (save_staple) {
          StapleArg<Float, nColor, recon, recon, true> arg(fat, staple, mulink, u, coeff, nu, mu_map);
          launch<ComputeStaple>(tp, stream, arg);
        } else {
          StapleArg<Float, nColor, recon, recon, false> arg(fat, staple, mulink, u, coeff, nu, mu_map);
          launch<ComputeStaple>(tp, stream, arg);
        }
      } else {
        errorQuda("Reconstruct %d is not supported\n", u.Reconstruct());
      }
    }

    void preTune()
    {
      fat.backup();
      staple.backup();
    }
    void postTune()
    {
      fat.restore();
      staple.restore();
    }
    long long flops() const { return threads().x * threads().y * threads().z * (4 * 198 + 18 + 36); }
    long long bytes() const
    {
      return (fat.VolumeCB() * fat.Reconstruct() * 2 // fat load/store is only done on interior
              + threads().x * (4 * u.Reconstruct() + 2 * mulink.Reconstruct() + (save_staple ? staple.Reconstruct() : 0)))
        * threads().y * threads().z * u.Precision();
    }
  };

  template <typename Float, QudaReconstructType recon>
  void applyStaple(const GaugeField &u, GaugeField &fat, GaugeField &staple, const GaugeField &mulink, int nu, int dir1,
                   int dir2, double coeff, bool save_staple)
  {
    Staple<Float, 3, recon>(u, fat, staple, mulink, nu, dir1, dir2, coeff, save_staple);
  }

  /** Staged fat-link build, the design of lattice/quda#1677 (QUDA_HISQ_FAT7=1) */
  template <typename Float, int nColor, QudaReconstructType recon, int stage>
  class FatLinkStage : public TunableKernel3D
  {
    FatLinkArg<Float, nColor, recon, stage> arg;
    unsigned int minThreads() const { return arg.threads.x; }

  public:
    FatLinkStage(const GaugeField &u, GaugeField &fat, GaugeField &s3, GaugeField &s5, int mu, const double *coeff) :
      TunableKernel3D(fat, 2, fatLinkStageWidth(stage)), arg(fat, s3, s5, u, mu, coeff)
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
      const long long link = 18 * sizeof(Float), ulink = arg.u.Bytes();
      if (stage == 0) return n * 3 * (4 * ulink + 2 * ulink + link);
      if (stage == 1) return n * 6 * (4 * ulink + 2 * link + link);
      return n * (ulink + 3 * link + 6 * link + 9 * (4 * ulink + 2 * link) + link);
    }
  };

  template <typename Float, QudaReconstructType recon>
  void applyFatLinkStaged(const GaugeField &u, GaugeField &fat, GaugeField &s3, GaugeField &s5, const double *coeff)
  {
    const bool staples = coeff[2] != 0.0 || coeff[3] != 0.0 || coeff[4] != 0.0 || coeff[5] != 0.0;
    const bool five = coeff[3] != 0.0 || coeff[4] != 0.0;
    for (int mu = 0; mu < 4; mu++) {
      if (staples) FatLinkStage<Float, 3, recon, 0>(u, fat, s3, s5, mu, coeff);
      if (five) FatLinkStage<Float, 3, recon, 1>(u, fat, s3, s5, mu, coeff);
      FatLinkStage<Float, 3, recon, 2>(u, fat, s3, s5, mu, coeff);
    }
  }

  /** Fully per-site fat-link build (QUDA_HISQ_FAT7=2) */
  template <typename Float, int nColor, QudaReconstructType recon> class FatLinkPerSite : public TunableKernel3D
  {
    FatLinkPerSiteArg<Float, nColor, recon> arg;
    unsigned int minThreads() const { return arg.threads.x; }

    const bool shared; // QUDA_HISQ_FAT7=3: shared inner staples, six more partial sums in shared memory

    unsigned int sharedBytesPerThread() const override
    {
      return (shared ? 7 : 1) * sizeof(Matrix<complex<typename mapper<Float>::type>, nColor>);
    }
    unsigned int maxSharedBytesPerBlock() const override { return maxDynamicSharedBytesPerBlock(); }
    // the accumulator is a fixed size per thread, and trading shared memory for occupancy never pays
    bool tuneSharedBytes() const override { return false; }
    // the shared variant's partial sums are 7 links per thread: half-warp steps keep all four directions of a site in
    // one block where a warp of sites would not fit (double precision on 96 KB parts)
    int blockStep() const override { return shared ? device::warp_size() / 2 : TunableKernel3D::blockStep(); }
    int blockMin() const override { return shared ? device::warp_size() / 2 : TunableKernel3D::blockMin(); }

    std::vector<std::array<int, 4>> tiles; // candidate tiles, autotuned through aux.x

    /**
       Candidate tiles of sites walked together, for cache locality, scaled to the device.  The x extent is kept
       whole for coalescing; y, z and t take any divisor of the local extent.  We keep tiles whose volume lies
       within [1/4, 8] times the number of sites in flight, and of those, in each power-of-two band of volume, the
       two most compact (least halo out to the three hops a fat link reaches).  The first candidate is no tiling.
    */
    static std::vector<std::array<int, 4>> tileCandidates(const GaugeField &fat)
    {
      const auto &X = fat.X();
      // the kernel is register bound at about 256 threads (64 sites, all four directions) per SM in double
      const double in_flight = device::processor_count() * 64.0 * 8.0 / sizeof(typename mapper<Float>::type);
      const double lo = in_flight / 4, hi = 8 * in_flight;

      std::vector<int> div[4];
      for (int d = 1; d < 4; d++)
        for (int b = 2; b <= X[d]; b++)
          if (X[d] % b == 0) div[d].push_back(b);

      std::map<int, std::vector<std::pair<double, std::array<int, 4>>>> bands;
      for (int bt : div[3])
        for (int bz : div[2])
          for (int by : div[1]) {
            double v = 1.0 * X[0] * by * bz * bt;
            if (v < lo || v > hi) continue;
            double halo = (by + 6.0) * (bz + 6.0) * (bt + 6.0) / (1.0 * by * bz * bt);
            bands[static_cast<int>(std::log2(v / lo))].push_back({halo, {X[0], by, bz, bt}});
          }

      std::vector<std::array<int, 4>> tiles {{X[0], X[1], X[2], X[3]}};
      for (auto &band : bands) {
        auto &c = band.second;
        std::sort(c.begin(), c.end());
        for (auto i = 0u; i < std::min<size_t>(2, c.size()); i++)
          if (std::find(tiles.begin(), tiles.end(), c[i].second) == tiles.end()) tiles.push_back(c[i].second);
      }
      return tiles;
    }

    /** @brief Record candidate i in the tuning parameters: its index in aux.x and its y, z, t extents in aux.y-w */
    void setTileParam(TuneParam &param, int i) const
    {
      param.aux = make_int4(i, tiles[i][1], tiles[i][2], tiles[i][3]);
    }

    bool advanceAux(TuneParam &param) const override
    {
      if (param.aux.x + 1 < static_cast<int>(tiles.size())) {
        setTileParam(param, param.aux.x + 1);
        return true;
      }
      setTileParam(param, 0);
      return false;
    }

    void initTuneParam(TuneParam &param) const override
    {
      TunableKernel3D::initTuneParam(param);
      setTileParam(param, 0);
    }

    void defaultTuneParam(TuneParam &param) const override
    {
      TunableKernel3D::defaultTuneParam(param);
      setTileParam(param, 0);
    }

    std::string paramString(const TuneParam &param) const override
    {
      std::stringstream ps;
      ps << TunableKernel3D::paramString(param) << ", tile=" << arg.X[0] << "x" << param.aux.y << "x" << param.aux.z
         << "x" << param.aux.w;
      return ps.str();
    }

  public:
    FatLinkPerSite(const GaugeField &u, GaugeField &fat, const double *coeff, bool shared = false) :
      TunableKernel3D(fat, 1, 4), arg(fat, u, coeff), shared(shared), tiles(tileCandidates(fat))
    {
      // all four directions of a site in one block: they share most of their links, which then hit in L1, and
      // splitting them would sweep the lattice once per direction
      resizeStep(1, 4);
      strcat(aux, comm_dim_partitioned_string());
      std::stringstream aux_;
      aux_ << ",c3=" << (arg.c3 != 0) << ",c5=" << (arg.c5 != 0) << ",c7=" << (arg.c7 != 0)
           << ",lepage=" << (arg.cL != 0);
      if (shared) aux_ << ",inner=shared";
      strcat(aux, aux_.str().c_str());
      apply(device::get_default_stream());
    }

    void apply(const qudaStream_t &stream)
    {
      TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
      tp.set_max_shared_bytes = true; // allow the shared variant's partial sums above the default per-block limit
      // the tile is read from aux.y-w rather than looked up by index, so a tuned entry stays valid if the candidates change
      const int tile[4] = {arg.X[0], tp.aux.y, tp.aux.z, tp.aux.w};
      arg.setTile(tile);
      if (shared)
        launch<ComputeFatLinkPerSiteShared>(tp, stream, arg);
      else
        launch<ComputeFatLinkPerSite>(tp, stream, arg);
    }

    long long products() const
    {
      return shared ? fatLinkPerSiteSharedProducts(arg.c3, arg.c5, arg.c7, arg.cL) :
                      fatLinkPerSiteProducts(arg.c3, arg.c5, arg.c7, arg.cL);
    }
    long long flops() const { return 1ll * arg.threads.x * 4 * (products() * 198 + 18); }
    // compulsory traffic: each input link read once, each fat link written once
    long long bytes() const { return 1ll * arg.threads.x * 4 * (arg.u.Bytes() + arg.fat.Bytes()); }
  };

  template <typename Float, QudaReconstructType recon>
  void applyFatLinkPerSite(const GaugeField &u, GaugeField &fat, const double *coeff)
  {
    FatLinkPerSite<Float, 3, recon>(u, fat, coeff);
  }

  template <typename Float, QudaReconstructType recon>
  void applyFatLinkPerSiteShared(const GaugeField &u, GaugeField &fat, const double *coeff)
  {
    FatLinkPerSite<Float, 3, recon>(u, fat, coeff, true);
  }

} // namespace quda
