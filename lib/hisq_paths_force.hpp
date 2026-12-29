#pragma once

#include <utility>
#include <quda_internal.h>
#include <gauge_field.h>
#include <ks_improved_force.h>
#include <tune_quda.h>
#include <instantiate.h>
#include <tunable_nd.h>
#include <kernels/hisq_paths_force.cuh>

namespace quda
{

  namespace fermion_force
  {

    typedef std::reference_wrapper<GaugeField> GaugeField_ref;

    struct dim_dir_pair {
      int dim, dir;
      static dim_dir_pair make_pair(int signed_dir)
      {
        dim_dir_pair pr = {signed_dir > 3 ? 7 - signed_dir : signed_dir, signed_dir > 3 ? 0 : 1};
        return pr;
      }

      static dim_dir_pair invalid_pair()
      {
        dim_dir_pair pr = {-1, -1};
        return pr;
      }

      int signed_dir() { return is_invalid() ? -1 : ((dir == 1) ? dim : (7 - dim)); }

      bool is_forward() const noexcept { return dir == 1; }
      bool is_backward() const noexcept { return dir == 0; }
      bool is_valid() const noexcept { return (is_forward() || is_backward()) && dim >= 0 && dim < 4; }
      bool is_invalid() const noexcept { return !is_valid(); }
    };

    template <typename Arg> class OneLinkForce : public TunableKernel3D
    {
      Arg &arg;
      const GaugeField &force;
      const GaugeField &link;
      unsigned int minThreads() const override { return arg.threads.x; }

    public:
      OneLinkForce(Arg &arg, const GaugeField &link, const GaugeField &force) :
        TunableKernel3D(link, 2, 4), arg(arg), force(force), link(link)
      {
        strcat(aux, comm_dim_partitioned_string());

        apply(device::get_default_stream());
      }

      void apply(const qudaStream_t &stream) override
      {
        TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
        launch<OneLinkTerm>(tp, stream, arg);
      }

      void preTune() override { force.backup(); }
      void postTune() override { force.restore(); }

      long long flops() const override
      {
        // all four directions are handled in one kernel
        long long adds_per_site = 4ll;
        long long rescales_per_site = 4ll;
        return 2 * arg.threads.x * (18ll * adds_per_site + 18ll * rescales_per_site);
      }

      long long bytes() const override
      {
        long long link_bytes_per_site = 0ll;
        long long cm_bytes_per_site = 4ll * (arg.oProd.Bytes() + 2 * arg.force.Bytes());
        return 2 * arg.threads.x * (link_bytes_per_site + cm_bytes_per_site);
      }
    };

    template <typename Arg> class AllThreeAllLepageLinkForce : public TunableKernel2D
    {
      Arg &arg;
      const GaugeField &force;
      const GaugeField &p3;
      const GaugeField &pMu_next;
      const GaugeField &link;

      const dim_dir_pair sig, mu, mu_next;
      const bool has_lepage;
      unsigned int minThreads() const override { return arg.threads.x; }

      unsigned int sharedBytesPerThread() const override
      {
        return sizeof(Matrix<complex<typename Arg::real>, Arg::nColor>);
      }

      unsigned int maxSharedBytesPerBlock() const override { return maxDynamicSharedBytesPerBlock(); }

    public:
      AllThreeAllLepageLinkForce(Arg &arg, const GaugeField &link, dim_dir_pair sig, dim_dir_pair mu,
                                 dim_dir_pair mu_next, const PathCoefficients<typename Arg::real> &act_path_coeff,
                                 const GaugeField &force, const GaugeField &p3, const GaugeField &pMu_next) :
        TunableKernel2D(link, 2),
        arg(arg),
        force(force),
        p3(p3),
        pMu_next(pMu_next),
        link(link),
        sig(sig),
        mu(mu),
        mu_next(mu_next),
        has_lepage(act_path_coeff.lepage != 0.)
      {
        arg.sig = sig.dim;
        arg.mu = mu.dim;
        arg.mu_next = mu_next.dim;
        arg.compute_lepage = has_lepage ? 1 : 0;

        char aux2[16];
        strcat(aux, comm_dim_partitioned_string());
        strcat(aux, ",sig=");
        strcat(aux, sig.is_forward() ? "+" : "-");
        u32toa(aux2, sig.dim);
        strcat(aux, aux2);
        if (mu.is_valid()) {
          strcat(aux, ",mu=");
          strcat(aux, mu.is_forward() ? "+" : "-");
          u32toa(aux2, mu.dim);
          strcat(aux, aux2);
          if (has_lepage) { strcat(aux, ",lepage"); }
        }
        if (mu_next.is_valid()) {
          strcat(aux, ",mu_next=");
          strcat(aux, mu_next.is_forward() ? "+" : "-");
          u32toa(aux2, mu_next.dim);
          strcat(aux, aux2);
        }

        apply(device::get_default_stream());
      }

      template <int sig, int mu, int mu_next> void instantiate(TuneParam &tp, const qudaStream_t &stream)
      {
        if (has_lepage)
          launch<AllThreeAllLepageLink>(
            tp, stream, FatLinkParam<Arg, sig, mu, mu_next, DIR_IGNORED, DIR_IGNORED, COMPUTE_LEPAGE_YES>(arg));
        else
          launch<AllThreeAllLepageLink>(
            tp, stream, FatLinkParam<Arg, sig, mu, mu_next, DIR_IGNORED, DIR_IGNORED, COMPUTE_LEPAGE_NO>(arg));
      }

      template <int sig, int mu> void instantiate(dim_dir_pair mu_next, TuneParam &tp, const qudaStream_t &stream)
      {
        if (mu_next.is_invalid())
          instantiate<sig, mu, DIR_IGNORED>(tp, stream);
        else if (mu_next.is_forward())
          instantiate<sig, mu, DIR_POSITIVE>(tp, stream);
        else
          instantiate<sig, mu, DIR_NEGATIVE>(tp, stream);
      }

      template <int sig>
      void instantiate(dim_dir_pair mu, dim_dir_pair mu_next, TuneParam &tp, const qudaStream_t &stream)
      {
        if (mu.is_invalid())
          instantiate<sig, DIR_IGNORED>(mu_next, tp, stream);
        else if (mu.is_forward())
          instantiate<sig, DIR_POSITIVE>(mu_next, tp, stream);
        else
          instantiate<sig, DIR_NEGATIVE>(mu_next, tp, stream);
      }

      void instantiate(dim_dir_pair sig, dim_dir_pair mu, dim_dir_pair mu_next, TuneParam &tp, const qudaStream_t &stream)
      {
        if (sig.is_forward())
          instantiate<DIR_POSITIVE>(mu, mu_next, tp, stream);
        else
          instantiate<DIR_NEGATIVE>(mu, mu_next, tp, stream);
      }

      void apply(const qudaStream_t &stream) override
      {
        TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
        tp.set_max_shared_bytes = true; // maximize the shared memory pool
        instantiate(sig, mu, mu_next, tp, stream);
      }

      void preTune() override
      {
        force.backup();
        p3.backup();
        pMu_next.backup();
      }

      void postTune() override
      {
        force.restore();
        p3.restore();
        pMu_next.restore();
      }

      long long flops() const override
      {
        long long multiplies_per_site = 0ll;
        long long adds_per_site = 0ll;
        long long rescales_per_site = 0ll;
        // Three link side link, all Lepage
        if (mu.is_valid()) {
          adds_per_site += 1ll;
          rescales_per_site += 1ll;
          if (has_lepage) {
            multiplies_per_site += 6ll;
            adds_per_site += 2ll;
            rescales_per_site += 2ll;
            if (sig.is_forward()) {
              multiplies_per_site += 2ll;
              adds_per_site += 1ll;
              rescales_per_site += 1ll;
            }
          }
        }
        // Three link middle link
        if (mu_next.is_valid()) {
          multiplies_per_site += 2ll;
          if (sig.is_forward()) {
            multiplies_per_site += 2ll;
            adds_per_site += 1ll;
            rescales_per_site += 1ll;
          }
        }
        return 2 * arg.threads.x * (198ll * multiplies_per_site + 18ll * adds_per_site + 18ll * rescales_per_site);
      }

      long long bytes() const override
      {
        long long link_bytes_per_site = arg.link.Bytes();
        long long cm_bytes_per_site = 0ll;

        // Three link side link, all Lepage
        if (mu.is_valid()) {
          cm_bytes_per_site += arg.p3.Bytes() + 2 * arg.force.Bytes();
          if (has_lepage) {
            link_bytes_per_site += 5 * arg.link.Bytes();
            cm_bytes_per_site += 2 * arg.pMu.Bytes();
            if (sig.is_forward()) {
              link_bytes_per_site += arg.link.Bytes();
              cm_bytes_per_site += 2 * arg.force.Bytes();
            }
          }
        }
        // Three link middle link
        if (mu_next.is_valid()) {
          link_bytes_per_site += arg.link.Bytes();
          cm_bytes_per_site += arg.oProd.Bytes() + arg.pMu_next.Bytes() + arg.p3.Bytes();
          if (sig.is_forward()) {
            link_bytes_per_site += arg.link.Bytes();
            cm_bytes_per_site += 2 * arg.force.Bytes();
          }
        }

        // logic correction
        if (mu_next.is_invalid() && !has_lepage) { link_bytes_per_site -= arg.link.Bytes(); }

        return 2 * arg.threads.x * (link_bytes_per_site + cm_bytes_per_site);
      }
    };

    template <typename Arg> class AllFiveAllSevenLinkForce : public TunableKernel2D
    {
      Arg &arg;
      const GaugeField &force;
      const GaugeField &shortP;
      const GaugeField &p5;
      const GaugeField &pNuMu_next;
      const GaugeField &qNuMu_next;
      const GaugeField &link;

      const dim_dir_pair sig, mu, nu, nu_next;

      unsigned int minThreads() const override { return arg.threads.x; }

      unsigned int sharedBytesPerThread() const override
      {
        return (sig.is_forward() ? 3 : 2) * sizeof(Matrix<complex<typename Arg::real>, Arg::nColor>);
      }

      unsigned int maxSharedBytesPerBlock() const override { return maxDynamicSharedBytesPerBlock(); }

    public:
      AllFiveAllSevenLinkForce(Arg &arg, const GaugeField &link, dim_dir_pair sig, dim_dir_pair mu, dim_dir_pair nu,
                               dim_dir_pair nu_next, const GaugeField &force, const GaugeField &shortP,
                               const GaugeField &P5, const GaugeField &pNuMu_next, const GaugeField &qNuMu_next) :
        TunableKernel2D(link, 2),
        arg(arg),
        force(force),
        shortP(shortP),
        p5(P5),
        pNuMu_next(pNuMu_next),
        qNuMu_next(qNuMu_next),
        link(link),
        sig(sig),
        mu(mu),
        nu(nu),
        nu_next(nu_next)
      {
        arg.sig = sig.dim;
        arg.mu = mu.dim;
        arg.nu = nu.dim;
        arg.nu_next = nu_next.dim;

        if (nu.is_valid()) {
          // rho is the "last" direction that's orthogonal to sig, mu, and nu
          // it's only relevant for the side 5 + All-7 part of the calculation
          for (arg.rho = 0; arg.rho < 4; arg.rho++) {
            if (arg.rho != sig.dim && arg.rho != mu.dim && arg.rho != nu.dim) break;
          }
        } else {
          arg.rho = -1;
        }

        char aux2[16];
        strcat(aux, comm_dim_partitioned_string());
        strcat(aux, ",sig=");
        strcat(aux, sig.is_forward() ? "+" : "-");
        u32toa(aux2, sig.dim);
        strcat(aux, aux2);
        strcat(aux, ",mu=");
        strcat(aux, mu.is_forward() ? "+" : "-");
        u32toa(aux2, mu.dim);
        strcat(aux, aux2);
        if (nu.is_valid()) {
          strcat(aux, ",nu=");
          strcat(aux, nu.is_forward() ? "+" : "-");
          u32toa(aux2, nu.dim);
          strcat(aux, aux2);
        }
        if (nu_next.is_valid()) {
          strcat(aux, ",nu_next=");
          strcat(aux, nu_next.is_forward() ? "+" : "-");
          u32toa(aux2, nu_next.dim);
          strcat(aux, aux2);
        }

        apply(device::get_default_stream());
      }

      template <int sig, int mu, int nu>
      void instantiate(dim_dir_pair nu_next, TuneParam &tp, const qudaStream_t &stream)
      {
        if (nu_next.is_invalid()) {
          launch<AllFiveAllSevenLink>(tp, stream, FatLinkParam<Arg, sig, mu, DIR_IGNORED, nu, DIR_IGNORED>(arg));
        } else if (nu_next.is_forward()) {
          launch<AllFiveAllSevenLink>(tp, stream, FatLinkParam<Arg, sig, mu, DIR_IGNORED, nu, DIR_POSITIVE>(arg));
        } else {
          launch<AllFiveAllSevenLink>(tp, stream, FatLinkParam<Arg, sig, mu, DIR_IGNORED, nu, DIR_NEGATIVE>(arg));
        }
      }

      template <int sig, int mu>
      void instantiate(dim_dir_pair nu, dim_dir_pair nu_next, TuneParam &tp, const qudaStream_t &stream)
      {
        if (nu.is_invalid()) {
          instantiate<sig, mu, DIR_IGNORED>(nu_next, tp, stream);
        } else if (nu.is_forward()) {
          instantiate<sig, mu, DIR_POSITIVE>(nu_next, tp, stream);
        } else {
          instantiate<sig, mu, DIR_NEGATIVE>(nu_next, tp, stream);
        }
      }

      template <int sig>
      void instantiate(dim_dir_pair mu, dim_dir_pair nu, dim_dir_pair nu_next, TuneParam &tp, const qudaStream_t &stream)
      {
        if (mu.is_forward())
          instantiate<sig, DIR_POSITIVE>(nu, nu_next, tp, stream);
        else
          instantiate<sig, DIR_NEGATIVE>(nu, nu_next, tp, stream);
      }

      void instantiate(dim_dir_pair sig, dim_dir_pair mu, dim_dir_pair nu, dim_dir_pair nu_next, TuneParam &tp,
                       const qudaStream_t &stream)
      {
        if (sig.is_forward())
          instantiate<DIR_POSITIVE>(mu, nu, nu_next, tp, stream);
        else
          instantiate<DIR_NEGATIVE>(mu, nu, nu_next, tp, stream);
      }

      void apply(const qudaStream_t &stream) override
      {
        TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
        tp.set_max_shared_bytes = true; // maximize the shared memory pool
        instantiate(sig, mu, nu, nu_next, tp, stream);
      }

      void preTune() override
      {
        force.backup();
        shortP.backup();
        p5.backup();
        pNuMu_next.backup();
        qNuMu_next.backup();
      }

      void postTune() override
      {
        force.restore();
        shortP.restore();
        p5.restore();
        pNuMu_next.restore();
        qNuMu_next.restore();
      }

      long long flops() const override
      {
        long long multiplies_per_site = 0ll;
        long long adds_per_site = 0ll;
        long long rescales_per_site = 0ll;

        // SideFiveAllSeven contribution
        if (nu.is_valid()) {
          multiplies_per_site += 12ll;
          adds_per_site += 6ll;
          rescales_per_site += 6ll;
          if (sig.is_forward()) {
            multiplies_per_site += 4ll;
            adds_per_site += 2ll;
            rescales_per_site += 2ll;
          }
        }

        // MiddleFive contribution
        if (nu_next.is_valid()) {
          multiplies_per_site += 3ll;
          if (sig.is_forward()) {
            multiplies_per_site += 1ll;
            adds_per_site += 1ll;
            rescales_per_site += 1ll;
          }
        }

        return 2 * arg.threads.x * (198ll * multiplies_per_site + 18ll * adds_per_site + 18ll * rescales_per_site);
      }

      long long bytes() const override
      {
        long long link_bytes_per_site = arg.link.Bytes();
        long long cm_bytes_per_site = 0ll;
        if (sig.is_forward()) cm_bytes_per_site += 2 * arg.force.Bytes();

        // SideFiveAllSeven contribution
        if (nu.is_valid()) {
          link_bytes_per_site += 8 * arg.link.Bytes();
          cm_bytes_per_site += 2 * arg.qNuMu.Bytes() + 2 * arg.pNuMu.Bytes() + arg.p5.Bytes() + 2 * arg.shortP.Bytes()
            + 4 * arg.force.Bytes();
          if (sig.is_forward()) cm_bytes_per_site += arg.qNuMu.Bytes() + arg.pNuMu.Bytes();
        }

        // MiddleFive contribution
        if (nu_next.is_valid()) {
          link_bytes_per_site += 3 * arg.link.Bytes();
          cm_bytes_per_site += arg.pMu.Bytes() + arg.p5.Bytes() + arg.pNuMu_next.Bytes() + arg.qNuMu_next.Bytes();
        }

        return 2 * arg.threads.x * (link_bytes_per_site + cm_bytes_per_site);
      }
    };

    /**
       Per-site HISQ staple force (see StaplesPerSite): one thread per (site, sig)
       computes every 1-, 3-, 5-, 7-link and Lepage contribution to force[x][sig]
       (or, if !Arg::full, only the 5- and 7-link ones), with no lattice-wide
       intermediate fields.
    */
    template <typename Arg> class StaplesPerSiteForce : public TunableKernel3D
    {
      Arg &arg;
      const GaugeField &force;
      unsigned int minThreads() const override { return arg.threads.x; }
      unsigned int sharedBytesPerThread() const override
      {
        return sizeof(Matrix<complex<typename Arg::real>, Arg::nColor>);
      }
      unsigned int maxSharedBytesPerBlock() const override { return maxDynamicSharedBytesPerBlock(); }

    public:
      StaplesPerSiteForce(Arg &arg, const GaugeField &link, const GaugeField &force) :
        TunableKernel3D(link, 2, 4), arg(arg), force(force)
      {
        strcat(aux, comm_dim_partitioned_string());
        if (!Arg::full) strcat(aux, ",five_seven");
        strcat(aux, ",tile_t");
        // both parities in a block: thread x_cb of each parity is a neighbouring site, sharing most of its loads
        TunableKernel3D::resizeStep(2, 1);
        apply(device::get_default_stream());
      }

      // a launch takes tens of ms or more, so one timed launch per candidate is enough
      int candidate_iter() const override { return 1; }

      // the site ordering (Arg::set_tile) is tuned in aux.x
      void initTuneParam(TuneParam &param) const override
      {
        TunableKernel3D::initTuneParam(param);
        param.aux.x = 0;
      }

      void defaultTuneParam(TuneParam &param) const override
      {
        TunableKernel3D::defaultTuneParam(param);
        param.aux.x = 0;
      }

      bool advanceAux(TuneParam &param) const override
      {
        do { param.aux.x++; } while (param.aux.x < Arg::n_tile && !arg.tile_valid(param.aux.x));
        if (param.aux.x < Arg::n_tile) return true;
        param.aux.x = 0;
        return false;
      }

      std::string paramString(const TuneParam &param) const override
      {
        return TunableKernel3D::paramString(param) + ", tile=" + std::to_string(param.aux.x);
      }

      void apply(const qudaStream_t &stream) override
      {
        TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
        tp.set_max_shared_bytes = true;
        arg.set_tile(tp.aux.x);
        launch<StaplesPerSite>(tp, stream, arg);
      }

      void preTune() override { force.backup(); }
      void postTune() override { force.restore(); }

      /**
         Matrix multiplies per (site, sig).  X_n over k dims costs 2k (X_{n-1, k-1} + 2).
         5/7-link: middle-link terms 60 + 156, then 160 for each of the six signed e.
         1/3-link and Lepage: 3-link middle 12, Lepage middle 6 x 4, Lepage side 12 per e.
      */
      static constexpr long long multiplies_per_thread
        = 216ll + 6ll * 160ll + (Arg::full ? 12ll + 24ll + 6ll * 12ll : 0ll);

      long long flops() const override
      {
        // every multiply is followed by an accumulate
        return 2ll * arg.threads.x * 4ll * multiplies_per_thread * (198ll + 18ll);
      }

      long long bytes() const override
      {
        // compulsory traffic only: each link, outer product and force element once
        return 2ll * arg.threads.x * 4ll * (arg.link.Bytes() + arg.oProd.Bytes() + 2 * arg.force.Bytes());
      }
    };

    template <typename Float, int nColor, QudaReconstructType recon, QudaStaggeredPhase phase = QUDA_STAGGERED_PHASE_NO>
    struct HisqStaplesForce {
      using real = typename mapper<Float>::type;

      void hisqFiveSeven(GaugeField &newOprod, GaugeField &P3, GaugeField_ref &P5, GaugeField_ref &Pnumu,
                         GaugeField_ref &Qnumu, GaugeField_ref &Pnumu_next, GaugeField_ref &Qnumu_next,
                         const GaugeField &Pmu, const GaugeField &link, const PathCoefficients<real> &act_path_coeff,
                         dim_dir_pair sig_pair, dim_dir_pair mu_pair)
      {

        // unroll the nu loop
        std::vector<dim_dir_pair> nu_vals;
        nu_vals.reserve(4);
        for (int nu = 0; nu < 8; nu++) {
          auto nu_pair = dim_dir_pair::make_pair(nu);
          if (nu_pair.dim == sig_pair.dim || nu_pair.dim == mu_pair.dim) continue;
          nu_vals.emplace_back(nu_pair);
        }

        // first: just MiddleFiveLink
        // In/out: newOprod
        // Out: P5, Pnumu, Qnumu
        // In: Pmu, link
        // Ignored: Pnumu_next, Qnumu_next (since this is MiddleFive only)
        AllFiveAllSevenLinkArg<Float, nColor, recon, phase> middleFiveLinkArg(
          newOprod, P3, Pmu, P5, Pnumu_next, Qnumu_next, Pnumu, Qnumu, link, act_path_coeff);
        AllFiveAllSevenLinkForce<decltype(middleFiveLinkArg)> middleFiveArg(middleFiveLinkArg, link, sig_pair, mu_pair,
                                                                            dim_dir_pair::invalid_pair(), nu_vals[0],
                                                                            newOprod, P3, P5, Pnumu, Qnumu);

        for (int i = 0; i < 3; i++) {
          // next: fully fused kernels
          // In/out: new Oprod, P3 (called shortP), P5
          // In: Pmu, Pnumu, Qnumu, link
          // Out: Pnumu_next, Qnumu_next
          AllFiveAllSevenLinkArg<Float, nColor, recon, phase> allFiveAllSevenLinkArg(
            newOprod, P3, Pmu, P5, Pnumu, Qnumu, Pnumu_next, Qnumu_next, link, act_path_coeff);
          AllFiveAllSevenLinkForce<decltype(allFiveAllSevenLinkArg)> allFiveAllSevenLink(
            allFiveAllSevenLinkArg, link, sig_pair, mu_pair, nu_vals[i], nu_vals[i + 1], newOprod, P3, P5, Pnumu_next,
            Qnumu_next);

          std::swap(Pnumu, Pnumu_next);
          std::swap(Qnumu, Qnumu_next);
        }

        // last: just SideFiveAllSevenLink
        // In/out: newOprod, P3 (called shortP)
        // In: P5, Pnumu, Qnumu, link
        // Out: none
        // Ignored: Pmu, Pnumu_next, Qnumu_next
        AllFiveAllSevenLinkArg<Float, nColor, recon, phase> allSevenSideFiveLinkArg(
          newOprod, P3, Pmu, P5, Pnumu, Qnumu, Pnumu_next, Qnumu_next, link, act_path_coeff);
        AllFiveAllSevenLinkForce<decltype(allSevenSideFiveLinkArg)> allSevenSideFiveLink(
          allSevenSideFiveLinkArg, link, sig_pair, mu_pair, nu_vals[3], dim_dir_pair::invalid_pair(), newOprod, P3, P5,
          Pnumu, Qnumu);
      }

      HisqStaplesForce(const GaugeField &link, GaugeField &P3, GaugeField_ref &Pmu, GaugeField_ref &P5,
                       GaugeField_ref &Pnumu, GaugeField_ref &Qnumu, GaugeField_ref &Pmu_next,
                       GaugeField_ref &Pnumu_next, GaugeField_ref &Qnumu_next, GaugeField &newOprod,
                       const GaugeField &oprod, const double *path_coeff_array, bool do_five_seven = true)
      {
        PathCoefficients<real> act_path_coeff(path_coeff_array);

        {
          // Out: newOprod
          // In: oprod, link
          OneLinkArg<Float, nColor, recon, phase> arg(newOprod, oprod, link, act_path_coeff);
          OneLinkForce<decltype(arg)> oneLink(arg, link, newOprod);
        }

        for (int sig = 0; sig < 8; sig++) {
          auto sig_pair = dim_dir_pair::make_pair(sig);

          // unroll the mu loop
          std::vector<dim_dir_pair> mu_vals;
          mu_vals.reserve(6);
          for (int mu = 0; mu < 8; mu++) {
            auto mu_pair = dim_dir_pair::make_pair(mu);
            if (sig_pair.dim == mu_pair.dim) continue;
            mu_vals.emplace_back(mu_pair);
          }

          // 3-link: middle link only
          // In/out: newOprod
          // Out: (first) Pmu, P3
          // In: oprod, link
          // Ignored: Pmu_next
          AllThreeAllLepageLinkArg<Float, nColor, recon, phase> middleThreeLinkArg(newOprod, P3, oprod, Pmu, Pmu_next,
                                                                                   link, act_path_coeff);
          AllThreeAllLepageLinkForce<decltype(middleThreeLinkArg)> middleThreeLink(
            middleThreeLinkArg, link, sig_pair, dim_dir_pair::invalid_pair(), mu_vals[0], act_path_coeff, newOprod, P3,
            Pmu_next);

          // All 5 and 7 link contributions
          // In/out: newOprod, P3
          // In: Pmu, link
          // Internal only: P5, Pnumu, Qnumu, and the double-buffer flavors
          if (do_five_seven)
            hisqFiveSeven(newOprod, P3, P5, Pnumu, Qnumu, Pnumu_next, Qnumu_next, Pmu_next, link, act_path_coeff,
                          sig_pair, mu_vals[0]);

          for (int i = 0; i < 5; i++) {
            std::swap(Pmu, Pmu_next);

            // Fully fused 3-link and Lepage contributions (when Lepage coeff != 0.)
            // In/out: oProd, P3 (read + overwritten)
            // In: (first) Pmu, oProd, link
            // Out: (second) Pmu
            AllThreeAllLepageLinkArg<Float, nColor, recon, phase> allThreeAllLepageLinkArg(
              newOprod, P3, oprod, Pmu, Pmu_next, link, act_path_coeff);
            AllThreeAllLepageLinkForce<decltype(allThreeAllLepageLinkArg)> allLepageAllThreeLink(
              allThreeAllLepageLinkArg, link, sig_pair, mu_vals[i], mu_vals[i + 1], act_path_coeff, newOprod, P3,
              Pmu_next);

            // All 5 and 7 link contributions, as above
            if (do_five_seven)
              hisqFiveSeven(newOprod, P3, P5, Pnumu, Qnumu, Pnumu_next, Qnumu_next, Pmu_next, link, act_path_coeff,
                            sig_pair, mu_vals[i + 1]);
          }

          std::swap(Pmu, Pmu_next);

          // Side 3-link, fused with Lepage all link when the lepage coeff != 0.
          // In/out: newOprod
          // In: P3, (second) Pmu, link
          // Ignored: (first) Pmu, oProd
          AllThreeAllLepageLinkArg<Float, nColor, recon, phase> allLepageSideThreeLinkArg(
            newOprod, P3, oprod, Pmu, Pmu_next, link, act_path_coeff);
          AllThreeAllLepageLinkForce<decltype(allLepageSideThreeLinkArg)> allLepageSideThreeLink(
            allLepageSideThreeLinkArg, link, sig_pair, mu_vals[5], dim_dir_pair::invalid_pair(), act_path_coeff,
            newOprod, P3, Pmu_next);
        } // sig
      }
    };

    template <typename Float, QudaReconstructType recon, QudaStaggeredPhase phase>
    void hisqStaplesForceImpl(GaugeField &newOprod, const GaugeField &oprod, const GaugeField &link,
                              const double path_coeff_array[6])
    {
      getProfile().TPSTART(QUDA_PROFILE_COMPUTE);
      checkNative(link, oprod, newOprod);
      checkLocation(newOprod, oprod, link);
      checkPrecision(oprod, link, newOprod);

      using real = typename mapper<Float>::type;
      const PathCoefficients<real> act_path_coeff(path_coeff_array);
      const int mode = hisqStaplesGatherMode();

      if (mode == 2) {
        StaplesPerSiteArg<Float, 3, recon, phase> arg(newOprod, oprod, link, act_path_coeff);
        StaplesPerSiteForce<decltype(arg)> staples(arg, link, newOprod);
        getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);
        return;
      }
      const bool per_site_five_seven = mode == 1;

      // create color matrix fields with zero padding
      GaugeFieldParam gauge_param(link);
      gauge_param.reconstruct = QUDA_RECONSTRUCT_NO;
      gauge_param.geometry = QUDA_SCALAR_GEOMETRY;
      gauge_param.setPrecision(gauge_param.Precision(), true);

      auto P3 = GaugeField(gauge_param);
      auto Pmu = GaugeField(gauge_param);
      // need double buffers for these fields to fuse "side link" terms with
      // subsequent "middle link" terms in a different direction
      auto Pmu_next = GaugeField(gauge_param);

      // the 5/7-link temporaries are only needed by the 5/7-link scatter kernels
      auto P5 = per_site_five_seven ? GaugeField() : GaugeField(gauge_param);
      auto Pnumu = per_site_five_seven ? GaugeField() : GaugeField(gauge_param);
      auto Qnumu = per_site_five_seven ? GaugeField() : GaugeField(gauge_param);
      auto Pnumu_next = per_site_five_seven ? GaugeField() : GaugeField(gauge_param);
      auto Qnumu_next = per_site_five_seven ? GaugeField() : GaugeField(gauge_param);

      GaugeField_ref Pmu_ref(Pmu);
      GaugeField_ref P5_ref(P5);
      GaugeField_ref Pnumu_ref(Pnumu);
      GaugeField_ref Qnumu_ref(Qnumu);
      GaugeField_ref Pmu_next_ref(Pmu_next);
      GaugeField_ref Pnumu_next_ref(Pnumu_next);
      GaugeField_ref Qnumu_next_ref(Qnumu_next);

      HisqStaplesForce<Float, 3, recon, phase>(link, P3, Pmu_ref, P5_ref, Pnumu_ref, Qnumu_ref, Pmu_next_ref,
                                               Pnumu_next_ref, Qnumu_next_ref, newOprod, oprod, path_coeff_array,
                                               !per_site_five_seven);

      if (per_site_five_seven) {
        StaplesPerSiteArg<Float, 3, recon, phase, false> arg(newOprod, oprod, link, act_path_coeff);
        StaplesPerSiteForce<decltype(arg)> staples(arg, link, newOprod);
      }

      getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);
    }

    template <typename Arg> class HisqLongForce : public TunableKernel2D
    {

      Arg &arg;
      GaugeField &force;
      const GaugeField &meta;
      unsigned int minThreads() const override { return arg.threads.x; }

    public:
      HisqLongForce(Arg &arg, GaugeField &force, const GaugeField &meta) :
        TunableKernel2D(meta, 2), arg(arg), force(force), meta(meta)
      {
        strcat(aux, comm_dim_partitioned_string());

        apply(device::get_default_stream());
      }

      void apply(const qudaStream_t &stream) override
      {
        TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
        launch<LongLink>(tp, stream, arg);
      }

      void preTune() override { force.backup(); }

      void postTune() override { force.restore(); }

      long long flops() const override
      {
        // all 4 directions
        long long multiplies_per_site = 4ll * 6ll;
        long long adds_per_site = 4ll * 3ll;
        long long rescales_per_site = 4ll;
        return 2 * arg.threads.x * (198ll * multiplies_per_site + 18ll * adds_per_site + 18ll * rescales_per_site);
      }

      long long bytes() const override
      {
        long long link_bytes_per_site = 4ll * (4 * arg.link.Bytes());
        long long cm_bytes_per_site = 4ll * (2 * arg.force.Bytes() + 3 * arg.oProd.Bytes());
        return 2 * arg.threads.x * (link_bytes_per_site + cm_bytes_per_site);
      }
    };

    template <typename Float, int nColor, QudaReconstructType recon, QudaStaggeredPhase phase = QUDA_STAGGERED_PHASE_NO>
    struct HisqLongLinkForce {
      HisqLongLinkForce(const GaugeField &link, GaugeField &newOprod, const GaugeField &oldOprod, double coeff)
      {
        LongLinkArg<Float, nColor, recon, phase> arg(newOprod, link, oldOprod, coeff);
        HisqLongForce<decltype(arg)> longLink(arg, newOprod, link);
      }
    };

    template <typename Float, QudaReconstructType recon, QudaStaggeredPhase phase>
    void hisqLongLinkForceImpl(GaugeField &newOprod, const GaugeField &oldOprod, const GaugeField &link, double coeff)
    {
      getProfile().TPSTART(QUDA_PROFILE_COMPUTE);
      checkNative(link, oldOprod, newOprod);
      checkLocation(newOprod, oldOprod, link);
      checkPrecision(newOprod, link, oldOprod);
      HisqLongLinkForce<Float, 3, recon, phase>(link, newOprod, oldOprod, coeff);
      getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);
    }

    template <typename Arg> class HisqCompleteLinkForce : public TunableKernel2D
    {

      Arg &arg;
      GaugeField &force;
      const GaugeField &meta;
      unsigned int minThreads() const override { return arg.threads.x; }

    public:
      HisqCompleteLinkForce(Arg &arg, GaugeField &force, const GaugeField &meta) :
        TunableKernel2D(meta, 2), arg(arg), force(force), meta(meta)
      {
        strcat(aux, comm_dim_partitioned_string());

        apply(device::get_default_stream());
      }

      void apply(const qudaStream_t &stream) override
      {
        TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
        launch<CompleteForce>(tp, stream, arg);
      }

      void preTune() override { force.backup(); }

      void postTune() override { force.restore(); }

      long long flops() const override
      {
        // all 4 directions
        long long multiplies_per_site = 4ll;
        long long rescales_per_site = 4ll;
        long long antiherm_per_site = 4ll;

        // the flops counts for antiherm_per_site assumes the rescale by 1/2 is fused into the coefficient rescale
        return 2ll * arg.threads.x * (198ll * multiplies_per_site + 18ll * rescales_per_site + 23ll * antiherm_per_site);
      }

      long long bytes() const override
      {
        long long link_bytes_per_site = 4ll * arg.link.Bytes();
        long long cm_bytes_per_site = 4ll * (arg.force.Bytes() + arg.oProd.Bytes());
        return 2 * arg.threads.x * (link_bytes_per_site + cm_bytes_per_site);
      }
    };

    template <typename real, int nColor, QudaReconstructType recon, QudaStaggeredPhase phase = QUDA_STAGGERED_PHASE_NO>
    struct HisqCompleteForce {
      HisqCompleteForce(const GaugeField &link, GaugeField &force)
      {
        CompleteForceArg<real, nColor, recon, phase> arg(force, link);
        HisqCompleteLinkForce<decltype(arg)> completeForce(arg, force, link);
      }
    };

    template <typename Float, QudaReconstructType recon, QudaStaggeredPhase phase>
    void hisqCompleteForceImpl(GaugeField &force, const GaugeField &link)
    {
      getProfile().TPSTART(QUDA_PROFILE_COMPUTE);
      checkNative(link, force);
      checkLocation(force, link);
      checkPrecision(link, force);
      HisqCompleteForce<Float, 3, recon, phase>(link, force);
      getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);
    }

  } // namespace fermion_force

} // namespace quda
