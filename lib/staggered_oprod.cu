#include <staggered_oprod.h>
#include <tunable_nd.h>
#include <instantiate.h>
#include <kernels/staggered_outer_product.cuh>

namespace quda {

  enum OprodKernelType { INTERIOR, EXTERIOR };

  template <typename Float, int nColor, QudaReconstructType recon>
  class StaggeredOprod : public TunableKernel1D {
    using real = typename mapper<Float>::type;
    template <int dim = -1> using Arg = StaggeredOprodArg<Float, nColor, dim>;
    GaugeField &U;
    GaugeField &L;
    const GaugeField &Uin;
    const GaugeField &Lin;
    const ColorSpinorField &inA;
    const ColorSpinorField &inB;
    const int parity;
    const real coeff[2];
    const int nFace;
    float *max;
    OprodKernelType kernel;
    int dir;
    int displacement;
    unsigned int minThreads() const
    {
      return kernel == INTERIOR ? inB.VolumeCB() : displacement * inB.GhostFaceCB()[dir];
    }

  public:
    StaggeredOprod(GaugeField &U, GaugeField &L, const GaugeField &Uin, const GaugeField &Lin, ColorSpinorField &inA,
                   ColorSpinorField &inB, int parity, const double coeff[2], int nFace, float *max) :
      TunableKernel1D(U),
      U(U),
      L(L),
      Uin(Uin),
      Lin(Lin),
      inA(inA),
      inB(inB),
      parity(parity),
      coeff {static_cast<real>(coeff[0]), static_cast<real>(coeff[1])},
      nFace(nFace),
      max(max)
    {
      if (max) strcat(aux, ",max_pass");
      char aux2[TuneKey::aux_n];
      strcpy(aux2, aux);
      kernel = INTERIOR;
      apply(device::get_default_stream());

      for (int i = 3; i >= 0; i--) {
        if (commDimPartitioned(i)) {
          // update parameters for this exterior kernel
          kernel = EXTERIOR;
          dir = i;

          // one and three hop terms
          for (auto hop : std::array<int, 2>{1, 3}) {
            if (hop == 3 && nFace != 3) continue;
            displacement = hop;
            strcpy(aux, aux2);
            strcat(aux, ",dir=");
            u32toa(aux + strlen(aux), dir);
            strcat(aux, ",displacement=");
            u32toa(aux + strlen(aux), displacement);
            apply(device::get_default_stream());
          }
        }
      } // i=3,..,0
    }

    void apply(const qudaStream_t &stream)
    {
      TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());

      if (kernel == INTERIOR) {
        launch<Interior>(tp, stream, Arg<>(U, L, Uin, Lin, inA, inB, parity, displacement, nFace, coeff, max));
      } else if (kernel == EXTERIOR) {
        switch (dir) {
        case 0:
          launch<Exterior>(tp, stream, Arg<0>(U, L, Uin, Lin, inA, inB, parity, displacement, nFace, coeff, max));
          break;
        case 1:
          launch<Exterior>(tp, stream, Arg<1>(U, L, Uin, Lin, inA, inB, parity, displacement, nFace, coeff, max));
          break;
        case 2:
          launch<Exterior>(tp, stream, Arg<2>(U, L, Uin, Lin, inA, inB, parity, displacement, nFace, coeff, max));
          break;
        case 3:
          launch<Exterior>(tp, stream, Arg<3>(U, L, Uin, Lin, inA, inB, parity, displacement, nFace, coeff, max));
          break;
        default: errorQuda("Unexpected direction %d", dir);
        }
      } else {
        errorQuda("Kernel type not supported\n");
      }
    } // apply

    // the max pass stores nothing (and the max is idempotent across tuning trials)
    void preTune()
    {
      if (max) return;
      U.backup();
      if (U.data() != L.data()) L.backup();
    }
    void postTune()
    {
      if (max) return;
      U.restore();
      if (U.data() != L.data()) L.restore();
    }

    long long flops() const { return 0; } // FIXME
    long long bytes() const { return 0; } // FIXME
  }; // StaggeredOprod

  void computeStaggeredOprod(GaugeField &U, GaugeField &L, const GaugeField &Uin, const GaugeField &Lin,
                             ColorSpinorField &inEven, ColorSpinorField &inOdd, int parity, const double coeff[2],
                             int nFace, float *max)
  {
    checkNative(U, L);
    ColorSpinorField &inA = (parity & 1) ? inOdd : inEven;
    ColorSpinorField &inB = (parity & 1) ? inEven : inOdd;

    inB.exchangeGhost((QudaParity)(1-parity), nFace, 0);
    instantiate<StaggeredOprod, ReconstructNone>(U, L, Uin, Lin, inA, inB, parity, coeff, nFace, max);

    inB.bufferIndex = (1 - inB.bufferIndex);
  }

  void computeStaggeredOprod(GaugeField *out[], ColorSpinorField& in, const double coeff[], int nFace)
  {
    if constexpr (is_enabled<QUDA_STAGGERED_DSLASH>()) {
      getProfile().TPSTART(QUDA_PROFILE_COMPUTE);
      if (nFace != 1 && nFace != 3) errorQuda("Invalid nFace=%d", nFace);

      // accumulate the outer products of both parities onto Uin (Lin), storing into out unless max is set
      auto apply = [&](const GaugeField &Uin, const GaugeField &Lin, float *max) {
        GaugeField &L = nFace == 3 ? *out[1] : *out[0];
        if (nFace == 1) {
          computeStaggeredOprod(*out[0], L, Uin, Lin, in.Even(), in.Odd(), 0, coeff, nFace, max);
          double coeff_[2] = {-coeff[0], 0.0}; // need to multiply by -1 on odd sites
          computeStaggeredOprod(*out[0], L, Uin, Lin, in.Even(), in.Odd(), 1, coeff_, nFace, max);
        } else {
          computeStaggeredOprod(*out[0], L, Uin, Lin, in.Even(), in.Odd(), 0, coeff, nFace, max);
          computeStaggeredOprod(*out[0], L, Uin, Lin, in.Even(), in.Odd(), 1, coeff, nFace, max);
        }
      };

      if (!out[0]->fixedPointStorage()) {
        apply(*out[0], nFace == 3 ? *out[1] : *out[0], nullptr);
      } else {
        // Every link is updated exactly once per call, so use two passes: the first computes the largest element
        // of the updated links without storing them, the second stores them with the link bound set to exactly
        // that maximum, reading the previous contents through aliases that keep the old scale.
        GaugeField U_in = out[0]->create_alias();
        GaugeField L_in = nFace == 3 ? out[1]->create_alias() : GaugeField();
        const GaugeField &Lin = nFace == 3 ? L_in : U_in;

        auto *max_d = static_cast<float *>(pool_device_malloc(2 * sizeof(float)));
        qudaMemsetAsync(max_d, 0, 2 * sizeof(float), device::get_default_stream());
        apply(U_in, Lin, max_d);
        float max_h[2];
        qudaMemcpy(max_h, max_d, 2 * sizeof(float), qudaMemcpyDeviceToHost);
        pool_device_free(max_d);

        for (int i = 0; i < (nFace == 3 ? 2 : 1); i++) {
          // all ranks must share the scale (ghost zones are exchanged in fixed point)
          double elem_max = max_h[i];
          comm_allreduce_max(elem_max);
          // the float maximum may round down; link_bound_headroom covers that
          out[i]->setLinkBound(elem_max > 0.0 ? elem_max : 1.0);
        }
        apply(U_in, Lin, nullptr);
      }

      getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);
    } else {
      errorQuda("Staggered Operator has not been built");
    }
  }

} // namespace quda
