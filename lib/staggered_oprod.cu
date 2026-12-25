#include <staggered_oprod.h>
#include <dslash_quda.h>
#include <tunable_nd.h>
#include <instantiate.h>
#include <kernels/staggered_outer_product.cuh>

namespace quda {

  enum OprodKernelType { INTERIOR, EXTERIOR };

  using oprod_coeff_t = std::vector<std::array<std::array<double, 2>, 2>>;

  template <typename Float, int nColor, QudaReconstructType recon> class StaggeredOprod : public TunableKernel3D
  {
    template <int dim = -1> using Arg = StaggeredOprodArg<Float, nColor, dim>;
    GaugeField &U;
    GaugeField &L;
    cvector_ref<const ColorSpinorField> &in;
    const ColorSpinorField &halo;
    const oprod_coeff_t &coeff;
    const int nFace;
    OprodKernelType kernel;
    int dir;
    int displacement;
    unsigned int minThreads() const override
    {
      return kernel == INTERIOR ? in.VolumeCB() : displacement * halo.getDslashConstant().ghostFaceCB[dir];
    }

  public:
    StaggeredOprod(GaugeField &U, GaugeField &L, cvector_ref<const ColorSpinorField> &in, const ColorSpinorField &halo,
                   const oprod_coeff_t &coeff, int nFace) :
      TunableKernel3D(U, 2, 4), U(U), L(L), in(in), halo(halo), coeff(coeff), nFace(nFace)
    {
      setRHSstring(aux, in.size());
      char aux2[TuneKey::aux_n];
      strcpy(aux2, aux);
      kernel = INTERIOR;
      apply(device::get_default_stream());

      resizeVector(2, 1);
      for (int i = 3; i >= 0; i--) {
        if (commDimPartitioned(i)) {
          // update parameters for this exterior kernel
          kernel = EXTERIOR;
          dir = i;

          // one and three hop terms
          for (auto hop : std::array<int, 2> {1, 3}) {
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

    void apply(const qudaStream_t &stream) override
    {
      TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());

      if (kernel == INTERIOR) {
        launch<Interior>(tp, stream, Arg<>(U, L, in, halo, displacement, nFace, coeff));
      } else if (kernel == EXTERIOR) {
        switch (dir) {
        case 0: launch<Exterior>(tp, stream, Arg<0>(U, L, in, halo, displacement, nFace, coeff)); break;
        case 1: launch<Exterior>(tp, stream, Arg<1>(U, L, in, halo, displacement, nFace, coeff)); break;
        case 2: launch<Exterior>(tp, stream, Arg<2>(U, L, in, halo, displacement, nFace, coeff)); break;
        case 3: launch<Exterior>(tp, stream, Arg<3>(U, L, in, halo, displacement, nFace, coeff)); break;
        default: errorQuda("Unexpected direction %d", dir);
        }
      } else {
        errorQuda("Kernel type not supported\n");
      }
    } // apply

    void preTune() override
    {
      U.backup();
      if (U.data() != L.data()) L.backup();
    }
    void postTune() override
    {
      U.restore();
      if (U.data() != L.data()) L.restore();
    }

    /**
       @return The number of output links updated by the kernel, split into one-hop links (first) and
       three-hop links (second).  The interior kernel updates the links whose neighbours are on this
       process, and an exterior kernel the links in direction dir whose neighbours are in its halo.
     */
    std::pair<long long, long long> links() const
    {
      if (kernel == EXTERIOR) {
        long long n = 2ll * displacement * halo.getDslashConstant().ghostFaceCB[dir];
        return displacement == 1 ? std::make_pair(n, 0ll) : std::make_pair(0ll, n);
      }
      long long volume = 2ll * in.VolumeCB();
      std::pair<long long, long long> n = {0, 0};
      for (int d = 0; d < 4; d++) {
        long long x = U.X()[d] - 2 * U.R()[d];
        long long p = commDimPartitioned(d) ? 1 : 0;
        n.first += volume * (x - p) / x;
        if (nFace == 3) n.second += volume * std::max(x - 3 * p, 0ll) / x;
      }
      return n;
    }

    // per field: an outer product (Nc^2 complex multiplies), its scaling by the real coefficient
    // and the accumulation (2 Nc^2 real flops each)
    long long flops() const override
    {
      auto [n1, n3] = links();
      return (n1 + n3) * in.size() * (6 * nColor * nColor + 2 * nColor * nColor + 2 * nColor * nColor);
    }

    // each link is read and written once; each field's vectors at the site and at its neighbour are read
    long long bytes() const override
    {
      auto [n1, n3] = links();
      long long link_bytes = 2 * (2 * nColor * nColor) * U.Precision();
      long long vector_bytes = 2 * nColor * in.Precision();
      if (kernel == EXTERIOR) return (n1 + n3) * (link_bytes + in.size() * 2 * vector_bytes);
      // the site vector is read for the one-hop link and reused for the three-hop link
      return n1 * (link_bytes + in.size() * 2 * vector_bytes) + n3 * (link_bytes + in.size() * vector_bytes);
    }
  };

  /**
     @brief Exchange the halos of a batch of fields, nFace deep, into the batched halo field
     halo.  The halo is left in the receive buffer of the current buffer index.
   */
  static void exchangeGhost(const ColorSpinorField &halo, cvector_ref<const ColorSpinorField> &v, int nFace)
  {
    // this sets the communications pattern for the packing kernel
    int comms[QUDA_MAX_DIM]
      = {commDimPartitioned(0), commDimPartitioned(1), commDimPartitioned(2), commDimPartitioned(3)};
    setPackComms(comms);

    qudaDeviceSynchronize();

    MemoryLocation location[2 * QUDA_MAX_DIM] = {Device, Device, Device, Device, Device, Device, Device, Device};
    halo.pack(nFace, 0, 0, device::get_default_stream(), location, Device, false, 0.0, 0.0, 0.0, 0, v);

    qudaDeviceSynchronize();

    for (int i = 3; i >= 0; i--) {
      if (commDimPartitioned(i)) halo.gather(2 * i, device::get_stream(2 * i));
    }

    qudaDeviceSynchronize();
    comm_barrier();

    for (int i = 3; i >= 0; i--) {
      if (commDimPartitioned(i)) halo.commsStart(2 * i, device::get_stream(2 * i));
    }

    for (int i = 3; i >= 0; i--) {
      if (commDimPartitioned(i)) {
        halo.commsWait(2 * i, device::get_stream(2 * i));
        halo.scatter(2 * i, device::get_stream(2 * i));
      }
    }

    qudaDeviceSynchronize();
  }

  /**
     @brief Add the outer products of both parities of a batch of full quark fields to U (one
     hop) and L (three hops), field i with coefficients coeff[i][parity][hop]
   */
  static void computeStaggeredOprod(GaugeField &U, GaugeField &L, cvector_ref<const ColorSpinorField> &in,
                                    const oprod_coeff_t &coeff, int nFace)
  {
    if (in.size() > get_max_multi_rhs()) {
      for (auto i = 0u; i < in.size(); i += get_max_multi_rhs()) {
        auto n = std::min<size_t>(get_max_multi_rhs(), in.size() - i);
        computeStaggeredOprod(U, L, {in.begin() + i, in.begin() + i + n}, {coeff.begin() + i, coeff.begin() + i + n},
                              nFace);
      }
      return;
    }

    checkNative(U, L);
    checkNative(in);
    checkPrecision(U, L, in);
    for (auto f : {&U, &L}) {
      int r_sum = 0;
      for (int d = 0; d < 4; d++) {
        if (f->X()[d] - 2 * f->R()[d] != U.X()[d] - 2 * U.R()[d])
          errorQuda("Outer-product fields hold different lattices in dimension %d", d);
        r_sum += f->R()[d];
      }
      if (r_sum % 2) errorQuda("Odd total extension %d of an outer-product field is not supported", r_sum);
    }
    if (in.SiteSubset() != QUDA_FULL_SITE_SUBSET) errorQuda("The outer product needs full quark fields");
    {
      size_t interior = 1;
      for (int d = 0; d < 4; d++) interior *= U.X()[d] - 2 * U.R()[d];
      if (interior != 2 * in.VolumeCB()) errorQuda("Outer-product field interior does not match the quark field");
    }

    // one halo exchange of both parities of all the fields
    auto halo = ColorSpinorField::create_comms_batch(in, nFace, false);
    getProfile().TPSTART(QUDA_PROFILE_COMMS);
    exchangeGhost(halo, in, nFace);
    getProfile().TPSTOP(QUDA_PROFILE_COMMS);

    getProfile().TPSTART(QUDA_PROFILE_COMPUTE);
    instantiate<StaggeredOprod, ReconstructNone>(U, L, in, halo, coeff, nFace);
    getProfile().TPSTOP(QUDA_PROFILE_COMPUTE);

    ColorSpinorField::bufferIndex = (1 - ColorSpinorField::bufferIndex);
  }

  void computeStaggeredOprod(GaugeField *out[], cvector_ref<const ColorSpinorField> &in,
                             const std::vector<std::array<double, 2>> &coeff, int nFace)
  {
    if constexpr (is_enabled<QUDA_STAGGERED_DSLASH>()) {
      if (coeff.size() != in.size()) errorQuda("%lu coefficients given for %lu fields", coeff.size(), in.size());
      oprod_coeff_t coeff_(in.size());
      for (auto i = 0u; i < in.size(); i++) {
        if (nFace == 1) {
          // need to multiply by -1 on odd sites
          coeff_[i] = {{{coeff[i][0], coeff[i][1]}, {-coeff[i][0], 0.0}}};
        } else if (nFace == 3) {
          coeff_[i] = {{{coeff[i][0], coeff[i][1]}, {coeff[i][0], coeff[i][1]}}};
        } else {
          errorQuda("Invalid nFace=%d", nFace);
        }
      }
      computeStaggeredOprod(*out[0], nFace == 3 ? *out[1] : *out[0], in, coeff_, nFace);
    } else {
      errorQuda("Staggered Operator has not been built");
    }
  }

  void computeStaggeredOprod(GaugeField *out[], ColorSpinorField &in, const double coeff[], int nFace)
  {
    computeStaggeredOprod(out, cvector_ref<const ColorSpinorField>(in), {{coeff[0], coeff[1]}}, nFace);
  }

} // namespace quda
