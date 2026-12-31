#include <color_spinor_field_order.h>
#include <multigrid_helper.cuh>
#include <fast_intdiv.h>
#include <array.h>
#include <atomic_helper.h>
#include <kernel.h>

namespace quda
{

  using namespace quda::colorspinor;

  template <int fineColor, int coarseColor> constexpr int coarse_colors_per_thread()
  {
    return coarseColor >= 4 && coarseColor % 4 == 0 ? 4 : 2;
  }

  /**
      Kernel argument struct
  */
  template <typename out_t, typename in_t, typename v_t, int fineSpin_, int fineColor_, int coarseSpin_,
            int coarseColor_, bool from_non_rel_>
  struct RestrictArg : kernel_param<> {
    using real = out_t;
    static constexpr int fineSpin = fineSpin_;
    static constexpr int fineColor = fineColor_;
    static constexpr int coarseSpin = coarseSpin_;
    static constexpr int coarseColor = coarseColor_;
    static constexpr bool from_non_rel = from_non_rel_;

    // disable ghost to reduce arg size
    using F = FieldOrderCB<real, fineSpin, fineColor, 1, QUDA_NATIVE_FIELD_ORDER, in_t, in_t, true, isFixed<in_t>::value>;
    using C = FieldOrderCB<real, coarseSpin, coarseColor, 1, QUDA_NATIVE_FIELD_ORDER, out_t, out_t, true>;
    using V = FieldOrderCB<real, fineSpin, fineColor, coarseColor, QUDA_NATIVE_FIELD_ORDER, v_t>;

    const int_fastdiv n_src;
    C out[MAX_MULTI_RHS];
    F in[MAX_MULTI_RHS];
    const V v;
    const int *fine_to_coarse;
    const spin_mapper<fineSpin, coarseSpin> spin_map;
    const int parity;  // the parity of the input field (if single parity)
    const int nParity; // number of parities of input fine field

    RestrictArg(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in, const ColorSpinorField &v,
                const int *fine_to_coarse, int parity) :
      kernel_param(dim3(in.VolumeCB(), in.SiteSubset() * out.size(),
                        coarseColor / coarse_colors_per_thread<fineColor, coarseColor>())),
      n_src(out.size()),
      v(v),
      fine_to_coarse(fine_to_coarse),
      spin_map(),
      parity(parity),
      nParity(in.SiteSubset())
    {
      if (out.size() > get_max_multi_rhs())
        errorQuda("vector set size %lu greater than max size %d", out.size(), get_max_multi_rhs());
      for (auto i = 0u; i < out.size(); i++) {
        this->out[i] = out[i];
        this->in[i] = in[i];
      }
    }
  };

  /**
     Rotates from the fine-color basis into the coarse-color basis and
     accumulates directly into the spin-coarsened output vector.
  */
  template <typename Out, typename Arg>
  __device__ __host__ inline void rotateCoarseColor(Out &out, const Arg &arg, int src_idx, int parity, int x_cb,
                                                    int coarse_color_block)
  {
    constexpr int coarse_color_per_thread = coarse_colors_per_thread<Arg::fineColor, Arg::coarseColor>();
    constexpr int spin_block_size = spin_mapper<Arg::fineSpin, Arg::coarseSpin>::spin_block_size;
    const int spinor_parity = (arg.nParity == 2) ? parity : 0;
    const int v_parity = (arg.v.Nparity() == 2) ? parity : 0;

    if constexpr (Arg::fineColor == 3) {
      ColorSpinor<typename Arg::real, Arg::fineColor, Arg::fineSpin> in;
      arg.in[src_idx].template load<Arg::fineSpin>(in.data, spinor_parity, x_cb);

      if constexpr (Arg::fineSpin == 4 && Arg::from_non_rel) {
        in.toRel();
        in *= rsqrt(static_cast<typename Arg::real>(2.0));
      }

      if constexpr (spin_block_size == 0) {
        const int cs = arg.spin_map(0, parity);
#pragma unroll
        for (int c = 0; c < Arg::fineColor; c++) {
          const complex<typename Arg::real> in_sc = in(0, c);
#pragma unroll
          for (int coarse_color_local = 0; coarse_color_local < coarse_color_per_thread; coarse_color_local++) {
            const int i = coarse_color_block + coarse_color_local;
            const auto prod = cmac(conj(arg.v(v_parity, x_cb, 0, c, i)), in_sc, complex<typename Arg::real>(0));
            if (cs == 0) {
              out[0 * coarse_color_per_thread + coarse_color_local] += prod;
            } else {
              out[1 * coarse_color_per_thread + coarse_color_local] += prod;
            }
          }
        }
      } else {
#pragma unroll
        for (int s = 0; s < Arg::fineSpin; s++) {
          const int cs = s / spin_block_size;
#pragma unroll
          for (int c = 0; c < Arg::fineColor; c++) {
            const complex<typename Arg::real> in_sc = in(s, c);
#pragma unroll
            for (int coarse_color_local = 0; coarse_color_local < coarse_color_per_thread; coarse_color_local++) {
              const int i = coarse_color_block + coarse_color_local;
              auto &acc = out[cs * coarse_color_per_thread + coarse_color_local];
              acc = cmac(conj(arg.v(v_parity, x_cb, s, c, i)), in_sc, acc);
            }
          }
        }
      }
    } else {
#pragma unroll
      for (int s = 0; s < Arg::fineSpin; s++) {
        const int cs = (spin_block_size == 0) ? 0 : (s / spin_block_size);
#pragma unroll 4
        for (int c = 0; c < Arg::fineColor; c++) {
          const complex<typename Arg::real> in_sc = arg.in[src_idx](spinor_parity, x_cb, s, c);
#pragma unroll
          for (int coarse_color_local = 0; coarse_color_local < coarse_color_per_thread; coarse_color_local++) {
            const int i = coarse_color_block + coarse_color_local;
            auto &acc = out[cs * coarse_color_per_thread + coarse_color_local];
            acc = cmac(conj(arg.v(v_parity, x_cb, s, c, i)), in_sc, acc);
          }
        }
      }
    }
  }

  template <typename Arg> struct Restrictor {
    static constexpr int coarse_color_per_thread = coarse_colors_per_thread<Arg::fineColor, Arg::coarseColor>();
    using real = typename Arg::real;
    using vector = array<complex<real>, Arg::coarseSpin * coarse_color_per_thread>;
    const Arg &arg;
    constexpr Restrictor(const Arg &arg) : arg(arg) { }
    static constexpr const char *filename() { return KERNEL_FILE; }

    __device__ __host__ inline void operator()(int x_cb, int src_parity, int coarse_color_thread)
    {
      const int src_idx = src_parity % arg.n_src;
      const int parity = (arg.nParity == 2) ? (src_parity / arg.n_src) : arg.parity;
      const int coarse_color_block = coarse_color_thread * coarse_color_per_thread;

      vector val {0};
      rotateCoarseColor(val, arg, src_idx, parity, x_cb, coarse_color_block);

      const int x = parity * arg.in[src_idx].VolumeCB() + x_cb;
      const int x_coarse = arg.fine_to_coarse[x];

      bool do_write = true;
#if defined(__CUDA_ARCH__)
      // Coalesce adjacent fine sites in the same warp that map to the same coarse site
      // before issuing L2 atomicAdd, cutting atomic traffic by 2x-4x.
      if (target::block_dim().x >= 32 && (target::block_dim().x & 31) == 0) {
        const unsigned active = __activemask();
        const int lane = target::thread_idx().x & 31;

        const int peer1 = __shfl_xor_sync(active, x_coarse, 1);
        const bool match1 = ((active >> (lane ^ 1)) & 1u) && (peer1 == x_coarse);
#pragma unroll
        for (int k = 0; k < Arg::coarseSpin * coarse_color_per_thread; k++) {
          const real r = __shfl_xor_sync(active, val[k].real(), 1);
          const real im = __shfl_xor_sync(active, val[k].imag(), 1);
          if (match1 && (lane & 1) == 0) { val[k] += complex<real>(r, im); }
        }
        if (match1 && (lane & 1) != 0) { do_write = false; }

        const int peer2 = __shfl_xor_sync(active, x_coarse, 2);
        const bool peer2_writes = __shfl_xor_sync(active, static_cast<int>(do_write), 2) != 0;
        const bool match2 = ((active >> (lane ^ 2)) & 1u) && do_write && peer2_writes && (peer2 == x_coarse);
#pragma unroll
        for (int k = 0; k < Arg::coarseSpin * coarse_color_per_thread; k++) {
          const real r = __shfl_xor_sync(active, val[k].real(), 2);
          const real im = __shfl_xor_sync(active, val[k].imag(), 2);
          if (match2 && (lane & 2) == 0) { val[k] += complex<real>(r, im); }
        }
        if (match2 && (lane & 2) != 0) { do_write = false; }
      }
#endif

      if (do_write) {
        const int parity_coarse = static_cast<index_t>(x_coarse) >= arg.out[src_idx].VolumeCB() ? 1 : 0;
        const int x_coarse_cb = x_coarse - parity_coarse * arg.out[src_idx].VolumeCB();

#pragma unroll
        for (int s = 0; s < Arg::coarseSpin; s++) {
#pragma unroll
          for (int coarse_color_local = 0; coarse_color_local < coarse_color_per_thread; coarse_color_local++) {
            const int v = coarse_color_block + coarse_color_local;
            const auto &cval = val[s * coarse_color_per_thread + coarse_color_local];
            atomic_fetch_add(arg.out[src_idx](parity_coarse, x_coarse_cb, s, v).data(), cval);
          }
        }
      }
    }
  };
} // namespace quda
