#include <math_helper.h>
#include <color_spinor_field_order.h>
#include <random_helper.h>
#include <kernel.h>
#include <spinor_bitpack.h>

namespace quda {

  using namespace colorspinor;

  template <typename real_, int nSpin_, int nColor_, QudaNoiseType noise_>
  struct SpinorNoiseArg : kernel_param<> {
    using real = real_;
    static constexpr int nSpin = nSpin_;
    static constexpr int nColor = nColor_;
    static constexpr QudaFieldOrder order = QUDA_NATIVE_FIELD_ORDER;
    static constexpr QudaNoiseType noise = noise_;
    static_assert(noise == QUDA_NOISE_GAUSS || noise == QUDA_NOISE_UNIFORM, "unsupported noise type");
    /**
       Native fp32 staggered fields use the bit-packed format with BITPACK_SPINOR, which shares an
       exponent across each site, so it can only be written a whole site at a time through the
       native accessor; the generic FieldOrderCB accessor writes IEEE values element by element.
    */
    static constexpr bool bitpack = spinor_bitpack() && nSpin == 1 && nColor == 3 && std::is_same_v<real, float>;
    using V = std::conditional_t<bitpack, typename colorspinor_mapper<real, nSpin, nColor, false, true>::type,
                                 typename colorspinor::FieldOrderCB<real, nSpin, nColor, 1, order>>;
    V v;
    RNGState *rng;
    SpinorNoiseArg(ColorSpinorField &v, RNGState *rng) :
      kernel_param(dim3(v.VolumeCB(), v.SiteSubset(), 1)),
      v(v),
      rng(rng) { }
  };

  template <typename real> // Gauss
  __device__ __host__ inline complex<real> genGauss(RNGState &localState)
  {
    real phi = 2.0 * uniform<real>::rand(localState);
    real radius = uniform<real>::rand(localState);
    radius = sqrt(-log(radius));
    real phi_sin, phi_cos;
    quda::sincospi(phi, &phi_sin, &phi_cos);
    return radius * complex<real>(phi_cos, phi_sin);
  }

  template <typename real> // Uniform
  __device__ __host__ inline complex<real> genUniform(RNGState &localState)
  {
    real x = uniform<real>::rand(localState);
    real y = uniform<real>::rand(localState);
    return complex<real>(x, y);
  }

  template <typename Arg> __device__ __host__ inline auto genNoise(RNGState &localState)
  {
    using real = typename Arg::real;
    if constexpr (Arg::noise == QUDA_NOISE_GAUSS)
      return genGauss<real>(localState);
    else
      return genUniform<real>(localState);
  }

  template <typename Arg> struct NoiseSpinor {
    const Arg &arg;
    constexpr NoiseSpinor(const Arg &arg) : arg(arg) {}
    static constexpr const char* filename() { return KERNEL_FILE; }

    __device__ __host__ void operator()(int x_cb, int parity)
    {
      RNGState localState = arg.rng[parity * arg.threads.x + x_cb];
      if constexpr (Arg::bitpack) {
        // generate the whole site (same random sequence as below), then pack it in one store
        ColorSpinor<typename Arg::real, Arg::nColor, Arg::nSpin> v;
        for (int s = 0; s < Arg::nSpin; s++)
          for (int c = 0; c < Arg::nColor; c++) v(s, c) = genNoise<Arg>(localState);
        arg.v(x_cb, parity) = v;
      } else {
        for (int s = 0; s < Arg::nSpin; s++)
          for (int c = 0; c < Arg::nColor; c++) arg.v(parity, x_cb, s, c) = genNoise<Arg>(localState);
      }
      arg.rng[parity * arg.threads.x + x_cb] = localState;
    }
  };

}
