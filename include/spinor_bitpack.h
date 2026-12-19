#pragma once

#include <limits>
#include <cstring>
#include <type_traits>
#include <math_helper.h>

namespace quda {

#ifdef BITPACK_SPINOR
  constexpr bool spinor_bitpack() { return true; }
#else
  constexpr bool spinor_bitpack() { return false; }
#endif

  union float_structure {
    float f;
    struct float32 {
      unsigned int mantissa : 23;
      unsigned int exponent : 8;
      unsigned int sign     : 1;
    } s;
  };

  /**
     @return 2^k as a double, for k within the normal exponent range, by constructing its bits
  */
  __host__ __device__ inline double pow2_double(int k)
  {
    const unsigned long long bits = static_cast<unsigned long long>(k + 1023) << 52;
    double d;
    memcpy(&d, &bits, sizeof(d));
    return d;
  }

  template <unsigned int B, typename T> __host__ __device__ T signextend(const T x)
  {
    static_assert(std::is_signed_v<T>, "Cannot sign extend an unsigned type");
    struct {T x:B;} s;
    s.x = x;
    return s.x;
  }

  /**
     @brief Helper function that returns the required scale factor
     (necessary given lack of constexpr pow function)
     @tparam bitwidth The bitwidth we are seeking to pack to
     @return The required scale factor, which corresponds to the
     maximum value (2^(bitwidth-1) -1)
  */
  template <unsigned int bitwidth> constexpr auto get_scale();
  template<> constexpr auto get_scale<20>() { return 524287; } // 2^19-1
  template<> constexpr auto get_scale<24>() { return 8388607; } // 2^23-1
  template<> constexpr auto get_scale<25>() { return 16777215; } // 2^24-1
  template<> constexpr auto get_scale<30>() { return 536870911; } // 2^29 - 1
  template<> constexpr auto get_scale<31>() { return 1073741823; } // 2^30 - 1

  template <unsigned int> struct spinor_packed;

  /**
     packed 20-bit 3 component complex vector
  */
  template <> struct alignas(16) spinor_packed<20> {
    static constexpr unsigned int bitwidth = 20;
    static constexpr float scale = get_scale<bitwidth>();

    // 32 bits
    unsigned int a_re : 20;
    unsigned int a_im_hi : 12;

    // 32 bits
    unsigned int a_im_lo : 8;
    unsigned int b_re : 20;
    unsigned int b_im_hi : 4;

    // 32 bits
    unsigned int b_im_lo : 16;
    unsigned int c_re_hi : 16;

    // 32 bits
    unsigned int c_re_lo : 4;
    unsigned int c_im : 20;
    unsigned int exponent : 8;

    spinor_packed() = default;
    template <typename spinor> __host__ __device__ spinor_packed(const spinor &in) { pack(in); }

    /**
       @brief Pack a 3 component complex vector into this
       @param[in] in The input vector we which to pack
    */
    template <typename spinor> __host__ __device__ inline void pack(const spinor &in)
    {
      // find the max
      float max[2] = {fabsf(in[0].real()), fabsf(in[0].imag())};
#pragma unroll
      for (int i = 1; i < 3; i++) {
        max[0] = fmaxf(max[0], fabsf(in[i].real()));
        max[1] = fmaxf(max[1], fabsf(in[i].imag()));
      }
      max[0] = fmaxf(max[0], max[1]);

      // ensures correct max covers all values if input vector is higher precision
      if (sizeof(in[0].real()) > sizeof(float)) max[0] += max[0] * std::numeric_limits<float>::epsilon();

      // compute rounded up exponent for rescaling
      float_structure fs;
      fs.f = fdivide(max[0], scale);
      fs.s.exponent++;
      fs.s.mantissa = 0;
      exponent = fs.s.exponent;

      // negate the exponent to avoid the division below
      fs.s.exponent = -(fs.s.exponent - 127) + 127;

      // rescale and convert to integer
      int vs[6];
#pragma unroll
      for (int i = 0; i < 3; i++) {
        vs[2 * i + 0] = lrint(in[i].real() * fs.f);
        vs[2 * i + 1] = lrint(in[i].imag() * fs.f);
      }

      unsigned int vu[6];
#pragma unroll
      for (int i = 0; i < 6; i++) memcpy(vu + i, vs + i, sizeof(int));

      // split into required bitfields
      a_re = vu[0];
      a_im_hi = vu[1] >> 8;

      a_im_lo = vu[1] & 255;
      b_re = vu[2];
      b_im_hi = vu[3] >> 16;

      b_im_lo = vu[3] & 65535;
      c_re_hi = vu[4] >> 4;

      c_re_lo = vu[4] & 15;
      c_im = vu[5];
    }

    /**
       @brief Unpack into a 3-component complex vector
       @param[out] out The resulting unpacked complex vector
    */
    template <typename spinor> __host__ __device__ inline void unpack(spinor &v)
    {
      // reconstruct 20-bit numbers
      unsigned int vu[6];
      vu[0] = a_re;
      vu[1] = (a_im_hi << 8) + a_im_lo;
      vu[2] = b_re;
      vu[3] = (b_im_hi << 16) + b_im_lo;
      vu[4] = (c_re_hi << 4) + c_re_lo;
      vu[5] = c_im;

      // convert to signed
      int vs[6];
#pragma unroll
      for (int i = 0; i < 6; i++) memcpy(vs + i, vu + i, sizeof(int));

      // signed extend to 32 bits and rescale
      float_structure fs;
      fs.f = 0;
      fs.s.exponent = exponent;

      using real = decltype(v[0].real());
#pragma unroll
      for (int i = 0; i < 3; i++) {
        v[i].real(static_cast<real>(signextend<bitwidth>(vs[2 * i + 0])) * fs.f);
        v[i].imag(static_cast<real>(signextend<bitwidth>(vs[2 * i + 1])) * fs.f);
      }
    }

  };

  /**
     packed 30-bit 3 component complex vector.  The six components are
     integer multiples of a per-site step (1 + m/16) 2^e, with an 8-bit
     exponent e and a 4-bit mantissa m held in the two spare bits of each
     word, so the largest component always uses at least 94% of the 30-bit
     range (a power-of-two step would leave up to half of it unused).  The
     power-of-two step (m = 0) is used instead whenever it stores all six
     components exactly, so fp32 data and data already at this precision
     round trip exactly.
  */
  template <> struct spinor_packed<30> {
    static constexpr unsigned int bitwidth = 30;
    static constexpr float scale = static_cast<float>(get_scale<bitwidth>()); // 2^29 - 1 rounds to 2^29

    // 32 bits
    unsigned int a_re : bitwidth;
    unsigned int exponent0: 2;

    // 32 bits
    unsigned int a_im : bitwidth;
    unsigned int exponent1: 2;

    // 32 bits
    unsigned int b_re : bitwidth;
    unsigned int exponent2: 2;

    // 32 bits
    unsigned int b_im : bitwidth;
    unsigned int exponent3: 2;

    // 32 bits
    unsigned int c_re : bitwidth;
    unsigned int mantissa0 : 2;

    // 32 bits
    unsigned int c_im : bitwidth;
    unsigned int mantissa1 : 2;

    /** The number of mantissa bits of the step */
    static constexpr unsigned int mantissa_bits = 4;

    // compiler generated constructor fails to zero-initialize, leading to warnings, so need to make one
    constexpr spinor_packed() :
      a_re(0),
      exponent0(0),
      a_im(0),
      exponent1(0),
      b_re(0),
      exponent2(0),
      b_im(0),
      exponent3(0),
      c_re(0),
      mantissa0(0),
      c_im(0),
      mantissa1(0)
    {
    }

    template <typename spinor> __host__ __device__ spinor_packed(const spinor &in) { pack(in); }

    /**
       @brief Pack a 3 component complex vector into this
       @param[in] in The input vector we which to pack
    */
    template <typename spinor>  __host__ __device__ inline void pack(const spinor &in)
    {
      // find the max
      float max[2] = {fabsf(in[0].real()), fabsf(in[0].imag())};
#pragma unroll
      for (int i = 1; i < 3; i++) {
        max[0] = fmaxf(max[0], fabsf(in[i].real()));
        max[1] = fmaxf(max[1], fabsf(in[i].imag()));
      }
      max[0] = fmaxf(max[0], max[1]);

      // The step is max / scale rounded up to a float with mantissa_bits mantissa bits.  The 2^-20 margin covers
      // the rounding of max to float above, of this product and of its conversion to float, so no component can
      // exceed scale.  Truncating to mantissa_bits and adding one unit in that place rounds up, carrying into the
      // exponent when the mantissa overflows; the step is kept a normal float.
      constexpr unsigned int low = 23 - mantissa_bits;
      constexpr double max_to_step = (1.0 + 0x1p-20) / scale;
      float_structure fs;
      fs.f = static_cast<float>(static_cast<double>(max[0]) * max_to_step);
      unsigned int bits;
      memcpy(&bits, &fs.f, sizeof(bits));
      unsigned int bits_pow2 = ((bits >> 23) + 1) << 23; // the power-of-two step
      bits = ((bits >> low) + 1) << low;
      if (bits < (1u << 23)) bits = 1u << 23; // keep the step a normal float
      if (bits_pow2 < (1u << 23)) bits_pow2 = 1u << 23;

      // A step with a nonzero mantissa contains an odd factor, so data already on a power-of-two grid (fp32 values
      // within 6 binades of the site max, or narrower bit-packed formats) would no longer be stored exactly.  Use
      // the power-of-two step whenever it stores every component exactly.
      {
        float step_pow2;
        memcpy(&step_pow2, &bits_pow2, sizeof(bits_pow2));
        const double s = step_pow2, inv = pow2_double(127 - static_cast<int>(bits_pow2 >> 23)); // exactly 1 / s
        bool exact = true;
#pragma unroll
        for (int i = 0; i < 3; i++) {
          exact = exact && rint(in[i].real() * inv) * s == in[i].real();
          exact = exact && rint(in[i].imag() * inv) * s == in[i].imag();
        }
        if (exact) bits = bits_pow2;
      }
      memcpy(&fs.f, &bits, sizeof(bits));

      // pack the step
      exponent0 = fs.s.exponent >> 0;
      exponent1 = fs.s.exponent >> 2;
      exponent2 = fs.s.exponent >> 4;
      exponent3 = fs.s.exponent >> 6;
      mantissa0 = fs.s.mantissa >> low;
      mantissa1 = fs.s.mantissa >> (low + 2);

      // rescale and convert to integer: the reciprocal of the step (1 + m/16) 2^(E - 127) is 2^(127 - E), exact,
      // times the reciprocal of 1 + m/16
      const unsigned int m = (bits >> low) & ((1u << mantissa_bits) - 1);
      double inv = pow2_double(127 - static_cast<int>(bits >> 23));
      if (m) inv *= frcp(1.0 + m * (1.0 / (1u << mantissa_bits)));
      int vs[6];
#pragma unroll
      for (int i = 0; i < 3; i++) {
        vs[2 * i + 0] = lrint(in[i].real() * inv);
        vs[2 * i + 1] = lrint(in[i].imag() * inv);
      }

      unsigned int vu[6];
#pragma unroll
      for (int i = 0; i < 6; i++) memcpy(vu + i, vs + i, sizeof(int));

      // split into required bitfields
      a_re = vu[0];
      a_im = vu[1];
      b_re = vu[2];
      b_im = vu[3];
      c_re = vu[4];
      c_im = vu[5];
    }

    /**
       @brief Unpack into a 3-component complex vector
       @param[out] out The resulting unpacked complex vector
    */
    template <typename spinor> __host__ __device__ inline void unpack(spinor &v)
    {
      // reconstruct 30-bit numbers
      unsigned int vu[6];
      vu[0] = a_re;
      vu[1] = a_im;
      vu[2] = b_re;
      vu[3] = b_im;
      vu[4] = c_re;
      vu[5] = c_im;

      // convert to signed
      int vs[6];
#pragma unroll
      for (int i = 0; i < 6; i++) memcpy(vs + i, vu + i, sizeof(int));

      // signed extend to 32 bits and rescale
      // FIXME could construct fp64 number here directly to avoid the conversion
      float_structure fs;
      fs.f = 0;
      fs.s.exponent = exponent0 + (exponent1 << 2) + (exponent2 << 4) + (exponent3 << 6);
      fs.s.mantissa = (mantissa0 + (mantissa1 << 2)) << (23 - mantissa_bits);

      using real = decltype(v[0].real());
#pragma unroll
      for (int i = 0; i < 3; i++) {
        v[i].real(static_cast<real>(signextend<bitwidth>(vs[2 * i + 0])) * fs.f);
        v[i].imag(static_cast<real>(signextend<bitwidth>(vs[2 * i + 1])) * fs.f);
      }
    }

  };

  using spinor_20 = spinor_packed<20>;
  static_assert(sizeof(spinor_20) == 16, "spinor_20 must be 16 bytes");

  using spinor_30 = spinor_packed<30>;
  static_assert(sizeof(spinor_30) == 24, "spinor_30 must be 24 bytes");

}
