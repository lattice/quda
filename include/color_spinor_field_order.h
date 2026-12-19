#pragma once

/**
 * @file color_spinor_field_order.h
 *
 * @section DESCRIPTION
 *
 * Define functors to allow for generic accessors regardless of field
 * ordering.  Currently this is used for cpu fields only with limited
 * ordering support, but this will be expanded for device ordering
 *  also.
 */

#include <cstdint>
#include <limits>
#include <algorithm>
#include <type_traits>
#include <register_traits.h>
#include <convert.h>
#include <complex_quda.h>
#include <index_helper.cuh>
#include <color_spinor.h>
#include <color_spinor_field.h>
#include <load_store.h>
#include <aos.h>
#include <transform_reduce.h>
#include <spinor_bitpack.h>

namespace quda
{

  /**
     @brief colorspinor_wrapper is an internal class that is used to
     wrap instances of colorspinor accessors, currying in a specifc
     location on the field.  The operator() accessors in
     colorspinor-field accessors return instances to this class,
     allowing us to then use operator overloading upon this class
     to interact with the ColorSpinor class.  As a result we can
     include colorspinor-field accessors directly in ColorSpinor
     expressions in kernels without having to declare temporaries
     with explicit calls to the load/save methods in the
     colorspinor-field accessors.
  */
  template <typename Float, typename T> struct colorspinor_wrapper {
    const T &field;
    const int x_cb;
    const int parity;

    /**
       @brief colorspinor_wrapper constructor
       @param[in] a colorspinor field accessor we are wrapping
       @param[in] x_cb checkerboarded space-time index we are accessing
       @param[in] parity Parity we are accessing
    */
    __device__ __host__ inline colorspinor_wrapper(const T &field, int x_cb, int parity) :
      field(field), x_cb(x_cb), parity(parity)
    {
    }

    /**
       @brief Assignment operator with ColorSpinor instance as input
       @param[in] C ColorSpinor we want to store in this accessor
    */
    template <typename C> __device__ __host__ inline void operator=(const C &a) const
    {
      field.save(a.data, x_cb, parity);
    }
  };

  template <typename T, int Nc, int Ns>
  template <typename U, typename S>
  __device__ __host__ inline void ColorSpinor<T, Nc, Ns>::operator=(const colorspinor_wrapper<U, S> &a)
  {
    if constexpr (std::is_same_v<T, U>) {
      a.field.load(data, a.x_cb, a.parity);
    } else { // wrapper register type differs from ours (e.g., fp64 compute for bit-packed fp32), so convert
      ColorSpinor<U, Nc, Ns> tmp(a);
#pragma unroll
      for (int i = 0; i < Nc * Ns; i++) data[i] = complex<T>(tmp.data[i].real(), tmp.data[i].imag());
    }
  }

  template <typename T, int Nc, int Ns>
  template <typename U, typename S>
  __device__ __host__ inline ColorSpinor<T, Nc, Ns>::ColorSpinor(const colorspinor_wrapper<U, S> &a)
  {
    if constexpr (std::is_same_v<T, U>) {
      a.field.load(data, a.x_cb, a.parity);
    } else { // wrapper register type differs from ours (e.g., fp64 compute for bit-packed fp32), so convert
      ColorSpinor<U, Nc, Ns> tmp(a);
#pragma unroll
      for (int i = 0; i < Nc * Ns; i++) data[i] = complex<T>(tmp.data[i].real(), tmp.data[i].imag());
    }
  }

  template <typename T, int Nc>
  template <typename U, typename S>
  __device__ __host__ inline void ColorSpinor<T, Nc, 2>::operator=(const colorspinor_wrapper<U, S> &a)
  {
    if constexpr (std::is_same_v<T, U>) {
      a.field.load(data, a.x_cb, a.parity);
    } else { // wrapper register type differs from ours (e.g., fp64 compute for bit-packed fp32), so convert
      ColorSpinor<U, Nc, 2> tmp(a);
#pragma unroll
      for (int i = 0; i < Nc * 2; i++) data[i] = complex<T>(tmp.data[i].real(), tmp.data[i].imag());
    }
  }

  template <typename T, int Nc>
  template <typename U, typename S>
  __device__ __host__ inline ColorSpinor<T, Nc, 2>::ColorSpinor(const colorspinor_wrapper<U, S> &a)
  {
    if constexpr (std::is_same_v<T, U>) {
      a.field.load(data, a.x_cb, a.parity);
    } else { // wrapper register type differs from ours (e.g., fp64 compute for bit-packed fp32), so convert
      ColorSpinor<U, Nc, 2> tmp(a);
#pragma unroll
      for (int i = 0; i < Nc * 2; i++) data[i] = complex<T>(tmp.data[i].real(), tmp.data[i].imag());
    }
  }

  template <typename T, int Nc>
  template <typename U, typename S>
  __device__ __host__ inline void ColorSpinor<T, Nc, 4>::operator=(const colorspinor_wrapper<U, S> &a)
  {
    if constexpr (std::is_same_v<T, U>) {
      a.field.load(data, a.x_cb, a.parity);
    } else { // wrapper register type differs from ours (e.g., fp64 compute for bit-packed fp32), so convert
      ColorSpinor<U, Nc, 4> tmp(a);
#pragma unroll
      for (int i = 0; i < Nc * 4; i++) data[i] = complex<T>(tmp.data[i].real(), tmp.data[i].imag());
    }
  }

  template <typename T, int Nc>
  template <typename U, typename S>
  __device__ __host__ inline ColorSpinor<T, Nc, 4>::ColorSpinor(const colorspinor_wrapper<U, S> &a)
  {
    if constexpr (std::is_same_v<T, U>) {
      a.field.load(data, a.x_cb, a.parity);
    } else { // wrapper register type differs from ours (e.g., fp64 compute for bit-packed fp32), so convert
      ColorSpinor<U, Nc, 4> tmp(a);
#pragma unroll
      for (int i = 0; i < Nc * 4; i++) data[i] = complex<T>(tmp.data[i].real(), tmp.data[i].imag());
    }
  }

  /**
     @brief colorspinor_ghost_wrapper is an internal class that is
     used to wrap instances of colorspinor accessors, currying in a
     specifc location on the field.  The Ghost() accessors in
     colorspinor-field accessors return instances to this class,
     allowing us to then use operator overloading upon this class to
     interact with the ColorSpinor class.  As a result we can
     include colorspinor-field accessors directly in ColorSpinor
     expressions in kernels without having to declare temporaries
     with explicit calls to the loadGhost/saveGhost methods in the
     colorspinor-field accessors.
  */
  template <typename Float, typename T> struct colorspinor_ghost_wrapper {
    const int dim;
    const int dir;
    const int ghost_idx;
    const int parity;
    const T &field;

    /**
       @brief colorspinor_ghost_wrapper constructor
       @param[in] a colorspinor field accessor we are wrapping
       @param[in] dim Dimension of the ghost we are accessing
       @param[in] dir Direction of the ghost we are accessing
       @param[in] ghost_idx Checkerboarded space-time ghost index we are accessing
       @param[in] parity Parity we are accessing
    */
    __device__ __host__ inline colorspinor_ghost_wrapper(const T &field, int dim, int dir, int ghost_idx, int parity) :
      dim(dim), dir(dir), ghost_idx(ghost_idx), parity(parity), field(field)
    {
    }

    /**
       @brief Assignment operator with Matrix instance as input
       @param[in] C ColorSpinor we want to store in this accessot
    */
    template <typename C> __device__ __host__ inline void operator=(const C &a) const
    {
      field.saveGhost(a.data, ghost_idx, dim, dir, parity);
    }
  };

  template <typename T, int Nc, int Ns>
  template <typename U, typename S>
  __device__ __host__ inline void ColorSpinor<T, Nc, Ns>::operator=(const colorspinor_ghost_wrapper<U, S> &a)
  {
    if constexpr (std::is_same_v<T, U>) {
      a.field.loadGhost(data, a.ghost_idx, a.dim, a.dir, a.parity);
    } else { // wrapper register type differs from ours (e.g., fp64 compute for bit-packed fp32), so convert
      ColorSpinor<U, Nc, Ns> tmp(a);
#pragma unroll
      for (int i = 0; i < Nc * Ns; i++) data[i] = complex<T>(tmp.data[i].real(), tmp.data[i].imag());
    }
  }

  template <typename T, int Nc, int Ns>
  template <typename U, typename S>
  __device__ __host__ inline ColorSpinor<T, Nc, Ns>::ColorSpinor(const colorspinor_ghost_wrapper<U, S> &a)
  {
    if constexpr (std::is_same_v<T, U>) {
      a.field.loadGhost(data, a.ghost_idx, a.dim, a.dir, a.parity);
    } else { // wrapper register type differs from ours (e.g., fp64 compute for bit-packed fp32), so convert
      ColorSpinor<U, Nc, Ns> tmp(a);
#pragma unroll
      for (int i = 0; i < Nc * Ns; i++) data[i] = complex<T>(tmp.data[i].real(), tmp.data[i].imag());
    }
  }

  template <typename T, int Nc>
  template <typename U, typename S>
  __device__ __host__ inline void ColorSpinor<T, Nc, 2>::operator=(const colorspinor_ghost_wrapper<U, S> &a)
  {
    if constexpr (std::is_same_v<T, U>) {
      a.field.loadGhost(data, a.ghost_idx, a.dim, a.dir, a.parity);
    } else { // wrapper register type differs from ours (e.g., fp64 compute for bit-packed fp32), so convert
      ColorSpinor<U, Nc, 2> tmp(a);
#pragma unroll
      for (int i = 0; i < Nc * 2; i++) data[i] = complex<T>(tmp.data[i].real(), tmp.data[i].imag());
    }
  }

  template <typename T, int Nc>
  template <typename U, typename S>
  __device__ __host__ inline ColorSpinor<T, Nc, 2>::ColorSpinor(const colorspinor_ghost_wrapper<U, S> &a)
  {
    if constexpr (std::is_same_v<T, U>) {
      a.field.loadGhost(data, a.ghost_idx, a.dim, a.dir, a.parity);
    } else { // wrapper register type differs from ours (e.g., fp64 compute for bit-packed fp32), so convert
      ColorSpinor<U, Nc, 2> tmp(a);
#pragma unroll
      for (int i = 0; i < Nc * 2; i++) data[i] = complex<T>(tmp.data[i].real(), tmp.data[i].imag());
    }
  }

  template <typename T, int Nc>
  template <typename U, typename S>
  __device__ __host__ inline void ColorSpinor<T, Nc, 4>::operator=(const colorspinor_ghost_wrapper<U, S> &a)
  {
    if constexpr (std::is_same_v<T, U>) {
      a.field.loadGhost(data, a.ghost_idx, a.dim, a.dir, a.parity);
    } else { // wrapper register type differs from ours (e.g., fp64 compute for bit-packed fp32), so convert
      ColorSpinor<U, Nc, 4> tmp(a);
#pragma unroll
      for (int i = 0; i < Nc * 4; i++) data[i] = complex<T>(tmp.data[i].real(), tmp.data[i].imag());
    }
  }

  template <typename T, int Nc>
  template <typename U, typename S>
  __device__ __host__ inline ColorSpinor<T, Nc, 4>::ColorSpinor(const colorspinor_ghost_wrapper<U, S> &a)
  {
    if constexpr (std::is_same_v<T, U>) {
      a.field.loadGhost(data, a.ghost_idx, a.dim, a.dir, a.parity);
    } else { // wrapper register type differs from ours (e.g., fp64 compute for bit-packed fp32), so convert
      ColorSpinor<U, Nc, 4> tmp(a);
#pragma unroll
      for (int i = 0; i < Nc * 4; i++) data[i] = complex<T>(tmp.data[i].real(), tmp.data[i].imag());
    }
  }

  namespace colorspinor
  {

    template <typename Float, int nSpin, int nColor, int nVec, QudaFieldOrder order> struct AccessorCB {
      AccessorCB(const ColorSpinorField &) { errorQuda("Not implemented"); }
      AccessorCB() { errorQuda("Not implemented"); }
      AccessorCB(const AccessorCB &) { errorQuda("Not implemented"); }
      AccessorCB &operator=(const AccessorCB &) { errorQuda("Not implemented"); }
      constexpr index_t index(int, int, int, int, int, index_t) const { return 0; }
    };

    template <typename Float, int nSpin, int nColor, int nVec, QudaFieldOrder order> struct GhostAccessorCB {
      GhostAccessorCB(const ColorSpinorField &) { errorQuda("Not implemented"); }
      GhostAccessorCB() { errorQuda("Not implemented"); }
      GhostAccessorCB(const GhostAccessorCB &) { errorQuda("Not implemented"); }
      GhostAccessorCB &operator=(const GhostAccessorCB &) { errorQuda("Not implemented"); }
      constexpr index_t index(int, int, int, int, int, int, int) const { return 0; }
    };

    template <typename Float, int nSpin, int nColor, int nVec>
    struct AccessorCB<Float, nSpin, nColor, nVec, QUDA_SPACE_SPIN_COLOR_FIELD_ORDER> {
      index_t offset_cb = 0;
      AccessorCB(const ColorSpinorField &field) : offset_cb((field.Bytes() >> 1) / sizeof(complex<Float>)) { }
      AccessorCB() = default;
      AccessorCB(const AccessorCB &) = default;
      AccessorCB &operator=(const AccessorCB &) = default;

      /**
       * @brief This method returns the index for the pointer that
       * points to the start of the memory chunk corresponds to the
       * matrix at parity, x_cb, s, c, v.
       * @param parity Parity index
       * @param x_cb 1-d checkboarding site index
       * @param s spin index
       * @param c color index
       * @param v vector index
       */
      constexpr index_t index(int parity, int x_cb, int s, int c, int v, index_t) const
      {
        return static_cast<index_t>(parity) * offset_cb
          + (((static_cast<index_t>(x_cb) * nSpin + s) * nColor + c) * nVec + v);
      }

      template <int nSpinBlock>
      __device__ __host__ inline void load(complex<Float> out[nSpinBlock * nColor * nVec], complex<Float> *in,
                                           int parity, int x_cb, int chi, index_t) const
      {
        constexpr int N = nSpin * nColor * nVec;
        constexpr int M = nSpinBlock * nColor * nVec;
#pragma unroll
        for (int i = 0; i < M; i++) {
          auto tmp = vector_load<Float, 2>(in + static_cast<index_t>(parity) * offset_cb,
                                           static_cast<index_t>(x_cb) * N + chi * M + i);
          memcpy(&out[i], &tmp, sizeof(tmp));
        }
      }
    };

    template <typename Float, int nSpin, int nColor, int nVec>
    struct GhostAccessorCB<Float, nSpin, nColor, nVec, QUDA_SPACE_SPIN_COLOR_FIELD_ORDER> {
      index_t faceVolumeCB[4] = {};
      index_t ghostOffset[4] = {};
      GhostAccessorCB(const ColorSpinorField &a, int nFace = 1)
      {
        for (int d = 0; d < 4; d++) {
          faceVolumeCB[d] = static_cast<index_t>(a.SurfaceCB(d)) * nFace;
          ghostOffset[d] = faceVolumeCB[d] * nColor * nSpin * nVec;
        }
      }
      GhostAccessorCB() = default;
      GhostAccessorCB(const GhostAccessorCB &) = default;
      GhostAccessorCB &operator=(const GhostAccessorCB &) = default;

      constexpr index_t index(int dim, int parity, int x_cb, int s, int c, int v) const
      {
        return static_cast<index_t>(parity) * ghostOffset[dim]
          + ((static_cast<index_t>(x_cb) * nSpin + s) * nColor + c) * nVec + v;
      }
    };

    template <typename Index, int nSpin, int nColor, int nVec, int N> // note this will not work for N=1
    constexpr Index indexFloatN(int x_cb, int s, int c, int v, Index stride)
    {
      // complex-valued indexing
      constexpr int length = nColor * nSpin * nVec;
      constexpr int M = length / (N / 2);
      constexpr int Nrem = length - M * (N / 2);

      int k = (s * nColor + c) * nVec + v;
      int j = k / (N / 2);
      int i = k % (N / 2);
      int Nvec = (Nrem == 0 || j < M) ? N / 2 : Nrem;
      return static_cast<Index>(j) * stride * (N / 2) + static_cast<Index>(x_cb) * Nvec + i;
    };

    template <typename T, int n> __device__ __host__ inline void copy_storage(T *dst, const array<T, n> &src)
    {
#pragma unroll
      for (int i = 0; i < n; i++) dst[i] = src[i];
    }

    template <typename Float, int nSpin, int nColor, int nVec>
    struct AccessorCB<Float, nSpin, nColor, nVec, QUDA_NATIVE_FIELD_ORDER> {
      static constexpr int N = colorspinor::get_vector_order<Float>(nSpin * nColor * nVec * 2);
      index_t offset_cb = 0;
      AccessorCB(const ColorSpinorField &field) : offset_cb((field.Bytes() >> 1) / sizeof(complex<Float>)) { }
      AccessorCB() = default;
      AccessorCB(const AccessorCB &) = default;
      AccessorCB &operator=(const AccessorCB &) = default;

      constexpr index_t index(int parity, int x_cb, int s, int c, int v, index_t stride) const
      {
        return static_cast<index_t>(parity) * offset_cb
          + indexFloatN<index_t, nSpin, nColor, nVec, N>(x_cb, s, c, v, stride);
      }

      template <int nSpinBlock>
      __device__ __host__ inline void load(complex<Float> out[nSpinBlock * nColor * nVec], complex<Float> *in,
                                           int parity, int x_cb, int chi, index_t stride) const
      {
        using vec_t = typename VectorType<Float, N>::type;

        // in case the vector length isn't divisible by 8, load in the entire vector and then pick the chirality
        // (the compiler will remove any unused loads)
        constexpr int length = nSpin * nColor * nVec * 2; // real numbers in the loaded vector
        constexpr int M = length / N;
        constexpr int Nrem = length - M * N;
        array<Float, length> tmp;
#pragma unroll
        for (int i = 0; i < M; i++) {
          auto ld_tmp = vector_load<Float, N>(in + static_cast<index_t>(parity) * offset_cb,
                                              static_cast<index_t>(i) * stride + x_cb);
          copy_storage(&tmp[i * N], ld_tmp);
        }
        if constexpr (Nrem > 0) {
          auto ld_tmp = vector_load<Float, Nrem>(
            reinterpret_cast<vec_t *>(in + static_cast<index_t>(parity) * offset_cb) + static_cast<index_t>(M) * stride,
            x_cb);
          copy_storage(&tmp[M * N], ld_tmp);
        }

        constexpr int N_chi = length / (nSpin / nSpinBlock);
#pragma unroll
        for (int i = 0; i < N_chi; i++)
          out[i] = complex<Float>(tmp[chi * N_chi + 2 * i + 0], tmp[chi * N_chi + 2 * i + 1]);
      }
    };

    // specialized variant for packed half precision staggered
    template <> struct AccessorCB<short, 1, 3, 1, QUDA_NATIVE_FIELD_ORDER> {
      index_t offset_cb = 0;
      AccessorCB(const ColorSpinorField &field) : offset_cb((field.Bytes() >> 1) / sizeof(complex<short>)) { }
      AccessorCB() = default;
      AccessorCB(const AccessorCB &) = default;
      AccessorCB &operator=(const AccessorCB &) = default;

      constexpr index_t index(int parity, int x_cb, int s, int c, int v, index_t stride) const
      {
        return static_cast<index_t>(parity) * offset_cb + static_cast<index_t>((s * 3 + c) * 1 + v) * stride + x_cb;
      }

      template <int nSpinBlock>
      __device__ __host__ inline void load(complex<short> out[3], complex<short> *in, int parity, int x_cb, int,
                                           index_t) const
      {
        auto tmp = vector_load<float, 4>(in + static_cast<index_t>(parity) * offset_cb, x_cb);
        memcpy(out, &tmp, 3 * sizeof(complex<short>));
      }
    };

    template <typename Float, int nSpin, int nColor, int nVec>
    struct GhostAccessorCB<Float, nSpin, nColor, nVec, QUDA_NATIVE_FIELD_ORDER> {
      static constexpr int N = colorspinor::get_vector_order<Float>(nSpin * nColor * nVec * 2);
      index_t faceVolumeCB[4] = {};
      index_t ghostOffset[4] = {};
      GhostAccessorCB(const ColorSpinorField &a, int nFace = 1)
      {
        for (int d = 0; d < 4; d++) {
          faceVolumeCB[d] = static_cast<index_t>(a.SurfaceCB(d)) * nFace;
          ghostOffset[d] = faceVolumeCB[d] * nColor * nSpin * nVec;
        }
      }
      GhostAccessorCB() = default;
      GhostAccessorCB(const GhostAccessorCB &) = default;
      GhostAccessorCB &operator=(const GhostAccessorCB &) = default;

      constexpr index_t index(int dim, int parity, int x_cb, int s, int c, int v) const
      {
        return static_cast<index_t>(parity) * ghostOffset[dim]
          + indexFloatN<index_t, nSpin, nColor, nVec, N>(x_cb, s, c, v, faceVolumeCB[dim]);
      }
    };

    template <typename Float, typename storeFloat> constexpr bool fixed_point() { return false; }
    template <> constexpr bool fixed_point<double, int8_t>() { return true; }
    template <> constexpr bool fixed_point<double, short>() { return true; }
    template <> constexpr bool fixed_point<double, int>() { return true; }
    template <> constexpr bool fixed_point<float, int8_t>() { return true; }
    template <> constexpr bool fixed_point<float, short>() { return true; }
    template <> constexpr bool fixed_point<float, int>() { return true; }

    /**
       @brief fieldorder_wrapper is an internal class that is used to
       wrap instances of FieldOrder accessors, currying in the
       specific location on the field.  This is used as a helper class
       for fixed-point accessors providing the necessary conversion
       and scaling when writing to a fixed-point field.
    */
    template <typename Float, typename storeFloat, bool block_float_, typename norm_t> struct fieldorder_wrapper {
      using value_type = Float;   /**< Compute type */
      using store_t = storeFloat; /**< Storage type */
      complex<storeFloat> *v;     /**< Field memory address this wrapper encompasses */
      const index_t idx;          /**< Index into field */
    private:
      const Float scale;     /**< Float to fixed-point scale factor */
      const Float scale_inv; /**< Fixed-point to float scale factor */
    public:
      norm_t *norm;                                                   /**< Address of norm field (if it exists) */
      const index_t norm_idx;                                         /**< Index into norm field */
      const bool norm_write;                                          /**< Whether we need to write to the norm field */
      static constexpr bool fixed = fixed_point<Float, storeFloat>(); /**< Whether this is a fixed point field */
      static constexpr bool block_float = block_float_;               /**< Whether this is a block float field */

      /**
         @brief fieldorder_wrapper constructor
         @param idx Field index
      */
      __device__ __host__ inline fieldorder_wrapper(complex<storeFloat> *v, index_t idx, Float scale, Float scale_inv,
                                                    norm_t *norm = nullptr, index_t norm_idx = 0,
                                                    bool norm_write = false) :
        v(v), idx(idx), scale(scale), scale_inv(scale_inv), norm(norm), norm_idx(norm_idx), norm_write(norm_write)
      {
      }

      fieldorder_wrapper(const fieldorder_wrapper<Float, storeFloat, block_float_, norm_t> &a) = delete;

      fieldorder_wrapper(fieldorder_wrapper<Float, storeFloat, block_float_, norm_t> &&a) = default;

      /**
         @brief Assignment operator with complex number instance as input
         @param[in] a Complex number we want to store in this accessor
      */
      template <typename theirFloat> __device__ __host__ inline void operator=(const complex<theirFloat> &a) const
      {
        // we only ever write the norm out if we are doing block
        // float format, and if specifically requested (in general,
        // this will be a specific thread that requests this (norm_write = true)
        if (block_float && norm_write) norm[norm_idx] = static_cast<norm_t>(scale_inv);
        if constexpr (fixed) {
          v[idx] = complex<storeFloat>(f2i_round<storeFloat>(scale * a.real()), f2i_round<storeFloat>(scale * a.imag()));
        } else {
          v[idx] = complex<storeFloat>(store_cast<storeFloat>(a.real()), store_cast<storeFloat>(a.imag()));
        }
      }

      /**
         @brief Assignment operator with fieldorder_wrapper instance as input
         @param a fieldorder_wrapper we are copying from
      */
      __device__ __host__ inline void operator=(const fieldorder_wrapper<Float, storeFloat, block_float_, norm_t> &a) const
      {
        *this = static_cast<complex<Float>>(a);
      }

      /**
         @brief Assignment operator with fieldorder_wrapper instance as input
         @param a fieldorder_wrapper we are copying from
      */
      template <typename theirFloat, typename theirStoreFloat, bool their_block_float, typename their_norm_t>
      __device__ __host__ inline void
      operator=(const fieldorder_wrapper<theirFloat, theirStoreFloat, their_block_float, their_norm_t> &a) const
      {
        *this = static_cast<complex<Float>>(a);
      }

      /**
         @brief Assignment operator with real number instance as input
         @param a real number we want to store in this accessor
      */
      template <typename theirFloat> __device__ __host__ inline void operator=(const theirFloat &a) const
      {
        if constexpr (fixed) {
          *this = complex<Float>(static_cast<Float>(a), static_cast<Float>(0.0));
        } else {
          v[idx] = complex<storeFloat>(store_cast<storeFloat>(a), storeFloat(0));
        }
      }

      /**
         @brief complex cast operator
      */
      __device__ __host__ inline operator complex<Float>() const
      {
        if (!fixed) {
          complex<storeFloat> tmp = v[idx];
          return complex<Float>(static_cast<Float>(tmp.real()), static_cast<Float>(tmp.imag()));
        } else {
          complex<storeFloat> tmp = v[idx];
          Float norm_ = block_float ? norm[norm_idx] : scale_inv;
          return norm_ * complex<Float>(static_cast<Float>(tmp.real()), static_cast<Float>(tmp.imag()));
        }
      }

      /**
         @brief complex cast operator to a different precision
      */
      template <typename theirFloat> __device__ __host__ inline operator complex<theirFloat>() const
      {
        auto out = static_cast<complex<Float>>(*this);
        return complex<theirFloat>(static_cast<theirFloat>(out.real()), static_cast<theirFloat>(out.imag()));
      }

      /**
       * @brief returns the pointer of this wrapper object
       */
      __device__ __host__ inline auto data() const { return &v[idx]; }

      /**
       * @brief returns the scale of this wrapper object
       */
      __device__ __host__ inline auto get_scale() const
      {
        return block_float ? static_cast<Float>(1) / norm[norm_idx] : scale;
      }

      /**
       * @brief returns the scale_inv of this wrapper object
       */
      __device__ __host__ inline auto get_scale_inv() const { return block_float ? norm[norm_idx] : scale_inv; }

      /**
         @brief Operator+= with complex number instance as input
         @param a Complex number we want to add to this accessor
      */
      template <typename theirFloat> __device__ __host__ inline void operator+=(const complex<theirFloat> &a) const
      {
        *this = static_cast<complex<Float>>(*this) + static_cast<complex<Float>>(a);
      }

      /**
         @brief Operator-= with complex number instance as input
         @param a Complex number we want to subtract from this accessor
      */
      template <typename theirFloat> __device__ __host__ inline void operator-=(const complex<theirFloat> &a) const
      {
        *this += (-a);
      }
    };

    template <typename Float, typename storeFloat, bool block_float, typename norm_t>
    __device__ __host__ inline complex<Float>
    operator*(const Float &a, const fieldorder_wrapper<Float, storeFloat, block_float, norm_t> &b)
    {
      return a * static_cast<complex<Float>>(b);
    }

    template <typename Float, typename storeFloat, bool block_float, typename norm_t>
    __device__ __host__ inline complex<Float>
    operator*(const fieldorder_wrapper<Float, storeFloat, block_float, norm_t> &a, const Float &b)
    {
      return static_cast<complex<Float>>(a) * b;
    }

    template <typename Float, typename storeFloat, bool block_float, typename norm_t>
    __device__ __host__ inline complex<Float>
    operator*(const complex<Float> &a, const fieldorder_wrapper<Float, storeFloat, block_float, norm_t> &b)
    {
      return a * static_cast<complex<Float>>(b);
    }

    template <typename Float, typename storeFloat, bool block_float, typename norm_t>
    __device__ __host__ inline complex<Float>
    operator*(const fieldorder_wrapper<Float, storeFloat, block_float, norm_t> &a, const complex<Float> &b)
    {
      return static_cast<complex<Float>>(a) * b;
    }

    template <typename Float, typename storeFloat, bool block_float, typename norm_t>
    __device__ __host__ inline complex<Float> conj(const fieldorder_wrapper<Float, storeFloat, block_float, norm_t> &a)
    {
      return conj(static_cast<complex<Float>>(a));
    }

    template <typename Float, int nSpin_, int nColor_, int nVec, QudaFieldOrder order, typename storeFloat,
              typename ghostFloat, bool disable_ghost = false>
    class GhostOrder
    {
    protected:
      GhostOrder() = default;
      GhostOrder(const GhostOrder &) = default;
      GhostOrder(const ColorSpinorField &, int, void *const *) { }
      GhostOrder &operator=(const GhostOrder &) = default;

    public:
      /** Does this field type support ghost zones? */
      static constexpr bool supports_ghost_zone = false;
    };

    template <typename store_t, typename norm_t, bool ghost_fixed, bool block_float_ghost> struct ghost_t {
      complex<store_t> *ghost[8] = {};
      constexpr auto &operator[](int idx) { return ghost[idx]; }
    };

    template <typename store_t, typename norm_t> struct ghost_t<store_t, norm_t, true, true> {
      complex<store_t> *ghost[8] = {};
      norm_t *norm_[8] = {};
      constexpr auto &operator[](int idx) { return ghost[idx]; }
      constexpr auto &norm(int idx) { return norm_[idx]; }
    };

    template <typename store_t, typename norm_t> struct ghost_t<store_t, norm_t, true, false> {
      complex<store_t> *ghost[8] = {};
      norm_t scale = 1.0;
      norm_t scale_inv = 1.0;
      constexpr auto &operator[](int idx) { return ghost[idx]; }
    };

    template <typename Float, int nSpin_, int nColor_, int nVec, QudaFieldOrder order, typename storeFloat, typename ghostFloat>
    class GhostOrder<Float, nSpin_, nColor_, nVec, order, storeFloat, ghostFloat, false>
    {
      using norm_t = float;
      static constexpr int nSpin = nSpin_;
      static constexpr int nColor = nColor_;
      static constexpr bool native_order = (order == QUDA_NATIVE_FIELD_ORDER);
      using ghost_store_t = order_store_t<ghostFloat, native_order>;
      static constexpr bool fixed = fixed_point<Float, storeFloat>();
      static constexpr bool ghost_fixed = fixed_point<Float, ghost_store_t>();
      static constexpr bool block_float_ghost = !fixed && ghost_fixed;

      mutable ghost_t<ghost_store_t, norm_t, ghost_fixed, block_float_ghost> ghost;
      int nParity = 0;
      using ghost_accessor_t = GhostAccessorCB<ghost_store_t, nSpin, nColor, nVec, order>;
      ghost_accessor_t ghostAccessor;

    public:
      /** Does this field type support ghost zones? */
      static constexpr bool supports_ghost_zone = true;

      GhostOrder() = default;
      GhostOrder(const GhostOrder &) = default;

      GhostOrder(const ColorSpinorField &field, int nFace, void *const *ghost_ = nullptr) :
        nParity(field.SiteSubset()), ghostAccessor(field, nFace)
      {
        resetGhost(ghost_ ? ghost_ : field.Ghost());
        resetScale(field.Scale());
      }

      GhostOrder &operator=(const GhostOrder &) = default;

      void resetScale(real_t max_)
      {
        const Float max = static_cast<Float>(max_);
        if (block_float_ghost && max != static_cast<Float>(1.0))
          errorQuda("Block-float accessor requires max=1.0 not max=%e", max_);
        if constexpr (ghost_fixed && !block_float_ghost) {
          ghost.scale = static_cast<Float>(std::numeric_limits<ghost_store_t>::max() / max);
          ghost.scale_inv = static_cast<Float>(max / std::numeric_limits<ghost_store_t>::max());
        }
      }

      void resetGhost(void *const *ghost_) const
      {
        for (int dim = 0; dim < 4; dim++) {
          for (int dir = 0; dir < 2; dir++) {
            ghost[2 * dim + dir] = static_cast<complex<ghost_store_t> *>(ghost_[2 * dim + dir]);
            if constexpr (block_float_ghost)
              ghost.norm(2 * dim + dir) = reinterpret_cast<norm_t *>(
                static_cast<char *>(ghost_[2 * dim + dir])
                + ghostAccessor.faceVolumeCB[dim] * nParity * nColor * nSpin * nVec * 2 * sizeof(ghost_store_t));
          }
        }
      }

      /**
       * Complex-member accessor function for the ghost zone.  The
       * parameter n is only used for indexed into the packed
       * null-space vectors.
       * @param x 1-d checkerboard site index
       * @param s spin index
       * @param c color index
       * @param n vector number
       * @param max site-element max (only when writing in block-float format)
       */
      __device__ __host__ inline auto Ghost(int dim, int dir, int parity, int x_cb, int s, int c, int n = 0,
                                            Float max = 0) const
      {
        norm_t *norm_ptr = nullptr;
        norm_t scale = 1.0;
        norm_t scale_inv = 1.0;
        if constexpr (ghost_fixed) {
          if constexpr (block_float_ghost) {
            norm_ptr = ghost.norm(2 * dim + dir);
            scale = fdivide(static_cast<Float>(fixedMaxValue<ghost_store_t>::value), max);
            scale_inv = fixedInvMaxValue<ghost_store_t>::value * max;
          } else {
            scale = ghost.scale;
            scale_inv = ghost.scale_inv;
          }
        }
        return fieldorder_wrapper<Float, ghost_store_t, block_float_ghost, norm_t>(
          ghost[2 * dim + dir], ghostAccessor.index(dim, parity, x_cb, s, c, n), scale, scale_inv, norm_ptr,
          static_cast<index_t>(parity) * ghostAccessor.faceVolumeCB[dim] + x_cb, s == 0 && c == 0 && n == 0);
      }

      /** Returns the number of field parities (1 or 2) */
      constexpr int Nparity() const { return nParity; }

      /**
         @brief Wrapper to transform_reduce which is called by the
         reducer functions, e.g., norm2 and abs_max
         @tparam reducer The reduction operation we which to apply
         @param[in] Dimension of the ghost we are concerned with
         @param[in] location The location of execution
         @param[in] nParity Number of parities of the field
         @param[in] volumeCB Checkerboard volume
         @param[in] h The helper functor which acts as the transformer
         in transform_reduce
       */
      template <typename reducer, typename helper>
      auto transform_reduce(int dim, QudaFieldLocation location, int nParity, helper h) const
      {
        // separate norms for forwards and backwards
        if constexpr (fixed && block_float_ghost) {
          errorQuda("Reduction not defined");
        } else {
          std::vector<complex<ghost_store_t> *> g {ghost[2 * dim + 0], ghost[2 * dim + 1]};
          std::vector<typename reducer::reduce_t> result(2);
          ::quda::transform_reduce<reducer>(location, result, g,
                                            ghostAccessor.faceVolumeCB[dim] * nParity * nSpin * nColor * nVec, h);
          return result;
        }
      }

      /**
       * Returns the L2 norm squared of the ghost elements in a given dimension
       * @param[in] field Field instance we use to source some meta data
       * @param[in] dim Dimension of the ghost we are concerned with
       * @param[in] global Whether to do a global or process local norm2 reduction
       * @return L2 norm squared
       */
      auto ghost_norm2(const ColorSpinorField &field, int dim, bool global = true) const
      {
        commGlobalReductionPush(global);
        Float scale_inv = 1.0;
        if constexpr (fixed && !block_float_ghost) scale_inv = ghost.scale_inv;
        real_t nrm2 = real_t(transform_reduce<plus<device_reduce_t>>(dim, field.Location(), field.SiteSubset(),
                                                                     square_<double, ghost_store_t>(scale_inv)));
        commGlobalReductionPop();
        return nrm2;
      }

      /**
       * Returns the Linfinity norm of the field
       * @param[in] field Field instance we use to source some meta data
       * @param[in] dim Dimension of the ghost we are concerned with
       * @param[in] global Whether to do a global or process local norm2 reduction
       * @return Linfinity norm
       */
      auto ghost_abs_max(const ColorSpinorField &field, bool global = true) const
      {
        commGlobalReductionPush(global);
        Float scale_inv = 1.0;
        if constexpr (fixed && !block_float_ghost) scale_inv = ghost.scale_inv;
        using reduce_t = std::conditional_t<is_floatfloat_v<Float>, double, Float>;
        real_t absmax = real_t(transform_reduce<maximum<reduce_t>>(
          field.Location(), field.SiteSubset(), abs_max_<reduce_t, ghost_store_t>(static_cast<reduce_t>(scale_inv))));
        commGlobalReductionPop();
        return absmax;
      }
    };

    template <typename real, typename store_t, bool fixed, bool block_float> struct field {
      complex<store_t> *v = nullptr;
    };

    template <typename real, typename store_t> struct field<real, store_t, true, false> {
      complex<store_t> *v = nullptr;
      real scale = 1.0;
      real scale_inv = 1.0;
    };

    template <typename real, typename store_t> struct field<real, store_t, true, true> {
      using norm_t = float;
      complex<store_t> *v = nullptr;
      norm_t *norm = nullptr;
      index_t norm_offset = 0;
    };

    template <typename Float, int nSpin_, int nColor_, int nVec, QudaFieldOrder order, typename storeFloat = Float,
              typename ghostFloat = storeFloat, bool disable_ghost = false, bool block_float = false>
    class FieldOrderCB : public GhostOrder<Float, nSpin_, nColor_, nVec, order, storeFloat, ghostFloat, disable_ghost>
    {
      static_assert((block_float && nVec == 1) || !block_float, "Not supported");
      using GhostOrder
        = quda::colorspinor::GhostOrder<Float, nSpin_, nColor_, nVec, order, storeFloat, ghostFloat, disable_ghost>;
      using norm_t = float;

    public:
      static constexpr bool native_order = (order == QUDA_NATIVE_FIELD_ORDER);
      using store_t = order_store_t<storeFloat, native_order>;
      static constexpr bool fixed = fixed_point<Float, store_t>();
      static constexpr int nSpin = nSpin_;
      static constexpr int nColor = nColor_;

      field<Float, store_t, fixed, block_float> v;
      index_t volumeCB = 0;

    protected:
      using accessor_t = AccessorCB<store_t, nSpin, nColor, nVec, order>;
      accessor_t accessor;

    public:
      using real = Float;
      FieldOrderCB() = default;
      FieldOrderCB(const FieldOrderCB &) = default;

      /**
       * Constructor for the FieldOrderCB class
       * @param field The field that we are accessing
       */
      FieldOrderCB(const ColorSpinorField &field, int nFace = 1, void *const v_ = 0, void *const *ghost_ = 0) :
        GhostOrder(field, nFace, ghost_), volumeCB(field.VolumeCB()), accessor(field)
      {
        v.v = v_ ? static_cast<complex<store_t> *>(const_cast<void *>(v_)) : field.data<complex<store_t> *>();
        resetScale(field.Scale());

        // all indexing is in index_t: check that the field (and norm) does not overflow
        if (const size_t elements = field.Bytes() / sizeof(complex<store_t>);
            elements > static_cast<size_t>(std::numeric_limits<index_t>::max()))
          errorQuda("ColorSpinorField with %lu bytes is too large for %d-bit field indexing: "
                    "enable QUDA_64BIT_INDEXING",
                    static_cast<unsigned long>(field.Bytes()), static_cast<int>(8 * sizeof(index_t)));

        if constexpr (fixed && block_float) {
          if constexpr (nColor == 3 && nSpin == 1 && nVec == 1 && order == 2)
            // special case where the norm is packed into the per site struct
            v.norm = field.data<norm_t *>();
          else
            v.norm = static_cast<norm_t *>(const_cast<void *>(field.Norm()));
          v.norm_offset = field.Bytes() / (2 * sizeof(norm_t));
        }
      }

      FieldOrderCB &operator=(const FieldOrderCB &) = default;

      void resetScale(real_t max_)
      {
        const Float max = static_cast<Float>(max_);
        if (block_float && max != static_cast<Float>(1.0))
          errorQuda("Block-float accessor requires max=1.0 not max=%e", max_);
        if constexpr (fixed && !block_float) {
          v.scale = static_cast<Float>(std::numeric_limits<store_t>::max() / max);
          v.scale_inv = static_cast<Float>(max / std::numeric_limits<store_t>::max());
        }
        if constexpr (GhostOrder::supports_ghost_zone) GhostOrder::resetScale(max_);
      }

      /**
       * Read-only accessor function.  This specialized load returns
       * the entire site vector for a given chirality
       * @tparam nSpinBlock The number of spin components in a chiral block
       * @param[out] out, The loaded site vector
       * @param[in] parity The site parity
       * @param[in] x_cb 1-d checkerboard site index
       * @param[in] chi The desired chirality
       */
      template <int nSpinBlock>
      __device__ __host__ inline void load(complex<Float> out[nSpinBlock * nColor * nVec], int parity, int x_cb,
                                           int chi = 0) const
      {
        if (!fixed) {
          if constexpr (std::is_same_v<Float, store_t>) {
            accessor.template load<nSpinBlock>((complex<store_t> *)out, v.v, parity, x_cb, chi, volumeCB);
          } else {
            complex<store_t> tmp[nSpinBlock * nColor * nVec];
            AccessorCB<store_t, nSpin, nColor, nVec, order> store_acc;
            store_acc.offset_cb = accessor.offset_cb;
            store_acc.template load<nSpinBlock>(tmp, v.v, parity, x_cb, chi, volumeCB);
#pragma unroll
            for (int s = 0; s < nSpinBlock; s++) {
#pragma unroll
              for (int c = 0; c < nColor; c++) {
#pragma unroll
                for (int vec = 0; vec < nVec; vec++) {
                  int k = (s * nColor + c) * nVec + vec;
                  out[k] = complex<Float>(static_cast<Float>(tmp[k].real()), static_cast<Float>(tmp[k].imag()));
                }
              }
            }
          }
        } else {
          complex<store_t> tmp[nSpinBlock * nColor * nVec];
          Float norm_ = 0.0;
          if constexpr (fixed && block_float && nColor == 3 && nSpin == 1 && nVec == 1) {
            // special case where the norm is packed into the per site struct
            complex<store_t> tmp2[4];
            AccessorCB<store_t, 1, 4, 1, QUDA_NATIVE_FIELD_ORDER> accessor;
            accessor.offset_cb = this->accessor.offset_cb;
            accessor.template load<nSpinBlock>(tmp2, v.v, parity, x_cb, 0, volumeCB);
            for (auto i = 0; i < 3; i++) tmp[i] = tmp2[i];
            memcpy(&norm_, tmp2 + 3, sizeof(float));
          } else {
            accessor.template load<nSpinBlock>(tmp, v.v, parity, x_cb, chi, volumeCB);

            if constexpr (fixed) {
              if constexpr (block_float) {
                norm_ = v.norm[static_cast<index_t>(parity) * v.norm_offset + x_cb];
              } else {
                norm_ = v.scale_inv;
              }
            }
          }
#pragma unroll
          for (int s = 0; s < nSpinBlock; s++) {
#pragma unroll
            for (int c = 0; c < nColor; c++) {
#pragma unroll
              for (int v = 0; v < nVec; v++) {
                int k = (s * nColor + c) * nVec + v;
                out[k] = norm_ * complex<Float>(static_cast<Float>(tmp[k].real()), static_cast<Float>(tmp[k].imag()));
              }
            }
          }
        }
      }

      /**
       * Complex-member accessor function.  The parameter n is only
       * used for indexed into the packed null-space vectors.
       * @param x 1-d checkerboard site index
       * @param s spin index
       * @param c color index
       * @param n vector number
       */
      __device__ __host__ inline auto operator()(int parity, int x_cb, int s, int c, int n = 0) const
      {
        Float scale = Float(1);
        Float scale_inv = Float(1);
        norm_t *norm = nullptr;
        index_t norm_offset = 0;
        if constexpr (fixed) {
          if constexpr (fixed && block_float && nColor == 3 && nSpin == 1 && nVec == 1) {
            norm = v.norm;
            norm_offset = static_cast<index_t>(parity) * v.norm_offset + static_cast<index_t>(4) * x_cb + 3;
          } else if constexpr (block_float) {
            norm = v.norm;
            norm_offset = static_cast<index_t>(parity) * v.norm_offset + x_cb;
          } else {
            scale = v.scale;
            scale_inv = v.scale_inv;
          }
        }
        return fieldorder_wrapper<Float, store_t, block_float, norm_t>(
          v.v, accessor.index(parity, x_cb, s, c, n, volumeCB), scale, scale_inv, norm, norm_offset);
      }

      /** Returns the number of field colors */
      constexpr int Ncolor() const { return nColor; }

      /** Returns the number of field spins */
      constexpr int Nspin() const { return nSpin; }

      /** Returns the number of packed vectors (for mg prolongator) */
      constexpr int Nvec() const { return nVec; }

      /** Returns the field volume */
      constexpr index_t VolumeCB() const { return volumeCB; }

      /**
         @brief Wrapper to transform_reduce which is called by the
         reducer functions, e.g., norm2 and abs_max
         @tparam reducer The reduction operation we which to apply
         @param[in] location The location of execution
         @param[in] nParity Number of parities of the field
         @param[in] volumeCB Checkerboard volume
         @param[in] h The helper functor which acts as the transformer
         in transform_reduce
       */
      template <typename reducer, typename helper>
      auto transform_reduce(QudaFieldLocation location, int nParity, helper h) const
      {
        std::vector<decltype(v.v)> v_eo(nParity);
        for (auto i = 0u; i < v_eo.size(); i++) v_eo[i] = v.v + i * accessor.offset_cb;
        std::vector<typename reducer::reduce_t> result(nParity);

        ::quda::transform_reduce<reducer>(location, result, v_eo, volumeCB * nSpin * nColor * nVec, h);

        auto total = reducer::init();
        for (auto &res : result) total = reducer::apply(total, res);
        return total;
      }

      /**
       * Returns the L2 norm squared of the field
       * @param[in] field  Field instance we use to soruce some metadata
       * @param[in] global Whether to do a global or process local norm2 reduction
       * @return L2 norm squared
       */
      auto norm2(const ColorSpinorField &field, bool global = true) const
      {
        commGlobalReductionPush(global);
        Float scale_inv = 1.0;
        if constexpr (fixed && !block_float) scale_inv = v.scale_inv;
        real_t nrm2 = real_t(transform_reduce<plus<device_reduce_t>>(field.Location(), field.SiteSubset(),
                                                                     square_<double, store_t>(scale_inv)));
        commGlobalReductionPop();
        return nrm2;
      }

      /**
       * Returns the Linfinity norm of the field
       * @param[in] field  Field instance we use to soruce some metadata
       * @param[in] global Whether to do a global or process local Linfinity reduction
       * @return Linfinity norm
       */
      auto abs_max(const ColorSpinorField &field, bool global = true) const
      {
        commGlobalReductionPush(global);
        Float scale_inv = 1.0;
        if constexpr (fixed && !block_float) scale_inv = v.scale_inv;
        using reduce_t = std::conditional_t<is_floatfloat_v<Float>, double, Float>;
        auto absmax = real_t(transform_reduce<maximum<reduce_t>>(
          field.Location(), field.SiteSubset(), abs_max_<reduce_t, store_t>(static_cast<reduce_t>(scale_inv))));
        commGlobalReductionPop();
        return absmax;
      }
    };

    template <typename Float, int Ns, int Nc, bool spin_project = false, bool disable_ghost = false>
    struct GhostNOrder {
      GhostNOrder() = default;
      GhostNOrder(const GhostNOrder &) = default;
      GhostNOrder(const ColorSpinorField &, int = 1, Float ** = 0) { }
      GhostNOrder &operator=(const GhostNOrder &) = default;
    };

    template <typename Float, int Ns, int Nc, bool spin_project>
    struct GhostNOrder<Float, Ns, Nc, spin_project, false> {
      using store_t = native_store_t<Float>;
      static constexpr int length = 2 * Ns * Nc;
      static constexpr int length_ghost = spin_project ? length / 2 : length;
      // if spin projecting, check that short vector length is compatible, if not halve the vector length
      static constexpr int N = colorspinor::get_vector_order<Float>(length_ghost);
      static constexpr int M = length_ghost / N;
      static constexpr int Nrem = length_ghost - M * N;
      using Accessor = GhostNOrder<Float, Ns, Nc, spin_project>;
      using real = typename mapper<Float>::type;
      using complex = quda::complex<real>;
      using norm_type = float;
      /** Whether we use the bit-packed 30-bit format (fp32 staggered fields with BITPACK_SPINOR) */
      static constexpr bool bitpack
        = spinor_bitpack() && Ns == 1 && Nc == 3 && length_ghost == 6 && std::is_same_v<Float, float>;
      array<index_t, 4> faceVolumeCB = {};
      mutable array<store_t *, 8> ghost = {};
      mutable array<norm_type *, 8> ghost_norm = {};

      GhostNOrder() = default;
      GhostNOrder(const GhostNOrder &) = default;

      GhostNOrder(const ColorSpinorField &a, int nFace = 1, Float **ghost_ = 0)
      {
        for (int i = 0; i < 4; i++) { faceVolumeCB[i] = static_cast<index_t>(a.SurfaceCB(i)) * nFace; }
        resetGhost(ghost_ ? (void **)ghost_ : a.Ghost(), a.SiteSubset());
      }

      GhostNOrder &operator=(const GhostNOrder &) = default;

      void resetGhost(void *const *ghost_, int nParity) const
      {
        for (int dim = 0; dim < 4; dim++) {
          for (int dir = 0; dir < 2; dir++) {
            if (comm_dim_partitioned(dim) && ghost_[2 * dim + dir]) {
              ghost[2 * dim + dir] = static_cast<store_t *>(ghost_[2 * dim + dir]);
              ghost_norm[2 * dim + dir]
                = reinterpret_cast<norm_type *>(static_cast<char *>(ghost_[2 * dim + dir])
                                                + faceVolumeCB[dim] * nParity * length_ghost * sizeof(store_t));
            } else {
              ghost[2 * dim + dir] = nullptr;
              ghost_norm[2 * dim + dir] = nullptr;
            }
          }
        }
      }

      __device__ __host__ inline void loadGhost(complex out[length_ghost / 2], int x, int dim, int dir, int parity = 0) const
      {
        if constexpr (bitpack) {
          const index_t parity_off = static_cast<index_t>(parity) * faceVolumeCB[dim];
          array<store_t, length_ghost> raw;
#pragma unroll
          for (int i = 0; i < M; i++) {
            auto vecTmp = vector_load<store_t, N>(ghost[2 * dim + dir] + parity_off * length_ghost,
                                                  static_cast<index_t>(i) * faceVolumeCB[dim] + x);
#pragma unroll
            for (int j = 0; j < N; j++) raw[i * N + j] = vecTmp[j];
          }
          if constexpr (Nrem > 0) {
            auto vecTmp
              = vector_load<store_t, Nrem>(ghost[2 * dim + dir] + parity_off * length_ghost + faceVolumeCB[dim] * M * N, x);
#pragma unroll
            for (int j = 0; j < Nrem; j++) raw[M * N + j] = vecTmp[j];
          }
          spinor_30 packed;
          memcpy(static_cast<void *>(&packed), &raw, sizeof(spinor_30));
          packed.unpack(out);
        } else {
          real v[length_ghost];
          const index_t parity_off = static_cast<index_t>(parity) * faceVolumeCB[dim];
          norm_type nrm = isFixed<Float>::value ? vector_load<float, 1>(ghost_norm[2 * dim + dir], parity_off + x)[0] : 0.0;

#pragma unroll
          for (int i = 0; i < M; i++) {
            auto vecTmp = vector_load<store_t, N>(ghost[2 * dim + dir] + parity_off * length_ghost,
                                                  static_cast<index_t>(i) * faceVolumeCB[dim] + x);
            copy_and_scale(v + i * N, vecTmp, nrm);
          }

          if constexpr (Nrem > 0) { // now load any remainder
            auto vecTmp
              = vector_load<store_t, Nrem>(ghost[2 * dim + dir] + parity_off * length_ghost + faceVolumeCB[dim] * M * N, x);
            copy_and_scale(v + M * N, vecTmp, nrm);
          }

#pragma unroll
          for (int i = 0; i < length_ghost / 2; i++) out[i] = complex(v[2 * i + 0], v[2 * i + 1]);
        }
      }

      /**
         @brief Store a ghost color-spinor
         @tparam In Register scalar type of the incoming spinor
         @param[in] in Site spinor to store
         @param[in] x Checkerboarded ghost index
         @param[in] dim Ghost dimension
         @param[in] dir Ghost direction
         @param[in] parity Parity
       */
      template <typename In>
      __device__ __host__ inline void saveGhost(const quda::complex<In> in[length_ghost / 2], int x, int dim, int dir,
                                                int parity = 0) const
      {
        if constexpr (bitpack) {
          spinor_30 packed(in);
          array<store_t, length_ghost> raw;
          memcpy(&raw, static_cast<const void *>(&packed), sizeof(spinor_30));
#pragma unroll
          for (int i = 0; i < M; i++) {
            array<store_t, N> vecTmp;
#pragma unroll
            for (int j = 0; j < N; j++) vecTmp[j] = raw[i * N + j];
            vector_store(ghost[2 * dim + dir] + static_cast<index_t>(parity) * faceVolumeCB[dim] * length_ghost,
                         static_cast<index_t>(i) * faceVolumeCB[dim] + x, vecTmp);
          }
          if constexpr (Nrem > 0) {
            array<store_t, Nrem> vecTmp;
#pragma unroll
            for (int j = 0; j < Nrem; j++) vecTmp[j] = raw[M * N + j];
            vector_store<store_t, Nrem>(ghost[2 * dim + dir] + static_cast<index_t>(parity) * faceVolumeCB[dim] * length_ghost
                                          + faceVolumeCB[dim] * M * N,
                                        x, vecTmp);
          }
        } else {
          real v[length_ghost];
#pragma unroll
          for (int i = 0; i < length_ghost / 2; i++) {
            v[2 * i + 0] = store_cast<real>(in[i].real());
            v[2 * i + 1] = store_cast<real>(in[i].imag());
          }

          norm_type scale = 0.0;
          norm_type scale_inv = 0.0;
          if constexpr (isFixed<Float>::value) {
            norm_type max_[length_ghost / 2];
            // two-pass to increase ILP (assumes length divisible by two, e.g. complex-valued)
#pragma unroll
            for (int i = 0; i < length_ghost / 2; i++)
              max_[i] = max((norm_type)abs((norm_type)v[i]), (norm_type)abs((norm_type)v[i + length_ghost / 2]));
#pragma unroll
            for (int i = 0; i < length_ghost / 2; i++) scale = max(max_[i], scale);
            ghost_norm[2 * dim + dir][static_cast<index_t>(parity) * faceVolumeCB[dim] + x]
              = scale * fixedInvMaxValue<Float>::value;
            scale_inv = fdivide(fixedMaxValue<Float>::value, scale);
          }

#pragma unroll
          for (int i = 0; i < M; i++) {
            array<store_t, N> vecTmp;
            // first do scalar copy converting into storage type
            copy_and_scale<store_t, real, N>(vecTmp, v + i * N, scale_inv);
            // second do vectorized copy into memory
            vector_store(ghost[2 * dim + dir] + static_cast<index_t>(parity) * faceVolumeCB[dim] * length_ghost,
                         static_cast<index_t>(i) * faceVolumeCB[dim] + x, vecTmp);
          }

          if constexpr (Nrem > 0) { // now load any remainder
            array<store_t, Nrem> vecTmp;
            copy_and_scale<store_t, real, Nrem>(vecTmp, v + M * N, scale_inv);
            vector_store<store_t, Nrem>(ghost[2 * dim + dir] + static_cast<index_t>(parity) * faceVolumeCB[dim] * length_ghost
                                          + faceVolumeCB[dim] * M * N,
                                        x, vecTmp);
          }
        }
      }

      /**
         @brief This accessor routine returns a const
         colorspinor_ghost_wrapper to this object, allowing us to
         overload various operators for manipulating at the site
         level interms of matrix operations.
         @param[in] dim Dimensions of the ghost we are requesting
         @param[in] ghost_idx Checkerboarded space-time ghost index we are requesting
         @param[in] parity Parity we are requesting
         @return Instance of a colorspinor_ghost_wrapper that curries in access to
         this field at the above coordinates.
      */
      __device__ __host__ inline auto Ghost(int dim, int dir, int ghost_idx, int parity) const
      {
        return colorspinor_ghost_wrapper<real, Accessor>(*this, dim, dir, ghost_idx, parity);
      }
    };

    /**
       @brief Accessor routine for ColorSpinorFields in native field order.
       @tparam Float Underlying storage data type of the field
       @tparam Ns Number of spin components
       @tparam Nc Number of colors
       @tparam N Number of real numbers per short vector
       @tparam spin_project Whether the ghosts are spin projected or not
     */
    template <typename Float, int Ns, int Nc, bool spin_project = false, bool disable_ghost = false>
    struct FloatNOrder : GhostNOrder<Float, Ns, Nc, spin_project, disable_ghost> {
      using store_t = native_store_t<Float>;
      static constexpr int length = 2 * Ns * Nc;
      static constexpr int N = colorspinor::get_vector_order<Float>(length);
      static constexpr int M = length / N;
      static constexpr int Nrem = length - M * N;
      using Accessor = FloatNOrder<Float, Ns, Nc, spin_project, disable_ghost>;
      using GhostNOrder = quda::colorspinor::GhostNOrder<Float, Ns, Nc, spin_project, disable_ghost>;
      using real = typename mapper<Float>::type;
      using complex = quda::complex<real>;
      using norm_t = float;
      /** Whether we use the bit-packed 30-bit format (fp32 staggered fields with BITPACK_SPINOR) */
      static constexpr bool bitpack = spinor_bitpack() && Ns == 1 && Nc == 3 && std::is_same_v<Float, float>;
      store_t *field = nullptr;
      index_t offset_N = 0;    // N-vectors per parity
      index_t offset_Nrem = 0; // Nrem-vectors per parity
      index_t norm_base = 0;   // offset of the norms of the first parity (in units of norm_t)
      index_t offset_norm = 0; // norm_t elements per parity
      index_t volumeCB = 0;

      FloatNOrder() = default;
      FloatNOrder(const FloatNOrder &) = default;

      static_assert(Nrem == 0 || N % (Nrem > 0 ? Nrem : 1) == 0,
                    "Remainder vector length must divide the main vector length");

      /**
         @brief Index (in units of N-vectors) of the start of the main
         part of the given parity.  Indexing in vector rather than
         scalar units extends the addressable range by a factor of N.
         @param[in] parity Parity
         @return Index in units of N-vectors
      */
      __device__ __host__ inline index_t main_index(int parity) const { return parity * offset_N; }

      /**
         @brief Index (in units of Nrem-vectors) of the start of the
         remainder part of the given parity.
         @param[in] parity Parity
         @return Index in units of Nrem-vectors
      */
      __device__ __host__ inline index_t rem_index(int parity) const
      {
        if constexpr (Nrem > 0)
          return parity * offset_Nrem + volumeCB * (M * N / Nrem);
        else
          return 0;
      }

      /**
         @brief Pointer to the vector of the main part for block i and site x: the index is index_t, the scaling to
         bytes is done by the pointer arithmetic
         @param[in] parity Parity
         @param[in] i Index of the N-vector block within the site (0 <= i < M)
         @param[in] x Checkerboard site index
         @return Pointer to the N-vector
      */
      __device__ __host__ inline const void *main_ptr(int parity, int i, int x) const
      {
        return reinterpret_cast<const typename VectorType<store_t, N>::type *>(field)
          + (main_index(parity) + volumeCB * i + x);
      }

      /**
         @brief Pointer to the vector of the remainder part for site x
         @param[in] parity Parity
         @param[in] x Checkerboard site index
         @return Pointer to the Nrem-vector
      */
      __device__ __host__ inline const void *rem_ptr(int parity, int x) const
      {
        return reinterpret_cast<const typename VectorType<store_t, Nrem>::type *>(field) + (rem_index(parity) + x);
      }

      /**
         @brief Offset (in units of norm_t) of the norms for the given parity.  Only fixed-point precisions have norms.
         @param[in] parity Parity
         @return Offset in units of norm_t (zero for non-fixed-point precisions)
      */
      __device__ __host__ inline index_t norm_offset(int parity) const
      {
        if constexpr (isFixed<Float>::value)
          return norm_base + parity * offset_norm;
        else
          return 0;
      }

      FloatNOrder(const ColorSpinorField &a, int nFace = 1, Float *buffer = 0, Float **ghost_ = 0) :
        GhostNOrder(a, nFace, ghost_),
        field(buffer ? reinterpret_cast<store_t *>(buffer) : a.data<store_t *>()),
        offset_N(a.Bytes() / (2 * sizeof(Float) * N)),
        offset_Nrem(Nrem > 0 ? a.Bytes() / (2 * sizeof(Float) * (Nrem > 0 ? Nrem : 1)) : 0),
        volumeCB(a.VolumeCB())
      {
        if constexpr (isFixed<Float>::value) {
          // the norms of each parity follow its elements
          constexpr size_t ratio = sizeof(norm_t) / sizeof(Float);
          norm_base = (static_cast<size_t>(volumeCB) * length) / ratio;
          offset_norm = (a.Bytes() / (2 * sizeof(Float))) / ratio;
        }
        // all indexing is in units of vectors (or norm_t for the norms): check that this fits in index_t
        const size_t half = a.Bytes() / (2 * sizeof(Float));
        // (the parity offset is held in scalars, so it must fit as well)
        // (the norm offset is computed in index_t from the scalar count, so that must fit for fixed point)
        size_t max_index
          = std::max(std::max(half, half * 2 / N),
                     isFixed<Float>::value ? std::max(a.Bytes() / sizeof(norm_t), a.Bytes() / sizeof(Float)) :
                                             static_cast<size_t>(0));
        if constexpr (Nrem > 0) max_index = std::max(max_index, half * 2 / Nrem);
        if (max_index > static_cast<size_t>(std::numeric_limits<index_t>::max()))
          errorQuda(
            "ColorSpinorField with %lu bytes is too large for %d-bit field indexing: enable QUDA_64BIT_INDEXING",
            static_cast<unsigned long>(a.Bytes()), static_cast<int>(8 * sizeof(index_t)));
        bool aligned = half % N == 0;
        if constexpr (Nrem > 0) aligned = aligned && half % Nrem == 0;
        if (!aligned)
          errorQuda("Parity offset %lu is not a multiple of the vector length", static_cast<unsigned long>(half));
      }
      FloatNOrder &operator=(const FloatNOrder &) = default;

      __device__ __host__ inline void load(complex out[length / 2], int x, int parity = 0) const
      {
        if constexpr (bitpack) {
          array<store_t, length> raw;
#pragma unroll
          for (int i = 0; i < M; i++) {
            auto vecTmp = vector_load<store_t, N>(field, main_index(parity) + volumeCB * i + x);
#pragma unroll
            for (int j = 0; j < N; j++) raw[i * N + j] = vecTmp[j];
          }
          if constexpr (Nrem > 0) {
            auto vecTmp = vector_load<store_t, Nrem>(field, rem_index(parity) + x);
#pragma unroll
            for (int j = 0; j < Nrem; j++) raw[M * N + j] = vecTmp[j];
          }
          spinor_30 packed;
          memcpy(static_cast<void *>(&packed), &raw, sizeof(spinor_30));
          packed.unpack(out);
        } else {
          real v[length];
          norm_t nrm = isFixed<Float>::value ? vector_load<norm_t, 1>(field, x + norm_offset(parity))[0] : 0.0;
#pragma unroll
          for (int i = 0; i < M; i++) {
            // first load from memory
            auto vecTmp = vector_load<store_t, N>(field, main_index(parity) + volumeCB * i + x);
            // now copy into output and scale
            copy_and_scale(v + i * N, vecTmp, nrm);
          }

          // now load any remainder
          if constexpr (Nrem > 0) {
            auto vecTmp = vector_load<store_t, Nrem>(field, rem_index(parity) + x);
            copy_and_scale(v + M * N, vecTmp, nrm);
          }

#pragma unroll
          for (int i = 0; i < length / 2; i++) out[i] = complex(v[2 * i + 0], v[2 * i + 1]);
        }
      }

      __device__ __host__ inline void prefetch(int x, int parity = 0) const
      {
        if constexpr (isFixed<Float>::value)
          prefetch_cache_line(reinterpret_cast<norm_t *>(field) + (x + norm_offset(parity)));

#pragma unroll
        for (int i = 0; i < M; i++) prefetch_cache_line(main_ptr(parity, i, x));

        // now load any remainder
        if constexpr (Nrem > 0) prefetch_cache_line(rem_ptr(parity, x));
      }

      /**
         @brief Store a color-spinor
         @tparam In Register scalar type of the incoming spinor
         @param[in] in Site spinor to store
         @param[in] x Checkerboarded site index
         @param[in] parity Parity
       */
      template <typename In>
      __device__ __host__ inline void save(const quda::complex<In> in[length / 2], int x, int parity = 0) const
      {
        if constexpr (bitpack) {
          spinor_30 packed(in);
          array<store_t, length> raw;
          memcpy(&raw, static_cast<const void *>(&packed), sizeof(spinor_30));
#pragma unroll
          for (int i = 0; i < M; i++) {
            array<store_t, N> vecTmp;
#pragma unroll
            for (int j = 0; j < N; j++) vecTmp[j] = raw[i * N + j];
            vector_store(field, main_index(parity) + volumeCB * i + x, vecTmp);
          }
          if constexpr (Nrem > 0) {
            array<store_t, Nrem> vecTmp;
#pragma unroll
            for (int j = 0; j < Nrem; j++) vecTmp[j] = raw[M * N + j];
            vector_store(field, rem_index(parity) + x, vecTmp);
          }
        } else {
          real v[length];

#pragma unroll
          for (int i = 0; i < length / 2; i++) {
            v[2 * i + 0] = store_cast<real>(in[i].real());
            v[2 * i + 1] = store_cast<real>(in[i].imag());
          }

          norm_t scale = 0.0;
          norm_t scale_inv = 0.0;
          if constexpr (isFixed<Float>::value) {
            norm_t max_[length / 2];
            // two-pass to increase ILP (assumes length divisible by two, e.g. complex-valued)
#pragma unroll
            for (int i = 0; i < length / 2; i++) max_[i] = max(abs((norm_t)v[i]), abs((norm_t)v[i + length / 2]));
#pragma unroll
            for (int i = 0; i < length / 2; i++) scale = max(max_[i], scale);
            reinterpret_cast<norm_t *>(field)[x + norm_offset(parity)] = scale * fixedInvMaxValue<Float>::value;
            scale_inv = fdivide(fixedMaxValue<Float>::value, scale);
          }

#pragma unroll
          for (int i = 0; i < M; i++) {
            array<store_t, N> vecTmp;
            // first do scalar copy converting into storage type
            copy_and_scale<store_t, real, N>(vecTmp, v + i * N, scale_inv);
            // second do vectorized copy into memory
            vector_store(field, main_index(parity) + volumeCB * i + x, vecTmp);
          }

          if constexpr (Nrem > 0) {
            array<store_t, Nrem> vecTmp;
            copy_and_scale<store_t, real, Nrem>(vecTmp, v + M * N, scale_inv);
            // second do vectorized copy into memory
            vector_store(field, rem_index(parity) + x, vecTmp);
          }
        }
      }

      /**
         @brief This accessor routine returns a colorspinor_wrapper to this object,
         allowing us to overload various operators for manipulating at
         the site level interms of matrix operations.
         @param[in] x_cb Checkerboarded space-time index we are requesting
         @param[in] parity Parity we are requesting
         @return Instance of a colorspinor_wrapper that curries in access to
         this field at the above coordinates.
      */
      __device__ __host__ inline auto operator()(int x_cb, int parity) const
      {
        return colorspinor_wrapper<real, Accessor>(*this, x_cb, parity);
      }

      size_t Bytes() const { return offset_N * 2ll * sizeof(Float) * N; }
    };

    template <bool spin_project> struct GhostNOrder<short, 1, 3, spin_project, false> {
      using Float = short;
      static constexpr int Ns = 1;
      static constexpr int Nc = 3;
      static constexpr int length_ghost = 2 * Ns * Nc;
      using Accessor = GhostNOrder<Float, Ns, Nc, spin_project>;
      using real = typename mapper<Float>::type;
      using complex = quda::complex<real>;
      using norm_type = float;
      /** Whether we use the bit-packed 20-bit format (BITPACK_SPINOR) */
      static constexpr bool bitpack = spinor_bitpack();
      array<index_t, 4> faceVolumeCB = {};
      mutable array<Float *, 8> ghost = {};
      mutable array<norm_type *, 8> ghost_norm = {};

      GhostNOrder() = default;
      GhostNOrder(const GhostNOrder &) = default;

      GhostNOrder(const ColorSpinorField &a, int nFace = 1, Float **ghost_ = 0)
      {
        for (int i = 0; i < 4; i++) { faceVolumeCB[i] = static_cast<index_t>(a.SurfaceCB(i)) * nFace; }
        resetGhost(ghost_ ? (void **)ghost_ : a.Ghost(), a.SiteSubset());
      }

      GhostNOrder &operator=(const GhostNOrder &) = default;

      void resetGhost(void *const *ghost_, int) const
      {
        for (int dim = 0; dim < 4; dim++) {
          for (int dir = 0; dir < 2; dir++) {
            ghost[2 * dim + dir] = comm_dim_partitioned(dim) ? static_cast<Float *>(ghost_[2 * dim + dir]) : nullptr;
          }
        }
      }

      __device__ __host__ inline void loadGhost(complex out[length_ghost / 2], int x, int dim, int dir, int parity = 0) const
      {
        if constexpr (bitpack) {
          auto vecTmp = vector_load<Float, 8>(ghost[2 * dim + dir], static_cast<index_t>(parity) * faceVolumeCB[dim] + x);
          spinor_20 packed;
          memcpy(static_cast<void *>(&packed), &vecTmp, sizeof(spinor_20));
          packed.unpack(out);
        } else {
          real v[length_ghost];
          auto vecTmp = vector_load<Float, 8>(ghost[2 * dim + dir], static_cast<index_t>(parity) * faceVolumeCB[dim] + x);

          // extract the norm
          norm_type nrm;
          memcpy(&nrm, &vecTmp[6], sizeof(norm_type));
          array<Float, 6> vecTmp2;
          memcpy(&vecTmp2, &vecTmp, sizeof(vecTmp2));
          copy_and_scale(v, vecTmp2, nrm);

#pragma unroll
          for (int i = 0; i < length_ghost / 2; i++) out[i] = complex(v[2 * i + 0], v[2 * i + 1]);
        }
      }

      template <typename In>
      __device__ __host__ inline void saveGhost(const quda::complex<In> in[length_ghost / 2], int x, int dim, int dir,
                                                int parity = 0) const
      {
        if constexpr (bitpack) {
          spinor_20 packed(in);
          array<Float, 8> vecTmp;
          memcpy(&vecTmp, static_cast<const void *>(&packed), sizeof(spinor_20));
          vector_store(ghost[2 * dim + dir], static_cast<index_t>(parity) * faceVolumeCB[dim] + x, vecTmp);
        } else {
          real v[length_ghost];

#pragma unroll
          for (int i = 0; i < length_ghost / 2; i++) {
            v[2 * i + 0] = store_cast<real>(in[i].real());
            v[2 * i + 1] = store_cast<real>(in[i].imag());
          }

          norm_type max_[length_ghost / 2];
          // two-pass to increase ILP (assumes length divisible by two, e.g. complex-valued)
#pragma unroll
          for (int i = 0; i < length_ghost / 2; i++)
            max_[i] = max(abs((norm_type)v[i]), abs((norm_type)v[i + length_ghost / 2]));
          norm_type scale = 0.0;
#pragma unroll
          for (int i = 0; i < length_ghost / 2; i++) scale = max(max_[i], scale);
          norm_type nrm = scale * fixedInvMaxValue<Float>::value;

          real scale_inv = fdivide(fixedMaxValue<Float>::value, scale);

          array<Float, 8> vecTmp;
          memcpy(&vecTmp[6], &nrm, sizeof(norm_type)); // pack the norm

          // pack the spinor elements
          array<Float, 6> vecTmp2;
          copy_and_scale<Float, real, 6>(vecTmp2, v, scale_inv);
          memcpy(&vecTmp, &vecTmp2, sizeof(vecTmp2));
          vector_store(ghost[2 * dim + dir], static_cast<index_t>(parity) * faceVolumeCB[dim] + x, vecTmp);
        }
      }

      /**
         @brief This accessor routine returns a const
         colorspinor_ghost_wrapper to this object, allowing us to
         overload various operators for manipulating at the site
         level interms of matrix operations.
         @param[in] dim Dimensions of the ghost we are requesting
         @param[in] ghost_idx Checkerboarded space-time ghost index we are requesting
         @param[in] parity Parity we are requesting
         @return Instance of a colorspinor_ghost_wrapper that curries in access to
         this field at the above coordinates.
      */
      __device__ __host__ inline auto Ghost(int dim, int dir, int ghost_idx, int parity) const
      {
        return colorspinor_ghost_wrapper<real, Accessor>(*this, dim, dir, ghost_idx, parity);
      }
    };

    /**
       @brief Accessor routine for ColorSpinorFields in native field
       order.  Specialization for half-precision staggered QCD fields
       where we pack each site into a 128-bit word (int4).
       @tparam N Number of real numbers per short vector.  Ignored in this specialization.
       @tparam spin_project Whether the ghosts are spin projected or not
     */
    template <bool spin_project, bool disable_ghost>
    struct FloatNOrder<short, 1, 3, spin_project, disable_ghost> : GhostNOrder<short, 1, 3, spin_project, disable_ghost> {
      using Float = short;
      static constexpr int Ns = 1;
      static constexpr int Nc = 3;
      static constexpr int length = 2 * Ns * Nc;
      using Accessor = FloatNOrder<Float, Ns, Nc, spin_project, disable_ghost>;
      using GhostNOrder = quda::colorspinor::GhostNOrder<Float, Ns, Nc, spin_project, disable_ghost>;
      using real = typename mapper<Float>::type;
      using complex = quda::complex<real>;
      using norm_type = float;
      /** Whether we use the bit-packed 20-bit format (BITPACK_SPINOR) */
      static constexpr bool bitpack = spinor_bitpack();
      Float *field = nullptr;
      index_t offset = 0;
      index_t volumeCB = 0;

      FloatNOrder() = default;
      FloatNOrder(const FloatNOrder &) = default;

      FloatNOrder(const ColorSpinorField &a, int nFace = 1, Float *buffer = 0, Float **ghost_ = 0) :
        GhostNOrder(a, nFace, ghost_),
        field(buffer ? buffer : a.data<Float *>()),
        offset(a.Bytes() / (2 * sizeof(Float) * 8)),
        volumeCB(a.VolumeCB())
      {
        // indexing is in units of 16-byte vectors
        if (a.Bytes() / (sizeof(Float) * 8) > static_cast<size_t>(std::numeric_limits<index_t>::max()))
          errorQuda(
            "ColorSpinorField with %lu bytes is too large for %d-bit field indexing: enable QUDA_64BIT_INDEXING",
            static_cast<unsigned long>(a.Bytes()), static_cast<int>(8 * sizeof(index_t)));
      }

      FloatNOrder &operator=(const FloatNOrder &) = default;

      __device__ __host__ inline void load(complex out[length / 2], int x, int parity = 0) const
      {
        if constexpr (bitpack) {
          auto vecTmp = vector_load<Float, 8>(field, parity * offset + x);
          spinor_20 packed;
          memcpy(static_cast<void *>(&packed), &vecTmp, sizeof(spinor_20));
          packed.unpack(out);
        } else {
          real v[length];
          auto vecTmp = vector_load<Float, 8>(field, parity * offset + x);

          // extract the norm
          norm_type nrm;
          memcpy(&nrm, &vecTmp[6], sizeof(norm_type));
          array<Float, 6> vecTmp2;
          memcpy(&vecTmp2, &vecTmp, sizeof(vecTmp2));
          // now copy into output and scale
          copy_and_scale(v, vecTmp2, nrm);

#pragma unroll
          for (int i = 0; i < length / 2; i++) out[i] = complex(v[2 * i + 0], v[2 * i + 1]);
        }
      }

      template <typename In>
      __device__ __host__ inline void save(const quda::complex<In> in[length / 2], int x, int parity = 0) const
      {
        if constexpr (bitpack) {
          spinor_20 packed(in);
          array<Float, 8> vecTmp;
          memcpy(&vecTmp, static_cast<const void *>(&packed), sizeof(spinor_20));
          vector_store(field, parity * offset + x, vecTmp);
        } else {
          real v[length];

#pragma unroll
          for (int i = 0; i < length / 2; i++) {
            v[2 * i + 0] = store_cast<real>(in[i].real());
            v[2 * i + 1] = store_cast<real>(in[i].imag());
          }

          norm_type max_[length / 2];
          // two-pass to increase ILP (assumes length divisible by two, e.g. complex-valued)
#pragma unroll
          for (int i = 0; i < length / 2; i++) max_[i] = max(abs((norm_type)v[i]), abs((norm_type)v[i + length / 2]));
          norm_type scale = 0.0;
#pragma unroll
          for (int i = 0; i < length / 2; i++) scale = max(max_[i], scale);
          norm_type nrm = scale * fixedInvMaxValue<Float>::value;

          real scale_inv = fdivide(fixedMaxValue<Float>::value, scale);

          array<Float, 8> vecTmp;
          memcpy(&vecTmp[6], &nrm, sizeof(norm_type)); // pack the norm

          // pack the spinor elements
          array<Float, 6> vecTmp2;
          copy_and_scale<Float, real, 6>(vecTmp2, v, scale_inv);
          memcpy(&vecTmp, &vecTmp2, sizeof(vecTmp2));

          vector_store(field, parity * offset + x, vecTmp);
        }
      }

      /**
         @brief This accessor routine returns a colorspinor_wrapper to this object,
         allowing us to overload various operators for manipulating at
         the site level interms of matrix operations.
         @param[in] x_cb Checkerboarded space-time index we are requesting
         @param[in] parity Parity we are requesting
         @return Instance of a colorspinor_wrapper that curries in access to
         this field at the above coordinates.
      */
      __device__ __host__ inline auto operator()(int x_cb, int parity) const
      {
        return colorspinor_wrapper<real, Accessor>(*this, x_cb, parity);
      }

      size_t Bytes() const { return offset * 2ll * sizeof(Float) * 8ll; }
    };

    /**
       @brief Check that the largest element index used by a legacy
       (host interface) order fits in index_t.  Errors with a pointer
       to QUDA_64BIT_INDEXING otherwise.
       @param[in] order Name of the order (for the error message)
       @param[in] max_index Largest index (in elements) that the order will form
    */
    inline void check_legacy_index(const char *order, size_t max_index)
    {
      if (max_index > static_cast<size_t>(std::numeric_limits<index_t>::max()))
        errorQuda("ColorSpinorField in %s order with %lu elements is too large for %d-bit field indexing: "
                  "enable QUDA_64BIT_INDEXING",
                  order, static_cast<unsigned long>(max_index), static_cast<int>(8 * sizeof(index_t)));
    }

    template <typename Float, int Ns, int Nc> struct SpaceColorSpinorOrder {
      using Accessor = SpaceColorSpinorOrder<Float, Ns, Nc>;
      using real = typename mapper<Float>::type;
      using complex = quda::complex<real>;
      static constexpr int length = 2 * Ns * Nc;
      Float *field;
      size_t offset;
      Float *ghost[8];
      index_t volumeCB;
      index_t faceVolumeCB[4];
      int nParity;
      SpaceColorSpinorOrder(const ColorSpinorField &a, int nFace = 1, Float *field_ = 0, float * = 0, Float **ghost_ = 0) :
        field(field_ ? field_ : a.data<Float *>()),
        offset(a.Bytes() / (2 * sizeof(Float))),
        volumeCB(a.VolumeCB()),
        nParity(a.SiteSubset())
      {
        check_legacy_index("SpaceColorSpinor", static_cast<size_t>(a.SiteSubset()) * a.VolumeCB() * length);
        for (int i = 0; i < 4; i++) {
          ghost[2 * i] = ghost_ ? ghost_[2 * i] : 0;
          ghost[2 * i + 1] = ghost_ ? ghost_[2 * i + 1] : 0;
          faceVolumeCB[i] = static_cast<index_t>(a.SurfaceCB(i)) * nFace;
        }
      }

      __device__ __host__ inline void load(complex v[length / 2], int x, int parity = 0) const
      {
        auto in = &field[(parity * volumeCB + x) * length];
        complex v_[length / 2];
        load_convert<length / 2>(v_, in);

        for (int s = 0; s < Ns; s++) {
          for (int c = 0; c < Nc; c++) { v[s * Nc + c] = v_[c * Ns + s]; }
        }
      }

      template <typename In>
      __device__ __host__ inline void save(const quda::complex<In> v[length / 2], int x, int parity = 0) const
      {
        auto out = &field[(parity * volumeCB + x) * length];
        quda::complex<In> v_[length / 2];
        for (int s = 0; s < Ns; s++) {
          for (int c = 0; c < Nc; c++) { v_[c * Ns + s] = v[s * Nc + c]; }
        }

        save_convert<length / 2>(out, v_);
      }

      /**
         @brief This accessor routine returns a colorspinor_wrapper to this object,
         allowing us to overload various operators for manipulating at
         the site level interms of matrix operations.
         @param[in] x_cb Checkerboarded space-time index we are requesting
         @param[in] parity Parity we are requesting
         @return Instance of a colorspinor_wrapper that curries in access to
         this field at the above coordinates.
      */
      __device__ __host__ inline auto operator()(int x_cb, int parity) const
      {
        return colorspinor_wrapper<real, Accessor>(*this, x_cb, parity);
      }

      __device__ __host__ inline void loadGhost(complex v[length / 2], int x, int dim, int dir, int parity = 0) const
      {
        for (int s = 0; s < Ns; s++) {
          for (int c = 0; c < Nc; c++) {
            v[s * Nc + c] = complex(
              static_cast<real>(ghost[2 * dim + dir][(((parity * faceVolumeCB[dim] + x) * Nc + c) * Ns + s) * 2 + 0]),
              static_cast<real>(ghost[2 * dim + dir][(((parity * faceVolumeCB[dim] + x) * Nc + c) * Ns + s) * 2 + 1]));
          }
        }
      }

      template <typename In>
      __device__ __host__ inline void saveGhost(const quda::complex<In> v[length / 2], int x, int dim, int dir,
                                                int parity = 0) const
      {
        for (int s = 0; s < Ns; s++) {
          for (int c = 0; c < Nc; c++) {
            ghost[2 * dim + dir][(((parity * faceVolumeCB[dim] + x) * Nc + c) * Ns + s) * 2 + 0]
              = store_cast<Float>(v[s * Nc + c].real());
            ghost[2 * dim + dir][(((parity * faceVolumeCB[dim] + x) * Nc + c) * Ns + s) * 2 + 1]
              = store_cast<Float>(v[s * Nc + c].imag());
          }
        }
      }

      size_t Bytes() const { return static_cast<size_t>(nParity) * volumeCB * Nc * Ns * 2 * sizeof(Float); }
    };

    template <typename Float, int Ns, int Nc> struct SpaceSpinorColorOrder {
      using Accessor = SpaceSpinorColorOrder<Float, Ns, Nc>;
      using real = typename mapper<Float>::type;
      using complex = quda::complex<real>;
      static constexpr int length = 2 * Ns * Nc;
      Float *field;
      size_t offset;
      Float *ghost[8];
      index_t volumeCB;
      index_t faceVolumeCB[4];
      int nParity;
      SpaceSpinorColorOrder(const ColorSpinorField &a, int nFace = 1, Float *field_ = 0, float * = 0, Float **ghost_ = 0) :
        field(field_ ? field_ : a.data<Float *>()),
        offset(a.Bytes() / (2 * sizeof(Float))),
        volumeCB(a.VolumeCB()),
        nParity(a.SiteSubset())
      {
        check_legacy_index("SpaceSpinorColor", static_cast<size_t>(a.SiteSubset()) * a.VolumeCB() * length);
        for (int i = 0; i < 4; i++) {
          ghost[2 * i] = ghost_ ? ghost_[2 * i] : 0;
          ghost[2 * i + 1] = ghost_ ? ghost_[2 * i + 1] : 0;
          faceVolumeCB[i] = static_cast<index_t>(a.SurfaceCB(i)) * nFace;
        }
      }

      __device__ __host__ inline void load(complex v[length / 2], int x, int parity = 0) const
      {
        auto in = &field[(parity * volumeCB + x) * length];
        load_convert<length / 2>(v, in);
      }

      template <typename In>
      __device__ __host__ inline void save(const quda::complex<In> v[length / 2], int x, int parity = 0) const
      {
        auto out = &field[(parity * volumeCB + x) * length];
        save_convert<length / 2>(out, v);
      }

      /**
         @brief This accessor routine returns a colorspinor_wrapper to this object,
         allowing us to overload various operators for manipulating at
         the site level interms of matrix operations.
         @param[in] x_cb Checkerboarded space-time index we are requesting
         @param[in] parity Parity we are requesting
         @return Instance of a colorspinor_wrapper that curries in access to
         this field at the above coordinates.
      */
      __device__ __host__ inline auto operator()(int x_cb, int parity) const
      {
        return colorspinor_wrapper<real, Accessor>(*this, x_cb, parity);
      }

      __device__ __host__ inline void loadGhost(complex v[length / 2], int x, int dim, int dir, int parity = 0) const
      {
        for (int s = 0; s < Ns; s++) {
          for (int c = 0; c < Nc; c++) {
            v[s * Nc + c] = complex(
              static_cast<real>(ghost[2 * dim + dir][(((parity * faceVolumeCB[dim] + x) * Ns + s) * Nc + c) * 2 + 0]),
              static_cast<real>(ghost[2 * dim + dir][(((parity * faceVolumeCB[dim] + x) * Ns + s) * Nc + c) * 2 + 1]));
          }
        }
      }

      template <typename In>
      __device__ __host__ inline void saveGhost(const quda::complex<In> v[length / 2], int x, int dim, int dir,
                                                int parity = 0) const
      {
        for (int s = 0; s < Ns; s++) {
          for (int c = 0; c < Nc; c++) {
            ghost[2 * dim + dir][(((parity * faceVolumeCB[dim] + x) * Ns + s) * Nc + c) * 2 + 0]
              = store_cast<Float>(v[s * Nc + c].real());
            ghost[2 * dim + dir][(((parity * faceVolumeCB[dim] + x) * Ns + s) * Nc + c) * 2 + 1]
              = store_cast<Float>(v[s * Nc + c].imag());
          }
        }
      }

      size_t Bytes() const { return static_cast<size_t>(nParity) * volumeCB * Nc * Ns * 2 * sizeof(Float); }
    };

    // custom accessor for TIFR z-halo padded arrays
    template <typename Float, int Ns, int Nc> struct PaddedSpaceSpinorColorOrder {
      using Accessor = PaddedSpaceSpinorColorOrder<Float, Ns, Nc>;
      using real = typename mapper<Float>::type;
      using complex = quda::complex<real>;
      static constexpr int length = 2 * Ns * Nc;
      Float *field;
      size_t offset;
      Float *ghost[8];
      index_t volumeCB;
      index_t exVolumeCB;
      index_t faceVolumeCB[4];
      int nParity;
      int dim[4];   // full field dimensions
      int exDim[4]; // full field dimensions
      PaddedSpaceSpinorColorOrder(const ColorSpinorField &a, int nFace = 1, Float *field_ = 0, float * = 0,
                                  Float **ghost_ = 0) :
        field(field_ ? field_ : a.data<Float *>()),
        volumeCB(a.VolumeCB()),
        exVolumeCB(1),
        nParity(a.SiteSubset()),
        dim {a.X(0), a.X(1), a.X(2), a.X(3)},
        exDim {a.X(0), a.X(1), a.X(2) + 4, a.X(3)}
      {
        size_t exVolume = 1;
        for (int i = 0; i < 4; i++) {
          ghost[2 * i] = ghost_ ? ghost_[2 * i] : 0;
          ghost[2 * i + 1] = ghost_ ? ghost_[2 * i + 1] : 0;
          faceVolumeCB[i] = static_cast<index_t>(a.SurfaceCB(i)) * nFace;
          exVolume *= exDim[i];
        }
        exVolume /= nParity;
        check_legacy_index("PaddedSpaceSpinorColor", nParity * exVolume * length);
        exVolumeCB = exVolume;
        dim[0] *= (nParity == 1) ? 2 : 1;   // need to full dimensions
        exDim[0] *= (nParity == 1) ? 2 : 1; // need to full dimensions

        offset = static_cast<size_t>(exVolumeCB) * Ns * Nc
          * 2; // compute manually since Bytes is likely wrong due to z-padding
      }

      /**
         @brief Compute the index into the padded field.  Assumes that
         parity doesn't change from unpadded to padded.
      */
      __device__ __host__ int getPaddedIndex(int x_cb, int parity) const
      {
        // find coordinates
        int coord[4];
        getCoords(coord, x_cb, dim, parity);

        // get z-extended index
        coord[2] += 2; // offset for halo
        return linkIndex(coord, exDim);
      }

      __device__ __host__ inline void load(complex v[length / 2], int x, int parity = 0) const
      {
        int y = getPaddedIndex(x, parity);
        auto in = &field[(parity * exVolumeCB + y) * length];
        load_convert<length / 2>(v, in);
      }

      template <typename In>
      __device__ __host__ inline void save(const quda::complex<In> v[length / 2], int x, int parity = 0) const
      {
        int y = getPaddedIndex(x, parity);
        auto out = &field[(parity * exVolumeCB + y) * length];
        save_convert<length / 2>(out, v);
      }

      /**
         @brief This accessor routine returns a colorspinor_wrapper to this object,
         allowing us to overload various operators for manipulating at
         the site level interms of matrix operations.
         @param[in] x_cb Checkerboarded space-time index we are requesting
         @param[in] parity Parity we are requesting
         @return Instance of a colorspinor_wrapper that curries in access to
         this field at the above coordinates.
      */
      __device__ __host__ inline auto operator()(int x_cb, int parity) const
      {
        return colorspinor_wrapper<real, Accessor>(*this, x_cb, parity);
      }

      __device__ __host__ inline void loadGhost(complex v[length / 2], int x, int dim, int dir, int parity = 0) const
      {
        for (int s = 0; s < Ns; s++) {
          for (int c = 0; c < Nc; c++) {
            v[s * Nc + c] = complex(
              static_cast<real>(ghost[2 * dim + dir][(((parity * faceVolumeCB[dim] + x) * Ns + s) * Nc + c) * 2 + 0]),
              static_cast<real>(ghost[2 * dim + dir][(((parity * faceVolumeCB[dim] + x) * Ns + s) * Nc + c) * 2 + 1]));
          }
        }
      }

      template <typename In>
      __device__ __host__ inline void saveGhost(const quda::complex<In> v[length / 2], int x, int dim, int dir,
                                                int parity = 0) const
      {
        for (int s = 0; s < Ns; s++) {
          for (int c = 0; c < Nc; c++) {
            ghost[2 * dim + dir][(((parity * faceVolumeCB[dim] + x) * Ns + s) * Nc + c) * 2 + 0]
              = store_cast<Float>(v[s * Nc + c].real());
            ghost[2 * dim + dir][(((parity * faceVolumeCB[dim] + x) * Ns + s) * Nc + c) * 2 + 1]
              = store_cast<Float>(v[s * Nc + c].imag());
          }
        }
      }

      size_t Bytes() const { return static_cast<size_t>(nParity) * volumeCB * Nc * Ns * 2 * sizeof(Float); }
    };

    template <typename Float, int Ns, int Nc> struct QDPJITDiracOrder {
      using Accessor = QDPJITDiracOrder<Float, Ns, Nc>;
      using real = typename mapper<Float>::type;
      using complex = quda::complex<real>;
      Float *field;
      index_t volumeCB;
      int nParity;
      QDPJITDiracOrder(const ColorSpinorField &a, int = 1, Float *field_ = 0, float * = 0) :
        field(field_ ? field_ : a.data<Float *>()), volumeCB(a.VolumeCB()), nParity(a.SiteSubset())
      {
        check_legacy_index("QDPJIT", static_cast<size_t>(a.SiteSubset()) * a.VolumeCB() * 2 * Ns * Nc);
      }

      __device__ __host__ inline void load(complex v[Ns * Nc], int x, int parity = 0) const
      {
        for (int s = 0; s < Ns; s++) {
          for (int c = 0; c < Nc; c++) {
            v[s * Nc + c] = complex(static_cast<real>(field[(((0 * Nc + c) * Ns + s) * 2 + parity) * volumeCB + x]),
                                    static_cast<real>(field[(((1 * Nc + c) * Ns + s) * 2 + parity) * volumeCB + x]));
          }
        }
      }

      template <typename In>
      __device__ __host__ inline void save(const quda::complex<In> v[Ns * Nc], int x, int parity = 0) const
      {
        for (int s = 0; s < Ns; s++) {
          for (int c = 0; c < Nc; c++) {
            field[(((0 * Nc + c) * Ns + s) * 2 + parity) * volumeCB + x] = store_cast<Float>(v[s * Nc + c].real());
            field[(((1 * Nc + c) * Ns + s) * 2 + parity) * volumeCB + x] = store_cast<Float>(v[s * Nc + c].imag());
          }
        }
      }

      /**
         @brief This accessor routine returns a colorspinor_wrapper to this object,
         allowing us to overload various operators for manipulating at
         the site level interms of matrix operations.
         @param[in] x_cb Checkerboarded space-time index we are requesting
         @param[in] parity Parity we are requesting
         @return Instance of a colorspinor_wrapper that curries in access to
         this field at the above coordinates.
      */
      __device__ __host__ inline auto operator()(int x_cb, int parity) const
      {
        return colorspinor_wrapper<real, Accessor>(*this, x_cb, parity);
      }

      size_t Bytes() const { return static_cast<size_t>(nParity) * volumeCB * Nc * Ns * 2 * sizeof(Float); }
    };

    /**
     * struct to define order of spinor fields in OpenQCD
     *
     * @tparam     Float  Underlying type of data (precision)
     * @tparam     Ns     Number of spin degrees of freedom
     * @tparam     Nc     Number of color degrees of freedom
     */
    template <typename Float, int Ns, int Nc> struct OpenQCDDiracOrder {
      using Accessor = OpenQCDDiracOrder<Float, Ns, Nc>;
      using real = typename mapper<Float>::type;
      using complex = quda::complex<real>;

      static constexpr int length = 2 * Ns * Nc; // 12 complex (2 floats) numbers per spinor color field
      Float *field;
      size_t offset;
      Float *ghost[8];
      index_t volumeCB;
      index_t faceVolumeCB[4];
      int nParity;
      const int dim[4]; // xyzt convention
      const int L[4];   // txyz convention

      OpenQCDDiracOrder(const ColorSpinorField &a, int = 1, Float *field_ = 0, float * = 0) :
        field(field_ ? field_ : a.data<Float *>()),
        offset(a.Bytes() / (2 * sizeof(Float))), // TODO: What's this for??
        volumeCB(a.VolumeCB()),
        nParity(a.SiteSubset()),
        dim {a.X(0), a.X(1), a.X(2), a.X(3)}, // *local* lattice dimensions, xyzt
        L {a.X(3), a.X(0), a.X(1), a.X(2)}    // *local* lattice dimensions, txyz
      {
        if constexpr (length != 24) { errorQuda("Spinor field length %d not supported", length); }
        check_legacy_index("OpenQCD", static_cast<size_t>(L[0]) * L[1] * L[2] * L[3] * length);
      }

      /**
       * @brief      Gets the offset in Floats from the openQCD base pointer to
       *             the spinor field.
       *
       * @param[in]  x       Checkerboard index coming from quda
       * @param[in]  parity  The parity coming from quda
       *
       * @return     The offset.
       */
      __device__ __host__ inline index_t getSpinorOffset(int x_cb, int parity) const
      {
        int x_quda[4], x[4];
        getCoords(x_quda, x_cb, dim, parity); // x_quda contains xyzt local Carthesian corrdinates
        openqcd::rotate_coords(x_quda, x);    // xyzt -> txyz, x = openQCD local Carthesian lattice coordinate
        return static_cast<index_t>(openqcd::ipt(x, L)) * length;
      }

      __device__ __host__ inline void load(complex v[length / 2], int x_cb, int parity = 0) const
      {
        auto in = &field[getSpinorOffset(x_cb, parity)];
        load_convert<length / 2>(v, in);
      }

      template <typename In>
      __device__ __host__ inline void save(const quda::complex<In> v[length / 2], int x_cb, int parity = 0) const
      {
        auto out = &field[getSpinorOffset(x_cb, parity)];
        save_convert<length / 2>(out, v);
      }

      /**
         @brief This accessor routine returns a colorspinor_wrapper to this object,
         allowing us to overload various operators for manipulating at
         the site level interms of matrix operations.
         @param[in] x_cb Checkerboarded space-time index we are requesting
         @param[in] parity Parity we are requesting
         @return Instance of a colorspinor_wrapper that curries in access to
         this field at the above coordinates.
      */
      __device__ __host__ inline auto operator()(int x_cb, int parity) const
      {
        return colorspinor_wrapper<real, Accessor>(*this, x_cb, parity);
      }

      size_t Bytes() const { return static_cast<size_t>(nParity) * volumeCB * Nc * Ns * 2 * sizeof(Float); }
    }; // openQCDDiracOrder

  } // namespace colorspinor

  template <typename T, int Ns, int Nc, bool project = false, bool disable_ghost = false> struct colorspinor_mapper {
    typedef colorspinor::FloatNOrder<T, Ns, Nc, project, disable_ghost> type;
  };

  template <typename T, QudaFieldOrder order, int Ns, int Nc> struct colorspinor_order_mapper {
  };
  template <typename T, int Ns, int Nc> struct colorspinor_order_mapper<T, QUDA_SPACE_COLOR_SPIN_FIELD_ORDER, Ns, Nc> {
    typedef colorspinor::SpaceColorSpinorOrder<T, Ns, Nc> type;
  };
  template <typename T, int Ns, int Nc> struct colorspinor_order_mapper<T, QUDA_SPACE_SPIN_COLOR_FIELD_ORDER, Ns, Nc> {
    typedef colorspinor::SpaceSpinorColorOrder<T, Ns, Nc> type;
  };

  // specializations for native orderings
  template <typename T, int Ns, int Nc> struct colorspinor_order_mapper<T, QUDA_NATIVE_FIELD_ORDER, Ns, Nc> {
    typedef colorspinor::FloatNOrder<T, Ns, Nc> type;
  };

} // namespace quda
