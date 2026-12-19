#pragma once

/**
 * @file  gauge_field_order.h
 * @brief Main header file for host and device accessors to GaugeFields
 *
 */

#include <cassert>
#include <cstdint>
#include <type_traits>
#include <limits>

#include <register_traits.h>
#include <math_helper.h>
#include <convert.h>
#include <complex_quda.h>
#include <quda_matrix.h>
#include <index_helper.cuh>
#include <fast_intdiv.h>
#include <atomic_helper.h>
#include <gauge_field.h>
#include <index_helper.cuh>
#include <load_store.h>
#include <aos.h>
#include <transform_reduce.h>
#include <tma_helper.hpp>

namespace quda {

#ifdef BITPACK_GAUGE
  constexpr bool gauge_bitpack() { return true; }
#else
  constexpr bool gauge_bitpack() { return false; }
#endif

  /**
     @brief gauge_wrapper is an internal class that is used to wrap
     instances of gauge accessors, currying in a specific location on
     the field.  The operator() accessors in gauge-field accessors
     return instances to this class, allowing us to then use operator
     overloading upon this class to interact with the Matrix class.
     As a result we can include gauge-field accessors directly in
     Matrix expressions in kernels without having to declare
     temporaries with explicit calls to the load/save methods in the
     gauge-field accessors.
   */
  template <typename Float, typename T>
    struct gauge_wrapper {
      const int dim;
      const int x_cb;
      const int parity;
      const Float phase;
      T &gauge;

      /**
	 @brief gauge_wrapper constructor
	 @param[in] gauge Gauge field accessor we are wrapping
	 @param[in] dim Dimension we are accessing
	 @param[in] x_cb Checkerboarded space-time index we are accessing
	 @param[in] parity Parity we are accessing
       */
      __device__ __host__ inline gauge_wrapper(T &gauge, int dim, int x_cb, int parity, Float phase = Float(1)) :
        dim(dim), x_cb(x_cb), parity(parity), phase(phase), gauge(gauge)
      {
      }

      /**
	 @brief Assignment operator with Matrix instance as input
	 @param[in] M Matrix we want to store in this accessor
       */
      template <typename M> __device__ __host__ inline void operator=(const M &a) const
      {
        gauge.save(a.data, x_cb, dim, parity);
      }

      /**
         @brief Store a Matrix into this wrapped field location.  The
         matrix scalar type is passed through to save, which keys its
         storage conversion off the incoming register type.
         @tparam U Matrix scalar type
         @tparam N Matrix rank
         @param[in] a Matrix we want to store in this accessor
       */
      template <typename U, int N> __device__ __host__ inline void operator=(const Matrix<complex<U>, N> &a) const
      {
        gauge.save(a.data, x_cb, dim, parity);
      }
    };

    /**
       @brief Assignment operator for the Matrix class with a gauge_wrapper input.
       If the wrapper scalar type differs from the matrix register type, convert after loading.
       @param[in] a Input gauge_wrapper that we use to fill in this matrix instance
     */
    template <typename T, int N>
    template <typename Float, typename S>
    __device__ __host__ inline void Matrix<T, N>::operator=(const gauge_wrapper<Float, S> &a)
    {
      if constexpr (std::is_same_v<real, Float>) {
        a.gauge.load(data, a.x_cb, a.dim, a.parity, a.phase);
      } else {
        Matrix<complex<Float>, N> tmp(a);
        *this = tmp;
      }
    }

    /**
       @brief Constructor for the Matrix class with a gauge_wrapper input.
       If the wrapper scalar type differs from the matrix register type, convert after loading.
       @param[in] a Input gauge_wrapper that we use to fill in this matrix instance
     */
    template <typename T, int N>
    template <typename Float, typename S>
    __device__ __host__ inline Matrix<T, N>::Matrix(const gauge_wrapper<Float, S> &a)
    {
      if constexpr (std::is_same_v<real, Float>) {
        a.gauge.load(data, a.x_cb, a.dim, a.parity, a.phase);
      } else {
        Matrix<complex<Float>, N> tmp(a);
        *this = tmp;
      }
    }

  /**
     @brief gauge_ghost_wrapper is an internal class that is used to
     wrap instances of gauge ghost accessors, currying in a specific
     location and dimension on the field.  The Ghost() accessors in
     gauge-field accessors return instances to this class, allowing us
     to then use operator overloading upon this class to interact with
     the Matrix class.  As a result we can include gauge-field ghost
     accessors directly in Matrix expressions in kernels without
     having to declare temporaries with explicit calls to the
     load/save methods in the gauge-field accessors.
   */
  template <typename Float, typename T>
    struct gauge_ghost_wrapper {
      const int dim;
      const int ghost_idx;
      const int parity;
      const Float phase;
      T &gauge;

      /**
	 @brief gauge_wrapper constructor
	 @param[in] gauge Gauge field accessor we are wrapping
	 @param[in] dim Dimension we are accessing
	 @param[in] ghost_idx Ghost index we are accessing
	 @param[in] parity Parity we are accessing
       */
      __device__ __host__ inline gauge_ghost_wrapper(T &gauge, int dim, int ghost_idx, int parity,
                                                     Float phase = Float(1)) :
        dim(dim), ghost_idx(ghost_idx), parity(parity), phase(phase), gauge(gauge)
      {
      }

      /**
	 @brief Assignment operator with Matrix instance as input
	 @param[in] M Matrix we want to store in this accessot
       */
      template <typename M> __device__ __host__ inline void operator=(const M &a) const
      {
        gauge.saveGhost(a.data, ghost_idx, dim, parity);
      }
    };

    /**
       @brief Assignment operator for the Matrix class with a gauge_ghost_wrapper input.
       If the wrapper scalar type differs from the matrix register type, convert after loading.
       @param[in] a Input gauge_ghost_wrapper that we use to fill in this matrix instance
     */
    template <typename T, int N>
    template <typename Float, typename S>
    __device__ __host__ inline void Matrix<T, N>::operator=(const gauge_ghost_wrapper<Float, S> &a)
    {
      if constexpr (std::is_same_v<real, Float>) {
        a.gauge.loadGhost(data, a.ghost_idx, a.dim, a.parity, a.phase);
      } else {
        Matrix<complex<Float>, N> tmp(a);
        *this = tmp;
      }
    }

    /**
       @brief Constructor for the Matrix class with a gauge_ghost_wrapper input.
       If the wrapper scalar type differs from the matrix register type, convert after loading.
       @param[in] a Input gauge_ghost_wrapper that we use to fill in this matrix instance
     */
    template <typename T, int N>
    template <typename Float, typename S>
    __device__ __host__ inline Matrix<T, N>::Matrix(const gauge_ghost_wrapper<Float, S> &a)
    {
      if constexpr (std::is_same_v<real, Float>) {
        a.gauge.loadGhost(data, a.ghost_idx, a.dim, a.parity, a.phase);
      } else {
        Matrix<complex<Float>, N> tmp(a);
        *this = tmp;
      }
    }

  namespace gauge {

    template <typename Float, typename storeFloat> __host__ __device__ inline constexpr bool fixed_point() { return false; }
    template <> __host__ __device__ inline constexpr bool fixed_point<float, int8_t>() { return true; }
    template <> __host__ __device__ inline constexpr bool fixed_point<float, short>() { return true; }
    template <> __host__ __device__ inline constexpr bool fixed_point<float, int>() { return true; }
    template <> __host__ __device__ inline constexpr bool fixed_point<double, int8_t>() { return true; }
    template <> __host__ __device__ inline constexpr bool fixed_point<double, short>() { return true; }
    template <> __host__ __device__ inline constexpr bool fixed_point<double, int>() { return true; }

    template <typename Float, typename storeFloat> __host__ __device__ inline constexpr bool match() { return false; }
    template<> __host__ __device__ inline constexpr bool match<int,int>() { return true; }
    template<> __host__ __device__ inline constexpr bool match<short,short>() { return true; }

    /**
       @brief fieldorder_wrapper is an internal class that is used to
       wrap instances of FieldOrder accessors, currying in the
       specific location on the field.  This is used as a helper class
       for fixed-point accessors providing the necessary conversion
       and scaling when writing to a fixed-point field.
    */
    template <typename Float, typename storeFloat>
      struct fieldorder_wrapper {
      using value_type = Float;
      using store_t = storeFloat;
      complex<storeFloat> *v;
      const index_t idx;

    private:
      const Float scale;
      const Float scale_inv;

    public:
      static constexpr bool fixed = fixed_point<Float, storeFloat>();

      /**
         @brief fieldorder_wrapper constructor
         @param idx Field index
      */
      __device__ __host__ inline fieldorder_wrapper(complex<storeFloat> *v, index_t idx, Float scale, Float scale_inv) :
        v(v), idx(idx), scale(scale), scale_inv(scale_inv)
      {
      }

      fieldorder_wrapper(const fieldorder_wrapper<Float, storeFloat> &a) = delete;

      fieldorder_wrapper(fieldorder_wrapper<Float, storeFloat> &&a) = default;

      /**
         @brief Assignment operator with fieldorder_wrapper instance as input
         @param a fieldorder_wrapper we are copying from
      */
      __device__ __host__ inline void operator=(const fieldorder_wrapper<Float, storeFloat> &a)
      {
        complex<Float> in = a;
        v[idx] = fixed ?
          complex<storeFloat>(f2i_round<storeFloat>(scale * in.real()), f2i_round<storeFloat>(scale * in.imag())) :
          a.v[a.idx];
      }

      /**
         @brief Assignment operator with fieldorder_wrapper instance as input
         @param a fieldorder_wrapper we are copying from
      */
      template <typename theirFloat, typename theirStoreFloat>
      __device__ __host__ inline void operator=(const fieldorder_wrapper<theirFloat, theirStoreFloat> &a)
      {
        complex<theirFloat> in = a;
        v[idx] = fixed ?
          complex<storeFloat>(f2i_round<storeFloat>(scale * in.real()), f2i_round<storeFloat>(scale * in.imag())) :
          complex<storeFloat>(store_cast<storeFloat>(in.real()), store_cast<storeFloat>(in.imag()));
      }

      /**
         @brief Assignment operator with complex number instance as input
         @param a Complex number we want to store in this accessor
      */
      template <typename theirFloat> __device__ __host__ inline void operator=(const complex<theirFloat> &a)
      {
        if constexpr (match<storeFloat, theirFloat>()) {
          v[idx] = complex<storeFloat>(a.x, a.y);
        } else {
          v[idx] = fixed ? complex<storeFloat>(f2i_round<storeFloat>(scale * a.x), f2i_round<storeFloat>(scale * a.y)) :
                           complex<storeFloat>(store_cast<storeFloat>(a.x), store_cast<storeFloat>(a.y));
        }
      }

      /**
         @brief complex cast operator
      */
      __device__ __host__ inline operator complex<Float>() const
      {
        complex<storeFloat> tmp = v[idx];
        if constexpr (fixed) return scale_inv * complex<Float>(static_cast<Float>(tmp.x), static_cast<Float>(tmp.y));
        return complex<Float>(static_cast<Float>(tmp.x), static_cast<Float>(tmp.y));
      }

      /**
       * @brief returns the pointer of this wrapper object
       */
      __device__ __host__ inline auto data() const { return &v[idx]; }

      /**
       * @brief returns the scale of this wrapper object
       */
      __device__ __host__ inline auto get_scale() const { return scale; }

      /**
       * @brief returns the scale_inv of this wrapper object
       */
      __device__ __host__ inline auto get_scale_inv() const { return scale_inv; }

      /**
         @brief negation operator
         @return negation of this complex number
      */
      __device__ __host__ inline complex<Float> operator-() const
      {
        return fixed ? -scale_inv * static_cast<complex<Float>>(v[idx]) : -static_cast<complex<Float>>(v[idx]);
      }

      /**
         @brief Operator+= with complex number instance as input
           @param a Complex number we want to add to this accessor
      */
      template <typename theirFloat> __device__ __host__ inline void operator+=(const complex<theirFloat> &a)
      {
        if constexpr (match<storeFloat, theirFloat>()) {
          v[idx] += complex<storeFloat>(a.x, a.y);
        } else {
          v[idx] += fixed ? complex<storeFloat>(f2i_round<storeFloat>(scale * a.x), f2i_round<storeFloat>(scale * a.y)) :
                            complex<storeFloat>(store_cast<storeFloat>(a.x), store_cast<storeFloat>(a.y));
        }
      }

      /**
         @brief Operator-= with complex number instance as input
         @param a Complex number we want to subtract from this accessor
      */
      template <typename theirFloat> __device__ __host__ inline void operator-=(const complex<theirFloat> &a)
      {
        if constexpr (match<storeFloat, theirFloat>()) {
          v[idx] -= complex<storeFloat>(a.x, a.y);
        } else {
          v[idx] -= fixed ? complex<storeFloat>(f2i_round<storeFloat>(scale * a.x), f2i_round<storeFloat>(scale * a.y)) :
                            complex<storeFloat>(store_cast<storeFloat>(a.x), store_cast<storeFloat>(a.y));
        }
      }
      };

    template<typename Float, typename storeFloat>
    __device__ __host__ inline complex<Float> operator*(const Float &a, const fieldorder_wrapper<Float,storeFloat> &b)
    {
      return a * static_cast<complex<Float>>(b);
    }

    template <typename Float, typename storeFloat>
    __device__ __host__ inline complex<Float> operator*(const complex<Float> &a,
                                                        const fieldorder_wrapper<Float, storeFloat> &b)
    {
      return a * static_cast<complex<Float>>(b);
    }

    template <typename Float, typename storeFloat>
    __device__ __host__ inline complex<Float> operator+(const fieldorder_wrapper<Float, storeFloat> &a,
                                                        const complex<Float> &b)
    {
      return static_cast<complex<Float>>(a) + b;
    }

    template <typename Float, typename storeFloat>
    __device__ __host__ inline complex<Float> operator+(const complex<Float> &a,
                                                        const fieldorder_wrapper<Float, storeFloat> &b)
    {
      return a + static_cast<complex<Float>>(b);
    }

    template <typename Float, typename storeFloat>
    __device__ __host__ inline complex<Float> conj(const fieldorder_wrapper<Float, storeFloat> &a)
    {
      return conj(static_cast<complex<Float>>(a));
    }

    /**
       @brief The magnitude that the largest fixed-point value represents.  For coarse-link fields
       this is the scale set by the multigrid setup.  Other fields are scaled by the link bound
       alone, as in the native accessors, since their scale holds the long-link coefficient.
       @param[in] U The field being accessed
       @return The magnitude of the largest fixed-point value
    */
    inline real_t fixed_point_max(const GaugeField &U)
    {
      return U.LinkType() == QUDA_COARSE_LINKS ? U.Scale() * U.LinkScale() : U.LinkScale();
    }

    /**
       @brief Check that the ghost zone of a direction (in elements)
       can be indexed with index_t.  Errors with a pointer to
       QUDA_64BIT_INDEXING otherwise.
       @param[in] order Name of the accessor (for the error message)
       @param[in] max_index Number of elements in the ghost zone of one direction
    */
    inline void check_ghost_index(const char *order, size_t max_index)
    {
      if (max_index > static_cast<size_t>(std::numeric_limits<index_t>::max()))
        errorQuda("Gauge ghost zone in %s order with %lu elements is too large for %d-bit field indexing: "
                  "enable QUDA_64BIT_INDEXING",
                  order, static_cast<unsigned long>(max_index), static_cast<int>(8 * sizeof(index_t)));
    }

    template <typename Float, int nColor, QudaGaugeFieldOrder order, typename storeFloat> struct Accessor {
      static constexpr bool is_mma_compatible = false;
      mutable complex<Float> dummy;
      Accessor(const GaugeField &, void * = nullptr, void ** = nullptr)
      {
        errorQuda("Not implemented for order=%d", order);
      }

      void resetScale(real_t) { }

      __device__ __host__ complex<Float> &operator()(int, int, int, int, int) const { return dummy; }
    };

    template <typename Float, int nColor, QudaGaugeFieldOrder order, bool native_ghost, typename storeFloat>
    struct GhostAccessor {
      mutable complex<Float> dummy;
      GhostAccessor(const GaugeField &, void * = nullptr, void ** = nullptr)
      {
        errorQuda("Not implemented for order=%d", order);
      }

      void resetScale(real_t) { }

      __device__ __host__ complex<Float> &operator()(int, int, int, int, int) const { return dummy; }
    };

    template <typename Float, int nColor, typename storeFloat>
    struct Accessor<Float, nColor, QUDA_QDP_GAUGE_ORDER, storeFloat> {
      using wrapper = fieldorder_wrapper<Float, storeFloat>;
      static constexpr bool is_mma_compatible = false;
      complex <storeFloat> *u[QUDA_MAX_GEOMETRY];
      const index_t volumeCB;
      const int geometry;
      const index_t cb_offset;
      Float scale = static_cast<Float>(1.0);
      Float scale_inv = static_cast<Float>(1.0);
      static constexpr bool fixed = fixed_point<Float,storeFloat>();

      Accessor(const GaugeField &U, void *gauge_ = 0, void ** = 0) :
        volumeCB(U.VolumeCB()),
        geometry(U.Geometry()),
        cb_offset((U.Bytes() >> 1) / (sizeof(complex<storeFloat>) * U.Geometry()))
      {
        // each direction is indexed in complex elements by index_t: check that two parities fit
        if (const size_t elements = (U.Bytes() / sizeof(complex<storeFloat>)) / U.Geometry();
            elements > static_cast<size_t>(std::numeric_limits<index_t>::max()))
          errorQuda("Gauge field with %lu complex elements per direction is too large for %d-bit field indexing: "
                    "enable QUDA_64BIT_INDEXING",
                    static_cast<unsigned long>(elements), static_cast<int>(8 * sizeof(index_t)));
        for (int d = 0; d < U.Geometry(); d++)
          u[d] = gauge_ ? static_cast<complex<storeFloat> **>(gauge_)[d] : U.data<complex<storeFloat> *>(d);
        resetScale(fixed_point_max(U));
      }

      void resetScale(real_t max_)
      {
        const Float max = static_cast<Float>(max_);
        if (fixed) {
          scale = static_cast<Float>(std::numeric_limits<storeFloat>::max()) / max;
          scale_inv = max / static_cast<Float>(std::numeric_limits<storeFloat>::max());
        }
      }

      __device__ __host__ inline wrapper operator()(int d, int parity, int x, int row, int col) const
      {
        return wrapper(u[d], parity * cb_offset + (static_cast<index_t>(x) * nColor + row) * nColor + col, scale,
                       scale_inv);
      }

      template <typename theirFloat>
      __device__ __host__ inline void atomic_add(int dim, int parity, int x_cb, int row, int col,
                                                 const complex<theirFloat> &val) const
      {
        using vec2 = array<storeFloat, 2>;
        vec2 *u2 = reinterpret_cast<vec2 *>(u[dim] + parity * cb_offset
                                            + (static_cast<index_t>(x_cb) * nColor + row) * nColor + col);

        vec2 val_ = (fixed && !match<storeFloat, theirFloat>()) ?
          vec2 {f2i_round<storeFloat>(scale * val.real()), f2i_round<storeFloat>(scale * val.imag())} :
          vec2 {store_cast<storeFloat>(val.real()), store_cast<storeFloat>(val.imag())};

        atomic_fetch_add(u2, val_);
      }

      /**
         @brief Wrapper to transform_reduce which is called by the
         reducer functions, e.g., norm2 and abs_max
         @tparam reducer The reduction operation we which to apply
         @param[in] location The location of execution
         @param[in] dim The dimension of of the field we wish to
         reduce.  If dim = -1, then we reduce over all dimensions.
         @param[in] h The helper functor which acts as the transformer
         in transform_reduce
       */
      template <typename reducer, typename helper>
      __host__ auto transform_reduce(QudaFieldLocation location, int dim, helper h) const
      {
        if (dim >= geometry) errorQuda("Request dimension %d exceeds dimensionality of the field %d", dim, geometry);
        int lower = (dim == -1) ? 0 : dim;
        int ndim = (dim == -1 ? geometry : 1);
        std::vector<typename reducer::reduce_t> result(ndim);
        std::vector<complex<storeFloat> *> v(ndim);
        for (int d = 0; d < ndim; d++) v[d] = u[d + lower];
        // the reductions are instantiated for 32-bit counts: volumeCB is index_t but the count per direction fits
        const auto count_ = 2 * volumeCB * nColor * nColor;
        if (count_ > std::numeric_limits<unsigned int>::max())
          errorQuda("Reduction count %lu is too large", static_cast<size_t>(count_));
        ::quda::transform_reduce<reducer>(location, result, v, static_cast<unsigned int>(count_), h);
        auto total = reducer::init();
        for (auto &res : result) total = reducer::apply(total, res);
        return total;
      }
    };

    template <typename Float, int nColor, bool native_ghost, typename storeFloat>
    struct GhostAccessor<Float, nColor, QUDA_QDP_GAUGE_ORDER, native_ghost, storeFloat> {
      using wrapper = fieldorder_wrapper<Float, storeFloat>;
      complex<storeFloat> *ghost[8] = {};
      index_t ghostOffset[8] = {};
      Float scale = static_cast<Float>(1.0);
      Float scale_inv = static_cast<Float>(1.0);
      static constexpr bool fixed = fixed_point<Float,storeFloat>();

      GhostAccessor(const GaugeField &U, void * = nullptr, void **ghost_ = nullptr)
      {
        for (int d=0; d<4; d++) {
          ghost[d] = ghost_ ? static_cast<complex<storeFloat> *>(ghost_[d]) :
            U.GhostExchange() == QUDA_GHOST_EXCHANGE_PAD ?
                              static_cast<complex<storeFloat> *>(const_cast<void *>(U.Ghost()[d].data())) :
                              nullptr;
          ghostOffset[d] = static_cast<index_t>(U.Nface()) * U.SurfaceCB(d) * U.Ncolor() * U.Ncolor();
          check_ghost_index("QDP/MILC", 2 * static_cast<size_t>(ghostOffset[d]));

          ghost[d + 4] = (U.Geometry() != QUDA_COARSE_GEOMETRY) ? nullptr :
            ghost_                                              ? static_cast<complex<storeFloat> *>(ghost_[d + 4]) :
            U.GhostExchange() == QUDA_GHOST_EXCHANGE_PAD ?
                     static_cast<complex<storeFloat> *>(const_cast<void *>(U.Ghost()[d + 4].data())) :
                     nullptr;
          ghostOffset[d + 4] = static_cast<index_t>(U.Nface()) * U.SurfaceCB(d) * U.Ncolor() * U.Ncolor();
          check_ghost_index("QDP/MILC", 2 * static_cast<size_t>(ghostOffset[d + 4]));
        }

        resetScale(fixed_point_max(U));
      }

      void resetScale(real_t max_)
      {
        const Float max = static_cast<Float>(max_);
        if (fixed) {
          scale = static_cast<Float>(std::numeric_limits<storeFloat>::max()) / max;
          scale_inv = max / static_cast<Float>(std::numeric_limits<storeFloat>::max());
        }
      }

      __device__ __host__ inline wrapper operator()(int d, int parity, int x, int row, int col) const
      {
        return wrapper(ghost[d], parity * ghostOffset[d] + (static_cast<index_t>(x) * nColor + row) * nColor + col,
                       scale, scale_inv);
      }
    };

    template <typename Float, int nColor, typename storeFloat>
    struct Accessor<Float, nColor, QUDA_MILC_GAUGE_ORDER, storeFloat> {
      using wrapper = fieldorder_wrapper<Float, storeFloat>;
      static constexpr bool is_mma_compatible = true;
      complex<storeFloat> *u;
      const index_t volumeCB;
      const int geometry;
      Float scale = static_cast<Float>(1.0);
      Float scale_inv = static_cast<Float>(1.0);
      static constexpr bool fixed = fixed_point<Float,storeFloat>();

      Accessor(const GaugeField &U, void *gauge_ = nullptr, void ** = nullptr) :
        u(gauge_ ? static_cast<complex<storeFloat> *>(gauge_) : U.data<complex<storeFloat> *>()),
        volumeCB(U.VolumeCB()),
        geometry(U.Geometry())
      {
        if (const size_t elements = U.Bytes() / sizeof(complex<storeFloat>);
            elements > static_cast<size_t>(std::numeric_limits<index_t>::max()))
          errorQuda("Gauge field with %lu complex elements is too large for %d-bit field indexing: "
                    "enable QUDA_64BIT_INDEXING",
                    static_cast<unsigned long>(elements), static_cast<int>(8 * sizeof(index_t)));
        resetScale(fixed_point_max(U));
      }

      void resetScale(real_t max_)
      {
        const Float max = static_cast<Float>(max_);
        if (fixed) {
          scale = static_cast<Float>(std::numeric_limits<storeFloat>::max()) / max;
          scale_inv = max / static_cast<Float>(std::numeric_limits<storeFloat>::max());
        }
      }

      /**
       * @brief Creates a fieldorder_wrapper object whose pointer points to the start of
       * the memory chunk corresponds to the matrix at d, parity, x, row, col.
       */
      __device__ __host__ inline auto operator()(int d, int parity, int x, int row, int col) const
      {
        return wrapper(u, (((parity * volumeCB + x) * geometry + d) * nColor + row) * nColor + col, scale, scale_inv);
      }

      template <typename theirFloat>
      __device__ __host__ inline void atomic_add(int dim, int parity, int x_cb, int row, int col,
                                                 const complex<theirFloat> &val) const
      {
        using vec2 = array<storeFloat, 2>;
        vec2 *u2 = reinterpret_cast<vec2*>(u + (((parity*volumeCB+x_cb)*geometry + dim)*nColor + row)*nColor + col);

        vec2 val_ = (fixed && !match<storeFloat, theirFloat>()) ?
          vec2 {f2i_round<storeFloat>(scale * val.real()), f2i_round<storeFloat>(scale * val.imag())} :
          vec2 {store_cast<storeFloat>(val.real()), store_cast<storeFloat>(val.imag())};

        atomic_fetch_add(u2, val_);
      }

      /**
         @brief Wrapper to transform_reduce which is called by the
         reducer functions, e.g., norm2 and abs_max
         @tparam reducer The reduction operation we which to apply
         @param[in] location The location of execution
         @param[in] dim The dimension of of the field we wish to
         reduce.  If dim = -1, then we reduce over all dimensions.
         @param[in] h The helper functor which acts as the transformer
         in transform_reduce
       */
      template <typename reducer, typename helper>
      __host__ auto transform_reduce(QudaFieldLocation location, int dim, helper h) const
      {
        if (dim >= geometry) errorQuda("Request dimension %d exceeds dimensionality of the field %d", dim, geometry);
        // the reductions are instantiated for 32-bit counts: volumeCB is index_t but the count per parity fits
        const auto count_ = (dim == -1 ? geometry : 1) * volumeCB * nColor * nColor; // items per parity
        if (count_ > std::numeric_limits<unsigned int>::max())
          errorQuda("Reduction count %lu is too large", static_cast<size_t>(count_));
        const unsigned int count = count_;
        auto init = reducer::init();
        std::vector<decltype(init)> result = {init, init};
        std::vector<decltype(u)> v
          = {u + 0 * volumeCB * geometry * nColor * nColor, u + 1 * volumeCB * geometry * nColor * nColor};
        if (dim == -1) {
          ::quda::transform_reduce<reducer>(location, result, v, count, h);
        } else {
          ::quda::transform_reduce<reducer>(location, result, v, count, h, milc_mapper(dim, geometry, nColor * nColor));
        }

        return reducer::apply(result[0], result[1]);
      }
    };

    template <typename Float, int nColor, bool native_ghost, typename storeFloat>
    struct GhostAccessor<Float, nColor, QUDA_MILC_GAUGE_ORDER, native_ghost, storeFloat> {
      using wrapper = fieldorder_wrapper<Float, storeFloat>;
      complex<storeFloat> *ghost[8] = {};
      index_t ghostOffset[8] = {};
      Float scale = static_cast<Float>(1.0);
      Float scale_inv = static_cast<Float>(1.0);
      static constexpr bool fixed = fixed_point<Float,storeFloat>();

      GhostAccessor(const GaugeField &U, void * = nullptr, void **ghost_ = nullptr)
      {
        for (int d=0; d<4; d++) {
          ghost[d] = ghost_ ? static_cast<complex<storeFloat> *>(ghost_[d]) :
            U.GhostExchange() == QUDA_GHOST_EXCHANGE_PAD ?
                              static_cast<complex<storeFloat> *>(const_cast<void *>(U.Ghost()[d].data())) :
                              nullptr;
          ghostOffset[d] = static_cast<index_t>(U.Nface()) * U.SurfaceCB(d) * U.Ncolor() * U.Ncolor();
          check_ghost_index("QDP/MILC", 2 * static_cast<size_t>(ghostOffset[d]));

          ghost[d + 4] = (U.Geometry() != QUDA_COARSE_GEOMETRY) ? nullptr :
            ghost_                                              ? static_cast<complex<storeFloat> *>(ghost_[d + 4]) :
            U.GhostExchange() == QUDA_GHOST_EXCHANGE_PAD ?
                     static_cast<complex<storeFloat> *>(const_cast<void *>(U.Ghost()[d + 4].data())) :
                     nullptr;
          ghostOffset[d + 4] = static_cast<index_t>(U.Nface()) * U.SurfaceCB(d) * U.Ncolor() * U.Ncolor();
          check_ghost_index("QDP/MILC", 2 * static_cast<size_t>(ghostOffset[d + 4]));
        }

        resetScale(fixed_point_max(U));
      }

      void resetScale(real_t max_)
      {
        const Float max = static_cast<Float>(max_);
        if (fixed) {
          scale = static_cast<Float>(std::numeric_limits<storeFloat>::max()) / max;
          scale_inv = max / static_cast<Float>(std::numeric_limits<storeFloat>::max());
        }
      }

      /**
       * @brief Creates a fieldorder_wrapper object with the pointer
       * that points to the memory chunk at d, parity, x, row, col
       */
      __device__ __host__ inline wrapper operator()(int d, int parity, int x, int row, int col) const
      {
        return wrapper(ghost[d], parity * ghostOffset[d] + (static_cast<index_t>(x) * nColor + row) * nColor + col,
                       scale, scale_inv);
      }
    };

    /**
       @brief Complex index for QUDA_NATIVE_GAUGE_ORDER, matching gauge::FloatNOrder bulk
       raw_load/raw_save layout (vector chunks of N reals plus optional Nrem remainder).

       Two equivalent implementations: real indexing (#if 0) as reference; complex indexing (#else)
       default for fewer ops. Toggle #if 0 to compare or debug.

       The stride and offset are index_t so that all index arithmetic is promoted to index_t (unsigned, 32- or 64-bit
       according to QUDA_64BIT_INDEXING) rather than being evaluated in signed int, which overflows at 2^31.
     */
    template <int nColor, int N>
    __device__ __host__ inline index_t indexFloatN(int dim, int parity, int x_cb, int row, int col, index_t stride,
                                                   index_t offset_cb, int geometry)
    {
#if 0
      // real-value indexing (reference; must match gauge::FloatNOrder bulk raw_load/raw_save)
      constexpr int reconLen = nColor * nColor * 2;
      constexpr int M = reconLen / N;
      constexpr int Nrem = reconLen - M * N;

      const int k = row * nColor + col;
      const int r = k + k;
      index_t float_off;
      if (Nrem == 0 || r < M * N) {
        const int i = r / N;
        const int off = r % N;
        float_off = N * (stride * (dim * M + i) + x_cb) + off;
      } else {
        const int off2 = r - M * N;
        float_off = stride * (geometry * M * N + dim * Nrem) + Nrem * x_cb + off2;
      }
      return parity * offset_cb + static_cast<index_t>(float_off >> 1);
#else
      // complex-value indexing (optimal; equivalent to real path above when N is even)
      static_assert(N % 2 == 0, "indexFloatN expects even vector width N (reals per vector load)");
      constexpr int length = nColor * nColor;
      constexpr int reconLen = 2 * length;
      constexpr int M = reconLen / N;
      constexpr int Nrem = reconLen - M * N;
      constexpr int kMainLim = (M * N + 1) / 2;

      const int k = row * nColor + col;
      if (Nrem == 0 || k < kMainLim) {
        const int j = k / (N / 2);
        const int i = k % (N / 2);
        return parity * offset_cb + static_cast<index_t>((N / 2) * (stride * (dim * M + j) + x_cb) + i);
      } else {
        const int off2 = k + k - M * N;
        return parity * offset_cb
          + static_cast<index_t>((stride * (geometry * M * N + dim * Nrem) + Nrem * x_cb + off2) >> 1);
      }
#endif
    }

    template <typename Float, int nColor, typename storeFloat>
    struct Accessor<Float, nColor, QUDA_NATIVE_GAUGE_ORDER, storeFloat> {
      using wrapper = fieldorder_wrapper<Float, storeFloat>;
      static constexpr bool is_mma_compatible = false;
      complex<storeFloat> *u;
      const index_t offset_cb;
      const unsigned int volumeCB;
      const index_t stride;
      const int geometry;
      Float scale = static_cast<Float>(1.0);
      Float scale_inv = static_cast<Float>(1.0);
      static constexpr bool fixed = fixed_point<Float,storeFloat>();

      Accessor(const GaugeField &U, void *gauge_ = nullptr, void ** = nullptr) :
        u(gauge_ ? static_cast<complex<storeFloat> *>(gauge_) : U.data<complex<storeFloat> *>()),
        offset_cb((U.Bytes() >> 1) / sizeof(complex<storeFloat>)), // real-valued offset
        volumeCB(U.VolumeCB()),
        stride(U.Stride()),
        geometry(U.Geometry())
      {
        if (U.PerLinkScale()) errorQuda("Element-wise access to a field with per-link scales is not supported");
        if (const size_t elements = U.Bytes() / sizeof(complex<storeFloat>);
            elements > static_cast<size_t>(std::numeric_limits<index_t>::max()))
          errorQuda("Gauge field with %lu complex elements is too large for %d-bit field indexing: "
                    "enable QUDA_64BIT_INDEXING",
                    elements, static_cast<int>(8 * sizeof(index_t)));
        resetScale(fixed_point_max(U));
      }

      void resetScale(real_t max_)
      {
        const Float max = static_cast<Float>(max_);
        if (fixed) {
          scale = static_cast<Float>(std::numeric_limits<storeFloat>::max()) / max;
	  scale_inv = max / static_cast<Float>(std::numeric_limits<storeFloat>::max());
        }
      }

      __device__ __host__ inline wrapper operator()(int dim, int parity, int x_cb, int row, int col) const
      {
        auto index = indexFloatN<nColor, get_vector_order<storeFloat>(nColor * nColor * 2)>(
          dim, parity, x_cb, row, col, stride, offset_cb, geometry);
        return fieldorder_wrapper<Float,storeFloat>(u, index, scale, scale_inv);
      }

      template <typename theirFloat>
      __device__ __host__ void atomic_add(int dim, int parity, int x_cb, int row, int col,
                                          const complex<theirFloat> &val) const
      {
        using vec2 = array<storeFloat, 2>;
        auto index = indexFloatN<nColor, get_vector_order<storeFloat>(nColor * nColor * 2)>(
          dim, parity, x_cb, row, col, stride, offset_cb, geometry);
        vec2 *u2 = reinterpret_cast<vec2 *>(u + index);

        vec2 val_ = (fixed && !match<storeFloat, theirFloat>()) ?
          vec2 {f2i_round<storeFloat>(scale * val.real()), f2i_round<storeFloat>(scale * val.imag())} :
          vec2 {store_cast<storeFloat>(val.real()), store_cast<storeFloat>(val.imag())};

        atomic_fetch_add(u2, val_);
      }

      /**
         @brief Wrapper to transform_reduce which is called by the
         reducer functions, e.g., norm2 and abs_max
         @tparam reducer The reduction operation we which to apply
         @param[in] location The location of execution
         @param[in] dim The dimension of of the field we wish to
         reduce.  If dim = -1, then we reduce over all dimensions.
         @param[in] h The helper functor which acts as the transformer
         in transform_reduce
       */
      template <typename reducer, typename helper>
      __host__ auto transform_reduce(QudaFieldLocation location, int dim, helper h) const
      {
        if (dim >= geometry) errorQuda("Requested dimension %d exceeds dimensionality of the field %d", dim, geometry);
        auto init = reducer::init();

        // reduce count complex elements starting at offset in each parity; the reductions are instantiated for
        // 32-bit counts, so the count per parity must fit
        auto reduce = [&](size_t offset, size_t count) {
          if (count > std::numeric_limits<unsigned int>::max()) errorQuda("Reduction count %lu is too large", count);
          std::vector<decltype(init)> result = {init, init};
          std::vector<decltype(u)> v = {u + 0 * offset_cb + offset, u + 1 * offset_cb + offset};
          ::quda::transform_reduce<reducer>(location, result, v, static_cast<unsigned int>(count), h);
          return reducer::apply(result[0], result[1]);
        };

        if (dim == -1) return reduce(0, static_cast<size_t>(geometry) * stride * nColor * nColor);

        // As in indexFloatN, each dimension stores M vectors of N reals per site, and any remaining
        // Nrem reals per site go in a block after those of all dimensions
        constexpr int reconLen = 2 * nColor * nColor;
        constexpr int N = get_vector_order<storeFloat>(reconLen);
        constexpr int M = reconLen / N;
        constexpr int Nrem = reconLen - M * N;
        auto main = reduce(static_cast<size_t>(stride) * dim * M * N / 2, static_cast<size_t>(stride) * M * N / 2);
        if constexpr (Nrem == 0) {
          return main;
        } else {
          auto rem = reduce(static_cast<size_t>(stride) * (geometry * M * N + dim * Nrem) / 2,
                            static_cast<size_t>(stride) * Nrem / 2);
          return reducer::apply(main, rem);
        }
      }
    };

    template <typename Float, int nColor, bool native_ghost, typename storeFloat>
    struct GhostAccessor<Float, nColor, QUDA_NATIVE_GAUGE_ORDER, native_ghost, storeFloat> {
      using wrapper = fieldorder_wrapper<Float, storeFloat>;
      complex<storeFloat> *ghost[8] = {};
      const unsigned int volumeCB;
      index_t ghostVolumeCB[8] = {};
      Float scale = static_cast<Float>(1.0);
      Float scale_inv = static_cast<Float>(1.0);
      static constexpr bool fixed = fixed_point<Float,storeFloat>();
      Accessor<Float, nColor, QUDA_NATIVE_GAUGE_ORDER, storeFloat> accessor;

      GhostAccessor(const GaugeField &U, void *gauge_, void **ghost_ = 0) :
        volumeCB(U.VolumeCB()),
        accessor(U, gauge_, ghost_)
      {
        for (int d = 0; d < 4; d++) {
          ghost[d] = ghost_ ? static_cast<complex<storeFloat> *>(ghost_[d]) :
            U.GhostExchange() == QUDA_GHOST_EXCHANGE_PAD ?
                              static_cast<complex<storeFloat> *>(const_cast<void *>(U.Ghost()[d].data())) :
                              nullptr;
          ghostVolumeCB[d] = U.Nface() * U.SurfaceCB(d);
          ghost[d + 4] = (U.Geometry() != QUDA_COARSE_GEOMETRY) ? nullptr :
            ghost_                                              ? static_cast<complex<storeFloat> *>(ghost_[d + 4]) :
            U.GhostExchange() == QUDA_GHOST_EXCHANGE_PAD ?
                     static_cast<complex<storeFloat> *>(const_cast<void *>(U.Ghost()[d + 4].data())) :
                     nullptr;
          ghostVolumeCB[d + 4] = U.Nface() * U.SurfaceCB(d);
          if (U.GhostExchange() != QUDA_GHOST_EXCHANGE_NO)
            check_ghost_index("native", 2 * static_cast<size_t>(ghostVolumeCB[d]) * nColor * nColor * 2);
        }
        resetScale(fixed_point_max(U));
      }

      void resetScale(real_t max_)
      {
        accessor.resetScale(max_);
        if (fixed) {
          const Float max = static_cast<Float>(max_);
          scale = static_cast<Float>(std::numeric_limits<storeFloat>::max()) / max;
          scale_inv = max / static_cast<Float>(std::numeric_limits<storeFloat>::max());
        }
      }

      __device__ __host__ inline index_t indexNative(int dim, int parity, int x_cb, int row, int col) const
      {
        constexpr int reconLen = nColor * nColor * 2;
        constexpr int N = get_vector_order<storeFloat>(reconLen);
        constexpr int M = reconLen / N;
        constexpr int Nrem = reconLen - M * N;

        const int k = row * nColor + col;
        const int r = 2 * k;
        index_t float_off;
        if (r < M * N) {
          const int i = r / N;
          const int off = r % N;
          const index_t vec_idx = (i * 2 + parity) * ghostVolumeCB[dim] + x_cb;
          float_off = vec_idx * N + off;
        } else {
          const int off2 = r - M * N;
          float_off = 2 * ghostVolumeCB[dim] * M * N + Nrem * (parity * ghostVolumeCB[dim] + x_cb) + off2;
        }
        return float_off >> 1;
      }

      __device__ __host__ inline wrapper operator()(int d, int parity, int x_cb, int row, int col) const
      {
        return wrapper(ghost[d], indexNative(d, parity, x_cb, row, col), scale, scale_inv);
      }
    };

    /**
       This is a template driven generic gauge field accessor.  To
       deploy for a specifc field ordering, the two operator()
       accessors have to be specialized for that ordering.

       @tparam Float_ Underlying type returned by the accessors
       @tparam nColor Number of colors for the field
       @tparam nSpinCoarse Number of "spin degrees of freedom" (for coarse-link fields only)
       @tparam order Storage order of the field
       @tparam native_ghost Legacy template parameter (native PAD uses disjoint ghost[] like other orders)
       @tparam storeFloat_ Underlying storage type for the field
     */
    template <typename Float_, int nColor, int nSpinCoarse, QudaGaugeFieldOrder order, bool native_ghost = true,
              typename storeFloat_ = Float_>
    struct FieldOrder {

      /** Convenient types */
      using Float = Float_;
      using storeFloat = storeFloat_;
      using mem_t = order_store_t<storeFloat_, order == QUDA_NATIVE_GAUGE_ORDER>;
      using wrapper = fieldorder_wrapper<Float, mem_t>;

      /** An internal reference to the actual field we are accessing */
      const unsigned int volumeCB;
      const int nDim;
      const int_fastdiv geometry;
      const QudaFieldLocation location;
      static constexpr int nColorCoarse = nColor / nSpinCoarse;

      using accessor_type = Accessor<Float, nColor, order, mem_t>;
      static constexpr bool is_mma_compatible = accessor_type::is_mma_compatible;
      accessor_type accessor;
      GhostAccessor<Float, nColor, order, native_ghost, mem_t> ghostAccessor;

      /** Does this field type support ghost zones? */
      static constexpr bool supports_ghost_zone = true;

      /**
       * Constructor for the FieldOrder class
       * @param field The field that we are accessing
       */
      FieldOrder(const GaugeField &U, storeFloat *gauge_ = 0, storeFloat **ghost_ = 0) :
        volumeCB(U.VolumeCB()),
        nDim(U.Ndim()),
        geometry(U.Geometry()),
        location(U.Location()),
        accessor(U, (void *)gauge_, (void **)ghost_),
        ghostAccessor(U, (void *)gauge_, (void **)ghost_)
      {
        if (U.Reconstruct() != QUDA_RECONSTRUCT_NO) errorQuda("GaugeField ordering not supported with reconstruction");
	}

        void resetScale(real_t max)
        {
          accessor.resetScale(max);
	  ghostAccessor.resetScale(max);
        }

        static constexpr bool fixedPoint() { return fixed_point<Float, mem_t>(); }

        /**
         * accessor function
         * @param d dimension index
         * @param parity Parity index
         * @param x 1-d site index
         * @param row row index
         * @param c column index
         */
        __device__ __host__ inline auto operator()(int d, int parity, int x, int row, int col) const
        {
          return accessor(d, parity, x, row, col);
        }

        __device__ __host__ inline auto Ghost(int d, int parity, int x) const { return ghostAccessor(d, parity, x); }

        /**
         * accessor function for the ghost zone
         * @param d dimension index
         * @param parity Parity index
         * @param x 1-d site index
         * @param row row index
         * @param c column index
         */
        __device__ __host__ auto Ghost(int d, int parity, int x, int row, int col) const
        {
          return ghostAccessor(d, parity, x, row, col);
        }
        /**
         * @brief This and the following method (eventually) creates a fieldorder_wrapper object whose pointer points to
         * the start of the memory chunk corresponds to the matrix at d, parity, x. Only available for the
         * QUDA_MILC_GAUGE_ORDER order.

         * @param d dimension index
         * @param parity Parity index
         * @param x 1-d site index
         */
        __device__ __host__ auto wrap_ghost(int d, int parity, int x) const
        {
          return ghostAccessor(d, parity, x, 0, 0);
        }

        /**
         * Specialized complex-member accessor function (for coarse gauge field)
         * @param d dimension index
         * @param parity Parity index
         * @param x 1-d site index
         * @param s_row row spin index
         * @param c_row row color index
         * @param s_col col spin index
         * @param c_col col color index
         */
        __device__ __host__ inline auto operator()(int d, int parity, int x, int s_row, int s_col, int c_row,
                                                   int c_col) const
        {
          return (*this)(d, parity, x, s_row * nColorCoarse + c_row, s_col * nColorCoarse + c_col);
        }

        /**
         * Specialized complex-member accessor function (for coarse gauge field ghost zone)
         * @param d dimension index
         * @param parity Parity index
         * @param x 1-d site index
         * @param s_row row spin index
         * @param c_row row color index
         * @param s_col col spin index
         * @param c_col col color index
         */
        __device__ __host__ inline auto Ghost(int d, int parity, int x, int s_row, int s_col, int c_row, int c_col) const
        {
          return Ghost(d, parity, x, s_row * nColorCoarse + c_row, s_col * nColorCoarse + c_col);
        }

        template <typename theirFloat>
        __device__ __host__ inline void atomicAdd(int d, int parity, int x, int s_row, int s_col, int c_row, int c_col,
                                                  const complex<theirFloat> &val) const
        {
          accessor.atomic_add(d, parity, x, s_row*nColorCoarse + c_row, s_col*nColorCoarse + c_col, val);
        }

        /** Returns the number of field colors */
	__device__ __host__ inline int Ncolor() const { return nColor; }

	/** Returns the field volume */
        __device__ __host__ inline auto Volume() const { return 2 * volumeCB; }

        /** Returns the field volume */
        __device__ __host__ inline auto VolumeCB() const { return volumeCB; }

        /** Returns the field geometric dimension */
        __device__ __host__ inline int Ndim() const { return nDim; }

	/** Returns the field geometry */
	__device__ __host__ inline int Geometry() const { return geometry; }

	/** Returns the number of coarse gauge field spins */
	__device__ __host__ inline int NspinCoarse() const { return nSpinCoarse; }

	/** Returns the number of coarse gauge field colors */
	__device__ __host__ inline int NcolorCoarse() const { return nColorCoarse; }

	/**
	 * @brief Returns the L1 norm of the field in a given dimension
	 * @param[in] dim Which dimension we are taking the norm of (dim=-1 mean all dimensions)
	 * @return L1 norm
	 */
        __host__ real_t norm1(int dim = -1, bool global = true) const
        {
          commGlobalReductionPush(global);
          auto nrm1 = accessor.template transform_reduce<plus<device_reduce_t>>(location, dim,
                                                                                abs_<double, mem_t>(accessor.scale_inv));
          commGlobalReductionPop();
          return reduction_to_real(nrm1);
        }

        /**
         * @brief Returns the L2 norm squared of the field in a given dimension
         * @param[in] dim Which dimension we are taking the norm of (dim=-1 mean all dimensions)
         * @return L2 norm squared
         */
        __host__ real_t norm2(int dim = -1, bool global = true) const
        {
          commGlobalReductionPush(global);
          auto nrm2 = accessor.template transform_reduce<plus<device_reduce_t>>(
            location, dim, square_<double, mem_t>(accessor.scale_inv));
          commGlobalReductionPop();
          return reduction_to_real(nrm2);
        }

        /**
         * @brief Returns the Linfinity norm of the field in a given dimension
         * @param[in] dim Which dimension we are taking the norm of (dim=-1 mean all dimensions)
         * @return Linfinity norm
         */
        __host__ double abs_max(int dim = -1, bool global = true) const
        {
          using reduce_t = std::conditional_t<is_floatfloat_v<Float>, double, Float>;
          commGlobalReductionPush(global);
          double absmax = accessor.template transform_reduce<maximum<reduce_t>>(
            location, dim, abs_max_<reduce_t, mem_t>(static_cast<reduce_t>(accessor.scale_inv)));
          commGlobalReductionPop();
          return absmax;
        }

        /**
         * @brief Returns the minimum absolute value of the field
         * @param[in] dim Which dimension we are taking the norm of (dim=-1 mean all dimensions)
         * @return Minimum norm
         */
        __host__ double abs_min(int dim = -1, bool global = true) const
        {
          using reduce_t = std::conditional_t<is_floatfloat_v<Float>, double, Float>;
          commGlobalReductionPush(global);
          double absmin = accessor.template transform_reduce<minimum<reduce_t>>(
            location, dim, abs_min_<reduce_t, mem_t>(static_cast<reduce_t>(accessor.scale_inv)));
          commGlobalReductionPop();
          return absmin;
        }

        /** Return the size of the allocation (geometry and parity left out and added as needed in Tunable::bytes) */
        size_t Bytes() const { return static_cast<size_t>(volumeCB) * nColor * nColor * 2ll * sizeof(mem_t); }
    };

      /**
         @brief Generic reconstruction helper with no reconstruction
         @tparam N number of real numbers in each packed gauge matrix
         @tparam Float Storage format (e.g., double, float, short)
         @tparam ghostExchange_ optional template the ghostExchange type
         to avoid the run-time overhead (dummy for trivial reconstruct
         type)
      */
    template <int N, typename Float, QudaReconstructType, QudaGhostExchange ghostExchange_,
              QudaStaggeredPhase = QUDA_STAGGERED_PHASE_NO, bool = false>
    struct Reconstruct {
      // bit-packed fp32 gauge fields are stored as 32-bit fixed point and so require scaling
      static constexpr bool is_fixed = isFixed<Float>::value || (gauge_bitpack() && std::is_same_v<Float, float>);
      using real = typename mapper<Float>::type;
      using complex = quda::complex<real>;
      real scale;
      real scale_inv;
      Reconstruct(const GaugeField &u) :
        scale(is_fixed ? static_cast<real>(u.LinkScale()) : static_cast<real>(1.0)),
        scale_inv(is_fixed ? static_cast<real>(1.0) / scale : static_cast<real>(1.0))
      {
      }

      __device__ __host__ inline void Pack(real out[N], const complex in[N / 2]) const
      {
        if constexpr (is_fixed) {
#pragma unroll
          for (int i = 0; i < N / 2; i++) {
            auto outi = mul2({scale_inv, scale_inv}, in[i]);
            out[2 * i + 0] = outi.x;
            out[2 * i + 1] = outi.y;
          }
        } else {
#pragma unroll
          for (int i = 0; i < N / 2; i++) {
            out[2 * i + 0] = in[i].real();
            out[2 * i + 1] = in[i].imag();
          }
        }
      }

      template <bool = false, typename I>
      __device__ __host__ inline void Unpack(complex out[N / 2], const real in[N], int, int, real, const I *,
                                             const int *) const
      {
#pragma unroll
          for (int i = 0; i < N / 2; i++) { out[i] = complex(in[2 * i + 0], in[2 * i + 1]); }
        }

        __device__ __host__ inline real getPhase(const complex[]) const { return 0; }
    };

    /**
       @brief timeBoundary Compute boundary condition correction
       @tparam ghostExchange_ Optional template the ghostExchange type to avoid the run-time overhead
       @tparam shifted Whether this is a shifted field
       @tparam is_ghost Whether this is a
       @param[in] idx extended field linear index
       @param[in] X the gauge field dimensions
       @param[in] R the radii dimenions of the extended region
       @param[in] tBoundary the boundary condition
       @param[in] scale scaling factor to apply
       @param[in] isFirstTimeSliceBound checkerboard index that is the end of the first time slice
       @param[in] isLastTimeSlideBound checkerboad index that is the start of the last time slice
       @param[in] isFirstTimeSlice if we're on the first time slice of nodes
       @param[in] isLastTimeSlide if we're on the last time slice of nodes
       @param[in] ghostExchange if the field is extended or not (determines indexing type)
       @return The scaling factor to be applied
    */
    template <QudaGhostExchange ghostExchange_, bool shifted, bool is_ghost, typename T, typename I>
    __device__ __host__ inline T timeBoundary(int idx, const I X[QUDA_MAX_DIM], const int R[QUDA_MAX_DIM], T tBoundary,
                                              T scale, int firstTimeSliceBound, int lastTimeSliceBound,
                                              bool isFirstTimeSlice, bool isLastTimeSlice,
                                              QudaGhostExchange ghostExchange = QUDA_GHOST_EXCHANGE_NO)
    {
      if (ghostExchange_ == QUDA_GHOST_EXCHANGE_PAD
          || (ghostExchange_ == QUDA_GHOST_EXCHANGE_INVALID && ghostExchange != QUDA_GHOST_EXCHANGE_EXTENDED)) {

        if constexpr (!shifted && is_ghost) { // halo region on the first time slice
          return isFirstTimeSlice ? tBoundary : scale;
        } else if constexpr (shifted && is_ghost) {
          return isLastTimeSlice ? tBoundary : scale;
        } else if (shifted && idx < firstTimeSliceBound) { // shifted link on first time slice
          return isFirstTimeSlice ? tBoundary : scale;
        } else if (!shifted && idx >= lastTimeSliceBound) { // last link on the last time slice
          return isLastTimeSlice ? tBoundary : scale;
        } else {
          return scale;
        }
      } else if (ghostExchange_ == QUDA_GHOST_EXCHANGE_EXTENDED
                 || (ghostExchange_ == QUDA_GHOST_EXCHANGE_INVALID && ghostExchange == QUDA_GHOST_EXCHANGE_EXTENDED)) {
        if (idx >= (R[3] - 1) * X[0] * X[1] * X[2] / 2 && idx < R[3] * X[0] * X[1] * X[2] / 2) {
          // the boundary condition is on the R[3]-1 time slice
          return isFirstTimeSlice ? tBoundary : scale;
        } else if (idx >= (X[3] - R[3] - 1) * X[0] * X[1] * X[2] / 2 && idx < (X[3] - R[3]) * X[0] * X[1] * X[2] / 2) {
          // the boundary condition lies on the X[3]-R[3]-1 time slice
          return isLastTimeSlice ? tBoundary : scale;
        } else {
          return scale;
        }
      }
      return scale;
      }

      // not actually used - here for reference
      template <typename Float, typename I>
      __device__ __host__ inline Float milcStaggeredPhase(int dim, const int x[], const I R[]) {
        // could consider non-extended variant too?
        Float sign = static_cast<Float>(1.0);
	switch (dim) {
	case 0: if ( ((x[3] - R[3]) & 1) != 0)                             sign = -static_cast<Float>(1.0); break;
	case 1: if ( ((x[0] - R[0] + x[3] - R[3]) & 1) != 0)               sign = -static_cast<Float>(1.0); break;
	case 2: if ( ((x[0] - R[0] + x[1] - R[1] + x[3] - R[3]) & 1) != 0) sign = -static_cast<Float>(1.0); break;
	}
	return sign;
      }

      /**
         @brief Gauge reconstruct 12 helper where we reconstruct the
         third row from the cross product of the first two rows
         @tparam Float Storage format (e.g., double, float, short)
         @tparam ghostExchange_ optional template the ghostExchange
         type to avoid the run-time overhead
      */
      template <typename Float, QudaGhostExchange ghostExchange_, QudaStaggeredPhase phase, bool shifted>
      struct Reconstruct<18, Float, QUDA_RECONSTRUCT_12, ghostExchange_, phase, shifted> {
        using real = typename mapper<Float>::type;
        using complex = quda::complex<real>;
        const real anisotropy;
        const real tBoundary;
        const int firstTimeSliceBound;
        const int lastTimeSliceBound;
        const bool isFirstTimeSlice;
        const bool isLastTimeSlice;
        QudaGhostExchange ghostExchange;

        Reconstruct(const GaugeField &u) :
          anisotropy(static_cast<real>(u.Anisotropy())),
          tBoundary(static_cast<real>(static_cast<int>(u.TBoundary()))),
          firstTimeSliceBound(u.X()[0] * u.X()[1] * u.X()[2] / 2),
          lastTimeSliceBound((u.X()[3] - 1) * u.X()[0] * u.X()[1] * u.X()[2] / 2),
          isFirstTimeSlice(comm_coord(3) == 0 ? true : false),
          isLastTimeSlice(comm_coord(3) == comm_dim(3) - 1 ? true : false),
          ghostExchange(u.GhostExchange())
        {
        }

        __device__ __host__ inline void Pack(real out[12], const complex in[9]) const
        {
#pragma unroll
          for (int i = 0; i < 6; i++) {
            out[2 * i + 0] = in[i].real();
            out[2 * i + 1] = in[i].imag();
          }
        }

        template <bool is_ghost = false, typename I>
        __device__ __host__ inline void Unpack(complex out[9], const real in[12], int idx, int dir, real, const I *X,
                                               const int *R) const
        {
#pragma unroll
          for (int i = 0; i < 6; i++) out[i] = complex(in[2 * i + 0], in[2 * i + 1]);

          const real u0 = dir < 3 ?
            anisotropy :
            timeBoundary<ghostExchange_, shifted, is_ghost>(idx, X, R, tBoundary, static_cast<real>(1.0),
                                                            firstTimeSliceBound, lastTimeSliceBound, isFirstTimeSlice,
                                                            isLastTimeSlice, ghostExchange);

          // out[6] = u0*conj(out[1]*out[5] - out[2]*out[4]);
          out[6] = cmul(out[2], out[4]);
          out[6] = cmac(out[1], out[5], -out[6]);
          out[6] = u0 * conj(out[6]);

          // out[7] = u0*conj(out[2]*out[3] - out[0]*out[5]);
          out[7] = cmul(out[0], out[5]);
          out[7] = cmac(out[2], out[3], -out[7]);
          out[7] = u0 * conj(out[7]);

          // out[8] = u0*conj(out[0]*out[4] - out[1]*out[3]);
          out[8] = cmul(out[1], out[3]);
          out[8] = cmac(out[0], out[4], -out[8]);
          out[8] = u0 * conj(out[8]);
        }

        __device__ __host__ inline real getPhase(const complex[]) const { return 0; }
      };

      /**
         @brief Number of reals stored per link of a native momentum
         field.  The momentum is traceless anti-Hermitian, so of the 9
         reals of the Lie algebra (the three complex off-diagonal
         elements and the imaginary parts of the diagonal) only 8 are
         independent: the last diagonal element is reconstructed as
         m22 = -(m00 + m11).  Host (external) momentum fields keep their
         10-real layout.
      */
      constexpr int mom_native_length = 8;

      /**
         @brief Gauge reconstruct helper for a momentum field, between
         the full matrix and the 8 reals stored per link of a native
         field (see mom_native_length).  We label this as
         QUDA_RECONSTRUCT_10 for consistency with the 10-real host
         layout.  For bit-packed fp32 fields the accessor encodes each
         link with its own scale (see FloatNOrder::per_link_encode), so
         no scaling is applied here.
         @tparam Float Storage format (e.g., double, float, short)
         @tparam ghostExchange_ optional template the ghostExchange
         type to avoid the run-time overhead
      */
      template <typename Float, QudaGhostExchange ghostExchange_, QudaStaggeredPhase phase, bool shifted>
      struct Reconstruct<18, Float, QUDA_RECONSTRUCT_10, ghostExchange_, phase, shifted> {
        using real = typename mapper<Float>::type;
        using complex = quda::complex<real>;

        Reconstruct(const GaugeField &) { }

        /**
           @brief Pack a momentum matrix into the reals stored per link
           @param[out] out The stored reals: the off-diagonal elements m01,
           m02 and m12, then the imaginary parts of m00 and m11
           @param[in] in The momentum matrix (row major)
        */
        __device__ __host__ inline void Pack(real out[mom_native_length], const complex in[9]) const
        {
#pragma unroll
          for (int i = 0; i < 2; i++) {
            out[2 * i + 0] = in[i + 1].real();
            out[2 * i + 1] = in[i + 1].imag();
          }
          out[4] = in[5].real();
          out[5] = in[5].imag();
          out[6] = in[0].imag();
          out[7] = in[4].imag();
        }

        /**
           @brief Unpack the reals stored per link into a momentum matrix,
           reconstructing the last diagonal element from tracelessness
           @param[out] out The momentum matrix (row major)
           @param[in] in The stored reals (see Pack)
        */
        template <bool = false, typename I>
        __device__ __host__ inline void Unpack(complex out[9], const real in[mom_native_length], int, int, real,
                                               const I *, const int *) const
        {
          out[0] = complex(0.0, in[6]);
          out[1] = complex(in[0], in[1]);
          out[2] = complex(in[2], in[3]);
          out[3] = complex(-out[1].real(), out[1].imag());
          out[4] = complex(0.0, in[7]);
          out[5] = complex(in[4], in[5]);
          out[6] = complex(-out[2].real(), out[2].imag());
          out[7] = complex(-out[5].real(), out[5].imag());
          out[8] = complex(0.0, -(in[6] + in[7]));
        }

        /**
           @brief Momentum fields carry no phase
           @return Zero
        */
        __device__ __host__ inline real getPhase(const complex[]) const { return 0; }
      };

      /**
         @brief Gauge reconstruct helper for a momentum field accessed in
         its 10-real host layout (m01, m02, m12, then the imaginary
         parts of m00, m11 and m22, and an unused real), as used to copy
         to and from host fields without unpacking the matrix.  A native
         field stores the first 8 of these (see mom_native_length).
         @tparam Float Storage format (e.g., double, float, short)
         @tparam ghostExchange_ optional template the ghostExchange
         type to avoid the run-time overhead
      */
      template <typename Float, QudaGhostExchange ghostExchange_, QudaStaggeredPhase phase, bool shifted>
      struct Reconstruct<10, Float, QUDA_RECONSTRUCT_10, ghostExchange_, phase, shifted> {
        using real = typename mapper<Float>::type;
        using complex = quda::complex<real>;

        Reconstruct(const GaugeField &) { }

        /**
           @brief Pack a momentum link in its host layout into the reals
           stored per link, dropping the last diagonal element and the
           unused real
           @param[out] out The stored reals
           @param[in] in The momentum link in its host layout
        */
        __device__ __host__ inline void Pack(real out[mom_native_length], const complex in[5]) const
        {
#pragma unroll
          for (int i = 0; i < mom_native_length / 2; i++) {
            out[2 * i + 0] = in[i].real();
            out[2 * i + 1] = in[i].imag();
          }
        }

        /**
           @brief Unpack the reals stored per link into a momentum link in
           its host layout, reconstructing the last diagonal element from
           tracelessness
           @param[out] out The momentum link in its host layout
           @param[in] in The stored reals
        */
        template <bool = false, typename I>
        __device__ __host__ inline void Unpack(complex out[5], const real in[mom_native_length], int, int, real,
                                               const I *, const int *) const
        {
#pragma unroll
          for (int i = 0; i < mom_native_length / 2; i++) out[i] = complex(in[2 * i + 0], in[2 * i + 1]);
          out[4] = complex(-(in[6] + in[7]), 0.0);
        }

        /**
           @brief Momentum fields carry no phase
           @return Zero
        */
        __device__ __host__ inline real getPhase(const complex[]) const { return 0; }
      };

      /**
         @brief Gauge reconstruct 13 helper where we reconstruct the
         third row from the cross product of the first two rows, and
         include a non-trivial phase factor
         @tparam Float Storage format (e.g., double, float, short)
         @tparam ghostExchange_ optional template the ghostExchange
         type to avoid the run-time overhead
      */
      template <typename Float, QudaGhostExchange ghostExchange_, QudaStaggeredPhase stag_phase, bool shifted>
      struct Reconstruct<18, Float, QUDA_RECONSTRUCT_13, ghostExchange_, stag_phase, shifted> {
        using real = typename mapper<Float>::type;
        using complex = quda::complex<real>;
        const Reconstruct<18, Float, QUDA_RECONSTRUCT_12, ghostExchange_> reconstruct_12;
        const real scale;
        const real scale_inv;

        Reconstruct(const GaugeField &u) :
          reconstruct_12(u),
          scale(u.Scale() == 0 ? static_cast<real>(1.0) : static_cast<real>(u.Scale())),
          scale_inv(static_cast<real>(1.0) / scale)
        {
        }

        __device__ __host__ inline void Pack(real out[12], const complex in[9]) const { reconstruct_12.Pack(out, in); }

        template <bool = false, typename I>
        __device__ __host__ inline void Unpack(complex out[9], const real in[12], int, int, real phase, const I *,
                                               const int *) const
        {
#pragma unroll
          for (int i = 0; i < 6; i++) out[i] = complex(in[2 * i + 0], in[2 * i + 1]);

          out[6] = cmul(out[2], out[4]);
          out[6] = cmac(out[1], out[5], -out[6]);
          out[6] = conj(out[6]);

          out[7] = cmul(out[0], out[5]);
          out[7] = cmac(out[2], out[3], -out[7]);
          out[7] = conj(out[7]);

          out[8] = cmul(out[1], out[3]);
          out[8] = cmac(out[0], out[4], -out[8]);
          out[8] = conj(out[8]);

          if constexpr (stag_phase == QUDA_STAGGERED_PHASE_NO) { // dynamic phasing
            // Multiply the third row by exp(I*3*phase), since the cross product will end up in a scale factor of exp(-I*2*phase)
            real cos_sin[2];
            sincospi(static_cast<real>(3.0) * phase, &cos_sin[1], &cos_sin[0]);
            complex A(cos_sin[0], cos_sin[1]);
            A *= scale_inv;
            out[6] = cmul(out[6], A);
            out[7] = cmul(out[7], A);
            out[8] = cmul(out[8], A);
          } else { // phase is +/- 1 so real multiply is sufficient
            phase *= scale_inv;
            out[6] *= phase;
            out[7] *= phase;
            out[8] *= phase;
          }
        }

        __device__ __host__ inline real getPhase(const complex in[9]) const
        {
#if 1 // phase from cross product
          // denominator = (U[0][0]*U[1][1] - U[0][1]*U[1][0])*
          complex denom = conj(in[0] * in[4] - in[1] * in[3]) * scale_inv;
          complex expI3Phase = in[8] / denom; // numerator = U[2][2]

          // dynamic phasing
          if constexpr (stag_phase == QUDA_STAGGERED_PHASE_NO) return arg(expI3Phase) / static_cast<real>(3.0 * M_PI);
          // static phasing
          return expI3Phase.real() > 0 ? 1 : -1;
#else // phase from determinant
          Matrix<complex, 3> a;
#pragma unroll
          for (int i = 0; i < 9; i++) a(i) = scale_inv * in[i];
          const complex det = getDeterminant(a);
          return phase = arg(det) / static_cast<real>(3.0 * M_PI);
#endif
        }
      };

      /**
         @brief Gauge reconstruct 8 helper where we reconstruct the gauge
         matrix from 8 packed elements (maximal compression)
         @tparam Float Storage format (e.g., double, float, short)
         @tparam ghostExchange_ optional template the ghostExchange type
         to avoid the run-time overhead
      */
      template <typename Float, QudaGhostExchange ghostExchange_, QudaStaggeredPhase stag_phase, bool shifted>
      struct Reconstruct<18, Float, QUDA_RECONSTRUCT_8, ghostExchange_, stag_phase, shifted> {
        using real = typename mapper<Float>::type;
        using complex = quda::complex<real>;
        const complex anisotropy; // imaginary value stores inverse
        const complex tBoundary;  // imaginary value stores inverse
        const int firstTimeSliceBound;
        const int lastTimeSliceBound;
        const bool isFirstTimeSlice;
        const bool isLastTimeSlice;
        QudaGhostExchange ghostExchange;

        // scale factor is set when using recon-9
        Reconstruct(const GaugeField &u, real scale = real(1.0)) :
          anisotropy(static_cast<real>(u.Anisotropy() * scale), static_cast<real>(1.0 / (u.Anisotropy() * scale))),
          tBoundary(static_cast<real>(static_cast<int>(u.TBoundary())) * scale,
                    real(1.0) / (static_cast<real>(static_cast<int>(u.TBoundary())) * scale)),
          firstTimeSliceBound(u.X()[0] * u.X()[1] * u.X()[2] / 2),
          lastTimeSliceBound((u.X()[3] - 1) * u.X()[0] * u.X()[1] * u.X()[2] / 2),
          isFirstTimeSlice(comm_coord(3) == 0 ? true : false),
          isLastTimeSlice(comm_coord(3) == comm_dim(3) - 1 ? true : false),
          ghostExchange(u.GhostExchange())
        {
        }

        // Pack and unpack are described in https://arxiv.org/pdf/0911.3191.pdf
        // Method was modified to avoid the singularity at unit gauge by
        // compressing the matrix {{b1,b2,b3},{a1,a2,a3},{-c1,-c2,-c3}}
        // instead of {{a1,a2,a3},{b1,b2,b3},{c1,c2,c3}}

        __device__ __host__ inline void Pack(real out[8], const complex in[9]) const
        {
          // atan2 returns the raw fp32mp2. Cast before dividing so this is the
          // wrapper operator/, not an overload ambiguous with CCCL's.
          out[0] = static_cast<real>(atan2(in[3].imag(), in[3].real())) / static_cast<real>(M_PI);   // a1 -> b1
          out[1] = static_cast<real>(atan2(-in[6].imag(), -in[6].real())) / static_cast<real>(M_PI); // c1 -> -c1

          out[2] = in[4].real();
          out[3] = in[4].imag(); // a2 -> b2
          out[4] = in[5].real();
          out[5] = in[5].imag(); // a3 -> b3
          out[6] = in[0].real();
          out[7] = in[0].imag(); // b1 -> a1
        }

        __device__ __host__ inline real rsqrt(real y) const
        {
          if constexpr (std::is_same_v<Float, float> && std::is_same_v<real, double>) {
            double x = quda::rsqrt(static_cast<float>(y));
            return x - 0.5 * x * (y * x * x - 1);
          } else {
            return quda::rsqrt(y);
          }
        }

        __device__ __host__ inline real inverse(real y) const
        {
          if constexpr (std::is_same_v<Float, float> && std::is_same_v<real, double>) {
            double x = fdivide(1.0f, static_cast<float>(y));
            return x * (2.0 - y * x);
          } else {
            return quda::fdivide(static_cast<real>(1.0), y);
          }
        }

        /**
           @brief Return sqrt(max(y, 0)).  When using fp32 storage with
           fp64 compute (bit-packed gauge fields) we use an fp32 rsqrt
           seed with a Newton-Raphson refinement to avoid the cost of a
           full-precision fp64 sqrt.
         */
        __device__ __host__ inline real sqrt_nonneg(real y) const
        {
          if constexpr (std::is_same_v<Float, float> && std::is_same_v<real, double>) {
            return y > 0.0 ? y * rsqrt(y) : static_cast<real>(0.0);
          } else {
            return sqrt(max(y, real(0.0)));
          }
        }

        __device__ __host__ inline double sinfold(double x) const
        {
          double y = x - floor(x + 0.5);// wrap onto -pi/2, pi/2 (optimize?)
          return max(min(y, 0.5 - y), -0.5 - y);
        };

        __device__ __host__ inline double sin2pi(double x) const
        {
          double x1 = sinfold(x);
          double x2 = x1 * x1;
          return x1*(6.28318527379078585274731929079414949 + x2*(-41.3416774783915252855640244027643612 + x2*(81.6022312427274226421465134076212909 + x2*(-76.5749921819992128192000934020817094 + 39.7109181438058471453004860893416233*x2))));
        }

        __device__ __host__ inline double cosfold(double x) const
        {
          double y = x - floor(x + 0.5); // wrap onto -pi/2, pi/2 (optimize?)
          return max(min(y, 0.5 - y), -0.5 - y);
        };

        __device__ __host__ inline double cos2pi(double x) const
        {
          double x1 = cosfold(x);
          double x2 = x1 * x1;
          double c = 0.99999999901810067632218592152414676 + x2*(-19.7392080320548995682599111266827624 + x2*(64.9392878245787538584194003810854251 + x2*(-85.4511616308164044967465654262107341 + x2*(60.1029288012462159679724965251436792 - 24.7337944595523781372950725036124394*x2))));
          double y = x - floor(x + 0.5);
          return (y >= 0.25 || y < -0.25) ? -c : c;
        }

        __device__ __host__ inline void sincospi(real x, real &s, real &c) const
        {
          if constexpr (std::is_same_v<Float, float> && std::is_same_v<real, double>) {
            s = sin2pi(x * 0.5); // should remove this multiply
            c = cos2pi(x * 0.5);
          } else {
            quda::sincospi(x, &s, &c);
          }
        }

        template <typename I>
        __device__ __host__ inline void Unpack(complex out[9], const real in[8], int, int, real, const I *, const int *,
                                               const complex u) const
        {
          real u0 = u.real();
          real u0_inv = u.imag();

#pragma unroll
          for (int i = 1; i <= 3; i++)
            out[i] = complex(in[2 * i + 0], in[2 * i + 1]); // these elements are copied directly

          real tmp[2];
          sincospi(in[0], tmp[1], tmp[0]);
          out[0] = complex(tmp[0], tmp[1]);

          sincospi(in[1], tmp[1], tmp[0]);
          out[6] = complex(tmp[0], tmp[1]);

          // First, reconstruct first row
          real row_sum = out[1].real() * out[1].real();
          row_sum += out[1].imag() * out[1].imag();
          row_sum += out[2].real() * out[2].real();
          row_sum += out[2].imag() * out[2].imag();
          real row_sum_inv = inverse(row_sum);

          // sqrt(s^2-n) cancels in fp32mp2_low; promote_mapper is mid for that
          // bulk and identity otherwise (IEEE / mid / high).
          using mag_t = typename promote_mapper<real>::type;
          mag_t s2 = mag_t(u0_inv) * mag_t(u0_inv);
          out[0] *= sqrt_nonneg(real(s2 - mag_t(row_sum)));

          // Second, reconstruct first column
          real column_sum = out[0].real() * out[0].real();
          column_sum += out[0].imag() * out[0].imag();
          column_sum += out[3].real() * out[3].real();
          column_sum += out[3].imag() * out[3].imag();
          out[6] *= sqrt_nonneg(real(s2 - mag_t(column_sum)));

          // Finally, reconstruct last elements from SU(2) rotation
          real r_inv2 = u0_inv * row_sum_inv;
          {
            complex A = cmul(conj(out[0]), out[3]);
            complex u0A = u0 * A;

            // out[4] = -(conj(out[6])*conj(out[2]) + u0*A*out[1])*r_inv2; // U11
            out[4] = cmul(conj(out[6]), conj(out[2]));
            out[4] = cmac(u0A, out[1], out[4]);
            out[4] = -r_inv2 * out[4];

            // out[5] = (conj(out[6])*conj(out[1]) - u0*A*out[2])*r_inv2;  // U12
            out[5] = cmul(conj(out[6]), conj(out[1]));
            out[5] = cmac(-u0A, out[2], out[5]);
            out[5] = r_inv2 * out[5];
          }

          {
            complex A = cmul(conj(out[0]), out[6]);
            complex u0A = u0 * A;

            // out[7] = (conj(out[3])*conj(out[2]) - u0*A*out[1])*r_inv2;  // U21
            out[7] = cmul(conj(out[3]), conj(out[2]));
            out[7] = cmac(-u0A, out[1], out[7]);
            out[7] = r_inv2 * out[7];

            // out[8] = -(conj(out[3])*conj(out[1]) + u0*A*out[2])*r_inv2; // U12
            out[8] = cmul(conj(out[3]), conj(out[1]));
            out[8] = cmac(u0A, out[2], out[8]);
            out[8] = -r_inv2 * out[8];
          }

          // Rearrange {{b1,b2,b3},{a1,a2,a3},{-c1,-c2,-c3}} back
          // to {{a1,a2,a3},{b1,b2,b3},{c1,c2,c3}}
#pragma unroll
          for (int i = 0; i < 3; i++) {
            const auto tmp = out[i];
            out[i] = out[i + 3];
            out[i + 3] = tmp;
            out[i + 6] = -out[i + 6];
          }
        }

        template <bool is_ghost = false, typename I>
        __device__ __host__ inline void Unpack(complex out[9], const real in[8], int idx, int dir, real phase,
                                               const I *X, const int *R) const
        {
          complex u = dir < 3 ?
            anisotropy :
            timeBoundary<ghostExchange_, shifted, is_ghost>(
              idx, X, R, tBoundary, {static_cast<real>(1.0), static_cast<real>(1.0)}, firstTimeSliceBound,
              lastTimeSliceBound, isFirstTimeSlice, isLastTimeSlice, ghostExchange);

          Unpack(out, in, idx, dir, phase, X, R, u);
        }

        __device__ __host__ inline real getPhase(const complex[]) const { return 0; }
      };

      /**
         @brief Gauge reconstruct 9 helper where we reconstruct the gauge
         matrix from 8 packed elements (maximal compression) and include a
         non-trivial phase factor
         @tparam Float Storage format (e.g., double, float, short)
         @tparam ghostExchange_ optional template the ghostExchange type
         to avoid the run-time overhead
      */
      template <typename Float, QudaGhostExchange ghostExchange_, QudaStaggeredPhase stag_phase, bool shifted>
      struct Reconstruct<18, Float, QUDA_RECONSTRUCT_9, ghostExchange_, stag_phase, shifted> {
        using real = typename mapper<Float>::type;
        using complex = quda::complex<real>;
        const Reconstruct<18, Float, QUDA_RECONSTRUCT_8, ghostExchange_, stag_phase, shifted> reconstruct_8;
        const real scale;
        const real scale_inv;

        Reconstruct(const GaugeField &u) :
          reconstruct_8(u),
          scale(u.Scale() == 0 ? static_cast<real>(1.0) : static_cast<real>(u.Scale())),
          scale_inv(static_cast<real>(1.0) / scale)
        {
        }

        __device__ __host__ inline real getPhase(const complex in[9]) const
        {
#if 1 // phase from cross product
          // denominator = (U[0][0]*U[1][1] - U[0][1]*U[1][0])*
          complex denom = conj(in[0] * in[4] - in[1] * in[3]) * scale_inv;
          complex expI3Phase = in[8] / denom; // numerator = U[2][2]
          // dynamic phasing
          if constexpr (stag_phase == QUDA_STAGGERED_PHASE_NO) return arg(expI3Phase) / static_cast<real>(3.0 * M_PI);
          // static phasing
          return expI3Phase.real() > 0 ? 1 : -1;
#else // phase from determinant
          Matrix<complex, 3> a;
#pragma unroll
          for (int i = 0; i < 9; i++) a(i) = scale_inv * in[i];
          const complex det = getDeterminant(a);
          real phase = arg(det) / static_cast<real>(3.0 * M_PI);
          return phase;
#endif
        }

        // Rescale the U3 input matrix by exp(-I*phase) to obtain an SU3 matrix multiplied by a real scale factor,
        __device__ __host__ inline void Pack(real out[8], const complex in[9]) const
        {
          real phase = getPhase(in);
          complex su3[9];

          if constexpr (stag_phase == QUDA_STAGGERED_PHASE_NO) {
            real cos_sin[2];
            reconstruct_8.sincospi(static_cast<real>(-phase), cos_sin[1], cos_sin[0]);
            complex z(cos_sin[0], cos_sin[1]);
            z *= scale_inv;
#pragma unroll
            for (int i = 0; i < 9; i++) su3[i] = cmul(z, in[i]);
          } else {
#pragma unroll
            for (int i = 0; i < 9; i++) { su3[i] = phase * in[i]; }
          }
          reconstruct_8.Pack(out, su3);
        }

        template <bool = false, typename I>
        __device__ __host__ inline void Unpack(complex out[9], const real in[8], int idx, int dir, real phase,
                                               const I *X, const int *R) const
        {
          reconstruct_8.Unpack(out, in, idx, dir, phase, X, R, {static_cast<real>(1.0), static_cast<real>(1.0)});

          if constexpr (stag_phase == QUDA_STAGGERED_PHASE_NO) { // dynamic phase
            real cos_sin[2];
            reconstruct_8.sincospi(static_cast<real>(phase), cos_sin[1], cos_sin[0]);
            complex z(cos_sin[0], cos_sin[1]);
            z *= scale;
#pragma unroll
            for (int i = 0; i < 9; i++) out[i] = cmul(z, out[i]);
          } else { // static phase
#pragma unroll
            for (int i = 0; i < 9; i++) { out[i] *= phase; }
          }
        }
      };

      __host__ __device__ constexpr int ct_sqrt(int n, int i = 1)
      {
        return n == i ? n : (i * i < n ? ct_sqrt(n, i + 1) : i);
      }

      /**
         @brief Return the number of colors of the accessor based on the length of the field
         @param[in] length Number of real numbers per link
         @return Number of colors (=sqrt(length/2))
       */
      __host__ __device__ constexpr int Ncolor(int length) { return ct_sqrt(length / 2); }

      // Native accessors use the global index_t (32- or 64-bit) selected by QUDA_64BIT_INDEXING.

      template <QudaStaggeredPhase phase> constexpr bool static_phase()
      {
        switch (phase) {
        case QUDA_STAGGERED_PHASE_MILC:
        case QUDA_STAGGERED_PHASE_CHROMA:
        case QUDA_STAGGERED_PHASE_TIFR: return true;
        default: return false;
        }
      }

      template <typename Float, int length_, QudaReconstructType recon_, QudaStaggeredPhase stag_phase = QUDA_STAGGERED_PHASE_NO,
                QudaGhostExchange ghostExchange_ = QUDA_GHOST_EXCHANGE_INVALID, bool use_inphase = false,
                bool shifted = false, QudaFieldGeometry geometry_ = QUDA_INVALID_GEOMETRY, bool per_link_ = false>
      struct FloatNOrder {
        static constexpr bool is_native = true;
        static constexpr bool static_geometry = (geometry_ != QUDA_INVALID_GEOMETRY);
        using Accessor
          = FloatNOrder<Float, length_, recon_, stag_phase, ghostExchange_, use_inphase, shifted, geometry_, per_link_>;

        using store_t = native_store_t<Float>;
        static constexpr int length = length_;
        static constexpr QudaReconstructType recon = recon_;
        using real = typename mapper<Float>::type;
        using complex = quda::complex<real>;
        /** Whether this is an fp32 field stored in bit-packed 32-bit fixed-point format (BITPACK_GAUGE) */
        static constexpr bool bitpack = gauge_bitpack() && std::is_same_v<Float, float>;
        /** Storage type used to derive the fixed-point normalization (int32_t for bit-packed fp32) */
        using fixed_t = std::conditional_t<bitpack, int32_t, Float>;
        static constexpr bool is_fixed = isFixed<Float>::value || bitpack;
        /**
           Whether each link carries its own power-of-two scale (see
           GaugeField::PerLinkScale), rather than sharing the field's
           link bound.  Only bit-packed fp32 fields without
           reconstruction have this format, so for any other type the
           flag is ignored and the accessor is the usual one.
        */
        static constexpr bool per_link = per_link_ && bitpack && recon_ == QUDA_RECONSTRUCT_NO && length_ == 18;
        /**
           Whether this is a bit-packed fp32 momentum field: these always
           carry a per-link scale, encoded like that of a per-link scaled
           gauge field (see per_link_encode) in the 8 words of each link
        */
        static constexpr bool mom_per_link = bitpack && recon_ == QUDA_RECONSTRUCT_10;
        /** Whether the words are passed through raw on load and store, to be decoded/encoded per link */
        static constexpr bool raw_words = per_link || mom_per_link;
        static_assert(!raw_words || std::is_same_v<real, double>,
                      "per-link scaled fields are decoded in double, which holds their 32-bit words exactly");
        Reconstruct<length, Float, recon, ghostExchange_, stag_phase, shifted> reconstruct;
        /** Number of reals stored per link (a native momentum field stores 8, see mom_native_length) */
        static constexpr int reconLen = recon == QUDA_RECONSTRUCT_10 ? mom_native_length : static_cast<int>(recon);
        static constexpr int hasPhase = (reconLen == 9 || reconLen == 13) ? 1 : 0;
        static constexpr bool loadPhase = hasPhase && !(static_phase<stag_phase>() && (reconLen == 13 || use_inphase));
        static constexpr int N = gauge::get_vector_order<Float>(reconLen - hasPhase);
        static constexpr int M = (reconLen - hasPhase) / N;
        static constexpr int Nrem = reconLen - hasPhase - M * N;
        static_assert(Nrem == 0 || (Nrem > 0 && (Nrem & (Nrem - 1)) == 0), "Nrem must be a power of 2");
        store_t *gauge;
        const index_t offset;      // reals per parity: needed for the phase, which is indexed in reals
        const index_t offset_N;    // N-vectors per parity
        const index_t offset_Nrem; // Nrem-vectors per parity
        store_t *ghost[4];
        QudaGhostExchange ghostExchange;
        int coords[QUDA_MAX_DIM];
        int_fastdiv X[QUDA_MAX_DIM];
        int R[QUDA_MAX_DIM];
        const unsigned int volumeCB;
        index_t faceVolumeCB[4];
        const index_t stride;
        const int geometry;
        const index_t phaseOffset;
        size_t bytes;
        gauge::tensor_desc_t tensor_desc;
        const real combined_scale; // Precomputed scale for copy_and_scale: fixedInvMaxValue * reconstruct.scale
        const real phase_scale; // Precomputed scale for phase loading: fixedInvMaxValue * 2.0 (or just 2.0 for float)

        /** Geometry for indexing: compile-time `geometry_` when set, else runtime field geometry. */
        constexpr int geom() const { return static_geometry ? static_cast<int>(geometry_) : geometry; }

        /** Bit-preserving copy of native storage. Avoid memcpy: floatfloat is a non-trivial class. */
        template <int n> __device__ __host__ static inline void copy_raw(store_t *dst, const array<store_t, n> &src)
        {
#pragma unroll
          for (int j = 0; j < n; j++) dst[j] = src[j];
        }

        template <int n> __device__ __host__ static inline void copy_raw(array<store_t, n> &dst, const store_t *src)
        {
#pragma unroll
          for (int j = 0; j < n; j++) dst[j] = src[j];
        }

        /**
           @brief Convert a vector of stored values into register type,
           applying the precomputed combined scale.  For bit-packed fp32
           fields (BITPACK_GAUGE) the 32-bit words hold signed fixed-point
           values, which are converted in the (fp64) register type since
           fp32 cannot represent 32-bit integers exactly.
         */
        template <int n> __device__ __host__ inline void load_convert_store(real *out, const array<store_t, n> &in) const
        {
          if constexpr (raw_words) {
            // pass the raw words through (in the low bytes of each slot): decode converts them once the whole
            // link, including its scale, is loaded
#pragma unroll
            for (int j = 0; j < n; j++) memcpy(&out[j], &in[j], sizeof(int32_t));
          } else if constexpr (bitpack) {
#pragma unroll
            for (int j = 0; j < n; j++) {
              int32_t i;
              memcpy(&i, &in[j], sizeof(int32_t));
              out[j] = static_cast<real>(i) * combined_scale;
            }
          } else {
            copy_and_scale(out, in, combined_scale);
          }
        }

        /**
           @brief Convert a vector of register values into storage
           type.  For bit-packed fp32 fields (BITPACK_GAUGE) the values
           (assumed to be normalized to [-1,1]) are stored as signed
           32-bit fixed point.
         */
        template <int n> __device__ __host__ inline void save_convert_store(array<store_t, n> &out, const real *in) const
        {
#pragma unroll
          for (int j = 0; j < n; j++) {
            if constexpr (raw_words) {
              memcpy(&out[j], &in[j], sizeof(int32_t)); // the word encoded by per_link_encode
            } else if constexpr (bitpack) {
              int32_t i = static_cast<int32_t>(rint(in[j] * fixed_max_value<int32_t, real>()));
              memcpy(&out[j], &i, sizeof(int32_t));
            } else {
              copy(out[j], in[j]);
            }
          }
        }

        /** Words of a per-link scaled link whose lowest bit holds one bit of the link's exponent */
        static constexpr int per_link_exponent_bits = 8;
        static_assert(!raw_words || reconLen >= per_link_exponent_bits, "too few words per link for the exponent");
        /** Bias of the stored exponent: a stored exponent e scales the link by 2^(e - bias) */
        static constexpr int per_link_exponent_bias = 128;
        /** Magnitude that a word of a per-link scaled link stores for a value equal to its scale */
        static constexpr double per_link_word_max = 2147483646.0; // 2^31 - 2, so an exponent bit can be added

        /** @return 2^k as a double, for k within the normal exponent range, by constructing its bits */
        __device__ __host__ static inline double pow2(int k)
        {
          const uint64_t bits = static_cast<uint64_t>(k + 1023) << 52;
          double d;
          memcpy(&d, &bits, sizeof(double));
          return d;
        }

        /**
           @brief Encode a link into per-link scaled words, in place.  The
           scale is the smallest power of two that exceeds every |element|,
           so each element is stored as a 31-bit fixed-point fraction of
           it.  The exponent is stored in the lowest bit of the first
           per_link_exponent_bits words, which are rounded to even.
           @param[in,out] tmp The link on input; on output each slot holds
           its 32-bit word in its low bytes (see save_convert_store)
        */
        __device__ __host__ inline void per_link_encode(real tmp[reconLen]) const
        {
          real m = 0.0;
#pragma unroll
          for (int j = 0; j < reconLen; j++) m = fmax(m, fabs(tmp[j]));
          // m < 2^e with e read from the exponent field of m (subnormal m flush to the smallest scale)
          uint64_t mbits;
          memcpy(&mbits, &m, sizeof(double));
          const int e = static_cast<int>((mbits >> 52) & 0x7ff) - 1022;
          int code = e + per_link_exponent_bias;
          code = m == static_cast<real>(0.0) || code < 0 ? 0 : (code > 255 ? 255 : code);
          // |tmp[j]| * s < per_link_word_max (values beyond 2^127 are not representable)
          const real s = static_cast<real>(per_link_word_max) * pow2(per_link_exponent_bias - code);
#pragma unroll
          for (int j = 0; j < reconLen; j++) {
            int32_t w;
            if (j < per_link_exponent_bits)
              w = (static_cast<int32_t>(rint(tmp[j] * s * static_cast<real>(0.5))) * 2) | ((code >> j) & 1);
            else
              w = static_cast<int32_t>(rint(tmp[j] * s));
            memcpy(&tmp[j], &w, sizeof(int32_t));
          }
        }

        /**
           @brief Decode per-link scaled words into a link, in place
           @param[in,out] tmp On input each slot holds its 32-bit word in
           its low bytes (see load_convert_store); the link on output
        */
        __device__ __host__ inline void per_link_decode(real tmp[reconLen]) const
        {
          int32_t w[reconLen];
#pragma unroll
          for (int j = 0; j < reconLen; j++) memcpy(&w[j], &tmp[j], sizeof(int32_t));
          int code = 0;
#pragma unroll
          for (int j = 0; j < per_link_exponent_bits; j++) {
            code |= (w[j] & 1) << j;
            w[j] &= ~1;
          }
          const real s = pow2(code - per_link_exponent_bias) * static_cast<real>(1.0 / per_link_word_max);
#pragma unroll
          for (int j = 0; j < reconLen; j++) tmp[j] = static_cast<real>(w[j]) * s;
        }

        /** @brief Decode the loaded words of a link whose words are passed through raw (see raw_words) */
        __device__ __host__ inline void decode(real tmp[reconLen]) const
        {
          if constexpr (raw_words) per_link_decode(tmp);
        }

        /**
           @brief Pack a link for storage: per-link scaled words, or the
           usual reconstruction (normalized by the link bound if fixed point)
        */
        __device__ __host__ inline void pack(real tmp[reconLen], const complex v[length / 2]) const
        {
          if constexpr (per_link) {
#pragma unroll
            for (int i = 0; i < length / 2; i++) {
              tmp[2 * i + 0] = v[i].real();
              tmp[2 * i + 1] = v[i].imag();
            }
            per_link_encode(tmp);
          } else {
            reconstruct.Pack(tmp, v);
            if constexpr (mom_per_link) per_link_encode(tmp);
          }
        }

        struct storage_pointer_tag {
        };

        FloatNOrder(const GaugeField &u, Float *gauge_ = nullptr, Float **ghost_ = nullptr) :
          FloatNOrder(u, reinterpret_cast<store_t *>(gauge_), reinterpret_cast<store_t **>(ghost_),
                      storage_pointer_tag {})
        {
        }

        template <typename T = store_t, std::enable_if_t<!std::is_same_v<T, Float>, int> = 0>
        FloatNOrder(const GaugeField &u, store_t *gauge_, store_t **ghost_) :
          FloatNOrder(u, gauge_, ghost_, storage_pointer_tag {})
        {
        }

        FloatNOrder(const GaugeField &u, store_t *gauge_, store_t **ghost_, storage_pointer_tag) :
          reconstruct(u),
          gauge(gauge_ ? gauge_ : u.data<store_t *>()),
          offset(u.Bytes() / (2 * sizeof(Float))),
          offset_N(u.Bytes() / (2 * sizeof(Float) * N)),
          offset_Nrem(Nrem > 0 ? u.Bytes() / (2 * sizeof(Float) * (Nrem > 0 ? Nrem : 1)) : 0),
          ghostExchange(u.GhostExchange()),
          volumeCB(u.VolumeCB()),
          stride(u.Stride()),
          geometry(u.Geometry()),
          phaseOffset(u.PhaseOffset() / sizeof(Float)),
          bytes(u.Bytes()),
          combined_scale([&]() {
            if constexpr (recon == 18) {
              // QUDA_RECONSTRUCT_NO: combine fixedInvMaxValue with reconstruct.scale
              return is_fixed ? fixed_inv_max_value<fixed_t, real>() * reconstruct.scale : real(1.0);
            } else {
              // Other reconstruction types: only need fixedInvMaxValue (reconstruct.scale doesn't exist)
              return is_fixed ? fixed_inv_max_value<fixed_t, real>() : real(1.0);
            }
          }()),
          phase_scale(isFixed<Float>::value ? fixedInvMaxValue<Float>::value * static_cast<real>(2.0) :
                                              static_cast<real>(2.0))
        {
          if constexpr (static_geometry) {
            if (static_cast<int>(geometry_) != u.Geometry())
              errorQuda("FloatNOrder: compile-time geometry %d != field geometry %d", static_cast<int>(geometry_),
                        u.Geometry());
          }

          if (geom() == QUDA_COARSE_GEOMETRY)
            errorQuda("This accessor does not support coarse-link fields (lacks support for bidirectional ghost zone");

          {
            // the main and remainder blocks are indexed in units of N- and Nrem-vectors respectively, and the phase
            // (recon 9 and 13) in units of reals, using index_t.  Check that the field is small enough for this
            const size_t half = u.Bytes() / (2 * sizeof(Float)); // reals per parity
            // (the parity offset is held in reals, so it must fit as well)
            size_t max_index = std::max(half, half * 2 / N);
            if (half % N != 0) errorQuda("Parity offset %lu is not a multiple of the vector length %d", half, N);
            if constexpr (Nrem > 0) {
              if (half % Nrem != 0)
                errorQuda("Parity offset %lu is not a multiple of the remainder vector length %d", half, Nrem);
              max_index = std::max(max_index, half * 2 / Nrem);
            }
            if constexpr (hasPhase) max_index = std::max(max_index, half * 2);
            if (max_index > static_cast<size_t>(std::numeric_limits<index_t>::max()))
              errorQuda("Gauge field with %lu reals is too large for %d-bit field indexing (reconstruct %d): "
                        "enable QUDA_64BIT_INDEXING",
                        half * 2, static_cast<int>(8 * sizeof(index_t)), static_cast<int>(recon));
          }

          if constexpr (bitpack && ((recon == QUDA_RECONSTRUCT_NO && length == 18) || recon == QUDA_RECONSTRUCT_10)) {
            if (raw_words != u.PerLinkScale())
              errorQuda("Accessor %s per-link scale, but the field %s", raw_words ? "has a" : "has no",
                        u.PerLinkScale() ? "does" : "does not");
          }

          // static_assert( !(stag_phase!=QUDA_STAGGERED_PHASE_NO && reconLenParam != 18 && reconLenParam != 12),
          // 	       "staggered phase only presently supported for 18 and 12 reconstruct");
          for (int i = 0; i < 4; i++) {
            X[i] = u.X()[i];
            R[i] = u.R()[i];
            ghost[i] = ghost_ ? ghost_[i] :
              (u.GhostExchange() == QUDA_GHOST_EXCHANGE_PAD && u.Order() == QUDA_NATIVE_GAUGE_ORDER) ?
                                static_cast<store_t *>(const_cast<void *>(u.Ghost()[i].data())) :
                                0;
            faceVolumeCB[i] = u.SurfaceCB(i) * u.Nface(); // face volume equals surface * depth
            // the ghost zone of each direction is indexed in index_t (the extended ghost holds R layers of
            // both faces for every geometry and parity)
            if (u.GhostExchange() != QUDA_GHOST_EXCHANGE_NO) {
              const size_t layers = u.GhostExchange() == QUDA_GHOST_EXCHANGE_EXTENDED ? 4 * u.Geometry() * u.R()[i] : 2;
              check_ghost_index("native FloatNOrder", layers * static_cast<size_t>(faceVolumeCB[i]) * reconLen);
            }
          }
        }

        /**
           @brief Index of the first element of the main block of direction dir in parity parity, in units of
           N-vectors.  Indexing in vectors rather than reals extends the range of index_t by a factor of N.  This is
           exact since offset is a multiple of N (checked on construction) and all other terms are multiples of N
           @param[in] parity Parity
           @param[in] dir Direction (link geometry index)
           @return Index in units of N-vectors
         */
        __device__ __host__ inline index_t main_index(int parity, int dir) const
        {
          return parity * offset_N + dir * M * stride;
        }

        /**
           @brief Index of the first element of the remainder block of direction dir in parity parity, in units of
           Nrem-vectors.  Nrem divides N, hence M * N / Nrem is an integer
           @param[in] parity Parity
           @param[in] dir Direction (link geometry index)
           @return Index in units of Nrem-vectors
         */
        __device__ __host__ inline index_t rem_index(int parity, int dir) const
        {
          static_assert(Nrem > 0, "There is no remainder block");
          return parity * offset_Nrem + (geom() * (M * N / Nrem) + dir) * stride;
        }

        /**
           @brief Pointer to element idx (in N-vectors) of the main block: the index is index_t, the scaling to bytes
           is done by the pointer arithmetic
           @param[in] parity Parity
           @param[in] dir Direction (link geometry index)
           @param[in] idx Element index within the main block of this direction, in units of N-vectors
           @return Pointer to the N-vector
         */
        __device__ __host__ inline const void *main_ptr(int parity, int dir, index_t idx) const
        {
          return reinterpret_cast<const typename VectorType<store_t, N>::type *>(gauge) + (main_index(parity, dir) + idx);
        }

        /**
           @brief Pointer to element idx (in Nrem-vectors) of the remainder block
           @param[in] parity Parity
           @param[in] dir Direction (link geometry index)
           @param[in] idx Element index within the remainder block of this direction, in units of Nrem-vectors
           @return Pointer to the Nrem-vector
         */
        __device__ __host__ inline const void *rem_ptr(int parity, int dir, index_t idx) const
        {
          return reinterpret_cast<const typename VectorType<store_t, Nrem>::type *>(gauge)
            + (rem_index(parity, dir) + idx);
        }

        __device__ __host__ inline void load(complex v[length / 2], int x, int dir, int parity, real phase = real(1.0)) const
        {
          real tmp[reconLen];

#pragma unroll
        for (int i = 0; i < M; i++) {
          // first load from memory
          auto vecTmp = vector_load<store_t, N>(gauge, main_index(parity, dir) + i * stride + x);
          // second do copy converting into register type with combined scaling
          load_convert_store(tmp + i * N, vecTmp);
        }

        // now load any remainder
        if constexpr (Nrem > 0) {
          auto vecTmp = vector_load<store_t, Nrem>(gauge, rem_index(parity, dir) + x);
          load_convert_store(tmp + M * N, vecTmp);
        }

        if constexpr (loadPhase) {
          if constexpr (isFixed<Float>::value) {
            copy_and_scale(phase, gauge[parity * offset + phaseOffset + stride * dir + x], phase_scale);
          } else {
            copy(phase, gauge[parity * offset + phaseOffset + stride * dir + x]);
            phase *= static_cast<real>(2.0);
          }
        }

        if constexpr (raw_words) decode(tmp);
        reconstruct.Unpack(v, tmp, x, dir, phase, X, R);
      }

      __device__ __host__ inline void raw_load(array<store_t, reconLen> &v, int x, int dir, int parity) const
      {
#pragma unroll
        for (int i = 0; i < M; i++) {
          // first load from memory
          auto vecTmp = vector_load<store_t, N>(gauge, main_index(parity, dir) + i * stride + x);
          copy_raw(&v[i * N], vecTmp);
        }

        // now load any remainder
        if constexpr (Nrem > 0) {
          auto vecTmp = vector_load<store_t, Nrem>(gauge, rem_index(parity, dir) + x);
          copy_raw(&v[M * N], vecTmp);
        }

        if constexpr (loadPhase) v[M * N + Nrem] = gauge[parity * offset + phaseOffset + stride * dir + x];
      }

      template <PrefetchType type> __device__ inline void prefetch(int x, int dir, int parity, int block_size = 0) const
      {
        if constexpr (type == PrefetchType::THREAD) { // use per-thread prefetching
#pragma unroll
          for (int i = 0; i < M; i++) prefetch_cache_line(main_ptr(parity, dir, i * stride + x));

          // now load any remainder
          if constexpr (Nrem > 0) prefetch_cache_line(rem_ptr(parity, dir, x));

          if constexpr (loadPhase) prefetch_cache_line(gauge + (parity * offset + phaseOffset + stride * dir + x));
        } else if constexpr (type == PrefetchType::BULK) { // bulk prefetch
          if (block_size == 0) block_size = target::block_dim().x;
          if (target::is_thread_zero()) {
#pragma unroll
            for (int i = 0; i < M; i++)
              prefetch_cache_bulk(main_ptr(parity, dir, i * stride + x), block_size * N * sizeof(Float));

            // now load any remainder
            if constexpr (Nrem > 0) prefetch_cache_bulk(rem_ptr(parity, dir, x), block_size * Nrem * sizeof(Float));

            if constexpr (loadPhase)
              prefetch_cache_bulk(gauge + (parity * offset + phaseOffset + stride * dir + x), block_size * sizeof(Float));
          }
        } else if constexpr (type == PrefetchType::TENSOR) { // n-d tensor prefetch
          if (target::is_thread_zero()) {
            prefetch_cache_tensor_5d(tensor_desc.N, x, x / 16, 0, dir, parity);
            if constexpr (Nrem > 0) prefetch_cache_tensor_4d(tensor_desc.Nrem, x, x / 16, dir, parity);
            if constexpr (loadPhase) prefetch_cache_tensor_4d(tensor_desc.phase, x, x / 16, dir, parity);
          }
#if 0 // L1 prefetching is a disabled experiment
        } else { // L1 prefetching
#pragma unroll
          for (int i = 0; i < M; i++)
            prefetch_L1_cache_line(main_ptr(parity, dir, i * stride + x));

          // now load any remainder
          if constexpr (Nrem > 0)
            prefetch_L1_cache_line(rem_ptr(parity, dir, x));

          if constexpr (loadPhase) prefetch_L1_cache_line(gauge + (parity * offset + phaseOffset + stride * dir + x));
#endif
        }
      }

      /**
         @brief Convert incoming registers for reconstruct Pack
       */
      template <typename In>
      __device__ __host__ inline void cast_in(complex out[length / 2], const quda::complex<In> in[length / 2]) const
      {
#pragma unroll
        for (int i = 0; i < length / 2; i++) {
          out[i] = {store_cast<real>(in[i].real()), store_cast<real>(in[i].imag())};
        }
      }

      /**
         @brief Store a gauge link
       */
      template <typename In>
      __device__ __host__ inline void save(const quda::complex<In> in[length / 2], int x, int dir, int parity) const
      {
        complex v[length / 2];
        cast_in(v, in);
        real tmp[reconLen];
        pack(tmp, v);

#pragma unroll
        for (int i = 0; i < M; i++) {
          array<store_t, N> vecTmp;
          // first do copy converting into storage type
          save_convert_store(vecTmp, tmp + i * N);
          // second do vectorized copy into memory
          vector_store(gauge, main_index(parity, dir) + x + i * stride, vecTmp);
        }

        // now save any remainder
        if constexpr (Nrem > 0) {
          array<store_t, Nrem> vecTmp;
          save_convert_store(vecTmp, tmp + M * N);
          // second do vectorized copy into memory
          vector_store(gauge, rem_index(parity, dir) + x, vecTmp);
        }

        if constexpr (hasPhase) {
          real phase = reconstruct.getPhase(v);
          copy(gauge[parity * offset + phaseOffset + dir * stride + x], static_cast<real>(0.5) * phase);
        }
      }

      __device__ __host__ inline void raw_save(const array<store_t, reconLen> &v, int x, int dir, int parity) const
      {
#pragma unroll
        for (int i = 0; i < M; i++) {
          array<store_t, N> vecTmp;
          copy_raw(vecTmp, &v[i * N]);
          // second do vectorized copy into memory
          vector_store(gauge, main_index(parity, dir) + x + i * stride, vecTmp);
        }

        // now save any remainder
        if constexpr (Nrem > 0) {
          array<store_t, Nrem> vecTmp;
          copy_raw(vecTmp, &v[M * N]);
          // second do vectorized copy into memory
          vector_store(gauge, rem_index(parity, dir) + x, vecTmp);
        }

        if constexpr (hasPhase) gauge[parity * offset + phaseOffset + dir * stride + x] = v[M * N + Nrem];
      }

      /**
         @brief Raw load from the ghost buffer for direction `dir` at face index `ghost_idx` (same layout as loadGhost).
         When ghosts are inlined in the bulk allocation, delegates to raw_load at volumeCB + ghost_idx.
       */
      __device__ __host__ inline void raw_load_ghost(array<store_t, reconLen> &v, int ghost_idx, int dir, int parity) const
      {
#pragma unroll
        for (int i = 0; i < M; i++) {
          auto vecTmp = vector_load<store_t, N>(ghost[dir], (i * 2 + parity) * faceVolumeCB[dir] + ghost_idx);
          copy_raw(&v[i * N], vecTmp);
        }

        if constexpr (Nrem > 0) {
          auto vecTmp = vector_load<store_t, Nrem>(ghost[dir], 2 * faceVolumeCB[dir] * M * N,
                                                   parity * faceVolumeCB[dir] + ghost_idx);
          copy_raw(&v[M * N], vecTmp);
        }

        if constexpr (loadPhase)
          v[M * N + Nrem] = ghost[dir][2 * faceVolumeCB[dir] * (reconLen - 1) + parity * faceVolumeCB[dir] + ghost_idx];
      }

      /**
         @brief Raw save to the ghost buffer for direction `dir` at face index `ghost_idx` (same layout as saveGhost).
         When ghosts are inlined in the bulk allocation, delegates to raw_save at volumeCB + ghost_idx.
       */
      __device__ __host__ inline void raw_save_ghost(const array<store_t, reconLen> &v, int ghost_idx, int dir,
                                                     int parity) const
      {
#pragma unroll
        for (int i = 0; i < M; i++) {
          array<store_t, N> vecTmp;
          copy_raw(vecTmp, &v[i * N]);
          vector_store(ghost[dir], (i * 2 + parity) * faceVolumeCB[dir] + ghost_idx, vecTmp);
        }

        if constexpr (Nrem > 0) {
          array<store_t, Nrem> vecTmp;
          copy_raw(vecTmp, &v[M * N]);
          vector_store(ghost[dir], 2 * faceVolumeCB[dir] * M * N, parity * faceVolumeCB[dir] + ghost_idx, vecTmp);
        }

        if constexpr (hasPhase)
          ghost[dir][2 * faceVolumeCB[dir] * (reconLen - 1) + parity * faceVolumeCB[dir] + ghost_idx] = v[M * N + Nrem];
      }

      /**
	 @brief This accessor routine returns a gauge_wrapper to this object,
	 allowing us to overload various operators for manipulating at
	 the site level interms of matrix operations.
	 @param[in] dir Which dimension are we requesting
	 @param[in] x_cb Checkerboarded space-time index we are requesting
	 @param[in] parity Parity we are requesting
	 @return Instance of a gauge_wrapper that curries in access to
	 this field at the above coordinates.
       */
      __device__ __host__ inline auto operator()(int dim, int x_cb, int parity, real phase = real(1.0)) const
      {
        return gauge_wrapper<real, Accessor>(const_cast<Accessor &>(*this), dim, x_cb, parity, phase);
      }

      __device__ __host__ inline void loadGhost(complex v[length / 2], int x, int dir, int parity,
                                                real phase = real(1.0)) const
      {
        real tmp[reconLen];

#pragma unroll
        for (int i = 0; i < M; i++) {
          // first do vectorized copy from memory into registers
          auto vecTmp = vector_load<store_t, N>(ghost[dir], (i * 2 + parity) * faceVolumeCB[dir] + x);
          // second do copy converting into register type with combined scaling
          load_convert_store(tmp + i * N, vecTmp);
        }

        // now load any remainder
        if constexpr (Nrem > 0) {
          auto vecTmp
            = vector_load<store_t, Nrem>(ghost[dir], 2 * faceVolumeCB[dir] * M * N, parity * faceVolumeCB[dir] + x);
          load_convert_store(tmp + M * N, vecTmp);
        }

        if constexpr (loadPhase) {
          if constexpr (isFixed<Float>::value) {
            copy_and_scale(phase, ghost[dir][2 * faceVolumeCB[dir] * (reconLen - 1) + parity * faceVolumeCB[dir] + x],
                           phase_scale);
          } else {
            copy(phase, ghost[dir][2 * faceVolumeCB[dir] * (reconLen - 1) + parity * faceVolumeCB[dir] + x]);
            phase *= static_cast<real>(2.0);
          }
        }
        if constexpr (raw_words) decode(tmp);
        reconstruct.template Unpack<true>(v, tmp, x, dir, phase, X, R);
      }

      template <typename In>
      __device__ __host__ inline void saveGhost(const quda::complex<In> in[length / 2], int x, int dir, int parity) const
      {
        complex v[length / 2];
        cast_in(v, in);
        real tmp[reconLen];
        pack(tmp, v);

#pragma unroll
        for (int i = 0; i < M; i++) {
          array<store_t, N> vecTmp;
          // first do copy converting into storage type
          save_convert_store(vecTmp, tmp + i * N);
          // second do vectorized copy into memory
          vector_store(ghost[dir], (i * 2 + parity) * faceVolumeCB[dir] + x, vecTmp);
        }

        // now save any remainder
        if constexpr (Nrem > 0) {
          array<store_t, Nrem> vecTmp;
          save_convert_store(vecTmp, tmp + M * N);
          // second do vectorized copy into memory
          vector_store(ghost[dir], 2 * faceVolumeCB[dir] * M * N, parity * faceVolumeCB[dir] + x, vecTmp);
        }

        if constexpr (hasPhase) {
          real phase = reconstruct.getPhase(v);
          copy(ghost[dir][2 * faceVolumeCB[dir] * (reconLen - 1) + parity * faceVolumeCB[dir] + x],
               static_cast<real>(0.5) * phase);
        }
      }

      /**
         @brief This accessor routine returns a gauge_ghost_wrapper to this object,
         allowing us to overload various operators for manipulating at
         the site level interms of matrix operations.
         @param[in] dir Which dimension are we requesting
         @param[in] ghost_idx Ghost index we are requesting
         @param[in] parity Parity we are requesting
         @return Instance of a gauge_ghost_wrapper that curries in access to
         this field at the above coordinates.
       */
      __device__ __host__ inline gauge_ghost_wrapper<real, Accessor> Ghost(int dim, int ghost_idx, int parity,
                                                                           real phase = real(1.0))
      {
        return gauge_ghost_wrapper<real, Accessor>(*this, dim, ghost_idx, parity, phase);
      }

      /**
         @brief This accessor routine returns a const gauge_ghost_wrapper to this object,
         allowing us to overload various operators for manipulating at
         the site level interms of matrix operations.
         @param[in] dir Which dimension are we requesting
         @param[in] ghost_idx Ghost index we are requesting
         @param[in] parity Parity we are requesting
         @return Instance of a gauge_ghost_wrapper that curries in access to
         this field at the above coordinates.
       */
      __device__ __host__ inline const gauge_ghost_wrapper<real, Accessor> Ghost(int dim, int ghost_idx, int parity,
                                                                                 real phase = real(1.0)) const
      {
        return gauge_ghost_wrapper<real, Accessor>(const_cast<Accessor &>(*this), dim, ghost_idx, parity, phase);
      }

      __device__ __host__ inline void loadGhostEx(complex v[length / 2], int x, int extended_idx, int dir, int dim,
                                                  int g, int parity, const int R[]) const
      {
        real tmp[reconLen];

#pragma unroll
        for (int i = 0; i < M; i++) {
          // first do vectorized copy from memory
          auto vecTmp = vector_load<store_t, N>(ghost[dim], dir * reconLen * 2 * geom() * R[dim] * faceVolumeCB[dim],
                                                ((i * 2 + parity) * geom() + g) * R[dim] * faceVolumeCB[dim] + x);

          // second do copy converting into register type with combined scaling
          load_convert_store(tmp + i * N, vecTmp);
        }

        // now load any remainder
        if constexpr (Nrem > 0) {
          auto vecTmp
            = vector_load<store_t, Nrem>(ghost[dim], (dir * reconLen + M * N) * 2 * geom() * R[dim] * faceVolumeCB[dim],
                                         (parity * geom() + g) * R[dim] * faceVolumeCB[dim] + x);

          load_convert_store(tmp + M * N, vecTmp);
        }

        real phase = real(0.0);
        if constexpr (hasPhase) {
          if constexpr (isFixed<Float>::value) {
            copy_and_scale(phase,
                           ghost[dim][(dir * reconLen + M * N + Nrem) * 2 * geom() * R[dim] * faceVolumeCB[dim]
                                      + (parity * geom() + g) * R[dim] * faceVolumeCB[dim] + x],
                           phase_scale);
          } else {
            copy(phase,
                 ghost[dim][(dir * reconLen + M * N + Nrem) * 2 * geom() * R[dim] * faceVolumeCB[dim]
                            + (parity * geom() + g) * R[dim] * faceVolumeCB[dim] + x]);
            phase *= static_cast<real>(2.0);
          }
        }

        // use the extended_idx to determine the boundary condition
        if constexpr (raw_words) decode(tmp);
        reconstruct.Unpack(v, tmp, extended_idx, g, phase, X, R);
      }

      template <typename In>
      __device__ __host__ inline void saveGhostEx(const quda::complex<In> in[length / 2], int x, int, int dir, int dim,
                                                  int g, int parity, const int R[]) const
      {
        complex v[length / 2];
        cast_in(v, in);
        real tmp[reconLen];
        pack(tmp, v);

#pragma unroll
        for (int i = 0; i < M; i++) {
          array<store_t, N> vecTmp;
          // first do copy converting into storage type
          save_convert_store(vecTmp, tmp + i * N);
          // second do vectorized copy to memory
          vector_store(ghost[dim], dir * reconLen * 2 * geom() * R[dim] * faceVolumeCB[dim],
                       ((i * 2 + parity) * geom() + g) * R[dim] * faceVolumeCB[dim] + x, vecTmp);
        }

        // now save any remainder
        if constexpr (Nrem > 0) {
          array<store_t, Nrem> vecTmp;
          save_convert_store(vecTmp, tmp + M * N);
          // second do vectorized copy into memory
          vector_store(ghost[dim], (dir * reconLen + M * N) * 2 * geom() * R[dim] * faceVolumeCB[dim],
                       (parity * geom() + g) * R[dim] * faceVolumeCB[dim] + x, vecTmp);
        }

        if constexpr (hasPhase) {
          real phase = reconstruct.getPhase(v);
          copy(ghost[dim][(dir * reconLen + M * N + Nrem) * 2 * geom() * R[dim] * faceVolumeCB[dim]
                          + (parity * geom() + g) * R[dim] * faceVolumeCB[dim] + x],
               static_cast<real>(0.5) * phase);
        }
      }

      size_t Bytes() const { return reconLen * sizeof(Float); }
      };

      /**
         @brief The LegacyOrder defines the ghost zone storage and ordering for
         all non-native fields, which use the same ghost zone storage.
      */
      /**
         @brief Check that the largest element index used by a legacy
         (host interface) order fits in index_t.  Errors with a
         pointer to QUDA_64BIT_INDEXING otherwise.
         @param[in] order Name of the order (for the error message)
         @param[in] max_index Largest index (in elements) that the order will form
      */
      inline void check_legacy_index(const char *order, size_t max_index)
      {
        if (max_index > static_cast<size_t>(std::numeric_limits<index_t>::max()))
          errorQuda("Gauge field in %s order with %lu elements is too large for %d-bit field indexing: "
                    "enable QUDA_64BIT_INDEXING",
                    order, static_cast<unsigned long>(max_index), static_cast<int>(8 * sizeof(index_t)));
      }

      /** A link of a legacy order: used to index the field in whole links rather than in reals */
      template <typename Float, int length> struct link_t {
        Float v[length];
      };

      /**
         @brief Pointer to a given link of a legacy order.  Indexing
         in links rather than reals reduces the range needed from the
         (32-bit) index by a factor of length, and generates the same
         address.
         @tparam Float Storage type
         @tparam length Number of reals per link
         @param[in] base Base pointer of the field
         @param[in] link Link index
         @return Pointer to the first real of the link
      */
      template <typename Float, int length> __device__ __host__ inline Float *link_ptr(Float *base, index_t link)
      {
        return reinterpret_cast<Float *>(reinterpret_cast<link_t<Float, length> *>(base) + link);
      }

      template <typename Float, int length_> struct LegacyOrder {
        static constexpr bool is_native = false;
        static constexpr int length = length_;
        using Accessor = LegacyOrder<Float, length>;
        using store_t = Float;
        using real = typename mapper<Float>::type;
        using complex = quda::complex<real>;
        Float *ghost[QUDA_MAX_DIM] = {};
        index_t faceVolumeCB[QUDA_MAX_DIM] = {};
        const index_t volumeCB;
        const int stride;
        const int geometry;
        const int hasPhase;

        LegacyOrder(const GaugeField &u, Float **ghost_) :
          volumeCB(u.VolumeCB()),
          stride(u.Stride()),
          geometry(u.Geometry()),
          hasPhase(0)
        {
          if (geometry == QUDA_COARSE_GEOMETRY)
            errorQuda("This accessor does not support coarse-link fields (lacks support for bidirectional ghost zone");

          for (int i = 0; i < 4; i++) {
            ghost[i] = (ghost_)                            ? ghost_[i] :
              u.GhostExchange() == QUDA_GHOST_EXCHANGE_PAD ? (Float *)(u.Ghost()[i].data()) :
                                                             nullptr;
            faceVolumeCB[i] = u.SurfaceCB(i) * u.Nface(); // face volume equals surface * depth
            if (u.GhostExchange() != QUDA_GHOST_EXCHANGE_NO) {
              const size_t layers = u.GhostExchange() == QUDA_GHOST_EXCHANGE_EXTENDED ? 4 * u.Geometry() * u.R()[i] : 2;
              check_ghost_index("legacy", layers * static_cast<size_t>(faceVolumeCB[i]) * length);
            }
          }
        }

        __device__ __host__ inline void loadGhost(complex v[length / 2], int x, int dir, int parity,
                                                  real = static_cast<real>(1.0)) const
        {
          auto in = &ghost[dir][(parity * faceVolumeCB[dir] + x) * length];
          load_convert<length / 2>(v, in);
        }

        template <typename In>
        __device__ __host__ inline void saveGhost(const quda::complex<In> v[length / 2], int x, int dir, int parity)
        {
          auto out = &ghost[dir][(parity * faceVolumeCB[dir] + x) * length];
          save_convert<length / 2>(out, v);
        }

        /**
           @brief This accessor routine returns a const gauge_ghost_wrapper to this object,
           allowing us to overload various operators for manipulating at
           the site level interms of matrix operations.
           @param[in] dir Which dimension are we requesting
           @param[in] ghost_idx Ghost index we are requesting
           @param[in] parity Parity we are requesting
           @return Instance of a gauge_ghost_wrapper that curries in access to
           this field at the above coordinates.
         */
        __device__ __host__ inline const gauge_ghost_wrapper<real, Accessor> Ghost(int dim, int ghost_idx, int parity,
                                                                                   real phase = real(1.0)) const
        {
          return gauge_ghost_wrapper<real, Accessor>(const_cast<Accessor &>(*this), dim, ghost_idx, parity, phase);
        }

        __device__ __host__ inline void loadGhostEx(complex v[length / 2], int x, int, int dir, int dim, int g,
                                                    int parity, const int R[]) const
        {
          auto in = &ghost[dim][(((dir * 2 + parity) * R[dim] * faceVolumeCB[dim] + x) * geometry + g) * length];
          load_convert<length / 2>(v, in);
        }

        template <typename In>
        __device__ __host__ inline void saveGhostEx(const quda::complex<In> v[length / 2], int x, int, int dir, int dim,
                                                    int g, int parity, const int R[]) const
        {
          auto out = &ghost[dim][(((dir * 2 + parity) * R[dim] * faceVolumeCB[dim] + x) * geometry + g) * length];
          save_convert<length / 2>(out, v);
        }
      };

    /**
       struct to define QDP ordered gauge fields:
       [[dim]] [[parity][volumecb][row][col]]
    */
    template <typename Float, int length> struct QDPOrder : public LegacyOrder<Float,length> {
      using Accessor = QDPOrder<Float, length>;
      using real = typename mapper<Float>::type;
      using complex = quda::complex<real>;
      Float *gauge[QUDA_MAX_DIM] = {};
      const index_t volumeCB;
      QDPOrder(const GaugeField &u, Float *gauge_ = 0, Float **ghost_ = 0) :
        LegacyOrder<Float, length>(u, ghost_), volumeCB(u.VolumeCB())
      {
        check_legacy_index("QDP", 2 * static_cast<size_t>(u.VolumeCB()));
        if (u.Geometry() > QUDA_MAX_DIM) errorQuda("Unsupported gauge geometry %d for QDP order", u.Geometry());
        for (int i = 0; i < u.Geometry(); i++) gauge[i] = gauge_ ? ((Float **)gauge_)[i] : u.data<Float *>(i);
      }

      __device__ __host__ inline void load(complex v[length / 2], int x, int dir, int parity,
                                           real = static_cast<real>(1.0)) const
      {
        auto in = link_ptr<Float, length>(gauge[dir], parity * volumeCB + x);
        load_convert<length / 2>(v, in);
      }

      template <typename In>
      __device__ __host__ inline void save(const quda::complex<In> v[length / 2], int x, int dir, int parity) const
      {
        auto out = link_ptr<Float, length>(gauge[dir], parity * volumeCB + x);
        save_convert<length / 2>(out, v);
      }

      /**
	 @brief This accessor routine returns a gauge_wrapper to this object,
	 allowing us to overload various operators for manipulating at
	 the site level interms of matrix operations.
	 @param[in] dir Which dimension are we requesting
	 @param[in] x_cb Checkerboarded space-time index we are requesting
	 @param[in] parity Parity we are requesting
	 @return Instance of a gauge_wrapper that curries in access to
	 this field at the above coordinates.
       */
      __device__ __host__ inline auto operator()(int dim, int x_cb, int parity) const
      {
        return gauge_wrapper<real, Accessor>(const_cast<Accessor &>(*this), dim, x_cb, parity);
      }

      size_t Bytes() const { return length * sizeof(Float); }
    };

    /**
       struct to define QDPJIT ordered gauge fields:
       [[dim]] [[parity][complex][row][col][volumecb]]
    */
    template <typename Float, int length> struct QDPJITOrder : public LegacyOrder<Float,length> {
      using Accessor = QDPJITOrder<Float, length>;
      using real = typename mapper<Float>::type;
      using complex = quda::complex<real>;
      Float *gauge[QUDA_MAX_DIM] = {};
      const index_t volumeCB;
      QDPJITOrder(const GaugeField &u, Float *gauge_ = 0, Float **ghost_ = 0) :
        LegacyOrder<Float, length>(u, ghost_), volumeCB(u.VolumeCB())
      {
        check_legacy_index("QDPJIT", 2 * static_cast<size_t>(u.VolumeCB()));
        if (u.Geometry() > QUDA_MAX_DIM) errorQuda("Unsupported gauge geometry %d for QDPJIT order", u.Geometry());
        for (int i = 0; i < u.Geometry(); i++) gauge[i] = gauge_ ? ((Float **)gauge_)[i] : u.data<Float *>(i);
      }

      /**
         @brief Offset (in reals) of the start of a component plane for a given parity.
         The field is planar, so the plane base is formed in size_t (once per
         component) and the site index x is added to it.
         @param[in] component Real-valued component index
         @param[in] parity Site parity
      */
      __device__ __host__ inline size_t plane(int component, int parity) const
      {
        return (static_cast<size_t>(component) * 2 + parity) * volumeCB;
      }

      __device__ __host__ inline void load(complex v[length / 2], int x, int dir, int parity,
                                           real = static_cast<real>(1.0)) const
      {
        for (int i = 0; i < length / 2; i++) {
          v[i].real((real)gauge[dir][plane(0 * (length / 2) + i, parity) + x]);
          v[i].imag((real)gauge[dir][plane(1 * (length / 2) + i, parity) + x]);
        }
      }

      template <typename In>
      __device__ __host__ inline void save(const quda::complex<In> v[length / 2], int x, int dir, int parity) const
      {
        for (int i = 0; i < length / 2; i++) {
          gauge[dir][plane(0 * (length / 2) + i, parity) + x] = store_cast<Float>(v[i].real());
          gauge[dir][plane(1 * (length / 2) + i, parity) + x] = store_cast<Float>(v[i].imag());
        }
      }

      /**
	 @brief This accessor routine returns a gauge_wrapper to this object,
	 allowing us to overload various operators for manipulating at
	 the site level interms of matrix operations.
	 @param[in] dir Which dimension are we requesting
	 @param[in] x_cb Checkerboarded space-time index we are requesting
	 @param[in] parity Parity we are requesting
	 @return Instance of a gauge_wrapper that curries in access to
	 this field at the above coordinates.
       */
      __device__ __host__ inline auto operator()(int dim, int x_cb, int parity) const
      {
        return gauge_wrapper<real, Accessor>(const_cast<Accessor &>(*this), dim, x_cb, parity);
      }

      size_t Bytes() const { return length * sizeof(Float); }
    };

  /**
     struct to define MILC ordered gauge fields:
     [parity][dim][volumecb][row][col]
  */
  template <typename Float, int length> struct MILCOrder : public LegacyOrder<Float,length> {
    using Accessor = MILCOrder<Float, length>;
    using real = typename mapper<Float>::type;
    using complex = quda::complex<real>;
    Float *gauge;
    const index_t volumeCB;
    const int geometry;
    MILCOrder(const GaugeField &u, Float *gauge_ = 0, Float **ghost_ = 0) :
      LegacyOrder<Float, length>(u, ghost_),
      gauge(gauge_ ? gauge_ : u.data<Float *>()),
      volumeCB(u.VolumeCB()),
      geometry(u.Geometry())
    {
      check_legacy_index("MILC", 2 * static_cast<size_t>(u.VolumeCB()) * u.Geometry());
    }

    __device__ __host__ inline void load(complex v[length / 2], int x, int dir, int parity,
                                         real = static_cast<real>(1.0)) const
    {
      auto in = link_ptr<Float, length>(gauge, (parity * volumeCB + x) * geometry + dir);
      load_convert<length / 2>(v, in);
    }

    template <typename In>
    __device__ __host__ inline void save(const quda::complex<In> v[length / 2], int x, int dir, int parity) const
    {
      auto out = link_ptr<Float, length>(gauge, (parity * volumeCB + x) * geometry + dir);
      save_convert<length / 2>(out, v);
    }

    /**
       @brief This accessor routine returns a gauge_wrapper to this object,
       allowing us to overload various operators for manipulating at
       the site level interms of matrix operations.
       @param[in] dir Which dimension are we requesting
       @param[in] x_cb Checkerboarded space-time index we are requesting
       @param[in] parity Parity we are requesting
       @return Instance of a gauge_wrapper that curries in access to
       this field at the above coordinates.
    */
    __device__ __host__ inline auto operator()(int dim, int x_cb, int parity) const
    {
      return gauge_wrapper<real, Accessor>(const_cast<Accessor &>(*this), dim, x_cb, parity);
    }

    size_t Bytes() const { return length * sizeof(Float); }
  };

  /**
     @brief struct to define gauge fields packed into an opaque MILC site struct:

     struct {
       char padding[offset];
       Float [dim][row][col];
     } site;

     site lattice [parity][volumecb];

     We are just passed the size of the struct and the offset to the
     required matrix elements.  Typically, it is expected that this
     accessor will be used with zero-copy memory to the original
     allocation in MILC.
  */
  template <typename Float, int length> struct MILCSiteOrder : public LegacyOrder<Float,length> {
    using Accessor = MILCSiteOrder<Float, length>;
    using real = typename mapper<Float>::type;
    using complex = quda::complex<real>;
    Float *gauge;
    const index_t volumeCB;
    const int geometry;
    const size_t offset;
    const size_t size;
    MILCSiteOrder(const GaugeField &u, Float *gauge_ = 0, Float **ghost_ = 0) :
      LegacyOrder<Float, length>(u, ghost_),
      gauge(gauge_ ? gauge_ : u.data<Float *>()),
      volumeCB(u.VolumeCB()),
      geometry(u.Geometry()),
      offset(u.SiteOffset()),
      size(u.SiteSize())
    {
      if ((uintptr_t)((char *)gauge + offset) % 16 != 0) { errorQuda("MILC structure has misaligned offset"); }
      // the site index is formed in index_t, the byte offset from it in size_t
      check_legacy_index("MILC site", 2 * static_cast<size_t>(u.VolumeCB()));
    }

    __device__ __host__ inline void load(complex v[length / 2], int x, int dir, int parity,
                                         real = static_cast<real>(1.0)) const
    {
      // get base pointer
      auto in = reinterpret_cast<const Float *>(reinterpret_cast<const char *>(gauge) + (parity * volumeCB + x) * size
                                                + offset + dir * length * sizeof(Float));
      load_convert<length / 2>(v, in);
    }

    template <typename In>
    __device__ __host__ inline void save(const quda::complex<In> v[length / 2], int x, int dir, int parity) const
    {
      // get base pointer
      auto out = reinterpret_cast<Float *>(reinterpret_cast<char *>(gauge) + (parity * volumeCB + x) * size + offset
                                           + dir * length * sizeof(Float));
      save_convert<length / 2>(out, v);
    }

    /**
       @brief This accessor routine returns a gauge_wrapper to this object,
       allowing us to overload various operators for manipulating at
       the site level interms of matrix operations.
       @param[in] dir Which dimension are we requesting
       @param[in] x_cb Checkerboarded space-time index we are requesting
       @param[in] parity Parity we are requesting
       @return Instance of a gauge_wrapper that curries in access to
       this field at the above coordinates.
    */
    __device__ __host__ inline auto operator()(int dim, int x_cb, int parity) const
    {
      return gauge_wrapper<real, Accessor>(const_cast<Accessor &>(*this), dim, x_cb, parity);
    }

    size_t Bytes() const { return length * sizeof(Float); }
  };


  /**
     struct to define CPS ordered gauge fields:
     [parity][dim][volumecb][col][row]
  */
  template <typename Float, int length> struct CPSOrder : LegacyOrder<Float,length> {
    using Accessor = CPSOrder<Float, length>;
    using real = typename mapper<Float>::type;
    using complex = quda::complex<real>;
    Float *gauge;
    const index_t volumeCB;
    const real anisotropy;
    const real anisotropy_inv;
    static constexpr int Nc = 3;
    const int geometry;
    CPSOrder(const GaugeField &u, Float *gauge_ = 0, Float **ghost_ = 0) :
      LegacyOrder<Float, length>(u, ghost_),
      gauge(gauge_ ? gauge_ : u.data<Float *>()),
      volumeCB(u.VolumeCB()),
      anisotropy(static_cast<real>(u.Anisotropy())),
      anisotropy_inv(static_cast<real>(1.0) / anisotropy),
      geometry(u.Geometry())
    {
      if constexpr (length != 18) errorQuda("Gauge length %d not supported", length);
      check_legacy_index("CPS", 2 * static_cast<size_t>(u.VolumeCB()) * u.Geometry());
    }

    // we need to transpose and scale for CPS ordering
    __device__ __host__ inline void load(complex v[9], int x, int dir, int parity, Float = 1.0) const
    {
      auto in = link_ptr<Float, length>(gauge, (parity * volumeCB + x) * geometry + dir);
      complex v_[9];
      load_convert<length / 2>(v_, in);

      for (int i=0; i<Nc; i++) {
        for (int j = 0; j < Nc; j++) { v[i * Nc + j] = v_[j * Nc + i] * anisotropy_inv; }
      }
    }

    template <typename In>
    __device__ __host__ inline void save(const quda::complex<In> v[9], int x, int dir, int parity) const
    {
      auto out = link_ptr<Float, length>(gauge, (parity * volumeCB + x) * geometry + dir);
      quda::complex<In> v_[9];
      for (int i=0; i<Nc; i++) {
        for (int j = 0; j < Nc; j++) { v_[i * Nc + j] = v[j * Nc + i] * static_cast<In>(anisotropy); }
      }

      save_convert<length / 2>(out, v_);
    }

    /**
       @brief This accessor routine returns a gauge_wrapper to this object,
       allowing us to overload various operators for manipulating at
       the site level interms of matrix operations.
       @param[in] dir Which dimension are we requesting
       @param[in] x_cb Checkerboarded space-time index we are requesting
       @param[in] parity Parity we are requesting
       @return Instance of a gauge_wrapper that curries in access to
       this field at the above coordinates.
    */
    __device__ __host__ inline auto operator()(int dim, int x_cb, int parity) const
    {
      return gauge_wrapper<real, Accessor>(const_cast<Accessor &>(*this), dim, x_cb, parity);
    }

    size_t Bytes() const { return Nc * Nc * 2 * sizeof(Float); }
  };

    /**
       @brief struct to define BQCD ordered gauge fields:

       Note the convention in BQCD is to store the gauge field
       variables in and extended fields with inline halos
       [mu][parity][volumecb+halos][col][row]
    */
    template <typename Float, int length> struct BQCDOrder : LegacyOrder<Float,length> {
      using Accessor = BQCDOrder<Float, length>;
      using real = typename mapper<Float>::type;
      using complex = quda::complex<real>;
      Float *gauge;
      const index_t volumeCB;
      index_t exVolumeCB; // extended checkerboard volume
      static constexpr int Nc = 3;
      BQCDOrder(const GaugeField &u, Float *gauge_ = 0, Float **ghost_ = 0) :
        LegacyOrder<Float, length>(u, ghost_), gauge(gauge_ ? gauge_ : u.data<Float *>()), volumeCB(u.VolumeCB())
      {
        if constexpr (length != 18) errorQuda("Gauge length %d not supported", length);
        // compute volumeCB + halo region
        size_t exVolume = u.X()[0] / 2 + 2;
        for (int i = 1; i < 4; i++) exVolume *= u.X()[i] + 2;
        check_legacy_index("BQCD", 2 * static_cast<size_t>(u.Geometry()) * exVolume);
        exVolumeCB = exVolume;
      }

      // we need to transpose for BQCD ordering
      __device__ __host__ inline void load(complex v[9], int x, int dir, int parity, real = static_cast<real>(1.0)) const
      {
        auto in = link_ptr<Float, length>(gauge, (dir * 2 + parity) * exVolumeCB + x);
        complex v_[9];
        load_convert<9>(v_, in);

        for (int i = 0; i < Nc; i++) {
          for (int j = 0; j < Nc; j++) { v[i * Nc + j] = v_[j * Nc + i]; }
        }
      }

      template <typename In>
      __device__ __host__ inline void save(const quda::complex<In> v[9], int x, int dir, int parity) const
      {
        auto out = link_ptr<Float, length>(gauge, (dir * 2 + parity) * exVolumeCB + x);
        quda::complex<In> v_[9];
        for (int i = 0; i < Nc; i++) {
          for (int j = 0; j < Nc; j++) { v_[i * Nc + j] = v[j * Nc + i]; }
        }

        save_convert<9>(out, v_);
      }

      /**
         @brief This accessor routine returns a gauge_wrapper to this object,
         allowing us to overload various operators for manipulating at
         the site level interms of matrix operations.
         @param[in] dir Which dimension are we requesting
         @param[in] x_cb Checkerboarded space-time index we are requesting
         @param[in] parity Parity we are requesting
         @return Instance of a gauge_wrapper that curries in access to
         this field at the above coordinates.
       */
      __device__ __host__ inline auto operator()(int dim, int x_cb, int parity) const
      {
        return gauge_wrapper<real, Accessor>(const_cast<Accessor &>(*this), dim, x_cb, parity);
      }

      size_t Bytes() const { return Nc * Nc * 2 * sizeof(Float); }
    };

    /**
       @brief struct to define TIFR ordered gauge fields:
       [mu][parity][volumecb][col][row]
    */
    template <typename Float, int length> struct TIFROrder : LegacyOrder<Float,length> {
      using Accessor = TIFROrder<Float, length>;
      using real = typename mapper<Float>::type;
      using complex = quda::complex<real>;
      Float *gauge;
      const index_t volumeCB;
      static constexpr int Nc = 3;
      const real scale;
      const real scale_inv;
      TIFROrder(const GaugeField &u, Float *gauge_ = 0, Float **ghost_ = 0) :
        LegacyOrder<Float, length>(u, ghost_),
        gauge(gauge_ ? gauge_ : u.data<Float *>()),
        volumeCB(u.VolumeCB()),
        scale(static_cast<real>(u.Scale())),
        scale_inv(static_cast<real>(1.0) / scale)
      {
        if constexpr (length != 18) errorQuda("Gauge length %d not supported", length);
        check_legacy_index("TIFR", 2 * static_cast<size_t>(u.Geometry()) * u.VolumeCB());
      }

      // we need to transpose for TIFR ordering
      __device__ __host__ inline void load(complex v[9], int x, int dir, int parity, real = static_cast<real>(1.0)) const
      {
        auto in = link_ptr<Float, length>(gauge, (dir * 2 + parity) * volumeCB + x);
        complex v_[9];
        load_convert<9>(v_, in);

        for (int i = 0; i < Nc; i++) {
          for (int j = 0; j < Nc; j++) { v[i * Nc + j] = v_[j * Nc + i] * scale_inv; }
        }
      }

      template <typename In>
      __device__ __host__ inline void save(const quda::complex<In> v[9], int x, int dir, int parity) const
      {
        auto out = link_ptr<Float, length>(gauge, (dir * 2 + parity) * volumeCB + x);
        quda::complex<In> v_[9];
        for (int i = 0; i < Nc; i++) {
          for (int j = 0; j < Nc; j++) { v_[i * Nc + j] = v[j * Nc + i] * static_cast<In>(scale); }
        }

        save_convert<9>(out, v_);
      }

      /**
         @brief This accessor routine returns a gauge_wrapper to this object,
         allowing us to overload various operators for manipulating at
         the site level interms of matrix operations.
         @param[in] dir Which dimension are we requesting
         @param[in] x_cb Checkerboarded space-time index we are requesting
         @param[in] parity Parity we are requesting
         @return Instance of a gauge_wrapper that curries in access to
         this field at the above coordinates.
       */
      __device__ __host__ inline auto operator()(int dim, int x_cb, int parity) const
      {
        return gauge_wrapper<real, Accessor>(const_cast<Accessor &>(*this), dim, x_cb, parity);
      }

      size_t Bytes() const { return Nc * Nc * 2 * sizeof(Float); }
    };

    /**
       struct to define TIFR ordered gauge fields (with inlined z halo of depth two):
       [mu][parity][t][z+4][y][x/2][col][row]
    */
    template <typename Float, int length> struct TIFRPaddedOrder : LegacyOrder<Float,length> {
      using Accessor = TIFRPaddedOrder<Float, length>;
      using real = typename mapper<Float>::type;
      using complex = quda::complex<real>;
      Float *gauge;
      const index_t volumeCB;
      index_t exVolumeCB;
      static constexpr int Nc = 3;
      const real scale;
      const real scale_inv;
      const int dim[4];
      const int exDim[4];
      TIFRPaddedOrder(const GaugeField &u, Float *gauge_ = 0, Float **ghost_ = 0) :
        LegacyOrder<Float, length>(u, ghost_),
        gauge(gauge_ ? gauge_ : u.data<Float *>()),
        volumeCB(u.VolumeCB()),
        exVolumeCB(1),
        scale(static_cast<real>(u.Scale())),
        scale_inv(static_cast<real>(1.0) / scale),
        dim {u.X()[0], u.X()[1], u.X()[2], u.X()[3]},
        exDim {u.X()[0], u.X()[1], u.X()[2] + 4, u.X()[3]}
      {
        if constexpr (length != 18) errorQuda("Gauge length %d not supported", length);

        // exVolumeCB is the padded checkboard volume
        size_t exVolume = 1;
        for (int i = 0; i < 4; i++) exVolume *= exDim[i];
        exVolume /= 2;
        check_legacy_index("TIFR padded", 2 * static_cast<size_t>(u.Geometry()) * exVolume);
        exVolumeCB = exVolume;
      }

      /**
	 @brief Compute the index into the padded field.  Assumes that
	 parity doesn't change from unpadded to padded.
       */
      __device__ __host__ inline int getPaddedIndex(int x_cb, int parity) const {
	// find coordinates
	int coord[4];
	getCoords(coord, x_cb, dim, parity);

	// get z-extended index
	coord[2] += 2; // offset for halo
	return linkIndex(coord, exDim);
      }

      // we need to transpose for TIFR ordering
      __device__ __host__ inline void load(complex v[9], int x, int dir, int parity, real = static_cast<real>(1.0)) const
      {
        int y = getPaddedIndex(x, parity);
        auto in = link_ptr<Float, length>(gauge, (dir * 2 + parity) * exVolumeCB + y);
        complex v_[9];
        load_convert<9>(v_, in);

        for (int i = 0; i < Nc; i++) {
          for (int j = 0; j < Nc; j++) { v[i * Nc + j] = v_[j * Nc + i] * scale_inv; }
        }
      }

      template <typename In>
      __device__ __host__ inline void save(const quda::complex<In> v[9], int x, int dir, int parity) const
      {
        int y = getPaddedIndex(x, parity);
        auto out = link_ptr<Float, length>(gauge, (dir * 2 + parity) * exVolumeCB + y);

        quda::complex<In> v_[9];
        for (int i = 0; i < Nc; i++) {
          for (int j = 0; j < Nc; j++) { v_[i * Nc + j] = v[j * Nc + i] * static_cast<In>(scale); }
        }

        save_convert<9>(out, v_);
      }

      /**
         @brief This accessor routine returns a gauge_wrapper to this object,
         allowing us to overload various operators for manipulating at
         the site level interms of matrix operations.
         @param[in] dir Which dimension are we requesting
         @param[in] x_cb Checkerboarded space-time index we are requesting
         @param[in] parity Parity we are requesting
         @return Instance of a gauge_wrapper that curries in access to
         this field at the above coordinates.
       */
      __device__ __host__ inline auto operator()(int dim, int x_cb, int parity) const
      {
        return gauge_wrapper<real, Accessor>(const_cast<Accessor &>(*this), dim, x_cb, parity);
      }

      size_t Bytes() const { return Nc * Nc * 2 * sizeof(Float); }
    };

    /**
     * struct to define order of gauge fields in OpenQCD
     */
    template <typename Float, int length> struct OpenQCDOrder : LegacyOrder<Float, length> {

      using Accessor = OpenQCDOrder<Float, length>;
      using real = typename mapper<Float>::type;
      using complex = quda::complex<real>;

      Float *gauge;
      const int volumeCB;
      static constexpr int Nc = 3;
      const int dim[4]; // xyzt convention
      const int L[4];   // txyz convention
      const int nproc[4];

      OpenQCDOrder(const GaugeField &u, Float *gauge_ = 0, Float **ghost_ = 0) :
        LegacyOrder<Float, length>(u, ghost_),
        gauge(gauge_ ? gauge_ : (Float *)u.data()), // pointer to the gauge field on CPU
        volumeCB(u.VolumeCB()), // Volume and VolumeCB refer to the global lattice, if VolumeLocal, then local lattice
        dim {u.X()[0], u.X()[1], u.X()[2], u.X()[3]},              // *local* lattice dimensions, xyzt
        L {u.X()[3], u.X()[0], u.X()[1], u.X()[2]},                // *local* lattice dimensions, txyz
        nproc {comm_dim(3), comm_dim(0), comm_dim(1), comm_dim(2)} // txyz
      {
        if constexpr (length != 18) { errorQuda("Gauge field length %d not supported", length); }
        // offsets cover 4 links per local site plus the boundary links
        check_legacy_index("OpenQCD", 4 * static_cast<size_t>(openqcd::vol(L)) + openqcd::bndry(L, nproc));
      }

      /**
       * @brief      Obtains the offset in links from the openQCD base pointer
       *             to the gauge fields.
       *
       * @param[in]  x_cb    Checkerboard index coming from quda
       * @param[in]  dir     The direction coming from quda
       * @param[in]  parity  The parity coming from quda
       *
       * @return     The offset.
       */
      __device__ __host__ inline index_t getGaugeOffset(int x_cb, int dir, int parity) const
      {
        int quda_x[4], x[4];
        getCoords(quda_x, x_cb, dim, parity); // x_quda = quda local lattice coordinates
        openqcd::rotate_coords(quda_x, x);    // x = openQCD local lattice coordinates

        int mu = (dir + 1) % 4; // mu = openQCD direction
        int ix = openqcd::ipt(x, L);
        int iz = openqcd::iup(x, mu, L, nproc);
        int ofs = 0;
        int volume = openqcd::vol(L);

        if (ix < volume / 2) { // ix even -> iz odd
          if (iz < volume) {   // iz in interior
            ofs = 8 * (iz - volume / 2) + 2 * mu + 1;
          } else {
            int ib = iz - volume - openqcd::ifc(L, nproc, mu) - openqcd::bndry(L, nproc) / 2; // iz in exterior
            ofs = 4 * volume + openqcd::face_offset(L, nproc, mu) + ib;
          }
        } else if (volume / 2 <= ix && ix < volume) { // ix odd
          ofs = 8 * (ix - volume / 2) + 2 * mu;
        }

        return static_cast<index_t>(ofs);
      }

      __device__ __host__ inline void load(complex v[length / 2], int x_cb, int dir, int parity, Float = 1.0) const
      {
        auto in = link_ptr<Float, length>(gauge, getGaugeOffset(x_cb, dir, parity));
        load_convert<length / 2>(v, in);
      }

      template <typename In>
      __device__ __host__ inline void save(const quda::complex<In> v[length / 2], int x_cb, int dir, int parity) const
      {
        auto out = link_ptr<Float, length>(gauge, getGaugeOffset(x_cb, dir, parity));
        save_convert<length / 2>(out, v);
      }

      /**
         @brief This accessor routine returns a gauge_wrapper to this object,
         allowing us to overload various operators for manipulating at
         the site level interms of matrix operations.
         @param[in] dim Which dimension are we requesting
         @param[in] x_cb Checkerboarded space-time index we are requesting
         @param[in] parity Parity we are requesting
         @return Instance of a gauge_wrapper that curries in access to
         this field at the above coordinates.
      */
      __device__ __host__ inline auto operator()(int dim, int x_cb, int parity) const
      {
        return gauge_wrapper<real, Accessor>(const_cast<Accessor &>(*this), dim, x_cb, parity);
      }

      size_t Bytes() const { return 2 * Nc * Nc * sizeof(Float); }
    }; // class OpenQCDOrder

  } // namespace gauge

  template <typename real_out_t, typename store_out_t, typename real_in_t, typename store_in_t, bool block_float, typename norm_t>
  __device__ __host__ inline auto
  operator*(const gauge::fieldorder_wrapper<real_out_t, store_out_t> &a,
            const colorspinor::fieldorder_wrapper<real_in_t, store_in_t, block_float, norm_t> &b)
  {
    return complex<real_out_t>(a) * complex<real_in_t>(b);
  }

  template <typename T, QudaReconstructType recon, int N = 18, QudaStaggeredPhase stag = QUDA_STAGGERED_PHASE_NO,
            QudaGhostExchange ghostExchange = QUDA_GHOST_EXCHANGE_INVALID, bool use_inphase = false,
            QudaGaugeFieldOrder order = QUDA_NATIVE_GAUGE_ORDER, bool shifted = false,
            QudaFieldGeometry geometry_ = QUDA_INVALID_GEOMETRY, bool per_link = false>
  struct gauge_mapper {
    typedef gauge::FloatNOrder<T, N, recon, stag, ghostExchange, use_inphase, shifted, geometry_, per_link> type;
  };

  template <typename T, QudaReconstructType recon, int N, QudaStaggeredPhase stag, QudaGhostExchange ghostExchange,
            bool use_inphase, bool shifted, QudaFieldGeometry geometry_, bool per_link>
  struct gauge_mapper<T, recon, N, stag, ghostExchange, use_inphase, QUDA_MILC_GAUGE_ORDER, shifted, geometry_, per_link> {
    typedef gauge::MILCOrder<T, N> type;
  };

  template <typename T, QudaReconstructType recon, int N, QudaStaggeredPhase stag, QudaGhostExchange ghostExchange,
            bool use_inphase, bool shifted, QudaFieldGeometry geometry_, bool per_link>
  struct gauge_mapper<T, recon, N, stag, ghostExchange, use_inphase, QUDA_QDP_GAUGE_ORDER, shifted, geometry_, per_link> {
    typedef gauge::QDPOrder<T, N> type;
  };

  /**
     Accessor for a native field without reconstruction whose links may
     carry their own scale (GaugeField::PerLinkScale): the per-link
     scaled accessor for bit-packed fp32, else the usual one
  */
  template <typename T, int N = 18>
  using per_link_gauge_t =
    typename gauge_mapper<T, QUDA_RECONSTRUCT_NO, N, QUDA_STAGGERED_PHASE_NO, QUDA_GHOST_EXCHANGE_INVALID, false,
                          QUDA_NATIVE_GAUGE_ORDER, false, QUDA_INVALID_GEOMETRY, true>::type;

  template<typename T, QudaGaugeFieldOrder order, int Nc> struct gauge_order_mapper { };
  template<typename T, int Nc> struct gauge_order_mapper<T,QUDA_QDP_GAUGE_ORDER,Nc> { typedef gauge::QDPOrder<T, 2*Nc*Nc> type; };
  template<typename T, int Nc> struct gauge_order_mapper<T,QUDA_QDPJIT_GAUGE_ORDER,Nc> { typedef gauge::QDPJITOrder<T, 2*Nc*Nc> type; };
  template<typename T, int Nc> struct gauge_order_mapper<T,QUDA_MILC_GAUGE_ORDER,Nc> { typedef gauge::MILCOrder<T, 2*Nc*Nc> type; };
  template <typename T, int Nc> struct gauge_order_mapper<T, QUDA_CPS_WILSON_GAUGE_ORDER, Nc> {
    typedef gauge::CPSOrder<T, 2 * Nc * Nc> type;
  };
  template<typename T, int Nc> struct gauge_order_mapper<T,QUDA_BQCD_GAUGE_ORDER,Nc> { typedef gauge::BQCDOrder<T, 2*Nc*Nc> type; };
  template<typename T, int Nc> struct gauge_order_mapper<T,QUDA_TIFR_GAUGE_ORDER,Nc> { typedef gauge::TIFROrder<T, 2*Nc*Nc> type; };
  template <typename T, int Nc> struct gauge_order_mapper<T, QUDA_TIFR_PADDED_GAUGE_ORDER, Nc> {
    typedef gauge::TIFRPaddedOrder<T, 2 * Nc * Nc> type;
  };
  template <typename T, int Nc> struct gauge_order_mapper<T, QUDA_NATIVE_GAUGE_ORDER, Nc> {
    typedef gauge::FloatNOrder<T, 2 * Nc * Nc, QUDA_RECONSTRUCT_NO> type;
  };
  template <typename T, int Nc> struct gauge_order_mapper<T, QUDA_OPENQCD_GAUGE_ORDER, Nc> {
    typedef gauge::OpenQCDOrder<T, 2 * Nc * Nc> type;
  };

} // namespace quda
