#pragma once

#include <cmath>
#include <complex>

#include <gauge_field.h>

#include "host_utils.h"

template <typename real_> struct su3_matrix {
  using real = real_;
  using complex = std::complex<real>;
  complex e[3][3];
};

template <typename real_> struct su3_vector {
  using real = real_;
  using complex = std::complex<real>;
  complex c[3];
};

template <typename real_> struct anti_hermitmat {
  using real = real_;
  using complex = std::complex<real>;
  complex m01, m02, m12;
  real m00im, m11im, m22im;
  real space;
};

template <typename real> su3_matrix<real> *get_su3_matrix(quda::GaugeField &p, int idx, int dir)
{
  auto data = static_cast<su3_matrix<real> *>(p.data(dir));
  return data + idx;
}

template <typename real> const su3_matrix<real> *get_su3_matrix(const quda::GaugeField &p, int idx, int dir)
{
  auto data = static_cast<const su3_matrix<real> *>(p.data(dir));
  return data + idx;
}

template <typename real> void su3_projector(const su3_vector<real> *a, const su3_vector<real> *b, su3_matrix<real> *c)
{
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) c->e[i][j] = a->c[i] * std::conj(b->c[j]);
}

template <typename real> void su3_adjoint(const su3_matrix<real> *a, su3_matrix<real> *b)
{
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) { b->e[i][j] = std::conj(a->e[j][i]); }
  }
}

template <typename real> void make_anti_hermitian(const su3_matrix<real> *m3, anti_hermitmat<real> *ah3)
{
  using complex = std::complex<real>;

  auto temp = (m3->e[0][0].imag() + m3->e[1][1].imag() + m3->e[2][2].imag()) * 0.33333333333333333;
  ah3->m00im = m3->e[0][0].imag() - temp;
  ah3->m11im = m3->e[1][1].imag() - temp;
  ah3->m22im = m3->e[2][2].imag() - temp;
  ah3->m01 = complex((m3->e[0][1].real() - m3->e[1][0].real()) * 0.5, (m3->e[0][1].imag() + m3->e[1][0].imag()) * 0.5);
  ah3->m02 = complex((m3->e[0][2].real() - m3->e[2][0].real()) * 0.5, (m3->e[0][2].imag() + m3->e[2][0].imag()) * 0.5);
  ah3->m12 = complex((m3->e[1][2].real() - m3->e[2][1].real()) * 0.5, (m3->e[1][2].imag() + m3->e[2][1].imag()) * 0.5);
}

template <typename real>
static void uncompress_anti_hermitian(const anti_hermitmat<real> *mat_antihermit, su3_matrix<real> *mat_su3)
{
  using complex = std::complex<real>;

  mat_su3->e[0][0] = complex(0, mat_antihermit->m00im);
  mat_su3->e[1][1] = complex(0, mat_antihermit->m11im);
  mat_su3->e[2][2] = complex(0, mat_antihermit->m22im);

  mat_su3->e[0][1] = mat_antihermit->m01;
  mat_su3->e[1][0] = -std::conj(mat_antihermit->m01);

  mat_su3->e[0][2] = mat_antihermit->m02;
  mat_su3->e[2][0] = -std::conj(mat_antihermit->m02);

  mat_su3->e[1][2] = mat_antihermit->m12;
  mat_su3->e[2][1] = -std::conj(mat_antihermit->m12);
}

template <typename real>
void scalar_mult_sub_su3_matrix(const su3_matrix<real> *a, const su3_matrix<real> *b, real s, su3_matrix<real> *c)
{
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) c->e[i][j] = a->e[i][j] - s * b->e[i][j];
}

template <typename real>
void scalar_mult_add_su3_matrix(const su3_matrix<real> *a, const su3_matrix<real> *b, real s, su3_matrix<real> *c)
{
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) c->e[i][j] = a->e[i][j] + s * b->e[i][j];
}

template <typename real> void mult_su3_nn(const su3_matrix<real> *a, const su3_matrix<real> *b, su3_matrix<real> *c)
{
  using complex = std::complex<real>;
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      complex x = 0;
      for (int k = 0; k < 3; k++) { x = x + a->e[i][k] * b->e[k][j]; }
      c->e[i][j] = x;
    }
  }
}

template <typename real> void mult_su3_an(const su3_matrix<real> *a, const su3_matrix<real> *b, su3_matrix<real> *c)
{
  using complex = std::complex<real>;
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      complex x = 0;
      for (int k = 0; k < 3; k++) { x = x + std::conj(a->e[k][i]) * b->e[k][j]; }
      c->e[i][j] = x;
    }
  }
}

template <typename real> void mult_su3_na(const su3_matrix<real> *a, const su3_matrix<real> *b, su3_matrix<real> *c)
{
  using complex = std::complex<real>;
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      complex x = 0;
      for (int k = 0; k < 3; k++) { x = x + a->e[i][k] * std::conj(b->e[j][k]); }
      c->e[i][j] = x;
    }
  }
}

template <typename real> void add_su3(const su3_matrix<real> *a, su3_matrix<real> *b, real eb3)
{
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) { b->e[i][j] = b->e[i][j] + eb3 * a->e[i][j]; }
  }
}

template <typename real> std::complex<real> trace_su3(const su3_matrix<real> *a)
{
  return (a->e[0][0] + a->e[1][1] + a->e[2][2]);
}

template <typename real> void print_su3_matrix(const su3_matrix<real> *a)
{
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) { printf("(%f %f)\t", a->e[i][j].real(), a->e[i][j].imag()); }
    printf("\n");
  }
}

template <class T, class U> struct Promote {
  typedef T Type;
};

template <> struct Promote<int, float> {
  typedef float Type;
};

template <> struct Promote<float, int> {
  typedef float Type;
};

template <> struct Promote<int, double> {
  typedef double Type;
};

template <> struct Promote<double, int> {
  typedef double Type;
};

template <> struct Promote<float, double> {
  typedef double Type;
};

template <> struct Promote<double, float> {
  typedef double Type;
};

template <> struct Promote<int, std::complex<float>> {
  typedef std::complex<float> Type;
};

template <> struct Promote<std::complex<float>, int> {
  typedef std::complex<float> Type;
};

template <> struct Promote<float, std::complex<float>> {
  typedef std::complex<float> Type;
};

template <> struct Promote<int, std::complex<double>> {
  typedef std::complex<double> Type;
};

template <> struct Promote<std::complex<double>, int> {
  typedef std::complex<double> Type;
};

template <> struct Promote<float, std::complex<double>> {
  typedef std::complex<double> Type;
};

template <> struct Promote<std::complex<double>, float> {
  typedef std::complex<double> Type;
};

template <> struct Promote<double, std::complex<double>> {
  typedef std::complex<double> Type;
};

template <> struct Promote<std::complex<double>, double> {
  typedef std::complex<double> Type;
};

template <int N, class T> class Matrix
{
private:
  T data[N][N];

public:
  Matrix(); // default constructor
  Matrix(const Matrix<N, T> &) = default;
  Matrix(Matrix<N, T> &&) = default;
  Matrix &operator=(const Matrix<N, T> &) = default;
  Matrix &operator=(Matrix<N, T> &&) = default;
  Matrix &operator+=(const Matrix<N, T> &mat);
  Matrix &operator-=(const Matrix<N, T> &mat);
  const T &operator()(int i, int j) const;
  T &operator()(int i, int j);

  /**
   * @brief Compute the determinant of a 3x3 matrix.
   *
   * This operation is implemented only for matrices with N = 3.
   *
   * @return Matrix determinant.
   */
  T determinant() const;

  /**
   * @brief Compute the inverse of a 3x3 matrix.
   *
   * This operation is implemented only for matrices with N = 3 and requires a non-singular matrix.
   *
   * @return Inverse matrix.
   */
  Matrix inverse() const;
};

template <int N, class T> Matrix<N, T>::Matrix()
{
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) { data[i][j] = static_cast<T>(0); }
  }
}

template <int N, class T> T &Matrix<N, T>::operator()(int i, int j) { return data[i][j]; }

template <int N, class T> const T &Matrix<N, T>::operator()(int i, int j) const { return data[i][j]; }

template <int N, class T> T Matrix<N, T>::determinant() const
{
  static_assert(N == 3, "Matrix::determinant is implemented only for 3x3 matrices");
  return (*this)(0, 0) * ((*this)(1, 1) * (*this)(2, 2) - (*this)(1, 2) * (*this)(2, 1))
    - (*this)(0, 1) * ((*this)(1, 0) * (*this)(2, 2) - (*this)(1, 2) * (*this)(2, 0))
    + (*this)(0, 2) * ((*this)(1, 0) * (*this)(2, 1) - (*this)(1, 1) * (*this)(2, 0));
}

template <int N, class T> Matrix<N, T> Matrix<N, T>::inverse() const
{
  static_assert(N == 3, "Matrix::inverse is implemented only for 3x3 matrices");
  Matrix<N, T> out;
  const auto det = determinant();
  out(0, 0) = ((*this)(1, 1) * (*this)(2, 2) - (*this)(1, 2) * (*this)(2, 1)) / det;
  out(0, 1) = ((*this)(0, 2) * (*this)(2, 1) - (*this)(0, 1) * (*this)(2, 2)) / det;
  out(0, 2) = ((*this)(0, 1) * (*this)(1, 2) - (*this)(0, 2) * (*this)(1, 1)) / det;
  out(1, 0) = ((*this)(1, 2) * (*this)(2, 0) - (*this)(1, 0) * (*this)(2, 2)) / det;
  out(1, 1) = ((*this)(0, 0) * (*this)(2, 2) - (*this)(0, 2) * (*this)(2, 0)) / det;
  out(1, 2) = ((*this)(0, 2) * (*this)(1, 0) - (*this)(0, 0) * (*this)(1, 2)) / det;
  out(2, 0) = ((*this)(1, 0) * (*this)(2, 1) - (*this)(1, 1) * (*this)(2, 0)) / det;
  out(2, 1) = ((*this)(0, 1) * (*this)(2, 0) - (*this)(0, 0) * (*this)(2, 1)) / det;
  out(2, 2) = ((*this)(0, 0) * (*this)(1, 1) - (*this)(0, 1) * (*this)(1, 0)) / det;
  return out;
}

template <int N, class T> Matrix<N, T> &Matrix<N, T>::operator+=(const Matrix<N, T> &mat)
{
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) { data[i][j] += mat.data[i][j]; }
  }
  return *this;
}

template <int N, class T> Matrix<N, T> &Matrix<N, T>::operator-=(const Matrix<N, T> &mat)
{
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) { data[i][j] -= mat.data[i][j]; }
  }
  return *this;
}

template <int N, class T> Matrix<N, T> operator+(const Matrix<N, T> &a, const Matrix<N, T> &b)
{
  Matrix<N, T> result(a);
  result += b;
  return result;
}

template <int N, class T> Matrix<N, T> operator-(const Matrix<N, T> &a, const Matrix<N, T> &b)
{
  Matrix<N, T> result(a);
  result -= b;
  return result;
}

template <int N, class T> Matrix<N, T> operator*(const Matrix<N, T> &a, const Matrix<N, T> &b)
{
  Matrix<N, T> result;
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) {
      result(i, j) = static_cast<T>(0);
      for (int k = 0; k < N; ++k) { result(i, j) += a(i, k) * b(k, j); }
    }
  }
  return result;
}

template <int N, class T> Matrix<N, std::complex<T>> conj(const Matrix<N, std::complex<T>> &mat)
{
  Matrix<N, std::complex<T>> result;
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) { result(i, j) = std::conj(mat(j, i)); }
  }
  return result;
}

/**
 * @brief Return a pointer to a link of a MILC- or QDP-ordered host gauge field.
 *
 * @tparam real Floating-point type of the field.
 * @param[in] u Host gauge field.
 * @param[in] i Site index, in [0, u.Volume()).
 * @param[in] dir Direction of the link, in [0, u.Geometry()).
 * @return Pointer to the link at site i in direction dir.
 */
template <typename real> Matrix<3, std::complex<real>> *get_link(quda::GaugeField &u, size_t i, int dir)
{
  switch (u.Order()) {
  case QUDA_QDP_GAUGE_ORDER: return u.data<Matrix<3, std::complex<real>> *>(dir) + i;
  case QUDA_MILC_GAUGE_ORDER: return u.data<Matrix<3, std::complex<real>> *>() + u.Geometry() * i + dir;
  default: errorQuda("Unsupported gauge order %d", u.Order());
  }
  return nullptr;
}

/**
 * @brief Return a pointer to a link of a MILC- or QDP-ordered host gauge field.
 *
 * @tparam real Floating-point type of the field.
 * @param[in] u Host gauge field.
 * @param[in] i Site index, in [0, u.Volume()).
 * @param[in] dir Direction of the link, in [0, u.Geometry()).
 * @return Pointer to the link at site i in direction dir.
 */
template <typename real> const Matrix<3, std::complex<real>> *get_link(const quda::GaugeField &u, size_t i, int dir)
{
  switch (u.Order()) {
  case QUDA_QDP_GAUGE_ORDER: return u.data<const Matrix<3, std::complex<real>> *>(dir) + i;
  case QUDA_MILC_GAUGE_ORDER: return u.data<const Matrix<3, std::complex<real>> *>() + u.Geometry() * i + dir;
  default: errorQuda("Unsupported gauge order %d", u.Order());
  }
  return nullptr;
}

/**
 * @brief Replace a matrix with its traceless Hermitian projection.
 *
 * @param[in,out] m Matrix to project.
 */
template <typename real> void make_herm(Matrix<3, std::complex<real>> &m)
{
  auto anti_hermitian = conj(m) - m;
  real trace = 0;
  for (int i = 0; i < 3; i++) trace += anti_hermitian(i, i).imag();
  for (int i = 0; i < 3; i++) anti_hermitian(i, i).imag(anti_hermitian(i, i).imag() - trace / 3);
  m = std::complex<real>(0, static_cast<real>(0.5)) * anti_hermitian;
}

/**
 * @brief Compute exp(i Q) for a traceless Hermitian SU(3) generator.
 *
 * @param[in] q Traceless Hermitian generator.
 * @return Matrix exponential exp(i Q).
 */
template <typename real> Matrix<3, std::complex<real>> exponentiate_iQ(const Matrix<3, std::complex<real>> &q)
{
  using complex = std::complex<real>;
  constexpr real inv3 = static_cast<real>(1.0 / 3.0);
  constexpr real inv_pi = static_cast<real>(1.0 / M_PI);
  constexpr real inv_3pi = static_cast<real>(1.0 / (3.0 * M_PI));

  const auto q2 = q * q;
  real c0 = q.determinant().real();
  const real c1 = static_cast<real>(0.5) * trace(q2).real();
  const real sqrt_c1_inv3 = std::sqrt(c1 * inv3);
  const real c0_max = 2 * c1 * inv3 * sqrt_c1_inv3;
  Matrix<3, complex> identity;
  for (int i = 0; i < 3; i++) identity(i, i) = static_cast<real>(1.0);

  if (c1 == 0) return identity;

  int parity = 0;
  if (c0 < 0) {
    c0 = -c0;
    parity = 1;
  }

  const real theta = std::acos(c0 / c0_max);
  const real u = std::cos(theta * inv_3pi * static_cast<real>(M_PI)) * sqrt_c1_inv3;
  const real w = std::sin(theta * inv_3pi * static_cast<real>(M_PI)) * std::sqrt(c1);
  const real u_sq = u * u;
  const real w_sq = w * w;
  const real denom_inv = static_cast<real>(1.0) / (9 * u_sq - w_sq);
  const real exp_iu_re = std::cos(u * inv_pi * static_cast<real>(M_PI));
  const real exp_iu_im = std::sin(u * inv_pi * static_cast<real>(M_PI));
  const real exp_2iu_re = exp_iu_re * exp_iu_re - exp_iu_im * exp_iu_im;
  const real exp_2iu_im = 2 * exp_iu_re * exp_iu_im;
  const real cos_w = std::cos(w * inv_pi * static_cast<real>(M_PI));
  const real sinc_w = std::abs(w) < static_cast<real>(0.05) ? static_cast<real>(1.0)
      - w_sq / 6
        * (static_cast<real>(1.0)
           - w_sq * static_cast<real>(0.05)
             * (static_cast<real>(1.0) - w_sq / 42 * (static_cast<real>(1.0) - w_sq / 72))) :
                                                              std::sin(w * inv_pi * static_cast<real>(M_PI)) / w;

  real h_re = (u_sq - w_sq) * exp_2iu_re + 8 * u_sq * cos_w * exp_iu_re + 2 * u * (3 * u_sq + w_sq) * sinc_w * exp_iu_im;
  real h_im = (u_sq - w_sq) * exp_2iu_im - 8 * u_sq * cos_w * exp_iu_im + 2 * u * (3 * u_sq + w_sq) * sinc_w * exp_iu_re;
  complex f0(h_re * denom_inv, h_im * denom_inv);

  h_re = 2 * u * exp_2iu_re - 2 * u * cos_w * exp_iu_re + (3 * u_sq - w_sq) * sinc_w * exp_iu_im;
  h_im = 2 * u * exp_2iu_im + 2 * u * cos_w * exp_iu_im + (3 * u_sq - w_sq) * sinc_w * exp_iu_re;
  complex f1(h_re * denom_inv, h_im * denom_inv);

  h_re = exp_2iu_re - cos_w * exp_iu_re - 3 * u * sinc_w * exp_iu_im;
  h_im = exp_2iu_im + cos_w * exp_iu_im - 3 * u * sinc_w * exp_iu_re;
  complex f2(h_re * denom_inv, h_im * denom_inv);

  if (parity) {
    f0.imag(-f0.imag());
    f1.real(-f1.real());
    f2.imag(-f2.imag());
  }

  return f0 * identity + f1 * q + f2 * q2;
}

template <int N, class T> Matrix<N, T> transpose(const Matrix<N, std::complex<T>> &mat)
{
  Matrix<N, T> result;
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) { result(i, j) = mat(j, i); }
  }
  return result;
}

template <int N, class T> T trace(const Matrix<N, T> &mat)
{
  T tr {};
  for (int i = 0; i < N; i++) tr += mat(i, i);

  return tr;
}

template <int N, class T, class U>
Matrix<N, typename Promote<T, U>::Type> operator*(const Matrix<N, T> &mat, const U &scalar)
{
  typedef typename Promote<T, U>::Type return_type;
  Matrix<N, return_type> result;

  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) { result(i, j) = scalar * mat(i, j); }
  }
  return result;
}

template <int N, class T, class U>
Matrix<N, typename Promote<T, U>::Type> operator*(const U &scalar, const Matrix<N, T> &mat)
{
  return mat * scalar;
}

/**
 * @brief Check whether a complex 3x3 matrix and its inverse satisfy an SU(3) tolerance.
 *
 * @param[in] inv Inverse of the matrix.
 * @param[in] u Matrix to check.
 * @param[in] tol Unitarity tolerance.
 */
template <typename real>
bool is_unitary(const Matrix<3, std::complex<real>> &inv, const Matrix<3, std::complex<real>> &u, real tol)
{
  const auto identity = conj(u) * u;
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      if (std::abs(u(i, j).real() - inv(j, i).real()) > tol || std::abs(u(i, j).imag() + inv(j, i).imag()) > tol)
        return false;
    }
    if (std::abs(identity(i, i).real() - static_cast<real>(1.0)) > tol || std::abs(identity(i, i).imag()) > tol)
      return false;
    for (int j = 0; j < i; j++) {
      if (std::abs(identity(i, j).real()) > tol || std::abs(identity(i, j).imag()) > tol
          || std::abs(identity(j, i).real()) > tol || std::abs(identity(j, i).imag()) > tol)
        return false;
    }
  }
  return true;
}

/**
 * @brief Project a complex 3x3 matrix onto U(3), u -> u (u^dagger u)^{-1/2}, using the Newton iteration for the
 * unitary factor of its polar decomposition.
 *
 * @param[in,out] u Matrix to project, which must be non-singular.
 * @param[in] tol Unitarity tolerance.
 * @return Whether the projection reached the tolerance within 100 iterations.
 */
template <typename real> bool polar_u3(Matrix<3, std::complex<real>> &u, real tol)
{
  auto inv = u.inverse();
  for (int i = 0; i < 100; i++) {
    u = static_cast<real>(0.5) * (u + conj(inv));
    inv = u.inverse();
    if (is_unitary(inv, u, tol)) return true;
  }
  return false;
}

/**
 * @brief Project a complex 3x3 matrix onto SU(3) using polar decomposition.
 *
 * @param[in,out] u Matrix to project.
 * @param[in] tol Unitarity tolerance.
 */
template <typename real> void polar_su3(Matrix<3, std::complex<real>> &u, real tol)
{
  polar_u3(u, tol);

  const auto det = u.determinant();
  const auto mod = std::pow(std::norm(det), static_cast<real>(-1.0 / 6.0));
  u = std::polar(mod, -std::arg(det) / static_cast<real>(3.0)) * u;
}

template <int N, class T> struct Identity {
  Matrix<N, T> operator()() const
  {
    Matrix<N, T> id;
    for (int i = 0; i < N; ++i) { id(i, i) = static_cast<T>(1); }
    return id;
  } // operator()
};

template <int N, class T> struct Zero {
  // the default constructor zeros all matrix elements
  Matrix<N, T> operator()() const { return Matrix<N, T>(); }
};

template <int N, class T> std::ostream &operator<<(std::ostream &os, const Matrix<N, T> &m)
{
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) { os << m(i, j) << " "; }
    if (i < N - 1) os << std::endl;
  }
  return os;
}

/**
 * @brief Load, store and accumulate links of QDP-ordered host gauge fields by parity and half-lattice index.
 *
 * In multi-GPU builds the fields must be extended by host_ref_r = 2 (see index_utils.hpp) in every dimension: the
 * half-lattice offset of the odd sites is then the global Vh_ex, which setDims computes for dimensions extended by 4,
 * the hard-coded "+ 4" this class shares with Locator. In single-GPU builds the
 * fields are not extended and the offset is Vh. The momentum field written by storeMatrixToMomentumField is never
 * extended, with half_volume sites of each parity.
 *
 * @tparam real_ Floating-point type of the fields.
 */
template <typename real_> class LoadStore
{
  using real = real_;
  using complex = std::complex<real>;
  using matrix = Matrix<3, complex>;

private:
  const int volume;
  const int half_volume;

public:
  LoadStore(int vol) : volume(vol), half_volume(vol / 2) { }

  void loadMatrixFromField(const matrix *const field, int oddBit, int half_lattice_index, matrix *const mat) const;

  void loadMatrixFromField(const matrix *const *const field, int oddBit, int dir, int half_lattice_index,
                           matrix *const mat) const;

  void storeMatrixToField(const matrix &mat, int oddBit, int half_lattice_index, matrix *const field) const;

  void addMatrixToField(const matrix &mat, int oddBit, int half_lattice_index, real coeff, matrix *const) const;

  void addMatrixToField(const matrix &mat, int oddBit, int dir, int half_lattice_index, real coeff,
                        matrix *const *const) const;

  void storeMatrixToMomentumField(const matrix &mat, int oddBit, int dir, int half_lattice_index, real coeff,
                                  real *const) const;
};

template <class real>
void LoadStore<real>::loadMatrixFromField(const typename LoadStore<real>::matrix *const field, int oddBit,
                                          int half_lattice_index, typename LoadStore<real>::matrix *const mat) const
{
  int hfv = (is_multi_gpu()) ? Vh_ex : Vh;
  *mat = field[oddBit * hfv + half_lattice_index];
}

template <class real>
void LoadStore<real>::loadMatrixFromField(const typename LoadStore<real>::matrix *const *const field, int oddBit, int dir,
                                          int half_lattice_index, typename LoadStore<real>::matrix *const mat) const
{
  int hfv = (is_multi_gpu()) ? Vh_ex : Vh;
  *mat = field[dir][oddBit * hfv + half_lattice_index];
}

template <class real>
void LoadStore<real>::storeMatrixToField(const typename LoadStore<real>::matrix &mat, int oddBit,
                                         int half_lattice_index, typename LoadStore<real>::matrix *const field) const
{
  int hfv = (is_multi_gpu()) ? Vh_ex : Vh;
  field[oddBit * hfv + half_lattice_index] = mat;
}

template <class real>
void LoadStore<real>::addMatrixToField(const typename LoadStore<real>::matrix &mat, int oddBit, int half_lattice_index,
                                       real coeff, typename LoadStore<real>::matrix *const field) const
{
  int hfv = (is_multi_gpu()) ? Vh_ex : Vh;
  field[oddBit * hfv + half_lattice_index] += coeff * mat;
}

template <class real>
void LoadStore<real>::addMatrixToField(const typename LoadStore<real>::matrix &mat, int oddBit, int dir,
                                       int half_lattice_index, real coeff,
                                       typename LoadStore<real>::matrix *const *const field) const
{
  int hfv = (is_multi_gpu()) ? Vh_ex : Vh;
  field[dir][oddBit * hfv + half_lattice_index] += coeff * mat;
}

template <class real>
void LoadStore<real>::storeMatrixToMomentumField(const typename LoadStore<real>::matrix &mat, int oddBit, int dir,
                                                 int half_lattice_index, real coeff, real *const field) const
{
  real *const mom_field = field + ((oddBit * half_volume + half_lattice_index) * 4 + dir) * 10;
  mom_field[0] = (mat(0, 1).real() - mat(1, 0).real()) * 0.5 * coeff;
  mom_field[1] = (mat(0, 1).imag() + mat(1, 0).imag()) * 0.5 * coeff;

  mom_field[2] = (mat(0, 2).real() - mat(2, 0).real()) * 0.5 * coeff;
  mom_field[3] = (mat(0, 2).imag() + mat(2, 0).imag()) * 0.5 * coeff;

  mom_field[4] = (mat(1, 2).real() - mat(2, 1).real()) * 0.5 * coeff;
  mom_field[5] = (mat(1, 2).imag() + mat(2, 1).imag()) * 0.5 * coeff;

  const real temp = (mat(0, 0).imag() + mat(1, 1).imag() + mat(2, 2).imag()) * 0.3333333333333333333;
  mom_field[6] = (mat(0, 0).imag() - temp) * coeff;
  mom_field[7] = (mat(1, 1).imag() - temp) * coeff;
  mom_field[8] = (mat(2, 2).imag() - temp) * coeff;
  mom_field[9] = 0.0;
}
