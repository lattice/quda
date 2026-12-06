#pragma once

#include <array>

#include <gauge_field.h>

#include "host_utils.h"

// taken from include/index_helper.cuh

/**
 * @brief Compute the 4-d spatial index from the checkerboarded 1-d index at parity parity
 *
 * @param[out] x Computed spatial index
 * @param[in] cb_index 1-d checkerboarded index
 * @param[in] X Full lattice dimensions
 * @param[in] X0h Half of x-dim lattice dimension
 * @param[in] parity Site parity
 * @return Full linear lattice index
 */
template <typename Coord, typename I, typename J>
inline int getCoordsCB(Coord &x, int cb_index, const I &X, J X0h, int parity)
{
  // x[3] = cb_index/(X[2]*X[1]*X[0]/2);
  // x[2] = (cb_index/(X[1]*X[0]/2)) % X[2];
  // x[1] = (cb_index/(X[0]/2)) % X[1];
  // x[0] = 2*(cb_index%(X[0]/2)) + ((x[3]+x[2]+x[1]+parity)&1);

  int za = (cb_index / X0h);
  int zb = (za / X[1]);
  x[1] = (za - zb * X[1]);
  x[3] = (zb / X[2]);
  x[2] = (zb - x[3] * X[2]);
  int x1odd = (x[1] + x[2] + x[3] + parity) & 1;
  int x_idx = 2 * cb_index + x1odd;
  x[0] = (x_idx - za * X[0]);
  return x_idx;
}

/**
 * @brief Compute the 4-d spatial index from the checkerboarded 1-d index
 *        at parity parity.  Wrapper around getCoordsCB.
 *
 * @param[out] x Computed spatial index
 * @param[in] cb_index 1-d checkerboarded index
 * @param[in] X Full lattice dimensions
 * @param[in] parity Site parity
 * @return Full linear lattice index
 */
template <typename Coord, typename I> inline int getCoords(Coord &x, int cb_index, const I &X, int parity)
{
  return getCoordsCB(x, cb_index, X, X[0] >> 1, parity);
}

/**
 * @brief Map a checkerboard index on a lattice to the checkerboard index of the same site on the
 *        lattice extended by R in each direction
 *
 * @param[in] cb_index Checkerboard index on the non-extended lattice
 * @param[in] X Non-extended lattice dimensions
 * @param[in] parity Site parity
 * @param[in] R Extension radius in each dimension
 * @return Checkerboard index on the extended lattice
 */
template <typename I, typename J> inline int getIndexExtended(int cb_index, const I &X, int parity, const J &R)
{
  int x[4];
  getCoords(x, cb_index, X, parity);
  int ex[4];
  for (int d = 0; d < 4; d++) ex[d] = X[d] + 2 * R[d];
  return ((((x[3] + R[3]) * ex[2] + (x[2] + R[2])) * ex[1] + (x[1] + R[1])) * ex[0] + (x[0] + R[0])) >> 1;
}

/**
 * @brief Calculate the full index from the checkerboard index and a parity
 *
 * @param i The checkerboard index of the current site
 * @param oddBit The parity of the input index (0 for even, 1 for odd)
 * @return The full index of the current site
 */
int fullLatticeIndex(int i, int oddBit);

/**
 * @brief Calculate the full index from the checkerboard index and a parity relative
 *        to a specified local volume
 *
 * @param dim Local volume
 * @param i The checkerboard index of the current site
 * @param oddBit The parity of the input index (0 for even, 1 for odd)
 * @return The full index of the current site
 */
int fullLatticeIndex(int dim[4], int index, int oddBit);

/**
 * @brief Calculate the full 5-d index from the checkerboard index and a parity
 *
 * @param i The 5-d checkerboard index of the current site
 * @param oddBit The parity of the input index (0 for even, 1 for odd)
 * @return The full index of the current site
 */
int fullLatticeIndex_5d(int i, int oddBit);

/**
 * @brief Calculate the full 4-d preconditioned index from the checkerboard index and a parity
 *
 * @param i The 4-d checkerboard index of the current site
 * @param oddBit The 4-d parity of the input index (0 for even, 1 for odd)
 * @return The full index of the current site
 */
int fullLatticeIndex_5d_4dpc(int i, int oddBit);

/**
 * @brief Calculate the checkerboard neighbor index from a checkerboard index and parity
 *
 * @param i The checkerboard index of the current site
 * @param oddBit The parity of the input index (0 for even, 1 for odd)
 * @param dx4 The displacement in the t direction
 * @param dx3 The displacement in the z direction
 * @param dx2 The displacement in the y direction
 * @param dx1 The displacement in the x direction
 * @return The checkerboard index of the neighbor site
 */
int neighborIndex(int i, int oddBit, int dx4, int dx3, int dx2, int dx1);

/**
 * @brief Calculate the checkerboard neighbor index from a checkerboard index and parity
 *        relative to a specified local volume
 *
 * @param dim Local volume
 * @param i The checkerboard index of the current site
 * @param oddBit The parity of the input index (0 for even, 1 for odd)
 * @param dx Coordinate displacement
 * @return The checkerboard index of the neighbor site
 */
int neighborIndex(int dim[4], int index, int oddBit, int dx[4]);

/**
 * @brief Calculate the full neighbor index from a full index
 *
 * @param i The full-lattice index of the current site
 * @param dx4 The displacement in the t direction
 * @param dx3 The displacement in the z direction
 * @param dx2 The displacement in the y direction
 * @param dx1 The displacement in the x direction
 * @return The full lattice index of the neighbor site
 */
int neighborIndexFullLattice(int i, int dx4, int dx3, int dx2, int dx1);

/**
 * @brief Calculate the full neighbor index from a full index and parity
 *        relative to a specified local volume
 *
 * @param dim Local volume
 * @param i The full-lattice index of the current site
 * @param dx Coordinate displacement
 * @return The full lattice index of the neighbor site
 */
int neighborIndexFullLattice(int dim[4], int index, int dx[4]);

/**
 * @brief Calculate the checkerboard neighbor index from a checkerboard index and parity
 *        relative to a specified local volume for a 5-d field
 *
 * @tparam type Domain wall preconditioning type (4 or 5 dimensions)
 * @param i The checkerboard index of the current site
 * @param oddBit The parity of the input index (0 for even, 1 for odd)
 * @param dxs The displacement in the 5th direction
 * @param dx4 The displacement in the t direction
 * @param dx3 The displacement in the z direction
 * @param dx2 The displacement in the y direction
 * @param dx1 The displacement in the x direction
 * @return The checkerboard index of the neighbor site
 */
template <QudaPCType type> int neighborIndex_5d(int i, int oddBit, int dxs, int dx4, int dx3, int dx2, int dx1)
{
  int ret;
  // fullLatticeIndex was modified for fullLatticeIndex_4d.  It is in util_quda.cpp.
  // This code bit may not properly perform 5dPC.
  int X = type == QUDA_5D_PC ? fullLatticeIndex_5d(i, oddBit) : fullLatticeIndex_5d_4dpc(i, oddBit);
  // Checked that this matches code in dslash_core_ante.h.
  int xs = X / (Z[3] * Z[2] * Z[1] * Z[0]);
  int x4 = (X / (Z[2] * Z[1] * Z[0])) % Z[3];
  int x3 = (X / (Z[1] * Z[0])) % Z[2];
  int x2 = (X / Z[0]) % Z[1];
  int x1 = X % Z[0];
  int ghost_x4 = x4 + dx4;

  // Displace and project back into domain 0,...,Ls-1.
  // Note that we add Ls to avoid the negative problem
  // of the C % operator.
  xs = (xs + dxs + Ls) % Ls;
  // Etc.
  x4 = (x4 + dx4 + Z[3]) % Z[3];
  x3 = (x3 + dx3 + Z[2]) % Z[2];
  x2 = (x2 + dx2 + Z[1]) % Z[1];
  x1 = (x1 + dx1 + Z[0]) % Z[0];

  if ((ghost_x4 >= 0 && ghost_x4) < Z[3] || !quda::comm_dim_partitioned(3)) {
    ret = (xs * Z[3] * Z[2] * Z[1] * Z[0] + x4 * Z[2] * Z[1] * Z[0] + x3 * Z[1] * Z[0] + x2 * Z[0] + x1) >> 1;
  } else {
    ret = (xs * Z[2] * Z[1] * Z[0] + x3 * Z[1] * Z[0] + x2 * Z[0] + x1) >> 1;
  }

  return ret;
}

/**
 * @brief Extension radius, in every dimension, of the host gauge fields indexed by Locator, LoadStore and the host
 * references built on them: 2 in multi-GPU builds and 0 in single-GPU builds, where neighbors wrap periodically
 * instead. In multi-GPU builds Locator hard-codes this radius as the "+ 4" in its extended dimensions, and LoadStore
 * uses the global Vh_ex, which setDims always computes for dimensions extended by 4, so this must stay 2 for them.
 */
constexpr int host_ref_r = is_multi_gpu() ? 2 : 0;

/**
 * @brief host_ref_r in each of the four dimensions.
 */
constexpr std::array<int, 4> host_ref_R = {host_ref_r, host_ref_r, host_ref_r, host_ref_r};

/**
 * @brief Check that a host gauge field is extended by host_ref_r in every dimension.
 *
 * @param[in] field Host gauge field to check.
 * @param[in] name Name of the field for the error message.
 */
inline void checkHostRefRadius(const quda::GaugeField &field, const char *name)
{
  for (int d = 0; d < 4; d++) {
    if (field.R()[d] != host_ref_R[d])
      errorQuda("%s has extension radius %d in dimension %d, but this reference requires %d", name, field.R()[d], d,
                host_ref_R[d]);
  }
}

/**
 * @brief Return the local, non-extended lattice dimensions of an extended field.
 *
 * @param[in] field Extended gauge field
 * @return Local lattice dimensions, X() - 2 R() in each dimension
 */
inline std::array<int, 4> localDims(const quda::GaugeField &field)
{
  std::array<int, 4> dim;
  for (int d = 0; d < 4; d++) dim[d] = field.X()[d] - 2 * field.R()[d];
  return dim;
}

/**
 * @brief Parity sign of a site: result is 1 for even sites (N = 0) and -1 for odd sites (N = 1).
 *
 * @tparam N Site parity.
 */
template <int N> struct Sign {
  static const int result = 1;
};

template <> struct Sign<1> {
  static const int result = -1;
};

/**
 * @brief Full-lattice indexing and nearest-neighbor lookup for the sites of one parity of a host lattice.
 *
 * In multi-GPU builds the indices are those of the lattice extended by host_ref_r = 2 in every dimension, hence the
 * hard-coded "+ 4" (2 * host_ref_r) added to each local dimension, and getNeighborFromFullIndex reports through err
 * when a neighbor would lie outside the extended lattice. In single-GPU builds the lattice is not extended, neighbors
 * wrap periodically, and err is always 0.
 *
 * @tparam oddBit Parity of the sites, 0 for even and 1 for odd.
 */
template <int oddBit> struct Locator {
private:
  int local_dim[4];
  int volume;
  int half_index;
  int full_index;
  int full_coord[4];
  void getCoordsFromHalfIndex(int half_index, int coord[4]);
  void getCoordsFromFullIndex(int full_index, int coord[4]);
  void cache(int half_lattice_index); // caches the half-lattice index, full-lattice index,
                                      // and full-lattice coordinates

public:
  Locator(const int dim[4]);
  int getFullFromHalfIndex(int half_lattice_index);
  int getNeighborFromFullIndex(int full_lattice_index, int dir, int *err = NULL);
};

template <int oddBit> Locator<oddBit>::Locator(const int dim[4]) : half_index(-1), full_index(-1)
{
  volume = 1;
  for (int dir = 0; dir < 4; ++dir) {
    local_dim[dir] = dim[dir];
    volume *= local_dim[dir];
  }
}

// Store the half_lattice index, works out and stores the full lattice index
// and the coordinates.
template <int oddBit> void Locator<oddBit>::getCoordsFromHalfIndex(int half_lattice_index, int coord[4])
{
  int E1 = local_dim[0] + (is_multi_gpu() ? 4 : 0);
  int E2 = local_dim[1] + (is_multi_gpu() ? 4 : 0);
  int E3 = local_dim[2] + (is_multi_gpu() ? 4 : 0);
  // int E4 = local_dim[3] + (is_multi_gpu() ? 4 : 0);
  int E1h = E1 / 2;

  int z1 = half_lattice_index / E1h;
  int x1h = half_lattice_index - z1 * E1h;
  int z2 = z1 / E2;
  coord[1] = z1 - z2 * E2;
  coord[3] = z2 / E3;
  coord[2] = z2 - coord[3] * E3;
  int x1odd = (coord[1] + coord[2] + coord[3] + oddBit) & 1;
  coord[0] = 2 * x1h + x1odd;
}

template <int oddBit> void Locator<oddBit>::getCoordsFromFullIndex(int full_lattice_index, int coord[4])
{
  int D1 = local_dim[0] + (is_multi_gpu() ? 4 : 0);
  int D2 = local_dim[1] + (is_multi_gpu() ? 4 : 0);
  int D3 = local_dim[2] + (is_multi_gpu() ? 4 : 0);
  // int D4 = local_dim[3] + (is_multi_gpu() ? 4 : 0);
  // int D1h = D1 / 2;

  int z1 = full_lattice_index / D1;
  coord[0] = full_lattice_index - z1 * D1;
  int z2 = z1 / D2;
  coord[1] = z1 - z2 * D2;
  coord[3] = z2 / D3;
  coord[2] = z2 - coord[3] * D3;
}

template <int oddBit> void Locator<oddBit>::cache(int half_lattice_index)
{
  half_index = half_lattice_index;
  getCoordsFromHalfIndex(half_lattice_index, full_coord);
  int x1odd = (full_coord[1] + full_coord[2] + full_coord[3] + oddBit) & 1;
  full_index = 2 * half_lattice_index + x1odd;
}

template <int oddBit> int Locator<oddBit>::getFullFromHalfIndex(int half_lattice_index)
{
  if (half_index != half_lattice_index) cache(half_lattice_index);
  return full_index;
}

// From full index return the neighbouring full index
template <int oddBit> int Locator<oddBit>::getNeighborFromFullIndex(int full_lattice_index, int dir, int *err)
{
  if (err) *err = 0;

  int coord[4];
  int neighbor_index = 0;
  getCoordsFromFullIndex(full_lattice_index, coord);
  if constexpr (is_multi_gpu()) {
    int E1 = local_dim[0] + 4;
    int E2 = local_dim[1] + 4;
    int E3 = local_dim[2] + 4;
    int E4 = local_dim[3] + 4;
    switch (dir) {
    case 0: //+X
      neighbor_index = full_lattice_index + 1;
      if (err && (coord[0] == E1 - 1)) *err = 1;
      break;
    case 1: //+Y
      neighbor_index = full_lattice_index + E1;
      if (err && (coord[1] == E2 - 1)) *err = 1;
      break;
    case 2: //+Z
      neighbor_index = full_lattice_index + E2 * E1;
      if (err && (coord[2] == E3 - 1)) *err = 1;
      break;
    case 3: //+T
      neighbor_index = full_lattice_index + E3 * E2 * E1;
      if (err && (coord[3] == E4 - 1)) *err = 1;
      break;
    case 7: //-X
      neighbor_index = full_lattice_index - 1;
      if (err && (coord[0] == 0)) *err = 1;
      break;
    case 6: //-Y
      neighbor_index = full_lattice_index - E1;
      if (err && (coord[1] == 0)) *err = 1;
      break;
    case 5: //-Z
      neighbor_index = full_lattice_index - E2 * E1;
      if (err && (coord[2] == 0)) *err = 1;
      break;
    case 4: //-T
      neighbor_index = full_lattice_index - E3 * E2 * E1;
      if (err && (coord[3] == 0)) *err = 1;
      break;
    default: errorQuda("Neighbor index could not be determined"); break;
    } // switch(dir)
  } else {
    switch (dir) {
    case 0:
      neighbor_index = (coord[0] == local_dim[0] - 1) ? full_lattice_index + 1 - local_dim[0] : full_lattice_index + 1;
      break;
    case 1:
      neighbor_index = (coord[1] == local_dim[1] - 1) ? full_lattice_index + local_dim[0] * (1 - local_dim[1]) :
                                                        full_lattice_index + local_dim[0];
      break;
    case 2:
      neighbor_index = (coord[2] == local_dim[2] - 1) ?
        full_lattice_index + local_dim[0] * local_dim[1] * (1 - local_dim[2]) :
        full_lattice_index + local_dim[0] * local_dim[1];
      break;
    case 3:
      neighbor_index = (coord[3] == local_dim[3] - 1) ?
        full_lattice_index + local_dim[0] * local_dim[1] * local_dim[2] * (1 - local_dim[3]) :
        full_lattice_index + local_dim[0] * local_dim[1] * local_dim[2];
      break;
    case 7: neighbor_index = (coord[0] == 0) ? full_lattice_index - 1 + local_dim[0] : full_lattice_index - 1; break;
    case 6:
      neighbor_index
        = (coord[1] == 0) ? full_lattice_index - local_dim[0] * (1 - local_dim[1]) : full_lattice_index - local_dim[0];
      break;
    case 5:
      neighbor_index = (coord[2] == 0) ? full_lattice_index - local_dim[0] * local_dim[1] * (1 - local_dim[2]) :
                                         full_lattice_index - local_dim[0] * local_dim[1];
      break;
    case 4:
      neighbor_index = (coord[3] == 0) ?
        full_lattice_index - local_dim[0] * local_dim[1] * local_dim[2] * (1 - local_dim[3]) :
        full_lattice_index - local_dim[0] * local_dim[1] * local_dim[2];
      break;
    default: errorQuda("Neighbor index could not be determined"); break;
    } // switch(dir)
    if (err) *err = 0;
  }
  return neighbor_index;
}
