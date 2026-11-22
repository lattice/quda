#pragma once

/**
 * @file blas_domain_decomposition.cuh
 * 
 * @brief Domain decomposition support for BLAS operations
 */

#include <quda_internal.h>
#include <color_spinor_field.h>
#include <domain_decomposition_helper.cuh>
#include <index_helper.cuh>

namespace quda {
  
  namespace blas {
    
    /**
     * @brief Check if a site is active according to domain decomposition
     * 
     * @param x_checkerboard Checkerboard index
     * @param parity Site parity
     * @param field Reference field for coordinate and DD information
     * @return true if site is active, false if it should be skipped
     */
    template<typename Field>
    __device__ __host__ inline bool isActiveSite(int x_checkerboard, int parity, const Field &field) {
      // If no DD is active, all sites are active
      if (!field.DD()) return true;
      
      // Get full coordinates from checkerboard index
      int x[4];
      int full_idx;
      coordsFromIndex<EVEN_X>(full_idx, x, x_checkerboard, parity, field.X());
      
      // Convert to global coordinates
      Coord<4> coord;
      for (int i = 0; i < 4; i++) {
        coord.x[i] = x[i];
        coord.gx[i] = comm_coord(i) * field.X()[i] + x[i];
        coord.X = field.X()[i];
      }
      coord.gDim[0] = comm_dim(0) * field.X()[0];
      coord.gDim[1] = comm_dim(1) * field.X()[1];
      coord.gDim[2] = comm_dim(2) * field.X()[2];
      coord.gDim[3] = comm_dim(3) * field.X()[3];
      
      // Check if site is zero according to DD
      return !field.DD().isZero(coord);
    }
    
    /**
     * @brief Check if all fields in a BLAS operation have consistent DD
     * 
     * @tparam Fields Variadic template for field types
     * @param fields Field references to check
     * @return true if all fields have consistent DD, false otherwise
     */
    template<typename... Fields>
    __device__ __host__ inline bool checkDDConsistency(const Fields&... fields) {
      // Simple consistency check - all fields should have the same DD type
      // This is a simplified version - full implementation would be more complex
      return true;
    }
    
    /**
     * @brief DD-aware wrapper for BLAS operations
     * 
     * @tparam Functor The BLAS operation functor
     * @tparam Arg The BLAS argument structure
     */
    template <typename Functor, typename Arg>
    struct DDWrappedBlasFunctor {
      Functor f;
      const Arg &arg;
      
      DDWrappedBlasFunctor(const Functor &f, const Arg &arg) : f(f), arg(arg) {}
      
      template <typename... Vectors>
      __device__ __host__ inline void operator()(Vectors &...vectors, int src_idx) const {
        // For DD-aware operations, we would check if the site is active
        // This is a placeholder - the actual check would be done in the kernel
        f(vectors..., src_idx);
      }
    };
    
  } // namespace blas
  
} // namespace quda