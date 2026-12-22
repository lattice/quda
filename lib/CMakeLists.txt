# cmake-format: off

# this allows simplified running of clang-tidy
if(${CMAKE_BUILD_TYPE} STREQUAL "DEVEL")
  set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

# build up git version add -debug to GITVERSION if we build with debug options enabled
string(REGEX MATCH [Dd][Ee][Bb][Uu][Gg] DEBUG_BUILD ${CMAKE_BUILD_TYPE})
if(DEBUG_BUILD)
  if(GITVERSION)
    set(GITVERSION ${GITVERSION}-debug)
  else()
    set(GITVERSION debug)
  endif()
endif()

set (QUDA_OBJS
  # cmake-format: sortable
  solve.cpp monitor.cpp dirac_coarse.cpp dslash_coarse.cpp
  coarse_op.cpp coarsecoarse_op.cpp
  coarse_op_preconditioned.cpp staggered_coarse_op.cpp
  eig_iram.cpp eig_trlm.cpp eig_block_trlm.cpp
  eig_trlm_3d.cpp blas_3d.cu
  vector_io.cpp eigensolve_quda.cpp quda_arpack_interface.cpp
  multigrid.cpp transfer.cpp block_orthogonalize.cpp
  prolongator.cpp restrictor.cpp staggered_prolong_restrict.cu
  gauge_phase.cu timer.cpp
  solver.cpp inv_bicgstab_quda.cpp inv_cg_quda.cpp inv_bicgstabl_quda.cpp
  inv_multi_cg_quda.cpp inv_eigcg_quda.cpp gauge_ape.cpp
  gauge_shift.cu
  gauge_stout.cpp gauge_hyp.cpp gauge_wilson_flow.cpp gauge_plaq.cu gauge_plaqrect.cu
  gauge_laplace.cpp gauge_observable.cpp
  inv_cgnr.cpp inv_cgne.cpp
  inv_cg3_quda.cpp inv_ca_gcr.cpp inv_ca_cg.cpp
  inv_gcr_quda.cpp inv_mr_quda.cpp inv_sd_quda.cpp
  inv_pcg_quda.cpp inv_mre.cpp interface_quda.cpp resident_gauge_state.cpp util_quda.cpp
  color_spinor_field.cpp color_spinor_util.cpp color_spinor_project_domain_decomp.cu
  field_cache.cpp
  gauge_covdev.cpp dirac.cpp
  clover_field.cpp lattice_field.cpp gauge_field.cpp
  evec_project.cu
  extract_gauge_ghost.cu
  gauge_norm.cu gauge_update_quda.cu
  max_clover.cu dirac_clover.cpp dirac_wilson.cpp dirac_staggered.cpp
  dirac_staggered_kd.cpp dirac_clover_hasenbusch_twist.cpp
  dirac_improved_staggered.cpp dirac_improved_staggered_kd.cpp dirac_domain_wall.cpp
  dirac_domain_wall_4d.cpp dirac_mobius.cpp dirac_twisted_clover.cpp
  dirac_twisted_mass.cpp 
  llfat.cpp staggered_two_link.cpp gauge_force.cu gauge_loop_trace.cu gauge_polyakov_loop.cu
  gauge_random.cu gauge_noise.cu
  gauge_field_strength_tensor.cu clover_quda.cu 
  dslash_gamma_helper.cu dslash_clover_helper.cu
  dslash_wilson.cpp
  dslash_staggered.cpp dslash_improved_staggered.cpp
  dslash_wilson_distance.cpp
  dslash_wilson_clover.cpp dslash_wilson_clover_distance.cpp
  dslash_wilson_clover_preconditioned.cpp
  dslash_wilson_clover_preconditioned_distance.cpp
  dslash_twisted_mass.cpp dslash_twisted_mass_preconditioned.cpp
  dslash_ndeg_twisted_mass.cpp dslash_ndeg_twisted_mass_preconditioned.cpp
  dslash_twisted_clover.cpp dslash_twisted_clover_preconditioned.cpp
  dslash_ndeg_twisted_clover.cpp dslash_ndeg_twisted_clover_preconditioned.cpp
  dslash_wilson_clover_hasenbusch_twist.cpp
  dslash_wilson_clover_hasenbusch_twist_preconditioned.cpp
  dslash_domain_wall_4d.cpp  dslash_domain_wall_5d.cpp
  dslash_domain_wall_4d_m5inv.cpp
  dslash_domain_wall_4d_m5pre.cpp
  dslash_domain_wall_4d_m5pre_m5inv.cpp
  dslash_domain_wall_4d_m5inv_m5pre.cpp
  dslash_domain_wall_4d_m5inv_m5inv.cpp
  dslash_domain_wall_4d_m5mob.cpp
  dslash_domain_wall_4d_m5pre_m5mob.cpp
  laplace.cpp
  staggered_kd_build_xinv.cu staggered_kd_reorder_xinv.cu staggered_kd_apply_xinv.cu
  madwf_transfer.cu madwf_tensor.cu
  blas_quda.cpp
  blas_quda_double.cu blas_quda_single.cu blas_quda_half.cu blas_quda_quarter.cu
  multi_blas_quda.cpp
  multi_blas_quda_double.cu multi_blas_quda_single.cu multi_blas_quda_half.cu multi_blas_quda_quarter.cu
  reduce_quda.cpp
  reduce_quda_double.cu reduce_quda_single.cu reduce_quda_half.cu reduce_quda_quarter.cu
  multi_reduce_quda.cpp
  multi_reduce_quda_double.cu multi_reduce_quda_single.cu multi_reduce_quda_half.cu multi_reduce_quda_quarter.cu
  reduce_helper.cu
  contract.cu exact_current.cpp spin_taste.cu comm_common.cpp communicator_stack.cpp
  clover_force.cpp
  clover_deriv_quda.cu clover_invert.cu copy_gauge_extended.cpp
  extract_gauge_ghost_extended.cu copy_color_spinor.cpp
  spin_duplicate.cu
  spinor_noise.cu spinor_dilute.cu spinor_reweight.cu
  copy_gauge.cpp copy_gauge_offset.cpp copy_clover.cu
  copy_color_spinor_offset.cpp copy_clover_offset.cu
  staggered_oprod.cu clover_trace_quda.cu
  hisq_paths_force.cpp hisq_force.cpp hisq_links.cpp
  unitarize_force_quda.cu unitarize_links_quda.cu milc_interface.cpp milc_interface_internal.cpp
  tune.cpp
  device_vector.cu
  inv_gmresdr_quda.cpp
  pgauge_exchange.cu pgauge_init.cu pgauge_heatbath.cu random.cu
  gauge_fix_fft.cu gauge_fix_ovr.cu pgauge_det_trace.cu clover_outer_product.cu
  clover_sigma_outer_product.cu momentum.cu gauge_qcharge.cu
  deflation.cpp checksum.cu transform_reduce.cu
  dslash5_mobius_eofa.cu
  madwf_ml.cpp quda_ptr.cpp
  instantiate.cpp version.cpp
  block_transpose.cu )
# cmake-format: on

# only add the OpenQCD interface file if we're compiling with it enabled
if(QUDA_INTERFACE_OPENQCD)
  list(APPEND QUDA_OBJS openqcd_interface.cpp)
endif()

# current workaround for nvshmem
set(QUDA_DSLASH_OBJS 
  dslash_quda.cu color_spinor_pack.cu
  dslash5_domain_wall.cu
  dslash_pack2.cu covariant_derivative.cu staggered_quark_smearing.cu)

# Function to check if a specific bit is set
function(check_bit number bit)
  # Perform bitwise AND with (1 << bit) to check if the bit is set
  math(EXPR result "${number} & (1 << ${bit})")
  set(BIT_CHECK "${result}" PARENT_SCOPE)
endfunction()

function(quda_parse_block_ortho_pair pair)
  string(REPLACE ":" ";" parts "${pair}")
  list(GET parts 0 QUDA_BLOCK_ORTHO_VFLOAT)
  list(GET parts 1 QUDA_BLOCK_ORTHO_BFLOAT)
  list(GET parts 2 QUDA_BLOCK_ORTHO_TAG)
  list(GET parts 3 QUDA_BLOCK_ORTHO_GUARD)
  if(QUDA_BLOCK_ORTHO_GUARD STREQUAL "GPU_MULTIGRID_DOUBLE")
    set(QUDA_BLOCK_ORTHO_FILE_BEGIN "#ifdef GPU_MULTIGRID_DOUBLE" PARENT_SCOPE)
    set(QUDA_BLOCK_ORTHO_FILE_END "#endif" PARENT_SCOPE)
  else()
    set(QUDA_BLOCK_ORTHO_FILE_BEGIN "" PARENT_SCOPE)
    set(QUDA_BLOCK_ORTHO_FILE_END "" PARENT_SCOPE)
  endif()
  set(QUDA_BLOCK_ORTHO_VFLOAT "${QUDA_BLOCK_ORTHO_VFLOAT}" PARENT_SCOPE)
  set(QUDA_BLOCK_ORTHO_BFLOAT "${QUDA_BLOCK_ORTHO_BFLOAT}" PARENT_SCOPE)
  set(QUDA_BLOCK_ORTHO_TAG "${QUDA_BLOCK_ORTHO_TAG}" PARENT_SCOPE)
endfunction()

function(quda_parse_dslash_coarse_triple triple)
  string(REPLACE ":" ";" parts "${triple}")
  list(GET parts 0 QUDA_COARSE_FLOAT)
  list(GET parts 1 QUDA_COARSE_YFLOAT)
  list(GET parts 2 QUDA_COARSE_GHOSTFLOAT)
  list(GET parts 3 QUDA_COARSE_TRIPLE_TAG)
  list(GET parts 4 QUDA_COARSE_TRIPLE_GUARD)
  if(QUDA_COARSE_TRIPLE_GUARD STREQUAL "GPU_MULTIGRID_DOUBLE")
    set(QUDA_COARSE_FILE_BEGIN "#ifdef GPU_MULTIGRID_DOUBLE" PARENT_SCOPE)
    set(QUDA_COARSE_FILE_END "#endif" PARENT_SCOPE)
  else()
    set(QUDA_COARSE_FILE_BEGIN "" PARENT_SCOPE)
    set(QUDA_COARSE_FILE_END "" PARENT_SCOPE)
  endif()
  set(QUDA_COARSE_FLOAT "${QUDA_COARSE_FLOAT}" PARENT_SCOPE)
  set(QUDA_COARSE_YFLOAT "${QUDA_COARSE_YFLOAT}" PARENT_SCOPE)
  set(QUDA_COARSE_GHOSTFLOAT "${QUDA_COARSE_GHOSTFLOAT}" PARENT_SCOPE)
  set(QUDA_COARSE_TRIPLE_TAG "${QUDA_COARSE_TRIPLE_TAG}" PARENT_SCOPE)
endfunction()

set(QUDA_DSLASH_FILENAME_LIST "") 
if(QUDA_DIRAC_CLOVER_HASENBUSCH)
  list(APPEND QUDA_DSLASH_FILENAME_LIST "dslash_wilson_clover_hasenbusch_twist")
  list(APPEND QUDA_DSLASH_FILENAME_LIST "dslash_wilson_clover_hasenbusch_twist_preconditioned_no_clovinv")
  list(APPEND QUDA_DSLASH_FILENAME_LIST "dslash_wilson_clover_hasenbusch_twist_preconditioned_clovinv")
endif()
if(QUDA_DIRAC_TWISTED_CLOVER OR QUDA_DIRAC_CLOVER_HASENBUSCH)
  list(APPEND QUDA_DSLASH_FILENAME_LIST "dslash_twisted_clover")
  list(APPEND QUDA_DSLASH_FILENAME_LIST "dslash_twisted_clover_preconditioned")
  list(APPEND QUDA_DSLASH_FILENAME_LIST "dslash_ndeg_twisted_clover")
  list(APPEND QUDA_DSLASH_FILENAME_LIST "dslash_ndeg_twisted_clover_preconditioned")
endif()
if(QUDA_DIRAC_CLOVER OR QUDA_DIRAC_TWISTED_CLOVER OR QUDA_DIRAC_CLOVER_HASENBUSCH)
  list(APPEND QUDA_DSLASH_FILENAME_LIST "dslash_wilson_clover")
  list(APPEND QUDA_DSLASH_FILENAME_LIST "dslash_wilson_clover_preconditioned")
  if(QUDA_DIRAC_DISTANCE_PRECONDITIONING)
    list(APPEND QUDA_DSLASH_FILENAME_LIST "dslash_wilson_clover_distance")
    list(APPEND QUDA_DSLASH_FILENAME_LIST "dslash_wilson_clover_preconditioned_distance")
  endif()
endif()
if(QUDA_DIRAC_TWISTED_MASS OR QUDA_DIRAC_TWISTED_CLOVER)
  list(APPEND QUDA_DSLASH_FILENAME_LIST "dslash_twisted_mass")
  list(APPEND QUDA_DSLASH_FILENAME_LIST "dslash_twisted_mass_preconditioned")
  list(APPEND QUDA_DSLASH_FILENAME_LIST "dslash_ndeg_twisted_mass")
  list(APPEND QUDA_DSLASH_FILENAME_LIST "dslash_ndeg_twisted_mass_preconditioned")
endif()
if(QUDA_DIRAC_WILSON OR QUDA_DIRAC_CLOVER OR QUDA_DIRAC_TWISTED_MASS)
  list(APPEND QUDA_DSLASH_FILENAME_LIST "dslash_wilson")
  if(QUDA_DIRAC_DISTANCE_PRECONDITIONING)
    list(APPEND QUDA_DSLASH_FILENAME_LIST "dslash_wilson_distance")
  endif()
endif()
if(QUDA_DIRAC_STAGGERED)
  list(APPEND QUDA_DSLASH_FILENAME_LIST "dslash_staggered")
  list(APPEND QUDA_DSLASH_FILENAME_LIST "dslash_improved_staggered")
endif()
if(QUDA_DIRAC_DOMAIN_WALL OR QUDA_DIRAC_TWISTED_CLOVER OR QUDA_DIRAC_CLOVER_HASENBUSCH)
  list(APPEND QUDA_DSLASH_FILENAME_LIST "dslash_domain_wall_4d")
endif()
if(QUDA_DIRAC_DOMAIN_WALL)
  list(APPEND QUDA_DSLASH_FILENAME_LIST "dslash_domain_wall_5d")
endif()
if(QUDA_DIRAC_LAPLACE)
  list(APPEND QUDA_DSLASH_FILENAME_LIST "laplace")
endif()

set(QUDA_DSLASH_PREC_LIST "")
set(QUDA_DSLASH_NCOLOR_LIST "3")
set(QUDA_DSLASH_DDARG_LIST "DDNo")
set(QUDA_DSLASH_RECONI_LIST "")
set(QUDA_DSLASH_RECON_LIST "")
set(QUDA_DSLASH5_TYPE_LIST "")

if(QUDA_DIRAC_DOMAIN_WALL)
  list(APPEND QUDA_DSLASH5_TYPE_LIST "DSLASH5_MOBIUS_PRE")
  list(APPEND QUDA_DSLASH5_TYPE_LIST "DSLASH5_MOBIUS")
  list(APPEND QUDA_DSLASH5_TYPE_LIST "M5_INV_MOBIUS")
  list(APPEND QUDA_DSLASH5_TYPE_LIST "M5_INV_MOBIUS_M5_PRE")
  list(APPEND QUDA_DSLASH5_TYPE_LIST "M5_PRE_MOBIUS_M5_INV")
  list(APPEND QUDA_DSLASH5_TYPE_LIST "M5_INV_MOBIUS_M5_INV_DAG")
  list(APPEND QUDA_DSLASH5_TYPE_LIST "DSLASH5_MOBIUS_PRE_M5_MOB")
endif()

check_bit(${QUDA_PRECISION} 0)
if(BIT_CHECK)
  list(APPEND QUDA_DSLASH_PREC_LIST "QUARTER")
endif()

check_bit(${QUDA_PRECISION} 1)
if(BIT_CHECK)
  list(APPEND QUDA_DSLASH_PREC_LIST "HALF")
endif()

check_bit(${QUDA_PRECISION} 2)
if(BIT_CHECK)
  list(APPEND QUDA_DSLASH_PREC_LIST "SINGLE")
endif()

check_bit(${QUDA_PRECISION} 3)
if(BIT_CHECK)
  list(APPEND QUDA_DSLASH_PREC_LIST "DOUBLE")
endif()

check_bit(${QUDA_RECONSTRUCT} 0)
if(BIT_CHECK)
  list(APPEND QUDA_DSLASH_RECONI_LIST "2")
  list(APPEND QUDA_DSLASH_RECON_LIST "9or8")
endif()

check_bit(${QUDA_RECONSTRUCT} 1)
if(BIT_CHECK)
  list(APPEND QUDA_DSLASH_RECONI_LIST "1")
  list(APPEND QUDA_DSLASH_RECON_LIST "13or12")
endif()

check_bit(${QUDA_RECONSTRUCT} 2)
if(BIT_CHECK)
  list(APPEND QUDA_DSLASH_RECONI_LIST "0")
  list(APPEND QUDA_DSLASH_RECON_LIST "18")
endif()

check_bit(${QUDA_DOMAIN_DECOMPOSITION} 0)
if(BIT_CHECK)
  list(APPEND QUDA_DSLASH_DDARG_LIST "DDRedBlack")
endif()

message(STATUS "QUDA_DSLASH_FILENAME_LIST=${QUDA_DSLASH_FILENAME_LIST}")
message(STATUS "QUDA_DSLASH_PREC_LIST=${QUDA_DSLASH_PREC_LIST}")
message(STATUS "QUDA_DSLASH_NCOLOR_LIST=${QUDA_DSLASH_NCOLOR_LIST}")
message(STATUS "QUDA_DSLASH_DDARG_LIST=${QUDA_DSLASH_DDARG_LIST}")
message(STATUS "QUDA_DSLASH_RECONI_LIST=${QUDA_DSLASH_RECONI_LIST}")
message(STATUS "QUDA_DSLASH5_TYPE_LIST=${QUDA_DSLASH5_TYPE_LIST}")

foreach(QUDA_DSLASH_PREC ${QUDA_DSLASH_PREC_LIST})
  string(TOLOWER "${QUDA_DSLASH_PREC}" QUDA_DSLASH_PREC_LOWER)
  foreach(QUDA_DSLASH_NCOLOR ${QUDA_DSLASH_NCOLOR_LIST})
    foreach(QUDA_DSLASH_DDARG ${QUDA_DSLASH_DDARG_LIST})
      string(TOLOWER "${QUDA_DSLASH_DDARG}" QUDA_DSLASH_DDARG_LOWER)
      foreach(QUDA_DSLASH_RECONI QUDA_DSLASH_RECON IN ZIP_LISTS QUDA_DSLASH_RECONI_LIST QUDA_DSLASH_RECON_LIST)
        set(DSLASH_SPECS "${QUDA_DSLASH_PREC_LOWER}_ncolor${QUDA_DSLASH_NCOLOR}_${QUDA_DSLASH_DDARG_LOWER}_recon${QUDA_DSLASH_RECON}")
        foreach(QUDA_DSLASH_FILENAME ${QUDA_DSLASH_FILENAME_LIST})
          set(TMP_FILENAME "${QUDA_DSLASH_FILENAME}_${DSLASH_SPECS}.cu")
          configure_file(${QUDA_DSLASH_FILENAME}.in.cu ${TMP_FILENAME} @ONLY)
          list(PREPEND QUDA_DSLASH_OBJS ${TMP_FILENAME})
        endforeach()
        foreach(QUDA_DSLASH5_TYPE ${QUDA_DSLASH5_TYPE_LIST})
          string(TOLOWER "${QUDA_DSLASH5_TYPE}" QUDA_DSLASH5_TYPE_LOWER)
          set(TMP_FILENAME "dslash_domain_wall_4d_${QUDA_DSLASH5_TYPE_LOWER}_${DSLASH_SPECS}.cu")
          configure_file(dslash_domain_wall_4d_fused_m5.in.cu ${TMP_FILENAME} @ONLY)
          list(PREPEND QUDA_DSLASH_OBJS ${TMP_FILENAME})
        endforeach()
      endforeach()
    endforeach()
  endforeach()
endforeach()

if(QUDA_NVSHMEM)
  list(APPEND QUDA_DSLASH_OBJS dslash_constant_arg.cu)
endif()

if(NOT QUDA_NVSHMEM)
  list(APPEND QUDA_OBJS ${QUDA_DSLASH_OBJS})
endif()

set(QUDA_HISQ_PATH_FORCE_OBJS "")
if(QUDA_DIRAC_STAGGERED)
  set(QUDA_HISQ_PATH_FORCE_PREC_LIST "")
  check_bit(${QUDA_PRECISION} 2)
  if(BIT_CHECK)
    list(APPEND QUDA_HISQ_PATH_FORCE_PREC_LIST "SINGLE")
  endif()
  check_bit(${QUDA_PRECISION} 3)
  if(BIT_CHECK)
    list(APPEND QUDA_HISQ_PATH_FORCE_PREC_LIST "DOUBLE")
  endif()

  foreach(QUDA_HISQ_PATH_FORCE_PREC ${QUDA_HISQ_PATH_FORCE_PREC_LIST})
    string(TOLOWER "${QUDA_HISQ_PATH_FORCE_PREC}" QUDA_HISQ_PATH_FORCE_PREC_LOWER)
    # Filename uses packed layout: 18 (full), 13 (12 reals + stored phase),
    # 12 (recon 13 + on-the-fly MILC phases). Field Reconstruct() is still 18 or 13.
    check_bit(${QUDA_RECONSTRUCT} 1)
    if(BIT_CHECK)
      set(QUDA_HISQ_PATH_FORCE_RECON "13")
      set(QUDA_HISQ_PATH_FORCE_PHASE "NO")
      set(TMP_FILENAME "hisq_path_force_${QUDA_HISQ_PATH_FORCE_PREC_LOWER}_reconstruct13.cu")
      configure_file(hisq_path_force.in.cu ${TMP_FILENAME} @ONLY)
      list(APPEND QUDA_HISQ_PATH_FORCE_OBJS ${TMP_FILENAME})
      set(QUDA_HISQ_PATH_FORCE_PHASE "MILC")
      set(TMP_FILENAME "hisq_path_force_${QUDA_HISQ_PATH_FORCE_PREC_LOWER}_reconstruct12.cu")
      configure_file(hisq_path_force.in.cu ${TMP_FILENAME} @ONLY)
      list(APPEND QUDA_HISQ_PATH_FORCE_OBJS ${TMP_FILENAME})
    endif()
    check_bit(${QUDA_RECONSTRUCT} 2)
    if(BIT_CHECK)
      set(QUDA_HISQ_PATH_FORCE_RECON "NO")
      set(QUDA_HISQ_PATH_FORCE_PHASE "NO")
      set(TMP_FILENAME "hisq_path_force_${QUDA_HISQ_PATH_FORCE_PREC_LOWER}_reconstruct18.cu")
      configure_file(hisq_path_force.in.cu ${TMP_FILENAME} @ONLY)
      list(APPEND QUDA_HISQ_PATH_FORCE_OBJS ${TMP_FILENAME})
    endif()
  endforeach()
  list(APPEND QUDA_OBJS ${QUDA_HISQ_PATH_FORCE_OBJS})
endif()

# Generate double/single × reconstruct 12/18 TUs from ${stem}.in.cu
# Templates substitute @QUDA_GAUGE_PREC@ and @QUDA_GAUGE_RECON@.
# Optional extra argument NONE skips reconstruct-12 (ReconstructNone kernels).
function(quda_generate_recon_no12_tuts stem)
  set(recon_none OFF)
  if(ARGC GREATER 1 AND "${ARGV1}" STREQUAL "NONE")
    set(recon_none ON)
  endif()

  set(prec_list "")
  check_bit(${QUDA_PRECISION} 2)
  if(BIT_CHECK)
    list(APPEND prec_list "SINGLE")
  endif()
  check_bit(${QUDA_PRECISION} 3)
  if(BIT_CHECK)
    list(APPEND prec_list "DOUBLE")
  endif()

  foreach(QUDA_GAUGE_PREC ${prec_list})
    string(TOLOWER "${QUDA_GAUGE_PREC}" prec_lower)
    if(NOT recon_none)
      check_bit(${QUDA_RECONSTRUCT} 1)
      if(BIT_CHECK)
        set(QUDA_GAUGE_RECON "12")
        set(TMP_FILENAME "${stem}_${prec_lower}_reconstruct12.cu")
        configure_file(${stem}.in.cu ${TMP_FILENAME} @ONLY)
        list(APPEND QUDA_OBJS ${TMP_FILENAME})
      endif()
    endif()
    check_bit(${QUDA_RECONSTRUCT} 2)
    if(BIT_CHECK)
      set(QUDA_GAUGE_RECON "NO")
      set(TMP_FILENAME "${stem}_${prec_lower}_reconstruct18.cu")
      configure_file(${stem}.in.cu ${TMP_FILENAME} @ONLY)
      list(APPEND QUDA_OBJS ${TMP_FILENAME})
    endif()
  endforeach()
  set(QUDA_OBJS ${QUDA_OBJS} PARENT_SCOPE)
endfunction()

quda_generate_recon_no12_tuts(gauge_wilson_flow)
quda_generate_recon_no12_tuts(gauge_ape)
quda_generate_recon_no12_tuts(gauge_stout)
quda_generate_recon_no12_tuts(gauge_hyp)
quda_generate_recon_no12_tuts(llfat)

# The HISQ link build also reads a reconstruct-13 W (which stores its phase) directly
check_bit(${QUDA_RECONSTRUCT} 1)
if(BIT_CHECK)
  foreach(QUDA_GAUGE_PREC SINGLE DOUBLE)
    if(QUDA_GAUGE_PREC STREQUAL "SINGLE")
      check_bit(${QUDA_PRECISION} 2)
    else()
      check_bit(${QUDA_PRECISION} 3)
    endif()
    if(BIT_CHECK)
      string(TOLOWER "${QUDA_GAUGE_PREC}" prec_lower)
      set(QUDA_GAUGE_RECON "13")
      set(TMP_FILENAME "llfat_${prec_lower}_reconstruct13.cu")
      configure_file(llfat.in.cu ${TMP_FILENAME} @ONLY)
      list(APPEND QUDA_OBJS ${TMP_FILENAME})
    endif()
  endforeach()
endif()
quda_generate_recon_no12_tuts(staggered_two_link NONE)

set(QUDA_COPY_GAUGE_PREC_LIST "DOUBLE")
check_bit(${QUDA_PRECISION} 2)
if(BIT_CHECK)
  list(APPEND QUDA_COPY_GAUGE_PREC_LIST "SINGLE")
endif()
check_bit(${QUDA_PRECISION} 1)
if(BIT_CHECK)
  list(APPEND QUDA_COPY_GAUGE_PREC_LIST "HALF")
endif()
check_bit(${QUDA_PRECISION} 0)
if(BIT_CHECK)
  list(APPEND QUDA_COPY_GAUGE_PREC_LIST "QUARTER")
endif()

set(QUDA_COPY_GAUGE_OBJS "")
foreach(QUDA_COPY_GAUGE_PREC_IN ${QUDA_COPY_GAUGE_PREC_LIST})
  string(TOLOWER "${QUDA_COPY_GAUGE_PREC_IN}" QUDA_COPY_GAUGE_PREC_IN_LOWER)
  foreach(QUDA_COPY_GAUGE_PREC_OUT ${QUDA_COPY_GAUGE_PREC_LIST})
    string(TOLOWER "${QUDA_COPY_GAUGE_PREC_OUT}" QUDA_COPY_GAUGE_PREC_OUT_LOWER)
    set(TMP_FILENAME "copy_gauge_${QUDA_COPY_GAUGE_PREC_IN_LOWER}_${QUDA_COPY_GAUGE_PREC_OUT_LOWER}.cu")
    configure_file(copy_gauge.in.cu ${TMP_FILENAME} @ONLY)
    list(APPEND QUDA_COPY_GAUGE_OBJS ${TMP_FILENAME})
    set(TMP_FILENAME "copy_gauge_extended_${QUDA_COPY_GAUGE_PREC_IN_LOWER}_${QUDA_COPY_GAUGE_PREC_OUT_LOWER}.cu")
    configure_file(copy_gauge_extended.in.cu ${TMP_FILENAME} @ONLY)
    list(APPEND QUDA_COPY_GAUGE_OBJS ${TMP_FILENAME})
    set(TMP_FILENAME "copy_color_spinor_${QUDA_COPY_GAUGE_PREC_IN_LOWER}_${QUDA_COPY_GAUGE_PREC_OUT_LOWER}.cu")
    configure_file(copy_color_spinor.in.cu ${TMP_FILENAME} @ONLY)
    list(APPEND QUDA_COPY_GAUGE_OBJS ${TMP_FILENAME})
  endforeach()
endforeach()
foreach(QUDA_COPY_GAUGE_PREC ${QUDA_COPY_GAUGE_PREC_LIST})
  string(TOLOWER "${QUDA_COPY_GAUGE_PREC}" QUDA_COPY_GAUGE_PREC_LOWER)
  set(TMP_FILENAME "copy_gauge_offset_${QUDA_COPY_GAUGE_PREC_LOWER}.cu")
  configure_file(copy_gauge_offset.in.cu ${TMP_FILENAME} @ONLY)
  list(APPEND QUDA_COPY_GAUGE_OBJS ${TMP_FILENAME})
  set(TMP_FILENAME "copy_color_spinor_offset_${QUDA_COPY_GAUGE_PREC_LOWER}.cu")
  configure_file(copy_color_spinor_offset.in.cu ${TMP_FILENAME} @ONLY)
  list(APPEND QUDA_COPY_GAUGE_OBJS ${TMP_FILENAME})
endforeach()
list(APPEND QUDA_OBJS ${QUDA_COPY_GAUGE_OBJS})

set(QUDA_COPY_GAUGE_MG_PREC_LIST ${QUDA_COPY_GAUGE_PREC_LIST})
list(REMOVE_ITEM QUDA_COPY_GAUGE_MG_PREC_LIST "QUARTER")

# split source into cu and cpp files
foreach(item ${QUDA_OBJS})
  string(REGEX MATCH ".+\\.cu$" item_match ${item})
  if(item_match)
    list(APPEND QUDA_CU_OBJS ${item})
  endif(item_match)
endforeach(item ${QUDA_OBJS})

list(REMOVE_ITEM QUDA_OBJS ${QUDA_CU_OBJS})

set(QUDA_MDW_FUSED_LS_LIST "4,8,12,16,20" CACHE STRING "The list of Ls that get compiled")
mark_as_advanced(QUDA_MDW_FUSED_LS_LIST)

message(STATUS "QUDA_mdw_fused_Ls=${QUDA_MDW_FUSED_LS_LIST}")
configure_file(dslash_mdw_fused.in.hpp dslash_mdw_fused.hpp @ONLY)

set(QUDA_MDW_FUSED_ALLOWED_LS_LIST 4 8 12 16 20)
if(QUDA_DIRAC_DOMAIN_WALL)
  string(REPLACE "," ";" QUDA_MDW_FUSED_LS_LIST_SEMICOLON "${QUDA_MDW_FUSED_LS_LIST}")
  foreach(QUDA_MDW_FUSED_LS ${QUDA_MDW_FUSED_LS_LIST_SEMICOLON})
    if(NOT ${QUDA_MDW_FUSED_LS} IN_LIST QUDA_MDW_FUSED_ALLOWED_LS_LIST)
      string(REPLACE ";" "," QUDA_MDW_FUSED_ALLOWED_LS_LIST_COMMA "${QUDA_MDW_FUSED_ALLOWED_LS_LIST}")
      message(FATAL_ERROR "'${QUDA_MDW_FUSED_LS}' is not a valid Ls: allowed ones are '${QUDA_MDW_FUSED_ALLOWED_LS_LIST_COMMA}'")
    endif()
    configure_file(dslash_mdw_fused.in.cu "dslash_mdw_fused_ls${QUDA_MDW_FUSED_LS}.cu" @ONLY)
    list(PREPEND QUDA_CU_OBJS "dslash_mdw_fused_ls${QUDA_MDW_FUSED_LS}.cu")
  endforeach()
endif()


set(QUDA_MULTIGRID_NVEC_LIST "6,24,32" CACHE STRING "The list of null space vector sizes that get compiled")
set(QUDA_MULTIGRID_NC_NVEC_LIST "3,${QUDA_MULTIGRID_NVEC_LIST}")
mark_as_advanced(QUDA_MULTIGRID_NVEC_LIST)

set(QUDA_MULTIGRID_MRHS_LIST "16" CACHE STRING "The list of multi-rhs sizes that get compiled")
mark_as_advanced(QUDA_MULTIGRID_MRHS_LIST)

option(QUDA_MULTIGRID_SETUP_USE_SMMA ON)
mark_as_advanced(QUDA_MULTIGRID_SETUP_USE_SMMA)

message(STATUS "QUDA_MULTIGRID_NVEC_LIST=${QUDA_MULTIGRID_NVEC_LIST}")
message(STATUS "QUDA_MULTIGRID_MRHS_LIST=${QUDA_MULTIGRID_MRHS_LIST}")
configure_file(dslash_coarse.in.cpp dslash_coarse.cpp @ONLY)
configure_file(coarse_op.in.cpp coarse_op.cpp @ONLY)
configure_file(coarsecoarse_op.in.cpp coarsecoarse_op.cpp @ONLY)
configure_file(coarse_op_preconditioned.in.cpp coarse_op_preconditioned.cpp @ONLY)
configure_file(staggered_coarse_op.in.cpp staggered_coarse_op.cpp @ONLY)
configure_file(prolongator.in.cpp prolongator.cpp @ONLY)
configure_file(restrictor.in.cpp restrictor.cpp @ONLY)
configure_file(block_orthogonalize.in.cpp block_orthogonalize.cpp @ONLY)
configure_file(copy_gauge.in.cpp copy_gauge.cpp @ONLY)
configure_file(extract_gauge_ghost.in.cu extract_gauge_ghost.cu @ONLY)
configure_file(gauge_noise.in.cu gauge_noise.cu @ONLY)
configure_file(gauge_norm.in.cu gauge_norm.cu @ONLY)
configure_file(spinor_noise.in.cu spinor_noise.cu @ONLY)
configure_file(spinor_dilute.in.cu spinor_dilute.cu @ONLY)
configure_file(spin_duplicate.in.cu spin_duplicate.cu @ONLY)
configure_file(copy_color_spinor_mg.in.hpp copy_color_spinor_mg.hpp @ONLY)
configure_file(color_spinor_pack.in.cu color_spinor_pack.cu @ONLY)
configure_file(color_spinor_util.in.cpp color_spinor_util.cpp @ONLY)
configure_file(dslash_coarse_mma.in.hpp dslash_coarse_mma.hpp @ONLY)
configure_file(block_transpose.in.cu block_transpose.cu @ONLY)
configure_file(multigrid.in.hpp multigrid.hpp @ONLY)

if(QUDA_MULTIGRID)
  string(REPLACE "," ";" QUDA_MULTIGRID_NVEC_LIST_SEMICOLON "${QUDA_MULTIGRID_NVEC_LIST}")
  string(REPLACE "," ";" QUDA_MULTIGRID_MRHS_LIST_SEMICOLON "${QUDA_MULTIGRID_MRHS_LIST}")
  # Keep the historical MG color-spinor pair set: double only mixes with
  # double/single; half/quarter mix with single/half/quarter.
  set(QUDA_COPY_COLOR_SPINOR_MG_PAIRS
    DOUBLE_DOUBLE
    SINGLE_DOUBLE
    DOUBLE_SINGLE
    SINGLE_SINGLE
    HALF_SINGLE
    QUARTER_SINGLE
    SINGLE_HALF
    HALF_HALF
    QUARTER_HALF
    SINGLE_QUARTER
    HALF_QUARTER
    QUARTER_QUARTER)
  foreach(QUDA_COPY_COLOR_SPINOR_MG_PAIR ${QUDA_COPY_COLOR_SPINOR_MG_PAIRS})
    string(REPLACE "_" ";" QUDA_COPY_COLOR_SPINOR_MG_PAIR_LIST ${QUDA_COPY_COLOR_SPINOR_MG_PAIR})
    list(GET QUDA_COPY_COLOR_SPINOR_MG_PAIR_LIST 0 QUDA_COPY_GAUGE_PREC_IN)
    list(GET QUDA_COPY_COLOR_SPINOR_MG_PAIR_LIST 1 QUDA_COPY_GAUGE_PREC_OUT)
    if(QUDA_COPY_GAUGE_PREC_IN IN_LIST QUDA_COPY_GAUGE_PREC_LIST AND QUDA_COPY_GAUGE_PREC_OUT IN_LIST QUDA_COPY_GAUGE_PREC_LIST)
      string(TOLOWER "${QUDA_COPY_GAUGE_PREC_IN}" QUDA_COPY_GAUGE_PREC_IN_LOWER)
      string(TOLOWER "${QUDA_COPY_GAUGE_PREC_OUT}" QUDA_COPY_GAUGE_PREC_OUT_LOWER)
      set(TMP_FILENAME "copy_color_spinor_mg_${QUDA_COPY_GAUGE_PREC_IN_LOWER}_${QUDA_COPY_GAUGE_PREC_OUT_LOWER}.cu")
      configure_file(copy_color_spinor_mg.in.cu ${TMP_FILENAME} @ONLY)
      list(PREPEND QUDA_CU_OBJS ${TMP_FILENAME})
    endif()
  endforeach()
  foreach(QUDA_MULTIGRID_MRHS ${QUDA_MULTIGRID_MRHS_LIST_SEMICOLON})
    math(EXPR MOD "${QUDA_MULTIGRID_MRHS} % 8")
    if(NOT (${QUDA_MULTIGRID_MRHS} GREATER_EQUAL "8" AND ${QUDA_MULTIGRID_MRHS} LESS_EQUAL "64" AND ${MOD} EQUAL "0"))
      message(FATAL_ERROR "${QUDA_MULTIGRID_MRHS} is not a valid value for QUDA_MULTIGRID_MRHS_LIST")
    endif()
  endforeach()
  foreach(QUDA_MULTIGRID_NVEC ${QUDA_MULTIGRID_NVEC_LIST_SEMICOLON})
    foreach(QUDA_COPY_GAUGE_PREC_IN ${QUDA_COPY_GAUGE_MG_PREC_LIST})
      string(TOLOWER "${QUDA_COPY_GAUGE_PREC_IN}" QUDA_COPY_GAUGE_PREC_IN_LOWER)
      foreach(QUDA_COPY_GAUGE_PREC_OUT ${QUDA_COPY_GAUGE_MG_PREC_LIST})
        string(TOLOWER "${QUDA_COPY_GAUGE_PREC_OUT}" QUDA_COPY_GAUGE_PREC_OUT_LOWER)
        set(TMP_FILENAME "copy_gauge_mg_${QUDA_MULTIGRID_NVEC}_${QUDA_COPY_GAUGE_PREC_IN_LOWER}_${QUDA_COPY_GAUGE_PREC_OUT_LOWER}.cu")
        configure_file(copy_gauge_mg.in.cu ${TMP_FILENAME} @ONLY)
        list(PREPEND QUDA_CU_OBJS ${TMP_FILENAME})
      endforeach()
    endforeach()
    configure_file(extract_gauge_ghost_mg.in.cu "extract_gauge_ghost_mg_${QUDA_MULTIGRID_NVEC}.cu" @ONLY)
    list(PREPEND QUDA_CU_OBJS "extract_gauge_ghost_mg_${QUDA_MULTIGRID_NVEC}.cu")

    configure_file(coarse_op.in.cu "coarse_op_${QUDA_MULTIGRID_NVEC}.cu" @ONLY)
    configure_file(staggered_coarse_op.in.cu "staggered_coarse_op_${QUDA_MULTIGRID_NVEC}.cu" @ONLY)
    list(PREPEND QUDA_CU_OBJS "coarse_op_${QUDA_MULTIGRID_NVEC}.cu")
    list(PREPEND QUDA_CU_OBJS "staggered_coarse_op_${QUDA_MULTIGRID_NVEC}.cu")

    configure_file(coarse_op_preconditioned.in.cu "coarse_op_preconditioned_${QUDA_MULTIGRID_NVEC}.cu" @ONLY)
    list(PREPEND QUDA_CU_OBJS "coarse_op_preconditioned_${QUDA_MULTIGRID_NVEC}.cu")

    foreach(QUDA_MULTIGRID_NVEC2 ${QUDA_MULTIGRID_NVEC_LIST_SEMICOLON})
      if(${QUDA_MULTIGRID_NVEC2} GREATER_EQUAL ${QUDA_MULTIGRID_NVEC})
         configure_file(coarsecoarse_op.in.cu "coarsecoarse_op_${QUDA_MULTIGRID_NVEC}_${QUDA_MULTIGRID_NVEC2}.cu" @ONLY)
         configure_file(coarsecoarse_op_mma.in.cu "coarsecoarse_op_mma_${QUDA_MULTIGRID_NVEC}_${QUDA_MULTIGRID_NVEC2}.cu" @ONLY)
         list(PREPEND QUDA_CU_OBJS "coarsecoarse_op_${QUDA_MULTIGRID_NVEC}_${QUDA_MULTIGRID_NVEC2}.cu")
         list(PREPEND QUDA_CU_OBJS "coarsecoarse_op_mma_${QUDA_MULTIGRID_NVEC}_${QUDA_MULTIGRID_NVEC2}.cu")
      endif()
    endforeach()

  endforeach()

  set(QUDA_BLOCK_ORTHO_PAIRS "double:double:double_double:GPU_MULTIGRID_DOUBLE" "float:float:single_single:1")
  check_bit(${QUDA_PRECISION} 1)
  if(BIT_CHECK)
    list(APPEND QUDA_BLOCK_ORTHO_PAIRS "short:short:half_half:1")
    check_bit(${QUDA_PRECISION} 2)
    if(BIT_CHECK)
      list(APPEND QUDA_BLOCK_ORTHO_PAIRS "short:float:half_single:1")
    endif()
  endif()

  string(REPLACE "," ";" QUDA_MULTIGRID_NC_NVEC_LIST_SEMICOLON "${QUDA_MULTIGRID_NC_NVEC_LIST}")
  foreach(QUDA_MULTIGRID_NC_NVEC ${QUDA_MULTIGRID_NC_NVEC_LIST_SEMICOLON})
    foreach(QUDA_MULTIGRID_NVEC2 ${QUDA_MULTIGRID_NVEC_LIST_SEMICOLON})
      if(${QUDA_MULTIGRID_NVEC2} GREATER_EQUAL ${QUDA_MULTIGRID_NC_NVEC})
         configure_file(prolongator.in.cu "prolongator_${QUDA_MULTIGRID_NC_NVEC}_${QUDA_MULTIGRID_NVEC2}.cu" @ONLY)
         configure_file(restrictor.in.cu "restrictor_${QUDA_MULTIGRID_NC_NVEC}_${QUDA_MULTIGRID_NVEC2}.cu" @ONLY)
         list(PREPEND QUDA_CU_OBJS "prolongator_${QUDA_MULTIGRID_NC_NVEC}_${QUDA_MULTIGRID_NVEC2}.cu")
         list(PREPEND QUDA_CU_OBJS "restrictor_${QUDA_MULTIGRID_NC_NVEC}_${QUDA_MULTIGRID_NVEC2}.cu")
         foreach(QUDA_BLOCK_ORTHO_PAIR ${QUDA_BLOCK_ORTHO_PAIRS})
           quda_parse_block_ortho_pair(${QUDA_BLOCK_ORTHO_PAIR})
           configure_file(block_orthogonalize.in.cu
                          "block_orthogonalize_${QUDA_MULTIGRID_NC_NVEC}_${QUDA_MULTIGRID_NVEC2}_${QUDA_BLOCK_ORTHO_TAG}.cu" @ONLY)
           list(PREPEND QUDA_CU_OBJS
                "block_orthogonalize_${QUDA_MULTIGRID_NC_NVEC}_${QUDA_MULTIGRID_NVEC2}_${QUDA_BLOCK_ORTHO_TAG}.cu")
         endforeach()
         foreach(QUDA_MULTIGRID_MRHS ${QUDA_MULTIGRID_MRHS_LIST_SEMICOLON})
           list(PREPEND QUDA_CU_OBJS "prolongator_mma_${QUDA_MULTIGRID_NC_NVEC}_${QUDA_MULTIGRID_NVEC2}_nvec${QUDA_MULTIGRID_MRHS}.cu")
           configure_file(prolongator_mma.in.cu "prolongator_mma_${QUDA_MULTIGRID_NC_NVEC}_${QUDA_MULTIGRID_NVEC2}_nvec${QUDA_MULTIGRID_MRHS}.cu" @ONLY)
           list(PREPEND QUDA_CU_OBJS "restrictor_mma_${QUDA_MULTIGRID_NC_NVEC}_${QUDA_MULTIGRID_NVEC2}_nvec${QUDA_MULTIGRID_MRHS}.cu")
           configure_file(restrictor_mma.in.cu "restrictor_mma_${QUDA_MULTIGRID_NC_NVEC}_${QUDA_MULTIGRID_NVEC2}_nvec${QUDA_MULTIGRID_MRHS}.cu" @ONLY)
         endforeach()
      endif()
    endforeach()
  endforeach()

  # add dslash_coarse last to the list so it is compiled first
  set(QUDA_DSLASH_COARSE_TRIPLES
      "double:double:double:double_double_double:GPU_MULTIGRID_DOUBLE"
      "float:float:float:single_single_single:1")
  check_bit(${QUDA_PRECISION} 1)
  if(BIT_CHECK)
    list(APPEND QUDA_DSLASH_COARSE_TRIPLES "float:short:short:single_half_half:1")
    check_bit(${QUDA_PRECISION} 0)
    if(BIT_CHECK)
      list(APPEND QUDA_DSLASH_COARSE_TRIPLES "float:short:int8_t:single_half_quarter:1")
    endif()
  endif()
  foreach(QUDA_MULTIGRID_NVEC ${QUDA_MULTIGRID_NVEC_LIST_SEMICOLON})
    foreach(QUDA_DSLASH_COARSE_TRIPLE ${QUDA_DSLASH_COARSE_TRIPLES})
      quda_parse_dslash_coarse_triple(${QUDA_DSLASH_COARSE_TRIPLE})
      set(QUDA_MULTIGRID_DAGGER "false")
      configure_file(dslash_coarse.in.cu "dslash_coarse_${QUDA_MULTIGRID_NVEC}_${QUDA_COARSE_TRIPLE_TAG}.cu" @ONLY)
      set(QUDA_MULTIGRID_DAGGER "true")
      configure_file(dslash_coarse.in.cu "dslash_coarse_dagger_${QUDA_MULTIGRID_NVEC}_${QUDA_COARSE_TRIPLE_TAG}.cu" @ONLY)
      list(PREPEND QUDA_CU_OBJS "dslash_coarse_${QUDA_MULTIGRID_NVEC}_${QUDA_COARSE_TRIPLE_TAG}.cu")
      list(PREPEND QUDA_CU_OBJS "dslash_coarse_dagger_${QUDA_MULTIGRID_NVEC}_${QUDA_COARSE_TRIPLE_TAG}.cu")
    endforeach()
  endforeach()

endif()

if(BUILD_FORTRAN_INTERFACE)
  list(APPEND QUDA_OBJS quda_fortran.F90)

  # set_source_files_properties(quda_fortran.F90 PROPERTIES OBJECT_OUTPUTS ${CMAKE_CURRENT_BINARY_DIR}/quda_fortran.mod)
endif()

# QUDA_CU_OBJS should contain all cuda files now QUDA_OBJS all c, cpp, fortran sources
# if we have a git version make version.cpp depend on git head so that it is rebuild if the git sha changed
if(${CMAKE_BUILD_TYPE} STREQUAL "DEVEL")
  if(GITVERSION)
    find_path(
      QUDA_GITDIR NAME HEAD
      PATHS ${CMAKE_SOURCE_DIR}/.git/logs
      NO_DEFAULT_PATH)
    include(AddFileDependencies)
    if(QUDA_GITDIR)
      add_file_dependencies(version.cpp ${QUDA_GITDIR}/HEAD)
    endif()
  endif()
  mark_as_advanced(QUDA_GITDIR)
endif()

set(_quda_scalar_help "set the host scalar coefficient type (double, doubledouble, float128)")
set(QUDA_SCALAR_TYPE
    double
    CACHE STRING "${_quda_scalar_help}")
set_property(CACHE QUDA_SCALAR_TYPE PROPERTY STRINGS double doubledouble float128)
set_property(CACHE QUDA_SCALAR_TYPE PROPERTY HELPSTRING "${_quda_scalar_help}")

# Canonical name is float128. Keep accepting the compiler spellings.
if(QUDA_SCALAR_TYPE STREQUAL "__float128" OR QUDA_SCALAR_TYPE STREQUAL "_Float128")
  set(QUDA_SCALAR_TYPE float128 CACHE STRING "${_quda_scalar_help}" FORCE)
endif()

if(QUDA_SCALAR_TYPE STREQUAL "float128")
  set(QUDA_USE_QUAD_SCALAR 1)
  set(QUDA_USE_QUAD_SCALAR 1 PARENT_SCOPE)
elseif(QUDA_SCALAR_TYPE STREQUAL "doubledouble")
  set(QUDA_SCALAR_IS_DOUBLEDOUBLE 1)
endif()

if(QUDA_USE_QUAD_SCALAR)
  include(CheckCXXSourceCompiles)
  check_cxx_source_compiles(
    "typedef __float128 q; int main() { return q(0) == q(0); }"
    QUDA_COMPILER_HAS_GNU_FLOAT128)
  check_cxx_source_compiles(
    "typedef _Float128 q; int main() { return q(0) == q(0); }"
    QUDA_COMPILER_HAS_IEC_FLOAT128)
  if(NOT QUDA_COMPILER_HAS_GNU_FLOAT128 AND NOT QUDA_COMPILER_HAS_IEC_FLOAT128)
    message(FATAL_ERROR "QUDA_SCALAR_TYPE=float128 requires __float128 or _Float128")
  endif()
endif()

# generate a cmake object library for all cpp files first
add_library(quda_cpp OBJECT ${QUDA_OBJS})

if(QUDA_USE_QUAD_SCALAR AND QUDA_COMPILER_HAS_GNU_FLOAT128)
  target_link_libraries(quda_cpp PUBLIC quadmath)
endif()

# add comms and QIO
target_sources(
  quda_cpp
  PRIVATE
    $<IF:$<BOOL:${QUDA_MPI}>,communicator_mpi.cpp,$<IF:$<BOOL:${QUDA_QMP}>,communicator_qmp.cpp,communicator_single.cpp>>
)

target_sources(quda_cpp PRIVATE $<$<BOOL:${QUDA_QIO}>:qio_field.cpp layout_hyper.cpp>)

if(QUDA_BUILD_SHAREDLIB)
  set_target_properties(quda_cpp PROPERTIES POSITION_INDEPENDENT_CODE TRUE)
  add_library(quda SHARED)
else()
  add_library(quda STATIC)
endif()
add_library(QUDA::quda ALIAS quda)

# add target specific files
if(${QUDA_TARGET_TYPE} STREQUAL "CUDA")
  include(targets/cuda/target_cuda.cmake)
endif()
if(${QUDA_TARGET_TYPE} STREQUAL "HIP")
  include(targets/hip/target_hip.cmake)
endif()
if(${QUDA_TARGET_TYPE} STREQUAL "SYCL")
  include(targets/sycl/target_sycl.cmake)
endif()

# Select CCCL FPMP implementations. These cache variables share the QUDA_FPMP_ prefix
# so they appear together in ccmake. They are independent: float-float does not require
# double-double FPMP, and vice versa. This comes after the target file so the
# float-float defaults can follow the GPU architecture's FP64 rate, and the
# double-double default can follow whether double-double is a compute type.
macro(quda_fpmp_set_accuracy prefix)
  string(TOLOWER "${${prefix}_ACCURACY}" ${prefix}_ACCURACY)
  if(NOT ${prefix}_ACCURACY MATCHES "^(low|mid|high)$")
    message(FATAL_ERROR "Invalid ${prefix}_ACCURACY='${${prefix}_ACCURACY}'. Allowed: low, mid, high.")
  endif()
  string(TOUPPER "${${prefix}_ACCURACY}" _quda_fpmp_acc_upper)
  set(${prefix}_ACCURACY_${_quda_fpmp_acc_upper} 1)
  unset(_quda_fpmp_acc_upper)
endmacro()

if(NOT DEFINED QUDA_FPMP_DOUBLEDOUBLE_DEFAULT)
  set(QUDA_FPMP_DOUBLEDOUBLE_DEFAULT OFF)
endif()
if(NOT DEFINED QUDA_FPMP_DOUBLEDOUBLE_ACCURACY_DEFAULT)
  # Double-double is a reduction type today, so default to the renormalized pair.
  set(QUDA_FPMP_DOUBLEDOUBLE_ACCURACY_DEFAULT mid)
endif()
if(NOT DEFINED QUDA_FPMP_FLOATFLOAT_DEFAULT)
  set(QUDA_FPMP_FLOATFLOAT_DEFAULT OFF)
endif()
if(NOT DEFINED QUDA_FPMP_FLOATFLOAT_ACCURACY_DEFAULT)
  set(QUDA_FPMP_FLOATFLOAT_ACCURACY_DEFAULT high)
endif()
if(NOT DEFINED QUDA_REDUCTION_TYPE_DEFAULT)
  set(QUDA_REDUCTION_TYPE_DEFAULT double)
endif()

option(QUDA_FPMP_DOUBLEDOUBLE
       "use CCCL experimental FPMP for double-double in CUDA builds"
       ${QUDA_FPMP_DOUBLEDOUBLE_DEFAULT})
set(QUDA_FPMP_DOUBLEDOUBLE_ACCURACY
    ${QUDA_FPMP_DOUBLEDOUBLE_ACCURACY_DEFAULT}
    CACHE STRING "set CCCL double-double arithmetic accuracy (low, mid, high)")
set_property(CACHE QUDA_FPMP_DOUBLEDOUBLE_ACCURACY PROPERTY STRINGS low mid high)
quda_fpmp_set_accuracy(QUDA_FPMP_DOUBLEDOUBLE)

option(QUDA_FPMP_FLOATFLOAT
       "use CCCL FPMP float-float for QUDA_DOUBLE_PRECISION register arithmetic"
       ${QUDA_FPMP_FLOATFLOAT_DEFAULT})
set(QUDA_FPMP_FLOATFLOAT_ACCURACY
    ${QUDA_FPMP_FLOATFLOAT_ACCURACY_DEFAULT}
    CACHE STRING "set CCCL float-float arithmetic accuracy (low, mid, high)")
set_property(CACHE QUDA_FPMP_FLOATFLOAT_ACCURACY PROPERTY STRINGS low mid high)
quda_fpmp_set_accuracy(QUDA_FPMP_FLOATFLOAT)

if(QUDA_FPMP_DOUBLEDOUBLE AND NOT QUDA_TARGET_TYPE STREQUAL "CUDA")
  message(FATAL_ERROR "QUDA_FPMP_DOUBLEDOUBLE requires QUDA_TARGET_TYPE=CUDA")
endif()

if(QUDA_FPMP_FLOATFLOAT AND NOT QUDA_TARGET_TYPE STREQUAL "CUDA")
  message(FATAL_ERROR "QUDA_FPMP_FLOATFLOAT requires QUDA_TARGET_TYPE=CUDA")
endif()

if(QUDA_FPMP_FLOATFLOAT AND QUDA_SCALAR_TYPE STREQUAL "float128")
  message(FATAL_ERROR
          "QUDA_FPMP_FLOATFLOAT cannot be combined with QUDA_SCALAR_TYPE=float128. "
          "CCCL deletes conversions between binary128 and fp32mp2, so coefficient "
          "casts and reduction_to_real() do not compile. Leave float-float off, "
          "or use QUDA_SCALAR_TYPE=double.")
endif()

message(STATUS "QUDA_FPMP_DOUBLEDOUBLE: ${QUDA_FPMP_DOUBLEDOUBLE} (${QUDA_FPMP_DOUBLEDOUBLE_ACCURACY})")
message(STATUS "QUDA_FPMP_FLOATFLOAT: ${QUDA_FPMP_FLOATFLOAT} (${QUDA_FPMP_FLOATFLOAT_ACCURACY})")

# order variables will be set in the target file
set(VALID_ORDER_DOUBLE_VALUES "0" "2" "4")
set(VALID_ORDER_SINGLE_VALUES "0" "2" "4" "8")
set(VALID_ORDER_HALF_VALUES "0" "2" "4" "8" "16")
set(VALID_ORDER_QUARTER_VALUES "0" "2" "4" "8" "16")

if(NOT QUDA_ORDER_DOUBLE IN_LIST VALID_ORDER_DOUBLE_VALUES)
  message(FATAL_ERROR  "Invalid value for QUDA_ORDER_DOUBLE: '${QUDA_ORDER_DOUBLE}'\n"
                       "Valid values are: ${VALID_ORDER_DOUBLE_VALUES}")
endif()

if(NOT QUDA_ORDER_SINGLE IN_LIST VALID_ORDER_SINGLE_VALUES)
  message(FATAL_ERROR "Invalid value for QUDA_ORDER_SINGLE: '${QUDA_ORDER_SINGLE}'\n"
                      "Valid values are: ${VALID_ORDER_SINGLE_VALUES}")
endif()

if(NOT QUDA_ORDER_HALF IN_LIST VALID_ORDER_HALF_VALUES)
  message(FATAL_ERROR "Invalid value for QUDA_ORDER_HALF: '${QUDA_ORDER_HALF}'\n"
                      "Valid values are: ${VALID_ORDER_HALF_VALUES}")
endif()

if(NOT QUDA_ORDER_QUARTER IN_LIST VALID_ORDER_QUARTER_VALUES)
  message(FATAL_ERROR "Invalid value for QUDA_ORDER_QUARTER: '${QUDA_ORDER_QUARTER}'\n"
                      "Valid values are: ${VALID_ORDER_QUARTER_VALUES}")
endif()

set_property(CACHE QUDA_ORDER_DOUBLE PROPERTY STRINGS ${VALID_ORDER_DOUBLE_VALUES})
set_property(CACHE QUDA_ORDER_SINGLE PROPERTY STRINGS ${VALID_ORDER_SINGLE_VALUES})
set_property(CACHE QUDA_ORDER_HALF PROPERTY STRINGS ${VALID_ORDER_HALF_VALUES})
set_property(CACHE QUDA_ORDER_QUARTER PROPERTY STRINGS ${VALID_ORDER_QUARTER_VALUES})

message(STATUS "QUDA_ORDER_DOUBLE: ${QUDA_ORDER_DOUBLE}")
message(STATUS "QUDA_ORDER_SINGLE: ${QUDA_ORDER_SINGLE}")
message(STATUS "QUDA_ORDER_HALF: ${QUDA_ORDER_HALF}")
message(STATUS "QUDA_ORDER_QUARTER: ${QUDA_ORDER_QUARTER}")

mark_as_advanced(QUDA_ORDER_DOUBLE)
mark_as_advanced(QUDA_ORDER_SINGLE)
mark_as_advanced(QUDA_ORDER_HALF)
mark_as_advanced(QUDA_ORDER_QUARTER)

# set the percentage of I2F conversions that use the alternative conversion path (using FFMA)
if(NOT DEFINED QUDA_ALTERNATIVE_I_TO_F_DEFAULT)
  set(QUDA_ALTERNATIVE_I_TO_F_DEFAULT "0")
endif()
set(QUDA_ALTERNATIVE_I_TO_F
    "${QUDA_ALTERNATIVE_I_TO_F_DEFAULT}"
    CACHE STRING
        "percentage of I2F conversions to use alternative integer-to-float conversion (0, 25, 50, 75, 100); CUDA builds with sm_100+ default to 25")
set(VALID_I2F_VALUES "0" "25" "50" "75" "100")
if(NOT QUDA_ALTERNATIVE_I_TO_F IN_LIST VALID_I2F_VALUES)
    message(FATAL_ERROR "Invalid value for QUDA_ALTERNATIVE_I_TO_F: '${QUDA_ALTERNATIVE_I_TO_F}'\n"
                        "Valid values are: ${VALID_I2F_VALUES}")
endif()
set_property(CACHE QUDA_ALTERNATIVE_I_TO_F PROPERTY STRINGS ${VALID_I2F_VALUES})
message(
  STATUS
  "QUDA_ALTERNATIVE_I_TO_F is ${QUDA_ALTERNATIVE_I_TO_F}% (alternative integer-to-float conversion path)")
mark_as_advanced(QUDA_ALTERNATIVE_I_TO_F)

# Set the maximum multi-RHS per kernel if not already set by the target
if(NOT DEFINED QUDA_MAX_MULTI_RHS)
  set(QUDA_MAX_MULTI_RHS "16" CACHE STRING "maximum number of simultaneous RHS in a kernel")
  message(STATUS "Max number of rhs per kernel: ${QUDA_MAX_MULTI_RHS}")
endif()

# Disable dslash prefetching if not already set
if(NOT QUDA_DSLASH_PREFETCH_TYPE)
  set(QUDA_DSLASH_PREFETCH_TYPE "NONE" CACHE STRING "enable Dslash prefetching" FORCE)
  set(QUDA_DSLASH_PREFETCH_DISTANCE_WILSON "0" CACHE STRING "set prefetch distance for Wilson-like fermions" FORCE)
  set(QUDA_DSLASH_PREFETCH_DISTANCE_STAGGERED "0" CACHE STRING "set prefetch distance for staggered-like fermions" FORCE)
endif()

# make one library
target_sources(quda PRIVATE $<TARGET_OBJECTS:quda_cpp> $<$<TARGET_EXISTS:quda_pack>:$<TARGET_OBJECTS:quda_pack>>
                            ${QUDA_CU_OBJS})

# for a develop build reduce the size by compressing the debug information
include(CheckLinkerFlag)
check_linker_flag(CXX "-Wl,--compress-debug-sections=zlib" QUDA_LINKER_COMPRESS)
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag(-gz QUDA_COMPRESS_DEBUG)

if(NOT QUDA_BACKWARDS)
  if(${QUDA_LINKER_COMPRESS})
    target_link_options(quda PRIVATE $<$<CONFIG:DEVEL>:$<${QUDA_LINKER_COMPRESS}:-Wl,--compress-debug-sections=zlib>>)
  endif()
  if(${QUDA_COMPRESS_DEBUG})
    target_compile_options(quda_cpp PRIVATE $<$<CONFIG:DEVEL>:$<${QUDA_COMPRESS_DEBUG}:-gz>>)
    if(NOT ${CMAKE_CUDA_COMPILER} MATCHES "clang")
      target_compile_options(quda PRIVATE $<$<CONFIG:DEVEL>:$<${QUDA_COMPRESS_DEBUG}:-gz>>)
    endif()
  endif()
endif()

# set up QUDA compile options, put them before target specific options
target_compile_options(
  quda BEFORE PRIVATE $<$<COMPILE_LANGUAGE:CXX,C,Fortran>:
               $<IF:$<CONFIG:RELEASE>,-w,-Wall -Wextra>
               $<$<CONFIG:STRICT>:-Werror>
  >)

target_compile_definitions(
  quda PRIVATE $<$<CONFIG:DEVEL>:DEVEL> $<$<CONFIG:HOSTDEBUG>:HOST_DEBUG> $<$<CONFIG:DEBUG>:HOST_DEBUG>
               $<$<CONFIG:DEBUG>:DEVICE_DEBUG> $<$<CONFIG:SANITIZE>:HOST_DEBUG>)
target_include_directories(quda PRIVATE .)
target_include_directories(quda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(quda SYSTEM PRIVATE ../include/externals)

target_link_libraries(quda PRIVATE $<BUILD_INTERFACE:Eigen>)
target_include_directories(quda PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include/>
                                       $<INSTALL_INTERFACE:include/>)
# dbldbl.h includes <math_helper.h> from targets/generic; expose to dependents (tests, etc.)
target_include_directories(quda PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include/targets/generic>
                                       $<INSTALL_INTERFACE:include/targets/generic>)

target_include_directories(quda PUBLIC $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include> $<INSTALL_INTERFACE:include>)

target_include_directories(quda_cpp SYSTEM PRIVATE ../include/externals)

target_link_libraries(quda_cpp PRIVATE $<BUILD_INTERFACE:Eigen>)
target_compile_definitions(quda_cpp PRIVATE $<TARGET_PROPERTY:quda,COMPILE_DEFINITIONS>)
target_include_directories(quda_cpp PRIVATE $<TARGET_PROPERTY:quda,INCLUDE_DIRECTORIES>)
target_compile_options(quda_cpp PRIVATE $<TARGET_PROPERTY:quda,COMPILE_OPTIONS>)

add_subdirectory(targets/generic)
target_include_directories(quda PRIVATE ../include/targets/generic)
add_subdirectory(interface)

# ignore any unknown pragmas
target_compile_options(quda_cpp PUBLIC $<$<COMPILE_LANGUAGE:CXX>:
  $<$<CXX_COMPILER_ID:Clang>:-Wno-unknown-pragmas>
  $<$<CXX_COMPILER_ID:GNU>:-Wno-unknown-pragmas>
  >)

# add some definitions that cause issues with cmake 3.7 and nvcc only to cpp files
target_compile_definitions(quda_cpp PUBLIC -DQUDA_HASH="${HASH}")
if(GITVERSION)
  target_compile_definitions(quda_cpp PUBLIC -DGITVERSION="${GITVERSION}")
endif()

# some clang warnings should be warning even when turning warnings into errors
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  target_compile_options(quda_cpp PUBLIC $<$<COMPILE_LANGUAGE:CXX>: -Wno-error=unused-function>)
  # this is a hack to get colored diagnostics back when using Ninja and clang
  if(CMAKE_GENERATOR MATCHES "Ninja")
    target_compile_options(quda PUBLIC $<$<COMPILE_LANGUAGE:CXX>:-fcolor-diagnostics>)
  endif()
endif()

target_link_libraries(quda PUBLIC Threads::Threads)
if(QUDA_USE_QUAD_SCALAR AND QUDA_COMPILER_HAS_GNU_FLOAT128)
  target_link_libraries(quda PUBLIC quadmath)
endif()

if(${QUDA_BUILD_NATIVE_LAPACK} STREQUAL "ON")
  target_compile_definitions(quda PRIVATE NATIVE_LAPACK_LIB)
endif()

if(${QUDA_BUILD_NATIVE_FFT} STREQUAL "ON")
  target_compile_definitions(quda PRIVATE NATIVE_FFT_LIB)
endif()

if(QUDA_BLOCKSOLVER)
  target_compile_definitions(quda PRIVATE BLOCKSOLVER)
endif()

if(QUDA_QCD_PLUS_QED)
  target_compile_definitions(quda PUBLIC BUILD_QCD_PLUS_QED)
endif(QUDA_QCD_PLUS_QED)

if(QUDA_INTERFACE_QDP OR QUDA_INTERFACE_ALL)
  target_compile_definitions(quda PUBLIC BUILD_QDP_INTERFACE)
endif(QUDA_INTERFACE_QDP OR QUDA_INTERFACE_ALL)

if(QUDA_INTERFACE_MILC OR QUDA_INTERFACE_ALL)
  target_compile_definitions(quda PUBLIC BUILD_MILC_INTERFACE)
endif(QUDA_INTERFACE_MILC OR QUDA_INTERFACE_ALL)

if(QUDA_INTERFACE_CPS OR QUDA_INTERFACE_ALL)
  target_compile_definitions(quda PUBLIC BUILD_CPS_INTERFACE)
endif(QUDA_INTERFACE_CPS OR QUDA_INTERFACE_ALL)

if(QUDA_INTERFACE_QDPJIT OR QUDA_INTERFACE_ALL)
  target_compile_definitions(quda PUBLIC BUILD_QDPJIT_INTERFACE)
endif(QUDA_INTERFACE_QDPJIT OR QUDA_INTERFACE_ALL)

if(QUDA_INTERFACE_BQCD OR QUDA_INTERFACE_ALL)
  target_compile_definitions(quda PUBLIC BUILD_BQCD_INTERFACE)
endif(QUDA_INTERFACE_BQCD OR QUDA_INTERFACE_ALL)

if(QUDA_INTERFACE_TIFR OR QUDA_INTERFACE_ALL)
  target_compile_definitions(quda PUBLIC BUILD_TIFR_INTERFACE)
endif(QUDA_INTERFACE_TIFR OR QUDA_INTERFACE_ALL)

if(QUDA_INTERFACE_OPENQCD OR QUDA_INTERFACE_ALL)
  target_compile_definitions(quda PUBLIC BUILD_OPENQCD_INTERFACE)
endif(QUDA_INTERFACE_OPENQCD OR QUDA_INTERFACE_ALL)

# MULTI GPU AND USQCD
if(QUDA_MPI OR QUDA_QMP)
  target_compile_definitions(quda PUBLIC MULTI_GPU)
endif()

if(QUDA_MPI)
  target_compile_definitions(quda PUBLIC MPI_COMMS)
  target_link_libraries(quda PUBLIC MPI::MPI_CXX)
endif()

if(QUDA_QMP)
  target_compile_definitions(quda PUBLIC QMP_COMMS)
  target_link_libraries(quda PUBLIC QMP::qmp)
  target_link_libraries(quda PUBLIC MPI::MPI_CXX)
endif()

if(QUDA_QIO)
  target_compile_definitions(quda PUBLIC HAVE_QIO)
  target_link_libraries(quda PUBLIC QIO::qio)
endif()

if(QUDA_QDPJIT)
  target_compile_definitions(quda PRIVATE USE_QDPJIT)
  # this avoids issues when qdpjit is build as a static library we should eventually switch to
  # target_link_libraries(quda PRIVATE QDPXX::qdp)
  target_include_directories(quda PRIVATE $<TARGET_PROPERTY:QDPXX::qdp,INTERFACE_INCLUDE_DIRECTORIES>)
endif()

if(QUDA_ARPACK)
  target_compile_definitions(quda PRIVATE ARPACK_LIB)

  if(QUDA_ARPACK_LOGGING)
    # ARPACK-NG does not suppport logging - we must warn the user
    message(
      WARNING
      "Specifying QUDA_ARPACK_LOGGING with ARPACK-NG package will cause link failures. Please ensure that QUDA_ARPACK_LOGGING=OFF if downloading ARPACK-NG or using system installed ARPACK-NG"
    )
    target_compile_definitions(QUDA_ARPACK_LOGGING ON)
  endif(QUDA_ARPACK_LOGGING)

  if(QUDA_DOWNLOAD_ARPACK)
    target_link_libraries(quda PUBLIC $<BUILD_INTERFACE:ARPACK::arpack>)

    if(QUDA_MPI OR QUDA_QMP)
      target_link_libraries(quda PUBLIC $<BUILD_INTERFACE:ARPACK::parpack>)
    endif()
  else(QUDA_DOWNLOAD_ARPACK)
    target_link_libraries(quda INTERFACE ${ARPACK})

    if(QUDA_MPI OR QUDA_QMP)
      target_link_libraries(quda INTERFACE ${PARPACK} MPI::MPI_Fortran)
    endif()
  endif(QUDA_DOWNLOAD_ARPACK)
endif(QUDA_ARPACK)

if(QUDA_OPENBLAS)
  target_compile_definitions(quda PRIVATE OPENBLAS_LIB)

  if(QUDA_DOWNLOAD_OPENBLAS)
    target_link_libraries(quda PUBLIC openblas)
    target_link_libraries(quda_cpp PUBLIC openblas)
  else()
    target_link_libraries(quda INTERFACE ${OPENBLAS})
  endif()
endif()

if(QUDA_USE_EIGEN)
  target_compile_definitions(quda PRIVATE EIGEN)
endif()

if(QUDA_OPENMP)
  target_link_libraries(quda PUBLIC OpenMP::OpenMP_CXX)
  target_compile_definitions(quda PUBLIC QUDA_OPENMP)
endif()

# set which precisions to enable
target_compile_definitions(quda PUBLIC QUDA_PRECISION=${QUDA_PRECISION})
target_compile_definitions(quda PUBLIC QUDA_RECONSTRUCT=${QUDA_RECONSTRUCT})
target_compile_definitions(
  quda
  PRIVATE "QUDA_BLAS_UNROLL_STREAMING=${QUDA_BLAS_UNROLL_STREAMING}"
          "QUDA_BLAS_UNROLL_REDUCE=${QUDA_BLAS_UNROLL_REDUCE}")

if(QUDA_FAST_COMPILE_DSLASH)
  target_compile_definitions(quda PRIVATE QUDA_FAST_COMPILE_DSLASH)
endif()

if(QUDA_BACKWARDS)
  target_include_directories(quda_cpp SYSTEM PRIVATE ${backward-cpp_SOURCE_DIR})

  set_property(
    SOURCE comm_common.cpp
    APPEND
    PROPERTY COMPILE_DEFINITIONS ${BACKWARD_DEFINITIONS})
  set_property(
    SOURCE comm_common.cpp
    APPEND
    PROPERTY COMPILE_DEFINITIONS QUDA_BACKWARDSCPP)
  target_link_libraries(quda PUBLIC ${BACKWARD_LIBRARIES})
endif()

# Bare floatfloat / doubledouble follow the bulk FPMP accuracy. The _low/_mid/_high
# spellings pin the reduction independently so several builds of identical source
# can be compared against each other.
set(QUDA_REDUCTION_TYPE
    ${QUDA_REDUCTION_TYPE_DEFAULT}
    CACHE
      STRING
      "set the reduction computation type (double, doubledouble, doubledouble_low, doubledouble_mid, doubledouble_high, floatfloat, floatfloat_low, floatfloat_mid, floatfloat_high)"
)
set_property(CACHE QUDA_REDUCTION_TYPE PROPERTY STRINGS double doubledouble doubledouble_low doubledouble_mid
                                                doubledouble_high floatfloat floatfloat_low floatfloat_mid
                                                floatfloat_high)
if(QUDA_REDUCTION_TYPE MATCHES "^doubledouble")
  if(QUDA_REDUCTION_TYPE MATCHES "^doubledouble_" AND NOT QUDA_FPMP_DOUBLEDOUBLE)
    message(FATAL_ERROR "QUDA_REDUCTION_TYPE=${QUDA_REDUCTION_TYPE} requires QUDA_FPMP_DOUBLEDOUBLE=ON")
  endif()
  set(QUDA_REDUCTION_IS_DOUBLEDOUBLE 1)
  if(QUDA_REDUCTION_TYPE STREQUAL "doubledouble")
    set(QUDA_REDUCTION_DOUBLEDOUBLE_ACCURACY ${QUDA_FPMP_DOUBLEDOUBLE_ACCURACY})
  else()
    string(REPLACE "doubledouble_" "" QUDA_REDUCTION_DOUBLEDOUBLE_ACCURACY ${QUDA_REDUCTION_TYPE})
  endif()
  if(NOT QUDA_REDUCTION_DOUBLEDOUBLE_ACCURACY MATCHES "^(low|mid|high)$")
    message(FATAL_ERROR "Invalid QUDA_REDUCTION_TYPE='${QUDA_REDUCTION_TYPE}'. "
                        "Allowed doubledouble values: doubledouble, doubledouble_low, doubledouble_mid, doubledouble_high.")
  endif()
  string(TOUPPER ${QUDA_REDUCTION_DOUBLEDOUBLE_ACCURACY} QUDA_REDUCTION_DOUBLEDOUBLE_ACCURACY)
  set(QUDA_REDUCTION_DOUBLEDOUBLE_ACCURACY_${QUDA_REDUCTION_DOUBLEDOUBLE_ACCURACY} 1)
elseif(QUDA_REDUCTION_TYPE MATCHES "^floatfloat")
  if(NOT QUDA_FPMP_FLOATFLOAT)
    message(FATAL_ERROR "QUDA_REDUCTION_TYPE=${QUDA_REDUCTION_TYPE} requires QUDA_FPMP_FLOATFLOAT=ON")
  endif()
  set(QUDA_REDUCTION_IS_FLOATFLOAT 1)

  if(QUDA_REDUCTION_TYPE STREQUAL "floatfloat")
    set(QUDA_REDUCTION_FLOATFLOAT_ACCURACY ${QUDA_FPMP_FLOATFLOAT_ACCURACY})
  else()
    string(REPLACE "floatfloat_" "" QUDA_REDUCTION_FLOATFLOAT_ACCURACY ${QUDA_REDUCTION_TYPE})
  endif()
  if(NOT QUDA_REDUCTION_FLOATFLOAT_ACCURACY MATCHES "^(low|mid|high)$")
    message(FATAL_ERROR "Invalid QUDA_REDUCTION_TYPE='${QUDA_REDUCTION_TYPE}'. "
                        "Allowed floatfloat values: floatfloat, floatfloat_low, floatfloat_mid, floatfloat_high.")
  endif()
  string(TOUPPER ${QUDA_REDUCTION_FLOATFLOAT_ACCURACY} QUDA_REDUCTION_FLOATFLOAT_ACCURACY)
  set(QUDA_REDUCTION_FLOATFLOAT_ACCURACY_${QUDA_REDUCTION_FLOATFLOAT_ACCURACY} 1)
endif()
message(STATUS "QUDA_REDUCTION_TYPE: ${QUDA_REDUCTION_TYPE}")

set(QUDA_REDUCTION_ALGORITHM
    NAIVE
    CACHE STRING "set the reduction algorithm (NAIVE, KAHAN, REPRODUCIBLE). REPRODUCIBLE requires QUDA_REDUCTION_TYPE=double")
set_property(CACHE QUDA_REDUCTION_ALGORITHM PROPERTY STRINGS NAIVE KAHAN REPRODUCIBLE)
if(${QUDA_REDUCTION_ALGORITHM} STREQUAL "NAIVE")
  set(QUDA_REDUCTION_ALGORITHM_NAIVE 1)
elseif(${QUDA_REDUCTION_ALGORITHM} STREQUAL "KAHAN")
  # Keep KAHAN in STRINGS so it remains visible, but reject until kahan_t exists.
  message(FATAL_ERROR "QUDA_REDUCTION_ALGORITHM=KAHAN is not implemented yet "
                      "(no kahan_t definition). Use NAIVE or REPRODUCIBLE.")
elseif(${QUDA_REDUCTION_ALGORITHM} STREQUAL "REPRODUCIBLE")
  # RFA / reproducible reductions are IEEE-double only.  They do not
  # currently work with doubledouble or float-float accumulators.
  if(NOT QUDA_REDUCTION_TYPE STREQUAL "double")
    message(FATAL_ERROR "QUDA_REDUCTION_ALGORITHM=REPRODUCIBLE requires QUDA_REDUCTION_TYPE=double "
                        "(IEEE double). It is not supported with '${QUDA_REDUCTION_TYPE}'.")
  endif()
  set(QUDA_REDUCTION_ALGORITHM_REPRODUCIBLE 1)
else()
  message(FATAL_ERROR "Invalid value for QUDA_REDUCTION_ALGORITHM: '${QUDA_REDUCTION_ALGORITHM}'. "
                      "Allowed: NAIVE, REPRODUCIBLE (KAHAN reserved but not implemented).")
endif()

configure_file(../include/quda_define.h.in ../include/quda_define.h @ONLY)
install(FILES "${CMAKE_BINARY_DIR}/include/quda_define.h" DESTINATION include/)

# until we define an install step copy the include directory to the build directory
add_custom_command(
  TARGET quda
  POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_SOURCE_DIR}/include ${CMAKE_BINARY_DIR}/include)

# some hackery to prevent having old shared / static builds of quda messing with the current build
add_custom_command(
  TARGET quda
  PRE_LINK
  COMMAND ${CMAKE_COMMAND} -E remove ${CMAKE_CURRENT_BINARY_DIR}/libquda.a ${CMAKE_CURRENT_BINARY_DIR}/libquda.so)

install(
  TARGETS quda
  EXPORT QUDATargets
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
  RUNTIME DESTINATION bin
  INCLUDES
  DESTINATION include)

install(
  EXPORT QUDATargets
  FILE QUDATargets.cmake
  NAMESPACE QUDA::
  DESTINATION lib/cmake/QUDA)

install(DIRECTORY ${CMAKE_SOURCE_DIR}/include/ DESTINATION include)

include(CMakePackageConfigHelpers)
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/qudaConfigVersion.cmake"
  VERSION ${QUDA_VERSION}
  COMPATIBILITY AnyNewerVersion)

include(CMakePackageConfigHelpers)

configure_package_config_file(${CMAKE_SOURCE_DIR}/QUDAConfig.cmake.in QUDAConfig.cmake INSTALL_DESTINATION lib/cmake/QUDA)

write_basic_package_version_file(
  QUDAConfigVersion.cmake
  VERSION ${PACKAGE_VERSION}
  COMPATIBILITY AnyNewerVersion)

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/QUDAConfigVersion.cmake ${CMAKE_CURRENT_BINARY_DIR}/QUDAConfig.cmake
  DESTINATION lib/cmake/QUDA)
