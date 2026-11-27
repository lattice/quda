#pragma once

#include <mpi.h>
#include <pthread.h>

#define OPENQCD_MAX_INVERTERS 32
#define OPENQCD_MAX_EIGENSOLVERS 32

/**
 * The macro battle below is to trick quda.h to think that double_complex is
 * defined to be the struct below. For this we need to set the __CUDACC_RTC__,
 * which makes double_complex to be defined as double2 (see quda.h), which we
 * redefine below as openqcd_complex_dble. The original definitions of
 * __CUDACC_RTC__ and double2 are recovered below. We do this to be able to
 * include this header file into a openQxD program and compile with flags
 * "-std=C89 -pedantic -Werror". Else the compiler trows an
 * "ISO C90 does not support complex types" error because of the
 * "double _Complex" data types exposed in quda.h.
 */

typedef struct {
  double re, im;
} openqcd_complex_dble;

#ifdef __CUDACC_RTC__
#define __CUDACC_RTC_ORIGINAL__ __CUDACC_RTC__
#endif

#ifdef double2
#define double2_ORIGINAL double2
#endif

#define __CUDACC_RTC__
#define double2 openqcd_complex_dble
#include <quda.h>
#undef double2
#undef __CUDACC_RTC__

#ifdef double2_ORIGINAL
#define double2 double2_ORIGINAL
#undef double2_ORIGINAL
#endif

#ifdef __CUDACC_RTC_ORIGINAL__
#define __CUDACC_RTC__ __CUDACC_RTC_ORIGINAL__
#undef __CUDACC_RTC_ORIGINAL__
#endif

/**
 * @file    quda_openqcd_interface.h
 *
 * @section Description
 *
 * The header file defines the interface to enable easy
 * interfacing between QUDA and the OpenQCD software.
 */

#ifdef __cplusplus
extern "C" {
#endif

/**
 * #############################################################################
 * OpenQCD immitations of structs as documented in main/README.global (see
 * openQCD or openQxD official repositories). These structs have the same
 * members as the ones from openQCD and are (mostly) alignment compatible, but
 * they don't *have* to be.
 * #############################################################################
 */
typedef struct {
  int type, cstar;
  double phi3[2][3], phi1[2];
} openQCD_bc_parms_t;

typedef struct {
  int qhat;
  double m0, su3csw, u1csw, cF[2], theta[3];
} openQCD_dirac_parms_t;

typedef struct {
  int gauge, nfl;
} openQCD_flds_parms_t;
/**
 * #############################################################################
 */

typedef enum OpenQCDGaugeGroup_s {
  OPENQCD_GAUGE_SU3 = 1,
  OPENQCD_GAUGE_U1 = 2,
  OPENQCD_GAUGE_SU3xU1 = 3,
  OPENQCD_GAUGE_INVALID = QUDA_INVALID_ENUM
} OpenQCDGaugeGroup;

typedef enum OpenQCDFieldType_s {
  OPENQCD_FIELD_SPINOR = 1,
  OPENQCD_FIELD_GAUGE = 2,
  OPENQCD_FIELD_CLOVER = 3,
  OPENQCD_FIELD_INVALID = QUDA_INVALID_ENUM
} OpenQCDFieldType;

/**
 * Parameters related to problem size and machine topology. They should hold the
 * numbers in quda format, i.e. xyzt convention. For example L[0] = L1, L[1] =
 * L2, ...
 */
typedef struct {
  MPI_Comm quda_comm;                       /** QUDA MPI communicator */
  MPI_Comm world_comm;                      /** World MPI communicator */
  int L[4];                                 /** Local lattice dimensions L1, L2, L3, L0 */
  int nproc[4];                             /** Machine grid size NPROC1, NPROC2, NPROC3, NPROC0*/
  int nproc_blk[4];                         /** Blocking size NPROC0_BLK, NPROC1_BLK, NPROC2_BLK, NPROC3_BLK,
                                                is assumed to be [1, 1, 1, 1] */
  int N[4];                                 /** Glocal lattice dimensions N1, N2, N3, N3 */
  int device;                               /** GPU device number */
  int cstar;                                /** number of cstar directions, equals bc_cstar() */
  int *data;                                /** rank topology, length 5 + NPROC1*NPROC2*NPROC3*NPROC0:
                                                data[0] = cstar;
                                                data[1+i] = nproc[i] for 0 <= i < 4
                                                data[5+lex(ix,iy,iz,it)] returns rank number in
                                                openQCD, where lex stands for lexicographical
                                                indexing (in QUDA order (xyzt)) */
  openQCD_bc_parms_t (*bc_parms)(void);       /** @see bc_parms() */
  openQCD_flds_parms_t (*flds_parms)(void);   /** @see flds_parms() */
  openQCD_dirac_parms_t (*dirac_parms)(void); /** @see dirac_parms() */
  void *(*h_gauge)(void);                   /** function to return a pointer to the gauge field */
  void *(*h_sw)(void);                      /** function to return a pointer to the updated Clover field */
  int (*openqcd2quda)(OpenQCDFieldType type, void *in, void *out);        /** spinor gather function */
  void (*quda2openqcd)(OpenQCDFieldType type, void *in, void *out);       /** spinor scatter function */
  void (*get_gfld_flags)(int *ud, int *ad); /** function pointer to gauge field revision query function */
} openQCD_QudaLayout_t;

/**
 * Parameters used to create a QUDA context.
 */
typedef struct {
  QudaVerbosity verbosity; /** How verbose QUDA should be (QUDA_SILENT, QUDA_VERBOSE or QUDA_SUMMARIZE) */
  FILE *logfile;           /** log file handler */
  void *gauge;             /** base pointer to the gauge fields */
  int volume;              /** VOLUME */
  int bndry;               /** BNDRY */
  int two_grids_equal;     /** Whether the QUDA and the openqxd process grids are equal or not */
  void *(*buffer_field)(MPI_Comm comm, int idx, void *field);        /** obtain buffer field */
} openQCD_QudaInitArgs_t;


typedef struct {
  double kappa;  /* kappa: hopping parameter */
  double mu;     /* mu: twisted mass */
  double su3csw; /* su3csw: csw coefficient for SU(3) fields */
  double u1csw;  /* u1csw: csw coefficient for U(1) fields, quda doesn't respect that parameter (yet) */
  int qhat;      /* qhat: quda doesn't respect that parameter (yet) */
} openQCD_QudaDiracParam_t;

/**
 * Initialize the QUDA context.
 *
 * @param[in]  init    Meta data for the QUDA context
 * @param[in]  layout  Layout struct
 * @param      infile  Input file
 */
void openQCD_qudaInit(openQCD_QudaInitArgs_t init, openQCD_QudaLayout_t layout, char *infile);

/**
 * Destroy the QUDA context and deallocate all solvers.
 */
void openQCD_qudaFinalize(void);

/**
 * Copy a spinor to GPU and back to CPU.
 *
 * @param[in]   h_in  Spinor input field (from openQCD)
 * @param[out]  h_out Spinor output field
 */
void openQCD_back_and_forth(void *h_in, void *h_out);

/**
 * @brief      Wrapper around openqcd::ipt
 *
 * @param[in]  x     Euclidean corrdinate in txyz convention
 *
 * @return     ipt[x]
 *
 * @see        openqcd::ipt()
 */
int openQCD_qudaIndexIpt(const int *x);
int openQCD_qudaIndexIptLexi(const int iy);

/**
 * @brief      Wrapper around openqcd::iup
 *
 * @param[in]  x     Euclidean corrdinate in txyz convention
 * @param[in]  mu    Direction
 *
 * @return     iup[x][mu]
 *
 * @see        openqcd::iup()
 */
int openQCD_qudaIndexIup(const int *x, const int mu);

/**
 * @brief      Norm square in QUDA.
 *
 * @param[in]  h_in  Spinor input field (from openQCD)
 *
 * @return     The norm
 */
double openQCD_qudaNorm(void *h_in);

/**
 * @brief      Prototype function for the norm-square in QUDA without
 *             transfering the field. Should serve as an example.
 *
 * @param[in]  d_in  Spinor input field (device pointer)
 *
 * @return     The norm
 */
double openQCD_qudaNorm_NoLoads(void *d_in);

/**
 * @brief      Applies Dirac matrix to spinor.
 *
 *             openQCD_out = gamma[dir] * openQCD_in
 *
 * @param[in]  dir          Dirac index, 0 <= dir <= 5, notice that dir is in
 *                          openQCD convention, ie. (0: t, 1: x, 2: y, 3: z, 4: 5, 5: 5)
 * @param[in]  openQCD_in   of type spinor_dble[NSPIN]
 * @param[out] openQCD_out  of type spinor_dble[NSPIN]
 */
void openQCD_qudaGamma(const int dir, void *openQCD_in, void *openQCD_out);

/**
 * @brief      Explicit transfer of an openQCD field from host to device
 *
 * @param      openQCD_field  Input openQCD spinor (host pointer)
 *
 * @return     Device pointer (double precision), free it with
 *             openQCD_qudaSpinorFree()
 */
void *openQCD_qudaH2D(void *openQCD_field);

/**
 * @brief      Allocate a device spinor field on the full lattice (with the
 *             parameters of the fields of openQCD_qudaH2D()). NULL on ranks
 *             outside QUDA's communicator.
 *
 * @param[in]  prec  Precision of the field, QUDA_INVALID_PRECISION: double
 *
 * @return     Device pointer, free it with openQCD_qudaSpinorFree()
 */
void *openQCD_qudaSpinorAlloc(QudaPrecision prec);

/**
 * @brief      Explicit transfer of an openQCD field from host to device into
 *             an existing device field (converted to its precision, e.g. one
 *             allocated by openQCD_qudaSpinorAlloc()). Uses the staging
 *             buffer field 0 (as openQCD_qudaH2D() and openQCD_qudaD2H()).
 *
 * @param[out] quda_field     Device field (NULL outside QUDA's communicator)
 * @param[in]  openQCD_field  Input openQCD spinor (host pointer)
 */
void openQCD_qudaH2DInto(void *quda_field, void *openQCD_field);

/**
 * @brief      Explicit transfer of a QUDA field from device to host
 *
 * @param      quda_field     Input quda spinor field (device pointer)
 * @param      openQCD_field  Output openQCD spinor (host pointer)
 */
void openQCD_qudaD2H(void *quda_field, void *openQCD_field);

/**
 * @brief      Free a device field allocated by openQCD_qudaH2D(),
 *             openQCD_qudaSpinorAlloc() or openQCD_qudaMGCoarseFieldAlloc()
 *             (NULL is allowed)
 *
 * @param      quda_field  Pointer to device pointer
 */
void openQCD_qudaSpinorFree(void *quda_field);

/**
 * @brief      Apply the Wilson-Clover Dirac operator to a field. All fields
 *             passed and returned are host (CPU) fields in openQCD order.
 *
 * @param[in]  src   Source spinor field
 * @param[out] dst   Destination spinor field
 * @param[in]  p     Dirac parameter struct
 *
 * @deprecated  Replaced by openQCD_qudaDw()
 */
void openQCD_qudaDw_deprecated(void *src, void *dst, openQCD_QudaDiracParam_t p);

/**
 * @brief      Apply the Dirac operator that corresponds to the current openQxD
 *             setup to a field. All fields passed and returned are host (CPU)
 *             fields in openQCD order.
 *
 * @param[in]  mu    Twisted mass parameter
 * @param[in]  in    Input spinor (host pointer)
 * @param[out] out   Output spinor (host pointer)
 */
void openQCD_qudaDw(double mu, void *in, void *out);

/**
 * @brief      Apply the Dirac operator that corresponds to the current openQxD
 *             setup to a field. All fields passed and returned are devicde
 *             (GPU) fields returned by openQCD_qudaH2D().
 *
 * @param[in]  mu     Twisted mass parameter
 * @param[in]  d_in   Input spinor (device pointer)
 * @param[out] d_out  Output spinor (device pointer)
 */
void openQCD_qudaDw_NoLoads(double mu, void *d_in, void *d_out);

/**
 * Setup the solver interface to quda.  This function parses the file given by
 * [infile] as an openQCD ini file.  The solver section given by the [id]
 * parameter must have a key-value pair like solver = QUDA and may contain every
 * member of the struct [QudaInvertParam].  If one sets inv_type_precondition =
 * QUDA_MG_INVERTER, one can additionally use all the members from the struct
 * [QudaMultigridParam] in a section called "Solver {id} Multigrid", where {id}
 * is replaced by [id].  For every level given by n_level in the above section,
 * one has to provide a subsection called "Solver {id} Multigrid Level {level}",
 * where {level} runs from 0 to n_level-1. All these subsections may have keys
 * given by all the array-valued members of QudaMultigridParam, for example
 * smoother_tol may appear in all subsections. This function must be called on
 * all ranks simulaneously.
 *
 * @param[in]  id    The identifier of the solver section, i.e. "Solver #". The
 *                   input file is taken from the arguments of quda_init(). If
 *                   id is -1, then the section called "Lattice parameters" is
 *                   parsed in the same way.
 *
 * @return     Pointer to the solver context
 */

void *openQCD_qudaSolverGetHandle(int id);

/**
 * @brief      Return a hash from a subset of the settings in the
 *             QudaInvertParam struct. Return 0 if the struct is not initialized
 *             yet.
 *
 * @param[in]  id    The solver identifier
 *
 * @return     Hash value
 */
int openQCD_qudaSolverGetHash(int id);

/**
 * @brief      Print solver information about the QUDA solver. Print
 *             "Solver is not initialized yet" is the solver struct is nul
 *             initialized yet.
 *
 * @param[in]  id    The solver identifier
 */
void openQCD_qudaSolverPrintSetup(int id);

/**
 * @brief      Solve Ax=b for an Clover Wilson operator with a QUDA solver.
 *             All fields passed and returned are host (CPU) field in openQCD
 *             order.
 *
 * @param[in]  id        The solver identifier in the input file, i.e.
 *                       "Solver #". The input file is the one given by
 *                       quda_init
 * @param[in]  mu        Twisted mass parameter
 * @param[in]  source    The source
 * @param[out] solution  The solution
 * @param[out] status    If the function is able to solve the Dirac equation to
 *                       the desired accuracy (invert_param->tol), status
 *                       reports the total number of iteration steps. -1
 *                       indicates that the inversion failed.
 *
 * @return     Residual
 */
double openQCD_qudaInvert(int id, double mu, void* source, void* solution, int *status);


/**
 * @brief      Solve Ax=b for an Clover Wilson operator with a QUDA solver. All
 *             fields passed and returned are host (CPU) field in openQCD order.
 *             The source and solution fields can be multiple fields, indicated
 *             by num_src (see QudaInvertParam)
 *
 * @param[in]  id         The solver identifier in the input file, i.e.
 *                        "Solver #". The input file is the one given by
 *                        quda_init
 * @param[in]  mu         Twisted mass parameter
 * @param[in]  sources    The source(s)
 * @param[out] solutions  The solution(s)
 * @param[out] status     If the function is able to solve the Dirac equation to
 *                        the desired accuracy (invert_param->tol), status[i]
 *                        reports the total number of iteration steps for source
 *                        i, where i = 0, ..., param->num_src-1. -1 indicates
 *                        that the inversion failed.
 * @param      residual   The num_src residuals
 */
void openQCD_qudaInvertMultiSrc(int id, double mu, void** sources, void** solutions, int *status, double *residual);

/**
 * @brief      Apply the MG preconditioner. All fields passed and returned are
 *             host (CPU) field in openQCD order.
 *
 * @param[in]  id        The solver identifier in the input file, i.e.
 *                       "Solver #". The input file is the one given by
 *                       quda_init
 * @param[in]  mu        Twisted mass parameter
 * @param[in]  source    The source
 * @param[out] solution  The solution
 * @param[out] status    If the function is able to solve the Dirac equation to
 *                       the desired accuracy (invert_param->tol), status
 *                       reports the total number of iteration steps. -1
 *                       indicates that the inversion failed.
 *
 * @return     Residual
 */
double openQCD_qudaMG(int id, double mu, void* source, void* solution, int *status);

/**
 * @brief      Apply the MG preconditioner. All fields passed and returned are
 *             host (CPU) field in openQCD order. The source and solution fields
 *             can be multiple fields, indicated by num_src (see
 *             QudaInvertParam)
 *
 * @param[in]  id         The solver identifier in the input file, i.e.
 *                        "Solver #". The input file is the one given by
 *                        quda_init
 * @param[in]  mu         Twisted mass parameter
 * @param[in]  sources    The source(s)
 * @param[out] solutions  The solution(s)
 * @param[out] status     If the function is able to solve the Dirac equation to
 *                        the desired accuracy (invert_param->tol), status[i]
 *                        reports the total number of iteration steps for source
 *                        i, where i = 0, ..., param->num_src-1. -1 indicates
 *                        that the inversion failed.
 * @param      residual   The num_src residuals
 */
void openQCD_qudaMGMultiSrc(int id, double mu, void** sources, void** solutions, int *status, double *residual);

/**
 * @brief      Like openQCD_qudaMGMultiSrc(), but the result is the solve on
 *             level depth of the MG hierarchy, prolongated back,
 *             P_0 .. P_{d-1} A_d^{-1} R_{d-1} .. R_0 (d = depth, no smoothing in
 *             between), solved to invert_param->tol by the Krylov coarse solver
 *             of level d-1 (the level must not pass through, i.e. cycle_type
 *             QUDA_MG_CYCLE_RECURSIVE or the next-to-coarsest level, and all
 *             levels 0..d-1 need coarse_grid_solution_type QUDA_MAT_SOLUTION).
 *             One MG instance can so provide the solves of several MG-LMA
 *             levels, e.g. depth 1 (the 8x8x4x4 aggregation of level 0) and
 *             depth 2 (with the blocking of level 1 on top). depth = 0 is
 *             openQCD_qudaMGMultiSrc().
 *
 * @param[in]  id         The solver identifier, "Solver #"
 * @param[in]  depth      The level of the solve, >= 0
 * @param[in]  mu         Twisted mass parameter
 * @param[in]  sources    The source(s)
 * @param[out] solutions  The solution(s)
 * @param[out] status     Iteration count per source, -1 if the solve did not
 *                        reach invert_param->tol
 * @param      residual   The num_src true relative residuals of the solve
 */
void openQCD_qudaMGMultiSrcDepth(int id, int depth, double mu, void** sources, void** solutions, int *status,
                                 double *residual);

/*
 * The stages of the MG-LMA level solve of openQCD_qudaMGMultiSrc[Depth](),
 * such that they can be applied (and timed) separately. Applied in the order
 *
 *   openQCD_qudaH2DInto()          b = source (fine field, precision
 *                                  openQCD_qudaMGFinePrecision())
 *   openQCD_qudaMGMassRescale()    b *= 2 kappa (QUDA's mass normalisation)
 *   openQCD_qudaMGSmooth(PRE)      x = S_pre b, r = residual  (depth 0, nu_pre > 0)
 *   openQCD_qudaMGRestrict()       b_c = R r (r = b without pre-smoothing)
 *   openQCD_qudaMGCoarseSolve()    x_c = A_c^-1 b_c
 *   openQCD_qudaMGProlong()        x = P x_c (x += P x_c after pre-smoothing)
 *   openQCD_qudaMGSmooth(POST)     post-smoothing of x  (depth 0, nu_post > 0)
 *   openQCD_qudaD2H()              solution = x
 *
 * they give the same result as openQCD_qudaMGMultiSrc[Depth]() (the
 * initial guess of the coarse solve of depth 0 is R x, x = the uploaded
 * solution or the pre-smoothed one, see openQCD_qudaMGCoarseSolve()). The
 * transfers run on the full lattice, the levels involved need
 * coarse_grid_solution_type QUDA_MAT_SOLUTION. Fine fields are handles of
 * openQCD_qudaSpinorAlloc(), coarse ones of openQCD_qudaMGCoarseFieldAlloc();
 * on ranks outside QUDA's communicator all handles are NULL and the
 * functions only do their collective part. Every stage ends with a device
 * synchronisation, so its kernels are not attributed to the next stage. At
 * most num_src fields of the solver at once are supported.
 *
 * depth (as openQCD_qudaMGMultiSrcDepth()): 0 is the legacy level, i.e. the
 * coarse fields live on MG level 1 and the coarse solve is the one of MG
 * level 0 (with a pass-through level the cycle of the next level, as
 * openQCD_qudaMGMultiSrc()); d >= 1: the coarse fields live on MG level d,
 * the coarse solve is the Krylov solver of level d-1 to invert_param->tol.
 */

#define OPENQCD_MG_PRESMOOTH 0  /** pre-smoothing, see openQCD_qudaMGSmooth() */
#define OPENQCD_MG_POSTSMOOTH 1 /** post-smoothing, see openQCD_qudaMGSmooth() */

/**
 * @brief      The precision of the fine fields of the MG-LMA stages
 *             (precision_null of MG level 0, as openQCD_qudaMGMultiSrc()).
 *             Does not trigger the MG setup.
 *
 * @param[in]  id    The solver identifier
 *
 * @return     The precision
 */
QudaPrecision openQCD_qudaMGFinePrecision(int id);

/**
 * @brief      Allocate a coarse field of the MG-LMA level of the given depth
 *             (zero), NULL outside QUDA's communicator. Free it with
 *             openQCD_qudaSpinorFree(). The MG instance has to be set up; the
 *             field is only valid until the MG instance is rebuilt.
 *
 * @param[in]  id     The solver identifier
 * @param[in]  depth  The depth of the level, >= 0
 *
 * @return     Device pointer
 */
void *openQCD_qudaMGCoarseFieldAlloc(int id, int depth);

/**
 * @brief      Multiply fine fields by 2 kappa if the solver uses the mass
 *             normalisation (in place), as openQCD_qudaMGMultiSrc() does with
 *             its sources.
 *
 * @param[in]  id      The solver identifier
 * @param      fields  The n fine fields
 * @param[in]  n       Number of fields
 */
void openQCD_qudaMGMassRescale(int id, void **fields, int n);

/**
 * @brief      Restriction coarse = R_{d-1} ... R_0 fine to the level of depth
 *             (d = max(depth, 1)).
 *
 * @param[in]  id      The solver identifier
 * @param[in]  depth   The depth of the level, >= 0
 * @param[in]  fine    The n fine fields
 * @param[out] coarse  The n coarse fields
 * @param[in]  n       Number of fields
 */
void openQCD_qudaMGRestrict(int id, int depth, void **fine, void **coarse, int n);

/**
 * @brief      The coarse solve of the level of depth, with the solver
 *             parameters of openQCD_qudaMGMultiSrc[Depth]() (true residual,
 *             no sloppy convergence; depth >= 1: to invert_param->tol), which
 *             are restored afterwards.
 *
 * @param[in]  id        The solver identifier
 * @param[in]  depth     The depth of the level, >= 0
 * @param[in]  in        The n coarse sources
 * @param[out] out       The n coarse solutions
 * @param[in]  guess     NULL or n coarse fields with the initial guess. It is
 *                       used (as openQCD_qudaMGMultiSrc() uses R x) only for
 *                       depth 0, if the solver has use_init_guess and level 0
 *                       does not pass through; else it is ignored.
 * @param[in]  n         Number of fields
 * @param[out] status    Iteration count per field, -1 if the solve did not
 *                       reach the tolerance (on all ranks)
 * @param[out] residual  The true relative residual per field (on all ranks)
 */
void openQCD_qudaMGCoarseSolve(int id, int depth, void **in, void **out, void **guess, int n, int *status,
                               double *residual);

/**
 * @brief      Prolongation fine = P_0 ... P_{d-1} coarse from the level of
 *             depth (d = max(depth, 1)), or fine += ... (accumulate).
 *
 * @param[in]     id          The solver identifier
 * @param[in]     depth       The depth of the level, >= 0
 * @param[in]     coarse      The n coarse fields
 * @param[in,out] fine        The n fine fields
 * @param[in]     n           Number of fields
 * @param[in]     accumulate  0: overwrite fine, else add to fine (after
 *                            pre-smoothing)
 */
void openQCD_qudaMGProlong(int id, int depth, void **coarse, void **fine, int n, int accumulate);

/**
 * @brief      The coarse operator of the level of depth applied to coarse
 *             fields, in the normalisation of openQCD_qudaMGTAR() (i.e. R,
 *             this, P applied in this order give openQCD_qudaMGTAR()).
 *
 * @param[in]  id     The solver identifier
 * @param[in]  depth  The depth of the level, >= 0
 * @param[in]  in     The n coarse input fields
 * @param[out] out    The n coarse output fields
 * @param[in]  n      Number of fields
 */
void openQCD_qudaMGCoarseOp(int id, int depth, void **in, void **out, int n);

/**
 * @brief      Pre- or post-smoothing on MG level 0 (the legacy level of depth
 *             0 only), as in the MG cycle of openQCD_qudaMGMultiSrc(). The
 *             sources b have to be mass rescaled (openQCD_qudaMGMassRescale()).
 *             Without a smoother on level 0 (nu_pre or nu_post = 0) only the
 *             preparation and reconstruction of the smoother's operator is
 *             applied (nothing for smoother_solve_type QUDA_DIRECT_SOLVE).
 *
 * @param[in]     id     The solver identifier
 * @param[in]     which  OPENQCD_MG_PRESMOOTH: x = S_pre b and r = the
 *                       residual to restrict (b without pre-smoother);
 *                       OPENQCD_MG_POSTSMOOTH: x is smoothed in place, b as
 *                       passed to the pre-smoothing
 * @param[in,out] x      The n fine solutions
 * @param[in]     b      The n fine sources
 * @param[out]    r      The n fine residuals (OPENQCD_MG_PRESMOOTH, may be
 *                       NULL), not used for OPENQCD_MG_POSTSMOOTH
 * @param[in]     n      Number of fields
 */
void openQCD_qudaMGSmooth(int id, int which, void **x, void **b, void **r, int n);

/**
 * @brief      Apply the MG projector.
 *
 * @param[in]  id     The solver identifier
 * @param[in]  in_h   The input spinor
 * @param[out] out_h  The output spinor
 */
void openQCD_qudaMGProjector(int id, void* in_h, void* out_h);

/**
 * @brief      Apply the MG coarse operator.
 *
 * @param[in]  id     The solver identifier
 * @param[in]  in_h   The input spinor
 * @param[out] out_h  The output spinor
 */
void openQCD_qudaMGTAR(int id, void* in_h, void* out_h);

/**
 * @brief      Setup eigenvector fields from the host from an MG instance
 *
 * @param[in]  id        The solver identifier in the input file, i.e.
 *                       "Solver #". The input file is the one given by
 *                       quda_init. The solver has to be a inv_type_precondition
 *                       = QUDA_MG_INVERTER solver.
 * @param[in]  in_vecs   The input vector fields on the host. The number of
 *                       vector set is QudaMultigridParam->n_vec[0].
 * @param[in]  out_vecs  The output vector fields on the host. The number of
 *                       vector set is QudaMultigridParam->n_vec[0].
 *
 * @return     Pointer to the multigrid parameter struct.
 */
QudaMultigridParam* openQCD_qudaMGSetInOutVecs(const int id, void** in_vecs, void** out_vecs);

/**
 * @brief      Set up a async solve. See [[openQCD_qudaInvert]] for details
 *             about the parameters.
 */
void openQCD_qudaInvertAsyncSetup(int id, double mu);

/**
 * @brief      Register a solve to be started with [[openQCD_qudaInvertAsyncStart]].
 *             The parameters of this function are exactly the same as for
 *             [[openQCD_qudaInvert]].
 */
void openQCD_qudaInvertAsyncDispatch(void *source, void *solution, int *status);

/**
 * @brief      Fire up the solves registered with [[openQCD_qudaInvertDispatch]]
 *             in order of their registration asynchronously. This spawns a
 *             thread with pthread_create that calls [[openQCD_qudaInvert]].
 *
 * @return     The MPI communicator with which the main threads should
 *             communicate among ewach other until
 *             [[openQCD_qudaInvertAsyncWait]] has returned.
 */
MPI_Comm openQCD_qudaInvertAsyncStart(void);

/**
 * @brief      Wait for the thread started with [[openQCD_qudaInvertAsyncStart]]
 *             using pthread_join to finish and collect its results.
 *
 * @param      residual  The residuals of the dispatched solves.
 */
void openQCD_qudaInvertAsyncWait(double *residual);

/**
 * @brief      Destroys an existing solver context and frees all involed
 *             structs.
 *
 * @param[in]  id    The solver identifier
 */
void openQCD_qudaSolverDestroy(int id);

/**
 * Setup the eigen-solver interface to quda.  This function parses the file
 * given by [infile] as an openQCD ini file.  The solver section given by the
 * [inv_section] parameter must have a key-value pair like solver = QUDA and may
 * contain every member of the struct [QudaInvertParam].  See
 * [openQCD_qudaSolverSetup] for more details about the solver. The eigen-solver
 * section given by the [section] parameter may contain every member of the
 * struct [QudaEigParam].
 *
 * @param[in]  id         The section id of the eigensolver
 * @param[in]  solver_id  The section id of the solver. If -1, the section is
 *                        not read in.
 *
 * @return     Pointer to the eigen-solver context
 */
void *openQCD_qudaEigensolverGetHandle(int id, int solver_id);

/**
 * @brief      Print the eigensolver setup.
 *
 * @param[in]  id         The eigensolver identifier
 * @param[in]  solver_id  The solver identifier
 */
void openQCD_qudaEigensolverPrintSetup(int id, int solver_id);

/**
 * @brief        Solve Ax=b for an Clover Wilson operator with a multigrid
 *               solver. All fields are fields passed and returned are host
 *               (CPU) field in openQCD order.  This function requires an
 *               existing solver context created with openQCD_qudaSolverSetup().
 *
 * @param[in]    id         The eigensolver section identifier
 * @param[in]    solver_id  The solver section identifier
 * @param[inout] h_evecs    Allocated array of void-pointers to param->n_conf
 *                          fields
 * @param[out]   h_evals    Allocated array of param->n_conf complex_dbles
 */
void openQCD_qudaEigensolve(int id, int solver_id, void **h_evecs, void *h_evals);

/**
 * @brief      Destroys an existing eigen-solver context and frees all involed
 *             structs.
 *
 * @param[in]  id    The section id of the eigensolver
 */
void openQCD_qudaEigensolverDestroy(int id);

/**
 * @brief      Whether QUDA was built with QCD+QED or not.
 */
bool openQCD_qudaQCDPlusQEDEnabled(void);

/**
 * @brief      Wrapper for the plaquette. We could call plaqQuda() directly in
 *             openQCD, but we have to make sure manually that the gauge field
 *             is loaded
 *
 * @return     Plaquette value
 * @see        https://github.com/lattice/quda/wiki/Gauge-Measurements#wilson-plaquette-action
 */
double openQCD_qudaPlaquette(void);

/**
 * @brief      Load the gauge fields from host to quda. Notice that the boundary
 *             fields have to be up2date; i.e. call copy_bnd_hd(), copy_bnd_ud()
 *             before pass fields into this function.
 *
 * @param[in]  gauge       The gauge fields (in openqcd order)
 * @param[in]  prec        Precision of the incoming gauge field
 * @param[in]  rec         How the field should be stored internally in QUDA
 * @param[in]  t_boundary  Time boundary condition
 */
void openQCD_qudaGaugeLoad(void *gauge, QudaPrecision prec, QudaReconstructType rec, QudaTboundary t_boundary);

/**
 * @brief      Save the gauge fields from quda to host.
 *
 * @param[out] gauge       The gauge fields (will be stored in openqcd order)
 * @param[in]  prec        Precision of the outgoing gauge field
 * @param[in]  rec         How the field should be stored internally in QUDA
 * @param[in]  t_boundary  Time boundary condition
 */
void openQCD_qudaGaugeSave(void *gauge, QudaPrecision prec, QudaReconstructType rec, QudaTboundary t_boundary);

/**
 * @brief      Free the gauge field allocated in quda.
 */
void openQCD_qudaGaugeFree(void);

/**
 * @brief      Load the clover fields from host to quda.
 *
 * @param[in]  clover  The clover fields (in openqcd order)
 * @param[in]  kappa   The kappa (we need this, because quda has its clover
 *                     field multiplied by kappa and we have to reverse this
 *                     when loading ours)
 * @param[in]  csw     The csw coefficient of the clover field
 */
void openQCD_qudaCloverLoad(void *clover, double kappa, double csw);

/**
 * @brief      Free the clover field allocated in quda.
 */
void openQCD_qudaCloverFree(void);

#ifdef __cplusplus
}
#endif
