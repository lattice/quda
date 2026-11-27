#pragma once

#include <invert_quda.h>
#include <transfer.h>
#include <vector>
#include <complex_quda.h>
#include <memory>
#include <instantiate.h>

// at the moment double-precision multigrid is only enabled when debugging
#ifdef HOST_DEBUG
#define GPU_MULTIGRID_DOUBLE
#endif

namespace quda {

  /**
     @brief Helper function for returning if multigrid is enabled
  */
#ifdef GPU_MULTIGRID
  constexpr bool is_enabled_multigrid() { return true; };
#else
  constexpr bool is_enabled_multigrid() { return false; };
#endif

  /**
     @brief Helper function for returning if double-precision
     multigrid is enabled
  */
#ifdef GPU_MULTIGRID_DOUBLE
  constexpr bool is_enabled_multigrid_double() { return true; }
#else
  constexpr bool is_enabled_multigrid_double() { return false; }
#endif

  /**
     @brief The instantiatePrecision function is used to instantiate
     the precision
     @param[in] field LatticeField we wish to instantiate
     @param[in,out] args Any additional arguments required for the
     computation at hand
  */
  template <template <typename> class Apply, typename F, typename... Args>
  constexpr void instantiatePrecisionMG(F &field, Args &&... args)
  {
    if (field.Precision() == QUDA_DOUBLE_PRECISION) {
      if constexpr (is_enabled_multigrid_double())
        Apply<double>(field, args...);
      else
        errorQuda("Multigrid not supported in double precision");
    } else if (field.Precision() == QUDA_SINGLE_PRECISION) {
      if constexpr (is_enabled(QUDA_SINGLE_PRECISION))
        Apply<float>(field, args...);
      else
        errorQuda("QUDA_PRECISION=%d does not enable single precision", QUDA_PRECISION);
    } else if (field.Precision() == QUDA_HALF_PRECISION) {
      if constexpr (is_enabled(QUDA_HALF_PRECISION))
        Apply<short>(field, args...);
      else
        errorQuda("QUDA_PRECISION=%d does not enable half precision", QUDA_PRECISION);
    } else if (field.Precision() == QUDA_QUARTER_PRECISION) {
      if constexpr (is_enabled(QUDA_QUARTER_PRECISION))
        Apply<int8_t>(field, args...);
      else
        errorQuda("QUDA_PRECISION=%d does not enable quarter precision", QUDA_PRECISION);
    } else {
      errorQuda("Unsupported precision %d\n", field.Precision());
    }
  }

  // forward declarations
  class MG;
  class DiracCoarse;

  /**
     This struct contains all the metadata required to define the
     multigrid solver.  For each level of multigrid we will have an
     instance of MGParam describing all the meta data appropriate for
     given level.
   */
  struct MGParam : SolverParam {

    /** This points to the parameter struct that is passed into QUDA.
	We use this to set per-level parameters */
    QudaMultigridParam  &mg_global;

    /** What is the level of this instance */
    int level;

    /** Number of levels in the solver */
    int Nlevel;

    /** Geometric block size */
    int geoBlockSize[QUDA_MAX_DIM];

    /** Spin block size */
    int spinBlockSize;

    /** Number of vectors used to define coarse space */
    int Nvec;

    /** Batch size when computing null space vectors */
    int n_vec_batch;

    /** Number of times to apply Gram-Schmidt within a block */
    int NblockOrtho;

    /** Whether we are doing the two-pass Block Orthogonalize */
    bool blockOrthoTwoPass;

    /** This is the next lower level */
    MG *coarse;

    /** This is the immediate finer level */
    MG *fine;

    /** The null space vectors */
    std::vector<ColorSpinorField> &B;

    /** Number of pre-smoothing applications to perform */
    int nu_pre;

    /** Number of pre-smoothing applications to perform */
    int nu_post;

    /** Tolerance to use for the solver / smoother (if applicable) */
    double smoother_tol;

    /** Multigrid cycle type */
    QudaMultigridCycleType cycle_type;

    /** Whether to use global or local (node) reductions */
    QudaBoolean global_reduction;

    /** The Dirac operator to use for residual computation */
    DiracMatrix *matResidual;

    /** The Dirac operator to use for smoothing */
    DiracMatrix *matSmooth;

    /** The sloppy Dirac operator to use for smoothing */
    DiracMatrix *matSmoothSloppy;

    /** What type of smoother to use */
    QudaInverterType smoother;

    /** The type of residual to send to the next coarse grid, and thus the
	type of solution to receive back from this coarse grid */
    QudaSolutionType coarse_grid_solution_type;

    /** The type of smoother solve to do on each grid (e/o preconditioning or not)*/
    QudaSolveType smoother_solve_type;

    /** Where to compute this level of multigrid */
    QudaFieldLocation location;

    /** Where to compute this level of the multigrid setup*/
    QudaFieldLocation setup_location;

    /** Filename for where to load/store the null space */
    char filename[100];

    /** Whether to save in partfile format (true) or singlefile (false) */
    bool mg_vec_partfile;

    /** Whether or not this is a staggered solve or not */
    QudaTransferType transfer_type;

    /** Whether to use tensor cores (if available) for setup */
    bool setup_use_mma;

    /** Whether to use tensor cores (if available) for dslash */
    bool dslash_use_mma;

    /** Whether to use tensor cores (if available) for transfer */
    bool transfer_use_mma;

    /**
       This is top level instantiation done when we start creating the multigrid operator.
     */
    MGParam(QudaMultigridParam &param, std::vector<ColorSpinorField> &B, DiracMatrix *matResidual,
            DiracMatrix *matSmooth, DiracMatrix *matSmoothSloppy, int level = 0) :
      SolverParam(*(param.invert_param)),
      mg_global(param),
      level(level),
      Nlevel(param.n_level),
      spinBlockSize(param.spin_block_size[level]),
      Nvec(param.n_vec[level]),
      n_vec_batch(param.n_vec_batch[level]),
      NblockOrtho(param.n_block_ortho[level]),
      blockOrthoTwoPass(param.block_ortho_two_pass[level]),
      B(B),
      nu_pre(param.nu_pre[level]),
      nu_post(param.nu_post[level]),
      smoother_tol(param.smoother_tol[level]),
      cycle_type(param.cycle_type[level]),
      global_reduction(param.global_reduction[level]),
      matResidual(matResidual),
      matSmooth(matSmooth),
      matSmoothSloppy(matSmoothSloppy),
      smoother(param.smoother[level]),
      coarse_grid_solution_type(param.coarse_grid_solution_type[level]),
      smoother_solve_type(param.smoother_solve_type[level]),
      location(param.location[level]),
      setup_location(param.setup_location[level]),
      mg_vec_partfile(param.mg_vec_partfile[level]),
      transfer_type(param.transfer_type[level]),
      setup_use_mma(param.setup_use_mma[level] == QUDA_BOOLEAN_TRUE),
      dslash_use_mma(param.dslash_use_mma[level] == QUDA_BOOLEAN_TRUE),
      transfer_use_mma(param.transfer_use_mma[level] == QUDA_BOOLEAN_TRUE)
    {
      // set the block size
      for (int i = 0; i < QUDA_MAX_DIM; i++) geoBlockSize[i] = param.geo_block_size[level][i];

      // set the smoother relaxation factor
      omega = param.omega[level];
    }

    MGParam(const MGParam &param, std::vector<ColorSpinorField> &B, DiracMatrix *matResidual, DiracMatrix *matSmooth,
            DiracMatrix *matSmoothSloppy, int level = 0) :
      SolverParam(param),
      mg_global(param.mg_global),
      level(level),
      Nlevel(param.Nlevel),
      spinBlockSize(param.mg_global.spin_block_size[level]),
      Nvec(param.mg_global.n_vec[level]),
      n_vec_batch(param.mg_global.n_vec_batch[level]),
      NblockOrtho(param.mg_global.n_block_ortho[level]),
      blockOrthoTwoPass(param.mg_global.block_ortho_two_pass[level]),
      coarse(param.coarse),
      fine(param.fine),
      B(B),
      nu_pre(param.mg_global.nu_pre[level]),
      nu_post(param.mg_global.nu_post[level]),
      smoother_tol(param.mg_global.smoother_tol[level]),
      cycle_type(param.mg_global.cycle_type[level]),
      global_reduction(param.mg_global.global_reduction[level]),
      matResidual(matResidual),
      matSmooth(matSmooth),
      matSmoothSloppy(matSmoothSloppy),
      smoother(param.mg_global.smoother[level]),
      coarse_grid_solution_type(param.mg_global.coarse_grid_solution_type[level]),
      smoother_solve_type(param.mg_global.smoother_solve_type[level]),
      location(param.mg_global.location[level]),
      setup_location(param.mg_global.setup_location[level]),
      mg_vec_partfile(param.mg_global.mg_vec_partfile[level]),
      transfer_type(param.mg_global.transfer_type[level]),
      setup_use_mma(param.mg_global.setup_use_mma[level] == QUDA_BOOLEAN_TRUE),
      dslash_use_mma(param.mg_global.dslash_use_mma[level] == QUDA_BOOLEAN_TRUE),
      transfer_use_mma(param.mg_global.transfer_use_mma[level] == QUDA_BOOLEAN_TRUE)
    {
      // set the block size
      for (int i = 0; i < QUDA_MAX_DIM; i++) geoBlockSize[i] = param.mg_global.geo_block_size[level][i];

      // set the smoother relaxation factor
      omega = param.mg_global.omega[level];
    }
  };

  /**
     Adaptive Multigrid solver
   */
  class MG : public Solver {

  public:
    /** Storage for the parameter struct for the coarse solver */
    SolverParam *param_coarse_solver = nullptr;

    /**
       @return The next coarser MG level, nullptr on the coarsest level. On a
       level with cycle_type VCYCLE (not the next-to-coarsest one) the coarse
       grid solve passes through to this level, param_coarse_solver is then
       nullptr.
     */
    MG *getCoarse() const { return coarse; }

  private:
    /** Local copy of the multigrid metadata */
    MGParam &param;

    /** This is the transfer operator that defines the prolongation and restriction operators */
    Transfer *transfer = nullptr;

    /** This tell to reset() if transfer needs to be rebuilt */
    bool resetTransfer = false;

    /** This is the smoother used */
    Solver *presmoother = nullptr;

    Solver *postsmoother = nullptr;

    /** Prefix label used for printf at this level */
    char prefix[128];

    /** Prefix label used for printf on next coarse level */
    char coarse_prefix[128];

    /** This is the next lower level */
    MG *coarse = nullptr;

    /** The coarse grid solver - this either points at "coarse" or a solver preconditioned by "coarse" */
    Solver *coarse_solver = nullptr;

    /** Storage for the parameter struct for the coarse grid */
    MGParam *param_coarse = nullptr;

    /** Storage for the parameter struct for the pre-smoother */
    SolverParam *param_presmooth = nullptr;

    /** Storage for the parameter struct for the post-smoother */
    SolverParam *param_postsmooth = nullptr;

    /** The coarse-grid representation of the null space vectors */
    std::vector<ColorSpinorField> B_coarse;

    /** Coarse residual vector set */
    std::vector<ColorSpinorField> r_coarse;

    /** Coarse solution vector set */
    std::vector<ColorSpinorField> x_coarse;

    /** Kahler-Dirac Xinv */
    std::shared_ptr<GaugeField> xInvKD;

    /** Kahler-Dirac Xinv, sloppy field */
    std::shared_ptr<GaugeField> xInvKD_sloppy;

    /** The fine operator used for computing inter-grid residuals */
    const Dirac *diracResidual = nullptr;

    /** The fine operator used for doing smoothing */
    const Dirac *diracSmoother = nullptr;

    /** The fine operator used for doing sloppy smoothing */
    const Dirac *diracSmootherSloppy = nullptr;

    /** The coarse operator used for computing inter-grid residuals */
    Dirac *diracCoarseResidual = nullptr;

    /** The coarse operator used for doing smoothing */
    Dirac *diracCoarseSmoother = nullptr;

    /** The coarse operator used for doing sloppy smoothing */
    Dirac *diracCoarseSmootherSloppy = nullptr;

    /** Wrapper for the residual coarse grid operator */
    DiracMatrix *matCoarseResidual = nullptr;

    /** Wrapper for the smoothing coarse grid operator */
    DiracMatrix *matCoarseSmoother = nullptr;

    /** Wrapper for the sloppy smoothing coarse grid operator */
    DiracMatrix *matCoarseSmootherSloppy = nullptr;

    /** Parallel hyper-cubic random number generator for generating null-space vectors */
    RNG *rng = nullptr;

    /**
       @brief Helper function called on entry to each MG function
       @param[in] level The level we working on
    */
    void pushLevel(int level) const;

    /**
       @brief Helper function called on exit to each MG member function
    */
    void popLevel() const;

  public:
    /**
       Constructor for MG class
       @param param MGParam struct that defines all meta data
    */
    MG(MGParam &param);

    /**
       Destructor for MG class. Frees any existing coarse grid MG
       instance
     */
    virtual ~MG();

    /**
       @return MG can solve non-Hermitian systems
     */
    bool hermitian() const final { return false; };

    /**
       @return Is an MG inverter
      */
    virtual QudaInverterType getInverterType() const final { return QUDA_MG_INVERTER; }

    /**
       @brief This method resets the solver, e.g., when a parameter has changed such as the mass.
       @param Whether we are refreshing the null-space components or just updating the operators
     */
    void reset(bool refresh=false);

    /** FIXME: remove again */
    void g5D(ColorSpinorField &out, const ColorSpinorField &in, std::vector<ColorSpinorField> &B);
    void check_evecs(std::vector<ColorSpinorField> &B);

    /**
       @brief This method only resets the KD operators with the updated fine links and rebuilds
              the KD inverse
     */
    void resetStaggeredKD(GaugeField *gauge_in, GaugeField *fat_gauge_in, GaugeField *long_gauge_in,
                          GaugeField *gauge_sloppy_in, GaugeField *fat_gauge_sloppy_in,
                          GaugeField *long_gauge_sloppy_in, double mass);

    /**
       @brief Dump the null-space vectors to disk.  Will recurse dumping all levels.
    */
    void dumpNullVectors() const;

    /**
       @brief Create the smoothers
    */
    void createSmoother();

    /**
       @brief Destroy the smoothers
    */
    void destroySmoother();

    /**
       @brief Create the coarse dirac operator
    */
    void createCoarseDirac();

    /**
       @brief Create the optimized KD operator
    */
    void createOptimizedKdDirac();

    /**
       @brief Create the solver wrapper
    */
    void createCoarseSolver();

    /**
       @brief Destroy the solver wrapper
    */
    void destroyCoarseSolver();

    /**
       @brief Verify the correctness of the MG method, optionally recursively
       starting from the top down.
       @details This method verifies the correctness of the MG method.  It checks:
       1. Null-space vectors are exactly preserved: v_k = P R v_k
       2. Any coarse vector is exactly preserved on the fine grid: eta_c = R P eta_c
       3. The emulated coarse Dirac operator matches the native one: D_c = R D P
       4. The preconditioned operator was correctly formulated: \hat{D}_c - X^{-1} D_c
       5. The normal operator is indeed normal: im(<x|D^\dag D|x>) < epsilon
       @param recursively[in] Whether or not to recursively verify coarser levels, default false
     */
    void verify(bool recursively = false);

    /**
       This applies the V-cycle to the residual vector returning the residual vector
       @param out The solution vector
       @param in The residual vector (or equivalently the right hand side vector)
     */
    void operator()(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in);

    /**
     * @brief      Apply the projection operator, i.e. prolongator after
     *             restrictor (P R)
     *
     * @param[out] out   The output vector
     * @param[in]  in    The input vector
     */
    void projector(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in);

    /**
     * @brief      Solve on a coarser level of this hierarchy and prolongate
     *             back, out = P_0 ... P_{d-1} A_d^{-1} R_{d-1} ... R_0 in
     *             (indices relative to this level, d = depth). No smoothing is
     *             applied on the levels in between. A_d^{-1} is the Krylov
     *             coarse solver of level d-1 (param_coarse_solver, the level
     *             must not pass through, i.e. cycle_type RECURSIVE or the
     *             next-to-coarsest level), with its current parameters. This
     *             allows one MG instance to provide the solves on several
     *             levels, e.g. for multigrid low-mode averaging.
     *
     * @param[out] out    The output vector (on this level)
     * @param[in]  in     The input vector (on this level)
     * @param[in]  depth  Number of levels below this one, depth >= 1
     */
    void solveAtDepth(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in, int depth);

    /**
     * @brief      The parameters of the coarse solver used by solveAtDepth(),
     *             nullptr if that level has none.
     *
     * @param[in]  depth  Number of levels below this one, depth >= 1
     */
    SolverParam *solverParamAtDepth(int depth);

    /**
     * @brief      Apply the coarse operator sandwiched by restrictor and
     *             prolongator (P \hat{D} R)
     *
     * @param[out] out   The output vector
     * @param[in]  in    The input vector
     */
    void coarse_operator(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in);

    /*
     * The stages of the MG-LMA level solve (see openQCD_qudaMGRestrict() and
     * friends in the openQCD interface): the cycle of operator() on this
     * level, split into pre-smoothing, restriction, coarse solve,
     * prolongation and post-smoothing, such that they can be applied (and
     * timed) separately. Applied in this order, they give the same result as
     * operator() (depth 1) or solveAtDepth() (depth >= 1, no smoothing).
     * depth is the number of levels below this one; the transfers of all
     * levels in between are applied on the full lattice, these levels need
     * coarse_grid_solution_type QUDA_MAT_SOLUTION.
     */

    /**
     * @brief      Parameters of a field on the level depth below this one
     *             (those of the coarse vectors of the level depth-1 below).
     *
     * @param[in]  depth  Number of levels below this one, depth >= 1
     */
    ColorSpinorParam coarseFieldParam(int depth) const;

    /**
     * @brief      out = R_{depth-1} ... R_0 in
     *
     * @param[out] out    Fields on the level depth below this one
     * @param[in]  in     Fields on this level
     * @param[in]  depth  Number of levels below this one, depth >= 1
     */
    void restrictToDepth(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in, int depth);

    /**
     * @brief      out = P_0 ... P_{depth-1} in, or out += P_0 ... P_{depth-1} in
     *             (accumulate, as operator() adds the coarse grid correction
     *             to the pre-smoothed solution).
     *
     * @param[in,out] out         Fields on this level
     * @param[in]     in          Fields on the level depth below this one
     * @param[in]     depth       Number of levels below this one, depth >= 1
     * @param[in]     accumulate  Add to out instead of overwriting it
     */
    void prolongFromDepth(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in, int depth,
                          bool accumulate);

    /**
     * @brief      The coarse grid solve of the level depth-1 below this one
     *             (its coarse_solver with its current parameters; on a level
     *             with cycle_type VCYCLE this is the cycle of the next level).
     *             out is the initial guess if the solver uses one.
     *
     * @param[in,out] out    Solutions on the level depth below this one
     * @param[in]     in     Sources on the level depth below this one
     * @param[in]     depth  Number of levels below this one, depth >= 1
     */
    void coarseSolveAtDepth(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in, int depth);

    /**
     * @brief      The coarse operator (matCoarseResidual) of the level depth-1
     *             below this one, i.e. the operator on the level depth below.
     *
     * @param[out] out    Fields on the level depth below this one
     * @param[in]  in     Fields on the level depth below this one
     * @param[in]  depth  Number of levels below this one, depth >= 1
     */
    void coarseOpAtDepth(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in, int depth);

    /**
     * @brief      The pre-smoothing of operator() on this level: x = S_pre b
     *             and the residual r that operator() restricts. Without a
     *             pre-smoother x is not touched and r = b.
     *
     * @param[out] x  The pre-smoothed solutions
     * @param[in]  b  The sources (full lattice)
     * @param[out] r  The residuals to restrict
     */
    void presmooth(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b,
                   cvector_ref<ColorSpinorField> &r);

    /**
     * @brief      The post-smoothing of operator() on this level, x is the
     *             initial guess (the coarse grid corrected solution). Without
     *             a post-smoother x is not touched.
     *
     * @param[in,out] x  The solutions
     * @param[in]     b  The sources (full lattice), as passed to presmooth()
     */
    void postsmooth(cvector_ref<ColorSpinorField> &x, cvector_ref<const ColorSpinorField> &b);

    /** @return Whether this level has a pre-smoother (nu_pre > 0) */
    bool hasPresmoother() const { return presmoother != nullptr; }

    /** @return Whether this level has a post-smoother (nu_post > 0) */
    bool hasPostsmoother() const { return postsmoother != nullptr; }

    /**
       @brief Load the null space vectors in from file
       @param B Loaded null-space vectors (pre-allocated)
    */
    void loadVectors(cvector_ref<ColorSpinorField> &B);

    /**
       @brief Save the null space vectors in from file
       @param B Save null-space vectors from here
    */
    void saveVectors(cvector_ref<const ColorSpinorField> &B) const;

    /**
       @brief Generate the null-space vectors
       @param B Generated null-space vectors
       @param refresh Whether we refreshing pre-exising vectors or starting afresh
    */
    void generateNullVectors(std::vector<ColorSpinorField> &B, bool refresh = false);

    /**
       @brief Use Null-space vectors from vec_copy_in property
       @param B Null-space vectors
    */
    void copyInVectors(std::vector<ColorSpinorField> &B);

    /**
       @brief Store Null-space vectors in vec_copy_out property
       @param B Null-space vectors
    */
    void copyOutVectors(std::vector<ColorSpinorField> &B);

    /**
       @brief Generate lowest eigenvectors
    */
    void generateEigenVectors();

    /**
       @brief Build free-field null-space vectors
       @param B Free-field null-space vectors
    */
    void buildFreeVectors(std::vector<ColorSpinorField> &B);

    /**
      @brief Return if we're on a fine grid right now
    */
    bool is_fine_grid() const
    {

      // Check if we're on a KD fine grid
      bool kd_nearnull_gen = ((param.level == 1)
                              && (param.mg_global.transfer_type[0] == QUDA_TRANSFER_OPTIMIZED_KD
                                  || param.mg_global.transfer_type[0] == QUDA_TRANSFER_OPTIMIZED_KD_DROP_LONG));

      return (param.level == 0 || kd_nearnull_gen);
    }

  private:
    /**
     * @brief      Prepare for operator application on coarse levels
     */
    void prepare();
  };

  /**
     @brief Apply the coarse dslash stencil.  This single driver
     accounts for all variations with and without the clover field,
     with and without dslash, and both single and full parity fields.
     This function is where the number of colors are queried and the
     appropriate template is called.
     @param[out] out The result vector
     @param[in] inA The first input vector
     @param[in] inB The second input vector
     @param[in] Y Coarse link field
     @param[in] X Coarse clover field
     @param[in] kappa Scaling parameter
     @param[in] parity Parity of the field (if single parity)
     @param[in] dslash Are we applying dslash?
     @param[in] clover Are we applying clover?
     @param[in] dagger Apply dagger operator?
     @param[in] commDim Which dimensions are partitioned?
     @param[in] halo_precision What precision to use for the halos (if QUDA_INVALID_PRECISION, use field precision)
   */
  void ApplyCoarse(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &inA,
                   cvector_ref<const ColorSpinorField> &inB, const GaugeField &Y, const GaugeField &X, double kappa,
                   int parity = QUDA_INVALID_PARITY, bool dslash = true, bool clover = true, bool dagger = false,
                   const int *commDim = 0, QudaPrecision halo_precision = QUDA_INVALID_PRECISION, bool use_mma = false);

  /**
     @brief Apply the coarse dslash stencil.  This single driver
     accounts for all variations with and without the clover field,
     with and without dslash, and both single and full parity fields
     This template function requires that the dagger and number of
     colors templates have been instantiated.
     @param[out] out The result vector
     @param[in] inA The first input vector
     @param[in] inB The second input vector
     @param[in] Y Coarse link field
     @param[in] X Coarse clover field
     @param[in] kappa Scaling parameter
     @param[in] parity Parity of the field (if single parity)
     @param[in] dslash Are we applying dslash?
     @param[in] clover Are we applying clover?
     @param[in] dagger Apply dagger operator?
     @param[in] commDim Which dimensions are partitioned?
     @param[in] halo_precision What precision to use for the halos (if QUDA_INVALID_PRECISION, use field precision)
   */
  template <bool dagger, int coarseColor>
  void ApplyCoarse(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &inA,
                   cvector_ref<const ColorSpinorField> &inB, const GaugeField &Y, const GaugeField &X, double kappa,
                   int parity, bool dslash, bool clover, const int *commDim, QudaPrecision halo_precision);

  /**
     @brief Apply the coarse dslash stencil with MMA.  This single driver
     accounts for all variations with and without the clover field,
     with and without dslash, and both single and full parity fields
     This template function requires that the dagger and number of
     colors templates have been instantiated.
     @param[out] out The result vector
     @param[in] inA The first input vector
     @param[in] inB The second input vector
     @param[in] Y Coarse link field
     @param[in] X Coarse clover field
     @param[in] kappa Scaling parameter
     @param[in] parity Parity of the field (if single parity)
     @param[in] dslash Are we applying dslash?
     @param[in] clover Are we applying clover?
     @param[in] dagger Apply dagger operator?
     @param[in] commDim Which dimensions are partitioned?
     @param[in] halo_precision What precision to use for the halos (if QUDA_INVALID_PRECISION, use field precision)
   */
  template <bool dagger, int coarseColor, int nVec>
  void ApplyCoarseMma(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &inA,
                      cvector_ref<const ColorSpinorField> &inB, const GaugeField &Y, const GaugeField &X, double kappa,
                      int parity, bool dslash, bool clover, const int *commDim, QudaPrecision halo_precision);

  /**
     @brief Coarse operator construction from a fine-grid operator (Wilson / Clover)
     @param Y[out] Coarse link field
     @param X[out] Coarse clover field
     @param T[in] Transfer operator that defines the coarse space
     @param gauge[in] Gauge field from fine grid
     @param clover[in] Clover field on fine grid (optional)
     @param kappa[in] Kappa parameter
     @param mass[in] Mass parameter
     @param mu[in] Mu parameter (set to non-zero for twisted-mass/twisted-clover)
     @param mu_factor[in] Multiplicative factor for the mu parameter
     @param matpc[in] The type of even-odd preconditioned fine-grid
     operator we are constructing the coarse grid operator from.  If
     matpc==QUDA_MATPC_INVALID then we assume the operator is not
     even-odd preconditioned and we coarsen the full operator.
   */
  void CoarseOp(GaugeField &Y, GaugeField &X, const Transfer &T, const GaugeField &gauge, const CloverField *clover,
                double kappa, double mass, double mu, double mu_factor, QudaDiracType dirac, QudaMatPCType matpc);

  /**
     @brief Coarse operator construction from a fine-grid operator
     (Wilson / Clover).  This template function requires the fine and
     coarse colors templates to be instantiated.
     @param Y[out] Coarse link field
     @param X[out] Coarse clover field
     @param T[in] Transfer operator that defines the coarse space
     @param gauge[in] Gauge field from fine grid
     @param clover[in] Clover field on fine grid (optional)
     @param kappa[in] Kappa parameter
     @param mass[in] Mass parameter
     @param mu[in] Mu parameter (set to non-zero for twisted-mass/twisted-clover)
     @param mu_factor[in] Multiplicative factor for the mu parameter
     @param matpc[in] The type of even-odd preconditioned fine-grid
     operator we are constructing the coarse grid operator from.  If
     matpc==QUDA_MATPC_INVALID then we assume the operator is not
     even-odd preconditioned and we coarsen the full operator.
   */
  template <int fineColor, int coarseColor>
  void CoarseOp(GaugeField &Y, GaugeField &X, const Transfer &T, const GaugeField &gauge, const CloverField *clover,
                double kappa, double mass, double mu, double mu_factor, QudaDiracType dirac, QudaMatPCType matpc);

  /**
     @brief Coarse operator construction from a fine-grid operator (Staggered)
     @param Y[out] Coarse link field
     @param X[out] Coarse clover field
     @param T[in] Transfer operator that defines the coarse space
     @param gauge[in] Gauge field from fine grid
     @param longGauge[in] Long link field in case of HISQ operator
     @param XinvKD[in] Inverse Kahler-Dirac block
     @param mass[in] Mass parameter
     @param allow_truncation[in] Whether or not we can drop the long links for small aggregation dimensions
     @param dirac[in] fine Dirac operator type
     @param matpc[in] The type of even-odd preconditioned fine-grid
     operator we are constructing the coarse grid operator from.
     For staggered, should always be QUDA_MATPC_INVALID.
   */
  void StaggeredCoarseOp(GaugeField &Y, GaugeField &X, const Transfer &T, const GaugeField &gauge,
                         const GaugeField &longGauge, const GaugeField &XinvKD, double mass, bool allow_truncation,
                         QudaDiracType dirac, QudaMatPCType matpc);

  template <int fineColor, int coarseColor>
  void StaggeredCoarseOp(GaugeField &Y, GaugeField &X, const Transfer &T, const GaugeField &gauge,
                         const GaugeField &longGauge, const GaugeField &XinvKD, double mass, bool allow_truncation,
                         QudaDiracType dirac, QudaMatPCType matpc);

  /**
     @brief Coarse operator construction from an intermediate-grid operator (Coarse)
     @param Y[out] Coarse link field
     @param X[out] Coarse clover field
     @param T[in] Transfer operator that defines the new coarse space
     @param gauge[in] Link field from fine grid
     @param clover[in] Clover field on fine grid
     @param cloverInv[in] Clover inverse field on fine grid
     @param kappa[in] Kappa parameter
     @param mass[in] Mass parameter
     @param mu[in] Mu parameter (set to non-zero for twisted-mass/twisted-clover)
     @param mu_factor[in] Multiplicative factor for the mu parameter
     @param matpc[in] The type of even-odd preconditioned fine-grid
     operator we are constructing the coarse grid operator from.  If
     matpc==QUDA_MATPC_INVALID then we assume the operator is not
     even-odd preconditioned and we coarsen the full operator.
     @param need_bidirectional[in] Whether or not we need to force a bi-directional
     build, even if the given level isn't preconditioned---if any previous level is
     preconditioned, we've violated that symmetry.
     @param use_mma[in] Whether or not use MMA (tensor core) to do the calculation, default to false
   */
  void CoarseCoarseOp(GaugeField &Y, GaugeField &X, const Transfer &T, const GaugeField &gauge, const GaugeField &clover,
                      const GaugeField &cloverInv, double kappa, double mass, double mu, double mu_factor,
                      QudaDiracType dirac, QudaMatPCType matpc, bool need_bidirectional, bool use_mma = false);

  /**
     @brief Coarse operator construction from an intermediate-grid
     operator (Coarse).  This template function requires the fine and
     coarse colors templates to be instantiated, as well whether we
     are using mma or not.

     @param Y[out] Coarse link field
     @param X[out] Coarse clover field
     @param T[in] Transfer operator that defines the new coarse space
     @param gauge[in] Link field from fine grid
     @param clover[in] Clover field on fine grid
     @param cloverInv[in] Clover inverse field on fine grid
     @param kappa[in] Kappa parameter
     @param mass[in] Mass parameter
     @param mu[in] Mu parameter (set to non-zero for twisted-mass/twisted-clover)
     @param mu_factor[in] Multiplicative factor for the mu parameter
     @param matpc[in] The type of even-odd preconditioned fine-grid
     operator we are constructing the coarse grid operator from.  If
     matpc==QUDA_MATPC_INVALID then we assume the operator is not
     even-odd preconditioned and we coarsen the full operator.
     @param need_bidirectional[in] Whether or not we need to force a bi-directional
     build, even if the given level isn't preconditioned---if any previous level is
     preconditioned, we've violated that symmetry.
     @param use_mma[in] Whether or not use MMA (tensor core) to do the calculation, default to false
   */
  template <int fineColor, int coarseColor, bool mma>
  void CoarseCoarseOp(GaugeField &Y, GaugeField &X, const Transfer &T, const GaugeField &gauge,
                      const GaugeField &clover, const GaugeField &cloverInv, double kappa, double mass, double mu,
                      double mu_factor, QudaDiracType dirac, QudaMatPCType matpc, bool need_bidirectional);

  /**
     @brief Calculate preconditioned coarse links and coarse clover inverse field
     @param Yhat[out] Preconditioned coarse link field
     @param Xinv[out] Coarse clover inverse field
     @param Y[in] Coarse link field
     @param X[in] Coarse clover field
     @param use_mma[in] Whether or not use MMA (tensor core) to do the calculation, default to false
   */
  void calculateYhat(GaugeField &Yhat, GaugeField &Xinv, const GaugeField &Y, const GaugeField &X, bool use_mma = false);

  /**
     @brief Calculate preconditioned coarse links and coarse clover
     inverse field.  Requires the number of colors to have been
     instantiated.
     @param Yhat[out] Preconditioned coarse link field
     @param Xinv[out] Coarse clover inverse field
     @param Y[in] Coarse link field
     @param X[in] Coarse clover field
     @param use_mma[in] Whether or not use MMA (tensor core) to do the calculation, default to false
   */
  template <int Nc>
  void calculateYhat(GaugeField &Yhat, GaugeField &Xinv, const GaugeField &Y, const GaugeField &X, bool use_mma = false);

  /**
     This is an object that captures an entire MG preconditioner
     state.  A bit of a hack at the moment, this is used to allow us
     to store and reuse the mg solver between solves.  This is use by
     the newMultigridQuda and destroyMultigridQuda interface functions.
   */
  struct multigrid_solver {
    Dirac *d;
    Dirac *dSmooth;
    Dirac *dSmoothSloppy;

    DiracM *m;
    DiracM *mSmooth;
    DiracM *mSmoothSloppy;

    std::vector<ColorSpinorField> B;

    MGParam *mgParam;

    MG *mg;

    multigrid_solver(QudaMultigridParam &mg_param);

    virtual ~multigrid_solver()
    {
      getProfile().TPSTART(QUDA_PROFILE_FREE);
      if (mg) delete mg;

      if (mgParam) delete mgParam;

      if (m) delete m;
      if (mSmooth) delete mSmooth;
      if (mSmoothSloppy) delete mSmoothSloppy;

      if (d) delete d;
      if (dSmooth) delete dSmooth;
      if (dSmoothSloppy && dSmoothSloppy != dSmooth) delete dSmoothSloppy;
      getProfile().TPSTOP(QUDA_PROFILE_FREE);
    }
  };

} // namespace quda
