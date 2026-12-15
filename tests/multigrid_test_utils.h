#pragma once

/**
   @file multigrid_test_utils.h
   @brief Shared helpers for the multigrid gtest drivers (multigrid_test and staggered_multigrid_test)
*/

#include <algorithm>
#include <functional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <blas_quda.h>
#include <command_line_params.h>
#include <color_spinor_field.h>
#include <comm_quda.h>
#include <dirac_quda.h>
#include <multigrid.h>
#include <multigrid_check.h>
#include <quda_arch.h>
#include <random_quda.h>
#include <transfer.h>
#include <util_quda.h>

// The null-space (Nvec) and multi-rhs sizes, and the precisions (a bitmask of bytes per real), this build
// instantiates, passed from CMake
#if !defined(MG_TEST_NVEC_LIST) || !defined(MG_TEST_MRHS_LIST) || !defined(MG_TEST_PRECISION)
#error "MG_TEST_NVEC_LIST, MG_TEST_MRHS_LIST and MG_TEST_PRECISION must be defined (see tests/CMakeLists.txt)"
#endif

/**
   @brief Skip the current test, printing the reason (the gtest bundled with QUDA does not report skip messages)
*/
#define MG_TEST_SKIP(reason)                                                                                           \
  do {                                                                                                                 \
    std::string reason_ = (reason);                                                                                    \
    printfQuda("Skipping: %s\n", reason_.c_str());                                                                     \
    GTEST_SKIP() << reason_;                                                                                           \
  } while (0)

namespace quda
{

  /**
     @brief Test-only access to the internals of an MG level.  MG declares this struct a friend, so the tests can
     run the multigrid_check functions on a live hierarchy and report every deviation, rather than relying on
     MG::verify erroring out on the first failure.
  */
  struct mg_test_access {
    /** @return The top-level MG object owned by a handle returned from newMultigridQuda */
    static MG &top(void *mg_handle) { return *static_cast<multigrid_solver *>(mg_handle)->mg; }

    /** @return The next coarser MG level */
    static MG *coarse(MG &mg) { return mg.coarse; }

    /** @return The parameters of this MG level */
    static const MGParam &param(const MG &mg) { return mg.param; }

    /** @return The transfer operator between this level and the next coarser one */
    static Transfer &transfer(MG &mg) { return *mg.transfer; }

    /** @return The next coarser level's operator, as used for the coarse-grid residual */
    static const Dirac &coarse_residual(const MG &mg) { return *mg.diracCoarseResidual; }

    /** @return The next coarser level's smoother operator (preconditioned if that level's smoother is) */
    static const Dirac &coarse_smoother(const MG &mg) { return *mg.diracCoarseSmoother; }

    /**
       @brief Run multigrid_check::check_level on one level, with the same operators MG::verify uses
       @param[in] mg The level to check
       @param[in,out] rng Random number generator for the test vectors
       @return The result of each check
    */
    static std::vector<multigrid_check::result> check_level(const MG &mg, RNG &rng)
    {
      return multigrid_check::check_level(mg.param, *mg.transfer, *mg.diracResidual, *mg.diracSmoother,
                                          *mg.diracCoarseResidual, *mg.diracCoarseSmoother, rng);
    }
  };

} // namespace quda

namespace mg_test
{

  /**
     @brief Whether a level's transfer is by aggregation (as opposed to a Kahler-Dirac transform, which has no MMA
     variant)
  */
  inline bool is_aggregation(QudaTransferType type)
  {
    return type != QUDA_TRANSFER_COARSE_KD && type != QUDA_TRANSFER_OPTIMIZED_KD
      && type != QUDA_TRANSFER_OPTIMIZED_KD_DROP_LONG;
  }

  /** @return The null-space sizes (coarse colors) this build instantiates */
  inline const std::vector<int> &nvec_list()
  {
    static const std::vector<int> list = {MG_TEST_NVEC_LIST};
    return list;
  }

  /**
     @brief The two null-space sizes the varying-nvec tests use, chosen from those the build instantiates, ignoring
     those below 16 (the free-field size 6, say): the base is 24 if instantiated, else the smallest, and the larger is
     the next instantiated size above it.  So 6,24,32 gives 24 and 32, and 24,64,96 gives 24 and 64.
     @return The base and larger sizes, or {0, 0} if there is no usable size above the base
  */
  inline std::pair<int, int> nvec_pair()
  {
    std::vector<int> sizes;
    for (int n : nvec_list())
      if (n >= 16) sizes.push_back(n);
    std::sort(sizes.begin(), sizes.end());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
    auto base = std::find(sizes.begin(), sizes.end(), 24);
    if (base == sizes.end()) base = sizes.begin();
    if (base == sizes.end() || base + 1 == sizes.end()) return {0, 0};
    return {*base, *(base + 1)};
  }

  /** @return The multi-rhs sizes the MMA kernels are instantiated for, in increasing order (empty without MMA) */
  inline const std::vector<int> &mrhs_list()
  {
    static const std::vector<int> list = [] {
      std::vector<int> l = {MG_TEST_MRHS_LIST};
      std::sort(l.begin(), l.end());
      return l;
    }();
    return list;
  }

  /** @return Whether this build instantiates a precision (QudaPrecision is the number of bytes per real) */
  constexpr bool precision_enabled(QudaPrecision prec) { return (MG_TEST_PRECISION & static_cast<int>(prec)) != 0; }

  /**
     @brief Batch sizes that land on either side of each instantiated multi-rhs size: min_size, and each size m and
     m + 1 (16 and 17 when none is instantiated, to still exercise batches without MMA)
     @param[in] min_size The smallest batch to test
  */
  inline std::vector<size_t> mrhs_batch_sizes(size_t min_size)
  {
    std::vector<size_t> sizes = {min_size};
    for (int m : mrhs_list().empty() ? std::vector<int> {16} : mrhs_list()) {
      sizes.push_back(m);
      sizes.push_back(m + 1);
    }
    std::sort(sizes.begin(), sizes.end());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
    sizes.erase(std::remove_if(sizes.begin(), sizes.end(), [&](size_t n) { return n < min_size; }), sizes.end());
    return sizes;
  }

  /**
     @return Empty if every aggregation level's null-space size is instantiated, else why not, so a test can skip
     rather than abort when a size is overridden from the command line
  */
  inline std::string uninstantiated_nvec(const QudaMultigridParam &param)
  {
    for (int i = 0; i < param.n_level - 1; i++) {
      if (!is_aggregation(param.transfer_type[i])) continue;
      const auto &list = nvec_list();
      if (std::find(list.begin(), list.end(), param.n_vec[i]) == list.end())
        return "nvec[" + std::to_string(i) + "] = " + std::to_string(param.n_vec[i]) + " is not instantiated";
    }
    return "";
  }

  /**
     @brief Run check_level on every level of an MG hierarchy, reporting each deviation through gtest
     @param[in] mg_handle Handle returned by newMultigridQuda
  */
  inline void expect_hierarchy_ok(void *mg_handle)
  {
    // the coarsest level is also an MG object, but has no transfer operator to check
    quda::MG *mg = &quda::mg_test_access::top(mg_handle);
    for (int level = 0; level < quda::mg_test_access::param(*mg).Nlevel - 1; level++) {
      if (level > 0) mg = quda::mg_test_access::coarse(*mg);
      const auto &param = quda::mg_test_access::param(*mg);
      SCOPED_TRACE("level " + std::to_string(level));
      quda::RNG rng(param.B[0], 1234); // as MG::verify uses
      for (const auto &r : quda::mg_test_access::check_level(*mg, rng)) {
        bool fail = quda::multigrid_check::exceeds(r.deviation, r.tol);
        if (r.required)
          EXPECT_FALSE(fail) << r.name << ": deviation " << r.deviation << " > " << r.tol;
        else if (fail)
          printfQuda("level %d %s: deviation %e > %e (informational)\n", level, r.name.c_str(), r.deviation, r.tol);
      }
    }
  }

  /**
     @brief Call f(level, mg) for each level of an MG hierarchy that has a coarser level
     @param[in] mg_handle Handle returned by newMultigridQuda
  */
  template <typename F> void for_each_coarsening(void *mg_handle, F &&f)
  {
    quda::MG *mg = &quda::mg_test_access::top(mg_handle);
    for (int level = 0; level < quda::mg_test_access::param(*mg).Nlevel - 1; level++) {
      if (level > 0) mg = quda::mg_test_access::coarse(*mg);
      f(level, *mg);
    }
  }

  /**
     @brief Fine and coarse field parameters for a level, as multigrid_check::check_level uses
  */
  inline std::pair<quda::ColorSpinorParam, quda::ColorSpinorParam> level_field_params(const quda::MGParam &param)
  {
    auto prec = param.mg_global.invert_param->cuda_prec_sloppy;
    quda::ColorSpinorParam fine(param.B[0]);
    fine.create = QUDA_NULL_FIELD_CREATE;
    fine.setPrecision(prec, QUDA_INVALID_PRECISION, fine.location == QUDA_CUDA_FIELD_LOCATION);
    fine.gammaBasis
      = (param.level > 0 || param.B[0].Nspin() == 1) ? QUDA_DEGRAND_ROSSI_GAMMA_BASIS : QUDA_UKQCD_GAMMA_BASIS;
    quda::ColorSpinorParam coarse(param.B[0].create_coarse(param.geoBlockSize, param.spinBlockSize, param.Nvec, prec,
                                                           param.mg_global.location[param.level + 1]));
    coarse.create = QUDA_NULL_FIELD_CREATE;
    return {fine, coarse};
  }

  /**
     @brief A set of n Gaussian random fields
  */
  inline std::vector<quda::ColorSpinorField> random_fields(const quda::ColorSpinorParam &param, size_t n,
                                                           quda::RNG &rng)
  {
    std::vector<quda::ColorSpinorField> v(n);
    for (auto &f : v) {
      f = quda::ColorSpinorField(param);
      spinorNoise(f, rng, QUDA_NOISE_GAUSS);
    }
    return v;
  }

  /**
     @brief A set of n zero fields
  */
  inline std::vector<quda::ColorSpinorField> zero_fields(const quda::ColorSpinorParam &param, size_t n)
  {
    quda::ColorSpinorParam p(param);
    p.create = QUDA_ZERO_FIELD_CREATE;
    std::vector<quda::ColorSpinorField> v(n);
    for (auto &f : v) f = quda::ColorSpinorField(p);
    return v;
  }

  /**
     @brief Expect each test[i] to match ref[i] to within tol, in relative L2 norm.  test is overwritten.
  */
  inline void expect_fields_match(quda::cvector_ref<const quda::ColorSpinorField> &ref,
                                  quda::cvector_ref<quda::ColorSpinorField> &test, double tol, const std::string &what)
  {
    auto ref_norm = quda::blas::norm2(ref);
    auto diff = quda::blas::xmyNorm(ref, test);
    for (auto i = 0u; i < ref.size(); i++) {
      // the norms are real_t, which may be quad precision
      double dev = static_cast<double>(ref_norm[i] > 0.0 ? quda::sqrt(diff[i] / ref_norm[i]) : quda::sqrt(diff[i]));
      EXPECT_FALSE(quda::multigrid_check::exceeds(dev, tol))
        << what << ", vector " << i << " of " << ref.size() << ": relative deviation " << dev << " > " << tol;
    }
  }

  /**
     @brief On every level that uses the MMA transfer, expect the MMA prolongator and restrictor to match the
     native ones, for batches of each size in n_batch, on full fields and, if the next level is preconditioned
     (so MG transfers single-parity fields), on single-parity fields
     @param[in] mg_handle Handle returned by newMultigridQuda
     @param[in] n_batch The batch sizes to test
  */
  inline void expect_mma_transfer_matches(void *mg_handle, const std::vector<size_t> &n_batch)
  {
    int n_tested = 0;
    for_each_coarsening(mg_handle, [&](int level, quda::MG &mg) {
      const auto &param = quda::mg_test_access::param(mg);
      if (!param.mg_global.transfer_use_mma[level]) return;
      n_tested++;
      auto &T = quda::mg_test_access::transfer(mg);
      auto [fine_param, coarse_param] = level_field_params(param);
      double tol = quda::multigrid_check::tolerance(fine_param.Precision());

      std::vector<QudaSiteSubset> subsets = {QUDA_FULL_SITE_SUBSET};
      if (param.coarse_grid_solution_type == QUDA_MATPC_SOLUTION) subsets.push_back(QUDA_PARITY_SITE_SUBSET);
      auto matpc = param.mg_global.invert_param->matpc_type;
      auto parity = (matpc == QUDA_MATPC_EVEN_EVEN || matpc == QUDA_MATPC_EVEN_EVEN_ASYMMETRIC) ? QUDA_EVEN_PARITY :
                                                                                                QUDA_ODD_PARITY;

      quda::RNG rng(param.B[0], 4321);
      for (auto subset : subsets) {
        T.setSiteSubset(subset, parity);
        for (auto n : n_batch) {
          SCOPED_TRACE("level " + std::to_string(level) + ", " + (subset == QUDA_FULL_SITE_SUBSET ? "full" : "parity")
                       + " fields, batch " + std::to_string(n));
          auto fine_in = random_fields(fine_param, n, rng);
          auto coarse_in = random_fields(coarse_param, n, rng);
          auto fine_mma = zero_fields(fine_param, n);
          auto fine_ref = zero_fields(fine_param, n);
          auto coarse_mma = zero_fields(coarse_param, n);
          auto coarse_ref = zero_fields(coarse_param, n);

          auto sub = [&](std::vector<quda::ColorSpinorField> &v) -> quda::vector_ref<quda::ColorSpinorField> {
            if (subset == QUDA_FULL_SITE_SUBSET) return v;
            return quda::make_parity_subset(v, parity);
          };

          T.set_use_mma(true);
          T.R(coarse_mma, sub(fine_in));
          T.P(sub(fine_mma), coarse_in);
          T.set_use_mma(false);
          T.R(coarse_ref, sub(fine_in));
          T.P(sub(fine_ref), coarse_in);
          T.set_use_mma(true);

          expect_fields_match(coarse_ref, coarse_mma, tol, "restrictor");
          expect_fields_match(sub(fine_ref), sub(fine_mma), tol, "prolongator");
        }
      }
      T.setSiteSubset(QUDA_FULL_SITE_SUBSET, QUDA_INVALID_PARITY); // as left by setup
    });
    if (n_tested == 0) MG_TEST_SKIP("no level uses the MMA transfer");
  }

  /**
     @brief On every coarse level that uses the MMA dslash, expect the operator applied to a batch of fields (which
     takes the MMA path) to match it applied to each field in turn (which does not), for each batch size in n_batch.
     Both the residual operator and, if preconditioned, the smoother operator are checked.
     @param[in] mg_handle Handle returned by newMultigridQuda
     @param[in] n_batch The batch sizes to test
  */
  inline void expect_mma_dslash_matches(void *mg_handle, const std::vector<size_t> &n_batch)
  {
    int n_tested = 0;
    for_each_coarsening(mg_handle, [&](int level, quda::MG &mg) {
      const auto &param = quda::mg_test_access::param(mg);
      if (!param.mg_global.dslash_use_mma[level + 1]) return;
      n_tested++;
      auto coarse_param = level_field_params(param).second;
      double tol = quda::multigrid_check::tolerance(coarse_param.Precision());

      std::vector<std::pair<const quda::Dirac *, const char *>> ops
        = {{&quda::mg_test_access::coarse_residual(mg), "residual operator"}};
      const auto &smoother = quda::mg_test_access::coarse_smoother(mg);
      if (smoother.getDiracType() == QUDA_COARSEPC_DIRAC) ops.push_back({&smoother, "preconditioned operator"});

      quda::RNG rng(param.B[0], 5678);
      for (auto [op, name] : ops) {
        bool pc = op->getDiracType() == QUDA_COARSEPC_DIRAC;
        for (auto n : n_batch) {
          SCOPED_TRACE("level " + std::to_string(level + 1) + " " + name + ", batch " + std::to_string(n));
          auto in = random_fields(coarse_param, n, rng);
          auto out_batch = zero_fields(coarse_param, n);
          auto out_single = zero_fields(coarse_param, n);
          auto sub = [&](std::vector<quda::ColorSpinorField> &v) -> quda::vector_ref<quda::ColorSpinorField> {
            if (!pc) return v;
            return quda::make_parity_subset(v, QUDA_EVEN_PARITY);
          };

          op->M(sub(out_batch), sub(in));
          for (auto i = 0u; i < n; i++) op->M(sub(out_single)[i], sub(in)[i]);
          expect_fields_match(sub(out_single), sub(out_batch), tol, name);
        }
      }
    });
    if (n_tested == 0) MG_TEST_SKIP("no coarse level uses the MMA dslash");
  }

  /**
     @brief Which MMA features a test enables
  */
  enum class mma_mode {
    none,              /** no MMA dslash, transfer or collapse (the setup uses MMA as by default) */
    mma,               /** MMA dslash on every coarse level, and MMA transfer on every aggregation level */
    collapse_coarsest, /** as mma, and collapse the multi-rhs onto packed fields on the coarsest level */
    collapse_all       /** as mma, and collapse on every level where it is supported */
  };

  /** @return The name of an MMA mode, for test messages */
  inline std::string to_string(mma_mode mode)
  {
    switch (mode) {
    case mma_mode::none: return "none";
    case mma_mode::mma: return "mma";
    case mma_mode::collapse_coarsest: return "collapse_coarsest";
    case mma_mode::collapse_all: return "collapse_all";
    }
    return "invalid";
  }

  /**
     @brief A batch-solve test's parameters: the MMA features, the number of sources, and whether to deflate the
     coarsest solve (see deflate_coarsest)
  */
  using batch_solve_param = std::tuple<mma_mode, size_t, bool>;

  /** @return The name of a batch-solve test, e.g., collapse_all_nsrc17_deflated */
  inline std::string batch_solve_name(const ::testing::TestParamInfo<batch_solve_param> &info)
  {
    auto [mode, nsrc, deflate] = info.param;
    return to_string(mode) + "_nsrc" + std::to_string(nsrc) + (deflate ? "_deflated" : "");
  }

  /**
     @brief Enable the MMA features of a mode.  The collapse modes enable collapse on each level where the parameter
     checks allow it: the transfer from the next finer level, and to the next coarser level if any, must use MMA.
     @param[in,out] param The multigrid parameters to modify
     @param[in] mode The features to enable
     @return False if the mode is redundant for this hierarchy (collapse_all collapses only the coarsest level), or
     not possible (no level can be collapsed), in which case the test can be skipped
  */
  inline bool set_mma(QudaMultigridParam &param, mma_mode mode)
  {
    int n_level = param.n_level;
    for (int i = 0; i < n_level; i++) {
      bool mma = mode != mma_mode::none;
      param.dslash_use_mma[i] = (mma && i > 0) ? QUDA_BOOLEAN_TRUE : QUDA_BOOLEAN_FALSE;
      param.transfer_use_mma[i] = (mma && i < n_level - 1 && is_aggregation(param.transfer_type[i])) ?
        QUDA_BOOLEAN_TRUE :
        QUDA_BOOLEAN_FALSE;
      param.collapse_mrhs[i] = false;
    }
    if (mode == mma_mode::none || mode == mma_mode::mma) return true;

    auto can_collapse = [&](int i) {
      return i > 0 && param.transfer_use_mma[i - 1] && (i == n_level - 1 || param.transfer_use_mma[i]);
    };
    int n_collapsed = 0;
    for (int i = mode == mma_mode::collapse_all ? 1 : n_level - 1; i < n_level; i++) {
      if (can_collapse(i)) {
        param.collapse_mrhs[i] = true;
        n_collapsed++;
      }
    }
    if (mode == mma_mode::collapse_all) return n_collapsed > 1;
    return n_collapsed > 0;
  }

  /**
     @brief Run a statement with errorQuda in throw mode and report whether it raised a quda::error whose message
     contains a given string (so a test cannot pass on an unrelated error).  All ranks must agree on the outcome:
     if they do not, a later collective could deadlock, so that is reported as a failure.  Only use this for
     errors that are raised identically on all ranks before any communication.

     Note that unwinding skips any pop of state pushed by the interface function (e.g., pushVerbosity), so the
     verbosity is restored here.
  */
  inline ::testing::AssertionResult raises_quda_error(const std::function<void()> &statement, const char *text,
                                                      const std::string &match)
  {
    bool prev = quda::get_error_throw();
    auto verbosity = getVerbosity();
    quda::set_error_throw(true);

    bool thrown = false;
    std::string what;
    try {
      statement();
    } catch (const quda::error &e) {
      thrown = true;
      what = e.what();
    }

    quda::set_error_throw(prev);
    setVerbosity(verbosity);

    int n_thrown = thrown ? 1 : 0;
    quda::comm_allreduce_int(n_thrown);
    int n_ranks = static_cast<int>(quda::comm_size());
    if (n_thrown != 0 && n_thrown != n_ranks)
      return ::testing::AssertionFailure() << text << " raised a quda::error on " << n_thrown << " of "
                                           << n_ranks << " ranks";
    if (!thrown) return ::testing::AssertionFailure() << text << " did not raise a quda::error";
    if (what.find(match) == std::string::npos)
      return ::testing::AssertionFailure() << text << " raised \"" << what << "\", expected one containing \"" << match
                                           << "\"";
    return ::testing::AssertionSuccess() << text << " raised: " << what;
  }

  /**
     The command-line globals a named multigrid configuration (MultigridConfig, StaggeredMultigridConfig) may
     change.  They are saved before, and restored after, each configuration, so configurations are independent of
     each other and of the other tests, which run with the defaults and whatever the command line overrides.
  */
#define MG_TEST_CONFIG_GLOBALS(X)                                                                                      \
  X(solve_type)                                                                                                        \
  X(matpc_type)                                                                                                        \
  X(niter)                                                                                                             \
  X(mg_levels)                                                                                                         \
  X(staggered_transfer_type)                                                                                           \
  X(mg_allow_truncation)                                                                                               \
  X(mg_staggered_kd_dagger_approximation)                                                                              \
  X(geo_block_size)                                                                                                    \
  X(nvec)                                                                                                              \
  X(coarse_solve_type)                                                                                                 \
  X(smoother_solve_type)                                                                                               \
  X(smoother_type)                                                                                                     \
  X(smoother_tol)                                                                                                      \
  X(nu_pre)                                                                                                            \
  X(nu_post)                                                                                                           \
  X(mg_schwarz_type)                                                                                                   \
  X(mg_schwarz_cycle)                                                                                                  \
  X(mu_factor)                                                                                                         \
  X(setup_inv)                                                                                                         \
  X(setup_tol)                                                                                                         \
  X(setup_maxiter)                                                                                                     \
  X(setup_ca_basis)                                                                                                    \
  X(setup_ca_basis_size)                                                                                               \
  X(setup_ca_lambda_min)                                                                                               \
  X(setup_ca_lambda_max)                                                                                               \
  X(mg_setup_use_mma)                                                                                                  \
  X(n_block_ortho)                                                                                                     \
  X(coarse_solver)                                                                                                     \
  X(coarse_solver_tol)                                                                                                 \
  X(coarse_solver_maxiter)                                                                                             \
  X(coarse_solver_ca_basis_size)                                                                                       \
  X(prec_precondition)                                                                                                 \
  X(prec_null)                                                                                                         \
  X(smoother_halo_prec)                                                                                                \
  X(mg_eig)                                                                                                            \
  X(mg_eig_n_ev)                                                                                                       \
  X(mg_eig_n_kr)                                                                                                       \
  X(mg_eig_tol)                                                                                                        \
  X(mg_eig_max_restarts)                                                                                               \
  X(mg_eig_use_poly_acc)                                                                                               \
  X(mg_eig_use_normop)                                                                                                 \
  X(mg_eig_use_dagger)

  /**
     Storage for the MG_TEST_CONFIG_GLOBALS, so that they can be saved before a configuration and restored after it
  */
  struct config_globals {
#define MG_TEST_CONFIG_DECLARE(g) std::remove_reference_t<decltype(g)> g##_;
    MG_TEST_CONFIG_GLOBALS(MG_TEST_CONFIG_DECLARE)
#undef MG_TEST_CONFIG_DECLARE

    /** Save the current values of the globals */
    void save()
    {
#define MG_TEST_CONFIG_SAVE(g) g##_ = g;
      MG_TEST_CONFIG_GLOBALS(MG_TEST_CONFIG_SAVE)
#undef MG_TEST_CONFIG_SAVE
    }

    /** Restore the globals to their saved values */
    void restore()
    {
#define MG_TEST_CONFIG_RESTORE(g) g = g##_;
      MG_TEST_CONFIG_GLOBALS(MG_TEST_CONFIG_RESTORE)
#undef MG_TEST_CONFIG_RESTORE
    }
  };

  /**
     @brief Run a thick-restarted Lanczos on the normal operator of a level, without polynomial acceleration, by
     setting the command-line globals (so save and restore them with config_globals).  On the coarsest level its
     singular vectors deflate the coarse solve; on any other they are the null-space vectors.
     @param[in] level The level
     @param[in] n_conv The number of vectors to compute (nvec on that level)
     @param[in] n_kr The size of the Krylov space
     @param[in] tol The eigensolver tolerance
  */
  inline void use_eigensolver(int level, int n_conv, int n_kr, double tol)
  {
    mg_eig[level] = true;
    nvec[level] = n_conv;
    mg_eig_n_ev[level] = n_conv + 2;
    mg_eig_n_kr[level] = n_kr;
    mg_eig_tol[level] = tol;
    mg_eig_max_restarts[level] = 1000;
    mg_eig_use_poly_acc[level] = false;
    mg_eig_use_normop[level] = true;
    mg_eig_use_dagger[level] = false;
  }

  /**
     @brief Deflate the coarsest solve with 16 singular vectors (see use_eigensolver).  The coarse solver deflates
     native-ordered fields, so a batch collapsed onto packed fields is expanded for the deflation and packed again.
  */
  inline void deflate_coarsest() { use_eigensolver(mg_levels - 1, 16, 48, 1e-4); }

  /**
     @brief Use the lowest singular vectors of a level's operator as its null-space vectors, keeping the level's
     null-space size (see use_eigensolver)
     @param[in] level The level, which must have a coarser level
  */
  inline void eigenvector_null_space(int level) { use_eigensolver(level, nvec[level], 64, 1e-5); }

  /**
     @brief Set the precision of the preconditioner: the coarse operators, the null-space vectors and the smoother
     halo exchange, which setQudaPrecisions derives from the null-space precision only at startup
     @param[in] precondition The precision of the coarse operators (and the fine-level preconditioner)
     @param[in] null The precision of the null-space vectors and the smoother halo exchange
  */
  inline void set_precondition_precision(QudaPrecision precondition, QudaPrecision null)
  {
    prec_precondition = precondition;
    prec_null = null;
    smoother_halo_prec = null;
  }

} // namespace mg_test

/**
   @brief Expect that statement raises a quda::error (via errorQuda) on all ranks, with a message containing match
*/
#define EXPECT_QUDA_ERROR(statement, match)                                                                            \
  EXPECT_TRUE(::mg_test::raises_quda_error([&]() { statement; }, #statement, match))

/**
   @brief Skip the test if the multigrid parameters use a null-space size this build does not instantiate
*/
#define SKIP_UNLESS_INSTANTIATED(param)                                                                                \
  do {                                                                                                                 \
    auto why_ = ::mg_test::uninstantiated_nvec(param);                                                                \
    if (!why_.empty()) MG_TEST_SKIP(why_);                                                                             \
  } while (0)

/**
   @brief Skip the test if MMA is not available, or no multi-rhs sizes are instantiated
*/
#ifdef QUDA_MMA_AVAILABLE
#define SKIP_UNLESS_MMA()                                                                                              \
  do {                                                                                                                 \
    if (::mg_test::mrhs_list().empty()) MG_TEST_SKIP("no multi-rhs sizes are instantiated");                           \
  } while (0)
#else
#define SKIP_UNLESS_MMA() MG_TEST_SKIP("MMA is not available in this build")
#endif
