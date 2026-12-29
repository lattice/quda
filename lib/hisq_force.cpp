#include <gauge_field.h>
#include <color_spinor_field.h>
#include <ks_improved_force.h>
#include <staggered_oprod.h>
#include <malloc_quda.h>

namespace quda
{

  namespace fermion_force
  {

    GaugeField computeHisqForce(const GaugeFieldParam &param, const double level2_coeff[6],
                                const double fat7_coeff[6], int num_terms, int num_naik_terms,
                                const std::vector<std::array<double, 2>> &coeff, QudaReconstructType link_recon,
                                const HisqForceQuarkLoader &load_quark, const HisqForceLinkLoader &load_link,
                                const std::function<void(int, int)> &release_quarks)
    {
      if (coeff.size() != static_cast<size_t>(num_terms + num_naik_terms))
        errorQuda("Expected %d coefficients, got %lu", num_terms + num_naik_terms, coeff.size());

      {
        // default settings for the unitarization
        const double unitarize_eps = 1e-14;
        const double hisq_force_filter = 5e-5;
        const double max_det_error = 1e-10;
        const bool allow_svd = true;
        const bool svd_only = false;
        const double svd_rel_err = 1e-8;
        const double svd_abs_err = 1e-8;

        setUnitarizeForceConstants(unitarize_eps, hisq_force_filter, max_det_error, allow_svd, svd_only, svd_rel_err,
                                   svd_abs_err);
      }

      // Check reconstruct
      if (link_recon == QUDA_RECONSTRUCT_9) {
        warningQuda("Attempting to use recon 9 for HISQ force. Resetting to 13...");
        link_recon = QUDA_RECONSTRUCT_13;
      }

      if (link_recon != QUDA_RECONSTRUCT_NO && link_recon != QUDA_RECONSTRUCT_13)
        errorQuda("Invalid reconstruct %d", link_recon);

      logQuda(QUDA_VERBOSE, "Reconstruct type for HISQ force: %d\n", link_recon);

      // parameters of the unextended Naik outer-product field (and of the quark fields)
      GaugeFieldParam oParam(param);
      oParam.location = QUDA_CUDA_FIELD_LOCATION;
      oParam.nFace = 0;
      oParam.create = QUDA_ZERO_FIELD_CREATE;
      oParam.link_type = QUDA_GENERAL_LINKS;
      oParam.reconstruct = QUDA_RECONSTRUCT_NO;
      oParam.setPrecision(param.Precision(), true);
      oParam.ghostExchange = QUDA_GHOST_EXCHANGE_NO;

      // The force is built by the chain rule, one smearing level at a time, in two fields extended by R:
      // smeared_force is the derivative with respect to the smeared links of the current level (the fat
      // links X, then V), and link_force with respect to the links they are built from (W, then U), which
      // is the force returned.  Unitarization takes dS/dW in link_force to dS/dV in smeared_force.  The
      // staple and one-link outer products, which start dS/dX and dS/dW, are computed straight into their
      // interiors.
      lat_dim_t R = {2 * comm_dim_partitioned(0), 2 * comm_dim_partitioned(1), 2 * comm_dim_partitioned(2),
                     2 * comm_dim_partitioned(3)};
      GaugeFieldParam exParam(oParam);
      exParam.nFace = 1;
      exParam.ghostExchange = QUDA_GHOST_EXCHANGE_EXTENDED;
      for (int dir = 0; dir < 4; ++dir) {
        exParam.x[dir] += 2 * R[dir];
        exParam.r[dir] = R[dir];
      }

      GaugeField smeared_force(exParam);
      // link_force is first needed by the Naik terms: it is allocated then, leaving its memory to the
      // regular terms' quark fields
      GaugeField link_force;
      GaugeField naikOprod(oParam);

      double act_path_coeff[6] = {0, 1, level2_coeff[2], level2_coeff[3], level2_coeff[4], level2_coeff[5]};
      // You have to look at the MILC routine to understand the following
      // Basically, I have already absorbed the one-link coefficient

      { // do outer-product computation
        ColorSpinorParam qParam;
        qParam.nColor = 3;
        qParam.nSpin = 1;
        qParam.gammaBasis = QUDA_DEGRAND_ROSSI_GAMMA_BASIS; // as every staggered field has
        qParam.siteSubset = QUDA_FULL_SITE_SUBSET;
        qParam.siteOrder = QUDA_EVEN_ODD_SITE_ORDER;
        qParam.nDim = 4;
        qParam.pc_type = QUDA_4D_PC;
        qParam.setPrecision(oParam.Precision(), oParam.Precision(), true);
        qParam.pad = 0;
        for (int dir = 0; dir < 4; ++dir) qParam.x[dir] = oParam.x[dir];
        qParam.create = QUDA_NULL_FIELD_CREATE;
        qParam.location = QUDA_CUDA_FIELD_LOCATION;

        // Add the outer products of n quark fields, from field first and coefficient first_coeff on,
        // loading a batch of fields at a time.  The fields are split into the fewest batches of at
        // most hisq_force_max_batch, whose halo the comms buffers hold, of sizes as equal as possible,
        // which holds the fewest quark fields at a time.
        auto oprod_terms = [&](GaugeField *oprod[2], int first, int first_coeff, int n) {
          const int max_batch = std::min(hisq_force_max_batch, static_cast<int>(get_max_multi_rhs()));
          const int n_batch = (n + max_batch - 1) / max_batch;
          for (int k = 0, b = 0; k < n_batch; k++) {
            const int nb = n / n_batch + (k < n % n_batch ? 1 : 0);
            std::vector<ColorSpinorField> quarks;
            quarks.reserve(nb);
            for (int i = 0; i < nb; i++) quarks.push_back(load_quark(first + b + i, qParam));
            std::vector<std::array<double, 2>> c(coeff.begin() + first_coeff + b, coeff.begin() + first_coeff + b + nb);
            computeStaggeredOprod(oprod, quarks, c, 3);
            b += nb;
          }
        };

        { // regular terms
          GaugeField *oprod[2] = {&smeared_force, &naikOprod};

          oprod_terms(oprod, 0, 0, num_terms);
        }

        // the fields with no Naik term are not needed again: release them before link_force is allocated
        if (release_quarks) release_quarks(0, num_terms - num_naik_terms);

        { // naik terms
          link_force = GaugeField(exParam);
          link_force.copy(smeared_force, level2_coeff[0]);
          GaugeField *oprod[2] = {&link_force, &naikOprod};

          oprod_terms(oprod, num_terms - num_naik_terms, num_terms, num_naik_terms);
        }
      }

      // the quark fields are not needed past the outer products
      if (release_quarks) release_quarks(num_terms - num_naik_terms, num_naik_terms);

      // Parameters of the device fields the links are loaded into
      auto linkParam = [&](QudaReconstructType recon) {
        GaugeFieldParam lParam(param);
        for (int dir = 0; dir < 4; dir++) {
          lParam.x[dir] += 2 * R[dir];
          lParam.r[dir] = R[dir];
        }
        lParam.location = QUDA_CUDA_FIELD_LOCATION;
        lParam.link_type = QUDA_GENERAL_LINKS;
        lParam.ghostExchange = QUDA_GHOST_EXCHANGE_EXTENDED;
        lParam.reconstruct = recon;
        lParam.create = QUDA_NULL_FIELD_CREATE;
        lParam.setPrecision(param.Precision(), true);
        return lParam;
      };

      // device counter for unitarization failures
      int *fails_h = static_cast<int *>(host_pinned_malloc(sizeof(int)));
      int *fails_d = static_cast<int *>(get_mapped_device_pointer(fails_h));

      // Load the W field, which contains U(3) matrices, to the device
      GaugeField w_link = load_link(HisqForceLink::W, linkParam(link_recon));

      smeared_force.exchangeExtendedGhost(R);
      // the per-site staple kernels read link_force only on its interior, and its border is not read
      // again before link_force is zeroed for the fat7 staples
      if (hisqStaplesGatherMode() != 2) link_force.exchangeExtendedGhost(R);

      // Compute level two term
      hisqStaplesForce(link_force, smeared_force, w_link, act_path_coeff);

      // Load naik outer product
      copyExtendedGauge(smeared_force, naikOprod, QUDA_CUDA_FIELD_LOCATION);
      smeared_force.exchangeExtendedGhost(R);
      naikOprod = GaugeField();

      // Compute Naik three-link term contribution
      hisqLongLinkForce(link_force, smeared_force, w_link, act_path_coeff[1]);

      // Load the V field, which contains general matrices, to the device.  Only the unitarization
      // reads it, on the interior, so it is loaded unextended.
      w_link = GaugeField();
      GaugeFieldParam vParam(linkParam(QUDA_RECONSTRUCT_NO));
      for (int dir = 0; dir < 4; dir++) {
        vParam.x[dir] = param.x[dir];
        vParam.r[dir] = 0;
      }
      vParam.ghostExchange = QUDA_GHOST_EXCHANGE_NO;
      GaugeField v_link = load_link(HisqForceLink::V, vParam);

      *fails_h = 0;
      unitarizeForce(smeared_force, link_force, v_link, fails_d);

      int fails = *fails_h;
      host_free(fails_h);
      if (fails > 0) errorQuda("Error in the unitarization component of the hisq fermion force: %d failures\n", fails);

      // the unitarization fills the interior of smeared_force; the fat7 staples read its border
      smeared_force.exchangeExtendedGhost(R);

      // Load the U field, which contains U(3) matrices, to the device
      // TODO: in theory these should just be SU(3) matrices with MILC phases?
      v_link = GaugeField();
      GaugeField u_link = load_link(HisqForceLink::U, linkParam(link_recon));

      // Compute Fat7-staple term
      link_force.zero();
      hisqStaplesForce(link_force, smeared_force, u_link, fat7_coeff);

      smeared_force = GaugeField();

      hisqCompleteForce(link_force, u_link);

      return link_force;
    }

  } // namespace fermion_force

} // namespace quda
