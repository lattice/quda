#include <array>
#include <cmath>
#include <memory>
#include <optional>
#include <type_traits>
#include <util_quda.h>
#include <timer.h>
#include <comm_quda.h>
#include <gauge_field.h>
#include <gauge_tools.h>
#include <pgauge_monte.h>
#include <io/gauge_io.h>
#include <io/qio_field.h>
#include <io/scidac_io.h>
#include <io/site_io.h>

namespace quda
{

  namespace
  {
    // the QDP arrays of a host field of vector geometry, one per direction: const void * for a const field
    template <typename Field> struct HostArrays {
      std::array<std::conditional_t<std::is_const_v<Field>, const void *, void *>, 4> data;
      explicit HostArrays(Field &u)
      {
        if (u.Location() != QUDA_CPU_FIELD_LOCATION || u.Order() != QUDA_QDP_GAUGE_ORDER
            || u.Geometry() != QUDA_VECTOR_GEOMETRY)
          errorQuda("Expected a host gauge field in QDP order of vector geometry, not location %d, order %d and "
                    "geometry %d",
                    u.Location(), u.Order(), u.Geometry());
        for (int d = 0; d < 4; d++) data[d] = u.data(d);
      }
    };

    /**
       @brief Parameters for a reference field of general links with periodic boundaries on the QDP arrays of a
       host field
       @param[in] arrays The host field's data_array(), which must outlive the construction of the field
     */
    GaugeFieldParam host_field_param(const GaugeField &host, array<void *, QUDA_MAX_DIM> &arrays)
    {
      QudaGaugeParam gauge_param = newQudaGaugeParam();
      for (int d = 0; d < 4; d++) gauge_param.X[d] = host.X()[d];
      gauge_param.type = QUDA_GENERAL_LINKS;
      gauge_param.gauge_order = QUDA_QDP_GAUGE_ORDER;
      gauge_param.cpu_prec = host.Precision();
      gauge_param.t_boundary = QUDA_PERIODIC_T;
      gauge_param.anisotropy = 1.0;
      gauge_param.gauge_fix = QUDA_GAUGE_FIXED_NO;

      GaugeFieldParam field_param(gauge_param, arrays.data);
      field_param.ghostExchange = QUDA_GHOST_EXCHANGE_NO;
      return field_param;
    }

    void check_field(const GaugeField &u)
    {
      if (u.Ncolor() != 3) errorQuda("Gauge field files hold 3 colors, not %d", u.Ncolor());
      if (u.Geometry() != QUDA_VECTOR_GEOMETRY)
        errorQuda("Gauge field files hold one link per direction, not geometry %d", u.Geometry());
      switch (u.LinkType()) {
      case QUDA_SU3_LINKS:
      case QUDA_GENERAL_LINKS:
      case QUDA_THREE_LINKS:
      case QUDA_SMEARED_LINKS: break;
      default: errorQuda("Gauge field files hold links, not fields of link type %d", u.LinkType());
      }
    }

    // the precision of the host copy of a field the formats take: at least single
    QudaPrecision host_precision(QudaPrecision prec)
    {
      return prec < QUDA_SINGLE_PRECISION ? QUDA_SINGLE_PRECISION : prec;
    }

    lat_dim_t interior_dims(const GaugeField &u)
    {
      lat_dim_t X = u.X();
      if (u.GhostExchange() == QUDA_GHOST_EXCHANGE_EXTENDED)
        for (int d = 0; d < 4; d++) X[d] -= 2 * u.R()[d];
      return X;
    }

    /**
       @brief The parameters of the host field the formats take for a field: QDP order, no reconstruct, no ghost
       zone, the interior of an extended field
     */
    GaugeFieldParam file_view_param(const GaugeField &u, QudaPrecision prec)
    {
      GaugeFieldParam param(u);
      param.location = QUDA_CPU_FIELD_LOCATION;
      param.create = QUDA_NULL_FIELD_CREATE;
      param.reconstruct = QUDA_RECONSTRUCT_NO;
      param.setPrecision(prec);
      param.order = QUDA_QDP_GAUGE_ORDER;
      param.ghostExchange = QUDA_GHOST_EXCHANGE_NO;
      param.pad = 0;
      param.x = interior_dims(u);
      param.r = {};
      return param;
    }

    // whether a field is the host field the formats take in the given precision
    bool is_file_view(const GaugeField &u, QudaPrecision prec)
    {
      return u.Location() == QUDA_CPU_FIELD_LOCATION && u.Order() == QUDA_QDP_GAUGE_ORDER && u.Precision() == prec
        && u.Reconstruct() == QUDA_RECONSTRUCT_NO && u.GhostExchange() != QUDA_GHOST_EXCHANGE_EXTENDED;
    }

    /**
       @brief Copy a field's links into a host file view, the interior of an extended field
     */
    void copy_to_file_view(GaugeField &view, const GaugeField &u)
    {
      if (u.GhostExchange() != QUDA_GHOST_EXCHANGE_EXTENDED) {
        view.copy(u);
      } else if (u.Location() == QUDA_CPU_FIELD_LOCATION) {
        copyExtendedGauge(view, u, QUDA_CPU_FIELD_LOCATION);
      } else {
        GaugeFieldParam param(u);
        param.create = QUDA_NULL_FIELD_CREATE;
        param.reconstruct = QUDA_RECONSTRUCT_NO;
        param.setPrecision(u.Precision(), true);
        param.ghostExchange = QUDA_GHOST_EXCHANGE_NO;
        param.pad = 0;
        param.x = interior_dims(u);
        param.r = {};
        GaugeField interior(param);
        copyExtendedGauge(interior, u, QUDA_CUDA_FIELD_LOCATION);
        view.copy(interior);
      }
    }

    /**
       @brief Parameters for a native device field with the same contents as a host field
     */
    GaugeFieldParam device_field_param(const GaugeFieldParam &host_param)
    {
      GaugeFieldParam field_param = host_param;
      field_param.create = QUDA_NULL_FIELD_CREATE;
      field_param.reconstruct = QUDA_RECONSTRUCT_NO;
      field_param.setPrecision(host_param.Precision(), true);
      field_param.ghostExchange = QUDA_GHOST_EXCHANGE_PAD;
      field_param.location = QUDA_CUDA_FIELD_LOCATION;
      return field_param;
    }

    /**
       @brief Compute the average plaquette and the link trace of a host file view, normalized as Re Tr / 3
     */
    void compute_plaq_linktr(const GaugeField &view, double &plaq, double &linktr)
    {
      auto arrays = view.data_array();
      auto field_param = host_field_param(view, arrays);
      GaugeField host(field_param);
      GaugeField device(device_field_param(field_param));
      device.copy(host);

      // getLinkTrace averages Tr U over the links of a field without a halo
      linktr = getLinkTrace(device).real() / 3.0;

      lat_dim_t R;
      for (int d = 0; d < 4; d++) R[d] = comm_dim_partitioned(d) ? 1 : 0;
      std::unique_ptr<GaugeField> extended(createExtendedGauge(device, R));
      plaq = static_cast<double>(plaquette(*extended)[0]);
    }

#ifdef HAVE_QIO
    scidac::GaugeInfo load_qio(const std::string &filename, const std::array<void *, 4> &gauge, QudaPrecision prec,
                               const lat_dim_t &X, const FileIOParam &param)
    {
      scidac::GaugeInfo info;
      read_gauge_field(filename.c_str(), gauge, prec, X, param.io_mode, param.io_partition_grid, info);
      // QIO does not report the checksums stored in the file
      if (info.has_checksum && !info.checksum_matches)
        io::report_checksum_mismatch("Checksum mismatch in " + filename + ": computed " + io::checksum_str(info.sum),
                                     param.allow_checksum_mismatch);
      return info;
    }

    io::Checksum save_qio(const std::string &filename, const std::array<const void *, 4> &gauge, QudaPrecision prec,
                          const lat_dim_t &X, const FileIOParam &param, const scidac::GaugeInfo &info)
    {
      return write_gauge_field(filename.c_str(), gauge, prec, X, param.partfile, param.io_mode, param.io_partition_grid,
                               info);
    }
#else
    scidac::GaugeInfo load_qio(const std::string &filename, const std::array<void *, 4> &, QudaPrecision,
                               const lat_dim_t &, const FileIOParam &)
    {
      errorQuda("Loading the gauge field %s needs the external QIO library, which requires building QUDA with "
                "QUDA_QIO=ON",
                filename.c_str());
      return {};
    }

    io::Checksum save_qio(const std::string &filename, const std::array<const void *, 4> &, QudaPrecision,
                          const lat_dim_t &, const FileIOParam &, const scidac::GaugeInfo &)
    {
      errorQuda("Saving the gauge field %s needs the external QIO library, which requires building QUDA with "
                "QUDA_QIO=ON",
                filename.c_str());
      return {};
    }
#endif

    /**
       @brief Log what was loaded, for every format and backend
     */
    void log_loaded(const std::string &filename, const GaugeFileInfo &info, bool external)
    {
      const char *kind = info.ildg ? "an ILDG" : "a SciDAC";
      logQuda(QUDA_SUMMARIZE, "Loaded %s %s precision gauge field from %s%s; checksums %s %s\n", kind,
              info.file_prec == QUDA_DOUBLE_PRECISION ? "double" : "single", filename.c_str(),
              external ? " with the external QIO library" : "", io::checksum_str({info.sum29, info.sum31}).c_str(),
              !info.has_checksum      ? "(the file has none)" :
                info.checksum_matches ? "verified" :
                                        "NOT verified");
    }

    /**
       @brief Load a QIO or ILDG gauge field, checking the ILDG records and any usqcdInfo record
     */
    GaugeFileInfo load_lime(const std::string &filename, const std::array<void *, 4> &gauge, QudaPrecision prec,
                            const lat_dim_t &X, const FileIOParam &param, bool require_ildg)
    {
      auto info = param.external_qio ? load_qio(filename, gauge, prec, X, param) :
                                       scidac::load_gauge(filename, gauge, prec, X, param);

      if (require_ildg && !info.ildg) errorQuda("File %s does not have the ILDG records", filename.c_str());

      GaugeFileInfo file_info;
      file_info.format = require_ildg ? QUDA_FILE_FORMAT_ILDG : QUDA_FILE_FORMAT_QIO;
      file_info.file_prec = info.file_prec;
      file_info.ildg = info.ildg;
      file_info.has_plaq_linktr = info.has_usqcd_info;
      file_info.plaq = info.plaq;
      file_info.linktr = info.linktr;
      file_info.has_checksum = info.has_checksum;
      file_info.checksum_matches = info.checksum_matches;
      file_info.sum29 = info.sum.sum29;
      file_info.sum31 = info.sum.sum31;
      return file_info;
    }

    /**
       @brief Compare the plaquette and link trace recorded in a file's metadata with those of the loaded field
     */
    void check_plaq_linktr(const std::string &filename, const GaugeField &view, GaugeFileInfo &info)
    {
      const QudaPrecision prec = view.Precision();
      double plaq, linktr;
      compute_plaq_linktr(view, plaq, linktr);

      // values computed from data that has passed through single precision only agree to single precision
      double tol = info.file_prec == QUDA_DOUBLE_PRECISION && prec == QUDA_DOUBLE_PRECISION ? 1e-12 : 1e-6;

      info.plaq_linktr_matches = std::abs(plaq - info.plaq) <= tol && std::abs(linktr - info.linktr) <= tol;
      if (!info.plaq_linktr_matches)
        warningQuda(
          "Mismatch with the usqcdInfo record of %s: plaquette %.16e, link trace %.16e; computed %.16e, %.16e",
          filename.c_str(), info.plaq, info.linktr, plaq, linktr);
      else
        logQuda(QUDA_SUMMARIZE, "usqcdInfo record plaquette %.16e and link trace %.16e verified\n", info.plaq,
                info.linktr);
    }

    /**
       @brief Save a QIO or ILDG gauge field, with a usqcdInfo record if requested
     */
    io::Checksum save_lime(const std::string &filename, const GaugeField &view, const FileIOParam &param, bool ildg)
    {
      const HostArrays gauge(view);
      const QudaPrecision prec = view.Precision();
      scidac::GaugeInfo info;
      info.legacy_strings = param.legacy_strings;
      info.ildg = ildg;
      if (ildg) info.ildg_lfn = param.ildg_lfn.empty() ? filename : param.ildg_lfn;
      if (param.write_usqcd_info) {
        compute_plaq_linktr(view, info.plaq, info.linktr);
        info.has_usqcd_info = true;
        logQuda(QUDA_SUMMARIZE, "usqcdInfo plaquette %.16e, link trace %.16e\n", info.plaq, info.linktr);
      }
      return param.external_qio ? save_qio(filename, gauge.data, prec, view.X(), param, info) :
                                  scidac::save_gauge(filename, gauge.data, prec, view.X(), param, info);
    }

    /**
       @brief A host file view of a field's links, or none when the field already is one
     */
    std::optional<GaugeField> file_view_copy(const GaugeField &u, QudaPrecision prec)
    {
      if (is_file_view(u, prec)) return std::nullopt;
      std::optional<GaugeField> copy(std::in_place, file_view_param(u, prec));
      copy_to_file_view(*copy, u);
      return copy;
    }

    /**
       @brief The host field the formats save from for a field: the field itself when it already is one, otherwise
       a copy
     */
    class SaveView
    {
      const std::optional<GaugeField> copy;
      const GaugeField &view;

    public:
      SaveView(const GaugeField &u, QudaPrecision prec) : copy(file_view_copy(u, prec)), view(copy ? *copy : u) { }
      SaveView(const SaveView &) = delete;
      SaveView &operator=(const SaveView &) = delete;
      const GaugeField &operator*() const { return view; }
    };
  } // namespace

  GaugeIO::GaugeIO(const std::string &filename, const FileIOParam &param) : filename(filename), param(param)
  {
    if (filename.empty()) errorQuda("No gauge field file defined");
  }

  GaugeFileInfo GaugeIO::load(GaugeField &u)
  {
    check_field(u);
    if (u.GhostExchange() == QUDA_GHOST_EXCHANGE_EXTENDED)
      errorQuda("Loading %s into an extended gauge field is not supported", filename.c_str());
    const QudaPrecision prec = host_precision(u.Precision());

    auto format = resolve_load_format(filename, param.format);
    logQuda(QUDA_SUMMARIZE, "Start loading %s gauge field from %s\n", get_file_format_str(format), filename.c_str());

    // a host field with a ghost zone is loaded through a copy, which exchanges it
    std::optional<GaugeField> copy;
    const bool in_place = is_file_view(u, prec) && u.GhostExchange() == QUDA_GHOST_EXCHANGE_NO;
    if (!in_place) copy.emplace(file_view_param(u, prec));
    GaugeField &view = in_place ? u : *copy;
    const HostArrays gauge(view);

    host_timer_t host_timer;
    host_timer.start();

    GaugeFileInfo info;
    switch (format) {
    case QUDA_FILE_FORMAT_QIO: info = load_lime(filename, gauge.data, prec, view.X(), param, false); break;
    case QUDA_FILE_FORMAT_ILDG: info = load_lime(filename, gauge.data, prec, view.X(), param, true); break;
    case QUDA_FILE_FORMAT_MILC: errorQuda("MILC gauge field I/O is not yet supported"); break;
    default: errorQuda("Unexpected file format %d", format);
    }

    host_timer.stop();
    log_loaded(filename, info, param.external_qio);
    logQuda(QUDA_SUMMARIZE, "Time spent loading gauge field from %s = %g secs\n", filename.c_str(), host_timer.last());

    if (info.has_plaq_linktr) check_plaq_linktr(filename, view, info);

    if (!in_place) u.copy(view);
    return info;
  }

  void GaugeIO::save(const GaugeField &u, QudaPrecision prec)
  {
    check_field(u);
    if (prec != QUDA_INVALID_PRECISION && prec != QUDA_DOUBLE_PRECISION && prec != QUDA_SINGLE_PRECISION)
      errorQuda("%s: gauge fields are saved from double or single precision, not precision %d", filename.c_str(), prec);
    const QudaPrecision save_prec = prec != QUDA_INVALID_PRECISION ? prec : host_precision(u.Precision());

    auto format = resolve_save_format(param.format);
    if (param.partfile && format == QUDA_FILE_FORMAT_ILDG)
      errorQuda("%s: ILDG files cannot be saved as partfiles", filename.c_str());
    logQuda(QUDA_SUMMARIZE, "Start saving %s gauge field to %s%s\n", get_file_format_str(format), filename.c_str(),
            param.partfile ? " as a partfile" : "");

    const SaveView view(u, save_prec);

    host_timer_t host_timer;
    host_timer.start();

    io::Checksum sum;
    switch (format) {
    case QUDA_FILE_FORMAT_QIO: sum = save_lime(filename, *view, param, false); break;
    case QUDA_FILE_FORMAT_ILDG: sum = save_lime(filename, *view, param, true); break;
    case QUDA_FILE_FORMAT_MILC: errorQuda("MILC gauge field I/O is not yet supported"); break;
    default: errorQuda("Unexpected file format %d", format);
    }
    // rank 0 finishes the file (the checksum record) after the other ranks are done
    comm_barrier();

    host_timer.stop();
    logQuda(QUDA_SUMMARIZE, "Saved %s gauge field to %s%s; checksums %s\n", get_file_format_str(format),
            filename.c_str(), param.external_qio ? " with the external QIO library" : "", io::checksum_str(sum).c_str());
    logQuda(QUDA_SUMMARIZE, "Time spent saving gauge field to %s = %g secs\n", filename.c_str(), host_timer.last());
  }

} // namespace quda
