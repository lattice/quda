#include <array>
#include <optional>
#include <type_traits>
#include <util_quda.h>
#include <timer.h>
#include <gauge_field.h>
#include <io/gauge_io.h>
#include <io/qio_field.h>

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

#ifdef HAVE_QIO
    void load_qio(const std::string &filename, const std::array<void *, 4> &gauge, QudaPrecision prec,
                  const lat_dim_t &X, QudaFileIOMode io_mode)
    {
      read_gauge_field(filename.c_str(), gauge, prec, X, io_mode);
    }

    void save_qio(const std::string &filename, const std::array<const void *, 4> &gauge, QudaPrecision prec,
                  const lat_dim_t &X, QudaFileIOMode io_mode)
    {
      write_gauge_field(filename.c_str(), gauge, prec, X, io_mode);
    }
#else
    void load_qio(const std::string &filename, const std::array<void *, 4> &, QudaPrecision, const lat_dim_t &,
                  QudaFileIOMode)
    {
      errorQuda("Loading the gauge field %s needs the external QIO library, which requires building QUDA with "
                "QUDA_QIO=ON",
                filename.c_str());
    }

    void save_qio(const std::string &filename, const std::array<const void *, 4> &, QudaPrecision, const lat_dim_t &,
                  QudaFileIOMode)
    {
      errorQuda("Saving the gauge field %s needs the external QIO library, which requires building QUDA with "
                "QUDA_QIO=ON",
                filename.c_str());
    }
#endif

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

  void GaugeIO::load(GaugeField &u)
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

    switch (format) {
    case QUDA_FILE_FORMAT_QIO: load_qio(filename, gauge.data, prec, view.X(), param.io_mode); break;
    case QUDA_FILE_FORMAT_ILDG: errorQuda("ILDG gauge field I/O is not yet supported"); break;
    case QUDA_FILE_FORMAT_MILC: errorQuda("MILC gauge field I/O is not yet supported"); break;
    default: errorQuda("Unexpected file format %d", format);
    }

    host_timer.stop();
    logQuda(QUDA_SUMMARIZE, "Loaded %s gauge field from %s with the external QIO library\n",
            get_file_format_str(format), filename.c_str());
    logQuda(QUDA_SUMMARIZE, "Time spent loading gauge field from %s = %g secs\n", filename.c_str(), host_timer.last());

    if (!in_place) u.copy(view);
  }

  void GaugeIO::save(const GaugeField &u, QudaPrecision prec)
  {
    check_field(u);
    if (prec != QUDA_INVALID_PRECISION && prec != QUDA_DOUBLE_PRECISION && prec != QUDA_SINGLE_PRECISION)
      errorQuda("%s: gauge fields are saved from double or single precision, not precision %d", filename.c_str(), prec);
    const QudaPrecision save_prec = prec != QUDA_INVALID_PRECISION ? prec : host_precision(u.Precision());

    auto format = resolve_save_format(param.format);
    logQuda(QUDA_SUMMARIZE, "Start saving %s gauge field to %s\n", get_file_format_str(format), filename.c_str());

    const SaveView view(u, save_prec);
    const HostArrays gauge(*view);

    host_timer_t host_timer;
    host_timer.start();

    switch (format) {
    case QUDA_FILE_FORMAT_QIO: save_qio(filename, gauge.data, save_prec, (*view).X(), param.io_mode); break;
    case QUDA_FILE_FORMAT_ILDG: errorQuda("ILDG gauge field I/O is not yet supported"); break;
    case QUDA_FILE_FORMAT_MILC: errorQuda("MILC gauge field I/O is not yet supported"); break;
    default: errorQuda("Unexpected file format %d", format);
    }

    host_timer.stop();
    logQuda(QUDA_SUMMARIZE, "Saved %s gauge field to %s with the external QIO library\n", get_file_format_str(format),
            filename.c_str());
    logQuda(QUDA_SUMMARIZE, "Time spent saving gauge field to %s = %g secs\n", filename.c_str(), host_timer.last());
  }

} // namespace quda
