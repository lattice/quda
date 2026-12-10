#pragma once

#include <string>
#include <io/field_io.h>

namespace quda
{

  class GaugeField;

  /**
     @brief GaugeIO loads and saves gauge fields.

     It takes any GaugeField of 3 colors and vector geometry holding
     links (QUDA_SU3_LINKS, QUDA_GENERAL_LINKS, QUDA_THREE_LINKS or
     QUDA_SMEARED_LINKS), in any location, order, precision and
     reconstruct GaugeField::copy supports.  The formats take a host
     copy in QDP order without reconstruct; a host QDP field of the
     file's precision (double or single, no reconstruct, not
     extended, and for loads without a ghost zone) is read or written
     in place, any other field through a temporary.

     The links are moved to and from the file as they are, whatever
     staggered phases or t boundary the field records.
   */
  class GaugeIO
  {
    const std::string filename;
    const FileIOParam param;

  public:
    /**
       @brief Constructor for GaugeIO class
       @param[in] filename The filename associated with this IO object
       @param[in] param File format and I/O options
    */
    GaugeIO(const std::string &filename, const FileIOParam &param = {});

    /**
       @brief Load a gauge field from filename.  The links are read
       into a host copy of the field's precision (single for a half or
       quarter field), then copied into the field, whose ghost zone is
       then exchanged.  A reconstruct-12/8 field keeps the compressed
       links.  Extended fields are not supported.
       @param[out] u The gauge field; its lattice is the file's
    */
    void load(GaugeField &u);

    /**
       @brief Save a gauge field to filename.  An extended field saves
       its interior.
       @param[in] u The gauge field; its lattice is the file's
       @param[in] prec The precision of the host copy the links are
       saved from, double or single; the default is the field's, single
       for a half or quarter field.  The file holds the links in this
       precision.
    */
    void save(const GaugeField &u, QudaPrecision prec = QUDA_INVALID_PRECISION);
  };

} // namespace quda
