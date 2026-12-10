#pragma once

#include <cstdint>
#include <string>
#include <io/field_io.h>

namespace quda
{

  /**
     @brief Metadata found when loading a gauge field file
   */
  struct GaugeFileInfo {
    QudaFileFormat format = QUDA_FILE_FORMAT_INVALID; /** The format the file was read as */
    QudaPrecision file_prec = QUDA_INVALID_PRECISION; /** Precision of the data in the file */
    bool ildg = false;                                /** Whether the file has the ILDG records */
    bool has_plaq_linktr = false;                     /** Whether the metadata gives plaq and linktr */
    double plaq = 0.0;                                /** Average Re Tr U_P / 3 from a usqcdInfo record */
    double linktr = 0.0;                              /** Average Re Tr U_mu / 3 from a usqcdInfo record */
    bool plaq_linktr_matches = false;                 /** Whether plaq and linktr match the loaded field */
    bool has_checksum = false;     /** Whether the file has checksums (ILDG files from other codes have none) */
    bool checksum_matches = false; /** Whether the checksums of the data and the file agree */
    uint32_t sum29 = 0;            /** The checksums computed from the data: suma */
    uint32_t sum31 = 0;            /** and sumb for QIO and ILDG files */
  };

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

     Files hold plain links: no staggered phases, periodic t.  The
     links are moved to and from the file as they are, whatever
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
       quarter field) and checked against the file's plaquette and link
       trace there, then copied into the field, whose ghost zone is
       then exchanged.  A reconstruct-12/8 field keeps the compressed
       links.  Extended fields are not supported.
       @param[out] u The gauge field; its lattice is the file's
       @return Metadata found in the file
    */
    GaugeFileInfo load(GaugeField &u);

    /**
       @brief Save a gauge field to filename.  An extended field saves
       its interior.  With FileIOParam::write_usqcd_info, its plaquette
       and link trace are computed on the device, so after initQuda.
       @param[in] u The gauge field; its lattice is the file's
       @param[in] prec The precision of the host copy the links are
       saved from, double or single; the default is the field's, single
       for a half or quarter field.  The file holds the links in this
       precision.
    */
    void save(const GaugeField &u, QudaPrecision prec = QUDA_INVALID_PRECISION);
  };

} // namespace quda
