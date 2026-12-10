#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <sstream>
#include <unistd.h>
#include <comm_quda.h>
#include <util_quda.h>
#include <io/scidac_io.h>

extern const char *gitversion;

namespace quda
{

  namespace scidac
  {

    namespace
    {
      constexpr const char *xml_declaration = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>";

      std::string element(const std::string &tag, const std::string &value)
      {
        return "<" + tag + ">" + value + "</" + tag + ">";
      }

      std::string element(const std::string &tag, int value) { return element(tag, std::to_string(value)); }

      std::string hex(uint32_t value)
      {
        char buf[16];
        snprintf(buf, sizeof(buf), "%x", value);
        return buf;
      }

      /**
         @brief The date as QIO writes it: asctime() in UTC, with its newline replaced by " UTC"
       */
      std::string record_date()
      {
        time_t now = time(nullptr);
        struct tm utc;
        char buf[32] = {};
        if (!gmtime_r(&now, &utc) || !asctime_r(&utc, buf)) return "";
        std::string date(buf);
        if (!date.empty() && date.back() == '\n') date.back() = ' ';
        return date + "UTC";
      }

      long int_value(const std::string &xml, const char *tag, const std::string &filename, const char *record)
      {
        auto value = xml_value(xml, tag);
        if (!value) errorQuda("The %s record of %s has no <%s> element", record, filename.c_str(), tag);
        return std::strtol(value->c_str(), nullptr, 10);
      }

      uint32_t hex_value(const std::string &xml, const char *tag, const std::string &filename)
      {
        auto value = xml_value(xml, tag);
        if (!value) errorQuda("The %s record of %s has no <%s> element", checksum, filename.c_str(), tag);
        return static_cast<uint32_t>(std::strtoul(value->c_str(), nullptr, 16));
      }

      bool single_parity(QudaParity parity) { return parity == QUDA_EVEN_PARITY || parity == QUDA_ODD_PARITY; }

      /**
         @brief The lattice of a file holding a field with local dimensions X (of the full field) and the given parity
       */
      std::array<int, 4> file_dims(const int *X, QudaParity parity)
      {
        auto N = io::global_dims(X);
        if (single_parity(parity)) N[0] /= 2;
        return N;
      }

      io::DataLayout field_layout(const io::HostField &field, QudaPrecision file_prec, size_t offset, QudaParity parity)
      {
        // binary data is big endian
        auto layout = field.layout(file_prec, offset, io::host_little_endian(), io::ChecksumType::SCIDAC);
        layout.parity = single_parity(parity) ? parity : QUDA_INVALID_PARITY;
        return layout;
      }
    } // namespace

    std::string file_info_xml(const std::array<int, 4> &dims, int volfmt)
    {
      std::string dims_str;
      for (auto n : dims) dims_str += std::to_string(n) + " ";
      return xml_declaration
        + element("scidacFile",
                  element("version", "1.1") + element("spacetime", 4) + element("dims", dims_str)
                    + element("volfmt", volfmt));
    }

    std::string volume_name(const std::string &filename, int n)
    {
      char suffix[24];
      snprintf(suffix, sizeof(suffix), ".vol%04d", n);
      return filename + suffix;
    }

    namespace
    {
      // the record type of QIO's private record XML for a lattice field
      constexpr int field_recordtype = 0;
    } // namespace

    std::string record_info_xml(const std::string &datatype, QudaPrecision prec, int colors, int spins, int typesize,
                                int datacount, const std::optional<std::string> &date)
    {
      std::string tags = element("version", "1.1") + element("date", date ? *date : record_date())
        + element("recordtype", field_recordtype);
      tags += element("datatype", datatype) + element("precision", prec == QUDA_DOUBLE_PRECISION ? "D" : "F");
      if (colors != 0) tags += element("colors", colors);
      if (spins != 0) tags += element("spins", spins);
      if (typesize != 0) tags += element("typesize", typesize);
      if (datacount != 0) tags += element("datacount", datacount);
      return xml_declaration + element("scidacRecord", tags);
    }

    std::string checksum_xml(uint32_t suma, uint32_t sumb)
    {
      return xml_declaration
        + element("scidacChecksum", element("version", "1.0") + element("suma", hex(suma)) + element("sumb", hex(sumb)));
    }

    std::string ildg_format_xml(QudaPrecision prec, const std::array<int, 4> &dims)
    {
      return std::string(xml_declaration)
        + "<ildgFormat xmlns=\"http://www.lqcd.org/ildg\" xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\" "
          "xsi:schemaLocation=\"http://www.lqcd.org/ildg/filefmt.xsd\">"
        + element("version", "1.0") + element("field", "su3gauge") + element("precision", 8 * prec)
        + element("lx", dims[0]) + element("ly", dims[1]) + element("lz", dims[2]) + element("lt", dims[3])
        + "</ildgFormat>";
    }

    std::string quda_file_xml(const std::string &content)
    {
      std::string tags = element("version", "1.0");
      if (gitversion) tags += element("commit", gitversion);
      return xml_declaration + element("qudaFile", tags + element("content", content));
    }

    namespace
    {
      // the element name of QUDA's record XML
      const char *quda_record_name(int len)
      {
        switch (len) {
        case 6: return "qudaStaggeredColorSpinorField"; // SU(3) staggered
        case 18: return "qudaGaugeFieldFile";           // SU(3) gauge field
        case 24: return "qudaWilsonColorSpinorField";   // SU(3) Wilson
        default: return "qudaMGColorSpinorField";       // MG color spinor vector
        }
      }

      // the content of the <info> element of QUDA's record XML
      std::string quda_record_info(QudaSiteSubset subset, QudaParity parity, int nColor, int nSpin)
      {
        // if parity+even, it's a half-x-dim even only vector
        // if parity+odd, it's a half-x-dim odd only vector
        // if full+even, it's a full vector with only even sites filled, odd are zero
        // if full+odd, it's a full vector with only odd sites filled, even are zero
        // if full+full, it's a full vector with all sites filled (either a full ColorSpinorField or a GaugeField)
        std::string info = element("subset", subset == QUDA_PARITY_SITE_SUBSET ? "parity" : "full");
        info += element("parity", parity == QUDA_EVEN_PARITY ? "even" : parity == QUDA_ODD_PARITY ? "odd" : "full");
        info += element("nColor", nColor) + element("nSpin", nSpin);
        return info;
      }
    } // namespace

    std::string quda_record_xml(int len, QudaSiteSubset subset, QudaParity parity, int nColor, int nSpin)
    {
      const auto info = quda_record_info(subset, parity, nColor, nSpin);
      return xml_declaration + element(quda_record_name(len), element("version", "1.0") + element("info", info));
    }

    std::string legacy_quda_record_xml(int len, const std::string &datatype, QudaSiteSubset subset, QudaParity parity,
                                       int nColor, int nSpin)
    {
      const auto info = quda_record_info(subset, parity, nColor, nSpin);
      return xml_declaration
        + element(quda_record_name(len), element("version", "BETA") + element("type", datatype) + element("info", info));
    }

    std::string usqcd_info_xml(double plaq, double linktr)
    {
      char plaq_str[32], linktr_str[32];
      snprintf(plaq_str, sizeof(plaq_str), "%.16e", plaq);
      snprintf(linktr_str, sizeof(linktr_str), "%.16e", linktr);
      // QIO's XML parser does not handle nested tags of the same name, so QUDA's own record XML (which has an <info>
      // tag) cannot be embedded in the <info> field
      return xml_declaration
        + element("usqcdInfo",
                  element("version", "1.0") + element("plaq", plaq_str) + element("linktr", linktr_str)
                    + element("info", "QUDA"));
    }

    std::optional<std::string> xml_value(const std::string &xml, const std::string &tag)
    {
      // whether an opening tag <tag> or <tag attributes...> starts at pos
      auto opens = [&](size_t pos) {
        if (xml.compare(pos, tag.size() + 1, "<" + tag) != 0) return false;
        auto next = pos + tag.size() + 1;
        return next < xml.size() && (xml[next] == '>' || xml[next] == '/' || isspace(xml[next]));
      };
      const std::string close = "</" + tag + ">";

      auto start = xml.find('<');
      while (start != std::string::npos && !opens(start)) start = xml.find('<', start + 1);
      if (start == std::string::npos) return std::nullopt;
      auto content = xml.find('>', start);
      if (content == std::string::npos) return std::nullopt;
      if (xml[content - 1] == '/') return std::string();
      content++;

      int depth = 1;
      for (auto pos = xml.find('<', content); pos != std::string::npos; pos = xml.find('<', pos + 1)) {
        if (opens(pos)) {
          auto end = xml.find('>', pos);
          if (end != std::string::npos && xml[end - 1] != '/') depth++;
        } else if (xml.compare(pos, close.size(), close) == 0 && --depth == 0) {
          return xml.substr(content, pos - content);
        }
      }
      return std::nullopt;
    }

    std::vector<std::vector<lime::Record>> group_messages(const std::vector<lime::Record> &records)
    {
      std::vector<std::vector<lime::Record>> messages;
      bool open = false;
      for (auto &r : records) {
        if (r.mb || !open) messages.emplace_back();
        messages.back().push_back(r);
        open = !r.me;
      }
      return messages;
    }

    const lime::Record *find_record(const std::vector<lime::Record> &message, const std::string &type)
    {
      for (auto &r : message)
        if (r.type == type) return &r;
      return nullptr;
    }

    namespace
    {
      // whether <filename> and the first volume of a partfile of that name exist, decided on rank 0
      std::array<int, 2> files_named(const std::string &filename)
      {
        std::array<int, 2> exists = {0, 0};
        if (comm_rank() == 0) {
          exists[0] = access(filename.c_str(), F_OK) == 0;
          exists[1] = access(volume_name(filename, 0).c_str(), F_OK) == 0;
        }
        comm_broadcast(exists.data(), sizeof(exists));
        return exists;
      }

      void native_partfile_error(const std::string &filename, const std::string &what)
      {
        errorQuda("%s is %s, and partfiles are not yet supported natively: the qio-external format "
                  "(QUDA_FILE_FORMAT_QIO_EXTERNAL) loads them with the external QIO library",
                  filename.c_str(), what.c_str());
      }
    } // namespace

    FieldRecords find_field(const std::string &filename)
    {
      FieldRecords f;
      f.filename = filename;
      const auto exists = files_named(filename);
      if (!exists[0] && exists[1])
        native_partfile_error(filename,
                              "a partfile (there is no such file, but there is " + volume_name(filename, 0) + ")");
      f.file = filename;
      const auto &file = f.file;

      auto records = lime::read_records(file);
      if (records.empty()) errorQuda("%s has no LIME records", file.c_str());
      auto messages = group_messages(records);
      f.native = records[0].type == private_file_xml;

      // each field is a message with binary data; ILDG files from other codes hold one gauge field
      struct Message {
        const std::vector<lime::Record> *records;
        size_t data;
      };
      std::vector<Message> found;
      for (auto &m : messages) {
        if (!f.native && !found.empty()) break;
        for (auto i = 0u; i < m.size(); i++) {
          if (m[i].type != binary_data && m[i].type != ildg_binary_data) continue;
          found.push_back({&m, i});
          break;
        }
      }
      if (found.empty()) errorQuda("%s has no %s or %s record", file.c_str(), binary_data, ildg_binary_data);

      // rank 0 reads every metadata record at once
      std::vector<lime::Record> wanted;
      auto want = [&](const lime::Record *r) {
        if (!r) return -1;
        wanted.push_back(*r);
        return static_cast<int>(wanted.size()) - 1;
      };
      const int file_info_index = f.native ? want(&records[0]) : -1;
      const int user_file_index = f.native ? want(find_record(records, file_xml)) : -1;
      struct Strings {
        int private_record, user_record, checksum, ildg_format, ildg_lfn;
      };
      std::vector<Strings> indices;
      std::vector<bool> has_ildg_format;
      for (auto &m : found) {
        const auto &message = *m.records;
        const lime::Record *sum = nullptr;
        for (auto i = m.data + 1; i < message.size() && !sum; i++)
          if (message[i].type == checksum) sum = &message[i];
        const lime::Record *format_record = find_record(message, ildg_format);
        if (!f.native && !format_record) format_record = find_record(records, ildg_format);
        const lime::Record *lfn_record = find_record(message, ildg_data_lfn);
        if (!f.native && !lfn_record) lfn_record = find_record(records, ildg_data_lfn);
        has_ildg_format.push_back(format_record != nullptr);
        // SciDAC files give the metadata in their private records; ILDG files from other codes only in ildg-format
        if (f.native)
          indices.push_back({want(find_record(message, private_record_xml)), want(find_record(message, record_xml)),
                             want(sum), -1, want(lfn_record)});
        else
          indices.push_back({-1, -1, -1, want(format_record), want(lfn_record)});
      }
      const auto strings = lime::read_strings(file, wanted);
      auto text = [&](int index) { return index < 0 ? std::string() : strings[index]; };

      std::string file_info;
      if (f.native) {
        file_info = text(file_info_index);
        f.user_file_xml = text(user_file_index);
        const auto volfmt = int_value(file_info, "volfmt", file, private_file_xml);
        if (volfmt == partfile_volfmt) native_partfile_error(file, "the first volume of a partfile (volfmt 2)");
        if (volfmt != single_file_volfmt)
          errorQuda("%s has volume format %ld; only single files are supported", file.c_str(), volfmt);
      }

      if (f.native) {
        if (int_value(file_info, "spacetime", file, private_file_xml) != 4)
          errorQuda("%s is not a 4-d lattice field file", file.c_str());
        std::istringstream dims_str(xml_value(file_info, "dims").value_or(""));
        for (auto &n : f.dims)
          if (!(dims_str >> n))
            errorQuda("Cannot read the dimensions in the %s record of %s", private_file_xml, file.c_str());
      }

      for (auto k = 0u; k < found.size(); k++) {
        FieldRecord r;
        r.index = k;
        r.data = (*found[k].records)[found[k].data];
        auto &m = r.metadata;
        m.ildg = has_ildg_format[k];
        const auto &index = indices[k];
        if (index.ildg_lfn >= 0) m.ildg_lfn = text(index.ildg_lfn);
        const std::string what = found.size() > 1 ? "binary record " + std::to_string(k) + " of " + file : file;

        if (f.native) {
          if (index.private_record < 0)
            errorQuda("%s has no %s record for its binary data", what.c_str(), private_record_xml);
          const auto record_info = text(index.private_record);
          // version 1.0 records give <globaldata>, version 1.1 records <recordtype>; 0 means a lattice field
          auto recordtype = xml_value(record_info, "recordtype");
          if (!recordtype) recordtype = xml_value(record_info, "globaldata");
          const long type = recordtype ? std::strtol(recordtype->c_str(), nullptr, 10) : field_recordtype;
          if (type != field_recordtype)
            errorQuda("The binary data of %s is not a lattice field (record type %s)", what.c_str(), recordtype->c_str());
          m.date = xml_value(record_info, "date");
          m.datatype = xml_value(record_info, "datatype").value_or("");
          m.prec
            = xml_value(record_info, "precision").value_or("") == "F" ? QUDA_SINGLE_PRECISION : QUDA_DOUBLE_PRECISION;
          // QIO omits colors and spins when they are zero
          m.colors = std::strtol(xml_value(record_info, "colors").value_or("0").c_str(), nullptr, 10);
          m.spins = std::strtol(xml_value(record_info, "spins").value_or("0").c_str(), nullptr, 10);
          m.typesize = int_value(record_info, "typesize", what, private_record_xml);
          m.datacount = int_value(record_info, "datacount", what, private_record_xml);
          m.user_xml = text(index.user_record);
          if (index.checksum >= 0) {
            const auto xml = text(index.checksum);
            r.checksum = io::Checksum {hex_value(xml, "suma", what), hex_value(xml, "sumb", what)};
          }
        } else {
          if (index.ildg_format < 0)
            errorQuda("%s is neither a SciDAC file (its first record is %s) nor an ILDG file (it has no %s record)",
                      file.c_str(), records[0].type.c_str(), ildg_format);
          const auto format = text(index.ildg_format);
          auto bits = int_value(format, "precision", file, ildg_format);
          if (bits != 32 && bits != 64) errorQuda("Unsupported ILDG precision %ld in %s", bits, file.c_str());
          m.prec = bits == 64 ? QUDA_DOUBLE_PRECISION : QUDA_SINGLE_PRECISION;
          const char *dim_tags[] = {"lx", "ly", "lz", "lt"};
          for (int d = 0; d < 4; d++) f.dims[d] = int_value(format, dim_tags[d], file, ildg_format);
          // ILDG files hold gauge fields: four 3x3 complex matrices per site
          m.typesize = 18 * m.prec;
          m.datacount = 4;
        }
        f.fields.push_back(r);
      }

      return f;
    }

    std::vector<FieldChecksum> read_fields(const FieldRecords &records, const std::vector<io::HostField> &fields,
                                           const int *X, QudaParity parity, const FileIOParam &param)
    {
      const auto &file = records.file;
      if (fields.size() > records.fields.size())
        errorQuda("%s holds %lu fields, fewer than the %lu to be read", file.c_str(), records.fields.size(),
                  fields.size());
      const auto N = file_dims(X, parity);
      const auto &D = records.dims;
      if (D != N)
        errorQuda("%s has dimensions %d %d %d %d, but the field's lattice is %d %d %d %d%s", file.c_str(), D[0], D[1],
                  D[2], D[3], N[0], N[1], N[2], N[3],
                  single_parity(parity) ? " (half the global x extent, as single-parity fields are stored)" : "");

      auto what = [&](size_t k) {
        const auto index = records.fields[k].index;
        return records.fields.size() > 1 || index > 0 ? "binary record " + std::to_string(index) + " of " + file : file;
      };
      std::vector<io::DataLayout> layouts;
      for (auto k = 0u; k < fields.size(); k++) {
        const auto &r = records.fields[k];
        const auto &m = r.metadata;
        if (m.typesize != static_cast<int>(fields[k].item_bytes(m.prec)))
          errorQuda("The typesize %d of %s does not match the expected datasize %lu", m.typesize, what(k).c_str(),
                    fields[k].item_bytes(m.prec));
        layouts.push_back(field_layout(fields[k], m.prec, r.data.data_offset, parity));
      }

      const io::Partitions partitions(param.io_mode, param.io_partition_grid);

      std::vector<FieldChecksum> sums;
      for (auto k = 0u; k < fields.size(); k++) {
        const auto &r = records.fields[k];
        const auto unpack = fields[k].unpacker(r.metadata.prec);
        FieldChecksum c;
        const auto bytes = io::data_bytes(layouts[k], io::global_dims(X));
        if (r.data.data_bytes != bytes)
          errorQuda("The binary data of %s is %lu bytes, but should be %lu bytes", what(k).c_str(), r.data.data_bytes,
                    bytes);
        c.sum = io::read_data(file, layouts[k], X, partitions, unpack);

        // as in QIO, a SciDAC file must have a checksum, while ILDG files from other codes have none
        if (records.native) {
          if (!r.checksum) errorQuda("%s has no %s record after its binary data", what(k).c_str(), checksum);
          c.has_checksum = true;
          c.checksum_matches = io::check_checksum(what(k), c.sum, *r.checksum, param.allow_checksum_mismatch);
        }
        sums.push_back(c);
      }
      return sums;
    }

    FieldChecksum read_field(const FieldRecords &records, const io::HostField &field, const int *X, QudaParity parity,
                             const FileIOParam &param)
    {
      return read_fields(records, {field}, X, parity, param)[0];
    }

    std::vector<io::Checksum> write_fields(const std::string &filename, const std::string &user_file_xml,
                                           const std::vector<FieldMetadata> &metadata,
                                           const std::vector<io::HostField> &fields, const int *X, QudaParity parity,
                                           const FileIOParam &param)
    {
      if (metadata.size() != fields.size())
        errorQuda("%lu metadata records for %lu fields in %s", metadata.size(), fields.size(), filename.c_str());

      // checks the grid before the file is truncated
      const io::Partitions partitions(param.io_mode, param.io_partition_grid);
      const auto N = file_dims(X, parity);

      // rank 0 writes everything but the binary data, appending each record's checksum after its data
      std::optional<io::File> file;
      std::optional<lime::Writer> writer;
      if (comm_rank() == 0) {
        file.emplace(filename, io::File::Mode::CREATE);
        writer.emplace(*file);
        writer->write(private_file_xml, file_info_xml(N, single_file_volfmt), true, false);
        writer->write(file_xml, user_file_xml, false, true);
      }

      std::vector<io::Checksum> sums;
      for (auto k = 0u; k < fields.size(); k++) {
        const auto &m = metadata[k];
        auto layout = field_layout(fields[k], m.prec, 0, parity);
        const size_t bytes = io::data_bytes(layout, io::global_dims(X));
        uint64_t data_offset = 0;
        if (comm_rank() == 0) {
          writer->write(private_record_xml,
                        record_info_xml(m.datatype, m.prec, m.colors, m.spins, m.typesize, m.datacount, m.date), true,
                        false);
          writer->write(record_xml, m.user_xml, false, false);
          if (m.ildg) {
            writer->write(ildg_format, ildg_format_xml(m.prec, N), false, false);
            if (m.ildg_lfn) writer->write(ildg_data_lfn, *m.ildg_lfn, false, false);
          }
          data_offset = writer->reserve(m.ildg ? ildg_binary_data : binary_data, bytes, false, false);
        }
        comm_broadcast(&data_offset, sizeof(data_offset));
        layout.offset = data_offset;

        auto sum = io::write_data(filename, layout, X, partitions, fields[k].packer(m.prec));
        if (comm_rank() == 0) writer->write(checksum, checksum_xml(sum.sum29, sum.sum31), false, true);
        sums.push_back(sum);
      }
      if (file) file->close();
      return sums;
    }

  } // namespace scidac

} // namespace quda
