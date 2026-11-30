// Comma-separated tables as RFC 4180 writes them (and any other one-character separator): a header row, then rows of cells; a cell may be quoted with `"`, a quote inside a
// quoted cell doubled, a separator or a line break inside quotes kept. UTF-8 (a byte-order mark skipped), LF or CRLF line ends, blank lines skipped. A row whose cell count
// differs from the header's is refused with its line number, as tsv::read refuses one. The result is a tsv::Table (text cells; the caller reads its numbers). Pure: bytes in.
#pragma once
#include "nxr/formats/byte_source.h"
#include "nxr/formats/tsv.h"

namespace nxr::formats::csv {

tsv::Table read(const ByteSource& src, char separator = ',');
tsv::Table read_file(const std::string& path, char separator = ',');

}  // namespace nxr::formats::csv
