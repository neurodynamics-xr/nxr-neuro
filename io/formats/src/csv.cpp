#include "nxr/formats/csv.h"

#include "nxr/formats/errors.h"

namespace nxr::formats::csv {

tsv::Table read(const ByteSource& src, char separator) {
  const std::string text = src.string(0, static_cast<std::size_t>(src.size()));
  std::size_t pos = 0;
  if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF && static_cast<unsigned char>(text[1]) == 0xBB && static_cast<unsigned char>(text[2]) == 0xBF) pos = 3;
  tsv::Table t;
  bool have_header = false;
  std::size_t line_no = 1;
  std::vector<std::string> cells;
  std::string cell;
  bool quoted = false, any = false;   // any: the row has a cell or a separator (a blank line has neither)
  std::size_t start_line = line_no;
  auto end_row = [&] {
    if (!any && cell.empty()) return;   // a blank line
    cells.push_back(cell);
    cell.clear();
    if (!have_header) {
      t.columns = std::move(cells);
      have_header = true;
    } else {
      if (cells.size() != t.columns.size())
        throw format_error("CSV: line " + std::to_string(start_line) + " has " + std::to_string(cells.size()) + " cells, the header has " + std::to_string(t.columns.size()));
      t.rows.push_back(std::move(cells));
    }
    cells.clear();
    any = false;
  };
  while (pos < text.size()) {
    const char c = text[pos++];
    if (quoted) {
      if (c == '"') {
        if (pos < text.size() && text[pos] == '"') { cell += '"'; ++pos; }
        else quoted = false;
      } else {
        if (c == '\n') ++line_no;
        cell += c;
      }
      continue;
    }
    if (c == '"' && cell.empty()) { quoted = true; any = true; continue; }
    if (c == separator) { cells.push_back(cell); cell.clear(); any = true; continue; }
    if (c == '\r' && pos < text.size() && text[pos] == '\n') continue;
    if (c == '\n') {
      end_row();
      ++line_no;
      start_line = line_no;
      continue;
    }
    cell += c;
    any = true;
  }
  if (quoted) throw format_error("CSV: a quoted cell opened on line " + std::to_string(start_line) + " is never closed");
  end_row();
  if (!have_header) throw format_error("CSV: no header row");
  return t;
}

tsv::Table read_file(const std::string& path, char separator) { return read(FileSource(path), separator); }

}  // namespace nxr::formats::csv
