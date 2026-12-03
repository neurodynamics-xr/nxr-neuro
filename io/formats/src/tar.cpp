#include "nxr/formats/tar.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>

#include "nxr/formats/deflate.h"
#include "nxr/formats/errors.h"

namespace nxr::formats::tar {

namespace {
constexpr std::size_t kBlock = 512;

std::string field(const unsigned char* h, std::size_t at, std::size_t n) {
  std::size_t len = 0;
  while (len < n && h[at + len] != 0) ++len;
  return std::string(reinterpret_cast<const char*>(h + at), len);
}
// a numeric field: octal text (spaces and NULs around it), or base-256 when its first byte has the high bit set
std::uint64_t number(const unsigned char* h, std::size_t at, std::size_t n) {
  if (h[at] & 0x80) {
    std::uint64_t v = h[at] & 0x7f;
    for (std::size_t i = 1; i < n; ++i) v = (v << 8) | h[at + i];
    return v;
  }
  std::uint64_t v = 0;
  bool digits = false;
  for (std::size_t i = 0; i < n; ++i) {
    const unsigned char c = h[at + i];
    if (c >= '0' && c <= '7') { v = v * 8 + (c - '0'); digits = true; }
    else if (c == 0 || c == ' ') { if (digits) break; }
    else throw format_error("tar: a numeric header field holds '" + std::string(1, static_cast<char>(c)) + "'");
  }
  return v;
}
bool all_zero(const unsigned char* h) {
  for (std::size_t i = 0; i < kBlock; ++i) if (h[i]) return false;
  return true;
}
// the pax records "LEN key=value\n": the value of `key`, or empty
std::string pax_value(const unsigned char* d, std::size_t n, const std::string& key) {
  std::size_t p = 0;
  while (p < n) {
    std::size_t sp = p;
    while (sp < n && d[sp] != ' ') ++sp;
    if (sp >= n) break;
    const std::size_t len = static_cast<std::size_t>(std::stoull(std::string(reinterpret_cast<const char*>(d + p), sp - p)));
    if (len == 0 || p + len > n) throw format_error("tar: a pax record runs past its header");
    const std::string rec(reinterpret_cast<const char*>(d + sp + 1), len - (sp + 1 - p) - 1);
    const auto eq = rec.find('=');
    if (eq != std::string::npos && rec.substr(0, eq) == key) return rec.substr(eq + 1);
    p += len;
  }
  return {};
}
}  // namespace

Archive Archive::from_bytes(const std::vector<unsigned char>& bytes, std::uint64_t max_size) {
  Archive a;
  if (bytes.size() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b) a.data_ = inflate_bytes(bytes.data(), bytes.size(), DeflateWrapper::gzip, 0, static_cast<std::size_t>(max_size));
  else a.data_ = bytes;
  const std::vector<unsigned char>& d = a.data_;
  std::size_t p = 0;
  std::string long_name;
  while (true) {
    if (p + kBlock > d.size()) throw format_error("tar: the archive ends inside a header (no end-of-archive blocks)");
    const unsigned char* h = d.data() + p;
    if (all_zero(h)) break;
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < kBlock; ++i) sum += (i >= 148 && i < 156) ? ' ' : h[i];
    if (sum != number(h, 148, 8)) throw format_error("tar: a header's checksum does not match (at byte " + std::to_string(p) + ")");
    const std::uint64_t size = number(h, 124, 12);
    const char type = static_cast<char>(h[156]);
    const std::size_t data_at = p + kBlock;
    if (data_at + size > d.size()) throw format_error("tar: a member runs past the end of the archive");
    std::string name = field(h, 0, 100);
    if (std::memcmp(h + 257, "ustar", 5) == 0) {
      const std::string prefix = field(h, 345, 155);
      if (!prefix.empty()) name = prefix + "/" + name;
    }
    if (type == 'x') {
      const std::string path = pax_value(d.data() + data_at, static_cast<std::size_t>(size), "path");
      if (!path.empty()) long_name = path;
    } else if (type == 'L') {
      long_name = field(d.data() + data_at, 0, static_cast<std::size_t>(size));
    } else if (type == 'g') {
      // a global pax header: nothing a member needs
    } else {
      if (!long_name.empty()) { name = long_name; long_name.clear(); }
      if (type == '0' || type == '\0' || type == '7') a.members_.push_back(Member{name, data_at, size});
    }
    p = data_at + static_cast<std::size_t>((size + kBlock - 1) / kBlock * kBlock);
  }
  return a;
}

Archive Archive::open_file(const std::string& path, std::uint64_t max_size) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw io_error("tar: cannot open " + path);
  const std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  return from_bytes(bytes, max_size);
}

std::vector<unsigned char> Archive::read(const Member& m) const {
  if (m.offset + m.size > data_.size()) throw range_error("tar: member " + m.name + " is not in this archive");
  return std::vector<unsigned char>(data_.begin() + static_cast<std::ptrdiff_t>(m.offset), data_.begin() + static_cast<std::ptrdiff_t>(m.offset + m.size));
}

std::vector<unsigned char> write(const std::vector<std::pair<std::string, std::vector<unsigned char>>>& files) {
  std::vector<unsigned char> out;
  for (const auto& [name, data] : files) {
    if (name.size() >= 100) throw refused("tar: the writer takes names under 100 bytes (" + name + ")");
    unsigned char h[kBlock] = {};
    std::memcpy(h, name.data(), name.size());
    std::snprintf(reinterpret_cast<char*>(h + 100), 8, "%07o", 0644);
    std::snprintf(reinterpret_cast<char*>(h + 108), 8, "%07o", 0);
    std::snprintf(reinterpret_cast<char*>(h + 116), 8, "%07o", 0);
    std::snprintf(reinterpret_cast<char*>(h + 124), 12, "%011llo", static_cast<unsigned long long>(data.size()));
    std::snprintf(reinterpret_cast<char*>(h + 136), 12, "%011o", 0);
    h[156] = '0';
    std::memcpy(h + 257, "ustar", 6);
    h[263] = '0';
    h[264] = '0';
    std::memset(h + 148, ' ', 8);
    unsigned sum = 0;
    for (unsigned char c : h) sum += c;
    std::snprintf(reinterpret_cast<char*>(h + 148), 8, "%06o", sum);
    h[155] = ' ';
    out.insert(out.end(), h, h + kBlock);
    out.insert(out.end(), data.begin(), data.end());
    out.resize((out.size() + kBlock - 1) / kBlock * kBlock, 0);
  }
  out.resize(out.size() + 2 * kBlock, 0);
  return out;
}

}  // namespace nxr::formats::tar
