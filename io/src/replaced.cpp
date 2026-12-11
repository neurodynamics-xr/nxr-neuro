#include "nxr/io/replaced.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>

#include "nxr/io/array_reader.h"
#include "nxr/io/database.h"
#include "nxr/io/statistic.h"   // has_table
#include "nxr/io/store.h"
#include "nxr/io/types.h"       // Json

namespace nxr::io {
namespace fs = std::filesystem;

namespace {

// every array under the live node, read slab by slab (never the whole array at once)
bool reads(const fs::path& root, const std::string& node, std::string& why) {
  try {
    const FolderStore store(root);
    for (const auto& e : fs::recursive_directory_iterator(root / node)) {
      if (e.path().filename() != "zarr.json") continue;
      std::ifstream in(e.path());
      if (Json::parse(in).value("node_type", "") != "array") continue;
      const ArrayReader a = ArrayReader::open(store, e.path().parent_path().lexically_relative(root).generic_string());
      const auto shape = a.shape();
      if (shape.empty()) { a.read(); continue; }
      std::int64_t row = static_cast<std::int64_t>(a.itemsize());
      for (std::size_t i = 1; i < shape.size(); ++i) row *= shape[i];
      const std::int64_t step = std::max<std::int64_t>(1, (std::int64_t{64} << 20) / std::max<std::int64_t>(1, row));
      std::vector<std::int64_t> start(shape.size(), 0), stop = shape;
      for (std::int64_t at = 0; at < shape[0]; at += step) {
        start[0] = at;
        stop[0] = std::min(shape[0], at + step);
        a.read(start, stop);
      }
    }
    return true;
  } catch (const std::exception& e) {
    why = e.what();
    return false;
  }
}

}  // namespace

bool keep_replaced() {
  const char* v = std::getenv("NXR_KEEP_REPLACED");
  return v && *v && std::string(v) != "0";
}

ReplacedCopy replaced_copy(const fs::path& root, const std::string& aside) {
  ReplacedCopy c;
  c.aside = aside;
  c.node = aside.substr(aside.find('/') + 1);
  for (const auto& e : fs::recursive_directory_iterator(root / aside))
    if (e.is_regular_file() && !e.is_symlink()) c.bytes += e.file_size();
  c.superseded = fs::is_regular_file(root / c.node / "zarr.json");
  return c;
}

std::vector<ReplacedCopy> list_replaced(const fs::path& root, const std::string& within) {
  std::vector<ReplacedCopy> out;
  for (const auto& top : fs::directory_iterator(root)) {
    if (!top.is_directory() || top.is_symlink() || top.path().filename().string().rfind("_replaced-", 0) != 0) continue;
    for (auto it = fs::recursive_directory_iterator(top.path()); it != fs::recursive_directory_iterator(); ++it) {
      if (!it->is_directory() || !fs::is_regular_file(it->path() / "zarr.json")) continue;   // a node's folder; the folders above it hold no zarr.json
      it.disable_recursion_pending();
      ReplacedCopy c = replaced_copy(root, it->path().lexically_relative(root).generic_string());
      if (within.empty() || c.node.rfind(within + "/", 0) == 0) out.push_back(std::move(c));
    }
  }
  std::sort(out.begin(), out.end(), [](const ReplacedCopy& a, const ReplacedCopy& b) { return a.aside < b.aside; });
  return out;
}

std::vector<ReplacedCopy> drop_replaced(const fs::path& root, const std::vector<ReplacedCopy>& copies, Database* db) {
  std::vector<ReplacedCopy> dropped;
  const bool digests = db && has_table(*db, "key_digest");
  for (const ReplacedCopy& c : copies) {
    if (!c.superseded || c.aside.rfind("_replaced-", 0) != 0) continue;
    std::string why;
    if (!reads(root, c.node, why)) {
      std::cerr << "nxr-neuro: kept " << c.aside << ": the new " << c.node << " does not read (" << why << ")\n";
      continue;
    }
    fs::remove_all(root / c.aside);
    if (digests) db->execute("DELETE FROM key_digest WHERE key >= ? AND key < ?", {Value(c.aside + "/"), Value(c.aside + "0")});
    // the folders the copy leaves empty go too, up to the `_replaced-*` folder itself
    for (fs::path p = fs::path(c.aside).parent_path(); !p.empty() && fs::is_empty(root / p); p = p.parent_path()) fs::remove(root / p);
    dropped.push_back(c);
  }
  return dropped;
}

}  // namespace nxr::io
