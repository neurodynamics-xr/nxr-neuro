#include "nxr/pipelines/cache.h"
#include "nxr/io/subject_reads.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace nxr::pipelines {

Json CacheKey::json() const {
  Json j = Json::object();
  j["pipeline"] = pipeline;
  j["params"] = params;
  if (j["params"].is_object()) j["params"].erase("preset");   // a preset is only a named parameter set (consolidation spec 4.2): its name is provenance, never part of the key; equal parameters are one cached result
  j["input"] = input;
  return j;   // the code's version (`compute`: release + commit) is NOT part of the key: a result is valid whatever commit made it; it is recorded beside the key (stamp)
}

// the key, and BESIDE it the code that made the result (recorded, never compared: the PI, 2026-11-30: "nothing should condition its use based on the commit")
Json stamp(const CacheKey& key) { return Json{{"cache", key.json()}, {"made_with", Json{{"nxr_compute", key.compute}}}}; }

namespace {
// nlohmann's ordered_json compares objects key by key irrespective of order; normalise anyway by comparing sorted dumps of the parts.
bool same(const Json& a, const Json& b) { return a == b; }
}  // namespace

std::string mesh_key(const std::vector<std::int32_t>& faces) {
  std::uint32_t h = 0x811C9DC5u;
  for (std::int32_t f : faces) {
    const auto u = static_cast<std::uint32_t>(f);
    for (int b = 0; b < 4; ++b) h = (h ^ ((u >> (8 * b)) & 0xFFu)) * 0x01000193u;   // little-endian bytes
  }
  char buf[32];
  std::snprintf(buf, sizeof buf, "%zu:%08x", faces.size() / 3, h);
  return buf;
}

std::string positions_key(const std::vector<double>& vertices) {
  std::uint64_t h = 0xCBF29CE484222325ull;
  for (double d : vertices) {
    const float f = static_cast<float>(d);
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    for (int b = 0; b < 4; ++b) h = (h ^ ((u >> (8 * b)) & 0xFFu)) * 0x100000001B3ull;
  }
  char buf[48];
  std::snprintf(buf, sizeof buf, "%zu:%016llx", vertices.size() / 3, static_cast<unsigned long long>(h));
  return buf;
}

std::optional<Row> find_cached(const nxr::io::Database& db, const std::string& subject_id, const std::string& table, const CacheKey& key,
                               const std::optional<std::string>& path) {
  if (std::find(std::begin(nxr::io::kStatusTables), std::end(nxr::io::kStatusTables), table) == std::end(nxr::io::kStatusTables) || table == "subject")
    throw nxr::io::Error(nxr::io::code::invalid_argument, "find_cached: " + table + " is not a node table (manifold, selection, field, operator)");
  const Json want = key.json();
  // a Selection has no producer_json: its producer records how it was made in params_json (the Studio's searchAtlas: params_json.search), the key under "cache"
  const std::string col = nxr::io::producer_column(table);
  for (const Row& r : nxr::io::producer_rows(db, subject_id, table, path, key.pipeline)) {   // only this pipeline's rows are parsed
    Json p = Json::parse(nxr::io::text(r, col), nullptr, false);
    if (!p.is_object() || !p.contains("cache") || !p["cache"].is_object()) continue;
    Json have = p["cache"];
    have.erase("compute");                                                  // a result stored before the rule carries the code's version in its key: never compared
    if (same(have, want)) return r;
  }
  return std::nullopt;
}

AsideFolder replaced_aside(const nxr::io::DatasetWriter& ds, const nxr::io::SubjectWriter& sub, const std::string& date, int n) {
  const std::string stem = "_replaced-" + date + (n > 1 ? "-" + std::to_string(n) : std::string());
  if (ds.is_package()) return {nxr::io::join_key(sub.prefix(), stem), (ds.root() / stem).string()};
  const std::string base = stem + "/" + nxr::io::text(sub.row(), "path");
  return {base, (ds.root() / base).string()};
}

// Arrays and rows of a name already stored: refused, or (replace) moved aside - never deleted - and the rows removed.
std::string clear_stored(nxr::io::DatasetWriter& ds, nxr::io::SubjectWriter& sub, const std::vector<std::pair<const char*, std::string>>& nodes, bool replace, const std::string& what, bool& replaced) {
  using namespace nxr::io;
  std::string moved;
  std::vector<std::pair<std::string, Row>> have;
  for (const auto& [table, path] : nodes) if (const auto r = sub.find(table, path)) have.emplace_back(table, *r);
  if (have.empty()) return moved;
  if (!replace) throw Error(code::already_exists, sub.name() + ": " + what + " already exists (made by another job); pass --replace");
  for (const auto& [table, r] : have) {
    replaced = true;
    const std::string loc = table == "selection" ? opt_text(r, "array_path").value_or("") : opt_text(r, "path").value_or("");
    if (!loc.empty() && sub.store().exists_prefix(loc)) {
      // a folder of its own for each replacement of the same node the same day (`_replaced-<date>`, then `-2`, `-3`, …): never over what an earlier one moved
      const std::string date = now_utc(false).substr(0, 10);
      int n = 1;
      AsideFolder aside = replaced_aside(ds, sub, date, n);
      while (ds.node_store().exists_prefix(nxr::io::join_key(aside.base, loc))) aside = replaced_aside(ds, sub, date, ++n);
      sub.datastore().rename_prefix(nxr::io::join_key(sub.prefix(), loc), nxr::io::join_key(aside.base, loc));
      sub.moved_aside.push_back((std::filesystem::path(aside.on_disk) / loc).lexically_relative(ds.root()).generic_string());
      moved = aside.on_disk;
    }
    sub.remove(table, text(r, "id"));
  }
  return moved;
}

}  // namespace nxr::pipelines
