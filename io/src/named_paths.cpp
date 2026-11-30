#include "named_paths.h"

#include <algorithm>
#include <functional>

#include "nxr/io/errors.h"
#include "nxr/io/selection_measurement.h"
#include "nxr/io/selection_store.h"
#include "nxr/io/statistic.h"
#include "nxr/io/writer.h"
#include <set>

namespace nxr::io {

namespace {
std::string fold(const std::string& s) {
  std::string t = s;
  std::transform(t.begin(), t.end(), t.begin(), [](unsigned char c) { return static_cast<char>(c < 128 ? std::tolower(c) : c); });
  return t;
}
bool starts_with(const std::string& s, const std::string& p) { return s.size() >= p.size() && s.compare(0, p.size(), p) == 0; }
}  // namespace

std::vector<std::pair<std::string, std::string>> named_paths(const Database& db, const std::string& subject_id) {
  std::vector<std::pair<std::string, std::string>> out;
  std::set<std::string> have;
  for (const auto& n : namings(db, subject_id))
    if (have.insert(n.path).second) out.push_back({n.path, n.table + " " + n.id});
  return out;
}

bool still_names(const Database& db, const Naming& n) {
  if (n.table == "geometry") return db.one("SELECT 1 FROM geometry g JOIN manifold m ON m.geometry_id = g.id WHERE g.id = ? LIMIT 1", {n.id}).has_value();
  if (n.table == "topology") return db.one("SELECT 1 FROM topology t JOIN manifold m ON m.topology_id = t.id WHERE t.id = ? LIMIT 1", {n.id}).has_value();
  if (n.table == "selection measurement of")
    return db.one("SELECT 1 FROM selection_measurement WHERE selection_id = ? AND array_path = ? LIMIT 1", {n.id, n.raw}).has_value();
  return db.one("SELECT 1 FROM \"" + n.table + "\" WHERE id = ?", {n.id}).has_value();   // field, operator, manifold, selection: the row (its path columns never change)
}

std::vector<Naming> namings(const Database& db, const std::string& subject_id) {
  std::vector<Naming> out;
  auto add = [&](const Row& r, const std::string& col, const std::string& table) {
    if (is_null(r, col)) return;
    const std::string raw = text(r, col);
    std::string q = raw;
    while (!q.empty() && q.front() == '/') q.erase(q.begin());
    while (!q.empty() && q.back() == '/') q.pop_back();
    if (!q.empty()) out.push_back({q, table, text(r, "id"), raw});
  };
  struct Col { const char* table; const char* sql; };
  const Col columns[] = {
      {"field", "SELECT id, path AS p FROM field WHERE subject_id = ?"},
      {"operator", "SELECT id, path AS p FROM operator WHERE subject_id = ?"},
      {"manifold", "SELECT id, path AS p FROM manifold WHERE subject_id = ?"},
      // a geometry's positions and a topology's cells name arrays only while a manifold stands on them (the rows a manifold's delete leaves behind name nothing)
      {"geometry", "SELECT g.id AS id, g.positions_path AS p FROM geometry g JOIN manifold m ON m.geometry_id = g.id WHERE g.subject_id = ?"},
      {"topology", "SELECT DISTINCT c.topology_id AS id, c.path AS p FROM topology_cell c JOIN topology t ON t.id = c.topology_id "
                   "JOIN manifold m ON m.topology_id = t.id WHERE t.subject_id = ?"},
  };
  // the selections' paths come from the selection store (and the measurements' from the measurement module), in the places the columns had
  auto add_pairs = [&](const std::vector<std::pair<std::string, std::string>>& pairs, const std::string& table) {
    for (const auto& [id, path] : pairs) add(Row{{"id", id}, {"p", path}}, "p", table);
  };
  for (const auto& c : columns) {
    for (const auto& r : db.all(c.sql, {subject_id})) add(r, "p", c.table);
    if (std::string(c.table) == "field") add_pairs(selection::named_paths_of(db, subject_id), "selection");
  }
  add_pairs(selection::measurement_array_paths_of_subject(db, subject_id), "selection measurement of");

  auto from_json = [&](const std::string& sql, const std::string& table, const std::function<std::vector<Json>(const Json&)>& paths) {
    for (const auto& r : db.all(sql, {subject_id})) {
      Json j;
      try { j = Json::parse(text(r, "j")); } catch (...) { continue; }  // not JSON: names nothing
      if (!j.is_object()) continue;
      for (const auto& p : paths(j)) {
        if (!p.is_string()) continue;  // as the Studio's `add`: only a string names a path
        Row one{{"id", text(r, "id")}, {"p", p.get<std::string>()}};
        add(one, "p", table);
      }
    }
  };
  for (const auto& [sid, params] : selection::params_naming_arrays(db, subject_id)) {
    Json j;
    try { j = Json::parse(params); } catch (...) { continue; }  // not JSON: names nothing
    if (!j.is_object()) continue;
    std::vector<Json> v;
    v.push_back(j.contains("weights") ? j["weights"] : Json());
    v.push_back(j.contains("spans_path") ? j["spans_path"] : Json());      // a spans set's members: ONE array [k x 3] (start, stop, code)
    if (j.contains("atlas") && j["atlas"].is_object()) {
      v.push_back(j["atlas"].contains("node") ? j["atlas"]["node"] : Json());
      v.push_back(j["atlas"].contains("areas") ? j["atlas"]["areas"] : Json());
    }
    for (const auto& p : v)
      if (p.is_string()) add(Row{{"id", sid}, {"p", p.get<std::string>()}}, "p", "selection");
  }
  from_json("SELECT id, producer_json AS j FROM manifold WHERE subject_id = ? AND producer_json LIKE '%\"kinds\"%'", "manifold", [](const Json& j) {
    std::vector<Json> v;
    if (j.contains("spectrum") && j["spectrum"].is_object() && j["spectrum"].contains("kinds")) v.push_back(j["spectrum"]["kinds"]);
    return v;
  });
  return out;
}

std::string fold_path(const std::string& p) { return fold(p); }

bool has_path_refs(const Database& db) {
  return has_table(db, "path_ref") && db.one("SELECT 1 AS x FROM meta WHERE key = 'path_refs_2026_11_30'").has_value();
}

std::optional<std::string> ref_overlapping(const Database& db, const std::string& subject_id, const std::string& path) {
  std::string folded = path;
  while (!folded.empty() && folded.front() == '/') folded.erase(folded.begin());
  while (!folded.empty() && folded.back() == '/') folded.pop_back();
  folded = fold(folded);
  if (folded.empty()) return std::nullopt;
  const auto naming = [](const Row& r) { return text(r, "table_name") + " " + text(r, "row_id"); };
  // the path itself, or a folder holding it
  for (std::string at = folded;;) {
    if (const auto r = db.one("SELECT table_name, row_id FROM path_ref WHERE subject_id = ? AND folded = ? LIMIT 1", {subject_id, at})) return naming(*r);
    const auto cut = at.rfind('/');
    if (cut == std::string::npos) break;
    at = at.substr(0, cut);
  }
  // something inside it: the folded paths after "<path>/" and before "<path>0" ('0' follows '/')
  if (const auto r = db.one("SELECT table_name, row_id FROM path_ref WHERE subject_id = ? AND folded > ? AND folded < ? LIMIT 1", {subject_id, folded + "/", folded + "0"}))
    return naming(*r);
  return std::nullopt;
}

std::vector<std::string> freed_paths(const Database& db, const std::string& subject_id, const std::function<void()>& del) {
  db.execute("CREATE TEMP TABLE IF NOT EXISTS path_ref_freed (subject_id TEXT, path TEXT)");
  db.execute("DELETE FROM temp.path_ref_freed");
  db.execute("CREATE TEMP TRIGGER IF NOT EXISTS path_ref_freed_ad AFTER DELETE ON main.path_ref BEGIN INSERT INTO path_ref_freed (subject_id, path) VALUES (OLD.subject_id, OLD.path); END");
  std::vector<std::string> out;
  try {
    del();
    std::set<std::string> seen;
    for (const auto& r : db.all("SELECT DISTINCT path FROM temp.path_ref_freed WHERE subject_id = ?", {subject_id})) {
      const std::string p = text(r, "path");
      if (seen.insert(fold(p)).second && !ref_overlapping(db, subject_id, p)) out.push_back(p);
    }
  } catch (...) {
    db.execute("DROP TRIGGER IF EXISTS temp.path_ref_freed_ad");
    throw;
  }
  db.execute("DROP TRIGGER IF EXISTS temp.path_ref_freed_ad");
  return out;
}

bool overlaps(const std::string& a, const std::string& b) {
  const std::string x = fold(a), y = fold(b);
  return x == y || starts_with(x, y + "/") || starts_with(y, x + "/");
}

std::optional<std::pair<std::string, std::string>> named_overlapping(const std::vector<std::pair<std::string, std::string>>& named,
                                                                     const std::string& path) {
  for (const auto& q : named) if (overlaps(q.first, path)) return q;
  return std::nullopt;
}

bool named_by_remaining(const Database& db, const std::optional<std::string>& dataset, const std::string& location) {
  if (!dataset) return false;
  for (const auto& s : db.all("SELECT id, path FROM subject")) {
    const std::string prefix = *dataset + "/" + text(s, "path") + "/";
    if (!starts_with(location, prefix)) continue;
    if (has_path_refs(db)) return ref_overlapping(db, text(s, "id"), location.substr(prefix.size())).has_value();
    return named_overlapping(named_paths(db, text(s, "id")), location.substr(prefix.size())).has_value();
  }
  return false;
}

bool remove_store_node(Store& store, const std::string& rel) {
  const std::string location = rel;
  std::vector<std::string> segs;
  std::size_t at = 0;
  while (true) {
    const std::size_t k = rel.find('/', at);
    segs.push_back(rel.substr(at, k == std::string::npos ? std::string::npos : k - at));
    if (k == std::string::npos) break;
    at = k + 1;
  }
  for (const auto& x : segs)
    if (x.empty() || x == "." || x == ".." || x.find('\\') != std::string::npos || x.find('\0') != std::string::npos) throw Error(code::invalid_argument, location + ": not a path inside the store — refused");
  if (!store.exists_prefix("")) return false;
  if (store.is_link("")) throw Error(code::invalid_argument, "the store is a link — refused");
  std::string dir;
  for (const auto& seg : segs) {
    const Listing in = store.list(dir);   // the names found EXACTLY, byte-equal
    const bool group = std::find(in.prefixes.begin(), in.prefixes.end(), seg) != in.prefixes.end();
    const bool value = std::find(in.keys.begin(), in.keys.end(), seg) != in.keys.end();
    if (!group && !value) return false;
    dir = join_key(dir, seg);
    if (store.is_link(dir)) throw Error(code::invalid_argument, location + ": a link — refused");
    if (!group) throw Error(code::invalid_argument, location + ": not a group — refused");
  }
  store.erase_prefix(dir);
  return true;
}

std::vector<std::string> deleting_rows(const Database& db, Store& store, const std::string& subject_id, const std::function<void()>& del) {
  if (has_path_refs(db)) {
    std::vector<std::string> removed;
    for (const auto& p : freed_paths(db, subject_id, del))
      try { if (remove_store_node(store, p)) removed.push_back(p); } catch (const Error&) {}
    return removed;
  }
  // one walk of the namings; after the delete each naming row is looked up by its id (as remove_node does), never a second walk
  const std::vector<Naming> before = namings(db, subject_id);
  del();
  std::vector<std::pair<std::string, std::string>> remaining;
  std::set<std::string> still, freed_seen;
  for (const auto& n : before)
    if (still_names(db, n) && still.insert(fold_path(n.path)).second) remaining.push_back({n.path, n.table + " " + n.id});
  std::vector<std::string> removed;
  for (const auto& n : before) {
    if (still.count(fold_path(n.path)) || !freed_seen.insert(fold_path(n.path)).second || named_overlapping(remaining, n.path)) continue;
    try { if (remove_store_node(store, n.path)) removed.push_back(n.path); } catch (const Error&) {}
  }
  return removed;
}

std::optional<std::string> named_by(const Database& db, const std::string& subject_id, const std::string& rel) {
  if (has_path_refs(db)) return ref_overlapping(db, subject_id, rel);
  if (const auto q = named_overlapping(named_paths(db, subject_id), rel)) return q->second;
  return std::nullopt;
}

}  // namespace nxr::io
