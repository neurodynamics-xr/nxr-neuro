#include "nxr/io/selection_store.h"
#include "nxr/io/selection_measurement.h"
#include "nxr/io/subject_package.h"

#include <algorithm>
#include <cctype>
#include <functional>
#include <iostream>
#include <memory>
#include <map>
#include <set>

#include "nxr/io/bundle.h"
#include "nxr/io/hash.h"
#include "nxr/io/object_store.h"
#include "nxr/io/store_from_56.h"
#include "nxr/io/small_file_store.h"
#include "nxr/io/statistic.h"

#include <sqlite3.h>

namespace fs = std::filesystem;

namespace nxr::io {

namespace {

const char* const kPackageTables =
    "CREATE TABLE IF NOT EXISTS anchor_row (table_name TEXT NOT NULL, row_id TEXT NOT NULL, from_subject_id TEXT NOT NULL, PRIMARY KEY (table_name, row_id)) STRICT;\n"
    "CREATE TABLE IF NOT EXISTS origin (table_name TEXT NOT NULL, row_id TEXT NOT NULL, source TEXT NOT NULL, licence TEXT NOT NULL, attribution TEXT NOT NULL,"
    " redistributable INTEGER NOT NULL CHECK (redistributable IN (0, 1)), PRIMARY KEY (table_name, row_id)) STRICT;\n"
    // the few measurements that name an array, found without reading the 10^5 that hold a value (what a node's delete asks: which arrays its rows name)
    "CREATE INDEX IF NOT EXISTS selection_measurement_array_path ON selection_measurement (array_path, selection_id) WHERE array_path IS NOT NULL;\n"
    // recovery at every open asks for the rows not complete: these hold only them (normally none), so it reads no table
    "CREATE INDEX IF NOT EXISTS statistic_incomplete ON statistic (status) WHERE status <> 'complete';\n"
    "CREATE INDEX IF NOT EXISTS manifold_incomplete ON manifold (status) WHERE status <> 'complete';\n"
    "CREATE INDEX IF NOT EXISTS selection_incomplete ON selection (status) WHERE status <> 'complete';\n"
    "CREATE INDEX IF NOT EXISTS field_incomplete ON field (status) WHERE status <> 'complete';\n"
    "CREATE INDEX IF NOT EXISTS operator_incomplete ON operator (status) WHERE status <> 'complete';\n"
    "CREATE INDEX IF NOT EXISTS subject_incomplete ON subject (status) WHERE status <> 'complete';\n"
    // a node of the subject by NAME, and a statistic by PATH (the other classes' paths are unique per subject already) (Subject::by_id_or_name, SubjectWriter::find and by_name, what every add asks before it writes: is the name taken, is the path
    // taken): without these each add scanned every node of its class in the subject, so a template written with thousands of statistics paid a table scan a write
    "CREATE INDEX IF NOT EXISTS statistic_subject_name ON statistic (subject_id, name);\n"
    "CREATE INDEX IF NOT EXISTS statistic_subject_path ON statistic (subject_id, path);\n"
    "CREATE INDEX IF NOT EXISTS field_subject_name ON field (subject_id, name);\n"
    "CREATE INDEX IF NOT EXISTS operator_subject_name ON operator (subject_id, name);\n"
    "CREATE INDEX IF NOT EXISTS manifold_subject_name ON manifold (subject_id, name);\n"
    "CREATE INDEX IF NOT EXISTS selection_subject_name ON selection (subject_id, name);\n"
    // the output cache's lookup (producer_rows, Subject::cached): a node of the subject by its cache key's pipeline, the expression written as they write it
    "CREATE INDEX IF NOT EXISTS field_cache_pipeline ON field (subject_id, (CASE WHEN json_valid(producer_json) THEN json_extract(producer_json, '$.cache.pipeline') END)) WHERE status = 'complete';\n"
    "CREATE INDEX IF NOT EXISTS operator_cache_pipeline ON operator (subject_id, (CASE WHEN json_valid(producer_json) THEN json_extract(producer_json, '$.cache.pipeline') END)) WHERE status = 'complete';\n"
    "CREATE INDEX IF NOT EXISTS manifold_cache_pipeline ON manifold (subject_id, (CASE WHEN json_valid(producer_json) THEN json_extract(producer_json, '$.cache.pipeline') END)) WHERE status = 'complete';\n"
    "CREATE INDEX IF NOT EXISTS statistic_cache_pipeline ON statistic (subject_id, (CASE WHEN json_valid(producer_json) THEN json_extract(producer_json, '$.cache.pipeline') END)) WHERE status = 'complete';\n"
    "CREATE INDEX IF NOT EXISTS selection_cache_pipeline ON selection (subject_id, (CASE WHEN json_valid(params_json) THEN json_extract(params_json, '$.cache.pipeline') END)) WHERE status = 'complete';\n";

// WHICH STORE PATHS THE ROWS NAME, KEPT AS ROWS (path_ref): one row per (naming row, path), kept by triggers on every table whose rows name a
// path, so no writer has to know about it, and a delete asks "is this path still named" by an indexed lookup instead of walking the subject
// (named_paths.cpp). The namings are named_paths' exactly: a field's, operator's and manifold's path; a manifold's spectrum kinds; the geometry
// positions and topology cells a manifold stands on (named by the manifold, so they stop being named when no manifold stands on them); a
// selection's path, array path, a set's member labels and the arrays its parameters name; a measurement row's array. `folded` is the path as
// overlaps() compares it (slashes trimmed, ASCII lower case: SQLite's lower() folds ASCII only).
std::string json_text(const std::string& column, const std::string& at) {   // a string at a JSON path, never an error on a value that is not JSON
  return "CASE WHEN json_valid(" + column + ") THEN CASE WHEN json_type(" + column + ", '" + at + "') = 'text' THEN json_extract(" + column + ", '" + at + "') END END";
}
// the namings of the manifolds whose id is in `ids` (a SELECT of ids), as rows to insert
std::string manifold_refs(const std::string& ids) {
  return "INSERT INTO path_ref (subject_id, folded, path, table_name, row_id) SELECT subject_id, lower(p), p, 'manifold', id FROM ("
         "SELECT m.subject_id, m.id, trim(m.path, '/') AS p FROM manifold m WHERE m.id IN (" + ids + ") "
         "UNION ALL SELECT m.subject_id, m.id, trim(" + json_text("m.producer_json", "$.spectrum.kinds") + ", '/') FROM manifold m WHERE m.id IN (" + ids + ") "
         "UNION ALL SELECT m.subject_id, m.id, trim(g.positions_path, '/') FROM manifold m JOIN geometry g ON g.id = m.geometry_id WHERE m.id IN (" + ids + ") "
         "UNION ALL SELECT m.subject_id, m.id, trim(c.path, '/') FROM manifold m JOIN topology_cell c ON c.topology_id = m.topology_id WHERE m.id IN (" + ids + ")"
         ") WHERE p IS NOT NULL AND p <> '';";
}
std::string plain_refs(const std::string& table, const std::string& ids) {   // field, operator: the path
  return "INSERT INTO path_ref (subject_id, folded, path, table_name, row_id) SELECT subject_id, lower(trim(path, '/')), trim(path, '/'), '" + table + "', id FROM " + table +
         " WHERE id IN (" + ids + ") AND path IS NOT NULL AND trim(path, '/') <> '';";
}
std::string selection_refs(const std::string& ids) {
  return "INSERT INTO path_ref (subject_id, folded, path, table_name, row_id) SELECT subject_id, lower(p), p, 'selection', id FROM ("
         "SELECT subject_id, id, trim(path, '/') AS p FROM selection WHERE id IN (" + ids + ") "
         "UNION ALL SELECT subject_id, id, trim(array_path, '/') FROM selection WHERE id IN (" + ids + ") "
         "UNION ALL SELECT subject_id, id, trim(array_path || '.labels', '/') FROM selection WHERE id IN (" + ids + ") AND type = 'set' AND array_path IS NOT NULL "
         "UNION ALL SELECT subject_id, id, trim(" + json_text("params_json", "$.weights") + ", '/') FROM selection WHERE id IN (" + ids + ") "
         "UNION ALL SELECT subject_id, id, trim(" + json_text("params_json", "$.spans_path") + ", '/') FROM selection WHERE id IN (" + ids + ") "
         "UNION ALL SELECT subject_id, id, trim(" + json_text("params_json", "$.atlas.node") + ", '/') FROM selection WHERE id IN (" + ids + ") "
         "UNION ALL SELECT subject_id, id, trim(" + json_text("params_json", "$.atlas.areas") + ", '/') FROM selection WHERE id IN (" + ids + ")"
         ") WHERE p IS NOT NULL AND p <> '';";
}
std::string measurement_refs(const std::string& rowids) {   // a measurement row is named by its rowid (the table has no id)
  return "INSERT INTO path_ref (subject_id, folded, path, table_name, row_id) SELECT s.subject_id, lower(trim(m.array_path, '/')), trim(m.array_path, '/'), "
         "'selection_measurement', CAST(m.rowid AS TEXT) FROM selection_measurement m JOIN selection s ON s.id = m.selection_id WHERE m.rowid IN (" + rowids + ") "
         "AND m.array_path IS NOT NULL AND trim(m.array_path, '/') <> '';";
}
std::string forget(const std::string& table, const std::string& key) { return "DELETE FROM path_ref WHERE table_name = '" + table + "' AND row_id = " + key + ";"; }
std::string forget_manifolds(const std::string& ids) { return "DELETE FROM path_ref WHERE table_name = 'manifold' AND row_id IN (" + ids + ");"; }

std::string path_ref_sql() {
  std::string s =
      "CREATE TABLE IF NOT EXISTS path_ref (subject_id TEXT NOT NULL, folded TEXT NOT NULL, path TEXT NOT NULL, table_name TEXT NOT NULL, row_id TEXT NOT NULL) STRICT;\n"
      "CREATE INDEX IF NOT EXISTS path_ref_folded ON path_ref (subject_id, folded);\n"
      "CREATE INDEX IF NOT EXISTS path_ref_row ON path_ref (table_name, row_id);\n";
  const auto trig = [&](const std::string& name, const std::string& when, const std::string& body) {
    s += "CREATE TRIGGER IF NOT EXISTS path_ref_" + name + " " + when + " BEGIN " + body + " END;\n";
  };
  for (const std::string t : {"field", "operator"}) {
    trig(t + "_ai", "AFTER INSERT ON " + t, plain_refs(t, "NEW.id"));
    trig(t + "_au", "AFTER UPDATE ON " + t, forget(t, "OLD.id") + plain_refs(t, "NEW.id"));
    trig(t + "_ad", "AFTER DELETE ON " + t, forget(t, "OLD.id"));
  }
  trig("manifold_ai", "AFTER INSERT ON manifold", manifold_refs("NEW.id"));
  trig("manifold_au", "AFTER UPDATE ON manifold", forget("manifold", "OLD.id") + manifold_refs("NEW.id"));
  trig("manifold_ad", "AFTER DELETE ON manifold", forget("manifold", "OLD.id"));
  // what a manifold stands on, changed after it: the namings of the manifolds standing on it again
  const std::string on_topology_new = "SELECT id FROM manifold WHERE topology_id = NEW.topology_id", on_topology_old = "SELECT id FROM manifold WHERE topology_id = OLD.topology_id";
  trig("topology_cell_ai", "AFTER INSERT ON topology_cell", forget_manifolds(on_topology_new) + manifold_refs(on_topology_new));
  trig("topology_cell_au", "AFTER UPDATE ON topology_cell", forget_manifolds(on_topology_old) + manifold_refs(on_topology_old) + forget_manifolds(on_topology_new) + manifold_refs(on_topology_new));
  trig("topology_cell_ad", "AFTER DELETE ON topology_cell", forget_manifolds(on_topology_old) + manifold_refs(on_topology_old));
  const std::string on_geometry = "SELECT id FROM manifold WHERE geometry_id = NEW.id";
  trig("geometry_au", "AFTER UPDATE OF positions_path ON geometry", forget_manifolds(on_geometry) + manifold_refs(on_geometry));
  trig("selection_ai", "AFTER INSERT ON selection", selection_refs("NEW.id"));
  trig("selection_au", "AFTER UPDATE ON selection", forget("selection", "OLD.id") + selection_refs("NEW.id"));
  trig("selection_ad", "AFTER DELETE ON selection", forget("selection", "OLD.id"));
  trig("selection_measurement_ai", "AFTER INSERT ON selection_measurement WHEN NEW.array_path IS NOT NULL", measurement_refs("NEW.rowid"));
  trig("selection_measurement_au", "AFTER UPDATE ON selection_measurement WHEN OLD.array_path IS NOT NULL OR NEW.array_path IS NOT NULL",
       forget("selection_measurement", "CAST(OLD.rowid AS TEXT)") + measurement_refs("NEW.rowid"));
  trig("selection_measurement_ad", "AFTER DELETE ON selection_measurement WHEN OLD.array_path IS NOT NULL", forget("selection_measurement", "CAST(OLD.rowid AS TEXT)"));
  return s;
}

// The namings of every row, made once in a package written before path_ref (meta `path_refs_2026_11_30`); a package made now is stamped at creation
void fill_path_refs(Database& db) {
  db.tx([&] {
    db.execute("DELETE FROM path_ref");
    db.exec_script(plain_refs("field", "SELECT id FROM field") + plain_refs("operator", "SELECT id FROM operator") + manifold_refs("SELECT id FROM manifold") +
                   selection_refs("SELECT id FROM selection") + measurement_refs("SELECT rowid FROM selection_measurement WHERE array_path IS NOT NULL"));
    db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('path_refs_2026_11_30', ?)", {V(now_utc())});
  });
}

constexpr const char* kRecordKey = "package_json";
constexpr std::uint64_t kReadSlab = 8ULL << 20;   // a key is hashed in slabs of this many bytes, never held whole

Error value_error(const std::string& m) { return Error(code::invalid_argument, m); }

// The tables whose rows are not the package's content: its own bookkeeping, and the outbox.
bool is_content_table(const std::string& t) {
  return t != "meta" && t != "sync_job" && t != "small_files" && t != "key_digest" && t != "path_ref" && t.rfind("sqlite_", 0) != 0;   // path_ref: derived, kept by triggers
}

std::vector<std::string> content_tables(const Database& db) {
  std::vector<std::string> out;
  for (const auto& r : db.all("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"))
    if (is_content_table(text(r, "name"))) out.push_back(text(r, "name"));
  return out;
}

Json value_json(const Value& v) {
  if (std::holds_alternative<std::monostate>(v)) return nullptr;
  if (auto* n = std::get_if<std::int64_t>(&v)) return *n;
  if (auto* x = std::get_if<double>(&v)) return *x;
  return std::get<std::string>(v);
}

// ── the keys a package holds, with their digests ─────────────────────────────────────────────────────────────

void walk(const Store& store, const std::string& prefix, std::vector<std::string>& out) {
  const Listing l = store.list(prefix);
  for (const auto& k : l.keys) out.push_back(join_key(prefix, k));
  for (const auto& p : l.prefixes) walk(store, join_key(prefix, p), out);
}

// A key's size and SHA-256 from its bytes, read in slabs.
std::pair<std::uint64_t, std::string> digest_of(const Store& store, const std::string& key) {
  const auto size = store.size(key);
  if (!size) throw Error(code::not_found, key + ": no such key");
  Sha256 h;
  for (std::uint64_t at = 0; at < *size; at += kReadSlab) {
    const auto part = store.get_range(key, at, std::min<std::uint64_t>(kReadSlab, *size - at));
    if (!part) throw Error(code::not_found, key + ": vanished while it was hashed");
    h.update(part->data(), part->size());
  }
  return {*size, h.hex()};
}

void put_digest(Database& db, const std::string& key, std::uint64_t size, const std::string& sha) {
  db.execute("INSERT INTO key_digest (key, size_bytes, sha256) VALUES (?, ?, ?) ON CONFLICT (key) DO UPDATE SET size_bytes = excluded.size_bytes, sha256 = excluded.sha256",
             {key, V(static_cast<std::int64_t>(size)), sha});
}

class DigestWriter : public StoreWriter {
 public:
  DigestWriter(Database& db, std::unique_ptr<StoreWriter> inner, std::string key) : db_(&db), inner_(std::move(inner)), key_(std::move(key)) {}
  void append(const std::uint8_t* data, std::size_t n) override { hash_.update(data, n); inner_->append(data, n); }
  void close() override {
    inner_->close();
    const std::uint64_t size = hash_.size();
    put_digest(*db_, key_, size, hash_.hex());
  }

 private:
  Database* db_;
  std::unique_ptr<StoreWriter> inner_;
  std::string key_;
  Sha256 hash_;
};

// A store that records the size and SHA-256 of every value written (key_digest), in the connection of its database.
class DigestStore : public Store {
 public:
  DigestStore(Store& inner, Database& db) : inner_(&inner), db_(&db) {}
  std::optional<Bytes> get(const std::string& k) const override { return inner_->get(k); }
  std::optional<Bytes> get_range(const std::string& k, std::uint64_t o, std::uint64_t n) const override { return inner_->get_range(k, o, n); }
  std::optional<std::uint64_t> size(const std::string& k) const override { return inner_->size(k); }
  bool exists(const std::string& k) const override { return inner_->exists(k); }
  bool exists_prefix(const std::string& p) const override { return inner_->exists_prefix(p); }
  Listing list(const std::string& p) const override { return inner_->list(p); }
  bool is_link(const std::string& p) const override { return inner_->is_link(p); }
  std::optional<bool> recorded(const std::string& k) const override { return inner_->recorded(k); }
  void check_inside(const std::string& k) const override { inner_->check_inside(k); }
  using Store::set;
  void set(const std::string& key, const std::uint8_t* data, std::size_t n) override {
    inner_->set(key, data, n);
    Sha256 h;
    h.update(data, n);
    put_digest(*db_, key, n, h.hex());
  }
  std::unique_ptr<StoreWriter> open_writer(const std::string& key) override { return std::make_unique<DigestWriter>(*db_, inner_->open_writer(key), key); }
  void erase(const std::string& key) override {
    inner_->erase(key);
    db_->execute("DELETE FROM key_digest WHERE key = ?", {key});
  }
  void erase_prefix(const std::string& prefix) override {
    inner_->erase_prefix(prefix);
    db_->execute("DELETE FROM key_digest WHERE key = ? OR (key >= ? AND key < ?)", {prefix, prefix + "/", prefix + "0"});
  }
  void rename_prefix(const std::string& from, const std::string& to) override {
    inner_->rename_prefix(from, to);
    db_->execute("UPDATE key_digest SET key = ? || substr(key, ?) WHERE key = ? OR (key >= ? AND key < ?)",
                 {to, V(static_cast<std::int64_t>(from.size()) + 1), from, from + "/", from + "0"});
  }

 private:
  Store* inner_;
  Database* db_;
};

class DiscardWriter : public StoreWriter {
 public:
  void append(const std::uint8_t*, std::size_t) override {}
  void close() override {}
};

// The writer's view of a package: keys `<prefix>/…` (the home dataset's path and the subject's, as in a dataset's store) are the package's own keys. A package has no
// dataset node, so the group document of a folder ABOVE the prefix is accepted and dropped; any other key outside the prefix is refused.
class PackageKeyStore : public Store {
 public:
  PackageKeyStore(std::unique_ptr<FolderStore> files, std::unique_ptr<SmallFileStore> small, std::unique_ptr<DigestStore> digest, std::string prefix)
      : files_(std::move(files)), small_(std::move(small)), digest_(std::move(digest)), prefix_(std::move(prefix)) {}
  Store& keys() { return *digest_; }
  // Keys under `prefix` belong to ANOTHER package (a template's arrays the rows anchored here name): read-only, from the package `resolve` finds when they are first read.
  void route(const std::string& prefix, PackageResolver resolve) { routes_.push_back(Route{prefix, std::move(resolve), nullptr}); }

  std::optional<Bytes> get(const std::string& k) const override {
    std::string r;
    if (const Store* o = routed(k, r)) return r.empty() ? std::nullopt : o->get(r);
    return inside(k, r) && !r.empty() ? digest_->get(r) : std::nullopt;
  }
  std::optional<Bytes> get_range(const std::string& k, std::uint64_t o, std::uint64_t n) const override {
    std::string r;
    if (const Store* x = routed(k, r)) return r.empty() ? std::nullopt : x->get_range(r, o, n);
    return inside(k, r) && !r.empty() ? digest_->get_range(r, o, n) : std::nullopt;
  }
  std::optional<std::uint64_t> size(const std::string& k) const override {
    std::string r;
    if (const Store* o = routed(k, r)) return r.empty() ? std::nullopt : o->size(r);
    return inside(k, r) && !r.empty() ? digest_->size(r) : std::nullopt;
  }
  bool exists(const std::string& k) const override {
    std::string r;
    if (const Store* o = routed(k, r)) return !r.empty() && o->exists(r);
    return inside(k, r) && !r.empty() && digest_->exists(r);
  }
  bool exists_prefix(const std::string& p) const override {
    std::string r;
    if (const Store* o = routed(p, r)) return r.empty() ? true : o->exists_prefix(r);
    if (inside(p, r)) return r.empty() ? true : digest_->exists_prefix(r);
    return above(p) || above_route(p);
  }
  Listing list(const std::string& p) const override {
    std::string r;
    if (const Store* o = routed(p, r)) return o->list(r);
    if (inside(p, r)) return digest_->list(r);
    Listing out;
    if (above(p)) out.prefixes.push_back(next_segment(p));
    return out;
  }
  bool is_link(const std::string& p) const override {
    std::string r;
    if (const Store* o = routed(p, r)) return !r.empty() && o->is_link(r);
    return inside(p, r) && !r.empty() && digest_->is_link(r);
  }
  std::optional<bool> recorded(const std::string& k) const override {
    std::string r;
    if (const Store* o = routed(k, r)) return r.empty() ? std::nullopt : o->recorded(r);
    return inside(k, r) && !r.empty() ? digest_->recorded(r) : std::nullopt;
  }
  void check_inside(const std::string& k) const override { std::string r; if (inside(k, r) && !r.empty()) digest_->check_inside(r); }
  using Store::set;
  void set(const std::string& key, const std::uint8_t* data, std::size_t n) override {
    std::string r;
    if (const Store* o = routed(key, r)) {   // another package's key (a template's): never written; writing what is already there (a subject's folder is made again when opened) changes nothing
      const auto cur = r.empty() ? std::nullopt : o->get(r);
      if (cur && cur->size() == n && std::equal(cur->begin(), cur->end(), data)) return;
      // the text of a node whose row is another package's (a template's row this package holds as an anchor) is that package's to write: dropped, as a folder's above the package are
      if (key.size() > 10 && key.compare(key.size() - 10, 10, "/zarr.json") == 0) return;
      throw value_error(key + ": belongs to another package (the template's), which is read only here");
    }
    if (inside(key, r) && !r.empty()) return digest_->set(r, data, n);
    if (!dropped(key)) throw value_error(key + ": outside the package (its keys are under " + prefix_ + "/)");
  }
  std::unique_ptr<StoreWriter> open_writer(const std::string& key) override {
    std::string r;
    if (routed(key, r)) throw value_error(key + ": belongs to another package (the template's), which is read only here");
    if (inside(key, r) && !r.empty()) return digest_->open_writer(r);
    if (dropped(key)) return std::make_unique<DiscardWriter>();
    throw value_error(key + ": outside the package (its keys are under " + prefix_ + "/)");
  }
  void erase(const std::string& key) override {
    std::string r;
    if (inside(key, r) && !r.empty()) digest_->erase(r);
  }
  void erase_prefix(const std::string& prefix) override {
    std::string r;
    if (!inside(prefix, r)) return;
    if (!r.empty()) return digest_->erase_prefix(r);
    const Listing all = digest_->list("");   // the subject's whole store: every key, never the database or the lock
    for (const auto& k : all.keys) digest_->erase(k);
    for (const auto& p : all.prefixes) digest_->erase_prefix(p);
  }
  void rename_prefix(const std::string& from, const std::string& to) override {
    std::string a, b;
    if (!inside(from, a) || !inside(to, b) || a.empty() || b.empty()) throw value_error("a move reaches outside the package");
    digest_->rename_prefix(a, b);
  }

 private:
  struct Route {
    std::string prefix;
    PackageResolver resolve;
    mutable std::shared_ptr<SubjectPackage> pkg;
  };
  // The routed package's store when `key` is under a route's prefix (`rest` the key inside that package, empty for the prefix itself); resolves the package on first use.
  const Store* routed(const std::string& key, std::string& rest) const {
    for (const Route& rt : routes_) {
      if (key == rt.prefix) { rest.clear(); } else if (key.size() > rt.prefix.size() + 1 && key.compare(0, rt.prefix.size(), rt.prefix) == 0 && key[rt.prefix.size()] == '/') { rest = key.substr(rt.prefix.size() + 1); } else continue;
      if (!rt.pkg) rt.pkg = rt.resolve();
      return &rt.pkg->store();
    }
    return nullptr;
  }
  bool above_route(const std::string& p) const {
    for (const Route& rt : routes_) if (rt.prefix.size() > p.size() && rt.prefix.compare(0, p.size(), p) == 0 && (p.empty() || rt.prefix[p.size()] == '/')) return true;
    return false;
  }
  mutable std::vector<Route> routes_;
  // `key` under the prefix as the package's own key (empty for the prefix itself).
  bool inside(const std::string& key, std::string& rest) const {
    if (key == prefix_) { rest.clear(); return true; }
    if (key.size() > prefix_.size() + 1 && key.compare(0, prefix_.size(), prefix_) == 0 && key[prefix_.size()] == '/') { rest = key.substr(prefix_.size() + 1); return true; }
    return false;
  }
  // a folder strictly above the prefix
  bool above(const std::string& p) const { return p.empty() || (prefix_.size() > p.size() && prefix_.compare(0, p.size(), p) == 0 && prefix_[p.size()] == '/'); }
  std::string next_segment(const std::string& p) const {
    const std::string rest = p.empty() ? prefix_ : prefix_.substr(p.size() + 1);
    return rest.substr(0, rest.find('/'));
  }
  bool dropped(const std::string& key) const {
    const std::string tail = "zarr.json";
    if (key == tail) return false;
    if (key.size() <= tail.size() + 1 || key.compare(key.size() - tail.size(), tail.size(), tail) != 0 || key[key.size() - tail.size() - 1] != '/') return false;
    return above(key.substr(0, key.size() - tail.size() - 1));
  }
  std::unique_ptr<FolderStore> files_;
  std::unique_ptr<SmallFileStore> small_;
  std::unique_ptr<DigestStore> digest_;
  std::string prefix_;
};

}  // namespace

void route_keys_to_package(DatasetWriter& w, const std::string& key_prefix, PackageResolver resolve) {
  auto* store = dynamic_cast<PackageKeyStore*>(&w.node_store());
  if (!store) throw value_error("route_keys_to_package: the writer is not over a subject package");
  store->route(key_prefix, std::move(resolve));
}

namespace {
std::unique_ptr<Store> make_package_store(const fs::path& folder, Database& db, const std::string& prefix) {
  auto files = std::make_unique<FolderStore>(folder);
  auto small = std::make_unique<SmallFileStore>(*files, db);
  auto digest = std::make_unique<DigestStore>(*small, db);
  return std::make_unique<PackageKeyStore>(std::move(files), std::move(small), std::move(digest), prefix);
}

// ── version checks and the record ────────────────────────────────────────────────────────────────────────────

void check_versions(const Database& db, const fs::path& folder) {
  const int format = store_format_number(db);
  if (format > kStoreFormatPackage)
    throw Error(code::schema_version, folder.string() + ": store format " + std::to_string(format) + " — this build reads subject packages up to " + std::to_string(kStoreFormatPackage));
  if (format < kStoreFormatPackage)
    throw Error(code::not_a_database, folder.string() + ": store format " + std::to_string(format) + " is a dataset database, not a subject package (`dataset split` makes packages)");
}

std::string package_prefix(const Database& db) {
  const auto r = db.one("SELECT ds.path AS d, s.path AS s FROM subject s JOIN dataset ds ON ds.id = s.dataset_id WHERE s.id = ?", {read_package_record(db).subject_id});
  if (!r) throw Error(code::not_a_database, db.path().string() + ": the package's subject row is missing");
  return text(*r, "d") + "/" + text(*r, "s");
}

}  // namespace

// ══ the record and the content hash ══════════════════════════════════════════════════════════════════════════════

Json PackageRecord::to_json() const {
  return Json{{"subject_id", subject_id}, {"name", name}, {"kind", kind}, {"schema_version", schema_version}, {"store_format", store_format},
              {"template_reference", template_reference}, {"copy_of", copy_of}, {"release", release}, {"description", description}, {"content_hash", content_hash}, {"hashed_utc", hashed_utc},
              {"generation", generation}, {"hashed_generation", hashed_generation}};
}
PackageRecord PackageRecord::from_json(const Json& j) {
  PackageRecord r;
  auto str = [&](const char* k) { return j.contains(k) && j[k].is_string() ? j[k].get<std::string>() : std::string(); };
  r.subject_id = str("subject_id"); r.name = str("name"); r.kind = str("kind");
  r.schema_version = j.value("schema_version", 0);
  r.store_format = j.value("store_format", 0);
  r.template_reference = j.contains("template_reference") && j.value("kind", "") == "registration" ? j["template_reference"] : Json(nullptr);   // a subject's (format 55) is dropped
  r.copy_of = j.contains("copy_of") ? j["copy_of"] : Json(nullptr);
  r.release = j.contains("release") ? j["release"] : Json(nullptr);
  r.description = j.contains("description") ? j["description"] : Json(nullptr);
  r.content_hash = str("content_hash"); r.hashed_utc = str("hashed_utc");
  r.generation = j.value("generation", std::int64_t(0)); r.hashed_generation = j.value("hashed_generation", std::int64_t(0));   // a record from before both: 0, its hash current
  return r;
}

PackageRecord read_package_record(const Database& db) {
  const auto r = db.one("SELECT value FROM meta WHERE key = ?", {std::string(kRecordKey)});
  if (!r) throw Error(code::not_a_database, db.path().string() + ": no package record (meta " + kRecordKey + ")");
  return PackageRecord::from_json(Json::parse(text(*r, "value")));
}

void write_package_record(Database& db, const PackageRecord& record) {
  db.execute("INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT (key) DO UPDATE SET value = excluded.value", {std::string(kRecordKey), jdump(record.to_json())});
}

void create_package_tables(Database& db) { db.exec_script(std::string(kPackageTables) + path_ref_sql()); }

namespace {
// THE CONTENT HASH covers content only. A row is hashed by what it says and by what it points at, never by its id and never by when or by whom it was written:
//   - its own `id` is left out; a reference to another row (a declared foreign key, or a UUID inside a text or a `_json` value) is replaced by THAT ROW'S digest, so two
//     builds of the same content, whose rows got other ids, give the same digests;
//   - columns that record the time of writing (`*_utc`), the program that wrote (`created_by`, `modified_by`) and the keys of such times inside a `_json` value are left out;
//   - the build's own bookkeeping is not content: `job` (the log of jobs), `datastore` (where the package was made: a folder), and the tables the content hash never covered;
//   - the digests are sorted, so the order rows were written in does not matter.
// A package is hashed, then, by its keys' digests and the set of its rows' digests: the same content is the same hash, any changed value is another.
bool is_uuid_at(const std::string& t, std::size_t i) {
  if (i + 36 > t.size()) return false;
  for (std::size_t k = 0; k < 36; ++k) {
    const char c = t[i + k];
    if (k == 8 || k == 13 || k == 18 || k == 23) { if (c != '-') return false; }
    else if (!std::isxdigit(static_cast<unsigned char>(c))) return false;
  }
  return true;
}
bool left_out_column(const std::string& c) {
  return (c.size() > 4 && c.compare(c.size() - 4, 4, "_utc") == 0) || c == "created_by" || c == "modified_by" || c == "built_by";
}

// The rows reference each other in cycles (a field, its operator, a selection), so a digest cannot be made by following references once. Each row is first written as text in
// which every reference is a marker; the digests are then refined round by round, each marker replaced by the digest the row it names had in the round before (round 0: by
// the table it names), until no two rows are told apart that were not before. The result does not depend on any order, nor on any id.
struct RowDigests {
  struct Table { std::vector<std::string> cols; std::set<std::string> fk; std::vector<Row> rows; bool has_id = false; };
  std::map<std::string, Table> tables;
  std::map<std::string, std::size_t> index_of;               // a row id -> its slot
  std::vector<std::string> table_of, text_of, id_of;          // per slot

  static std::string marker(const std::string& id) { return "@@ref{" + id + "}@@"; }
  static std::string with_markers(const std::string& t) {
    std::string out;
    for (std::size_t i = 0; i < t.size();) {
      if (is_uuid_at(t, i)) { out += marker(t.substr(i, 36)); i += 36; } else out += t[i++];
    }
    return out;
  }
  static Json normalise(const Json& j) {
    if (j.is_string()) return with_markers(j.get<std::string>());
    if (j.is_array()) { Json a = Json::array(); for (const auto& x : j) a.push_back(normalise(x)); return a; }
    if (j.is_object()) {
      Json o = Json::object();
      for (auto it = j.begin(); it != j.end(); ++it) if (!left_out_column(it.key())) o[it.key()] = normalise(it.value());
      return o;
    }
    return j;
  }
  void build() {
    for (const auto& [name, t] : tables)
      if (t.has_id) for (std::size_t i = 0; i < t.rows.size(); ++i) { index_of[text(t.rows[i], "id")] = table_of.size(); table_of.push_back(name); id_of.push_back(text(t.rows[i], "id")); text_of.emplace_back(); }
    std::size_t slot_no_id = table_of.size();
    (void)slot_no_id;
    for (const auto& [name, t] : tables) {
      for (std::size_t i = 0; i < t.rows.size(); ++i) {
        const Row& r = t.rows[i];
        Json a = Json::array();
        for (const auto& c : t.cols) {
          if (left_out_column(c) || (c == "id" && t.has_id)) continue;
          const Value& v = r.at(c);
          if (std::holds_alternative<std::string>(v)) {
            const std::string& x = std::get<std::string>(v);
            if (t.fk.count(c)) { a.push_back(Json::array({c, marker(x)})); continue; }
            if (c.size() > 5 && c.compare(c.size() - 5, 5, "_json") == 0) {
              const Json p = Json::parse(x, nullptr, false);
              if (!p.is_discarded()) { a.push_back(Json::array({c, normalise(p)})); continue; }
            }
            a.push_back(Json::array({c, with_markers(x)}));
          } else {
            a.push_back(Json::array({c, value_json(v)}));
          }
        }
        const std::string line = name + "\t" + jdump(a);
        if (t.has_id) text_of[index_of.at(text(r, "id"))] = line; else rows_without_id.push_back(line);
      }
    }
  }
  std::vector<std::string> rows_without_id;
  // `text` with each marker replaced by `digest_of(id)`
  template <class F> static std::string resolve(const std::string& t, F digest_of) {
    std::string out;
    for (std::size_t i = 0; i < t.size();) {
      if (t.compare(i, 6, "@@ref{") == 0 && i + 6 + 36 + 3 <= t.size() && t.compare(i + 6 + 36, 3, "}@@") == 0) { out += digest_of(t.substr(i + 6, 36)); i += 6 + 36 + 3; }
      else out += t[i++];
    }
    return out;
  }
  std::vector<std::string> digests() {
    build();
    const std::size_t n = table_of.size();
    std::vector<std::string> cur(n), prev;
    auto sha = [](const std::string& s) { Sha256 h; h.update(s); return h.hex(); };
    for (std::size_t i = 0; i < n; ++i) cur[i] = sha(resolve(text_of[i], [&](const std::string& id) { const auto it = index_of.find(id); return it == index_of.end() ? std::string("unknown") : "table:" + table_of[it->second]; }));
    std::size_t distinct = std::set<std::string>(cur.begin(), cur.end()).size();
    for (int round = 0; round < 40; ++round) {
      prev = cur;
      for (std::size_t i = 0; i < n; ++i) cur[i] = sha(prev[i] + resolve(text_of[i], [&](const std::string& id) { const auto it = index_of.find(id); return it == index_of.end() ? std::string("unknown") : prev[it->second]; }));
      const std::size_t now = std::set<std::string>(cur.begin(), cur.end()).size();
      if (now == distinct) break;
      distinct = now;
    }
    std::vector<std::string> out;
    for (std::size_t i = 0; i < n; ++i) out.push_back(table_of[i] + "\t" + cur[i]);
    for (const auto& l : rows_without_id) out.push_back(resolve(l, [&](const std::string& id) { const auto it = index_of.find(id); return it == index_of.end() ? std::string("unknown") : cur[it->second]; }));
    std::sort(out.begin(), out.end());
    return out;
  }
};
}  // namespace

namespace {
// THE OBJECT STORE'S ROWS ARE CONTENT (an operator of a declared form lives only there: its parameters, its form, its ends and the names it is found by). Every table of
// store.sqlite but its meta and the transitional schema-56 maps is hashed as the subject's rows are: by what a row says and what it points at, never by its id or by when it was written (the same digests, in a set of
// their own: the store's ids are its own). Only for the hash, which is made on request; a close never hashes.
void hash_object_store_rows(const fs::path& file, Sha256& h) {
  if (!fs::is_regular_file(file)) return;
  const Database store = Database::open_plain(file, false, true);
  RowDigests rd;
  for (const auto& tr : store.all("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' AND name NOT IN ('meta', 'from_56', 'from_56_name') ORDER BY name")) {   // (from_56: the transitional map from schema-56 row ids and content keys, which hold the build's own ids)
    const std::string table = text(tr, "name");
    RowDigests::Table t;
    for (const auto& c : store.all("SELECT name FROM pragma_table_info(?) ORDER BY cid", {V(table)})) t.cols.push_back(text(c, "name"));
    for (const auto& f : store.all("SELECT \"from\" AS f FROM pragma_foreign_key_list(?)", {V(table)})) t.fk.insert(text(f, "f"));
    t.has_id = std::find(t.cols.begin(), t.cols.end(), "id") != t.cols.end() && integer(*store.one("SELECT count(*) AS n FROM pragma_table_info(?) WHERE pk > 0", {V(table)}), "n") == 1 &&
               integer(*store.one("SELECT pk FROM pragma_table_info(?) WHERE name = 'id'", {V(table)}), "pk") == 1;
    std::string list;
    for (const auto& c : t.cols) list += (list.empty() ? "" : ", ") + std::string("\"") + c + "\"";
    if (list.empty()) continue;
    t.rows = store.all("SELECT " + list + " FROM \"" + table + "\"");
    if (table == "object")   // an imported object's source says when its array was written (the version of the store it was kept in) and the source's modification time: not content
      for (auto& r : t.rows)
        if (auto it = r.find("import_source"); it != r.end() && std::holds_alternative<std::string>(it->second)) {
          Json src = Json::parse(std::get<std::string>(it->second), nullptr, false);
          if (!src.is_object()) continue;
          src.erase("importer_version");
          src.erase("mtime_ns");
          it->second = jdump(src);
        }
    rd.tables[table] = std::move(t);
  }
  h.update(std::string("object store\n"));
  for (const auto& l : rd.digests()) h.update(l + "\n");
}
}  // namespace

std::string package_content_hash(const Database& db) {
  Sha256 h;
  // the arrays' bytes: every key but the nodes' own texts (`zarr.json`: written from the rows, with their ids and times, so they say nothing the rows do not)
  for (const auto& r : db.all("SELECT key, size_bytes, sha256 FROM key_digest ORDER BY key")) {
    const std::string k = text(r, "key");
    if (k == "zarr.json" || (k.size() > 10 && k.compare(k.size() - 10, 10, "/zarr.json") == 0)) continue;
    h.update(k + " " + text(r, "size_bytes") + " " + text(r, "sha256") + "\n");
  }
  h.update(std::string("rows\n"));
  RowDigests rd;
  for (const auto& table : content_tables(db)) {
    if (table == "job" || table == "datastore") continue;
    RowDigests::Table t;
    for (const auto& c : db.all("SELECT name FROM pragma_table_info(?) ORDER BY cid", {table})) t.cols.push_back(text(c, "name"));
    for (const auto& f : db.all("SELECT \"from\" AS f FROM pragma_foreign_key_list(?)", {table})) t.fk.insert(text(f, "f"));
    t.has_id = std::find(t.cols.begin(), t.cols.end(), "id") != t.cols.end() && integer(*db.one("SELECT count(*) AS n FROM pragma_table_info(?) WHERE pk > 0", {table}), "n") == 1 &&
               integer(*db.one("SELECT pk FROM pragma_table_info(?) WHERE name = 'id'", {table}), "pk") == 1;
    std::string list;
    for (const auto& c : t.cols) list += (list.empty() ? "" : ", ") + std::string("\"") + c + "\"";
    t.rows = db.all("SELECT " + list + " FROM \"" + table + "\"");
    rd.tables[table] = std::move(t);
  }
  for (const auto& l : rd.digests()) h.update(l + "\n");
  hash_object_store_rows(db.path().parent_path() / "store.sqlite", h);
  return h.hex();
}

namespace {
const char* const kClosedSchemaKey = "package_schema_version_at_close";   // the schema cookie at the last close (meta is not content): an additive migration is a change
std::int64_t schema_cookie(const Database& db) { return integer(*db.one("PRAGMA schema_version"), "schema_version"); }
}  // namespace

bool refresh_package_record(Database& db) {
  PackageRecord rec = read_package_record(db);
  const std::string now_hash = package_content_hash(db);
  const bool changed = rec.content_hash != now_hash;
  rec.content_hash = now_hash;
  rec.hashed_utc = now_utc();
  rec.hashed_generation = rec.generation;
  write_package_record(db, rec);
  return changed;
}

std::vector<std::string> list_all_keys(const Store& store, const std::string& prefix) {
  std::vector<std::string> out;
  walk(store, prefix, out);
  std::sort(out.begin(), out.end());
  return out;
}

void rebuild_key_digests(Database& db, const Store& keys) {
  const auto all = list_all_keys(keys);
  db.tx([&] {
    db.execute("DELETE FROM key_digest");
    for (const auto& k : all) {
      const auto [size, sha] = digest_of(keys, k);
      put_digest(db, k, size, sha);
    }
  });
}

// ══ a package, read ══════════════════════════════════════════════════════════════════════════════════════════════

struct SubjectPackage::Impl {
  fs::path folder;
  std::unique_ptr<Database> db;
  std::unique_ptr<FolderStore> files;
  std::unique_ptr<SmallFileStore> small;
};

SubjectPackage SubjectPackage::open(const fs::path& folder_in) {
  const fs::path folder = folder_in;
  if (!fs::is_regular_file(folder / kPackageDatabaseFile)) throw Error(code::not_found, folder.string() + ": not a subject package (no " + kPackageDatabaseFile + ")");
  SubjectPackage p;
  p.impl_ = std::make_unique<Impl>();
  p.impl_->folder = folder;
  p.impl_->db = std::make_unique<Database>(Database::open(folder / kPackageDatabaseFile, false, "", true));
  check_versions(*p.impl_->db, folder);
  p.impl_->files = std::make_unique<FolderStore>(folder);
  p.impl_->small = std::make_unique<SmallFileStore>(*p.impl_->files, *p.impl_->db, SmallFileOptions{kSmallFileThreshold, true});
  return p;
}
SubjectPackage::SubjectPackage(SubjectPackage&&) noexcept = default;
SubjectPackage& SubjectPackage::operator=(SubjectPackage&&) noexcept = default;
SubjectPackage::~SubjectPackage() = default;

const fs::path& SubjectPackage::folder() const { return impl_->folder; }
const Database& SubjectPackage::db() const { return *impl_->db; }
const Store& SubjectPackage::store() const { return *impl_->small; }
PackageRecord SubjectPackage::record() const { return read_package_record(*impl_->db); }
Row SubjectPackage::subject_row() const {
  const auto r = impl_->db->one("SELECT * FROM subject WHERE id = ?", {record().subject_id});
  if (!r) throw Error(code::not_a_database, impl_->folder.string() + ": the package's subject row is missing");
  return *r;
}
std::optional<Json> SubjectPackage::bundle() const { return subject_bundle(*impl_->db, record().subject_id); }
std::string SubjectPackage::content_hash() const { return package_content_hash(*impl_->db); }

VerifyReport SubjectPackage::verify() const {
  VerifyReport rep;
  std::map<std::string, std::pair<std::int64_t, std::string>> recorded;
  for (const auto& r : impl_->db->all("SELECT key, size_bytes, sha256 FROM key_digest")) recorded[text(r, "key")] = {integer(r, "size_bytes"), text(r, "sha256")};
  Sha256 all;
  const auto keys = list_all_keys(*impl_->small);
  std::set<std::string> seen;
  for (const auto& k : keys) {
    seen.insert(k);
    const auto it = recorded.find(k);
    if (it == recorded.end()) { rep.problems.push_back(k + ": a key with no digest"); continue; }
    const auto [size, sha] = digest_of(*impl_->small, k);
    if (static_cast<std::int64_t>(size) != it->second.first) rep.problems.push_back(k + ": size " + std::to_string(size) + ", recorded " + std::to_string(it->second.first));
    else if (sha != it->second.second) rep.problems.push_back(k + ": SHA-256 differs from the recorded one");
  }
  for (const auto& [k, v] : recorded) if (!seen.count(k)) rep.problems.push_back(k + ": recorded but absent");
  // the hash of what is actually there: the digests just recomputed, then the rows
  Database& db = *impl_->db;
  const std::string recorded_hash = record().content_hash;
  rep.content_hash = package_content_hash(db);
  if (record().hash_current() && rep.content_hash != recorded_hash) rep.problems.push_back("the rows and digests hash to " + rep.content_hash + ", the record says " + recorded_hash);
  rep.ok = rep.problems.empty();
  return rep;
}

// ══ a package, written ═══════════════════════════════════════════════════════════════════════════════════════════

namespace {
// A WRITER'S CLOSE NEVER HASHES. It bumps the record's change count (`generation`, what the catalogue compares: PackageRecord::state) when the writer changed CONTENT: a row of
// a table the content hash covers, or a key digest (the arrays' bytes), seen by SQLite's update hook on the writer's connection (every table here has a rowid; the
// hook misses only the truncate optimisation, which no content table can take: their sync triggers disable it). Bookkeeping (jobs, sync jobs, meta, small files' own
// table) is not content. An additive migration (the schema cookie of the last close changed) counts as a change. The content hash is computed only on request.
bool counts_as_content(const char* table) {
  const std::string t = table ? table : "";
  return t == "key_digest" || (is_content_table(t) && t != "job" && t != "datastore");
}
// THE OBJECT STORE IS KEPT BY THE WRITERS (transitional, until schema 56 is retired): the rows of the tables the store's objects come from, written by
// this writer, are mapped (only they, the rows they name resolved in the store) and kept in the package's store.sqlite when the writer closes; the
// rows it deleted lose their names there. A package with no store yet is left to `migrate store`.
// a node row stands for itself (its id); a measurement, span or extent row for its selection (its selection_id), read before the row changes, so a
// deleted row is seen too
bool is_node_table(const std::string& t) {
  return t == "manifold" || t == "field" || t == "selection" || t == "operator" || t == "coordinate_system" || t == "statistic";
}
// what a write's rows give the store, made before its commit and kept after it
struct Prepared {
  std::set<std::pair<std::string, std::string>> rows;   // (the table the id is a row of, the id): put back when the keep fails, for the next keep
  std::set<std::string> gone;                          // rows deleted: their names are forgotten
  Mapped56 mapped;                                     // the rows that stay, mapped
  bool any_live = false;                               // some rows stay (mapped, perhaps to factors only)
};
struct Written {
  bool changed = false;
  std::set<std::pair<std::string, std::string>> rows;   // (table, the id the row stands for)
  std::map<std::string, int> id_column;                // table -> the column of that id
  std::optional<Prepared> prepared;                    // mapped before the commit, kept after it
};
void on_row_change(void* written, sqlite3* db, int op, const char*, const char* table, sqlite3_int64, sqlite3_int64) {
  auto& w = *static_cast<Written*>(written);
  if (!table) return;
  if (counts_as_content(table)) w.changed = true;
  const auto column = w.id_column.find(table);
  if (column == w.id_column.end()) return;
  sqlite3_value* v = nullptr;
  for (const bool old : {true, false}) {   // an update can move a row to another selection: both
    if ((old && op == SQLITE_INSERT) || (!old && op == SQLITE_DELETE)) continue;
    if ((old ? sqlite3_preupdate_old(db, column->second, &v) : sqlite3_preupdate_new(db, column->second, &v)) == SQLITE_OK && v && sqlite3_value_type(v) == SQLITE_TEXT)
      w.rows.emplace(is_node_table(table) ? table : "selection", reinterpret_cast<const char*>(sqlite3_value_text(v)));
  }
}
// MAP the rows written since the last keep (rows only: each read by its id; the rows they name resolved in the package's store, `root`/store.sqlite).
// A row that cannot be mapped (a complete row whose array is missing) is the writer's fault: with `refuse`, the write is refused, naming each such row
// with its reason (the caller's transaction rolls back, so the store, which held the state before the write, stays right); without it (the close, when
// nothing can be refused) each such row is reported and left out, and every other row is mapped. Nothing while the package has no store yet (its
// creation): the rows wait for the next commit or the close.
void prepare_written(Database& db, const fs::path& root, Written& w, bool refuse) {
  const fs::path file = root / "store.sqlite";
  w.prepared.reset();   // what an earlier transaction that did not commit prepared
  if (w.rows.empty() || !fs::exists(file)) return;
  Prepared p;
  p.rows = std::move(w.rows);
  w.rows.clear();
  std::set<std::string> live;
  for (const auto& [home, id] : p.rows) (db.one("SELECT 1 FROM " + home + " WHERE id = ?", {V(id)}) ? live : p.gone).insert(id);
  p.any_live = !live.empty();
  if (!live.empty()) {
    const ObjectStore store = ObjectStore::open(file, true);
    try {
      p.mapped = map_rows_56(db, root, live, store);
    } catch (const std::exception& whole) {
      // which rows: each mapped on its own (only when the whole write failed to map)
      std::vector<std::string> failing;
      std::set<std::string> mappable;
      for (const auto& id : live) {
        try { (void)map_rows_56(db, root, {id}, store); mappable.insert(id); } catch (const std::exception& e) { failing.push_back(id + ": " + e.what()); }
      }
      if (failing.empty()) failing.push_back(whole.what());
      std::string why;
      for (const auto& f : failing) why += (why.empty() ? "" : "; ") + f;
      if (refuse) throw Error(code::invalid_argument, root.string() + ": the write is refused: the object store cannot keep a row it wrote (" + why + ")");
      std::cerr << "nxr-neuro: " << root.string() << ": rows left out of the object store (nxr-neuro migrate store makes it again): " << why << "\n";
      p.mapped = map_rows_56(db, root, mappable, store);
    }
  }
  w.prepared = std::move(p);
}
// KEEP what was mapped in the package's store, after the write's commit. Never throws (the write stands): a keep that fails is reported with its
// reason, the store stays in use, and the write's rows are tried again at the next keep (mapping a row again gives the same objects).
void keep_prepared(Database& db, const fs::path& root, Written& w) noexcept {
  if (!w.prepared) return;
  Prepared p = std::move(*w.prepared);
  w.prepared.reset();
  try {
    ObjectStore store = ObjectStore::open(root / "store.sqlite");
    if (!p.gone.empty()) forget_rows_56(store, p.gone);
    if (p.any_live) keep_mapped(store, p.mapped, db);
    store.close();
  } catch (const std::exception& e) {
    try {
      w.rows.insert(p.rows.begin(), p.rows.end());
      std::cerr << "nxr-neuro: " << root.string() << ": the object store did not keep this write; it is tried again at the next write or the close: " << e.what() << "\n";
    } catch (...) {}
  } catch (...) {}
}

// THE OBJECT STORE FOLLOWS EACH WRITE AT ITS COMMIT (and what is left at the close): the rows a write changed reach the package's object store when the
// write's transaction commits, so an object written by an open writer is an object of its store at once (an object file of a field on a manifold written
// by the same writer). Rows only: the changed rows, read by their ids.
std::function<void(DatasetWriter&)> close_hook(Database& opened, const fs::path& folder) {
  if (opened.read_only()) return [](DatasetWriter&) {};
  auto written = std::make_shared<Written>();
  for (const char* t : {"manifold", "field", "selection", "operator", "coordinate_system", "statistic", "selection_measurement", "selection_span", "selection_extent"}) {
    const std::string want = is_node_table(t) ? "id" : "selection_id";
    for (const auto& c : opened.all(std::string("PRAGMA table_info(") + t + ")"))
      if (text(c, "name") == want) written->id_column[t] = static_cast<int>(integer(c, "cid"));
  }
  written->id_column.emplace("statistic", 0);   // a package made before the table: the first statistic adds it (ensure_statistics), its id first
  sqlite3_preupdate_hook(static_cast<sqlite3*>(opened.handle()), &on_row_change, written.get());
  opened.before_commit([written, folder](Database& db) { prepare_written(db, folder, *written, true); });
  opened.on_commit([written, folder](Database& db) { keep_prepared(db, folder, *written); });
  return [written](DatasetWriter& w) {
    Database& db = w.db();
    sqlite3_preupdate_hook(static_cast<sqlite3*>(db.handle()), nullptr, nullptr);
    db.before_commit(nullptr);
    db.on_commit(nullptr);
    try {
      prepare_written(db, w.root(), *written, false);
    } catch (const std::exception& e) {
      written->prepared.reset();
      std::cerr << "nxr-neuro: " << w.root().string() << ": the object store did not keep the last rows written (nxr-neuro migrate store makes it again): " << e.what() << "\n";
    }
    keep_prepared(db, w.root(), *written);
    auto changed = std::make_shared<bool>(written->changed);
    const std::string cookie = std::to_string(schema_cookie(db));
    const auto seen = db.one("SELECT value FROM meta WHERE key = ?", {std::string(kClosedSchemaKey)});
    const bool migrated = seen && text(*seen, "value") != cookie;
    if (*changed || migrated) {
      PackageRecord rec = read_package_record(db);
      ++rec.generation;
      write_package_record(db, rec);
    }
    if (!seen || migrated) db.execute("INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT (key) DO UPDATE SET value = excluded.value", {std::string(kClosedSchemaKey), cookie});
  };
}
}  // namespace

DatasetWriter create_package(const fs::path& folder_in, const std::string& subject_name, const CreatePackageOptions& opt) {
  if (opt.home_dataset.empty()) throw value_error("a package records the dataset it is made in: name it (home_dataset)");
  if (subject_name.empty() || subject_name.find('/') != std::string::npos) throw value_error("invalid subject name: '" + subject_name + "'");
  fs::path folder = fs::absolute(folder_in).lexically_normal();
  if (!folder.has_filename()) folder = folder.parent_path();
  if (fs::exists(folder / kPackageDatabaseFile)) throw Error(code::already_exists, folder.string() + ": already a subject package");
  const bool made = !fs::exists(folder);
  fs::create_directories(folder);
  WriterLock lock;
  try { lock = acquire_writer_lock(folder, opt.built_by.value_or("nxr-io")); } catch (...) { if (made) remove_folder(folder); throw; }
  std::optional<Database> db;
  auto undo = [&] {
    db.reset();
    lock.release();
    if (made) remove_folder(folder);
    else { std::error_code ec; fs::remove(folder / kPackageDatabaseFile, ec); }
  };
  Row home;
  try {
    db.emplace(Database::open(folder / kPackageDatabaseFile, true, opt.built_by.value_or("nxr-io")));
    db->execute("UPDATE meta SET value = ? WHERE key = 'store_format'", {std::string(kStoreFormat53)});
    db->exec_script(std::string(kPackageTables) + path_ref_sql());
    if (opt.subject.kind == "registration" || opt.subject.kind == "model") allow_subject_kind(*db, opt.subject.kind);
    const std::string now = now_utc();
    const std::string datastore_id = opt.datastore_id.value_or(uuid7());
    home = {{"id", opt.home_dataset_id.value_or(uuid7())}, {"datastore_id", datastore_id}, {"name", opt.home_dataset}, {"path", opt.home_dataset},
            {"source_tool", V(opt.subject.source_format)}, {"source_protocol", V(nullptr)}, {"source_path", V(opt.subject.source_path)}, {"created_utc", now},
            {"created_by", V(opt.subject.created_by)}, {"modified_utc", now}, {"modified_by", V(opt.subject.created_by)}};
    db->tx([&] {
      // the hint only: where the package was made (its own folder, so two packages never share a url); nothing reads it to find data
      db->insert("datastore", {{"id", datastore_id}, {"url", folder.string()}, {"driver", "file"}, {"name", folder.filename().string()}});
      db->insert("dataset", home);
      // a package made now is written by today's rules: the one-time steps for packages written before them (open_package_writer) are never run on it
      for (const char* step : {"package_rules_2026_11_29", "spans_as_arrays_2026_11_29", "path_refs_2026_11_30"})
        db->execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", {V(step), V(now)});
    });
    ensure_band_dictionary(*db);   // the shared vocabulary a subject's rows name is copied into its package (section 2)
  } catch (...) {
    undo();
    throw;
  }
  Row dsrow = *db->read("dataset", text(home, "id"));
  const std::string prefix = opt.home_dataset + "/" + opt.subject.folder.value_or(subject_name + kPackageSuffix);
  auto on_close = close_hook(*db, folder);   // before the database is moved into the writer
  DatasetWriter w = DatasetWriter::over_package(std::move(*db), folder, std::move(dsrow), std::move(lock),
                                                [&](Database& d) { return make_package_store(folder, d, prefix); }, std::move(on_close));
  try {
    SubjectOptions so = opt.subject;
    SubjectWriter sub = SubjectWriter::create(w, subject_name, so);
    sub.complete();
    PackageRecord rec;
    rec.subject_id = sub.id();
    rec.name = subject_name;
    rec.kind = so.kind;
    rec.schema_version = schema_version();
    rec.store_format = kStoreFormatPackage;
    write_package_record(w.db(), rec);
    ObjectStore store = ObjectStore::create(folder / "store.sqlite");   // a package has its object store from the start; its writers keep it
    store.add_subject(sub.id(), subject_name, so.kind == "template" ? "template" : "subject");
    store.close();
  } catch (...) {
    // nothing is left behind: the writer is closed without a hook, then the folder (made here) or the database and the store go
    try { w.close(); } catch (...) {}
    if (made) { try { remove_folder(folder); } catch (...) {} }
    else { std::error_code ec; fs::remove(folder / kPackageDatabaseFile, ec); fs::remove(folder / "store.sqlite", ec); }
    throw;
  }
  return w;
}

DatasetWriter open_package_writer(const fs::path& folder_in, const OpenOptions& opt) {
  fs::path folder = fs::absolute(folder_in).lexically_normal();
  if (!folder.has_filename()) folder = folder.parent_path();
  if (!fs::is_regular_file(folder / kPackageDatabaseFile)) throw Error(code::not_found, folder.string() + ": not a subject package (no " + kPackageDatabaseFile + ")");
  WriterLock held;
  if (opt.lock) held = acquire_writer_lock(folder);
  const bool took = held && !held.borrowed();
  const bool do_recover = opt.recover.value_or(took);
  if (do_recover && !took) {
    const bool borrowed = static_cast<bool>(held);
    held.release();
    throw value_error(folder.string() + ": recovery rolls back pending rows — only the process that took the writer lock may run it" + (borrowed ? " (this one borrowed it)" : ""));
  }
  std::optional<Database> db;
  try {
    if (opt.lock) {
      if (const auto nw = database_not_writable(folder / kPackageDatabaseFile))
        throw Error(code::not_writable, nw->second.string() + ": not writable (" + nw->first + ") — copy the package somewhere writable");
    }
    const bool read_only = opt.read_only.value_or(!opt.lock);
    db.emplace(Database::open(folder / kPackageDatabaseFile, false, "nxr-convert", read_only));
    check_versions(*db, folder);
    // a released package is frozen to a writer; a reader reads it
    if (!read_only && read_package_record(*db).release.is_object())
      throw Error(code::not_writable, folder.string() + ": a released package is frozen: a change is a new version (a new package)");
    if (!read_only) db->exec_script(std::string(kPackageTables) + path_ref_sql());
    // a writable open migrates the database in place to this schema (database.cpp); the record says so too, or a reader comparing records (copy nodes)
    // refuses a package whose database is already current
    if (!read_only) {
      PackageRecord rec = read_package_record(*db);
      if (rec.schema_version < schema_version()) { rec.schema_version = schema_version(); write_package_record(*db, rec); }
    }   // a package made before a table of the package format existed gets it (a reader reads it as it is: origin_of answers none)
  } catch (...) {
    db.reset();
    held.release();
    throw;
  }
  Row home;
  std::string prefix;
  try {
    prefix = package_prefix(*db);
    const auto ds = db->one("SELECT d.* FROM dataset d JOIN subject s ON s.dataset_id = d.id WHERE s.id = ?", {read_package_record(*db).subject_id});
    if (!ds) throw Error(code::not_a_database, folder.string() + ": the package's home dataset row is missing");
    home = *ds;
  } catch (...) {
    db.reset();
    held.release();
    throw;
  }
  auto on_close = close_hook(*db, folder);   // before the database is moved into the writer
  DatasetWriter w = DatasetWriter::over_package(std::move(*db), folder, std::move(home), std::move(held),
                                                [&](Database& d) { return make_package_store(folder, d, prefix); }, std::move(on_close));
  if (do_recover) {
    try {
      recover(w.db(), w.node_store());
      drain(w.db(), w.node_store());
      // ARRAY BYTES OUT OF SQLITE, VALUES AS ARRAYS, NO DEAD BOOKKEEPING: a package written before these rules is brought to them ONCE (meta
      // `package_rules_2026_11_29`); every later open skips it and reads nothing for it
      if (!w.db().one("SELECT 1 AS x FROM meta WHERE key = 'package_rules_2026_11_29'")) {
        FolderStore files(folder);
        SmallFileStore rows(files, w.db());
        const bool moved_files = rows.rows_to_files() > 0;
        // VALUES ARE ARRAYS: measurement rows written one a value before the rule become one array a measure
        std::int64_t moved_rows = 0;
        if (const auto s = w.db().one("SELECT name FROM subject LIMIT 1")) {
          SubjectWriter sub = SubjectWriter::open(w, text(*s, "name"));
          moved_rows = selection::member_rows_to_arrays(sub);
        }
        // an axis's ordinal values (0 .. size-1) are left out of a statistic's row: an old package's are dropped
        bool stripped = false;
        for (const auto& r : w.db().all("SELECT id, axes_json FROM statistic WHERE length(axes_json) > 1000")) {
          const Json a = Json::parse(text(r, "axes_json"), nullptr, false);
          if (a.is_discarded()) continue;
          const std::string now = without_ordinal_values(a).dump();
          if (now != a.dump()) { w.db().execute("UPDATE statistic SET axes_json = ? WHERE id = ?", {V(now), r.at("id")}); stripped = true; }
        }
        // finished sync jobs are never read: an old package's are deleted (a failed one keeps its error)
        const std::string done = "done_utc IS NOT NULL AND (error IS NULL OR error = 'row gone before sync')";   // the second was never a failure: the row went first
        const bool had_done = w.db().one("SELECT 1 AS x FROM sync_job WHERE " + done + " LIMIT 1").has_value();
        if (had_done) w.db().execute("DELETE FROM sync_job WHERE " + done);
        w.db().execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('package_rules_2026_11_29', ?)", {V(now_utc())});
        if (moved_files || moved_rows > 0 || had_done || stripped) w.db().execute("VACUUM");
      }
      // A SPANS SET'S MEMBERS ARE ONE ARRAY (2026-11-29): a package written before keeps one selection_span row a member; its sets become arrays ONCE (meta `spans_as_arrays_2026_11_29`)
      if (!w.db().one("SELECT 1 AS x FROM meta WHERE key = 'spans_as_arrays_2026_11_29'")) {
        std::int64_t moved = 0;
        if (w.db().one("SELECT 1 AS x FROM selection_span LIMIT 1"))
          if (const auto s = w.db().one("SELECT name FROM subject LIMIT 1")) {
            SubjectWriter sub = SubjectWriter::open(w, text(*s, "name"));
            moved = selection::span_rows_to_arrays(sub);
          }
        w.db().execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('spans_as_arrays_2026_11_29', ?)", {V(now_utc())});
        if (moved > 0) w.db().execute("VACUUM");
      }
      // THE PATHS THE ROWS NAME AS ROWS (path_ref, kept by triggers from now on): a package written before gets them once
      if (!w.db().one("SELECT 1 AS x FROM meta WHERE key = 'path_refs_2026_11_30'")) fill_path_refs(w.db());
    } catch (...) {
      try { w.close(); } catch (...) {}
      throw;
    }
  }
  return w;
}

// ══ origin, anchors, the registration kind ══════════════════════════════════════════════════════════════════════

void set_origin(Database& db, const std::string& table, const std::string& id, const OriginRecord& o) {
  if (o.source.empty() || o.licence.empty() || o.attribution.empty()) throw value_error("an origin record names its source, its licence and who is to be credited");
  if (!db.read(table, id)) throw Error(code::no_such_row, table + " " + id + ": no such row to give an origin");
  db.execute("INSERT INTO origin (table_name, row_id, source, licence, attribution, redistributable) VALUES (?, ?, ?, ?, ?, ?) "
             "ON CONFLICT (table_name, row_id) DO UPDATE SET source = excluded.source, licence = excluded.licence, attribution = excluded.attribution, redistributable = excluded.redistributable",
             {table, id, o.source, o.licence, o.attribution, V(o.redistributable)});
}

std::optional<OriginRecord> origin_of(const Database& db, const std::string& table, const std::string& id) {
  if (!has_table(db, "origin")) return std::nullopt;   // a package made before the table (opened to read, it is not added)
  const auto r = db.one("SELECT * FROM origin WHERE table_name = ? AND row_id = ?", {table, id});
  if (!r) return std::nullopt;
  return OriginRecord{text(*r, "source"), text(*r, "licence"), text(*r, "attribution"), integer(*r, "redistributable") != 0};
}

std::vector<PackageItem> package_items(const Database& db) {
  std::vector<PackageItem> out;
  const std::string sid = read_package_record(db).subject_id;
  for (const char* t : {"manifold", "field", "operator", "selection", "statistic"}) {
    if (!db.one("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", {std::string(t)})) continue;
    for (const auto& r : db.all(std::string("SELECT id, name, path FROM ") + t + " WHERE subject_id = ? AND path IS NOT NULL AND status = 'complete' ORDER BY path", {sid}))
      out.push_back({t, text(r, "id"), text(r, "name"), text(r, "path")});
  }
  return out;
}

std::vector<PackageItem> items_without_origin(const Database& db) {
  std::vector<PackageItem> out;
  for (const auto& i : package_items(db)) if (!origin_of(db, i.table, i.id)) out.push_back(i);
  return out;
}

namespace {
struct ForeignKey { std::string from, parent; };
std::vector<ForeignKey> foreign_keys_for(const Database& db, const std::string& table) {
  std::vector<ForeignKey> out;
  for (const auto& f : db.all("SELECT \"from\" AS c, \"table\" AS p, \"to\" AS t FROM pragma_foreign_key_list(?)", {table})) {
    const std::string to = opt_text(f, "t").value_or("id");
    if (to != "id") throw Error(code::unsupported, "the foreign key " + table + "." + text(f, "c") + " names " + text(f, "p") + "." + to + ", not an id: anchor rows cannot follow it");
    out.push_back({text(f, "c"), text(f, "p")});
  }
  return out;
}
std::vector<std::string> column_names(const Database& db, const std::string& table) {
  std::vector<std::string> out;
  for (const auto& r : db.all("SELECT name FROM pragma_table_info(?) ORDER BY cid", {table})) out.push_back(text(r, "name"));
  return out;
}
std::string column_list(const std::vector<std::string>& cols) {
  std::string s;
  for (const auto& c : cols) s += (s.empty() ? "" : ", ") + std::string("\"") + c + "\"";
  return s;
}
bool is_bookkeeping(const std::string& t) {
  return t == "meta" || t == "sync_job" || t == "small_files" || t == "key_digest" || t == "path_ref" || t == "anchor_row" || t == "origin" || t == "variable_dictionary" || t == "subject_variable" ||
         t.rfind("sqlite_", 0) == 0;
}
std::vector<std::string> tables_in(const Database& db, const std::string& schema) {
  std::vector<std::string> out;
  for (const auto& r : db.all("SELECT name FROM " + schema + ".sqlite_master WHERE type = 'table' ORDER BY name")) out.push_back(text(r, "name"));
  return out;
}
bool contains(const std::vector<std::string>& v, const std::string& x) { return std::find(v.begin(), v.end(), x) != v.end(); }
}  // namespace

std::int64_t add_anchor_rows(Database& db, const fs::path& source, const std::vector<std::pair<std::string, std::string>>& roots) {
  const fs::path file = fs::is_directory(source) ? source / kPackageDatabaseFile : source;
  if (!fs::is_regular_file(file)) throw Error(code::not_found, source.string() + ": not a subject package");
  const bool fk_was_on = integer(*db.one("PRAGMA foreign_keys"), "foreign_keys") != 0;
  if (fk_was_on) db.execute("PRAGMA foreign_keys = OFF");   // parents and children arrive in any order; the check at the end says whether they are whole
  db.execute("ATTACH DATABASE ? AS anchor_src", {file.string()});
  std::int64_t added = 0;
  try {
    const std::int64_t jobs_before = integer(*db.one("SELECT coalesce(max(id), 0) AS m FROM sync_job"), "m");
    const auto src_tables = tables_in(db, "anchor_src");
    db.tx([&] {
      std::vector<std::pair<std::string, ForeignKey>> fks;
      for (const auto& t : tables_in(db, "main")) { if (is_bookkeeping(t)) continue; for (const auto& f : foreign_keys_for(db, t)) fks.push_back({t, f}); }
      std::set<std::pair<std::string, std::string>> seen;
      std::function<void(const std::string&, const std::string&)> anchor = [&](const std::string& table, const std::string& id) {
        if (db.one("SELECT 1 FROM main.\"" + table + "\" WHERE id = ?", {id})) return;
        if (!seen.insert({table, id}).second) return;
        if (!contains(src_tables, table)) throw value_error("a row names a row of " + table + ", which " + source.string() + " does not have");
        const auto cols = column_names(db, table);
        db.execute("INSERT INTO main.\"" + table + "\" (" + column_list(cols) + ") SELECT " + column_list(cols) + " FROM anchor_src.\"" + table + "\" WHERE id = ?", {id});
        if (integer(*db.one("SELECT changes() AS n"), "n") != 1) throw value_error(table + " " + id + " is not a row of " + source.string());
        std::string owner = id;
        if (contains(cols, "subject_id")) owner = text(*db.one("SELECT subject_id FROM main.\"" + table + "\" WHERE id = ?", {id}), "subject_id");
        db.execute("INSERT OR IGNORE INTO main.anchor_row (table_name, row_id, from_subject_id) VALUES (?, ?, ?)", {table, id, owner});
        ++added;
        struct Child { const char* table; const char* column; };
        const std::vector<Child> children = table == "topology" ? std::vector<Child>{{"topology_cell", "topology_id"}}
                                          : table == "geometry" ? std::vector<Child>{{"geometry_dimension", "geometry_id"}}
                                          : table == "dictionary" ? std::vector<Child>{{"dictionary_entry", "dictionary_id"}} : std::vector<Child>{};
        for (const auto& ch : children) {
          const auto cc = column_names(db, ch.table);
          db.execute("INSERT OR IGNORE INTO main.\"" + std::string(ch.table) + "\" (" + column_list(cc) + ") SELECT " + column_list(cc) + " FROM anchor_src.\"" + ch.table + "\" WHERE " + ch.column + " = ?", {id});
        }
        if (table == "manifold") for (const auto& c : db.all("SELECT id FROM anchor_src.manifold WHERE component_of_id = ?", {id})) anchor("manifold", text(c, "id"));
      };
      for (const auto& [t, id] : roots) anchor(t, id);
      for (bool grew = true; grew;) {
        grew = false;
        for (const auto& [t, f] : fks) {
          for (const auto& m : db.all("SELECT DISTINCT \"" + f.from + "\" AS v FROM main.\"" + t + "\" WHERE \"" + f.from + "\" IS NOT NULL AND \"" + f.from + "\" NOT IN (SELECT id FROM main.\"" + f.parent + "\")")) {
            anchor(f.parent, text(m, "v"));
            grew = true;
          }
        }
      }
      db.execute("DELETE FROM sync_job WHERE id > ?", {V(jobs_before)});   // the triggers' jobs for rows that are another package's, never this one's to write
    });
  } catch (...) {
    try { db.execute("DETACH DATABASE anchor_src"); } catch (...) {}
    if (fk_was_on) db.execute("PRAGMA foreign_keys = ON");
    throw;
  }
  db.execute("DETACH DATABASE anchor_src");
  if (fk_was_on) db.execute("PRAGMA foreign_keys = ON");
  return added;
}

std::vector<std::string> anchor_differences(const Database& db_in, const fs::path& source) {
  Database& db = const_cast<Database&>(db_in);
  const fs::path file = source / kPackageDatabaseFile;
  if (!fs::is_regular_file(file)) throw Error(code::not_found, source.string() + ": not a subject package");
  std::vector<std::string> out;
  db.execute("ATTACH DATABASE ? AS anchor_src", {file.string()});
  try {
    for (const auto& a : db.all("SELECT table_name, row_id FROM anchor_row ORDER BY table_name, row_id")) {
      const std::string t = text(a, "table_name"), l = "\"" + t + "\"";
      const auto here = db.one("SELECT count(*) AS n FROM (SELECT * FROM main." + l + " WHERE id = ? EXCEPT SELECT * FROM anchor_src." + l + " WHERE id = ?)", {text(a, "row_id"), text(a, "row_id")});
      const auto there = db.one("SELECT count(*) AS n FROM anchor_src." + l + " WHERE id = ?", {text(a, "row_id")});
      if (integer(*here, "n") != 0 || integer(*there, "n") != 1) out.push_back(t + " " + text(a, "row_id"));
    }
  } catch (...) {
    try { db.execute("DETACH DATABASE anchor_src"); } catch (...) {}
    throw;
  }
  db.execute("DETACH DATABASE anchor_src");
  return out;
}

bool allow_subject_kind(Database& db, const std::string& kind) {
  const std::string quoted = "'" + kind + "'";
  const auto r = db.one("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'subject'");
  if (!r) throw Error(code::not_a_database, "no subject table");
  const std::string sql = text(*r, "sql");
  const std::string head = "kind IN ('subject', 'template'";   // the schema's list, whatever kinds were allowed after it: the new one goes before its closing bracket
  if (sql.find(quoted) != std::string::npos) return false;
  const auto open = sql.find(head);
  const auto close = open == std::string::npos ? open : sql.find(')', open);
  if (close == std::string::npos) throw Error(code::schema_version, "the subject table's kind list is not the schema's; " + kind + " cannot be allowed in place");
  const std::string before = sql.substr(open, close - open + 1);
  const std::string after = sql.substr(open, close - open) + ", " + quoted + ")";
  const std::int64_t v = integer(*db.one("PRAGMA schema_version"), "schema_version");
  db.with_writable_schema([&] {
    db.execute("UPDATE sqlite_master SET sql = replace(sql, ?, ?) WHERE type = 'table' AND name = 'subject'", {V(before), V(after)});
    db.execute("PRAGMA schema_version = " + std::to_string(v + 1));
  });
  const auto ok = db.one("PRAGMA quick_check");
  if (!ok || text(*ok, "quick_check") != "ok") throw Error(code::schema_version, "the database failed its check after " + kind + " was allowed");
  db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", {V("subject_kind:" + kind), V(now_utc() + " allowed in place (additive; user_version unchanged)")});
  return true;
}

// ══ ids ══════════════════════════════════════════════════════════════════════════════════════════════════════════

std::vector<PackageRowId> package_row_ids(const Database& db) {
  std::vector<PackageRowId> out;
  std::set<std::pair<std::string, std::string>> anchors;
  for (const auto& a : db.all("SELECT table_name, row_id FROM anchor_row")) anchors.insert({text(a, "table_name"), text(a, "row_id")});
  for (const auto& table : content_tables(db)) {
    if (table == "dataset" || table == "datastore" || table == "anchor_row") continue;
    const auto info = db.all("SELECT name, pk FROM pragma_table_info(?)", {table});
    bool by_id = false;
    int pk_count = 0;
    for (const auto& c : info) { if (integer(c, "pk") > 0) ++pk_count; if (text(c, "name") == "id" && integer(c, "pk") == 1) by_id = true; }
    if (!by_id || pk_count != 1) continue;
    std::vector<std::pair<std::string, std::string>> keys;   // (id, shared key)
    if (table == "dictionary") keys = selection::dictionary_keys(db);
    else for (const auto& r : db.all("SELECT id FROM \"" + table + "\"")) keys.emplace_back(text(r, "id"), "");
    for (auto& [id, shared] : keys)
      if (!anchors.count({table, id})) out.push_back({table, std::move(id), std::move(shared)});
  }
  return out;
}

std::vector<IdClash> find_id_clashes(const std::vector<fs::path>& packages) {
  std::vector<IdClash> out;
  struct Owner { std::size_t package; std::string shared_key; };   // shared_key: for a shared vocabulary row, its (scope, name)
  std::map<std::pair<std::string, std::string>, Owner> owner;      // (table, id) -> the package that holds it first
  for (std::size_t i = 0; i < packages.size(); ++i) {
    SubjectPackage p = SubjectPackage::open(packages[i]);
    for (const auto& r : package_row_ids(p.db())) {
      const bool vocabulary = r.table == "dictionary";
      const auto [it, fresh] = owner.insert({{r.table, r.id}, Owner{i, r.shared_key}});
      // a shared vocabulary row copied unchanged into several packages (a split dataset's) is one row under one key
      if (!fresh && it->second.package != i && !(vocabulary && !r.shared_key.empty() && it->second.shared_key == r.shared_key))
        out.push_back({r.table, r.id, packages[it->second.package], packages[i]});
    }
  }
  return out;
}

}  // namespace nxr::io
