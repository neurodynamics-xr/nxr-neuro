#include <algorithm>
#include "nxr/io/object_store.h"

#include "nxr/io/errors.h"

namespace fs = std::filesystem;

namespace nxr::io {

const char* store_sql() {
  static const char* sql =
#include "gen/store_sql.inc"
      ;
  return sql;
}

namespace {
const char* type_table(const std::string& cls) {
  if (cls == "manifold") return "manifold_type";
  if (cls == "field") return "field_type";
  if (cls == "selection") return "selection_type";
  if (cls == "operator") return "operator_type";
  throw Error(code::invalid_argument, "an object's class is manifold, field, selection or operator, not '" + cls + "'");
}
Value value_of(const Json& v) {
  if (v.is_null()) return std::monostate{};
  if (v.is_string()) return v.get<std::string>();
  if (v.is_boolean()) return static_cast<std::int64_t>(v.get<bool>());
  if (v.is_number_integer()) return v.get<std::int64_t>();
  if (v.is_number_float()) return v.get<double>();
  return canonical_json(v);   // a list or an object is stored as its text (shape, chunks, codecs)
}
Json json_of(const Value& v) {
  if (std::holds_alternative<std::monostate>(v)) return nullptr;
  if (const auto* i = std::get_if<std::int64_t>(&v)) return *i;
  if (const auto* d = std::get_if<double>(&v)) return *d;
  return std::get<std::string>(v);
}
Json row_json(const Row& r, std::initializer_list<const char*> parsed = {}) {
  Json out = Json::object();
  for (const auto& [k, v] : r) {
    if (k == "object_id" || k == "operator_id") continue;
    Json j = json_of(v);
    for (const char* p : parsed)
      if (k == p && j.is_string()) j = Json::parse(j.get<std::string>());
    out[k] = j;
  }
  return out;
}
// one row into `table`, its columns the JSON's keys, `key` and `id` added first
void insert(const Database& db, const std::string& table, const std::string& key, const std::string& id, const Json& row) {
  std::string cols = key, marks = "?";
  std::vector<Value> values{id};
  for (auto it = row.begin(); it != row.end(); ++it) {
    if (it.key() == key) throw Error(code::invalid_argument, table + ": the store sets " + key + " itself");
    cols += ", \"" + it.key() + "\"";
    marks += ", ?";
    values.push_back(value_of(it.value()));
  }
  db.execute("INSERT INTO \"" + table + "\" (" + cols + ") VALUES (" + marks + ")", values);
}
std::vector<std::string> column(const std::vector<Row>& rows, const std::string& name) {
  std::vector<std::string> out;
  for (const auto& r : rows) out.push_back(text(r, name));
  return out;
}
}  // namespace

std::string ObjectRecord::id() const {
  if (derivation && source) throw Error(code::invalid_argument, "an object is made or imported, not both");
  if (derivation) {
    if (output.empty()) throw Error(code::invalid_argument, "a made object names its derivation's output slot");
    return made_id(derivation->id(), output);
  }
  if (source) return source->id();
  throw Error(code::invalid_argument, "an object is made (a derivation) or imported (a source)");
}

ObjectStore ObjectStore::create(const fs::path& file) {
  if (fs::exists(file)) throw Error(code::already_exists, file.string() + ": a store is made on a new file");
  Database db = Database::open_plain(file, true);
  db.value("PRAGMA journal_mode = WAL");   // readers never wait on a writer
  db.exec_script(store_sql());
  db.execute("INSERT INTO meta (key, value) VALUES ('format', ?), ('created_utc', ?)", {std::to_string(kStoreFormat), now_utc()});
  ObjectStore store(std::move(db));
  // every store holds the operations library: one operator object per row, named by its id in the store's own scope
  const auto library = operations_library();
  store.db_.execute("BEGIN IMMEDIATE");
  try {
    store.db_.execute("INSERT INTO meta (key, value) VALUES ('operations_version', ?)", {library.version});
    for (const auto& op : library.operators) {
      const std::string id = op.id();
      store.write(op, id);
      store.db_.execute("INSERT INTO ref (subject_id, acquisition_id, name, object_id, set_utc) VALUES ('', '', ?, ?, ?)",
                        {op.type.at("library_id").get<std::string>(), id, now_utc()});
    }
    store.db_.execute("COMMIT");
  } catch (...) {
    store.db_.execute("ROLLBACK");
    throw;
  }
  return store;
}

OperationsLibrary operations_library() {
  static const std::string csv =
#include "gen/operations_csv.inc"
      ;
  OperationsLibrary out;
  std::vector<std::vector<std::string>> rows;
  {   // CSV with quoted fields ("" an escaped quote); a first line `# ... version N: ...` gives the version
    std::vector<std::string> row;
    std::string cell;
    bool quoted = false, comment = false, line_start = true;
    for (std::size_t i = 0; i < csv.size(); ++i) {
      const char c = csv[i];
      if (line_start && c == '#') comment = true;
      line_start = false;
      if (comment) {
        if (c == '\n') {
          comment = false;
          line_start = true;
        } else {
          cell += c;
        }
        if (!comment) {
          const auto at = cell.find("version ");
          if (at != std::string::npos) out.version = cell.substr(at + 8, cell.find_first_of(":, ", at + 8) - at - 8);
          cell.clear();
        }
        continue;
      }
      if (quoted) {
        if (c == '"' && i + 1 < csv.size() && csv[i + 1] == '"') { cell += '"'; ++i; }
        else if (c == '"') quoted = false;
        else cell += c;
      } else if (c == '"') quoted = true;
      else if (c == ',') { row.push_back(cell); cell.clear(); }
      else if (c == '\n') { row.push_back(cell); cell.clear(); rows.push_back(row); row.clear(); line_start = true; }
      else cell += c;
    }
    if (!cell.empty() || !row.empty()) { row.push_back(cell); rows.push_back(row); }
  }
  if (rows.empty() || out.version.empty()) throw Error(code::invalid_argument, "the operations library has no header or no version");
  const auto& head = rows.front();
  const auto col = [&](const std::vector<std::string>& r, const char* name) {
    const auto it = std::find(head.begin(), head.end(), name);
    if (it == head.end()) throw Error(code::invalid_argument, std::string("the operations library has no column ") + name);
    const std::string& v = r.at(static_cast<std::size_t>(it - head.begin()));
    return v.empty() ? Json() : Json(v);
  };
  for (std::size_t k = 1; k < rows.size(); ++k) {
    const auto& r = rows[k];
    if (r.size() != head.size()) throw Error(code::invalid_argument, "the operations library's row " + std::to_string(k) + " has " + std::to_string(r.size()) + " fields");
    ObjectRecord op;
    op.cls = "operator";
    op.source = ImportSource{col(r, "id").get<std::string>(), 0, 0, "operations library", out.version};
    op.type = Json{{"library_id", col(r, "id")}, {"name", col(r, "name")}, {"signature", col(r, "signature")}, {"form", "operation"},
                   {"family", col(r, "family")}, {"toolbox", col(r, "toolbox")}, {"linearity", col(r, "linearity")}, {"maths", col(r, "maths")},
                   {"cell_form", col(r, "cell_form")}, {"spectral_form", col(r, "spectral_form")}, {"tags", col(r, "tags")}};
    out.operators.push_back(std::move(op));
  }
  return out;
}

ObjectStore ObjectStore::open(const fs::path& file, bool read_only) {
  Database db = Database::open_plain(file, false, read_only);
  const auto version = integer(*db.one("PRAGMA user_version"), "user_version");
  if (version != kStoreFormat)
    throw Error(code::schema_version, file.string() + ": format " + std::to_string(version) + ", not the object store's " + std::to_string(kStoreFormat) +
                                          (version > 0 && version < kStoreFormat ? " (convert it first: nxr-neuro dataset convert)" : ""));
  return ObjectStore(std::move(db));
}

std::string ObjectStore::keep(const ObjectRecord& r) {
  const std::string id = r.id();
  type_table(r.cls);   // refuses an unknown class before the transaction
  if (db_.one("SELECT 1 AS k FROM object WHERE id = ?", {id})) return id;
  db_.execute("BEGIN IMMEDIATE");   // one writer at a time; the check again under the lock
  try {
    if (!db_.one("SELECT 1 AS k FROM object WHERE id = ?", {id})) write(r, id);
    db_.execute("COMMIT");
  } catch (...) {
    db_.execute("ROLLBACK");
    throw;
  }
  return id;
}

// an object's rows, inside the caller's transaction
void ObjectStore::write(const ObjectRecord& r, const std::string& id) {
  const char* table = type_table(r.cls);
  {
    if (r.derivation) {
      const std::string did = r.derivation->id();
      if (!db_.one("SELECT 1 AS k FROM derivation WHERE id = ?", {did})) {
        db_.execute("INSERT INTO derivation (id, operator_id, parameters, code_version) VALUES (?, ?, ?, ?)",
                    {did, r.derivation->operator_id, canonical_json(r.derivation->parameters), r.derivation->code_version});
        for (const auto& [slot, objects] : r.derivation->inputs)
          for (std::size_t k = 0; k < objects.size(); ++k)
            db_.execute("INSERT INTO derivation_input (derivation_id, slot, position, object_id) VALUES (?, ?, ?, ?)",
                        {did, slot, static_cast<std::int64_t>(k), objects[k]});
      }
      db_.execute("INSERT INTO object (id, class, derivation_id, output, home, created_utc) VALUES (?, ?, ?, ?, ?, ?)",
                  {id, r.cls, did, r.output, r.home.empty() ? Value(std::monostate{}) : Value(r.home), now_utc()});
    } else {
      const Json source{{"path", r.source->path}, {"size", r.source->size}, {"mtime_ns", r.source->mtime_ns}, {"importer", r.source->importer},
                        {"version", r.source->importer_version}};
      db_.execute("INSERT INTO object (id, class, import_source, home, created_utc) VALUES (?, ?, ?, ?, ?)",
                  {id, r.cls, canonical_json(source), r.home.empty() ? Value(std::monostate{}) : Value(r.home), now_utc()});
    }
    insert(db_, table, "object_id", id, r.type);
    if (!r.factors.empty() && r.cls != "field" && r.cls != "selection") throw Error(code::invalid_argument, "only fields and selections have factors");
    if ((!r.slots.empty() || !r.realisations.empty()) && r.cls != "operator") throw Error(code::invalid_argument, "only operators have slots and realisations");
    for (const auto& f : r.factors) insert(db_, "factor", "object_id", id, f);
    for (const auto& s : r.slots) insert(db_, "slot", "operator_id", id, s);
    for (const auto& e : r.realisations) insert(db_, "realisation", "operator_id", id, e);
    for (const auto& a : r.arrays) insert(db_, "array", "object_id", id, a);
  }
}

std::optional<std::string> ObjectStore::find(const std::string& derivation_id, const std::string& output) const {
  const auto r = db_.one("SELECT id FROM object WHERE derivation_id = ? AND output = ?", {derivation_id, output});
  return r ? std::optional<std::string>(text(*r, "id")) : std::nullopt;
}

std::optional<KeptObject> ObjectStore::object(const std::string& id) const {
  const auto o = db_.one("SELECT * FROM object WHERE id = ?", {id});
  if (!o) return std::nullopt;
  KeptObject k;
  k.id = id;
  k.cls = text(*o, "class");
  k.derivation_id = opt_text(*o, "derivation_id");
  k.output = opt_text(*o, "output");
  k.home = opt_text(*o, "home").value_or("");
  const auto src = opt_text(*o, "import_source");
  k.import_source = src ? Json::parse(*src) : Json(nullptr);
  const std::string table = type_table(k.cls);
  if (const auto t = db_.one("SELECT * FROM \"" + table + "\" WHERE object_id = ?", {id})) k.type = row_json(*t);
  for (const auto& r : db_.all("SELECT * FROM factor WHERE object_id = ? ORDER BY position", {id})) k.factors.push_back(row_json(r));
  for (const auto& r : db_.all("SELECT * FROM slot WHERE operator_id = ? ORDER BY direction, position", {id})) k.slots.push_back(row_json(r));
  for (const auto& r : db_.all("SELECT * FROM realisation WHERE operator_id = ?", {id})) k.realisations.push_back(row_json(r));
  for (const auto& r : db_.all("SELECT * FROM array WHERE object_id = ?", {id})) k.arrays.push_back(row_json(r, {"shape", "chunks", "codecs", "fill_value"}));
  return k;
}

std::vector<std::string> ObjectStore::made_from(const std::string& object_id) const {
  return column(db_.all("SELECT o.id FROM derivation_input i JOIN object o ON o.derivation_id = i.derivation_id WHERE i.object_id = ? ORDER BY o.id",
                        {object_id}), "id");
}

std::vector<std::string> ObjectStore::operators_taking(const std::string& manifold_id) const {
  return column(db_.all("SELECT DISTINCT operator_id FROM slot WHERE direction = 'in' AND manifold_id = ? "
                        "UNION SELECT DISTINCT operator_id FROM slot WHERE direction = 'in' AND manifold_id IS NULL ORDER BY operator_id",
                        {manifold_id}), "operator_id");
}

void ObjectStore::set_ref(const RefScope& s, const std::string& name, const std::string& object_id) {
  if (name.empty()) throw Error(code::invalid_argument, "a ref has a name");
  db_.execute("INSERT INTO ref (subject_id, acquisition_id, name, object_id, set_utc) VALUES (?, ?, ?, ?, ?) "
              "ON CONFLICT (subject_id, acquisition_id, name) DO UPDATE SET object_id = excluded.object_id, set_utc = excluded.set_utc",
              {s.subject_id, s.acquisition_id, name, object_id, now_utc()});
}

void ObjectStore::remove_ref(const RefScope& s, const std::string& name) {
  db_.execute("DELETE FROM ref WHERE subject_id = ? AND acquisition_id = ? AND name = ?", {s.subject_id, s.acquisition_id, name});
}

std::optional<std::string> ObjectStore::resolve(const RefScope& s, const std::string& name) const {
  const auto r = db_.one("SELECT object_id FROM ref WHERE subject_id = ? AND acquisition_id = ? AND name = ?", {s.subject_id, s.acquisition_id, name});
  return r ? std::optional<std::string>(text(*r, "object_id")) : std::nullopt;
}

std::vector<std::string> ObjectStore::names_of(const std::string& object_id) const {
  return column(db_.all("SELECT name FROM ref WHERE object_id = ? ORDER BY name", {object_id}), "name");
}

void ObjectStore::add_subject(const std::string& id, const std::string& name, const std::string& kind) {
  db_.execute("INSERT INTO subject (id, name, kind) VALUES (?, ?, ?)", {id, name, kind});
}

void ObjectStore::add_acquisition(const std::string& id, const std::string& subject_id, const std::string& label, const Json& entities) {
  db_.execute("INSERT INTO acquisition (id, subject_id, label, entities) VALUES (?, ?, ?, ?)", {id, subject_id, label, canonical_json(entities)});
}

}  // namespace nxr::io
