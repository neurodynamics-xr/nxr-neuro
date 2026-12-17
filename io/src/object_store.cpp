#include <algorithm>
#include "nxr/io/object_store.h"
#include "nxr/io/store/orm.h"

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
// THE VIEWS are the code's, never a file's: every connection makes the classes' attribute views (store.sql from its attributes heading on) as
// temporary views when it opens a store, so a store made by an older build reads with today's rules, and a read-only connection can read them
const char* const kViewsHeading = "-- THE CLASSES' ATTRIBUTES";
std::string store_tables_sql() {
  const std::string sql = store_sql();
  return sql.substr(0, sql.find(kViewsHeading));
}
void make_views(const Database& db) {
  std::string views = std::string(store_sql()).substr(std::string(store_sql()).find(kViewsHeading));
  for (const char* what : {"VIEW ", "TABLE "})
    for (std::size_t at = 0; (at = views.find(std::string("CREATE ") + what, at)) != std::string::npos; at += 12) views.replace(at, 7, "CREATE TEMP ");
  db.exec_script(views);
  // the operations library's declarations
  for (const auto& op : operations_library().operations) {
    std::vector<Value> values;
    for (const char* c : {"library_id", "name", "signature", "form", "family", "toolbox", "linearity", "maths", "cell_form", "spectral_form", "tags"})
      values.push_back(op.at(c).is_null() ? Value(std::monostate{}) : Value(op.at(c).get<std::string>()));
    db.execute("INSERT INTO temp.operation VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", values);
  }
}
// the operator objects of the library's declarations, by object id (a derivation names one; `write` keeps it with the first object it made)
const std::map<std::string, ObjectRecord>& library_operators_by_id() {
  static const std::map<std::string, ObjectRecord> by_id = [] {
    std::map<std::string, ObjectRecord> m;
    for (const auto& op : operations_library().operations) {
      ObjectRecord r = library_operator(op.at("library_id").get<std::string>());
      m.emplace(r.id(), std::move(r));
    }
    return m;
  }();
  return by_id;
}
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
  db.exec_script(store_tables_sql());
  make_views(db);
  db.execute("INSERT INTO meta (key, value) VALUES ('format', ?), ('created_utc', ?)", {std::to_string(kStoreFormat), now_utc()});
  return ObjectStore(std::move(db), true);
}

ObjectRecord library_operator(const std::string& library_id) {
  const auto& library = operations_library();
  for (const auto& op : library.operations)
    if (op.at("library_id") == library_id) {
      ObjectRecord r;
      r.cls = "operator";
      r.source = ImportSource{library_id, 0, 0, "operations library", library.version};
      r.type = Json{{"library_id", library_id}, {"form", "operation"}, {"linearity", op.at("linearity").is_null() ? Json("general") : op.at("linearity")}};
      return r;
    }
  throw Error(code::not_found, "the operations library has no row " + library_id);
}

const OperationsLibrary& operations_library() {
  static const OperationsLibrary library = [] {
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
    out.operations.push_back(Json{{"library_id", col(r, "id")}, {"name", col(r, "name")}, {"signature", col(r, "signature")}, {"form", "operation"},
                                  {"family", col(r, "family")}, {"toolbox", col(r, "toolbox")}, {"linearity", col(r, "linearity")}, {"maths", col(r, "maths")},
                                  {"cell_form", col(r, "cell_form")}, {"spectral_form", col(r, "spectral_form")}, {"tags", col(r, "tags")}});
  }
  return out;
  }();
  return library;
}

ObjectStore ObjectStore::open(const fs::path& file, bool read_only) {
  Database db = Database::open_plain(file, false, read_only);
  const auto version = integer(*db.one("PRAGMA user_version"), "user_version");
  if (version != kStoreFormat)
    throw Error(code::schema_version, file.string() + ": format " + std::to_string(version) + ", not the object store's " + std::to_string(kStoreFormat) +
                                          (version > 0 && version < kStoreFormat ? " (convert it first: nxr-neuro migrate store)" : ""));
  if (!read_only) db.value("PRAGMA journal_mode = WAL");
  make_views(db);
  return ObjectStore(std::move(db), !read_only);
}

void ObjectStore::close() {
  if (writable_) {
    try {
      db_.value("PRAGMA journal_mode = DELETE");   // checkpoints and removes the -wal and -shm files
    } catch (const Error&) {   // another connection holds it: the last one to close switches
    }
  }
  writable_ = false;
  db_.close();
}

ObjectStore::~ObjectStore() {
  try {
    if (writable_) close();
  } catch (...) {   // a destructor never throws: the store stays in WAL, still readable by a writer
  }
}

std::string ObjectStore::keep(const ObjectRecord& r) {
  const std::string id = r.id();
  type_table(r.cls);   // refuses an unknown class before the transaction
  if (orm::object_key(db_, id)) return id;
  db_.execute("BEGIN IMMEDIATE");   // one writer at a time; the check again under the lock
  try {
    if (!orm::object_key(db_, id)) write(r, id);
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
      // the operator it was made by is kept with it: a library operation's object, written here the first time an object made by it is kept
      if (!orm::object_key(db_, r.derivation->operator_id)) {
        const auto& library = library_operators_by_id();
        if (const auto op = library.find(r.derivation->operator_id); op != library.end()) write(op->second, op->first);
      }
      const std::string did = r.derivation->id();
      if (!orm::derivation_key(db_, did)) {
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
    if (!r.labels.empty() && r.cls != "manifold") throw Error(code::invalid_argument, "only manifolds have named points");
    for (const auto& l : r.labels) insert(db_, "point_label", "manifold_id", id, l);
    if (!r.grid.is_null()) {
      if (r.cls != "manifold") throw Error(code::invalid_argument, "only manifolds have a grid");
      insert(db_, "grid", "manifold_id", id, r.grid);
    }
  }
}

std::optional<std::string> ObjectStore::find(const std::string& derivation_id, const std::string& output) const {
  const auto o = orm::object_made(db_, std::optional<std::string>(derivation_id), std::optional<std::string>(output));
  return o ? std::optional<std::string>(o->id) : std::nullopt;
}

namespace {
template <class Row> Json type_json(const std::optional<Row>& r) {
  if (!r) return Json();
  Json j = r->to_json();
  j.erase("object_id");
  return j;
}
Json parsed_array(const orm::Array& a) {
  Json j = a.to_json();
  j.erase("object_id");
  for (const char* k : {"shape", "chunks", "codecs", "fill_value"})
    if (j.contains(k) && j[k].is_string()) j[k] = Json::parse(j[k].get<std::string>());
  return j;
}
}  // namespace

std::optional<KeptObject> ObjectStore::object(const std::string& id) const {
  const auto o = orm::object_key(db_, id);
  if (!o) return std::nullopt;
  KeptObject k;
  k.id = id;
  k.cls = o->class_;
  k.derivation_id = o->derivation_id;
  k.output = o->output;
  k.home = o->home.value_or("");
  k.import_source = o->import_source ? Json::parse(*o->import_source) : Json(nullptr);
  if (k.cls == "manifold") k.type = type_json(orm::manifold_type_key(db_, id));
  else if (k.cls == "field") k.type = type_json(orm::field_type_key(db_, id));
  else if (k.cls == "selection") k.type = type_json(orm::selection_type_key(db_, id));
  else if (k.cls == "operator") k.type = type_json(orm::operator_type_key(db_, id));
  for (const auto& f : orm::factor_key(db_, id)) k.factors.push_back(type_json(std::optional<orm::Factor>(f)));
  for (const auto& x : orm::slot_key(db_, id)) { Json j = x.to_json(); j.erase("operator_id"); k.slots.push_back(j); }
  for (const auto& x : orm::realisation_key(db_, id)) { Json j = x.to_json(); j.erase("operator_id"); k.realisations.push_back(j); }
  for (const auto& a : orm::array_key(db_, id)) k.arrays.push_back(parsed_array(a));
  for (const auto& l : orm::point_label_key(db_, id)) {
    Json j = l.to_json();
    j.erase("manifold_id");
    if (j.contains("colour") && j["colour"].is_string()) j["colour"] = Json::parse(j["colour"].get<std::string>());
    k.labels.push_back(j);
  }
  if (const auto g = orm::grid_key(db_, id)) {
    k.grid = type_json(g);
    k.grid.erase("manifold_id");
    if (k.grid["parameters"].is_string()) k.grid["parameters"] = Json::parse(k.grid["parameters"].get<std::string>());
  }
  return k;
}

std::vector<std::string> ObjectStore::made_from(const std::string& object_id) const {
  std::vector<std::string> out;
  for (const auto& in : orm::derivation_input_object(db_, object_id))
    for (const auto& o : orm::object_made(db_, std::optional<std::string>(in.derivation_id))) out.push_back(o.id);
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

std::vector<std::string> ObjectStore::operators_taking(const std::string& manifold_id) const {
  std::vector<std::string> out;
  for (const auto& x : orm::slot_on(db_, std::string("in"), std::optional<std::string>(manifold_id))) out.push_back(x.operator_id);
  for (const auto& x : orm::slot_on(db_, std::string("in"), std::optional<std::string>())) out.push_back(x.operator_id);   // any manifold
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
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
  const auto r = orm::ref_key(db_, s.subject_id, s.acquisition_id, name);
  return r ? std::optional<std::string>(r->object_id) : std::nullopt;
}

std::vector<std::string> ObjectStore::names_of(const std::string& object_id) const {
  std::vector<std::string> out;
  for (const auto& r : orm::ref_object(db_, object_id)) out.push_back(r.name);
  std::sort(out.begin(), out.end());
  return out;
}

void ObjectStore::add_subject(const std::string& id, const std::string& name, const std::string& kind) {
  db_.execute("INSERT INTO subject (id, name, kind) VALUES (?, ?, ?)", {id, name, kind});
}

void ObjectStore::add_acquisition(const std::string& id, const std::string& subject_id, const std::string& label, const Json& entities) {
  db_.execute("INSERT INTO acquisition (id, subject_id, label, entities) VALUES (?, ?, ?, ?)", {id, subject_id, label, canonical_json(entities)});
}

}  // namespace nxr::io
