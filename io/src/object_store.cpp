#include <algorithm>
#include <set>
#include "nxr/io/object_store.h"
#include "nxr/io/types.h"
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
  if (cls == "manifold") return "manifold";
  if (cls == "field") return "field";
  if (cls == "selection") return "selection";
  if (cls == "operator") return "operator";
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
  db.exec_script(store_sql());
  db.execute("INSERT INTO meta (key, value) VALUES ('format', ?), ('created_utc', ?)", {std::to_string(kStoreFormat), now_utc()});
  return ObjectStore(std::move(db), true);
}

ObjectStore ObjectStore::memory() {
  Database db = Database::open_plain(":memory:", true);
  db.exec_script(store_sql());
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
  if (!read_only) {
    db.value("PRAGMA journal_mode = WAL");
    // a store made before an additive table (homology, recipe) gains it: its statement is the schema's own (CREATE TABLE IF NOT EXISTS), found by its name
    const std::string sql = store_sql();
    for (const char* table : {"homology", "recipe", "made_by_node"}) {
      const auto from = sql.find(std::string("CREATE TABLE IF NOT EXISTS ") + table + " ");
      if (from != std::string::npos) db.exec_script(sql.substr(from, sql.find(";\n", from) + 2 - from));
    }
  }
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

namespace {
void refuse_another_object(const Database& db, const ObjectRecord& r, const std::string& id, const std::string& kept_class);
}

std::string ObjectStore::keep(const ObjectRecord& r) { return keep(r, StoredState::written); }

bool kept_as_recipe(const Database& db, const std::string& object_id) {
  static const std::string kTable = "SELECT 1 AS present FROM sqlite_master WHERE type = 'table' AND name = 'recipe'";   // a store made before the table has none
  if (!db.one(kTable)) return false;
  return orm::recipe_key(db, object_id).has_value();
}

std::string kept_node(const Database& db, const std::string& object_id) {
  static const std::string kTable = "SELECT 1 AS present FROM sqlite_master WHERE type = 'table' AND name = 'made_by_node'";   // a store made before the table has none
  if (!db.one(kTable)) return {};
  const auto row = orm::made_by_node_key(db, object_id);
  return row ? row->node : std::string();
}

namespace {
// the node that made a made object, recorded once (a row already there is kept: the same id is the same derivation, whichever node ran it); inside the caller's transaction
void record_node(Database& db, const ObjectRecord& r, const std::string& id) {
  if (r.node.empty() || !r.derivation) return;
  db.execute("INSERT OR IGNORE INTO made_by_node (object_id, node) VALUES (?, ?)", {id, r.node});
}
}  // namespace

std::int64_t kept_bytes(const KeptObject& kept) {
  std::int64_t bytes = 0;
  for (const auto& a : kept.arrays) {
    const Json shape = a.contains("shape") ? (a["shape"].is_string() ? Json::parse(a["shape"].get<std::string>(), nullptr, false) : a["shape"]) : Json();
    std::int64_t n = 1;
    if (shape.is_array()) for (const auto& e : shape) n *= e.is_number_integer() ? e.get<std::int64_t>() : 1;
    std::int64_t each = 1;
    try { each = static_cast<std::int64_t>(dtype_size(dtype_from_string(a.value("dtype", std::string())))); } catch (const std::exception&) {}
    bytes += n * each;
  }
  return bytes;
}

std::optional<std::string> recipe_named(const std::filesystem::path& store_file, const std::string& subject_id, const std::string& name_or_id, const std::string& cls) {
  if (!std::filesystem::is_regular_file(store_file)) return std::nullopt;
  ObjectStore store = ObjectStore::open(store_file, true);
  std::optional<std::string> id = store.resolve(RefScope{subject_id, ""}, name_or_id);
  if (!id && orm::object_key(store.database(), name_or_id)) id = name_or_id;
  std::optional<KeptObject> kept;
  if (id && store.stored_state(*id) == StoredState::recipe) kept = store.object(*id);
  if (!kept || (!cls.empty() && kept->cls != cls)) { store.close(); return std::nullopt; }
  const auto derivation = derivation_of(store.database(), *id);
  store.close();
  std::string text = kept->cls + " " + *id + ", " + std::to_string(kept_bytes(*kept)) + " bytes, made by " +
                     (!kept->node.empty() ? kept->node : derivation ? "the operation " + derivation->operator_id : std::string("an unrecorded operation"));
  if (derivation) {
    std::string inputs;
    for (const auto& [slot, ids] : derivation->inputs) inputs += (inputs.empty() ? "" : ", ") + slot + "=" + (ids.empty() ? std::string("?") : ids.front());
    text += " of " + derivation->code_version + " on {" + inputs + "} with " + derivation->parameters.dump();
  }
  if (kept->output) text += ", its output '" + *kept->output + "'";
  return text;
}

std::optional<StoredState> ObjectStore::stored_state(const std::string& id) const {
  if (!orm::object_key(db_, id)) return std::nullopt;
  return kept_as_recipe(db_, id) ? StoredState::recipe : StoredState::written;
}

std::string ObjectStore::keep(const ObjectRecord& r, StoredState state) {
  const std::string id = r.id();
  if (const auto kept = orm::object_key(db_, id); kept && state == StoredState::written && kept_as_recipe(db_, id)) {
    // A RECIPE FILLED IN PLACE: the same object (its type rows agree), its arrays now written; its array rows take the record's, and it is a recipe no more
    refuse_another_object(db_, r, id, kept->class_);
    db_.execute("BEGIN IMMEDIATE");
    try {
      db_.execute("DELETE FROM array WHERE object_id = ?", {id});
      for (const auto& a : r.arrays) insert(db_, "array", "object_id", id, a);
      db_.execute("DELETE FROM recipe WHERE object_id = ?", {id});
      record_node(db_, r, id);
      db_.execute("COMMIT");
    } catch (...) {
      db_.execute("ROLLBACK");
      throw;
    }
    return id;
  }
  type_table(r.cls);   // refuses an unknown class before the transaction
  if (const auto kept = orm::object_key(db_, id)) {
    refuse_another_object(db_, r, id, kept->class_);
    if (!r.node.empty() && r.derivation && kept_node(db_, id).empty()) record_node(db_, r, id);   // kept before its node was recorded: recorded now (rows only)
    return id;
  }
  db_.execute("BEGIN IMMEDIATE");   // one writer at a time; the check again under the lock
  try {
    if (const auto kept = orm::object_key(db_, id)) refuse_another_object(db_, r, id, kept->class_);
    else {
      write(r, id);
      if (state == StoredState::recipe) db_.execute("INSERT INTO recipe (object_id) VALUES (?)", {id});
      record_node(db_, r, id);
    }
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
    const Value home = r.home.empty() ? Value(std::monostate{}) : Value(r.home);
    if (r.derivation) {
      // the operator it was made by is kept with it: a library operation's object, written here the first time an object made by it is kept
      if (!orm::object_key(db_, r.derivation->operator_id)) {
        const auto& library = library_operators_by_id();
        if (const auto op = library.find(r.derivation->operator_id); op != library.end()) write(op->second, op->first);
      }
      db_.execute("INSERT INTO object (id, class, operator_id, parameters, code_version, output, home, created_utc) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                  {id, r.cls, r.derivation->operator_id, canonical_json(r.derivation->parameters), r.derivation->code_version, r.output, home, now_utc()});
      for (const auto& [slot, objects] : r.derivation->inputs)
        for (std::size_t k = 0; k < objects.size(); ++k)
          db_.execute("INSERT INTO input (object_id, slot, position, input_id) VALUES (?, ?, ?, ?)", {id, slot, static_cast<std::int64_t>(k), objects[k]});
    } else {
      Json source{{"path", r.source->path}, {"size", r.source->size}, {"mtime_ns", r.source->mtime_ns}, {"importer", r.source->importer},
                        {"version", r.source->importer_version}};
      if (!r.source->made_as.is_null()) source["made_as"] = r.source->made_as;
      if (!r.source->row_id.empty()) source["row_id"] = r.source->row_id;
      db_.execute("INSERT INTO object (id, class, import_source, home, created_utc) VALUES (?, ?, ?, ?, ?)",
                  {id, r.cls, canonical_json(source), home, now_utc()});
    }
    if (r.cls == "manifold") {
      // the record gives its cell counts n0..n3; the store keeps its rank (the highest degree given) and its cells, primal and dual (a k-cell's
      // dual is a (rank - k)-cell), before anything that names them
      std::optional<std::int64_t> n[4];
      std::int64_t rank = 0;
      Json type = Json::object();
      for (auto it = r.type.begin(); it != r.type.end(); ++it) {
        const std::string& key = it.key();
        if (key.size() == 2 && key[0] == 'n' && key[1] >= '0' && key[1] <= '3') {
          if (it.value().is_null()) continue;
          n[key[1] - '0'] = it.value().get<std::int64_t>();
          rank = std::max<std::int64_t>(rank, key[1] - '0');
        } else {
          type[key] = it.value();
        }
      }
      type["rank"] = rank;
      insert(db_, table, "object_id", id, type);
      for (std::int64_t k = 0; k <= rank; ++k) {
        if (n[k]) db_.execute("INSERT INTO cells (manifold_id, degree, dual, n) VALUES (?, ?, 0, ?)", {id, k, *n[k]});
        if (n[rank - k]) db_.execute("INSERT INTO cells (manifold_id, degree, dual, n) VALUES (?, ?, 1, ?)", {id, k, *n[rank - k]});
      }
    } else if (r.cls == "operator") {
      Json type = r.type;   // a bound end's cell is primal unless it says dual
      for (const char* end : {"in", "out"})
        if (type.contains(std::string(end) + "_degree") && !type[std::string(end) + "_degree"].is_null() && !type.contains(std::string(end) + "_dual"))
          type[std::string(end) + "_dual"] = 0;
      insert(db_, table, "object_id", id, type);
    } else {
      insert(db_, table, "object_id", id, r.type);
    }
    if (!r.factors.empty() && r.cls != "field" && r.cls != "selection") throw Error(code::invalid_argument, "only fields and selections have factors");
    for (const auto& f : r.factors) insert(db_, "factor", "object_id", id, f);
    for (const auto& a : r.arrays) insert(db_, "array", "object_id", id, a);
    if (!r.labels.empty() && r.cls != "manifold") throw Error(code::invalid_argument, "only manifolds have named points");
    for (const auto& l : r.labels) insert(db_, "point_label", "manifold_id", id, l);
    if (!r.grid.is_null()) {
      if (r.cls != "manifold") throw Error(code::invalid_argument, "only manifolds have a grid");
      insert(db_, "grid", "manifold_id", id, r.grid);
    }
    if (!r.betti.empty()) {
      if (r.cls != "manifold") throw Error(code::invalid_argument, "only manifolds have Betti numbers");
      write_homology(id, r.betti);
    }
  }
}

// a manifold's Betti numbers, inside the caller's transaction: a number a rank, ranks 0 .. the manifold's rank
void ObjectStore::write_homology(const std::string& id, const std::vector<std::int64_t>& betti) {
  const auto m = orm::manifold_key(db_, id);
  if (!m) throw Error(code::not_found, "no manifold " + id + " to keep Betti numbers of");
  if (static_cast<std::int64_t>(betti.size()) != m->rank + 1)
    throw Error(code::invalid_argument, "a manifold of rank " + std::to_string(m->rank) + " has " + std::to_string(m->rank + 1) + " Betti numbers, not " + std::to_string(betti.size()));
  for (std::size_t k = 0; k < betti.size(); ++k) {
    if (betti[k] < 0) throw Error(code::invalid_argument, "a Betti number is not negative");
    db_.execute("INSERT INTO homology (manifold_id, rank, betti) VALUES (?, ?, ?)", {id, static_cast<std::int64_t>(k), betti[k]});
  }
}

std::vector<std::int64_t> kept_homology(const Database& db, const std::string& manifold_id) {
  static const std::string kTable = "SELECT 1 AS present FROM sqlite_master WHERE type = 'table' AND name = 'homology'";   // a store made before the table has none
  if (!db.one(kTable)) return {};
  std::vector<std::int64_t> out;
  for (const auto& h : orm::homology_key(db, manifold_id)) {   // by the primary key's order: rank 0 first
    if (h.rank != static_cast<std::int64_t>(out.size())) return {};   // a missing rank: not a whole set
    out.push_back(h.betti);
  }
  return out;
}

std::vector<std::int64_t> ObjectStore::homology(const std::string& manifold_id) const { return kept_homology(db_, manifold_id); }

void ObjectStore::keep_homology(const std::string& manifold_id, const std::vector<std::int64_t>& betti) {
  const auto have = homology(manifold_id);
  if (!have.empty()) {
    if (have != betti) throw Error(code::invalid_argument, "manifold " + manifold_id + " has different Betti numbers kept: a manifold's homology does not change");
    return;
  }
  db_.execute("BEGIN IMMEDIATE");
  try {
    if (homology(manifold_id).empty()) write_homology(manifold_id, betti);
    db_.execute("COMMIT");
  } catch (...) {
    db_.execute("ROLLBACK");
    throw;
  }
}

std::optional<std::string> ObjectStore::find(const std::string& derivation_id, const std::string& output) const {
  const std::string id = made_id(derivation_id, output);
  return orm::object_key(db_, id) ? std::optional<std::string>(id) : std::nullopt;
}

std::optional<Derivation> derivation_of(const Database& db, const std::string& object_id) {
  const auto o = orm::object_key(db, object_id);
  if (!o || !o->operator_id) return std::nullopt;
  Derivation d;
  d.operator_id = *o->operator_id;
  for (const auto& i : orm::input_key(db, object_id)) {   // by slot, in position order
    auto& slot = d.inputs[i.slot];
    if (slot.size() <= static_cast<std::size_t>(i.position)) slot.resize(static_cast<std::size_t>(i.position) + 1);
    slot[static_cast<std::size_t>(i.position)] = i.input_id;
  }
  d.parameters = Json::parse(*o->parameters);
  d.code_version = *o->code_version;
  return d;
}
std::optional<std::string> derivation_id_of(const Database& db, const std::string& object_id) {
  const auto d = derivation_of(db, object_id);
  if (!d) return std::nullopt;
  return d->id();
}

namespace {
template <class Row> Json type_json(const std::optional<Row>& r) {
  if (!r) return Json();
  Json j = r->to_json();
  j.erase("object_id");
  return j;
}
// ONE ID, ONE OBJECT: objects are immutable, so keeping a record under an id already kept is idempotent only when the record is the object kept. A made
// object's id is the hash of how it was made, so the same id is the same recipe; an object made from given values keeps the id it was given (never a hash
// of its values), so a caller reusing an id for another object (another class, value type, number of components, unit, cells...) is refused here,
// with the difference, rather than answering the first object's rows. Reads the object's own type row through its key only.
bool same_value(const Json& given, const Json& kept) {
  if (given.is_number() && kept.is_number()) return given.get<double>() == kept.get<double>();
  if (given.is_boolean() && kept.is_number()) return (given.get<bool>() ? 1.0 : 0.0) == kept.get<double>();
  if (given.is_string() && given.get<std::string>().empty() && kept.is_null()) return true;
  if ((given.is_array() || given.is_object()) && kept.is_string()) return canonical_json(given) == kept.get<std::string>();
  return given == kept;
}
void refuse_another_object(const Database& db, const ObjectRecord& r, const std::string& id, const std::string& kept_class) {
  if (kept_class != r.cls) throw Error(code::already_exists, "the id " + id + " names a " + kept_class + "; another object (a " + r.cls + ") is not kept under it");
  Json kept;
  if (r.cls == "manifold") {
    kept = type_json(orm::manifold_key(db, id));
    for (const auto& c : orm::cells_key(db, id))
      if (!c.dual) kept["n" + std::to_string(c.degree)] = c.n;
  } else if (r.cls == "field") kept = type_json(orm::field_key(db, id));
  else if (r.cls == "selection") kept = type_json(orm::selection_key(db, id));
  else kept = type_json(orm::operator_key(db, id));
  if (!kept.is_object()) return;
  for (auto it = r.type.begin(); it != r.type.end(); ++it) {
    if (it.value().is_null() || !kept.contains(it.key())) continue;   // a value not given, or a column the store derives
    if (!same_value(it.value(), kept[it.key()]))
      throw Error(code::already_exists, "the id " + id + " names a " + r.cls + " whose " + it.key() + " is " + kept[it.key()].dump() + ", not " + it.value().dump() +
                                            ": an object is never kept again under another's id");
  }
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
  k.derivation_id = derivation_id_of(db_, id);
  k.output = o->output;
  k.home = o->home.value_or("");
  k.import_source = o->import_source ? Json::parse(*o->import_source) : Json(nullptr);
  k.state = kept_as_recipe(db_, id) ? StoredState::recipe : StoredState::written;
  if (o->operator_id) k.node = kept_node(db_, id);
  if (k.cls == "manifold") {
    k.betti = homology(id);
    k.type = type_json(orm::manifold_key(db_, id));
    for (const auto& c : orm::cells_key(db_, id))   // the counts as the record gives them: n0..n3, the primal cells
      if (!c.dual) k.type["n" + std::to_string(c.degree)] = c.n;
  }
  else if (k.cls == "field") k.type = type_json(orm::field_key(db_, id));
  else if (k.cls == "selection") k.type = type_json(orm::selection_key(db_, id));
  else if (k.cls == "operator") k.type = type_json(orm::operator_key(db_, id));
  for (const auto& f : orm::factor_key(db_, id)) k.factors.push_back(type_json(std::optional<orm::Factor>(f)));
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
  for (const auto& in : orm::input_of(db_, object_id)) out.push_back(in.object_id);
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

std::vector<std::string> ObjectStore::operators_taking(const std::string& manifold_id) const {
  std::vector<std::string> out;
  for (const auto& x : orm::operator_in(db_, std::optional<std::string>(manifold_id))) out.push_back(x.object_id);
  for (const auto& x : orm::operator_in(db_, std::optional<std::string>()))   // any manifold: an input stated with no manifold (a library
    if (x.in_degree || x.in_value_structure) out.push_back(x.object_id);       // declaration with nothing bound states none)
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

std::vector<std::string> ObjectStore::users_of(const std::string& object_id) const {
  std::set<std::string> out;
  const auto add = [&](const char* sql, std::size_t binds) {
    const std::vector<Value> params(binds, Value(object_id));
    for (const auto& r : db_.all(sql, params)) out.insert(text(r, "id"));
  };
  add("SELECT object_id AS id FROM input WHERE input_id = ?", 1);
  add("SELECT object_id AS id FROM factor WHERE manifold_id = ? AND object_id <> ?", 2);
  add("SELECT object_id AS id FROM field WHERE values_in = ? OR coordinate_system = ? OR connection_from = ?", 3);
  add("SELECT object_id AS id FROM selection WHERE lookup = ?", 1);
  add("SELECT object_id AS id FROM operator WHERE (in_manifold_id = ? OR out_manifold_id = ?) AND object_id <> ?", 3);
  add("SELECT id FROM object WHERE operator_id = ? AND id <> ?", 2);
  out.erase(object_id);
  return {out.begin(), out.end()};
}

std::vector<std::string> ObjectStore::remove(const std::string& id) {
  if (!writable_) throw Error(code::invalid_argument, "the object store is open read only");
  const auto kept = object(id);
  if (!kept) throw Error(code::not_found, "no object " + id + " in the store");
  if (const auto users = users_of(id); !users.empty()) {
    std::string list;
    for (const auto& u : users) list += (list.empty() ? "" : ", ") + u;
    throw Error(code::invalid_argument, "object " + id + " is used by " + list + ": delete those first (nothing was deleted)");
  }
  std::vector<std::string> paths;
  if (kept->home.empty() && kept->state == StoredState::written)   // a recipe holds no array file
    for (const auto& a : kept->arrays)
      if (a.contains("path") && a["path"].is_string() && a["path"].get<std::string>().rfind("memory:", 0) != 0) paths.push_back(a["path"].get<std::string>());
  db_.execute("BEGIN IMMEDIATE");
  try {
    db_.execute("DELETE FROM from_56_name WHERE row_id IN (SELECT row_id FROM from_56 WHERE object_id = ?)", {id});
    db_.execute("DELETE FROM from_56 WHERE object_id = ?", {id});
    db_.execute("DELETE FROM ref WHERE object_id = ?", {id});
    db_.execute("DELETE FROM input WHERE object_id = ?", {id});
    db_.execute("DELETE FROM array WHERE object_id = ?", {id});
    db_.execute("DELETE FROM factor WHERE object_id = ?", {id});
    db_.execute("DELETE FROM point_label WHERE manifold_id = ?", {id});
    db_.execute("DELETE FROM grid WHERE manifold_id = ?", {id});
    db_.execute("DELETE FROM homology WHERE manifold_id = ?", {id});
    db_.execute("DELETE FROM recipe WHERE object_id = ?", {id});
    db_.execute("DELETE FROM made_by_node WHERE object_id = ?", {id});
    for (const char* table : {"field", "selection", "operator"}) db_.execute(std::string("DELETE FROM ") + table + " WHERE object_id = ?", {id});
    db_.execute("DELETE FROM cells WHERE manifold_id = ?", {id});
    db_.execute("DELETE FROM manifold WHERE object_id = ?", {id});
    db_.execute("DELETE FROM object WHERE id = ?", {id});
    db_.execute("COMMIT");
  } catch (...) {
    db_.execute("ROLLBACK");
    throw;
  }
  return paths;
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

std::vector<std::pair<std::string, std::string>> ObjectStore::named_only_here(const std::string& subject_id, const std::string& cls) const {
  std::vector<std::pair<std::string, std::string>> out;
  std::set<std::string> seen;
  for (const auto& r : db_.all("SELECT r.name, r.object_id FROM ref r JOIN object o ON o.id = r.object_id "
                               "LEFT JOIN from_56_name n ON n.subject_id = r.subject_id AND n.acquisition_id = r.acquisition_id AND n.name = r.name "
                               "WHERE r.subject_id = ? AND o.class = ? AND n.name IS NULL ORDER BY r.name",
                               {Value(subject_id), Value(cls)}))
    if (seen.insert(text(r, "object_id")).second) out.emplace_back(text(r, "name"), text(r, "object_id"));
  return out;
}

void ObjectStore::add_subject(const std::string& id, const std::string& name, const std::string& kind) {
  db_.execute("INSERT INTO subject (id, name, kind) VALUES (?, ?, ?)", {id, name, kind});
}

void ObjectStore::add_acquisition(const std::string& id, const std::string& subject_id, const std::string& label, const Json& entities) {
  db_.execute("INSERT INTO acquisition (id, subject_id, label, entities) VALUES (?, ?, ?, ?)", {id, subject_id, label, canonical_json(entities)});
}

}  // namespace nxr::io
