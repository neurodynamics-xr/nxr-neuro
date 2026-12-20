#pragma once
// THE OBJECT STORE (io/schema/store.sql, format 103): immutable objects of four classes, identified by how they were made (nxr/io/identity.h),
// named by refs, typed by rows, their arrays described by rows and held as files. `keep` writes an object whole in one transaction (how
// it was made or its source, its type rows, its arrays' rows) and is idempotent: an object already kept is found, not written again, so two
// writers keeping one recipe make one object. A lookup reads only the rows it needs, through an index.
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "nxr/io/database.h"
#include "nxr/io/identity.h"
#include "nxr/io/json_text.h"
#include "nxr/io/store_option.h"

namespace nxr::io {

const char* store_sql();   // the embedded schema
constexpr int kStoreFormat = 103;

// how an object was made: an operator applied to inputs by slot, with parameters, by a version of its code
struct Derivation {
  std::string operator_id;
  Inputs inputs;
  Json parameters = Json::object();
  std::string code_version;
  std::string id() const { return derivation_id(operator_id, inputs, parameters, code_version); }
};

// an imported object's source; its id is import_id of these
struct ImportSource {
  std::string path;
  std::uint64_t size = 0;
  std::int64_t mtime_ns = 0;
  std::string importer;
  std::string importer_version;
  Json made_as;   // what the importer was told of how it was made (a schema-56 statistic's row), kept in import_source; not part of the id
  // AN OBJECT CONVERTED FROM A SCHEMA-56 ROW KEEPS THAT ROW'S ID (kept in import_source as `row_id`), so every id held outside the store (a session's
  // made object stored under its id, a client's cache, a record elsewhere) still names it; so does an object made in memory from given values (the id
  // it was made with: its values are never hashed); every other import is identified by the hash of its source
  std::string row_id;
  std::string id() const { return row_id.empty() ? import_id(path, size, mtime_ns, importer, importer_version) : row_id; }
};

// an object to keep: made (derivation + output) or imported (source), its class, and its type rows by the store's column names (each row
// without object_id; the arrays' rows with part, layout, dtype, shape, ...)
struct ObjectRecord {
  std::string cls;                         // manifold, field, selection, operator
  std::optional<Derivation> derivation;
  std::string output;                      // the derivation's output slot (made objects)
  std::string node;                        // made by a pipeline: the registered node that ran its operation (the `made_by_node` table); outside the id; empty: none
  std::optional<ImportSource> source;
  std::string home;                        // empty: this package holds its arrays; else the package (subject id) that does
  Json type = Json::object();              // the class's type row: manifold, field, selection or operator (an operator's: its two ends too,
                                           // in_/out_ manifold_id, degree, dual, value_structure; a manifold's: its cell counts n0..n3, which
                                           // the store keeps as its rank and its cells rows)
  std::vector<Json> factors;               // fields and selections: position, manifold_id, degree, dual
  std::vector<Json> arrays;                // part, layout, dtype, shape, chunks, codecs, fill_value, nnz, path
  std::vector<Json> labels;                // manifolds: point, code, name, colour (a lookup table's or a bank's named points)
  Json grid;                               // manifolds: kind, depth, parameters (its grid's rule), or null
  std::vector<std::int64_t> betti;         // manifolds: the Betti numbers by rank (one a rank, 0 .. its rank), found by the writer from the boundary maps it holds
                                           // (compute's homology); empty: not computed, no rows. io never computes them (it never links compute).
  std::string id() const;                  // made_id(derivation, output) or the source's id
};

// a ref's scope: the dataset (both empty), a subject, or an acquisition of one
struct RefScope {
  std::string subject_id;
  std::string acquisition_id;
};

// an object's own row and its rows of types, read back
struct KeptObject {
  std::string id, cls;
  std::optional<std::string> derivation_id, output;   // derivation_id: the hash of how it was made (operator, inputs, parameters, code)
  Json import_source;                      // null for a made object
  std::string home;                        // empty: this package
  Json type;                               // the class's type row (a manifold's: its rank and its primal cell counts n0..n3)
  std::vector<Json> factors, arrays, labels;
  Json grid;   // a manifold's grid row, or null
  std::vector<std::int64_t> betti;   // a manifold's Betti numbers by rank; empty when not computed
  StoredState state = StoredState::written;   // recipe: its rows and derivation only, no arrays (the `recipe` table)
  std::string node;                        // the registered node that made it (the `made_by_node` table); empty: not recorded
};

// WHAT A KEPT OBJECT'S ARRAYS HOLD, in bytes, from its array rows (shape and data type), no array read: what a recipe would make (an unknown data type: 1 byte an element)
std::int64_t kept_bytes(const KeptObject& kept);

// A RECIPE BY NAME OR ID in a package's object store (`store_file`), in the subject's scope, of class `cls` (empty: any): what it is and how it is made again
// (class, the node that made it, the operation, its code, inputs, parameters, the output, the bytes it would make); nullopt when the store is absent or
// the name is no recipe there. Rows only: one name lookup and the object's rows.
std::optional<std::string> recipe_named(const std::filesystem::path& store_file, const std::string& subject_id, const std::string& name_or_id, const std::string& cls = "");

// the operations library shipped with nxr-neuro (io/schema/operations.csv): every operation as a general operator object, and its version
// THE OPERATIONS LIBRARY: the code's declarations (abstract: no object id), one JSON a row {library_id, name, signature, form, family, toolbox,
// linearity, maths, cell_form, spectral_form, tags}
struct OperationsLibrary {
  std::string version;
  std::vector<Json> operations;
};
const OperationsLibrary& operations_library();
// THE OPERATOR OBJECT of a declaration with nothing bound (what a derivation by that operation names); a store keeps it only when an object it keeps
// was made by it. Error(not_found) for an id the library lacks.
ObjectRecord library_operator(const std::string& library_id);

// a manifold's Betti numbers by rank from a store's rows (ObjectStore::homology without the store); empty when none were kept, or the store has no homology table yet
std::vector<std::int64_t> kept_homology(const Database& db, const std::string& manifold_id);

// whether an object of a store is kept as a recipe (its row in the `recipe` table); false in a store made before the table
bool kept_as_recipe(const Database& db, const std::string& object_id);

// the registered node that made an object (its row in the `made_by_node` table); empty when none is recorded, or the store has no such table yet
std::string kept_node(const Database& db, const std::string& object_id);

// the hash of how a made object was made, from its row and its inputs (nullopt: imported, or no such object)
std::optional<std::string> derivation_id_of(const Database& db, const std::string& object_id);
// HOW A MADE OBJECT WAS MADE: its derivation (operator, inputs by slot, parameters, code), from its row and its inputs, read through their keys (nullopt: imported,
// or no such object). What a recipe is run from.
std::optional<Derivation> derivation_of(const Database& db, const std::string& object_id);

class ObjectStore {
 public:
  static ObjectStore create(const std::filesystem::path& file);   // a new store (refuses an existing file)
  static ObjectStore open(const std::filesystem::path& file, bool read_only = false);   // refuses another format with the reason
  // A STORE IN MEMORY: no file; where a process keeps the rows of the objects it makes (the classes' made objects), so that a made object answers
  // its attributes through the same rows and functions as a stored one
  static ObjectStore memory();

  // keep an object whole; returns its id; an object already kept is returned as it is (nothing written). One id, one object: a record of another class
  // or with another type row under a kept id (a given id reused for another object) is refused (already_exists), never answered with the first one's rows
  std::string keep(const ObjectRecord& record);
  // KEEP AN OBJECT IN A STORED STATE: `written` as keep(record); `recipe`: its rows and derivation, its array rows describing the arrays it would have, no
  // array written (an unwritten input of a written object). Keeping WRITTEN an object kept as a recipe fills it in place (same id): its array rows take the
  // record's (where the arrays now are) and it is a recipe no more. Keeping a recipe of an object written is nothing.
  std::string keep(const ObjectRecord& record, StoredState state);
  // an object's stored state (nullopt: not kept); a store made before the `recipe` table holds written objects only
  std::optional<StoredState> stored_state(const std::string& id) const;
  // the object a derivation made at `output`, if kept (reuse), in either stored state: a caller that reuses it asks stored_state (a recipe is never a hit)
  std::optional<std::string> find(const std::string& derivation_id, const std::string& output) const;
  std::optional<KeptObject> object(const std::string& id) const;
  // the objects made from `object_id` (one of their derivation's inputs)
  std::vector<std::string> made_from(const std::string& object_id) const;
  // KEEP A MANIFOLD'S BETTI NUMBERS (one per rank 0 .. its rank) when it was kept without them: a manifold already stored, on request, never at open.
  // Idempotent: rows already there that agree are left; rows that disagree are an error (a manifold's homology does not change).
  void keep_homology(const std::string& manifold_id, const std::vector<std::int64_t>& betti);
  // the Betti numbers kept for a manifold by rank; empty when none were (a store made before the table, a manifold not asked)
  std::vector<std::int64_t> homology(const std::string& manifold_id) const;
  // the operators whose input is on `manifold_id` (or on any manifold)
  std::vector<std::string> operators_taking(const std::string& manifold_id) const;

  // THE OBJECTS THAT USE `object_id` (each once): the ones made from it (an input of their derivation), the fields and selections lying on it, the fields reading
  // its points or taking it as their coordinate system or connection, the selections reading it as their lookup, the operators between it and another manifold,
  // and the objects it is the operator of. The rows are read through their indexes; no array is read.
  std::vector<std::string> users_of(const std::string& object_id) const;
  // DELETE ONE OBJECT's rows: its names, its derivation's inputs, its type, its cells, factors, arrays, labels, grid and Betti rows, and the object itself, in one
  // transaction. Returns the store-relative paths of the arrays it held in this package (those of an object another package holds are not). Refused, with the
  // reason and nothing deleted, while another object uses it (users_of): the caller deletes those first. The operator object it was made by is a shared record
  // of the operation (a library operator, every object made by it) and stays.
  std::vector<std::string> remove(const std::string& object_id);

  // names
  void set_ref(const RefScope& scope, const std::string& name, const std::string& object_id);
  void remove_ref(const RefScope& scope, const std::string& name);
  std::optional<std::string> resolve(const RefScope& scope, const std::string& name) const;
  std::vector<std::string> names_of(const std::string& object_id) const;
  // the objects of a class named in a subject's scope (any acquisition) that the store alone holds: the refs no schema-56 row gave (from_56_name), each
  // object once, as (its first name, its id). One read through the ref's (subject, ...) key.
  std::vector<std::pair<std::string, std::string>> named_only_here(const std::string& subject_id, const std::string& cls) const;

  // the scope's rows
  void add_subject(const std::string& id, const std::string& name, const std::string& kind = "subject");
  void add_acquisition(const std::string& id, const std::string& subject_id, const std::string& label, const Json& entities = Json::object());

  Database& database() { return db_; }
  const Database& database() const { return db_; }
  // a writer holds the store in WAL (readers never wait on it) and leaves it in a plain journal, so a read-only reader can open it with no -shm file
  void close();
  ~ObjectStore();
  ObjectStore(ObjectStore&& other) noexcept : db_(std::move(other.db_)), writable_(other.writable_) { other.writable_ = false; }

 private:
  ObjectStore(Database db, bool writable) : db_(std::move(db)), writable_(writable) {}
  void write(const ObjectRecord& r, const std::string& id);   // an object's rows, inside the caller's transaction
  void write_homology(const std::string& id, const std::vector<std::int64_t>& betti);   // a manifold's Betti rows, inside the caller's transaction
  Database db_;
  bool writable_ = false;
};

}  // namespace nxr::io
