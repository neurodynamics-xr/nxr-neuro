// nxr-io — THE CLASSES, step 1: Dataset, Subject, Manifold, Field, Selection, Operator over stored data, READ ONLY, no arrays.
//
//   auto d = nxr::io::classes::Dataset::open("/data/cohort");       // a catalogue of subject packages, or a one-database dataset; nothing locked, nothing written
//   auto s = d->subject("sub-01");                                    // the one instance of that subject
//   auto m = s->manifold("cortex");                                   // by name or id: the same instance every time it is asked for while it is held
//   m->property("n_vertices"); m->relation("derived_from");           // a property is a column of its row; a relation holds the instance the row names
//   auto made = m->made_by();                                          // {operation "product", of: [its factors]} for a manifold made by a product, else nothing
//
// Terms: a class defines properties (data an instance holds) and methods (functions on that data); an instance is one stored thing. The property and relation lists
// are GENERATED from the schema (class_schema.h, tools/gen_class_schema.py): every column is a property, every foreign key a relation. A relation to a table with no
// class of its own (an acquisition, a dictionary, a coordinate system) holds that row as JSON.
//
// ONE INSTANCE PER ID: a subject keeps its manifolds, fields, selections and operators by id (a dataset its subjects), so asking twice while the first is held gives the
// same instance (the Python binding then gives the same object: `a is b`). The map holds them weakly: an instance holds its subject (and a subject its dataset), never
// the reverse, so nothing is kept alive by a cycle. An instance is kept by the subject whose package holds its row (a row another package anchors there included).
//
// The product is an OPERATION, not a kind of manifold: a manifold made by a product records how it was made (`made_by`) and has no kind of its own (`kind` is null).
// `product(factors)` finds the stored manifold made by the product of the stored factors, in order, or MAKES one (a runtime manifold); `factor(m)` gives back the factors.
//
// AN OBJECT IS MADE FROM ITS PROPERTIES; reading from file is one way to supply them. A Manifold and a Field hold their properties (what a stored row has: kind, counts,
// rank, a line's origin, spacing and unit, a surface's measure and bounding box, `made_by`; a field's manifold, value type, components, data type) and the arrays the
// object needs: io's reader (Subject::manifold, Subject::field) is one constructor, properties from the rows and arrays read lazily by whoever needs them, as before;
// the RUNTIME constructors (Manifold::line, Manifold::surface, product, Field::made) take the properties, and a made surface its mesh, a made field its values, in memory.
// THE ARRAYS, ONE WAY: an object holds an ARRAY SOURCE per array it has (a surface's `positions` and `faces`, a field's `values`) and every consumer reads through
// `array(name)`, whatever made the object. Two kinds behind the one interface (ArraySource: shape, dtype, reads of a region): a STORE source (the array's key in
// the subject's Zarr tree, opened lazily on the first read and read by region through io: nothing is read when the object is made) and a MEMORY source (a buffer
// the object holds: moved in from C++, or a NumPy array wrapped without a copy, in its own dtype). Storing a made object writes its memory sources to the store
// and switches them to store sources (same id).
// A made object has a new UUIDv7 id, no row and `stored()` false; everything that works from properties (the grid's structure, a manifold's filterbank) works on it
// unchanged. Storing is optional: the session's `store` writes it under its id and its subject ADOPTS it (Subject::adopt): the same instance, `stored()` true.
//
// This header includes neither the database nor the record API: bindings include it (cmake/check_records_layering.cmake).
#pragma once
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "nxr/io/classes/class_schema.h"
#include "nxr/io/json_text.h"

namespace nxr::io::classes {

class Dataset;
class Subject;
class Manifold;
class Field;
class Selection;
class Operator;

// What a relation holds: nothing (the column is null), an instance of one of the classes, or the row of a table with no class (JSON, keys the column names).
// A row the package does not hold is `{"table", "id", "missing": true}`.
using Related = std::variant<std::monostate, std::shared_ptr<Dataset>, std::shared_ptr<Subject>, std::shared_ptr<Manifold>, std::shared_ptr<Field>,
                             std::shared_ptr<Selection>, std::shared_ptr<Operator>, Json>;

// How a manifold or a selection was made: `operation` ("product") and the instances it was made of, in order. A selection's factor may be a LEVEL of a stored grid:
// `levels` has one entry a factor (the level's identity), null for a factor taken as it is.
template <class T>
struct MadeBy {
  std::string operation;
  std::vector<std::shared_ptr<T>> of;
  std::vector<std::optional<std::int64_t>> levels;
};

// AN ARRAY SOURCE: one array's shape, dtype (as the store names it: float32, float64, int32, ...) and reads of a region [start, stop) per axis, as raw
// little-endian bytes in C order. `data()` is a memory source's buffer (read in place, no copy), nullptr for a store source.
class ArraySource {
 public:
  virtual ~ArraySource() = default;
  virtual std::vector<std::int64_t> shape() const = 0;
  virtual std::string dtype() const = 0;
  virtual std::vector<std::uint8_t> read(const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) const = 0;
  std::vector<std::uint8_t> read() const;   // the whole array
  virtual const void* data() const { return nullptr; }
  virtual bool in_memory() const = 0;
  std::int64_t size() const;                // its count of values
};
// A MEMORY SOURCE over `data` (C order, `dtype`), kept alive by `owner` (a NumPy array's reference, a moved buffer): no copy.
std::shared_ptr<const ArraySource> memory_source(std::shared_ptr<const void> owner, const void* data, std::string dtype, std::vector<std::int64_t> shape);
// A memory source owning `buffer` (moved in): float, double, int32 or int64 values.
template <class T>
std::shared_ptr<const ArraySource> memory_source(std::vector<T> buffer, std::vector<std::int64_t> shape);

// What every instance has: its class, its row, its properties and relations by name.
class Instance {
 public:
  virtual ~Instance() = default;
  Class class_of() const { return class_; }
  std::string id() const;
  std::string name() const;
  // The row as stored, keyed by column name (a `*_json` column parsed).
  const Json& row() const { return row_; }
  // A property by name: the generated ones (schema::properties) and the class's own (`own_property_names`). Error(not_found) for a name the class lacks.
  Json property(const std::string& name) const;
  // Every property, by name, the generated ones in the table's column order, then the class's own.
  Json properties() const;
  // A relation by name (schema::relations). Error(not_found) for a name the class lacks.
  virtual Related relation(const std::string& name) const = 0;
  // The names of the class's own properties (beyond its table's columns).
  static const std::vector<std::string>& own_property_names(Class c);
  // Stored in its subject (every instance read from a subject is); false for one MADE in memory (a session's), until its subject adopts it.
  bool stored() const { return stored_; }

 protected:
  friend class Subject;
  bool stored_ = true;
  Instance(Class c, Json row) : class_(c), row_(std::move(row)) {}
  // the class's own properties, by name (the base: none)
  virtual std::optional<Json> own_property(const std::string&) const { return std::nullopt; }
  std::optional<std::string> column_text(const std::string& relation_name) const;   // the id a relation's column holds

 private:
  Class class_;
  Json row_;
};

class Dataset : public Instance, public std::enable_shared_from_this<Dataset> {
 public:
  // Open read-only: a catalogue of subject packages (catalogue.sqlite) or a one-database dataset (dataset.sqlite). No lock is taken, nothing is recovered or written.
  static std::shared_ptr<Dataset> open(const std::filesystem::path& folder);
  ~Dataset() override;
  const std::filesystem::path& folder() const;
  // The dataset's subjects (and its template, which is a subject), by name: the catalogue's members that are registered (or stale), or a one-database dataset's
  // complete subject rows.
  std::vector<std::shared_ptr<Subject>> subjects() const;
  // One subject by name or id: Error(not_found) when there is none.
  std::shared_ptr<Subject> subject(const std::string& name_or_id) const;
  Related relation(const std::string& name) const override;

 private:
  friend class Subject;
  struct Impl;
  explicit Dataset(Json row);
  std::unique_ptr<Impl> impl_;
};

class Subject : public Instance, public std::enable_shared_from_this<Subject> {
 public:
  ~Subject() override;
  // The dataset it was opened through.
  std::shared_ptr<Dataset> dataset_instance() const;
  // One stored thing of this subject by name or id: the same instance every time (while held). Error(not_found) when there is none; Error(ambiguous) when a name
  // matches several.
  std::shared_ptr<Manifold> manifold(const std::string& name_or_id) const;
  std::shared_ptr<Field> field(const std::string& name_or_id) const;
  std::shared_ptr<Selection> selection(const std::string& name_or_id) const;
  std::shared_ptr<Operator> operator_(const std::string& name_or_id) const;
  // Every complete one of the subject's own, by name.
  std::vector<std::shared_ptr<Manifold>> manifolds() const;
  std::vector<std::shared_ptr<Field>> fields() const;
  std::vector<std::shared_ptr<Selection>> selections() const;
  std::vector<std::shared_ptr<Operator>> operators() const;
  Related relation(const std::string& name) const override;

  // ADOPT a made instance once its row is stored under its id (a session's `store`): it becomes the subject's instance for that id (later reads return it),
  // its row is the stored one, `stored()` true. Refused (Error): an instance of another subject or already stored (invalid_argument), no stored row with its
  // id (not_found), another instance of that id held (ambiguous). Selections in this step.
  void adopt(const std::shared_ptr<Selection>& made) const;
  // The same for a made manifold (a made product's factors adopted first: they are stored first) and a made field (its manifold stored first).
  void adopt(const std::shared_ptr<Manifold>& made) const;
  void adopt(const std::shared_ptr<Field>& made) const;

  // The row of `table` with this id in the subject's database, as a relation holds it (an instance for the six classes); used by the instances' relations.
  Related resolve(const std::string& table, const std::string& id) const;

  // the library's: what the subject holds (its database, its instances), defined in classes.cpp
  struct Impl;
  Impl& impl() const { return *impl_; }

 private:
  friend class Dataset;
  Subject(Json row, std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// What the four classes of a subject's stored things share: the subject that holds them, and relations resolved through it. A made object's subject is the one its
// stored inputs lie in (a made field on a stored surface: the surface's subject), else null until it is stored.
class Node : public Instance {
 public:
  std::shared_ptr<Subject> holder() const { return subject_; }
  Related relation(const std::string& name) const override;
  // The names of the arrays it has (a surface: positions, faces; a graph or curve: positions, edges; a stored dense field: values; a made field: values).
  std::vector<std::string> array_names() const;
  // THE ONE WAY TO ITS ARRAYS: the source of array `name` (memory for a made object, the store for a stored one; nothing is read here).
  // Error(not_found) for an array it does not have.
  std::shared_ptr<const ArraySource> array(const std::string& name) const;

 protected:
  friend class Subject;
  // the store key of a stored object's array (empty: it has none); a made object's sources are in `sources_`
  virtual std::string array_key(const std::string& name) const { (void)name; return {}; }
  virtual std::vector<std::string> stored_array_names() const { return {}; }
  mutable std::map<std::string, std::shared_ptr<const ArraySource>> sources_;
  Node(Class c, Json row, std::shared_ptr<Subject> subject) : Instance(c, std::move(row)), subject_(std::move(subject)) {}
  std::shared_ptr<Subject> subject_;
};

class Manifold : public Node, public std::enable_shared_from_this<Manifold> {
 public:
  Manifold(Json row, Json own, std::shared_ptr<Subject> subject) : Node(Class::manifold, std::move(row), std::move(subject)), own_(std::move(own)) {}
  // RUNTIME CONSTRUCTORS (no row; `stored()` false; a new UUIDv7 id). Error(invalid_argument) with the reason for properties that make no manifold.
  // A closed-form LINE: `count` points `spacing` apart from `origin`, in `unit`, along `dimension` (time, frequency, ...).
  static std::shared_ptr<Manifold> line(std::int64_t count, double spacing, const std::string& unit = "", double origin = 0, const std::string& name = "line",
                                        const std::string& dimension = "time");
  // A SURFACE from its mesh: positions [n x 3] (float32 or float64) and faces [m x 3] (int32 or int64, 0-based), held as memory sources; its measure (area)
  // and bounding box are computed here, as io records them when a surface is added.
  static std::shared_ptr<Manifold> surface(std::shared_ptr<const ArraySource> positions, std::shared_ptr<const ArraySource> faces, const std::string& name = "surface");
  // The kind the store gives (surface, points, line, ...); nothing for a manifold made by a product (the product is how it was made, not a kind).
  std::optional<std::string> kind() const;
  // How it was made: a product of its factors (read from the geometry's factor dimensions), else nothing.
  std::optional<MadeBy<Manifold>> made_by() const;
  // The count of its cells of a rank (0 vertices, 1 edges, 2 faces, 3 volumes) as stored; nothing when the store does not record it.
  std::optional<std::int64_t> cells(int rank) const;

 protected:
  std::optional<Json> own_property(const std::string& name) const override;

 private:
  friend class Subject;
  friend std::shared_ptr<Manifold> product(const std::vector<std::shared_ptr<Manifold>>& factors);
  Json own_;   // the topology's and geometry's properties, read when the instance is made
  std::vector<std::shared_ptr<Manifold>> factors_;  // a made product's factors, in order
  std::string array_key(const std::string& name) const override;
  std::vector<std::string> stored_array_names() const override;
};

class Field : public Node, public std::enable_shared_from_this<Field> {
 public:
  Field(Json row, std::shared_ptr<Subject> subject) : Node(Class::field, std::move(row), std::move(subject)) {}
  // A RUNTIME FIELD on any manifold (made or stored) from its values (a memory source, in its own dtype): shape [n] or [n x components ...], n the manifold's
  // vertices (a product's: its points, the first factor fastest). Its subject is the manifold's. Error(invalid_argument) when the values do not fit the manifold.
  static std::shared_ptr<Field> made(std::shared_ptr<Manifold> on, std::shared_ptr<const ArraySource> values, const std::string& name = "field",
                                     const std::string& value_type = "scalar", const std::string& unit = "");
  // The manifold it lies on: a made field's own, else the stored row's.
  Related relation(const std::string& name) const override;

 private:
  friend class Subject;
  std::shared_ptr<Manifold> on_;                    // a made field's manifold
  std::string array_key(const std::string& name) const override;
  std::vector<std::string> stored_array_names() const override;
};

class Selection : public Node {
 public:
  Selection(Json row, Json factors, std::shared_ptr<Subject> subject)
      : Node(Class::selection, std::move(row), std::move(subject)), factors_(std::move(factors)) {}
  // How it was made: a product of its factors (the selection_factor rows, with their levels), else nothing.
  std::optional<MadeBy<Selection>> made_by() const;
  // A selection MADE in memory (not stored): its row as it will be stored ({id, name, type, manifold_id, ...}); `stored()` false until `Subject::adopt`.
  static std::shared_ptr<Selection> made(Json row, std::shared_ptr<Subject> subject);

 protected:
  // "values": its stored per-element array (codes of a partition, indices of a set), from its row's array_path
  std::string array_key(const std::string& name) const override;
  std::vector<std::string> stored_array_names() const override;

 private:
  friend class Subject;
  Json factors_;   // [{selection, level}] in order; empty: not a product
};

class Operator : public Node {
 public:
  Operator(Json row, std::shared_ptr<Subject> subject) : Node(Class::operator_, std::move(row), std::move(subject)) {}
};

// THE PRODUCT, an operation: the stored manifold of the factors' subject made by the product of the stored factors, in this order; when none is stored, or a factor
// is made, a RUNTIME product (made_by its factors; no row; its count of points the product of theirs). Refused: fewer than two factors, stored factors of different
// subjects, a factor itself made by a product (invalid_argument), several stored products of them (ambiguous). For selections: the stored one only (not_found).
std::shared_ptr<Manifold> product(const std::vector<std::shared_ptr<Manifold>>& factors);
std::shared_ptr<Selection> product(const std::vector<std::shared_ptr<Selection>>& factors);
// Its inverse: the factors of a manifold (selection) made by a product, in order. Refused (invalid_argument) for one not made by a product.
std::vector<std::shared_ptr<Manifold>> factor(const std::shared_ptr<Manifold>& made);
std::vector<std::shared_ptr<Selection>> factor(const std::shared_ptr<Selection>& made);

}  // namespace nxr::io::classes
