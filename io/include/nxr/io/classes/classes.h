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
// `product(factors)` finds the stored manifold (or selection) made by the product of the factors, in order; `factor(m)` gives back the factors. Making a new product
// is not in this step: a product not stored is refused.
//
// This header includes neither the database nor the record API: bindings include it (cmake/check_records_layering.cmake).
#pragma once
#include <cstdint>
#include <filesystem>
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

// What the four classes of a subject's stored things share: the subject that holds them, and relations resolved through it.
class Node : public Instance {
 public:
  std::shared_ptr<Subject> holder() const { return subject_; }
  Related relation(const std::string& name) const override;

 protected:
  Node(Class c, Json row, std::shared_ptr<Subject> subject) : Instance(c, std::move(row)), subject_(std::move(subject)) {}
  std::shared_ptr<Subject> subject_;
};

class Manifold : public Node {
 public:
  Manifold(Json row, Json own, std::shared_ptr<Subject> subject) : Node(Class::manifold, std::move(row), std::move(subject)), own_(std::move(own)) {}
  // The kind the store gives (surface, points, line, ...); nothing for a manifold made by a product (the product is how it was made, not a kind).
  std::optional<std::string> kind() const;
  // How it was made: a product of its factors (read from the geometry's factor dimensions), else nothing.
  std::optional<MadeBy<Manifold>> made_by() const;
  // The count of its cells of a rank (0 vertices, 1 edges, 2 faces, 3 volumes) as stored; nothing when the store does not record it.
  std::optional<std::int64_t> cells(int rank) const;

 protected:
  std::optional<Json> own_property(const std::string& name) const override;

 private:
  Json own_;   // the topology's and geometry's properties, read when the instance is made
};

class Field : public Node {
 public:
  Field(Json row, std::shared_ptr<Subject> subject) : Node(Class::field, std::move(row), std::move(subject)) {}
};

class Selection : public Node {
 public:
  Selection(Json row, Json factors, std::shared_ptr<Subject> subject)
      : Node(Class::selection, std::move(row), std::move(subject)), factors_(std::move(factors)) {}
  // How it was made: a product of its factors (the selection_factor rows, with their levels), else nothing.
  std::optional<MadeBy<Selection>> made_by() const;
  // A selection MADE in memory (not stored): its row as it will be stored ({id, name, type, manifold_id, ...}); `stored()` false until `Subject::adopt`.
  static std::shared_ptr<Selection> made(Json row, std::shared_ptr<Subject> subject);

 private:
  friend class Subject;
  Json factors_;   // [{selection, level}] in order; empty: not a product
};

class Operator : public Node {
 public:
  Operator(Json row, std::shared_ptr<Subject> subject) : Node(Class::operator_, std::move(row), std::move(subject)) {}
};

// THE PRODUCT, an operation: the stored manifold (selection) of the factors' subject made by the product of the factors, in this order. Refused: fewer than two
// factors, factors of different subjects (invalid_argument), no stored product of them (not_found: making one is a later step), several (ambiguous).
std::shared_ptr<Manifold> product(const std::vector<std::shared_ptr<Manifold>>& factors);
std::shared_ptr<Selection> product(const std::vector<std::shared_ptr<Selection>>& factors);
// Its inverse: the factors of a manifold (selection) made by a product, in order. Refused (invalid_argument) for one not made by a product.
std::vector<std::shared_ptr<Manifold>> factor(const std::shared_ptr<Manifold>& made);
std::vector<std::shared_ptr<Selection>> factor(const std::shared_ptr<Selection>& made);

}  // namespace nxr::io::classes
