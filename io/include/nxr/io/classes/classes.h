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
// `array(name)`, whatever made the object. Three kinds behind the one interface (ArraySource: shape, dtype, reads of a region): a STORE source (the array's key in
// the subject's Zarr tree, opened lazily on the first read and read by region through io: nothing is read when the object is made) and a MEMORY source (a buffer
// the object holds: moved in from C++, or a NumPy array wrapped without a copy, in its own dtype) and a DEVICE source (THE GPU SOURCE: a buffer an executor
// holds on a device, read to RAM by region only when asked: `device_source`). Storing a made object copies its device sources down once, writes its
// arrays to the store and switches them to store sources (same id).
// A made object has a new UUIDv7 id (or the one its constructor is given: a session's operation names its made objects' ids when it is proposed), no row and `stored()` false; everything that works from properties (the grid's structure, a manifold's filterbank) works on it
// unchanged. Storing is optional: the session's `store` writes it under its id and its subject ADOPTS it (Subject::adopt): the same instance, `stored()` true.
//
// THE OTHER CLASSES MADE THE SAME WAY (2026-12-12): a made SELECTION (`Selection::cells`, `labelling`, `spans`: its manifold and its one array, the cells, the
// codes a cell or the spans, with the codes' names), a made OPERATOR between two manifolds (`Operator::made`: a dense matrix or a CSR one, its two ends' cells
// and value types), a made LABELLING (`Field::labelling`: an integer field into its lookup table) and a made POINTS manifold (`Manifold::points`).
// MEASUREMENTS of a selection's parts are FIELDS on those parts (a labelling's lookup table, a tiling's tiles), read by `Subject::measurements`; they are
// written by `add measurements`. The session stores each under its id and the subject
// adopts it. Maths on them (the selection algebra, an operator's `linear()` and its application) lives where io and compute meet: nxr/session/selections.h,
// nxr/pipelines/face.h.
// THE STORED EIGENMODES AS ONE OBJECT (`Manifold::eigenmodes()` → `Eigenmodes`): the eigenvectors operator, the eigenvalues field, the kinds labelling, the
// eigenvalue line, the intrinsic triangulation and the surface solved on, with the solve's properties from the rows (nothing read); its synthesis and analysis
// are made operators whose `linear()` is compute's mode form (nxr/pipelines/face.h).
// A RECORDING's rate, samples and channels are its Field's properties (`rate`, `n_samples`, `n_channels`; `time_line()`, `channels()`), from the rows of the
// manifold it lies on: no sample is read. A stored complex field's values read as complex (its stored parts, viewed).
//
// This header includes neither the database nor the record API: bindings include it (cmake/check_records_layering.cmake).
#pragma once
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "nxr/io/classes/class_schema.h"
#include "nxr/io/json_text.h"
#include "nxr/io/store_option.h"

namespace nxr::io::classes {

class Dataset;
class Subject;
class Manifold;
class Field;
class Selection;
class Operator;
class Eigenmodes;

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
  std::int64_t bytes() const;               // its count of bytes (size x the dtype's)
  // THE DEVICE its values are on: empty for a memory or a store source (the host), else the executor's device ("webgpu", "cuda:0", "mps")
  virtual std::string device() const { return {}; }
  // THE PARTS OF A FACTORED LAYOUT (the store's layout `factored`: several parts whose product is the value), by name in the order they are kept: a
  // cross-spectrum's `draws` [D x n] or, one cross-spectrum a frequency bin, [D x F x n] (n fastest), `right_draws` (only when not Hermitian) and `weights` [D] (only when not 1 each). Empty for any other source:
  // a made field whose values name parts is kept as its parts, never as its values
  virtual std::vector<std::pair<std::string, std::shared_ptr<const ArraySource>>> parts() const { return {}; }
};
// A DEVICE BUFFER (THE GPU SOURCE, the third kind): values held by an EXECUTOR in a buffer on a device (a WebGPU buffer, a CUDA or MPS tensor). The source
// holds the executor's reference (`owner`: the buffer lives while the source does) and the metadata; nothing is copied when it is made. A read copies ONLY
// the region asked to RAM, through the executor's `read` (C order on the host, whatever the device's `layout`: "C" row-major, "F" the first axis fastest).
// `executor` names who made the owner ("python", "webgpu", "c++"), so a face can give its own object back (Field.values_on). An executor whose readback is
// asynchronous (WebGPU's mapAsync) prepares the region first (its face's `prepare`), so that `read` finds it; a read of a region not prepared is refused there.
struct DeviceBuffer {
  std::shared_ptr<const void> owner;
  std::string device;
  std::string executor;
  std::string layout = "C";
  std::function<std::vector<std::uint8_t>(const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop)> read;
  // THE ENGINE'S FREE STEP (none: dropping the references frees it, a PyTorch tensor): the TSL engine removes the attribute from its renderer's table, the
  // WGSL device destroys the buffer. Run once by `release_device` when the session releases the object holding it.
  std::function<void()> free;
};
std::shared_ptr<const ArraySource> device_source(DeviceBuffer buffer, std::string dtype, std::vector<std::int64_t> shape);
// the buffer of a device source (nullptr: a host source)
const DeviceBuffer* device_buffer(const ArraySource& source);
// RELEASE a device source: its engine's free step once, then its references (owner, read) dropped; a read after it is refused. Nothing for a host source.
void release_device(const ArraySource& source);
// whether a device source has been released
bool released(const ArraySource& source);
// A MEMORY SOURCE over `data` (C order, `dtype`), kept alive by `owner` (a NumPy array's reference, a moved buffer): no copy.
std::shared_ptr<const ArraySource> memory_source(std::shared_ptr<const void> owner, const void* data, std::string dtype, std::vector<std::int64_t> shape);
// A memory source owning `buffer` (moved in): float, double, int32 or int64 values.
template <class T>
std::shared_ptr<const ArraySource> memory_source(std::vector<T> buffer, std::vector<std::int64_t> shape);
// A FACTORED LAYOUT'S VALUES over its parts (a cross-spectrum kept as its draws: `draws` [draws x cells] or [draws x bins x cells] complex, `right_draws` the
// same or null (Hermitian), `weights` [draws] float64 or null): what a made field whose values are kept as their parts is given; `parts()` names them.
std::shared_ptr<const ArraySource> factored_source(std::shared_ptr<const ArraySource> draws, std::shared_ptr<const ArraySource> right_draws, std::shared_ptr<const ArraySource> weights);
// lane loop-wiring: A FACTORED LAYOUT MADE OVER THE PIECES OF A PARTITION (#491): the same, its draws' first axis the pieces of `partition` (a Selection::pieces of a
// line, one draw a piece); the layout keeps the partition, so a later step runs over the same pieces and places them on the line (partition_of)
std::shared_ptr<const ArraySource> factored_source(std::shared_ptr<const ArraySource> draws, std::shared_ptr<const ArraySource> right_draws, std::shared_ptr<const ArraySource> weights,
                                                   std::shared_ptr<Selection> partition);
// lane loop-wiring-2: THE SAME WITH ONE CROSS-SPECTRUM A MEMBER: `members` [draws] int64 (null: none), the member each draw belongs to (one bin a draw): the
// values lie on M x N x members (the members slowest, their count the largest member + 1), and `parts()` names `members` beside the others
std::shared_ptr<const ArraySource> factored_source(std::shared_ptr<const ArraySource> draws, std::shared_ptr<const ArraySource> right_draws, std::shared_ptr<const ArraySource> weights,
                                                   std::shared_ptr<Selection> partition, std::shared_ptr<const ArraySource> members);
// the partition a factored layout was made over (null: made over none)
std::shared_ptr<Selection> partition_of(const ArraySource& values);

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
  friend class Field;   // a made labelling's parts (Field::parts): a made manifold over its lookup table's rows
  bool stored_ = true;
  Instance(Class c, Json row) : class_(c), row_(std::move(row)) {}
  // the class's own properties, by name (the base: none)
  virtual std::optional<Json> own_property(const std::string&) const { return std::nullopt; }
  // a property DERIVED before any row is read (a product's rank and Euler characteristic from its factors: the store keeps a product's counts only up to
  // rank 3); nothing for any other
  virtual std::optional<Json> derived_property(const std::string&) const { return std::nullopt; }
 public:
  // ITS ATTRIBUTES FROM ITS ROWS in the object store (properties_of: a stored object's in its package's store, a made one's in the memory store); null
  // when it has none there (a one-database dataset's, a remote copy's). Read first: the store's rows are the one route to an object's attributes.
  virtual const Json* attributes() const { return nullptr; }

 protected:
  std::optional<std::string> column_text(const std::string& relation_name) const;   // the id a relation's column holds

 private:
  Class class_;
  Json row_;
};

class Dataset : public Instance, public std::enable_shared_from_this<Dataset> {
 public:
  // Open read-only: a catalogue of subject packages (catalogue.sqlite), a one-database dataset (dataset.sqlite), or ONE subject package by its own folder (a released
  // template or model, opened where it stands). No lock is taken, nothing is recovered or written.
  static std::shared_ptr<Dataset> open(const std::filesystem::path& folder);
  ~Dataset() override;
  const std::filesystem::path& folder() const;
  // The dataset's subjects (and its template, which is a subject), by name: the catalogue's members that are registered (or stale), or a one-database dataset's
  // complete subject rows.
  std::vector<std::shared_ptr<Subject>> subjects() const;
  // The catalogued subjects whose package is not on disk, by name (registered or stale in the catalogue, the package folder gone): `subjects()` lists the present ones and
  // never fails for these; asking for one by name is Error(not_found).
  std::vector<std::string> absent_subjects() const;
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
  // ITS PACKAGE'S DESCRIPTION (the record's `description`: what the package states of itself, e.g. its `vertex_blocks`), read from the package's own rows; null for a
  // subject with no package (a remote copy's, a one-database dataset's) or a package that states none.
  Json package_description() const;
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
  // A made operator (its manifolds stored first), the same way.
  void adopt(const std::shared_ptr<Operator>& made) const;

  // THE OBJECT A DERIVATION MADE, when the subject's store keeps it: output `output` of `derivation_id` (nxr/io/object_store.h, Derivation::id()), the
  // store's own cache (the same operation on the same inputs with the same parameters and code is the same object). Null: not made yet, or a subject with
  // no store (a remote copy, a one-database dataset).
  std::shared_ptr<Instance> made_by(const std::string& derivation_id, const std::string& output) const;
  // whether the subject's store keeps `id` written (its arrays are files) or as a recipe (rows and derivation, no arrays): rows only, read from the store the
  // subject holds. Null: not an object of its store, or a subject with no store.
  std::optional<StoredState> stored_state(const std::string& id) const;

  // THE STORED MEASUREMENTS of `measure` of a selection's parts (of `field` when one is named; else of no field; their rows on `rows_on`, else the one
  // there is): a FIELD on the parts (and the rows' manifold), its id the measurement's key (measurement_key). Error(not_found) when the selection holds
  // none; Error(ambiguous) when several manifolds' rows hold one and `rows_on` is not named.
  std::shared_ptr<Field> measurements(const std::shared_ptr<Selection>& selection, const std::string& measure, const std::shared_ptr<Field>& field = nullptr,
                                            const std::shared_ptr<Manifold>& rows_on = nullptr) const;

  // The row of `table` with this id in the subject's database, as a relation holds it (an instance for the six classes); used by the instances' relations.
  Related resolve(const std::string& table, const std::string& id) const;

  // AN OBJECT'S DESCRIPTION: its properties as one JSON, what another copy of a session needs to make the same object (no database, no file):
  // {class, id, stored, row (its row as stored, or as it will be), own (a manifold's topology and geometry), factors and names (a selection's),
  //  arrays {name: {dtype, shape}} (read through `array(name)`: a stored one's headers only), rows {"<table>/<id>": row} (its relations to tables with no class),
  //  made {relation: id} (a made object's own relations: manifold, factors, from, to, selection, field, merge)}; a subject's: {class, id, row, dataset {row, folder}}.
  static Json describe(const Instance& object);
  // THE SAME MADE OBJECT on another copy: from its description (stored false) and its arrays (by name), the objects it relates to by id from `related`
  // (its manifold, a product's factors, an operator's two ends, measurements' selection and field). Error(invalid_argument) for a stored description.
  static std::shared_ptr<Instance> made_from(const Json& description, std::map<std::string, std::shared_ptr<const ArraySource>> arrays,
                                             const std::function<std::shared_ptr<Instance>(const std::string& id)>& related);
  // A REMOTE SUBJECT: made from its description (Subject::describe), for a copy that cannot read the dataset (a browser): no database; its stored objects are
  // made from the descriptions it is given (`give`: rows, never files), their arrays through `arrays` (the source of an object's array, from its description's
  // {dtype, shape}: a copy's reads through its sequencer). Measurements and products of selections are not described yet (Error(not_found)).
  using RemoteArrays = std::function<std::shared_ptr<const ArraySource>(const std::string& object, const std::string& name, const Json& meta)>;
  static std::shared_ptr<Subject> remote(const Json& description, RemoteArrays arrays);
  bool remote() const;
  // a remote subject: one stored object's description (a later one for the same id replaces it)
  void give(const Json& description) const;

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
  virtual std::shared_ptr<const ArraySource> array(const std::string& name) const;
  // COPY DOWN: every array of this object held on a device is read to RAM ONCE (the whole array) and held as a memory source from then on (same id, same
  // properties); its device buffer is released with the source. What a store does before it writes; nothing for a stored object or a host source.
  // The count of arrays copied.
  int copy_down() const;

 protected:
  friend class Subject;
  // the store key of a stored object's array (empty: it has none); a made object's sources are in `sources_`
  virtual std::string array_key(const std::string& name) const { (void)name; return {}; }
  virtual std::vector<std::string> stored_array_names() const { return {}; }
  mutable std::map<std::string, std::shared_ptr<const ArraySource>> sources_;
 public:
  const Json* attributes() const override;
  // HOW IT WAS MADE, as its store keeps it: {operation (the library row, L-...; else the operator object's id), operator (that object's id),
  // parameters, inputs {slot: [object ids]}, code_version, output}; null for an imported object, or one in no store. What a step reads of the
  // objects it is handed (a triangulation's construction options), instead of a record beside them.
  Json derivation() const;

 protected:
  mutable std::optional<Json> attributes_;          // read once (an object never changes); cleared when it is adopted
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
  // lane loop-wiring: the same line with the id a plan gave it (a made line of a composition: the plan names it before it is made); empty: a new UUIDv7
  static std::shared_ptr<Manifold> line_named(std::int64_t count, double spacing, const std::string& unit, double origin, const std::string& name, const std::string& dimension,
                                              const std::string& id);
  // A SURFACE from its mesh: positions [n x 3] (float32 or float64) and faces [m x 3] (int32 or int64, 0-based), held as memory sources; its measure (area)
  // and bounding box are computed here, as io records them when a surface is added.
  // Its GRID TREE may be given (made from properties: a tree made elsewhere, e.g. off the main thread, by the same method): `grid_tree` its finest codes [n]
  // (int32 or int64) and `grid_tree_record` {method, version, depth, slots}, as a stored tree records them; the grid is then read from it (the session's
  // grid_of refuses a method or version other than its own). Without one the grid makes its tree from the mesh.
  // Its COORDINATE SYSTEM (the frame its positions are in) may be given, as a stored one reads: {name, unit, ...} (`name` required; `unit` "m", "mm" or none);
  // a copy of another manifold's (`coordinate_system` property) inherits that frame. Without one it has none, and is layered with nothing.
  // Its EDGES may be given, [nE x 2] (tail, tip; int32 or int64), when its 1-cells are named by an operator (a triangulation whose two edges may join one
  // pair of vertices, so the count is not read from the faces): `n_edges` is then their count and `edges` an array of it.
  // Its SPHERE may be given, {radius, centre: [x, y, z]}, when its maker made it a round sphere (the parametric make's icosahedral subdivision, L-M27, whose
  // positions it found on one sphere with every face outward): what makes its spectral basis closed form (`basis`). Without one it has none.
  // Its INTRINSIC attribute (boolean, false unless the maker says): the triangulation is an intrinsic one (the surface's geometry with its own topology: two edges may join
  // one pair of vertices, so its edges are named and its faces cannot say them); homology and every reader that needs to know keys on it, never on whether the edges
  // differ from the faces' vertex pairs. A stored surface keeps it in its producer record (`intrinsic`).
  static std::shared_ptr<Manifold> surface(std::shared_ptr<const ArraySource> positions, std::shared_ptr<const ArraySource> faces, const std::string& name = "surface",
                                           std::shared_ptr<const ArraySource> grid_tree = nullptr, Json grid_tree_record = Json(), Json coordinate_system = Json(),
                                           const std::string& id = "", std::shared_ptr<const ArraySource> edges = nullptr, Json sphere = Json(),
                                           bool intrinsic = false);
  // a made surface's given grid tree (its codes and record; null and an empty record when none was given)
  std::shared_ptr<const ArraySource> made_grid_tree() const { return grid_tree_; }
  const Json& made_grid_tree_record() const { return grid_tree_record_; }
  // POINTS from their positions [n x 3] (in space) or [n] (one coordinate each), float32 or float64, held as a memory source: sensors, landmarks.
  // Its coordinate system as a surface's (above).
  static std::shared_ptr<Manifold> points(std::shared_ptr<const ArraySource> positions, const std::string& name = "points", Json coordinate_system = Json(),
                                          const std::string& id = "");
  // A GRAPH (a 1-complex: vertices and the edges between them) from its vertices' positions [n x 3] (float32 or float64) and its edges [m x 2] (tail, tip;
  // int32 or int64, 0-based), held as memory sources: its kind `graph`, rank 1, its edges its array `edges` (kept as its cells of rank 1, as a stored graph's).
  // Its coordinate system as a surface's. Its count of connected components and its Betti numbers are not known here (io computes nothing): its maker keeps them
  // (keep_homology). Error(invalid_argument) for a vertex out of range or an edge from a vertex to itself.
  static std::shared_ptr<Manifold> graph(std::shared_ptr<const ArraySource> positions, std::shared_ptr<const ArraySource> edges, const std::string& name = "graph",
                                         Json coordinate_system = Json(), const std::string& id = "");
  // A TETRAHEDRAL MESH (a simplicial complex of rank 3, L-M43): positions [n x 3] (float32 or float64) and tetrahedra [m x 4] (int32 or int64, 0-based), held as
  // memory sources; its counts of edges and faces (each found once from the tetrahedra), its measure (volume) and bounding box are computed here. Its kind is
  // `volume`, its topology_kind `simplicial` (not a lattice: is_lattice_volume is false); its tetrahedra are its array `volumes` (stored `cells_3`). Coordinate system as a surface's. Error(invalid_argument) for a vertex out of range,
  // a repeated vertex or a tetrahedron listed twice.
  static std::shared_ptr<Manifold> tetrahedral(std::shared_ptr<const ArraySource> positions, std::shared_ptr<const ArraySource> tetrahedra, const std::string& name = "tetrahedral",
                                               Json coordinate_system = Json(), const std::string& id = "");
  // A VOLUME: a lattice of voxels, shape (i, j, k), the last axis fastest (a voxel is a point of the lattice: `n_vertices` = i j k, so a field on it is
  // [i j k] or [i j k x channels]), with its voxel-to-mm transform (4 x 4 row-major, world_mm = M [i, j, k, 1]; empty: the identity) and its axes' names.
  // Its properties are a stored volume's (the NIfTI importer's): kind volume, lattice topology, rank 3, the lattice's edges, faces and volumes, one
  // dimension an axis (its spacing the length of the transform's column, mm), and `shape`, `axes`, `voxel_to_mm`. It holds no array.
  static std::shared_ptr<Manifold> volume(std::vector<std::int64_t> shape, std::vector<double> voxel_to_mm = {}, std::vector<std::string> axes = {"i", "j", "k"},
                                          const std::string& name = "volume", Json coordinate_system = Json(), const std::string& id = "");
  // A VOLUME'S FACTORS: the three lines whose product is the lattice (axes i, j, k in the volume's order), each made from the volume's attributes alone
  // (`dimensions`: its count, spacing, origin and unit; no array is read), named for its axis. A line's id is the volume's id and the axis (`<volume id>#<axis>`),
  // so the same volume always gives the same lines. A volume's cell order is its stored layout: the last axis fastest (a product's first factor is fastest,
  // so the volume is the product of these lines taken last axis first). Error(invalid_argument) for a manifold that is no volume of closed form.
  std::vector<std::shared_ptr<Manifold>> factor_manifolds() const;
  // A SLICE of a volume: the lattice's cells with `axis` (one of its axes' names) fixed at voxel `index`, as a MADE product of the two remaining factor lines,
  // listed fastest first (the later remaining axis, then the earlier: the order a gather of the stored values leaves them in, the later axis fastest). It
  // carries what it is the slice of (`slice_of`: {volume, axis, axis_position, index}) and its placement in millimetres (`placement`: {unit, coordinate_system,
  // first_axis, second_axis, origin, first, second, normal}: the voxel (a along the first factor, b along the second) is at origin + a first + b second, and
  // `normal` is the fixed axis's step), from the volume's voxel-to-mm transform, or, for a volume that states none, its axes' spacing and origin. Its id is
  // derived from the volume's id, the axis and the index (the same slice, the same id; another index, another manifold). Error(invalid_argument) with the reason:
  // not a volume, an axis the volume lacks, an index outside it.
  static std::shared_ptr<Manifold> slice(const std::shared_ptr<Manifold>& volume, const std::string& axis, std::int64_t index);
  // ITS ARRAYS are its own: a COMPONENT of a surface (a hemisphere of a cortex: `component_of`, `from_index`, `n_vertices`) is stored over its parent's arrays, and
  // reads them as its own, so that its arrays agree with its properties (an object is its attributes): `positions` the rows [from_index, from_index + n_vertices) of
  // the parent's, `faces` the parent's faces that lie wholly inside those vertices, numbered from 0. A manifold made ON a component (its intrinsic triangulation:
  // `derived_from` a component, its own `n_vertices` the component's, the parent's longer positions stored) reads the component's rows of `positions` likewise; its
  // faces are its own. Every other array, and every other manifold, as `Node::array`.
  std::shared_ptr<const ArraySource> array(const std::string& name) const override;
  // The kind the store gives (surface, points, line, ...); nothing for a manifold made by a product (the product is how it was made, not a kind).
  std::optional<std::string> kind() const;
  // WHAT THE SPACE IS, HOW IT IS MESHED AND ITS SPECTRAL BASIS: properties DERIVED from its other attributes (and a product's from its factors'), never stored
  // and never read from an array (docs/vocabulary.md, Spaces):
  //   cell_type   the shape of its top cells: cubical (a lattice: a line, an image, a volume), simplicial (triangles, tetrahedra), points (no cells above
  //               rank 0), and for a product, from its factors (points factors add no shape): cubical x cubical cubical, simplicial x cubical prismatic,
  //               simplicial x simplicial (and more) simplex_product; mixed for a mesh of several shapes; null when its topology is not known
  //   bidegree    its top cells' rank in each factor ([rank] for a manifold not made by a product)
  //   basis       its spectral basis (the eigenmodes of its Laplacian), how a gain on its spectrum (kind A, L-F02) is realised:
  //               {form: closed_form, modes: fourier, boundary: periodic | open, axes, transform: L-B01}  a lattice with uniform axes (a cycle periodic; an open
  //                   line's boundary condition is the operation's: periodic extension, cosine (Neumann) or sine (Dirichlet) modes);
  //               {form: closed_form, modes: spherical_harmonics, radius, centre, transform: L-M02}  a round sphere (its `sphere`);
  //               {form: stored, modes: hodge_dirac, eigenvectors, eigenvalue_line, count, transform: L-B05}  a surface with stored eigenmodes (rows only);
  //               {form: product, factors: [each factor's basis]};  {form: none}  points, an irregular line, a mesh without stored eigenmodes
  //   n_components  a product's: its factors' multiplied (a points factor counts its points: points x a line is that many separate lines)
  //   f_vector    its cells' counts: {by_rank: [n_0 .. n_rank], by_bidegree (a product's): [{bidegree, count}]}, a count null when not recorded
  //   euler_characteristic  (a product with no homology rows) the alternating sum of its f-vector, when every count is known
  //   factor_units  the unit of each factor's coordinates ([its own] for a manifold not made by a product): a line's unit, a lattice's axes' unit (else its
  //               coordinate system's, else mm for a volume placed by its voxel-to-mm transform), points' and a surface's coordinate system's; null when
  //               none is recorded. A product keeps NO conversion between its factors (no speed, no coordinate system of its own): an operation with a
  //               speed (a joint space-time gain, a wave operator) reads these to check that its speed's unit relates the factors' (c in m/s: mm and s)
  // How it was made: a product of its factors (read from the geometry's factor dimensions), else nothing.
  std::optional<MadeBy<Manifold>> made_by() const;
  // KEEP ITS BETTI NUMBERS by rank (0 .. its rank; compute's homology finds them from its boundary maps) as its homology rows in the memory store, and read its
  // attributes again (the properties `betti` and `euler_characteristic`). A made manifold only; numbers that differ from those kept are an error.
  void keep_homology(const std::vector<std::int64_t>& betti);
  // READ ITS ATTRIBUTES AGAIN, after its rows changed in the package's store (the Betti numbers kept for it on request): the properties answer from the rows now.
  void read_attributes_again() { attributes_.reset(); }
  // The count of its cells of a rank (0 vertices, 1 edges, 2 faces, 3 volumes) as stored; nothing when the store does not record it. A PRODUCT's from its
  // factors' (no row of its own): every bidegree of that total rank, the factors' counts multiplied, up to the sum of their ranks (volume x line: 4).
  std::optional<std::int64_t> cells(int rank) const;
  // A PRODUCT's cells of one BIDEGREE (one rank per factor): the factors' counts multiplied; nothing when a count is not recorded. Error(invalid_argument) for
  // a manifold not made by a product, a bidegree with another count of ranks than factors, or a rank outside its factor's.
  std::optional<std::int64_t> cells(const std::vector<int>& bidegree) const;
  // THE STORED HODGE-DIRAC EIGENMODES of this surface (`hodgeDirac__<name>`, or `hodgeDirac` when solved on it): one object, read from the rows only.
  // Error(not_found) when none is stored (they are made by `run eigensolve`, never here).
  std::shared_ptr<Eigenmodes> eigenmodes() const;

 protected:
  // rate (a time line's), names (its elements' names from the dictionary its producer names: a channels manifold's channels; null when none), the rest from own_
  std::optional<Json> own_property(const std::string& name) const override;
  std::optional<Json> derived_property(const std::string& name) const override;

 private:
  friend class Subject;
  friend std::shared_ptr<Manifold> product(const std::vector<std::shared_ptr<Manifold>>& factors);
  static std::shared_ptr<Manifold> line_with_id(std::int64_t count, double spacing, const std::string& unit, double origin, const std::string& name, const std::string& dimension,
                                                const std::string& id);
  Json own_;   // the topology's and geometry's properties, read when the instance is made
  Json labelling_text(const std::string& name) const;
  mutable std::map<std::string, Json> labels_read_;   // `names`, `units` of a stored manifold: its labelling's rows read once, then answered from here
  std::vector<std::shared_ptr<Manifold>> factors_;  // a made product's factors, in order
  std::shared_ptr<const ArraySource> grid_tree_;  // a made surface's given grid tree (codes), and its record
  Json grid_tree_record_;
  /** the positions a stored derived manifold keeps as the values of its placement (the torsor field on its vertices, kept with it); null when it has none (#418) */
  std::shared_ptr<const ArraySource> placed_positions() const;
  std::string array_key(const std::string& name) const override;
  std::vector<std::string> stored_array_names() const override;
};

/** whether a manifold is a LATTICE of voxels: kind volume with topology_kind lattice (or none stated). A volume cell complex (tetrahedra, prism layers) is
 *  kind volume too, with topology_kind simplicial (or cellular), and is not a lattice: it has no shape, spacing or voxel-to-mm transform. From the rows only. */
bool is_lattice_volume(const Manifold& m);

class Field : public Node, public std::enable_shared_from_this<Field> {
 public:
  Field(Json row, std::shared_ptr<Subject> subject) : Node(Class::field, std::move(row), std::move(subject)) {}
  // A RUNTIME FIELD on any manifold (made or stored) from its values (a memory source, in its own dtype): shape [n] or [n x components ...], n the manifold's
  // vertices (a product's: its points, the first factor fastest). Its subject is the manifold's. Error(invalid_argument) when the values do not fit the manifold.
  // Complex values (complex64, complex128) are kept as given; the field's value type is "complex".
  // `rank`: the cells it lies on (0 vertices, 1 edges, 2 faces, 3 volumes): n is then the manifold's count of those cells.
  static std::shared_ptr<Field> made(std::shared_ptr<Manifold> on, std::shared_ptr<const ArraySource> values, const std::string& name = "field",
                                     const std::string& value_type = "scalar", const std::string& unit = "", const std::string& id = "", int rank = 0,
                                     std::vector<int> bidegree = {});
  // A FIELD ON THE STACKED CELLS of several ranks of one manifold (a mixed form, a Hodge-Dirac cochain: the vertices' values, then the edges', then the faces'):
  // `ranks` ascending, at least two, each 0 to 3; values [n] or [n x components], n the sum of the manifold's counts of those cells, the blocks in the order of
  // `ranks`. Its cell key is the ranks joined by '+' ("0+1+2", cells.h). Not on a product (name a product's cells by bidegree). Held in memory only: a store
  // does not take it yet. Error(invalid_argument) for ranks or values that do not fit.
  static std::shared_ptr<Field> stacked(std::shared_ptr<Manifold> on, std::shared_ptr<const ArraySource> values, std::vector<int> ranks, const std::string& name = "field",
                                        const std::string& value_type = "scalar", const std::string& unit = "", const std::string& id = "");
  // `bidegree` (a product only): the cells it lies on, one rank per factor (a volume x a line's (3, 1): cubes x edges, the tesseract cells), each within its
  // factor's rank; n is then their count, the factors' counts multiplied, and the cell key "3,1". `rank` is then 0 or their sum. A product's total rank may
  // exceed 3; each factor's stays at most 3 (as stored).
  // A LABELLING, a partition of a manifold's cells into parts: a CODE a cell, [n] integers (int32 or int64), one each of the n cells of rank `rank`,
  // -1 for none; `names` name the codes 0, 1, ... (empty: the codes' numbers). An integer field whose values are points of its lookup table
  // (`values_in`, shared by content); selecting some parts is the threshold of it on their codes. Error(invalid_argument) for codes that do not fit.
  static std::shared_ptr<Field> labelling(std::shared_ptr<Manifold> on, std::shared_ptr<const ArraySource> codes, std::vector<std::string> names = {}, int rank = 0,
                                          const std::string& name = "labelling", const std::string& id = "", std::vector<int> bidegree = {});
  // `bidegree` (a product only) as Field::made's: the codes are one each of the cells of that bidegree (a volume x a line's (3, 1)); `rank` is then 0 or their sum.
  // A LABELLING'S PARTS: its lookup table, a points manifold whose point k is code k, named by the codes' names; what its parts' measurements lie on.
  // Error(invalid_argument) for a field that is no labelling.
  std::shared_ptr<Manifold> parts() const;
  // The manifold it lies on: a made field's own, else the stored row's.
  Related relation(const std::string& name) const override;
  // A TIME-RESOLVED field (a recording): the time line among its manifold's factors (or its manifold, a line along time), and the rest (the channels: one
  // manifold, else the product of the others; nothing when it lies on time alone). Nothing for a field that is not time-resolved. Rows only.
  std::shared_ptr<Manifold> time_line() const;
  std::shared_ptr<Manifold> channels() const;
  // its arrays (Node::array); a stored complex field's values [n x 2] parts are read as complex values [n] (complex64, complex128)
  std::shared_ptr<const ArraySource> array(const std::string& name) const override;

 protected:
  // rate (1 / the time line's spacing), n_samples, n_channels: null for a field that is not time-resolved;
  // cells (its cell key parsed: {key, parts: [{rank, dual}], stacked}) and n_values (the cells it sits on, from its manifold's f-vector rows: no array read; null when not recorded)
  std::optional<Json> own_property(const std::string& name) const override;

 private:
  friend class Subject;
  std::shared_ptr<Manifold> on_;                    // a made field's manifold
  Json names_;                                       // a made labelling's names of its codes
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
  // A MADE SELECTION of a manifold (made or stored), its one array "values" a memory source (no copy, its dtype kept); `rank` the cells' (0 vertices, 1 edges,
  // 2 faces); `id` empty: a new UUIDv7. Error(invalid_argument) with the reason for values that do not fit the manifold.
  //   cells      CELLS picked: [k] distinct integers (int32 or int64) below the count of cells of that rank; its type `indices`
  //   spans      SPANS on a line: [k x 2] (start, stop) or [k x 3] (start, stop, code; -1 none), float32 or float64, in the line's unit; `names` the codes'; type `spans`
  static std::shared_ptr<Selection> cells(std::shared_ptr<Manifold> on, std::shared_ptr<const ArraySource> cells, int rank = 0, const std::string& name = "selection",
                                          const std::string& id = "", std::vector<int> bidegree = {});
  // `bidegree` (a product only), as Field::made's: the cells picked are cells of that bidegree (one rank per factor, each within its factor's: a volume x a line's
  // (3, 1) are the tesseract cells), numbered as the product's cells of it are (cell key "3,1"); `rank` is then 0 or their sum, and a product's cells above rank 3
  // are named this way only. Stored as one factor row a factor, each with its degree, as a field's are.
  static std::shared_ptr<Selection> spans(std::shared_ptr<Manifold> on, std::shared_ptr<const ArraySource> spans, std::vector<std::string> names = {},
                                          const std::string& name = "spans", const std::string& id = "");
  // A PARTITION OF A LINE INTO PIECES (#491): the regular tiling of the line's cells into pieces of `width` cells from its first cell (the last may be
  // short), each taking in `overlap` cells from its neighbours on each side; type `spans`, its values the pieces' own spans [count x 2] in the line's unit,
  // its row's `params` the closed form as a store keeps a tiling ({tiling: {origin, width, hop = width, count}, overlap}, in the line's unit). A GRID:
  // disjoint and covering. Error(invalid_argument): no line, a width below 1, a negative overlap, a line with no spacing.
  static std::shared_ptr<Selection> pieces(std::shared_ptr<Manifold> line, std::int64_t width, std::int64_t overlap, const std::string& name = "pieces",
                                           const std::string& id = "");
  // ITS PIECES IN CELLS, decoded from the closed form against its line (piece k owns [k width, min((k + 1) width, cells)) and reads `overlap` more cells
  // on each side, clipped to the line); nothing for a selection that is no partition into pieces
  struct Pieces {
    std::int64_t width = 0, overlap = 0, count = 0, cells = 0;
    std::string line;   // the line's id
  };
  std::optional<Pieces> pieces() const;
  // The manifold it selects on: a made selection's own, else the stored row's.
  Related relation(const std::string& name) const override;
  // The stored measurements of `measure` of its parts (Subject::measurements).
  std::shared_ptr<Field> measurements(const std::string& measure, const std::shared_ptr<Field>& field = nullptr) const;

 protected:
  // "values": its stored per-element array (codes of a partition, indices of a set), from its row's array_path
  std::string array_key(const std::string& name) const override;
  std::vector<std::string> stored_array_names() const override;
  // names: the names of its codes 0, 1, ...: a made selection's own; a stored one's from its dictionary's entries (a code without one named "")
  std::optional<Json> own_property(const std::string& name) const override;

 public:
  // its arrays (Node::array); a stored spans selection's "values" are its spans [k x 3] (start, stop, code; -1 none), float64, read from its rows
  std::shared_ptr<const ArraySource> array(const std::string& name) const override;

 protected:

 private:
  friend class Subject;
  Json factors_;   // [{selection, level}] in order; empty: not a product
  std::shared_ptr<Manifold> on_;                    // a made selection's manifold
  Json names_;                                      // a made selection's names of its codes
};

// THE ONE OPERATOR CLASS (2026-12-16): every operation is an Operator, linear or not, stored, made or a function. An Operator is its FORM (the name an engine
// runs it by: dense, sparse, convolution, add, multiply, maximum, neighbour_sum, sample_at_points, channel_map, reduce; a named form of the operations library, nxr/core/operation.h),
// its BOUND ARGUMENTS (arrays by role: a dense one's `values`, a sparse one's `data` `indices` `indptr`, a convolution's `weights` and `bias`, a neighbour
// sum's `table`, an elementwise `y`; numbers in `params`: the constant `c` of a rectifier, a convolution's `kernel` `stride` `pad` `transpose`, a dense one's
// `over`) and its ATTRIBUTES, read as properties and COPIED from its form's declaration, never given: `form`, `library` (the declaration's id), `linear`,
// `params`, with the two manifolds, their cells and value types. A stored row's form follows its layout (dense -> dense over the cells, csr / csc -> sparse,
// function -> its row's form); a layout with no named form (the eigenmodes' analytic synthesis and analysis) has a null form, library and linear.
// Only linear Operators compose (nxr::session::compose); the C++ engine realises the linear forms (nxr::session::linear, compute's LinearOperator).
class Operator : public Node, public std::enable_shared_from_this<Operator> {
 public:
  Operator(Json row, std::shared_ptr<Subject> subject) : Node(Class::operator_, std::move(row), std::move(subject)) {}
  // A FUNCTION OPERATOR of a declared form, from the values on `from` (cells `from_cell`) to the values on `to` (`to_cell`), with its numbers `params` and
  // its arrays by role (held without a copy). Its library id and linearity are its declaration's. Error(invalid_argument): a form no operation declares, a
  // manifold whose kind does not fit the declaration's ends (a volume is the voxel grid; points fit points and a graph; a surface fits a surface and a graph),
  // an array without a source. Row: layout "function", form, library, linear, params.
  static std::shared_ptr<Operator> function(const std::string& form, std::shared_ptr<Manifold> from, std::shared_ptr<Manifold> to, Json params = Json::object(),
                                            std::map<std::string, std::shared_ptr<const ArraySource>> arrays = {}, const std::string& name = "",
                                            const std::string& from_cell = "0", const std::string& to_cell = "0", const std::string& id = "");
  // A MADE OPERATOR from the values on `from` (its cells `from_cell`) to the values on `to` (`to_cell`): DENSE, `values` [to rows x from columns] (float32,
  // float64, complex64 or complex128: a complex matrix maps complex values), or CSR, `data` [nnz] (real), `indices` [nnz] and `indptr` [to rows + 1] (int32
  // or int64) with `n_cols`. `to_value_type` "vector3" gives three rows a target cell (x y z, cell-major: a free-orientation kernel). Held without a copy.
  // Error(invalid_argument) when the shape is not [to cells (x 3) x from cells].
  static std::shared_ptr<Operator> made(std::shared_ptr<Manifold> from, std::shared_ptr<Manifold> to, std::shared_ptr<const ArraySource> values,
                                        const std::string& name = "operator", const std::string& from_cell = "0", const std::string& to_cell = "0",
                                        const std::string& to_value_type = "scalar", const std::string& id = "", Json producer = Json());
  // A MADE TRANSITION between two volumes' millimetres, as the importers store one (kind `transition`, layout `transition`): `values` one affine [3 x 4] (float32 or
  // float64: the rotation, scale and shear in the first three columns, the translation in the fourth), the TO volume's millimetres being `values` applied to
  // `[x y z 1]` in the FROM volume's millimetres. It maps points, not cells: it has no form (a null form, library and linear, as the eigenmodes' synthesis),
  // composes with no cells, and is read by its array; `params` states how it was made (its options), `producer` what its numbers mean (convention and unit).
  // Error(invalid_argument): values that are not [3 x 4] real, a manifold that is no volume.
  static std::shared_ptr<Operator> transition(std::shared_ptr<Manifold> from, std::shared_ptr<Manifold> to, std::shared_ptr<const ArraySource> values, Json params = Json::object(),
                                              Json producer = Json::object(), const std::string& name = "transition", const std::string& id = "");
  // A PLACEMENT: a map from one space to another, with a scale: it places `from` (a line, a lattice: one entry of `axes` a dimension of it) in the length
  // space of `to`. Each axis is {scale, unit, offset}: coordinate x of `from` lands at offset + scale x in `to`'s coordinates; `unit` is the scale's,
  // "<to's unit>/<from's unit>" (a SPEED for a time line: "m/s", "mm/s", "px/s"; "uV/mm" places a value axis), a length unit may be another than `to`'s
  // (m, cm, mm, um: converted); `offset` is in `to`'s unit. Built from attributes, holding no array (kind and layout `placement`, its `axes` in params); it
  // is not a product's attribute: a product keeps no conversion between its factors, a placement is chosen and stated beside it. Units are checked against
  // the ends' `factor_units`. Error(invalid_argument) with the reason: no ends, a count of axes other than `from`'s dimensions, a scale that is not a
  // number above 0, a unit that does not relate the two ends' units, an end whose unit is not recorded.
  static std::shared_ptr<Operator> placement(std::shared_ptr<Manifold> from, std::shared_ptr<Manifold> to, Json axes, const std::string& name = "placement",
                                             const std::string& id = "");
  static std::shared_ptr<Operator> csr(std::shared_ptr<Manifold> from, std::shared_ptr<Manifold> to, std::shared_ptr<const ArraySource> data,
                                       std::shared_ptr<const ArraySource> indices, std::shared_ptr<const ArraySource> indptr, const std::string& name = "operator",
                                       const std::string& from_cell = "0", const std::string& to_cell = "0", const std::string& to_value_type = "scalar",
                                       const std::string& id = "");
  // its two manifolds: a made operator's own, else the stored row's
  Related relation(const std::string& name) const override;
  // from_cells / to_cells (the two ends' cell keys parsed, as a Field's `cells`) and n_from_values / n_to_values (their counts, from the manifolds' f-vector rows; null when not recorded);
  // form, library, linear (its form's declaration; null without a named form) and params (its numbers; a dense one's `over`: "cells" for a matrix between manifolds)
  std::optional<Json> own_property(const std::string& name) const override;
  // its form ("" when its layout has none)
  std::string form() const;
  // the eigenmodes whose synthesis or analysis it is (Eigenmodes::synthesis, ::analysis), else nothing
  std::shared_ptr<const Eigenmodes> modes() const { return modes_; }

 protected:
  std::string array_key(const std::string& name) const override;
  std::vector<std::string> stored_array_names() const override;

 private:
  friend class Subject;
  friend class Eigenmodes;
  static std::shared_ptr<Operator> assemble(Json row, std::shared_ptr<Manifold> from, std::shared_ptr<Manifold> to,
                                            std::map<std::string, std::shared_ptr<const ArraySource>> sources);
  std::shared_ptr<Manifold> from_, to_;             // a made operator's manifolds
  std::shared_ptr<const Eigenmodes> modes_;
};

// THE KEY a measurement has as its id: "<selection id>/<measure>[/<field id>[/<rows' manifold id>]]"
std::string measurement_key(const std::string& selection_id, const std::string& measure, const std::string& field_id = "", const std::string& rows_on_id = "");

// THE STORED EIGENMODES of a surface (Manifold::eigenmodes), one object over the solve's stored nodes, nothing read beyond rows until an array is asked for.
class Eigenmodes : public std::enable_shared_from_this<Eigenmodes> {
 public:
  Eigenmodes(std::string stem, std::shared_ptr<Operator> eigenvectors, std::shared_ptr<Manifold> of);
  const std::string& stem() const { return stem_; }
  std::shared_ptr<Manifold> of() const { return of_; }                     // the surface it was asked of
  std::shared_ptr<Operator> eigenvectors() const { return eigenvectors_; } // [V + E + F x K]: the eigenvalue line to the triangulation's cells 0+1+2
  std::shared_ptr<Manifold> line() const;                                  // the eigenvalue line (mu, ascending)
  std::shared_ptr<Manifold> triangulation() const;                         // the intrinsic triangulation the solve is on
  std::shared_ptr<Manifold> surface() const;                               // the surface it was made from (a cortex's glued surface)
  std::shared_ptr<Field> eigenvalues() const;                              // `<stem>_eigenvalues` on the line (lambda = mu^2)
  std::shared_ptr<Field> kinds() const;
  std::shared_ptr<Manifold> chosen_modes(const std::string& kinds) const;   // the line of the modes of `kinds` (not "all"), kept: the mode end of a synthesis or analysis of those kinds
  std::vector<std::int64_t> kinds_codes() const;                           // the kinds labelling's code of each mode                                // `<stem>_kinds`: 0 exact, 2 coexact, a code a mode
  // {stem, modes (K), n_vertices, n_edges, n_faces, parameters (the solve's), options (its complex's: mollify, flip_eps, star1_floor), eigenvectors (id)}:
  // rows only
  Json properties() const;
  // the largest eigenvalue mu^2 (the line's two ends read: two values)
  double largest_eigenvalue() const;
  // THE SYNTHESIS (coefficients on the eigenvalue line → the surface's vertices) and THE ANALYSIS (back): made operators whose `linear()` is compute's mode
  // form (face::linear). `kinds`: exact, coexact, all, exact_and_constant (the constant then the exact modes: a surface field's coordinates); `normalisation`:
  // unit_mass or as_stored. Nothing is read here.
  std::shared_ptr<Operator> synthesis(const std::string& kinds = "exact_and_constant", const std::string& normalisation = "unit_mass") const;
  std::shared_ptr<Operator> analysis(const std::string& kinds = "exact_and_constant", const std::string& normalisation = "unit_mass") const;
  // What a reader made once from these modes (the basis a mode form reads), kept as long as this object, under the reader's key: made on the first ask
  std::shared_ptr<const void> kept(const std::string& key, const std::function<std::shared_ptr<const void>()>& make) const;

 private:
  std::shared_ptr<Operator> form(const std::string& which, const std::string& kinds, const std::string& normalisation) const;
  std::string stem_;
  std::shared_ptr<Operator> eigenvectors_;
  std::shared_ptr<Manifold> of_;
  mutable std::mutex kept_lock_;
  mutable std::map<std::string, std::shared_ptr<const void>> kept_;
};

// THE PRODUCT, an operation: the stored manifold of the factors' subject made by the product of the stored factors, in this order; when none is stored, or a factor
// is made, a RUNTIME product (made_by its factors; no row; its count of points the product of theirs). Refused: fewer than two factors, stored factors of different
// subjects, a factor itself made by a product (invalid_argument), several stored products of them (ambiguous). For selections: the stored one only (not_found).
std::shared_ptr<Manifold> product(const std::vector<std::shared_ptr<Manifold>>& factors);
std::shared_ptr<Selection> product(const std::vector<std::shared_ptr<Selection>>& factors);
// REGULAR CELLS: a product's top-cell edge lengths, each factor's axis spacing in a length unit, its own (a lattice in mm) or as a placement of it gives it
// (a time line placed by a speed: spacing x speed). {edges: [{factor, axis, length, unit}] (lengths in metres when the unit is a length; else in the one
// unit they share, null when they share none), regular: true when every edge has one length (relative 1e-9)}: with a placement whose speed makes c dt = h, a
// lattice x a time line is a regular (hypercube) complex. A factor neither of uniform spacing in a length nor placed: its edges null and regular false.
// Error(invalid_argument) for a manifold not made by a product, or a placement whose `from` is no factor of it. Nothing read.
Json regular_cells(const Manifold& product, const std::vector<std::shared_ptr<Operator>>& placements);
// Its inverse: the factors of a manifold (selection) made by a product, in order. Refused (invalid_argument) for one not made by a product.
std::vector<std::shared_ptr<Manifold>> factor(const std::shared_ptr<Manifold>& made);
std::vector<std::shared_ptr<Selection>> factor(const std::shared_ptr<Selection>& made);

}  // namespace nxr::io::classes
