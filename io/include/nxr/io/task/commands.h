// nxr-io — THE COMMANDS (docs/specs/2026-11-19-io-service.md, section 5): one library function a command of the command line's table (cli/command_table.cpp), the same
// function the command line, the Python binding and the WebAssembly binding call. Each takes a request whose members are the command's options (the long option with its
// dashes as underscores: `--registered-by` is `registered_by`; a C++ keyword takes a trailing underscore: `--default` is `default_`) and returns the command's result.
//
//   CommandResult r = task::show_dataset({"/data/cohort"});       // r.result: what `nxr-neuro show dataset --dataset /data/cohort` prints as its result line (without "stage")
//
// The io-only commands are here (datasets, subjects, packages, catalogues, `read dataset`); those that need compute (`create dataset --templates`, `create registration`,
// `read crossspectrum`, `query measurements`, `list recordings | kernels | results`) are in nxr/pipelines/face.h. A command is one unit: everything it stores, or nothing.
//
// Errors: a request the command refuses as given (an option's value, two options that exclude each other) is a `Refused` (the command line's usage error, exit 2);
// a data problem is an `nxr::io::Error` with its code. Progress goes to the optional `Progress` callback: the command line's JSON lines, and `{"stage": "note", "note": TEXT}`
// for a note the command line prints on stderr as `note: TEXT`.
#pragma once
#include "nxr/io/object_store.h"
#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>
#include <utility>
#include <string>
#include <vector>

#include "nxr/io/finder.h"
#include "nxr/io/manifold_grid.h"
#include "nxr/io/json_text.h"
#include "nxr/io/writer.h"

namespace nxr::io::task {

using Progress = std::function<void(const Json&)>;

/** a request refused as given; `bare`: the message stands alone (the command line prints `error: ...` without the command's name) */
struct Refused : std::invalid_argument {
  explicit Refused(const std::string& message, bool bare = false) : std::invalid_argument(message), bare(bare) {}
  bool bare = false;
};

/** an array handed back (where the command line writes an array to a file or prints its checksum): C order, `dtype` as the store names it, its bytes little-endian */
struct CommandArray {
  std::string name;
  std::string dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::uint8_t> bytes;
};
/** what a command gives back: its result object (the command line's `"stage": "result"` line without `stage`) and its arrays */
struct CommandResult {
  Json result = Json::object();
  std::vector<CommandArray> arrays;
};

/** An array a command takes: a .npy file by path (the command line's form), or an array in memory (the faces': Python and JavaScript hand their arrays over directly, with no
 *  temporary file). The name the producer records for it is the file's name, or the in-memory array's `name` (e.g. "values.npy"), never a path. A string converts to the file form. */
struct ArrayInput {
  std::string path;                      // the .npy file (when not in memory)
  bool in_memory = false;
  std::string name;                      // in memory: the name recorded as the input
  std::string dtype;                     // in memory: as the store names it (float32, float64, int8 to int64, uint8 to uint64, bool)
  std::vector<std::int64_t> shape;       // in memory: C order
  std::vector<std::uint8_t> bytes;       // in memory: the values of `dtype`, little-endian

  ArrayInput() = default;
  ArrayInput(std::string file) : path(std::move(file)) {}
  ArrayInput(const char* file) : path(file) {}
  static ArrayInput memory(std::string name, std::string dtype, std::vector<std::int64_t> shape, std::vector<std::uint8_t> bytes) {
    ArrayInput a;
    a.in_memory = true;
    a.name = std::move(name);
    a.dtype = std::move(dtype);
    a.shape = std::move(shape);
    a.bytes = std::move(bytes);
    return a;
  }
  /** the name a message and the producer record give it: the file's name (never its path), or the in-memory array's name */
  std::string label() const { return in_memory ? name : std::filesystem::path(path).filename().string(); }
};

// ---- datasets ----

/** `create dataset`: a catalogue of subject packages at `dataset` (the default form), or (`datastore` and `name`) the one-database dataset DATASTORE/NAME.
 *  The default subject of `templates` needs compute: nxr::pipelines::face::create_dataset. */
struct CreateDatasetRequest {
  std::optional<std::string> dataset, datastore, name, source_tool, source_protocol, source_path;
  std::optional<std::string> templates, default_, atlas_finest;   // the default subject (one-database form only)
  std::optional<std::vector<std::string>> lc_scales;               // quantities ("parts 16", "20 mm")
  std::optional<int> modes;
  std::optional<std::string> store_format;                         // "51" | "52"
  std::optional<std::string> template_ref, template_hash;          // a catalogue's template, fetched from a release: NAME@VERSION[:edition] and, optionally, its content hash
  std::vector<std::string> template_path;                          // where to look for it before NXR_TEMPLATE_PATH and the user setting
  std::string created_by;                                           // the producer stamp
};
CommandResult create_dataset(const CreateDatasetRequest& request, const Progress& progress = {});
// a dataset's template compared with a release (`migrate template`): the dry run only; applying it is not offered
struct MigrateTemplateRequest { std::string dataset, to; std::optional<std::string> template_hash; std::vector<std::string> template_path; bool dry_run = true; };
CommandResult migrate_template(const MigrateTemplateRequest& request);
/** the one-database form's checks (a name; the default subject's options need `templates`; the store format) and its options: shared by create_dataset and the face's
 *  templated form (`datastore` given, `dataset` not) */
CreateOptions one_database_options(const CreateDatasetRequest& request, const Progress& progress = {});

struct ListDatasetsRequest { std::string datastore; };
CommandResult list_datasets(const ListDatasetsRequest& request);

struct ShowDatasetRequest { std::string dataset; };
CommandResult show_dataset(const ShowDatasetRequest& request, const Progress& progress = {});

struct DeleteDatasetRequest { std::string datastore, name; };
CommandResult delete_dataset(const DeleteDatasetRequest& request);

struct RecoverDatasetRequest { std::string dataset; };
CommandResult recover_dataset(const RecoverDatasetRequest& request);

struct CompactDatasetRequest {
  std::string dataset;
  std::optional<std::string> subject;
  bool dry_run = false, no_shard = false, no_small_files = false;
};
CommandResult compact_dataset(const CompactDatasetRequest& request);

struct SplitDatasetRequest { std::string dataset, registered_by; bool dry_run = false; };
CommandResult split_dataset(const SplitDatasetRequest& request, const Progress& progress = {});

struct JoinDatasetRequest { std::string dataset; };
CommandResult join_dataset(const JoinDatasetRequest& request);

struct MigrateMeasurementsRequest { std::string dataset; bool dry_run = false, remove_statistics = false; };
CommandResult migrate_measurements(const MigrateMeasurementsRequest& request, const Progress& progress = {});
// Format 56 for a catalogue made before it (io/migrate.h `migrate_template_links`): every subject's link to the template undone, every database brought to 56.
struct MigrateTemplateLinksRequest { std::string dataset, registered_by; bool dry_run = false; };
CommandResult migrate_template_links(const MigrateTemplateLinksRequest& request, const Progress& progress = {});

// ---- subjects ----

struct CreateSubjectRequest {
  std::string dataset, name;
  std::string kind = "subject";            // subject | template (format 56: no group subject)
  std::string created_by;
};
CommandResult create_subject(const CreateSubjectRequest& request, const Progress& progress = {});

struct ListSubjectsRequest {
  std::string dataset;
  std::optional<std::vector<std::string>> subjects;   // by name or id (a catalogue)
  std::optional<std::string> where;                   // the participants filter (a catalogue)
};
CommandResult list_subjects(const ListSubjectsRequest& request, const Progress& progress = {});

struct ShowSubjectRequest { std::string dataset, subject; };
CommandResult show_subject(const ShowSubjectRequest& request, const Progress& progress = {});

struct DeleteSubjectRequest {
  std::string dataset, subject;
  /** one node instead of the subject: `CLASS:NAME` (class: manifold | field | selection | operator | statistic | dictionary), since names repeat across classes, or
   *  `measurement:SELECTION:MEASURE`: a selection's rows of one measure and the arrays only they name (the selection and its other measures stay); a store path, or a bare name held by one
   *  class only, is accepted too (a name several classes hold is refused, naming the CLASS:NAME forms). What the node owns goes with it (a manifold's geometry and topology, a field's arrays and measurements,
   *  a selection's members and weights array, and the operator a deleted field was made by when nothing else uses it); a node other nodes depend on is refused, naming them. */
  std::optional<std::string> node;
  /** with `node` only: the author the node must have been saved by (its `created_by`, as `add <class> --by` records it); a node another author saved is refused, naming its author, so a
   *  client deletes only what it saved. Absent: any node is deleted. */
  std::optional<std::string> by;
  /** with `node` = `measurement:SELECTION:MEASURE` only: which of the selection's rows of that measure (the field or the statistic they are of, the manifold
   *  their rows lie on); absent: every row of the measure on the selection */
  std::optional<std::string> of_field, of_statistic, rows_on;

  std::string created_by;
};
CommandResult delete_subject(const DeleteSubjectRequest& request);
/** which rows a `measurement:SELECTION:MEASURE` delete takes (DeleteSubjectRequest::of_field, of_statistic, rows_on) */
struct MeasurementWhich { std::optional<std::string> of_field, of_statistic, rows_on; };
/** `delete subject --node`'s work on an opened dataset (commands_delete.cpp); `by`: the author the node must have (DeleteSubjectRequest::by) */
CommandResult delete_node(DatasetWriter& ds, const std::string& subject, const std::string& node, const std::string& created_by, const std::optional<std::string>& by = std::nullopt,
                          const MeasurementWhich& which = {});

/** `delete object`: ONE STORED OBJECT of a subject, by its name or id, whatever class it is and wherever it is held (a row of the subject's tables, or the object store
 *  alone, as a pipeline's outputs are): its rows and its array files go together. What is made ONLY from it goes with it: its placement (the field of its positions), and the
 *  objects made from it and nothing else, which nothing else uses. Refused, with the reason and nothing deleted, while another object uses it: those are named, and deleted
 *  first by the caller. A name several classes hold is refused, naming the CLASS:NAME forms of `delete subject --node`. The result lists what was removed. */
struct DeleteObjectRequest {
  std::string dataset, subject, object, created_by;
};
CommandResult delete_object(const DeleteObjectRequest& request, const Progress& progress = {});

/** `read subject` (docs/specs/2026-11-20-data-layer-queries.md, 3.1): every node's DESCRIPTION, no arrays, as nxr-neuro's typed model: {schema: "nxr-neuro-subject@1", subject: {id, name, kind, template},
 *  manifolds, fields, selections, operators, statistics, dictionaries, spaces, acquisitions: [description...]} (only the `classes` asked for), each node named and nested, never a table row (docs/reference.md,
 *  "Queries over a dataset"); with `related`, `related`: [{subject, kind, relation, description}] for the subjects this one refers to (its template, the owners of the manifolds its operators map between
 *  and its fields lie on: a registration's source and target) */
/** What types a node: given a class (manifold | field | selection | operator | statistic) and io's description of the stored node, its TYPE as nxr-neuro's type system writes it (the JSON `compile`
 *  gives a value). io cannot depend on the type system, so the pipelines' face supplies it (nxr/pipelines/face.h `read_subject`, `list_class`); without one a description has `"type": null`. */
using NodeTyper = std::function<Json(const std::string& cls, const finder::Value& value)>;
struct ReadSubjectRequest {
  std::string dataset, subject;
  std::optional<std::vector<std::string>> classes;   // manifolds | fields | selections | operators | statistics | dictionaries | spaces | acquisitions; default: all
  bool related = false;
 
  NodeTyper typer;
};
CommandResult read_subject(const ReadSubjectRequest& request, const Progress& progress = {});

/** `list <class>` (3.2): the nodes of one class of a subject (`subject` is required for a catalogue; a one-database dataset lists every subject's, each row naming its own), `cls` one of
 *  manifolds | fields | selections | operators | statistics | dictionaries | spaces | acquisitions | jobs. Each row is the class's description (as in `read subject`) with its `subject` first, or only the
 *  `columns` asked for. `name`: the nodes whose name contains TEXT (case-insensitive); `kind`: a field's kind, a manifold's, selection's or operator's type or kind, a statistic's measure, a dictionary's scope, a space's
 *  geometry, a job's kind; `on`: the nodes that lie on the manifold of that name (a field on it or on a product of it, a selection on it, an operator from or to it, a statistic with an axis along it, the manifolds built on it).
 *  Ordered by name; `limit` rows a page, the `next` cursor (opaque, null at the end) given back as `after`. Result: {schema: "nxr-neuro-list@1", class, subject, rows, next}. */
struct ListClassRequest {
  std::string cls, dataset;
  std::optional<std::string> subject, name, kind, on, after;
  std::optional<std::int64_t> limit;
  std::optional<std::vector<std::string>> columns;
 
  NodeTyper typer;
};
CommandResult list_class(const ListClassRequest& request, const Progress& progress = {});

struct AddSurfaceRequest {
  std::string dataset, subject;
  std::string file;                        // the mesh file (the positional FILE); or empty and
  std::optional<ArrayInput> vertices, faces;   // the surface from arrays: vertices [n x 3] and faces [m x 3] (0-based), .npy files or in memory (both; then `name` is required)
  std::optional<std::string> name;
  double scale = 1.0;
  bool primary = false, no_primary = false;
  // 2026-11-29 (a source space as MNE's inverse indexes it): the coordinate system its positions are in (default scs), and its two hemispheres as COMPONENTS:
  // the first `left_vertices` vertices the left, the rest the right, stored as the template importer stores them (`<name>_1`, `<name>_2`)
  std::optional<std::string> coordinate_system;
  bool require_coordinate_system = false;   // the command line sets it: a frame left out is refused, never given the subject's reference frame silently (#425)
  std::optional<std::int64_t> left_vertices;
  // a reconstruction's registration sphere and parcellations, stored as a Brainstorm import stores them (SurfaceOptions.sphere, .atlases): the sphere
  // [n x 3] (vertex i of the sphere is vertex i: the sibling `<name>_sphere`); the parcellations' codes [atlases x n] (a level number a vertex) with
  // `atlases`, a JSON list of {family, levels: [names, level 0 first], colours: [[r, g, b] a level]} (the set `<name>_atlases`)
  std::optional<ArrayInput> sphere, atlas_codes;
  std::optional<std::string> atlases;
  std::optional<std::string> producer;     // JSON text: what the maker says of how it was made, added to the surface's producer record (as a field's `producer`)
  std::optional<std::string> id;           // the row's id when the maker already gave it one (no option: a face that makes an object before storing it, the session, passes it; it is kept); default: a new UUIDv7. An id the subject holds is refused
 
  std::optional<std::string> by;         // the author recorded as the node's created_by (`--by`); default: the program (`created_by`), which the producer record always names
  std::string created_by;
};
CommandResult add_surface(const AddSurfaceRequest& request, const Progress& progress = {});

/** `add grid`: A MANIFOLD'S GRID added to a surface or a graph manifold stored before grids were stored with it (Unit::grid; writer.h, ManifoldGrid): the grid is the
 *  caller's, made by the library that computes grids (the session's `store_grid_tree`). One unit: the arrays and the record, or nothing. */
struct AddGridRequest {
  std::string dataset, subject;
  std::string manifold;                    // by id or name
  ManifoldGrid grid;
  std::string created_by;
};
CommandResult add_grid(const AddGridRequest& request, const Progress& progress = {});

/** `add fibres`: a FIBRE BUNDLE computed elsewhere (a tractography, a synthetic bundle), stored exactly as the template importers store one (nxr::io::fibers::store_bundle: the
 *  `curve` manifold `<name>` at `fibre/<name>`, fibre-major points in the subject's SCS in metres, its producer record naming the points per fibre, the precision and the origin),
 *  so `tile_network` / `connectome` read it unchanged. `points` is [fibres x points x 3], or [fibres·points x 3] with `points_per_fibre`; float32 or float64, kept as given.
 *  The ends on a surface are not stored here (`tile_network` finds them). Refused: a name the subject already has, fewer than 2 points a fibre, a shape that is not one of these,
 *  integer or non-finite points. */
struct AddFibresRequest {
  std::string dataset, subject, name;
  ArrayInput points;
  std::optional<std::int64_t> points_per_fibre;   // with points [rows x 3]: the points of each fibre (rows a multiple of it)
  std::optional<std::string> origin;              // JSON text: the origin document (source, citation, licence, terms), copied into the producer record; none: no origin
  std::optional<std::string> source;              // the file or program the fibres came from (default: the points array's name)
  std::optional<std::string> comment;
  std::optional<std::string> producer;            // JSON text: what the maker says of how the fibres were made, added to the producer record
 
  std::optional<std::string> by;         // the author recorded as the node's created_by (`--by`); default: the program (`created_by`), which the producer record always names
  std::string created_by;
};
CommandResult add_fibres(const AddFibresRequest& request, const Progress& progress = {});

// ---- `add <class>`: what a user computed, stored as ONE unit (docs/specs/2026-11-19-io-service.md, 4.2) ----
// Each reads its arrays from .npy files or from memory (ArrayInput; C order, little-endian), keeps their precision (float32 stays float32), checks them against the manifold or selection they lie on
// (a refusal says what was expected), and stores one node through io's typed writes (task::Unit) with a producer record naming the command, the program, the input FILES'
// NAMES (never their paths) and the user's `description`. A name already used in the subject is refused unless `replace`: the old node is then moved aside, never deleted.
// Result: {class, name, id, path, (replaced: where the old one went)} and what the command checked (n, shape, dtype).

/** A WRITE IN PIECES (docs/specs/2026-11-20-data-layer-queries.md, 3.7): `add field` and `add statistic` in three steps that are ONE unit, for values too large to hand over at once.
 *  - `begin`: the full `shape` and the stored `dtype` (and the command's other options: name, manifold, value type, ...); everything the one-shot command checks is checked now. Result: {write, class, name, shape, dtype}.
 *  - `append` (with `write`): `values`, an array of the region's own shape, written at `region`, [start, stop) per axis (a region outside the shape, or one that overlaps one written, is refused).
 *  - `commit` (with `write`): every value of the shape must be written (the regions missing are named); the node is then stored by the one-shot command, as one unit.
 *  Until the commit nothing is in the subject: the pieces wait in the dataset's staging folder (`<dataset>/.writes/<write>/`, io's), invisible to every reader; `recover dataset` rolls an unfinished write back, as does the close of the
 *  handle that began it (and the next writable open, when the process that began it is gone). A write begun through a handle belongs to it. Through a handle `write` may be left out when the handle holds one unfinished write. */
struct PieceOptions {
  bool begin = false, append = false, commit = false;
  std::optional<std::string> write;                           // the write id (append, commit)
  std::optional<std::vector<std::int64_t>> shape;             // begin: the full shape of the values
  std::optional<std::string> dtype;                           // begin: the stored dtype (float32, float64, int8 to int64, uint8 to uint64, bool)
  std::optional<std::vector<std::array<std::int64_t, 2>>> region;   // append: [start, stop) per axis
  bool active() const { return begin || append || commit; }
};

/** `add field`: values [n] or [n x components...] on a manifold (n its vertices, or its edges or faces by `cell`), or with `time` [n x samples x components...] on the
 *  manifold and a time line (a time-resolved field, read back with `read field --from/--to | --all`) */
struct AddFieldRequest {
  std::string dataset, subject, name, manifold;
  ArrayInput values;                       // a .npy file, or in memory
  std::optional<std::string> time;         // a time line (by name): the field is time-resolved
  std::string value_type = "scalar";       // scalar · integer · complex · vector2 · vector3 · matrix3 · quaternion · hermitian3 (its components trail the element axes)
  std::string kind = "added";              // what its values are
  std::optional<std::string> unit, cell, derived_from, description;   // cell: "0" vertices (default), "1" edges, "2" faces
  std::optional<std::string> by_operator;  // the stored operator that made it (its lineage: a source estimate's inverse kernel), by name or id
  std::vector<std::string> contribution;   // SUBJECT:FIELD[:WEIGHT], repeatable: the fields a mapped field is made from (the subject each lies in, by name; the weight a number, default 1)
  std::optional<std::string> producer;     // JSON text: what the maker says of how it was made, added to the producer record
  bool replace = false;
  PieceOptions piece;                      // a write in pieces (`values` then is the region's, and absent at begin and commit)
  std::optional<std::string> id;           // the row's id when the maker already gave it one (no option: a face that makes an object before storing it, the session, passes it; it is kept); default: a new UUIDv7. An id the subject holds is refused
 
  std::optional<std::string> by;         // the author recorded as the node's created_by (`--by`); default: the program (`created_by`), which the producer record always names
  std::string created_by;
};
CommandResult add_field(const AddFieldRequest& request, const Progress& progress = {});

/** `keep object`: THE STORE AS THE WRITER. An object kept straight in the subject package's object store (store.sqlite): its record and the records of
 *  the objects it names that the store lacks (`records`, those first, the object last: what a made object's rows are in the memory store), its arrays
 *  (in memory, by part) written into the package's Zarr tree at `objects/<id>/<part>`, and its name in the subject's scope. For what schema 56 has no
 *  table for (a field on a labelling's lookup table: a measurement of its parts; a statistic). Refused: a package with no store, an array not given. */
struct KeepObjectRequest {
  std::string dataset, subject, name, id;
  std::vector<ObjectRecord> records;
  std::map<std::string, ArrayInput> arrays;   // by part
  std::string created_by;
  // written: its arrays written (each part's values in `arrays`); recipe: its rows and derivation only, no array written (its array rows describe the arrays it
  // would have, at the path it would have them; `arrays` may be empty): an unwritten input of a written object
  StoredState state = StoredState::written;
};
CommandResult keep_object(const KeepObjectRequest& request, const Progress& progress = {});

/** `keep homology`: a stored manifold's Betti numbers by rank (0 .. its rank) as its rows of the `homology` table, when it was stored without; on request, never at open.
 *  The same numbers again are nothing; different numbers are refused (a manifold's homology does not change). Refused: a package with no store, a manifold the store lacks. */
struct KeepHomologyRequest {
  std::string dataset, subject, manifold;
  std::vector<std::int64_t> betti;
};
CommandResult keep_homology(const KeepHomologyRequest& request, const Progress& progress = {});

/** `add selection`: a partition or set (a label per element, -1: none; `members`), a pick of elements in order (`indices`), or spans on a time line (`spans`: [k x 2] start,
 *  stop or [k x 3] start, stop, code; in the line's unit); `entries` name the labels (codes) 0, 1, ... */
struct AddSelectionRequest {
  std::string dataset, subject, name, manifold, type;   // type: partition | set | indices | spans
  std::optional<ArrayInput> members, indices, spans;   // the array of its type: a .npy file, or in memory
  std::vector<std::string> entries;
  std::optional<std::string> description;
  std::optional<std::string> of_field;     // the field (a recording) an indices selection belongs to, by name or id
  std::optional<ArrayInput> weights;       // one weight a member [members], float32 or float64
  std::optional<std::string> id;           // the row's id when the maker already gave it one (no option: a face that makes an object before storing it, the session, passes it; it is kept); default: a new UUIDv7. An id the subject holds is refused
  std::optional<std::string> producer;     // JSON text, added to the producer record
  bool replace = false;
 
  std::optional<std::string> by;         // the author recorded as the node's created_by (`--by`); default: the program (`created_by`), which the producer record always names
  std::string created_by;
};
CommandResult add_selection(const AddSelectionRequest& request, const Progress& progress = {});

/** `add statistic`: values on named axes, each running along a manifold (`axes`: NAME:MANIFOLD, one an axis, in order), of a field (`of_field`) or computed elsewhere (detached) */
struct AddStatisticRequest {
  std::string dataset, subject, name, measure, method;
  ArrayInput values;
  std::vector<std::string> axes;           // NAME:MANIFOLD
  std::string value_type = "scalar";
  std::optional<std::string> of_field, partition, unit, description;
  std::optional<std::string> producer;     // JSON text: what the maker says of how it was made (a group statistic's members, their ids and hashes), added to the producer record
  std::optional<std::string> declare;      // JSON text {measure: {description, unit_rule?}, method: {description}}: what a measure or method the registry does not know IS (required for one)
  bool replace = false;
  PieceOptions piece;                      // a write in pieces, as add field's
 
  std::optional<std::string> by;         // the author recorded as the node's created_by (`--by`); default: the program (`created_by`), which the producer record always names
  std::string created_by;
};
CommandResult add_statistic(const AddStatisticRequest& request, const Progress& progress = {});

/** `add measurements`: one value a member of a selection for each measure ([members], in member order; stored as measurement rows, float64), of a field (or the members' own) */
struct AddMeasurementsRequest {
  std::string dataset, subject, selection;
  std::optional<std::string> field, unit;
  std::vector<std::string> measure;        // MEASURE=FILE.npy (in pieces: the ONE measure's name at begin)
  std::vector<std::pair<std::string, ArrayInput>> measure_arrays;   // MEASURE and its values given as arrays (in memory, or a file): after `measure`
  std::vector<std::string> declare;        // JSON text, one a measure: {name, merge, form?, unit?, weight?, description?} (measures.h MeasureDeclaration); required for a measure the registry does not know
  std::optional<std::string> producer;     // JSON text: what the maker says of how the values were made, added to the producer record each row keeps
  std::optional<std::string> rows_on;      // an array a member: the manifold its rows lie on, by name (a hemisphere, an eigen line): two manifolds' arrays of one measure stay apart (issue #264)
  bool replace = false;
  PieceOptions piece;                      // a write in pieces of ONE measure: begin (--measure NAME, --shape, --dtype), append (a region of its values), commit
 
  std::optional<std::string> by;         // the author recorded as the node's created_by (`--by`); default: the program (`created_by`), which the producer record always names
  std::string created_by;
};
CommandResult add_measurements(const AddMeasurementsRequest& request, const Progress& progress = {});

/** `add operator`: a linear map from one manifold to another, dense (`values` [to x from]) or sparse CSR (`data`, `indices`, `indptr`: scipy.sparse's arrays, rows the
 *  `to` manifold's elements, columns the `from` manifold's).
 *  A TRANSITION between two coordinate systems of the subject, as the importers store one (kind `transition`): `from_coordinate_system` and `to_coordinate_system`, each `SPACE:NAME`
 *  (`head:scs`), given together, and `values` ONE affine [3 x 4] (the rotation, scale and shear in its first three columns, the translation in the fourth): the TO system's numbers are
 *  `values` applied to `[x y z 1]` in the FROM system's numbers. `from_manifold` stays required (the operator row's domain: the manifold whose positions are in the FROM system, e.g. an
 *  image's volume); `to_manifold` is optional; the matrix is not checked against the manifolds' sizes; `kind` defaults to `transition`. */
struct AddOperatorRequest {
  std::string dataset, subject, name, from_manifold, to_manifold;   // to_manifold: empty only for a transition
  std::string kind = "added";              // what the operator is (`transition` when the coordinate systems are given and the kind is left at its default)
  std::optional<ArrayInput> values, data, indices, indptr;
  std::optional<std::string> description;
  // `layout analytic`: an operator stored by its method (`method`, its `params` as JSON text) and no matrix; `from_selection`: the selection of the from manifold it reads, by name or id
  std::optional<std::string> layout, method, params, from_selection;
  std::optional<std::string> from_coordinate_system, to_coordinate_system;   // a transition's two systems, `SPACE:NAME` (both or neither)
  // what an inverse kernel, a forward model, a noise covariance or a whitener needs (as `import inverse` stores them, 2026-11-29): `to_selection` the members
  // of the to manifold its rows are (channels -> channels: both ends a pick); `from_value_type` / `to_value_type` scalar | vector3 (a free kernel's rows are
  // x y z a source: [3 V x channels]); `acquisition` the acquisition it belongs to (by label, made when new); `inverts` the operator it is the regularized
  // inverse of (a kernel of its forward model)
  std::optional<std::string> to_selection, from_value_type, to_value_type, acquisition, inverts;
  // `to_cell`: the CELLS of the to manifold its rows are, ranks joined by + in rank order ("0+1+2": vertices, then edges, then faces; an eigensolve's mixed forms,
  // as `eigenmodes` stores them); default "0" (its vertices)
  std::optional<std::string> to_cell;
  std::optional<std::string> id;           // the row's id when the maker already gave it one (no option: a face that makes an object before storing it, the session, passes it; it is kept); default: a new UUIDv7. An id the subject holds is refused
  std::optional<std::string> producer;     // JSON text: what the maker says of how it was made, added to the producer record
  bool replace = false;
 
  std::optional<std::string> by;         // the author recorded as the node's created_by (`--by`); default: the program (`created_by`), which the producer record always names
  std::string created_by;
};
CommandResult add_operator(const AddOperatorRequest& request, const Progress& progress = {});

/** `add points`: a manifold of points, positions [n x 3] (in `coordinate_system`, default scs) or one coordinate each [n] (default: a line of its own name) */
struct AddPointsRequest {
  std::string dataset, subject, name;
  ArrayInput positions;
  std::optional<std::string> coordinate_system, description;
  bool require_coordinate_system = false;   // the command line sets it: positions [n x 3] with no frame are refused, never given the subject's reference frame silently (#425)
  std::optional<std::string> id;           // the row's id when the maker already gave it one (the session's made points); an id the subject holds is refused
  bool replace = false;
 
  std::optional<std::string> by;         // the author recorded as the node's created_by (`--by`); default: the program (`created_by`), which the producer record always names
  std::string created_by;
};
CommandResult add_points(const AddPointsRequest& request, const Progress& progress = {});

/** `add volume`: a lattice of `shape` voxels (three positive counts) placed in millimetres by `voxel_to_mm` (4 x 4, 16 numbers row-major, last row 0 0 0 1; from `voxel_to_mm_values`
 *  or the array `voxel_to_mm` ([16] or [4 x 4]); neither: the identity). Its axes are named `axes` (default i, j, k). It stores the manifold alone, in the form the MRI importer stores
 *  a volume's; the values of its voxels are fields on it ([i*j*k], first axis fastest as stored). */
struct AddVolumeRequest {
  std::string dataset, subject, name;
  std::vector<std::int64_t> shape;
  std::optional<ArrayInput> voxel_to_mm;
  std::vector<double> voxel_to_mm_values;
  std::vector<std::string> axes;           // three names; empty: i, j, k
  std::optional<std::string> coordinate_system, description;   // the frame the transform leads to, by name (recorded)
  std::optional<std::string> id;           // the row's id when the maker already gave it one (the session's made volume); an id the subject holds is refused
  bool replace = false;

  std::optional<std::string> by;         // the author recorded as the node's created_by (`--by`); default: the program (`created_by`), which the producer record always names
  std::string created_by;
};
CommandResult add_volume(const AddVolumeRequest& request, const Progress& progress = {});

/** `add line`: a closed-form line, `n` points `spacing` apart from `origin`, in `unit`; `dimension` time (a clock in s: a time line fields can be time-resolved on), frequency, ... */
struct AddLineRequest {
  std::string dataset, subject, name;
  std::optional<std::int64_t> n;           // the points of an evenly spaced line (not with `coordinates`)
  std::optional<double> spacing, origin;   // its step (required with `n`) and first coordinate (default 0)
  std::string unit, dimension = "time";    // with `coordinates` the dimension is named: `eigenvalue` (a spectrum, the one unevenly spaced line the layout places)
  std::optional<ArrayInput> coordinates;   // a line whose points are NOT evenly spaced: [n] float32 or float64, strictly increasing, in `unit`
  std::optional<ArrayInput> kinds;         // with `coordinates`: one integer code a point [n]
  bool replace = false;
  std::optional<std::string> id;           // the row's id when the maker already gave it one (no option: a face that makes an object before storing it, the session, passes it; it is kept); default: a new UUIDv7. An id the subject holds is refused
 
  std::optional<std::string> by;         // the author recorded as the node's created_by (`--by`); default: the program (`created_by`), which the producer record always names
  std::string created_by;
};
CommandResult add_line(const AddLineRequest& request, const Progress& progress = {});

/** `add product`: the product manifold of stored factors in axis order (a line over time, a surface over time) under `name`; refused when a factor does not exist, or the name is used */
struct AddProductRequest {
  std::string dataset, subject, name;
  std::vector<std::string> factors;        // the manifolds, by name or id, two or more (A,B on the command line)
  std::optional<std::string> id;           // the row's id when the maker already gave it one (no option: a face that makes an object before storing it, the session, passes it; it is kept); default: a new UUIDv7. An id the subject holds is refused
 
  std::optional<std::string> by;         // the author recorded as the node's created_by (`--by`); default: the program (`created_by`), which the producer record always names
  std::string created_by;
};
CommandResult add_product(const AddProductRequest& request, const Progress& progress = {});

/** `add dictionary`: a dictionary of codes (scope dataset or subject) from `entries`, JSON text or the path of a JSON file: a list of {code, name, label, colour "#rrggbb", description, params};
 *  codes unique, every colour #rrggbb. `subject` opens the unit (required for a subject scope, and for a catalogue); one that exists is refused. */
struct AddDictionaryRequest {
  std::string dataset, name, scope, entries;
  std::optional<std::string> subject, description;
 
  std::optional<std::string> by;         // the author recorded as the node's created_by (`--by`); default: the program (`created_by`), which the producer record always names
  std::string created_by;
};
CommandResult add_dictionary(const AddDictionaryRequest& request, const Progress& progress = {});

/** `edit dictionary`: one entry (`entry` its code: its name, label, colour, description, params), or every entry (`entries`, as in add dictionary, with `replace`: the codes a selection reads stay).
 *  A dictionary of the subject is found first, else the dataset's; the app's are not edited. */
struct EditDictionaryRequest {
  std::string dataset, name;
  std::optional<std::string> subject;
  std::optional<std::int64_t> entry;
  std::optional<std::string> name_of, label, colour, description, params, entries;
  bool replace = false;
 
  std::string created_by;
};
CommandResult edit_dictionary(const EditDictionaryRequest& request, const Progress& progress = {});

/** `edit manifold`: its label, description and primary flag (`primary` "yes" | "no"); making a surface primary clears the previous one of the subject in the same unit */
struct EditManifoldRequest {
  std::string dataset, subject, name;
  std::optional<std::string> primary, label, description;
 
  std::string created_by;
};
CommandResult edit_manifold(const EditManifoldRequest& request, const Progress& progress = {});

/** `edit operator`: a PROJECTOR's status, "0" (inactive) or "1" (active): which projectors `active` applies (a reading, a run, the inverse's default). Recorded in the operator's provenance
 *  (`producer_json.edits`: by, when, the note, the status before and after); reversible, nothing deleted. Another kind of operator is refused. */
struct EditOperatorRequest {
  std::string dataset, subject, name;
  std::optional<std::string> status, note, by;
 
  std::string created_by;
};
CommandResult edit_operator(const EditOperatorRequest& request, const Progress& progress = {});

// ---- subject packages and the catalogue ----

struct CreatePackageRequest { std::string package, name, home_dataset; std::string kind = "subject"; std::string created_by; };
/** {package, subject_id, content_hash} (the command line prints the first two, then the content hash, as two result lines) */
CommandResult create_package(const CreatePackageRequest& request);

struct VerifyPackageRequest { std::string package; bool rehash = false; };
/** {ok, content_hash, problems}; the command line exits 1 when not ok. `rehash`: first write the record from the package as it is (a package changed outside a writer: a
 *  writer that writes nothing does not hash it again) */
CommandResult verify_package(const VerifyPackageRequest& request);

struct ShowPackageRequest { std::string package; };
CommandResult show_package(const ShowPackageRequest& request);

struct RegisterPackageRequest {
  std::string dataset, registered_by;
  std::vector<std::string> package;        // the packages, or `scan`
  bool scan = false, replace = false;
  bool renumber_vocabulary = false;        // a package whose shared vocabulary disagrees with the dataset's is renumbered by name (recorded in it), not refused
};
/** {results: [{package, name, outcome, reason, renumbered}]}; the command line exits 1 when one is refused */
CommandResult register_package(const RegisterPackageRequest& request);

struct ListMembersRequest { std::string dataset; };
CommandResult list_members(const ListMembersRequest& request);

struct CreateIndexRequest { std::string dataset; bool force = false; };
CommandResult create_index(const CreateIndexRequest& request);

struct ReleaseTemplateRequest { std::string package, name, template_version, released_by, into; };
CommandResult release_template(const ReleaseTemplateRequest& request);

struct ReleaseRedistributableRequest { std::string package, into, released_by; };
CommandResult release_redistributable(const ReleaseRedistributableRequest& request);

struct ListTemplatesRequest { std::vector<std::string> templates; };
CommandResult list_templates(const ListTemplatesRequest& request);

struct CreateTemplateRequest {
  std::string recipe, sources, package;
  std::optional<std::string> name, home_dataset, hcp_trk, hcp_end_surface;
  std::optional<double> max_end_distance;
  std::optional<int> hcp_points;
  bool cortex_mask = false, scalp = false, accept_unlisted_sources = false;
  std::optional<std::vector<std::string>> surface, parcellation;
  std::string created_by;
};
CommandResult create_template(const CreateTemplateRequest& request);

// ---- reading ----

/** `read dataset`: without `array`, the subjects and every array the rows name (shape, dtype, CRC-32 of the decoded little-endian bytes); with it, that array (or `region`
 *  of it, [lo, hi) per axis): its shape, dtype and checksum in the result and its bytes in `arrays`; `out` writes the bytes to that file as the command does. */
struct ReadDatasetRequest {
  std::string folder;                                        // the dataset folder (the positional FOLDER)
  std::optional<std::array<std::string, 2>> array;           // the subject's name and the array's path inside the subject
  std::vector<std::array<std::int64_t, 2>> region;           // per axis [lo, hi); empty: whole
  std::optional<std::string> out;
};
/** without `array`: {subjects: [{name, path, kind}], arrays: [{subject, record, path, shape, dtype, checksum}]}; with it: {shape, dtype, checksum} and the array */
CommandResult read_dataset(const ReadDatasetRequest& request);

// ---- import (Brainstorm protocols; files in the field's formats into a subject package; BIDS; participants) ----

/** `import list PROTOCOL`: {root, subjects} (the command line prints it as its `"stage": "protocol"` line) */
struct ImportListRequest { std::string protocol; };
CommandResult import_list(const ImportListRequest& request);

/** `import scan PROTOCOL`: {kind, root, [wrote], the counts, view}; `summary`: the view left out (the counts only); `out` writes the view as JSON (`prefer`: protocol.mat | walk) */
struct ImportScanRequest { std::string protocol; std::optional<std::string> prefer, out; bool summary = false; };
CommandResult import_scan(const ImportScanRequest& request);

/** `import subject` · `import template` · `import group` · `import templates`: a Brainstorm subject, template or group, or the templates folder, into a one-database dataset */
struct ImportSubjectRequest { std::string protocol, subject, dataset; std::optional<double> resample; std::string created_by; };
CommandResult import_subject(const ImportSubjectRequest& request, const Progress& progress = {});
struct ImportTemplateRequest { std::string protocol, dataset; std::optional<std::vector<std::string>> surface; std::string created_by; };
CommandResult import_template(const ImportTemplateRequest& request, const Progress& progress = {});
struct ImportGroupRequest { std::string protocol, dataset; std::string created_by; };
CommandResult import_group(const ImportGroupRequest& request, const Progress& progress = {});
struct ImportTemplatesRequest { std::string source, dataset; std::optional<std::string> subject, trk, surface; std::string created_by; };
CommandResult import_templates(const ImportTemplatesRequest& request);

/** `import condition PROTOCOL`: one Brainstorm condition as a session (the subject made if absent) */
struct ImportConditionRequest {
  std::string protocol, subject, condition, dataset;
  std::optional<std::string> surface, recording, channel_file;
  std::optional<double> resample;
  bool no_gain = false, all_surfaces = false, include_imported = false, no_raw = false;
  std::optional<std::vector<std::string>> extra_surface;
  // replace the samples of the condition's raw recording, already imported into the subject, in place (nxr::bst::replace_raw_timeseries), with `note` saying why
  bool replace_recording = false;
  std::optional<std::string> note;
  std::string created_by;
};
CommandResult import_condition(const ImportConditionRequest& request, const Progress& progress = {});

/** `import surface` (tess_*.mat files; progress: a `surface` line each) · `import mri` · `import inverse` · `import map` (a `map` line each) · `import resample` ·
 *  `import badsegments` · `import events`: into a subject of a dataset */
struct ImportSurfaceRequest { std::string dataset, subject; std::vector<std::string> file; std::optional<std::string> bst_root; std::string created_by; };
CommandResult import_surface(const ImportSurfaceRequest& request, const Progress& progress = {});
struct ImportMriRequest { std::string dataset, subject, anat; std::optional<std::vector<std::string>> only; std::string created_by; };
CommandResult import_mri(const ImportMriRequest& request, const Progress& progress = {});
struct ImportInverseRequest {
  std::string dataset, subject, file, acquisition, bst_root;
  std::optional<std::string> channels_id, surface_id, forward_id, name, channel_file;
 
  std::string created_by;
};
CommandResult import_inverse(const ImportInverseRequest& request, const Progress& progress = {});
/** `import covariance`: a Brainstorm study's own noise (noisecov_*.mat) or data (ndatacov_*.mat) covariance as a statistic of the condition's channels; the empty-room recording is not imported */
struct ImportCovarianceRequest {
  std::string protocol, dataset, subject, condition;
  std::string kind = "noise";                // noise | data
  std::optional<std::string> name;           // default <condition>_noise_covariance | <condition>_data_covariance
  bool replace = false;
 
  std::string created_by;
};
CommandResult import_covariance(const ImportCovarianceRequest& request, const Progress& progress = {});
struct ImportMapRequest {
  std::string dataset, subject, bst_root;
  std::vector<std::string> file;
  std::optional<std::string> acquisition, provenance;   // provenance: a JSON file recorded with each map
  bool replace = false;
 
  std::string created_by;
};
CommandResult import_map(const ImportMapRequest& request, const Progress& progress = {});
struct ImportResampleRequest { std::string dataset, subject, recording; double to = 0; std::optional<std::string> name; std::string created_by; };
CommandResult import_resample(const ImportResampleRequest& request, const Progress& progress = {});
struct ImportBadsegmentsRequest { std::string dataset, subject, from; bool replace = false; std::string created_by; };
CommandResult import_badsegments(const ImportBadsegmentsRequest& request, const Progress& progress = {});
using ImportEventsRequest = ImportBadsegmentsRequest;   // `from`: the protocol's data folder of the recording
CommandResult import_events(const ImportEventsRequest& request, const Progress& progress = {});

/** the origin of an imported file, as every file importer records it */
struct FileOrigin {
  std::optional<std::string> source_root;            // the recorded source is relative to it (default: the file's folder), never an absolute path
  std::optional<std::string> licence, attribution;   // default "unknown"
  bool anonymize = false;
};
/** `import recording` (FIF, EDF/BDF, BrainVision, EEGLAB, CTF, KIT; copied block by block, or linked `in_place`) into a subject package */
struct ImportRecordingRequest {
  std::string from, package;
  std::optional<std::string> name, acquisition, format, montage;
  FileOrigin origin;
  bool in_place = false;
};
CommandResult import_recording(const ImportRecordingRequest& request, const Progress& progress = {});
/** `import fif` (an MNE object file) · `import transform` (a head-to-MRI transform) */
struct ImportFifRequest {
  std::string from, package;
  std::optional<std::string> kind, name, acquisition, channels, recording, surface;
  FileOrigin origin;
};
CommandResult import_fif(const ImportFifRequest& request, const Progress& progress = {});
struct ImportTransformRequest { std::string from, package; std::optional<std::string> name, channels; };
CommandResult import_transform(const ImportTransformRequest& request, const Progress& progress = {});
/** `import nifti` · `import freesurfer` · `import gifti` · `import cifti` */
struct ImportNiftiRequest {
  std::string from, package;
  std::optional<std::string> name, kind, parcellation, label_names, field_kind, unit;
  FileOrigin origin;
};
CommandResult import_nifti(const ImportNiftiRequest& request, const Progress& progress = {});
struct ImportFreesurferRequest {
  std::string from, package;
  std::optional<std::string> name, orig, field_kind;
  std::optional<std::vector<std::string>> surfaces, annotations, overlays;
  FileOrigin origin;
};
CommandResult import_freesurfer(const ImportFreesurferRequest& request, const Progress& progress = {});
struct ImportGiftiRequest {
  std::string from, package;
  std::optional<std::string> name, kind, surface, parcellation, field_kind, unit;
  FileOrigin origin;
};
CommandResult import_gifti(const ImportGiftiRequest& request, const Progress& progress = {});
struct ImportCiftiRequest {
  std::string from, package;
  std::optional<std::string> name, left, right, parcellation, field_kind, unit;
  FileOrigin origin;
};
CommandResult import_cifti(const ImportCiftiRequest& request, const Progress& progress = {});

/** `create recording --synthetic`: sine waves plus noise from a seed, into a subject package through the recording importer */
struct CreateRecordingRequest {
  std::string package;
  bool synthetic = false;
  std::optional<std::string> name, acquisition;
  std::optional<std::int64_t> channels;
  std::optional<double> sfreq, duration, amplitude, noise;
  std::optional<std::uint64_t> seed;
  std::optional<std::vector<double>> frequency;
};
CommandResult create_recording(const CreateRecordingRequest& request, const Progress& progress = {});

/** `import bids`: a BIDS dataset (MEG, EEG, iEEG) into a new dataset of subject packages, with the participant variables */
struct ImportBidsRequest {
  std::string from, dataset;
  std::vector<std::string> subject;        // labels, with or without `sub-`; empty: every subject
  bool in_place = false, anonymize = false, no_participants = false;
  std::optional<std::string> registered_by;
  std::string created_by;                  // the default of registered_by
};
CommandResult import_bids(const ImportBidsRequest& request, const Progress& progress = {});

/** `copy nodes`: a subject's stored nodes from another package of the same subject (nxr/io/copy_nodes.h): each `manifold` of `from` and what goes with it, into the subject's
 *  package of `dataset`; nothing solved, every chunk checked against the source's digests; `dry_run` reports the plan */
struct CopyNodesRequest {
  std::string dataset, subject, from;
  std::vector<std::string> manifold;
  bool dry_run = false;
  std::string created_by;
};
CommandResult copy_nodes(const CopyNodesRequest& request, const Progress& progress = {});

/** `import participants` · `export participants`: the participant variables of a catalogue dataset from or to a TSV (and its JSON sidecar) */
struct ParticipantsRequest { std::string dataset, tsv; std::optional<std::string> sidecar; };

CommandResult import_participants(const ParticipantsRequest& request);
CommandResult export_participants(const ParticipantsRequest& request);

// ---- arrays and tables made outside (io/src/commands_import_data.cpp): what each IS in the four classes, stored through the `add` commands' writers ----

/** `import numpy`: a NumPy file (.npy, or named members of an .npz) on a manifold of a subject or the template. An array of numbers is a FIELD (its unit and its kind given: a
 *  data choice is never defaulted), a boolean array a SELECTION (a set whose one member is the elements that are true). The array's shape must fit the manifold (refused naming
 *  both, as `add field` refuses); an object (pickled) array is never read. The file's name and SHA-256 are in each node's producer and, in a subject package, its origin. */
struct ImportNumpyRequest {
  std::string dataset, subject, from, manifold;
  std::optional<std::string> name;               // a .npy: the name it is stored under (required)
  std::vector<std::string> key;                  // an .npz: the members to import, KEY or KEY=NAME (stored as NAME), repeatable (required: the user names which)
  std::optional<std::string> unit, kind;         // a field's unit and what its values are (both required for an array of numbers)
  std::string value_type = "scalar";             // as add field's: the components trail the element axis
  std::optional<std::string> cell, description;  // cell: "0" vertices (default), "1" edges, "2" faces
  FileOrigin origin;
  bool replace = false;
  std::string created_by;
};
CommandResult import_numpy(const ImportNumpyRequest& request, const Progress& progress = {});

/** `import regional-table`: one value a region and subject from a table made outside (a CSV or TSV file, a SQLite file's --query, or a tar archive's --member tables), stored
 *  as MEASUREMENTS on a parcellation (a Selection whose members are the regions, matched by name: an unknown name is refused, listed). Each --value COLUMN:UNIT[:MEASURE] is one
 *  measure (merge none); --where COLUMN=VALUE keeps the rows it holds. One subject (--subject) or every subject the table names that the dataset holds (--all-subjects). */
struct ImportRegionalTableRequest {
  std::string dataset, from, parcellation, subject_column, region_column;
  std::optional<std::string> subject;            // one subject's rows; or all_subjects
  bool all_subjects = false;
  std::vector<std::string> value;                // COLUMN:UNIT[:MEASURE], repeatable (required)
  std::vector<std::string> where;                // COLUMN=VALUE, repeatable
  std::optional<std::string> separator;          // a CSV's one-character separator (default: by the file's name: .tsv tab, else comma)
  std::optional<std::string> query;              // a SQLite file: the query whose rows are the table
  std::optional<std::string> member;             // a tar archive: the members' name pattern (* and ?)
  FileOrigin origin;
  bool replace = false;
  std::string created_by;
};
CommandResult import_regional_table(const ImportRegionalTableRequest& request, const Progress& progress = {});

/** `import subject-table`: a table made outside with ONE ROW A SUBJECT (participants, phenotypes, an index a subject: a CSV or TSV file, a SQLite file's --query, or a tar
 *  archive's --member tables) into the dataset's TEMPLATE: the subjects named are appended to its `subjects` manifold and stored as the group --group (a set: each subject its
 *  own member, in the table's order); each --value COLUMN:UNIT[:MEASURE] is a measure over the group (one value a subject, merge none); each --partition COLUMN (a category) a
 *  partition of the subjects named `<group> <column>`, a member a value (its dictionary). A subject the dataset does not hold is reported (`not_in_dataset`), not stored. */
struct ImportSubjectTableRequest {
  std::string dataset, from, group, subject_column;
  std::vector<std::string> value;                // COLUMN:UNIT[:MEASURE], repeatable
  std::vector<std::string> partition;            // COLUMN, repeatable
  std::optional<std::string> separator;          // a CSV's separator (default: by the file's name: .tsv tab, else comma)
  std::optional<std::string> query;              // a SQLite file: the query whose rows are the table
  std::optional<std::string> member;             // a tar archive: the members' name pattern (* and ?)
  FileOrigin origin;
  bool replace = false;
  std::string created_by;
};
CommandResult import_subject_table(const ImportSubjectTableRequest& request, const Progress& progress = {});

/** `import megqc`: a meg-qc archive's session metrics (its *_megqc.json member) as MEASUREMENTS of a recording as a whole: each numeric metric `megqc_<metric>` (merge none,
 *  --unit METRIC=UNIT) on the recording's span `<recording>_span` (one span over its time line, made once). */
struct ImportMegqcRequest {
  std::string dataset, subject, from, recording;
  std::optional<std::string> session;            // required when the file holds more than one
  std::vector<std::string> unit;                 // METRIC=UNIT, repeatable
  FileOrigin origin;
  bool replace = false;
  std::string created_by;
};
CommandResult import_megqc(const ImportMegqcRequest& request, const Progress& progress = {});

// ---- export (stored results as the field's standard files; the files are the command's purpose: the result names them) ----

/** what an export records of the command that made it (its provenance): the program's version, the command as given, its options */
struct ExportProvenance { std::string version, command; Json options = Json::object(); };
/** a series' time range, in seconds on the recording's clock: `from` and `to`, or `all`; none for a map */
struct ExportRange { std::optional<double> from, to; bool all = false; };

struct ExportGiftiRequest {
  std::string package, out;
  std::optional<std::string> field, labelling, kind, surface_unit;
  bool with_surface = false, hemispheres = false;
  ExportRange range;
  ExportProvenance provenance;
};
CommandResult export_gifti(const ExportGiftiRequest& request, const Progress& progress = {});
struct ExportTsvRequest {
  std::string package, out;
  std::optional<std::string> statistic, partition, field;
  std::optional<std::vector<std::string>> measures;
  ExportProvenance provenance;
};
CommandResult export_tsv(const ExportTsvRequest& request, const Progress& progress = {});
/** a source estimate (`field`: -lh.stc, -rh.stc) or a covariance statistic (`covariance`: -cov.fif); `forward` and `inverse` are refused, saying why */
struct ExportFifRequest {
  std::string package, out;
  std::optional<std::string> field, covariance, forward, inverse;
  ExportRange range;
  ExportProvenance provenance;
};
CommandResult export_fif(const ExportFifRequest& request, const Progress& progress = {});
struct ExportBidsDerivativesRequest {
  std::string package, out, results;
  std::optional<std::string> space, session, task, run, measurements;
  bool with_surface = false, stc = false;
  ExportRange range;
  ExportProvenance provenance;
};
CommandResult export_bids_derivatives(const ExportBidsDerivativesRequest& request, const Progress& progress = {});

}  // namespace nxr::io::task
