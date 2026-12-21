// nxr-io — OBJECT FILES: each of the four classes (manifold, field, selection, operator) saved to and opened from a file of its own, with no subject and no
// database: the general toolbox's own file format, under any container.
//
//   save_object(*field, "rest.field.zarr");                 // its arrays, then its rows; its manifold embedded (a child object file) unless told otherwise
//   auto f = open_object("rest.field.zarr");                // the same field: made from its rows, its arrays read lazily from the file (nothing read here)
//   auto folder = ObjectFolder::open("objects/");           // the index of a folder of object files (each file's zarr.json only, no array)
//   folder->list("field", {{"dataset", "omega"}});           // rows filtered by class and grouping labels
//   auto g = folder->open(id);                               // an object of the folder, what it names found through the same index
//
// AN OBJECT FILE is a Zarr v3 group (a folder): its zarr.json attributes hold the object's rows under `nxr_object`, its arrays are the group's child
// arrays under the object's own array names (a surface's positions and faces, a field's values, a sparse operator's data, indices, indptr). No SQLite
// inside one object. `nxr_object`:
//   format "nxr-object", format_version 1; class; id; name; content_hash ("sha256:<hex>");
//   description   the object's description (Subject::describe, stored false): row, own, names, factors, made relations by id, arrays {name: {dtype, shape}};
//   records       its store rows (ObjectRecord as JSON, object_record_json) and those of what it names that are no object file of their own (a manifold's
//                 placement field, its frame, a labelling's lookup table): what each names before it, the object's own record last;
//   references    {relation: {id, class, content_hash, embedded}}: the objects it relates to that are object files of their own (a field's or a selection's
//                 `manifold`; an operator's `from` and `to`); `embedded` the child group's key that holds the embedded copy, null when only named;
//   labels        grouping labels {dataset, container, subject, ...}: strings for filtering; nothing depends on them.
// THE CONTENT HASH: SHA-256 of the canonical JSON (identity.h) of {class, own, the row without names, ids and times, the references' content hashes,
// each array's {dtype, shape, sha256 of its C-order little-endian bytes}}: names and ids never enter it. The array digests are made as the bytes are
// written, once; opening never reads an array to hash it (`verify_object` recomputes on request).
// OPENING reads one zarr.json, opens what it embeds, finds what it only names through the resolver (by id, then by content hash), keeps the records in
// the process's memory store (made_objects.h; idempotent), and makes the instance from its description (Subject::made_from) with one FILE SOURCE per
// array: its dtype and shape from the description, its bytes read by region through io's reader at the first read. Nothing reads an array to learn a
// kind, a count or a shape. An opened object is not `stored()` (it is in no subject's store); the session takes it as a made object.
// Names (object file, the extensions, object folder) are PROVISIONAL.
#pragma once
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "nxr/io/classes/classes.h"
#include "nxr/io/json_text.h"

namespace nxr::io {
struct ObjectRecord;
}

namespace nxr::io::classes {

constexpr const char* kObjectFileFormat = "nxr-object";
constexpr int kObjectFileVersion = 1;

// the extension of a class's object file (PROVISIONAL): ".manifold.zarr", ".field.zarr", ".selection.zarr", ".operator.zarr"
std::string object_file_extension(const std::string& cls);

struct SaveOptions {
  bool embed = true;           // a field's, selection's or operator's manifolds written inside its file (child groups), else only named
  Json labels = Json::object();   // grouping labels {name: text}, for filtering an index
  bool replace = false;        // an existing file at the path is replaced (else refused)
};

// SAVE an object to an object file at `path` (a folder). Returns its `nxr_object` attributes as written. Refused (Error): an object whose rows are in no
// store of this process (a stored object of a one-database dataset), an existing path without `replace` (with it, the file is rewritten from the object as it is, made or opened from that very file).
// It then adds the file to the folder's `index.json` (below).
Json save_object(const Node& object, const std::filesystem::path& path, const SaveOptions& options = {});

// THE FOLDER'S LISTING FOR A READ-ONLY STORE OVER HTTP: `index.json` beside the object files, {format "nxr-folder-index", format_version 1, entries [{name, kind
// "directory"}]}: the object files (groups with a zarr.json) directly in the folder, sorted. A static server has no directory listing; a store over HTTP reads this
// file instead (the WebAssembly face's `httpFolder`). `save_object` adds the saved file's row to it (it reads the index and never lists the folder);
// `write_folder_index` makes it, by listing the folder it is given, for a folder of object files that were saved without it.
constexpr const char* kFolderIndexFile = "index.json";
constexpr const char* kFolderIndexFormat = "nxr-folder-index";
void write_folder_index(const std::filesystem::path& folder);

// What finds an object a file only names: by id, else by content hash; null when it is not known.
using Resolver = std::function<std::shared_ptr<Instance>(const std::string& id, const std::string& content_hash)>;

// OPEN the object file at `path`. Error(not_found): a named object the resolver does not find (its class, id and content hash named);
// Error(invalid_argument): not an object file, or another format version.
std::shared_ptr<Node> open_object(const std::filesystem::path& path, const Resolver& resolve = {});

// The attributes (`nxr_object`) of an object file: one small file read.
Json read_object_attributes(const std::filesystem::path& path);

// RECOMPUTE an object file's content hash from its bytes (on request): {content_hash (recorded), recomputed, same}.
Json verify_object(const std::filesystem::path& path);

// An ObjectRecord as JSON and back (the `records` of an object file).
Json object_record_json(const ObjectRecord& record);
ObjectRecord object_record_from_json(const Json& json);

// A FOLDER OF OBJECT FILES and its INDEX: one row a file found directly in the folder, read from each file's zarr.json only.
class ObjectFolder : public std::enable_shared_from_this<ObjectFolder> {
 public:
  static std::shared_ptr<ObjectFolder> open(const std::filesystem::path& folder);
  const std::filesystem::path& folder() const { return folder_; }
  // the index rows: {path, class, id, name, content_hash, labels, kind (a manifold's), value_type (a field's), references {relation: {id, content_hash}}}
  const std::vector<Json>& rows() const { return rows_; }
  // rows of a class (empty: any) whose labels include every one of `labels`
  std::vector<Json> list(const std::string& cls = "", const Json& labels = Json::object()) const;
  // the index row of an object by id, else by content hash, else by name (one); nothing when none
  std::optional<Json> find(const std::string& id_or_hash_or_name) const;
  // OPEN an object of the folder (by id, content hash or name): one instance per id while the folder is held; what it names found through the index
  std::shared_ptr<Node> open_object(const std::string& id_or_hash_or_name);

 private:
  std::filesystem::path folder_;
  std::vector<Json> rows_;
  std::map<std::string, std::size_t> by_id_, by_hash_;
  std::map<std::string, std::shared_ptr<Node>> opened_;
};

}  // namespace nxr::io::classes
