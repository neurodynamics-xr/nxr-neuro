// Object files (nxr/io/classes/object_file.h): one object of the four classes in a Zarr v3 group of its own, its rows in the group's attributes.
#include "nxr/io/classes/object_file.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <numeric>
#include <fstream>
#include <mutex>
#include <set>

#include "nxr/io/array_reader.h"
#include "nxr/io/array_writer.h"
#include "nxr/io/classes/made_objects.h"
#include "nxr/io/errors.h"
#include "nxr/io/hash.h"
#include "nxr/io/identity.h"
#include "nxr/io/object_store.h"
#include "nxr/io/store.h"
#include "nxr/io/types.h"

namespace fs = std::filesystem;

namespace nxr::io::classes {

namespace {

constexpr const char* kAttributes = "nxr_object";

// the relations a class names other objects by (Subject::describe's `made`), each a manifold that is an object file of its own
const std::vector<std::string>& relations_of(const std::string& cls) {
  static const std::vector<std::string> on{"manifold"}, ends{"from", "to"}, none;
  if (cls == "field" || cls == "selection") return on;
  if (cls == "operator") return ends;
  return none;
}

// a member of a JSON object, a copy kept alive for a loop over its items (items() of a temporary dies before the loop, C++17)
Json member(const Json& j, const char* key) { return j.is_object() && j.contains(key) && j[key].is_object() ? j[key] : Json::object(); }

// holds a JSON object for a range-for over its items
struct Items {
  Json held;
  explicit Items(Json j) : held(std::move(j)) {}
  auto begin() { return held.items().begin(); }
  auto end() { return held.items().end(); }
};

Json group_document(const Json& attributes) { return Json{{"zarr_format", 3}, {"node_type", "group"}, {"attributes", attributes}}; }

// AN ARRAY OF AN OBJECT FILE: its dtype and shape as the file's description gives them (nothing read), its bytes read by region at the first read.
// RESIDENT ONCE READ WHOLE: a read of the whole array keeps its bytes, and every later read (whole or a region) is served from them, never from the store
// again (an operation applied many times to an opened mesh reads it once); they are released with the object (the source dies with it). A read of a
// region alone is not kept (a recording is streamed by regions).
class FileSource final : public ArraySource {
 public:
  FileSource(std::shared_ptr<const FolderStore> store, std::string key, std::string dtype, std::vector<std::int64_t> shape)
      : store_(std::move(store)), key_(std::move(key)), dtype_(std::move(dtype)), shape_(std::move(shape)) {}
  std::vector<std::int64_t> shape() const override { return shape_; }
  std::string dtype() const override { return dtype_; }
  std::vector<std::uint8_t> read(const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) const override {
    bool whole = start.size() == shape_.size() && stop.size() == shape_.size();
    for (std::size_t a = 0; whole && a < shape_.size(); ++a) whole = start[a] == 0 && stop[a] == shape_[a];
    {
      std::lock_guard<std::mutex> hold(resident_lock_);
      if (resident_) return whole ? *resident_ : region_of(*resident_, start, stop);
    }
    std::call_once(opened_, [&] { reader_ = std::make_unique<ArrayReader>(ArrayReader::open(store_, key_)); });
    std::vector<std::uint8_t> bytes = reader_->read(start, stop);
    if (whole) {
      std::lock_guard<std::mutex> hold(resident_lock_);
      if (!resident_) resident_ = std::make_shared<const std::vector<std::uint8_t>>(bytes);
    }
    return bytes;
  }
  bool in_memory() const override { return false; }

 private:
  // a region of the resident bytes (C order), the rows of the first axis that differ copied in runs of the last axis
  std::vector<std::uint8_t> region_of(const std::vector<std::uint8_t>& all, const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) const {
    const std::size_t rank = shape_.size();
    if (start.size() != rank || stop.size() != rank) throw std::invalid_argument("FileSource: a region of " + std::to_string(rank) + " axes");
    for (std::size_t a = 0; a < rank; ++a)
      if (start[a] < 0 || stop[a] > shape_[a] || start[a] > stop[a]) throw std::invalid_argument("FileSource: a region outside the array");
    const std::size_t item = rank == 0 ? all.size() : all.size() / static_cast<std::size_t>(std::max<std::int64_t>(1, std::accumulate(shape_.begin(), shape_.end(), std::int64_t{1}, std::multiplies<>())));
    if (rank == 0) return all;
    std::int64_t count = 1;
    for (std::size_t a = 0; a < rank; ++a) count *= stop[a] - start[a];
    std::vector<std::uint8_t> out(static_cast<std::size_t>(count) * item);
    if (count == 0) return out;
    const std::size_t run = static_cast<std::size_t>(stop[rank - 1] - start[rank - 1]) * item;
    std::vector<std::int64_t> at(start.begin(), start.end());
    std::size_t o = 0;
    while (true) {
      std::int64_t flat = 0;
      for (std::size_t a = 0; a < rank; ++a) flat = flat * shape_[a] + at[a];
      std::memcpy(out.data() + o, all.data() + static_cast<std::size_t>(flat) * item, run);
      o += run;
      std::size_t a = rank - 1;
      while (a-- > 0) {
        if (++at[a] < stop[a]) break;
        at[a] = start[a];
      }
      if (a == static_cast<std::size_t>(-1)) break;
    }
    return out;
  }
  std::shared_ptr<const FolderStore> store_;
  std::string key_, dtype_;
  std::vector<std::int64_t> shape_;
  mutable std::once_flag opened_;
  mutable std::unique_ptr<ArrayReader> reader_;
  mutable std::mutex resident_lock_;
  mutable std::shared_ptr<const std::vector<std::uint8_t>> resident_;
};

// THE CONTENT HASH (object_file.h): names, ids and times never enter it
std::string content_hash_of(const Json& description, const Json& references, const Json& array_digests) {
  std::set<std::string> ids{description.value("id", std::string())};
  for (const auto& [rel, r] : references.items()) ids.insert(r.value("id", std::string()));
  Json row = Json::object();
  for (const auto& [key, value] : Items(member(description, "row"))) {
    if (key == "id" || key == "name" || (key.size() > 4 && key.compare(key.size() - 4, 4, "_utc") == 0)) continue;
    if (value.is_string() && ids.count(value.get<std::string>())) continue;   // an id of itself or of what it relates to: its content hash below
    row[key] = value;
  }
  Json refs = Json::object();
  for (const auto& [rel, r] : references.items()) refs[rel] = r.value("content_hash", std::string());
  Json own = description.value("own", Json());
  const Json hashed{{"class", description.value("class", std::string())}, {"own", own}, {"row", row}, {"references", refs}, {"arrays", array_digests}};
  return "sha256:" + sha256_hex(canonical_json(hashed));
}

// the instances opened from object files, one per id while held (a field and a selection on one manifold file share it)
std::mutex& opened_lock() {
  static std::mutex m;
  return m;
}
std::map<std::string, std::weak_ptr<Node>>& opened_files() {
  static std::map<std::string, std::weak_ptr<Node>> m;
  return m;
}

// what an object names, each under the key its file records it by: a field's or selection's manifold, an operator's two ends, a product manifold's factors
// (`factor0`, `factor1`, ... in order: they are manifolds that are object files of their own, as a field's manifold is)
std::vector<std::pair<std::string, std::shared_ptr<Node>>> named_by(const Node& o, const std::string& cls);

std::shared_ptr<Instance> related_of(const Node& o, const std::string& relation) {
  const Related r = o.relation(relation == "from" ? "from_manifold" : relation == "to" ? "to_manifold" : relation);
  if (const auto* m = std::get_if<std::shared_ptr<Manifold>>(&r)) return *m;
  return nullptr;
}

std::vector<std::pair<std::string, std::shared_ptr<Node>>> named_by(const Node& o, const std::string& cls) {
  std::vector<std::pair<std::string, std::shared_ptr<Node>>> out;
  if (const auto* m = dynamic_cast<const Manifold*>(&o)) {
    if (const auto by = m->made_by()) {
      std::size_t k = 0;
      for (const auto& f : by->of) out.emplace_back("factor" + std::to_string(k++), f);
    }
    return out;
  }
  for (const auto& rel : relations_of(cls))
    if (const auto target = std::dynamic_pointer_cast<Node>(related_of(o, rel))) out.emplace_back(rel, target);
  return out;
}

// the content hashes of objects saved or opened as files in this process, by id (an object never changes, so neither does its hash)
std::map<std::string, std::string>& known_hashes() {
  static std::map<std::string, std::string> m;
  return m;
}
std::optional<std::string> known_hash(const std::string& id) {
  std::lock_guard<std::mutex> l(opened_lock());
  const auto it = known_hashes().find(id);
  if (it == known_hashes().end()) return std::nullopt;
  return it->second;
}
void remember_hash(const std::string& id, const std::string& hash) {
  std::lock_guard<std::mutex> l(opened_lock());
  known_hashes()[id] = hash;
}

Json description_of(const Node& o) {
  Json d = Subject::describe(o);
  d["stored"] = false;
  d.erase("rows");   // rows of tables with no class (a package's acquisition): an object file names no package
  return d;
}

// AN OBJECT'S CONTENT HASH without writing it: known when it was saved or opened as a file here, else made from its bytes (each array read once)
std::string hash_of(const Node& o) {
  if (const auto h = known_hash(o.id())) return *h;
  const Json d = description_of(o);
  Json references = Json::object();
  for (const auto& [rel, target] : named_by(o, schema::table_of(o.class_of()))) references[rel] = Json{{"id", target->id()}, {"content_hash", hash_of(*target)}};
  Json digests = Json::object();
  for (const auto& [name, meta] : Items(member(d, "arrays"))) {
    const auto src = o.array(name);
    const auto bytes = src->read();
    Sha256 h;
    h.update(bytes.data(), bytes.size());
    digests[name] = Json{{"dtype", src->dtype()}, {"shape", src->shape()}, {"sha256", h.hex()}};
  }
  const std::string hash = content_hash_of(d, references, digests);
  remember_hash(o.id(), hash);
  return hash;
}

}  // namespace

std::string object_file_extension(const std::string& cls) {
  if (cls != "manifold" && cls != "field" && cls != "selection" && cls != "operator") throw Error(code::invalid_argument, "no object file for a " + cls);
  return "." + cls + ".zarr";
}

Json object_record_json(const ObjectRecord& r) {
  Json j{{"class", r.cls}, {"type", r.type}, {"factors", r.factors}, {"arrays", r.arrays}, {"labels", r.labels}, {"grid", r.grid}, {"betti", r.betti}};
  if (!r.home.empty()) j["home"] = r.home;
  if (r.derivation) {
    Json inputs = Json::object();
    for (const auto& [slot, ids] : r.derivation->inputs) inputs[slot] = ids;
    j["derivation"] = Json{{"operator_id", r.derivation->operator_id}, {"inputs", inputs}, {"parameters", r.derivation->parameters},
                           {"code_version", r.derivation->code_version}};
    j["output"] = r.output;
  }
  if (r.source) {
    j["source"] = Json{{"path", r.source->path}, {"size", r.source->size}, {"mtime_ns", r.source->mtime_ns}, {"importer", r.source->importer},
                       {"importer_version", r.source->importer_version}, {"made_as", r.source->made_as}, {"row_id", r.source->row_id}};
  }
  j["id"] = r.id();
  return j;
}

ObjectRecord object_record_from_json(const Json& j) {
  ObjectRecord r;
  r.cls = j.at("class").get<std::string>();
  r.type = j.value("type", Json::object());
  for (const char* key : {"factors", "arrays", "labels"}) {
    auto& into = std::string(key) == "factors" ? r.factors : std::string(key) == "arrays" ? r.arrays : r.labels;
    for (const auto& x : j.value(key, Json::array())) into.push_back(x);
  }
  r.grid = j.value("grid", Json());
  r.betti = j.value("betti", std::vector<std::int64_t>{});
  r.home = j.value("home", std::string());
  if (j.contains("derivation")) {
    const Json& d = j["derivation"];
    Derivation x;
    x.operator_id = d.at("operator_id").get<std::string>();
    for (const auto& [slot, ids] : Items(member(d, "inputs"))) x.inputs[slot] = ids.get<std::vector<std::string>>();
    x.parameters = d.value("parameters", Json::object());
    x.code_version = d.value("code_version", std::string());
    r.derivation = std::move(x);
    r.output = j.value("output", std::string());
  }
  if (j.contains("source")) {
    const Json& s = j["source"];
    ImportSource x{s.value("path", std::string()), s.value("size", std::uint64_t(0)), s.value("mtime_ns", std::int64_t(0)), s.value("importer", std::string()),
                   s.value("importer_version", std::string())};
    x.made_as = s.value("made_as", Json());
    x.row_id = s.value("row_id", std::string());
    r.source = std::move(x);
  }
  if (j.contains("id") && r.id() != j["id"].get<std::string>())
    throw Error(code::invalid_argument, "an object file's record " + j["id"].get<std::string>() + " reads back as " + r.id() + ": its rows do not give its id");
  return r;
}

static Json save_object_file(const Node& o, const fs::path& path, const SaveOptions& opt);

// REPLACE: the object is written beside the old file first (the object may be one opened from that very file, whose arrays are still to be read), and the
// new file takes its place only when it is complete; a refusal or a failure leaves the old file as it was
static Json replace_object_file(const Node& o, const fs::path& path, const SaveOptions& opt) {
  fs::path beside = path;
  beside += ".replacing";
  fs::remove_all(beside);
  SaveOptions inner = opt;
  inner.replace = false;
  Json attributes;
  try {
    attributes = save_object_file(o, beside, inner);
  } catch (...) {
    fs::remove_all(beside);
    throw;
  }
  fs::remove_all(path);
  fs::rename(beside, path);
  return attributes;
}

static Json save_object_file(const Node& o, const fs::path& path, const SaveOptions& opt) {
  const std::string cls = schema::table_of(o.class_of());
  if (fs::exists(path)) {
    if (!opt.replace) throw Error(code::invalid_argument, path.string() + " exists: give `replace` to write over it");
    return replace_object_file(o, path, opt);
  }
  const Json description = description_of(o);

  // what it names that are object files of their own (embedded, or only named)
  Json references = Json::object();
  std::set<std::string> theirs;   // the ids of the records those files hold
  std::map<std::string, std::string> embedded_at;   // id -> the child key it is embedded at
  fs::create_directories(path);
  for (const auto& [rel, target] : named_by(o, cls)) {
    for (const auto& r : records_for(target->id())) theirs.insert(r.id());
    for (const auto& r : placement_records(target->id())) theirs.insert(r.id());
    std::string at, hash;
    if (opt.embed) {
      if (const auto known = embedded_at.find(target->id()); known != embedded_at.end()) {   // one manifold at both ends: embedded once
        at = known->second;
      } else {
        at = rel;
        save_object_file(*target, path / at, SaveOptions{});
        embedded_at[target->id()] = at;
      }
    }
    hash = hash_of(*target);   // only named: the hash its own file records (known here), else made from its bytes
    references[rel] = Json{{"id", target->id()}, {"class", schema::table_of(target->class_of())}, {"content_hash", hash}, {"embedded", at.empty() ? Json() : Json(at)}};
  }

  // its rows: its own and those of what it names that are no file of their own, each after what it names
  std::vector<ObjectRecord> records;
  std::set<std::string> kept;
  auto add = [&](const std::vector<ObjectRecord>& rs) {
    for (const auto& r : rs) {
      const std::string id = r.id();
      if (theirs.count(id) || !kept.insert(id).second) continue;
      records.push_back(r);
    }
  };
  add(records_for(o.id()));
  if (cls == "manifold") add(placement_records(o.id()));
  if (!kept.count(o.id()))
    throw Error(code::invalid_argument, "'" + o.name() + "' has no rows in this process's store: an object file is written from its rows (a made object, or one opened from a file)");
  Json record_rows = Json::array();
  for (auto& r : records) {
    for (auto& a : r.arrays)
      if (a.value("layout", std::string()) != "analytic") a["path"] = "object-file:" + a.value("part", std::string());   // where it is now: inside the file (opening says which file)
    record_rows.push_back(object_record_json(r));
  }

  // its arrays, each read once from its source and hashed as it is written
  FolderStore store(path);
  Json digests = Json::object();
  for (const auto& [name, meta] : Items(member(description, "arrays"))) {
    if (references.contains(name)) throw Error(code::invalid_argument, "'" + o.name() + "' has an array named `" + name + "`, the key of what it embeds");
    const auto src = o.array(name);
    const std::vector<std::int64_t> shape = src->shape();
    const std::string dt = src->dtype();
    const std::vector<std::uint8_t> bytes = src->read();
    Sha256 h;
    h.update(bytes.data(), bytes.size());
    digests[name] = Json{{"dtype", dt}, {"shape", shape}, {"sha256", h.hex()}};
    ArrayView view{bytes.data(), dtype_from_string(dt), shape};
    const ArrayMeta am = array_meta(view.dtype, shape);
    layout_array(store, name, am);
    populate_array(store, name, view);
  }

  Json attributes{{"format", kObjectFileFormat},
                  {"format_version", kObjectFileVersion},
                  {"class", cls},
                  {"id", o.id()},
                  {"name", o.name()},
                  {"content_hash", content_hash_of(description, references, digests)},
                  {"description", description},
                  {"records", record_rows},
                  {"references", references},
                  {"labels", opt.labels.is_object() ? opt.labels : Json::object()},
                  {"arrays", digests}};
  store.set("zarr.json", group_document(Json{{kAttributes, attributes}}).dump(1));   // last: a reader never sees attributes naming arrays not written
  remember_hash(o.id(), attributes["content_hash"].get<std::string>());
  return attributes;
}

std::vector<std::string> object_file_names(const fs::path& folder) {
  std::vector<std::string> names;
  for (const auto& e : fs::directory_iterator(folder))
    if (e.is_directory() && fs::is_regular_file(e.path() / "zarr.json")) names.push_back(e.path().filename().string());
  std::sort(names.begin(), names.end());
  return names;
}

void write_folder_index(const fs::path& folder) {
  Json entries = Json::array();
  for (const auto& n : object_file_names(folder)) entries.push_back(Json{{"name", n}, {"kind", "directory"}});
  const Json index{{"format", kFolderIndexFormat}, {"format_version", 1}, {"entries", entries}};
  std::ofstream out(folder / kFolderIndexFile, std::ios::binary | std::ios::trunc);
  if (!out) throw Error(code::io, (folder / kFolderIndexFile).string() + ": cannot be written");
  out << index.dump(1);
}

namespace {
// The saved file's row added to its folder's index.json: the index is read and rewritten, the folder is never listed. Saving a file gives no leave to
// scan the folder it sits in (a shared folder may hold anything, including children this process may not read); `write_folder_index` lists a folder
// only when it is given one.
void add_to_folder_index(const fs::path& folder, const std::string& name) {
  const fs::path file = folder / kFolderIndexFile;
  std::vector<std::string> names;
  std::error_code ec;
  if (fs::is_regular_file(file, ec)) {
    std::ifstream in(file, std::ios::binary);
    const Json old = Json::parse(in, nullptr, /*allow_exceptions=*/false);
    if (old.is_object() && old.value("format", std::string()) == kFolderIndexFormat && old.contains("entries") && old.at("entries").is_array())
      for (const Json& e : old.at("entries"))
        if (e.is_object() && e.contains("name") && e.at("name").is_string()) names.push_back(e.at("name").get<std::string>());
  }
  if (std::find(names.begin(), names.end(), name) == names.end()) names.push_back(name);
  std::sort(names.begin(), names.end());
  Json entries = Json::array();
  for (const auto& n : names) entries.push_back(Json{{"name", n}, {"kind", "directory"}});
  const Json index{{"format", kFolderIndexFormat}, {"format_version", 1}, {"entries", entries}};
  std::ofstream out(file, std::ios::binary | std::ios::trunc);
  if (!out) throw Error(code::io, file.string() + ": cannot be written");
  out << index.dump(1);
}
}  // namespace

Json save_object(const Node& object, const fs::path& path, const SaveOptions& options) {
  Json attributes = save_object_file(object, path, options);
  // the listing a read-only store over HTTP has (a static file)
  add_to_folder_index(path.has_parent_path() ? path.parent_path() : fs::path("."), path.filename().string());
  return attributes;
}

Json read_object_attributes(const fs::path& path) {
  FolderStore store(path);
  const auto bytes = store.get("zarr.json");
  if (!bytes) throw Error(code::invalid_argument, path.string() + ": not an object file (no zarr.json)");
  const Json doc = Json::parse(std::string(bytes->begin(), bytes->end()), nullptr, false);
  if (!doc.is_object() || doc.value("node_type", std::string()) != "group" || !doc.contains("attributes") || !doc["attributes"].contains(kAttributes))
    throw Error(code::invalid_argument, path.string() + ": not an object file (a Zarr group with no `" + kAttributes + "` attributes)");
  const Json a = doc["attributes"][kAttributes];
  if (a.value("format", std::string()) != kObjectFileFormat)
    throw Error(code::invalid_argument, path.string() + ": format `" + a.value("format", std::string()) + "`, not " + kObjectFileFormat);
  if (a.value("format_version", 0) != kObjectFileVersion)
    throw Error(code::invalid_argument, path.string() + ": object file version " + std::to_string(a.value("format_version", 0)) + ", this reader knows " +
                                            std::to_string(kObjectFileVersion));
  return a;
}

std::shared_ptr<Node> open_object(const fs::path& path, const Resolver& resolve) {
  const Json a = read_object_attributes(path);
  const std::string id = a.at("id").get<std::string>();
  {
    std::lock_guard<std::mutex> l(opened_lock());
    if (const auto it = opened_files().find(id); it != opened_files().end())
      if (auto held = it->second.lock()) return held;
  }
  // what it relates to: an object the resolver knows by id, else the embedded copy, else one the resolver knows by content hash
  std::map<std::string, std::shared_ptr<Instance>> related;
  for (const auto& [rel, r] : Items(member(a, "references"))) {
    const std::string rid = r.at("id").get<std::string>(), hash = r.value("content_hash", std::string());
    std::shared_ptr<Instance> found = resolve ? resolve(rid, "") : nullptr;
    if (!found && r.value("embedded", Json()).is_string()) found = open_object(path / r["embedded"].get<std::string>(), resolve);
    if (!found && resolve && !hash.empty()) found = resolve("", hash);
    if (!found)
      throw Error(code::not_found, path.string() + ": its " + rel + " (" + r.value("class", std::string("manifold")) + " " + rid + ", " + hash +
                                       ") is neither embedded nor found");
    related[found->id()] = found;
    if (found->id() != rid) related[rid] = found;   // found by content: the same content under another id
  }
  // its rows, kept in the process's store (what each names before it)
  for (const auto& rj : a.value("records", Json::array())) {
    ObjectRecord r = object_record_from_json(rj);
    for (auto& x : r.arrays)
      if (x.value("layout", std::string()) != "analytic") x["path"] = "file:" + (path / x.value("part", std::string())).string();
    std::lock_guard<std::mutex> l(memory_lock());
    memory_store().keep(r);
  }
  // the instance, from its description, its arrays read from the file at the first read
  auto store = std::make_shared<const FolderStore>(path);
  std::map<std::string, std::shared_ptr<const ArraySource>> sources;
  for (const auto& [name, meta] : Items(member(a.at("description"), "arrays")))
    sources[name] = std::make_shared<const FileSource>(store, name, meta.at("dtype").get<std::string>(), meta.at("shape").get<std::vector<std::int64_t>>());
  auto made = Subject::made_from(a.at("description"), std::move(sources), [&](const std::string& rid) -> std::shared_ptr<Instance> {
    const auto it = related.find(rid);
    return it == related.end() ? nullptr : it->second;
  });
  auto node = std::dynamic_pointer_cast<Node>(made);
  std::lock_guard<std::mutex> l(opened_lock());
  opened_files()[id] = node;
  known_hashes()[id] = a.value("content_hash", std::string());
  return node;
}

Json verify_object(const fs::path& path) {
  const Json a = read_object_attributes(path);
  auto store = std::make_shared<const FolderStore>(path);
  Json digests = Json::object();
  for (const auto& [name, meta] : Items(member(a.at("description"), "arrays"))) {
    const auto shape = meta.at("shape").get<std::vector<std::int64_t>>();
    const auto bytes = ArrayReader::open(store, name).read();
    Sha256 h;
    h.update(bytes.data(), bytes.size());
    digests[name] = Json{{"dtype", meta.at("dtype")}, {"shape", shape}, {"sha256", h.hex()}};
  }
  const std::string again = content_hash_of(a.at("description"), a.value("references", Json::object()), digests);
  const std::string recorded = a.value("content_hash", std::string());
  return Json{{"content_hash", recorded}, {"recomputed", again}, {"same", again == recorded}};
}

// ── a folder of object files ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────

std::shared_ptr<ObjectFolder> ObjectFolder::open(const fs::path& folder) {
  if (!fs::is_directory(folder)) throw Error(code::not_found, folder.string() + ": no such folder");
  std::shared_ptr<ObjectFolder> f(new ObjectFolder());
  f->folder_ = folder;
  std::vector<fs::path> entries;
  for (const auto& e : fs::directory_iterator(folder))
    if (e.is_directory() && fs::is_regular_file(e.path() / "zarr.json")) entries.push_back(e.path());
  std::sort(entries.begin(), entries.end());
  for (const auto& p : entries) {
    Json a;
    try {
      a = read_object_attributes(p);
    } catch (const Error&) {
      continue;   // another Zarr group (a subject package, a plain array): not an object file
    }
    const Json& d = a.at("description");
    Json refs = Json::object();
    for (const auto& [rel, r] : Items(member(a, "references"))) refs[rel] = Json{{"id", r.value("id", Json())}, {"content_hash", r.value("content_hash", Json())}};
    Json row{{"path", p.string()},
             {"class", a.value("class", std::string())},
             {"id", a.value("id", std::string())},
             {"name", a.value("name", std::string())},
             {"content_hash", a.value("content_hash", std::string())},
             {"labels", a.value("labels", Json::object())},
             {"kind", d.value("own", Json::object()).value("kind", Json())},
             {"value_type", d.value("row", Json::object()).value("value_type", Json())},
             {"references", refs}};
    f->by_id_[row["id"].get<std::string>()] = f->rows_.size();
    f->by_hash_[row["content_hash"].get<std::string>()] = f->rows_.size();
    f->rows_.push_back(std::move(row));
  }
  return f;
}

std::vector<Json> ObjectFolder::list(const std::string& cls, const Json& labels) const {
  std::vector<Json> out;
  for (const auto& r : rows_) {
    if (!cls.empty() && r["class"] != cls) continue;
    bool all = true;
    for (const auto& [k, v] : labels.items()) all = all && r["labels"].contains(k) && r["labels"][k] == v;
    if (all) out.push_back(r);
  }
  return out;
}

std::optional<Json> ObjectFolder::find(const std::string& key) const {
  if (const auto it = by_id_.find(key); it != by_id_.end()) return rows_[it->second];
  if (const auto it = by_hash_.find(key); it != by_hash_.end()) return rows_[it->second];
  std::optional<Json> named;
  for (const auto& r : rows_)
    if (r["name"] == key) {
      if (named) throw Error(code::ambiguous, folder_.string() + ": several objects are named '" + key + "'");
      named = r;
    }
  return named;
}

std::shared_ptr<Node> ObjectFolder::open_object(const std::string& key) {
  const auto row = find(key);
  if (!row) throw Error(code::not_found, folder_.string() + ": no object file of id, content hash or name '" + key + "'");
  const std::string id = (*row)["id"].get<std::string>();
  if (const auto it = opened_.find(id); it != opened_.end()) return it->second;
  std::weak_ptr<ObjectFolder> self = shared_from_this();
  const Resolver through_index = [self](const std::string& rid, const std::string& hash) -> std::shared_ptr<Instance> {
    const auto f = self.lock();
    if (!f) return nullptr;
    const std::string key = rid.empty() ? hash : rid;
    if ((rid.empty() ? f->by_hash_.count(key) : f->by_id_.count(key)) == 0) return nullptr;
    return f->open_object(key);
  };
  auto node = classes::open_object((*row)["path"].get<std::string>(), through_index);
  opened_[id] = node;
  return node;
}

}  // namespace nxr::io::classes
