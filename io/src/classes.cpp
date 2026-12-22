// nxr-io — the classes, step 1 (nxr/io/classes/classes.h): instances over the rows the record API reads, read-only.
#include "nxr/signal/factored_cross_spectrum.h"
#include "nxr/io/coordinate_axes.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/classes/made_objects.h"
#include "nxr/io/classes/object_properties.h"
#include "nxr/io/object_store.h"
#include "nxr/io/store/orm.h"
#include "nxr/core/kunneth.h"
#include "nxr/core/operation.h"

#include <algorithm>
#include <cctype>
#include <array>
#include <cmath>
#include <cstring>
#include <map>

#include <mutex>
#include <set>

#include "nxr/io/array_reader.h"
#include "nxr/io/catalogue.h"
#include "nxr/io/cells.h"
#include "nxr/io/small_file_store.h"
#include "nxr/io/types.h"
#include "nxr/io/database.h"
#include "nxr/io/errors.h"
#include "nxr/io/records/records.h"
#include "nxr/io/selection_measurement.h"
#include "nxr/io/selection_reads.h"
#include "nxr/io/selection_store.h"
#include "nxr/io/subject_package.h"
#include "nxr/io/uuid.h"
#include "nxr/io/writer.h"
#include "nxr/io/value_types.h"

namespace nxr::io::classes {

namespace fs = std::filesystem;
using records::Records;

namespace {

// A ROUND SPHERE's record, {radius > 0, centre: [x, y, z]}, checked (null stays null): what its maker found (Manifold::surface's `sphere`)
Json sphere_record(const Json& sphere) {
  if (sphere.is_null()) return Json();
  const bool ok = sphere.is_object() && sphere.contains("radius") && sphere["radius"].is_number() && sphere["radius"].get<double>() > 0 && sphere.contains("centre") &&
                  sphere["centre"].is_array() && sphere["centre"].size() == 3 &&
                  std::all_of(sphere["centre"].begin(), sphere["centre"].end(), [](const Json& x) { return x.is_number(); });
  if (!ok) throw Error(code::invalid_argument, "a surface's sphere is {radius: a number above 0, centre: [x, y, z]}, not " + sphere.dump());
  return Json{{"radius", sphere["radius"]}, {"centre", sphere["centre"]}};
}

const schema::Property* find_property(Class c, const std::string& name) {
  for (const auto& p : schema::properties(c))
    if (name == p.name) return &p;
  return nullptr;
}
const schema::Relation* find_relation(Class c, const std::string& name) {
  for (const auto& r : schema::relations(c))
    if (name == r.name) return &r;
  return nullptr;
}

// a row of any table as JSON: keys the column names, a `*_json` column parsed
Json row_json(const Row& r) {
  Json j = Json::object();
  for (const auto& [column, v] : r) {
    if (std::holds_alternative<std::int64_t>(v)) j[column] = std::get<std::int64_t>(v);
    else if (std::holds_alternative<double>(v)) j[column] = std::get<double>(v);
    else if (const auto* s = std::get_if<std::string>(&v)) {
      if (column.size() > 5 && column.compare(column.size() - 5, 5, "_json") == 0) {
        Json parsed = Json::parse(*s, nullptr, false);
        j[column] = parsed.is_discarded() ? Json(*s) : parsed;
      } else {
        j[column] = *s;
      }
    } else {
      j[column] = nullptr;
    }
  }
  return j;
}

Json missing(const std::string& table, const std::string& id) { return Json{{"table", table}, {"id", id}, {"missing", true}}; }

template <class T>
std::shared_ptr<T> live(std::map<std::string, std::weak_ptr<T>>& map, const std::string& id) {
  const auto it = map.find(id);
  if (it == map.end()) return nullptr;
  auto p = it->second.lock();
  if (!p) map.erase(it);
  return p;
}

}  // namespace

// ── Instance ────────────────────────────────────────────────────────────────────────────────────────────────────────

std::string Instance::id() const { return row_.value("id", std::string()); }
std::string Instance::name() const { return row_.contains("name") && row_["name"].is_string() ? row_["name"].get<std::string>() : std::string(); }

const std::vector<std::string>& Instance::own_property_names(Class c) {
  static const std::vector<std::string> manifold = {"kind", "topology_kind", "rank", "n_components", "closed", "orientable", "winding",
                                                    "form", "coordinate_system", "origin", "spacing", "unit", "measure", "bounding_box",
                                                    "dimensions", "grid_record", "rate", "names", "units", "factors",
                                                    "shape", "axes", "voxel_to_mm",   // a made volume's (Manifold::volume); null otherwise
                                                    "slice_of", "placement",         // a volume's slice's (Manifold::slice); null otherwise
                                                    "lookup",   // a lookup table (from its rows in the store; false without)
                                                    "betti", "euler_characteristic",
                                                    "sphere",   // a round sphere's {radius, centre}, as its maker recorded it; null otherwise
                                                    "intrinsic",   // a surface that is an intrinsic triangulation (boolean; false for every other manifold)
                                                    "cell_type", "signature", "bidegree", "basis",
                                                    "factor_units", "f_vector"};   // derived: the unit of each factor's coordinates (a product keeps no conversion between them)   // derived: what it is, how it is meshed, its spectral basis (Manifold::kind's note)   // its Betti numbers by rank and their alternating sum (from its homology rows in the store; null when not computed)
  static const std::vector<std::string> field = {"rate", "n_samples", "n_channels", "cells", "n_values", "names", "values_in", "factors"};
  static const std::vector<std::string> selection = {"names", "cell_parts"};   // (`cells` is Selection's maker)
  static const std::vector<std::string> operator_ = {"from_cells", "to_cells", "n_from_values", "n_to_values", "form", "library", "linear",
                                                     "placement"};   // a placement's axes and units (Operator::placement); null otherwise
  static const std::vector<std::string> measurement = {"id", "merge", "n_members"};
  static const std::vector<std::string> none;
  switch (c) {
    case Class::manifold: return manifold;
    case Class::field: return field;
    case Class::selection: return selection;
    case Class::measurement: return measurement;
    case Class::operator_: return operator_;
    default: return none;
  }
}

Json Instance::property(const std::string& name) const {
  if (auto derived = derived_property(name)) return *derived;
  if (const Json* a = attributes(); a && a->contains(name) && !(*a)[name].is_null()) return (*a)[name];
  if (auto own = own_property(name)) return *own;
  if (const auto* p = find_property(class_, name)) return row_.contains(p->column) ? row_[p->column] : Json();
  throw Error(code::not_found, std::string("a ") + schema::table_of(class_) + " has no property `" + name + "`");
}

Json Instance::properties() const {
  Json out = Json::object();
  for (const auto& p : schema::properties(class_)) out[p.name] = property(p.name);
  for (const auto& n : own_property_names(class_)) out[n] = property(n);
  return out;
}

std::optional<std::string> Instance::column_text(const std::string& relation_name) const {
  const auto* r = find_relation(class_, relation_name);
  if (!r) throw Error(code::not_found, std::string("a ") + schema::table_of(class_) + " has no relation `" + relation_name + "`");
  if (!row_.contains(r->column) || !row_[r->column].is_string()) return std::nullopt;
  return row_[r->column].get<std::string>();
}

// ── Dataset ─────────────────────────────────────────────────────────────────────────────────────────────────────────

struct Dataset::Impl {
  fs::path folder;
  std::optional<Catalogue> catalogue;           // a catalogue of subject packages
  std::shared_ptr<const Database> one;          // or a one-database dataset's database, shared with its subjects
  std::shared_ptr<SubjectPackage> alone;        // or ONE subject package opened by its own folder (a released template or model: opened where it stands, never copied)
  mutable std::map<std::string, std::weak_ptr<Subject>> subjects;   // by id
};

struct Subject::Impl {
  std::shared_ptr<const void> keep;             // what holds the database open: the package, or the one database
  const Database* db = nullptr;
  const Store* store = nullptr;                 // a package's keys (its rows' paths); null: a one-database dataset's (below)
  std::string prefix;                           // a one-database dataset's: `<dataset.path>/<subject.path>/` before a row's path
  mutable std::once_flag opened;
  mutable std::shared_ptr<const Store> datastore;   // a one-database dataset's store, opened read-only on the first array read
  std::filesystem::path package;                // a package's folder (empty: a one-database dataset's subject)
  mutable std::once_flag objects_opened;
  mutable std::unique_ptr<ObjectStore> objects; // the package's object store (store.sqlite), read-only, opened on first use; null when it has none
  std::shared_ptr<Dataset> dataset;
  mutable std::map<std::string, std::weak_ptr<Manifold>> manifolds;
  mutable std::map<std::string, std::weak_ptr<Field>> fields;
  mutable std::map<std::string, std::weak_ptr<Selection>> selections;
  mutable std::map<std::string, std::weak_ptr<Operator>> operators;
  // a REMOTE subject (Subject::remote): no database; its stored objects' descriptions by id, the rows they relate to by "<table>/<id>", their arrays' sources
  bool remote = false;
  mutable std::map<std::string, Json> described;
  mutable std::map<std::string, Json> rows;
  Subject::RemoteArrays arrays;
  Records rec() const {
    if (remote) throw Error(code::not_found, "a remote subject has no database: its objects are the ones described to it");
    return Records::of(*db);
  }
};

namespace {
// a subject's package's object store, opened read-only once; null for a one-database dataset's subject, a remote one, or a package with no store
const ObjectStore* objects_of(const Subject::Impl& i) {
  if (i.remote || i.package.empty()) return nullptr;
  std::call_once(i.objects_opened, [&] {
    const auto file = i.package / "store.sqlite";
    if (std::filesystem::is_regular_file(file)) i.objects = std::make_unique<ObjectStore>(ObjectStore::open(file, true));
  });
  return i.objects.get();
}

// a manifold a made object names, as rows of the memory store (a made one's are there; a stored one's are copied in from its package's store);
// nothing when its rows are in no store (a one-database dataset's, a remote copy's): the made object then keeps no rows either
std::optional<std::string> in_memory(const std::shared_ptr<Manifold>& m) {
  if (!m) return std::nullopt;
  {   // made, or made here and stored since (the same rows, the same id): its rows are in the memory store already
    std::lock_guard<std::mutex> l(memory_lock());
    if (orm::object_key(memory_store().database(), m->id())) return m->id();
    if (!m->stored()) return std::nullopt;
  }
  const ObjectStore* o = m->holder() ? objects_of(m->holder()->impl()) : nullptr;
  if (!o || !orm::object_key(o->database(), m->id())) return std::nullopt;
  copy_in(*o, m->id(), m->holder()->impl().package.string());
  return m->id();
}
// the factors a field or selection on `m` lies on, as rows of the memory store: a product's factors, else `m` itself; nothing when one has no rows
std::optional<std::vector<std::string>> factors_in_memory(const std::shared_ptr<Manifold>& m) {
  const auto by = m->made_by();
  std::vector<std::string> out;
  for (const auto& f : by ? by->of : std::vector<std::shared_ptr<Manifold>>{m}) {
    const auto id = in_memory(f);
    if (!id) return std::nullopt;
    out.push_back(*id);
  }
  return out;
}
MadeArray made_array(const std::string& part, const ArraySource& a) { return MadeArray{part, a.dtype(), a.shape()}; }
}  // namespace

const Json* Node::attributes() const {
  if (!attributes_) {
    Json a;
    {   // made, or made here and stored since: its rows in the memory store (the same rows the package's store keeps under the same id)
      std::lock_guard<std::mutex> l(memory_lock());
      if (orm::object_key(memory_store().database(), id())) a = properties_of(memory_store().database(), id());
    }
    if (a.is_null() && stored()) {
      const ObjectStore* o = subject_ ? objects_of(subject_->impl()) : nullptr;
      if (o && orm::object_key(o->database(), id())) a = properties_of(o->database(), id());
    }
    attributes_ = std::move(a);
  }
  return attributes_->is_null() ? nullptr : &*attributes_;
}

namespace {
Json derivation_in(const Database& db, const std::string& id) {
  const auto o = db.one("SELECT operator_id, parameters, code_version, output FROM object WHERE id = ?", {Value(id)});
  if (!o || std::holds_alternative<std::monostate>(o->at("operator_id"))) return nullptr;
  const std::string op = std::get<std::string>(o->at("operator_id"));
  Json d{{"operator", op}, {"operation", op}, {"parameters", Json::object()}, {"inputs", Json::object()}, {"code_version", nullptr}, {"output", nullptr}};
  if (const auto* p = std::get_if<std::string>(&o->at("parameters"))) d["parameters"] = Json::parse(*p, nullptr, false);
  if (const auto* c = std::get_if<std::string>(&o->at("code_version"))) d["code_version"] = *c;
  if (const auto* c = std::get_if<std::string>(&o->at("output"))) d["output"] = *c;
  if (const auto lib = db.one("SELECT library_id FROM operator WHERE object_id = ?", {Value(op)}))
    if (const auto* l = std::get_if<std::string>(&lib->at("library_id"))) d["operation"] = *l;
  for (const auto& r : db.all("SELECT slot, input_id FROM input WHERE object_id = ? ORDER BY slot, position", {Value(id)}))
    d["inputs"][std::get<std::string>(r.at("slot"))].push_back(std::get<std::string>(r.at("input_id")));
  return d;
}
}  // namespace

Json Node::derivation() const {
  {
    std::lock_guard<std::mutex> l(memory_lock());
    if (orm::object_key(memory_store().database(), id())) {
      Json d = derivation_in(memory_store().database(), id());
      if (!d.is_null()) return d;
    }
  }
  const ObjectStore* o = subject_ ? objects_of(subject_->impl()) : nullptr;
  if (o && orm::object_key(o->database(), id())) return derivation_in(o->database(), id());
  return nullptr;
}

Dataset::Dataset(Json row) : Instance(Class::dataset, std::move(row)), impl_(std::make_unique<Impl>()) {}
Dataset::~Dataset() = default;

std::shared_ptr<Dataset> Dataset::open(const fs::path& folder) {
  std::shared_ptr<Dataset> d;
  if (is_catalogue_dataset(folder)) {
    Catalogue cat = Catalogue::open(folder);
    d.reset(new Dataset(row_json(cat.dataset_row())));
    d->impl_->catalogue.emplace(std::move(cat));
  } else if (fs::is_regular_file(folder / kPackageDatabaseFile)) {   // a subject package alone: its home dataset's row is the dataset, its subject the only one
    auto package = std::make_shared<SubjectPackage>(SubjectPackage::open(folder));
    const auto r = package->db().one("SELECT * FROM dataset LIMIT 1");
    if (!r) throw Error(code::not_a_database, folder.string() + ": the package has no dataset row");
    d.reset(new Dataset(row_json(*r)));
    d->impl_->alone = std::move(package);
  } else if (fs::is_regular_file(folder / "dataset.sqlite")) {
    auto db = std::make_shared<const Database>(Database::open(folder / "dataset.sqlite", false, "", true));
    const auto r = db->one("SELECT * FROM dataset LIMIT 1");
    if (!r) throw Error(code::not_a_database, folder.string() + ": the dataset database has no dataset row");
    d.reset(new Dataset(row_json(*r)));
    d->impl_->one = std::move(db);
  } else {
    throw Error(code::not_found, folder.string() + ": not a dataset (no catalogue.sqlite and no dataset.sqlite)");
  }
  d->impl_->folder = folder;
  return d;
}

const fs::path& Dataset::folder() const { return impl_->folder; }

namespace {
// whether a catalogued subject's package is on disk (its database file: a folder of that name alone is not a package)
bool package_present(const Catalogue& catalogue, const CatalogueEntry& entry) { return fs::is_regular_file(catalogue.package_path(entry) / kPackageDatabaseFile); }
}  // namespace

std::shared_ptr<Subject> Dataset::subject(const std::string& name_or_id) const {
  Impl& i = *impl_;
  if (auto s = live(i.subjects, name_or_id)) return s;
  if (!i.catalogue && !i.one && !i.alone) throw Error(code::not_found, "a remote copy's dataset: no subject `" + name_or_id + "` was described to it");
  auto self = std::const_pointer_cast<Dataset>(shared_from_this());
  auto made = std::make_unique<Subject::Impl>();
  made->dataset = self;
  Json row;
  if (i.alone) {   // the package itself: its one subject, by name or id
    const Row own = i.alone->subject_row();
    if (text(own, "name") != name_or_id && text(own, "id") != name_or_id) throw Error(code::not_found, folder().string() + ": no subject `" + name_or_id + "` (the package holds `" + text(own, "name") + "`)");
    if (auto s = live(i.subjects, text(own, "id"))) return s;
    row = row_json(own);
    made->db = &i.alone->db();
    made->store = &i.alone->store();
    made->package = i.alone->folder();
    made->keep = i.alone;
    objects_of(*made);
  } else if (i.catalogue) {
    const auto entry = i.catalogue->find(name_or_id);
    if (!entry || entry->status == "replaced") throw Error(code::not_found, folder().string() + ": no subject `" + name_or_id + "`");
    if (auto s = live(i.subjects, entry->subject_id)) return s;
    if (!package_present(*i.catalogue, *entry)) throw Error(code::not_found, folder().string() + ": the subject `" + entry->name + "` is catalogued but its package is not on disk (`absent_subjects()` lists them)");
    auto package = std::make_shared<SubjectPackage>(SubjectPackage::open(i.catalogue->package_path(*entry)));
    row = row_json(package->subject_row());
    made->db = &package->db();
    made->store = &package->store();
    made->package = package->folder();
    made->keep = std::move(package);
    objects_of(*made);   // its object store opened with it (in a page, an `_io` step): a property read later reads rows, never a file it has to open
  } else {
    auto r = i.one->one("SELECT * FROM subject WHERE (id = ? OR name = ?) AND status = 'complete' ORDER BY name LIMIT 2", {V(name_or_id), V(name_or_id)});
    if (!r) throw Error(code::not_found, folder().string() + ": no subject `" + name_or_id + "`");
    if (auto s = live(i.subjects, text(*r, "id"))) return s;
    row = row_json(*r);
    made->db = i.one.get();
    made->keep = i.one;
    made->prefix = this->row().value("path", std::string()) + "/" + row.value("path", std::string()) + "/";
  }
  const std::string id = row["id"].get<std::string>();
  std::shared_ptr<Subject> s(new Subject(std::move(row), std::move(made)));
  i.subjects[id] = s;
  return s;
}

std::vector<std::string> Dataset::absent_subjects() const {
  std::vector<std::string> out;
  if (impl_->catalogue)
    for (const auto& e : impl_->catalogue->entries())
      if ((e.status == "registered" || e.status == "stale") && !package_present(*impl_->catalogue, e)) out.push_back(e.name);
  return out;
}

std::vector<std::shared_ptr<Subject>> Dataset::subjects() const {
  std::vector<std::shared_ptr<Subject>> out;
  if (impl_->alone) return {subject(text(impl_->alone->subject_row(), "name"))};
  if (!impl_->catalogue && !impl_->one) {   // a remote copy's: the subjects described to it
    for (auto& [id, w] : impl_->subjects) if (auto s = w.lock()) out.push_back(s);
    return out;
  }
  if (impl_->catalogue) {
    for (const auto& e : impl_->catalogue->entries())
      if ((e.status == "registered" || e.status == "stale") && package_present(*impl_->catalogue, e)) out.push_back(subject(e.subject_id));
  } else {
    for (const Row& r : impl_->one->all("SELECT id FROM subject WHERE status = 'complete' ORDER BY name, id")) out.push_back(subject(text(r, "id")));
  }
  return out;
}

Related Dataset::relation(const std::string& name) const {
  const auto id = column_text(name);   // the datastore: a row with no class
  if (!id) return std::monostate{};
  const Database& db = impl_->catalogue ? impl_->catalogue->db() : impl_->alone ? impl_->alone->db() : *impl_->one;
  const auto r = db.read(find_relation(Class::dataset, name)->table, *id);
  return r ? Json(row_json(*r)) : missing(find_relation(Class::dataset, name)->table, *id);
}

// ── array sources ───────────────────────────────────────────────────────────────────────────────────────────────────

std::vector<std::uint8_t> ArraySource::read() const {
  const auto sh = shape();
  return read(std::vector<std::int64_t>(sh.size(), 0), sh);
}

std::int64_t ArraySource::size() const {
  std::int64_t n = 1;
  for (const auto d : shape()) n *= d;
  return n;
}

namespace {

// a region [start, stop) of a C-order array, copied out of a buffer
std::vector<std::uint8_t> region_of(const std::uint8_t* data, std::size_t item, const std::vector<std::int64_t>& shape, const std::vector<std::int64_t>& start,
                                    const std::vector<std::int64_t>& stop) {
  const std::size_t r = shape.size();
  if (start.size() != r || stop.size() != r) throw Error(code::invalid_argument, "a region names a start and a stop on each of the array's " + std::to_string(r) + " axes");
  std::int64_t count = 1;
  for (std::size_t k = 0; k < r; ++k) {
    if (start[k] < 0 || stop[k] > shape[k] || start[k] > stop[k]) throw Error(code::invalid_argument, "a region outside the array's shape on axis " + std::to_string(k));
    count *= stop[k] - start[k];
  }
  std::vector<std::uint8_t> out(static_cast<std::size_t>(count) * item);
  if (!count) return out;
  if (r == 0) { std::memcpy(out.data(), data, item); return out; }
  std::vector<std::int64_t> stride(r, 1);
  for (std::size_t k = r - 1; k > 0; --k) stride[k - 1] = stride[k] * shape[k];
  const std::size_t run = static_cast<std::size_t>(stop[r - 1] - start[r - 1]) * item;   // the last axis, contiguous
  std::vector<std::int64_t> at(start);
  for (std::size_t o = 0; o < out.size(); o += run) {
    std::int64_t offset = 0;
    for (std::size_t k = 0; k < r; ++k) offset += at[k] * stride[k];
    std::memcpy(out.data() + o, data + static_cast<std::size_t>(offset) * item, run);
    for (std::size_t k = r - 1; k-- > 0;) {   // the next row: the axes before the last, odometer
      if (++at[k] < stop[k]) break;
      at[k] = start[k];
    }
  }
  return out;
}

class MemorySource final : public ArraySource {
 public:
  MemorySource(std::shared_ptr<const void> owner, const void* data, std::string dtype, std::vector<std::int64_t> shape)
      : owner_(std::move(owner)), data_(data), dtype_(std::move(dtype)), shape_(std::move(shape)), item_(dtype_size(dtype_from_string(dtype_))) {}
  std::vector<std::int64_t> shape() const override { return shape_; }
  std::string dtype() const override { return dtype_; }
  std::vector<std::uint8_t> read(const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) const override {
    return region_of(static_cast<const std::uint8_t*>(data_), item_, shape_, start, stop);
  }
  const void* data() const override { return data_; }
  bool in_memory() const override { return true; }

 private:
  std::shared_ptr<const void> owner_;
  const void* data_;
  std::string dtype_;
  std::vector<std::int64_t> shape_;
  std::size_t item_;
};

// a device source: the executor's buffer, read by region through its callback (only the region asked crosses to RAM)
class DeviceSource final : public ArraySource {
 public:
  DeviceSource(DeviceBuffer buffer, std::string dtype, std::vector<std::int64_t> shape) : buffer_(std::move(buffer)), dtype_(std::move(dtype)), shape_(std::move(shape)) {}
  std::vector<std::int64_t> shape() const override { return shape_; }
  std::string dtype() const override { return dtype_; }
  std::vector<std::uint8_t> read(const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) const override {
    if (start.size() != shape_.size() || stop.size() != shape_.size()) throw Error(code::invalid_argument, "a region names a start and a stop on each of the array's " + std::to_string(shape_.size()) + " axes");
    for (std::size_t k = 0; k < shape_.size(); ++k)
      if (start[k] < 0 || stop[k] > shape_[k] || start[k] > stop[k]) throw Error(code::invalid_argument, "a region outside the array on axis " + std::to_string(k));
    auto out = buffer_.read(start, stop);
    std::int64_t n = 1;
    for (std::size_t k = 0; k < shape_.size(); ++k) n *= stop[k] - start[k];
    if (static_cast<std::int64_t>(out.size()) != n * static_cast<std::int64_t>(dtype_size(dtype_from_string(dtype_))))
      throw Error(code::io, "the " + buffer_.device + " executor read " + std::to_string(out.size()) + " bytes for a region of " + std::to_string(n) + " " + dtype_ + " values");
    return out;
  }
  bool in_memory() const override { return false; }
  std::string device() const override { return buffer_.device; }
  const DeviceBuffer& buffer() const { return buffer_; }
  void release() const {
    if (released_) return;
    released_ = true;
    auto free = std::move(buffer_.free);
    const std::string device = buffer_.device;
    buffer_.read = [device](const std::vector<std::int64_t>&, const std::vector<std::int64_t>&) -> std::vector<std::uint8_t> {
      throw Error(code::invalid_argument, "this array on " + device + " has been released");
    };
    buffer_.owner.reset();
    buffer_.free = nullptr;
    if (free) free();
  }
  bool released() const { return released_; }

 private:
  mutable DeviceBuffer buffer_;
  mutable bool released_ = false;
  std::string dtype_;
  std::vector<std::int64_t> shape_;
};

// an array of a stored object: its key in the subject's store, opened on the first use (nothing read before), read by region through io's reader
// a one-database dataset's datastore, opened read-only on the first read (its keys: the subject's prefix, then the row's path)
const Store& datastore_of(Subject& subject) {
  Subject::Impl& i = subject.impl();
  std::call_once(i.opened, [&] {
    const fs::path folder = subject.dataset_instance()->folder();
    const std::string dpath = subject.dataset_instance()->row().value("path", std::string());
    fs::path root = folder;
    for ([[maybe_unused]] const auto& part : fs::path(dpath)) root = root.parent_path();   // one path iterated (two temporaries' iterators never meet: #352)
    i.datastore = std::make_shared<const DatastoreStore>(root, SmallFileOptions{kSmallFileThreshold, true});
  });
  return *i.datastore;
}

class StoreSource final : public ArraySource {
 public:
  // `known_dtype` and `known_shape` (empty: not known): what the package's array row states, answered without opening the array; a read opens it
  // `zarr_json` (null: not known): the array's zarr.json as its row states it (#438); a read then opens only its chunks
  StoreSource(std::shared_ptr<Subject> subject, std::string key, std::string known_dtype = {}, std::vector<std::int64_t> known_shape = {}, Json zarr_json = Json())
      : subject_(std::move(subject)), key_(std::move(key)), known_dtype_(std::move(known_dtype)), known_shape_(std::move(known_shape)), zarr_json_(std::move(zarr_json)) {}
  std::vector<std::int64_t> shape() const override { return known_dtype_.empty() ? reader().shape() : known_shape_; }
  std::string dtype() const override { return known_dtype_.empty() ? dtype_to_string(reader().dtype()) : known_dtype_; }
  std::vector<std::uint8_t> read(const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) const override { return reader().read(start, stop); }
  bool in_memory() const override { return false; }

 private:
  const ArrayReader& reader() const {
    std::call_once(opened_, [&] {
      Subject::Impl& i = subject_->impl();
      const Store& store = i.store ? *i.store : static_cast<const Store&>(datastore_of(*subject_));
      const std::string key = i.store ? key_ : i.prefix + key_;
      reader_ = std::make_unique<ArrayReader>(zarr_json_.is_object() ? ArrayReader::open_described(store, key, zarr_json_) : ArrayReader::open(store, key));
    });
    return *reader_;
  }
  std::shared_ptr<Subject> subject_;
  std::string key_;
  std::string known_dtype_;
  std::vector<std::int64_t> known_shape_;
  Json zarr_json_;
  mutable std::once_flag opened_;
  mutable std::unique_ptr<ArrayReader> reader_;
};

// A STORED COMPLEX FIELD'S VALUES: its parts [... x 2] (float32, float64), as io stores a complex value, read as complex values [...] (complex64, complex128):
// the same bytes, the last axis folded into the dtype. An array that is not such parts is passed through as it is.
class ComplexView final : public ArraySource {
 public:
  explicit ComplexView(std::shared_ptr<const ArraySource> parts) : parts_(std::move(parts)) {}
  std::vector<std::int64_t> shape() const override {
    auto s = parts_->shape();
    if (fits()) s.pop_back();
    return s;
  }
  std::string dtype() const override { return !fits() ? parts_->dtype() : parts_->dtype() == "float32" ? "complex64" : "complex128"; }
  std::vector<std::uint8_t> read(const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) const override {
    if (!fits()) return parts_->read(start, stop);
    auto a = start, b = stop;
    a.push_back(0);
    b.push_back(2);
    return parts_->read(a, b);
  }
  bool in_memory() const override { return parts_->in_memory(); }

 private:
  bool fits() const {
    std::call_once(checked_, [&] {
      const auto s = parts_->shape();
      const auto d = parts_->dtype();
      fits_ = s.size() >= 2 && s.back() == 2 && (d == "float32" || d == "float64");
    });
    return fits_;
  }
  std::shared_ptr<const ArraySource> parts_;
  mutable std::once_flag checked_;
  mutable bool fits_ = false;
};

// A FACTORED LAYOUT'S VALUES (a cross-spectrum kept as its draws): one cross-spectrum a rest cell (a frequency bin), each the sum over the draws (the chunks)
// C(x, y, f) = sum_t w_t l_t(x, f) conj(r_t(y, f)), the product's cells in the first factor's fastest order (C(x, y, f) at x + n y + n m f), [n m F] complex128.
// `draws` [T x n] (one rest cell) or [T x F x n] (F bins, the chunk spectra's order: chunk slowest, cell fastest), complex or its two parts; `right` the same
// with m cells or null (Hermitian: right = draws); `weights` [T] float64 or null (1 each). A read of a region sums the draws for that region's cells alone;
// no dense array is held. A band (a weighting of the bins) is a sum of these reads, never a dense field of its own.
class FactoredValues final : public ArraySource {
 public:
  FactoredValues(std::shared_ptr<const ArraySource> draws, std::shared_ptr<const ArraySource> right, std::shared_ptr<const ArraySource> weights)
      : draws_(std::move(draws)), right_(std::move(right)), weights_(std::move(weights)) {
    const auto ls = cells_shape(*draws_);
    if (ls.size() != 2 && ls.size() != 3) throw Error(code::invalid_argument, "a factored layout's draws are [draws x cells] or [draws x bins x cells] (complex, or its two parts)");
    d_ = ls[0];
    f_ = ls.size() == 3 ? ls[1] : 1;
    n_ = ls.back();
    m_ = n_;
    if (right_) {
      const auto rs = cells_shape(*right_);
      if (rs.size() != ls.size() || rs[0] != d_ || (rs.size() == 3 && rs[1] != f_))
        throw Error(code::invalid_argument, "a factored layout's right draws have as many draws (and bins) as the draws");
      m_ = rs.back();
    }
    if (weights_ && (weights_->shape() != std::vector<std::int64_t>{d_} || weights_->dtype() != "float64"))
      throw Error(code::invalid_argument, "a factored layout's weights are float64, one a draw");
  }
  // lane loop-wiring-2: ONE CROSS-SPECTRUM A MEMBER (`members` [draws] int64, the member each draw belongs to; one bin): the values lie on M x N x members,
  // the members slowest, their count the largest member + 1
  void keep_members(std::shared_ptr<const ArraySource> members) {
    if (!members) return;
    if (f_ != 1) throw Error(code::invalid_argument, "a factored layout's members replace its bins: its draws are [draws x cells]");
    if (members->shape() != std::vector<std::int64_t>{d_} || (members->dtype() != "int64" && members->dtype() != "int32"))
      throw Error(code::invalid_argument, "a factored layout's members are integers, one a draw");
    const auto bytes = members->read();
    member_of_.resize(static_cast<std::size_t>(d_));
    for (std::int64_t t = 0; t < d_; ++t) {
      if (members->dtype() == "int64") std::memcpy(&member_of_[static_cast<std::size_t>(t)], bytes.data() + 8 * t, 8);
      else { std::int32_t v; std::memcpy(&v, bytes.data() + 4 * t, 4); member_of_[static_cast<std::size_t>(t)] = v; }
      if (member_of_[static_cast<std::size_t>(t)] < 0) throw Error(code::invalid_argument, "a factored layout's members are at least 0");
      f_ = std::max(f_, member_of_[static_cast<std::size_t>(t)] + 1);
    }
    members_ = std::move(members);
  }
  std::vector<std::int64_t> shape() const override { return {n_ * m_ * f_}; }
  std::string dtype() const override { return "complex128"; }
  std::vector<std::uint8_t> read(const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) const override {
    if (start.size() != 1 || stop.size() != 1 || start[0] < 0 || stop[0] > n_ * m_ * f_ || stop[0] < start[0])
      throw Error(code::invalid_argument, "a region of a factored layout's values is a range of the product's cells");
    const std::vector<double> l = complex_values(*draws_), r = right_ ? complex_values(*right_) : std::vector<double>();
    std::vector<double> w;
    if (weights_) {
      const auto bytes = weights_->read();
      w.resize(bytes.size() / 8);
      std::memcpy(w.data(), bytes.data(), bytes.size());
    }
    const std::vector<double> values = members_ ? nxr::signal::factored_cross_spectrum_cells(l, r, w, d_, n_, m_, member_of_, f_, start[0], stop[0])   // lane loop-wiring-2
                                                : nxr::signal::factored_cross_spectrum_cells(l, r, w, d_, f_, n_, m_, start[0], stop[0]);   // compute's: the sum over the draws for these cells
    std::vector<std::uint8_t> out(values.size() * 8);
    std::memcpy(out.data(), values.data(), out.size());
    return out;
  }
  bool in_memory() const override { return false; }
  std::vector<std::pair<std::string, std::shared_ptr<const ArraySource>>> parts() const override {
    std::vector<std::pair<std::string, std::shared_ptr<const ArraySource>>> out{{"draws", draws_}};
    if (right_) out.emplace_back("right_draws", right_);
    if (weights_) out.emplace_back("weights", weights_);
    if (members_) out.emplace_back("members", members_);   // lane loop-wiring-2
    return out;
  }

 private:
  // the values as interleaved (real, imaginary) doubles: decoding the stored bytes, no arithmetic
  static std::vector<double> complex_values(const ArraySource& a) {
    const auto bytes = a.read();
    const std::string dt = a.dtype();
    std::vector<double> out;
    if (dt == "complex128" || dt == "float64") {   // a complex value's two parts, as io may store it: the same bytes
      out.resize(bytes.size() / 8);
      std::memcpy(out.data(), bytes.data(), bytes.size());
    } else if (dt == "complex64" || dt == "float32") {
      out.resize(bytes.size() / 4);
      for (std::size_t k = 0; k < out.size(); ++k) { float c; std::memcpy(&c, bytes.data() + 4 * k, 4); out[k] = static_cast<double>(c); }
    } else {
      throw Error(code::invalid_argument, "a factored layout's draws are complex, not " + dt);
    }
    return out;
  }
  // the shape in complex values: a complex array's own, or its two parts' without the last axis
  static std::vector<std::int64_t> cells_shape(const ArraySource& a) {
    auto s = a.shape();
    const std::string dt = a.dtype();
    if ((dt == "float64" || dt == "float32") && !s.empty() && s.back() == 2) s.pop_back();
    return s;
  }
  std::shared_ptr<const ArraySource> draws_, right_, weights_;
  std::int64_t d_ = 0, f_ = 1, n_ = 0, m_ = 0;
  std::shared_ptr<const ArraySource> members_;   // lane loop-wiring-2: one member a draw (null: none)
  std::vector<std::int64_t> member_of_;

 public:
  std::shared_ptr<Selection> partition;   // lane loop-wiring: the partition its draws were made over, one draw a piece (null: none)
};

std::shared_ptr<const ArraySource> factored_values(std::shared_ptr<const ArraySource> draws, std::shared_ptr<const ArraySource> right, std::shared_ptr<const ArraySource> weights) {
  return std::make_shared<const FactoredValues>(std::move(draws), std::move(right), std::move(weights));
}


}  // namespace

std::shared_ptr<const ArraySource> memory_source(std::shared_ptr<const void> owner, const void* data, std::string dtype, std::vector<std::int64_t> shape) {
  (void)dtype_from_string(dtype);   // refused: a dtype the store does not name
  return std::make_shared<const MemorySource>(std::move(owner), data, std::move(dtype), std::move(shape));
}

std::shared_ptr<const ArraySource> factored_source(std::shared_ptr<const ArraySource> draws, std::shared_ptr<const ArraySource> right_draws, std::shared_ptr<const ArraySource> weights) {
  if (!draws) throw Error(code::invalid_argument, "a factored layout without its draws");
  return factored_values(std::move(draws), std::move(right_draws), std::move(weights));
}

std::shared_ptr<const ArraySource> factored_source(std::shared_ptr<const ArraySource> draws, std::shared_ptr<const ArraySource> right_draws, std::shared_ptr<const ArraySource> weights,
                                                   std::shared_ptr<Selection> partition) {
  if (!draws) throw Error(code::invalid_argument, "a factored layout without its draws");
  if (partition) {
    const auto pieces = partition->pieces();
    if (!pieces) throw Error(code::invalid_argument, "'" + partition->name() + "' is no partition of a line into pieces: a factored layout is made over the pieces of one");
    const auto shape = draws->shape();
    if (shape.empty() || shape[0] != pieces->count)
      throw Error(code::invalid_argument, "a factored layout made over the " + std::to_string(pieces->count) + " pieces of '" + partition->name() + "' holds one draw a piece, not " +
                                              (shape.empty() ? std::string("none") : std::to_string(shape[0])));
  }
  auto values = std::make_shared<FactoredValues>(std::move(draws), std::move(right_draws), std::move(weights));
  values->partition = std::move(partition);
  return values;
}

// lane loop-wiring-2: a factored layout with one cross-spectrum a member (its `members` part), made over a partition or none
std::shared_ptr<const ArraySource> factored_source(std::shared_ptr<const ArraySource> draws, std::shared_ptr<const ArraySource> right_draws, std::shared_ptr<const ArraySource> weights,
                                                   std::shared_ptr<Selection> partition, std::shared_ptr<const ArraySource> members) {
  if (!members) return factored_source(std::move(draws), std::move(right_draws), std::move(weights), std::move(partition));
  if (!draws) throw Error(code::invalid_argument, "a factored layout without its draws");
  auto values = std::make_shared<FactoredValues>(std::move(draws), std::move(right_draws), std::move(weights));
  values->keep_members(std::move(members));
  values->partition = std::move(partition);
  return values;
}

std::shared_ptr<Selection> partition_of(const ArraySource& values) {
  const auto* factored = dynamic_cast<const FactoredValues*>(&values);
  return factored ? factored->partition : nullptr;
}

std::shared_ptr<const ArraySource> device_source(DeviceBuffer buffer, std::string dtype, std::vector<std::int64_t> shape) {
  (void)dtype_from_string(dtype);   // refused: a dtype the store does not name
  if (buffer.device.empty()) throw Error(code::invalid_argument, "a device source names its device (\"webgpu\", \"cuda:0\", \"mps\")");
  if (!buffer.read) throw Error(code::invalid_argument, "a device source on " + buffer.device + " needs its executor's read");
  if (buffer.layout != "C" && buffer.layout != "F") throw Error(code::invalid_argument, "a device buffer's layout is \"C\" or \"F\", not " + buffer.layout);
  for (const auto d : shape) if (d < 0) throw Error(code::invalid_argument, "a negative extent in a device source's shape");
  return std::make_shared<const DeviceSource>(std::move(buffer), std::move(dtype), std::move(shape));
}

const DeviceBuffer* device_buffer(const ArraySource& source) {
  const auto* d = dynamic_cast<const DeviceSource*>(&source);
  return d ? &d->buffer() : nullptr;
}

void release_device(const ArraySource& source) {
  if (const auto* d = dynamic_cast<const DeviceSource*>(&source)) d->release();
}

bool released(const ArraySource& source) {
  const auto* d = dynamic_cast<const DeviceSource*>(&source);
  return d && d->released();
}

std::int64_t ArraySource::bytes() const { return size() * static_cast<std::int64_t>(dtype_size(dtype_from_string(dtype()))); }

template <class T>
std::shared_ptr<const ArraySource> memory_source(std::vector<T> buffer, std::vector<std::int64_t> shape) {
  auto held = std::make_shared<const std::vector<T>>(std::move(buffer));
  std::int64_t n = 1;
  for (const auto d : shape) n *= d;
  if (n != static_cast<std::int64_t>(held->size())) throw Error(code::invalid_argument, "a buffer of " + std::to_string(held->size()) + " values for a shape of " + std::to_string(n));
  const void* data = held->data();
  return memory_source(std::move(held), data, dtype_to_string(dtype_of<T>()), std::move(shape));
}
template std::shared_ptr<const ArraySource> memory_source<float>(std::vector<float>, std::vector<std::int64_t>);
template std::shared_ptr<const ArraySource> memory_source<double>(std::vector<double>, std::vector<std::int64_t>);
template std::shared_ptr<const ArraySource> memory_source<std::int32_t>(std::vector<std::int32_t>, std::vector<std::int64_t>);
template std::shared_ptr<const ArraySource> memory_source<std::int64_t>(std::vector<std::int64_t>, std::vector<std::int64_t>);

std::vector<std::string> Node::array_names() const {
  if (!stored()) {
    std::vector<std::string> out;
    for (const auto& [n, src] : sources_) out.push_back(n);
    return out;
  }
  return stored_array_names();
}

std::shared_ptr<const ArraySource> Node::array(const std::string& name) const {
  if (const auto it = sources_.find(name); it != sources_.end()) return it->second;
  if (stored() && subject_ && subject_->remote()) {   // a remote subject's: the source its copy reads through, from the description's {dtype, shape}
    const Subject::Impl& i = subject_->impl();
    const auto d = i.described.find(id());
    const Json meta = d == i.described.end() ? Json() : d->second.value("arrays", Json::object()).value(name, Json());
    if (!meta.is_object()) throw Error(code::not_found, "'" + this->name() + "' has no array `" + name + "` described");
    return sources_[name] = i.arrays(id(), name, meta);
  }
  const std::string key = stored() && subject_ ? array_key(name) : std::string();
  if (key.empty()) throw Error(code::not_found, "'" + this->name() + "' has no array `" + name + "`");
  // its dtype and shape from the package's array row, so that describing an object (listing a subject's objects) opens no array
  std::string dtype;
  std::vector<std::int64_t> shape;
  Json zarr_json;
  if (const ObjectStore* o = objects_of(subject_->impl()))
    if (const auto r = o->database().one("SELECT dtype, shape, codecs, fill_value FROM array WHERE object_id = ? AND path = ?", {Value(id()), Value(key)}))
      if (const auto* d = std::get_if<std::string>(&r->at("dtype")); d && !d->empty())
        if (const auto* h = std::get_if<std::string>(&r->at("shape"))) {
          const Json parsed = Json::parse(*h, nullptr, false);
          if (parsed.is_array()) {
            dtype = *d;
            for (const auto& n : parsed) shape.push_back(n.get<std::int64_t>());
            // a row that states the whole layout (kept since #438): its zarr.json made from the row; an older row's array opens its zarr.json
            const auto* c = std::get_if<std::string>(&r->at("codecs"));
            const Json layout = c ? Json::parse(*c, nullptr, false) : Json();
            if (layout.is_object() && layout.contains("chunk_grid") && layout.contains("codecs") && layout.contains("chunk_key_separator") && layout.contains("data_type")) {
              const auto* f = std::get_if<std::string>(&r->at("fill_value"));
              zarr_json = Json{{"zarr_format", 3}, {"node_type", "array"}, {"shape", parsed}, {"data_type", layout["data_type"]},
                               {"chunk_grid", Json{{"name", "regular"}, {"configuration", Json{{"chunk_shape", layout["chunk_grid"]}}}}},
                               {"chunk_key_encoding", Json{{"name", "default"}, {"configuration", Json{{"separator", layout["chunk_key_separator"]}}}}},
                               {"fill_value", f ? Json::parse(*f, nullptr, false) : Json()}, {"codecs", layout["codecs"]}};
            }
          }
        }
  return sources_[name] = std::make_shared<const StoreSource>(subject_, key, std::move(dtype), std::move(shape), std::move(zarr_json));
}

int Node::copy_down() const {
  int copied = 0;
  for (auto& [name, src] : sources_) {
    if (src->device().empty()) continue;
    auto held = std::make_shared<const std::vector<std::uint8_t>>(src->read());   // the one copy down
    const void* data = held->data();
    src = memory_source(std::move(held), data, src->dtype(), src->shape());
    ++copied;
  }
  return copied;
}

namespace {
// the rows [first, first + count) of an array: a region of its first axis, shaped [count, ...] (nothing is read until a read asks)
class RowsSource : public ArraySource {
 public:
  RowsSource(std::shared_ptr<const ArraySource> whole, std::int64_t first, std::int64_t count) : whole_(std::move(whole)), first_(first), count_(count) {}
  std::vector<std::int64_t> shape() const override {
    auto s = whole_->shape();
    s[0] = count_;
    return s;
  }
  std::string dtype() const override { return whole_->dtype(); }
  std::vector<std::uint8_t> read(const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) const override {
    auto a = start, b = stop;
    if (a.empty() || a.size() != b.size()) throw Error(code::invalid_argument, "a rows region has a start and a stop on every axis");
    if (a[0] < 0 || b[0] > count_ || a[0] > b[0]) throw Error(code::invalid_argument, "the region lies outside the component's rows");
    a[0] += first_;
    b[0] += first_;
    return whole_->read(a, b);
  }
  bool in_memory() const override { return whole_->in_memory(); }

 private:
  std::shared_ptr<const ArraySource> whole_;
  std::int64_t first_, count_;
};

// the faces of `whole` [m x 3] whose three vertices lie in [first, first + count), numbered from 0
template <class T>
std::shared_ptr<const ArraySource> faces_inside(const ArraySource& whole, std::int64_t first, std::int64_t count) {
  const auto bytes = whole.read();
  std::vector<T> all(bytes.size() / sizeof(T));
  std::memcpy(all.data(), bytes.data(), bytes.size());
  std::vector<T> inside;
  for (std::size_t i = 0; i + 2 < all.size(); i += 3) {
    bool in = true;
    for (int c = 0; c < 3; ++c) in = in && all[i + static_cast<std::size_t>(c)] >= first && all[i + static_cast<std::size_t>(c)] < first + count;
    if (in)
      for (int c = 0; c < 3; ++c) inside.push_back(static_cast<T>(all[i + static_cast<std::size_t>(c)] - first));
  }
  const auto rows = static_cast<std::int64_t>(inside.size() / 3);
  return memory_source(std::move(inside), {rows, 3});
}

// A COMPONENT'S FACES, read when asked: its dtype the whole array's and its shape [faces x 3] from the component's own count of faces (its rows), so that
// describing it (listing a subject's objects) reads no array; the whole faces array is read and the component's picked out on the first read only
class ComponentFacesSource : public ArraySource {
 public:
  ComponentFacesSource(std::shared_ptr<const ArraySource> whole, std::int64_t first, std::int64_t count, std::int64_t faces)
      : whole_(std::move(whole)), first_(first), count_(count), faces_(faces) {}
  std::vector<std::int64_t> shape() const override { return {faces_, 3}; }
  std::string dtype() const override { return whole_->dtype(); }
  std::vector<std::uint8_t> read(const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) const override { return made()->read(start, stop); }
  const void* data() const override { return made()->data(); }
  bool in_memory() const override { return false; }

 private:
  std::shared_ptr<const ArraySource> made() const {
    std::lock_guard<std::mutex> l(lock_);
    if (!made_) {
      made_ = whole_->dtype() == "int32" ? faces_inside<std::int32_t>(*whole_, first_, count_) : faces_inside<std::int64_t>(*whole_, first_, count_);
      if (made_->shape() != shape())
        throw Error(code::invalid_argument, "a component's faces: " + std::to_string(made_->shape()[0]) + " inside its vertices, its rows record " + std::to_string(faces_));
    }
    return made_;
  }
  std::shared_ptr<const ArraySource> whole_;
  std::int64_t first_, count_, faces_;
  mutable std::mutex lock_;
  mutable std::shared_ptr<const ArraySource> made_;
};
}  // namespace

std::shared_ptr<const ArraySource> Manifold::placed_positions() const {
  const ObjectStore* objects = subject_ ? objects_of(subject_->impl()) : nullptr;
  if (!objects) return nullptr;
  const auto row = objects->database().one(
      "SELECT p.object_id AS id FROM factor x JOIN field p ON p.object_id = x.object_id WHERE x.manifold_id = ? AND p.value_structure = 'torsor' LIMIT 1", {Value(id())});
  if (!row) return nullptr;
  const auto placement = subject_->field(std::get<std::string>(row->at("id")));
  return placement ? placement->array("values") : nullptr;
}

std::shared_ptr<const ArraySource> Manifold::array(const std::string& name) const {
  const std::string view = name + "#component";
  if (const auto it = sources_.find(view); it != sources_.end()) return it->second;
  std::shared_ptr<const ArraySource> whole;
  try {
    whole = Node::array(name);
  } catch (const Error& e) {
    // a stored derived surface (or points) holds no positions array of its own: its positions are the values of the placement, the torsor field on its vertices kept with
    // it (the classes' own description of where a manifold's positions are); asked for from there, nothing copied (#418)
    if (name != "positions" || !stored() || !subject_ || e.code() != std::string(code::not_found)) throw;
    if (const auto placed = placed_positions()) return sources_[name] = placed;
    throw;
  }
  if (!stored() || (name != "positions" && name != "faces")) return whole;
  const Json count = property("n_vertices");
  if (!count.is_number_integer()) return whole;
  const std::int64_t n = count.get<std::int64_t>();
  // a component of a surface: its own first vertex; a manifold made on a component: the component's, the parent's arrays being the longer
  std::optional<std::int64_t> first;
  bool is_component = false;
  if (const Json from = property("from_index"); from.is_number_integer() && std::holds_alternative<std::shared_ptr<Manifold>>(relation("component_of"))) {
    first = from.get<std::int64_t>();
    is_component = true;
  } else if (name == "positions") {
    const Related derived = relation("derived_from");
    if (const auto* base = std::get_if<std::shared_ptr<Manifold>>(&derived); base && *base) {
      const Json from_base = (*base)->property("from_index");
      if (from_base.is_number_integer() && (*base)->property("n_vertices") == count && std::holds_alternative<std::shared_ptr<Manifold>>((*base)->relation("component_of")))
        first = from_base.get<std::int64_t>();
    }
  }
  if (!first) return whole;
  const auto total = whole->shape().empty() ? std::int64_t{0} : whole->shape()[0];
  if (name == "positions") {
    if (total == n) return whole;   // already its own rows
    if (*first < 0 || *first + n > total)
      throw Error(code::invalid_argument, "'" + this->name() + "': its vertices [" + std::to_string(*first) + ", " + std::to_string(*first + n) + ") lie outside the " +
                                              std::to_string(total) + " of the arrays it is stored over");
    return sources_[view] = std::make_shared<RowsSource>(whole, *first, n);
  }
  if (!is_component) return whole;   // a made-on manifold's faces are its own
  if (whole->dtype() != "int32" && whole->dtype() != "int64") throw Error(code::unsupported, "'" + this->name() + "': faces of type " + whole->dtype() + " are not read as a component's");
  if (const auto faces = cells(2)) return sources_[view] = std::make_shared<const ComponentFacesSource>(whole, *first, n, *faces);   // nothing read until asked
  if (whole->dtype() == "int32") return sources_[view] = faces_inside<std::int32_t>(*whole, *first, n);
  if (whole->dtype() == "int64") return sources_[view] = faces_inside<std::int64_t>(*whole, *first, n);
  throw Error(code::unsupported, "'" + this->name() + "': faces of type " + whole->dtype() + " are not read as a component's");
}

std::string Manifold::array_key(const std::string& name) const {
  const Json& keys = own_.value("arrays_", Json::object());
  return keys.is_object() && keys.contains(name) && keys[name].is_string() ? keys[name].get<std::string>() : std::string();
}
std::vector<std::string> Manifold::stored_array_names() const {
  std::vector<std::string> out;
  if (const Json& keys = own_.value("arrays_", Json::object()); keys.is_object())
    for (auto it = keys.begin(); it != keys.end(); ++it) if (it.value().is_string()) out.push_back(it.key());
  return out;
}
namespace {
// A FACTORED field's parts by name, each at its own path: the object store's `paths`, or a subject package row's `parts_json` (the same object)
Json factored_paths(const Json& row) {
  if (const Json p = row.value("paths", Json()); p.is_object()) return p;
  Json p = row.value("parts_json", Json());
  if (p.is_string()) p = Json::parse(p.get<std::string>(), nullptr, false);
  return p.is_object() ? p : Json::object();
}
}  // namespace
std::string Field::array_key(const std::string& name) const {
  if (row().value("layout", std::string()) == "factored") {   // a factored layout: each part at its own path
    const Json paths = factored_paths(row());
    return paths.contains(name) && paths[name].is_string() ? paths[name].get<std::string>() : std::string();
  }
  return name == "values" && row().value("layout", std::string()) == "dense" && row().contains("path") && row()["path"].is_string() ? row()["path"].get<std::string>() : std::string();
}
std::vector<std::string> Field::stored_array_names() const {
  if (row().value("layout", std::string()) == "factored") {
    std::vector<std::string> out;
    const Json paths = factored_paths(row());
    for (auto it = paths.begin(); it != paths.end(); ++it) out.push_back(it.key());
    return out;
  }
  return array_key("values").empty() ? std::vector<std::string>{} : std::vector<std::string>{"values"};
}
std::string Operator::array_key(const std::string& name) const {
  const std::string layout = row().value("layout", std::string());
  if (layout == "function") {   // a stored operator of a declared form: each array by its role at its own path
    const Json paths = row().value("paths", Json::object());
    return paths.is_object() && paths.contains(name) && paths[name].is_string() ? paths[name].get<std::string>() : std::string();
  }
  if (!row().contains("path") || !row()["path"].is_string()) return {};
  const std::string path = row()["path"].get<std::string>();
  if (layout == "dense") return name == "values" ? path : std::string();
  if (layout == "csr" || layout == "csc") return name == "data" || name == "indices" || name == "indptr" ? path + "/" + name : std::string();
  return {};
}
std::vector<std::string> Operator::stored_array_names() const {
  const std::string layout = row().value("layout", std::string());
  if (layout == "function") {
    std::vector<std::string> out;
    if (const Json paths = row().value("paths", Json::object()); paths.is_object())
      for (auto it = paths.begin(); it != paths.end(); ++it) out.push_back(it.key());
    return out;
  }
  if (!row().contains("path") || !row()["path"].is_string()) return {};
  if (layout == "dense") return {"values"};
  if (layout == "csr" || layout == "csc") return {"data", "indices", "indptr"};
  return {};
}
std::shared_ptr<const ArraySource> Field::array(const std::string& name) const {
  if (const auto it = sources_.find(name); it != sources_.end()) return it->second;
  if (row().value("layout", std::string()) == "factored") {
    // A FACTORED LAYOUT read back (from a store, an object file or a remote copy): its complex parts as complex values, its `values` the read of a region
    // that sums the draws for that region alone (the layout's decoding, as a sparse layout's: no dense array is stored, carried or opened)
    if (name == "values") {
      const auto names = stored() ? stored_array_names() : std::vector<std::string>{};
      const auto has = [&](const char* part) { return sources_.count(part) || std::find(names.begin(), names.end(), part) != names.end(); };
      std::shared_ptr<const ArraySource> right, weights;
      if (has("right_draws")) right = array("right_draws");
      if (has("weights")) weights = array("weights");
      if (has("members")) return sources_[name] = factored_source(array("draws"), std::move(right), std::move(weights), nullptr, array("members"));   // lane loop-wiring-2
      return sources_[name] = factored_values(array("draws"), std::move(right), std::move(weights));
    }
    if (!stored()) return Node::array(name);
    auto src = Node::array(name);
    if (name != "weights" && name != "members") src = std::make_shared<const ComplexView>(src);
    return sources_[name] = src;
  }
  auto src = Node::array(name);
  if (stored() && name == "values" && row().value("value_type", std::string()) == "complex") src = sources_[name] = std::make_shared<const ComplexView>(src);
  return src;
}

std::string Selection::array_key(const std::string& name) const {
  return name == "values" && row().contains("array_path") && row()["array_path"].is_string() ? row()["array_path"].get<std::string>() : std::string();
}
std::vector<std::string> Selection::stored_array_names() const { return array_key("values").empty() ? std::vector<std::string>{} : std::vector<std::string>{"values"}; }

// ── Subject ─────────────────────────────────────────────────────────────────────────────────────────────────────────

Subject::Subject(Json row, std::unique_ptr<Impl> impl) : Instance(Class::subject, std::move(row)), impl_(std::move(impl)) {}
Subject::~Subject() = default;

std::shared_ptr<Dataset> Subject::dataset_instance() const { return impl_->dataset; }
Json Subject::package_description() const {
  const Impl& i = *impl_;
  if (i.remote || i.package.empty() || !i.db) return Json();   // a remote copy's or a one-database dataset's subject: no package record
  return read_package_record(*i.db).description;
}

namespace {

// the instance of a stored thing of the subject by id (made from its row on first use); nullptr when the database holds no such row
template <class T>
struct Kind;
template <>
struct Kind<Manifold> {
  static constexpr const char* table = "manifold";
};
template <>
struct Kind<Field> {
  static constexpr const char* table = "field";
};
template <>
struct Kind<Selection> {
  static constexpr const char* table = "selection";
};
template <>
struct Kind<Operator> {
  static constexpr const char* table = "operator";
};

}  // namespace

// the instances, one per id
namespace detail {

std::shared_ptr<Manifold> make_manifold(const Records& rec, const std::string& id, const std::shared_ptr<Subject>& s) {
  const auto m = rec.manifolds().read(id);
  if (!m) return nullptr;
  Json own = Json::object();
  // a tetrahedral mesh is stored in the table of type tetrahedral; its kind is volume, its topology simplicial (a lattice is a volume of topology lattice)
  own["kind"] = m->row.type == "product" ? Json() : m->row.type == "tetrahedral" ? Json("volume") : Json(m->row.type);
  if (m->topology) {
    own["topology_kind"] = m->topology->kind;
    own["rank"] = m->topology->rank;
    own["n_components"] = m->topology->n_components;
    own["closed"] = m->topology->closed ? Json(*m->topology->closed != 0) : Json();
    own["orientable"] = m->topology->orientable ? Json(*m->topology->orientable != 0) : Json();
    own["winding"] = m->topology->winding ? Json(*m->topology->winding) : Json();
  }
  own["form"] = m->geometry ? Json(m->geometry->form) : Json();
  own["coordinate_system"] = m->coordinate_system ? m->coordinate_system->to_json() : Json();
  Json factors = Json::array();
  for (const auto& d : m->dimensions)
    if (d.manifold_id) factors.push_back(*d.manifold_id);
  own["factors_"] = factors;   // private: made_by reads it
  Json keys = Json::object();   // private: the arrays' keys (array() reads them lazily)
  if (m->geometry && m->geometry->positions_path) keys["positions"] = *m->geometry->positions_path;
  for (const auto& c : m->cells) keys[c.rank == 2 ? "faces" : c.rank == 1 ? "edges" : c.rank == 3 ? "volumes" : "cells_" + std::to_string(c.rank)] = c.path;
  own["arrays_"] = keys;
  // a closed-form line: where it starts, its step, its unit
  const bool line = m->geometry && m->geometry->form == "closed_form" && m->dimensions.size() == 1;
  own["origin"] = line && m->dimensions[0].origin ? Json(*m->dimensions[0].origin) : Json();
  own["spacing"] = line && m->dimensions[0].spacing ? Json(*m->dimensions[0].spacing) : Json();
  own["unit"] = line && m->dimensions[0].unit ? Json(*m->dimensions[0].unit) : Json();
  // the EXTENT: a stored manifold's from its row (recorded when it was added); a closed-form line's from its count, spacing and origin; else null
  // (a row written before the extent: the grid computes it from the positions once, and says so)
  const Json producer = m->row.producer_json.is_string() ? Json::parse(m->row.producer_json.get<std::string>(), nullptr, false) : m->row.producer_json;
  const Json extent = producer.is_object() ? producer.value("extent", Json()) : Json();
  own["measure"] = extent.is_object() ? extent.value("measure", Json()) : Json();
  // a round SPHERE, as its maker recorded it in the producer (Manifold::surface's `sphere`); null otherwise (a malformed record: none)
  try { own["sphere"] = sphere_record(producer.is_object() ? producer.value("sphere", Json()) : Json()); } catch (const Error&) { own["sphere"] = Json(); }
  own["intrinsic"] = producer.is_object() && producer.value("intrinsic", Json()) == Json(true);   // an intrinsic triangulation, as its maker recorded it (false without a record)
  own["bounding_box"] = extent.is_object() ? extent.value("bounding_box", Json()) : Json();
  // ITS GRID (a surface's, a graph manifold's): the record from its row, the two arrays in its node (writer.h, ManifoldGrid); a manifold stored before grids
  // were stored with it has none (Unit::grid adds it), and its measure from the grid's record when the row has no extent
  Json grid = producer.is_object() ? producer.value("grid", Json()) : Json();
  if (grid.is_object() && grid.contains("codes") && grid.contains("order")) {
    keys["grid_codes"] = grid["codes"];
    keys["grid_order"] = grid["order"];
    own["arrays_"] = keys;
    grid.erase("codes");
    grid.erase("order");
    if (own["measure"].is_null() && grid.contains("measure")) own["measure"] = grid["measure"];
  } else {
    grid = Json();
  }
  own["grid_record"] = grid;
  // a closed-form geometry (a line, an image, a volume: the product of its lines): its axes, and its extent from them
  Json dims = Json::array();
  bool closed = m->geometry && m->geometry->form == "closed_form" && !m->dimensions.empty();
  double total = 1;
  Json lo = Json::array(), hi = Json::array();
  for (const auto& d : m->dimensions) {
    if (!d.spacing || d.manifold_id) { closed = false; break; }
    const double h = *d.spacing, o = d.origin.value_or(0.0), n = static_cast<double>(d.n_vertices);
    dims.push_back(Json{{"name", d.name ? Json(*d.name) : Json()}, {"n", d.n_vertices}, {"spacing", h}, {"origin", o}, {"unit", d.unit ? Json(*d.unit) : Json()}});
    total *= n * h;   // the samples' dual cells
    lo.push_back(o);
    hi.push_back(o + (n - 1) * h);
  }
  own["dimensions"] = closed ? dims : Json();
  if (m->row.type == "volume" && closed && dims.size() == 3) {   // a stored volume's lattice: its counts and axes from its dimensions, its placement from its record (null when it has none: an imported one's is an operator)
    own["shape"] = Json::array({dims[0]["n"], dims[1]["n"], dims[2]["n"]});
    own["axes"] = Json::array({dims[0]["name"], dims[1]["name"], dims[2]["name"]});
    Json transform = Json();
    const Json flat = producer.is_object() ? producer.value("voxel_to_mm", Json()) : Json();
    if (flat.is_array() && flat.size() == 16) {
      transform = Json::array();
      for (int r = 0; r < 4; ++r) transform.push_back(Json::array({flat[4 * r], flat[4 * r + 1], flat[4 * r + 2], flat[4 * r + 3]}));
    }
    own["voxel_to_mm"] = transform;
  }
  if (closed) {
    own["measure"] = total;
    own["bounding_box"] = Json{{"min", lo}, {"max", hi}};
  }
  return std::make_shared<Manifold>(m->row.to_json(), std::move(own), s);
}

std::shared_ptr<Selection> make_selection(const Records& rec, const std::string& id, const std::shared_ptr<Subject>& s) {
  const auto r = rec.selections().read(id);
  if (!r) return nullptr;
  Json factors = Json::array();
  for (const auto& f : rec.selections().factors(id)) factors.push_back(Json{{"selection", f.factor_selection_id}, {"level", f.level ? Json(*f.level) : Json()}});
  return std::make_shared<Selection>(r->to_json(), std::move(factors), s);
}

}  // namespace detail

namespace {

template <class T>
std::shared_ptr<T> make(const Records& rec, const std::string& id, const std::shared_ptr<Subject>& s) {
  if constexpr (std::is_same_v<T, Manifold>) return detail::make_manifold(rec, id, s);
  else if constexpr (std::is_same_v<T, Selection>) return detail::make_selection(rec, id, s);
  else if constexpr (std::is_same_v<T, Field>) {
    const auto r = rec.fields().read(id);
    return r ? std::make_shared<Field>(r->to_json(), s) : nullptr;
  } else {
    const auto r = rec.operators().read(id);
    return r ? std::make_shared<Operator>(r->to_json(), s) : nullptr;
  }
}

}  // namespace

// the instance for an id, made on first use while none is held; nullptr when the subject's database holds no such row
// a remote subject's stored object, made from its description (its row, and a manifold's own properties, a selection's factors); nullptr when none
template <class T>
std::shared_ptr<T> from_description(const Subject::Impl& i, const std::string& id, const std::shared_ptr<Subject>& s) {
  const auto it = i.described.find(id);
  if (it == i.described.end() || it->second.value("class", std::string()) != Kind<T>::table) return nullptr;
  const Json& d = it->second;
  if constexpr (std::is_same_v<T, Manifold>) return std::make_shared<Manifold>(d.at("row"), d.value("own", Json::object()), s);
  else if constexpr (std::is_same_v<T, Selection>) return std::make_shared<Selection>(d.at("row"), d.value("factors", Json::array()), s);
  else return std::make_shared<T>(d.at("row"), s);
}

// AN OBJECT ONLY THE STORE HOLDS (a labelling kept as an integer field, its lookup table, a statistic kept as a field): made from its rows; its row is
// {id, name, subject_id} and what its arrays' keys need (a field's values path, a manifold's cell arrays), its relations its factors' ids
template <class T>
std::shared_ptr<T> from_store(const Subject::Impl& i, const std::string& id, const std::shared_ptr<Subject>& s) {
  const ObjectStore* o = objects_of(i);
  if (!o) return nullptr;
  const auto kept = o->object(id);
  if (!kept || kept->cls != Kind<T>::table) return nullptr;
  const auto names = o->names_of(id);
  Json row{{"id", id}, {"name", names.empty() ? Json(id) : Json(names.front())}, {"subject_id", s->id()}};
  std::map<std::string, std::string> paths;
  for (const auto& a : orm::array_key(o->database(), id))
    if (a.path) paths[a.part] = *a.path;
  if constexpr (std::is_same_v<T, Manifold>) {
    Json keys = Json::object();
    for (const auto& [part, path] : paths) keys[part == "cells_2" ? "faces" : part == "cells_1" ? "edges" : part == "cells_3" ? "volumes" : part] = path;
    auto m = std::make_shared<Manifold>(std::move(row), Json{{"arrays_", keys}, {"factors_", Json::array()}}, s);
    return m;
  } else if constexpr (std::is_same_v<T, Field>) {
    if (kept->factors.size() == 1) row["manifold_id"] = kept->factors.front().value("manifold_id", Json());
    if (kept->factors.size() > 1) {   // a field on a product: its factors' manifolds in order, whose product its manifold is (Field::relation)
      Json factors = Json::array();
      for (const auto& f : kept->factors) factors.push_back(f.value("manifold_id", Json()));
      row["factor_manifolds"] = factors;
    }
    if (const auto v = paths.find("values"); v != paths.end()) {
      row["layout"] = "dense";
      row["path"] = v->second;
    } else if (paths.count("draws")) {   // a factored layout (a cross-spectrum kept as its draws): each part at its own path; its values a read that sums them
      row["layout"] = "factored";
      Json parts = Json::object();
      for (const auto& [part, path] : paths) parts[part] = path;
      row["paths"] = parts;
    }
    return std::make_shared<Field>(std::move(row), s);
  } else if constexpr (std::is_same_v<T, Selection>) {
    if (!kept->factors.empty()) row["manifold_id"] = kept->factors.front().value("manifold_id", Json());
    return std::make_shared<Selection>(std::move(row), Json::array(), s);
  } else {
    row["from_manifold_id"] = kept->type.value("in_manifold_id", Json());
    row["to_manifold_id"] = kept->type.value("out_manifold_id", Json());
    const std::string form = kept->type.value("form", std::string());
    if (!form.empty() && form != "dense" && form != "sparse" && nxr::operators::findOperationOfForm(form)) {
      // AN OPERATOR OF A DECLARED FORM (a convolution's weights, a channel map, a neighbour table): its form, its numbers (kept where it was made) and its
      // arrays by role, each at its own path; read back as the same function it was stored from
      Json params = Json::object();
      if (kept->import_source.is_object() && kept->import_source.contains("made_as") && kept->import_source["made_as"].is_object())
        params = kept->import_source["made_as"].value("parameters", Json::object());
      row["layout"] = "function";
      row["form"] = form;
      row["params_json"] = params;
      Json roles = Json::object();
      for (const auto& [part, path] : paths) roles[part] = path;
      row["paths"] = roles;
      return std::make_shared<Operator>(std::move(row), s);
    }
    if (const auto v = paths.find("values"); v != paths.end()) {
      row["layout"] = "dense";
      row["path"] = v->second;
      // A DENSE OPERATOR KEEPS WHAT IT WAS MADE WITH (#465): its numbers (`over`: channels or cells), kept where it was made, and its rows and columns from its
      // values' array row (no array opened)
      if (kept->import_source.is_object() && kept->import_source.contains("made_as") && kept->import_source["made_as"].is_object())
        row["params_json"] = kept->import_source["made_as"].value("parameters", Json::object());
      for (const auto& a : kept->arrays) {
        if (a.value("part", std::string()) != "values") continue;
        Json shape = a.value("shape", Json());
        if (shape.is_string()) shape = Json::parse(shape.get<std::string>(), nullptr, false);
        if (shape.is_array() && shape.size() == 2) { row["n_rows"] = shape[0]; row["n_cols"] = shape[1]; }
        if (a.contains("dtype") && a["dtype"].is_string()) row["data_type"] = a["dtype"];
      }
    }
    return std::make_shared<Operator>(std::move(row), s);
  }
}

// the object a name resolves to in the subject's store (its refs in the subject's scope), when it is of class T
template <class T>
std::optional<std::string> store_named(const Subject& s, const Subject::Impl& i, const std::string& name) {
  const ObjectStore* o = objects_of(i);
  if (!o) return std::nullopt;
  const auto id = o->resolve(RefScope{s.id(), ""}, name);
  if (!id) return std::nullopt;
  const auto kept = o->object(*id);
  return kept && kept->cls == Kind<T>::table ? id : std::nullopt;
}

template <class T>
std::shared_ptr<T> instance(const Subject& subject, Subject::Impl& i, std::map<std::string, std::weak_ptr<T>>& map, const std::string& id) {
  if (auto p = live(map, id)) return p;
  const auto self = std::const_pointer_cast<Subject>(subject.shared_from_this());
  auto p = i.remote ? from_description<T>(i, id, self) : make<T>(i.rec(), id, self);
  if (!p && !i.remote) p = from_store<T>(i, id, self);
  if (p) {
    p->attributes();   // its rows read now, with the object (in a page, inside the `_io` read that brings it): a property read later opens nothing
    map[id] = p;
  }
  return p;
}

namespace {

// a remote subject's: by id, else the one described with that name
template <class T>
std::shared_ptr<T> remote_named(const Subject& s, Subject::Impl& i, std::map<std::string, std::weak_ptr<T>>& map, const std::string& key) {
  if (auto p = instance<T>(s, i, map, key)) return p;
  std::vector<std::string> ids;
  for (const auto& [id, d] : i.described)
    if (d.value("class", std::string()) == Kind<T>::table && d.at("row").value("name", std::string()) == key) ids.push_back(id);
  if (ids.empty()) throw Error(code::not_found, s.name() + ": no " + Kind<T>::table + " `" + key + "` described to this copy");
  if (ids.size() > 1) throw Error(code::ambiguous, s.name() + ": several " + Kind<T>::table + "s are named `" + key + "`");
  return instance<T>(s, i, map, ids.front());
}
template <class T>
std::vector<std::shared_ptr<T>> remote_all(const Subject& s, Subject::Impl& i, std::map<std::string, std::weak_ptr<T>>& map) {
  std::vector<std::shared_ptr<T>> out;
  for (const auto& [id, d] : i.described)
    if (d.value("class", std::string()) == Kind<T>::table) out.push_back(instance<T>(s, i, map, id));
  return out;
}

template <class T, class Repo, class Where>
std::shared_ptr<T> by_name_or_id(const Subject& s, Subject::Impl& i, std::map<std::string, std::weak_ptr<T>>& map, const Repo& repo, const std::string& key) {
  if (auto p = instance<T>(s, i, map, key)) return p;
  Where w;
  w.subject_id = s.id();
  w.name = key;
  const auto row = repo.find(w);
  if (row) return instance<T>(s, i, map, row->id);
  if (const auto id = store_named<T>(s, i, key)) return instance<T>(s, i, map, *id);   // a name only the store holds
  throw Error(code::not_found, s.name() + ": no " + Kind<T>::table + " `" + key + "`");
}

template <class T, class Repo, class Where>
std::vector<std::shared_ptr<T>> all_of(const Subject& s, Subject::Impl& i, std::map<std::string, std::weak_ptr<T>>& map, const Repo& repo) {
  Where w;
  w.subject_id = s.id();
  std::vector<std::shared_ptr<T>> out;
  std::set<std::string> listed;
  for (const auto& r : repo.list(w)) {
    out.push_back(instance<T>(s, i, map, r.id));
    listed.insert(r.id);
  }
  // and the objects of this class only the store holds (kept through the session's object store, named in this subject): each once
  if (const ObjectStore* o = objects_of(i))
    for (const auto& [name, id] : o->named_only_here(s.id(), Kind<T>::table))
      if (listed.insert(id).second)
        if (auto p = instance<T>(s, i, map, id)) out.push_back(std::move(p));
  return out;
}

}  // namespace

std::shared_ptr<Manifold> Subject::manifold(const std::string& k) const {
  if (impl_->remote) return remote_named<Manifold>(*this, *impl_, impl_->manifolds, k);
  const Records rec = impl_->rec();
  return by_name_or_id<Manifold, records::Manifolds, records::ManifoldWhere>(*this, *impl_, impl_->manifolds, rec.manifolds(), k);
}
std::shared_ptr<Field> Subject::field(const std::string& k) const {
  if (impl_->remote) return remote_named<Field>(*this, *impl_, impl_->fields, k);
  const Records rec = impl_->rec();
  return by_name_or_id<Field, records::Fields, records::FieldWhere>(*this, *impl_, impl_->fields, rec.fields(), k);
}
std::shared_ptr<Selection> Subject::selection(const std::string& k) const {
  if (impl_->remote) return remote_named<Selection>(*this, *impl_, impl_->selections, k);
  const Records rec = impl_->rec();
  return by_name_or_id<Selection, records::Selections, records::SelectionWhere>(*this, *impl_, impl_->selections, rec.selections(), k);
}
std::shared_ptr<Operator> Subject::operator_(const std::string& k) const {
  if (impl_->remote) return remote_named<Operator>(*this, *impl_, impl_->operators, k);
  const Records rec = impl_->rec();
  return by_name_or_id<Operator, records::Operators, records::OperatorWhere>(*this, *impl_, impl_->operators, rec.operators(), k);
}
std::vector<std::shared_ptr<Manifold>> Subject::manifolds() const {
  if (impl_->remote) return remote_all<Manifold>(*this, *impl_, impl_->manifolds);
  const Records rec = impl_->rec();
  return all_of<Manifold, records::Manifolds, records::ManifoldWhere>(*this, *impl_, impl_->manifolds, rec.manifolds());
}
std::vector<std::shared_ptr<Field>> Subject::fields() const {
  if (impl_->remote) return remote_all<Field>(*this, *impl_, impl_->fields);
  const Records rec = impl_->rec();
  return all_of<Field, records::Fields, records::FieldWhere>(*this, *impl_, impl_->fields, rec.fields());
}
std::vector<std::shared_ptr<Selection>> Subject::selections() const {
  if (impl_->remote) return remote_all<Selection>(*this, *impl_, impl_->selections);
  const Records rec = impl_->rec();
  return all_of<Selection, records::Selections, records::SelectionWhere>(*this, *impl_, impl_->selections, rec.selections());
}
std::shared_ptr<Selection> Selection::made(Json row, std::shared_ptr<Subject> subject) {
  if (!subject) throw Error(code::invalid_argument, "a made selection belongs to a subject");
  if (!row.contains("id") || !row["id"].is_string()) throw Error(code::invalid_argument, "a made selection's row has its id");
  auto p = std::make_shared<Selection>(std::move(row), Json::array(), std::move(subject));
  p->stored_ = false;
  return p;
}

void Subject::adopt(const std::shared_ptr<Selection>& made) const {
  if (!made || (made->holder() && made->holder()->id() != id())) throw Error(code::invalid_argument, "adopt: the selection is not one of " + name() + "'s");
  if (made->stored()) throw Error(code::invalid_argument, "adopt: selection " + made->id() + " is stored already");
  if (auto held = live(impl_->selections, made->id()); held && held != made) throw Error(code::ambiguous, "adopt: another instance of selection " + made->id() + " is held");
  const auto self = std::const_pointer_cast<Subject>(shared_from_this());
  const auto stored = impl_->remote ? from_description<Selection>(*impl_, made->id(), self) : detail::make_selection(impl_->rec(), made->id(), self);
  if (!stored) throw Error(code::not_found, "adopt: " + name() + " holds no selection " + made->id() + " (store it first)");
  made->row_ = stored->row();
  made->factors_ = stored->factors_;
  made->subject_ = self;
  made->stored_ = true;
  made->attributes_.reset();
  if (!impl_->remote) made->sources_.clear();   // a remote subject's copy keeps the values it holds: the same bytes as stored
  impl_->selections[made->id()] = made;
}

void Subject::adopt(const std::shared_ptr<Manifold>& made) const {
  if (!made) throw Error(code::invalid_argument, "adopt: no manifold");
  if (made->stored()) throw Error(code::invalid_argument, "adopt: manifold " + made->id() + " is stored already");
  if (made->holder() && made->holder()->id() != id()) throw Error(code::invalid_argument, "adopt: manifold " + made->name() + " lies in " + made->holder()->name());
  if (auto held = live(impl_->manifolds, made->id()); held && held != made) throw Error(code::ambiguous, "adopt: another instance of manifold " + made->id() + " is held");
  const auto self = std::const_pointer_cast<Subject>(shared_from_this());
  const auto stored = impl_->remote ? from_description<Manifold>(*impl_, made->id(), self) : detail::make_manifold(impl_->rec(), made->id(), self);
  if (!stored) throw Error(code::not_found, "adopt: " + name() + " holds no manifold " + made->id() + " (store it first)");
  made->row_ = stored->row();
  made->own_ = stored->own_;
  made->subject_ = self;
  made->stored_ = true;
  made->attributes_.reset();
  if (!impl_->remote) made->sources_.clear();   // its arrays are read from the store from now on (a remote copy keeps the bytes it holds)
  impl_->manifolds[made->id()] = made;
}

void Subject::adopt(const std::shared_ptr<Field>& made) const {
  if (!made) throw Error(code::invalid_argument, "adopt: no field");
  if (made->stored()) throw Error(code::invalid_argument, "adopt: field " + made->id() + " is stored already");
  if (made->holder() && made->holder()->id() != id()) throw Error(code::invalid_argument, "adopt: field " + made->name() + " lies in " + made->holder()->name());
  if (auto held = live(impl_->fields, made->id()); held && held != made) throw Error(code::ambiguous, "adopt: another instance of field " + made->id() + " is held");
  if (impl_->remote) {
    const auto stored = from_description<Field>(*impl_, made->id(), std::const_pointer_cast<Subject>(shared_from_this()));
    if (!stored) throw Error(code::not_found, "adopt: " + name() + " holds no field " + made->id() + " (store it first)");
    made->row_ = stored->row();
  } else {
    const auto r = impl_->rec().fields().read(made->id());
    const auto kept = r ? nullptr : from_store<Field>(*impl_, made->id(), std::const_pointer_cast<Subject>(shared_from_this()));   // a field only the store holds
    if (!r && !kept) throw Error(code::not_found, "adopt: " + name() + " holds no field " + made->id() + " (store it first)");
    made->row_ = r ? r->to_json() : kept->row();
    made->sources_.clear();
  }
  made->subject_ = std::const_pointer_cast<Subject>(shared_from_this());
  made->stored_ = true;
  made->attributes_.reset();
  impl_->fields[made->id()] = made;
}

std::vector<std::shared_ptr<Operator>> Subject::operators() const {
  if (impl_->remote) return remote_all<Operator>(*this, *impl_, impl_->operators);
  const Records rec = impl_->rec();
  return all_of<Operator, records::Operators, records::OperatorWhere>(*this, *impl_, impl_->operators, rec.operators());
}

Related Subject::resolve(const std::string& table, const std::string& id) const {
  Impl& i = *impl_;
  auto wrap = [&](auto p) -> Related { return p ? Related(p) : Related(missing(table, id)); };
  if (table == "manifold") return wrap(instance<Manifold>(*this, i, i.manifolds, id));
  if (table == "field") return wrap(instance<Field>(*this, i, i.fields, id));
  if (table == "selection") return wrap(instance<Selection>(*this, i, i.selections, id));
  if (table == "operator") return wrap(instance<Operator>(*this, i, i.operators, id));
  if (i.remote) {   // what was described to this copy, nothing more
    if (table == "subject" && id == this->id()) return std::const_pointer_cast<Subject>(shared_from_this());
    if (table == "dataset" && id == i.dataset->id()) return i.dataset;
    const auto r = i.rows.find(table + "/" + id);
    return r != i.rows.end() ? Related(r->second) : Related(missing(table, id));
  }
  if (table == "subject") {
    if (id == this->id()) return std::const_pointer_cast<Subject>(shared_from_this());
    try {
      return i.dataset->subject(id);
    } catch (const Error& e) {
      if (e.code() != code::not_found) throw;   // not a member of the dataset: the row this package holds (an anchor row), below
    }
  }
  if (table == "dataset" && id == i.dataset->id()) return i.dataset;
  const auto r = i.db->read(table, id);
  if (!r) return Related(missing(table, id));
  Json row = row_json(*r);
  if (table == "coordinate_system" && (!row.contains("axes") || row["axes"].is_null()))   // a package made before the column: the axes known by the system's name
    if (const auto axes = known_axes(row.value("name", std::string()))) row["axes"] = *axes;
  return Related(std::move(row));
}

std::optional<StoredState> Subject::stored_state(const std::string& id) const {
  if (impl_->remote) return std::nullopt;
  const ObjectStore* o = objects_of(*impl_);
  return o ? o->stored_state(id) : std::nullopt;
}

std::shared_ptr<Instance> Subject::made_by(const std::string& derivation_id, const std::string& output) const {
  if (impl_->remote) return nullptr;
  const ObjectStore* o = objects_of(*impl_);
  if (!o) return nullptr;
  const auto id = o->find(derivation_id, output);
  if (!id) return nullptr;
  if (o->stored_state(*id) == StoredState::recipe) return nullptr;   // a recipe (rows, no arrays) is never a cache hit: the step is computed
  const auto kept = o->object(*id);
  if (!kept) return nullptr;
  if (kept->cls == "manifold") return manifold(*id);
  if (kept->cls == "field") return field(*id);
  if (kept->cls == "selection") return selection(*id);
  return operator_(*id);
}

Related Subject::relation(const std::string& name) const {
  const auto id = column_text(name);
  if (!id) return std::monostate{};
  return resolve(find_relation(Class::subject, name)->table, *id);
}

Related Node::relation(const std::string& name) const {
  const auto id = column_text(name);
  if (!id || !subject_) return std::monostate{};   // a made object with no subject relates to nothing stored
  return subject_->resolve(find_relation(class_of(), name)->table, *id);
}

Related Field::relation(const std::string& name) const {
  if (on_ && name == "manifold") return on_;
  if (name == "manifold" && subject_ && row().contains("factor_manifolds") && row()["factor_manifolds"].is_array()) {   // a stored field on a product: the product of its factors' manifolds, as it was made
    std::vector<std::shared_ptr<Manifold>> factors;
    for (const auto& id : row()["factor_manifolds"]) {
      const Related r = subject_->resolve("manifold", id.get<std::string>());
      const auto* factor = std::get_if<std::shared_ptr<Manifold>>(&r);
      if (!factor) return std::monostate{};
      factors.push_back(*factor);
    }
    return product(factors);
  }
  return Node::relation(name);
}

// ── Manifold, Selection ─────────────────────────────────────────────────────────────────────────────────────────────

namespace {
// a volume's axes' names, from its own properties (its `dimensions`; a nameless axis is i, j or k by its place); none for a manifold that is no volume of closed form
std::vector<std::string> volume_axis_names(const Json& own) {
  const auto kind = own.find("kind");
  const auto dims = own.find("dimensions");
  if (kind == own.end() || *kind != "volume" || dims == own.end() || !dims->is_array() || dims->size() != 3) return {};
  std::vector<std::string> names;
  for (std::size_t k = 0; k < 3; ++k) {
    const Json n = (*dims)[k].value("name", Json());
    names.push_back(n.is_string() && !n.get<std::string>().empty() ? n.get<std::string>() : std::string(1, "ijk"[k]));
  }
  return names;
}
// a volume's line along an axis: the volume's id and the axis (the same volume, the same line)
std::string volume_line_id(const std::string& volume_id, const std::string& axis) { return volume_id + "#" + axis; }

// ── WHAT A SPACE IS, HOW IT IS MESHED, ITS SPECTRAL BASIS: derived from attributes (classes.h, Manifold::kind's note); no array is read ──

std::string text_or(const Json& j, const std::string& otherwise = "") { return j.is_string() ? j.get<std::string>() : otherwise; }

// THE SIGNATURE of a manifold's top cell: the dimensions of the simplices it is a product of (a simplotope: a cube is (1,1,1), a triangular prism (2,1),
// a tetrahedron (3), a tesseract (1,1,1,1)). From attributes only. Null when not known, or when the mesh mixes shapes (`mixed` is then set).
// A manifold of its own topology (not a product): a path or circle (1), a graph (1), a lattice one 1 per axis, a simplicial complex its rank, points (0).
Json own_signature(const Manifold& m, bool& mixed) {
  const std::string topology = text_or(m.property("topology_kind"));
  const Json rank = m.property("rank");
  const auto ones = [](std::size_t n) { return Json(std::vector<int>(n, 1)); };
  if (topology == "path" || topology == "circle" || topology == "graph") return Json::array({1});
  if (topology == "none") return Json::array({0});
  if (topology == "lattice") {
    const Json dims = m.property("dimensions");
    if (dims.is_array() && !dims.empty()) return ones(dims.size());
    return rank.is_number_integer() && rank.get<int>() > 0 ? ones(static_cast<std::size_t>(rank.get<int>())) : Json();
  }
  if (topology == "simplicial") return rank.is_number_integer() ? Json::array({rank.get<int>()}) : Json();
  if (!topology.empty() && topology != "product") { mixed = true; return Json(); }   // a mesh of several shapes (prisms with tetrahedra)
  const std::string kind = m.kind().value_or("");   // no topology recorded: from its kind
  if (kind == "line") return Json::array({1});
  if (kind == "volume") return ones(3);
  if (kind == "surface") return Json::array({2});
  if (kind == "tetrahedral") return Json::array({3});
  if (kind == "points") return Json::array({0});
  return Json();
}

// a product's signature: its factors' put side by side (a point adds nothing; all points: (0)); null when a factor's is not known
Json product_signature(const std::vector<std::shared_ptr<Manifold>>& factors, bool& mixed) {
  Json out = Json::array();
  for (const auto& f : factors) {
    if (f->property("cell_type") == Json("mixed")) mixed = true;
    const Json sig = f->property("signature");
    if (!sig.is_array()) return Json();
    for (const auto& d : sig)
      if (d.get<int>() > 0) out.push_back(d);
  }
  if (mixed) return Json();
  if (out.empty()) out.push_back(0);
  return out;
}

// the shape of the top cells, from the signature (the one derivation): no simplex above rank 0: points; only edges (1-cubes): cubical; one simplex of rank 2
// or more alone: simplicial, with edges prismatic; two simplices or more: simplex_product
Json cell_type_of(const Json& signature, bool mixed) {
  if (mixed) return "mixed";
  if (!signature.is_array()) return Json();
  int simplices = 0, cubes = 0;
  for (const auto& d : signature) {
    if (d.get<int>() == 1) ++cubes;
    else if (d.get<int>() >= 2) ++simplices;
  }
  if (simplices == 0) return cubes == 0 ? "points" : "cubical";
  if (simplices == 1) return cubes == 0 ? "simplicial" : "prismatic";
  return "simplex_product";
}

// every bidegree of a product's factors' ranks (the first factor's rank varying slowest), and those of one total rank
std::vector<std::vector<int>> bidegrees_of(const std::vector<int>& tops, int total = -1) {
  std::vector<std::vector<int>> out{{}};
  for (const int top : tops) {
    std::vector<std::vector<int>> next;
    for (const auto& b : out)
      for (int r = 0; r <= top; ++r) { auto c = b; c.push_back(r); next.push_back(std::move(c)); }
    out = std::move(next);
  }
  if (total < 0) return out;
  std::vector<std::vector<int>> kept;
  for (auto& b : out) {
    int sum = 0;
    for (const int r : b) sum += r;
    if (sum == total) kept.push_back(std::move(b));
  }
  return kept;
}
std::vector<int> factor_ranks(const MadeBy<Manifold>& by) {
  std::vector<int> tops;
  for (const auto& f : by.of) {
    const Json r = f->property("rank");
    tops.push_back(r.is_number_integer() ? r.get<int>() : 0);
  }
  return tops;
}
// THE UNIT OF A MANIFOLD'S COORDINATES (not a product), from its attributes: a line's (its dimension's unit); a lattice's axes' unit (one for all), else its
// coordinate system's, else millimetres for a volume placed by a voxel-to-mm transform; points' and a surface's their coordinate system's; null when none is recorded
Json coordinate_unit(const Manifold& m) {
  if (const Json u = m.property("unit"); u.is_string() && !u.get<std::string>().empty()) return u;
  if (const Json dims = m.property("dimensions"); dims.is_array() && !dims.empty()) {
    const Json first = dims[0].value("unit", Json());
    bool same = first.is_string() && !first.get<std::string>().empty();
    for (const auto& d : dims) same = same && d.value("unit", Json()) == first;
    if (same) return first;
  }
  if (const Json cs = m.property("coordinate_system"); cs.is_object())
    if (const Json u = cs.value("unit", Json()); u.is_string() && !u.get<std::string>().empty()) return u;
  if (m.kind() == std::optional<std::string>("volume") && m.property("voxel_to_mm").is_array()) return "mm";
  return Json();
}

// a manifold's spectral basis (not a product): closed form (Fourier on a lattice of uniform axes; spherical harmonics on a round sphere), stored (its stored
// Hodge-Dirac eigenmodes, from the rows), or none
Json own_basis(const Manifold& m) {
  const std::string topology = text_or(m.property("topology_kind"));
  const std::string type = text_or(m.property("cell_type"));
  if (type == "cubical" && topology != "graph") {   // (a graph's edges are 1-simplices: its basis is a simplicial complex's)
    const Json dims = m.property("dimensions");   // uniform axes (count, spacing, origin, unit) only for a closed-form geometry
    if (!dims.is_array() || dims.empty()) return Json{{"form", "none"}};
    const bool cycle = topology == "circle" || m.property("closed") == Json(true);
    return Json{{"form", "closed_form"}, {"modes", "fourier"}, {"boundary", cycle ? "periodic" : "open"}, {"axes", dims.size()}, {"transform", "L-B01"}};
  }
  if (type == "simplicial" || topology == "graph") {
    if (const Json sphere = m.property("sphere"); sphere.is_object())
      return Json{{"form", "closed_form"}, {"modes", "spherical_harmonics"}, {"radius", sphere["radius"]}, {"centre", sphere["centre"]}, {"transform", "L-M02"}};
    if (m.stored() && m.holder()) {
      try {
        const auto modes = m.eigenmodes();
        // the solved spectrum's largest eigenvalue, from its producer's record (written by the eigensolve); null for modes stored without one
        const Json producer = modes->eigenvectors()->property("producer");
        const Json range = producer.is_object() ? producer.value("eigenvalue_range", Json()) : Json();
        return Json{{"form", "stored"}, {"modes", "hodge_dirac"}, {"eigenvectors", modes->eigenvectors()->id()}, {"eigenvalue_line", modes->line()->id()},
                    {"count", modes->eigenvectors()->property("n_cols")}, {"largest_eigenvalue", range.is_object() ? range.value("largest", Json()) : Json()}, {"transform", "L-B05"}};
      } catch (const Error& e) {
        if (e.code() != code::not_found) throw;
      }
    }
  }
  return Json{{"form", "none"}};
}
}  // namespace

bool is_lattice_volume(const Manifold& m) {
  if (m.kind() != std::optional<std::string>("volume")) return false;
  const Json topology = m.property("topology_kind");
  return !topology.is_string() || topology.get<std::string>() == "lattice";
}

std::optional<std::string> Manifold::kind() const {
  // find, never operator[]: on a const Json a missing key is undefined behaviour (it reads past the map), and a store-only manifold has no own "kind"
  if (const auto k = own_.find("kind"); k != own_.end() && k->is_string()) return k->get<std::string>();
  // an object only the store holds (a made one kept since): its kind from its rows; a product has none
  if (!made_by())
    if (const Json* a = attributes(); a && a->contains("kind") && (*a)["kind"].is_string()) return (*a)["kind"].get<std::string>();
  return std::nullopt;
}

std::optional<Json> Manifold::derived_property(const std::string& name) const {
  if (name != "rank" && name != "euler_characteristic" && name != "betti") return std::nullopt;
  const auto by = made_by();
  if (!by) return std::nullopt;
  if (name == "betti") {   // a product's: its factors' by Kunneth, to its full rank (nothing read; none when a factor's are not known: its rows, when kept, answer)
    std::vector<std::vector<std::int64_t>> factors;
    for (const auto& f : by->of) {
      const Json b = f->property("betti");
      if (!b.is_array()) return std::nullopt;
      factors.push_back(b.get<std::vector<std::int64_t>>());
    }
    return Json(nxr::core::kunneth(factors));
  }
  if (name == "rank") {   // its factors' ranks added (above 3 for a volume x a line)
    int rank = 0;
    for (const int r : factor_ranks(*by)) rank += r;
    return Json(rank);
  }
  const Json f = property("f_vector");   // the alternating sum of its f-vector, from its factors' counts (a topological invariant), when known
  const auto alternating = [](const Json& numbers) -> std::optional<Json> {
    std::int64_t chi = 0, sign = 1;
    for (const auto& n : numbers) {
      if (!n.is_number_integer()) return std::nullopt;
      chi += sign * n.get<std::int64_t>();
      sign = -sign;
    }
    return Json(chi);
  };
  if (f.is_object())
    if (const auto chi = alternating(f["by_rank"])) return chi;
  if (const auto betti = derived_property("betti"); betti && betti->is_array()) return alternating(*betti);   // else from its factors' Betti numbers (Kunneth), when kept
  return std::nullopt;   // not known: its homology rows, when kept, answer
}

std::optional<Json> Manifold::own_property(const std::string& name) const {
  if (name == "factors") {   // a product's factors by id, in axis order (made_by's, so an attribute reader sees them); a volume's its three lines'; null for any other
    const auto m = made_by();
    if (!m) {
      const auto names = volume_axis_names(own_);
      if (names.empty()) return Json();
      Json ids = Json::array();
      for (const auto& axis : names) ids.push_back(volume_line_id(id(), axis));
      return ids;
    }
    Json ids = Json::array();
    for (const auto& f : m->of) ids.push_back(f->id());
    return ids;
  }
  if (name == "rate") {   // a time line's samples per second
    const Json& d = own_.value("dimensions", Json());
    const bool time = d.is_array() && d.size() == 1 && d[0].value("name", Json()) == "time" && d[0]["spacing"].is_number() && d[0]["spacing"].get<double>() > 0;
    return time ? Json(1.0 / d[0]["spacing"].get<double>()) : Json();
  }
  if (name == "names" || name == "units") {   // its elements' names (its `<name>_names` labelling, as `read manifold` gives them) or their units (the `unit`
    // family of its `<name>_labels` set: a channels manifold's channels each in its own unit, "" when unknown); null when none is stored
    if (!stored() || !subject_) return Json();
    if (const auto known = labels_read_.find(name); known != labels_read_.end()) return known->second;   // read once: a stored object's rows do not change under it
    const Json read = labelling_text(name);
    labels_read_[name] = read;
    return read;
  }
  if (name == "cell_type" || name == "signature" || name == "bidegree" || name == "basis" || name == "n_components") {   // derived (classes.h, Manifold::kind's note)
    const auto by = made_by();
    if (name == "signature" || name == "cell_type") {   // one derivation: the signature, and the cell type from it
      bool mixed = false;
      const Json sig = by ? product_signature(by->of, mixed) : own_signature(*this, mixed);
      return name == "signature" ? sig : cell_type_of(sig, mixed);
    }
    if (name == "bidegree") {
      Json ranks = Json::array();
      if (!by) {
        const Json r = property("rank");
        if (!r.is_number_integer()) return Json();
        ranks.push_back(r);
        return ranks;
      }
      for (const auto& f : by->of) {
        const Json r = f->property("rank");
        if (!r.is_number_integer()) return Json();
        ranks.push_back(r);
      }
      return ranks;
    }
    if (name == "basis") {
      if (!by) return own_basis(*this);
      Json factors = Json::array();
      for (const auto& f : by->of) factors.push_back(f->property("basis"));
      return Json{{"form", "product"}, {"factors", factors}};
    }
    if (!by) return own_.value("n_components", Json());   // its own (a product's: its factors' multiplied)
    std::int64_t n = 1;
    for (const auto& f : by->of) {
      Json c = f->property("n_components");
      if (f->property("cell_type") == Json("points")) c = f->row().value("n_vertices", Json());   // each point its own piece
      if (!c.is_number_integer()) return Json();
      n *= c.get<std::int64_t>();
    }
    return Json(n);
  }
  if (name == "f_vector") {   // its cells' counts by rank, and a product's by bidegree (from its factors' counts; nothing read)
    const Json r = property("rank");
    if (!r.is_number_integer()) return Json();
    const auto count = [](const std::optional<std::int64_t>& c) { return c ? Json(*c) : Json(); };
    Json by_rank = Json::array();
    for (int k = 0; k <= r.get<int>(); ++k) by_rank.push_back(count(cells(k)));
    Json out{{"by_rank", by_rank}};
    if (const auto by = made_by()) {
      Json by_bidegree = Json::array();
      for (const auto& b : bidegrees_of(factor_ranks(*by))) by_bidegree.push_back(Json{{"bidegree", b}, {"count", count(cells(b))}});
      out["by_bidegree"] = by_bidegree;
    }
    return out;
  }
  if (name == "factor_units") {   // the unit of each factor's coordinates ([its own] for a manifold not made by a product); a product keeps no conversion between them
    Json units = Json::array();
    if (const auto by = made_by())
      for (const auto& f : by->of) units.push_back(coordinate_unit(*f));
    else
      units.push_back(coordinate_unit(*this));
    return units;
  }
  if (name == "sphere") return own_.value("sphere", Json());
  if (name == "intrinsic") return own_.value("intrinsic", Json(false));   // the maker's statement; false when it states none
  if (name == "grid_record") return own_.value("grid_record", Json());   // a made manifold's: none (its grid is made from its properties)
  if (name == "lookup") return Json(false);   // without rows in the store (Instance::property reads them first)
  if (name == "betti" || name == "euler_characteristic") return Json();   // without homology rows in the store: not computed
  if (name == "shape" || name == "axes" || name == "voxel_to_mm" || name == "slice_of" || name == "placement") return own_.value(name, Json());   // a made volume's lattice; null for any other manifold
  if (name == "factors_" || name == "arrays_" || !own_.contains(name)) return std::nullopt;
  return own_[name];
}

Json Manifold::labelling_text(const std::string& name) const {   // `names` or `units` as the store holds them (null when none is stored)
  {
    if (subject_->remote()) {   // as described (a copy with no database)
      const auto d = subject_->impl().described.find(id());
      return d == subject_->impl().described.end() ? Json() : d->second.value(name, Json());
    }
    Subject::Impl& i = subject_->impl();
    const auto row = io::selection::find_on_manifold_ending(*i.db, id(), name == "names" ? "_names" : "_labels");
    if (!row || row->name != Node::name() + (name == "names" ? "_names" : "_labels")) return Json();
    std::string labelling = row->id;
    if (name == "units") {
      const auto member = io::selection::member_row(*i.db, row->id, "unit");
      if (!member) return Json();
      labelling = std::get<std::string>(member->at("id"));
    }
    std::unique_ptr<PrefixStore> prefixed;
    if (!i.store) prefixed = std::make_unique<PrefixStore>(const_cast<Store&>(datastore_of(*subject_)), i.prefix);
    const auto members = io::selection::read_element_members(*i.db, i.store ? *i.store : *prefixed, labelling);
    Json out = Json::array();
    for (const auto label : members.element_labels()) out.push_back(label < 0 ? std::string() : members.name_of(label));
    return out;
  }
}

std::optional<MadeBy<Manifold>> Manifold::made_by() const {
  if (const auto f = own_.find("form"); f == own_.end() || *f != "product") return std::nullopt;   // find: a const Json has no operator[] for a missing key
  MadeBy<Manifold> m{"product", {}, {}};
  if (!factors_.empty()) {   // a made product (adopted or not): its factors, the same instances
    m.of = factors_;
    m.levels.assign(factors_.size(), std::nullopt);
    return m;
  }
  for (const auto& f : own_["factors_"]) {
    const Related r = subject_->resolve("manifold", f.get<std::string>());
    auto p = std::get_if<std::shared_ptr<Manifold>>(&r);
    if (!p) throw Error(code::not_found, name() + ": its factor " + f.get<std::string>() + " is not in the subject's package");
    m.of.push_back(*p);
    m.levels.push_back(std::nullopt);
  }
  return m;
}

void Manifold::keep_homology(const std::vector<std::int64_t>& betti) {
  if (made_by()) {   // a product's numbers are its factors' by Kunneth, to its full rank, when its factors' are kept: no rows of its own (the store's rows stop at rank 3); numbers that differ are an error
    const Json have = property("betti");
    if (have.is_array()) {
      if (have.get<std::vector<std::int64_t>>() != betti)
        throw Error(code::invalid_argument, "'" + name() + "' is a product: its Betti numbers are its factors' (Kunneth) and differ from those given");
      return;
    }
    if (property("rank").is_number_integer() && property("rank").get<int>() > 3)
      throw Error(code::invalid_argument, "'" + name() + "' is a product of rank above 3: its Betti numbers come from its factors' (keep theirs first), the store's rows stop at rank 3");
  }
  if (stored()) throw Error(code::invalid_argument, "'" + name() + "' is stored: its Betti numbers are kept with its package, not in the memory store");
  classes::keep_homology(id(), betti);
  attributes_.reset();   // read again, with the rows
}


std::optional<std::int64_t> Manifold::cells(const std::vector<int>& bidegree) const {
  const auto by = made_by();
  if (!by) throw Error(code::invalid_argument, "'" + name() + "' is not made by a product: its cells are of one rank, not a bidegree");
  if (bidegree.size() != by->of.size())
    throw Error(code::invalid_argument, "a bidegree of '" + name() + "' has one rank for each of its " + std::to_string(by->of.size()) + " factors, not " + std::to_string(bidegree.size()));
  const auto tops = factor_ranks(*by);
  std::int64_t n = 1;
  for (std::size_t k = 0; k < bidegree.size(); ++k) {
    if (bidegree[k] < 0 || bidegree[k] > tops[k])
      throw Error(code::invalid_argument, "'" + by->of[k]->name() + "' has cells of rank 0 to " + std::to_string(tops[k]) + ", not " + std::to_string(bidegree[k]));
    const auto c = by->of[k]->cells(bidegree[k]);
    if (!c) return std::nullopt;
    n *= *c;
  }
  return n;
}

std::optional<std::int64_t> Manifold::cells(int rank) const {
  static const char* columns[] = {"n_vertices", "n_edges", "n_faces", "n_volumes"};
  if (const auto by = made_by(); by && rank != 0) {   // a product: the sum over the bidegrees of that rank (its vertices: its own row, as before)
    const auto tops = factor_ranks(*by);
    int top = 0;
    for (const int t : tops) top += t;
    if (rank < 0) throw Error(code::invalid_argument, "a cell's rank is 0 or more (got " + std::to_string(rank) + ")");
    if (rank > top) return std::int64_t{0};   // none above its factors' ranks added
    std::int64_t n = 0;
    for (const auto& b : bidegrees_of(tops, rank)) {
      const auto c = cells(b);
      if (!c) return std::nullopt;
      n += *c;
    }
    return n;
  }
  if (rank < 0 || rank > 3) throw Error(code::invalid_argument, "a cell's rank is 0, 1, 2 or 3 (got " + std::to_string(rank) + ")");
  // find, never operator[]: on a const Json a key that is absent (a surface records no n_volumes) is undefined behaviour (it read past the row's last member)
  const auto it = row().find(columns[rank]);
  if (it != row().end() && it->is_number_integer()) return it->get<std::int64_t>();
  // a stored object whose row holds only its id and name: its counts from its attributes (as property() answers them)
  if (const Json* a = attributes(); a && a->contains(columns[rank]) && (*a)[columns[rank]].is_number_integer()) return (*a)[columns[rank]].get<std::int64_t>();
  return std::nullopt;
}

std::optional<MadeBy<Selection>> Selection::made_by() const {
  if (factors_.empty()) return std::nullopt;
  MadeBy<Selection> m{"product", {}, {}};
  for (const auto& f : factors_) {
    const Related r = subject_->resolve("selection", f["selection"].get<std::string>());
    auto p = std::get_if<std::shared_ptr<Selection>>(&r);
    if (!p) throw Error(code::not_found, name() + ": its factor " + f["selection"].get<std::string>() + " is not in the subject's package");
    m.of.push_back(*p);
    m.levels.push_back(f["level"].is_number_integer() ? std::optional<std::int64_t>(f["level"].get<std::int64_t>()) : std::nullopt);
  }
  return m;
}

// ── the runtime constructors ────────────────────────────────────────────────────────────────────────────────────────

namespace {
Json no_value() { return Json(); }
// a made manifold's coordinate system, as a stored one reads ({name, unit, ...}): null for none; refused unless it names its frame and its unit is a length
Json made_coordinate_system(const Json& cs) {
  if (cs.is_null()) return Json();
  if (!cs.is_object() || !cs.contains("name") || !cs["name"].is_string() || cs["name"].get<std::string>().empty())
    throw Error(code::invalid_argument, "a made manifold's coordinate system is {name, unit, ...}, its name the frame its positions are in");
  const Json unit = cs.value("unit", Json());
  if (!unit.is_null() && !(unit.is_string() && (unit == "m" || unit == "mm" || unit.get<std::string>().empty())))
    throw Error(code::invalid_argument, "a made manifold's coordinate system's unit is 'm', 'mm' or none, not " + unit.dump());
  // its axes (the positive directions of x, y and z: three letters of R L A P S I, as text or a list of three) as given, else those of a frame nxr-neuro knows by name
  // (SCS and the rest); none for any other
  Json out = cs;
  if (const Json axes = cs.value("axes", Json()); axes.is_null()) {
    std::string name = cs["name"].get<std::string>();
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });   // SCS and scs are one frame
    if (const auto known = known_axes(name)) out["axes"] = *known;
  } else {
    std::string letters;
    if (axes.is_string()) letters = axes.get<std::string>();
    else if (axes.is_array()) for (const auto& a : axes) letters += a.is_string() ? a.get<std::string>() : std::string("?");
    const bool fits = letters.size() == 3 && std::all_of(letters.begin(), letters.end(), [](char c) { return std::string("RLAPSI").find(c) != std::string::npos; });
    if (!fits) throw Error(code::invalid_argument, "a made manifold's coordinate system's axes are three letters of R L A P S I (the positive directions of x, y and z, e.g. ALS), not " + axes.dump());
    out["axes"] = letters;
  }
  return out;
}
}  // namespace

std::shared_ptr<Manifold> Manifold::line(std::int64_t count, double spacing, const std::string& unit, double origin, const std::string& name, const std::string& dimension) {
  return line_with_id(count, spacing, unit, origin, name, dimension, uuid7());
}

std::shared_ptr<Manifold> Manifold::line_named(std::int64_t count, double spacing, const std::string& unit, double origin, const std::string& name, const std::string& dimension,
                                               const std::string& id) {
  return line_with_id(count, spacing, unit, origin, name, dimension, id.empty() ? uuid7() : id);
}

std::shared_ptr<Manifold> Manifold::line_with_id(std::int64_t count, double spacing, const std::string& unit, double origin, const std::string& name, const std::string& dimension,
                                                 const std::string& id) {
  if (count < 1) throw Error(code::invalid_argument, "a line has at least one point (count " + std::to_string(count) + ")");
  if (!(spacing > 0) || !std::isfinite(spacing)) throw Error(code::invalid_argument, "a line's spacing is a positive number");
  if (!std::isfinite(origin)) throw Error(code::invalid_argument, "a line's origin is a finite number");
  const double n = static_cast<double>(count);
  Json row{{"id", id}, {"name", name}, {"type", "line"}, {"n_vertices", count}, {"n_edges", count - 1}, {"is_primary", 0}};
  Json own{{"kind", "line"}, {"topology_kind", "lattice"}, {"rank", 1}, {"n_components", 1}, {"closed", false}, {"orientable", no_value()}, {"winding", no_value()},
           {"form", "closed_form"}, {"coordinate_system", no_value()}, {"origin", origin}, {"spacing", spacing}, {"unit", unit}, {"measure", n * spacing},
           {"bounding_box", Json{{"min", Json::array({origin})}, {"max", Json::array({origin + (n - 1) * spacing})}}},
           {"dimensions", Json::array({Json{{"name", dimension}, {"n", count}, {"spacing", spacing}, {"origin", origin}, {"unit", unit}}})}, {"factors_", Json::array()}};
  auto m = std::make_shared<Manifold>(std::move(row), std::move(own), nullptr);
  m->stored_ = false;
  keep_line(m->id(), count, spacing, unit, origin, dimension);
  return m;
}

namespace {
template <class T>
std::vector<T> as_vector(const ArraySource& a, const char* what) {   // a small copy where io's helpers need typed values (the extent)
  const auto bytes = a.read();
  const std::string dt = a.dtype();
  const std::size_t n = static_cast<std::size_t>(a.size());
  std::vector<T> out(n);
  auto from = [&](auto zero) {
    using S = decltype(zero);
    for (std::size_t k = 0; k < n; ++k) { S v; std::memcpy(&v, bytes.data() + k * sizeof(S), sizeof(S)); out[k] = static_cast<T>(v); }
  };
  if (dt == "float64") from(double{});
  else if (dt == "float32") from(float{});
  else if (dt == "int32") from(std::int32_t{});
  else if (dt == "int64") from(std::int64_t{});
  else throw Error(code::invalid_argument, std::string("a surface's ") + what + " are float32, float64, int32 or int64, not " + dt);
  return out;
}
}  // namespace

std::shared_ptr<Manifold> Manifold::surface(std::shared_ptr<const ArraySource> positions, std::shared_ptr<const ArraySource> faces, const std::string& name,
                                            std::shared_ptr<const ArraySource> grid_tree, Json grid_tree_record, Json coordinate_system, const std::string& id, std::shared_ptr<const ArraySource> edges,
                                            Json sphere, bool intrinsic) {
  if (!positions || !faces) throw Error(code::invalid_argument, "a surface is made from its positions and faces");
  sphere = sphere_record(sphere);
  const auto ps = positions->shape(), fs_ = faces->shape();
  if (ps.size() != 2 || ps[1] != 3 || ps[0] < 1) throw Error(code::invalid_argument, "a surface's positions are [n x 3]");
  if (fs_.size() != 2 || fs_[1] != 3 || fs_[0] < 1) throw Error(code::invalid_argument, "a surface's faces are [m x 3], three vertex indices each (0-based)");
  if (positions->dtype() != "float32" && positions->dtype() != "float64") throw Error(code::invalid_argument, "a surface's positions are float32 or float64");
  if (faces->dtype() != "int32" && faces->dtype() != "int64") throw Error(code::invalid_argument, "a surface's faces are int32 or int64");
  const std::int64_t nv = ps[0], nf = fs_[0];
  const auto P = as_vector<double>(*positions, "positions");
  const auto F = as_vector<std::int32_t>(*faces, "faces");
  for (const auto i : F)
    if (i < 0 || i >= nv) throw Error(code::invalid_argument, "a face names vertex " + std::to_string(i) + ", not one of the " + std::to_string(nv));
  for (const double x : P)
    if (!std::isfinite(x)) throw Error(code::invalid_argument, "a surface's positions are finite");
  const Json extent = extent_of(P.data(), nv, 3, F.data(), nf);
  Json row{{"id", id.empty() ? uuid7() : id}, {"name", name}, {"type", "surface"}, {"n_vertices", nv}, {"n_faces", nf}, {"is_primary", 0}};
  Json own{{"kind", "surface"}, {"topology_kind", "simplicial"}, {"rank", 2}, {"n_components", 1}, {"closed", no_value()}, {"orientable", no_value()},
           {"winding", no_value()}, {"form", "stored"}, {"coordinate_system", made_coordinate_system(coordinate_system)}, {"origin", no_value()}, {"spacing", no_value()}, {"unit", no_value()},
           {"measure", extent.value("measure", Json())}, {"bounding_box", extent.value("bounding_box", Json())}, {"dimensions", no_value()}, {"factors_", Json::array()},
           {"sphere", sphere}, {"intrinsic", intrinsic}};
  if (edges) {
    const auto es = edges->shape();
    if (es.size() != 2 || es[1] != 2 || (edges->dtype() != "int32" && edges->dtype() != "int64")) throw Error(code::invalid_argument, "a surface's edges are [n x 2] (tail, tip), int32 or int64");
    for (const auto i : as_vector<std::int64_t>(*edges, "edges"))
      if (i < 0 || i >= nv) throw Error(code::invalid_argument, "an edge names vertex " + std::to_string(i) + ", not one of the " + std::to_string(nv));
    row["n_edges"] = es[0];
  }
  auto m = std::make_shared<Manifold>(std::move(row), std::move(own), nullptr);
  m->sources_["positions"] = std::move(positions);
  m->sources_["faces"] = std::move(faces);
  if (edges) m->sources_["edges"] = std::move(edges);
  if (grid_tree) {
    const auto ts = grid_tree->shape();
    if (ts.size() != 1 || ts[0] != nv || (grid_tree->dtype() != "int32" && grid_tree->dtype() != "int64"))
      throw Error(code::invalid_argument, "a surface's grid tree is its vertices' finest codes [" + std::to_string(nv) + "], int32 or int64");
    if (!grid_tree_record.is_object() || !grid_tree_record.contains("method") || !grid_tree_record.contains("version") || !grid_tree_record.contains("depth") ||
        !grid_tree_record.contains("slots"))
      throw Error(code::invalid_argument, "a surface's grid tree comes with its record {method, version, depth, slots}");
    m->grid_tree_ = std::move(grid_tree);
    m->grid_tree_record_ = std::move(grid_tree_record);
  }
  m->stored_ = false;
  {
    const auto& src = m->sources_;
    const auto e = src.find("edges");
    keep_surface(m->id(), nv, e != src.end() ? e->second->shape()[0] : -1, nf, made_array("positions", *src.at("positions")), made_array("cells_2", *src.at("faces")),
                 e != src.end() ? std::optional<MadeArray>(made_array("cells_1", *e->second)) : std::nullopt, made_coordinate_system(coordinate_system),
                 Json{{"measure", extent.value("measure", Json())}, {"bounding_box", extent.value("bounding_box", Json())}},
                 m->grid_tree_ ? std::optional<MadeArray>(made_array("grid_codes", *m->grid_tree_)) : std::nullopt, m->grid_tree_record_);
  }
  return m;
}

std::shared_ptr<Manifold> Manifold::tetrahedral(std::shared_ptr<const ArraySource> positions, std::shared_ptr<const ArraySource> tetrahedra, const std::string& name,
                                                Json coordinate_system, const std::string& id) {
  if (!positions || !tetrahedra) throw Error(code::invalid_argument, "a tetrahedral mesh is made from its positions and tetrahedra");
  const auto ps = positions->shape(), ts = tetrahedra->shape();
  if (ps.size() != 2 || ps[1] != 3 || ps[0] < 1) throw Error(code::invalid_argument, "a tetrahedral mesh's positions are [n x 3]");
  if (ts.size() != 2 || ts[1] != 4 || ts[0] < 1) throw Error(code::invalid_argument, "a tetrahedral mesh's tetrahedra are [m x 4], four vertex indices each (0-based)");
  if (positions->dtype() != "float32" && positions->dtype() != "float64") throw Error(code::invalid_argument, "a tetrahedral mesh's positions are float32 or float64");
  if (tetrahedra->dtype() != "int32" && tetrahedra->dtype() != "int64") throw Error(code::invalid_argument, "a tetrahedral mesh's tetrahedra are int32 or int64");
  const std::int64_t nv = ps[0], nt = ts[0];
  const auto P = as_vector<double>(*positions, "positions");
  const auto T = as_vector<std::int64_t>(*tetrahedra, "tetrahedra");
  for (const double x : P)
    if (!std::isfinite(x)) throw Error(code::invalid_argument, "a tetrahedral mesh's positions are finite");
  // its edges and faces, each counted once (sorted vertex keys), its volume and bounding box
  std::set<std::array<std::int64_t, 2>> edges;
  std::set<std::array<std::int64_t, 3>> faces;
  std::set<std::array<std::int64_t, 4>> cells;
  double measure = 0;
  std::array<double, 3> lo{P[0], P[1], P[2]}, hi = lo;
  for (std::int64_t k = 0; k < nv; ++k)
    for (int a = 0; a < 3; ++a) { lo[a] = std::min(lo[a], P[3 * k + a]); hi[a] = std::max(hi[a], P[3 * k + a]); }
  for (std::int64_t t = 0; t < nt; ++t) {
    std::array<std::int64_t, 4> v{T[4 * t], T[4 * t + 1], T[4 * t + 2], T[4 * t + 3]};
    for (const auto i : v)
      if (i < 0 || i >= nv) throw Error(code::invalid_argument, "a tetrahedron names vertex " + std::to_string(i) + ", not one of the " + std::to_string(nv));
    std::array<std::int64_t, 4> s = v;
    std::sort(s.begin(), s.end());
    if (s[0] == s[1] || s[1] == s[2] || s[2] == s[3]) throw Error(code::invalid_argument, "tetrahedron " + std::to_string(t) + " repeats a vertex");
    if (!cells.insert(s).second) throw Error(code::invalid_argument, "tetrahedron " + std::to_string(t) + " is listed twice");
    for (int i = 0; i < 4; ++i)
      for (int j = i + 1; j < 4; ++j) edges.insert({s[i], s[j]});
    for (int i = 0; i < 4; ++i) {
      std::array<std::int64_t, 3> f{};
      for (int j = 0, q = 0; j < 4; ++j)
        if (j != i) f[q++] = s[j];
      faces.insert(f);
    }
    const auto x = [&](int i, int a) { return P[3 * v[i] + a] - P[3 * v[0] + a]; };
    measure += std::abs(x(1, 0) * (x(2, 1) * x(3, 2) - x(2, 2) * x(3, 1)) - x(1, 1) * (x(2, 0) * x(3, 2) - x(2, 2) * x(3, 0)) + x(1, 2) * (x(2, 0) * x(3, 1) - x(2, 1) * x(3, 0))) / 6;
  }
  const std::int64_t ne = static_cast<std::int64_t>(edges.size()), nf = static_cast<std::int64_t>(faces.size());
  Json row{{"id", id.empty() ? uuid7() : id}, {"name", name}, {"type", "tetrahedral"}, {"n_vertices", nv}, {"n_edges", ne}, {"n_faces", nf}, {"n_volumes", nt}, {"is_primary", 0}};
  Json own{{"kind", "volume"}, {"topology_kind", "simplicial"}, {"rank", 3}, {"n_components", no_value()}, {"closed", no_value()}, {"orientable", no_value()},
           {"winding", no_value()}, {"form", "stored"}, {"coordinate_system", made_coordinate_system(coordinate_system)}, {"origin", no_value()}, {"spacing", no_value()}, {"unit", no_value()},
           {"measure", measure}, {"bounding_box", Json{{"min", lo}, {"max", hi}}}, {"dimensions", no_value()}, {"factors_", Json::array()}};
  auto m = std::make_shared<Manifold>(std::move(row), std::move(own), nullptr);
  m->sources_["positions"] = std::move(positions);
  m->sources_["volumes"] = std::move(tetrahedra);
  m->stored_ = false;
  keep_tetrahedral(m->id(), {nv, ne, nf, nt}, made_array("positions", *m->sources_.at("positions")), made_array("cells_3", *m->sources_.at("volumes")),
                   made_coordinate_system(coordinate_system));
  return m;
}

std::shared_ptr<Field> Field::made(std::shared_ptr<Manifold> on, std::shared_ptr<const ArraySource> values, const std::string& name, const std::string& value_type,
                                   const std::string& unit, const std::string& id, int rank, std::vector<int> bidegree) {
  if (!on) throw Error(code::invalid_argument, "a field lies on a manifold");
  if (!bidegree.empty()) {   // a product's cells of one bidegree: their count from the factors' (Manifold::cells checks the bidegree)
    int sum = 0;
    for (const int r : bidegree) sum += r;
    if (rank != 0 && rank != sum) throw Error(code::invalid_argument, "a field's rank is its bidegree's sum (" + std::to_string(sum) + "), not " + std::to_string(rank));
    if (!values) throw Error(code::invalid_argument, "a field is made from its values");
    const auto n = on->cells(bidegree);
    if (!n) throw Error(code::invalid_argument, "'" + on->name() + "' does not record its factors' counts of those cells");
    if (values->shape().empty() || values->shape()[0] != *n)
      throw Error(code::invalid_argument, "'" + on->name() + "' has " + std::to_string(*n) + " cells of that bidegree; the values have " +
                                              (values->shape().empty() ? std::string("none") : std::to_string(values->shape()[0])));
  } else if (rank < 0 || rank > 3) {
    throw Error(code::invalid_argument, "a field lies on cells of rank 0 to 3, not " + std::to_string(rank) + " (a product's cells above: name their bidegree)");
  }
  if (!values) throw Error(code::invalid_argument, "a field is made from its values");
  const auto shape = values->shape();
  if (shape.empty()) throw Error(code::invalid_argument, "a field's values are [n] or [n x components ...]");
  std::int64_t components = 1;
  for (std::size_t k = 1; k < shape.size(); ++k) components *= shape[k];
  if (!bidegree.empty()) {
    // counted above
  } else if (rank == 0) {
    const Json n = on->property("n_vertices");
    if (n.is_number_integer() && shape[0] != n.get<std::int64_t>())
      throw Error(code::invalid_argument, "'" + on->name() + "' has " + std::to_string(n.get<std::int64_t>()) + " points; the values have " + std::to_string(shape[0]));
  } else {
    const auto n = on->cells(rank);
    if (!n) throw Error(code::invalid_argument, "'" + on->name() + "' has no cells of rank " + std::to_string(rank));
    if (shape[0] != *n)
      throw Error(code::invalid_argument, "'" + on->name() + "' has " + std::to_string(*n) + " cells of rank " + std::to_string(rank) + "; the values have " + std::to_string(shape[0]));
  }
  const std::string dt = values->dtype();
  const bool complex_values = dt == "complex64" || dt == "complex128";
  if (complex_values && value_type != "scalar" && value_type != "complex") throw Error(code::invalid_argument, "complex values are a scalar (complex) field, not " + value_type);
  if (value_type == "features" && components <= 3)
    throw Error(code::invalid_argument, "'" + name + "': features are more than three channels (the values have " + std::to_string(components) + "): a field of up to three channels is a scalar, a vector2 or a vector3");
  if (value_type != "features") value_element_shape(value_type);   // the store's value types only: a made field never carries a name its store would refuse (features: any number of channels above three, no element shape of its own)
  std::string key = std::to_string(rank);   // the cell key: a rank, or a bidegree's ranks joined by ',' (cells.h)
  if (!bidegree.empty()) {
    key.clear();
    for (std::size_t k = 0; k < bidegree.size(); ++k) key += (k ? "," : "") + std::to_string(bidegree[k]);
  }
  Json row{{"id", id.empty() ? uuid7() : id}, {"name", name}, {"kind", "made"}, {"cell", key}, {"value_type", complex_values ? std::string("complex") : value_type}, {"n_components", components}, {"unit", unit.empty() ? Json() : Json(unit)},
           {"data_type", values->dtype()}, {"layout", "dense"}, {"manifold_id", on->id()}, {"subject_id", on->holder() ? Json(on->holder()->id()) : Json()}};
  auto f = std::make_shared<Field>(std::move(row), on->holder());
  if (const auto factors = factors_in_memory(on)) {
    std::vector<Json> rows;
    for (const auto& id : *factors) rows.push_back(Json{{"manifold_id", id}});
    if (!bidegree.empty() && rows.size() == bidegree.size()) {   // one degree a factor (each at most 3, as the store keeps them)
      for (std::size_t k = 0; k < rows.size(); ++k) rows[k]["degree"] = bidegree[k];
    } else if (!bidegree.empty()) {
      throw Error(code::invalid_argument, "a field of a bidegree lies on a product of as many factors");
    } else if (rank != 0) {
      if (rows.size() != 1) throw Error(code::invalid_argument, "a field on cells of rank " + std::to_string(rank) + " lies on one manifold, not a product");
      rows.front()["degree"] = rank;
    }
    std::vector<MadeArray> parts;   // a factored layout: kept as its parts (a cross-spectrum's draws), never as its values
    for (const auto& [part, source] : values->parts()) {
      MadeArray a = made_array(part, *source);
      a.layout = "factored";
      parts.push_back(std::move(a));
    }
    keep_field(f->id(), rows, complex_values ? std::string("complex") : value_type, unit, made_array("values", *values), parts);
  }
  if (const auto parts = values->parts(); !parts.empty()) {
    f->row_["layout"] = "factored";
    for (const auto& [part, source] : parts) f->sources_[part] = source;
  }
  f->on_ = std::move(on);
  f->sources_["values"] = std::move(values);
  f->stored_ = false;
  return f;
}

std::shared_ptr<Field> Field::stacked(std::shared_ptr<Manifold> on, std::shared_ptr<const ArraySource> values, std::vector<int> ranks, const std::string& name,
                                      const std::string& value_type, const std::string& unit, const std::string& id) {
  if (!on) throw Error(code::invalid_argument, "a field lies on a manifold");
  if (!values) throw Error(code::invalid_argument, "a field is made from its values");
  if (on->made_by()) throw Error(code::invalid_argument, "'" + on->name() + "' is a product: name a product's cells by their bidegree, not by stacked ranks");
  if (ranks.size() < 2) throw Error(code::invalid_argument, "a field on stacked cells names two ranks or more (one rank: Field::made)");
  std::string key;
  std::int64_t n = 0;
  for (std::size_t k = 0; k < ranks.size(); ++k) {
    if (ranks[k] < 0 || ranks[k] > 3 || (k > 0 && ranks[k] <= ranks[k - 1])) throw Error(code::invalid_argument, "stacked ranks are ascending, each 0 to 3");
    const auto c = on->cells(ranks[k]);
    if (!c) throw Error(code::invalid_argument, "'" + on->name() + "' does not record its count of cells of rank " + std::to_string(ranks[k]));
    n += *c;
    key += (k ? "+" : "") + std::to_string(ranks[k]);
  }
  const auto shape = values->shape();
  if (shape.empty() || shape[0] != n)
    throw Error(code::invalid_argument, "'" + on->name() + "' has " + std::to_string(n) + " cells of the ranks " + key + "; the values have " + (shape.empty() ? std::string("none") : std::to_string(shape[0])));
  std::int64_t components = 1;
  for (std::size_t k = 1; k < shape.size(); ++k) components *= shape[k];
  const std::string dt = values->dtype();
  const bool complex_values = dt == "complex64" || dt == "complex128";
  if (complex_values && value_type != "scalar" && value_type != "complex") throw Error(code::invalid_argument, "complex values are a scalar (complex) field, not " + value_type);
  if (value_type != "features") value_element_shape(value_type);
  Json row{{"id", id.empty() ? uuid7() : id}, {"name", name}, {"kind", "made"}, {"cell", key}, {"value_type", complex_values ? std::string("complex") : value_type}, {"n_components", components},
           {"unit", unit.empty() ? Json() : Json(unit)}, {"data_type", dt}, {"layout", "dense"}, {"manifold_id", on->id()}, {"subject_id", on->holder() ? Json(on->holder()->id()) : Json()}};
  auto f = std::make_shared<Field>(std::move(row), on->holder());
  f->on_ = std::move(on);
  f->sources_["values"] = std::move(values);
  f->stored_ = false;
  return f;
}

// ── the operations ──────────────────────────────────────────────────────────────────────────────────────────────────

namespace {

// one subject whatever object holds it: two opens of a dataset give two Subject objects of the same subject (its id, in the dataset of the same id)
bool same_subject(const std::shared_ptr<Subject>& a, const std::shared_ptr<Subject>& b) {
  if (a == b) return true;
  if (!a || !b || a->id() != b->id()) return false;
  const auto da = a->dataset_instance(), db = b->dataset_instance();
  return da == db || (da && db && da->id() == db->id());
}

template <class T>
std::shared_ptr<Subject> one_subject(const std::vector<std::shared_ptr<T>>& factors, const char* what) {
  if (factors.size() < 2) throw Error(code::invalid_argument, std::string("a product takes two or more ") + what + "s");
  for (const auto& f : factors)
    if (!f) throw Error(code::invalid_argument, std::string("a factor of a product is no ") + what);
  for (const auto& f : factors)
    if (!same_subject(f->holder(), factors[0]->holder()))
      throw Error(code::invalid_argument, std::string("the factors of a product lie in one subject: ") + f->name() + " is in " + f->holder()->name() + ", " +
                                             factors[0]->name() + " in " + factors[0]->holder()->name());
  return factors[0]->holder();
}

template <class T>
std::string names(const std::vector<std::shared_ptr<T>>& factors) {
  std::string s;
  for (const auto& f : factors) s += (s.empty() ? "" : " × ") + f->name();
  return s;
}

template <class T, class Rows>
std::shared_ptr<T> the_product(const std::vector<std::shared_ptr<T>>& factors, const Rows& rows, const std::shared_ptr<Subject>& s, const char* what) {
  if (rows.empty())
    throw Error(code::not_found, s->name() + ": no stored " + what + " is the product " + names(factors) + " (a product of selections is found, not made)");
  if (rows.size() > 1) {
    std::string listed;
    for (const auto& r : rows) listed += (listed.empty() ? "" : ", ") + r.name + " (" + r.id + ")";
    throw Error(code::ambiguous, s->name() + ": several stored " + what + "s are the product " + names(factors) + ": " + listed);
  }
  return std::get<std::shared_ptr<T>>(s->resolve(Kind<T>::table, rows.front().id));
}

template <class T>
std::vector<std::string> ids_of(const std::vector<std::shared_ptr<T>>& factors) {
  std::vector<std::string> ids;
  for (const auto& f : factors) ids.push_back(f->id());
  return ids;
}

}  // namespace

std::shared_ptr<Manifold> product(const std::vector<std::shared_ptr<Manifold>>& factors) {
  if (factors.size() < 2) throw Error(code::invalid_argument, "a product takes two or more manifolds");
  std::shared_ptr<Subject> s;
  bool all_stored = true;
  for (const auto& f : factors) {
    if (!f) throw Error(code::invalid_argument, "a factor of a product is no manifold");
    if (f->made_by()) throw Error(code::invalid_argument, f->name() + " is made by a product: the factors of a product are not products themselves");
    all_stored = all_stored && f->stored();
    if (!f->holder()) continue;
    if (s && !same_subject(f->holder(), s))
      throw Error(code::invalid_argument, "the factors of a product lie in one subject: " + f->name() + " is in " + f->holder()->name() + ", another factor in " + s->name());
    s = f->holder();
  }
  if (all_stored && s->remote()) {   // a remote subject: the product described to it, when there is one
    std::vector<std::string> found;
    for (const auto& [id, d] : s->impl().described)
      if (d.value("class", std::string()) == "manifold" && d.value("own", Json::object()).value("factors_", Json()) == Json(ids_of(factors))) found.push_back(id);
    if (found.size() > 1) throw Error(code::ambiguous, s->name() + ": several described manifolds are the product " + names(factors));
    if (found.size() == 1) return std::get<std::shared_ptr<Manifold>>(s->resolve("manifold", found.front()));
  } else if (all_stored) {   // the stored product of stored factors, when there is one
    const auto rows = Records::of(*s->impl().db).manifolds().products_of(ids_of(factors));
    if (rows.size() > 1) return the_product(factors, rows, s, "manifold");   // refused: several
    if (rows.size() == 1) return std::get<std::shared_ptr<Manifold>>(s->resolve("manifold", rows.front().id));
  }
  std::int64_t n = 1;
  int rank = 0;
  Json ids = Json::array();
  for (const auto& f : factors) {
    const Json c = f->row().value("n_vertices", Json());
    n = (n >= 0 && c.is_number_integer()) ? n * c.get<std::int64_t>() : -1;
    const Json r = f->property("rank");
    rank += r.is_number_integer() ? r.get<int>() : 0;
    ids.push_back(f->id());
  }
  // its id: the derivation's (L-S04 over its factors' rows), so the same factors make the same product; a factor with no rows: a fresh one
  std::vector<std::string> in_rows;
  for (const auto& f : factors)
    if (const auto id = in_memory(f)) in_rows.push_back(*id);
  const std::string product_id = in_rows.size() == factors.size() ? keep_product(in_rows) : uuid7();
  Json row{{"id", product_id}, {"name", names(factors)}, {"type", "product"}, {"n_vertices", n >= 0 ? Json(n) : Json()}, {"is_primary", 0}};
  Json own{{"kind", Json()}, {"topology_kind", "product"}, {"rank", rank}, {"n_components", Json()}, {"closed", Json()}, {"orientable", Json()}, {"winding", Json()},
           {"form", "product"}, {"coordinate_system", Json()}, {"origin", Json()}, {"spacing", Json()}, {"unit", Json()}, {"measure", Json()}, {"bounding_box", Json()},
           {"dimensions", Json()}, {"factors_", ids}};
  auto m = std::make_shared<Manifold>(std::move(row), std::move(own), s);
  m->factors_ = factors;
  m->stored_ = false;
  return m;
}

std::shared_ptr<Selection> product(const std::vector<std::shared_ptr<Selection>>& factors) {
  auto s = one_subject(factors, "selection");
  return the_product(factors, Records::of(*s->impl().db).selections().products_of(ids_of(factors)), s, "selection");
}

std::vector<std::shared_ptr<Manifold>> factor(const std::shared_ptr<Manifold>& made) {
  if (!made) throw Error(code::invalid_argument, "factor takes a manifold");
  auto m = made->made_by();
  if (!m) throw Error(code::invalid_argument, made->name() + " was not made by a product: it has no factors");
  return m->of;
}

std::vector<std::shared_ptr<Selection>> factor(const std::shared_ptr<Selection>& made) {
  if (!made) throw Error(code::invalid_argument, "factor takes a selection");
  auto m = made->made_by();
  if (!m) throw Error(code::invalid_argument, made->name() + " was not made by a product: it has no factors");
  return m->of;
}

// ── the other made classes (2026-12-12) ─────────────────────────────────────────────────────────────────────────────

namespace {

// a small integer array's values as int64 (a made selection's cells or codes, a CSR index): read once to check them
std::vector<std::int64_t> integers(const ArraySource& a, const std::string& what) {
  const std::string dt = a.dtype();
  const auto bytes = a.read();
  const std::size_t n = static_cast<std::size_t>(a.size());
  std::vector<std::int64_t> out(n);
  if (dt == "int64") { if (n) std::memcpy(out.data(), bytes.data(), n * 8); }
  else if (dt == "int32") for (std::size_t k = 0; k < n; ++k) { std::int32_t v; std::memcpy(&v, bytes.data() + 4 * k, 4); out[k] = v; }
  else throw Error(code::invalid_argument, what + " are int32 or int64, not " + dt);
  return out;
}
bool is_real(const std::string& dt) { return dt == "float32" || dt == "float64"; }
bool is_complex(const std::string& dt) { return dt == "complex64" || dt == "complex128"; }

// the count of a manifold's cells of a cell key (cells.h: "0".."3", a dual "1*", ranks joined by '+'); nothing when a count is not recorded or the key is a
// product's on a manifold that is not a product's.  shortcut: a product's count is answered for its vertices ('0', '0,0') only, other parts need its factors' rows.
std::optional<std::int64_t> cells_of(const Manifold& m, const std::string& key) {
  const auto parts = io::parse_cell(key);
  if (!m.kind()) {   // a product (it has no kind of its own)
    bool vertices = true;
    for (const auto& p : parts) vertices = vertices && p.rank == 0 && !p.dual;
    if (vertices) return m.cells(0);
    const auto by = m.made_by();   // a bidegree's key ("3,1"): its factors' counts multiplied (a dual part: the factor's complementary rank)
    if (!by || io::cell_stacked(key) || parts.size() != by->of.size()) return std::nullopt;
    std::vector<int> bidegree;
    for (std::size_t k = 0; k < parts.size(); ++k) {
      const Json top = by->of[k]->property("rank");
      if (parts[k].dual && !top.is_number_integer()) return std::nullopt;
      bidegree.push_back(parts[k].dual ? top.get<int>() - parts[k].rank : parts[k].rank);
    }
    try { return m.cells(bidegree); } catch (const Error&) { return std::nullopt; }
  }
  if (parts.size() > 1 && !io::cell_stacked(key)) return std::nullopt;
  const Json top = m.property("rank");
  std::int64_t n = 0;
  for (const auto& p : parts) {
    if (p.dual && !top.is_number_integer()) return std::nullopt;
    const int rank = p.dual ? top.get<int>() - p.rank : p.rank;
    const auto c = rank >= 0 && rank <= 3 ? m.cells(rank) : std::nullopt;
    if (!c) return std::nullopt;
    n += *c;
  }
  return n;
}
// a cell key as a property: {key, parts: [{rank, dual}], stacked}; a stacked key's parts are its ranks
Json cell_json(const std::string& key) {
  if (key.empty()) return Json();   // no cell key stored (a measurement on a labelling's parts): its cells are not stated
  Json parts = Json::array();
  for (const auto& p : io::parse_cell(key)) parts.push_back(Json{{"rank", p.rank}, {"dual", p.dual}});
  return Json{{"key", key}, {"parts", parts}, {"stacked", io::cell_stacked(key)}};
}
Json count_json(const Related& on, const std::string& key) {
  if (key.empty()) return Json();   // no cell key stored (an operator only the store holds): its count is not stated
  const auto* m = std::get_if<std::shared_ptr<Manifold>>(&on);
  if (!m || !*m) return Json();
  const auto n = cells_of(**m, key);
  return n ? Json(*n) : Json();
}

std::shared_ptr<Subject> holder_of(const std::shared_ptr<Manifold>& a, const std::shared_ptr<Manifold>& b) {
  if (a->holder() && b->holder() && !same_subject(a->holder(), b->holder()))
    throw Error(code::invalid_argument, "an operator's manifolds lie in one subject: " + a->name() + " is in " + a->holder()->name() + ", " + b->name() + " in " + b->holder()->name());
  return a->holder() ? a->holder() : b->holder();
}

Json subject_id(const std::shared_ptr<Subject>& s) { return s ? Json(s->id()) : Json(); }

}  // namespace

// ── Manifold::volume ──
std::shared_ptr<Manifold> Manifold::volume(std::vector<std::int64_t> shape, std::vector<double> voxel_to_mm, std::vector<std::string> axes, const std::string& name,
                                           Json coordinate_system, const std::string& id) {
  if (shape.size() != 3) throw Error(code::invalid_argument, "a volume's shape is (i, j, k)");
  for (const auto d : shape)
    if (d < 1) throw Error(code::invalid_argument, "a volume has at least one voxel along each axis");
  if (axes.size() != 3) throw Error(code::invalid_argument, "a volume names its three axes");
  if (voxel_to_mm.empty()) voxel_to_mm = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  if (voxel_to_mm.size() != 16) throw Error(code::invalid_argument, "a volume's voxel-to-mm transform is 4 x 4 (16 numbers, row-major)");
  for (const double x : voxel_to_mm)
    if (!std::isfinite(x)) throw Error(code::invalid_argument, "a volume's voxel-to-mm transform is finite");
  const std::int64_t ni = shape[0], nj = shape[1], nk = shape[2];
  const std::int64_t n = ni * nj * nk;
  // the lattice's cells: edges along each axis, faces in each pair of axes, the voxels' cubes
  const std::int64_t edges = (ni - 1) * nj * nk + ni * (nj - 1) * nk + ni * nj * (nk - 1);
  const std::int64_t faces = (ni - 1) * (nj - 1) * nk + (ni - 1) * nj * (nk - 1) + ni * (nj - 1) * (nk - 1);
  const std::int64_t cubes = (ni - 1) * (nj - 1) * (nk - 1);
  Json dimensions = Json::array(), transform = Json::array();
  double measure = 1;
  for (int d = 0; d < 3; ++d) {
    const double spacing = std::sqrt(voxel_to_mm[d] * voxel_to_mm[d] + voxel_to_mm[4 + d] * voxel_to_mm[4 + d] + voxel_to_mm[8 + d] * voxel_to_mm[8 + d]);
    if (!(spacing > 0)) throw Error(code::invalid_argument, "a volume's voxel-to-mm transform has a zero column (axis " + axes[static_cast<std::size_t>(d)] + ")");
    dimensions.push_back(Json{{"name", axes[static_cast<std::size_t>(d)]}, {"n", shape[static_cast<std::size_t>(d)]}, {"spacing", spacing}, {"origin", 0}, {"unit", "mm"}});
    measure *= spacing * static_cast<double>(shape[static_cast<std::size_t>(d)]);
  }
  for (int r = 0; r < 4; ++r) transform.push_back(Json::array({voxel_to_mm[4 * r], voxel_to_mm[4 * r + 1], voxel_to_mm[4 * r + 2], voxel_to_mm[4 * r + 3]}));
  Json row{{"id", id.empty() ? uuid7() : id}, {"name", name}, {"type", "volume"}, {"n_vertices", n}, {"n_edges", edges}, {"n_faces", faces}, {"n_volumes", cubes}, {"is_primary", 0}};
  Json own{{"kind", "volume"}, {"topology_kind", "lattice"}, {"rank", 3}, {"n_components", 1}, {"closed", false}, {"orientable", true}, {"winding", Json()},
           {"form", "closed_form"}, {"coordinate_system", made_coordinate_system(coordinate_system)}, {"origin", Json()}, {"spacing", Json()}, {"unit", "mm"},
           {"measure", measure}, {"bounding_box", Json()}, {"dimensions", dimensions}, {"factors_", Json::array()},
           {"shape", Json(shape)}, {"axes", Json(axes)}, {"voxel_to_mm", transform}};
  auto m = std::make_shared<Manifold>(std::move(row), std::move(own), nullptr);
  m->stored_ = false;
  keep_volume(m->id(), shape, voxel_to_mm, axes, made_coordinate_system(coordinate_system));
  return m;
}

// ── a volume's factors and its slices ──
std::vector<std::shared_ptr<Manifold>> Manifold::factor_manifolds() const {
  const auto names = volume_axis_names(own_);
  if (names.empty()) throw Error(code::invalid_argument, "'" + name() + "' is no volume of closed form: only a volume has its three lines as factor manifolds (a product's factors are read with `factor`)");
  std::vector<std::shared_ptr<Manifold>> lines;
  for (std::size_t k = 0; k < 3; ++k) {
    const Json& d = own_["dimensions"][k];
    if (!d.value("spacing", Json()).is_number() || !d.value("n", Json()).is_number_integer())
      throw Error(code::invalid_argument, "'" + name() + "' does not record the count and spacing of its axis " + names[k]);
    const Json unit = d.value("unit", Json());
    lines.push_back(line_with_id(d["n"].get<std::int64_t>(), d["spacing"].get<double>(), unit.is_string() ? unit.get<std::string>() : std::string(), d.value("origin", Json(0.0)).get<double>(),
                                 name() + " " + names[k], names[k], volume_line_id(id(), names[k])));
  }
  return lines;
}

std::shared_ptr<Manifold> Manifold::slice(const std::shared_ptr<Manifold>& volume, const std::string& axis, std::int64_t index) {
  if (!volume) throw Error(code::invalid_argument, "a slice is of a volume");
  const auto names = volume_axis_names(volume->own_);
  if (names.empty()) throw Error(code::invalid_argument, "a slice is of a volume of closed form; '" + volume->name() + "' is " + volume->kind().value_or("a product"));
  const auto at = std::find(names.begin(), names.end(), axis);
  if (at == names.end()) {
    std::string have;
    for (const auto& n : names) have += (have.empty() ? "" : ", ") + n;
    throw Error(code::invalid_argument, "'" + axis + "' is not an axis of '" + volume->name() + "' (its axes: " + have + ")");
  }
  const std::size_t fixed = static_cast<std::size_t>(at - names.begin());
  const Json& dims = volume->own_["dimensions"];
  const std::int64_t along = dims[fixed]["n"].get<std::int64_t>();
  if (index < 0 || index >= along)
    throw Error(code::invalid_argument, "the index " + std::to_string(index) + " is not a voxel of axis " + axis + " of '" + volume->name() + "' (0 to " + std::to_string(along - 1) + ")");
  // the remaining axes in the stored order (the earlier, then the later: the later varies fastest in the stored values); the product lists them fastest first
  std::vector<std::size_t> remaining;
  for (std::size_t k = 0; k < 3; ++k)
    if (k != fixed) remaining.push_back(k);
  const auto lines = volume->factor_manifolds();
  const std::vector<std::shared_ptr<Manifold>> factors{lines[remaining[1]], lines[remaining[0]]};
  const std::int64_t count = dims[remaining[0]]["n"].get<std::int64_t>() * dims[remaining[1]]["n"].get<std::int64_t>();
  // its placement: the transform's columns (mm a voxel step along each axis) and the voxel (0, 0, 0)'s place; without a transform, the axes' spacing along x, y, z
  std::array<std::array<double, 3>, 3> step{};   // [axis][x y z]
  std::array<double, 3> origin{};
  const Json& transform = volume->own_.value("voxel_to_mm", Json());
  Json unit = "mm";
  if (transform.is_array() && transform.size() == 4) {
    for (std::size_t a = 0; a < 3; ++a)
      for (std::size_t c = 0; c < 3; ++c) step[a][c] = transform[c][a].get<double>();
    for (std::size_t c = 0; c < 3; ++c) origin[c] = transform[c][3].get<double>();
  } else {
    for (std::size_t a = 0; a < 3; ++a) {
      step[a][a] = dims[a]["spacing"].get<double>();
      origin[a] = dims[a].value("origin", Json(0.0)).get<double>();
    }
    unit = dims[0].value("unit", Json("mm"));
  }
  for (std::size_t c = 0; c < 3; ++c) origin[c] += static_cast<double>(index) * step[fixed][c];
  const Json frame = volume->property("coordinate_system");   // the volume's own frame, as it reads (name and unit)
  auto vec = [](const std::array<double, 3>& v) { return Json::array({v[0], v[1], v[2]}); };
  Json placement{{"unit", unit}, {"coordinate_system", frame}, {"first_axis", names[remaining[1]]}, {"second_axis", names[remaining[0]]},
                 {"origin", vec(origin)}, {"first", vec(step[remaining[1]])}, {"second", vec(step[remaining[0]])}, {"normal", vec(step[fixed])}};
  std::vector<std::string> line_ids;
  for (const auto& f : factors) line_ids.push_back(f->id());
  const std::string slice_id = keep_slice(line_ids, volume->id(), axis, index, count);
  Json ids = Json::array();
  for (const auto& id : line_ids) ids.push_back(id);
  Json row{{"id", slice_id}, {"name", volume->name() + " slice " + axis + "=" + std::to_string(index)}, {"type", "product"}, {"n_vertices", count}, {"is_primary", 0}};
  Json own{{"kind", Json()}, {"topology_kind", "product"}, {"rank", 2}, {"n_components", Json()}, {"closed", Json()}, {"orientable", Json()}, {"winding", Json()},
           {"form", "product"}, {"coordinate_system", frame}, {"origin", Json()}, {"spacing", Json()}, {"unit", Json()},
           {"measure", Json()}, {"bounding_box", Json()}, {"dimensions", Json()}, {"factors_", ids},
           {"slice_of", Json{{"volume", volume->id()}, {"axis", axis}, {"axis_position", fixed}, {"index", index}}}, {"placement", placement}};
  auto m = std::make_shared<Manifold>(std::move(row), std::move(own), nullptr);
  m->factors_ = factors;
  m->stored_ = false;
  return m;
}

// ── Manifold::points ──
std::shared_ptr<Manifold> Manifold::points(std::shared_ptr<const ArraySource> positions, const std::string& name, Json coordinate_system, const std::string& id) {
  if (!positions) throw Error(code::invalid_argument, "points are made from their positions");
  const auto ps = positions->shape();
  if (ps.empty() || ps[0] < 1 || (ps.size() == 2 && ps[1] != 3) || ps.size() > 2) throw Error(code::invalid_argument, "points' positions are [n x 3] (in space) or [n] (one coordinate each)");
  if (!is_real(positions->dtype())) throw Error(code::invalid_argument, "points' positions are float32 or float64");
  for (const double x : as_vector<double>(*positions, "positions"))
    if (!std::isfinite(x)) throw Error(code::invalid_argument, "points' positions are finite");
  Json row{{"id", id.empty() ? uuid7() : id}, {"name", name}, {"type", "points"}, {"n_vertices", ps[0]}, {"is_primary", 0}};
  Json own{{"kind", "points"}, {"topology_kind", "none"}, {"rank", 0}, {"n_components", Json()}, {"closed", Json()}, {"orientable", Json()}, {"winding", Json()},
           {"form", "stored"}, {"coordinate_system", made_coordinate_system(coordinate_system)}, {"origin", Json()}, {"spacing", Json()}, {"unit", Json()}, {"measure", Json()}, {"bounding_box", Json()},
           {"dimensions", Json()}, {"factors_", Json::array()}};
  auto m = std::make_shared<Manifold>(std::move(row), std::move(own), nullptr);
  m->sources_["positions"] = std::move(positions);
  m->stored_ = false;
  keep_points(m->id(), made_array("positions", *m->sources_.at("positions")), made_coordinate_system(coordinate_system));
  return m;
}

std::shared_ptr<Manifold> Manifold::graph(std::shared_ptr<const ArraySource> positions, std::shared_ptr<const ArraySource> edges, const std::string& name, Json coordinate_system,
                                          const std::string& id) {
  if (!positions || !edges) throw Error(code::invalid_argument, "a graph is made from its vertices' positions and its edges");
  const auto ps = positions->shape(), es = edges->shape();
  if (ps.size() != 2 || ps[1] != 3 || ps[0] < 1) throw Error(code::invalid_argument, "a graph's positions are [n x 3]");
  if (es.size() != 2 || es[1] != 2) throw Error(code::invalid_argument, "a graph's edges are [m x 2], tail and tip (0-based)");
  if (!is_real(positions->dtype())) throw Error(code::invalid_argument, "a graph's positions are float32 or float64");
  if (edges->dtype() != "int32" && edges->dtype() != "int64") throw Error(code::invalid_argument, "a graph's edges are int32 or int64");
  const std::int64_t nv = ps[0], ne = es[0];
  for (const double x : as_vector<double>(*positions, "positions"))
    if (!std::isfinite(x)) throw Error(code::invalid_argument, "a graph's positions are finite");
  const auto E = as_vector<std::int64_t>(*edges, "edges");
  for (std::int64_t e = 0; e < ne; ++e) {
    const std::int64_t a = E[static_cast<std::size_t>(2 * e)], b = E[static_cast<std::size_t>(2 * e + 1)];
    if (a < 0 || a >= nv || b < 0 || b >= nv) throw Error(code::invalid_argument, "an edge names a vertex outside 0 .. " + std::to_string(nv - 1));
    if (a == b) throw Error(code::invalid_argument, "edge " + std::to_string(e) + " joins vertex " + std::to_string(a) + " to itself");
  }
  Json row{{"id", id.empty() ? uuid7() : id}, {"name", name}, {"type", "graph"}, {"n_vertices", nv}, {"n_edges", ne}, {"is_primary", 0}};
  Json own{{"kind", "graph"}, {"topology_kind", no_value()}, {"rank", 1}, {"n_components", no_value()}, {"closed", no_value()}, {"orientable", no_value()},
           {"winding", no_value()}, {"form", "stored"}, {"coordinate_system", made_coordinate_system(coordinate_system)}, {"origin", no_value()}, {"spacing", no_value()},
           {"unit", no_value()}, {"measure", no_value()}, {"bounding_box", no_value()}, {"dimensions", no_value()}, {"factors_", Json::array()}};
  auto m = std::make_shared<Manifold>(std::move(row), std::move(own), nullptr);
  m->sources_["positions"] = std::move(positions);
  m->sources_["edges"] = std::move(edges);
  m->stored_ = false;
  keep_graph(m->id(), nv, made_array("positions", *m->sources_.at("positions")), made_array("cells_1", *m->sources_.at("edges")), made_coordinate_system(coordinate_system));
  return m;
}

// ── Field: a recording's time line and channels ──
std::shared_ptr<Manifold> Field::time_line() const {
  const Related r = relation("manifold");
  const auto* on = std::get_if<std::shared_ptr<Manifold>>(&r);
  if (!on || !*on) return nullptr;
  const auto by = (*on)->made_by();
  for (const auto& f : by ? by->of : std::vector<std::shared_ptr<Manifold>>{*on})
    if (f->property("rate").is_number()) return f;
  return nullptr;
}
std::shared_ptr<Manifold> Field::channels() const {
  const auto time = time_line();
  if (!time) return nullptr;
  const Related r = relation("manifold");
  const auto on = std::get<std::shared_ptr<Manifold>>(r);
  const auto by = on->made_by();
  if (!by) return nullptr;   // on time alone
  std::vector<std::shared_ptr<Manifold>> rest;
  for (const auto& f : by->of) if (f != time) rest.push_back(f);
  return rest.size() == 1 ? rest.front() : product(rest);
}
std::optional<Json> Field::own_property(const std::string& name) const {
  if (name == "names") return names_;   // a made labelling's (a stored one's from its lookup table's rows)
  if (name == "values_in" || name == "factors") return Json();   // from its rows in the store (Instance::property reads them first); none without
  if (name == "cells") return cell_json(row().value("cell", std::string()));
  if (name == "n_values") return count_json(relation("manifold"), row().value("cell", std::string()));
  if (name != "rate" && name != "n_samples" && name != "n_channels") return std::nullopt;
  const auto time = time_line();
  if (!time) return Json();
  if (name == "rate") return time->property("rate");
  if (name == "n_samples") return time->property("n_vertices");
  const auto ch = channels();
  return ch ? ch->property("n_vertices") : Json(1);
}

// the cell key of cells named by a rank (0 .. 3) or, for a product, by a bidegree (cells.h: its ranks joined by ','; `rank` is then 0 or their sum); the checks of Field::made's
static std::string cell_key_of(int rank, const std::vector<int>& bidegree) {
  if (bidegree.empty()) {
    if (rank < 0 || rank > 3) throw Error(code::invalid_argument, "a cell's rank is 0, 1, 2 or 3 (got " + std::to_string(rank) + "; a product's cells above: name their bidegree)");
    return std::to_string(rank);
  }
  int sum = 0;
  std::string key;
  for (std::size_t k = 0; k < bidegree.size(); ++k) {
    sum += bidegree[k];
    key += (k ? "," : "") + std::to_string(bidegree[k]);
  }
  if (rank != 0 && rank != sum) throw Error(code::invalid_argument, "the rank of cells is their bidegree's sum (" + std::to_string(sum) + "), not " + std::to_string(rank));
  return key;
}

// ── Selection: made from its manifold and its one array ──
std::shared_ptr<Selection> Selection::cells(std::shared_ptr<Manifold> on, std::shared_ptr<const ArraySource> cells, int rank, const std::string& name, const std::string& id,
                                            std::vector<int> bidegree) {
  if (!on || !cells) throw Error(code::invalid_argument, "a selection of cells is made from its manifold and the cells");
  const std::string key = cell_key_of(rank, bidegree);   // checks the rank, or the bidegree against the product
  if (cells->shape().size() != 1) throw Error(code::invalid_argument, "the cells picked are [k]");
  const auto picks = integers(*cells, "the cells picked");
  const auto n = bidegree.empty() ? on->cells(rank) : on->cells(bidegree);
  const std::string of = bidegree.empty() ? "rank " + std::to_string(rank) : "bidegree " + key;
  std::set<std::int64_t> seen;
  for (const auto c : picks) {
    if (c < 0 || (n && c >= *n)) throw Error(code::invalid_argument, "cell " + std::to_string(c) + " is not one of the " + (n ? std::to_string(*n) : std::string("")) + " cells of " + of + " of '" + on->name() + "'");
    if (!seen.insert(c).second) throw Error(code::invalid_argument, "cell " + std::to_string(c) + " is picked twice");
  }
  const auto k = static_cast<std::int64_t>(picks.size());
  Json row{{"id", id.empty() ? uuid7() : id}, {"name", name}, {"type", "indices"}, {"manifold_id", on->id()}, {"subject_id", subject_id(on->holder())},
           {"cell", key}, {"n_elements", k}, {"n_members", k}};
  auto s = std::make_shared<Selection>(std::move(row), Json::array(), on->holder());
  if (!bidegree.empty()) {   // one factor row a factor, each with its degree (a field's)
    if (const auto factors = factors_in_memory(on)) {
      if (factors->size() != bidegree.size()) throw Error(code::invalid_argument, "a selection of a bidegree lies on a product of as many factors");
      std::vector<Json> rows;
      for (std::size_t j = 0; j < factors->size(); ++j) rows.push_back(Json{{"manifold_id", (*factors)[j]}, {"degree", bidegree[j]}});
      keep_selection(s->id(), "cells", rows, made_array("values", *cells));
    }
  } else if (const auto m = in_memory(on)) {
    keep_selection(s->id(), "cells", *m, rank, made_array("values", *cells));
  }
  s->on_ = std::move(on);
  s->sources_["values"] = std::move(cells);
  s->stored_ = false;
  return s;
}

std::shared_ptr<Field> Field::labelling(std::shared_ptr<Manifold> on, std::shared_ptr<const ArraySource> codes, std::vector<std::string> names, int rank,
                                        const std::string& name, const std::string& id, std::vector<int> bidegree) {
  if (!on || !codes) throw Error(code::invalid_argument, "a labelling is made from its manifold and a code a cell");
  const std::string key = cell_key_of(rank, bidegree);   // checks the rank, or the bidegree against the product
  const auto n = bidegree.empty() ? on->cells(rank) : on->cells(bidegree);
  if (codes->shape().size() != 1 || (n && codes->shape()[0] != *n))
    throw Error(code::invalid_argument, "a labelling has a code for each of the " + (n ? std::to_string(*n) + " " : std::string()) + "cells of " +
                                            (bidegree.empty() ? "rank " + std::to_string(rank) : "bidegree " + key) + " of '" + on->name() + "'");
  std::set<std::int64_t> distinct;
  for (const auto c : integers(*codes, "a labelling's codes")) {
    if (c < -1) throw Error(code::invalid_argument, "a labelling's code is 0 or more (-1: no label), not " + std::to_string(c));
    if (c >= 0) distinct.insert(c);
  }
  if (!names.empty() && !distinct.empty() && *distinct.rbegin() >= static_cast<std::int64_t>(names.size()))
    throw Error(code::invalid_argument, "the names name the codes 0 .. " + std::to_string(names.size() - 1) + "; code " + std::to_string(*distinct.rbegin()) + " has none");
  std::vector<std::string> table = names;   // its lookup table: the names given, else each code's number
  if (table.empty() && !distinct.empty())
    for (std::int64_t k = 0; k <= *distinct.rbegin(); ++k) table.push_back(std::to_string(k));
  Json row{{"id", id.empty() ? uuid7() : id}, {"name", name}, {"kind", "made"}, {"cell", key}, {"value_type", "integer"}, {"n_components", 1},
           {"data_type", codes->dtype()}, {"layout", "dense"}, {"manifold_id", on->id()}, {"subject_id", subject_id(on->holder())}};
  auto f = std::make_shared<Field>(std::move(row), on->holder());
  if (const auto factors = factors_in_memory(on)) {
    std::vector<Json> rows;
    if (!bidegree.empty() && factors->size() != bidegree.size()) throw Error(code::invalid_argument, "a labelling of a bidegree lies on a product of as many factors");
    for (const auto& m : *factors) rows.push_back(Json{{"manifold_id", m}, {"degree", bidegree.empty() ? (rows.empty() ? rank : 0) : bidegree[rows.size()]}});
    keep_labelling(f->id(), rows, keep_lookup(table), made_array("values", *codes));
  }
  f->on_ = std::move(on);
  f->names_ = names.empty() ? Json() : Json(names);
  f->sources_["values"] = std::move(codes);
  f->stored_ = false;
  return f;
}

std::shared_ptr<Manifold> Field::parts() const {
  const Json* a = attributes();
  const Json lookup = a ? a->value("values_in", Json()) : Json();
  if (!lookup.is_string()) throw Error(code::invalid_argument, "'" + name() + "' is no labelling: it has no parts");
  const std::string id = lookup.get<std::string>();
  if (stored() && subject_) return subject_->manifold(id);
  // a made labelling's: its lookup table, whose rows are in the memory store
  auto m = std::make_shared<Manifold>(Json{{"id", id}, {"name", name() + " parts"}, {"type", "points"}}, Json{{"factors_", Json::array()}, {"arrays_", Json::object()}}, subject_);
  m->stored_ = false;
  return m;
}

std::shared_ptr<Selection> Selection::spans(std::shared_ptr<Manifold> on, std::shared_ptr<const ArraySource> spans, std::vector<std::string> names, const std::string& name,
                                            const std::string& id) {
  if (!on || !spans) throw Error(code::invalid_argument, "spans are made from their line and the spans");
  if (on->kind() != std::optional<std::string>("line")) throw Error(code::invalid_argument, "spans lie on a line: '" + on->name() + "' is a " + on->kind().value_or("manifold made by a product"));
  const auto sh = spans->shape();
  if (sh.size() != 2 || (sh[1] != 2 && sh[1] != 3)) throw Error(code::invalid_argument, "spans are [k x 2] (start, stop) or [k x 3] (start, stop, code)");
  if (!is_real(spans->dtype())) throw Error(code::invalid_argument, "spans are float32 or float64, in the line's unit");
  const auto v = as_vector<double>(*spans, "spans");
  for (std::int64_t k = 0; k < sh[0]; ++k) {
    const double a = v[static_cast<std::size_t>(k * sh[1])], b = v[static_cast<std::size_t>(k * sh[1] + 1)];
    if (!std::isfinite(a) || !std::isfinite(b) || b < a) throw Error(code::invalid_argument, "span " + std::to_string(k) + " stops before it starts (or is not finite)");
  }
  Json row{{"id", id.empty() ? uuid7() : id}, {"name", name}, {"type", "spans"}, {"manifold_id", on->id()}, {"subject_id", subject_id(on->holder())}, {"cell", "0"},
           {"n_members", sh[0]}, {"unit", on->property("unit")}};
  auto s = std::make_shared<Selection>(std::move(row), Json::array(), on->holder());
  if (const auto m = in_memory(on)) keep_selection(s->id(), "spans", *m, 0, made_array("spans", *spans));
  s->on_ = std::move(on);
  s->names_ = names.empty() ? Json() : Json(names);
  s->sources_["values"] = std::move(spans);
  s->stored_ = false;
  return s;
}

std::shared_ptr<Selection> Selection::pieces(std::shared_ptr<Manifold> line, std::int64_t width, std::int64_t overlap, const std::string& name, const std::string& id) {
  if (!line || line->kind() != std::optional<std::string>("line"))
    throw Error(code::invalid_argument, "a partition into pieces lies on a line" + (line ? ": '" + line->name() + "' is a " + line->kind().value_or("manifold made by a product") : std::string()));
  if (width < 1) throw Error(code::invalid_argument, "a piece holds at least one cell of the line, not " + std::to_string(width));
  if (overlap < 0) throw Error(code::invalid_argument, "a piece's overlap is a whole number of cells of at least 0, not " + std::to_string(overlap));
  const Json spacing = line->property("spacing"), origin = line->property("origin"), n = line->property("n_vertices");
  if (!spacing.is_number() || !(spacing.get<double>() > 0) || !n.is_number_integer())
    throw Error(code::invalid_argument, "the line '" + line->name() + "' states no spacing or count of cells: its pieces are placed by them");
  const double h = spacing.get<double>(), o = origin.is_number() ? origin.get<double>() : 0.0;
  const std::int64_t cells = n.get<std::int64_t>(), count = (cells + width - 1) / width;
  std::vector<double> own(static_cast<std::size_t>(2 * count));   // each piece's own span, in the line's unit
  for (std::int64_t k = 0; k < count; ++k) {
    own[static_cast<std::size_t>(2 * k)] = o + static_cast<double>(k * width) * h;
    own[static_cast<std::size_t>(2 * k + 1)] = o + static_cast<double>(std::min((k + 1) * width, cells)) * h;
  }
  Json row{{"id", id.empty() ? uuid7() : id}, {"name", name}, {"type", "spans"}, {"manifold_id", line->id()}, {"subject_id", subject_id(line->holder())}, {"cell", "0"},
           {"n_members", count}, {"unit", line->property("unit")},
           {"params", Json{{"tiling", Json{{"origin", o}, {"width", static_cast<double>(width) * h}, {"hop", static_cast<double>(width) * h}, {"count", count}}},
                           {"overlap", static_cast<double>(overlap) * h}}}};
  auto s = std::make_shared<Selection>(std::move(row), Json::array(), line->holder());
  s->on_ = std::move(line);
  s->sources_["values"] = memory_source(std::move(own), {count, 2});
  s->stored_ = false;
  return s;
}

std::optional<Selection::Pieces> Selection::pieces() const {
  const Json params = row().value("params", Json());
  if (row().value("type", std::string()) != "spans" || !params.is_object() || !params.contains("tiling") || !params.contains("overlap")) return std::nullopt;
  const Json& t = params["tiling"];
  if (t.value("hop", 0.0) != t.value("width", -1.0)) return std::nullopt;   // a family with gaps or overlapping members is no partition
  const Related related = relation("manifold");
  const auto on = std::get_if<std::shared_ptr<Manifold>>(&related);
  if (!on || !*on) return std::nullopt;
  const Json spacing = (*on)->property("spacing"), n = (*on)->property("n_vertices");
  if (!spacing.is_number() || !n.is_number_integer()) return std::nullopt;
  const double h = spacing.get<double>();
  Pieces p;
  p.width = std::llround(t["width"].get<double>() / h);
  p.overlap = std::llround(params["overlap"].get<double>() / h);
  p.count = t.value("count", std::int64_t(0));
  p.cells = n.get<std::int64_t>();
  p.line = (*on)->id();
  return p;
}

Related Selection::relation(const std::string& name) const {
  if (on_ && name == "manifold") return on_;
  return Node::relation(name);
}
std::optional<Json> Selection::own_property(const std::string& name) const {
  if (name == "cell_parts") return cell_json(row().value("cell", std::string()));
  if (name != "names") return std::nullopt;
  if (!names_.is_null() || !stored() || !subject_) return names_;
  if (subject_->remote()) {   // as described
    const auto d = subject_->impl().described.find(id());
    return d == subject_->impl().described.end() ? Json() : d->second.value("names", Json());
  }
  const Json dictionary = row().value("dictionary_id", Json());   // a stored one: its dictionary's entries, name at code (codes 0, 1, ...; a gap named "")
  if (!dictionary.is_string()) return Json();
  const auto named = io::selection::lookup_names(*subject_->impl().db, dictionary.get<std::string>());
  if (named.empty() || named.begin()->first < 0) return Json();
  std::vector<std::string> out(static_cast<std::size_t>(named.rbegin()->first + 1));
  for (const auto& [code, text] : named) out[static_cast<std::size_t>(code)] = text;
  return Json(out);
}
std::shared_ptr<const ArraySource> Selection::array(const std::string& name) const {
  if (const auto it = sources_.find(name); it != sources_.end()) return it->second;
  if (!stored() || !subject_ || subject_->remote() || name != "values" || row().value("type", std::string()) != "spans" || !array_key(name).empty()) return Node::array(name);
  Subject::Impl& i = subject_->impl();
  const auto rows = i.store ? io::selection::spans_of(*i.db, *i.store, id()) : io::selection::spans_of(*i.db, id());
  std::vector<double> v;
  for (const auto& r : rows) {
    v.push_back(r.start);
    v.push_back(r.stop);
    v.push_back(r.code ? static_cast<double>(*r.code) : -1.0);
  }
  const auto k = static_cast<std::int64_t>(rows.size());
  return sources_[name] = memory_source(std::move(v), {k, 3});
}

std::shared_ptr<Field> Selection::measurements(const std::string& measure, const std::shared_ptr<Field>& field) const {
  if (!stored() || !subject_) throw Error(code::not_found, "'" + this->name() + "' is not stored: it holds no stored measurements");
  return subject_->measurements(subject_->selection(id()), measure, field);
}

// ── Operator: made from a matrix between two manifolds ──
namespace {
int components_of(const std::string& value_type) {
  if (value_type == "scalar" || value_type == "complex") return 1;
  if (value_type == "vector3") return 3;
  throw Error(code::invalid_argument, "an operator's target value type is scalar, complex or vector3 (three rows a cell), not " + value_type);
}
void check_rows_cols(const Manifold& from, const Manifold& to, const std::string& from_cell, const std::string& to_cell, int components, std::int64_t rows, std::int64_t cols) {
  const auto nt = cells_of(to, to_cell), nf = cells_of(from, from_cell);
  if ((nt && rows != *nt * components) || (nf && cols != *nf))
    throw Error(code::invalid_argument, "an operator from '" + from.name() + "' to '" + to.name() + "' is [" + (nt ? std::to_string(*nt * components) : std::string("?")) + " x " +
                                            (nf ? std::to_string(*nf) : std::string("?")) + "] (target cells" + (components > 1 ? " x 3" : "") + " x source cells), not [" +
                                            std::to_string(rows) + " x " + std::to_string(cols) + "]");
}
}  // namespace

std::shared_ptr<Operator> Operator::made(std::shared_ptr<Manifold> from, std::shared_ptr<Manifold> to, std::shared_ptr<const ArraySource> values, const std::string& name,
                                         const std::string& from_cell, const std::string& to_cell, const std::string& to_value_type, const std::string& id, Json producer) {
  if (!from || !to || !values) throw Error(code::invalid_argument, "an operator is made from its two manifolds and its matrix");
  const auto sh = values->shape();
  if (sh.size() != 2) throw Error(code::invalid_argument, "a dense operator's values are [target rows x source columns]");
  const std::string dt = values->dtype();
  if (!is_real(dt) && !is_complex(dt)) throw Error(code::invalid_argument, "a dense operator's values are float32, float64, complex64 or complex128, not " + dt);
  check_rows_cols(*from, *to, from_cell, to_cell, components_of(to_value_type), sh[0], sh[1]);
  const bool cx = is_complex(dt);
  Json row{{"id", id.empty() ? uuid7() : id}, {"name", name}, {"kind", "made"}, {"layout", "dense"}, {"n_rows", sh[0]}, {"n_cols", sh[1]}, {"data_type", dt}, {"from_cell", from_cell}, {"to_cell", to_cell},
           {"from_value_type", cx ? "complex" : "scalar"}, {"to_value_type", cx && to_value_type == "scalar" ? std::string("complex") : to_value_type},
           {"from_manifold_id", from->id()}, {"to_manifold_id", to->id()}, {"subject_id", subject_id(holder_of(from, to))}};
  if (producer.is_object() && !producer.empty()) row["producer_json"] = std::move(producer);   // what the maker records of the numbers (the eigensolve: eigenvalue_range)
  return assemble(std::move(row), from, to, {{"values", std::move(values)}});
}

std::shared_ptr<Operator> Operator::csr(std::shared_ptr<Manifold> from, std::shared_ptr<Manifold> to, std::shared_ptr<const ArraySource> data, std::shared_ptr<const ArraySource> indices,
                                        std::shared_ptr<const ArraySource> indptr, const std::string& name, const std::string& from_cell, const std::string& to_cell,
                                        const std::string& to_value_type, const std::string& id) {
  if (!from || !to || !data || !indices || !indptr) throw Error(code::invalid_argument, "a CSR operator is made from its two manifolds, data, indices and indptr");
  if (!is_real(data->dtype())) throw Error(code::invalid_argument, "a CSR operator's data are float32 or float64");
  const auto ptr = integers(*indptr, "a CSR operator's indptr"), idx = integers(*indices, "a CSR operator's indices");
  const auto nnz = data->size();
  if (ptr.empty() || ptr.front() != 0 || ptr.back() != nnz || static_cast<std::int64_t>(idx.size()) != nnz)
    throw Error(code::invalid_argument, "a CSR operator's indptr starts at 0 and ends at its " + std::to_string(nnz) + " values, one index each");
  for (std::size_t k = 1; k < ptr.size(); ++k) if (ptr[k] < ptr[k - 1]) throw Error(code::invalid_argument, "a CSR operator's indptr does not decrease");
  const auto cols = cells_of(*from, from_cell);
  if (!cols) throw Error(code::invalid_argument, "'" + from->name() + "' does not record its count of cells '" + from_cell + "': a CSR operator needs it");
  for (const auto j : idx) if (j < 0 || j >= *cols) throw Error(code::invalid_argument, "a CSR operator's column " + std::to_string(j) + " is not one of the " + std::to_string(*cols));
  const auto rows = static_cast<std::int64_t>(ptr.size()) - 1;
  check_rows_cols(*from, *to, from_cell, to_cell, components_of(to_value_type), rows, *cols);
  Json row{{"id", id.empty() ? uuid7() : id}, {"name", name}, {"kind", "made"}, {"layout", "csr"}, {"n_rows", rows}, {"n_cols", *cols}, {"nnz", nnz}, {"data_type", data->dtype()},
           {"from_cell", from_cell}, {"to_cell", to_cell}, {"from_value_type", "scalar"}, {"to_value_type", to_value_type}, {"from_manifold_id", from->id()},
           {"to_manifold_id", to->id()}, {"subject_id", subject_id(holder_of(from, to))}};
  return assemble(std::move(row), from, to, {{"data", std::move(data)}, {"indices", std::move(indices)}, {"indptr", std::move(indptr)}});
}

std::shared_ptr<Operator> Operator::transition(std::shared_ptr<Manifold> from, std::shared_ptr<Manifold> to, std::shared_ptr<const ArraySource> values, Json params, Json producer,
                                               const std::string& name, const std::string& id) {
  if (!from || !to || !values) throw Error(code::invalid_argument, "a transition is made from its two volumes and its affine");
  for (const auto& end : {from, to})
    if (!is_lattice_volume(*end)) throw Error(code::invalid_argument, "a transition between volumes' millimetres: '" + end->name() + "' is no volume");
  const auto sh = values->shape();
  const std::string dt = values->dtype();
  if (sh.size() != 2 || sh[0] != 3 || sh[1] != 4 || !is_real(dt)) throw Error(code::invalid_argument, "a transition's values are one real affine [3 x 4], not " + dt + " of " + std::to_string(sh.size()) + " axes");
  Json row{{"id", id.empty() ? uuid7() : id}, {"name", name}, {"kind", "transition"}, {"layout", "transition"}, {"n_rows", 3}, {"n_cols", 4}, {"data_type", dt},
           {"params_json", params.is_object() ? std::move(params) : Json::object()}, {"producer_json", producer.is_object() ? std::move(producer) : Json::object()},
           {"from_cell", "0"}, {"to_cell", "0"}, {"from_value_type", "any"}, {"to_value_type", "any"}, {"from_manifold_id", from->id()}, {"to_manifold_id", to->id()},
           {"subject_id", subject_id(holder_of(from, to))}};
  return assemble(std::move(row), std::move(from), std::move(to), {{"values", std::move(values)}});
}

namespace {
// a length unit's metres (nothing for a unit that is no length)
std::optional<double> metres_of(const std::string& unit) {
  static const std::map<std::string, double> lengths{{"m", 1.0}, {"cm", 1e-2}, {"mm", 1e-3}, {"um", 1e-6}, {"\xc2\xb5m", 1e-6}, {"km", 1e3}};
  const auto it = lengths.find(unit);
  return it == lengths.end() ? std::nullopt : std::optional<double>(it->second);
}
// a manifold's count of coordinates: its uniform axes (a line, a lattice), else three (positions in space)
std::optional<std::size_t> coordinate_count(const Manifold& m) {
  if (const Json d = m.property("dimensions"); d.is_array() && !d.empty()) return d.size();
  const std::string kind = m.kind().value_or("");
  if (kind == "points" || kind == "surface" || kind == "tetrahedral") return 3;
  return std::nullopt;
}
}  // namespace

std::shared_ptr<Operator> Operator::placement(std::shared_ptr<Manifold> from, std::shared_ptr<Manifold> to, Json axes, const std::string& name, const std::string& id) {
  if (!from || !to) throw Error(code::invalid_argument, "a placement is made from the space it places and the length space it places it in");
  if (from->made_by() || to->made_by()) throw Error(code::invalid_argument, "a placement places one factor's space, not a product: place each factor");
  const Json from_unit = coordinate_unit(*from), to_unit = coordinate_unit(*to);
  if (!from_unit.is_string()) throw Error(code::invalid_argument, "'" + from->name() + "' records no unit of its coordinates: a placement's scale relates two units");
  if (!to_unit.is_string()) throw Error(code::invalid_argument, "'" + to->name() + "' records no unit of its coordinates: a placement's scale relates two units");
  const auto count = coordinate_count(*from);
  if (!count) throw Error(code::invalid_argument, "'" + from->name() + "' has no coordinates to place");
  if (!axes.is_array() || axes.size() != *count)
    throw Error(code::invalid_argument, "a placement of '" + from->name() + "' has one axis for each of its " + std::to_string(*count) + " coordinates, not " + (axes.is_array() ? std::to_string(axes.size()) : axes.dump()));
  Json stated = Json::array();
  for (const auto& a : axes) {
    if (!a.is_object() || !a.contains("scale") || !a["scale"].is_number() || !(a["scale"].get<double>() > 0))
      throw Error(code::invalid_argument, "a placement's axis is {scale: a number above 0, unit, offset}, not " + a.dump());
    const std::string unit = a.value("unit", std::string());
    const auto slash = unit.find('/');
    const std::string over = slash == std::string::npos ? std::string() : unit.substr(slash + 1), target = slash == std::string::npos ? std::string() : unit.substr(0, slash);
    const bool target_fits = target == to_unit.get<std::string>() || (metres_of(target) && metres_of(to_unit.get<std::string>()));
    if (over != from_unit.get<std::string>() || target.empty() || !target_fits)
      throw Error(code::invalid_argument, "a placement's scale unit relates '" + to->name() + "' (" + to_unit.get<std::string>() + ") to '" + from->name() + "' (" +
                                              from_unit.get<std::string>() + "): " + to_unit.get<std::string>() + "/" + from_unit.get<std::string>() + " or another length over " +
                                              from_unit.get<std::string>() + ", not '" + unit + "'");
    const Json offset = a.value("offset", Json(0.0));
    if (!offset.is_number()) throw Error(code::invalid_argument, "a placement's offset is a number in '" + to->name() + "''s unit, not " + offset.dump());
    stated.push_back(Json{{"scale", a["scale"]}, {"unit", unit}, {"offset", offset}});
  }
  Json params{{"axes", stated}, {"from_unit", from_unit}, {"to_unit", to_unit}};
  Json row{{"id", id.empty() ? uuid7() : id}, {"name", name}, {"kind", "placement"}, {"layout", "analytic"}, {"method", "placement"}, {"params", params},
           {"params_json", params}, {"from_cell", "0"}, {"to_cell", "0"}, {"from_value_type", "any"}, {"to_value_type", "any"}, {"from_manifold_id", from->id()},
           {"to_manifold_id", to->id()}, {"subject_id", subject_id(holder_of(from, to))}};
  return assemble(std::move(row), std::move(from), std::move(to), {});
}

Json regular_cells(const Manifold& product, const std::vector<std::shared_ptr<Operator>>& placements) {
  const auto by = product.made_by();
  if (!by) throw Error(code::invalid_argument, "'" + product.name() + "' is not made by a product: its cells' edges are its own");
  std::map<std::string, std::shared_ptr<Operator>> placed;   // by the factor it places
  for (const auto& p : placements) {
    if (!p || p->row().value("kind", std::string()) != "placement") throw Error(code::invalid_argument, "regular cells read placements only");
    const std::string of = p->row().value("from_manifold_id", std::string());
    if (std::none_of(by->of.begin(), by->of.end(), [&](const auto& f) { return f->id() == of; }))
      throw Error(code::invalid_argument, "the placement '" + p->name() + "' places no factor of '" + product.name() + "'");
    placed[of] = p;
  }
  Json edges = Json::array();
  std::string shared;   // the unit the lengths share: "m" when every one is a length
  bool regular = true;
  std::optional<double> first;
  for (const auto& f : by->of) {
    const Json rank = f->property("rank");
    if (rank.is_number_integer() && rank.get<int>() == 0) continue;   // points: no edges
    const Json dims = f->property("dimensions");
    const auto p = placed.find(f->id());
    const Json own_unit = coordinate_unit(*f);
    const std::size_t n = dims.is_array() && !dims.empty() ? dims.size() : 1;
    for (std::size_t a = 0; a < n; ++a) {
      Json length = Json(), unit = Json();
      const Json spacing = dims.is_array() && a < dims.size() ? dims[a].value("spacing", Json()) : Json();
      if (spacing.is_number()) {
        double value = spacing.get<double>();
        std::string in = own_unit.is_string() ? own_unit.get<std::string>() : std::string();
        if (p != placed.end()) {
          const Json axis = p->second->row()["params"]["axes"][a];
          value *= axis["scale"].get<double>();
          const std::string u = axis["unit"].get<std::string>();
          in = u.substr(0, u.find('/'));
        }
        if (const auto m = metres_of(in)) { value *= *m; in = "m"; }
        if (!in.empty()) { length = value; unit = in; }
      }
      if (length.is_null() || (!shared.empty() && unit.get<std::string>() != shared)) {
        regular = false;
      } else {
        shared = unit.get<std::string>();
        const double v = length.get<double>();
        if (!first) first = v;
        else if (std::abs(v - *first) > 1e-9 * std::abs(*first)) regular = false;
      }
      edges.push_back(Json{{"factor", f->id()}, {"axis", a}, {"length", length}, {"unit", unit}});
    }
  }
  return Json{{"edges", edges}, {"regular", regular && first.has_value()}};
}

namespace {
// a manifold's kind as the declarations name their ends: a volume is the voxel grid; points are points or a graph's vertices; a surface a surface or a graph
bool kind_fits(const Manifold& m, const std::string& declared) {
  if (declared == "any") return true;
  const auto k = m.kind();
  if (!k) return declared == "product" && m.made_by().has_value();
  if (*k == declared) return true;
  return declared == "graph" && (*k == "points" || *k == "surface" || *k == "line" || *k == "volume");   // a line and a lattice are grid graphs
}
}  // namespace

std::shared_ptr<Operator> Operator::function(const std::string& form, std::shared_ptr<Manifold> from, std::shared_ptr<Manifold> to, Json params,
                                             std::map<std::string, std::shared_ptr<const ArraySource>> arrays, const std::string& name, const std::string& from_cell,
                                             const std::string& to_cell, const std::string& id) {
  if (!from || !to) throw Error(code::invalid_argument, "an operator is made from its two manifolds");
  const auto* d = nxr::operators::findOperationOfForm(form);
  if (!d) throw Error(code::invalid_argument, "no operation of the library declares the form '" + form + "'");
  const std::string where = "the form '" + form + "' (" + d->id + ") ";
  if (!kind_fits(*from, d->from.manifold)) throw Error(code::invalid_argument, where + "acts from a " + d->from.manifold + ", not '" + from->name() + "' (" + from->kind().value_or("product") + ")");
  if (!kind_fits(*to, d->to.manifold)) throw Error(code::invalid_argument, where + "acts to a " + d->to.manifold + ", not '" + to->name() + "' (" + to->kind().value_or("product") + ")");
  for (const auto& [role, src] : arrays) if (!src) throw Error(code::invalid_argument, where + "has no source for its array '" + role + "'");
  if (!params.is_null() && !params.is_object()) throw Error(code::invalid_argument, where + "takes its numbers as an object");
  Json row{{"id", id.empty() ? uuid7() : id}, {"name", name.empty() ? form : name}, {"kind", "made"}, {"layout", "function"}, {"form", form},
           {"params_json", params.is_object() ? std::move(params) : Json::object()}, {"n_rows", 0}, {"n_cols", 0}, {"from_cell", from_cell}, {"to_cell", to_cell},
           {"from_value_type", "any"}, {"to_value_type", "any"}, {"from_manifold_id", from->id()}, {"to_manifold_id", to->id()}, {"subject_id", subject_id(holder_of(from, to))}};
  return assemble(std::move(row), std::move(from), std::move(to), std::move(arrays));
}

std::string Operator::form() const {
  const std::string layout = row().value("layout", std::string());
  if (layout == "dense") return "dense";
  if (layout == "csr" || layout == "csc") return "sparse";
  if (layout == "function") return row().value("form", std::string());
  return {};
}

namespace {
// A FORM'S LINEARITY FROM ITS PARAMETERS (#374): the declaration's, except the form channel_map (L-O02), whose map y = W x + bias is linear only without a
// bias (with one it is affine) and without the rectifier (max(y, 0) is not linear).
bool linear_of(const nxr::operators::OperationDeclaration& declared, const std::string& form, const Json& params, const std::vector<std::string>& arrays) {
  if (!declared.linear || form != "channel_map") return declared.linear;
  const bool relu = params.is_object() && params.contains("relu") && params["relu"] == Json(true);
  return !relu && std::find(arrays.begin(), arrays.end(), "bias") == arrays.end();
}
}  // namespace

std::shared_ptr<Operator> Operator::assemble(Json row, std::shared_ptr<Manifold> from, std::shared_ptr<Manifold> to,
                                             std::map<std::string, std::shared_ptr<const ArraySource>> sources) {
  auto op = std::make_shared<Operator>(std::move(row), holder_of(from, to));
  const std::string layout = op->row().value("layout", std::string());
  const auto in = in_memory(from), out = in_memory(to);
  if (in && out && layout != "analytic") {
    const std::string form = op->form();
    const auto* declared = layout == "function" ? nxr::operators::findOperationOfForm(form) : nullptr;
    const auto end = [](const std::string& key) -> std::pair<std::int64_t, bool> {
      const auto parts = io::parse_cell(key);
      if (parts.size() != 1) return {-1, false};
      return {parts[0].rank, parts[0].dual};
    };
    const auto [in_degree, in_dual] = end(op->row().value("from_cell", std::string("0")));
    const auto [out_degree, out_dual] = end(op->row().value("to_cell", std::string("0")));
    std::vector<MadeArray> arrays;
    const auto data = sources.find("data");
    for (const auto& [part, src] : sources) {
      if (!src) continue;
      MadeArray a = made_array(part, *src);
      if ((layout == "csr" || layout == "csc") && (part == "data" || part == "indices" || part == "indptr")) {
        a.layout = layout;
        if (data != sources.end() && data->second && !data->second->shape().empty()) a.nnz = data->second->shape()[0];
      }
      arrays.push_back(std::move(a));
    }
    std::vector<std::string> array_roles;
    for (const auto& [part, src] : sources) if (src) array_roles.push_back(part);
    keep_operator(op->id(), form, declared ? declared->id : std::string(), declared ? (linear_of(*declared, form, op->row().value("params_json", Json()), array_roles) ? "linear" : "general") : "linear", *in, in_degree, in_dual,
                  "", *out, out_degree, out_dual, "", arrays, op->row().value("params_json", Json()));
  }
  op->from_ = std::move(from);
  op->to_ = std::move(to);
  op->sources_ = std::move(sources);
  op->stored_ = false;
  return op;
}

std::optional<Json> Operator::own_property(const std::string& name) const {
  if (name == "placement") {   // a placement's {axes: [{scale, unit, offset}], from_unit, to_unit}; null for any other operator
    if (row().value("kind", std::string()) != "placement") return Json();
    const Json p = row().value("params", Json());
    return p.is_object() ? p : row().value("params_json", Json());
  }
  if (name == "form" || name == "library" || name == "linear") {   // its form's declaration's, never typed on the row
    const std::string f = form();
    const auto* d = f.empty() ? nullptr : nxr::operators::findOperationOfForm(f);
    if (!d) return Json();
    if (name == "linear") {
      const Json params = row().contains("params_json") ? row()["params_json"] : row().value("params", Json());
      return Json(linear_of(*d, f, params, array_names()));
    }
    return name == "form" ? Json(f) : Json(d->id);
  }
  const bool from = name == "from_cells" || name == "n_from_values";
  if (!from && name != "to_cells" && name != "n_to_values") return std::nullopt;
  const std::string key = row().value(from ? "from_cell" : "to_cell", std::string());
  if (name == "from_cells" || name == "to_cells") return cell_json(key);
  return count_json(relation(from ? "from_manifold" : "to_manifold"), key);
}

Related Operator::relation(const std::string& name) const {
  if (name == "from_manifold" && from_) return from_;
  if (name == "to_manifold" && to_) return to_;
  return Node::relation(name);
}

// ── measurements: fields on a selection's parts ──
std::string measurement_key(const std::string& selection_id, const std::string& measure, const std::string& field_id, const std::string& rows_on_id) {
  return selection_id + "/" + measure + (field_id.empty() ? std::string() : "/" + field_id) + (rows_on_id.empty() ? std::string() : "/" + rows_on_id);
}

std::shared_ptr<Field> Subject::measurements(const std::shared_ptr<Selection>& selection, const std::string& measure, const std::shared_ptr<Field>& field,
                                             const std::shared_ptr<Manifold>& rows_on) const {
  if (!selection || !selection->holder() || selection->holder()->id() != id()) throw Error(code::invalid_argument, "measurements: the selection is not one of " + name() + "'s");
  const std::string k = measurement_key(selection->id(), measure, field ? field->id() : std::string(), rows_on ? rows_on->id() : std::string());
  if (auto held = live(impl_->fields, k)) return held;
  const ObjectStore* o = objects_of(*impl_);
  if (!o) throw Error(code::not_found, name() + ": no object store (convert it first: nxr-neuro migrate store): its measurements are fields there");
  if (o->object(k)) return this->field(k);
  if (!rows_on) {   // the one measure of that field whatever manifold its rows lie on, when there is one
    std::vector<std::string> found;
    const std::string prefix = k + "/";
    for (const auto& r : o->database().all("SELECT id FROM object WHERE id > ? AND id < ? AND class = 'field'", {Value(prefix), Value(prefix + "\xff")}))
      found.push_back(text(r, "id"));
    if (found.size() > 1) throw Error(code::ambiguous, name() + ": '" + selection->name() + "' holds several measurements '" + measure + "' (on several manifolds' rows): name the rows' manifold");
    if (found.size() == 1) return this->field(found.front());
  }
  throw Error(code::not_found, name() + ": '" + selection->name() + "' holds no measurements '" + measure + "'" + (field ? " of " + field->name() : std::string()));
}

// ── adopting made operators and measurements ──
void Subject::adopt(const std::shared_ptr<Operator>& made) const {
  if (!made) throw Error(code::invalid_argument, "adopt: no operator");
  if (made->stored()) throw Error(code::invalid_argument, "adopt: operator " + made->id() + " is stored already");
  if (made->holder() && made->holder()->id() != id()) throw Error(code::invalid_argument, "adopt: operator " + made->name() + " lies in " + made->holder()->name());
  if (auto held = live(impl_->operators, made->id()); held && held != made) throw Error(code::ambiguous, "adopt: another instance of operator " + made->id() + " is held");
  if (impl_->remote) {
    const auto stored = from_description<Operator>(*impl_, made->id(), std::const_pointer_cast<Subject>(shared_from_this()));
    if (!stored) throw Error(code::not_found, "adopt: " + name() + " holds no operator " + made->id() + " (store it first)");
    made->row_ = stored->row();
  } else {
    const auto r = impl_->rec().operators().read(made->id());
    const auto kept = r ? nullptr : from_store<Operator>(*impl_, made->id(), std::const_pointer_cast<Subject>(shared_from_this()));   // one only the store holds
    if (!r && !kept) throw Error(code::not_found, "adopt: " + name() + " holds no operator " + made->id() + " (store it first)");
    made->row_ = r ? r->to_json() : kept->row();
    made->sources_.clear();
  }
  made->subject_ = std::const_pointer_cast<Subject>(shared_from_this());
  made->stored_ = true;
  made->attributes_.reset();
  impl_->operators[made->id()] = made;
}

// ── the stored eigenmodes ──
Eigenmodes::Eigenmodes(std::string stem, std::shared_ptr<Operator> eigenvectors, std::shared_ptr<Manifold> of)
    : stem_(std::move(stem)), eigenvectors_(std::move(eigenvectors)), of_(std::move(of)) {}

namespace {
template <class T>
std::shared_ptr<T> related(const Node& n, const std::string& relation, const std::string& what) {
  const Related r = n.relation(relation);
  const auto* p = std::get_if<std::shared_ptr<T>>(&r);
  if (!p || !*p) throw Error(code::not_found, n.name() + ": its " + what + " is not stored");
  return *p;
}
}  // namespace

std::shared_ptr<Manifold> Eigenmodes::line() const { return related<Manifold>(*eigenvectors_, "from_manifold", "eigenvalue line"); }
std::shared_ptr<Manifold> Eigenmodes::triangulation() const { return related<Manifold>(*eigenvectors_, "to_manifold", "intrinsic triangulation"); }
std::shared_ptr<Manifold> Eigenmodes::surface() const { return related<Manifold>(*triangulation(), "derived_from", "surface it was made from"); }
std::shared_ptr<Field> Eigenmodes::eigenvalues() const { return eigenvectors_->holder()->field(stem_ + "_eigenvalues"); }
std::shared_ptr<Field> Eigenmodes::kinds() const { return eigenvectors_->holder()->field(stem_ + "_kinds"); }

Json Eigenmodes::properties() const {
  const auto tri = triangulation();
  const Json producer = eigenvectors_->property("producer");
  Json parameters = Json::object(), options = Json::object();
  if (producer.is_object()) {
    const Json cached = producer.contains("cache") && producer["cache"].is_object() ? producer["cache"].value("params", Json::object()) : Json::object();
    parameters = cached.is_object() && cached.contains("parameters") ? cached["parameters"] : producer.value("parameters", Json::object());
    if (producer.contains("solve") && producer["solve"].is_object()) options = producer["solve"].value("options", Json::object());
  }
  return Json{{"stem", stem_}, {"modes", eigenvectors_->property("n_cols")}, {"n_vertices", tri->property("n_vertices")}, {"n_edges", tri->property("n_edges")},
              {"n_faces", tri->property("n_faces")}, {"parameters", parameters}, {"options", options},
              {"eigenvectors", eigenvectors_->id()}};
}

double Eigenmodes::largest_eigenvalue() const {
  // the eigensolve's record when it states one (the session's and the pipeline's both do): rows only; else the line's two ends
  const Json producer = eigenvectors_->property("producer");
  const Json range = producer.is_object() ? producer.value("eigenvalue_range", Json()) : Json();
  if (range.is_object() && range.contains("largest") && range["largest"].is_number()) return range["largest"].get<double>();
  const auto mu = line()->array("positions");   // mu ascending: its two ends, two values read
  const auto n = mu->shape()[0];
  const auto ends = [&](std::int64_t k) {
    const auto b = mu->read({k}, {k + 1});
    if (mu->dtype() == "float32") { float f; std::memcpy(&f, b.data(), 4); return static_cast<double>(f); }
    double d;
    std::memcpy(&d, b.data(), 8);
    return d;
  };
  if (n == 0) return 0;
  return std::pow(std::max(std::abs(ends(0)), std::abs(ends(n - 1))), 2);
}

std::shared_ptr<Operator> Eigenmodes::form(const std::string& which, const std::string& kinds, const std::string& normalisation) const {
  if (kinds != "exact" && kinds != "coexact" && kinds != "all" && kinds != "exact_and_constant") throw Error(code::invalid_argument, "the mode kinds: exact, coexact, all or exact_and_constant, not " + kinds);
  if (normalisation != "unit_mass" && normalisation != "as_stored") throw Error(code::invalid_argument, "the normalisation: unit_mass or as_stored, not " + normalisation);
  const auto sf = surface();
  const auto ln = kinds == "all" ? line() : chosen_modes(kinds);   // a subset of kinds: the line of those modes, the operators' true mode end
  const bool synthesis = which == "synthesis";
  const auto& from = synthesis ? ln : sf;
  const auto& to = synthesis ? sf : ln;
  Json row{{"id", uuid7()}, {"name", stem_ + "_" + which}, {"kind", "mode_" + which}, {"layout", "analytic"}, {"method", "modes"},
           {"params", Json{{"kinds", kinds}, {"normalisation", normalisation}, {"eigenvectors", eigenvectors_->id()}}}, {"from_cell", "0"}, {"to_cell", "0"},
           {"from_value_type", "scalar"}, {"to_value_type", "scalar"}, {"from_manifold_id", from->id()}, {"to_manifold_id", to->id()},
           {"subject_id", eigenvectors_->holder()->id()}};
  auto op = Operator::assemble(std::move(row), from, to, {});
  op->modes_ = shared_from_this();
  return op;
}
std::shared_ptr<const void> Eigenmodes::kept(const std::string& key, const std::function<std::shared_ptr<const void>()>& make) const {
  std::lock_guard<std::mutex> hold(kept_lock_);
  auto& v = kept_[key];
  if (!v) v = make();
  return v;
}
// THE MODES OF SOME KINDS as their own line (a subset of the eigenvalue line: exact, coexact, or the constant and the exact), made once per kind set
// and kept, so a synthesis and an analysis of the same kinds meet on one manifold; its count from the kinds labelling (0 exact, 2 coexact)
std::shared_ptr<Manifold> Eigenmodes::chosen_modes(const std::string& kinds) const {
  return std::const_pointer_cast<Manifold>(std::static_pointer_cast<const Manifold>(kept("modes " + kinds, [&]() -> std::shared_ptr<const void> {
    const auto codes = kinds_codes();
    std::int64_t n = kinds == "exact_and_constant" ? 1 : 0;
    for (const auto c : codes) n += (kinds == "coexact" ? c == 2 : c == 0);
    return Manifold::line(n, 1.0, "", 0, stem_ + " modes (" + kinds + ")");
  })));
}
std::vector<std::int64_t> Eigenmodes::kinds_codes() const {
  const auto a = kinds()->array("values");
  const auto bytes = a->read();
  std::vector<std::int64_t> out(static_cast<std::size_t>(a->size()));
  if (a->dtype() == "int64") std::memcpy(out.data(), bytes.data(), bytes.size());
  else for (std::size_t i = 0; i < out.size(); ++i) { std::int32_t v; std::memcpy(&v, bytes.data() + 4 * i, 4); out[i] = v; }
  return out;
}
std::shared_ptr<Operator> Eigenmodes::synthesis(const std::string& kinds, const std::string& normalisation) const { return form("synthesis", kinds, normalisation); }
std::shared_ptr<Operator> Eigenmodes::analysis(const std::string& kinds, const std::string& normalisation) const { return form("analysis", kinds, normalisation); }

std::shared_ptr<Eigenmodes> Manifold::eigenmodes() const {
  if (!stored() || !subject_) throw Error(code::not_found, "'" + name() + "' is not stored: it has no stored eigenmodes");
  auto self = std::const_pointer_cast<Manifold>(shared_from_this());
  auto find = [&](const std::string& stem) -> std::shared_ptr<Operator> {
    try {
      return subject_->operator_(stem + "_eigenvectors");
    } catch (const Error& e) {
      if (e.code() != code::not_found) throw;
      return nullptr;
    }
  };
  for (const std::string stem : {"hodgeDirac__" + name(), "hodgeDirac__" + name() + "_glued"})   // its own solve, or (a cortex of two pieces) its glued surface's
    if (auto op = find(stem)) return std::make_shared<Eigenmodes>(stem, op, self);
  if (auto op = find("hodgeDirac")) {   // the plain stem: the primary surface's, taken when its triangulation is made from this surface
    auto e = std::make_shared<Eigenmodes>("hodgeDirac", op, self);
    if (e->surface()->id() == id()) return e;
  }
  throw Error(code::not_found, subject_->name() + ": no stored eigenmodes of '" + name() + "' (make them with `nxr-neuro run eigensolve --surface " + name() + "`)");
}


// ── descriptions: an object's properties as one JSON, for another copy of a session ──
Json Subject::describe(const Instance& o) {
  Json d{{"class", schema::table_of(o.class_of())}, {"id", o.id()}, {"stored", o.stored()}, {"row", o.row()}};
  if (o.class_of() == Class::subject) {
    const auto ds = static_cast<const Subject&>(o).dataset_instance();
    d["dataset"] = Json{{"row", ds->row()}, {"folder", ds->folder().string()}};
    return d;
  }
  const auto* n = dynamic_cast<const Node*>(&o);
  if (!n) throw Error(code::invalid_argument, std::string("describe: a ") + schema::table_of(o.class_of()) + " is described by its subject");
  Json made = Json::object();
  std::vector<std::string> names = n->array_names();
  if (dynamic_cast<const Field*>(&o) && o.row().value("layout", std::string()) == "factored")   // a factored layout is carried as its parts, never as its dense values
    names.erase(std::remove(names.begin(), names.end(), "values"), names.end());
  if (const auto* m = dynamic_cast<const Manifold*>(&o)) {
    d["own"] = m->own_;
    d["names"] = m->property("names");
    d["units"] = m->property("units");
    if (!m->factors_.empty()) {
      Json f = Json::array();
      for (const auto& x : m->factors_) f.push_back(x->id());
      made["factors"] = f;
    }
  } else if (const auto* sl = dynamic_cast<const Selection*>(&o)) {
    d["factors"] = sl->factors_;
    d["names"] = sl->property("names");
    if (sl->on_) made["manifold"] = sl->on_->id();
    if (names.empty() && sl->stored() && sl->row().value("type", std::string()) == "spans") names = {"values"};   // a stored spans selection's, from its rows
  } else if (const auto* f = dynamic_cast<const Field*>(&o)) {
    if (f->on_) made["manifold"] = f->on_->id();
  } else if (const auto* op = dynamic_cast<const Operator*>(&o)) {
    if (op->from_) made["from"] = op->from_->id();
    if (op->to_) made["to"] = op->to_->id();
  }
  if (!made.empty()) d["made"] = made;
  Json arrays = Json::object();
  for (const auto& name : names) {
    const auto src = n->array(name);
    arrays[name] = Json{{"dtype", src->dtype()}, {"shape", src->shape()}};
  }
  d["arrays"] = arrays;
  Json rows = Json::object();   // its relations to rows with no class (an acquisition, a coordinate system): carried, since a copy has no database to read them from
  if (o.stored() && n->holder())
    for (const auto& r : schema::relations(o.class_of())) {
      const auto id = o.column_text(r.name);
      if (!id) continue;
      const Related rel = n->relation(r.name);
      if (const auto* j = std::get_if<Json>(&rel); j && !j->value("missing", false)) rows[std::string(r.table) + "/" + *id] = *j;
    }
  d["rows"] = rows;
  return d;
}

std::shared_ptr<Instance> Subject::made_from(const Json& d, std::map<std::string, std::shared_ptr<const ArraySource>> arrays,
                                             const std::function<std::shared_ptr<Instance>(const std::string&)>& related) {
  if (d.value("stored", true)) throw Error(code::invalid_argument, "made_from: a stored object is read, not made (" + d.value("id", std::string()) + ")");
  const std::string cls = d.value("class", std::string());
  const Json made = d.value("made", Json::object());
  auto get = [&](const char* key) -> std::shared_ptr<Instance> {
    if (!made.contains(key)) return nullptr;
    auto p = related(made[key].get<std::string>());
    if (!p) throw Error(code::not_found, "made_from: " + cls + " " + d.value("id", std::string()) + " relates to " + made[key].get<std::string>() + ", which this copy does not hold");
    return p;
  };
  auto manifold = [&](const char* key) { return std::dynamic_pointer_cast<Manifold>(get(key)); };
  std::shared_ptr<Node> out;
  if (cls == "manifold") {
    std::vector<std::shared_ptr<Manifold>> factors;
    std::shared_ptr<Subject> holder;
    for (const auto& id : made.value("factors", Json::array())) {
      auto f = std::dynamic_pointer_cast<Manifold>(related(id.get<std::string>()));
      if (!f) throw Error(code::not_found, "made_from: the factor " + id.get<std::string>() + " is not held by this copy");
      if (!holder) holder = f->holder();
      factors.push_back(std::move(f));
    }
    auto m = std::make_shared<Manifold>(d.at("row"), d.value("own", Json::object()), holder);
    m->factors_ = std::move(factors);
    out = m;
  } else if (cls == "field") {
    auto on = manifold("manifold");
    auto f = std::make_shared<Field>(d.at("row"), on ? on->holder() : nullptr);
    f->on_ = std::move(on);
    out = f;
  } else if (cls == "selection") {
    auto on = manifold("manifold");
    auto sl = std::make_shared<Selection>(d.at("row"), d.value("factors", Json::array()), on ? on->holder() : nullptr);
    sl->names_ = d.value("names", Json());
    sl->on_ = std::move(on);
    out = sl;
  } else if (cls == "operator") {
    auto from = manifold("from"), to = manifold("to");
    auto op = std::make_shared<Operator>(d.at("row"), holder_of(from, to));
    op->from_ = std::move(from);
    op->to_ = std::move(to);
    out = op;
  } else {
    throw Error(code::invalid_argument, "made_from: no made " + cls);
  }
  const Json described_arrays = d.value("arrays", Json::object());   // named: items() views it, and a temporary would die before the loop (C++17)
  for (const auto& [name, meta] : described_arrays.items())
    if (!arrays.count(name)) throw Error(code::not_found, "made_from: " + cls + " " + d.value("id", std::string()) + " has its array `" + name + "` missing");
  out->sources_ = std::move(arrays);
  out->stored_ = false;
  return out;
}

std::shared_ptr<Subject> Subject::remote(const Json& d, RemoteArrays arrays) {
  if (d.value("class", std::string()) != "subject" || !d.contains("dataset")) throw Error(code::invalid_argument, "a remote subject is made from a subject's description");
  if (!arrays) throw Error(code::invalid_argument, "a remote subject reads its arrays through its copy: give `arrays`");
  std::shared_ptr<Dataset> ds(new Dataset(d.at("dataset").at("row")));
  ds->impl_->folder = d.at("dataset").value("folder", std::string());
  auto impl = std::make_unique<Impl>();
  impl->dataset = ds;
  impl->remote = true;
  impl->arrays = std::move(arrays);
  std::shared_ptr<Subject> s(new Subject(d.at("row"), std::move(impl)));
  ds->impl_->subjects[s->id()] = s;
  return s;
}

bool Subject::remote() const { return impl_->remote; }

void Subject::give(const Json& d) const {
  if (!impl_->remote) throw Error(code::invalid_argument, "give: " + name() + " reads its own database; descriptions are given to a remote subject");
  const std::string id = d.at("id").get<std::string>();
  const Json rows = d.value("rows", Json::object());   // named: items() views it, and a temporary would die before the loop (C++17)
  for (const auto& [key, row] : rows.items()) impl_->rows[key] = row;
  impl_->described[id] = d;
}

}  // namespace nxr::io::classes
