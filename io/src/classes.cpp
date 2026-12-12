// nxr-io — the classes, step 1 (nxr/io/classes/classes.h): instances over the rows the record API reads, read-only.
#include "nxr/io/classes/classes.h"

#include <cmath>
#include <cstring>
#include <map>

#include <mutex>

#include "nxr/io/array_reader.h"
#include "nxr/io/catalogue.h"
#include "nxr/io/small_file_store.h"
#include "nxr/io/types.h"
#include "nxr/io/database.h"
#include "nxr/io/errors.h"
#include "nxr/io/records/records.h"
#include "nxr/io/subject_package.h"
#include "nxr/io/uuid.h"
#include "nxr/io/writer.h"

namespace nxr::io::classes {

namespace fs = std::filesystem;
using records::Records;

namespace {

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
                                                    "dimensions"};
  static const std::vector<std::string> none;
  return c == Class::manifold ? manifold : none;
}

Json Instance::property(const std::string& name) const {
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
  mutable std::map<std::string, std::weak_ptr<Subject>> subjects;   // by id
};

struct Subject::Impl {
  std::shared_ptr<const void> keep;             // what holds the database open: the package, or the one database
  const Database* db = nullptr;
  const Store* store = nullptr;                 // a package's keys (its rows' paths); null: a one-database dataset's (below)
  std::string prefix;                           // a one-database dataset's: `<dataset.path>/<subject.path>/` before a row's path
  mutable std::once_flag opened;
  mutable std::shared_ptr<const Store> datastore;   // a one-database dataset's store, opened read-only on the first array read
  std::shared_ptr<Dataset> dataset;
  mutable std::map<std::string, std::weak_ptr<Manifold>> manifolds;
  mutable std::map<std::string, std::weak_ptr<Field>> fields;
  mutable std::map<std::string, std::weak_ptr<Selection>> selections;
  mutable std::map<std::string, std::weak_ptr<Operator>> operators;
  Records rec() const { return Records::of(*db); }
};

Dataset::Dataset(Json row) : Instance(Class::dataset, std::move(row)), impl_(std::make_unique<Impl>()) {}
Dataset::~Dataset() = default;

std::shared_ptr<Dataset> Dataset::open(const fs::path& folder) {
  std::shared_ptr<Dataset> d;
  if (is_catalogue_dataset(folder)) {
    Catalogue cat = Catalogue::open(folder);
    d.reset(new Dataset(row_json(cat.dataset_row())));
    d->impl_->catalogue.emplace(std::move(cat));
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

std::shared_ptr<Subject> Dataset::subject(const std::string& name_or_id) const {
  Impl& i = *impl_;
  if (auto s = live(i.subjects, name_or_id)) return s;
  auto self = std::const_pointer_cast<Dataset>(shared_from_this());
  auto made = std::make_unique<Subject::Impl>();
  made->dataset = self;
  Json row;
  if (i.catalogue) {
    const auto entry = i.catalogue->find(name_or_id);
    if (!entry || entry->status == "replaced") throw Error(code::not_found, folder().string() + ": no subject `" + name_or_id + "`");
    if (auto s = live(i.subjects, entry->subject_id)) return s;
    auto package = std::make_shared<SubjectPackage>(SubjectPackage::open(i.catalogue->package_path(*entry)));
    row = row_json(package->subject_row());
    made->db = &package->db();
    made->store = &package->store();
    made->keep = std::move(package);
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

std::vector<std::shared_ptr<Subject>> Dataset::subjects() const {
  std::vector<std::shared_ptr<Subject>> out;
  if (impl_->catalogue) {
    for (const auto& e : impl_->catalogue->entries())
      if (e.status == "registered" || e.status == "stale") out.push_back(subject(e.subject_id));
  } else {
    for (const Row& r : impl_->one->all("SELECT id FROM subject WHERE status = 'complete' ORDER BY name, id")) out.push_back(subject(text(r, "id")));
  }
  return out;
}

Related Dataset::relation(const std::string& name) const {
  const auto id = column_text(name);   // the datastore: a row with no class
  if (!id) return std::monostate{};
  const Database& db = impl_->catalogue ? impl_->catalogue->db() : *impl_->one;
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

// an array of a stored object: its key in the subject's store, opened on the first use (nothing read before), read by region through io's reader
class StoreSource final : public ArraySource {
 public:
  StoreSource(std::shared_ptr<Subject> subject, std::string key) : subject_(std::move(subject)), key_(std::move(key)) {}
  std::vector<std::int64_t> shape() const override { return reader().shape(); }
  std::string dtype() const override { return dtype_to_string(reader().dtype()); }
  std::vector<std::uint8_t> read(const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) const override { return reader().read(start, stop); }
  bool in_memory() const override { return false; }

 private:
  const ArrayReader& reader() const {
    std::call_once(opened_, [&] {
      Subject::Impl& i = subject_->impl();
      if (i.store) { reader_ = std::make_unique<ArrayReader>(ArrayReader::open(*i.store, key_)); return; }
      std::call_once(i.opened, [&] {   // a one-database dataset: its datastore, read-only
        const fs::path folder = subject_->dataset_instance()->folder();
        const std::string dpath = subject_->dataset_instance()->row().value("path", std::string());
        fs::path root = folder;
        for (auto it = fs::path(dpath).begin(); it != fs::path(dpath).end(); ++it) root = root.parent_path();
        i.datastore = std::make_shared<const DatastoreStore>(root, SmallFileOptions{kSmallFileThreshold, true});
      });
      reader_ = std::make_unique<ArrayReader>(ArrayReader::open(*i.datastore, i.prefix + key_));
    });
    return *reader_;
  }
  std::shared_ptr<Subject> subject_;
  std::string key_;
  mutable std::once_flag opened_;
  mutable std::unique_ptr<ArrayReader> reader_;
};

}  // namespace

std::shared_ptr<const ArraySource> memory_source(std::shared_ptr<const void> owner, const void* data, std::string dtype, std::vector<std::int64_t> shape) {
  (void)dtype_from_string(dtype);   // refused: a dtype the store does not name
  return std::make_shared<const MemorySource>(std::move(owner), data, std::move(dtype), std::move(shape));
}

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
  const std::string key = stored() && subject_ ? array_key(name) : std::string();
  if (key.empty()) throw Error(code::not_found, "'" + this->name() + "' has no array `" + name + "`");
  return sources_[name] = std::make_shared<const StoreSource>(subject_, key);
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
std::string Field::array_key(const std::string& name) const {
  return name == "values" && row().value("layout", std::string()) == "dense" && row().contains("path") && row()["path"].is_string() ? row()["path"].get<std::string>() : std::string();
}
std::vector<std::string> Field::stored_array_names() const { return array_key("values").empty() ? std::vector<std::string>{} : std::vector<std::string>{"values"}; }
std::string Selection::array_key(const std::string& name) const {
  return name == "values" && row().contains("array_path") && row()["array_path"].is_string() ? row()["array_path"].get<std::string>() : std::string();
}
std::vector<std::string> Selection::stored_array_names() const { return array_key("values").empty() ? std::vector<std::string>{} : std::vector<std::string>{"values"}; }

// ── Subject ─────────────────────────────────────────────────────────────────────────────────────────────────────────

Subject::Subject(Json row, std::unique_ptr<Impl> impl) : Instance(Class::subject, std::move(row)), impl_(std::move(impl)) {}
Subject::~Subject() = default;

std::shared_ptr<Dataset> Subject::dataset_instance() const { return impl_->dataset; }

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
  own["kind"] = m->row.type == "product" ? Json() : Json(m->row.type);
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
  own["bounding_box"] = extent.is_object() ? extent.value("bounding_box", Json()) : Json();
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
template <class T>
std::shared_ptr<T> instance(const Subject& subject, Subject::Impl& i, std::map<std::string, std::weak_ptr<T>>& map, const std::string& id) {
  if (auto p = live(map, id)) return p;
  auto p = make<T>(i.rec(), id, std::const_pointer_cast<Subject>(subject.shared_from_this()));
  if (p) map[id] = p;
  return p;
}

namespace {

template <class T, class Repo, class Where>
std::shared_ptr<T> by_name_or_id(const Subject& s, Subject::Impl& i, std::map<std::string, std::weak_ptr<T>>& map, const Repo& repo, const std::string& key) {
  if (auto p = instance<T>(s, i, map, key)) return p;
  Where w;
  w.subject_id = s.id();
  w.name = key;
  const auto row = repo.find(w);
  if (!row) throw Error(code::not_found, s.name() + ": no " + Kind<T>::table + " `" + key + "`");
  return instance<T>(s, i, map, row->id);
}

template <class T, class Repo, class Where>
std::vector<std::shared_ptr<T>> all_of(const Subject& s, Subject::Impl& i, std::map<std::string, std::weak_ptr<T>>& map, const Repo& repo) {
  Where w;
  w.subject_id = s.id();
  std::vector<std::shared_ptr<T>> out;
  for (const auto& r : repo.list(w)) out.push_back(instance<T>(s, i, map, r.id));
  return out;
}

}  // namespace

std::shared_ptr<Manifold> Subject::manifold(const std::string& k) const {
  const Records rec = impl_->rec();
  return by_name_or_id<Manifold, records::Manifolds, records::ManifoldWhere>(*this, *impl_, impl_->manifolds, rec.manifolds(), k);
}
std::shared_ptr<Field> Subject::field(const std::string& k) const {
  const Records rec = impl_->rec();
  return by_name_or_id<Field, records::Fields, records::FieldWhere>(*this, *impl_, impl_->fields, rec.fields(), k);
}
std::shared_ptr<Selection> Subject::selection(const std::string& k) const {
  const Records rec = impl_->rec();
  return by_name_or_id<Selection, records::Selections, records::SelectionWhere>(*this, *impl_, impl_->selections, rec.selections(), k);
}
std::shared_ptr<Operator> Subject::operator_(const std::string& k) const {
  const Records rec = impl_->rec();
  return by_name_or_id<Operator, records::Operators, records::OperatorWhere>(*this, *impl_, impl_->operators, rec.operators(), k);
}
std::vector<std::shared_ptr<Manifold>> Subject::manifolds() const {
  const Records rec = impl_->rec();
  return all_of<Manifold, records::Manifolds, records::ManifoldWhere>(*this, *impl_, impl_->manifolds, rec.manifolds());
}
std::vector<std::shared_ptr<Field>> Subject::fields() const {
  const Records rec = impl_->rec();
  return all_of<Field, records::Fields, records::FieldWhere>(*this, *impl_, impl_->fields, rec.fields());
}
std::vector<std::shared_ptr<Selection>> Subject::selections() const {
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
  if (!made || made->holder().get() != this) throw Error(code::invalid_argument, "adopt: the selection is not one of " + name() + "'s");
  if (made->stored()) throw Error(code::invalid_argument, "adopt: selection " + made->id() + " is stored already");
  if (auto held = live(impl_->selections, made->id()); held && held != made) throw Error(code::ambiguous, "adopt: another instance of selection " + made->id() + " is held");
  const auto stored = detail::make_selection(impl_->rec(), made->id(), std::const_pointer_cast<Subject>(shared_from_this()));
  if (!stored) throw Error(code::not_found, "adopt: " + name() + " holds no selection " + made->id() + " (store it first)");
  made->row_ = stored->row();
  made->factors_ = stored->factors_;
  made->stored_ = true;
  impl_->selections[made->id()] = made;
}

void Subject::adopt(const std::shared_ptr<Manifold>& made) const {
  if (!made) throw Error(code::invalid_argument, "adopt: no manifold");
  if (made->stored()) throw Error(code::invalid_argument, "adopt: manifold " + made->id() + " is stored already");
  if (made->holder() && made->holder().get() != this) throw Error(code::invalid_argument, "adopt: manifold " + made->name() + " lies in " + made->holder()->name());
  if (auto held = live(impl_->manifolds, made->id()); held && held != made) throw Error(code::ambiguous, "adopt: another instance of manifold " + made->id() + " is held");
  const auto stored = detail::make_manifold(impl_->rec(), made->id(), std::const_pointer_cast<Subject>(shared_from_this()));
  if (!stored) throw Error(code::not_found, "adopt: " + name() + " holds no manifold " + made->id() + " (store it first)");
  made->row_ = stored->row();
  made->own_ = stored->own_;
  made->subject_ = std::const_pointer_cast<Subject>(shared_from_this());
  made->stored_ = true;
  made->sources_.clear();   // its arrays are read from the store from now on
  impl_->manifolds[made->id()] = made;
}

void Subject::adopt(const std::shared_ptr<Field>& made) const {
  if (!made) throw Error(code::invalid_argument, "adopt: no field");
  if (made->stored()) throw Error(code::invalid_argument, "adopt: field " + made->id() + " is stored already");
  if (made->holder() && made->holder().get() != this) throw Error(code::invalid_argument, "adopt: field " + made->name() + " lies in " + made->holder()->name());
  if (auto held = live(impl_->fields, made->id()); held && held != made) throw Error(code::ambiguous, "adopt: another instance of field " + made->id() + " is held");
  const auto r = impl_->rec().fields().read(made->id());
  if (!r) throw Error(code::not_found, "adopt: " + name() + " holds no field " + made->id() + " (store it first)");
  made->row_ = r->to_json();
  made->subject_ = std::const_pointer_cast<Subject>(shared_from_this());
  made->stored_ = true;
  made->sources_.clear();
  impl_->fields[made->id()] = made;
}

std::vector<std::shared_ptr<Operator>> Subject::operators() const {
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
  return r ? Related(row_json(*r)) : Related(missing(table, id));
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
  return Node::relation(name);
}

// ── Manifold, Selection ─────────────────────────────────────────────────────────────────────────────────────────────

std::optional<std::string> Manifold::kind() const {
  const Json& k = own_["kind"];
  return k.is_string() ? std::optional<std::string>(k.get<std::string>()) : std::nullopt;
}

std::optional<Json> Manifold::own_property(const std::string& name) const {
  if (name == "factors_" || name == "arrays_" || !own_.contains(name)) return std::nullopt;
  return own_[name];
}

std::optional<MadeBy<Manifold>> Manifold::made_by() const {
  if (own_["form"] != "product") return std::nullopt;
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

std::optional<std::int64_t> Manifold::cells(int rank) const {
  static const char* columns[] = {"n_vertices", "n_edges", "n_faces", "n_volumes"};
  if (rank < 0 || rank > 3) throw Error(code::invalid_argument, "a cell's rank is 0, 1, 2 or 3 (got " + std::to_string(rank) + ")");
  const Json& v = row()[columns[rank]];
  return v.is_number_integer() ? std::optional<std::int64_t>(v.get<std::int64_t>()) : std::nullopt;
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
}  // namespace

std::shared_ptr<Manifold> Manifold::line(std::int64_t count, double spacing, const std::string& unit, double origin, const std::string& name, const std::string& dimension) {
  if (count < 1) throw Error(code::invalid_argument, "a line has at least one point (count " + std::to_string(count) + ")");
  if (!(spacing > 0) || !std::isfinite(spacing)) throw Error(code::invalid_argument, "a line's spacing is a positive number");
  if (!std::isfinite(origin)) throw Error(code::invalid_argument, "a line's origin is a finite number");
  const double n = static_cast<double>(count);
  Json row{{"id", uuid7()}, {"name", name}, {"type", "line"}, {"n_vertices", count}, {"n_edges", count - 1}, {"is_primary", 0}};
  Json own{{"kind", "line"}, {"topology_kind", "lattice"}, {"rank", 1}, {"n_components", 1}, {"closed", false}, {"orientable", no_value()}, {"winding", no_value()},
           {"form", "closed_form"}, {"coordinate_system", no_value()}, {"origin", origin}, {"spacing", spacing}, {"unit", unit}, {"measure", n * spacing},
           {"bounding_box", Json{{"min", Json::array({origin})}, {"max", Json::array({origin + (n - 1) * spacing})}}},
           {"dimensions", Json::array({Json{{"name", dimension}, {"n", count}, {"spacing", spacing}, {"origin", origin}, {"unit", unit}}})}, {"factors_", Json::array()}};
  auto m = std::make_shared<Manifold>(std::move(row), std::move(own), nullptr);
  m->stored_ = false;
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

std::shared_ptr<Manifold> Manifold::surface(std::shared_ptr<const ArraySource> positions, std::shared_ptr<const ArraySource> faces, const std::string& name) {
  if (!positions || !faces) throw Error(code::invalid_argument, "a surface is made from its positions and faces");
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
  Json row{{"id", uuid7()}, {"name", name}, {"type", "surface"}, {"n_vertices", nv}, {"n_faces", nf}, {"is_primary", 0}};
  Json own{{"kind", "surface"}, {"topology_kind", "simplicial"}, {"rank", 2}, {"n_components", 1}, {"closed", no_value()}, {"orientable", no_value()},
           {"winding", no_value()}, {"form", "stored"}, {"coordinate_system", no_value()}, {"origin", no_value()}, {"spacing", no_value()}, {"unit", no_value()},
           {"measure", extent.value("measure", Json())}, {"bounding_box", extent.value("bounding_box", Json())}, {"dimensions", no_value()}, {"factors_", Json::array()}};
  auto m = std::make_shared<Manifold>(std::move(row), std::move(own), nullptr);
  m->sources_["positions"] = std::move(positions);
  m->sources_["faces"] = std::move(faces);
  m->stored_ = false;
  return m;
}

std::shared_ptr<Field> Field::made(std::shared_ptr<Manifold> on, std::shared_ptr<const ArraySource> values, const std::string& name, const std::string& value_type,
                                   const std::string& unit) {
  if (!on) throw Error(code::invalid_argument, "a field lies on a manifold");
  if (!values) throw Error(code::invalid_argument, "a field is made from its values");
  const auto shape = values->shape();
  if (shape.empty()) throw Error(code::invalid_argument, "a field's values are [n] or [n x components ...]");
  std::int64_t components = 1;
  for (std::size_t k = 1; k < shape.size(); ++k) components *= shape[k];
  const Json n = on->row().value("n_vertices", Json());
  if (n.is_number_integer() && shape[0] != n.get<std::int64_t>())
    throw Error(code::invalid_argument, "'" + on->name() + "' has " + std::to_string(n.get<std::int64_t>()) + " points; the values have " + std::to_string(shape[0]));
  Json row{{"id", uuid7()}, {"name", name}, {"kind", "made"}, {"cell", "0"}, {"value_type", value_type}, {"n_components", components}, {"unit", unit.empty() ? Json() : Json(unit)},
           {"data_type", values->dtype()}, {"layout", "dense"}, {"manifold_id", on->id()}, {"subject_id", on->holder() ? Json(on->holder()->id()) : Json()}};
  auto f = std::make_shared<Field>(std::move(row), on->holder());
  f->on_ = std::move(on);
  f->sources_["values"] = std::move(values);
  f->stored_ = false;
  return f;
}

// ── the operations ──────────────────────────────────────────────────────────────────────────────────────────────────

namespace {

template <class T>
std::shared_ptr<Subject> one_subject(const std::vector<std::shared_ptr<T>>& factors, const char* what) {
  if (factors.size() < 2) throw Error(code::invalid_argument, std::string("a product takes two or more ") + what + "s");
  for (const auto& f : factors)
    if (!f) throw Error(code::invalid_argument, std::string("a factor of a product is no ") + what);
  for (const auto& f : factors)
    if (f->holder() != factors[0]->holder())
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
    if (s && f->holder() != s)
      throw Error(code::invalid_argument, "the factors of a product lie in one subject: " + f->name() + " is in " + f->holder()->name() + ", another factor in " + s->name());
    s = f->holder();
  }
  if (all_stored) {   // the stored product of stored factors, when there is one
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
  Json row{{"id", uuid7()}, {"name", names(factors)}, {"type", "product"}, {"n_vertices", n >= 0 ? Json(n) : Json()}, {"is_primary", 0}};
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

}  // namespace nxr::io::classes
