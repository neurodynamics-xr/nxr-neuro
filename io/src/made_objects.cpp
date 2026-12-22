// Made objects are rows too (nxr/io/classes/made_objects.h): the makers write a made object's rows into the process's memory store.
#include "nxr/io/classes/made_objects.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <functional>
#include <set>
#include <map>
#include <tuple>

#include "nxr/io/coordinate_axes.h"
#include "nxr/io/errors.h"
#include "nxr/io/hash.h"
#include "nxr/io/identity.h"
#include "nxr/io/store/orm.h"
#include "nxr/io/database.h"

namespace nxr::io::classes {

namespace {
constexpr const char* kMade = "made in memory";

ImportSource made_source(const std::string& id, const std::string& path = "") {
  ImportSource s{path.empty() ? "memory:" + id : path, 0, 0, kMade, ""};
  s.row_id = id;
  return s;
}
// the source of an object made in memory with no id of its own (a made manifold's positions): identified by the hash of its source
ImportSource part_source(const std::string& path) { return ImportSource{path, 0, 0, kMade, ""}; }

Json array_row(const std::string& id, const MadeArray& a) {
  Json row{{"part", a.part}, {"layout", a.layout}, {"dtype", a.dtype}, {"shape", a.shape}, {"path", "memory:" + id + "/" + a.part}};
  if (a.nnz >= 0) row["nnz"] = a.nnz;
  return row;
}
// keep under the lock; an object kept before is left as it is
void keep(const ObjectRecord& r) {
  std::lock_guard<std::mutex> l(memory_lock());
  memory_store().keep(r);
}
const std::string& library_object(const std::string& library_id) {
  static std::mutex m;
  static std::map<std::string, std::string> ids;
  std::lock_guard<std::mutex> l(m);
  auto it = ids.find(library_id);
  if (it == ids.end()) it = ids.emplace(library_id, library_operator(library_id).id()).first;
  return it->second;
}
// a manifold's positions: a torsor field on its vertices, stored values (`values`) or a regular grid's (made by L-M23 from origin and spacing)
void keep_positions(const std::string& manifold_id, std::int64_t n, const std::optional<MadeArray>& values, const Json& coordinate_system, const Json& grid) {
  ObjectRecord pos;
  pos.cls = "field";
  pos.type = Json{{"value_structure", "torsor"}, {"number_system", "real"}};
  if (values) {
    pos.source = part_source("memory:" + manifold_id + "/positions");
    pos.type["n_components"] = values->shape.size() == 2 ? values->shape[1] : 1;
    pos.arrays = {array_row(manifold_id, MadeArray{"values", values->dtype, values->shape})};
  } else {
    pos.derivation = Derivation{library_object("L-M23"), {{"on", {manifold_id}}}, grid, kMade};
    pos.output = "positions";
    pos.arrays = {Json{{"part", "values"}, {"layout", "analytic"}, {"shape", {n}}}};
  }
  if (const auto frame = keep_frame(coordinate_system)) pos.type["coordinate_system"] = *frame;
  const Json unit = coordinate_system.is_object() ? coordinate_system.value("unit", Json()) : Json();
  if (unit.is_string()) pos.type["unit"] = unit;
  else if (grid.is_object() && grid.contains("unit")) pos.type["unit"] = grid["unit"];
  pos.factors = {Json{{"position", 0}, {"manifold_id", manifold_id}, {"degree", 0}}};
  keep(pos);
}
void keep_manifold(const std::string& id, const Json& counts, std::vector<Json> arrays = {}, const Json& grid = Json(), std::vector<std::int64_t> betti = {}) {
  ObjectRecord m;
  m.betti = std::move(betti);
  m.cls = "manifold";
  m.source = made_source(id);
  m.type = counts;
  m.arrays = std::move(arrays);
  m.grid = grid;
  keep(m);
}
}  // namespace

ObjectStore& memory_store() {
  static ObjectStore store = ObjectStore::memory();
  return store;
}
std::mutex& memory_lock() {
  static std::mutex m;
  return m;
}

void coefficients_into(Json& type, const std::string& vt, std::int64_t n_components, const std::string& dtype) {
  static const std::map<std::string, std::tuple<const char*, const char*, int>> table{
      {"scalar", {"ordered_vector_space", "real", 1}}, {"integer", {"ordered_group", "integer", 1}}, {"complex", {"vector_space", "complex", 1}},
      {"vector2", {"vector_space", "real", 2}},       {"vector3", {"vector_space", "real", 3}},     {"quaternion", {"group", "real", 4}},
      {"matrix3", {"vector_space", "real", 9}},       {"hermitian3", {"vector_space", "complex", 9}},
      {"features", {"vector_space", "real", 1}}};   // features: its channels are its n_components (above three), no element shape of its own
  const auto it = table.find(vt);
  if (it == table.end()) throw Error(code::invalid_argument, "the value type '" + vt + "' has no place in the store");
  type["value_structure"] = std::get<0>(it->second);
  type["number_system"] = std::get<1>(it->second);
  type["n_components"] = std::max<std::int64_t>(n_components, std::get<2>(it->second));
  if (dtype.rfind("complex", 0) == 0) {
    type["number_system"] = "complex";
    if (type["value_structure"] == "ordered_vector_space") type["value_structure"] = "vector_space";
  }
}

std::optional<std::string> keep_frame(const Json& cs) {
  if (!cs.is_object() || !cs.value("name", Json()).is_string()) return std::nullopt;
  ObjectRecord f;
  f.cls = "manifold";
  // one frame a name, as the converter names a frame's source; axes that are not the known ones of that name are part of it (` axes RAS`), so two frames of one name differ
  std::string path = "coordinate system " + cs["name"].get<std::string>();
  if (cs.contains("axes") && cs["axes"].is_string()) {
    std::string lower = cs["name"].get<std::string>();
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (known_axes(lower) != std::optional<std::string>(cs["axes"].get<std::string>())) path += " axes " + cs["axes"].get<std::string>();
  }
  f.source = part_source(path);
  f.type = Json{{"n0", cs.contains("axes") && cs["axes"].is_array() ? static_cast<std::int64_t>(cs["axes"].size()) : std::int64_t(3)}};
  keep(f);
  return f.id();
}

void keep_line(const std::string& id, std::int64_t count, double spacing, const std::string& unit, double origin, const std::string& dimension) {
  // a line is a path: one piece and no cycle, nothing to compute (an empty one has no piece)
  keep_manifold(id, Json{{"n0", count}, {"n1", std::max<std::int64_t>(count - 1, 0)}}, {}, Json(), {count > 0 ? 1 : 0, 0});
  keep_positions(id, count, std::nullopt, Json(),
                 Json{{"type", "regular grid"}, {"origin", origin}, {"spacing", spacing}, {"unit", unit}, {"dimension", dimension}});
}

void keep_surface(const std::string& id, std::int64_t nv, std::int64_t ne, std::int64_t nf, const MadeArray& positions, const MadeArray& faces,
                  const std::optional<MadeArray>& edges, const Json& coordinate_system, const Json& extent, const std::optional<MadeArray>& grid_codes,
                  const Json& grid_record) {
  std::vector<Json> arrays{array_row(id, MadeArray{"cells_2", faces.dtype, faces.shape})};
  if (edges) arrays.push_back(array_row(id, MadeArray{"cells_1", edges->dtype, edges->shape}));
  // its grid: the extent (measure, bounding box) and, when a tree was given, its record and finest codes
  Json parameters = extent.is_object() ? extent : Json::object();
  std::int64_t depth = 0;
  if (grid_codes) {
    arrays.push_back(array_row(id, MadeArray{"grid_codes", grid_codes->dtype, grid_codes->shape}));
    for (auto it = grid_record.begin(); it != grid_record.end(); ++it) parameters[it.key()] = it.value();
    depth = grid_record.value("depth", std::int64_t(0));
  }
  keep_manifold(id, Json{{"n0", nv}, {"n1", ne >= 0 ? Json(ne) : Json()}, {"n2", nf}}, std::move(arrays), Json{{"kind", "dyadic"}, {"depth", depth}, {"parameters", parameters.dump()}});
  keep_positions(id, nv, positions, coordinate_system, Json());
}

void keep_points(const std::string& id, const MadeArray& positions, const Json& coordinate_system) {
  keep_manifold(id, Json{{"n0", positions.shape.at(0)}}, {}, Json(), {positions.shape.at(0)});   // isolated points: a piece each
  keep_positions(id, positions.shape.at(0), positions, coordinate_system, Json());
}

void keep_graph(const std::string& id, std::int64_t n_vertices, const MadeArray& positions, const MadeArray& edges, const Json& coordinate_system) {
  keep_manifold(id, Json{{"n0", n_vertices}, {"n1", edges.shape.at(0)}}, {array_row(id, MadeArray{"cells_1", edges.dtype, edges.shape})});
  keep_positions(id, n_vertices, positions, coordinate_system, Json());
}

void keep_tetrahedral(const std::string& id, const std::array<std::int64_t, 4>& counts, const MadeArray& positions, const MadeArray& tetrahedra, const Json& coordinate_system) {
  // its cells: the tetrahedra (cells_3) stored, the edges and faces found from them (their counts here); no grid (a volume mesh has no dyadic tree yet)
  keep_manifold(id, Json{{"n0", counts[0]}, {"n1", counts[1]}, {"n2", counts[2]}, {"n3", counts[3]}}, {array_row(id, MadeArray{"cells_3", tetrahedra.dtype, tetrahedra.shape})});
  keep_positions(id, counts[0], positions, coordinate_system, Json());
}

void keep_volume(const std::string& id, const std::vector<std::int64_t>& shape, const std::vector<double>& voxel_to_mm, const std::vector<std::string>& axes,
                 const Json& coordinate_system) {
  // a volume is the product of its three axis lines (each in mm along its axis), placed in space by its voxel-to-mm transform
  std::vector<std::string> lines;
  for (std::size_t d = 0; d < 3; ++d) {
    const double spacing = std::sqrt(voxel_to_mm[d] * voxel_to_mm[d] + voxel_to_mm[4 + d] * voxel_to_mm[4 + d] + voxel_to_mm[8 + d] * voxel_to_mm[8 + d]);
    const std::string axis = id + "#" + axes[d];
    keep_line(axis, shape[d], spacing, "mm", 0, axes[d]);
    lines.push_back(axis);
  }
  ObjectRecord m;
  m.cls = "manifold";
  m.source = made_source(id);
  const std::int64_t a = shape[0], b = shape[1], c = shape[2];   // the lattice's cells: voxels, their edges, faces and cubes
  m.type = Json{{"n0", a * b * c}, {"n1", (a - 1) * b * c + a * (b - 1) * c + a * b * (c - 1)},
                {"n2", (a - 1) * (b - 1) * c + (a - 1) * b * (c - 1) + a * (b - 1) * (c - 1)}, {"n3", (a - 1) * (b - 1) * (c - 1)}};
  m.betti = {a * b * c > 0 ? 1 : 0, 0, 0, 0};   // a lattice of paths: one piece, no cycle, no cavity, nothing to compute
  keep(m);
  ObjectRecord placed;   // its placement: the axes and the transform, a derivation of the product (L-S04) of its lines
  placed.cls = "field";
  placed.derivation = Derivation{library_object("L-S04"), {{"factors", lines}, {"volume", {id}}},
                                 Json{{"axes", axes}, {"voxel_to_mm", voxel_to_mm}, {"coordinate_system", coordinate_system}}, kMade};
  placed.output = "placement";
  placed.type = Json{{"value_structure", "torsor"}, {"number_system", "real"}, {"unit", "mm"}};
  if (const auto frame = keep_frame(coordinate_system)) placed.type["coordinate_system"] = *frame;
  placed.factors = {Json{{"position", 0}, {"manifold_id", id}, {"degree", 0}}};
  placed.arrays = {Json{{"part", "values"}, {"layout", "analytic"}, {"shape", {m.type["n0"]}}}};
  keep(placed);
}

void keep_homology(const std::string& manifold_id, const std::vector<std::int64_t>& betti) {
  std::lock_guard<std::mutex> l(memory_lock());
  memory_store().keep_homology(manifold_id, betti);
}

std::string product_id(const std::vector<std::string>& factor_ids) {
  ObjectRecord m;
  m.derivation = Derivation{library_object("L-S04"), {{"factors", factor_ids}}, Json{{"made", "product"}}, kMade};
  m.output = "product";
  return m.id();
}

std::string keep_product(const std::vector<std::string>& factor_ids) {
  ObjectRecord m;
  m.cls = "manifold";
  m.derivation = Derivation{library_object("L-S04"), {{"factors", factor_ids}}, Json{{"made", "product"}}, kMade};
  m.output = "product";
  std::int64_t n = 1;
  // the product's cells of rank k are the products of the factors' cells of ranks i and j, i + j = k (as many as the factors' counts say, up to rank 3), so a
  // product has the rank of its factors' sum and its Betti numbers a rank each
  std::int64_t counts[4] = {1, 0, 0, 0};
  int rank = 0;
  bool known = true;
  {
    std::lock_guard<std::mutex> l(memory_lock());
    for (const auto& f : factor_ids) {
      const auto c = orm::cells_key(memory_store().database(), f, 0, 0);
      n *= c ? c->n : 0;
      std::int64_t own[4] = {0, 0, 0, 0};
      int own_rank = -1;
      for (int d = 0; d <= 3; ++d)
        if (const auto k = orm::cells_key(memory_store().database(), f, d, 0)) { own[d] = k->n; own_rank = d; }
      if (own_rank < 0) { known = false; continue; }
      std::int64_t next[4] = {0, 0, 0, 0};
      for (int i = 0; i <= 3; ++i)
        for (int j = 0; j <= own_rank && i + j <= 3; ++j) next[i + j] += counts[i] * own[j];
      for (int d = 0; d <= 3; ++d) counts[d] = next[d];
      rank += own_rank;
    }
  }
  m.type = Json{{"n0", n}};
  if (known)
    for (int d = 1; d <= std::min(rank, 3); ++d) m.type["n" + std::to_string(d)] = counts[d];
  keep(m);
  return m.id();
}

std::string keep_slice(const std::vector<std::string>& line_ids, const std::string& volume_id, const std::string& axis, std::int64_t index, std::int64_t count) {
  ObjectRecord m;
  m.cls = "manifold";
  m.derivation = Derivation{library_object("L-S04"), {{"factors", line_ids}}, Json{{"made", "slice"}, {"volume", volume_id}, {"axis", axis}, {"index", index}}, kMade};
  m.output = "slice";
  m.type = Json{{"n0", count}};
  keep(m);
  return m.id();
}

void keep_field(const std::string& id, const std::vector<Json>& factors, const std::string& value_type, const std::string& unit, const MadeArray& values,
                const std::vector<MadeArray>& parts) {
  ObjectRecord f;
  f.cls = "field";
  f.source = made_source(id);
  std::int64_t components = 1;
  for (std::size_t k = 1; k < values.shape.size(); ++k) components *= values.shape[k];
  Json type{{"unit", unit}};
  coefficients_into(type, value_type, components, values.dtype);
  if (values.dtype.rfind("complex", 0) == 0) type["n_components"] = std::max<std::int64_t>(components, 1);
  f.type = type;
  for (std::size_t k = 0; k < factors.size(); ++k) {
    Json x = factors[k];
    x["position"] = static_cast<std::int64_t>(k);
    if (!x.contains("degree")) x["degree"] = 0;
    f.factors.push_back(x);
  }
  if (parts.empty()) f.arrays = {array_row(id, values)};
  else
    for (const auto& part : parts) f.arrays.push_back(array_row(id, part));
  keep(f);
}

ImportSource lookup_source(const std::vector<Json>& labels) { return ImportSource{"lookup table " + sha256_hex(canonical_json(Json(labels))), 0, 0, "lookup table", ""}; }

std::string keep_lookup(const std::vector<std::string>& names) {
  std::vector<Json> labels;
  for (std::size_t k = 0; k < names.size(); ++k)
    labels.push_back(Json{{"point", static_cast<std::int64_t>(k)}, {"code", static_cast<std::int64_t>(k)}, {"name", names[k]}});
  ObjectRecord lookup;
  lookup.cls = "manifold";
  lookup.source = lookup_source(labels);
  lookup.type = Json{{"n0", static_cast<std::int64_t>(names.size())}};
  lookup.labels = labels;
  keep(lookup);
  return lookup.id();
}

void keep_labelling(const std::string& id, const std::vector<Json>& factors, const std::string& lookup_id, const MadeArray& codes) {
  ObjectRecord f;
  f.cls = "field";
  f.source = made_source(id);
  f.type = Json{{"n_components", 1}, {"unit", ""}, {"values_in", lookup_id}};
  for (std::size_t k = 0; k < factors.size(); ++k) {
    Json x = factors[k];
    x["position"] = static_cast<std::int64_t>(k);
    if (!x.contains("degree")) x["degree"] = 0;
    f.factors.push_back(x);
  }
  f.arrays = {array_row(id, codes)};
  keep(f);
}

void keep_selection(const std::string& id, const std::string& kind, const std::string& manifold_id, std::int64_t degree, const MadeArray& array) {
  ObjectRecord s;
  s.cls = "selection";
  s.source = made_source(id);
  s.type = Json::object();
  s.factors = {Json{{"position", 0}, {"manifold_id", manifold_id}, {"degree", kind == "spans" ? 0 : degree}}};
  s.arrays = {array_row(id, MadeArray{kind == "spans" ? "spans" : "members", array.dtype, array.shape})};
  keep(s);
}

void keep_selection(const std::string& id, const std::string& kind, const std::vector<Json>& factors, const MadeArray& array) {
  ObjectRecord s;
  s.cls = "selection";
  s.source = made_source(id);
  s.type = Json::object();
  for (std::size_t k = 0; k < factors.size(); ++k) {
    Json x = factors[k];
    x["position"] = static_cast<std::int64_t>(k);
    if (!x.contains("degree")) x["degree"] = 0;
    s.factors.push_back(x);
  }
  s.arrays = {array_row(id, MadeArray{kind == "spans" ? "spans" : "members", array.dtype, array.shape})};
  keep(s);
}

void keep_operator(const std::string& id, const std::string& form, const std::string& library_id, const std::string& linearity, const std::string& in_manifold,
                   std::int64_t in_degree, bool in_dual, const std::string& in_value_structure, const std::string& out_manifold, std::int64_t out_degree,
                   bool out_dual, const std::string& out_value_structure, const std::vector<MadeArray>& arrays, const Json& parameters) {
  ObjectRecord o;
  o.cls = "operator";
  o.source = made_source(id);
  if (parameters.is_object() && !parameters.empty()) o.source->made_as = Json{{"parameters", parameters}};
  const auto end = [](std::int64_t degree, bool dual) { return degree < 0 ? std::pair<Json, Json>{} : std::pair<Json, Json>{degree, dual ? 1 : 0}; };
  const auto [in_d, in_s] = end(in_degree, in_dual);
  const auto [out_d, out_s] = end(out_degree, out_dual);
  o.type = Json{{"form", form}, {"linearity", linearity.empty() ? "general" : linearity}, {"in_manifold_id", in_manifold}, {"in_degree", in_d},
                {"in_dual", in_s}, {"out_manifold_id", out_manifold}, {"out_degree", out_d}, {"out_dual", out_s}};
  if (!library_id.empty()) o.type["library_id"] = library_id;
  if (!in_value_structure.empty()) o.type["in_value_structure"] = in_value_structure;
  if (!out_value_structure.empty()) o.type["out_value_structure"] = out_value_structure;
  for (const auto& a : arrays) o.arrays.push_back(array_row(id, a));
  keep(o);
}

ObjectRecord record_in(const ObjectStore& from, const std::string& id) {
  const auto o = from.object(id);
  if (!o) throw Error(code::not_found, "no object " + id + " in its store");
  const auto row = from.database().one("SELECT operator_id, parameters, code_version, output, import_source, home FROM object WHERE id = ?", {Value(id)});
  ObjectRecord r;
  r.cls = o->cls;
  if (const auto op = opt_text(*row, "operator_id")) {
    Derivation d;
    d.operator_id = *op;
    d.parameters = Json::parse(opt_text(*row, "parameters").value_or("{}"));
    d.code_version = opt_text(*row, "code_version").value_or("");
    for (const auto& in : orm::input_key(from.database(), id)) {
      auto& slot = d.inputs[in.slot];
      if (slot.size() <= static_cast<std::size_t>(in.position)) slot.resize(static_cast<std::size_t>(in.position) + 1);
      slot[static_cast<std::size_t>(in.position)] = in.input_id;
    }
    r.derivation = std::move(d);
    r.output = opt_text(*row, "output").value_or("");
  } else {
    const Json src = Json::parse(opt_text(*row, "import_source").value_or("{}"));
    ImportSource s{src.value("path", std::string()), src.value("size", std::uint64_t(0)), src.value("mtime_ns", std::int64_t(0)), src.value("importer", std::string()),
                   src.value("version", std::string())};
    s.made_as = src.value("made_as", Json());
    s.row_id = src.value("row_id", std::string());
    r.source = std::move(s);
  }
  r.home = opt_text(*row, "home").value_or("");
  r.type = o->type;
  if (o->cls == "manifold") {   // its cells as a record gives them (n0..n3)
    Json t = Json::object();
    for (auto it = o->type.begin(); it != o->type.end(); ++it)
      if (it.key() != "rank") t[it.key()] = it.value();
    for (const auto& c : orm::cells_key(from.database(), id))
      if (!c.dual) t["n" + std::to_string(c.degree)] = c.n;
    r.type = t;
  }
  r.factors = o->factors;
  r.arrays = o->arrays;
  r.labels = o->labels;
  r.grid = o->grid;
  for (auto* rows : {&r.factors, &r.arrays, &r.labels})   // the store's keys, which keep sets itself
    for (auto& x : *rows) { x.erase("object_id"); x.erase("manifold_id_of"); }
  for (auto& l : r.labels) l.erase("manifold_id");
  if (r.grid.is_object()) r.grid.erase("manifold_id");
  return r;
}

std::vector<std::string> named_by(const ObjectRecord& r) {
  std::vector<std::string> out;
  for (const auto& f : r.factors)
    if (f.value("manifold_id", Json()).is_string()) out.push_back(f["manifold_id"].get<std::string>());
  for (const char* key : {"in_manifold_id", "out_manifold_id", "values_in", "coordinate_system"})
    if (r.type.contains(key) && r.type[key].is_string()) out.push_back(r.type[key].get<std::string>());
  if (r.derivation)
    for (const auto& [slot, ids] : r.derivation->inputs) out.insert(out.end(), ids.begin(), ids.end());
  return out;
}

std::vector<ObjectRecord> records_for(const std::string& id) {
  std::vector<ObjectRecord> out;
  std::set<std::string> seen;
  std::lock_guard<std::mutex> l(memory_lock());
  const ObjectStore& store = memory_store();
  std::function<void(const std::string&)> visit = [&](const std::string& x) {
    if (!seen.insert(x).second || !store.object(x)) return;
    ObjectRecord r = record_in(store, x);
    for (const auto& named : named_by(r)) visit(named);
    if (r.home == "elsewhere" || (!r.home.empty() && x != id)) r.home.clear();   // a copy of the package's own object: it is home there
    out.push_back(std::move(r));
  };
  visit(id);
  return out;
}

std::vector<ObjectRecord> placement_records(const std::string& manifold_id) {
  std::string placement;
  {
    std::lock_guard<std::mutex> l(memory_lock());
    const auto row = memory_store().database().one(
        "SELECT p.object_id AS id FROM factor x JOIN field p ON p.object_id = x.object_id WHERE x.manifold_id = ? AND p.value_structure = 'torsor' LIMIT 1", {Value(manifold_id)});
    if (!row) return {};
    placement = std::get<std::string>(row->at("id"));
  }
  return records_for(placement);
}

bool is_lookup(const std::string& manifold_id) {
  std::lock_guard<std::mutex> l(memory_lock());
  const Database& db = memory_store().database();
  if (!orm::manifold_key(db, manifold_id) || orm::point_label_key(db, manifold_id).empty()) return false;
  return !db.one("SELECT 1 FROM factor x JOIN field p ON p.object_id = x.object_id WHERE x.manifold_id = ? AND p.value_structure = 'torsor' LIMIT 1", {Value(manifold_id)});
}

void copy_in(const ObjectStore& from, const std::string& id, const std::string& home) {
  {
    std::lock_guard<std::mutex> l(memory_lock());
    if (orm::object_key(memory_store().database(), id)) return;
  }
  ObjectRecord r = record_in(from, id);
  for (const auto& named : named_by(r))
    if (from.object(named)) copy_in(from, named, home);
  r.home = home.empty() ? std::string("elsewhere") : home;
  if (r.id() != id) throw Error(code::invalid_argument, "object " + id + " read back as " + r.id() + ": its record does not give its id");
  const bool manifold = r.cls == "manifold";
  keep(r);
  // A MANIFOLD's own positions and placement (the torsor fields on its vertices) come with it: they name the manifold, the manifold does not name them, and
  // what it is (a lattice volume placed by its voxel-to-mm transform, the frame and unit of its points) is read from them (manifold_properties). Without them
  // its rows here, which are read before the package's, said another thing: a placed volume read as a tetrahedral mesh once a field had been made on it.
  if (manifold)
    for (const auto& row : from.database().all("SELECT x.object_id AS id FROM factor x JOIN field p ON p.object_id = x.object_id "
                                               "WHERE x.manifold_id = ? AND x.degree = 0 AND p.value_structure = 'torsor'",
                                               {Value(id)}))
      copy_in(from, std::get<std::string>(row.at("id")), home);
}

}  // namespace nxr::io::classes
