// Made objects are rows too (nxr/io/classes/made_objects.h): the makers write a made object's rows into the process's memory store.
#include "nxr/io/classes/made_objects.h"

#include <cmath>
#include <map>
#include <tuple>

#include "nxr/io/errors.h"
#include "nxr/io/store/orm.h"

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
  return Json{{"part", a.part}, {"layout", "dense"}, {"dtype", a.dtype}, {"shape", a.shape}, {"path", "memory:" + id + "/" + a.part}};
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
void keep_manifold(const std::string& id, const Json& counts, std::vector<Json> arrays = {}, const Json& grid = Json()) {
  ObjectRecord m;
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
      {"matrix3", {"vector_space", "real", 9}},       {"hermitian3", {"vector_space", "complex", 9}}};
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
  f.source = part_source("coordinate system " + cs["name"].get<std::string>());   // one frame a name, as the converter names a frame's source
  f.type = Json{{"n0", cs.contains("axes") && cs["axes"].is_array() ? static_cast<std::int64_t>(cs["axes"].size()) : std::int64_t(3)}};
  keep(f);
  return f.id();
}

void keep_line(const std::string& id, std::int64_t count, double spacing, const std::string& unit, double origin, const std::string& dimension) {
  keep_manifold(id, Json{{"n0", count}, {"n1", std::max<std::int64_t>(count - 1, 0)}});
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
  keep_manifold(id, Json{{"n0", positions.shape.at(0)}});
  keep_positions(id, positions.shape.at(0), positions, coordinate_system, Json());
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
  m.type = Json{{"n0", shape[0] * shape[1] * shape[2]}};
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

std::string keep_product(const std::vector<std::string>& factor_ids) {
  ObjectRecord m;
  m.cls = "manifold";
  m.derivation = Derivation{library_object("L-S04"), {{"factors", factor_ids}}, Json{{"made", "product"}}, kMade};
  m.output = "product";
  std::int64_t n = 1;
  {
    std::lock_guard<std::mutex> l(memory_lock());
    for (const auto& f : factor_ids) {
      const auto c = orm::cells_key(memory_store().database(), f, 0, 0);
      n *= c ? c->n : 0;
    }
  }
  m.type = Json{{"n0", n}};
  keep(m);
  return m.id();
}

void keep_field(const std::string& id, const std::vector<Json>& factors, const std::string& value_type, const std::string& unit, const MadeArray& values) {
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
  f.arrays = {array_row(id, values)};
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

void copy_in(const ObjectStore& from, const std::string& id, const std::string& home) {
  {
    std::lock_guard<std::mutex> l(memory_lock());
    if (orm::object_key(memory_store().database(), id)) return;
  }
  const auto o = from.object(id);
  if (!o) throw Error(code::not_found, "no object " + id + " in its store");
  ObjectRecord r;
  r.cls = o->cls;
  r.source = ImportSource{"copy of " + id, 0, 0, kMade, ""};
  r.source->row_id = id;
  r.home = home.empty() ? std::string("elsewhere") : home;
  r.type = o->type;
  if (o->cls == "manifold") {   // its cells as the store reads them back (n0..n3)
    Json t = Json::object();
    for (const auto& c : orm::cells_key(from.database(), id))
      if (!c.dual) t["n" + std::to_string(c.degree)] = c.n;
    r.type = t;
  }
  r.factors = o->factors;
  for (const auto& f : r.factors) copy_in(from, f.at("manifold_id").get<std::string>(), home);
  for (const char* end : {"in_manifold_id", "out_manifold_id", "values_in", "coordinate_system"})   // what its type rows name
    if (r.type.contains(end) && r.type[end].is_string()) copy_in(from, r.type[end].get<std::string>(), home);
  keep(r);
}

}  // namespace nxr::io::classes
