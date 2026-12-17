#include "nxr/io/store_from_56.h"

#include <fstream>
#include <set>
#include <sstream>

#include "nxr/io/array_reader.h"
#include "nxr/io/errors.h"
#include "nxr/io/store.h"

namespace fs = std::filesystem;

namespace nxr::io {
namespace {
std::optional<std::int64_t> number(const Row& r, const std::string& c) {
  const auto it = r.find(c);
  if (it == r.end() || std::holds_alternative<std::monostate>(it->second)) return std::nullopt;
  if (const auto* i = std::get_if<std::int64_t>(&it->second)) return *i;
  if (const auto* d = std::get_if<double>(&it->second)) return static_cast<std::int64_t>(*d);
  return std::stoll(std::get<std::string>(it->second));
}
std::optional<double> real(const Row& r, const std::string& c) {
  const auto it = r.find(c);
  if (it == r.end() || std::holds_alternative<std::monostate>(it->second)) return std::nullopt;
  if (const auto* i = std::get_if<std::int64_t>(&it->second)) return static_cast<double>(*i);
  if (const auto* d = std::get_if<double>(&it->second)) return *d;
  return std::stod(std::get<std::string>(it->second));
}
Json parsed(const Row& r, const std::string& c) {
  const auto t = opt_text(r, c);
  return t && !t->empty() ? Json::parse(*t) : Json(nullptr);
}
// the dtype a zarr array states in its zarr.json (metadata only)
std::string zarr_dtype(const fs::path& folder, const std::string& path) {
  std::ifstream in(folder / path / "zarr.json");
  if (!in) throw Error(code::not_found, (folder / path / "zarr.json").string() + ": no array metadata");
  std::stringstream s;
  s << in.rdbuf();
  return Json::parse(s.str()).value("data_type", std::string());
}
// schema 56's value types as the store's coefficient structure
void value_type_into(Json& type, const std::string& vt, std::int64_t n_components) {
  static const std::map<std::string, std::tuple<const char*, const char*, int>> table{
      {"scalar", {"ordered_vector_space", "real", 1}}, {"integer", {"ordered_group", "integer", 1}}, {"complex", {"vector_space", "complex", 1}},
      {"vector2", {"vector_space", "real", 2}},       {"vector3", {"vector_space", "real", 3}},     {"quaternion", {"group", "real", 4}},
      {"matrix3", {"vector_space", "real", 9}},       {"hermitian3", {"vector_space", "complex", 9}}};
  const auto it = table.find(vt);
  if (it == table.end()) throw Error(code::invalid_argument, "schema 56 value type '" + vt + "' has no place in the store");
  type["value_structure"] = std::get<0>(it->second);
  type["number_system"] = std::get<1>(it->second);
  type["n_components"] = std::max<std::int64_t>(n_components, std::get<2>(it->second));
}
// a cell array's rows (its first axis), from its zarr.json; and a surface's edges counted from its faces (a conversion reads the faces once)
std::int64_t cell_rows(const fs::path& folder, const std::string& path) {
  const FolderStore store(folder);
  return ArrayReader::open(store, path).shape().at(0);
}
std::int64_t edges_of_faces(const fs::path& folder, const std::string& path) {
  const FolderStore store(folder);
  const ArrayReader faces = ArrayReader::open(store, path);
  const auto& shape = faces.shape();
  const std::vector<std::uint8_t> bytes = faces.read({0, 0}, shape);
  const std::size_t n = static_cast<std::size_t>(shape[0] * shape[1]);
  std::vector<std::int64_t> corner(n);
  if (bytes.size() == n * 4) for (std::size_t k = 0; k < n; ++k) corner[k] = reinterpret_cast<const std::int32_t*>(bytes.data())[k];
  else for (std::size_t k = 0; k < n; ++k) corner[k] = reinterpret_cast<const std::int64_t*>(bytes.data())[k];
  std::set<std::pair<std::int64_t, std::int64_t>> edges;
  const std::size_t w = static_cast<std::size_t>(shape[1]);
  for (std::size_t f = 0; f < static_cast<std::size_t>(shape[0]); ++f)
    for (std::size_t k = 0; k < w; ++k) {
      const std::int64_t a = corner[f * w + k], b = corner[f * w + (k + 1) % w];
      edges.insert({std::min(a, b), std::max(a, b)});
    }
  return static_cast<std::int64_t>(edges.size());
}
}  // namespace

Mapped56 map_package_56(const Database& db, const fs::path& folder, const std::string& version) {
  Mapped56 out;
  const auto subject = db.one("SELECT id FROM subject LIMIT 1");
  if (!subject) throw Error(code::not_found, folder.string() + ": no subject row");
  out.subject_id = text(*subject, "id");
  const auto imported = [&](const std::string& path) { return ImportSource{path, 0, 0, "schema 56", version}; };
  const auto ref = [&](const Row& r, const std::string& id) {
    if (const auto name = opt_text(r, "name"); name && !name->empty())
      out.refs.emplace_back(RefScope{out.subject_id, opt_text(r, "acquisition_id").value_or("")}, *name, id);
  };

  // coordinate systems: a rank-0 manifold of their axes
  for (const auto& c : db.all("SELECT * FROM coordinate_system")) {
    ObjectRecord rec;
    rec.cls = "manifold";
    rec.source = imported("coordinate system " + text(c, "name"));
    rec.type = Json{{"n0", opt_text(c, "axes") ? 3 : 1}};
    out.ids[text(c, "id")] = rec.id();
    out.records.push_back(rec);
  }
  // the operator a regular grid's positions are made by
  ObjectRecord grid;
  grid.cls = "operator";
  grid.source = ImportSource{"library", 0, 0, "operations", "regular grid"};
  grid.type = Json{{"form", "regular_grid"}, {"family", "map"}, {"toolbox", "grids and selections"}, {"linearity", "general"}};
  grid.slots = {Json{{"direction", "out"}, {"position", 0}, {"name", "positions"}, {"class", "field"}}};
  const std::string grid_id = grid.id();
  bool grid_used = false;

  // manifolds; products and lattices are not objects: their factors are kept for the fields on them
  const auto manifolds = db.all("SELECT m.*, t.closed AS closed, g.form AS geometry_form, g.positions_path AS positions_path, "
                                "g.coordinate_system_id AS coordinate_system_id FROM manifold m LEFT JOIN topology t ON t.id = m.topology_id "
                                "LEFT JOIN geometry g ON g.id = m.geometry_id WHERE m.status = 'complete' ORDER BY m.created_utc, m.id");
  std::vector<const Row*> later;   // products and lattices, after their factors
  for (const auto& m : manifolds) {
    const std::string type = text(m, "type"), id56 = text(m, "id");
    if (type == "product" || type == "image" || type == "volume") { later.push_back(&m); continue; }
    ObjectRecord rec;
    rec.cls = "manifold";
    rec.source = imported(text(m, "path"));
    const std::int64_t n0 = number(m, "n_vertices").value_or(0);
    Json t{{"n0", n0}};
    const bool closed = number(m, "closed").value_or(0) == 1;
    if (type == "line" || type == "curve" || type == "graph")
      t["n1"] = number(m, "n_edges").value_or(type == "graph" ? 0 : (closed ? n0 : std::max<std::int64_t>(n0 - 1, 0)));
    if (type == "surface" || type == "tetrahedral") {
      const auto faces = db.one("SELECT c.path FROM topology_cell c JOIN manifold m ON m.topology_id = c.topology_id WHERE m.id = ? AND c.rank = 2", {id56});
      std::int64_t nf = number(m, "n_faces").value_or(-1), ne = number(m, "n_edges").value_or(-1);
      if (nf < 0 && faces) nf = cell_rows(folder, text(*faces, "path"));
      if (ne < 0 && faces) ne = edges_of_faces(folder, text(*faces, "path"));
      if (nf < 0 || ne < 0) throw Error(code::invalid_argument, text(m, "path") + ": a surface with no face array and no stated counts");
      t["n1"] = ne;
      t["n2"] = nf;
    }
    if (type == "tetrahedral") t["n3"] = number(m, "n_volumes").value_or(0);
    rec.type = t;
    // its cells as vertex lists (`cells_1` edges, `cells_2` faces, `cells_3` volumes), from which the boundary maps are made; a path or a cycle stores none
    for (const auto& c : db.all("SELECT c.rank, c.path FROM topology_cell c JOIN manifold m ON m.topology_id = c.topology_id WHERE m.id = ? ORDER BY c.rank", {id56})) {
      const FolderStore store(folder);
      const ArrayReader cells = ArrayReader::open(store, text(c, "path"));
      rec.arrays.push_back(Json{{"part", "cells_" + std::to_string(number(c, "rank").value_or(0))}, {"layout", "dense"}, {"dtype", zarr_dtype(folder, text(c, "path"))},
                                {"shape", cells.shape()}, {"path", text(c, "path")}});
    }
    const std::string id = out.ids[id56] = rec.id();
    out.records.push_back(rec);
    ref(m, id);

    // its geometry: stored positions, or a regular grid made from origin and spacing
    const auto cs = opt_text(m, "coordinate_system_id");
    if (opt_text(m, "geometry_form") == std::optional<std::string>("stored")) {
      const std::string path = text(m, "positions_path");
      ObjectRecord pos;
      pos.cls = "field";
      pos.source = imported(path);
      pos.type = Json{{"value_structure", "torsor"}, {"number_system", "real"}, {"n_components", 3}};
      if (cs && out.ids.count(*cs)) pos.type["coordinate_system"] = out.ids[*cs];
      pos.factors = {Json{{"position", 0}, {"manifold_id", id}, {"degree", 0}}};
      pos.arrays = {Json{{"part", "values"}, {"layout", "dense"}, {"dtype", zarr_dtype(folder, path)}, {"shape", {n0, 3}}, {"path", path}}};
      out.records.push_back(pos);
      out.refs.emplace_back(RefScope{out.subject_id, ""}, text(m, "name") + " positions", pos.id());
    } else if (opt_text(m, "geometry_form") == std::optional<std::string>("closed_form")) {
      const auto d = db.one("SELECT * FROM geometry_dimension WHERE geometry_id = ? ORDER BY ordinal LIMIT 1", {text(m, "geometry_id")});
      if (d) {
        ObjectRecord pos;
        pos.cls = "field";
        pos.derivation = Derivation{grid_id, {{"on", {id}}}, Json{{"origin", real(*d, "origin").value_or(0)}, {"spacing", real(*d, "spacing").value_or(1)},
                                                                    {"unit", opt_text(*d, "unit").value_or("")}}, "schema 56"};
        pos.output = "positions";
        pos.type = Json{{"value_structure", "torsor"}, {"number_system", "real"}, {"unit", opt_text(*d, "unit").value_or("")}};
        pos.factors = {Json{{"position", 0}, {"manifold_id", id}, {"degree", 0}}};
        pos.arrays = {Json{{"part", "values"}, {"layout", "analytic"}, {"shape", {n0}}}};
        if (!grid_used) { out.records.insert(out.records.begin(), grid); grid_used = true; }
        out.records.push_back(pos);
        out.refs.emplace_back(RefScope{out.subject_id, ""}, text(m, "name") + " positions", pos.id());
      }
    }
  }
  for (const Row* m : later) {
    std::vector<std::string> f;
    for (const auto& d : db.all("SELECT * FROM geometry_dimension WHERE geometry_id = ? ORDER BY ordinal", {text(*m, "geometry_id")})) {
      if (const auto mid = opt_text(d, "manifold_id"); mid && out.ids.count(*mid)) { f.push_back(out.ids[*mid]); continue; }
      // a lattice's axis with no manifold of its own: a line made for it
      ObjectRecord axis;
      axis.cls = "manifold";
      axis.source = imported(text(*m, "path") + "#axis" + std::to_string(number(d, "ordinal").value_or(0)));
      const std::int64_t n = number(d, "n_vertices").value_or(0);
      axis.type = Json{{"n0", n}, {"n1", std::max<std::int64_t>(n - 1, 0)}};
      out.records.push_back(axis);
      f.push_back(axis.id());
    }
    out.factors[text(*m, "id")] = f;
  }

  // fields: factors from their manifold, coefficients from their value type, one array row
  for (const auto& r : db.all("SELECT * FROM field WHERE status = 'complete' ORDER BY created_utc, id")) {
    const std::string mid = text(r, "manifold_id");
    std::vector<std::string> on;
    if (out.factors.count(mid)) on = out.factors[mid];
    else if (out.ids.count(mid)) on = {out.ids[mid]};
    else { out.notes.push_back(text(r, "path") + ": its manifold is not mapped; the field is left out"); continue; }
    ObjectRecord rec;
    rec.cls = "field";
    rec.source = imported(text(r, "path"));
    Json t{{"unit", opt_text(r, "unit").value_or("")}};
    value_type_into(t, text(r, "value_type"), number(r, "n_components").value_or(1));
    rec.type = t;
    const std::int64_t degree = std::stoll(opt_text(r, "cell").value_or("0"));
    std::vector<std::int64_t> shape;
    bool placed = false;
    for (std::size_t k = 0; k < on.size(); ++k) {
      const auto mt = std::find_if(out.records.begin(), out.records.end(), [&](const ObjectRecord& x) { return x.id() == on[k]; });
      const bool line = mt != out.records.end() && mt->type.contains("n1") && !mt->type.contains("n2") && mt->type["n0"].get<std::int64_t>() > 0;
      const std::int64_t deg = (!placed && !line) ? degree : 0;
      placed = placed || !line;
      rec.factors.push_back(Json{{"position", static_cast<std::int64_t>(k)}, {"manifold_id", on[k]}, {"degree", deg}});
      if (mt != out.records.end()) shape.push_back(mt->type[std::string("n") + std::to_string(deg)].get<std::int64_t>());
    }
    if (!placed && degree != 0) rec.factors[0]["degree"] = degree;
    if (t["n_components"].get<std::int64_t>() > 1) shape.push_back(t["n_components"].get<std::int64_t>());
    const std::string layout = opt_text(r, "layout").value_or("dense");
    // the array row states what the file holds (its zarr.json); a field on a product written flat keeps its flat shape, noted for the converter
    if (layout == "dense") {
      const FolderStore store(folder);
      const auto held = ArrayReader::open(store, text(r, "path")).shape();
      if (held != shape) out.notes.push_back(text(r, "path") + ": stored as " + Json(held).dump() + ", its factors give " + Json(shape).dump());
      shape = held;
    }
    Json a{{"part", "values"}, {"layout", layout}, {"dtype", text(r, "data_type")}, {"shape", shape}, {"path", text(r, "path")}};
    if (const auto c = parsed(r, "chunk_shape_json"); !c.is_null()) a["chunks"] = c;
    if (const auto c = parsed(r, "codecs_json"); !c.is_null()) a["codecs"] = c;
    if (const auto c = parsed(r, "fill_value_json"); !c.is_null()) a["fill_value"] = c;
    if (const auto n = number(r, "nnz")) a["nnz"] = *n;
    rec.arrays = {a};
    const std::string id = out.ids[text(r, "id")] = rec.id();
    out.records.push_back(rec);
    ref(r, id);
  }
  return out;
}

}  // namespace nxr::io
