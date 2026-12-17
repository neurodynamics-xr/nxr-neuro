#include "nxr/io/store_from_56.h"

#include <algorithm>
#include <fstream>
#include <functional>
#include <set>
#include <sstream>

#include "nxr/io/array_reader.h"
#include "nxr/io/errors.h"
#include "nxr/io/subject_package.h"
#include "nxr/io/catalogue.h"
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
// a small integer array's values (a labelling's codes), whatever integer width it is stored in
std::vector<std::int64_t> integers(const fs::path& folder, const std::string& path) {
  const FolderStore store(folder);
  const ArrayReader a = ArrayReader::open(store, path);
  const auto& shape = a.shape();
  const std::vector<std::int64_t> start(shape.size(), 0);
  const std::vector<std::uint8_t> bytes = a.read(start, shape);
  const std::string dtype = zarr_dtype(folder, path);
  std::vector<std::int64_t> out;
  const auto take = [&](auto tag) {
    using T = decltype(tag);
    for (std::size_t k = 0; k < bytes.size() / sizeof(T); ++k) out.push_back(static_cast<std::int64_t>(reinterpret_cast<const T*>(bytes.data())[k]));
  };
  if (dtype == "int32") take(std::int32_t{});
  else if (dtype == "int64") take(std::int64_t{});
  else if (dtype == "int16") take(std::int16_t{});
  else if (dtype == "uint8") take(std::uint8_t{});
  else if (dtype == "uint16") take(std::uint16_t{});
  else if (dtype == "uint32") take(std::uint32_t{});
  else throw Error(code::invalid_argument, path + ": codes stored as " + dtype + ", not an integer");
  return out;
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

// the cells a schema-56 `cell` names on each factor ("1,0" on a product; "0*" a dual cell)
std::vector<std::pair<std::int64_t, std::int64_t>> cells_of(const std::string& cell) {
  std::vector<std::pair<std::int64_t, std::int64_t>> out;
  std::stringstream in(cell);
  for (std::string part; std::getline(in, part, ',');) {
    const bool dual = !part.empty() && part.back() == '*';
    out.emplace_back(std::stoll(dual ? part.substr(0, part.size() - 1) : part), dual ? 1 : 0);
  }
  if (out.empty()) out.emplace_back(0, 0);
  return out;
}
// the factors of a schema-56 manifold id as an object's factor rows, with the degrees `cell` gives
std::optional<std::vector<Json>> factor_rows(const Mapped56& out, const std::string& manifold56, const std::string& cell) {
  std::vector<std::string> on;
  if (out.factors.count(manifold56)) on = out.factors.at(manifold56);
  else if (out.ids.count(manifold56)) on = {out.ids.at(manifold56)};
  else return std::nullopt;
  const auto cells = cells_of(cell);
  std::vector<Json> rows;
  for (std::size_t k = 0; k < on.size(); ++k) {
    const auto& c = cells[std::min(k, cells.size() - 1)];
    rows.push_back(Json{{"position", static_cast<std::int64_t>(k)}, {"manifold_id", on[k]}, {"degree", k < cells.size() ? c.first : 0},
                        {"dual", k < cells.size() ? c.second : 0}});
  }
  return rows;
}
using Imported = std::function<ImportSource(const std::string&)>;
using Named = std::function<void(const Row&, const std::string&)>;

// SELECTIONS (§8a): a members array is a chain (indices); a partition is an integer field whose values lie in a regions manifold, and a member of one is
// the preimage of its code; every rule (spans, a ladder, a kernel, a point, a span, a distance, an extent) and every product is made by the library's
// selection operators from its parameters (L-S04 grids, L-S05 makers). A set that is only a group of rows is no object: its members' names carry it.
void map_selections(const Database& db, const fs::path& folder, const std::map<std::string, std::string>& library, const Imported& imported,
                    const Named& ref, Mapped56& out) {
  const auto rows = db.all("SELECT * FROM selection WHERE status = 'complete' ORDER BY created_utc, id");
  std::map<std::string, std::vector<std::string>> factors;   // a product selection -> its factor selections
  std::map<std::string, Json> levels;   // a product -> each factor's grid level (null: the whole factor)
  for (const auto& f : db.all("SELECT selection_id, factor_selection_id, level FROM selection_factor ORDER BY selection_id, ordinal")) {
    factors[text(f, "selection_id")].push_back(text(f, "factor_selection_id"));
    const auto level = number(f, "level");
    levels[text(f, "selection_id")].push_back(level ? Json(*level) : Json());
  }
  // a set that is a group of member rows (no array, no factors) is made from its members, after them; a member of a partition comes after it
  std::map<std::string, const Row*> by_id;
  std::map<std::string, std::vector<std::string>> members;   // a group -> its members, in member order
  for (const auto& r : rows) by_id[text(r, "id")] = &r;
  const auto is_group = [&](const std::string& id) {
    const Row& g = *by_id.at(id);
    return text(g, "type") == "set" && !opt_text(g, "array_path") && !factors.count(id);
  };
  for (const auto& r : db.all("SELECT id, member_of_id FROM selection WHERE status = 'complete' AND member_of_id IS NOT NULL "
                              "ORDER BY member_of_id, member_ordinal, created_utc, id"))
    if (by_id.count(text(r, "member_of_id")) && is_group(text(r, "member_of_id"))) members[text(r, "member_of_id")].push_back(text(r, "id"));
  std::set<std::string> done;
  bool progress = true;
  while (progress) {   // what a selection names (its set, its factors) is mapped before it
    progress = false;
    for (const auto& r : rows) {
      const std::string id56 = text(r, "id"), type = text(r, "type");
      if (done.count(id56)) continue;
      const auto member_of = opt_text(r, "member_of_id");
      const bool in_group = member_of && by_id.count(*member_of) && is_group(*member_of);
      if (member_of && !in_group && !done.count(*member_of)) continue;
      if (members.count(id56) && std::any_of(members[id56].begin(), members[id56].end(), [&](const std::string& m) { return !done.count(m); })) continue;
      if (factors.count(id56) && std::any_of(factors[id56].begin(), factors[id56].end(), [&](const std::string& f) { return !done.count(f); })) continue;
      done.insert(id56);
      progress = true;
      const auto manifold56 = opt_text(r, "manifold_id");
      if (!manifold56) { out.notes.push_back(text(r, "name") + ": a selection on a space (a position) is not mapped yet"); continue; }
      const auto on = factor_rows(out, *manifold56, opt_text(r, "cell").value_or("0"));
      if (!on) { out.notes.push_back(text(r, "name") + ": its manifold is not mapped; the selection is left out"); continue; }
      const auto path = opt_text(r, "array_path");
      // a named member of a group carries the group's name
      Row named = r;
      if (in_group) named["name"] = text(*by_id.at(*member_of), "name") + "/" + text(r, "name");
      if (type == "set" && path) {   // a partition: an integer field into its regions
        ObjectRecord regions;
        regions.cls = "manifold";
        regions.source = imported(*path + "#regions");
        regions.type = Json{{"n0", number(r, "n_members").value_or(0)}};
        // its regions' names: member i's code (`P.labels`, or i), named by the dictionary's entry for it
        if (const auto dictionary = opt_text(r, "dictionary_id")) {
          const std::int64_t n = number(r, "n_members").value_or(0);
          std::vector<std::int64_t> codes(static_cast<std::size_t>(n));
          for (std::int64_t k = 0; k < n; ++k) codes[static_cast<std::size_t>(k)] = k;
          if (fs::exists(folder / (*path + ".labels") / "zarr.json")) codes = integers(folder, *path + ".labels");
          std::map<std::int64_t, Row> entries;
          for (const auto& e : db.all("SELECT code, name, color_json FROM dictionary_entry WHERE dictionary_id = ?", {*dictionary})) entries[*number(e, "code")] = e;
          for (std::size_t k = 0; k < codes.size(); ++k) {
            Json label{{"point", static_cast<std::int64_t>(k)}, {"code", codes[k]}};
            const auto e = entries.find(codes[k]);
            label["name"] = e == entries.end() ? std::to_string(codes[k]) : text(e->second, "name");
            if (e != entries.end()) if (const auto c = parsed(e->second, "color_json"); !c.is_null()) label["colour"] = c;
            regions.labels.push_back(label);
          }
        }
        out.records.push_back(regions);
        const FolderStore store(folder);
        ObjectRecord map;
        map.cls = "field";
        map.source = imported(*path);
        map.type = Json{{"n_components", 1}, {"unit", ""}, {"values_in", regions.id()}};   // values are points of the regions, not coefficients
        map.factors = *on;
        map.arrays = {Json{{"part", "values"}, {"layout", "dense"}, {"dtype", zarr_dtype(folder, *path)}, {"shape", ArrayReader::open(store, *path).shape()}, {"path", *path}}};
        out.records.push_back(map);
        out.ids[id56] = map.id();
        ref(named, map.id());
        continue;
      }
      ObjectRecord rec;
      rec.cls = "selection";
      rec.factors = *on;
      if (member_of && out.ids.count(*member_of) && number(r, "code") && !factors.count(id56) && type != "kernel" && !path) {
        // a member of a partition: the preimage of its code
        rec.source = imported(text(r, "path").empty() ? text(r, "name") : text(r, "path"));
        rec.type = Json{{"map_field", out.ids[*member_of]}, {"point", *number(r, "code")}};
      } else if (type == "indices" && path) {
        const FolderStore store(folder);
        rec.source = imported(*path);
        rec.arrays = {Json{{"part", "members"}, {"layout", "dense"}, {"dtype", zarr_dtype(folder, *path)}, {"shape", ArrayReader::open(store, *path).shape()}, {"path", *path}}};
      } else {
        // a rule or a product: made by the library's selection operators from its parameters
        Json params{{"type", factors.count(id56) ? std::string("product") : type}};
        if (factors.count(id56)) params["levels"] = levels[id56];
        for (const char* c : {"center", "member_ordinal", "code", "n_elements", "n_members"}) if (const auto v = number(r, c)) params[c] = *v;
        for (const char* c : {"position", "radius"}) if (const auto v = real(r, c)) params[c] = *v;
        for (const char* c : {"unit", "weight_fn"}) if (const auto v = opt_text(r, c)) params[c] = *v;
        if (const auto p = parsed(r, "params_json"); !p.is_null()) params["params"] = p;
        std::map<std::string, std::vector<std::string>> inputs{{"on", {}}};
        for (const auto& f : *on) inputs["on"].push_back(f["manifold_id"].get<std::string>());
        for (const auto& m : members[id56]) {   // a group: its members, in order
          if (out.ids.count(m)) inputs["members"].push_back(out.ids[m]);
          else out.notes.push_back(text(r, "name") + ": a member is not an object");
        }
        if (factors.count(id56)) {
          for (const auto& f : factors[id56]) {
            if (!out.ids.count(f)) { out.notes.push_back(text(r, "name") + ": a factor selection is not an object"); continue; }
            inputs["factors"].push_back(out.ids[f]);
          }
        }
        if (member_of && !in_group && out.ids.count(*member_of)) inputs["member_of"] = {out.ids[*member_of]};
        const bool grid = type == "spans" || type == "ladder" || factors.count(id56);
        rec.derivation = Derivation{library.at(grid ? "L-S04" : "L-S05"), inputs, params, "schema 56"};
        rec.output = "selection";
        if (const auto n = number(r, "n_members")) rec.arrays = {Json{{"part", "members"}, {"layout", "analytic"}, {"shape", {*n}}}};
        rec.type = Json::object();
      }
      if (rec.type.is_null()) rec.type = Json::object();
      out.records.push_back(rec);
      out.ids[id56] = rec.id();
      ref(named, rec.id());
    }
  }
  for (const auto& r : rows)
    if (!done.count(text(r, "id"))) out.notes.push_back(text(r, "name") + ": a selection whose set or factors are not mapped; left out");
}

// OPERATORS (§8a): a stored matrix is an import of a linear operator; one stated by its method (analytic) is made by the library's operator for its
// kind from the manifold it acts on. Its two ends are slots x (from) and y (to). The kind names its library row where one exists.
void map_operators(const Database& db, const fs::path& folder, const std::map<std::string, std::string>& library, const Imported& imported,
                   const Named& ref, Mapped56& out) {
  static const std::map<std::string, std::string> kinds{
      {"hodge star", "L-H01"}, {"eigenvectors", "L-B05"}, {"analysis", "L-B05"}, {"inverse kernel", "L-M16"}, {"inverse remainder", "L-M16"},
      {"inverse source factor", "L-M16"}, {"whitener", "L-E11"}, {"forward", "L-M17"}, {"projector", "L-E11"}, {"ctf compensation", "L-E11"},
      {"registration", "L-M19"}, {"gradient", "L-D07"}, {"transform", "L-M23"}, {"transition", "L-M23"}, {"coil weights", "L-M23"},
      {"fibre ends", "L-M23"}, {"flow mode factors", "L-M18"}, {"source_pair_current", "L-M18"}, {"source_pair_power", "L-M18"},
      {"source_pair_standing", "L-M18"}};
  const auto rows_of = [&](const std::string& library_id) {
    for (const auto& op : operations_library().operators)
      if (op.type.at("library_id") == library_id) return op.type;
    return Json();
  };
  bool dropped = false;
  for (const auto& r : db.all("SELECT * FROM operator WHERE status = 'complete' ORDER BY created_utc, id")) {
    const std::string kind = text(r, "kind"), layout = opt_text(r, "layout").value_or("dense");
    std::string library_id = kinds.count(kind) ? kinds.at(kind) : "";
    const auto from_cells = cells_of(opt_text(r, "from_cell").value_or("0")), to_cells = cells_of(opt_text(r, "to_cell").value_or("0"));
    if (kind == "exterior derivative") library_id = from_cells[0].first == 0 ? "L-D01" : "L-D02";
    ObjectRecord rec;
    rec.cls = "operator";
    Json t{{"form", kind}, {"linearity", "linear"}};   // every schema-56 operator is a matrix: linear
    if (!library_id.empty()) {
      const Json row = rows_of(library_id);
      t["library_id"] = library_id;
      for (const char* c : {"family", "toolbox", "maths"}) if (row.contains(c) && !row[c].is_null()) t[c] = row[c];
    } else {
      out.notes.push_back(text(r, "name") + ": kind '" + kind + "' has no library row");
    }
    rec.type = t;
    const auto end = [&](const char* direction, const char* name, const char* prefix, const std::vector<std::pair<std::int64_t, std::int64_t>>& cells) {
      Json slot{{"direction", direction}, {"position", 0}, {"name", name}, {"class", "field"}, {"degree", cells[0].first}, {"dual", cells[0].second}};
      if (const auto m = opt_text(r, std::string(prefix) + "_manifold_id"); m && out.ids.count(*m)) slot["manifold_id"] = out.ids[*m];
      if (const auto vt = opt_text(r, std::string(prefix) + "_value_type")) {
        Json coefficients;
        value_type_into(coefficients, *vt, 1);
        slot["value_structure"] = coefficients["value_structure"];
      }
      return slot;
    };
    rec.slots = {end("in", "x", "from", from_cells), end("out", "y", "to", to_cells)};
    const std::vector<std::int64_t> shape{number(r, "n_rows").value_or(0), number(r, "n_cols").value_or(0)};
    const auto path = opt_text(r, "path");
    if (layout == "analytic" || !path) {
      if (library_id.empty() || !library.count(library_id)) { out.notes.push_back(text(r, "name") + ": an analytic operator with no library row; left out"); continue; }
      Json params{{"type", kind}, {"from_cell", opt_text(r, "from_cell").value_or("0")}, {"to_cell", opt_text(r, "to_cell").value_or("0")}};
      if (const auto m = opt_text(r, "method")) params["method"] = *m;
      if (const auto p = parsed(r, "params_json"); !p.is_null()) params["params"] = p;
      std::map<std::string, std::vector<std::string>> inputs;
      for (const char* end56 : {"from_manifold_id", "to_manifold_id"})
        if (const auto m = opt_text(r, end56); m && out.ids.count(*m)) inputs[end56 == std::string("from_manifold_id") ? "from" : "to"] = {out.ids[*m]};
      rec.derivation = Derivation{library.at(library_id), inputs, params, "schema 56"};
      rec.output = "operator";
      rec.arrays = {Json{{"part", "values"}, {"layout", "analytic"}, {"shape", shape}}};
    } else {
      rec.source = imported(*path);
      if (layout == "csr" || layout == "csc") {
        for (const char* part : {"data", "indices", "indptr"}) {
          const std::string p = *path + "/" + part;
          const FolderStore store(folder);
          rec.arrays.push_back(Json{{"part", part}, {"layout", layout}, {"dtype", zarr_dtype(folder, p)}, {"shape", ArrayReader::open(store, p).shape()},
                                    {"path", p}, {"nnz", number(r, "nnz").value_or(0)}});
        }
      } else {
        const FolderStore store(folder);
        rec.arrays = {Json{{"part", "values"}, {"layout", "dense"}, {"dtype", zarr_dtype(folder, *path)}, {"shape", ArrayReader::open(store, *path).shape()}, {"path", *path}}};
      }
      dropped = dropped || opt_text(r, "method") || opt_text(r, "params_json");
    }
    out.records.push_back(rec);
    out.ids[text(r, "id")] = rec.id();
    ref(r, rec.id());
  }
  if (dropped) out.notes.push_back("stored operators: method and parameters are not kept (the matrix is the operator; a derivation records how one is made)");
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
  // the library's operators, by their row id (every store holds them: ObjectStore::create)
  std::map<std::string, std::string> library;
  for (const auto& op : operations_library().operators) library[op.type.at("library_id").get<std::string>()] = op.id();
  const std::string grid_id = library.at("L-M23");   // a regular grid's positions: point sampling and positions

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
        pos.derivation = Derivation{grid_id, {{"on", {id}}}, Json{{"type", "regular grid"}, {"origin", real(*d, "origin").value_or(0)},
                                                                    {"spacing", real(*d, "spacing").value_or(1)}, {"unit", opt_text(*d, "unit").value_or("")}}, "schema 56"};
        pos.output = "positions";
        pos.type = Json{{"value_structure", "torsor"}, {"number_system", "real"}, {"unit", opt_text(*d, "unit").value_or("")}};
        pos.factors = {Json{{"position", 0}, {"manifold_id", id}, {"degree", 0}}};
        pos.arrays = {Json{{"part", "values"}, {"layout", "analytic"}, {"shape", {n0}}}};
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
  map_selections(db, folder, library, imported, ref, out);
  map_operators(db, folder, library, imported, ref, out);
  return out;
}

namespace {
Json migrate_one(const fs::path& package, const StoreMigration& options) {
  const fs::path file = package / "store.sqlite", building = package / "store.sqlite.building";
  if (fs::exists(file) && !options.replace && !options.dry_run) return Json{{"package", package.string()}, {"status", "has a store"}};
  Database db = Database::open_plain(package / kPackageDatabaseFile, false, true);
  const auto meta = db.one("SELECT value FROM meta WHERE key = 'package_json'");
  const std::string version = meta ? PackageRecord::from_json(Json::parse(text(*meta, "value"))).state() : std::string("unrecorded");
  const Mapped56 m = map_package_56(db, package, version);
  Json report{{"package", package.string()}, {"objects", m.records.size()}, {"names", m.refs.size()}, {"rows", m.ids.size()}, {"notes", m.notes}};
  if (options.dry_run) {
    report["status"] = "would write";
    return report;
  }
  fs::remove(building);
  {
    ObjectStore store = ObjectStore::create(building);
    const auto subject = db.one("SELECT id, name, kind FROM subject LIMIT 1");
    store.add_subject(m.subject_id, text(*subject, "name"), opt_text(*subject, "kind").value_or("subject"));
    for (const auto& a : db.all("SELECT * FROM acquisition ORDER BY id")) {
      Json entities = Json::object();
      for (const char* e : {"ses", "task", "run", "acq", "proc", "split"}) if (const auto v = opt_text(a, e)) entities[e] = *v;
      store.add_acquisition(text(a, "id"), text(a, "subject_id"), text(a, "label"), entities);
    }
    std::set<std::string> ids;
    for (const auto& r : m.records) ids.insert(store.keep(r));
    for (const auto& [scope, name, id] : m.refs) store.set_ref(scope, name, id);
    // checked: every object kept is read back, every name resolves to the object it was last given
    for (const auto& id : ids)
      if (!store.object(id)) throw Error(code::hash_mismatch, building.string() + ": object " + id + " was not kept");
    std::map<std::tuple<std::string, std::string, std::string>, std::string> last;
    for (const auto& [scope, name, id] : m.refs) last[{scope.subject_id, scope.acquisition_id, name}] = id;
    for (const auto& [key, id] : last)
      if (store.resolve(RefScope{std::get<0>(key), std::get<1>(key)}, std::get<2>(key)) != std::optional<std::string>(id))
        throw Error(code::hash_mismatch, building.string() + ": the name '" + std::get<2>(key) + "' does not resolve to its object");
    report["objects_kept"] = ids.size();
    store.close();
  }
  if (fs::exists(file)) fs::rename(file, package / "store.sqlite.replaced");
  fs::rename(building, file);
  report["status"] = "written";
  return report;
}
}  // namespace

Json migrate_store_at(const std::optional<std::string>& package, const std::optional<std::string>& dataset, const std::optional<std::string>& subject,
                      const StoreMigration& options, const std::function<void(const Json&)>& say) {
  if (package && dataset) throw Error(code::invalid_argument, "name a package or a dataset, not both");
  std::vector<fs::path> packages;
  if (package) packages.push_back(*package);
  else if (dataset) {
    const Catalogue c = Catalogue::open(*dataset);
    for (const auto& e : c.entries())
      if (e.status != "replaced" && (!subject || e.name == *subject || e.subject_id == *subject)) packages.push_back(c.package_path(e));
    if (subject && packages.empty()) throw Error(code::not_found, *dataset + ": no subject " + *subject);
  } else {
    throw Error(code::invalid_argument, "name a package, or a dataset (and a subject)");
  }
  Json results = Json::array();
  for (const auto& p : packages) {
    Json r = migrate_one(p, options);
    if (say) say(r);
    results.push_back(r);
  }
  return Json{{"packages", results.size()}, {"results", results}};
}

}  // namespace nxr::io
