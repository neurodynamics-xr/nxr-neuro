#include "nxr/io/classes/object_properties.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>

#include "nxr/core/kunneth.h"
#include "nxr/io/coordinate_axes.h"
#include "nxr/io/errors.h"
#include "nxr/io/object_store.h"
#include "nxr/io/store/orm.h"

namespace nxr::io::classes {
namespace {
template <class T> Json or_null(const std::optional<T>& v) { return v ? Json(*v) : Json(); }
// a JSON value read as a number as SQL's CAST (.. AS REAL) reads it: numbers as they are, text by its leading number, absent as NULL
std::optional<double> real_of(const Json& v) {
  if (v.is_null()) return std::nullopt;
  if (v.is_number()) return v.get<double>();
  if (v.is_boolean()) return v.get<bool>() ? 1.0 : 0.0;
  const std::string s = v.is_string() ? v.get<std::string>() : v.dump();
  return std::strtod(s.c_str(), nullptr);
}
std::optional<std::int64_t> integer_of(const Json& v) {
  if (v.is_number_integer()) return v.get<std::int64_t>();
  const auto r = real_of(v);
  return r ? std::optional<std::int64_t>(static_cast<std::int64_t>(*r)) : std::nullopt;
}
// CAST (.. AS TEXT) of a JSON value
Json text_of(const Json& v) {
  if (v.is_null() || v.is_string()) return v;
  if (v.is_boolean()) return v.get<bool>() ? "1" : "0";
  return v.dump();
}
Json member(const Json& object, const char* key) { return object.is_object() && object.contains(key) ? object.at(key) : Json(); }
std::string cell_of(std::int64_t degree, bool dual) { return std::to_string(degree) + (dual ? "*" : ""); }
Json first_extent(const std::optional<orm::Array>& a) {   // an array's shape[0]
  if (!a) return Json();
  const Json shape = Json::parse(a->shape);
  return shape.is_array() && !shape.empty() ? or_null(integer_of(shape[0])) : Json();
}
std::vector<orm::Factor> factors_in_order(const Database& db, const std::string& id) {
  auto f = orm::factor_key(db, id);
  std::sort(f.begin(), f.end(), [](const auto& a, const auto& b) { return a.position < b.position; });
  return f;
}
}  // namespace
namespace {
Json manifolds_of(const std::vector<orm::Factor>& factors) {
  Json out = Json::array();
  for (const auto& x : factors) out.push_back(x.manifold_id);
  return out;
}

// A MANIFOLD: its cell counts, rank and kind (points, line, curve, graph, surface, tetrahedral), its grid, its positions' frame and unit (its
// degree-0 torsor fields), a regular line's origin and spacing (and a time line's rate), its points' names. nullopt: no manifold row here.
std::optional<Json> manifold_properties(const Database& db, const std::string& id) {
  const auto m = orm::manifold_key(db, id);
  if (!m) return std::nullopt;
  // its positions in the index's order: the first gives the frame and unit, the first made as a regular grid its origin and spacing, the first
  // such in seconds with a positive spacing its rate
  Json coordinate_system, unit, origin, spacing, rate;
  bool positions = false, located = false, timed = false, curve = false, placed = false;
  // one statement through the factor_on index: a manifold carries many fields on its vertices, of which the positions are one or two
  static const std::string kPositions =
      "SELECT p.n_components, p.unit, p.coordinate_system, o.parameters, o.output FROM factor x JOIN field p ON p.object_id = x.object_id "
      "JOIN object o ON o.id = x.object_id "
      "WHERE x.manifold_id = ? AND x.degree = 0 AND p.value_structure = 'torsor'";
  for (const auto& r : db.all(kPositions, {Value(id)})) {
    const std::string field_unit = text(r, "unit");
    curve = curve || integer(r, "n_components") >= 2;
    placed = placed || opt_text(r, "output") == std::optional<std::string>("placement");   // a volume: its lines placed by a voxel-to-mm transform
    if (!positions) {
      positions = true;
      coordinate_system = or_null(opt_text(r, "coordinate_system"));
      unit = field_unit;
    }
    if (located && (timed || field_unit != "s")) continue;
    const auto text_parameters = opt_text(r, "parameters");
    const Json parameters = text_parameters ? Json::parse(*text_parameters) : Json();
    if (member(parameters, "type") != Json("regular grid")) continue;
    const auto step = real_of(member(parameters, "spacing"));
    if (!step) continue;
    if (!located) {
      located = true;
      origin = or_null(real_of(member(parameters, "origin")));
      spacing = *step;
    }
    if (!timed && field_unit == "s" && *step > 0) {
      timed = true;
      rate = 1.0 / *step;
    }
  }
  // the frame its positions are in, as callers name it: {name, unit} (the frame object is imported as "coordinate system <name>")
  if (coordinate_system.is_string()) {
    const auto f = db.one("SELECT import_source FROM object WHERE id = ?", {Value(coordinate_system.get<std::string>())});
    const auto source = f ? opt_text(*f, "import_source") : std::nullopt;
    const std::string path = source ? Json::parse(*source).value("path", std::string()) : std::string();
    const std::string prefix = "coordinate system ";
    if (path.rfind(prefix, 0) == 0) {
      // the name, and the axes a made frame states beside it (` axes RAS`), else those known for the name (SCS is ALS)
      std::string name = path.substr(prefix.size());
      std::optional<std::string> axes;
      if (const auto at = name.find(" axes "); at != std::string::npos) {
        axes = name.substr(at + 6);
        name.resize(at);
      } else {
        std::string lower = name;
        std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        axes = known_axes(lower);
      }
      coordinate_system = Json{{"name", name}, {"unit", unit.is_string() && !unit.get<std::string>().empty() ? unit : Json()}};
      if (axes) coordinate_system["axes"] = *axes;
    }
  }
  // a product (a made product, or a volume's slice) has no kind of its own: what it is, is its factors (Manifold::kind says the same)
  const auto made = db.one("SELECT output FROM object WHERE id = ?", {Value(id)});
  const auto output = made ? opt_text(*made, "output") : std::nullopt;
  const bool product = output == std::optional<std::string>("product") || output == std::optional<std::string>("slice");
  std::string kind = "points";
  if (placed) kind = "volume";   // a lattice of voxels (its cells those of the lattice), not a tetrahedral mesh
  else if (m->rank == 3) kind = "volume";   // a volume cell complex (its topology_kind simplicial): a volume, not a lattice
  else if (m->rank == 2) kind = "surface";
  else if (m->rank == 1) kind = orm::array_key(db, id, "cells_1") ? "graph" : curve ? "curve" : "line";
  const auto g = orm::grid_key(db, id);
  const Json grid_parameters = g ? Json::parse(g->parameters) : Json();
  auto labels = orm::point_label_key(db, id);
  std::sort(labels.begin(), labels.end(), [](const auto& a, const auto& b) { return a.point < b.point; });
  Json names;
  if (!labels.empty()) {
    names = Json::array();
    for (const auto& l : labels) names.push_back(l.name);
  }
  Json n[4];   // its primal cells by degree
  for (const auto& c : orm::cells_key(db, id))
    if (!c.dual) n[c.degree] = c.n;
  Json p;
  p["kind"] = product ? Json() : Json(kind);
  // how it is meshed: a lattice (a placed volume), simplicial (a surface, a tetrahedral mesh), a product, none (points); a line or graph states none here
  p["topology_kind"] = product ? Json("product") : placed ? Json("lattice") : (kind == "volume" || kind == "surface") ? Json("simplicial") : kind == "points" ? Json("none") : Json();
  // a PRODUCT has no row of its own above rank 3 (the cells table's degrees are a factor's): its rank is its factors' added, its Betti numbers theirs by Kunneth
  std::int64_t rank = m->rank;
  std::vector<std::int64_t> derived_betti;
  if (output == std::optional<std::string>("product")) {
    auto inputs = orm::input_key(db, id, "factors");
    std::sort(inputs.begin(), inputs.end(), [](const auto& a, const auto& b) { return a.position < b.position; });
    std::int64_t sum = 0;
    std::vector<std::vector<std::int64_t>> betti_of_factors;
    bool all = !inputs.empty(), all_betti = true;
    for (const auto& in : inputs) {
      const auto k = manifold_properties(db, in.input_id);
      if (!k || !(*k)["rank"].is_number_integer()) { all = false; break; }
      sum += (*k)["rank"].get<std::int64_t>();
      if ((*k)["betti"].is_array()) betti_of_factors.push_back((*k)["betti"].get<std::vector<std::int64_t>>());
      else all_betti = false;
    }
    if (all) {
      rank = sum;
      if (all_betti) derived_betti = nxr::core::kunneth(betti_of_factors);
    }
  }
  p["rank"] = rank;
  p["n_vertices"] = n[0];
  p["n_edges"] = n[1];
  p["n_faces"] = n[2];
  p["n_volumes"] = n[3];
  // its Betti numbers by rank and the Euler characteristic they give, from the homology rows; null when they were not computed (never read from an array)
  const auto betti = derived_betti.empty() ? kept_homology(db, id) : derived_betti;
  p["betti"] = Json();
  p["euler_characteristic"] = Json();
  if (!betti.empty()) {
    std::int64_t chi = 0;
    for (std::size_t k = 0; k < betti.size(); ++k) chi += k % 2 == 0 ? betti[k] : -betti[k];
    p["betti"] = betti;
    p["euler_characteristic"] = chi;
  }
  p["grid"] = g ? Json(g->kind) : Json();
  p["grid_depth"] = g ? Json(g->depth) : Json();
  p["grid_parameters"] = grid_parameters;
  p["measure"] = or_null(real_of(member(grid_parameters, "measure")));
  p["bounding_box"] = member(grid_parameters, "bounding_box");
  // a regular line's extent, from its count, origin and spacing (its samples' dual cells): no array read
  if (kind == "line" && spacing.is_number() && n[0].is_number_integer()) {
    const double h = spacing.get<double>(), o = origin.is_number() ? origin.get<double>() : 0.0, count = static_cast<double>(n[0].get<std::int64_t>());
    if (p["measure"].is_null()) p["measure"] = count * h;
    if (p["bounding_box"].is_null()) p["bounding_box"] = Json{{"min", Json::array({o})}, {"max", Json::array({o + (count - 1) * h})}};
  }
  p["coordinate_system"] = coordinate_system;
  p["unit"] = unit;
  p["origin"] = origin;
  p["spacing"] = spacing;
  p["rate"] = rate;
  p["names"] = names;
  p["lookup"] = !labels.empty() && !positions;   // a LOOKUP TABLE: named points with no positions (a labelling's parts)
  return p;
}

// the value type a field's values are read as
Json value_type_of(const orm::Field& f) {
  if (f.values_in) return "integer";
  const std::string vs = f.value_structure.value_or(""), ns = f.number_system.value_or("");
  const std::int64_t n = f.n_components;
  if (vs == "ordered_vector_space" && ns == "real" && n == 1) return "scalar";
  if (vs == "ordered_group" && ns == "integer" && n == 1) return "integer";
  if (vs == "vector_space" && ns == "complex" && n == 1) return "complex";
  if (vs == "vector_space" && ns == "real" && n == 2) return "vector2";
  if (vs == "vector_space" && ns == "real" && n == 3) return "vector3";
  if (vs == "group" && ns == "real" && n == 4) return "quaternion";
  if (vs == "vector_space" && ns == "real" && n == 9) return "matrix3";
  if (vs == "vector_space" && ns == "complex" && n == 9) return "hermitian3";
  if (vs == "vector_space" && ns == "real" && n > 3) return "features";   // more than three real channels that no fixed type claims (a nine-channel field reads as matrix3)
  if (vs == "torsor") return "position";
  return Json();
}

// A FIELD: its values' structure and value type; its domain (one factor's kind; image or volume for two or three lines; product otherwise), its
// factors, the cell its values sit on, its values array; a time-resolved field's rate and samples (its time line) and channels (the others' points);
// a labelling's names (its lookup table's point labels). The factors' kinds and rates are their manifolds' properties, computed once above.
Json field_properties(const Database& db, const std::string& id) {
  const auto f = orm::field_key(db, id);
  if (!f) throw Error(code::not_found, "no field row for object " + id);
  const auto factors = factors_in_order(db, id);
  std::int64_t degree = 0;
  for (const auto& x : factors) degree += x.degree;
  std::vector<std::pair<const orm::Factor*, Json>> on;   // the factors whose manifold is in this store, with its properties
  for (const auto& x : factors)
    if (auto k = manifold_properties(db, x.manifold_id)) on.emplace_back(&x, std::move(*k));
  std::size_t lines = 0;
  for (const auto& [x, k] : on) lines += k["kind"] == "line";
  Json domain = "product";
  if (on.size() == 1) domain = on[0].second["kind"];
  else if (lines == on.size() && on.size() == 2) domain = "image";
  else if (lines == on.size() && on.size() == 3) domain = "volume";
  std::string cell = "0";
  for (auto it = on.rbegin(); it != on.rend(); ++it)
    if (it->second["kind"] != "line") {
      cell = cell_of(it->first->degree, it->first->dual != 0);
      break;
    }
  Json rate, n_samples, n_channels;
  for (const auto& [x, k] : on)
    if (!k["rate"].is_null()) {
      rate = k["rate"];
      n_samples = k["n_vertices"];
      break;
    }
  if (!rate.is_null()) {
    bool any = false;
    std::int64_t product = 1;
    for (const auto& [x, k] : on)
      if (k["rate"].is_null() && k["n_vertices"].get<std::int64_t>() > 0) {
        any = true;
        product *= k["n_vertices"].get<std::int64_t>();
      }
    if (any) n_channels = product;
  }
  Json names;
  if (f->values_in)
    if (const auto k = manifold_properties(db, *f->values_in)) names = (*k)["names"];
  const auto a = orm::array_key(db, id, "values");
  Json p;
  p["value_structure"] = or_null(f->value_structure);
  p["number_system"] = or_null(f->number_system);
  p["n_components"] = f->n_components;
  p["unit"] = f->unit;
  p["values_in"] = or_null(f->values_in);
  p["coordinate_system"] = or_null(f->coordinate_system);
  p["value_type"] = value_type_of(*f);
  p["n_factors"] = static_cast<std::int64_t>(factors.size());
  p["degree"] = degree;
  p["domain"] = domain;
  p["factors"] = manifolds_of(factors);
  p["cell"] = cell;
  p["data_type"] = a ? or_null(a->dtype) : Json();
  p["layout"] = a ? Json(a->layout) : Json();
  p["nnz"] = a ? or_null(a->nnz) : Json();
  p["shape"] = a ? Json::parse(a->shape) : Json();
  if (!a)
    if (const auto draws = orm::array_key(db, id, "draws"); draws && draws->layout == "factored") {
      // A FACTORED LAYOUT (a cross-spectrum kept as its draws [D x n], with right draws [D x m] when not Hermitian): its values are complex128 [n m], from the rows
      const Json left = Json::parse(draws->shape);
      const auto right = orm::array_key(db, id, "right_draws");
      const Json other = right ? Json::parse(right->shape) : left;
      p["layout"] = "factored";
      p["data_type"] = "complex128";
      // draws [D x n] or [D x F x n] (complex, or with a last axis of two parts): the values are [n m F]
      const auto cells_of = [](const Json& shape, const std::string& dtype) {
        std::vector<std::int64_t> s;
        if (shape.is_array()) for (const auto& v : shape) s.push_back(v.get<std::int64_t>());
        if ((dtype == "float64" || dtype == "float32") && !s.empty() && s.back() == 2) s.pop_back();
        return s;
      };
      const auto l = cells_of(left, draws->dtype.value_or(std::string())), r = right ? cells_of(other, right->dtype.value_or(std::string())) : l;
      if ((l.size() == 2 || l.size() == 3) && r.size() == l.size()) p["shape"] = Json::array({l.back() * r.back() * (l.size() == 3 ? l[1] : 1)});
    }
  p["rate"] = rate;
  p["n_samples"] = n_samples;
  p["n_channels"] = n_channels;
  p["names"] = names;
  return p;
}

// AN OPERATOR: its declaration in the operations library (its toolbox's layer: 0 mathematics, 1 spaces, 2 domain compositions, 3 analyses), its
// two ends (its in_ and out_ columns), its matrix
Json operator_properties(const Database& db, const std::string& id) {
  const auto o = orm::operator_key(db, id);
  if (!o) throw Error(code::not_found, "no operator row for object " + id);
  Json declaration;
  if (o->library_id)
    for (const auto& op : operations_library().operations)
      if (op.at("library_id") == *o->library_id) {
        declaration = op;
        break;
      }
  const Json toolbox = member(declaration, "toolbox");
  const auto t = toolbox.is_string() ? orm::toolbox_key(db, toolbox.get<std::string>()) : std::nullopt;
  const auto end_cell = [](const std::optional<std::int64_t>& degree, const std::optional<std::int64_t>& dual) {
    return degree ? Json(cell_of(*degree, dual.value_or(0) != 0)) : Json();
  };
  auto a = orm::array_key(db, id, "data");   // a sparse matrix's entries, else its dense values
  if (!a) a = orm::array_key(db, id, "values");
  Json n_rows, n_cols;
  if (a && a->part == "values") {
    const Json shape = Json::parse(a->shape);
    if (shape.is_array() && shape.size() == 2) {
      n_rows = or_null(integer_of(shape[0]));
      n_cols = or_null(integer_of(shape[1]));
    }
  }
  Json p;
  p["library_id"] = or_null(o->library_id);
  p["library_name"] = member(declaration, "name");   // the declaration's own name: `name` is the one the object was made or stored under (its row's), never this (#387)
  p["form"] = o->form;
  p["kind"] = o->form;
  p["family"] = member(declaration, "family");
  p["toolbox"] = toolbox;
  p["layer"] = t ? or_null(t->layer) : Json();
  p["maths"] = member(declaration, "maths");
  p["linearity"] = o->linearity;
  p["linear"] = o->linearity == "linear";
  p["in_manifold"] = or_null(o->in_manifold_id);
  p["in_cell"] = end_cell(o->in_degree, o->in_dual);
  p["in_value_structure"] = or_null(o->in_value_structure);
  p["out_manifold"] = or_null(o->out_manifold_id);
  p["out_cell"] = end_cell(o->out_degree, o->out_dual);
  p["out_value_structure"] = or_null(o->out_value_structure);
  p["layout"] = a ? Json(a->layout) : Json();
  p["data_type"] = a ? or_null(a->dtype) : Json();
  p["nnz"] = a ? or_null(a->nnz) : Json();
  p["n_rows"] = n_rows;
  p["n_cols"] = n_cols;
  return p;
}

// A SELECTION: how it is cut (cells: a stored pick; centres: cut at extents around centres, given or found as [start, stop, code] spans; values: a
// stored field's value set), its category, its manifold and factors, the cell and grid level it is read on, its size
Json selection_properties(const Database& db, const orm::Object& object) {
  const auto s = orm::selection_key(db, object.id);
  if (!s) throw Error(code::not_found, "no selection row for object " + object.id);
  auto members = orm::array_key(db, object.id, "members");
  if (members && members->layout == "analytic") members.reset();
  const auto spans = orm::array_key(db, object.id, "spans");
  const bool made = object.operator_id.has_value();
  const Json parameters = made ? Json::parse(*object.parameters) : Json();
  const Json centres = member(parameters, "centres");
  const auto factors = factors_in_order(db, object.id);
  const orm::Factor* first = !factors.empty() && factors[0].position == 0 ? &factors[0] : nullptr;
  Json n_centres = first_extent(spans);
  if (n_centres.is_null() && !centres.is_null()) n_centres = centres.is_array() ? static_cast<std::int64_t>(centres.size()) : std::int64_t(0);
  Json field;
  if (made)
    if (const auto i = orm::input_key(db, object.id, "field", 0)) field = i->input_id;
  Json p;
  p["kind"] = members ? "cells" : (spans || !centres.is_null()) ? "centres" : made ? "values" : "selection";
  p["code"] = or_null(s->code);
  p["lookup"] = or_null(s->lookup);
  const bool product = factors.size() > 1;   // a product's cells of a bidegree: a factor row each; the product itself has no row here
  std::int64_t degree = 0;
  std::string cell;
  for (const auto& x : factors) {
    degree += x.degree;
    cell += (cell.empty() ? "" : ",") + cell_of(x.degree, x.dual != 0);
  }
  p["manifold"] = first && !product ? Json(first->manifold_id) : Json();
  p["degree"] = first ? Json(degree) : Json();
  p["dual"] = first && !product ? Json(first->dual) : Json();
  p["level"] = first && !product ? or_null(first->level) : Json();
  p["cell"] = first ? (product ? cell : cell_of(first->degree, first->dual != 0)) : std::string("0");
  p["factors"] = manifolds_of(factors);
  p["n_elements"] = first_extent(members);
  p["n_centres"] = n_centres;
  p["function"] = text_of(member(parameters, "function"));
  p["centres"] = centres;
  p["extents"] = member(parameters, "extents");
  p["values"] = member(parameters, "values");
  p["unit"] = text_of(member(parameters, "unit"));
  p["field"] = field;
  return p;
}
}  // namespace

// AN OBJECT'S PROPERTIES: its class's attributes, the stored ones from its rows and the derived ones computed here, with its id, class and derivation
Json properties_of(const Database& db, const std::string& id) {
  const auto o = orm::object_key(db, id);
  if (!o) throw Error(code::not_found, "no object " + id + " in the store");
  Json p;
  if (o->class_ == "manifold") {
    auto m = manifold_properties(db, id);
    if (!m) throw Error(code::not_found, "no manifold row for object " + id);
    p = std::move(*m);
  } else if (o->class_ == "field") {
    p = field_properties(db, id);
  } else if (o->class_ == "selection") {
    p = selection_properties(db, *o);
  } else if (o->class_ == "operator") {
    p = operator_properties(db, id);
  } else {
    throw Error(code::invalid_argument, "properties_of: no attributes for class " + o->class_);
  }
  p["id"] = o->id;
  p["class"] = o->class_;
  p["derivation"] = or_null(derivation_id_of(db, id));
  return p;
}

}  // namespace nxr::io::classes
