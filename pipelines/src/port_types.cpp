// THE TYPES OF FOUND VALUES (step_nodes.h: port_of, value_of): a value io found as the type system's typed port, and back. Apart from the steps' nodes, so a program
// that types what it reads (the face's `read subject`, the session) does not link the registry.
#include "nxr/pipelines/step_nodes.h"
#include "nxr/expression/type_json.h"
#include "nxr/geometry/intrinsic_surface.h"
#include "nxr/pipelines/welch_steps.h"
#include "nxr/pipelines/meeg_steps.h"
#include "nxr/pipelines/partition_steps.h"
#include <cmath>
#include <variant>
#include "nxr/core/quantity.h"
#include "nxr/io/errors.h"

namespace nxr::pipelines::expression {

namespace {

namespace ng = nxr::expression;

Json row_json(const nxr::io::Row& r) {
  Json o = Json::object();
  for (const auto& [k, v] : r) {
    if (std::holds_alternative<std::int64_t>(v)) o[k] = std::get<std::int64_t>(v);
    else if (std::holds_alternative<double>(v)) o[k] = std::get<double>(v);
    else if (std::holds_alternative<std::string>(v)) o[k] = std::get<std::string>(v);
    else o[k] = nullptr;
  }
  return o;
}
nxr::io::Row json_row(const Json& o) {
  nxr::io::Row r;
  for (const auto& [k, v] : o.items()) {
    if (v.is_number_integer()) r[k] = v.get<std::int64_t>();
    else if (v.is_number()) r[k] = v.get<double>();
    else if (v.is_string()) r[k] = v.get<std::string>();
    else r[k] = std::monostate{};
  }
  return r;
}

ng::ValueType value_type_of(const Value& v) {
  if (v.complex) return ng::ValueType::complex;
  if (v.value_type == "vector3") return ng::ValueType::vector3;
  if (v.value_type == "quaternion") return ng::ValueType::quaternion;
  if (v.value_type == "hermitian3") return ng::ValueType::hermitian3;
  return ng::ValueType::real;
}
ng::PortClass class_of(const std::string& c) {
  if (c == "field") return ng::PortClass::field;
  if (c == "operator") return ng::PortClass::operator_;
  if (c == "selection") return ng::PortClass::selection;
  if (c == "manifold") return ng::PortClass::manifold;   // a stored manifold is itself (type system section 8): `manifold<name(id)>`, never a constant
  return ng::PortClass::constant;     // a statistic, a measurement, a span set, a labelling: stored constants and results
}


}  // namespace

// THE TYPE OF A STORED VALUE (type system T3): its domain's factors from the rows io describes (name, kind, line role, coordinate system, size), its quantity (a field's kind,
// an operator's kind, a selection's type), an operator's source and target. Only a value whose every factor io described is typed; the others are checked by their nodes' plans.
namespace {
ng::ManifoldKind kind_of_manifold(const std::string& t) {
  // a graph manifold (`tile_network`'s fibre network) is typed a graph, never points (issue #298)
  return t == "line" ? ng::ManifoldKind::line : t == "surface" ? ng::ManifoldKind::surface : t == "curve" ? ng::ManifoldKind::curve : t == "graph" ? ng::ManifoldKind::graph
         : (t == "volume" || t == "image" || t == "tetrahedral") ? ng::ManifoldKind::volume : ng::ManifoldKind::points;
}
std::optional<ng::ManifoldRef> stored_manifold(const Value& v, const std::string& id) {
  if (id.empty() || !v.manifold_facts.contains(id)) return std::nullopt;
  const Json& f = v.manifold_facts[id];
  std::optional<ng::CoordinateSystem> cs;
  if (f.contains("cs")) cs = ng::CoordinateSystem{f["cs"].value("space", std::string()), f["cs"].value("name", std::string()), f["cs"].value("unit", std::string()), f["cs"].value("axes", std::string())};
  // a line's topology comes from the stored topology's kind (io's facts): a rank-1 lattice is a regular path, a path is a path, a circle is a cycle
  const std::string tk = f.value("topology", std::string());
  const ng::Topology topology = f.value("type", std::string()) != "line" ? ng::Topology::none : tk == "circle" ? ng::Topology::cycle : (tk == "lattice" || tk == "path") ? ng::Topology::path : ng::Topology::none;
  // io describes a time line by its role (the coordinate system `clock`, or a unit of seconds): its coordinate is in seconds
  if (f.value("role", std::string()) == "time") { if (!cs) cs = ng::CoordinateSystem{"time", "clock", "s"}; if (cs->unit.empty()) cs->unit = "s"; }
  return ng::manifold_id(f.value("name", std::string()), id, kind_of_manifold(f.value("type", std::string())), cs, f.value("n", std::int64_t(0)), topology);
}
}  // namespace
void typed_from_rows(ng::PortType& t, const Value& v) {
  if (!v.row || v.cls == "statistic" || v.cls == "measurement") return;   // a statistic's type needs its OfType (the axes it was made over): typed by its node's plan
  auto domain = [&](const std::vector<std::string>& ids) -> std::optional<ng::Domain> {
    ng::Domain d;
    for (const auto& id : ids) { const auto m = stored_manifold(v, id); if (!m) return std::nullopt; d.factors.push_back(*m); }
    return d;
  };
  const nxr::io::Row& r = *v.row;
  // THE GAUGE (G6, spec 5.1): a stored tangent quantity carries its gauge record; the port takes its gauge from it. One without a record (the port's signpost gauge) is refused
  // when read: it is recomputed, never converted.
  if (v.cls == "field") {
    const Json pj = Json::parse(nxr::io::opt_text(r, "producer_json").value_or("{}"), nullptr, false);
    const std::string name = nxr::io::text(r, "name"), kind = nxr::io::opt_text(r, "kind").value_or("");
    const int spin = pj.is_object() ? pj.value("spin", 0) : 0;
    const bool tangent = spin != 0 || (pj.is_object() && pj.value("gauge_dependent", false)) || (name.size() > 22 && name.compare(name.size() - 22, 22, "_canonical_gauge_angle") == 0) ||
                         (v.complex && kind.find("connection") != std::string::npos);
    const std::string gauge = pj.is_object() && pj.contains("gauge") && pj["gauge"].is_string() ? pj["gauge"].get<std::string>() : std::string();
    if (tangent && gauge.rfind("geometry-central@", 0) != 0)
      throw nxr::io::Error(nxr::io::code::invalid_argument,
                           name + " is stored in the port's signpost gauge (no gauge record); nxr-neuro now uses geometry-central@" + std::string(nxr::geometry::geometryCentralVersion()) +
                               "/vertex. Recompute it with the pipeline that made it (development data may be recomputed; the old arrays are kept until removed with the format's tools).");
    if (tangent) {
      t.spin = spin;
      t.gauge = gauge + "|" + pj.value("gauge_surface", std::string()) + "|" + (pj.contains("gauge_record") ? pj["gauge_record"].value("fingerprint", std::string()) : std::string());
    }
  }
  if (v.cls == "operator") {
    const auto from = domain({v.manifolds.at(0)}), to = domain({v.manifolds.at(1)});
    if (!from || !to) return;
    t.domain = *from; t.target = *to;
    t.domain.cells = nxr::io::opt_text(r, "from_cell").value_or("0");   // the cells at each end (D92): d0 maps '0' -> '1'; the Hodge-Dirac eigenvectors the line's '0' -> the triangulation's '0+1+2'
    t.target.cells = nxr::io::opt_text(r, "to_cell").value_or("0");
    t.quantity = nxr::io::opt_text(r, "kind").value_or("");
    if (v.facts.contains("transition") && v.facts["transition"].contains("from") && v.facts["transition"].contains("to")) {   // T5: a transition's two systems
      auto cs_of = [](const Json& c) { return ng::CoordinateSystem{c.value("space", std::string()), c.value("name", std::string()), c.value("unit", std::string()), c.value("axes", std::string())}; };
      t.transition = std::make_pair(cs_of(v.facts["transition"]["from"]), cs_of(v.facts["transition"]["to"]));
    }
    const std::string fv = nxr::io::opt_text(r, "from_value_type").value_or("scalar");
    t.from_value = fv == "vector3" ? ng::ValueType::vector3 : fv == "complex" ? ng::ValueType::complex : ng::ValueType::real;
  } else {
    const auto d = domain(v.manifolds);
    if (!d) return;
    t.domain = *d;
    if (v.cls == "field") {
      t.quantity = nxr::io::opt_text(r, "kind").value_or("");
      t.domain.cells = nxr::io::opt_text(r, "cell").value_or("0");           // which cells of its manifold the values lie on (D92)
      if (!nxr::io::is_null(r, "n_components")) t.components = static_cast<int>(nxr::io::integer(r, "n_components"));   // a vertex's components, as stored (a stack of levels included)
    }
    if (v.cls == "selection" || v.cls == "spans" || v.cls == "labelling") {
      std::string ty = nxr::io::opt_text(r, "type").value_or("");
      if (ty == "spans") {                                                  // a stored closed-form tiling of a line (a frame grid, a band's tiles) is read back as spans: its record (params.grid of kind time with a width) says it is one
        const Json pj = Json::parse(nxr::io::opt_text(r, "params_json").value_or("{}"), nullptr, false);
        if (pj.is_object() && pj.contains("grid") && pj["grid"].is_object() && pj["grid"].value("kind", std::string()) == "time" && pj["grid"].contains("width")) ty = "tiling";
      }
      t.quantity = ty;
      ng::SelectionShape sh;
      sh.type = ty; sh.identity = nxr::io::text(r, "id");
      sh.partition = ty == "set" || ty == "ladder" || ty == "spans";
      t.sel = sh;
    }
  }
  // a kind outside the closed vocabulary (an imported map's `PET <tracer>_suvr`): only the QUANTITY is left unset; the value keeps the type its record gives (its manifolds, cell,
  // value type, components, unit, time line), so a node that reads any quantity takes it and one that reads a named quantity refuses it as "of no declared quantity"
  if (!t.quantity.empty() && !ng::is_quantity(t.quantity)) t.quantity.clear();
  t.typed = true;
}

ng::PortType port_of(const Value& v) {
  ng::PortType t;
  t.cls = class_of(v.cls);
  t.value = value_type_of(v);
  t.components = t.value == ng::ValueType::vector3 ? 3 : t.value == ng::ValueType::quaternion ? 4 : t.value == ng::ValueType::hermitian3 ? 6 : 1;   // a vertex's components, as the signatures count them
  if (v.chunked) {
    t.axis = v.facts.value("axis", std::string()) == "frames" ? ng::Axis::frames : ng::Axis::samples;
    if (v.rate > 0) t.sfreq = v.rate;
  }
  if (v.unit) t.unit = *v.unit;
  Json d = Json::object();
  d["cls"] = v.cls;
  d["manifolds"] = v.manifolds;
  d["value_type"] = v.value_type;
  d["complex"] = v.complex;
  d["time"] = v.time ? Json(*v.time) : Json();
  d["rate"] = v.rate;
  d["origin"] = v.origin;
  d["chunked"] = v.chunked;
  d["row"] = v.row ? row_json(*v.row) : Json();
  d["unit"] = v.unit ? Json(*v.unit) : Json();
  d["facts"] = v.facts;
  d["manifold_facts"] = v.manifold_facts;
  t.facts["value"] = std::move(d);
  typed_from_rows(t, v);
  return t;
}

Value value_of(const ng::PortType& t) {
  if (!t.facts.contains("value")) {                                       // what a native node (grouped names) made: described by its port type alone; `facts.cls` names a statistic, a manifold, ...
    Value v;
    v.cls = t.facts.contains("cls") && t.facts["cls"].is_string() ? t.facts["cls"].get<std::string>()
            : t.cls == ng::PortClass::field ? "field" : t.cls == ng::PortClass::operator_ ? "operator" : t.cls == ng::PortClass::constant ? "statistic"
            : t.cls == ng::PortClass::manifold ? "manifold" : "selection";
    v.complex = t.value == ng::ValueType::complex || t.complex_parts;
    v.value_type = t.value == ng::ValueType::vector3 ? "vector3" : t.value == ng::ValueType::quaternion ? "quaternion" : t.value == ng::ValueType::hermitian3 ? "hermitian3" : "scalar";
    v.chunked = t.streamed();
    v.rate = t.sfreq.value_or(0.0);
    if (!t.unit.empty()) v.unit = t.unit;
    v.facts = t.facts;
    // THE AXES a typed node declared (NodeTraits::typed_axes): its domain (an operator's target too) rides with the value, so the runner checks it at preparation and writes its links at the store
    if (t.typed && !t.domain.empty()) {
      v.facts["domain"] = ng::to_json(t.domain);
      if (!t.target.empty()) v.facts["target"] = ng::to_json(t.target);
      v.facts["components"] = t.components;
    }
    if (t.axis == ng::Axis::frames) v.facts["axis"] = "frames";   // a stream a native node made on frames stays on frames for the step that reads it (port_of reads it back)
    return v;
  }
  const Json& d = t.facts.at("value");
  Value v;
  v.cls = d["cls"].get<std::string>();
  v.manifolds = d["manifolds"].get<std::vector<std::string>>();
  v.value_type = d["value_type"].get<std::string>();
  v.complex = d["complex"].get<bool>();
  if (!d["time"].is_null()) v.time = d["time"].get<std::string>();
  v.rate = d["rate"].get<double>();
  v.origin = d["origin"].get<double>();
  v.chunked = d["chunked"].get<bool>();
  if (!d["row"].is_null()) v.row = json_row(d["row"]);
  if (!d["unit"].is_null()) v.unit = d["unit"].get<std::string>();
  v.facts = d["facts"];
  if (d.contains("manifold_facts") && d["manifold_facts"].is_object()) v.manifold_facts = d["manifold_facts"];   // what io described of its manifolds (their sizes), as value_json wrote it
  if (t.axis == ng::Axis::frames && v.chunked) v.facts["axis"] = "frames";   // a native node that retimed a described value (its port copied, its axis set to frames): the port's axis wins
  return v;
}

}  // namespace nxr::pipelines::expression
