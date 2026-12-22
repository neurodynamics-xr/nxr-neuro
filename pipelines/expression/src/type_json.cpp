// nxr-expression — the types as data (type_json.h): the structured JSON form of a type, external node signatures, the compiled graph.
#include "nxr/expression/type_json.h"

#include <algorithm>
#include <memory>
#include <set>
#include <type_traits>
#include <utility>

namespace nxr::expression {

namespace {

// an enum's value from its name (the names `to_string` prints); refused naming what it reads and the valid names
template <class T> struct same_type { using type = T; };   // keeps `name` out of deduction: E is the list's element type (`to_string` is overloaded)
template <class All, class E = std::decay_t<decltype(*std::begin(std::declval<const All&>()))>>
E enum_of(const Json& j, const All& all, const char* (*name)(typename same_type<E>::type), const std::string& what) {
  if (!j.is_string()) refuse(what + ": a name is expected, not " + j.dump());
  const std::string s = j.get<std::string>();
  std::string valid;
  for (const E e : all) {
    if (s == name(e)) return e;
    valid += (valid.empty() ? "" : ", ") + std::string(name(e));
  }
  refuse(what + ": '" + s + "' is not one of " + valid);
}

// EVERY VALUE OF AN ENUM, read from its names: the values are 0, 1, ... in order, and `name` (a switch with no default: a value without a case is a compiler warning)
// returns "?" past the last. One list, the enum's own: the reader below and the schema (`type_schema`) cannot miss a value.
template <class E>
std::vector<E> all_of(const char* (*name)(E)) {
  std::vector<E> out;
  for (int i = 0; std::string(name(static_cast<E>(i))) != "?"; ++i) out.push_back(static_cast<E>(i));
  return out;
}
const std::vector<ValueType>& kValues() { static const auto v = all_of<ValueType>(to_string); return v; }   // made on first use: a reader may run during another file's static initialisation
const std::vector<PortClass>& kClasses() { static const auto v = all_of<PortClass>(to_string); return v; }   // made on first use: a reader may run during another file's static initialisation
const std::vector<Axis>& kAxes() { static const auto v = all_of<Axis>(to_string); return v; }   // made on first use: a reader may run during another file's static initialisation
const std::vector<ManifoldKind>& kKinds() { static const auto v = all_of<ManifoldKind>(to_string); return v; }   // made on first use: a reader may run during another file's static initialisation
const std::vector<Topology>& kTopologies() { static const auto v = all_of<Topology>(to_string); return v; }   // made on first use: a reader may run during another file's static initialisation
constexpr Move kMoves[] = {Move::pointwise, Move::apply, Move::compose, Move::restrict, Move::measure, Move::summarize, Move::detect, Move::make};
constexpr Kind kNodeKinds[] = {Kind::array, Kind::chunk, Kind::accumulate};
constexpr TimeBehaviour kTimes[] = {TimeBehaviour::pointwise, TimeBehaviour::windowed, TimeBehaviour::stateful};
constexpr Precision kPrecisions[] = {Precision::float32, Precision::float64};
constexpr OutputPrecision kOutputs[] = {OutputPrecision::follows_input, OutputPrecision::float64};

const char* form_name(Manifold::Form f) {
  switch (f) {
    case Manifold::Form::id: return "id";
    case Manifold::Form::anonymous: return "anonymous";
    case Manifold::Form::variable: return "variable";
    case Manifold::Form::made: return "made";
    case Manifold::Form::restricted: return "restricted";
    case Manifold::Form::members: return "members";
    case Manifold::Form::derived: return "derived";
  }
  return "?";
}
const std::vector<Manifold::Form>& kForms() { static const auto v = all_of<Manifold::Form>(form_name); return v; }   // made on first use: a reader may run during another file's static initialisation

Json cs_json(const CoordinateSystem& c) {
  Json j{{"space", c.space}, {"name", c.name}, {"unit", c.unit}};
  if (!c.axes.empty()) j["axes"] = c.axes;
  return j;
}
CoordinateSystem cs_of(const Json& j, const std::string& what) {
  if (!j.is_object()) refuse(what + ": a coordinate system is {space, name, unit}");
  return CoordinateSystem{j.value("space", std::string()), j.value("name", std::string()), j.value("unit", std::string()), j.value("axes", std::string())};
}

std::string text_of(const Json& j, const char* key, const std::string& what) {
  if (!j.contains(key)) return {};
  if (!j[key].is_string()) refuse(what + "." + key + ": a string is expected, not " + j[key].dump());
  return j[key].get<std::string>();
}
bool flag_of(const Json& j, const char* key, const std::string& what) {
  if (!j.contains(key)) return false;
  if (!j[key].is_boolean()) refuse(what + "." + key + ": true or false, not " + j[key].dump());
  return j[key].get<bool>();
}

Json selection_json(const SelectionShape& s) {
  Json j{{"type", s.type}, {"partition", s.partition}};
  if (!s.identity.empty()) j["identity"] = s.identity;
  if (!s.detected_over.empty()) j["detected_over"] = s.detected_over;
  return j;
}

}  // namespace

// ───────────────────────────────────────────── manifolds, domains, resolutions ─────────────────────────────────────────────

Json to_json(const ManifoldRef& m) {
  if (!m) return nullptr;
  Json j = Json::object();
  j["form"] = form_name(m->form);
  if (!m->key.empty()) j["key"] = m->key;
  if (!m->label.empty()) j["label"] = m->label;
  if (m->form != Manifold::Form::variable || m->kinded) j["kind"] = to_string(m->kind);   // a variable names a kind only when it is restricted to one
  if (m->topology != Topology::none) j["topology"] = to_string(m->topology);
  if (m->cs) j["coordinate_system"] = cs_json(*m->cs);
  if (m->n > 0) j["n"] = m->n;
  if (m->spacing) j["spacing"] = *m->spacing;
  if (m->origin) j["origin"] = *m->origin;
  if (m->rate) j["rate"] = *m->rate;
  if (const std::string u = m->form == Manifold::Form::variable ? m->unit : coordinate_unit(*m); !u.empty() && (m->kind == ManifoldKind::line || m->form == Manifold::Form::variable)) j["unit"] = u;
  if (m->samples) j["samples"] = true;
  if (m->made_from) {
    Json f{{"relation", m->made_from->relation}};
    if (m->made_from->of) f["of"] = to_json(m->made_from->of);
    j["made_from"] = f;
  }
  if (m->of) j["of"] = to_json(m->of);
  if (!m->by.empty()) j["by"] = m->by;
  if (m->irregular) j["irregular"] = true;
  if (m->rest) j["rest"] = true;
  if (m->subsume) j["subsume"] = true;
  j["text"] = print(m);
  return j;
}

ManifoldRef manifold_from_json(const Json& j) {
  if (j.is_string()) return parse_manifold(j.get<std::string>());
  if (!j.is_object()) refuse("manifold: an object or its printed form, not " + j.dump());
  const std::string w = "manifold " + j.value("text", j.dump());
  Manifold m;
  m.form = j.contains("form") ? enum_of(j["form"], kForms(), form_name, w + ".form") : Manifold::Form::id;
  m.key = text_of(j, "key", w);
  m.label = text_of(j, "label", w);
  if (j.contains("kind")) { m.kind = enum_of(j["kind"], kKinds(), static_cast<const char* (*)(ManifoldKind)>(to_string), w + ".kind"); m.kinded = m.form == Manifold::Form::variable; }
  else if (m.form == Manifold::Form::members) m.kind = ManifoldKind::members;
  if (j.contains("role"))
    refuse(w + ".role: a line has no role (spec time-as-a-mesh). Say what the manifold is: `topology` (path | cycle), `unit` (a variable's: the unit its line's coordinate must be in, \"s\" for time), "
                "`samples` (true: raw samples, not tiled from another line) and `made_from` ({\"relation\": \"tiled\" | \"transform\", \"of\": <line>})");
  if (j.contains("topology")) m.topology = enum_of(j["topology"], kTopologies(), static_cast<const char* (*)(Topology)>(to_string), w + ".topology");
  m.samples = flag_of(j, "samples", w);
  if (j.contains("made_from") && !j["made_from"].is_null()) {
    const Json& f = j["made_from"];
    if (!f.is_object() || !f.contains("relation") || !f["relation"].is_string()) refuse(w + ".made_from: {\"relation\": \"tiled\" | \"transform\", \"of\": <line>}");
    m.made_from = MadeFrom{f["relation"].get<std::string>(), f.contains("of") && !f["of"].is_null() ? manifold_from_json(f["of"]) : ManifoldRef()};
  }
  if (j.contains("coordinate_system") && !j["coordinate_system"].is_null()) m.cs = cs_of(j["coordinate_system"], w + ".coordinate_system");
  if (j.contains("n")) m.n = j["n"].get<std::int64_t>();
  if (j.contains("spacing") && !j["spacing"].is_null()) m.spacing = j["spacing"].get<double>();
  if (j.contains("origin") && !j["origin"].is_null()) m.origin = j["origin"].get<double>();
  if (j.contains("rate") && !j["rate"].is_null()) m.rate = j["rate"].get<double>();
  m.unit = text_of(j, "unit", w);
  if (j.contains("of") && !j["of"].is_null()) m.of = manifold_from_json(j["of"]);
  m.by = text_of(j, "by", w);
  m.irregular = flag_of(j, "irregular", w);
  m.rest = flag_of(j, "rest", w);
  m.subsume = flag_of(j, "subsume", w);
  if ((m.form == Manifold::Form::restricted || m.form == Manifold::Form::derived) && !m.of) refuse(w + ": a " + form_name(m.form) + " manifold names what it is `of`");
  if ((m.form == Manifold::Form::restricted || m.form == Manifold::Form::members) && m.by.empty()) refuse(w + ": a " + form_name(m.form) + " manifold names the selection it is `by`");
  if (m.form != Manifold::Form::members && m.form != Manifold::Form::restricted && m.key.empty()) refuse(w + ": a " + form_name(m.form) + " manifold has a `key`");
  return std::make_shared<const Manifold>(std::move(m));
}

Json to_json(const Domain& d) {
  Json f = Json::array();
  for (const auto& m : d.factors) f.push_back(to_json(m));
  return Json{{"factors", f}, {"cells", d.cells}};
}
Domain domain_from_json(const Json& j) {
  Domain d;
  if (j.is_string()) {   // the printed form of a domain: its factors joined by " × "
    const std::string s = j.get<std::string>();
    std::size_t a = 0;
    for (;;) {
      const std::size_t b = s.find(" × ", a);
      d.factors.push_back(parse_manifold(s.substr(a, b == std::string::npos ? std::string::npos : b - a)));
      if (b == std::string::npos) break;
      a = b + std::string(" × ").size();
    }
    return d;
  }
  if (j.is_array()) { for (const auto& f : j) d.factors.push_back(manifold_from_json(f)); return d; }
  if (!j.is_object() || !j.contains("factors") || !j["factors"].is_array()) refuse("domain: {factors: [...], cells}, a list of factors, or its printed form; not " + j.dump());
  for (const auto& f : j["factors"]) d.factors.push_back(manifold_from_json(f));
  if (j.contains("cells")) d.cells = j["cells"].get<std::string>();
  return d;
}

Json to_json(const Resolution& r) {
  Json j = Json::object();
  if (r.band) j["band"] = Json::array({(*r.band)[0], (*r.band)[1]});
  if (!r.band_shape.empty()) j["band_shape"] = r.band_shape;
  if (!r.ladder.empty()) j["ladder"] = r.ladder;
  if (!r.levels.empty()) j["levels"] = r.levels;
  if (!r.spatial_shape.empty()) j["spatial_shape"] = r.spatial_shape;
  return j;
}
Resolution resolution_from_json(const Json& j) {
  Resolution r;
  if (j.is_null()) return r;
  if (!j.is_object()) refuse("resolution: {band, band_shape, ladder, levels, spatial_shape}, not " + j.dump());
  if (j.contains("band") && !j["band"].is_null()) {
    const Json& b = j["band"];
    if (!b.is_array() || b.size() != 2 || !b[0].is_number() || !b[1].is_number()) refuse("resolution.band: [low, high] in Hz, not " + b.dump());
    r.band = std::array<double, 2>{b[0].get<double>(), b[1].get<double>()};
  }
  r.band_shape = text_of(j, "band_shape", "resolution");
  r.ladder = text_of(j, "ladder", "resolution");
  if (j.contains("levels")) r.levels = j["levels"].get<std::vector<int>>();
  r.spatial_shape = text_of(j, "spatial_shape", "resolution");
  return r;
}

// ───────────────────────────────────────────── a type ─────────────────────────────────────────────

Json to_json(const PortType& t) {
  Json j = Json::object();
  j["class"] = to_string(t.cls);
  j["value"] = to_string(t.value);
  j["complex_parts"] = t.complex_parts;
  j["components"] = t.components;
  j["domain"] = to_json(t.domain);
  if (!t.target.empty()) j["target"] = to_json(t.target);
  if (t.cls == PortClass::operator_) j["from_value"] = to_string(t.from_value);
  j["axis"] = to_string(t.axis);
  j["streamed"] = t.streamed();
  if (t.sfreq) j["sfreq"] = *t.sfreq;
  if (t.rows > 0) j["rows"] = t.rows;
  j["quantity"] = t.quantity;
  j["unit"] = t.unit;
  if (!t.res.empty() || !t.res.band_shape.empty() || !t.res.spatial_shape.empty()) j["resolution"] = to_json(t.res);
  j["nonlinear"] = t.nonlinear;
  if (t.spin != 0) j["spin"] = t.spin;
  if (!t.gauge.empty()) j["gauge"] = t.gauge;
  if (t.sel) j["selection"] = selection_json(*t.sel);
  if (t.of) j["of"] = Json{{"quantity", t.of->quantity}, {"resolution", to_json(t.of->res)}, {"domain", to_json(t.of->on)}};
  if (t.transition) j["transition"] = Json{{"from", cs_json(t.transition->first)}, {"to", cs_json(t.transition->second)}};
  j["typed"] = t.typed;
  j["text"] = print(t);
  return j;
}

PortType port_type_from_json(const Json& j) {
  if (j.is_string()) return parse_type(j.get<std::string>());
  if (!j.is_object()) refuse("type: an object or its printed form, not " + j.dump());
  const std::string w = "type " + j.value("text", std::string("(structured)"));
  PortType t;
  t.typed = j.contains("typed") ? j["typed"].get<bool>() : true;
  if (j.contains("class")) t.cls = enum_of(j["class"], kClasses(), static_cast<const char* (*)(PortClass)>(to_string), w + ".class");
  if (j.contains("value")) t.value = enum_of(j["value"], kValues(), static_cast<const char* (*)(ValueType)>(to_string), w + ".value");
  t.complex_parts = flag_of(j, "complex_parts", w);
  if (j.contains("components")) t.components = j["components"].get<int>();
  if (j.contains("domain")) t.domain = domain_from_json(j["domain"]);
  if (j.contains("target")) t.target = domain_from_json(j["target"]);
  if (j.contains("from_value")) t.from_value = enum_of(j["from_value"], kValues(), static_cast<const char* (*)(ValueType)>(to_string), w + ".from_value");
  if (j.contains("axis")) t.axis = enum_of(j["axis"], kAxes(), static_cast<const char* (*)(Axis)>(to_string), w + ".axis");
  else if (flag_of(j, "streamed", w)) t.axis = Axis::samples;
  if (j.contains("sfreq") && !j["sfreq"].is_null()) t.sfreq = j["sfreq"].get<double>();
  if (j.contains("rows")) t.rows = j["rows"].get<std::int64_t>();
  t.quantity = text_of(j, "quantity", w);
  t.unit = text_of(j, "unit", w);
  if (j.contains("resolution")) t.res = resolution_from_json(j["resolution"]);
  t.nonlinear = flag_of(j, "nonlinear", w);
  if (j.contains("spin")) t.spin = j["spin"].get<int>();
  t.gauge = text_of(j, "gauge", w);
  if (j.contains("selection") && !j["selection"].is_null()) {
    const Json& s = j["selection"];
    t.sel = SelectionShape{text_of(s, "type", w + ".selection"), flag_of(s, "partition", w + ".selection"), text_of(s, "identity", w + ".selection"), text_of(s, "detected_over", w + ".selection")};
  }
  if (j.contains("of") && !j["of"].is_null()) {
    const Json& o = j["of"];
    t.of = OfType{text_of(o, "quantity", w + ".of"), o.contains("resolution") ? resolution_from_json(o["resolution"]) : Resolution{}, o.contains("domain") ? domain_from_json(o["domain"]) : Domain{}};
  }
  if (j.contains("transition") && !j["transition"].is_null())
    t.transition = std::make_pair(cs_of(j["transition"].value("from", Json()), w + ".transition.from"), cs_of(j["transition"].value("to", Json()), w + ".transition.to"));
  return t;
}

// ───────────────────────────────────────────── external nodes ─────────────────────────────────────────────

NodeSpec external_node(const Json& j) {
  if (!j.is_object() || !j.contains("name") || !j["name"].is_string() || j["name"].get<std::string>().empty()) refuse("an external node is an object with a `name`: " + j.dump());
  const std::string name = j["name"].get<std::string>();
  const std::string w = "external node " + name;
  static const std::set<std::string> keys = {"name", "kind", "move", "description", "inputs", "outputs", "parameters", "time", "window_rule", "computes_in", "output_precision"};
  for (const auto& [k, _] : j.items()) if (!keys.count(k)) refuse(w + ": unknown key '" + k + "'");

  NodeSpec n;
  n.name = name;
  n.description = j.value("description", std::string("declared by the caller (compile only)"));
  n.matches = "declared by the caller: no implementation in nxr-neuro";
  n.kind = j.contains("kind") ? enum_of(j["kind"], kNodeKinds, static_cast<const char* (*)(Kind)>(to_string), w + ".kind") : Kind::array;
  n.traits = node_traits(j.contains("time") ? enum_of(j["time"], kTimes, static_cast<const char* (*)(TimeBehaviour)>(to_string), w + ".time") : TimeBehaviour::pointwise,
                         j.contains("computes_in") ? enum_of(j["computes_in"], kPrecisions, static_cast<const char* (*)(Precision)>(to_string), w + ".computes_in") : Precision::float64,
                         j.contains("output_precision") ? enum_of(j["output_precision"], kOutputs, static_cast<const char* (*)(OutputPrecision)>(to_string), w + ".output_precision") : OutputPrecision::follows_input,
                         "declared by the caller (an external signature): checked by compile, never run here", j.value("window_rule", std::string()));

  Signature sg = sig(j.contains("move") ? enum_of(j["move"], kMoves, to_string, w + ".move") : Move::pointwise);
  if (n.kind == Kind::accumulate) sg.accumulating();
  // what the patterns cannot say, checked in refine: a variable bound only to a manifold of one kind; a port's components
  std::map<std::string, ManifoldKind> var_kind;
  std::map<std::string, int> components;
  auto factors = [&](const Json& list, const std::string& where) {
    if (!list.is_array()) refuse(where + ": a list of manifolds (patterns)");
    std::vector<ManifoldRef> f;
    for (const auto& x : list) {
      ManifoldRef m = manifold_from_json(x);
      if (m->form == Manifold::Form::variable && x.is_object() && x.contains("kind")) var_kind[m->key] = m->kind;
      f.push_back(std::move(m));
    }
    return f;
  };
  const Json ins = j.value("inputs", Json::array());
  if (!ins.is_array()) refuse(w + ".inputs: a list of ports");
  for (const auto& p : ins) {
    if (!p.is_object() || !p.contains("port") || !p["port"].is_string()) refuse(w + ".inputs: each port is {port: name, class, on, value, ...}");
    const std::string port = p["port"].get<std::string>();
    const std::string pw = w + ".inputs." + port;
    static const std::set<std::string> pkeys = {"port", "class", "on", "to", "value", "streamed", "linear", "optional", "over", "quantity", "hint", "components", "meaning"};
    for (const auto& [k, _] : p.items()) if (!pkeys.count(k)) refuse(pw + ": unknown key '" + k + "'");
    InPat pat;
    if (p.contains("class") && !(p["class"].is_string() && p["class"] == "any")) pat.cls = enum_of(p["class"], kClasses(), static_cast<const char* (*)(PortClass)>(to_string), pw + ".class");
    if (p.contains("on")) { pat.dom.factors = factors(p["on"], pw + ".on"); pat.dom.cells = ""; pat.has_dom = true; }
    if (p.contains("to")) { pat.target.factors = factors(p["to"], pw + ".to"); pat.target.cells = ""; pat.has_target = true; }
    if (p.contains("value")) {
      const Json v = p["value"].is_array() ? p["value"] : Json::array({p["value"]});
      for (const auto& x : v) pat.values.push_back(enum_of(x, kValues(), static_cast<const char* (*)(ValueType)>(to_string), pw + ".value"));
    }
    pat.is_streamed = flag_of(p, "streamed", pw);
    pat.is_linear = flag_of(p, "linear", pw);
    pat.is_optional = flag_of(p, "optional", pw);
    pat.is_over = flag_of(p, "over", pw);
    if (p.contains("quantity")) pat.quantity_in = p["quantity"].is_array() ? p["quantity"].get<std::vector<std::string>>() : std::vector<std::string>{p["quantity"].get<std::string>()};
    pat.hint = text_of(p, "hint", pw);
    if (p.contains("components")) components[port] = p["components"].get<int>();
    sg.in(port, pat);
    n.inputs.push_back(PortSpec{port, p.value("meaning", std::string()), pat.is_optional});
  }
  const Json outs = j.value("outputs", Json::array());
  if (!outs.is_array()) refuse(w + ".outputs: a list of ports");
  for (const auto& p : outs) {
    if (!p.is_object() || !p.contains("port") || !p["port"].is_string()) refuse(w + ".outputs: each port is {port: name, like, class, on, value, ...}");
    const std::string port = p["port"].get<std::string>();
    const std::string pw = w + ".outputs." + port;
    static const std::set<std::string> okeys = {"port", "like", "class", "on", "to", "value", "quantity", "nonlinear", "meaning"};
    for (const auto& [k, _] : p.items()) if (!okeys.count(k)) refuse(pw + ": unknown key '" + k + "'");
    OutPat o = p.contains("like") ? like(text_of(p, "like", pw)) : OutPat{};
    if (p.contains("class")) o.as(enum_of(p["class"], kClasses(), static_cast<const char* (*)(PortClass)>(to_string), pw + ".class"));
    if (!p.contains("like") && !p.contains("class")) refuse(pw + ": an output is `like` an input port or of a `class`");
    if (p.contains("on")) o.on(factors(p["on"], pw + ".on"));
    if (p.contains("to")) o.onto(factors(p["to"], pw + ".to"));
    if (p.contains("value")) o.with_value(enum_of(p["value"], kValues(), static_cast<const char* (*)(ValueType)>(to_string), pw + ".value"));
    if (p.contains("quantity")) o.with_quantity(text_of(p, "quantity", pw));
    if (flag_of(p, "nonlinear", pw)) o.non_linear();
    sg.out(port, o);
    n.outputs.push_back(PortSpec{port, p.value("meaning", std::string()), false});
  }
  const Json params = j.value("parameters", Json::array());
  if (!params.is_array()) refuse(w + ".parameters: a list of {name, default, meaning, unit, choices}");
  for (const auto& p : params) {
    if (!p.is_object() || !p.contains("name") || !p["name"].is_string()) refuse(w + ".parameters: each is {name, default, meaning, unit, choices}");
    ParamSpec ps;
    ps.name = p["name"].get<std::string>();
    ps.def = p.value("default", Json());
    ps.meaning = p.value("meaning", std::string());
    ps.unit = p.value("unit", std::string("-"));
    if (p.contains("choices")) ps.choices = p["choices"].get<std::vector<std::string>>();
    ps.optional = p.value("optional", false);
    n.parameters.push_back(std::move(ps));
  }
  if (!var_kind.empty() || !components.empty())
    sg.refine([var_kind, components](Unified& u, const Json&) {
      for (const auto& [v, kind] : var_kind) {
        const auto it = u.bind.vars.find(v);
        if (it == u.bind.vars.end() || !it->second || it->second->kind == kind) continue;
        for (const auto& [port, _] : u.in)                                       // the first port that bound it, for the message
          for (const auto& f : u.in.at(port).domain.factors)
            if (same(f, it->second)) u.fail(port, "its manifold " + print(f) + " is " + to_string(f->kind) + "; this node takes a " + to_string(kind) + " (" + v + ")");
        u.fail(u.in.begin()->first, "the manifold " + v + " = " + print(it->second) + " is " + to_string(it->second->kind) + "; this node takes a " + to_string(kind));
      }
      for (const auto& [port, c] : components)
        if (u.has(port) && u.type(port).components != c)
          u.fail(port, "has " + std::to_string(u.type(port).components) + " component(s) a vertex; this node reads " + std::to_string(c));
    });
  try { sg.validate(name); } catch (const std::invalid_argument& e) { refuse(w + ": " + e.what()); }
  n.signature = std::move(sg);

  // the node has no implementation: it is checked (its plan refuses an input the type system does not type), never run
  const std::string never = "the node " + name + " is declared by the caller (an external signature): nxr-neuro checks it (`compile`) and never runs it";
  n.plan = [name](const Types& in, const Json&) {
    for (const auto& [port, t] : in)
      if (!t.typed) refuse("port `" + port + "`: the value has no type in the type system's terms; " + name + " is declared by its signature alone, so its inputs must be typed");
    return Planned{};
  };
  if (n.kind == Kind::array) n.run = [never](const std::any&, const Arrays&) -> Arrays { refuse(never); };
  if (n.kind == Kind::chunk && n.traits.time != TimeBehaviour::stateful) n.chunk = [never](const std::any&, const Blocks&, std::int64_t, const Place&) -> Blocks { refuse(never); };
  if (n.kind == Kind::accumulate || n.traits.time == TimeBehaviour::stateful) {
    n.start = [never](const std::any&) -> std::any { refuse(never); };
    n.step = [never](const std::any&, std::any, const Blocks&, std::int64_t, const Place&) -> std::pair<Blocks, std::any> { refuse(never); };
  }
  if (n.kind == Kind::accumulate) n.finish = [never](const std::any&, std::any) -> Arrays { refuse(never); };
  return n;
}

std::vector<NodeSpec> external_nodes(const Json& doc) {
  const Json list = doc.is_object() && doc.contains("nodes") ? doc["nodes"] : doc;
  if (!list.is_array()) refuse("external signatures: {\"nodes\": [...]} or a list of nodes");
  std::vector<NodeSpec> out;
  std::set<std::string> seen;
  for (const auto& j : list) {
    NodeSpec n = external_node(j);
    if (!seen.insert(n.name).second) refuse("external signatures: the node " + n.name + " is declared twice");
    out.push_back(std::move(n));
  }
  return out;
}

// ───────────────────────────────────────────── the compiled graph ─────────────────────────────────────────────

namespace {

struct NodeRow { std::string label, section, node; std::map<std::string, std::string> in, out; Json row; };

Json assemble(const std::string& name, const Json& parameters, const std::vector<std::string>& inputs, const std::vector<std::string>& outputs, const Types& values,
              const std::vector<NodeRow>& rows) {
  Json in = Json::array(), out = Json::array(), nodes = Json::array(), edges = Json::array(), vals = Json::object();
  for (const auto& i : inputs) in.push_back(Json{{"name", i}, {"type", to_json(values.at(i))}});
  std::map<std::string, std::pair<std::size_t, std::string>> made;   // value -> (node index, its port)
  for (std::size_t k = 0; k < rows.size(); ++k) {
    const NodeRow& r = rows[k];
    for (const auto& [port, value] : r.in) {
      Json from = made.count(value) ? Json{{"node", made.at(value).first}, {"port", made.at(value).second}} : Json{{"input", value}};
      edges.push_back(Json{{"from", from}, {"value", value}, {"to", Json{{"node", k}, {"port", port}}}});
    }
    for (const auto& [port, value] : r.out) made[value] = {k, port};
    Json n = r.row;
    n["index"] = k;
    nodes.push_back(n);
  }
  for (const auto& [v, t] : values) vals[v] = to_json(t);
  for (const auto& o : outputs) out.push_back(Json{{"name", o}, {"type", to_json(values.at(o))}});
  return Json{{"name", name}, {"parameters", parameters}, {"inputs", in}, {"nodes", nodes}, {"edges", edges}, {"values", vals}, {"outputs", out}};
}

}  // namespace

Json compiled_json(const Checked& c) {
  std::vector<NodeRow> rows;
  for (const auto& n : c.nodes) {
    NodeRow r;
    r.in = n.in; r.out = n.out;
    Json row{{"label", n.label}, {"section", to_string(n.section)}, {"node", n.spec->name}, {"kind", to_string(n.spec->kind)}, {"time", to_string(n.spec->traits.time)},
             {"parameters", n.params}, {"in", n.in}, {"out", n.out}};
    if (n.section == Section::chunks) { row["overlap"] = n.planned.overlap; row["keep"] = n.keep; }
    r.row = std::move(row);
    rows.push_back(std::move(r));
  }
  Json j = assemble(c.name, c.parameters, c.inputs, c.outputs, c.values, rows);
  j["overlap"] = c.overlap;
  j["align"] = c.align;
  j["retime"] = c.retime ? Json(c.nodes[c.loop[*c.retime]].label) : Json();
  return j;
}

Json compiled_json(const Expression& g, const TypedExpression& typed, const Json& params, const std::function<const Signature*(const std::string&)>& signatures) {
  Json resolved = Json::object();
  for (const auto& [k, v] : g.parameters.items()) resolved[k] = v.is_object() && v.contains("default") ? v["default"] : v;
  if (params.is_object()) for (const auto& [k, v] : params.items()) resolved[k] = v;
  std::vector<NodeRow> rows;
  auto add = [&](const std::vector<Use>& uses, Section s) {
    for (std::size_t i = 0; i < uses.size(); ++i) {
      const Use& u = uses[i];
      NodeRow r;
      r.in = u.in;
      Json with = Json::object();
      for (const auto& [k, v] : u.with.items())
        with[k] = v.is_string() && !v.get<std::string>().empty() && v.get<std::string>()[0] == '$' && resolved.contains(v.get<std::string>().substr(1)) ? resolved[v.get<std::string>().substr(1)] : v;
      // the output ports in the order the use names them, as `type_check` pairs them (a node that makes a part of its outputs by a parameter: outputs_for)
      if (const Signature* sg = signatures(u.node)) {
        const NodeSpec* spec = registry().find(u.node);
        const std::vector<std::string> only = spec && spec->outputs_for ? spec->outputs_for(u.with) : std::vector<std::string>();
        std::size_t k = 0;
        for (const auto& [port, _] : sg->outputs) {
          if (spec && spec->outputs_for && std::find(only.begin(), only.end(), port) == only.end()) continue;
          if (k < u.out.size()) r.out[port] = u.out[k++];
        }
      }
      r.row = Json{{"label", std::string(to_string(s)) + "[" + std::to_string(i) + "] " + u.node}, {"section", to_string(s)}, {"node", u.node}, {"parameters", with}, {"in", u.in}, {"out", r.out}};
      rows.push_back(std::move(r));
    }
  };
  add(g.before, Section::before);
  add(g.chunks, Section::chunks);
  add(g.after, Section::after);
  Json j = assemble(g.name, resolved, g.inputs, g.outputs, typed.values, rows);
  j["overlap"] = nullptr;
  j["align"] = nullptr;
  j["retime"] = nullptr;
  return j;
}

// ───────────────────────────────────────────── the type system as a schema ─────────────────────────────────────────────

namespace {

// each value's meaning: a switch with no default, so a value added to an enum without a meaning is a compiler warning (and the schema's test refuses an empty one)
const char* meaning(ValueType v) {
  switch (v) {
    case ValueType::real: return "a real number";
    case ValueType::complex: return "a complex number: an analytic signal on a time line, a tangent value on a surface";
    case ValueType::vector3: return "a vector of three real components in the ambient space (gauge-free)";
    case ValueType::quaternion: return "a quaternion: four real components";
    case ValueType::hermitian3: return "a 3 x 3 Hermitian matrix (a tensor of the three source orientations)";
    case ValueType::monogenic: return "the monogenic signal: a scalar and its Riesz parts";
    case ValueType::integer: return "a whole number: an index, a count, a label";
  }
  return "";
}
const char* meaning(PortClass c) {
  switch (c) {
    case PortClass::field: return "values on a manifold, one per element of its cells (a product's factors in axis order)";
    case PortClass::operator_: return "a linear map from the values on one manifold (domain: its source) to the values on another (target)";
    case PortClass::selection: return "elements, spans or members of a manifold: a point, spans, indices, a kernel, a set, a ladder, a tiling";
    case PortClass::partition: return "a selection whose members are disjoint and cover the manifold, defined before data";
    case PortClass::constant: return "a value fixed before data, carried as an array";
    case PortClass::measurement: return "one value per member of a partition (domain: its member set)";
    case PortClass::statistic: return "what is computed from members or across subjects (of: the quantity, resolution and domain before the reduction)";
    case PortClass::manifold: return "a manifold itself: a mesh, a line, a point set, a graph (domain: the manifold)";
  }
  return "";
}
const char* meaning(Axis a) {
  switch (a) {
    case Axis::none: return "an array outside the chunk loop, or a value made once per block on a line the node made";
    case Axis::samples: return "a stream of the recording's samples, read block by block inside the loop";
    case Axis::frames: return "a stream of frames, after a retiming node";
    case Axis::members: return "one value per member of a selection";
  }
  return "";
}
const char* meaning(ManifoldKind k) {
  switch (k) {
    case ManifoldKind::points: return "a set of points (sensors, channels)";
    case ManifoldKind::line: return "a 1-D mesh with a topology and a coordinate (time, frequency, eigenvalue)";
    case ManifoldKind::surface: return "a triangulated surface (a cortex, a scalp, a sensor surface)";
    case ManifoldKind::volume: return "a volume (an MRI grid)";
    case ManifoldKind::curve: return "curves in space (fibres)";
    case ManifoldKind::graph: return "a graph of nodes and edges";
    case ManifoldKind::members: return "the member set of a partition (not a stored manifold)";
  }
  return "";
}
const char* meaning(Topology t) {
  switch (t) {
    case Topology::none: return "not a line, or not recorded";
    case Topology::path: return "an open line: a recording's samples, a one-sided spectrum";
    case Topology::cycle: return "a periodic line: a phase, a circular window";
  }
  return "";
}
const char* meaning(Manifold::Form f) {
  switch (f) {
    case Manifold::Form::id: return "a stored manifold, by its id (key)";
    case Manifold::Form::anonymous: return "an array's manifold handed to compute: equal only to itself (key: its number)";
    case Manifold::Form::variable: return "a node signature's variable, bound by unification (key: its name); never left in a checked graph";
    case Manifold::Form::made: return "made by a node in this graph (key: <use>.<output>), e.g. a frequency line";
    case Manifold::Form::restricted: return "`of` restricted to the elements of the selection `by`";
    case Manifold::Form::members: return "the member set of the partition `by` (not a stored manifold)";
    case Manifold::Form::derived: return "a stored manifold related to `of` by the relation named in key (glued: the glued surface of a cortex)";
  }
  return "";
}

template <class E>
Json enum_schema(const std::string& description, const std::vector<E>& all, const char* (*name)(E)) {
  Json one = Json::array();
  for (const E e : all) one.push_back(Json{{"const", name(e)}, {"description", meaning(e)}});
  return Json{{"description", description}, {"type", "string"}, {"oneOf", one}};
}
Json ref(const std::string& def) { return Json{{"$ref", "#/$defs/" + def}}; }
Json text(const std::string& description) { return Json{{"type", "string"}, {"description", description}}; }
Json colormap_name() { Json j = text("the name of a built-in colormap of the atlas (the host resolves it)"); j["minLength"] = 1; return j; }
Json flag(const std::string& description) { return Json{{"type", "boolean"}, {"description", description}}; }
Json number(const std::string& description) { return Json{{"type", "number"}, {"description", description}}; }
Json whole(const std::string& description) { return Json{{"type", "integer"}, {"description", description}}; }
Json described(Json j, const std::string& description) { j["description"] = description; return j; }
Json object(const std::string& description, Json properties, Json required) {
  return Json{{"type", "object"}, {"description", description}, {"properties", std::move(properties)}, {"required", std::move(required)}, {"additionalProperties", false}};
}

}  // namespace

Json type_schema() {
  Json quantity = Json::array({""});
  for (const auto& q : quantities()) quantity.push_back(q);
  const Json cs = object("a chart on a space, with a unit: two manifolds are comparable in position only when their systems are of one space",
                         Json{{"space", text("the space (head, time, frequency, ...)")}, {"name", text("the chart's name (scs, clock, hz, ...)")}, {"unit", text("the unit of a coordinate (m, s, Hz)")},
                              {"axes", text("a frame of the head: the directions of x, y and z, three of R/L, A/P, S/I (ALS: SCS; RAS: scanner, NCS, MNI)")}},
                         Json::array({"space", "name", "unit"}));
  Json defs = Json::object();
  defs["class"] = enum_schema("what a value is: the four classes (field, operator, selection, manifold) and what the type system adds", kClasses(), static_cast<const char* (*)(PortClass)>(to_string));
  defs["value_type"] = enum_schema("the number type of one element's value", kValues(), static_cast<const char* (*)(ValueType)>(to_string));
  defs["axis"] = enum_schema("where a value lies in a run", kAxes(), static_cast<const char* (*)(Axis)>(to_string));
  defs["manifold_kind"] = enum_schema("what kind of manifold it is", kKinds(), static_cast<const char* (*)(ManifoldKind)>(to_string));
  defs["topology"] = enum_schema("a line's topology", kTopologies(), static_cast<const char* (*)(Topology)>(to_string));
  defs["manifold_form"] = enum_schema("which manifold a term names, known or not yet known", kForms(), form_name);
  defs["quantity"] = Json{{"type", "string"},
                          {"description", "the closed vocabulary of quantities: a field's kind (what its values are), a measurement's or a statistic's measure, an operator's kind, a selection's type; "
                                          "empty: not set (a stored kind outside the vocabulary leaves it unset)"},
                          {"enum", quantity}};
  defs["coordinate_system"] = cs;
  defs["resolution"] = object("what a value is band-limited to, or what a ladder's level resolves (the level is the band)",
                              Json{{"band", Json{{"type", "array"}, {"description", "[low, high] in Hz"}, {"prefixItems", Json::array({Json{{"type", "number"}}, Json{{"type", "number"}}})}, {"minItems", 2}, {"maxItems", 2}}},
                                   {"band_shape", text("the time filter's shape (morlet, meyer)")},
                                   {"ladder", text("the spatial ladder's identity")},
                                   {"levels", Json{{"type", "array"}, {"items", Json{{"type", "integer"}}}, {"description", "one level, or a stack of levels (the value's components)"}}},
                                   {"spatial_shape", text("the spatial filter's shape (mexhat, meyer)")}},
                              Json::array());
  defs["selection"] = object("a selection's shape: what its members are",
                             Json{{"type", text("point, span, spans, indices, kernel, set, ladder or tiling")},
                                  {"partition", flag("true: a grid that partitions the manifold, defined before data, with its hierarchy in closed form; false: an irregular selection (events, scouts, atlases)")},
                                  {"identity", text("a stored id, or <use>.<output> for one the graph makes")},
                                  {"detected_over", text("detected events: the identity of the partition whose members they were found on")}},
                             Json::array({"type", "partition"}));
  defs["manifold"] = object("a manifold as a term: which manifold, known or not yet known. A line has no role: a 1-D mesh with a topology, a coordinate and, when made from another line, made_from",
                            Json{{"form", ref("manifold_form")},
                                 {"key", text("the id, the anonymous number, the variable's name, <use>.<output>, or the relation's name")},
                                 {"label", text("what kind of thing it is, for a person: cortex, sensors, time, frames")},
                                 {"kind", described(ref("manifold_kind"), "its kind; a variable names one only when it binds only that kind")},
                                 {"topology", described(ref("topology"), "a line's topology (absent: none); a variable's: the topology it accepts")},
                                 {"coordinate_system", ref("coordinate_system")},
                                 {"n", whole("its vertices (absent: not known before data)")},
                                 {"spacing", number("a closed-form line's spacing")},
                                 {"origin", number("a made line: the coordinate of vertex 0")},
                                 {"rate", number("a made line: the sampling rate (Hz) of the line it was made from; spacing = rate / the block's samples")},
                                 {"unit", text("a line's coordinate unit; a variable's: the unit its line's coordinate must be in")},
                                 {"measure", number("its total measure (a surface's area, a volume's volume, a curve's or line's length, a weighted graph's total weight), "
                                                    "in its coordinate system's unit to the power of its rank: metadata, recorded when it is added")},
                                 {"bounding_box", object("the min and max of each coordinate, in its coordinate system and unit: metadata, recorded when it is added",
                                                         Json{{"min", Json{{"type", "array"}, {"items", Json{{"type", "number"}}}}}, {"max", Json{{"type", "array"}, {"items", Json{{"type", "number"}}}}}},
                                                         Json::array({"min", "max"}))},
                                 {"samples", flag("a variable that binds only a line not tiled from another line (raw samples)")},
                                 {"made_from", object("how a line was made from another line", Json{{"relation", text("tiled (a frame line) or transform (a frequency line)")}, {"of", ref("manifold")}},
                                                      Json::array({"relation"}))},
                                 {"of", described(ref("manifold"), "restricted, derived: the manifold it is of")},
                                 {"by", text("restricted, members: the selection's identity")},
                                 {"irregular", flag("members of an irregular selection: a statistic across them is a summary, never a level roll-up")},
                                 {"rest", flag("a variable standing for all the other factors of a domain")},
                                 {"subsume", flag("a variable at an operator's source that also accepts a restriction of what it is bound to")},
                                 {"text", text("the printed form")}},
                            Json::array({"form", "text"}));
  defs["domain"] = object("where values lie: a product's factors in axis order, and the rank of the cells of each",
                          Json{{"factors", Json{{"type", "array"}, {"items", ref("manifold")}}},
                               {"cells", text("the rank of each factor's cells, joined by commas: 0 vertices, 1 edges, 2 faces (\"0\", \"1,0\")")}},
                          Json::array({"factors", "cells"}));
  defs["type"] = object("what a value carries, known before any data flows: what a port carries, and the type of a stored node",
                        Json{{"class", ref("class")},
                             {"value", described(ref("value_type"), "the number type it holds (an operator: the one it makes)")},
                             {"complex_parts", flag("a vector3, quaternion, ... carrying an imaginary part (a complex scalar is value complex)")},
                             {"components", whole("an element's components (3 for vector3) times a stack of levels")},
                             {"domain", described(ref("domain"), "field, measurement: where the values lie; selection: what it indexes; statistic: its axes; manifold: itself; operator: its source")},
                             {"target", described(ref("domain"), "an operator's target")},
                             {"from_value", described(ref("value_type"), "an operator: the number type it reads")},
                             {"axis", ref("axis")},
                             {"streamed", flag("flows block by block (axis samples or frames)")},
                             {"sfreq", number("Hz: the sampling rate of samples, the frame rate of frames")},
                             {"rows", whole("elements (channels, vertices, members), a vertex's components consecutive")},
                             {"quantity", described(ref("quantity"), "field: what the values are; measurement, statistic: the measure; operator: its kind; selection: its type")},
                             {"unit", text("SI, as stored")},
                             {"resolution", ref("resolution")},
                             {"nonlinear", flag("made by a non-linear node: a linear map may not follow")},
                             {"spin", whole("0 a scalar, 1 a tangent vector, n an n-RoSy, -1 a conjugate (absent: 0)")},
                             {"gauge", text("the gauge of a tangent value (absent for a scalar and for an embedded vector3)")},
                             {"selection", ref("selection")},
                             {"of", object("a statistic: what it is of, before the reduction", Json{{"quantity", ref("quantity")}, {"resolution", ref("resolution")}, {"domain", ref("domain")}},
                                           Json::array({"quantity", "resolution", "domain"}))},
                             {"transition", object("an operator of kind transition: a change of coordinate system within one space", Json{{"from", ref("coordinate_system")}, {"to", ref("coordinate_system")}},
                                                   Json::array({"from", "to"}))},
                             {"typed", flag("the type system's members are filled")},
                             {"text", text("the printed form, the one messages use")}},
                        Json::array({"class", "value", "complex_parts", "components", "domain", "axis", "streamed", "quantity", "unit", "nonlinear", "typed", "text"}));
  // THE GRID'S MODE (which of a manifold's tree levels are its grid's levels; switched at any time by a session's set_grid_mode; a result computed per cell
  // records it) and THE SESSION's state and operations (nxr/session/session.h): their forms are here, beside the types, so every client reads one definition
  auto one_of = [](const std::string& description, std::vector<std::pair<const char*, const char*>> values, const char* dflt) {
    Json one = Json::array();
    for (const auto& [v, m] : values) one.push_back(Json{{"const", v}, {"description", m}});
    return Json{{"type", "string"}, {"description", description}, {"oneOf", one}, {"default", dflt}};
  };
  auto nullable = [](Json j) { return Json{{"oneOf", Json::array({Json{{"type", "null"}}, std::move(j)})}}; };
  auto texts = [](const std::string& description) { return Json{{"type", "array"}, {"items", Json{{"type", "string"}}}, {"description", description}}; };
  auto count = [](const char* description) { return Json{{"type", "integer"}, {"minimum", 0}, {"default", 0}, {"description", description}}; };
  defs["grid_mode"] = object(
      "the grid's mode: which levels of a manifold's one tree are its grid's levels (every mode nests, covers, is ordered and scaled; one order serves them all); "
      "switched at any time, never a global setting",
      Json{{"kind", one_of("how the levels step", {{"dyadic", "grid cells divide by `ratio` from one level to the next (a log axis; constant Q in time)"},
                                                     {"uniform", "one level of equal grid cells (a linear axis; constant bandwidth): the tree's level nearest the grid cell size"}}, "dyadic")},
           {"ratio", Json{{"type", "integer"}, {"minimum", 2}, {"default", 2},
                          {"description", "dyadic: the ratio of cell counts between neighbouring levels, a power of two (2: every level of the tree, the starting mode; 4: every second)"}}},
           {"grid_cell_vertices", count("uniform: the grid cells' size in vertices (0: not set)")},
           {"grid_cell_samples", count("uniform: the grid cells' size in samples (0: not set)")}},
      Json::array({"kind", "ratio", "grid_cell_vertices", "grid_cell_samples"}));
  defs["grid_mode"]["default"] = Json{{"kind", "dyadic"}, {"ratio", 2}, {"grid_cell_vertices", 0}, {"grid_cell_samples", 0}};
  // THE DISPLAY LAYERS AND THEIR LOOKS (nxr/session/session.h): ported from the Cortical Flow Studio's document (its Layer and Look); the looks of the grid, the
  // address and the heading are the few keys the Studio has no look for. Every property has its default: a look set in part is merged over them.
  auto value_or_null = [&](Json j, const std::string& description) { Json n = nullable(std::move(j)); n["description"] = description; n["default"] = nullptr; return n; };
  auto with_default = [](Json j, Json d) { j["default"] = std::move(d); return j; };
  auto bounded = [](const std::string& description, double lo, std::optional<double> hi, Json d) {
    Json j{{"type", "number"}, {"description", description}, {"minimum", lo}, {"default", std::move(d)}};
    if (hi) j["maximum"] = *hi;
    return j;
  };
  auto choice = [&](const std::string& description, std::vector<std::pair<const char*, const char*>> values, const char* dflt) { return one_of(description, std::move(values), dflt); };
  auto hex = [&](const std::string& description) { Json j = text(description + " (#rrggbb)"); j["pattern"] = "^#[0-9a-fA-F]{6}$"; return j; };
  auto colour = [&](const std::string& description, const char* dflt) { return with_default(hex(description), dflt); };
  auto open_look = [](const std::string& description, Json properties) { return Json{{"type", "object"}, {"description", description}, {"properties", std::move(properties)}, {"required", Json::array()}, {"additionalProperties", false}}; };
  defs["field_form"] = Json{{"type", "string"}, {"description", "a form of a field: a read of it drawn in a display layer's slot (real: f; complex: |v|, the divergences and curls, v, Jv; "
                                                                "quaternion: |x_t|, |q|, n.x, w, the divergences and curls, x_t, x)"},
                            {"enum", Json::array({"f", "abs", "div", "curl", "div_tan", "div_3d", "div_curv", "div_2H", "curl_tan", "curl_3d", "curl_curv", "v", "Jv", "speed", "absq", "nx", "w", "xt", "x"})}};
  defs["look"] = open_look(
      "how ONE form of a field is drawn: a scalar form its colormap and range, a vector form its arrows or streaks",
      Json{{"cmap", value_or_null(colormap_name(), "the colormap (null: by sign: signed coolwarm, unsigned magma, arrows turbo)")},
           {"range", with_default(open_look("the colour range", Json{{"mode", choice("how the range is set", {{"auto", "from the values"}, {"fixed", "lo and hi"}, {"symmetric", "plus and minus the largest magnitude"}}, "auto")},
                                                                   {"lo", with_default(number("the low end (the form's unit)"), 0)}, {"hi", with_default(number("the high end (the form's unit)"), 1)}}),
                                  Json{{"mode", "auto"}, {"lo", 0}, {"hi", 1}})},
           {"mm", bounded("an arrow's length (mm)", 0, std::nullopt, 4)},
           {"unit", with_default(flag("every arrow the same length"), false)},
           {"solid", value_or_null(hex("a colour"), "one colour for every arrow (null: by amplitude or direction)")},
           {"head_mm", value_or_null(Json{{"type", "number"}, {"minimum", 0}}, "a fixed arrow head's length (mm); only the shaft follows mm (null or 0: the glyph scales whole)")},
           {"shaft_mm", value_or_null(Json{{"type", "number"}, {"minimum", 0}}, "the shaft's width (mm) with a fixed head (null: in proportion to the head)")},
           {"anchor", choice("where an arrow sits on its vertex", {{"center", "its middle"}, {"tail", "its tail"}, {"surface", "never inside the cortex: the tail on the surface outward, the head inward"}}, "center")},
           {"opacity", bounded("the colour's opacity over the cortex (0 to 1)", 0, 1.0, 1)},
           {"stride", value_or_null(Json{{"type", "integer"}, {"minimum", 0}}, "arrows only at the centres of the tiles of the surface ladder's level l (null: every vertex)")},
           {"by", choice("what a vector form's arrows are coloured by", {{"amplitude", "the vector's length through cmap"}, {"direction", "its direction: the wheel (complex), the sphere (quaternion)"}}, "amplitude")},
           {"wheel", with_default(open_look("the wheel a tangent direction is coloured on", Json{{"turn", with_default(number("the hue offset (degrees): where angle 0 falls"), 0)}}), Json{{"turn", 0}})},
           {"sphere", with_default(open_look("the sphere a 3-D direction is coloured on",
                                             Json{{"convention", choice("the convention", {{"normal", "the normal map's RGB"}, {"azimuth-elevation", "hue by azimuth, brightness by elevation"},
                                                                                            {"axial", "as azimuth-elevation with v and -v alike"}}, "normal")}}),
                                   Json{{"convention", "normal"}})},
           {"contours", with_default(open_look("isolines over the form",
                                               Json{{"on", with_default(flag("drawn"), false)},
                                                    {"by", choice("how they are placed", {{"count", "count lines over the range"}, {"step", "one line every step"}, {"halfMax", "one line at half the frame's maximum"}}, "count")},
                                                    {"count", with_default(Json{{"type", "integer"}, {"minimum", 1}, {"description", "lines over the range"}}, 10)},
                                                    {"step", bounded("the step (the form's unit)", 0, std::nullopt, 0.1)},
                                                    {"ink", choice("the line's ink", {{"dark", "dark"}, {"light", "light"}}, "dark")},
                                                    {"width", bounded("the line's width (px)", 0, std::nullopt, 1.5)},
                                                    {"bands", with_default(flag("the fill banded"), false)}}),
                                     Json{{"on", false}, {"by", "count"}, {"count", 10}, {"step", 0.1}, {"ink", "dark"}, {"width", 1.5}, {"bands", false}})},
           {"gate", with_default(open_look("the value gate: [lo, hi] in the form's unit, the inside or the outside kept",
                                           Json{{"on", with_default(flag("applied"), false)},
                                                {"lo", with_default(number("the low bound"), 0.5)}, {"hi", with_default(number("the high bound"), 1)},
                                                {"keep", choice("what is kept", {{"inside", "inside [lo, hi]"}, {"outside", "outside it"}}, "inside")},
                                                {"rest", choice("the rest", {{"faint", "the surface's own colour"}, {"hidden", "not drawn"}, {"feather", "fading into the cortex from each bound"}}, "faint")},
                                                {"feather", value_or_null(Json{{"type", "number"}, {"minimum", 0}}, "rest feather: the fade's width in the form's unit (null: 0.1 of the colour range)")}}),
                                 Json{{"on", false}, {"lo", 0.5}, {"hi", 1}, {"keep", "inside"}, {"rest", "faint"}, {"feather", nullptr}})},
           {"lic", with_default(open_look("a vector form drawn as streaks (line integral convolution)",
                                          Json{{"style", choice("how the vectors are drawn", {{"arrows", "arrows"}, {"lic", "streaks"}}, "arrows")},
                                               {"animate", with_default(flag("the streaks animated"), false)},
                                               {"steps", with_default(Json{{"type", "integer"}, {"minimum", 1}, {"description", "the steps a streak walks each way"}}, 20)},
                                               {"accumulate_ms", bounded("accumulated over this many ms of the recording (0: each frame its own)", 0, std::nullopt, 0)},
                                               {"lowpass_hz", bounded("the field low-passed at this many Hz of the recording's time (0: as it is)", 0, std::nullopt, 0)},
                                               {"tint", with_default(flag("tinted by the field's size"), true)},
                                               {"fade", with_default(flag("faded where it is small"), true)},
                                               {"by", value_or_null(Json{{"type", "string"}, {"enum", Json::array({"size", "curl", "div", "lift"})}}, "the scalar the streaks are coloured by (null: the size)")},
                                               {"cmap", value_or_null(colormap_name(), "the streaks' colormap (null: the form's own)")},
                                               {"gain", bounded("the contrast: a gain on the reference", 0, std::nullopt, 1)},
                                               {"reference", value_or_null(number("a fixed reference"), "a fixed reference (null: the running 95th percentile)")}}),
                                Json{{"style", "arrows"}, {"animate", false}, {"steps", 20}, {"accumulate_ms", 0}, {"lowpass_hz", 0}, {"tint", true}, {"fade", true}, {"by", nullptr}, {"cmap", nullptr},
                                     {"gain", 1}, {"reference", nullptr}})},
           {"resolution", with_default(open_look("a scalar form's resolution",
                                                 Json{{"mode", choice("where it is drawn", {{"follow", "as the active selection asks"}, {"vertices", "every vertex"}, {"bands", "a level set's bands"}, {"tiles", "the tiles of `level`"}}, "follow")},
                                                      {"level", with_default(Json{{"type", "integer"}, {"minimum", 0}, {"description", "the tower's level"}}, 0)},
                                                      {"reduce", choice("the reduction over a tile", {{"mean", "mean"}, {"max", "maximum"}, {"rms", "root mean square"}}, "mean")}}),
                                       Json{{"mode", "follow"}, {"level", 0}, {"reduce", "mean"}})},
           {"relief", with_default(flag("the tiles raised"), false)},
           {"borders", with_default(flag("the tiles' borders drawn"), false)}});
  defs["surface_look"] = open_look("how a manifold itself is drawn (the Background): its curvature",
                                   Json{{"cmap", value_or_null(colormap_name(), "the curvature's colormap (null: the host's)")},
                                        {"tint", value_or_null(hex("a colour"), "one colour (null: the curvature)")}});
  defs["selection_look"] = open_look("how a selection is drawn: its members as a region or dots",
                                     Json{{"tint", colour("the region's colour", "#4c9be8")}, {"ink", colour("the outline's ink", "#000000")}, {"width", bounded("the outline's width (px)", 0, std::nullopt, 1)},
                                          {"fill", bounded("the region's opacity (0 to 1)", 0, 1.0, 0.5)}, {"dots", bounded("a member point's size (px; 0: a region, no dots)", 0, std::nullopt, 0)}});
  defs["labelling_look"] = open_look("how a labelling is drawn: one colour a label",
                                     Json{{"scheme", value_or_null(text("a scheme's id"), "the scheme (null: the labelling's own colours)")}, {"opacity", bounded("its opacity (0 to 1)", 0, 1.0, 1)}});
  defs["grid_look"] = open_look("how the grid's cells are drawn at the display layer's level",
                                Json{{"ink", colour("the borders' ink", "#000000")}, {"width", bounded("the borders' width (px)", 0, std::nullopt, 1)},
                                     {"neighbours", with_default(flag("the addressed cell's neighbours shown"), true)}, {"fill", bounded("the addressed cell's fill opacity (0 to 1)", 0, 1.0, 0.3)}});
  defs["address_look"] = open_look("how the address is drawn: the addressed cell and its anchor vertex",
                                   Json{{"ink", colour("its ink", "#ff3b30")}, {"size", bounded("the anchor's size (px)", 0, std::nullopt, 8)}});
  defs["group_look"] = open_look("how a group is drawn: as its members are", Json::object());
  // the lookup language's chain code -> measured value -> colour: the measured values' colormap and range (the look's own range)
  defs["measurement_look"] = open_look("how measurements are drawn: each member's cells coloured by its measured value through the labelling's codes",
                                       Json{{"cmap", value_or_null(colormap_name(), "the colormap (null: by sign: signed coolwarm, unsigned magma)")},
                                            {"range", defs["look"]["properties"]["range"]},
                                            {"opacity", bounded("its opacity (0 to 1)", 0, 1.0, 1)}});
  defs["heading_look"] = open_look("how the heading is drawn: the dial at the anchor, and what is traced from it",
                                   Json{{"ink", colour("its ink", "#ff3b30")}, {"length", bounded("the dial's length (mm)", 0, std::nullopt, 10)},
                                        {"trace", choice("what is traced from the anchor", {{"none", "nothing"}, {"geodesic", "the geodesic along the heading"}, {"field", "the field preset's field line"}}, "none")}});
  defs["display_layer"] = object(
      "a display layer: what the Stage draws (`shows`, by id) and how (its looks), shared by every copy",
      Json{{"id", text("its id (a UUIDv7 made by the proposing copy)")},
           {"shows", object("what it draws",
                            Json{{"kind", choice("what kind of thing", {{"field", "a field's forms: colour (scalar slot), arrows or streaks (vector slot)"}, {"selection", "a selection's members"},
                                                                        {"labelling", "a labelling, one colour a label"}, {"grid", "a manifold's grid cells at a level, the addressed one and its neighbours"},
                                                                        {"address", "the session's address"}, {"heading", "the session's heading"}, {"surface", "a manifold itself (the Background)"},
                                                                        {"group", "a group of display layers (its members name it as their `group`), drawn as they are"},
                                                                        {"measurement", "measurements of a labelling's members, drawn through its codes (code -> value -> colour)"}}, "field")},
                                 {"object", nullable(text("the field, selection, labelling or measurements drawn, by id"))},
                                 {"manifold", nullable(text("grid, surface: the manifold, by id"))},
                                 {"level", nullable(Json{{"type", "integer"}, {"minimum", 0}, {"description", "grid: the space level drawn"}})}},
                            Json::array({"kind", "object", "manifold", "level"}))},
           {"name", text("its label in the stack")},
           {"visible", flag("drawn")},
           {"opacity", Json{{"type", "number"}, {"minimum", 0}, {"maximum", 1}, {"description", "its opacity in the stack (0 to 1)"}}},
           {"mask", nullable(text("a selection truncating it, by id"))},
           {"slots", object("which form of a field is drawn in each slot (null: none)", Json{{"scalar", nullable(ref("field_form"))}, {"vector", nullable(ref("field_form"))}}, Json::array({"scalar", "vector"}))},
           {"looks", Json{{"type", "object"}, {"description", "field: one look a form, by form id ($defs.look); every other kind: its one look under \"\" ($defs.<kind>_look)"}}},
           {"params", Json{{"type", "object"}, {"description", "what made it, as parameters (a tool's centre, radius): free-form"}}},
           {"made_by", nullable(text("what made what it shows: the tool or operation (an atom, a paint stroke, an effect, a mask mode's output); absent or null: a stored object shown as it is"))},
           {"derived_from", Json{{"type", "array"}, {"items", Json{{"type", "string"}}}, {"description", "the display layers it was derived from, by id (an effect's source, a mask mode's field and selection); absent: none"}}},
           {"group", nullable(text("the group display layer it belongs to, by id; absent or null: the stack's top level"))}},
      Json::array({"id", "shows", "name", "visible", "opacity", "mask", "slots", "looks", "params"}));
  defs["session_operation"] = object(
      "one change to a session's state: proposed by a copy, numbered and applied (or refused) by the copy that orders them, logged",
      Json{{"sequence", whole("its number in the session's order (0 while only proposed)")},
           {"origin", text("the copy that proposed it (a UUIDv7 a copy)")},
           {"name", Json{{"type", "string"}, {"description", "the operation"},
                         {"enum", Json::array({"open_subject", "close_subject", "make_selection", "combine_selections", "select", "store", "set_address", "address_coarser",
                                               "address_finer", "address_move", "address_level", "set_grid_mode", "store_grid_tree", "seek", "set_rate", "play", "pause", "set_loop", "set_span", "set_clip_span", "set_cell_span",
                                               "undo", "redo", "set_navigation_preset", "set_heading", "turn_left", "turn_right", "step_forward", "step_backward",
                                               "add_display_layer", "remove_display_layer", "update_display_layer", "set_visible", "move_display_layer", "set_look", "set_slot",
                                               "set_active_display_layer", "release", "eigensolve", "filterbank_design", "exterior_calculus", "parametric", "slice", "register_affine", "carry_by_transition", "repair_white_pial", "repair_shells", "check_shells", "thickness", "interpolate_sensors", "fit_sphere", "homology", "lattice_fourier", "lattice_bank", "lattice_symmetric_eigen", "lattice_argmax_levels", "lattice_monogenic", "lattice_clip", "sheet_position", "sheet_width", "cross_spectrum", "product_swap", "diagonal_pullback", "phase_current", "near_diagonal", "product_gain", "product_laplacian", "product_complex", "cross_spectrum_band", "mode_power", "flow_split", "standing_patterns", "run", "lattice_gain", "lattice_fill", "lattice_conduction", "lattice_biot_savart", "lattice_read_points", "lattice_streamlines", "lattice_tetrahedra", "eigenmode_gain", "noise_field", "delta_field", "recording_spectrum", "filterbank_analysis", "restrict_to_path", "seed_row", "edge_vectors", "log_map", "restrict_to_mesh", "volume_calculus", "expand_labelling", "volume_conduction", "volume_read_points", "volume_biot_savart", "volume_streamlines", "volume_seeds", "run_stored_composition", "surface_fit", "surface_regrow", "surface_noncrossing", "surface_facing_gaps", "surface_crossings", "inion_from_landmarks", "eeg_montage_1005", "spectral.mode_analysis", "carry_ends", "connection_weights", "end_connectome", "end_gate", "fiber_ends", "fiber_lengths", "graph_hodge_dirac_eigensolve", "largest_component", "nearest_vertex", "partition_counts", "point_set_mesh", "prune_below", "registration_match", "smooth_memberships", "correlation", "principal_components", "feature_table", "identification", "identification_curve", "spectral_feature", "connectome_feature", "aperiodic_fit", "zero_lag_mixing", "filter_gain", "good_channels_of_type", "good_channels", "montage_labels", "speed_spectrum", "source_planes", "apply_to_spectra", "spectrum_power", "sign_flip_consistency", "welch_psd", "covariance", "welch_cross_spectrum", "reduce_over_pieces"})},
                         {"$comment", "eigensolve, filterbank_design and exterior_calculus MAKE OPERATORS (manifold operations, family manifold-op): its proposal names its made objects' ids in arguments.made ({role: id}); the copy that orders the operations computes them and lists them in `arrays`, so every other copy receives them whole and computes nothing. parametric (L-M26 triangulated lattice, L-M27 icosahedral subdivision) makes one surface manifold: the cells of `domain` ({lattice: {vertices: [nu, nv], origin, spacing, periodic: [along u, along v] (booleans, off by default: true glues that axis's last row to its first, so the axis keeps `vertices` distinct vertices, its period is vertices x spacing, and periodic along both is a closed torus, along one a cylinder)}} in coordinates u v, or {icosahedral: {subdivisions}} on the unit sphere in coordinates x y z) with `positions`, three formulas of the domain's coordinates, evaluated once on the CPU; optional `coordinate_system` and `name`: its id is the derivation's (the same domain and formulas, the same id; made.surface). slice ({volume, axis, index}) makes a volume's slice (a restriction, L-M14): the two factor lines (made.first_line, made.second_line), the slice manifold (made.manifold: their product placed in millimetres, carrying what it is the slice of) and the restriction operator from the volume to it (made.operator); every id is derived from the volume, the axis and the index. register_affine ({moving, template, brain: fields on volumes, the brain on the template's lattice, and the options of the affine registration L-M28: levels, iterations, learning_rate, foreground, start_pitches, start_rises, head_level, max_cut, each stated back in the derivation with its default}) makes the transition (made.transition: an operator of layout transition from the template volume's millimetres to the moving volume's, one affine [3 x 4]) and the record (made.record, a manifold of one point, with the scalar fields made.loss, made.start_pitch, made.start_rise and made.cut_fraction); it is refused, naming cut_fraction, when more than max_cut of the template's brain lies outside the moving volume's head; its ids are derived from the inputs and the options. carry_by_transition ({transition: an operator of layout transition, surfaces: surface manifolds in its from volume's millimetres, field: a field on its from volume's lattice, interpolation nearest or trilinear with no default, fill 0, level to make a mask}) makes the surfaces (surface_0, surface_1, ...) and the field (field) carried into its to volume; its ids are derived from the inputs and the options. repair_white_pial ({white, pial: surface manifolds of one topology, gap (no default), max_rounds, smoothing_times, smoothing_rings, share, least, step_share, tolerance, move_tolerance, max_steps, stall_steps, gap_within_surface (true: the gap within each surface too; false: between the white and the pial only), band (1e-6, relative: a pair started within it of the gap counts as at the gap and keeps it), resolution (0: a distance below which a pair is not brought closer at all)}) makes the repaired surfaces (made.white, made.pial: a pair with nothing to repair as it was; otherwise the white untangled (its crossing patch smoothed for each of smoothing_times in turn, grown by smoothing_rings rings, when averaging leaves crossings), the pial regrown from it and both flowed back toward the inputs under the non-crossing barrier with the gap as separation) and the record (made.record, a manifold of one point, with the scalar fields made.white_crossing_before, pial_crossing_before, white_outside_before, pial_inside_before, white_pial_crossing_before (faces crossing the other surface) and the same five _after, untangle_rounds, smoothing_time (0: none), smoothed_vertices, fold_time, fold_vertices, offset (0: nothing repaired), steps, held, reached, mean_moved and largest_moved); its ids are derived from the inputs and the options. repair_shells ({shells: the ids of at least two closed surface manifolds, innermost first, each with its own faces, gap (no default: a number for every neighbouring pair, or a list with one for each), max_rounds, max_passes}; L-M29) makes the repaired shells (made.shell_0, made.shell_1, ...: every vertex of an inner shell at least the gap inside the next, every vertex of an outer at least the gap outside the inner; an edge to an edge is not guaranteed) and the record (made.record, a manifold of one point, with the scalar fields made.passes, made.settled and the totals made.self_crossing_before, crossing_before, nesting_violations_before, within_gap_before, least_gap_before and the same five _after). check_shells ({shells, gap}; L-M29) measures them and moves nothing: the record has, for each shell i, made.shell_i_closed, shell_i_b0, shell_i_b1, shell_i_b2 (the Betti numbers), shell_i_self_crossing, shell_i_boundary_edges, shell_i_nonmanifold_edges and, for each neighbouring pair k, made.pair_k_crossing, pair_k_inner_not_inside, pair_k_outer_not_outside, pair_k_within_gap, pair_k_vertex_gap and pair_k_least_gap (exact, edge to edge included); the ids of both are derived from the inputs and the options. thickness ({white, pial: surface manifolds of one topology, cap (no default)}) makes the cortex's thickness (made.thickness: a scalar field on the pial's vertices, the mean of the distance from each white vertex to the pial and from the pial vertex to the white, capped at cap, in the positions' unit); its id is derived from the inputs and the cap. homology ({manifold, boundary?} or {field, threshold}; L-ME19) finds a manifold's Betti numbers by rank (b0 pieces, b1 independent loops, b2 cavities, over the field with two elements) from the arrays its kind needs and keeps them as its rows (into the open subject's package when it is stored, on the made object otherwise); a manifold that has rows already is answered from them, reading no array; `boundary` names the operator of cells 1 to 2 of a surface whose edges are named by an operator (an intrinsic triangulation); a product's are its factors' multiplied. With {field, threshold} (no default) the field, one channel on a volume, gives a mask (the voxels above threshold, as closed cubes) and the record (made.record, a manifold of one point, with the scalar fields made.b0, made.b1 and made.b2) holds its numbers: a property of a selection of the volume's cells, not of the manifold. Either way the applied operation's note is the JSON {betti, euler_characteristic}. lattice_fourier ({direction: forward | inverse (no default)}; L-B01 on a lattice) is the Fourier transform of a field on a volume. forward ({field: one real channel on a volume}) makes the half spectrum of its lattice: made.frequencies (a points manifold, one a bin, its positions the signed frequencies along the lattice axes in cycles per length), made.spectrum (a complex field on them, numpy rfftn's unscaled values) and made.radius (the frequency radius |k|, a real field, the coordinate every gain on a lattice is a function of). inverse ({spectrum, volume: the lattice it was made from, read_shape?: three counts, each at least the volume's}) makes made.values, a real field on the volume, or at a finer lattice of read_shape points (zero-padded spectrum: band-limited interpolation, with the same first point and the step divided by the count ratio, made.lattice); its ids are derived from the inputs and the options. lattice_bank ({spectrum, volume: the lattice it was made from, members: [{shape: a real shape of one coordinate of the gain library, parameters, multiplier (no default)}], riesz_order: 0 | 1 | 2 (no default), read_shape?}; L-F02 on a lattice's frequency radius) reads a bank of the shared gain library at the volume's points or at a finer lattice: each member a level, its gain evaluated at the wavenumber |k| in cycles per length (a shape of a wavenumber or of any coordinate) or at the Laplacian's eigenvalue (2 pi |k|)^2 (a shape of lambda). Order 0 makes made.band; order 1 made.even and made.odd_0, odd_1, odd_2 (the Riesz gain i k_a / |k| times the band); order 2 made.h_00, h_11, h_22, h_01, h_02, h_12 (the Riesz transform twice, -k_a k_b / |k|^2 times the band: the Hessian of a Gaussian when the band is lambda e^(-lambda s^2 / 2)). Each is a field on the volume (made.lattice when read_shape is given) of [voxels x levels] values; made.levels is a points manifold of one point a level and made.noise_gain the field on it of the factor white noise of unit variance is scaled by, sqrt(mean over the source lattice's frequencies of the gain squared). lattice_symmetric_eigen ({h_00, h_11, h_22, h_01, h_02, h_12}: six fields on one volume, [voxels x levels]; L-P12) makes made.largest, made.middle and made.smallest (the eigenvalues, descending) and made.direction_0, direction_1, direction_2 (the unit eigenvector of the largest, its first non-zero component positive). lattice_argmax_levels ({score: a field [voxels x levels], level_values: a number a level, logarithmic (no default)}; L-P13) makes made.best (the best score), made.level (the level value refined by a parabola through the best and its neighbours, on the logarithm of the values when logarithmic; the ends are not refined) and made.index. lattice_monogenic ({even, odd_0, odd_1, odd_2}: a bank's order-1 read; L-T02 on a lattice) makes made.amplitude sqrt(f^2 + |R|^2), made.phase atan2(|R|, f) in [0, pi] (pi at a dark sheet's centre) and made.orientation_0..2 (R / |R|, not a number where |R| = 0), each [voxels x levels]. lattice_clip ({field, level}; L-P02 on a lattice) makes made.clipped min(field, level). sheet_position ({even, odd_0..2, noise_volume, members, noise_sigma, noise_multiple, regularisation, energy_tie_break, structure_sigma, suppression_step, congruency_threshold}; L-S13) makes made.congruency, made.score, made.position (1 on the ridge) and made.normal_0..2. sheet_width ({position, normal_0..2, largest, lowpass, reference_sigma, blur_sigma, outside_ratio, probe_distance, minimum_contrast, lookup_points}; L-ME20) makes made.width. lattice_gain ({spectrum, volume: the lattice it was made from, factors: a list of {kind: shape (a member of the gain library: shape, parameters, multiplier) | riesz (axis: i k_a / |k|) | derivative (axis: 2 pi i k_a) | inverse_laplacian (1 / (2 pi |k|)^2, 0 at k = 0) | box (width: three lengths, prod sinc(k_a w_a)) | power (exponent: |k|^exponent) | stored (gain: a field of one value a bin)}}; L-F02 on a lattice's spectrum) makes made.spectrum, the spectrum times the factors' product, on the same frequencies. lattice_fill ({volume (axis-aligned), surfaces: closed surface ids innermost first, supersampling (no default)}; L-M35) makes made.inside_0, inside_1, ...: each surface's inside fraction per cube (a field on the volume's 3-cells). lattice_conduction ({volume, inside: the fill's fields, conductivity: S + 1 numbers in S/m (inside first, the outside last), mixing: arithmetic | harmonic (how a cube of several regions mixes them), dipole_position (mm), dipole_moment (A.m), tolerance, max_iterations (no defaults)}; L-E09 form conduction_solve) solves d star_sigma d phi = d J_p on the lattice and makes made.conductivity (3-cells), made.primary (J_p), made.electric (E = -d phi), made.volume_current (J_v = star_sigma E) and made.current (J_p + J_v) on the 1-cells (a 2-form on the dual faces is held on the edge each crosses), made.source_density and made.potential on the 0-cells. lattice_biot_savart ({current: a field on a volume's 1-cells, permeability}; L-M33) makes made.vector_potential (A = mu_0 G * J, 1-cells) and made.magnetic (B = dA, 2-cells). lattice_read_points ({field on a volume, measure: point | edge | dual_face | face, points: a manifold with positions}; L-M25) makes made.values, the form's density at the points (a scalar, or a vector3). lattice_streamlines ({field, measure: edge | dual_face | face, seeds, step (mm), max_steps, stop_fraction}; L-DR04) makes made.paths (points), made.line (a labelling: the seed a point's line starts from) and made.magnitude. eigenmode_gain ({field: a scalar field on a surface's vertices, [V] or [V x channels], eigenvalues, kinds, eigenvectors: the stored eigenmodes of its triangulation (an eigensolve's), mass: the vertex mass, a diagonal operator of cells 0 to 0 (exterior_calculus's hodge0), shape: a real shape of lambda of the gain library, parameters: its named numbers; L-F02 through L-B05) makes made.filtered, a field on the same surface: the analysis onto the exact modes (unit mass norm) and the constant, the shape's gain at each mode's eigenvalue lambda (0 for the constant), the synthesis, composed into one application on the K coefficients (never a vertices x vertices matrix). noise_field ({manifold, rank: the cells' rank (default 0), seed: a whole number (no default), distribution: normal | uniform (no default), mean (0) and standard_deviation (1), or low (0) and high (1); L-C04}) makes made.noise, a field of one random value a cell of that rank (mt19937_64 from the seed, Box-Muller for the normal: the same values in every copy). delta_field ({manifold, rank (default 0), cell: a whole number (no default), amplitude (default 1); L-C04}) makes made.delta, a field that is the amplitude at that cell and 0 elsewhere. recording_spectrum ({field: a recording (a real field on the product of a sensor set and a time line in seconds), samples_a_chunk (2^n), overlap_samples, transform_samples (no defaults); L-B01}) makes made.spectrum, the recording's spectrum as prepare makes it (each chunk with its overlap transformed once by the pipeline rfft's chunk transform), a field on sensors x sensors x frequency held as its draws [chunks x bins x sensors]. filterbank_analysis ({spectrum: a recording_spectrum's, bands: a list of [lo, hi] in Hz, shape: morlet | power_partition, decimation: a whole number dividing the chunk, the overlap and the transform (no defaults), channel: one sensor (optional: every sensor); L-B02 giving L-T02}) makes made.bands (a points manifold, a point a band), made.coefficients (complex, each member's row a short inverse transform at baseband, each chunk's own samples kept) and made.envelope (|coefficients|). run ({description, device}: a description, $defs.description) is applied by the copy with an engine for the device, which puts the held outputs as made fields; the others record it. A move under the screen preset (set_address, address_coarser, address_finer, address_move, address_level, set_navigation_preset, step_forward, step_backward) may be given the screen's directions in its arguments (right, up, view: three 3-vectors, the host's camera, which the session does not hold); it is sent to the other copies resolved (a set_address and a set_heading), without them; a change TO the screen preset keeps the directions it was given"}}},
           {"arguments", Json{{"type", "object"}, {"description", "its arguments by name: ids as text, numbers, names; never an array of values (arrays travel once, under their object's id)"}}},
           {"arrays", texts("the made objects whose arrays it needs (make_selection)")},
           {"result", text("\"applied\", or \"refused: \" and why (a refused operation changes nothing); \"proposed\" for a follower's own operation until its sequencer echoes it (nxr/session/replica.h)")},
           {"note", text("what an applied operation says beside its result (a navigation preset undefined where the move went, and the rule used instead); else empty")},
           {"gesture", text("the gesture it belongs to (one drag of a slider, one stroke): consecutive undoable operations with the same non-empty gesture are ONE undo step; empty: its own step")}},
      Json::array({"sequence", "origin", "name", "arguments", "arrays", "result", "note", "gesture"}));
  defs["session_state"] = object(
      "a session's state: what every copy holds alike (execution, the device's buffers and the running time while playing, is not part of it)",
      Json{{"origin", text("this copy's identity (a UUIDv7)")},
           {"grid_mode", ref("grid_mode")},
           {"subjects", Json{{"type", "array"}, {"description", "the subjects open"},
                             {"items", object("an open subject", Json{{"id", text("its id")}, {"name", text("its name")}, {"dataset", text("its dataset's folder")}}, Json::array({"id", "name", "dataset"}))}}},
           {"objects", Json{{"type", "array"}, {"description", "the objects in play by id (the identity map): stored ones and made ones"},
                            {"items", object("an object in play",
                                             Json{{"id", text("its id: a UUIDv7 from its creation, kept when stored")}, {"class", text("manifold, field, selection or operator")},
                                                  {"name", text("its name")}, {"stored", flag("written to its subject")}, {"manifold", nullable(text("the manifold it lies on, by id"))}},
                                             Json::array({"id", "class", "name", "stored", "manifold"}))}}},
           {"made", texts("the made objects not stored yet, by id")},
           {"selections", texts("the selections in play, by id")},
           {"active_selection", nullable(text("the active selection's id"))},
           {"address", nullable(object("the address: one cell of a manifold's grid with its levels (space: a tile of a level; time: a cell of a level)",
                                       Json{{"manifold", text("the manifold whose grid it is on, by id")}, {"subject", text("its subject's id")},
                                            {"space_level", whole("the space level")}, {"space_cell", whole("the tile at that level")}, {"vertex", whole("the anchor: the vertex the tile holds")},
                                            {"time_level", whole("the time level")}, {"time_cell", nullable(whole("the cell at that level; null when the clock's time is outside the address's line"))}, {"sample", whole("the anchor: the sample of the address's line that holds the time (outside the line when there is no time cell)")},
                                            {"heading", number("a tangent direction at the anchor vertex: its angle (radians) in the vertex's tangent basis, e1 towards e2")},
                                            {"preset", Json{{"type", "string"}, {"enum", Json::array({"screen", "anatomical", "geodesic", "field"})},
                                                            {"description", "the navigation preset that carries the heading (screen: the starting one)"}}},
                                            {"preset_field", nullable(text("the field preset's field, by id"))},
                                            {"preset_threshold", number("where the preset is undefined: the screen's projected up, or the field's magnitude, below it")}},
                                       Json::array({"manifold", "subject", "space_level", "space_cell", "vertex", "time_level", "time_cell", "sample", "heading", "preset", "preset_field",
                                                    "preset_threshold"})))},
           {"display_layers", Json{{"type", "array"}, {"items", ref("display_layer")}, {"description", "the display layers, bottom to top: what the Stage draws and how (shared by every copy)"}}},
           {"active_display_layer", nullable(text("the active display layer's id (independent of the active selection)"))},
           {"clock", object("the clock",
                            Json{{"time", number("the time (s)")}, {"playing", flag("playing")}, {"rate", number("the rate (1: real time)")}, {"loop", flag("looping")},
                                 {"span", nullable(Json{{"type", "array"}, {"items", Json{{"type", "number"}}}, {"description", "the selected span [start, stop] (s)"}})},
                                 {"clip_span", nullable(Json{{"type", "array"}, {"items", Json{{"type", "number"}}}, {"description", "the selected clip's span [start, stop] (s)"}})}},
                            Json::array({"time", "playing", "rate", "loop", "span", "clip_span"}))},
           {"undo", whole("the states undo can restore")},
           {"redo", whole("the states redo can restore")},
           {"steps", whole("the undo steps made so far, a step the history's limit dropped included: a new step adds one, a joined operation, an undo or a redo none")}},
      Json::array({"origin", "grid_mode", "subjects", "objects", "made", "selections", "active_selection", "address", "clock", "undo", "redo", "steps", "display_layers", "active_display_layer"}));
  // one message of the replica protocol (docs/specs/2026-12-12-replica-protocol.md; nxr/session/replica.h)
  defs["description"] = Json::parse(R"~({"type": "object", "description": "THE DESCRIPTION (nxr/session/describe.h): the ONE document an engine runs (C++, PyTorch, TSL, WGSL), a composition of Operators (the one Operator class: stored, made or a function of a declared form; linear or not) applied to Fields, checked on attributes and composed first (consecutive linear dense Operators made one). A field's values are [cells x channels], channels fastest; the bytes of the arrays and the input fields travel by id, beside it", "properties": {"kind": {"type": "string", "enum": ["description"]}, "version": {"type": "integer", "description": "the document's version (1)"}, "arrays": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string", "description": "<operator id>/<role>"}, "dtype": {"type": "string", "description": "its element type"}, "shape": {"type": "array", "items": {"type": "integer"}}}, "required": ["id", "dtype", "shape"], "additionalProperties": false}, "description": "the Operators' arrays (a matrix, weights, a table), by id"}, "fields": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}, "manifold": {"type": "object", "description": "{id, kind: lattice, shape: [D, H, W]} (a voxel grid, W fastest) or {id, kind: points | line | surface | product, count, cells: [vertices, edges, faces, volumes] (null when not recorded)}; each with cell_type (cubical | simplicial | prismatic | simplex_product | points | mixed) and basis (its spectral basis: {form: closed_form | stored | product | none, ...}), derived from its attributes"}, "rank": {"type": "integer", "minimum": 0, "maximum": 3, "description": "the cells its values lie on: 0 vertices (a lattice's voxels), 1 edges, 2 faces, 3 volumes"}, "channels": {"type": "integer"}, "components": {"type": "integer", "description": "the numbers a cell (the channels): a made expression's declared components, one formula each"}, "value_type": {"type": ["string", "null"], "description": "what a cell's numbers are: scalar, integer, complex, vector2, vector3, quaternion, matrix3, hermitian3, or features (more than three channels with no geometric meaning: the output of a convolution or channel map)"}, "unit": {"type": "string", "description": "a made expression's declared unit (the empty text: dimensionless)"}, "frame": {"type": "string", "enum": ["ambient", "tangent"], "description": "a made expression of 2 or more components: the frame its components are in (tangent only on a surface)"}, "data_type": {"type": "string", "enum": ["float32", "float64", "int32", "int64", "uint8"], "description": "the type its values are held in: an input field's, its values' element type; a made field's, the run's precision (precision follows the input: float64 when any input field is float64, float32 when the input fields' real values are all float32, float64 when there are none), int32 for an integer labelling's codes"}}, "required": ["id", "name", "manifold", "rank", "channels", "value_type"], "additionalProperties": false}, "description": "the input fields, then each Operator's output, in order"}, "operators": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string", "description": "the Operator's id"}, "name": {"type": "string"}, "form": {"type": "string", "enum": ["dense", "sparse", "convolution", "sample_at_points", "channel_map", "reduce", "neighbour_sum", "restriction", "add", "multiply", "maximum", "expression", "threshold", "laplacian", "barrier_flow", "chebyshev"], "description": "the declared form an engine runs"}, "library": {"type": "string", "description": "the operation's library id (L-...)"}, "linear": {"type": "boolean", "description": "its declaration's: only linear Operators compose"}, "stored": {"type": "boolean", "description": "its arguments are in the store"}, "from": {"type": "string", "description": "the manifold it acts from (id)"}, "to": {"type": "string", "description": "the manifold its output lies on (id)"}, "inputs": {"type": "object", "additionalProperties": {"type": "string"}, "description": "role -> field or array id (an expression's roles are the names of the variables of its formulas that read a field: read at each cell when the field lies on the expression's manifold, broadcast to every cell when its manifold has one cell)"}, "params": {"type": "object", "description": "its numbers, every one stated (a dense one's over: channels or cells; a convolution's kernel, stride, pad, transpose, relu; a channel map's relu; a reduction's rule; a sample's outside and coordinates or affine; an expression's formulas and unit; a threshold's interval (low, high) or codes; the grid Laplacian's none; a Chebyshev series' lower, upper and order; a barrier flow's separation (no default), share, least, reach, max_rounds, max_iterations, band, resolution, step_share, tolerance, move_tolerance, max_steps and stall_steps)"}, "output": {"type": "string"}, "cpu_only": {"type": "boolean", "description": "run by the CPU engine only (a sparse operator, a Chebyshev series in one): refused on a GPU device"}}, "required": ["id", "name", "form", "library", "linear", "stored", "from", "to", "inputs", "params", "output"], "additionalProperties": false}}, "composed": {"type": "array", "items": {"type": "object", "properties": {"operator": {"type": "string", "description": "the composed Operator's id"}, "of": {"type": "array", "items": {"type": "string"}, "description": "the Operators it replaces, in order of application"}, "rules": {"type": "array", "items": {"type": "string"}}}, "required": ["operator", "of", "rules"], "additionalProperties": false}, "description": "what was composed first"}, "held": {"type": "array", "items": {"type": "string"}, "description": "the fields kept on the device (drawn by a chart, put back as made fields)"}, "bytes": {"type": "object", "description": "the device bytes a run takes (4 a value): arrays, inputs, held, workspace (the most intermediate fields alive at once: an upper bound), peak (their sum)"}}, "required": ["kind", "version", "arrays", "fields", "operators", "composed", "held", "bytes"], "additionalProperties": false})~");
  defs["replica_message"] = Json::parse(R"~({"type": "object", "description": "one message of the replica protocol (docs/specs/2026-12-12-replica-protocol.md; nxr/session/replica.h): its structured part, beside its binary buffers (C order, little-endian). Kinds: propose (follower -> sequencer: an operation, not numbered), echo (sequencer -> every copy that joined: the operation numbered, applied or refused), array (one array's bytes in one buffer: an operation's elements once under their id, or a reply), read and region (a follower asks for an array's region, or a field's values at grid cells), made (a made object a store takes: its description and one buffer an array, once under its id), hello and state (a copy joins or rejoins: the operations it missed and the state to check against), refused (a message that could not be taken, to its sender only). To a copy that reads no dataset (its hello's datasets false), echo and state carry the rows of what comes into play (subjects, objects)", "properties": {"kind": {"type": "string", "enum": ["propose", "echo", "array", "made", "read", "region", "hello", "state", "refused"], "description": "what the message is"}, "id": {"type": "string", "description": "the message's id (a UUIDv7 made by its sender); a proposal's id makes it idempotent: a proposal sent again is not applied again"}, "copy": {"type": "string", "description": "the sending copy (its session's origin)"}, "reply_to": {"type": ["string", "null"], "description": "array, state, refused: the id of the message answered"}, "operation": {"$ref": "#/$defs/session_operation", "description": "propose, echo: the operation (a proposal's sequence 0 and result empty)"}, "sequence": {"type": "integer", "description": "echo: the operation's number; hello: the last number the copy applied (0: none); state: the sequencer's last number"}, "proposal": {"type": ["string", "null"], "description": "echo: the id of the proposal it answers (null: the sequencer's own operation)"}, "protocol": {"type": "integer", "description": "hello: the protocol's version (1)"}, "state": {"$ref": "#/$defs/session_state", "description": "state: the sequencer's state after its last operation, which the joining copy checks once it has applied the operations it missed"}, "operations": {"type": "array", "items": {"$ref": "#/$defs/session_operation"}, "description": "state: the operations numbered after the copy's last, in order (their arrays asked for by read)"}, "object": {"type": "string", "description": "array, read, region: the object's id (an operation's elements: the id they are put under)"}, "name": {"type": "string", "description": "array, read, region: the array's name (\"elements\": an operation's elements; \"values\": a field's values)"}, "dtype": {"type": "string", "enum": ["bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "float32", "float64", "complex64", "complex128"], "description": "array: the buffer's element type (complex as interleaved parts)"}, "shape": {"type": "array", "items": {"type": "integer"}, "description": "array: the buffer's shape (a region reply: [the elements of every cell, the field's trailing axes...])"}, "start": {"type": "array", "items": {"type": "integer"}, "description": "read, array: the region's first index an axis (absent: the whole array)"}, "stop": {"type": "array", "items": {"type": "integer"}, "description": "read, array: the region's end an axis, exclusive"}, "chunk": {"type": "integer", "description": "read, array: a time chunk of a time-resolved field's array, by the array's own chunking along its time axis (Session::chunk), in place of start and stop; the reply carries the chunk's start and stop"}, "resident": {"type": "boolean", "description": "array (a chunk's reply): the sequencer served it from the chunks it keeps resident, not from the store"}, "space_level": {"type": "integer", "description": "region: the level of the space grid's cells"}, "time_level": {"type": "integer", "description": "region: the level of the time grid's cells (0 for a field with no time)"}, "cells": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}, "description": "region: the joint cells [space cell, time cell] read; the reply's elements are each cell's in turn, in the grid's order (time positions, then the space positions of each)"}, "counts": {"type": "array", "items": {"type": "integer"}, "description": "array (a region reply): the elements of each cell"}, "reason": {"type": "string", "description": "refused: why"}, "datasets": {"type": "boolean", "description": "hello: false when the copy reads no dataset (a browser with no folder): its sequencer sends it the rows of what comes into play"}, "subjects": {"type": "array", "items": {"type": "object"}, "description": "echo, state (to a copy that reads no dataset): the subjects open, described once a copy ({class, id, row, dataset {row, folder}}: Subject::describe)"}, "objects": {"type": "array", "items": {"type": "object"}, "description": "echo, state (to a copy that reads no dataset): every stored object the operation (or the state and the operations missed) names, and what it relates to, first, described once a copy ({class, id, stored, row, own, factors, names, arrays {name: {dtype, shape}}, rows}: Subject::describe)"}, "description": {"type": "object", "description": "made: the made object's properties (Subject::describe; stored false), from which the copy makes the same object"}, "arrays": {"type": "array", "items": {"type": "string"}, "description": "made: its arrays' names, one buffer each, in order"}}, "required": ["kind", "id", "copy"], "additionalProperties": false})~");
  return Json{{"$schema", "https://json-schema.org/draft/2020-12/schema"},
              {"$id", "https://nxr.dev/schema/nxr.types.schema.json"},
              {"title", "nxr-neuro's type system"},
              {"description", "The structured form of a type (what a port carries, and the `type` of every stored node `list` and `read subject` give: a manifold's is its term). Made from "
                              "nxr-neuro's definitions (nxr/expression/types.h, type_json.h) by `nxr-neuro show types`; do not edit by hand. A change to the types changes `version`."},
              {"version", kTypeSchemaVersion},
              {"oneOf", Json::array({ref("type"), ref("manifold")})},
              {"$defs", defs}};
}

}  // namespace nxr::expression
