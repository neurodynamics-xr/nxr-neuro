// nxr::session: a stored composition read by the core (nxr/session/stored_composition.h).
#include "nxr/session/stored_composition.h"

#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <set>
#include <stdexcept>

#include "nxr/io/errors.h"
#include "nxr/io/identity.h"

namespace nxr::session {

namespace cl = io::classes;
using io::Json;

namespace {

using Mat4 = std::array<double, 16>;   // row-major

Mat4 product(const Mat4& a, const Mat4& b) {
  Mat4 c{};
  for (int r = 0; r < 4; ++r)
    for (int k = 0; k < 4; ++k)
      for (int j = 0; j < 4; ++j) c[4 * r + j] += a[4 * r + k] * b[4 * k + j];
  return c;
}

Mat4 inverse(Mat4 m) {   // Gauss-Jordan with partial pivoting
  Mat4 inv{};
  for (int i = 0; i < 4; ++i) inv[5 * i] = 1;
  for (int c = 0; c < 4; ++c) {
    int pivot = c;
    for (int r = c + 1; r < 4; ++r) if (std::fabs(m[4 * r + c]) > std::fabs(m[4 * pivot + c])) pivot = r;
    if (std::fabs(m[4 * pivot + c]) < 1e-300) throw std::invalid_argument("a transform of a volume is singular");
    for (int j = 0; j < 4; ++j) { std::swap(m[4 * c + j], m[4 * pivot + j]); std::swap(inv[4 * c + j], inv[4 * pivot + j]); }
    const double d = m[5 * c];
    for (int j = 0; j < 4; ++j) { m[4 * c + j] /= d; inv[4 * c + j] /= d; }
    for (int r = 0; r < 4; ++r) {
      if (r == c) continue;
      const double f = m[4 * r + c];
      for (int j = 0; j < 4; ++j) { m[4 * r + j] -= f * m[4 * c + j]; inv[4 * r + j] -= f * inv[4 * c + j]; }
    }
  }
  return inv;
}

Mat4 matrix_of(const Json& j, const std::string& what) {   // a 4 x 4 as nested lists or 16 numbers
  Mat4 m{};
  std::vector<double> flat;
  const std::function<void(const Json&)> walk = [&](const Json& x) { if (x.is_array()) for (const auto& y : x) walk(y); else flat.push_back(x.get<double>()); };
  if (j.is_null()) throw std::invalid_argument(what + " states no transform");
  walk(j);
  if (flat.size() != 16) throw std::invalid_argument(what + " is not a 4 x 4 transform");
  std::copy(flat.begin(), flat.end(), m.begin());
  return m;
}

// a bound or written array: nested lists (or a number) as a float32 memory source with the lists' shape
std::shared_ptr<const cl::ArraySource> array_of(const Json& j) {
  std::vector<float> flat;
  std::vector<std::int64_t> shape;
  for (const Json* p = &j; p->is_array(); p = p->empty() ? p : &(*p)[0]) shape.push_back(static_cast<std::int64_t>(p->size()));
  const std::function<void(const Json&)> walk = [&](const Json& x) { if (x.is_array()) for (const auto& y : x) walk(y); else flat.push_back(static_cast<float>(x.get<double>())); };
  walk(j);
  return cl::memory_source(std::move(flat), shape);
}

Json bound(const Json& value, const std::map<std::string, Json>& bindings) {
  if (value.is_object() && value.contains("$bind")) {
    const std::string name = value["$bind"].get<std::string>();
    const auto it = bindings.find(name);
    if (it == bindings.end()) throw std::invalid_argument("the run gives no binding '" + name + "'");
    return it->second;
  }
  return value;
}

}  // namespace

std::shared_ptr<cl::Field> detached_field(const std::shared_ptr<cl::Field>& field) {
  const auto volume = std::get<std::shared_ptr<cl::Manifold>>(field->relation("manifold"));
  if (!volume->holder() || !cl::is_lattice_volume(*volume)) return field;
  return cl::Field::made(detached_lattice(volume), field->array("values"), field->name(), field->property("value_type").get<std::string>(), "");
}

std::shared_ptr<cl::Manifold> detached_lattice(const std::shared_ptr<cl::Manifold>& volume) {
  if (!volume->holder() || !cl::is_lattice_volume(*volume)) return volume;
  std::vector<std::int64_t> shape;
  for (const auto& n : volume->property("shape")) shape.push_back(n.get<std::int64_t>());
  std::vector<double> to_mm;
  for (const auto& row : volume->property("voxel_to_mm")) for (const auto& x : row) to_mm.push_back(x.get<double>());
  std::vector<std::string> axes;
  for (const auto& a : volume->property("axes")) axes.push_back(a.get<std::string>());
  const Json frame = volume->property("coordinate_system");
  return cl::Manifold::volume(shape, to_mm, axes, volume->name(), frame.is_object() && (frame.value("unit", std::string()) == "m" || frame.value("unit", std::string()) == "mm") ? frame : Json(),
                              volume->id());   // the same lattice, read from its attributes and no longer held: it keeps the stored lattice's id, so the same recipe makes the same objects (#486)
}

Json read_definition(const std::shared_ptr<cl::Subject>& subject, const std::string& name) {
  std::shared_ptr<cl::Field> field;
  try { field = subject->field(name); } catch (const io::Error&) {}
  if (!field) throw std::invalid_argument("no composition '" + name + "' in " + subject->name());
  const auto bytes = field->array("values")->read();
  const std::string dtype = field->array("values")->dtype();
  if (dtype != "int32") throw std::invalid_argument("field '" + name + "' is not a composition definition (its codes are " + dtype + ")");
  std::string text;
  for (std::size_t k = 0; 4 * k + 4 <= bytes.size(); ++k) {
    std::int32_t v;
    std::memcpy(&v, bytes.data() + 4 * k, 4);
    text.push_back(static_cast<char>(static_cast<unsigned char>(v)));
  }
  Json definition = Json::parse(text);
  if (definition.value("kind", std::string()) != "composition" || definition.value("version", 0) != 1)
    throw std::invalid_argument("field '" + name + "' is not a composition definition of version 1");
  return definition;
}

Composition stored_composition(const std::shared_ptr<cl::Subject>& subject, const Json& definition, const std::map<std::string, std::shared_ptr<cl::Field>>& inputs,
                               const std::map<std::string, Json>& bindings) {
  for (const auto& n : definition.at("inputs"))
    if (!inputs.count(n.get<std::string>())) throw std::invalid_argument("the definition needs the input field '" + n.get<std::string>() + "'");
  std::map<std::string, std::shared_ptr<cl::Field>> given;   // the image of another subject read as made
  for (const auto& [name, f] : inputs) {
    const auto lattice = std::get<std::shared_ptr<cl::Manifold>>(f->relation("manifold"));
    given[name] = lattice->holder() && lattice->holder() != subject ? detached_field(f) : f;
  }
  std::map<std::string, std::shared_ptr<cl::Manifold>> made_points;
  const auto manifold = [&](const Json& spec) -> std::shared_ptr<cl::Manifold> {
    if (spec.contains("stored")) return subject->manifold(spec["stored"].get<std::string>());
    if (spec.contains("input")) return std::get<std::shared_ptr<cl::Manifold>>(given.at(spec["input"].get<std::string>())->relation("manifold"));
    const std::string key = spec.at("points").dump();
    auto& slot = made_points[key];
    if (!slot) slot = cl::Manifold::points(array_of(spec["points"]), "points");
    return slot;
  };
  std::map<std::string, std::shared_ptr<cl::Operator>> operators;
  for (const auto& [key, spec] : definition.at("operators").items()) {
    if (spec.contains("stored")) { operators[key] = subject->operator_(spec["stored"].get<std::string>()); continue; }
    Json params = Json::object();
    const Json written_params = spec.value("params", Json::object()), written_arrays = spec.value("arrays", Json::object());   // named: items() of a temporary dangles
    for (const auto& [k, v] : written_params.items()) params[k] = bound(v, bindings);
    std::map<std::string, std::shared_ptr<const cl::ArraySource>> arrays;
    for (const auto& [role, v] : written_arrays.items()) arrays[role] = array_of(bound(v, bindings));
    operators[key] = cl::Operator::function(spec.at("form").get<std::string>(), manifold(spec.at("from")), manifold(spec.at("to")), params, std::move(arrays),
                                            spec.value("name", std::string()));
  }
  Composition out;
  std::map<std::string, bool> listed;
  const auto ref = [&](const std::string& text) -> std::string {
    const auto colon = text.find(':');
    const std::string kind = text.substr(0, colon), name = text.substr(colon + 1);
    if (kind == "step") return name;
    std::shared_ptr<cl::Field> f = kind == "input" ? given.at(name) : subject->field(name);
    if (!f) throw std::invalid_argument("no field '" + name + "' in " + subject->name());
    if (!listed[f->id()]) { listed[f->id()] = true; out.fields.push_back(f); }
    return f->id();
  };
  for (const auto& s : definition.at("steps")) {
    Step step;
    step.op = operators.at(s.at("operator").get<std::string>());
    for (const auto& [role, r] : s.at("inputs").items()) step.inputs[role] = ref(r.get<std::string>());
    step.output = s.at("output").get<std::string>();
    step.name = step.output;
    out.steps.push_back(std::move(step));
  }
  for (const auto& h : definition.at("held")) out.held.push_back(h.get<std::string>());
  return out;
}

std::map<std::string, Json> registered_bindings(const std::shared_ptr<cl::Subject>& subject, const Json& definition, const std::shared_ptr<cl::Manifold>& moving,
                                                const std::vector<double>& transition) {
  if (transition.size() != 12) throw std::invalid_argument("a registration's transition is 12 numbers (3 x 4)");
  const Json& constants = definition.at("constants");
  Mat4 a{};
  std::copy(transition.begin(), transition.end(), a.begin());
  a[15] = 1;
  const auto patch = subject->manifold(constants.at("patch").get<std::string>());
  if (!patch) throw std::invalid_argument("no patch manifold '" + constants.at("patch").get<std::string>() + "'");
  const Mat4 patch_to_mm = matrix_of(patch->property("voxel_to_mm"), "the patch"), moving_to_mm = matrix_of(moving->property("voxel_to_mm"), "the input volume"),
             normalised = matrix_of(constants.at("normalised_to_voxel"), "normalised_to_voxel");
  const Mat4 to_patch = product(product(inverse(moving_to_mm), a), patch_to_mm), m = product(product(a, patch_to_mm), normalised);
  Json weights = Json::array(), bias = Json::array(), affine = Json::array();
  for (int r = 0; r < 3; ++r) { weights.push_back(Json{m[4 * r], m[4 * r + 1], m[4 * r + 2]}); bias.push_back(m[4 * r + 3]); }
  for (const double v : to_patch) affine.push_back(v);
  return {{"affine", affine}, {"placement_weights", weights}, {"placement_bias", bias}};
}

StoredRun run_stored_composition(const std::shared_ptr<cl::Subject>& subject, const std::string& name, const std::map<std::string, std::shared_ptr<cl::Field>>& inputs,
                                 const std::string& moving_input, const std::vector<double>& transition) {
  StoredRun run;
  run.definition = read_definition(subject, name);
  const auto it = inputs.find(moving_input);
  if (it == inputs.end()) throw std::invalid_argument("the run gives no input '" + moving_input + "'");
  const auto lattice = std::get<std::shared_ptr<cl::Manifold>>(it->second->relation("manifold"));
  run.composition = stored_composition(subject, run.definition, inputs, registered_bindings(subject, run.definition, lattice, transition));
  check_fits(run.composition);
  run.outputs = execute(run.composition, &run.record);
  for (const auto& h : run.composition.held) run.held[h] = h;
  return run;
}

StoredDescription describe_stored_composition(const std::shared_ptr<cl::Subject>& subject, const std::string& name, const std::map<std::string, std::shared_ptr<cl::Field>>& inputs,
                                              const std::string& moving_input, const std::vector<double>& transition, const std::map<std::string, Json>& bindings) {
  StoredDescription out;
  out.definition = read_definition(subject, name);
  std::map<std::string, Json> given;
  if (!moving_input.empty()) {
    const auto it = inputs.find(moving_input);
    if (it == inputs.end()) throw std::invalid_argument("the run gives no input '" + moving_input + "'");
    given = registered_bindings(subject, out.definition, std::get<std::shared_ptr<cl::Manifold>>(it->second->relation("manifold")), transition);
  }
  for (const auto& [k, v] : bindings) given[k] = v;
  out.composition = stored_composition(subject, out.definition, inputs, given);
  check_fits(out.composition);
  out.description = describe(out.composition);
  std::set<std::string> made;
  for (const auto& o : out.description.document.at("operators")) made.insert(o.at("output").get<std::string>());
  for (const auto& f : out.composition.fields)
    if (!made.count(f->id())) out.inputs[f->id()] = f->array("values");
  return out;
}

std::vector<std::string> stored_run_roles(const io::Json& a) {
  std::vector<std::string> roles;
  if (a.contains("outputs") && a["outputs"].is_array())
    for (const auto& o : a["outputs"]) roles.push_back(o.get<std::string>());
  else
    for (int k = 0; k < a.value("count", 0); ++k) roles.push_back("held_" + std::to_string(k));
  return roles;
}

io::Json stored_run_ids(const io::Json& a) {
  const std::string op = "run_stored_composition";
  const auto text = [&](const char* key) {
    if (!a.contains(key) || !a[key].is_string()) throw std::invalid_argument(op + ": `" + key + "` is the id of an object");
    return a[key].get<std::string>();
  };
  io::Inputs inputs{{"transition", {text("transition")}}};
  if (!a.contains("inputs") || !a["inputs"].is_object()) throw std::invalid_argument(op + ": `inputs` names the fields a run gives (name: field id)");
  for (const auto& [name, id] : a["inputs"].items()) inputs["input " + name] = {id.get<std::string>()};
  const io::Json parameters{{"subject", text("subject")}, {"composition", a.value("composition", std::string("composition"))}, {"moving", text("moving")}};
  const std::string derivation = io::derivation_id("run_stored_composition", inputs, parameters, "run_stored_composition 1");
  io::Json made = io::Json::object();
  for (const auto& role : stored_run_roles(a)) made[role] = io::made_id(derivation, role);
  return made;
}

}  // namespace nxr::session
