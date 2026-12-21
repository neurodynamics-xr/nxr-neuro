// THE GENERIC DISPATCH (dispatch.h): an implementation run as a step from its entry of the description, and a composition whose steps give objects run in
// order on the C++ engine. Nothing here knows an operation: what is read, stated and made comes from the description's entry (the plan of description.cpp,
// made from the library's signatures and the objects' attributes).
#include "dispatch.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "nxr/core/operation.h"
#include "nxr/exterior_calculus/operation_implementations.h"
#include "nxr/geometry/operation_implementations.h"
#include "nxr/io/identity.h"
#include "nxr/io/uuid.h"
#include "nxr/signal/operation_implementations.h"
#include "nxr/spectral_geometry/operation_implementations.h"
#include "nxr/statistics/operation_implementations.h"

namespace nxr::session::dispatch {

namespace cl = nxr::io::classes;
namespace ops = nxr::operators;
using io::Json;

void bind_implementations() {
  nxr::geometry::bindGeometryImplementations();
  nxr::geometry::bindExteriorCalculusImplementations();
  nxr::spectral::bindSpectralGeometryImplementations();
  nxr::spectral::bindSignalImplementations();
  nxr::statistics::bindStatisticsImplementations();
}

namespace {

// an array source as the implementation reads it: in place when it is in memory, else read once whole
ops::OperationArray array_of(const std::shared_ptr<const cl::ArraySource>& src) {
  ops::OperationArray a;
  a.dtype = src->dtype();
  a.shape = src->shape();
  if (src->in_memory() && src->data()) {
    a.owner = src;
    a.data = src->data();
    return a;
  }
  std::vector<std::int64_t> start(a.shape.size(), 0);
  auto bytes = std::make_shared<std::vector<std::uint8_t>>(src->read(start, a.shape));
  a.data = bytes->data();
  a.owner = std::move(bytes);
  return a;
}

// an array the implementation gave, as a source of the object it makes (no copy: the source holds the array's owner)
std::shared_ptr<const cl::ArraySource> source_of(const ops::OperationArray& a) { return cl::memory_source(a.owner, a.data, a.dtype, a.shape); }

// a parameter of the description as the implementation reads it, by its declared kind (an attribute the plan stated: numbers, a missing count NaN)
ops::OperationValue value_of(const Json& v, const std::string& kind) {
  if (kind == "flag") return v.get<bool>();
  if (kind == "text" || kind == "label") return v.get<std::string>();
  if (kind == "texts" || kind == "formulas") return v.get<std::vector<std::string>>();
  if (kind == "frame") return v.is_object() ? v.value("name", std::string()) : v.get<std::string>();
  if (kind == "flags") {
    std::vector<double> flags;
    for (const auto& e : v) flags.push_back(e.get<bool>() ? 1.0 : 0.0);
    return flags;
  }
  if (kind == "named") return v.get<std::map<std::string, double>>();
  if (v.is_number()) return v.get<double>();
  if (v.is_boolean()) return v.get<bool>();
  if (v.is_string()) return v.get<std::string>();
  if (v.is_array()) {
    std::vector<double> numbers;
    for (const auto& e : v) numbers.push_back(e.is_number() ? e.get<double>() : std::numeric_limits<double>::quiet_NaN());
    return numbers;
  }
  if (v.is_object()) return v.get<std::map<std::string, double>>();
  throw std::invalid_argument("a parameter of no kind: " + v.dump());
}

template <class T>
std::shared_ptr<T> as(const std::map<std::string, std::shared_ptr<cl::Instance>>& objects, const std::string& id, const char* what) {
  const auto it = objects.find(id);
  auto out = it == objects.end() ? nullptr : std::dynamic_pointer_cast<T>(it->second);
  if (!out) throw std::invalid_argument(std::string("the ") + what + " '" + id + "' is not an object of the run");
  return out;
}

std::vector<int> ranks_in_key(const std::string& key) {
  std::vector<int> ranks;
  for (const char c : key)
    if (c >= '0' && c <= '3') ranks.push_back(c - '0');
  return ranks;
}

}  // namespace

void run_operation(const Json& entry, std::map<std::string, std::shared_ptr<cl::Instance>>& objects) {
  bind_implementations();
  const std::string id = entry.at("operation"), function = entry.at("function");
  const std::string where = id + " " + function + ": ";
  const auto* d = ops::findOperation(id);
  const auto* signature = ops::findSignature(id, function);
  if (!d || !signature) throw std::invalid_argument(where + "no implementation of the library runs as a step");
  const ops::ArrayCallable* callable = nullptr;
  for (const auto& r : d->realisations)
    if (r.engine == "C++" && r.function == function && r.callable) callable = dynamic_cast<const ops::ArrayCallable*>(r.callable.get());
  if (!callable) throw std::invalid_argument(where + "no callable is bound on the C++ engine");
  // THE ARRAYS IT READS, each from its object, in place
  ops::OperationArrays reads;
  std::map<std::string, std::shared_ptr<const cl::ArraySource>> read_sources;
  for (const auto& [key, array_id] : entry.at("arrays").items()) {
    const std::string role = key.substr(0, key.find('/')), name = key.substr(key.find('/') + 1);
    const auto object = std::dynamic_pointer_cast<cl::Node>(objects.at(entry.at("reads").at(role).get<std::string>()));
    if (!object) throw std::invalid_argument(where + "its '" + role + "' is no manifold, field or operator");
    std::shared_ptr<const cl::ArraySource> src;
    if (const auto field = std::dynamic_pointer_cast<cl::Field>(object); field && name != "values") {   // a part of values kept as their parts (the plan listed it)
      for (const auto& [part, source] : field->array("values")->parts())
        if (part == name) src = source;
    } else {
      src = std::dynamic_pointer_cast<cl::Field>(object) ? object->array("values") : object->array(name);
    }
    if (!src) throw std::invalid_argument(where + "its '" + role + "' holds no array '" + name + "'");
    read_sources[key] = src;
    reads[key] = array_of(src);
  }
  ops::OperationParameters parameters;
  for (const auto& [name, value] : entry.at("params").items()) {
    if (value.is_null()) continue;   // not stated: the implementation's own rule
    std::string kind;
    for (const auto& q : signature->parameters)
      if (q.name == name) kind = q.kind;
    parameters[name] = value_of(value, kind);
  }
  const ops::OperationArrays gives = callable->call(reads, parameters);
  const auto given = [&](const std::string& role, const std::string& name) {
    const auto it = gives.find(role + "/" + name);
    if (it == gives.end()) throw std::invalid_argument(where + "the implementation gave no array '" + role + "/" + name + "'");
    return source_of(it->second);
  };
  // a made object's record, from the arrays the implementation gave ("key=array", "key{a,b,c[3]}=array"); an array not given leaves its key out
  const auto record_of = [&](const Json& made) {
    Json record = Json::object();
    for (const auto& entry_text : made.value("record", Json::array())) {
      const std::string text = entry_text.get<std::string>();
      const auto eq = text.find('='), brace = text.find('{');
      const std::string key = text.substr(0, std::min(eq, brace)), array = made.at("role").get<std::string>() + "/" + text.substr(eq + 1);
      const auto it = gives.find(array);
      if (it == gives.end()) continue;
      const std::vector<double> values = ops::realsOf(it->second, array);
      if (brace == std::string::npos || brace > eq) {
        record[key] = values.size() == 1 ? Json(values[0]) : Json(values);
        continue;
      }
      Json object = Json::object();
      std::size_t at = 0;
      const std::string inner = text.substr(brace + 1, text.find('}') - brace - 1);
      for (std::size_t from = 0; from <= inner.size();) {
        const std::size_t comma = std::min(inner.find(',', from), inner.size());
        std::string part = inner.substr(from, comma - from);
        const auto open = part.find('[');
        const std::size_t width = open == std::string::npos ? 1 : static_cast<std::size_t>(std::stoi(part.substr(open + 1)));
        if (open != std::string::npos) part = part.substr(0, open);
        if (at + width > values.size()) throw std::invalid_argument(where + "the array '" + array + "' holds " + std::to_string(values.size()) + " values; its record reads more");
        object[part] = open == std::string::npos ? Json(values[at])
                                                 : Json(std::vector<double>(values.begin() + static_cast<std::ptrdiff_t>(at), values.begin() + static_cast<std::ptrdiff_t>(at + width)));
        at += width;
        from = comma + 1;
      }
      record[key] = object;
    }
    return record;
  };
  // WHAT IT GIVES, in the signature's order, by the ids and attributes the plan gave them
  for (const auto& made : entry.at("gives")) {
    const std::string role = made.at("role"), kind = made.at("class"), made_id = made.at("id"), name = made.at("name");
    const Json record = record_of(made);
    std::shared_ptr<cl::Instance> object;
    if (kind == "manifold") {
      std::map<std::string, std::shared_ptr<const cl::ArraySource>> arrays;
      for (const auto& [array_name, from] : made.at("arrays").items())
        arrays[array_name] = from.contains("read") ? read_sources.at(from.at("read").get<std::string>()) : given(role, array_name);
      const Json frame = made.at("frame");
      if (made.at("kind") == "surface") {
        object = cl::Manifold::surface(arrays.at("positions"), arrays.at("faces"), name, nullptr, Json(), frame, made_id, arrays.count("edges") ? arrays.at("edges") : nullptr,
                                       record.value("sphere", Json()), made.at("intrinsic").get<bool>());
      } else if (made.at("kind") == "points") {
        object = cl::Manifold::points(arrays.at("positions"), name, frame, made_id);
      } else {
        throw std::invalid_argument(where + "a manifold of kind '" + made.at("kind").get<std::string>() + "' is not built yet");
      }
      if (const std::string homology = made.value("homology", std::string()); !homology.empty())   // its Betti numbers, as the implementation gave them
        if (const auto it = gives.find(role + "/" + homology); it != gives.end())
          std::static_pointer_cast<cl::Manifold>(object)->keep_homology(ops::integersOf(it->second, role + "/" + homology));
    } else if (kind == "field") {
      if (!objects.count(made.at("on").get<std::string>()) && made.contains("on_factors")) {   // a product the plan named: made again from its factors (the same factors, the same product)
        std::vector<std::shared_ptr<cl::Manifold>> factors;
        for (const auto& f : made.at("on_factors")) factors.push_back(as<cl::Manifold>(objects, f.get<std::string>(), "manifold"));
        objects[made.at("on").get<std::string>()] = cl::product(factors);
      }
      const auto on = as<cl::Manifold>(objects, made.at("on"), "manifold");
      const std::vector<int> ranks = ranks_in_key(made.at("cell"));
      const std::string unit = made.value("unit", std::string());
      std::shared_ptr<const cl::ArraySource> values;
      const Json declared = made.value("arrays", Json::array({"values"}));
      if (declared.size() == 1 && declared[0] == "values") {
        values = given(role, "values");
      } else {   // VALUES KEPT AS THEIR PARTS (a factored layout: draws, and right draws and weights when given; "name?": when the implementation gave it)
        const auto part = [&](const std::string& name) -> std::shared_ptr<const cl::ArraySource> {
          return gives.count(role + "/" + name) ? source_of(gives.at(role + "/" + name)) : nullptr;
        };
        values = cl::factored_source(given(role, "draws"), part("right_draws"), part("weights"));
      }
      if (made.at("value") == "labelling") object = cl::Field::labelling(on, values, made.at("labels").get<std::vector<std::string>>(), ranks.at(0), name, made_id);
      else if (ranks.size() > 1) object = cl::Field::stacked(on, values, ranks, name, "scalar", unit, made_id);
      else object = cl::Field::made(on, values, name, made.at("value").get<std::string>(), unit, made_id, ranks.at(0));
    } else {
      const auto from = as<cl::Manifold>(objects, made.at("from"), "manifold"), to = as<cl::Manifold>(objects, made.at("to"), "manifold");
      const std::string from_cell = made.at("from_cell"), to_cell = made.at("to_cell");
      if (made.at("layout") == "dense") object = cl::Operator::made(from, to, given(role, "values"), name, from_cell, to_cell, "scalar", made_id, record.empty() ? Json() : record);
      else object = cl::Operator::csr(from, to, given(role, "data"), given(role, "indices"), given(role, "indptr"), name, from_cell, to_cell, "scalar", made_id);
    }
    objects[made_id] = std::move(object);
  }
}

std::map<std::string, std::shared_ptr<cl::Instance>> execute_staged(const Composition& composition, Json* record) {
  const auto started = std::chrono::steady_clock::now();
  // every made object's id fixed first, so the description and the run name the same objects
  Composition c = composition;
  for (auto& s : c.steps) {
    if (s.operation.empty()) {
      if (s.output.empty()) s.output = io::uuid7();
      continue;
    }
    const auto* d = ops::findOperation(s.operation);
    const ops::OperationSignature* signature = !d ? nullptr : !s.function.empty() ? ops::findSignature(s.operation, s.function) : d->signatures.size() == 1 ? &d->signatures[0] : nullptr;
    if (signature)
      for (const auto& g : signature->gives)
        if (gives_object(*signature, g, s) && s.outputs[g.role].empty()) s.outputs[g.role] = io::uuid7();
  }
  const Description description = describe(c);   // the plan: refused here, before anything runs, when a step does not fit
  const Json& document = description.document;

  std::map<std::string, std::shared_ptr<cl::Instance>> objects;
  for (const auto& f : c.fields) objects[f->id()] = f;
  for (const auto& o : c.objects) objects[o->id()] = o;
  for (const auto& s : c.steps)
    if (s.op) objects[s.op->id()] = s.op;
  for (const auto& f : c.fields) {
    const auto m = std::get<std::shared_ptr<cl::Manifold>>(f->relation("manifold"));
    objects.emplace(m->id(), m);
    if (m->made_by())   // a product: its factors too (a step reads or makes on a factor)
      for (const auto& factor : cl::factor(m)) objects.emplace(factor->id(), factor);
  }
  std::map<std::size_t, Json> operation_of;
  for (const auto& entry : document.at("operations")) operation_of[entry.at("step").get<std::size_t>()] = entry;
  std::set<std::string> held;
  for (const auto& h : document.at("held")) held.insert(h.get<std::string>());
  // the objects each step reads, so a field step's output is kept when a later step reads it
  const auto read_after = [&](std::size_t from, const std::string& id) {
    for (std::size_t k = from; k < c.steps.size(); ++k) {
      for (const auto& [role, ref] : c.steps[k].inputs)
        if (ref == id) return true;
      if (c.steps[k].operator_id == id || c.steps[k].on == id) return true;
    }
    return false;
  };
  Json stages = Json::array();
  for (std::size_t i = 0; i < c.steps.size();) {
    const auto stage_started = std::chrono::steady_clock::now();
    if (!c.steps[i].operation.empty()) {
      run_operation(operation_of.at(i), objects);
      if (record)
        stages.push_back(Json{{"operation", c.steps[i].operation}, {"function", operation_of.at(i).at("function")},
                              {"seconds", std::chrono::duration<double>(std::chrono::steady_clock::now() - stage_started).count()}});
      ++i;
      continue;
    }
    // THE FIELD STEPS UNTIL THE NEXT IMPLEMENTATION: one composition of Operators on fields, composed first and run by the C++ engine
    Composition run;
    std::set<std::string> made_here, given_here;
    std::size_t j = i;
    for (; j < c.steps.size() && c.steps[j].operation.empty(); ++j) {
      const Step& s = c.steps[j];
      std::shared_ptr<cl::Operator> op = s.op;
      if (!op && !s.operator_id.empty()) op = as<cl::Operator>(objects, s.operator_id, "operator");
      if (!op) {
        const auto on = as<cl::Manifold>(objects, s.on, "manifold");
        op = cl::Operator::function(s.form, on, on, s.params, {}, s.name.empty() ? s.form : s.name, "0", "0");
      }
      for (const auto& [role, ref] : s.inputs)
        if (!made_here.count(ref) && given_here.insert(ref).second) run.fields.push_back(as<cl::Field>(objects, ref, "field"));
      run.steps.push_back(Step{op, s.inputs, s.output, s.name});
      made_here.insert(s.output);
    }
    for (std::size_t k = i; k < j; ++k)
      if (held.count(c.steps[k].output) || read_after(j, c.steps[k].output)) run.held.push_back(c.steps[k].output);
    if (!run.held.empty()) {
      Json part;
      for (auto& [id, object] : nxr::session::execute(run, record ? &part : nullptr)) objects[id] = std::move(object);
      if (record) stages.push_back(Json{{"fields", j - i}, {"run", part}, {"seconds", std::chrono::duration<double>(std::chrono::steady_clock::now() - stage_started).count()}});
    }
    i = j;
  }
  if (record) *record = Json{{"stages", stages}, {"seconds", std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()}};
  std::map<std::string, std::shared_ptr<cl::Instance>> out;
  for (const auto& id : held) out[id] = objects.at(id);
  return out;
}

bool gives_object(const ops::OperationSignature& signature, const ops::OperationObject& made, const Step& step) {
  if (!made.optional) return true;
  if (const auto named = step.outputs.find(made.role); named != step.outputs.end() && !named->second.empty()) return true;
  for (const auto& r : signature.reads)
    if (r.role == made.role) return !step.inputs.count(made.role);
  return false;
}

namespace {

// THE FACES' NAMES: one row each, the older name, the library row and implementation it runs, the arguments that name objects (argument -> role)
struct FaceName {
  std::string name;
  std::vector<std::pair<std::string, std::string>> reads;
  std::string selector;                                                    // an argument whose one key picks the row (empty: one row)
  std::vector<std::pair<std::string, std::pair<std::string, std::string>>> rows;   // the selector's key ("" when none) -> (library id, implementation)
};

const std::vector<FaceName>& face_names() {
  static const std::vector<FaceName> names{
      {"eigensolve", {{"surface", "surface"}, {"intrinsic", "triangulation"}}, "", {{"", {"L-M01", "hodgeDiracEigensolve"}}}},
      {"exterior_calculus", {{"surface", "surface"}}, "", {{"", {"L-M06", "assembleDECOperators"}}}},
      {"parametric", {}, "domain", {{"lattice", {"L-M26", "triangulated_lattice"}}, {"icosahedral", {"L-M27", "icosahedral_subdivision"}}}},
  };
  return names;
}

const FaceName* face_named(const std::string& name) {
  for (const auto& f : face_names())
    if (f.name == name) return &f;
  return nullptr;
}

const ops::OperationSignature& signature_of(const Step& step) {
  bind_implementations();
  const auto* signature = ops::findSignature(step.operation, step.function);
  if (!signature) throw std::invalid_argument(step.operation + " " + step.function + ": no implementation of the library runs as a step");
  return *signature;
}

}  // namespace

bool is_face_name(const std::string& name) { return face_named(name) != nullptr; }

Step face_step(const std::string& name, const Json& arguments) {
  const FaceName* face = face_named(name);
  if (!face) throw std::invalid_argument(name + ": no library row runs under this name");
  Step step;
  Json params = Json::object();
  std::string key;
  for (const auto& [argument, value] : arguments.items()) {
    if (argument == "made") continue;
    if (!face->selector.empty() && argument == face->selector) continue;
    const auto read = std::find_if(face->reads.begin(), face->reads.end(), [&](const auto& r) { return r.first == argument; });
    if (read == face->reads.end()) params[argument] = value;
    else if (!value.is_null()) {
      if (!value.is_string()) throw std::invalid_argument(name + ": `" + argument + "` is an object's id, not " + value.dump());
      step.inputs[read->second] = value.get<std::string>();
    }
  }
  if (!face->selector.empty()) {
    std::string keys;
    for (const auto& [k, row] : face->rows) keys += (keys.empty() ? "" : " or ") + k;
    const Json selected = arguments.value(face->selector, Json());
    if (!selected.is_object() || selected.size() != 1)
      throw std::invalid_argument(name + ": `" + face->selector + "` is one of " + keys + ", as {\"<key>\": {its parameters}}");
    key = selected.begin().key();
    if (std::none_of(face->rows.begin(), face->rows.end(), [&](const auto& r) { return r.first == key; })) throw std::invalid_argument(name + ": `" + face->selector + "` is " + keys + ", not '" + key + "'");
    if (!selected.begin().value().is_object()) throw std::invalid_argument(name + ": the " + face->selector + " '" + key + "' takes its parameters as an object");
    for (const auto& [k, v] : selected.begin().value().items()) params[k] = v;
  }
  const auto& row = std::find_if(face->rows.begin(), face->rows.end(), [&](const auto& r) { return r.first == key; })->second;
  step.operation = row.first;
  step.function = row.second;
  step.params = params;
  if (arguments.contains("made") && arguments["made"].is_object())
    for (const auto& [role, id] : arguments["made"].items())
      if (id.is_string()) step.outputs[role] = id.get<std::string>();
  return step;
}

Json face_ids(const std::string& name, const Json& arguments) {
  Json given = arguments;
  given.erase("made");
  const Step step = face_step(name, given);
  const auto& signature = signature_of(step);
  const std::string where = name + " (" + step.operation + " " + step.function + "): ";
  for (const auto& [key, value] : step.params.items()) {
    bool declared = false;
    for (const auto& q : signature.parameters) declared = declared || q.name == key;
    if (!declared) throw std::invalid_argument(where + "it takes no parameter '" + key + "'");
  }
  Json stated = stated_parameters(signature, step.params, where);
  for (const auto& q : signature.parameters)
    if (q.kind == "label") stated.erase(q.name);   // what names a made object, never how it is made
  io::Inputs inputs;
  for (const auto& [role, id] : step.inputs) inputs[role] = {id};
  const std::string derivation = io::derivation_id(step.operation, inputs, stated, step.function + " 1");
  Json ids = Json::object();
  for (const auto& g : signature.gives)
    if (gives_object(signature, g, step)) ids[g.role] = io::made_id(derivation, g.role);
  return ids;
}

std::vector<std::shared_ptr<cl::Instance>> run_face(const std::string& name, const Json& arguments,
                                                    const std::function<std::shared_ptr<cl::Instance>(const std::string&)>& object) {
  Json named = arguments;
  if (!named.contains("made") || !named["made"].is_object() || named["made"].empty()) named["made"] = face_ids(name, arguments);
  const Step step = face_step(name, named);
  Composition c;
  for (const auto& [role, id] : step.inputs) {
    auto o = object(id);
    if (!o) throw std::invalid_argument(name + ": no object " + id + " (its " + role + ") in this copy");
    c.objects.push_back(std::move(o));
  }
  c.steps.push_back(step);
  for (const auto& [role, id] : step.outputs) c.held.push_back(id);
  std::vector<std::shared_ptr<cl::Instance>> made;
  for (auto& [id, o] : execute_staged(c, nullptr)) made.push_back(std::move(o));
  return made;
}

}  // namespace nxr::session::dispatch
