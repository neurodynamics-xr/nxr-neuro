// THE GENERIC DISPATCH (dispatch.h): an implementation run as a step from its entry of the description, and a composition whose steps give objects run in
// order on the C++ engine. Nothing here knows an operation: what is read, stated and made comes from the description's entry (the plan of description.cpp,
// made from the library's signatures and the objects' attributes).
#include "dispatch.h"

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
  if (kind == "text") return v.get<std::string>();
  if (kind == "texts") return v.get<std::vector<std::string>>();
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
  // WHAT IT GIVES, in the signature's order, by the ids and attributes the plan gave them
  for (const auto& made : entry.at("gives")) {
    const std::string role = made.at("role"), kind = made.at("class"), made_id = made.at("id"), name = made.at("name");
    std::shared_ptr<cl::Instance> object;
    if (kind == "manifold") {
      std::map<std::string, std::shared_ptr<const cl::ArraySource>> arrays;
      for (const auto& [array_name, from] : made.at("arrays").items())
        arrays[array_name] = from.contains("read") ? read_sources.at(from.at("read").get<std::string>()) : given(role, array_name);
      const Json frame = made.at("frame");
      if (made.at("kind") == "surface") {
        object = cl::Manifold::surface(arrays.at("positions"), arrays.at("faces"), name, nullptr, Json(), frame, made_id, arrays.count("edges") ? arrays.at("edges") : nullptr, Json(),
                                       made.at("intrinsic").get<bool>());
      } else if (made.at("kind") == "points") {
        object = cl::Manifold::points(arrays.at("positions"), name, frame, made_id);
      } else {
        throw std::invalid_argument(where + "a manifold of kind '" + made.at("kind").get<std::string>() + "' is not built yet");
      }
    } else if (kind == "field") {
      if (!objects.count(made.at("on").get<std::string>()) && made.contains("on_factors")) {   // a product the plan named: made again from its factors (the same factors, the same product)
        std::vector<std::shared_ptr<cl::Manifold>> factors;
        for (const auto& f : made.at("on_factors")) factors.push_back(as<cl::Manifold>(objects, f.get<std::string>(), "manifold"));
        objects[made.at("on").get<std::string>()] = cl::product(factors);
      }
      const auto on = as<cl::Manifold>(objects, made.at("on"), "manifold");
      const std::vector<int> ranks = ranks_in_key(made.at("cell"));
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
      else if (ranks.size() > 1) object = cl::Field::stacked(on, values, ranks, name, "scalar", "", made_id);
      else object = cl::Field::made(on, values, name, made.at("value").get<std::string>(), "", made_id, ranks.at(0));
    } else {
      const auto from = as<cl::Manifold>(objects, made.at("from"), "manifold"), to = as<cl::Manifold>(objects, made.at("to"), "manifold");
      const std::string from_cell = made.at("from_cell"), to_cell = made.at("to_cell");
      if (made.at("layout") == "dense") object = cl::Operator::made(from, to, given(role, "values"), name, from_cell, to_cell, "scalar", made_id);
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
        if (s.outputs[g.role].empty()) s.outputs[g.role] = io::uuid7();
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

}  // namespace nxr::session::dispatch
