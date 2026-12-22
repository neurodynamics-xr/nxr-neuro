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
#include "nxr/anatomy/operation_implementations.h"
#include "nxr/exterior_calculus/operation_implementations.h"
#include "nxr/geometry/operation_implementations.h"
#include "nxr/io/identity.h"
#include "nxr/io/uuid.h"
#include "nxr/linear_algebra/expression.h"
#include "nxr/grids/operation_implementations.h"
#include "nxr/meeg/sensors/operation_implementations.h"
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
  nxr::grid::bindGridImplementations();
  nxr::meeg::bindSensorImplementations();
  nxr::geometry::bindAnatomyImplementations();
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
  if (kind == "records") {
    ops::OperationRecords records;
    for (const auto& r : v) {
      std::map<std::string, ops::OperationEntry> record;
      for (const auto& [key, x] : r.items()) {
        if (x.is_boolean()) record[key] = x.get<bool>();
        else if (x.is_number()) record[key] = x.get<double>();
        else if (x.is_string()) record[key] = x.get<std::string>();
        else if (x.is_object()) record[key] = x.get<std::map<std::string, double>>();
        else record[key] = x.get<std::vector<double>>();
      }
      records.push_back(std::move(record));
    }
    return records;
  }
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

Json run_operation(const Json& entry, std::map<std::string, std::shared_ptr<cl::Instance>>& objects) {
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
  std::set<std::string> optional;   // parts of a field an earlier step made, given only when its implementation gave them: read when present
  for (const auto& k : entry.value("optional_arrays", Json::array())) optional.insert(k.get<std::string>());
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
    if (!src && optional.count(key)) continue;
    if (!src) throw std::invalid_argument(where + "its '" + role + "' holds no array '" + name + "'");
    read_sources[key] = src;
    reads[key] = array_of(src);
  }
  // ATTRIBUTES LEFT TO THE RUN: a count of cells an earlier step's made object did not know when planned (null) is read now from the object itself
  Json stated = entry.at("params");
  for (const auto& [role, id] : entry.at("reads").items()) {
    const std::string key = role + "_cells";
    if (!stated.contains(key) || !stated[key].is_array()) continue;
    bool left = false;
    for (const auto& c : stated[key]) left = left || c.is_null();
    if (!left) continue;
    auto object = objects.at(id.get<std::string>());
    std::shared_ptr<cl::Manifold> m = std::dynamic_pointer_cast<cl::Manifold>(object);
    if (const auto f = std::dynamic_pointer_cast<cl::Field>(object)) m = std::get<std::shared_ptr<cl::Manifold>>(f->relation("manifold"));
    if (!m) continue;
    for (int r = 0; r < 4; ++r)
      if (const auto c = m->cells(r); c && stated[key][static_cast<std::size_t>(r)].is_null()) stated[key][static_cast<std::size_t>(r)] = *c;
  }
  ops::OperationParameters parameters;
  for (const auto& [name, value] : stated.items()) {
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
  const auto record_of = [&](const Json& entries, const std::string& role) {
    Json record = Json::object();
    for (const auto& entry_text : entries) {
      const std::string text = entry_text.get<std::string>();
      const auto eq = text.find('='), brace = text.find('{');
      const std::string key = text.substr(0, std::min(eq, brace)), array = role + "/" + text.substr(eq + 1);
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
    const Json record = record_of(made.value("record", Json::array()), role);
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
      } else if (made.at("kind") == "volume") {   // a tetrahedral mesh
        object = cl::Manifold::tetrahedral(arrays.at("positions"), arrays.at("volumes"), name, frame, made_id);
      } else if (made.at("kind") == "lattice") {   // a lattice of the planned shape, placed by its transform
        std::vector<std::int64_t> shape;
        for (const auto& n : made.at("shape")) shape.push_back(n.get<std::int64_t>());
        std::vector<double> voxel_to_mm;
        if (arrays.count("voxel_to_mm")) voxel_to_mm = ops::realsOf(array_of(arrays.at("voxel_to_mm")), role + "/voxel_to_mm");
        object = cl::Manifold::volume(shape, voxel_to_mm, {"i", "j", "k"}, name, frame, made_id);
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
        auto product = cl::product(factors);
        if (made.value("on_made", false) && product->id() != made.at("on").get<std::string>())   // a product of made factors: io derives the id the plan named
          throw std::invalid_argument(where + "the product of its " + role + "'s factors is '" + product->id() + "', not the planned '" + made.at("on").get<std::string>() + "'");
        objects[made.at("on").get<std::string>()] = std::move(product);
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
      std::string value = made.at("value");
      if (made.contains("complex_when") && !reads.count(made.at("complex_when").get<std::string>())) value = "scalar";   // the part that makes it complex is absent
      if (value == "labelling") object = cl::Field::labelling(on, values, made.at("labels").get<std::vector<std::string>>(), ranks.at(0), name, made_id);
      else if (ranks.size() > 1) object = cl::Field::stacked(on, values, ranks, name, "scalar", unit, made_id);
      else object = cl::Field::made(on, values, name, value, unit, made_id, ranks.at(0));
    } else {
      const auto from = as<cl::Manifold>(objects, made.at("from"), "manifold"), to = as<cl::Manifold>(objects, made.at("to"), "manifold");
      const std::string from_cell = made.at("from_cell"), to_cell = made.at("to_cell");
      if (made.at("layout") == "function") object = cl::Operator::function(made.at("form"), from, to, record, {}, name, from_cell, to_cell, made_id);   // no array: its record is its parameters
      else if (made.at("layout") == "dense") object = cl::Operator::made(from, to, given(role, "values"), name, from_cell, to_cell, "scalar", made_id, record.empty() ? Json() : record);
      else object = cl::Operator::csr(from, to, given(role, "data"), given(role, "indices"), given(role, "indptr"), name, from_cell, to_cell, "scalar", made_id);
    }
    objects[made_id] = std::move(object);
  }
  if (!entry.contains("answer")) return Json();
  Json answer = record_of(entry.at("answer"), "answer");
  if (entry.contains("answer_text"))
    for (const auto& [key, text] : entry.at("answer_text").items()) answer[key] = text;
  return answer;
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
    const ops::OperationSignature* signature = !d ? nullptr : signature_named(s);
    if (signature)
      for (const auto& [made, role] : made_roles(*signature, s))
        if (s.outputs[role].empty()) s.outputs[role] = io::uuid7();
  }
  const Description description = describe(c);   // the plan: refused here, before anything runs, when a step does not fit
  const Json& document = description.document;

  std::map<std::string, std::shared_ptr<cl::Instance>> objects;
  for (const auto& f : c.fields) objects[f->id()] = f;
  for (const auto& o : c.objects) {
    objects[o->id()] = o;
    if (const auto op = std::dynamic_pointer_cast<cl::Operator>(o))   // the manifolds an operator acts between: a step reads or makes on them
      for (const char* end : {"from_manifold", "to_manifold"}) {
        const cl::Related related = op->relation(end);
        if (const auto m = std::get_if<std::shared_ptr<cl::Manifold>>(&related); m && *m) objects.emplace((*m)->id(), *m);
      }
  }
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
      const Json answer = run_operation(operation_of.at(i), objects);
      if (record) {
        stages.push_back(Json{{"operation", c.steps[i].operation}, {"function", operation_of.at(i).at("function")}, {"step", i},
                              {"seconds", std::chrono::duration<double>(std::chrono::steady_clock::now() - stage_started).count()}});
        if (!answer.is_null()) stages.back()["answer"] = answer;
      }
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

namespace {
// whether a made object's `when` holds: the parameter is stated (no "="), or its stated value equals the text after "="
bool when_holds(const ops::OperationSignature& signature, const ops::OperationObject& made, const Step& step) {
  if (made.when.empty()) return true;
  if (made.when[0] == '+') return step.inputs.count(made.when.substr(1)) || step.inputs.count(made.when.substr(1) + "_0");   // the step reads the object `role` (a list: its first entry)
  const auto eq = made.when.find('=');
  const std::string name = made.when.substr(0, eq);
  bool declared = false;
  for (const auto& q : signature.parameters) declared = declared || q.name == name;
  if (!declared) throw std::invalid_argument(signature.function + ": the condition '" + made.when + "' of its '" + made.role + "' names no parameter it takes");
  const Json stated = stated_parameters(signature, step.params, step.operation + " " + signature.function + ": ");
  const Json& value = stated.contains(name) ? stated[name] : Json();
  if (value.is_null()) return false;
  if (eq == std::string::npos) return true;
  const std::string want = made.when.substr(eq + 1);
  return value.is_string() ? value.get<std::string>() == want : value.dump() == want;
}
}  // namespace

bool gives_object(const ops::OperationSignature& signature, const ops::OperationObject& made, const Step& step) {
  if (!when_holds(signature, made, step)) return false;
  if (!made.count.empty()) return true;   // a list: its entries are made (its count may be 0)
  if (!made.optional) return true;
  if (const auto named = step.outputs.find(made.role); named != step.outputs.end() && !named->second.empty()) return true;
  for (const auto& r : signature.reads)
    if (r.role == made.role) return !step.inputs.count(made.role);
  return false;
}

namespace {

// the entries of a list role a step names: role_0, role_1, ... in order (stopping at the first gap)
std::vector<std::string> list_entries(const std::string& role, const std::map<std::string, std::string>& named) {
  std::vector<std::string> out;
  for (std::size_t k = 0;; ++k) {
    const auto it = named.find(role + "_" + std::to_string(k));
    if (it == named.end()) return out;
    out.push_back(it->second);
  }
}

// a list's count, a formula of the stated whole parameters and the read lists' lengths (<role>_count)
std::int64_t list_count(const ops::OperationSignature& signature, const ops::OperationObject& made, const Step& step, const std::string& where) {
  std::map<std::string, double> numbers;
  for (const auto& r : signature.reads)
    if (!r.count.empty()) numbers[r.role + "_count"] = static_cast<double>(list_entries(r.role, step.inputs).size());
  const Json params = stated_parameters(signature, step.params, where);
  for (const auto& q : signature.parameters)
    if (q.kind == "whole" && params.contains(q.name) && params[q.name].is_number()) numbers[q.name] = params[q.name].get<double>();
  const auto e = ops::Expression::parse(made.count);
  std::vector<const double*> columns;
  for (const auto& v : e.variables()) {
    if (!numbers.count(v))
      throw std::invalid_argument(where + "the count of its list '" + made.role + "' (" + made.count + ") reads '" + v + "', which is neither a whole parameter stated nor a read list's length");
    columns.push_back(&numbers.at(v));
  }
  double n = 0;
  e.evaluate(columns, 1, &n);
  if (!(n >= 0) || std::floor(n) != n) throw std::invalid_argument(where + "its list '" + made.role + "' would hold " + std::to_string(n) + " objects (" + made.count + ")");
  return static_cast<std::int64_t>(n);
}

}  // namespace

std::vector<std::pair<const ops::OperationObject*, std::string>> made_roles(const ops::OperationSignature& signature, const Step& step) {
  const std::string where = step.operation + " " + signature.function + ": ";
  std::vector<std::pair<const ops::OperationObject*, std::string>> out;
  for (const auto& g : signature.gives) {
    if (!gives_object(signature, g, step)) continue;
    if (g.count.empty()) {
      out.emplace_back(&g, g.role);
      continue;
    }
    const std::int64_t n = list_count(signature, g, step, where);
    for (std::int64_t k = 0; k < n; ++k) out.emplace_back(&g, g.role + "_" + std::to_string(k));
  }
  return out;
}

Json made_ids(const ops::OperationSignature& signature, const Step& step) {
  const std::string where = step.operation + " " + signature.function + ": ";
  for (const auto& [key, value] : step.params.items()) {
    bool declared = false;
    for (const auto& q : signature.parameters) declared = declared || q.name == key;
    if (!declared) throw std::invalid_argument(where + "it takes no parameter '" + key + "'");
  }
  Json stated = stated_parameters(signature, step.params, where);
  for (const auto& q : signature.parameters)
    if (q.kind == "label") stated.erase(q.name);   // what names a made object, never how it is made
  io::Inputs inputs;
  for (const auto& r : signature.reads) {
    if (r.count.empty()) {
      if (const auto it = step.inputs.find(r.role); it != step.inputs.end()) inputs[r.role] = {it->second};
    } else if (auto entries = list_entries(r.role, step.inputs); !entries.empty()) {
      inputs[r.role] = std::move(entries);
    }
  }
  const std::string derivation = io::derivation_id(step.operation, inputs, stated, signature.function + " 1");
  Json ids = Json::object();
  for (const auto& [made, role] : made_roles(signature, step)) ids[role] = io::made_id(derivation, role);
  return ids;
}

const ops::OperationSignature* signature_named(const Step& step) {
  const auto* d = ops::findOperation(step.operation);
  if (!d) return nullptr;
  if (!step.function.empty()) return ops::findSignature(step.operation, step.function);
  if (d->signatures.size() == 1) return &d->signatures[0];
  // SEVERAL IMPLEMENTATIONS AND NONE NAMED: the one whose every read that is neither optional nor derived the step names (a list by its first entry), when one alone does
  const ops::OperationSignature* found = nullptr;
  for (const auto& g : d->signatures) {
    bool fits = true;
    for (const auto& r : g.reads) {
      if (r.optional || (r.object == "manifold" && !r.on.empty())) continue;
      fits = fits && step.inputs.count(r.count.empty() ? r.role : r.role + "_0");
    }
    if (!fits) continue;
    if (found) return nullptr;
    found = &g;
  }
  return found;
}

const ops::OperationSignature& signature_of(const Step& step) {
  bind_implementations();
  const ops::OperationSignature* signature = signature_named(step);
  if (!signature) throw std::invalid_argument(step.operation + " " + step.function + ": no implementation of the library runs as a step");
  return *signature;
}

namespace {

// THE FACES' NAMES, read from the library rows: each (row, signature, face) that declares a face's name
struct FaceRow {
  const ops::OperationDeclaration* row;
  const ops::OperationSignature* signature;
  const ops::OperationFace* face;
};

std::vector<FaceRow> rows_named(const std::string& name) {
  std::vector<FaceRow> out;
  for (const auto& d : ops::operationLibrary())
    for (const auto& g : d.signatures)
      for (const auto& f : g.faces)
        if (f.name == name) out.push_back({&d, &g, &f});
  return out;
}

}  // namespace

bool is_face_name(const std::string& name) { return !rows_named(name).empty(); }

std::vector<std::string> face_names() {
  std::set<std::string> names;
  for (const auto& d : ops::operationLibrary())
    for (const auto& g : d.signatures)
      for (const auto& f : g.faces) names.insert(f.name);
  return {names.begin(), names.end()};
}

Step face_step(const std::string& name, const Json& arguments) {
  const std::vector<FaceRow> rows = rows_named(name);
  if (rows.empty()) throw std::invalid_argument(name + ": no library row runs under this name");
  // the row: the one, or the one whose selector's key the arguments name
  const FaceRow* chosen = rows.size() == 1 && rows[0].face->selector.empty() ? &rows[0] : nullptr;
  std::string selector, key;
  bool by_text = false;
  if (!chosen) {
    selector = rows[0].face->selector.substr(0, rows[0].face->selector.find('='));
    std::string keys;
    for (const auto& r : rows) keys += (keys.empty() ? "" : " or ") + r.face->selector.substr(r.face->selector.find('=') + 1);
    const Json selected = arguments.value(selector, Json());
    by_text = selected.is_string();   // a text names the implementation (direction: "forward"); an object of one key also states its parameters
    if (!by_text && (!selected.is_object() || selected.size() != 1)) throw std::invalid_argument(name + ": `" + selector + "` is one of " + keys + ", as {\"<key>\": {its parameters}}, or the key as a text");
    key = by_text ? selected.get<std::string>() : selected.begin().key();
    for (const auto& r : rows)
      if (r.face->selector == selector + "=" + key) chosen = &r;
    if (!chosen) throw std::invalid_argument(name + ": `" + selector + "` is " + keys + ", not '" + key + "'");
    if (!by_text && !selected.begin().value().is_object()) throw std::invalid_argument(name + ": the " + selector + " '" + key + "' takes its parameters as an object");
  }
  const ops::OperationSignature& signature = *chosen->signature;
  Step step;
  step.operation = chosen->row->id;
  step.function = signature.function;
  Json params = Json::object();
  bool name_is_parameter = false;
  for (const auto& q : signature.parameters) name_is_parameter = name_is_parameter || q.name == "name";
  for (const auto& [argument, value] : arguments.items()) {
    if (argument == "made" || argument == selector) continue;
    if (argument == "name" && !name_is_parameter) {   // the stem of the made objects' names
      if (value.is_string()) step.name = value.get<std::string>();
      continue;
    }
    std::string role = argument;
    for (const auto& [older, renamed] : chosen->face->renames)
      if (older == argument) role = renamed;
    const ops::OperationObject* read = nullptr;
    for (const auto& r : signature.reads)
      if (r.role == role) read = &r;
    if (!read) {
      params[argument] = value;
      continue;
    }
    if (value.is_null()) continue;
    if (!read->count.empty()) {   // a list: its ids, in order, as role_0, role_1, ...
      if (!value.is_array() || value.empty()) throw std::invalid_argument(name + ": `" + argument + "` is a list of object ids");
      for (std::size_t k = 0; k < value.size(); ++k) {
        if (!value[k].is_string()) throw std::invalid_argument(name + ": `" + argument + "` holds object ids, not " + value[k].dump());
        step.inputs[role + "_" + std::to_string(k)] = value[k].get<std::string>();
      }
      continue;
    }
    if (!value.is_string()) throw std::invalid_argument(name + ": `" + argument + "` is an object's id, not " + value.dump());
    step.inputs[role] = value.get<std::string>();
  }
  if (!key.empty() && !by_text)
    for (const auto& [k, v] : arguments.at(selector).begin().value().items()) params[k] = v;
  for (const auto& [path, role] : chosen->face->lifts) {   // an object id inside a record: lifted into the list read `role`, the entry its index
    const std::string parameter = path.substr(0, path.find('.')), entry = path.substr(path.find('.') + 1);
    if (!params.contains(parameter) || !params[parameter].is_array()) continue;
    std::size_t next = 0;
    while (step.inputs.count(role + "_" + std::to_string(next))) ++next;
    for (auto& record : params[parameter]) {
      if (!record.is_object() || !record.contains(entry)) continue;
      if (!record[entry].is_string()) throw std::invalid_argument(name + ": `" + parameter + "` entry `" + entry + "` is an object's id, not " + record[entry].dump());
      step.inputs[role + "_" + std::to_string(next)] = record[entry].get<std::string>();
      record[entry] = next++;
    }
  }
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
  for (const auto& r : signature.reads)   // an object it reads and that has no default is named
    if (!r.optional && (r.object != "manifold" || r.on.empty()) && (r.count.empty() ? !step.inputs.count(r.role) : !step.inputs.count(r.role + "_0")))
      throw std::invalid_argument(name + ": `" + r.role + "` names the " + r.object + " it reads (it has no default)");
  if (signature.answer.empty() && !signature.gives.empty() && made_roles(signature, step).empty())
    throw std::invalid_argument(name + ": nothing to make: none of the objects it makes follows an object it is given (" + signature.function + ")");
  return made_ids(signature, step);
}

std::vector<std::string> face_roles(const std::string& name, const Json& arguments) {
  Json given = arguments;
  given.erase("made");
  const Step step = face_step(name, given);
  std::vector<std::string> roles;
  for (const auto& [made, role] : made_roles(signature_of(step), step)) roles.push_back(role);
  return roles;
}

FaceRun run_face(const std::string& name, const Json& arguments, const std::function<std::shared_ptr<cl::Instance>(const std::string&)>& object) {
  Json named = arguments;
  if (!named.contains("made") || !named["made"].is_object() || named["made"].empty()) named["made"] = face_ids(name, arguments);
  const Step step = face_step(name, named);
  Composition c;
  for (const auto& [role, id] : step.inputs) {
    auto o = object(id);
    if (!o) throw std::invalid_argument(name + ": no object " + id + " (its " + role + ") in this copy");
    if (const auto f = std::dynamic_pointer_cast<cl::Field>(o)) c.fields.push_back(f);
    else c.objects.push_back(std::move(o));
  }
  c.steps.push_back(step);
  for (const auto& [role, id] : step.outputs) c.held.push_back(id);
  FaceRun out;
  Json record;
  auto objects = execute_staged(c, &record);
  for (const auto& [made, role] : made_roles(signature_of(step), step)) {   // in the order of the signature's gives, as a node's outputs are its roles in order
    const auto named = step.outputs.find(role);
    const auto it = named == step.outputs.end() ? objects.end() : objects.find(named->second);
    if (it != objects.end()) out.made.push_back(std::move(it->second));
  }
  for (const auto& stage : record.at("stages"))
    if (stage.contains("answer")) out.answer = stage.at("answer");
  return out;
}

}  // namespace nxr::session::dispatch
