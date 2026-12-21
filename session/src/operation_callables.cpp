// nxr::session — the operations the session runs by their library row (operation_callables.h).
#include "operation_callables.h"

#include <deque>
#include <map>
#include <mutex>
#include <stdexcept>

#include "dispatch.h"
#include "lattice_operations.h"
#include "nxr/io/identity.h"
#include "nxr/session/describe.h"
#include "product_operations.h"
#include "runtime_fields.h"
#include "view_fields.h"
#include "volume_operations.h"

namespace nxr::session {

namespace {

// every family of implementations the session runs by the library binds its callables here, once
void bind_every_family() {
  runtime_fields::bind_implementations();
  view_fields::bind_implementations();
  product_operations::bind_implementations();
  lattice_operations::bind_implementations();
  volume_operations::bind_implementations();
}

// THE FACES' NAMES OF IMPLEMENTATIONS RUN AS STEPS: the name a face (Python, WebAssembly, a pipeline's node) applies, and the library row whose signature of the
// function of that name runs it (nxr/core/operation.h). Only a mapping: what the step reads, states and makes is the signature's.
const std::map<std::string, std::string>& step_names() {
  static const std::map<std::string, std::string> names = {{"eigenmode_gain", "L-F02"}, {"noise_field", "L-C04"}, {"delta_field", "L-C04"}, {"flow_split", "L-E10"}, {"cross_spectrum", "L-M40"}, {"product_swap", "L-E14"}, {"diagonal_pullback", "L-M41"},
          {"phase_current", "L-D12"}, {"product_gain", "L-E15"}, {"product_laplacian", "L-E13"}};
  return names;
}

// the arguments of a step run by name: each object the signature reads, by its role (refused when one it needs is missing), and each parameter as stated or its
// fallback (refused when one with no fallback is missing), the same rule as the plan's
io::Inputs step_inputs(const std::string& function, const operators::OperationSignature& signature, const io::Json& a) {
  io::Inputs inputs;
  for (const auto& r : signature.reads) {
    if (r.object == "manifold" && !r.on.empty()) continue;   // derived by the plan from another object it reads
    if (a.contains(r.role) && a[r.role].is_string()) inputs[r.role] = {a[r.role].get<std::string>()};
    else if (!r.optional) throw std::invalid_argument(function + ": `" + r.role + "` names the " + r.object + " it reads (it has no default)");
  }
  return inputs;
}
io::Json step_parameters(const std::string& function, const operators::OperationSignature& signature, const io::Json& a) {
  io::Json parameters = io::Json::object();
  for (const auto& q : signature.parameters) {
    if (a.contains(q.name) && !a[q.name].is_null()) parameters[q.name] = a[q.name];
    else if (!q.fallback.empty()) parameters[q.name] = io::Json::parse(q.fallback);
    else throw std::invalid_argument(function + ": `" + q.name + "` (" + q.meaning + ") is not stated, and it has no default");
  }
  return parameters;
}

// AN IMPLEMENTATION RUN AS A STEP, applied by its face's name: its roles are the signature's made objects; their ids derive from the library row, the objects read
// and the parameters as stated (the same inputs and options, the same ids in every copy); it runs as ONE step of a composition, planned and run by the generic
// dispatch (dispatch.h). `name` (optional) is the stem of the made objects' names.
ObjectCallable step_callable(const std::string& id, const operators::OperationSignature& signature) {
  ObjectCallable c;
  c.roles = [signature](const io::Json&) {
    std::vector<std::string> roles;
    for (const auto& g : signature.gives) roles.push_back(g.role);
    return roles;
  };
  c.ids = [id, signature](const io::Json& a) {
    const io::Inputs inputs = step_inputs(signature.function, signature, a);
    const std::string derivation = io::derivation_id(id, inputs, step_parameters(signature.function, signature, a), signature.function + " 1");
    io::Json made = io::Json::object();
    for (const auto& g : signature.gives) made[g.role] = io::made_id(derivation, g.role);
    if (a.contains("made") && a["made"].is_object()) {   // a proposal that names every role's id keeps its own
      bool every = true;
      for (const auto& [role, made_id] : made.items()) every = every && a["made"].contains(role) && a["made"][role].is_string();
      if (every) return a["made"];
    }
    return made;
  };
  c.call = [id, signature](const ObjectFinder& object, const io::Json& a) {
    const io::Inputs inputs = step_inputs(signature.function, signature, a);
    (void)step_parameters(signature.function, signature, a);
    Composition composition;
    Step step;
    step.operation = id;
    step.function = signature.function;
    for (const auto& [role, ids] : inputs) {
      const auto read = object(ids.front());
      if (const auto field = std::dynamic_pointer_cast<io::classes::Field>(read)) composition.fields.push_back(field);
      else composition.objects.push_back(read);
      step.inputs[role] = ids.front();
    }
    for (const auto& q : signature.parameters)
      if (a.contains(q.name) && !a[q.name].is_null()) step.params[q.name] = a[q.name];
    const io::Json made = a.value("made", io::Json::object());
    for (const auto& g : signature.gives) {
      if (!made.contains(g.role) || !made[g.role].is_string()) throw std::invalid_argument(signature.function + ": its made objects have no ids (propose it)");
      step.outputs[g.role] = made[g.role].get<std::string>();
      composition.held.push_back(made[g.role].get<std::string>());
    }
    if (a.contains("name") && a["name"].is_string()) step.name = a["name"].get<std::string>();
    composition.steps.push_back(std::move(step));
    auto run = dispatch::execute_staged(composition, nullptr);
    Objects out;
    for (const auto& g : signature.gives) out.push_back(run.at(made[g.role].get<std::string>()));
    return out;
  };
  return c;
}

// the bound callables by function name, read from the library's entries after binding; the faces' names of implementations run as steps beside them
const std::map<std::string, LibraryCallable>& by_name() {
  static std::deque<ObjectCallable> steps;   // the callables of the faces' names (kept for the program's life: the table points at them)
  static const std::map<std::string, LibraryCallable> table = [] {
    bind_every_family();
    dispatch::bind_implementations();
    std::map<std::string, LibraryCallable> out;
    for (const auto& d : operators::operationLibrary())
      for (const auto& r : d.realisations)
        if (r.engine == "C++" && r.callable)
          if (const auto* c = dynamic_cast<const ObjectCallable*>(r.callable.get())) out[r.function] = LibraryCallable{&d, c};
    for (const auto& [name, id] : step_names()) {
      const auto* signature = operators::findSignature(id, name);
      if (!signature) throw std::logic_error("the face's name " + name + " maps to " + id + ", whose library entry declares no such implementation run as a step");
      steps.push_back(step_callable(id, *signature));
      out[name] = LibraryCallable{operators::findOperation(id), &steps.back()};
    }
    return out;
  }();
  return table;
}

}  // namespace

void bind_object_callable(const std::string& id, const std::string& function, ObjectCallable callable) {
  operators::bindOperationCallable(id, "C++", function, std::make_shared<const ObjectCallable>(std::move(callable)));
}

LibraryCallable library_callable(const std::string& name) {
  const auto& table = by_name();
  const auto it = table.find(name);
  return it == table.end() ? LibraryCallable{} : it->second;
}

std::vector<std::string> library_callable_names() {
  std::vector<std::string> names;
  for (const auto& [name, entry] : by_name()) names.push_back(name);
  return names;
}

}  // namespace nxr::session
