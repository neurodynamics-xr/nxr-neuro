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

// AN IMPLEMENTATION RUN AS A STEP, applied by a face's name the library rows declare (OperationSignature::faces): its roles and ids from the one derivation
// (dispatch::made_ids: the row, the objects read, the stated parameters), run as ONE step of a composition planned and run by the generic dispatch (dispatch.h).
ObjectCallable face_callable(const std::string& name) {
  ObjectCallable c;
  c.roles = [name](const io::Json& a) {   // arguments that do not fit name no roles here; they are refused, with the reason, when their ids are asked
    try {
      return dispatch::face_roles(name, a);
    } catch (const std::invalid_argument&) {
      return std::vector<std::string>();
    }
  };
  c.ids = [name](const io::Json& a) {
    io::Json made = dispatch::face_ids(name, a);
    if (a.contains("made") && a["made"].is_object()) {   // a proposal that names every role's id keeps its own
      bool every = true;
      for (const auto& [role, made_id] : made.items()) every = every && a["made"].contains(role) && a["made"][role].is_string();
      if (every) return a["made"];
    }
    return made;
  };
  c.call = [name](const ObjectFinder& object, const io::Json& a) { return dispatch::run_face(name, a, object).made; };
  bool answers = false;   // a signature of this name declares an answer (no object)
  for (const auto& d : operators::operationLibrary())
    for (const auto& g : d.signatures)
      for (const auto& f : g.faces) answers = answers || (f.name == name && !g.answer.empty());
  if (answers) c.answer = [name](const ObjectFinder& object, const io::Json& a) { return dispatch::run_face(name, a, object).answer; };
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
    for (const auto& name : dispatch::face_names()) {
      if (out.count(name)) throw std::logic_error("the face's name " + name + " is also the function of a bound implementation: one name runs one implementation");
      steps.push_back(face_callable(name));
      out[name] = LibraryCallable{nullptr, &steps.back()};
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
