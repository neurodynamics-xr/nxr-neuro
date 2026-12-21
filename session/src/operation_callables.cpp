// nxr::session — the operations the session runs by their library row (operation_callables.h).
#include "operation_callables.h"

#include <map>
#include <mutex>

#include "lattice_operations.h"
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

// the bound callables by function name, read from the library's entries after binding
const std::map<std::string, LibraryCallable>& by_name() {
  static const std::map<std::string, LibraryCallable> table = [] {
    bind_every_family();
    std::map<std::string, LibraryCallable> out;
    for (const auto& d : operators::operationLibrary())
      for (const auto& r : d.realisations)
        if (r.engine == "C++" && r.callable)
          if (const auto* c = dynamic_cast<const ObjectCallable*>(r.callable.get())) out[r.function] = LibraryCallable{&d, c};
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
