// nxr::session — THE OPERATIONS THE SESSION RUNS BY THEIR LIBRARY ROW (private to the session's sources). The operations library (nxr/core/operation.h)
// says which function implements an operation; for the implementations the session runs, its entry also carries the CALLABLE, bound here at start-up by
// library id, engine ("C++") and function. The session finds an operation by the function's name in the library and calls it: one route, no branch a name.
//
// An object callable takes the objects it is given (found by id: `object`, the session's) and the options, and returns the objects it computed, with the ids
// the operation's proposal gave them (`arguments.made`, {role: id}). Its `ids` gives those ids from the derivation (the inputs' ids, the options as stated
// with their defaults, the library row): the same inputs and options, the same ids in every copy. Each throws std::invalid_argument with the reason for
// arguments that do not fit.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "nxr/core/operation.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/json_text.h"

namespace nxr::session {

using ObjectFinder = std::function<std::shared_ptr<io::classes::Instance>(const std::string& id)>;
using Objects = std::vector<std::shared_ptr<io::classes::Instance>>;

/** the session's kind of callable: what an implementation of the library takes and gives when the session runs it */
struct ObjectCallable final : operators::OperationCallable {
  /** the computed objects' roles, in the order they are computed */
  std::function<std::vector<std::string>(const io::Json& arguments)> roles;
  /** the ids the derivation gives the roles ({role: id}); a proposal that names every role's id keeps its own. `object` finds the objects it reads (a made
   *  object whose id io derives from their attributes needs them) */
  std::function<io::Json(const ObjectFinder& object, const io::Json& arguments)> ids;
  /** run it: the computed objects, with the ids of `arguments.made` */
  std::function<Objects(const ObjectFinder& object, const io::Json& arguments)> call;
  /** an implementation whose signature declares an ANSWER (no object: a note the session returns): run it and give the answer; empty for the others */
  std::function<io::Json(const ObjectFinder& object, const io::Json& arguments)> answer;
};

/** an operation of the library the session runs by its callable: the declaration (its row) and the callable bound into its C++ entry */
struct LibraryCallable {
  const operators::OperationDeclaration* operation = nullptr;
  const ObjectCallable* callable = nullptr;
  explicit operator bool() const { return callable != nullptr; }
};

/** the operation whose C++ implementation is the function `name`, with its bound callable; empty when the library binds none under that name. The session's
 *  implementations are bound into the library on the first call (once, from any thread). */
LibraryCallable library_callable(const std::string& name);
/** every function name the session runs by the library (the check that the type schema's operation list holds each one) */
std::vector<std::string> library_callable_names();

/** bind one C++ implementation of the library row `id` (the function `function`, declared in that row) to its callable: what each family of implementations
 *  calls from its own binding function; std::invalid_argument when the row declares no such implementation */
void bind_object_callable(const std::string& id, const std::string& function, ObjectCallable callable);

}  // namespace nxr::session
