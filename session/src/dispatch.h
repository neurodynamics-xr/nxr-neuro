#pragma once
// THE GENERIC DISPATCH (session-internal): runs a composition whose steps give objects of any class, on the C++ engine.
//   gives_objects     a composition with a step that runs an implementation (Step::operation), names an Operator by id or a form on a manifold, or with
//                     objects given beside its fields: described and checked by the plan (description.cpp), run here
//   run_operation     ONE implementation run as a step, from its entry of the description's `operations`: the arrays it reads (each read in place when it is
//                     in memory), its parameters as stated (with the attributes the plan stated), the library's callable (an ArrayCallable bound by the
//                     toolbox that holds the maths), and the objects it gives built from its arrays, by the ids and attributes the plan gave them.
//                     No operation is named here: what is read and made comes from the entry alone.
//   execute_staged    the composition in order: each implementation by run_operation; each run of field steps between them as ONE composition of Operators
//                     on fields (describe, compose first, the C++ engine), its outputs that later steps read or that are held kept
//   gives_object      whether a step makes a made object of its signature: always, but an optional one, made when the step names its id or when the read
//                     object of the same role is left out
//   stated_parameters a step's parameters as the plan states them (each stated or its fallback, of its kind; formulas canonical), refused with the reason
//   THE FACES' NAMES  the older names the faces (command line, Python, WebAssembly) call an operation by, each mapped to its library row and implementation
//                     (one table): the arguments that name objects become the step's reads by role, the others its parameters; a name with a selector (a
//                     parametric surface's `domain`) picks the row by the selector's one key and takes its entries as parameters. Nothing else is done here:
//                     the step is planned and run as any step is. face_ids gives the made objects' ids from the derivation (the row, the reads' ids, the
//                     stated parameters but labels), so every copy and every run of the same step names the same objects.
#include <functional>
#include <map>
#include <memory>
#include <string>

#include "nxr/core/operation.h"
#include "nxr/io/classes/classes.h"
#include "nxr/session/describe.h"

namespace nxr::session {

bool gives_objects(const Composition& composition);

namespace dispatch {

/** every toolbox's implementations run as steps, bound into the library (once; again does nothing) */
void bind_implementations();

void run_operation(const io::Json& entry, std::map<std::string, std::shared_ptr<io::classes::Instance>>& objects);

std::map<std::string, std::shared_ptr<io::classes::Instance>> execute_staged(const Composition& composition, io::Json* record);

bool gives_object(const operators::OperationSignature& signature, const operators::OperationObject& made, const Step& step);

io::Json stated_parameters(const operators::OperationSignature& signature, const io::Json& params, const std::string& where);

bool is_face_name(const std::string& name);
Step face_step(const std::string& name, const io::Json& arguments);
io::Json face_ids(const std::string& name, const io::Json& arguments);
std::vector<std::shared_ptr<io::classes::Instance>> run_face(const std::string& name, const io::Json& arguments,
                                                              const std::function<std::shared_ptr<io::classes::Instance>(const std::string&)>& object);

}  // namespace dispatch
}  // namespace nxr::session
