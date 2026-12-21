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
#include <map>
#include <memory>
#include <string>

#include "nxr/io/classes/classes.h"
#include "nxr/session/describe.h"

namespace nxr::session {

bool gives_objects(const Composition& composition);

namespace dispatch {

/** every toolbox's implementations run as steps, bound into the library (once; again does nothing) */
void bind_implementations();

void run_operation(const io::Json& entry, std::map<std::string, std::shared_ptr<io::classes::Instance>>& objects);

std::map<std::string, std::shared_ptr<io::classes::Instance>> execute_staged(const Composition& composition, io::Json* record);

}  // namespace dispatch
}  // namespace nxr::session
