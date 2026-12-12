// nxr::session — the maths on the classes' objects, where io's classes and compute meet (ARCHITECTURE.md, the dependency table): the selection algebra on
// made or stored selections, an operator's LinearOperator (made from its sources, read from its row, or the mode forms of stored eigenmodes) and its
// application to a field. Each returns a MADE object (nxr/io/classes/classes.h): not stored, a new UUIDv7 id, memory sources; the session stores it.
#pragma once
#include <memory>
#include <string>

#include "nxr/io/classes/classes.h"
#include "nxr/operators/linear_operator.h"

namespace nxr::session {

// THE SELECTION ALGEBRA (compute's nxr/selection/combine.h): two selections of one manifold, both cells (indices) or both spans on a line; the result a made
// selection of the same kind on the same manifold. `toggle` flips the cells (or the stretches) of `b` in `a`: (a − b) ∪ (b − a). A labelling is refused (pick
// its members as cells first). `name` empty: one written from the operands' names.
std::shared_ptr<io::classes::Selection> union_of(const std::shared_ptr<io::classes::Selection>& a, const std::shared_ptr<io::classes::Selection>& b, const std::string& name = "");
std::shared_ptr<io::classes::Selection> intersection_of(const std::shared_ptr<io::classes::Selection>& a, const std::shared_ptr<io::classes::Selection>& b, const std::string& name = "");
std::shared_ptr<io::classes::Selection> difference_of(const std::shared_ptr<io::classes::Selection>& a, const std::shared_ptr<io::classes::Selection>& b, const std::string& name = "");
std::shared_ptr<io::classes::Selection> toggle(const std::shared_ptr<io::classes::Selection>& a, const std::shared_ptr<io::classes::Selection>& b, const std::string& name = "");

// AN OPERATOR AS AN OPERATOR OF COMPUTE: a made one from its memory sources (dense or CSR), a stored one from its row (pipelines' face::linear), the
// synthesis or analysis of stored eigenmodes as compute's mode form (the solve's 0-form parts and its vertex mass ⋆0, read once; nothing solved).
nxr::operators::LinearOperator linear(const io::classes::Operator& op);

// THE OPERATOR APPLIED TO A FIELD on its source manifold: a made field on its target manifold, [target cells] or [target cells x columns] (a field's
// components or samples are the columns), real when the operator and the field are real, else complex128. Error(invalid_argument) when the field does not
// lie on the operator's source or its count of values does not match.
std::shared_ptr<io::classes::Field> apply(const io::classes::Operator& op, const io::classes::Field& field, const std::string& name = "");

}  // namespace nxr::session
