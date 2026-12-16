// nxr::session — THE SESSION'S OPERATIONS THAT MAKE OPERATORS (private to the session's sources): each takes the objects it is given and the options
// (numbers, names), calls the existing computation and returns the MADE objects, needs first, with the ids the operation's proposal gave them
// (`arguments.made`, {role: id}). Made or stored, the same objects with the same attributes; storing them is the session's `store`.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "nxr/io/classes/classes.h"
#include "nxr/io/json_text.h"

namespace nxr::session::makes {

using Json = io::Json;
using Made = std::vector<std::shared_ptr<io::classes::Instance>>;

/** the made objects' roles of an operation that makes operators, in the order they are made (empty: not such an operation). `arguments` decides the optional
 *  ones (eigensolve: the triangulation when no stored one is named) */
std::vector<std::string> roles(const std::string& operation, const Json& arguments);

/** THE HODGE-DIRAC EIGENSOLVE of a surface of one closed piece (nxr::pipelines::solve_hodge_dirac, the step geometry.hodge_dirac_eigensolve's
 *  computation) on its intrinsic triangulation: `intrinsic` the stored one (its recorded construction options; refused when the solve's is another), or
 *  null (made here, with `mollify` and `flip_eps`). Made, as the stored solve's: the eigenvalue line (points, mu ascending), the eigenvalues field on it
 *  (lambda = mu^2), the kinds labelling (0 exact, 1 harmonic, 2 coexact), the triangulation (when none was given) and the eigenvectors operator, the
 *  line (cell 0) -> the triangulation (cells 0+1+2), each mode's mixed form. std::invalid_argument with the reason for inputs or options that do not fit. */
Made eigensolve(const std::shared_ptr<io::classes::Manifold>& surface, const std::shared_ptr<io::classes::Manifold>& intrinsic, const Json& arguments);

}  // namespace nxr::session::makes
