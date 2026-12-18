// nxr::session — THE SESSION'S OPERATIONS THAT MAKE OPERATORS (private to the session's sources): each takes the objects it is given and the options
// (numbers, names), calls the existing computation and returns the MADE objects, needs first, with the ids the operation's proposal gave them
// (`arguments.made`, {role: id}). Made or stored, the same objects with the same attributes; storing them is the session's `store`.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "nxr/io/classes/classes.h"
#include "nxr/io/json_text.h"

namespace nxr::session::makes {

using Json = io::Json;
using Made = std::vector<std::shared_ptr<io::classes::Instance>>;

/** the made objects' roles of an operation that makes operators, in the order they are made (empty: not such an operation). `arguments` decides the optional
 *  ones (eigensolve: the triangulation when no stored one is named; filterbank_design: one filter a member, every member of the manifold's bank when none
 *  is named, its size read from the manifold `find` gives, attributes only) */
using Find = std::function<std::shared_ptr<io::classes::Instance>(const std::string& id)>;
std::vector<std::string> roles(const std::string& operation, const Json& arguments, const Find& find = {});

/** THE HODGE-DIRAC EIGENSOLVE of a surface of one closed piece (nxr::pipelines::solve_hodge_dirac, the step geometry.hodge_dirac_eigensolve's
 *  computation) on its intrinsic triangulation: `intrinsic` the stored one (its recorded construction options; refused when the solve's is another), or
 *  null (made here, with `mollify` and `flip_eps`). Made, as the stored solve's: the eigenvalue line (points, mu ascending), the eigenvalues field on it
 *  (lambda = mu^2), the kinds labelling (0 exact, 1 harmonic, 2 coexact), the triangulation (when none was given) and the eigenvectors operator, the
 *  line (cell 0) -> the triangulation (cells 0+1+2), each mode's mixed form. std::invalid_argument with the reason for inputs or options that do not fit. */
Made eigensolve(const std::shared_ptr<io::classes::Manifold>& surface, const std::shared_ptr<io::classes::Manifold>& intrinsic, const Json& arguments);

/** THE FILTERBANK DESIGN of a manifold (nxr::session::filterbank_of: the graph, time or joint filterbank on its own domain, from its grid's structure) and
 *  each member's GAINS on its spectral points (filterbank_gains), made as a DIAGONAL operator on them: `lines`, one a factor of the manifold in its order,
 *  an eigenvalue factor's eigenvalues FIELD (lambda, on its eigenvalue line) or a frequency factor's frequency LINE (its points origin + k spacing); a
 *  product's gains on the product of those lines (the first factor fastest). Options: `members` (default every one), the grid mode (`mode` dyadic |
 *  uniform, `ratio`, `grid_cell_vertices`, `grid_cell_samples`) and `half_width` (1/3). std::invalid_argument with the reason. */
Made filterbank_design(const std::shared_ptr<io::classes::Manifold>& manifold, const std::vector<std::shared_ptr<io::classes::Instance>>& lines, const Json& arguments);

/** THE EXTERIOR CALCULUS of a surface (nxr::geometry::assembleDECOperators on its operator mesh: the intrinsic Delaunay triangulation by default, the
 *  input itself with `mesh` "embedded"; `mollify`, `flip_eps` as the construction takes them). Made: the triangulation (the surface's positions, the operator
 *  mesh's faces and edges) and on it, as sparse operators, d0 (cells 0 -> 1), d1 (1 -> 2), the Hodge stars hodge0, hodge1, hodge2 (diagonal, on their
 *  cells; hodge1 the raw cotan weight, not floored) and hodge1Inverse. std::invalid_argument with the reason. */
Made exterior_calculus(const std::shared_ptr<io::classes::Manifold>& surface, const Json& arguments);

/** THE ANALYTIC SURFACES (L-M26; nxr/geometry/analytic_surfaces.h) made from parameters on the CPU: `shape` "sphere" (`subdivisions`, `radius`, default 1) or
 *  "plane" (`vertices_x`, `vertices_y`, `width_x`, `width_y`); an optional `name` (default the shape's). Made: the one surface manifold (role "surface"), with no
 *  inputs, so the same parameters always make the same surface and the same id (`analytic_surface_id`). std::invalid_argument with the reason. */
Made analytic_surface(const Json& arguments);
/** the parameters that make the surface, with their defaults stated (the shape's own; the name is not one): std::invalid_argument with the reason */
Json analytic_surface_parameters(const Json& arguments);
/** the id of the surface those parameters make: made_id(derivation_id(L-M26, no inputs, the parameters)), the same in every copy and run */
std::string analytic_surface_id(const Json& arguments);

}  // namespace nxr::session::makes
