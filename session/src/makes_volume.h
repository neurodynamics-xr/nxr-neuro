// nxr::session — THE MAKES OF A VOLUME CELL COMPLEX (private to the session's sources): the exterior calculus of a tetrahedral mesh (compute's
// nxr/exterior_calculus/volume_complex.h; library rows L-M43, L-D13, L-H04): its signed derivatives d0, d1, d2 and its metric, the diagonal stars of a named
// dual or the Whitney mass matrices, the 1-form metric weighted by a conductivity on the tetrahedra when one is given. Each take the objects it is given (by id) and
// its options, and returns the MADE objects with the ids the operation's proposal gave them (`arguments.made`, {role: id}), as makes.h's do.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "makes.h"

namespace nxr::session::makes {

/** whether `name` is a volume make: volume_calculus, expand_labelling, volume_conduction, volume_read_points, volume_biot_savart */
bool is_volume_make(const std::string& name);
/** every make of this file, by name (the check that the type schema lists them all) */
std::vector<std::string> volume_make_names();
/** the made objects' roles, in the order they are made */
std::vector<std::string> volume_roles(const std::string& name, const Json& arguments);
/** the ids the derivation gives the roles (the inputs and the metric enter it); std::invalid_argument with the reason */
Json volume_ids(const std::string& name, const Json& arguments);
/** the make: `object` finds an object by id (the session's); std::invalid_argument with the reason.
 *  volume_calculus: `manifold` a tetrahedral mesh; `metric` one of circumcentric, barycentric (the diagonal stars of that dual) or whitney (the Whitney mass
 *  matrices), no default; `conductivity` (optional) a field on the mesh's tetrahedra (cells of rank 3), a scalar [n_3] or a symmetric tensor [n_3 x 6] (xx, xy,
 *  xz, yy, yz, zz), weighting the 1-form metric. Made: d0 (cells 0 to 1), d1 (1 to 2), d2 (2 to 3), metric0 .. metric3 (cells k to k), each a sparse operator on the mesh.
 *  expand_labelling (L-M15: from a partition's parts to its cells): `labelling` a labelling, `values` one number a code (code 0 first), `unit` -> values (a field on
 *  the labelled cells; NaN for code -1).
 *  volume_conduction (L-E09 form conduction_solve on a tetrahedral mesh): `manifold` the mesh, `conductivity` a field on its tetrahedra (S/m), `dipole_position`
 *  (mm), `dipole_moment` (A.m), `tolerance`, `max_iterations` -> source_density (0-cells, A), potential (0-cells, V), volume_current ([m x 3] on the tetrahedra,
 *  A/m^2). The stiffness is d0^T M1 d0 with the Whitney mass weighted by the conductivity, composed on each tetrahedron (compute's volume_conduction.h).
 *  volume_read_points (L-M25 on a tetrahedral mesh): `field` a 0-form on the mesh, `points` a manifold with positions -> values (on the points).
 *  volume_biot_savart (L-M33 on a tetrahedral mesh): `current` the volume current on the tetrahedra, `points`, `permeability`, optionally the primary dipole
 *  (`dipole_position`, `dipole_moment`, added as a current element) -> magnetic ([P x 3] on the points, T). */
Made volume_make(const std::string& name, const std::function<std::shared_ptr<io::classes::Instance>(const std::string& id)>& object, const Json& arguments);
/** the library row a volume make is */
std::string volume_library_row(const std::string& name);

}  // namespace nxr::session::makes
