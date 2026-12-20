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
 *  xz, yy, yz, zz), weighting the 1-form metric (on tetrahedra d0^T metric1 d0 is the P1 stiffness only with whitney; circumcentric gives another
 *  consistent operator). Made: d0 (cells 0 to 1), d1 (1 to 2), d2 (2 to 3), metric0 .. metric3 (cells k to k), each a sparse operator on the mesh.
 *  expand_labelling (L-M15: from a partition's parts to its cells): `labelling` a labelling, `values` one number a code (code 0 first), `unit` -> values (a field on
 *  the labelled cells; NaN for code -1).
 *  volume_conduction (L-E09 form conduction_solve on a tetrahedral mesh): `manifold` the mesh, `conductivity` a field on its tetrahedra (S/m), `dipole_position`
 *  (mm), `dipole_moment` (A.m), `tolerance`, `max_iterations` (no defaults); `source` the source model (compute's volume_conduction.h): saint_venant
 *  (the default), partial_integration, multipolar_venant or subtraction; the Venant sources' `reference_length` (mm, default 20), `weighting_exponent` (1), `relaxation`
 *  (1e-6), `restrict` (true: monopoles only on the dipole's own conductivity), saint_venant's `moments` (3: orders 0 to 2 on each axis) and `mixed_moments` (true);
 *  the subtraction's `boundary_quadrature` (4 Gauss points an axis on each boundary face) -> source_density (0-cells, A), potential (0-cells, V; for the
 *  subtraction the correction plus the unbounded dipole's potential), volume_current ([m x 3] on the tetrahedra, A/m^2), and for the subtraction
 *  correction_current (-sigma grad w, for volume_biot_savart with `conductivity`). The stiffness is d0^T M1 d0 with the
 *  Whitney mass weighted by the conductivity, composed on each tetrahedron.
 *  volume_read_points (L-M25 on a tetrahedral mesh): `field` a 0-form on the mesh, `points` a manifold with positions, `outside_distance` (mm, default 0) -> values (on the
 *  points), NaN at a point outside the mesh (farther than `outside_distance` from every tetrahedron holding values; within it the value is read at the nearest point of the
 *  nearest tetrahedron, as for a sensor on a faceted scalp), and inside (1 where a value was read, 0 where NaN).
 *  volume_biot_savart (L-M33 on a tetrahedral mesh): `current` the volume current on the tetrahedra, `points`, `permeability`, optionally the primary dipole
 *  (`dipole_position`, `dipole_moment`, added as a current element) -> magnetic ([P x 3] on the points, T). With `conductivity` (the field on the tetrahedra) the
 *  current is a subtraction's correction_current, the dipole is required, and the unbounded dipole's currents -sigma grad u_inf are added as surface integrals
 *  over the faces where the conductivity jumps (`boundary_quadrature` Gauss points an axis, default 4). With `normals` (a vector field [P x 3] on `points`: a coil's normal at each sensor, any length) it also makes
 *  normal_component (B . n / |n| at each point, T): the reading of a magnetometer. */
Made volume_make(const std::string& name, const std::function<std::shared_ptr<io::classes::Instance>(const std::string& id)>& object, const Json& arguments);
/** the library row a volume make is */
std::string volume_library_row(const std::string& name);

}  // namespace nxr::session::makes
