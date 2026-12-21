// nxr::session — THE SESSION'S OPERATIONS THAT MAKE OPERATORS (private to the session's sources): each takes the objects it is given and the options
// (numbers, names), calls the existing computation and returns the MADE objects, needs first, with the ids the operation's proposal gave them
// (`arguments.made`, {role: id}). Made or stored, the same objects with the same attributes; storing them is the session's `store`.
#pragma once
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "nxr/geometry/volume_registration.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/json_text.h"

namespace nxr::session::makes {

using Json = io::Json;
using Made = std::vector<std::shared_ptr<io::classes::Instance>>;

/** AN ARRAY SOURCE'S VALUES, read whole once: widened to double (float32, float64, int32, int64, uint8) or narrowed to int32 (int32, int64); any other
 *  stored type is refused with the reason. The one reader every make and the pipeline use for a mesh's positions, faces and a field's values. */
std::vector<double> doubles_of(const io::classes::ArraySource& src);
std::vector<std::int32_t> ints_of(const io::classes::ArraySource& src);

/** A MANIFOLD'S BETTI NUMBERS by rank (compute's homology, L-M30), from the arrays it holds: a surface of triangles (its faces; the fast path of a triangle
 *  mesh), a tetrahedral mesh (its tetrahedra), a graph (its edges), points (their count). Nothing for a manifold that carries them already (a line, a volume),
 *  a product, or a surface whose edges are named by an operator (an intrinsic triangulation is no simplicial complex of its faces: two edges may join one
 *  pair of vertices). */
std::optional<std::vector<std::int64_t>> betti_of(const std::shared_ptr<io::classes::Manifold>& manifold);
/** THE SAME, ASKED FOR (the make `homology`): the numbers, or std::invalid_argument saying why not. The manifold's kept rows when it has them (no array is read);
 *  else found from the arrays its kind needs, each read whole once: a surface's faces, a tetrahedral mesh's volumes, a graph's edges, a surface of NAMED edges (an
 *  intrinsic triangulation, whose faces cannot say which of two edges joining the same vertices a face holds) its edges and `boundary`, the operator of cells 1 to 2
 *  on it (a sparse operator: its pointer and indices); positions are never read. A product's are its factors' multiplied (their rows, else found the same way);
 *  a line is a path and a volume a lattice of paths (their attributes only). */
std::vector<std::int64_t> betti_of(const std::shared_ptr<io::classes::Manifold>& manifold, const std::shared_ptr<io::classes::Operator>& boundary);
/** keep them as the made manifold's homology rows (io's keep_homology) when it has none; a manifold nothing is found for is left without (its properties null) */
void keep_homology(const std::shared_ptr<io::classes::Manifold>& manifold);

/** ONE RECORD of a make's numbers: a manifold of one point (role "record", named `title`) and on it a scalar field a number (role, value, unit) */
void put_record(Made& made, const Json& ids, const std::string& title, const std::vector<std::tuple<std::string, double, std::string>>& numbers);
/** a field on a volume: the volume's lattice (counts, voxel-to-mm, row-major values the last axis fastest), one channel; std::invalid_argument naming `role` otherwise */
struct VolumeField {
  geometry::Volume volume;
  std::shared_ptr<io::classes::Manifold> lattice;
};
VolumeField volume_of_field(const std::shared_ptr<io::classes::Field>& field, const std::string& operation, const char* role);
/** a white and a pial surface of one topology: their positions and the faces they share (std::invalid_argument when they are not surfaces of one topology) */
struct SurfacePair {
  std::vector<double> white, pial;
  std::vector<std::int32_t> faces;
};
SurfacePair surface_pair(const std::shared_ptr<io::classes::Manifold>& white, const std::shared_ptr<io::classes::Manifold>& pial, const std::string& operation);
/** a manifold's coordinate system's length unit ("" when it states none), and the coordinate system itself when it is named (null otherwise) */
std::string unit_of(const std::shared_ptr<io::classes::Manifold>& surface);
Json frame_of(const std::shared_ptr<io::classes::Manifold>& surface);

/** the made objects' roles of an operation that makes operators, in the order they are made (empty: not such an operation). `arguments` decides the optional
 *  ones (eigensolve: the triangulation when no stored one is named; filterbank_design: one filter a member, every member of the manifold's bank when none
 *  is named, its size read from the manifold `find` gives, attributes only) */
using Find = std::function<std::shared_ptr<io::classes::Instance>(const std::string& id)>;
std::vector<std::string> roles(const std::string& operation, const Json& arguments, const Find& find = {});
/** EVERY OPERATION THAT MAKES OBJECTS, by name (the check that the type schema's operation list holds each one the session applies) */
std::vector<std::string> make_names();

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
 *  uniform, `ratio`, `grid_cell_vertices`, `grid_cell_samples`) and `half_width` (octaves; no default: the bank refuses without it). std::invalid_argument with the reason. */
Made filterbank_design(const std::shared_ptr<io::classes::Manifold>& manifold, const std::vector<std::shared_ptr<io::classes::Instance>>& lines, const Json& arguments);

/** THE EXTERIOR CALCULUS of a surface (nxr::geometry::assembleDECOperators on its operator mesh: the intrinsic Delaunay triangulation by default, the
 *  input itself with `mesh` "embedded"; `mollify`, `flip_eps` as the construction takes them). Made: the triangulation (the surface's positions, the operator
 *  mesh's faces and edges) and on it, as sparse operators, d0 (cells 0 -> 1), d1 (1 -> 2), the Hodge stars hodge0, hodge1, hodge2 (diagonal, on their
 *  cells; hodge1 the raw cotan weight, not floored), hodge1Inverse, `laplacian` (the cotangent stiffness d0^T hodge1 d0, cells 0 -> 0) and `bending` (the bending
 *  operator laplacian hodge0^-1 laplacian, cells 0 -> 0; refused when a vertex's dual area is not above 0). std::invalid_argument with the reason. */
Made exterior_calculus(const std::shared_ptr<io::classes::Manifold>& surface, const Json& arguments);

/** A PARAMETRIC MANIFOLD: the cells of a domain, with positions given by formulas of the domain's coordinates, evaluated once on the CPU (geometry before
 *  a compile). `domain` is one of {"lattice": {"vertices": [nu, nv], "origin": [u0, v0] (default [0, 0]), "spacing": [du, dv] (default [1, 1])}}, a triangulated
 *  lattice in coordinates u v (L-M26), or {"icosahedral": {"subdivisions": k}}, an icosahedral subdivision of the unit sphere in coordinates x y z (L-M27);
 *  `positions` three formulas, one each of x, y and z of the coordinate system; `coordinate_system` (optional: its name, or {name, unit}); an optional `name`
 *  (default the domain's). Made: the one surface manifold (role "surface"), with no inputs: the same domain and formulas always make the same surface and the
 *  same id (`parametric_id`). std::invalid_argument with the reason: a formula that reads a coordinate the domain lacks, not three formulas, a domain's
 *  parameter that makes no cells, a position that is not finite. */
Made parametric(const Json& arguments);
/** the parameters that make the surface, with the domain's defaults stated and the formulas in their canonical text (the name is not one): std::invalid_argument with the reason */
Json parametric_parameters(const Json& arguments);
/** the id of the surface those parameters make: made_id(derivation_id(the domain's library row, no inputs, the parameters)), the same in every copy and run */
std::string parametric_id(const Json& arguments);

/** A SLICE OF A VOLUME: `volume` a volume manifold, `axis` the name of one of its axes, `index` the voxel along it (whole voxel steps: moving a slice is a new
 *  index). Made, needs first: the slice's two factor lines (roles "first_line", "second_line": the later remaining axis, then the earlier, a product's first
 *  factor fastest), the slice manifold (role "manifold": their product, placed in millimetres, carrying what it is the slice of: Manifold::slice) and the
 *  operator (role "operator"), a `restriction` (L-M14, the identity on the two remaining lines Kronecker the restriction to the one cell of the fixed axis'
 *  line) from the volume to the slice, whose parameters are the axis, its position and the index. Every id is derived from the volume's id, the axis and
 *  the index: the same slice, the same ids. std::invalid_argument with the reason: not a volume, an axis it lacks, an index outside it. */
Made slice(const std::shared_ptr<io::classes::Manifold>& volume, const Json& arguments);
/** the ids slice makes, by role (the volume's attributes only: no array is read) */
Json slice_ids(const std::shared_ptr<io::classes::Manifold>& volume, const Json& arguments);

/** REGISTER_AFFINE (L-M28, nxr::geometry::registerAffine): `moving` and `template`, fields (one channel) on volumes, and `brain`, a field on the template's lattice
 *  (non-zero where its brain is: the share of it outside the moving volume's head is refused above `max_cut`); the options of AffineOptions, each stated back in the
 *  made objects' derivation with the function's value when not given: `levels`, `iterations` (one count a level), `learning_rate`, `foreground`, `start_pitches`
 *  (degrees), `start_rises` (mm), `head_level`, `max_cut`. Made: the transition (role "transition"), an operator of layout `transition` from the template volume's
 *  millimetres to the moving volume's (one affine [3 x 4]: the template's point p is the moving volume's point A p; Operator::transition), and the record, a
 *  manifold of one point (role "record") with the scalar fields "loss" (1 - the normalised cross-correlation at the finest level), "start_pitch" (degrees),
 *  "start_rise" (mm) and "cut_fraction". std::invalid_argument with the reason; a cut share above `max_cut` names `cut_fraction`. */
Made register_affine(const std::shared_ptr<io::classes::Field>& moving, const std::shared_ptr<io::classes::Field>& templ, const std::shared_ptr<io::classes::Field>& brain,
                     const Json& arguments);
/** the options with every default stated (std::invalid_argument for one that does not fit) and the ids the derivation gives the roles (the arguments' ids and the options only) */
Json register_affine_parameters(const Json& arguments);
Json register_affine_ids(const Json& arguments);

/** CARRY_BY_TRANSITION (L-M23 for positions, L-M25 for a field on a lattice): what lies in a transition's FROM volume carried into its TO volume. `transition`: an
 *  operator of layout `transition` (register_affine's: the template volume's millimetres to the moving volume's). `surfaces` (a list of surface manifolds' ids, in
 *  the from volume's millimetres): each vertex through the affine, the faces kept, made in the to volume's coordinate system (roles "surface_0", "surface_1", ...).
 *  `field` (a field on the from volume's lattice, such as a template's brain mask): read at every voxel of the to volume's lattice through one composed affine
 *  (to voxel, to millimetres, the inverse of the transition, from voxel) with `interpolation` ("nearest" or "trilinear": no default) and `fill` (0) outside the
 *  from lattice; with `level`, values at or above it are 1 and the others 0 (a mask). Made in the to volume (role "field"). At least one of `surfaces` and `field`.
 *  The ids derive from the inputs and the options ("carry_by_transition 1"). std::invalid_argument with the reason. */
Made carry_by_transition(const std::shared_ptr<io::classes::Operator>& transition, const std::vector<std::shared_ptr<io::classes::Manifold>>& surfaces,
                         const std::shared_ptr<io::classes::Field>& field, const Json& arguments);
Json carry_by_transition_parameters(const Json& arguments);
Json carry_by_transition_ids(const Json& arguments);
std::vector<std::string> carry_by_transition_roles(const Json& arguments);
/** the ids `run_stored_composition` makes its held outputs under (by role: `outputs`, else held_0 ... of `count`): derived from the subject, the composition, the
 *  registration's transition and the fields the run gives, so the same run has the same ids in every copy */
Json run_stored_composition_ids(const Json& arguments);

/** REPAIR_WHITE_PIAL (L-M29, nxr::geometry::surface_repair::repairWhitePial): `white` and `pial`, surface manifolds of one topology (the same faces); `gap` (> 0,
 *  in the positions' unit: it has no default). A pair with nothing to repair is made as it was; otherwise the white is untangled (`max_rounds`, 100, rounds of
 *  averaging; then, when crossings remain, the white's SMOOTHING FALLBACK: `smoothing_times`, above 0 and increasing, default 1 2 4 8 16 32 64, the empty list
 *  none; `smoothing_rings`, 0 or more, default 2), the pial started just outside it, and both flowed back toward the inputs under the non-crossing barrier
 *  (`share` 0.9 of the room above the gap a step may close; `least` the least distance a pair is let come to, 0 meaning a thousandth of the mean edge; `band` 1e-6, relative: a pair started within it of the gap counts as at the gap and keeps it; `resolution` 0, a distance below which a pair is not brought closer at all; `step_share` 0.5 of the mean edge a vertex moves at most a step; `tolerance` 0.001 of the mean
 *  edge, a vertex this near its input is on it; `move_tolerance` 0.001 of the mean edge, the flow ends after the first step in which no vertex moved further than that; `max_steps` 500 (0: the flow is not run, the repair's start is made: the white untangled and the pial regrown, for an engine that runs the flow elsewhere); `stall_steps` 0, off: otherwise the flow also ends when the count of vertices on their inputs has not improved over that many steps; `gap_within_surface` true, the gap kept by every pair, within each surface too: false, between the white and the pial only, a pair within one surface still never crossing), all stated back in the derivation ("repair_white_pial 6"). Made: the two surfaces ("white", "pial", the inputs' names and frames) and
 *  the record (role "record", a manifold of one point) with the scalar fields, before and after, "white_crossing", "pial_crossing", "white_outside",
 *  "pial_inside" and "white_pial_crossing" (faces crossing the OTHER surface) (roles `<count>_before`, `<count>_after`); "untangle_rounds", "smoothing_time"
 *  (the white's smoothing kept; 0: none) and "smoothed_vertices"; "fold_time" and "fold_vertices" (the white's smoothing that opened
 *  its folded creases before the pial's start; 0: none); "offset" (the pial's start off the white, in the positions' unit; 0: nothing was repaired),
 *  "steps", "held" and "reached" (vertices back on their input) of the flow; "mean_moved" and "largest_moved" (from the inputs, in the positions' unit).
 *  std::invalid_argument with the reason. */
Made repair_white_pial(const std::shared_ptr<io::classes::Manifold>& white, const std::shared_ptr<io::classes::Manifold>& pial, const Json& arguments);
Json repair_white_pial_parameters(const Json& arguments);
Json repair_white_pial_ids(const Json& arguments);

/** REPAIR_SHELLS (L-M29, nxr::geometry::nested_shells::repairShells): `shells`, the ids of at least two closed surface manifolds, innermost first, each with its own faces
 *  (they need not share a topology); `gap` (> 0, in the positions' unit, no default: one number for every neighbouring pair, or a list with one for each); `max_rounds` (100)
 *  and `max_passes` (8). The repair keeps every vertex of the inner shell at least `gap` inside the next shell and every vertex of the outer at least `gap` outside the inner
 *  (vertex to surface; the gap between two EDGES is not guaranteed: check_shells measures it exactly); holes and handles are not repaired. Made: the shells ("shell_0", ...,
 *  the inputs' names with " repaired", their faces and frames) and the record (role "record") with the scalar fields "passes", "settled" (1 when the last pass moved nothing)
 *  and, before and after, the totals "self_crossing", "crossing" (between shells), "nesting_violations", "within_gap" and the "least_gap" over the pairs (exact, edge to
 *  edge included; roles `<count>_before`, `<count>_after`). std::invalid_argument with the reason. */
Made repair_shells(const std::vector<std::shared_ptr<io::classes::Manifold>>& shells, const Json& arguments);
Json repair_shells_parameters(const Json& arguments);
Json repair_shells_ids(const Json& arguments);

/** CHECK_SHELLS (L-M29, nxr::geometry::nested_shells::checkShells): the same `shells` and `gap` measured, nothing moved. Made: the record (role "record") with, for each shell i,
 *  the scalar fields "shell_i_closed" (1 when no edge is in one face or in more than two), "shell_i_b0", "_b1", "_b2" (the Betti numbers: pieces, independent cycles, closed
 *  sheets; a vertex in no face counts in b0), "shell_i_self_crossing" (faces crossing a face of the shell), "shell_i_boundary_edges" and "shell_i_nonmanifold_edges"; and for
 *  each neighbouring pair k the fields "pair_k_crossing" (faces crossing the other shell's), "_inner_not_inside", "_outer_not_outside", "_within_gap", "_vertex_gap" (the least
 *  signed distance of a vertex to the other shell, negative on the wrong side) and "_least_gap" (exact, edge to edge included). std::invalid_argument with the reason. */
Made check_shells(const std::vector<std::shared_ptr<io::classes::Manifold>>& shells, const Json& arguments);
Json check_shells_parameters(const Json& arguments);
Json check_shells_ids(const Json& arguments);

/** INTERPOLATE_SENSORS (L-M23, topography interpolation; nxr::meeg::sphericalSplineMatrix, the spherical spline of Perrin et al. 1989): `from`, a points manifold (the
 *  sensors), and `to`, a surface or points manifold in the same coordinate system (a sensor surface from the sensors' points, a sphere or hull made of them, any
 *  surface: where the values are read). Options, stated back in the made operator's producer: `stiffness` (4: the order of the spline), `legendre_terms` (50),
 *  `regularization` (1e-5: added to the sensors' kernel diagonal), `centre` (three numbers in the points' frame; none: the centre of the sphere fitted to the
 *  sensors). Made: an operator (role "interpolation"), dense [to cells x from cells], from the sensors to the target: a field on the sensors, applied, is a continuous
 *  map on the target, and the operator composes with the rest of a chain. The same inputs and options make the same id. std::invalid_argument with the reason. */
Made interpolate_sensors(const std::shared_ptr<io::classes::Manifold>& from, const std::shared_ptr<io::classes::Manifold>& to, const Json& arguments);
Json interpolate_sensors_parameters(const Json& arguments);
Json interpolate_sensors_ids(const Json& arguments);

/** FIT_SPHERE (L-M23, the sphere a set of points lies on; nxr::optimisation::fitSphere): `points`, a manifold with positions (a points manifold: the sensors; a surface).
 *  Option `cost`: "geometric" (the default: the sum of squared distances to the sphere, minimised by the Nelder-Mead simplex from the algebraic start) or
 *  "algebraic" (|x|^2 - 2 c.x - k in closed form). Nothing is made: the sphere is the answer, the JSON {centre, radius, cost, rms_distance, unit, coordinate_system}
 *  (rms_distance the root mean square of |x - c| - R), the applied operation's note; in the points' frame and unit. std::invalid_argument with the reason. */
Json fit_sphere(const std::shared_ptr<io::classes::Manifold>& points, const Json& arguments);

/** THICKNESS (L-ME18 composite, nxr::geometry::surface_measures::thickness): `white` and `pial`, surface manifolds of one topology, and `cap` (> 0, in the positions' unit: it has no
 *  default). Made: a scalar field (role "thickness") on the pial's vertices, the mean of the distance from each white vertex to the pial and from the pial vertex to the white,
 *  capped at `cap` (the mean is capped, as the function does), in the positions' unit (the pial's coordinate system unit). std::invalid_argument with the reason. */
Made thickness(const std::shared_ptr<io::classes::Manifold>& white, const std::shared_ptr<io::classes::Manifold>& pial, const Json& arguments);
Json thickness_parameters(const Json& arguments);
Json thickness_ids(const Json& arguments);

/** THE HOMOLOGY OF A MASK (L-ME19): `field`, one channel on a volume, and `threshold` (no default): a voxel is in the mask when its value is above it. The mask is the
 *  closed cubes of its voxels (26-connected set, 6-connected complement; nxr::geometry::homology::bettiOfVoxelMask). It is a property of a selection of the volume's cells,
 *  not of the manifold, so it is Made: a record, a manifold of one point (role "record"), with the scalar fields "b0" (pieces), "b1" (independent loops) and "b2" (cavities),
 *  with ids derived from the field and the threshold. Reads the field's values in slabs of its first axis and holds one byte a voxel. std::invalid_argument with the reason. */
Made homology_mask(const std::shared_ptr<io::classes::Field>& field, const Json& arguments);
Json homology_parameters(const Json& arguments);
Json homology_ids(const Json& arguments);

}  // namespace nxr::session::makes
