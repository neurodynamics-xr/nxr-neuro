// nxr::session — THE MAKES OF THE GENERATIVE SURFACE FIT (private to the session's sources): a cortex's white and pial surfaces placed in a volume by the generative model of its
// intensities (nxr/geometry/surface_fit.h), and the steps around it. Each takes the objects it is given (by id), calls compute, and returns the MADE objects with the ids the
// operation's proposal gave them (`arguments.made`, {role: id}), as makes_lattice.h's do.
//
// surface_fit          (L-C07) image (a field on a volume), whites and pials (the ids of surface manifolds, a hemisphere each, white i and pial i of one topology), weights
//                      (optional: a field on the same volume) and every option of surface_fit::Options -> white_0 .. , pial_0 .. (the fitted surfaces, in the inputs' units and
//                      coordinate systems), record (levels, normalisation, iterations run and rejected, first and last energy, seconds, weighted voxels, kappa)
// surface_regrow       (L-M36, proposed) white, pial, strategy (white_first_regrow: the pial re-grown as the white offset by `offset` mm along its normals | joint: the pial
//                      kept) -> pial
// surface_noncrossing  (L-M29) white, pial, method (repair: nxr::geometry::surface_repair::repairWhitePial with `gap` mm, `max_rounds`,
//                      `gap_within_surface` (default true: the gap kept within each surface too; false: between the white and the pial only),
//                      `band` (default 1e-6, relative: a pair started within it of the gap keeps the gap), `resolution` (default 0: a pair closer is not brought closer) | none) -> white,
//                      pial, record (the faces crossing after: white, pial, white-pial)
// surface_facing_gaps  (L-ME22, proposed) surface and the options of surface_measures::FacingGapOptions (lengths in mm) -> gap (a field on the vertices, mm; +inf where no bank faces)
// surface_crossings    (L-M29) surface, partner (optional, of one topology) -> self (a field on the faces: 1 where a face crosses a face of its own surface), partner (1 where a
//                      face crosses the partner and not its own surface), record (their counts)
//
// LENGTHS. The volume's voxel-to-mm transform is in millimetres; a surface's positions are in its coordinate system's unit (m, cm or mm; a surface that states none is
// refused). A surface is converted into millimetres by its unit's length, never by a written factor, and back when it is made.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "makes.h"

namespace nxr::session::makes {

bool is_surface_fit_make(const std::string& name);
/** every make of this file, by name (the check that the type schema lists them all) */
std::vector<std::string> surface_fit_make_names();
std::vector<std::string> surface_fit_roles(const std::string& name, const Json& arguments);
Json surface_fit_ids(const std::string& name, const Json& arguments);
Made surface_fit_make(const std::string& name, const std::function<std::shared_ptr<io::classes::Instance>(const std::string& id)>& object, const Json& arguments);
std::string surface_fit_library_row(const std::string& name);

}  // namespace nxr::session::makes
