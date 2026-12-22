// nxr::session — THE MAKES OF THE GENERATIVE SURFACE FIT (private to the session's sources): a cortex's white and pial surfaces placed in a volume by the generative model of its
// intensities (nxr/geometry/surface_fit.h), and the steps around it. Each takes the objects it is given (by id), calls compute, and returns the MADE objects with the ids the
// operation's proposal gave them (`arguments.made`, {role: id}), as makes_lattice.h's do.
//
// surface_fit          (L-C07) image (a field on a volume), whites and pials (the ids of surface manifolds, a hemisphere each, white i and pial i of one topology), weights
//                      (optional: a field on the same volume) and every option of surface_fit::Options -> white_0 .. , pial_0 .. (the fitted surfaces, in the inputs' units and
//                      coordinate systems), record (levels, normalisation, iterations run and rejected, first and last energy, seconds, weighted voxels, kappa)
// Its steps surface_regrow (L-M36), surface_noncrossing and surface_crossings (L-M29) and surface_facing_gaps (L-ME22) run on the generic route by their faces' names
// (compute/src/geometry/surface_operation_implementations.cpp; their signatures in the operations library).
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
