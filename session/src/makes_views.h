// nxr::session — THE MAKES OF THE SPACE-TIME VIEWS (private to the session's sources): a field on a product of a surface (or points) and a line, restricted to a path of the
// surface, and the row of a cross-spectrum at one seed. Each takes the objects it is given (by id) and the options, and returns the MADE objects with the ids the operation's
// proposal gave them (`arguments.made`, {role: id}), as makes.h's do.
//   restrict_to_path  L-DR01 (the geodesic path between two vertices) then L-M14 read at the path's points: a field on M x T restricted to the path, a field on (path points) x T
//   seed_row          L-P04 on one row of a cross-spectrum: coherence and lag of every vertex with a seed, and the power
//   restrict_to_mesh  L-M14 as a restriction to a block of rows: a surface placed from a positions field's rows (the block the package states for a mesh) on that mesh's faces
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "makes.h"

namespace nxr::session::makes {

/** whether `name` is a space-time view make: restrict_to_path, seed_row */
bool is_view_make(const std::string& name);
/** every make of this file, by name (the check that the type schema lists them all) */
std::vector<std::string> views_make_names();
/** the made objects' roles, in the order they are made; empty for an operation that is not a view make */
std::vector<std::string> view_roles(const std::string& name, const Json& arguments);
/** the ids the derivation gives the roles (the inputs' ids, the options as stated, the library row); std::invalid_argument with the reason */
Json view_ids(const std::string& name, const Json& arguments);
/** the make: `object` finds an object by id (the session's); std::invalid_argument with the reason */
Made view_make(const std::string& name, const std::function<std::shared_ptr<io::classes::Instance>(const std::string& id)>& object, const Json& arguments);
/** the library row a view make is */
std::string view_library_row(const std::string& name);

}  // namespace nxr::session::makes
