// nxr::session — THE SPACE-TIME VIEWS (private to the session's sources): a field on a product of a surface (or points) and a line, restricted to a path of the
// surface, and the row of a cross-spectrum at one seed. Each is a C++ implementation of its library row, run by the session through the callable bound into that
// row's entry (operation_callables.h): it takes the objects it is given (by id) and the options, and returns the computed objects with the ids the operation's
// proposal gave them (`arguments.made`, {role: id}).
//   restrict_to_path  L-DR01 (the geodesic path between two vertices) then L-M14 read at the path's points: a field on M x T restricted to the path, a field on (path points) x T
//   seed_row          L-P04 on one row of a cross-spectrum: coherence and lag of every vertex with a seed, and the power
//   edge_vectors      L-R02: an edge 1-form to a tangent vector per vertex
//   log_map           L-M21: the local chart about a vertex
//   restrict_to_mesh  L-M14 as a restriction to a block of rows: a surface placed from a positions field's rows (the block the package states for a mesh) on that mesh's faces
#pragma once
#include <string>
#include <vector>

#include "nxr/io/json_text.h"

namespace nxr::session::view_fields {

using Json = io::Json;

/** bind this file's implementations into the library's entries (operation_callables.h; the session calls it once) */
void bind_implementations();
/** the computed objects' roles, in the order they are computed */
std::vector<std::string> roles_of(const std::string& name, const Json& arguments);
/** the ids the derivation gives the roles (the inputs' ids, the options as stated, the library row); std::invalid_argument with the reason */
Json ids_of(const std::string& name, const Json& arguments);
/** the library row an operation of this file is */
std::string library_row(const std::string& name);

}  // namespace nxr::session::view_fields
