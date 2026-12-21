// nxr::session — A SURFACE PLACED FROM A POSITIONS FIELD (private to the session's sources): `restrict_to_mesh`, L-M14 as a restriction to a block of rows: a
// surface placed from a positions field's rows (the block the package states for a mesh) on that mesh's faces. It is the one operation of the space-time views that
// is not yet an array function on the generic route: the block is read from the package's description of the positions' manifold (io::vertex_blocks_of), which an
// implementation on arrays is not handed. The other views (restrict_to_path L-DR01, seed_row L-P04, edge_vectors L-R02, log_map L-M21) run by the generic route.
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
