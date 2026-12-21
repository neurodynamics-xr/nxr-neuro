// nxr::session — THE OPERATIONS ON A FIELD ON A LATTICE (private to the session's sources): the Fourier transform of a field on a lattice and the banks read on its frequency
// radius, the pointwise pieces of the monogenic and Hessian reads, the sheet detector's stages, the volume conductor on a lattice and the conforming tetrahedral mesh cut from it.
// Each is a C++ implementation of its library row, run by the session through the callable bound into that row's entry (operation_callables.h): it takes the objects it is given
// (fields on volumes, by id) and the options, calls compute's lattice functions, and returns the computed objects with the ids the operation's proposal gave them
// (`arguments.made`, {role: id}). The functions and their rows: lattice_fourier L-B01, lattice_bank L-F02, lattice_gain L-F02, lattice_symmetric_eigen L-P12, lattice_argmax_levels L-P13,
// lattice_monogenic L-T02, lattice_clip L-P02, sheet_position L-S13, sheet_width L-ME20, lattice_fill L-M35, lattice_conduction L-E09, lattice_biot_savart L-M33,
// lattice_read_points L-M25, lattice_streamlines L-DR04, lattice_tetrahedra L-M45.
#pragma once
#include <string>
#include <vector>

#include "operation_callables.h"

namespace nxr::session::lattice_operations {

using Json = io::Json;

/** bind this file's implementations into the library's entries (operation_callables.h; the session calls it once) */
void bind_implementations();
/** the computed objects' roles, in the order they are computed (the arguments decide the optional ones); empty for arguments that do not fit (the operation refuses them when it is applied, with the reason) */
std::vector<std::string> roles_of(const std::string& name, const Json& arguments);
/** the ids the derivation gives the roles (the inputs' ids, the parameters with their defaults stated, the library row); std::invalid_argument with the reason */
Json ids_of(const std::string& name, const Json& arguments);
/** the operation: `object` finds an object by id (the session's); std::invalid_argument with the reason */
Objects call(const std::string& name, const ObjectFinder& object, const Json& arguments);
/** the library row an operation of this file is */
std::string library_row(const std::string& name);

}  // namespace nxr::session::lattice_operations
