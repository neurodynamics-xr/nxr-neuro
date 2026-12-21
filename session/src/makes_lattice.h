// nxr::session — THE MAKES OF A VOLUME'S SPECTRUM (private to the session's sources): the Fourier transform of a field on a lattice and the banks read on its frequency
// radius, the pointwise pieces of the monogenic and Hessian reads, the sheet detector's stages. Each takes the objects it is given (fields on volumes, by id) and the options,
// calls compute's lattice functions, and returns the MADE objects with the ids the operation's proposal gave them (`arguments.made`, {role: id}), as makes.h's do.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "makes.h"

namespace nxr::session::makes {

/** whether `name` is one of the lattice makes: lattice_fourier, lattice_bank, lattice_symmetric_eigen, lattice_argmax_levels, lattice_monogenic , lattice_clip, sheet_position, sheet_width,
 *  and the volume conductor: lattice_fill, lattice_conduction, lattice_biot_savart, lattice_read_points, lattice_streamlines; and the conforming tetrahedral mesh
 *  cut from the lattice at nested surfaces: lattice_tetrahedra (L-M45) */
bool is_lattice_make(const std::string& name);
/** every make of this file, by name (the check that the type schema lists them all) */
std::vector<std::string> lattice_make_names();
/** the made objects' roles, in the order they are made (the arguments decide the optional ones); empty for an operation that is not a lattice make or whose arguments do not fit */
std::vector<std::string> lattice_roles(const std::string& name, const Json& arguments);
/** the ids the derivation gives the roles (the inputs' ids, the parameters with their defaults stated, the library row); std::invalid_argument with the reason */
Json lattice_ids(const std::string& name, const Json& arguments);
/** the make: `object` finds an object by id (the session's); std::invalid_argument with the reason */
Made lattice_make(const std::string& name, const std::function<std::shared_ptr<io::classes::Instance>(const std::string& id)>& object, const Json& arguments);
/** the library row a lattice make is (its derivation's operation) */
std::string lattice_library_row(const std::string& name);

}  // namespace nxr::session::makes
