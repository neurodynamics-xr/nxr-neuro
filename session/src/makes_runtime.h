// nxr::session — THE MAKES OF A RUNTIME FIELD (private to the session's sources): the test and synthesis fields a client needs without stored data, and one gain of the
// gain library applied through a surface's stored eigenmodes. Each takes the objects it is given (by id) and the options, and returns the MADE objects with the ids the
// operation's proposal gave them (`arguments.made`, {role: id}), as makes.h's do.
//   eigenmode_gain  L-F02 (a member of the gain library, L-F00, applied) through the stored eigenmodes (L-B05): the analysis onto the exact modes (and the constant), the gain at
//                   each mode's eigenvalue lambda, the synthesis: ONE composed operator, applied once, on the K coefficients (never a vertices x vertices matrix)
//   noise_field     L-C04: a field of random values on any manifold's cells of a rank, from a stated seed and distribution
//   delta_field     L-C04: a field that is one amplitude at one stated cell and zero elsewhere (with eigenmode_gain, the atom of a bank member, L-B06)
//   recording_spectrum   L-B01: the recording's spectrum as prepare makes it, each chunk with its overlap transformed once by the pipeline rfft's node (spectral.rfft), held
//                        as its draws on sensors x sensors x frequency (the factored layout of `{recording}_rfft`)
//   filterbank_analysis  L-B02 giving L-T02: THE shared filterbank analysis reading that spectrum: a bank of the gain library, each member's row a short inverse transform at
//                        baseband over its own bins (spectral::wtDecimated), each chunk's own samples kept; the coefficients and their envelope
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "makes.h"

namespace nxr::session::makes {

/** whether `name` is a runtime make: eigenmode_gain, noise_field, delta_field, recording_spectrum, filterbank_analysis */
bool is_runtime_make(const std::string& name);
/** every make of this file, by name (the check that the type schema lists them all) */
std::vector<std::string> runtime_make_names();
/** the made objects' roles, in the order they are made; empty for an operation that is not a runtime make */
std::vector<std::string> runtime_roles(const std::string& name, const Json& arguments);
/** the ids the derivation gives the roles (the inputs' ids, the options as stated with their defaults, the library row); std::invalid_argument with the reason */
Json runtime_ids(const std::string& name, const Json& arguments);
/** the make: `object` finds an object by id (the session's); std::invalid_argument with the reason */
Made runtime_make(const std::string& name, const std::function<std::shared_ptr<io::classes::Instance>(const std::string& id)>& object, const Json& arguments);
/** the library row a runtime make is */
std::string runtime_library_row(const std::string& name);

}  // namespace nxr::session::makes
