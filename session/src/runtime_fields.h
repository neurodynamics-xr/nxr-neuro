// nxr::session — THE RUNTIME FIELDS STILL RUN BY NAME (private to the session's sources): the recording's spectrum and the filterbank analysis that reads it, each
// over a private partition of the recording into chunks with host loops over the chunks (a time-specific partition, not a Selection of the time grid: issues #491,
// #492). They stay here until the partition is a Selection; eigenmode_gain, noise_field and delta_field run as steps (compute's toolboxes, the generic dispatch).
//   recording_spectrum   L-B01: the recording's spectrum as prepare makes it, each chunk with its overlap transformed once by the pipeline rfft's node (spectral.rfft), held
//                        as its draws on sensors x sensors x frequency (the factored layout of `{recording}_rfft`)
//   filterbank_analysis  L-B02 giving L-T02: THE shared filterbank analysis reading that spectrum: a bank of the gain library, each member's row a short inverse transform at
//                        baseband over its own bins (spectral::wtDecimated), each chunk's own samples kept; the coefficients and their envelope
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "nxr/io/classes/classes.h"
#include "nxr/io/json_text.h"
#include "nxr/spectral_geometry/mode_spectrum.h"

namespace nxr::session::runtime_fields {

using Json = io::Json;

/** bind this file's implementations into the library's entries (operation_callables.h; the session calls it once): recording_spectrum (L-B01), filterbank_analysis (L-B02) */
void bind_implementations();
/** the chunking a recording's spectrum (recording_spectrum's values) was made with (samples_a_chunk, overlap_samples, transform_samples, chunks, samples, rate, origin); null for
 *  any other array source */
const Json* recording_chunking(const io::classes::ArraySource& values);

/** THE STORED MODES OF A SURFACE as a scalar field's coordinates (L-B05): read from the arguments `eigenvalues`, `kinds`, `eigenvectors` (a solve's) and `mass` (the vertex mass of the
 *  same triangulation), the constant and the exact modes at unit mass norm (spectral::modeAnalysis, exact_and_constant, unit_mass). Read by mode_power. */
struct SurfaceModes {
  nxr::spectral::ModeAnalysis analysis;               // rows [K' x V], synthesis [V x K'], modes [K'] (the constant at -1 first)
  std::vector<double> lambda;                         // [K] every stored mode's eigenvalue (the Laplacian's lambda = mu^2)
  std::int64_t vertices = 0;                          // V
  std::shared_ptr<io::classes::Manifold> line;        // the solve's eigenvalue line
  std::string eigenvalues_unit;                       // the eigenvalues' unit
};
/** std::invalid_argument "<operation>: <reason>" for arguments that do not fit. Bound ONCE for the ids of the solve and the mass (kept_binding): a later call with the same
 *  objects reads nothing again. */
std::shared_ptr<const SurfaceModes> surface_modes(const std::function<std::shared_ptr<io::classes::Instance>(const std::string& id)>& object, const Json& arguments, const std::string& operation);

/** WHAT AN OPERATION BINDS ONCE FROM OBJECTS IT READS (a solve's modes read as matrices, a complex rebuilt, factored systems), kept under `key` (the objects' ids and the options:
 *  an object's id names its content, so the same key is the same binding) for the next call: made on the first ask, then shared, never copied. The last 8 bindings are kept. */
std::shared_ptr<const void> kept_binding(const std::string& key, const std::function<std::shared_ptr<const void>()>& make);
}  // namespace nxr::session::runtime_fields
