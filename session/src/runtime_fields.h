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

}  // namespace nxr::session::runtime_fields
