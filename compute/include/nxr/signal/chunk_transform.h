#pragma once
// nxr::spectral — THE CHUNK TRANSFORM of the recording's spectrum (L-B01, as prepare makes it): one chunk with the overlap its neighbours give, reflected where the
// recording ends (numpy pad mode reflect), transformed once (rfft along the samples, unscaled, no window, no taper). The one place this is written: the pipeline rfft's
// node (spectral.rfft) and the session's recording_spectrum both call it.
#include <cstdint>

#include <Eigen/Dense>

namespace nxr::spectral {

/** `present` [rows x (takenLeft + own + takenRight)]: the chunk's `own` samples with the `takenLeft` and `takenRight` samples its neighbours give (fewer than the overlap at
 *  the recording's ends). Reflected to `overlap` samples on the left and `transform` samples in all, then the one-sided transform along the samples: [rows x transform / 2 + 1].
 *  Throws std::invalid_argument when the transform does not hold the overlap and the chunk, or a reflection has fewer than two samples to reflect. */
Eigen::MatrixXcd chunkTransform(const Eigen::MatrixXd& present, std::int64_t takenLeft, std::int64_t own, std::int64_t overlap, std::int64_t transform);

}  // namespace nxr::spectral
