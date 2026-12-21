#pragma once
// nxr::spectral::filters — RESAMPLING OF SAMPLES BY A RATIONAL FACTOR, the polyphase method of scipy.signal.resample_poly (zero padding): the samples upsampled by
// `up` (zeros between them), filtered by a linear-phase low-pass FIR and downsampled by `down`, computed phase by phase (upfirdn) so no zero is multiplied.
// The filter is resample_poly's default: fir1 (the window method) of 2 * 10 * max(up, down) + 1 taps, cut-off 1 / max(up, down) of Nyquist, a Kaiser window of
// beta 5, unit gain at DC, multiplied by `up`. Built from this toolbox's `fir1` and `kaiser`. A time-domain operation (the filterbank is the default for
// analysis): its use here is to change the sampling rate of stored samples where a caller asks for it.
#include <Eigen/Dense>
#include <cstdint>
#include <utility>

namespace nxr::spectral::filters {

/** the ratio up / down that takes `from_rate` to `to_rate`, as a reduced fraction of the rates in thousandths (round(to x 1000) / round(from x 1000)) */
std::pair<std::int64_t, std::int64_t> resampling_ratio(double from_rate, double to_rate);
/** the samples a row of `samples` has after resampling by up / down: floor(samples x up / down), as the import has always computed it (scipy's resample_poly
 *  takes the ceiling; the two differ when samples x up is not a multiple of down: a filed issue) */
std::int64_t resampled_length(std::int64_t samples, std::int64_t up, std::int64_t down);
/** the polyphase low-pass of a resampling by up / down (above), its taps not yet multiplied by `up`. std::invalid_argument for up or down below 1. */
Eigen::VectorXd polyphase_filter(std::int64_t up, std::int64_t down);
/** one row of `samples` values resampled by up / down through `filter` (polyphase_filter(up, down)): `out` receives `out_samples` values (resampled_length, or
 *  fewer). up == down copies the row. std::invalid_argument for up or down below 1, or an empty filter. */
void resample_polyphase(const double* row, std::int64_t samples, std::int64_t up, std::int64_t down, const Eigen::VectorXd& filter, double* out, std::int64_t out_samples);

}  // namespace nxr::spectral::filters
