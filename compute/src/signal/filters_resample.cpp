// nxr::spectral::filters — resampling by a rational factor (filters_resample.h): scipy.signal.resample_poly's design and its polyphase upfirdn, in the accumulation
// order of its C loop. Compiled with the toolbox's default flags.
#include "nxr/signal/filters_resample.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "nxr/signal/filters.h"
#include "nxr/signal/filters_fir_design.h"

namespace nxr::spectral::filters {

std::pair<std::int64_t, std::int64_t> resampling_ratio(double from_rate, double to_rate) {
  std::int64_t up = static_cast<std::int64_t>(std::nearbyint(to_rate * 1000)), down = static_cast<std::int64_t>(std::nearbyint(from_rate * 1000));
  const std::int64_t divisor = std::gcd(up, down);
  if (divisor == 0) throw std::invalid_argument("resampling_ratio: a rate of 0");
  return {up / divisor, down / divisor};
}

std::int64_t resampled_length(std::int64_t samples, std::int64_t up, std::int64_t down) { return -((-samples * up) / down); }   // as written this truncates (C++ division rounds toward zero): floor(samples * up / down), where scipy's resample_poly takes the ceiling; kept as the import has always done (issue filed)

Eigen::VectorXd polyphase_filter(std::int64_t up, std::int64_t down) {
  if (up < 1 || down < 1) throw std::invalid_argument("polyphase_filter: up and down are 1 or more, got " + std::to_string(up) + " and " + std::to_string(down));
  const std::int64_t max_rate = std::max(up, down), half_length = 10 * max_rate, taps = 2 * half_length + 1;
  const Eigen::VectorXd window = kaiser(static_cast<std::size_t>(taps), 5.0);
  return spectral::fir1(static_cast<int>(taps - 1), {1.0 / static_cast<double>(max_rate)}, spectral::Band::Lowpass, window);   // time-domain: kept: resample_poly's anti-aliasing filter, the resampler's own design
}

void resample_polyphase(const double* row, std::int64_t samples, std::int64_t up, std::int64_t down, const Eigen::VectorXd& filter, double* out, std::int64_t out_samples) {
  if (up < 1 || down < 1) throw std::invalid_argument("resample_polyphase: up and down are 1 or more");
  if (up == down) { std::copy(row, row + std::min(samples, out_samples), out); return; }
  if (filter.size() == 0) throw std::invalid_argument("resample_polyphase: an empty filter");
  const std::int64_t half_length = (static_cast<std::int64_t>(filter.size()) - 1) / 2;
  std::vector<double> scaled(static_cast<std::size_t>(filter.size()));
  for (Eigen::Index i = 0; i < filter.size(); ++i) scaled[static_cast<std::size_t>(i)] = filter(i) * static_cast<double>(up);
  // resample_poly's padding: zeros before the filter so its centre falls on an output sample, after it until the output is long enough
  const std::int64_t pre_pad = down - half_length % down;
  std::int64_t post_pad = 0;
  const std::int64_t pre_remove = (half_length + pre_pad) / down;
  auto output_length = [&](std::int64_t filter_length) { return ((samples - 1) * up + filter_length - 1) / down + 1; };
  while (output_length(static_cast<std::int64_t>(scaled.size()) + pre_pad + post_pad) < out_samples + pre_remove) ++post_pad;
  std::vector<double> padded(static_cast<std::size_t>(pre_pad), 0.0);
  padded.insert(padded.end(), scaled.begin(), scaled.end());
  padded.insert(padded.end(), static_cast<std::size_t>(post_pad), 0.0);
  while (padded.size() % static_cast<std::size_t>(up)) padded.push_back(0.0);   // upfirdn pads the filter to a multiple of `up`
  const std::int64_t taps_per_phase = static_cast<std::int64_t>(padded.size()) / up;
  for (std::int64_t k = 0; k < out_samples; ++k) {
    const std::int64_t y = pre_remove + k;
    const std::int64_t phase = (y * down) % up, last_input = (y * down) / up;
    double acc = 0.0;
    for (std::int64_t input = std::max<std::int64_t>(0, last_input - taps_per_phase + 1); input <= std::min(last_input, samples - 1); ++input)
      acc += row[input] * padded[static_cast<std::size_t>(phase + (last_input - input) * up)];
    out[k] = acc;
  }
}

}  // namespace nxr::spectral::filters
