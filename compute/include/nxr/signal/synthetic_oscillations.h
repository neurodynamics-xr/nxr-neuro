#pragma once
// nxr::signal — SYNTHETIC OSCILLATIONS (library L-C04, synthetic data): every channel is a sum of sine waves at stated frequencies, the k-th of
// amplitude A / (k + 1) and a phase drawn from the seed, plus Gaussian noise. Every value is a function of (seed, channel, sample, frequency index) alone,
// so any block of samples and channels is the same whenever and however it is read (no stream of draws to replay). PURE MATHS: numbers in, values out.
//   synthetic_phases   [channels x frequencies] phases, each 2 pi times a uniform in (0, 1) keyed by (seed, channel, frequency)
//   synthetic_block    samples [first_sample, first_sample + count) of channels [first_channel, last_channel), row-major [channel x sample], float32;
//                      the noise at a sample is Box-Muller from two uniforms keyed by (seed, channel, sample)
// std::invalid_argument for a count or a range that is not valid, a sampling rate not above 0, or a noise or amplitude below 0.
#include <cstddef>
#include <cstdint>
#include <vector>

namespace nxr::signal {

struct SyntheticOscillations {
  std::uint64_t seed = 0;
  double sampling_rate = 0;               // Hz
  std::vector<double> frequencies;        // Hz
  double amplitude = 1;                   // the first wave's; the k-th is amplitude / (k + 1)
  double noise = 0;                       // standard deviation of the added Gaussian noise
};

std::vector<double> synthetic_phases(const SyntheticOscillations& o, std::int64_t channels);

void synthetic_block(const SyntheticOscillations& o, const std::vector<double>& phases, std::uint64_t first_sample, std::uint64_t count, std::size_t first_channel,
                     std::size_t last_channel, float* out);

}  // namespace nxr::signal
