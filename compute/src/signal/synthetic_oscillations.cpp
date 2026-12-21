#include "nxr/signal/synthetic_oscillations.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace nxr::signal {

namespace {
constexpr double kTwoPi = 6.283185307179586476925286766559;

std::uint64_t mix(std::uint64_t z) {   // splitmix64's finaliser
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

// a uniform in (0, 1) keyed by four numbers
double uniform(std::uint64_t seed, std::uint64_t a, std::uint64_t b, std::uint64_t c) {
  const std::uint64_t h = mix(mix(mix(mix(seed) ^ a) ^ b) ^ c);
  return (static_cast<double>(h >> 11) + 0.5) / 9007199254740992.0;
}

void require_valid(const SyntheticOscillations& o) {
  if (!(o.sampling_rate > 0)) throw std::invalid_argument("synthetic oscillations: the sampling rate is above 0 Hz");
  if (o.amplitude < 0 || o.noise < 0) throw std::invalid_argument("synthetic oscillations: the amplitude and the noise are not negative");
}
}  // namespace

std::vector<double> synthetic_phases(const SyntheticOscillations& o, std::int64_t channels) {
  require_valid(o);
  if (channels < 0) throw std::invalid_argument("synthetic oscillations: a count of channels is not negative");
  std::vector<double> phases;
  phases.reserve(static_cast<std::size_t>(channels) * o.frequencies.size());
  for (std::int64_t c = 0; c < channels; ++c)
    for (std::size_t k = 0; k < o.frequencies.size(); ++k) phases.push_back(kTwoPi * uniform(o.seed, static_cast<std::uint64_t>(c), k, 0));
  return phases;
}

void synthetic_block(const SyntheticOscillations& o, const std::vector<double>& phases, std::uint64_t first_sample, std::uint64_t count, std::size_t first_channel,
                     std::size_t last_channel, float* out) {
  require_valid(o);
  const std::size_t K = o.frequencies.size();
  if (first_channel > last_channel) throw std::invalid_argument("synthetic oscillations: the channels [" + std::to_string(first_channel) + ", " + std::to_string(last_channel) + ") are not a range");
  if (K != 0 && phases.size() < last_channel * K) throw std::invalid_argument("synthetic oscillations: a phase for every channel and frequency is needed");
  for (std::size_t c = first_channel; c < last_channel; ++c)
    for (std::uint64_t j = 0; j < count; ++j) {
      const std::uint64_t i = first_sample + j;
      double x = 0;
      for (std::size_t k = 0; k < K; ++k)
        x += o.amplitude / static_cast<double>(k + 1) * std::sin(kTwoPi * o.frequencies[k] * static_cast<double>(i) / o.sampling_rate + phases[c * K + k]);
      if (o.noise > 0) {
        const double u1 = uniform(o.seed, c, i, 1), u2 = uniform(o.seed, c, i, 2);
        x += o.noise * std::sqrt(-2.0 * std::log(u1)) * std::cos(kTwoPi * u2);   // Box-Muller
      }
      out[(c - first_channel) * count + j] = static_cast<float>(x);
    }
}

}  // namespace nxr::signal
