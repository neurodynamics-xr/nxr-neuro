// The row of a cross-spectrum at one seed (nxr/signal/cross_spectrum_row.h).
#include "nxr/signal/cross_spectrum_row.h"

#include <cmath>
#include <stdexcept>

namespace nxr::spectral {

SeedRow seedRowOf(const std::vector<std::complex<double>>& row, const std::vector<std::complex<double>>& diagonal, std::int64_t seed, double frequency) {
  if (!(frequency > 0)) throw std::invalid_argument("seed_row: `frequency` is above 0 (Hz)");
  const std::int64_t n = static_cast<std::int64_t>(row.size());
  if (static_cast<std::int64_t>(diagonal.size()) != n) throw std::invalid_argument("seed_row: the row and the diagonal have one value a vertex");
  if (seed < 0 || seed >= n) throw std::invalid_argument("seed_row: `seed` is a vertex (0 to " + std::to_string(n - 1) + ")");
  SeedRow out;
  out.coherence.resize(static_cast<std::size_t>(n));
  out.lag.resize(static_cast<std::size_t>(n));
  out.power.resize(static_cast<std::size_t>(n));
  const double seed_power = diagonal[static_cast<std::size_t>(seed)].real();
  for (std::int64_t x = 0; x < n; ++x) {
    const auto k = static_cast<std::size_t>(x);
    out.power[k] = diagonal[k].real();
    const double scale = std::sqrt(out.power[k] * seed_power);
    out.coherence[k] = scale > 0 ? std::abs(row[k]) / scale : 0.0;
    out.lag[k] = std::arg(row[k]) / (2 * M_PI * frequency);
  }
  return out;
}

void rowFromDraws(const std::vector<std::complex<double>>& z, std::int64_t n, std::int64_t D, std::int64_t seed, std::vector<std::complex<double>>& row, std::vector<std::complex<double>>& diagonal) {
  if (seed < 0 || seed >= n) throw std::invalid_argument("seed_row: `seed` is a vertex (0 to " + std::to_string(n - 1) + ")");
  if (static_cast<std::int64_t>(z.size()) != n * D) throw std::invalid_argument("seed_row: `draws` is [cells x draws] or [cells]");
  row.assign(static_cast<std::size_t>(n), 0);
  diagonal.assign(static_cast<std::size_t>(n), 0);
  for (std::int64_t x = 0; x < n; ++x)
    for (std::int64_t d = 0; d < D; ++d) {
      row[static_cast<std::size_t>(x)] += z[static_cast<std::size_t>(x * D + d)] * std::conj(z[static_cast<std::size_t>(seed * D + d)]);
      diagonal[static_cast<std::size_t>(x)] += std::norm(z[static_cast<std::size_t>(x * D + d)]);
    }
}

}  // namespace nxr::spectral
