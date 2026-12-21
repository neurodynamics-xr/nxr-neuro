// The space-time views as array functions (geometry/space_time_views.h, spectral_geometry/sharp_on_edges.h, signal/cross_spectrum_row.h). Synthetic: a plane wave on a flat
// patch of 21 x 9 vertices, draws that lead by a known lag.
#include <cmath>
#include <complex>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "nxr/geometry/charts.h"
#include "nxr/geometry/space_time_views.h"
#include "nxr/signal/cross_spectrum_row.h"
#include "nxr/spectral_geometry/sharp_on_edges.h"

using cd = std::complex<double>;
static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {
const std::int64_t NX = 21, NY = 9, NT = 64;
const double DT = 0.01, OMEGA = 2 * M_PI * 5.0, KX = 2 * M_PI / 16.0, KY = 2 * M_PI / 24.0;
template <class F>
bool refused(F f) { try { f(); } catch (const std::invalid_argument&) { return true; } return false; }
}  // namespace

int main() {
  const std::int64_t n = NX * NY;
  std::vector<double> positions;
  for (std::int64_t y = 0; y < NY; ++y)
    for (std::int64_t x = 0; x < NX; ++x) positions.insert(positions.end(), {double(x), double(y), 0.0});
  std::vector<std::int32_t> faces, edges;
  const auto at = [&](std::int64_t x, std::int64_t y) { return static_cast<std::int32_t>(y * NX + x); };
  for (std::int64_t y = 0; y + 1 < NY; ++y)
    for (std::int64_t x = 0; x + 1 < NX; ++x) faces.insert(faces.end(), {at(x, y), at(x + 1, y), at(x + 1, y + 1), at(x, y), at(x + 1, y + 1), at(x, y + 1)});
  for (std::int64_t y = 0; y < NY; ++y)
    for (std::int64_t x = 0; x < NX; ++x) {
      if (x + 1 < NX) edges.insert(edges.end(), {at(x, y), at(x + 1, y)});
      if (y + 1 < NY) edges.insert(edges.end(), {at(x, y), at(x, y + 1)});
      if (x + 1 < NX && y + 1 < NY) edges.insert(edges.end(), {at(x, y), at(x + 1, y + 1)});
    }
  const int nF = static_cast<int>(faces.size() / 3);
  const std::int64_t nE = static_cast<std::int64_t>(edges.size() / 2);
  const auto wave = [&](double sign, bool complex_valued, double ky) {
    std::vector<cd> z(static_cast<std::size_t>(n * NT));
    for (std::int64_t t = 0; t < NT; ++t)
      for (std::int64_t v = 0; v < n; ++v) {
        const double phase = KX * positions[3 * v] + ky * positions[3 * v + 1] - sign * OMEGA * t * DT;
        z[static_cast<std::size_t>(v + n * t)] = complex_valued ? std::exp(cd(0, phase)) : cd(std::cos(phase), 0);
      }
    return z;
  };
  const auto run = [&](const std::vector<cd>& z, bool complex_valued, std::int64_t from, std::int64_t to, const std::string& part) {
    return nxr::geometry::restrictToGeodesicPath(positions.data(), static_cast<int>(n), faces.data(), nF, from, to, 0.5, z.data(), complex_valued, NT, DT, part);
  };
  const std::int64_t row = 4;
  const double expected = OMEGA / KX;
  const auto forward = wave(1, false, 0), backward = wave(-1, false, 0), phasor = wave(1, true, 0), oblique = wave(1, false, KY);
  const auto along = run(forward, false, at(0, row), at(NX - 1, row), "values");
  const std::int64_t N = static_cast<std::int64_t>(along.arclength.size());
  double worst = 0;
  for (std::int64_t t = 0; t < NT; ++t)
    for (std::int64_t i = 0; i < N; ++i) worst = std::max(worst, std::abs(along.shown[static_cast<std::size_t>(i + N * t)] - std::cos(KX * along.arclength[static_cast<std::size_t>(i)] - OMEGA * t * DT)));
  std::printf("  forward: restriction differs from the wave by %.2e, speed %.4f (wave %.4f)\n", worst, along.speed, expected);
  CHECK(N == 2 * (NX - 1) + 1 && std::abs(along.arclength.back() - (NX - 1)) < 1e-9 && worst < 0.02 && std::abs(along.speed - expected) < 0.02 * expected);
  CHECK(std::abs(run(backward, false, at(0, row), at(NX - 1, row), "values").speed + expected) < 0.02 * expected);
  CHECK(std::abs(run(forward, false, at(NX - 1, row), at(0, row), "values").speed + expected) < 0.02 * expected);
  CHECK(std::abs(run(phasor, true, at(0, row), at(NX - 1, row), "phase").speed - expected) < 0.02 * expected);
  {
    const double ux = 12 / std::hypot(12.0, 6.0), uy = 6 / std::hypot(12.0, 6.0), want = OMEGA / (KX * ux + KY * uy);
    CHECK(std::abs(run(oblique, false, at(2, 1), at(14, 7), "values").speed - want) < 0.03 * want);
  }
  CHECK(refused([&] { run(phasor, true, at(0, row), at(NX - 1, row), "values"); }));   // a complex field with no part
  CHECK(refused([&] { run(forward, false, at(3, 3), at(3, 3), "values"); }));          // one vertex
  CHECK(refused([&] { run(std::vector<cd>(static_cast<std::size_t>(n * NT), 1.0), false, at(0, row), at(NX - 1, row), "values"); }));   // does not vary
  CHECK(refused([&] { run(forward, false, at(0, row), at(NX - 1, row), "real"); }));   // a part on a real field

  // the seed's row: every vertex leads by a lag proportional to x, three draws of unequal amplitude
  const double f = 8.0;
  const auto lag_of = [&](std::int64_t v) { return 0.003 * (positions[3 * v] - 5.0) + 0.001 * positions[3 * v + 1]; };
  const std::int64_t D = 3, seed = 5;
  std::vector<cd> draws(static_cast<std::size_t>(n * D)), row_values, diagonal;
  for (std::int64_t v = 0; v < n; ++v)
    for (std::int64_t d = 0; d < D; ++d) draws[static_cast<std::size_t>(v * D + d)] = (1.0 + 0.5 * d) * std::exp(cd(0, 2 * M_PI * f * lag_of(v) + 0.7 * d));
  nxr::spectral::rowFromDraws(draws, n, D, seed, row_values, diagonal);
  const auto seed_row = nxr::spectral::seedRowOf(row_values, diagonal, seed, f);
  double worst_lag = 0, worst_coherence = 0;
  for (std::int64_t v = 0; v < n; ++v) {
    worst_lag = std::max(worst_lag, std::abs(seed_row.lag[static_cast<std::size_t>(v)] - lag_of(v)));
    worst_coherence = std::max(worst_coherence, std::abs(seed_row.coherence[static_cast<std::size_t>(v)] - 1.0));
  }
  std::printf("  seed row: lag differs by %.2e s, coherence from 1 by %.2e, power at the seed %.4f\n", worst_lag, worst_coherence, seed_row.power[seed]);
  CHECK(worst_lag < 1e-9 && worst_coherence < 1e-9 && std::abs(seed_row.power[seed] - (1 + 2.25 + 4)) < 1e-9);
  CHECK(refused([&] { nxr::spectral::seedRowOf(row_values, diagonal, seed, 0.0); }) && refused([&] { nxr::spectral::seedRowOf(row_values, diagonal, n, f); }));

  // the sharp of the phase advance of a wave with wave vector (kx, ky) is that vector at every vertex
  std::vector<double> w(static_cast<std::size_t>(nE));
  for (std::int64_t e = 0; e < nE; ++e) {
    const auto tail = edges[static_cast<std::size_t>(2 * e)], tip = edges[static_cast<std::size_t>(2 * e + 1)];
    w[static_cast<std::size_t>(e)] = KX * (positions[3 * tip] - positions[3 * tail]) + KY * (positions[3 * tip + 1] - positions[3 * tail + 1]);
  }
  const auto v = nxr::spectral::sharpOnNamedEdges(positions.data(), static_cast<int>(n), faces.data(), nF, edges.data(), nE, w.data());
  double worst_sharp = 0;
  for (std::int64_t k = 0; k < n; ++k) worst_sharp = std::max({worst_sharp, std::abs(v[3 * k] - KX), std::abs(v[3 * k + 1] - KY), std::abs(v[3 * k + 2])});
  std::printf("  sharp of a linear phase: differs from the wave vector by %.2e\n", worst_sharp);
  CHECK(worst_sharp < 1e-9);

  // the chart about the middle vertex: geometry::logMap's (r, theta) as (r cos theta, r sin theta); on a flat patch the radius is near the Euclidean distance
  const std::int64_t centre = at(NX / 2, NY / 2);
  const auto uv = nxr::geometry::logMapChart(positions.data(), static_cast<int>(n), faces.data(), nF, centre, false);
  nxr::geometry::IntrinsicOptions options;
  options.intrinsic = false;
  const nxr::geometry::ChartKit kit(positions.data(), static_cast<int>(n), faces.data(), nF, options);
  const nxr::geometry::LogMap polar = nxr::geometry::logMap(kit, static_cast<int>(centre));
  double worst_copy = 0, worst_radius = 0;
  const double cx = positions[3 * centre], cy = positions[3 * centre + 1];
  for (std::int64_t k = 0; k < n; ++k) {
    worst_copy = std::max({worst_copy, std::abs(uv[2 * k] - polar.r[k] * std::cos(polar.theta[k])), std::abs(uv[2 * k + 1] - polar.r[k] * std::sin(polar.theta[k]))});
    const double d = std::hypot(positions[3 * k] - cx, positions[3 * k + 1] - cy);
    if (d < 1.9 || d > 3.5) continue;
    worst_radius = std::max(worst_radius, std::abs(std::hypot(uv[2 * k], uv[2 * k + 1]) - d) / d);
  }
  std::printf("  chart: differs from logMap by %.2e; two steps out the radius is off by %.3f\n", worst_copy, worst_radius);
  CHECK(worst_copy < 1e-12 && worst_radius < 0.25);
  CHECK(refused([&] { nxr::geometry::logMapChart(positions.data(), static_cast<int>(n), faces.data(), nF, n, false); }));
  std::printf(failures ? "FAILED: %d\n" : "test_space_time_views: ok\n", failures);
  return failures ? 1 : 0;
}
