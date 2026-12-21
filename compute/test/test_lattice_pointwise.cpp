// nxr::geometry::lattice_pointwise: the pointwise steps of a lattice's bank readings, synthetic fields only.
//   symmetricEigen: a field of known rotations of known diagonals (eigenvalues descending, the largest's eigenvector the rotated axis, an axis not an arrow);
//   argmaxLevels: a parabola in the logarithm of the level recovered between levels, ends not refined, a linear axis;
//   monogenic: a plane wave read through a log-Gabor bank has amplitude |wave|, the phase of a dark sheet (even part -1) is pi, the orientation the wave's direction;
//   refusals.
#include "check.h"
#include "nxr/geometry/lattice_pointwise.h"
#include "nxr/geometry/lattice_spectrum.h"

#include <algorithm>
#include <cmath>

namespace lp = nxr::geometry::lattice_pointwise;
namespace ls = nxr::geometry::lattice_spectrum;
constexpr double kPi = 3.14159265358979323846;

namespace {
void eigen_of_rotated_diagonals() {
  // R diag(3, 1, -2) R^T with R a rotation about the third axis by `angle`: the largest's eigenvector is (cos, sin, 0)
  const std::int64_t n = 5;
  std::array<std::vector<double>, 6> h;
  for (auto& c : h) c.resize(n);
  for (std::int64_t i = 0; i < n; ++i) {
    const double a = 0.3 * static_cast<double>(i), c = std::cos(a), s = std::sin(a);
    h[0][i] = 3 * c * c + 1 * s * s;
    h[1][i] = 3 * s * s + 1 * c * c;
    h[2][i] = -2;
    h[3][i] = (3 - 1) * c * s;
    h[4][i] = 0;
    h[5][i] = 0;
  }
  const auto e = lp::symmetricEigen(h, n);
  double worst = 0;
  for (std::int64_t i = 0; i < n; ++i) {
    const double a = 0.3 * static_cast<double>(i);
    worst = std::max({worst, std::abs(e.largest[i] - 3), std::abs(e.middle[i] - 1), std::abs(e.smallest[i] + 2), std::abs(e.direction[3 * i] - std::cos(a)), std::abs(e.direction[3 * i + 1] - std::sin(a)), std::abs(e.direction[3 * i + 2])});
  }
  CHECK(worst < 1e-12);
}

void argmax_between_levels() {
  const std::vector<double> levels{1, 2, 4, 8, 16};
  const double centre = std::log(5.0);   // between 4 and 8, on the logarithmic axis
  std::vector<double> score(2 * levels.size());
  for (std::size_t l = 0; l < levels.size(); ++l) {
    const double u = std::log(levels[l]) - centre;
    score[l] = 10 - u * u;                 // a parabola in the logarithm: recovered exactly
    score[levels.size() + l] = 100 - 5.0 * static_cast<double>(l);   // decreasing: the best is the first level, not refined
  }
  const auto r = lp::argmaxLevels(score, 2, levels, true);
  CHECK(r.index[0] == 2 && std::abs(r.level[0] - 5.0) < 1e-12 && std::abs(r.best[0] - score[2]) < 1e-15);
  CHECK(r.index[1] == 0 && r.level[1] == 1.0 && r.best[1] == 100);
  const auto linear = lp::argmaxLevels(score, 2, {0, 1, 2, 3, 4}, false);
  CHECK(linear.index[0] == 2 && linear.level[0] > 2.0 && linear.level[0] < 3.0);
}

void monogenic_of_a_wave_through_a_bank() {
  const ls::Counts n{16, 16, 16};
  const ls::Spacing h{1, 1, 1};
  const double kx = 3.0 / 16.0, ky = 2.0 / 16.0, k = std::sqrt(kx * kx + ky * ky);
  std::vector<double> x(static_cast<std::size_t>(ls::voxels(n)));
  for (int i = 0; i < 16; ++i)
    for (int j = 0; j < 16; ++j)
      for (int l = 0; l < 16; ++l) x[static_cast<std::size_t>((i * 16 + j) * 16 + l)] = -std::cos(2 * kPi * (kx * i + ky * j));   // a dark wave: even part -1 at its crest
  const auto spectrum = ls::forward(x, n);
  const auto bank = ls::readBank(spectrum, n, h, n, {{"log_gabor", {{"centre", k}, {"kappa", 0.55}}, 1.0}}, 1);
  const auto m = lp::monogenic(bank.values[0], {bank.values[1], bank.values[2], bank.values[3]}, ls::voxels(n), 1);
  double worst = 0;
  for (int i = 0; i < 16; ++i)
    for (int j = 0; j < 16; ++j) {
      const std::size_t v = static_cast<std::size_t>((i * 16 + j) * 16);
      const double theta = 2 * kPi * (kx * i + ky * j);
      // f = -cos, R = (kx, ky, 0) / k * sin: |R| = |sin|, amplitude 1 everywhere
      worst = std::max(worst, std::abs(m.amplitude[v] - 1));
      if (std::abs(std::sin(theta)) > 0.2) worst = std::max({worst, std::abs(std::abs(m.orientation[0][v]) - kx / k), std::abs(std::abs(m.orientation[1][v]) - ky / k)});
    }
  CHECK(worst < 1e-12);
  // a crest of the dark wave: even part -1, odd 0: the phase is pi
  CHECK(std::abs(lp::monogenic({-1.0}, {std::vector<double>{0.0}, std::vector<double>{0.0}, std::vector<double>{0.0}}, 1, 1).phase[0] - kPi) < 1e-15);
}

void refusals() {
  auto refused = [](auto&& fn) { try { fn(); } catch (const std::invalid_argument&) { return true; } return false; };
  CHECK(refused([] { lp::symmetricEigen({}, 2); }));
  CHECK(refused([] { lp::argmaxLevels({1, 2, 3}, 1, {1, 2}, false); }));
  CHECK(refused([] { lp::argmaxLevels({1, 2}, 1, {-1, 2}, true); }));
  CHECK(refused([] { lp::argmaxLevels({}, 0, {}, false); }));
  CHECK(refused([] { lp::monogenic({1.0, 2.0}, {std::vector<double>{1.0}, std::vector<double>{1.0}, std::vector<double>{1.0}}, 1, 2); }));
}
}  // namespace

int main() {
  eigen_of_rotated_diagonals();
  argmax_between_levels();
  monogenic_of_a_wave_through_a_bank();
  refusals();
  return nxrtest::finish("test_lattice_pointwise");
}
