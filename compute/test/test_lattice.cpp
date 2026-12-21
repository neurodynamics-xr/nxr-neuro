// nxr::geometry::lattice: a field on a regular lattice read at points, resampled onto another lattice, and the head of a volume.
#include "check.h"
#include "nxr/geometry/lattice.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace lat = nxr::geometry::lattice;

namespace {

// values[i, j, k] = f(i, j, k), row-major, the last axis fastest
template <class F>
std::vector<double> fill(std::array<std::int64_t, 3> n, F f) {
  std::vector<double> v(static_cast<std::size_t>(n[0] * n[1] * n[2]));
  for (std::int64_t i = 0; i < n[0]; ++i)
    for (std::int64_t j = 0; j < n[1]; ++j)
      for (std::int64_t k = 0; k < n[2]; ++k) v[static_cast<std::size_t>((i * n[1] + j) * n[2] + k)] = f(double(i), double(j), double(k));
  return v;
}

double linear(double i, double j, double k) { return 2 * i - j + 0.5 * k + 3; }

void trilinear_reproduces_a_linear_field() {
  const std::array<std::int64_t, 3> n{7, 8, 9};
  const auto values = fill(n, linear);
  std::mt19937 rng(1);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  std::vector<double> points;
  for (int p = 0; p < 200; ++p) points.insert(points.end(), {u(rng) * 6, u(rng) * 7, u(rng) * 8});
  const auto got = lat::sample(values, n, points, lat::Interpolation::trilinear, lat::Outside::border, 0.0);
  CHECK_EQ(got.size(), std::size_t(200));
  double worst = 0;
  for (int p = 0; p < 200; ++p) worst = std::max(worst, std::abs(got[p] - linear(points[3 * p], points[3 * p + 1], points[3 * p + 2])));
  CHECK(worst < 1e-12);
}

void nearest_rounds() {
  const std::array<std::int64_t, 3> n{4, 4, 4};
  const auto values = fill(n, linear);
  const auto got = lat::sample(values, n, {1.4, 2.6, 0.49}, lat::Interpolation::nearest, lat::Outside::border, 0.0);
  CHECK(std::abs(got[0] - linear(1, 3, 0)) < 1e-12);
}

void outside_border_and_fill() {
  const std::array<std::int64_t, 3> n{4, 4, 4};
  const auto values = fill(n, linear);
  const auto border = lat::sample(values, n, {-3, 1, 1}, lat::Interpolation::trilinear, lat::Outside::border, 0.0);
  CHECK(std::abs(border[0] - linear(0, 1, 1)) < 1e-12);
  const auto filled = lat::sample(values, n, {-3, 1, 1}, lat::Interpolation::trilinear, lat::Outside::fill, -7.0);
  CHECK(filled[0] == -7.0);
}

void resample_by_a_shift() {
  const std::array<std::int64_t, 3> n{10, 10, 10};
  const auto values = fill(n, linear);
  const std::array<double, 16> shift{1, 0, 0, 1.5, 0, 1, 0, 0, 0, 0, 1, -2, 0, 0, 0, 1};
  const std::array<std::int64_t, 3> m{5, 6, 4};
  const auto got = lat::resample(values, n, m, shift, lat::Interpolation::trilinear, lat::Outside::fill, 0.0);
  CHECK_EQ(got.size(), std::size_t(5 * 6 * 4));
  double worst = 0;
  for (int i = 0; i < 5; ++i)
    for (int j = 0; j < 6; ++j)
      for (int k = 2; k < 4; ++k) worst = std::max(worst, std::abs(got[(i * 6 + j) * 4 + k] - linear(i + 1.5, j, k - 2)));
  CHECK(worst < 1e-12);
  CHECK(got[0] == 0.0);   // k - 2 < 0: outside, the fill
}

// the source on an oblique, anisotropic lattice (spacing 0.8, 1, 1.2 mm, turned 20 degrees about z); the target a 1 mm axis-aligned lattice;
// a field linear in world millimetres is read back at the target's world points
void resample_oblique_anisotropic() {
  const double c = std::cos(20 * M_PI / 180), s = std::sin(20 * M_PI / 180);
  // source voxel -> world mm: R diag(0.8, 1, 1.2) + origin (-10, -10, -10)
  const double a[3][4] = {{0.8 * c, -1.0 * s, 0, -10}, {0.8 * s, 1.0 * c, 0, -10}, {0, 0, 1.2, -10}};
  auto world = [&](double i, double j, double k, int r) { return a[r][0] * i + a[r][1] * j + a[r][2] * k + a[r][3]; };
  auto field = [&](double x, double y, double z) { return 0.3 * x - 0.2 * y + 0.7 * z + 1; };
  const std::array<std::int64_t, 3> n{40, 40, 30};
  const auto values = fill(n, [&](double i, double j, double k) { return field(world(i, j, k, 0), world(i, j, k, 1), world(i, j, k, 2)); });
  // target voxel -> world mm: identity + origin (0, 0, 0); target -> source = inverse(source) . target
  const double det = 0.8 * 1.0 * 1.2;
  (void)det;
  // inverse of R diag(d): diag(1/d) R^T; the translation follows
  const double inv[3][3] = {{c / 0.8, s / 0.8, 0}, {-s / 1.0, c / 1.0, 0}, {0, 0, 1 / 1.2}};
  std::array<double, 16> t{};
  for (int r = 0; r < 3; ++r) {
    for (int k = 0; k < 3; ++k) t[r * 4 + k] = inv[r][k];
    t[r * 4 + 3] = -(inv[r][0] * -10 + inv[r][1] * -10 + inv[r][2] * -10);
  }
  t[15] = 1;
  const std::array<std::int64_t, 3> m{8, 8, 8};
  const auto got = lat::resample(values, n, m, t, lat::Interpolation::trilinear, lat::Outside::fill, -1.0);
  double worst = 0;
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 8; ++j)
      for (int k = 0; k < 8; ++k) worst = std::max(worst, std::abs(got[(i * 8 + j) * 8 + k] - field(i, j, k)));
  CHECK(worst < 1e-9);
}

// a bright shell (radius 6 to 8) with a dark core, dark outside: the core is head (the fill from the border cannot reach it), the outside is not
void head_keeps_enclosed_dark() {
  const std::array<std::int64_t, 3> n{21, 21, 21};
  const auto values = fill(n, [](double i, double j, double k) {
    const double r = std::sqrt((i - 10) * (i - 10) + (j - 10) * (j - 10) + (k - 10) * (k - 10));
    return (r >= 6 && r <= 8) ? 1.0 : 0.0;
  });
  const auto head = lat::head(values, n, 0.05);
  CHECK(head[(10 * 21 + 10) * 21 + 10]);    // the dark core
  CHECK(head[(10 * 21 + 10) * 21 + 17]);    // the shell
  CHECK(!head[0]);                          // the dark outside
}

// one very bright voxel (a vessel, an artefact) does not set the level: a dim shell (0.04 of that voxel, but the bulk of the head) stays head,
// since the level is a share of the 99.9th percentile, not of the maximum
void head_level_ignores_one_bright_voxel() {
  const std::array<std::int64_t, 3> n{21, 21, 21};
  auto values = fill(n, [](double i, double j, double k) {
    const double r = std::sqrt((i - 10) * (i - 10) + (j - 10) * (j - 10) + (k - 10) * (k - 10));
    return r <= 8 ? 1.0 : 0.0;
  });
  values[(10 * 21 + 10) * 21 + 10] = 25.0;
  const auto head = lat::head(values, n, 0.05);
  CHECK(head[(10 * 21 + 10) * 21 + 17]);    // the dim shell
  CHECK(!head[0]);
}

// ---- millimetres and the gradient: a skewed, anisotropic, translated map (voxel -> mm), the field linear in millimetres so the gradient is known exactly ----
const std::array<double, 16> kMap = {2.0, 0.3, 0.0, -10.0,
                                     0.0, 1.5, 0.4, 5.0,
                                     0.2, 0.0, 3.0, 7.0,
                                     0.0, 0.0, 0.0, 1.0};

void millimetres_read_the_same_voxels() {
  const std::array<std::int64_t, 3> n{6, 7, 8};
  std::mt19937 rng(5);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  std::vector<double> values(static_cast<std::size_t>(n[0] * n[1] * n[2]));
  for (auto& x : values) x = u(rng);
  std::vector<double> voxels, millimetres;
  for (int p = 0; p < 100; ++p) {
    const double v[3] = {u(rng) * 5, u(rng) * 6, u(rng) * 7};
    voxels.insert(voxels.end(), {v[0], v[1], v[2]});
    for (int r = 0; r < 3; ++r) millimetres.push_back(kMap[4 * r] * v[0] + kMap[4 * r + 1] * v[1] + kMap[4 * r + 2] * v[2] + kMap[4 * r + 3]);
  }
  const auto a = lat::sample(values, n, voxels, lat::Interpolation::trilinear, lat::Outside::border, 0.0);
  const auto b = lat::sampleMillimetres(values, n, kMap, millimetres, lat::Interpolation::trilinear, lat::Outside::border, 0.0);
  double worst = 0;
  for (std::size_t p = 0; p < a.size(); ++p) worst = std::max(worst, std::abs(a[p] - b[p]));
  CHECK(worst < 1e-12);
}

void the_gradient_of_a_linear_field_is_exact_in_millimetres() {
  const std::array<std::int64_t, 3> n{9, 10, 11};
  // f(mm) = 2 x - 3 y + 0.5 z + 1, written on the voxels through the map
  const auto field = [&](const double* mm) { return 2 * mm[0] - 3 * mm[1] + 0.5 * mm[2] + 1; };
  const auto values = fill(n, [&](double i, double j, double k) {
    double mm[3];
    for (int r = 0; r < 3; ++r) mm[r] = kMap[4 * r] * i + kMap[4 * r + 1] * j + kMap[4 * r + 2] * k + kMap[4 * r + 3];
    return field(mm);
  });
  std::mt19937 rng(6);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  std::vector<double> points;
  for (int p = 0; p < 100; ++p) {
    const double v[3] = {u(rng) * 8, u(rng) * 9, u(rng) * 10};
    for (int r = 0; r < 3; ++r) points.push_back(kMap[4 * r] * v[0] + kMap[4 * r + 1] * v[1] + kMap[4 * r + 2] * v[2] + kMap[4 * r + 3]);
  }
  const auto read = lat::sampleWithGradient(values, n, kMap, points, lat::Outside::fill, -99.0);
  double worst_value = 0, worst_gradient = 0;
  for (std::size_t p = 0; p < read.values.size(); ++p) {
    worst_value = std::max(worst_value, std::abs(read.values[p] - field(&points[3 * p])));
    worst_gradient = std::max({worst_gradient, std::abs(read.gradient[3 * p] - 2), std::abs(read.gradient[3 * p + 1] + 3), std::abs(read.gradient[3 * p + 2] - 0.5)});
  }
  CHECK(worst_value < 1e-10);
  CHECK(worst_gradient < 1e-10);
}

// the gradient of a random field is the derivative of the interpolant: a central difference of the value, inside one cell, agrees
void the_gradient_is_the_interpolants_derivative() {
  const std::array<std::int64_t, 3> n{6, 7, 8};
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  std::vector<double> values(static_cast<std::size_t>(n[0] * n[1] * n[2]));
  for (auto& x : values) x = u(rng);
  double worst = 0;
  for (int p = 0; p < 50; ++p) {
    const double v[3] = {0.1 + u(rng) * 4.8, 0.1 + u(rng) * 5.8, 0.1 + u(rng) * 6.8};
    std::vector<double> mm(3);
    for (int r = 0; r < 3; ++r) mm[static_cast<std::size_t>(r)] = kMap[4 * r] * v[0] + kMap[4 * r + 1] * v[1] + kMap[4 * r + 2] * v[2] + kMap[4 * r + 3];
    const auto g = lat::sampleWithGradient(values, n, kMap, mm, lat::Outside::border, 0.0).gradient;
    for (int axis = 0; axis < 3; ++axis) {
      const double h = 1e-6;
      auto up = mm, down = mm;
      up[static_cast<std::size_t>(axis)] += h;
      down[static_cast<std::size_t>(axis)] -= h;
      const double a = lat::sampleMillimetres(values, n, kMap, up, lat::Interpolation::trilinear, lat::Outside::border, 0.0)[0];
      const double b = lat::sampleMillimetres(values, n, kMap, down, lat::Interpolation::trilinear, lat::Outside::border, 0.0)[0];
      worst = std::max(worst, std::abs((a - b) / (2 * h) - g[static_cast<std::size_t>(axis)]));
    }
  }
  CHECK(worst < 1e-5);
}

void the_gradient_outside_and_refusals() {
  const std::array<std::int64_t, 3> n{4, 4, 4};
  const std::array<double, 16> identity = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  const auto values = fill(n, [](double i, double j, double k) { return 3 * i + 5 * j + 7 * k; });
  // beyond the lattice on axis 0 only: fill gives the fill value and no gradient; border clamps that axis (gradient 0 along it) and keeps the other two
  const std::vector<double> beyond = {10.0, 1.5, 1.5};
  const auto filled = lat::sampleWithGradient(values, n, identity, beyond, lat::Outside::fill, -1.0);
  CHECK(filled.values[0] == -1.0 && filled.gradient[0] == 0 && filled.gradient[1] == 0 && filled.gradient[2] == 0);
  const auto clamped = lat::sampleWithGradient(values, n, identity, beyond, lat::Outside::border, 0.0);
  CHECK(std::abs(clamped.values[0] - (3 * 3 + 5 * 1.5 + 7 * 1.5)) < 1e-12 && clamped.gradient[0] == 0 && std::abs(clamped.gradient[1] - 5) < 1e-12 &&
        std::abs(clamped.gradient[2] - 7) < 1e-12);
  // a lattice of one voxel on an axis has no change along it
  const auto flat = lat::sampleWithGradient(fill({1, 4, 4}, [](double, double j, double k) { return 5 * j + 7 * k; }), {1, 4, 4}, identity, {0.0, 1.5, 1.5}, lat::Outside::border, 0.0);
  CHECK(flat.gradient[0] == 0 && std::abs(flat.gradient[1] - 5) < 1e-12);
  // refused: a singular map, a map that is not affine
  bool singular = false, not_affine = false;
  try { lat::sampleMillimetres(values, n, {1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1}, {0, 0, 0}, lat::Interpolation::trilinear, lat::Outside::border, 0.0); } catch (const std::invalid_argument&) { singular = true; }
  try { lat::sampleWithGradient(values, n, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1}, {0, 0, 0}, lat::Outside::border, 0.0); } catch (const std::invalid_argument&) { not_affine = true; }
  CHECK(singular && not_affine);
}

}  // namespace

int main() {
  millimetres_read_the_same_voxels();
  the_gradient_of_a_linear_field_is_exact_in_millimetres();
  the_gradient_is_the_interpolants_derivative();
  the_gradient_outside_and_refusals();
  trilinear_reproduces_a_linear_field();
  nearest_rounds();
  outside_border_and_fill();
  resample_by_a_shift();
  resample_oblique_anisotropic();
  head_keeps_enclosed_dark();
  head_level_ignores_one_bright_voxel();
  return nxrtest::finish("test_lattice");
}
