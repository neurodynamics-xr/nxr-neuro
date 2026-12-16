// nxr::geometry::lattice — see nxr/geometry/lattice.h.
#include "nxr/geometry/lattice.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace nxr::geometry::lattice {

namespace {

void check(const std::vector<double>& values, std::array<std::int64_t, 3> n) {
  if (n[0] < 1 || n[1] < 1 || n[2] < 1) throw std::invalid_argument("lattice: every count is at least 1");
  if (static_cast<std::int64_t>(values.size()) != n[0] * n[1] * n[2]) throw std::invalid_argument("lattice: the values are not counts[0] x counts[1] x counts[2]");
}

// one point's value; `at` the row-major index
double read(const std::vector<double>& v, const std::array<std::int64_t, 3>& n, const double* p, Interpolation interpolation, Outside outside, double fill) {
  double x[3];
  for (int a = 0; a < 3; ++a) {
    x[a] = p[a];
    const double top = static_cast<double>(n[a] - 1);
    if (!(x[a] >= 0 && x[a] <= top)) {                  // NaN is outside too
      if (outside == Outside::fill) return fill;
      x[a] = std::isnan(x[a]) ? 0 : std::clamp(x[a], 0.0, top);
    }
  }
  auto at = [&](std::int64_t i, std::int64_t j, std::int64_t k) { return v[static_cast<std::size_t>((i * n[1] + j) * n[2] + k)]; };
  if (interpolation == Interpolation::nearest) {
    std::int64_t r[3];
    for (int a = 0; a < 3; ++a) r[a] = std::min<std::int64_t>(static_cast<std::int64_t>(std::floor(x[a] + 0.5)), n[a] - 1);
    return at(r[0], r[1], r[2]);
  }
  std::int64_t lo[3];
  double t[3];
  for (int a = 0; a < 3; ++a) {
    lo[a] = n[a] == 1 ? 0 : std::min<std::int64_t>(static_cast<std::int64_t>(std::floor(x[a])), n[a] - 2);
    t[a] = n[a] == 1 ? 0 : x[a] - static_cast<double>(lo[a]);
  }
  const std::int64_t hi[3] = {std::min(lo[0] + 1, n[0] - 1), std::min(lo[1] + 1, n[1] - 1), std::min(lo[2] + 1, n[2] - 1)};
  const double c00 = at(lo[0], lo[1], lo[2]) * (1 - t[2]) + at(lo[0], lo[1], hi[2]) * t[2];
  const double c01 = at(lo[0], hi[1], lo[2]) * (1 - t[2]) + at(lo[0], hi[1], hi[2]) * t[2];
  const double c10 = at(hi[0], lo[1], lo[2]) * (1 - t[2]) + at(hi[0], lo[1], hi[2]) * t[2];
  const double c11 = at(hi[0], hi[1], lo[2]) * (1 - t[2]) + at(hi[0], hi[1], hi[2]) * t[2];
  return (c00 * (1 - t[1]) + c01 * t[1]) * (1 - t[0]) + (c10 * (1 - t[1]) + c11 * t[1]) * t[0];
}

}  // namespace

std::vector<double> sample(const std::vector<double>& values, std::array<std::int64_t, 3> counts, const std::vector<double>& points,
                           Interpolation interpolation, Outside outside, double fill) {
  check(values, counts);
  if (points.size() % 3 != 0) throw std::invalid_argument("lattice::sample: the points are [m x 3]");
  std::vector<double> out(points.size() / 3);
  for (std::size_t p = 0; p < out.size(); ++p) out[p] = read(values, counts, &points[3 * p], interpolation, outside, fill);
  return out;
}

std::vector<double> resample(const std::vector<double>& values, std::array<std::int64_t, 3> counts, std::array<std::int64_t, 3> m,
                             const std::array<double, 16>& T, Interpolation interpolation, Outside outside, double fill) {
  check(values, counts);
  if (m[0] < 1 || m[1] < 1 || m[2] < 1) throw std::invalid_argument("lattice::resample: every target count is at least 1");
  std::vector<double> out(static_cast<std::size_t>(m[0] * m[1] * m[2]));
  for (std::int64_t i = 0; i < m[0]; ++i)
    for (std::int64_t j = 0; j < m[1]; ++j)
      for (std::int64_t k = 0; k < m[2]; ++k) {
        double p[3];
        for (int r = 0; r < 3; ++r) p[r] = T[r * 4] * double(i) + T[r * 4 + 1] * double(j) + T[r * 4 + 2] * double(k) + T[r * 4 + 3];
        out[static_cast<std::size_t>((i * m[1] + j) * m[2] + k)] = read(values, counts, p, interpolation, outside, fill);
      }
  return out;
}

std::vector<bool> head(const std::vector<double>& values, std::array<std::int64_t, 3> n, double level) {
  check(values, n);
  // the level is a share of the 99.9th percentile (a robust maximum: FreeSurfer's conform scales there), so one bright voxel does not set it
  std::vector<double> sorted(values);
  const auto rank = static_cast<std::ptrdiff_t>(0.999 * static_cast<double>(sorted.size() - 1));
  std::nth_element(sorted.begin(), sorted.begin() + rank, sorted.end());
  const double dark = level * sorted[static_cast<std::size_t>(rank)];
  const std::size_t total = values.size();
  std::vector<bool> reached(total, false);
  std::vector<std::int64_t> todo;
  auto push = [&](std::int64_t i, std::int64_t j, std::int64_t k) {
    const auto at = static_cast<std::size_t>((i * n[1] + j) * n[2] + k);
    if (!reached[at] && values[at] <= dark) { reached[at] = true; todo.push_back(static_cast<std::int64_t>(at)); }
  };
  for (std::int64_t i = 0; i < n[0]; ++i)
    for (std::int64_t j = 0; j < n[1]; ++j)
      for (std::int64_t k = 0; k < n[2]; ++k)
        if (i == 0 || j == 0 || k == 0 || i == n[0] - 1 || j == n[1] - 1 || k == n[2] - 1) push(i, j, k);
  while (!todo.empty()) {
    const std::int64_t at = todo.back();
    todo.pop_back();
    const std::int64_t k = at % n[2], j = (at / n[2]) % n[1], i = at / (n[1] * n[2]);
    if (i > 0) push(i - 1, j, k);
    if (i < n[0] - 1) push(i + 1, j, k);
    if (j > 0) push(i, j - 1, k);
    if (j < n[1] - 1) push(i, j + 1, k);
    if (k > 0) push(i, j, k - 1);
    if (k < n[2] - 1) push(i, j, k + 1);
  }
  std::vector<bool> out(total);
  for (std::size_t a = 0; a < total; ++a) out[a] = !reached[a];
  return out;
}

}  // namespace nxr::geometry::lattice
