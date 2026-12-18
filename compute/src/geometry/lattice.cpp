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

// one point's value; `at` the row-major index. `gradient`, when given, receives the trilinear interpolant's derivative on each voxel axis (per voxel; 0 on an axis
// the point was clamped on, and everywhere for a `fill` point outside)
double read(const std::vector<double>& v, const std::array<std::int64_t, 3>& n, const double* p, Interpolation interpolation, Outside outside, double fill,
            double* gradient = nullptr) {
  double x[3];
  bool clamped[3] = {false, false, false};
  if (gradient) gradient[0] = gradient[1] = gradient[2] = 0;
  for (int a = 0; a < 3; ++a) {
    x[a] = p[a];
    const double top = static_cast<double>(n[a] - 1);
    if (!(x[a] >= 0 && x[a] <= top)) {                  // NaN is outside too
      if (outside == Outside::fill) return fill;
      x[a] = std::isnan(x[a]) ? 0 : std::clamp(x[a], 0.0, top);
      clamped[a] = true;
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
  const double v000 = at(lo[0], lo[1], lo[2]), v001 = at(lo[0], lo[1], hi[2]), v010 = at(lo[0], hi[1], lo[2]), v011 = at(lo[0], hi[1], hi[2]);
  const double v100 = at(hi[0], lo[1], lo[2]), v101 = at(hi[0], lo[1], hi[2]), v110 = at(hi[0], hi[1], lo[2]), v111 = at(hi[0], hi[1], hi[2]);
  const double c00 = v000 * (1 - t[2]) + v001 * t[2];
  const double c01 = v010 * (1 - t[2]) + v011 * t[2];
  const double c10 = v100 * (1 - t[2]) + v101 * t[2];
  const double c11 = v110 * (1 - t[2]) + v111 * t[2];
  const double a0 = c00 * (1 - t[1]) + c01 * t[1], a1 = c10 * (1 - t[1]) + c11 * t[1];
  if (gradient) {   // the derivative of the trilinear form on each axis, in its cell (a one-voxel axis: hi == lo, every difference 0)
    if (!clamped[0]) gradient[0] = a1 - a0;
    if (!clamped[1]) gradient[1] = (c01 - c00) * (1 - t[0]) + (c11 - c10) * t[0];
    if (!clamped[2]) gradient[2] = ((v001 - v000) * (1 - t[1]) + (v011 - v010) * t[1]) * (1 - t[0]) + ((v101 - v100) * (1 - t[1]) + (v111 - v110) * t[1]) * t[0];
  }
  return a0 * (1 - t[0]) + a1 * t[0];
}

// the inverse of the linear part of a voxel-to-mm map, and a point in millimetres as voxel indices
struct MillimetreMap {
  double inverse[9];     // row-major, linear part inverse
  double voxel_to_mm[16];
  void voxel(const double* mm, double* out) const {
    const double d[3] = {mm[0] - voxel_to_mm[3], mm[1] - voxel_to_mm[7], mm[2] - voxel_to_mm[11]};
    for (int r = 0; r < 3; ++r) out[r] = inverse[3 * r] * d[0] + inverse[3 * r + 1] * d[1] + inverse[3 * r + 2] * d[2];
  }
};
MillimetreMap millimetre_map(const std::array<double, 16>& m) {
  if (m[12] != 0 || m[13] != 0 || m[14] != 0 || m[15] != 1) throw std::invalid_argument("lattice: the voxel-to-mm map's last row is 0 0 0 1 (an affine map)");
  for (const double x : m) if (!std::isfinite(x)) throw std::invalid_argument("lattice: the voxel-to-mm map is finite numbers");
  const double a = m[0], b = m[1], c = m[2], d = m[4], e = m[5], f = m[6], g = m[8], h = m[9], i = m[10];
  const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  const double scale = std::max({std::abs(a), std::abs(b), std::abs(c), std::abs(d), std::abs(e), std::abs(f), std::abs(g), std::abs(h), std::abs(i)});
  if (!(std::abs(det) > 1e-12 * scale * scale * scale)) throw std::invalid_argument("lattice: the voxel-to-mm map's linear part is singular");
  MillimetreMap out;
  const double adj[9] = {e * i - f * h, c * h - b * i, b * f - c * e, f * g - d * i, a * i - c * g, c * d - a * f, d * h - e * g, b * g - a * h, a * e - b * d};
  for (int k = 0; k < 9; ++k) out.inverse[k] = adj[k] / det;
  for (int k = 0; k < 16; ++k) out.voxel_to_mm[k] = m[static_cast<std::size_t>(k)];
  return out;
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

template <typename T>
void sampleChannels(const T* values, std::array<std::int64_t, 3> n, std::int64_t channels, const double* points, std::int64_t count,
                    Interpolation interpolation, Outside outside, double fill, T* out) {
  if (n[0] < 1 || n[1] < 1 || n[2] < 1) throw std::invalid_argument("lattice: every count is at least 1");
  const auto row = [&](std::int64_t i, std::int64_t j, std::int64_t k) { return values + ((i * n[1] + j) * n[2] + k) * channels; };
  for (std::int64_t q = 0; q < count; ++q) {
    T* to = out + q * channels;
    double x[3];
    bool outside_fill = false;
    for (int a = 0; a < 3; ++a) {   // as `read`: outside [0, n - 1] (NaN included) is filled or clamped
      x[a] = points[3 * q + a];
      const double top = static_cast<double>(n[a] - 1);
      if (!(x[a] >= 0 && x[a] <= top)) {
        if (outside == Outside::fill) { outside_fill = true; break; }
        x[a] = std::isnan(x[a]) ? 0 : std::clamp(x[a], 0.0, top);
      }
    }
    if (outside_fill) {
      std::fill(to, to + channels, static_cast<T>(fill));
      continue;
    }
    if (interpolation == Interpolation::nearest) {
      std::int64_t r[3];
      for (int a = 0; a < 3; ++a) r[a] = std::min<std::int64_t>(static_cast<std::int64_t>(std::floor(x[a] + 0.5)), n[a] - 1);
      std::copy(row(r[0], r[1], r[2]), row(r[0], r[1], r[2]) + channels, to);
      continue;
    }
    std::int64_t lo[3];
    double t[3];
    for (int a = 0; a < 3; ++a) {
      lo[a] = n[a] == 1 ? 0 : std::min<std::int64_t>(static_cast<std::int64_t>(std::floor(x[a])), n[a] - 2);
      t[a] = n[a] == 1 ? 0 : x[a] - static_cast<double>(lo[a]);
    }
    const std::int64_t hi[3] = {std::min(lo[0] + 1, n[0] - 1), std::min(lo[1] + 1, n[1] - 1), std::min(lo[2] + 1, n[2] - 1)};
    const T *v000 = row(lo[0], lo[1], lo[2]), *v001 = row(lo[0], lo[1], hi[2]), *v010 = row(lo[0], hi[1], lo[2]), *v011 = row(lo[0], hi[1], hi[2]);
    const T *v100 = row(hi[0], lo[1], lo[2]), *v101 = row(hi[0], lo[1], hi[2]), *v110 = row(hi[0], hi[1], lo[2]), *v111 = row(hi[0], hi[1], hi[2]);
    const T t0 = static_cast<T>(t[0]), t1 = static_cast<T>(t[1]), t2 = static_cast<T>(t[2]);
    const T s0 = static_cast<T>(1 - t[0]), s1 = static_cast<T>(1 - t[1]), s2 = static_cast<T>(1 - t[2]);
    for (std::int64_t c = 0; c < channels; ++c) {   // the same products, in the same order, as `read`
      const T c00 = v000[c] * s2 + v001[c] * t2, c01 = v010[c] * s2 + v011[c] * t2;
      const T c10 = v100[c] * s2 + v101[c] * t2, c11 = v110[c] * s2 + v111[c] * t2;
      const T a0 = c00 * s1 + c01 * t1, a1 = c10 * s1 + c11 * t1;
      to[c] = a0 * s0 + a1 * t0;
    }
  }
}
template void sampleChannels<float>(const float*, std::array<std::int64_t, 3>, std::int64_t, const double*, std::int64_t, Interpolation, Outside, double, float*);
template void sampleChannels<double>(const double*, std::array<std::int64_t, 3>, std::int64_t, const double*, std::int64_t, Interpolation, Outside, double, double*);

std::vector<double> sampleMillimetres(const std::vector<double>& values, std::array<std::int64_t, 3> counts, const std::array<double, 16>& voxel_to_mm,
                                      const std::vector<double>& points, Interpolation interpolation, Outside outside, double fill) {
  check(values, counts);
  if (points.size() % 3 != 0) throw std::invalid_argument("lattice::sampleMillimetres: the points are [m x 3]");
  const MillimetreMap map = millimetre_map(voxel_to_mm);
  std::vector<double> out(points.size() / 3);
  for (std::size_t p = 0; p < out.size(); ++p) {
    double voxel[3];
    map.voxel(&points[3 * p], voxel);
    out[p] = read(values, counts, voxel, interpolation, outside, fill);
  }
  return out;
}

ValuesAndGradient sampleWithGradient(const std::vector<double>& values, std::array<std::int64_t, 3> counts, const std::array<double, 16>& voxel_to_mm,
                                     const std::vector<double>& points, Outside outside, double fill) {
  check(values, counts);
  if (points.size() % 3 != 0) throw std::invalid_argument("lattice::sampleWithGradient: the points are [m x 3]");
  const MillimetreMap map = millimetre_map(voxel_to_mm);
  ValuesAndGradient out;
  out.values.resize(points.size() / 3);
  out.gradient.assign(points.size(), 0.0);
  for (std::size_t p = 0; p < out.values.size(); ++p) {
    double voxel[3], per_voxel[3];
    map.voxel(&points[3 * p], voxel);
    out.values[p] = read(values, counts, voxel, Interpolation::trilinear, outside, fill, per_voxel);
    // grad_mm = A^{-T} grad_voxel, A the linear part: component r of grad_mm = sum_k inverse[k][r] per_voxel[k]
    for (int r = 0; r < 3; ++r) out.gradient[3 * p + static_cast<std::size_t>(r)] = map.inverse[r] * per_voxel[0] + map.inverse[3 + r] * per_voxel[1] + map.inverse[6 + r] * per_voxel[2];
  }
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
