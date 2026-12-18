// nxr::geometry::analytic — a sphere and a plane made from parameters (nxr/geometry/analytic_surfaces.h).
#include "nxr/geometry/analytic_surfaces.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace nxr::geometry::analytic {

AnalyticSurface sphere(int subdivisions, double radius) {
  if (subdivisions < 0 || subdivisions > kMaxSphereSubdivisions)
    throw std::invalid_argument("sphere: subdivisions is a whole number from 0 to " + std::to_string(kMaxSphereSubdivisions) + ", not " + std::to_string(subdivisions));
  if (!std::isfinite(radius) || !(radius > 0)) throw std::invalid_argument("sphere: the radius is a positive number");
  const double t = (1 + std::sqrt(5.0)) / 2;
  AnalyticSurface m;
  const double corners[12][3] = {{-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0}, {0, -1, t}, {0, 1, t}, {0, -1, -t}, {0, 1, -t}, {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}};
  std::size_t vertices = 10;
  for (int s = 0; s < subdivisions; ++s) vertices *= 4;
  m.positions.reserve(3 * (vertices + 2));
  m.faces.reserve(3 * 2 * (vertices));
  for (const auto& q : corners) {
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
    for (int c = 0; c < 3; ++c) m.positions.push_back(q[c] / n);
  }
  m.faces = {0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8, 3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1};
  for (int s = 0; s < subdivisions; ++s) {
    std::unordered_map<std::uint64_t, std::int32_t> midpoints;   // an edge (its two ends, the smaller first) -> the vertex that splits it
    midpoints.reserve(m.faces.size());
    const auto midpoint = [&](std::int32_t a, std::int32_t b) {
      if (a > b) std::swap(a, b);
      const std::uint64_t key = (static_cast<std::uint64_t>(a) << 32) | static_cast<std::uint32_t>(b);
      if (const auto it = midpoints.find(key); it != midpoints.end()) return it->second;
      const auto id = static_cast<std::int32_t>(m.positions.size() / 3);
      double x[3], n = 0;
      for (int c = 0; c < 3; ++c) { x[c] = (m.positions[3 * a + c] + m.positions[3 * b + c]) / 2; n += x[c] * x[c]; }
      n = std::sqrt(n);
      for (int c = 0; c < 3; ++c) m.positions.push_back(x[c] / n);
      midpoints.emplace(key, id);
      return id;
    };
    std::vector<std::int32_t> split;
    split.reserve(4 * m.faces.size());
    for (std::size_t f = 0; f < m.faces.size(); f += 3) {
      const std::int32_t a = m.faces[f], b = m.faces[f + 1], c = m.faces[f + 2], ab = midpoint(a, b), bc = midpoint(b, c), ca = midpoint(c, a);
      for (const std::int32_t v : {a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca}) split.push_back(v);
    }
    m.faces = std::move(split);
  }
  if (radius != 1.0) for (double& x : m.positions) x *= radius;
  return m;
}

AnalyticSurface plane(int vertices_x, int vertices_y, double width_x, double width_y) {
  if (vertices_x < 2 || vertices_y < 2) throw std::invalid_argument("plane: at least two vertices along x and along y, not " + std::to_string(vertices_x) + " by " + std::to_string(vertices_y));
  if (static_cast<std::int64_t>(vertices_x) * vertices_y > 100000000) throw std::invalid_argument("plane: " + std::to_string(vertices_x) + " by " + std::to_string(vertices_y) + " vertices are too many");
  if (!std::isfinite(width_x) || !std::isfinite(width_y) || !(width_x > 0) || !(width_y > 0)) throw std::invalid_argument("plane: the widths along x and y are positive numbers");
  AnalyticSurface m;
  m.positions.reserve(3 * static_cast<std::size_t>(vertices_x) * vertices_y);
  for (int j = 0; j < vertices_y; ++j)
    for (int i = 0; i < vertices_x; ++i) {
      m.positions.push_back((static_cast<double>(i) / (vertices_x - 1) - 0.5) * width_x);
      m.positions.push_back((static_cast<double>(j) / (vertices_y - 1) - 0.5) * width_y);
      m.positions.push_back(0.0);
    }
  m.faces.reserve(6 * static_cast<std::size_t>(vertices_x - 1) * (vertices_y - 1));
  const auto at = [&](int i, int j) { return static_cast<std::int32_t>(j * vertices_x + i); };
  for (int j = 0; j + 1 < vertices_y; ++j)
    for (int i = 0; i + 1 < vertices_x; ++i)
      for (const std::int32_t v : {at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j), at(i + 1, j + 1), at(i, j + 1)}) m.faces.push_back(v);
  return m;
}

}  // namespace nxr::geometry::analytic
