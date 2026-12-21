// nxr::geometry::domain — the cells a parametric manifold is made on (nxr/geometry/cell_domains.h).
#include "nxr/geometry/cell_domains.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "nxr/linear_algebra/expression.h"

namespace nxr::geometry::domain {

TriangulatedDomain icosahedral_subdivision(int subdivisions) {
  if (subdivisions < 0 || subdivisions > kMaxIcosahedralSubdivisions)
    throw std::invalid_argument("icosahedral subdivision: subdivisions is a whole number from 0 to " + std::to_string(kMaxIcosahedralSubdivisions) + ", not " + std::to_string(subdivisions));
  const double t = (1 + std::sqrt(5.0)) / 2;
  TriangulatedDomain m;
  m.coordinates = {"x", "y", "z"};
  const double corners[12][3] = {{-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0}, {0, -1, t}, {0, 1, t}, {0, -1, -t}, {0, 1, -t}, {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}};
  std::size_t vertices = 10;
  for (int s = 0; s < subdivisions; ++s) vertices *= 4;
  m.points.reserve(3 * (vertices + 2));
  m.faces.reserve(3 * 2 * (vertices));
  for (const auto& q : corners) {
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
    for (int c = 0; c < 3; ++c) m.points.push_back(q[c] / n);
  }
  m.faces = {0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8, 3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1};
  for (int s = 0; s < subdivisions; ++s) {
    std::unordered_map<std::uint64_t, std::int32_t> midpoints;   // an edge (its two ends, the smaller first) -> the vertex that splits it
    midpoints.reserve(m.faces.size());
    const auto midpoint = [&](std::int32_t a, std::int32_t b) {
      if (a > b) std::swap(a, b);
      const std::uint64_t key = (static_cast<std::uint64_t>(a) << 32) | static_cast<std::uint32_t>(b);
      if (const auto it = midpoints.find(key); it != midpoints.end()) return it->second;
      const auto id = static_cast<std::int32_t>(m.points.size() / 3);
      double x[3], n = 0;
      for (int c = 0; c < 3; ++c) { x[c] = (m.points[3 * a + c] + m.points[3 * b + c]) / 2; n += x[c] * x[c]; }
      n = std::sqrt(n);
      for (int c = 0; c < 3; ++c) m.points.push_back(x[c] / n);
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
  return m;
}

TriangulatedDomain triangulated_lattice(std::int64_t vertices_u, std::int64_t vertices_v, double origin_u, double origin_v, double spacing_u, double spacing_v, bool periodic_u, bool periodic_v) {
  if (vertices_u < 2 || vertices_v < 2)
    throw std::invalid_argument("triangulated lattice: at least two vertices along u and along v, not " + std::to_string(vertices_u) + " by " + std::to_string(vertices_v));
  if ((periodic_u && vertices_u < 3) || (periodic_v && vertices_v < 3))
    throw std::invalid_argument("triangulated lattice: a periodic axis has at least three vertices (the last square wraps to the first row), not " + std::to_string(periodic_u ? vertices_u : vertices_v));
  if (vertices_u > kMaxLatticeVertices || vertices_v > kMaxLatticeVertices || vertices_u * vertices_v > kMaxLatticeVertices)
    throw std::invalid_argument("triangulated lattice: " + std::to_string(vertices_u) + " by " + std::to_string(vertices_v) + " vertices are too many (at most " + std::to_string(kMaxLatticeVertices) + ")");
  if (!std::isfinite(origin_u) || !std::isfinite(origin_v)) throw std::invalid_argument("triangulated lattice: the origin is two finite numbers");
  if (!std::isfinite(spacing_u) || !std::isfinite(spacing_v) || !(spacing_u > 0) || !(spacing_v > 0)) throw std::invalid_argument("triangulated lattice: the spacings along u and v are positive numbers");
  TriangulatedDomain m;
  m.coordinates = {"u", "v"};
  m.points.reserve(2 * static_cast<std::size_t>(vertices_u * vertices_v));
  for (std::int64_t j = 0; j < vertices_v; ++j)
    for (std::int64_t i = 0; i < vertices_u; ++i) {
      m.points.push_back(origin_u + static_cast<double>(i) * spacing_u);
      m.points.push_back(origin_v + static_cast<double>(j) * spacing_v);
    }
  const std::int64_t squares_u = periodic_u ? vertices_u : vertices_u - 1, squares_v = periodic_v ? vertices_v : vertices_v - 1;
  m.faces.reserve(6 * static_cast<std::size_t>(squares_u * squares_v));
  const auto at = [&](std::int64_t i, std::int64_t j) { return static_cast<std::int32_t>((j % vertices_v) * vertices_u + (i % vertices_u)); };   // a periodic axis wraps its last square to row 0
  for (std::int64_t j = 0; j < squares_v; ++j)
    for (std::int64_t i = 0; i < squares_u; ++i)
      for (const std::int32_t v : {at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j), at(i + 1, j + 1), at(i, j + 1)}) m.faces.push_back(v);
  return m;
}

std::vector<double> positions_by_formulas(const TriangulatedDomain& cells, const std::vector<std::string>& formulas, const std::string& domain) {
  if (formulas.size() != 3)
    throw std::invalid_argument("positions is three formulas, one each of x, y and z of the coordinate system (" + std::to_string(formulas.size()) + " given)");
  const std::size_t n = static_cast<std::size_t>(cells.n_points()), dimensions = cells.coordinates.size();
  std::vector<std::vector<double>> columns(dimensions, std::vector<double>(n));
  for (std::size_t v = 0; v < n; ++v)
    for (std::size_t c = 0; c < dimensions; ++c) columns[c][v] = cells.points[v * dimensions + c];
  std::string offered;
  for (const auto& name : cells.coordinates) offered += std::string(offered.empty() ? "[" : ",") + "\"" + name + "\"";
  offered += "]";
  std::vector<double> positions(3 * n), values(n);
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const auto formula = operators::Expression::parse(formulas[axis]);
    std::vector<const double*> read;
    for (const auto& variable : formula.variables()) {
      const auto at = std::find(cells.coordinates.begin(), cells.coordinates.end(), variable);
      if (at == cells.coordinates.end())
        throw std::invalid_argument("the formula '" + formulas[axis] + "' reads '" + variable + "', which the " + domain + " domain does not offer (it offers " + offered + ")");
      read.push_back(columns[static_cast<std::size_t>(at - cells.coordinates.begin())].data());
    }
    formula.evaluate(read, n, values.data());
    for (std::size_t v = 0; v < n; ++v) {
      if (!std::isfinite(values[v]))
        throw std::invalid_argument("the formula '" + formulas[axis] + "' is not finite at vertex " + std::to_string(v) + " (" + std::to_string(values[v]) + ")");
      positions[3 * v + axis] = values[v];
    }
  }
  return positions;
}

}  // namespace nxr::geometry::domain
