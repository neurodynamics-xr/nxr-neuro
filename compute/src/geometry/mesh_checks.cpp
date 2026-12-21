// nxr::geometry — checks and orientation of a triangle mesh (geometry/mesh_checks.h).
#include "nxr/geometry/mesh_checks.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numeric>
#include <set>
#include <utility>

namespace nxr::geometry {

namespace {
using Vector3 = std::array<double, 3>;
Vector3 position_of(const std::vector<double>& positions, std::int64_t vertex) { return {positions[3 * vertex], positions[3 * vertex + 1], positions[3 * vertex + 2]}; }
Vector3 difference(const Vector3& a, const Vector3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vector3 cross(const Vector3& a, const Vector3& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
double dot(const Vector3& a, const Vector3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

struct DisjointSets {
  std::vector<std::int64_t> parent;
  explicit DisjointSets(std::int64_t n) : parent(static_cast<std::size_t>(n)) { std::iota(parent.begin(), parent.end(), 0); }
  std::int64_t find(std::int64_t x) { while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; }
  void join(std::int64_t a, std::int64_t b) { a = find(a); b = find(b); if (a != b) parent[a] = b; }
};
}  // namespace

std::vector<std::int32_t> wound_outward(const std::vector<double>& positions, const std::vector<std::int32_t>& faces, std::vector<std::int64_t>* flipped) {
  std::vector<std::int32_t> out = faces;
  const std::int64_t n_vertices = static_cast<std::int64_t>(positions.size() / 3), n_faces = static_cast<std::int64_t>(out.size() / 3);
  DisjointSets sets(n_vertices);
  for (std::int64_t i = 0; i < n_faces; ++i) { sets.join(out[3 * i], out[3 * i + 1]); sets.join(out[3 * i + 1], out[3 * i + 2]); }
  std::vector<std::int64_t> label(static_cast<std::size_t>(n_vertices), -1), component(static_cast<std::size_t>(n_vertices));
  std::int64_t components = 0;
  for (std::int64_t i = 0; i < n_vertices; ++i) {
    const std::int64_t root = sets.find(i);
    if (label[root] < 0) label[root] = components++;
    component[i] = label[root];
  }
  std::vector<double> six_volumes(static_cast<std::size_t>(components), 0.0);
  std::vector<std::vector<std::int64_t>> faces_of(static_cast<std::size_t>(components));
  for (std::int64_t i = 0; i < n_faces; ++i) {
    const std::int64_t c = component[out[3 * i]];
    faces_of[c].push_back(i);
    six_volumes[c] += dot(position_of(positions, out[3 * i]), cross(position_of(positions, out[3 * i + 1]), position_of(positions, out[3 * i + 2])));
  }
  for (std::int64_t c = 0; c < components; ++c) {
    if (faces_of[c].empty()) continue;
    const double volume = six_volumes[c] / 6.0;
    if (std::fabs(volume) < 1.1920928955078125e-07) continue;   // open or not watertight: no orientation to act on
    if (volume < 0) {
      for (const auto i : faces_of[c]) std::swap(out[3 * i + 1], out[3 * i + 2]);
      if (flipped) flipped->push_back(c);
    }
  }
  return out;
}

MeshDefects mesh_defects(const std::vector<double>& positions, const std::vector<std::int32_t>& faces) {
  MeshDefects d;
  const std::int64_t n_vertices = static_cast<std::int64_t>(positions.size() / 3), n_faces = static_cast<std::int64_t>(faces.size() / 3);
  d.vertices = n_vertices;
  d.faces = n_faces;
  using Triple = std::array<std::int32_t, 3>;
  std::vector<Triple> sorted;
  for (std::int64_t i = 0; i < n_faces; ++i) { Triple t{faces[3 * i], faces[3 * i + 1], faces[3 * i + 2]}; std::sort(t.begin(), t.end()); sorted.push_back(t); }
  std::sort(sorted.begin(), sorted.end());
  for (std::size_t i = 1; i < sorted.size(); ++i) if (sorted[i] == sorted[i - 1]) ++d.duplicate_faces;   // each copy past the first
  for (std::int64_t i = 0; i < n_faces; ++i) {
    const Vector3 a = difference(position_of(positions, faces[3 * i + 1]), position_of(positions, faces[3 * i]));
    const Vector3 b = difference(position_of(positions, faces[3 * i + 2]), position_of(positions, faces[3 * i]));
    const Vector3 c = cross(a, b);
    if (0.5 * std::sqrt(dot(c, c)) <= 1e-14) ++d.degenerate_faces;
  }
  using Pair = std::array<std::int32_t, 2>;
  std::vector<Pair> undirected, directed;
  for (std::int64_t i = 0; i < n_faces; ++i)
    for (int k = 0; k < 3; ++k) {
      const std::int32_t a = faces[3 * i + k], b = faces[3 * i + (k + 1) % 3];
      directed.push_back({a, b});
      undirected.push_back({std::min(a, b), std::max(a, b)});
    }
  std::sort(undirected.begin(), undirected.end());
  for (std::size_t i = 0; i < undirected.size();) {
    std::size_t j = i;
    while (j < undirected.size() && undirected[j] == undirected[i]) ++j;
    if (j - i > 2) ++d.non_manifold_edges;
    if (j - i == 1) ++d.boundary_edges;
    i = j;
  }
  std::sort(directed.begin(), directed.end());
  for (std::size_t i = 0; i < directed.size();) {
    std::size_t j = i;
    while (j < directed.size() && directed[j] == directed[i]) ++j;
    if (j - i > 1) ++d.inconsistent_winding_edges;
    i = j;
  }
  std::vector<bool> used(static_cast<std::size_t>(n_vertices), false);
  for (const auto i : faces) used[i] = true;
  for (const bool u : used) if (!u) ++d.isolated_vertices;
  return d;
}

std::vector<std::int32_t> distinct_edges(const std::vector<std::int32_t>& faces) {
  std::vector<std::pair<std::int32_t, std::int32_t>> edges;
  edges.reserve(faces.size());
  for (std::size_t i = 0; i + 2 < faces.size(); i += 3)
    for (int k = 0; k < 3; ++k) {
      const std::int32_t a = faces[i + static_cast<std::size_t>(k)], b = faces[i + static_cast<std::size_t>((k + 1) % 3)];
      edges.emplace_back(std::min(a, b), std::max(a, b));
    }
  std::sort(edges.begin(), edges.end());
  edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
  std::vector<std::int32_t> flat;
  flat.reserve(2 * edges.size());
  for (const auto& [tail, tip] : edges) { flat.push_back(tail); flat.push_back(tip); }
  return flat;
}

int face_connected_pieces(const std::vector<std::int32_t>& faces, std::int64_t vertices) {
  std::vector<std::int32_t> parent(static_cast<std::size_t>(vertices));
  for (std::int64_t i = 0; i < vertices; ++i) parent[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(i);
  auto find = [&](std::int32_t x) { while (parent[x] != x) x = parent[x] = parent[parent[x]]; return x; };
  for (std::size_t i = 0; i + 2 < faces.size(); i += 3) { parent[find(faces[i])] = find(faces[i + 1]); parent[find(faces[i + 1])] = find(faces[i + 2]); }
  std::vector<bool> used(static_cast<std::size_t>(vertices), false), root(static_cast<std::size_t>(vertices), false);
  for (const auto i : faces) used[i] = true;
  int pieces = 0;
  for (std::int64_t i = 0; i < vertices; ++i) if (used[i] && !root[find(static_cast<std::int32_t>(i))]) { root[find(static_cast<std::int32_t>(i))] = true; ++pieces; }
  return pieces;
}

std::vector<std::int64_t> separate_coincident_vertices(std::vector<double>& positions, const std::vector<std::int32_t>& faces) {
  const std::size_t n = positions.size() / 3;
  std::map<std::array<double, 3>, std::size_t> first;
  std::vector<std::int64_t> coincident;
  for (std::size_t v = 0; v < n; ++v) {
    const std::array<double, 3> key = {positions[3 * v], positions[3 * v + 1], positions[3 * v + 2]};
    if (!first.emplace(key, v).second) coincident.push_back(static_cast<std::int64_t>(v));
  }
  const std::vector<double> original = positions;
  for (const std::int64_t v : coincident) {
    std::set<std::int32_t> neighbours;
    for (std::size_t i = 0; i < faces.size() / 3; ++i)
      if (faces[3 * i] == v || faces[3 * i + 1] == v || faces[3 * i + 2] == v)
        for (int k = 0; k < 3; ++k) neighbours.insert(faces[3 * i + static_cast<std::size_t>(k)]);
    std::array<double, 3> sum = {0, 0, 0};
    std::size_t counted = 0;
    const auto at = static_cast<std::size_t>(v);
    for (const std::int32_t u : neighbours) {
      const auto other = static_cast<std::size_t>(u);
      if (u == v || (original[3 * other] == original[3 * at] && original[3 * other + 1] == original[3 * at + 1] && original[3 * other + 2] == original[3 * at + 2])) continue;
      for (std::size_t k = 0; k < 3; ++k) sum[k] += original[3 * other + k];
      ++counted;
    }
    if (counted) for (std::size_t k = 0; k < 3; ++k) positions[3 * at + k] = sum[k] / static_cast<double>(counted);
  }
  return coincident;
}

std::optional<std::array<double, 4>> round_sphere(const std::vector<double>& positions, const std::vector<std::int32_t>& faces) {
  const std::size_t n = positions.size() / 3;
  if (n < 4) return std::nullopt;
  std::array<double, 3> centre{0, 0, 0};
  for (std::size_t v = 0; v < n; ++v)
    for (int c = 0; c < 3; ++c) centre[c] += positions[3 * v + c] / static_cast<double>(n);
  const auto distance = [&](std::size_t v) {
    double s = 0;
    for (int c = 0; c < 3; ++c) s += (positions[3 * v + c] - centre[c]) * (positions[3 * v + c] - centre[c]);
    return std::sqrt(s);
  };
  const double radius = distance(0);
  if (!(radius > 0)) return std::nullopt;
  for (std::size_t v = 1; v < n; ++v)
    if (std::abs(distance(v) - radius) > 1e-9 * radius) return std::nullopt;
  for (std::size_t f = 0; f + 2 < faces.size(); f += 3) {
    const double* a = &positions[3 * static_cast<std::size_t>(faces[f])];
    const double* b = &positions[3 * static_cast<std::size_t>(faces[f + 1])];
    const double* c = &positions[3 * static_cast<std::size_t>(faces[f + 2])];
    const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, w[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    const double normal[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
    double outward = 0;
    for (int k = 0; k < 3; ++k) outward += normal[k] * ((a[k] + b[k] + c[k]) / 3.0 - centre[k]);
    if (!(outward > 0)) return std::nullopt;
  }
  return std::array<double, 4>{radius, centre[0], centre[1], centre[2]};
}

}  // namespace nxr::geometry
