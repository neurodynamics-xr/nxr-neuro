// nxr::geometry::nearest — see nxr/geometry/surface_maps.h.
#include "nxr/geometry/surface_maps.h"
#include "nxr/geometry/kd_tree.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace nxr::geometry::nearest {

namespace {

template <class Scalar>
void check(const std::vector<Scalar>& positions, const std::vector<Scalar>& query) {
  if (positions.size() % 3 != 0 || query.size() % 3 != 0) throw std::invalid_argument("nearestVertices: points are [n x 3]");
  if (positions.empty()) throw std::invalid_argument("nearestVertices: no vertex");
}

template <class Scalar>
Scalar squared(const Scalar* p, const Scalar* q) {
  const Scalar a = p[0] - q[0], b = p[1] - q[1], c = p[2] - q[2];
  return a * a + b * b + c * c;
}

}  // namespace

template <class Scalar>
Result<Scalar> nearestVertices(const std::vector<Scalar>& positions, const std::vector<Scalar>& query) {
  check(positions, query);
  const KdTree<Scalar> tree(positions);   // kd_tree.h: the one k-d tree
  const std::size_t q = query.size() / 3;
  Result<Scalar> r;
  r.vertex.resize(q);
  r.distance.resize(q);
  for (std::size_t i = 0; i < q; ++i) {
    const auto hit = tree.nearest(&query[3 * i], 1).front();
    r.vertex[i] = static_cast<std::int32_t>(hit.second);
    r.distance[i] = std::sqrt(hit.first);
  }
  return r;
}

template <class Scalar>
Result<Scalar> nearestVerticesBrute(const std::vector<Scalar>& positions, const std::vector<Scalar>& query) {
  check(positions, query);
  const std::size_t n = positions.size() / 3, q = query.size() / 3;
  Result<Scalar> r;
  r.vertex.resize(q);
  r.distance.resize(q);
  for (std::size_t i = 0; i < q; ++i) {
    std::int32_t best = 0;
    Scalar bd = squared(&positions[0], &query[3 * i]);
    for (std::size_t v = 1; v < n; ++v) {
      const Scalar d = squared(&positions[3 * v], &query[3 * i]);
      if (d < bd) { bd = d; best = static_cast<std::int32_t>(v); }
    }
    r.vertex[i] = best;
    r.distance[i] = std::sqrt(bd);
  }
  return r;
}

template Result<float> nearestVertices(const std::vector<float>&, const std::vector<float>&);
template Result<double> nearestVertices(const std::vector<double>&, const std::vector<double>&);
template Result<float> nearestVerticesBrute(const std::vector<float>&, const std::vector<float>&);
template Result<double> nearestVerticesBrute(const std::vector<double>&, const std::vector<double>&);

}  // namespace nxr::geometry::nearest
