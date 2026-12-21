// nxr::geometry::nearest::KdTree: the k nearest points are the brute force's, with ties to the lowest index, in float and double. Synthetic points only.
#include <algorithm>
#include <iostream>
#include <random>
#include <vector>

#include "nxr/geometry/kd_tree.h"

static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::cerr << "FAIL line " << __LINE__ << ": " #x "\n"; ++failures; } } while (0)

template <class Scalar>
static void against_brute_force() {
  std::mt19937 rng(7);
  std::uniform_int_distribution<int> grid(0, 6);   // integer coordinates: many exact ties in distance
  std::vector<Scalar> points;
  for (int i = 0; i < 700 * 3; ++i) points.push_back(static_cast<Scalar>(grid(rng)));
  const nxr::geometry::nearest::KdTree<Scalar> tree(points);
  const std::size_t n = points.size() / 3;
  for (int trial = 0; trial < 120; ++trial) {
    const Scalar q[3] = {static_cast<Scalar>(grid(rng)) + Scalar(0.5), static_cast<Scalar>(grid(rng)), static_cast<Scalar>(grid(rng)) + Scalar(0.25)};
    for (const std::size_t k : {std::size_t(1), std::size_t(5)}) {
      std::vector<std::pair<Scalar, std::int64_t>> all;
      for (std::size_t i = 0; i < n; ++i) {
        const Scalar a = points[3 * i] - q[0], b = points[3 * i + 1] - q[1], c = points[3 * i + 2] - q[2];
        all.push_back({a * a + b * b + c * c, static_cast<std::int64_t>(i)});
      }
      std::sort(all.begin(), all.end());   // by (squared distance, index): the lowest index first among ties
      all.resize(k);
      CHECK(tree.nearest(q, k) == all);
    }
  }
}

int main() {
  against_brute_force<double>();
  against_brute_force<float>();
  const std::vector<double> few{0, 0, 0, 1, 0, 0};   // fewer points than asked
  const double origin[3] = {0.1, 0, 0};
  CHECK(nxr::geometry::nearest::KdTree<double>(few).nearest(origin, 5).size() == 2);
  if (failures) return 1;
  std::cout << "kd tree: ok\n";
  return 0;
}
