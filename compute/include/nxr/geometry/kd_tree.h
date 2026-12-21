#pragma once
// nxr::geometry::nearest::KdTree — THE k-d TREE, written once (Bentley 1975): the k nearest points of a point set in 3-D, as (squared distance, index), nearest first, ties to the
// lowest index, so the answer is the brute force's. Built by splitting at the median along the axis of the greatest extent down to leaves of at most 8 points. A far side is searched
// when its splitting plane is not farther than the best by more than a few units in the last place, so a point that rounding puts a hair below the best is not missed.
// An internal helper of the maths (not an operation of the library); nearestVertices (nxr/geometry/surface_maps.h) and the sphere registration read it. Header only.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <utility>
#include <vector>

namespace nxr::geometry::nearest {

template <class Scalar>
class KdTree {
 public:
  using Hit = std::pair<Scalar, std::int64_t>;   // (squared distance, index)

  /** `points` [n x 3] row-major, held by reference: it must outlive the tree */
  explicit KdTree(const std::vector<Scalar>& points) : p_(points), idx_(points.size() / 3), split_(points.size() / 3, Scalar(0)), axis_(points.size() / 3, 0) {
    std::iota(idx_.begin(), idx_.end(), std::int64_t(0));
    build(0, static_cast<std::int64_t>(idx_.size()));
  }

  /** the k nearest points to `q` (3 numbers), nearest first; fewer when the set has fewer */
  std::vector<Hit> nearest(const Scalar* q, std::size_t k) const {
    std::priority_queue<Hit> heap;   // max-heap on (distance, index): the worst on top
    search(0, static_cast<std::int64_t>(idx_.size()), q, k, heap);
    std::vector<Hit> out;
    while (!heap.empty()) { out.push_back(heap.top()); heap.pop(); }
    std::reverse(out.begin(), out.end());
    return out;
  }

 private:
  static constexpr std::int64_t kLeaf = 8;
  const std::vector<Scalar>& p_;
  std::vector<std::int64_t> idx_;
  std::vector<Scalar> split_;       // the splitting coordinate of the internal node whose right child starts at this position
  std::vector<std::int8_t> axis_;   // its axis

  Scalar at(std::int64_t i, int axis) const { return p_[static_cast<std::size_t>(i) * 3 + static_cast<std::size_t>(axis)]; }
  Scalar squared(std::int64_t i, const Scalar* q) const {
    const Scalar a = at(i, 0) - q[0], b = at(i, 1) - q[1], c = at(i, 2) - q[2];
    return a * a + b * b + c * c;
  }

  void build(std::int64_t lo, std::int64_t hi) {
    if (hi - lo <= kLeaf) return;
    Scalar mn[3], mx[3];
    for (int a = 0; a < 3; ++a) mn[a] = mx[a] = at(idx_[static_cast<std::size_t>(lo)], a);
    for (std::int64_t i = lo; i < hi; ++i)
      for (int a = 0; a < 3; ++a) {
        mn[a] = std::min(mn[a], at(idx_[static_cast<std::size_t>(i)], a));
        mx[a] = std::max(mx[a], at(idx_[static_cast<std::size_t>(i)], a));
      }
    int ax = 0;
    for (int a = 1; a < 3; ++a) if (mx[a] - mn[a] > mx[ax] - mn[ax]) ax = a;
    const std::int64_t mid = (lo + hi) / 2;
    std::nth_element(idx_.begin() + lo, idx_.begin() + mid, idx_.begin() + hi, [&](std::int64_t a, std::int64_t b) {
      const Scalar pa = at(a, ax), pb = at(b, ax);
      return pa < pb || (pa == pb && a < b);
    });
    axis_[static_cast<std::size_t>(mid)] = static_cast<std::int8_t>(ax);
    split_[static_cast<std::size_t>(mid)] = at(idx_[static_cast<std::size_t>(mid)], ax);
    build(lo, mid);
    build(mid, hi);
  }

  void search(std::int64_t lo, std::int64_t hi, const Scalar* q, std::size_t k, std::priority_queue<Hit>& heap) const {
    if (hi - lo <= kLeaf) {
      for (std::int64_t i = lo; i < hi; ++i) {
        const std::int64_t j = idx_[static_cast<std::size_t>(i)];
        const Hit c{squared(j, q), j};
        if (heap.size() < k) heap.push(c);
        else if (c < heap.top()) { heap.pop(); heap.push(c); }
      }
      return;
    }
    const std::int64_t mid = (lo + hi) / 2;
    const Scalar diff = q[axis_[static_cast<std::size_t>(mid)]] - split_[static_cast<std::size_t>(mid)];
    const bool left_first = diff < 0;
    if (left_first) search(lo, mid, q, k, heap); else search(mid, hi, q, k, heap);
    if (heap.size() < k || diff * diff <= heap.top().first * (Scalar(1) + Scalar(8) * std::numeric_limits<Scalar>::epsilon())) {
      if (left_first) search(mid, hi, q, k, heap); else search(lo, mid, q, k, heap);
    }
  }
};

}  // namespace nxr::geometry::nearest
