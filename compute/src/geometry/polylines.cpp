// nxr::geometry — polylines in space (geometry/polylines.h).
#include "nxr/geometry/polylines.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace nxr::geometry {

std::vector<float> equal_arc_points(const std::vector<float>& points, const std::vector<std::int64_t>& offsets, int n, std::vector<std::int64_t>* kept) {
  if (n < 2) throw std::invalid_argument("equal_arc_points: a polyline is read at 2 points or more, not " + std::to_string(n));
  if (!offsets.empty() && (offsets.front() < 0 || static_cast<std::size_t>(3 * offsets.back()) > points.size()))
    throw std::invalid_argument("equal_arc_points: the offsets do not index the points");
  std::vector<float> out;
  if (kept) kept->clear();
  const std::size_t per_line = static_cast<std::size_t>(n);
  const std::int64_t lines = offsets.empty() ? 0 : static_cast<std::int64_t>(offsets.size()) - 1;
  for (std::int64_t s = 0; s < lines; ++s) {
    const std::int64_t first = offsets[static_cast<std::size_t>(s)], count = offsets[static_cast<std::size_t>(s) + 1] - first;
    if (count < 2) continue;
    auto coordinate = [&](std::int64_t i, int k) { return static_cast<double>(points[static_cast<std::size_t>(3 * (first + i) + k)]); };
    std::vector<double> arc(static_cast<std::size_t>(count), 0.0);   // the arc length at each point
    for (std::int64_t i = 1; i < count; ++i) {
      double squared = 0;
      for (int k = 0; k < 3; ++k) squared += (coordinate(i, k) - coordinate(i - 1, k)) * (coordinate(i, k) - coordinate(i - 1, k));
      arc[static_cast<std::size_t>(i)] = arc[static_cast<std::size_t>(i) - 1] + std::sqrt(squared);
    }
    const double total = arc.back();
    if (!(total > 0)) continue;
    if (kept) kept->push_back(s);
    std::int64_t segment = 0;
    for (std::size_t j = 0; j < per_line; ++j) {
      const double target = total * static_cast<double>(j) / static_cast<double>(per_line - 1);
      while (segment + 2 < count && arc[static_cast<std::size_t>(segment) + 1] < target) ++segment;
      const double start = arc[static_cast<std::size_t>(segment)], stop = arc[static_cast<std::size_t>(segment) + 1];
      const double along = stop > start ? std::min(1.0, std::max(0.0, (target - start) / (stop - start))) : 0.0;
      for (int k = 0; k < 3; ++k) out.push_back(static_cast<float>(coordinate(segment, k) + along * (coordinate(segment + 1, k) - coordinate(segment, k))));
    }
  }
  return out;
}

}  // namespace nxr::geometry
