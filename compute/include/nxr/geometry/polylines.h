#pragma once
// nxr::geometry — POLYLINES IN SPACE (library L-M23, point sampling): points at equal arc length along each of a set of polylines.
//
//   equal_arc_points(points, offsets, n)   each polyline (its points [offsets[s], offsets[s + 1]) of `points` [m x 3] row-major) read at n points equally spaced in
//                                          arc length from its first point to its last, each by linear interpolation on the segment holding it; a polyline of
//                                          fewer than two points or of zero length (every point the same: no direction) is left out, and `kept` receives the
//                                          polylines kept, in order. Returns [kept x n x 3] row-major, single precision as the points.
#include <cstdint>
#include <vector>

namespace nxr::geometry {

/** std::invalid_argument for n below 2 or offsets that do not index `points`. */
std::vector<float> equal_arc_points(const std::vector<float>& points, const std::vector<std::int64_t>& offsets, int n, std::vector<std::int64_t>* kept = nullptr);

}  // namespace nxr::geometry
