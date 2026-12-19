// nxr::geometry::transformPoints — points [n x 3] brought through an affine transition: p' = A p + t, the coordinate system a manifold's positions are in changed
// to another of the same space (a transition operator's rows). Pure: arrays in, arrays out. The affine is row-major [3 x 4] (rows A | t) or [4 x 4] (its last row is
// read as [0 0 0 1] and must be). Positions in any unit: the affine's translation is in the same unit.
#pragma once
#include <cstdint>
#include <vector>

namespace nxr::geometry {

/** `points` [n x 3] row-major, `affine` row-major with `affineRows` rows (3 or 4) and 4 columns. Returns [n x 3] row-major. Refuses (std::invalid_argument) points that are
 *  not [n x 3], an affine of another shape, and a [4 x 4] whose last row is not [0 0 0 1] (a projective map is no transition). */
std::vector<double> transformPoints(const std::vector<double>& points, const std::vector<double>& affine, std::int64_t affineRows);

}  // namespace nxr::geometry
