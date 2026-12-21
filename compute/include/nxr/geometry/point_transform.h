// nxr::geometry::transformPoints — points [n x 3] brought through an affine transition: p' = A p + t, the coordinate system a manifold's positions are in changed
// to another of the same space (a transition operator's rows). Pure: arrays in, arrays out. The affine is row-major [3 x 4] (rows A | t) or [4 x 4] (its last row is
// read as [0 0 0 1] and must be). Positions in any unit: the affine's translation is in the same unit.
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace nxr::geometry {

/** `points` [n x 3] row-major, `affine` row-major with `affineRows` rows (3 or 4) and 4 columns. Returns [n x 3] row-major. Refuses (std::invalid_argument) points that are
 *  not [n x 3], an affine of another shape, and a [4 x 4] whose last row is not [0 0 0 1] (a projective map is no transition). */
std::vector<double> transformPoints(const std::vector<double>& points, const std::vector<double>& affine, std::int64_t affineRows);

/** a ROTATION of the space, row-major [3 x 3]: refused (std::invalid_argument, its reason) when R R^T differs from the identity by more than 1e-9 in an entry
 *  ("the matrix is not orthogonal ...") or its determinant from 1 by more than 1e-9 (a reflection: "the matrix is not a rotation ...") */
void requireRotation(const std::array<double, 9>& rotation);
/** the values of a field turned in place by `rotation`, by their value type and components a cell (each cell's `components` values in a row):
 *    vector3 of 3 (real) or 6 ([3, 2]: real and imaginary parts 2 apart): v' = R v;  matrix3 of 9 or 18: each row a vector, turned;
 *    hermitian3 of 18 ([3, 3, 2]): T' = R T R^T (the columns turned, then the rows).
 *  std::invalid_argument for values that are not whole cells or another layout. */
void rotateValues(std::vector<double>& values, const std::string& valueType, std::int64_t components, const std::array<double, 9>& rotation);

}  // namespace nxr::geometry
