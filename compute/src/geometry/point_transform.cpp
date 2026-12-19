// nxr::geometry::transformPoints (see the header).
#include "nxr/geometry/point_transform.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace nxr::geometry {

std::vector<double> transformPoints(const std::vector<double>& points, const std::vector<double>& affine, std::int64_t affineRows) {
  if (points.size() % 3 != 0) throw std::invalid_argument("transformPoints: the points are not [n x 3]");
  if ((affineRows != 3 && affineRows != 4) || affine.size() != static_cast<std::size_t>(affineRows * 4))
    throw std::invalid_argument("transformPoints: the transition is not an affine [3 x 4] or [4 x 4]");
  if (affineRows == 4 && !(affine[12] == 0 && affine[13] == 0 && affine[14] == 0 && affine[15] == 1))
    throw std::invalid_argument("transformPoints: the last row of the [4 x 4] transition is not [0 0 0 1]");
  const std::size_t n = points.size() / 3;
  std::vector<double> out(points.size());
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t r = 0; r < 3; ++r) {
      double v = affine[r * 4 + 3];
      for (std::size_t k = 0; k < 3; ++k) v += affine[r * 4 + k] * points[i * 3 + k];
      out[i * 3 + r] = v;
    }
  return out;
}

}  // namespace nxr::geometry
