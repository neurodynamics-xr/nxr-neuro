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

void requireRotation(const std::array<double, 9>& rotation) {
  const auto& R = rotation;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double d = 0;
      for (int k = 0; k < 3; ++k) d += R[i * 3 + k] * R[j * 3 + k];
      if (std::abs(d - (i == j ? 1.0 : 0.0)) > 1e-9) throw std::invalid_argument("the matrix is not orthogonal (R Rᵀ != I)");
    }
  const double det = R[0] * (R[4] * R[8] - R[5] * R[7]) - R[1] * (R[3] * R[8] - R[5] * R[6]) + R[2] * (R[3] * R[7] - R[4] * R[6]);
  if (std::abs(det - 1.0) > 1e-9)
    throw std::invalid_argument("the matrix is not a rotation (det " + std::to_string(det) + ", a reflection would flip every frame's handedness)");
}

namespace {
// v' = R v on every group of three values `stride` apart: in each cell of `cell` values, the triples starting at each of `bases`
void rotateTriples(std::vector<double>& values, std::size_t cells, std::size_t cell, std::size_t stride, const std::vector<std::size_t>& bases, const std::array<double, 9>& R) {
  for (std::size_t g = 0; g < cells; ++g)
    for (const std::size_t b : bases) {
      double* p = values.data() + g * cell + b;
      const double x = p[0], y = p[stride], z = p[2 * stride];
      p[0] = R[0] * x + R[1] * y + R[2] * z;
      p[stride] = R[3] * x + R[4] * y + R[5] * z;
      p[2 * stride] = R[6] * x + R[7] * y + R[8] * z;
    }
}
}  // namespace

void rotateValues(std::vector<double>& values, const std::string& valueType, std::int64_t components, const std::array<double, 9>& rotation) {
  const std::size_t nc = static_cast<std::size_t>(components);
  if (components <= 0 || values.size() % nc) throw std::invalid_argument(std::to_string(values.size()) + " values are not whole groups of " + std::to_string(components));
  const std::size_t cells = values.size() / nc;
  if (valueType == "vector3" && (nc == 3 || nc == 6)) {
    const std::size_t parts = nc / 3;                                       // complex: [3, 2], the components 2 apart
    std::vector<std::size_t> bases;
    for (std::size_t p = 0; p < parts; ++p) bases.push_back(p);
    rotateTriples(values, cells, nc, parts, bases, rotation);
  } else if (valueType == "matrix3" && (nc == 9 || nc == 18)) {
    const std::size_t parts = nc / 9;                                       // each ROW a vector: row i's components at (i * 3 + c) * parts + part
    std::vector<std::size_t> bases;
    for (std::size_t i = 0; i < 3; ++i) for (std::size_t p = 0; p < parts; ++p) bases.push_back(i * 3 * parts + p);
    rotateTriples(values, cells, nc, parts, bases, rotation);
  } else if (valueType == "hermitian3" && nc == 18) {
    // T' = R T R^T: the columns turned (each column a vector, components 3 x 2 apart), then the rows (components 2 apart)
    std::vector<std::size_t> columns, rows;
    for (std::size_t j = 0; j < 3; ++j) for (std::size_t p = 0; p < 2; ++p) columns.push_back(j * 2 + p);
    rotateTriples(values, cells, nc, 6, columns, rotation);
    for (std::size_t i = 0; i < 3; ++i) for (std::size_t p = 0; p < 2; ++p) rows.push_back(i * 6 + p);
    rotateTriples(values, cells, nc, 2, rows, rotation);
  } else {
    throw std::invalid_argument("a " + valueType + " of " + std::to_string(components) + " components is not a layout this migration turns");
  }
}

}  // namespace nxr::geometry
