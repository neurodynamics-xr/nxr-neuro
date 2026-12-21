// The sharp on a surface's named edges (nxr/spectral_geometry/sharp_on_edges.h).
#include "nxr/spectral_geometry/sharp_on_edges.h"

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include "nxr/geometry/frames.h"
#include "nxr/spectral_geometry/intrinsic_forms.h"

namespace nxr::spectral {

std::vector<double> sharpOnNamedEdges(const double* P, int n, const std::int32_t* faces, int faceCount, const std::int32_t* edges, std::int64_t E, const double* flow) {
  std::vector<double> lengths(static_cast<std::size_t>(E));
  std::vector<Eigen::Vector3d> tangent(static_cast<std::size_t>(2 * E), Eigen::Vector3d::Zero());
  for (std::int64_t e = 0; e < E; ++e) {
    const std::int32_t tail = edges[2 * e], tip = edges[2 * e + 1];
    const Eigen::Vector3d along = Eigen::Vector3d(&P[3 * tip]) - Eigen::Vector3d(&P[3 * tail]);
    lengths[static_cast<std::size_t>(e)] = along.norm();
    if (lengths[static_cast<std::size_t>(e)] > 0) tangent[static_cast<std::size_t>(2 * e)] = tangent[static_cast<std::size_t>(2 * e + 1)] = along / lengths[static_cast<std::size_t>(e)];
  }
  const Eigen::MatrixXd normals = geometry::vertexNormals(P, n, faces, faceCount, geometry::VertexNormalWeight::area);
  const Eigen::SparseMatrix<double> sharp = sharpOperator(n, edges, static_cast<int>(E), lengths.data(), tangent, normals);
  const Eigen::VectorXd vectors = sharp * Eigen::Map<const Eigen::VectorXd>(flow, E);
  return std::vector<double>(vectors.data(), vectors.data() + vectors.size());
}

}  // namespace nxr::spectral
