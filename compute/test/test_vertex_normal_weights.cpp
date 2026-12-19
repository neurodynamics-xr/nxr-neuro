// THE ONE VERTEX-NORMALS FUNCTION (nxr/geometry/frames.h, `vertexNormals` with a weight): corner angle, area, and Brainstorm's unit faces. Synthetic only.
//   an icosahedron, whose five faces at every vertex are congruent: the corner-angle and area weights give the same direction, Brainstorm's the same with the opposite sign;
//   the lumped areas sum to the surface's area
//   a fan of triangles around one vertex, one of them stretched: the corner-angle and area normals differ there
//   a vertex in no face: a zero normal and a zero area
#include <cmath>
#include <vector>

#include "mesh_helpers.h"
#include "nxr/geometry/frames.h"

using nxr::geometry::VertexNormalWeight;

int main() {
  std::vector<double> V;
  std::vector<int32_t> F;
  icosphere(0, V, F);
  const int nV = static_cast<int>(V.size() / 3), nF = static_cast<int>(F.size() / 3);
  std::vector<double> areas;
  const auto corner = nxr::geometry::vertexNormals(V.data(), nV, F.data(), nF);
  const auto by_area = nxr::geometry::vertexNormals(V.data(), nV, F.data(), nF, VertexNormalWeight::area, &areas);
  const auto brainstorm = nxr::geometry::vertexNormals(V.data(), nV, F.data(), nF, VertexNormalWeight::brainstorm);
  EXPECT((corner - by_area).cwiseAbs().maxCoeff() < 1e-12, "on a regular icosahedron the corner-angle and area normals agree");
  EXPECT((corner + brainstorm).cwiseAbs().maxCoeff() < 1e-12, "Brainstorm's are the same directions with the opposite sign");
  double radial = 0;
  for (int i = 0; i < nV; ++i) radial = std::max(radial, (corner.row(i) - Eigen::Vector3d(V[3 * i], V[3 * i + 1], V[3 * i + 2]).normalized().transpose()).cwiseAbs().maxCoeff());
  EXPECT(radial < 1e-12, "and are the radial unit vectors");
  double total = 0;
  for (const double a : areas) total += a;
  double expected = 0;
  for (int f = 0; f < nF; ++f) {
    Eigen::Vector3d p[3];
    for (int k = 0; k < 3; ++k) p[k] = Eigen::Vector3d(V[3 * F[3 * f + k]], V[3 * F[3 * f + k] + 1], V[3 * F[3 * f + k] + 2]);
    expected += 0.5 * (p[1] - p[0]).cross(p[2] - p[0]).norm();
  }
  EXPECT(areas.size() == static_cast<std::size_t>(nV) && std::abs(total - expected) < 1e-12, "the lumped areas sum to the surface's area");

  // a fan of three triangles around vertex 0, one stretched: the weights split there
  const std::vector<double> P = {0, 0, 0, 1, 0, 0.2, 0, 1, 0.3, -1, 0, 0.1, 0, -4, 0.5, 9, 9, 9};   // vertex 5 is in no face
  const std::vector<int32_t> T = {0, 1, 2, 0, 2, 3, 0, 3, 4};
  std::vector<double> fan_areas;
  const auto fan_corner = nxr::geometry::vertexNormals(P.data(), 6, T.data(), 3);
  const auto fan_area = nxr::geometry::vertexNormals(P.data(), 6, T.data(), 3, VertexNormalWeight::area, &fan_areas);
  EXPECT((fan_corner.row(0) - fan_area.row(0)).norm() > 1e-4, "on a stretched fan the corner-angle and area normals differ at the shared vertex");
  EXPECT(std::abs(fan_corner.row(0).norm() - 1) < 1e-12 && std::abs(fan_area.row(0).norm() - 1) < 1e-12, "both are unit vectors");
  EXPECT(fan_corner.row(5).norm() == 0 && fan_area.row(5).norm() == 0 && fan_areas[5] == 0, "a vertex in no face has a zero normal and a zero area");
  return g_failures ? 1 : 0;
}
