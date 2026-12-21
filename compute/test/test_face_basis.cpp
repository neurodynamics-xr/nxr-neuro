// nxr::geometry::faceOrthonormalBasis and faceTransportAngle on a tetrahedron (a closed surface, every halfedge interior): each face's {e1, e2, n} is right-handed and
// orthonormal, e1 runs along the face's first halfedge; the transport angle across a halfedge is minus the angle across its twin (an angle: modulo a turn). Synthetic only.
#include <cmath>
#include <iostream>

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "nxr/geometry/face_basis.h"
#include "nxr/geometry/intrinsic_surface.h"

static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::cerr << "FAIL line " << __LINE__ << ": " #x "\n"; ++failures; } } while (0)

int main() {
  const double P[12] = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1};
  const int32_t F[12] = {0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3};   // outward, counter-clockwise from outside
  nxr::geometry::IntrinsicSurface surface(P, 4, F, 4);
  auto& geom = surface.embedded();
  namespace gcs = geometrycentral::surface;
  for (gcs::Face f : surface.inputMesh().faces()) {
    const auto [e1, e2] = nxr::geometry::faceOrthonormalBasis(geom, f);
    const geometrycentral::Vector3 n = geom.faceNormals[f];
    CHECK(std::abs(geometrycentral::norm(e1) - 1) < 1e-14 && std::abs(geometrycentral::norm(e2) - 1) < 1e-14);
    CHECK(std::abs(geometrycentral::dot(e1, e2)) < 1e-14 && std::abs(geometrycentral::dot(e1, n)) < 1e-14);
    CHECK(geometrycentral::norm(geometrycentral::cross(e1, e2) - n) < 1e-14);                     // right-handed: e1 x e2 = n
    const geometrycentral::Vector3 along = geom.inputVertexPositions[f.halfedge().tipVertex()] - geom.inputVertexPositions[f.halfedge().tailVertex()];
    CHECK(geometrycentral::norm(geometrycentral::unit(along) - e1) < 1e-14);                      // e1 along the first halfedge
  }
  for (gcs::Halfedge h : surface.inputMesh().halfedges())
    CHECK(std::abs(std::remainder(nxr::geometry::faceTransportAngle(geom, h) + nxr::geometry::faceTransportAngle(geom, h.twin()), 2 * M_PI)) < 1e-13);   // an angle: modulo a turn
  if (failures) return 1;
  std::cout << "face basis: ok\n";
  return 0;
}
