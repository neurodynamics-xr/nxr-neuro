#pragma once
// nxr::geometry::faceOrthonormalBasis — THE ORTHONORMAL BASIS OF A FACE'S TANGENT PLANE, written once: e1 the unit vector along the face's first halfedge, e2 = n × e1
// (n the face normal), so {e1, e2, n} is right-handed; and faceTransportAngle, Crane's parallel transport angle across a halfedge between the bases of its two faces,
// αⱼ = αᵢ − θᵢⱼ + θⱼᵢ (θ the angle of the halfedge's vector in each face's basis; 0 across a boundary). The direction fields, the trivial connection, the gauge
// rotations, the streamlines and the per-face frames all read these two, so their frames agree to the last digit. Header only; geometry-central's types.
#include <array>
#include <cmath>

#include "geometrycentral/surface/vertex_position_geometry.h"

namespace nxr::geometry {

inline std::array<geometrycentral::Vector3, 2> faceOrthonormalBasis(geometrycentral::surface::VertexPositionGeometry& geom, geometrycentral::surface::Face f) {
    using namespace geometrycentral;
    geom.requireFaceNormals();
    surface::Halfedge h = f.halfedge();
    Vector3 e0 = geom.inputVertexPositions[h.tipVertex()] - geom.inputVertexPositions[h.tailVertex()];
    e0 = e0.normalize();
    const Vector3 n = geom.faceNormals[f];
    const Vector3 e1 = cross(n, e0).normalize();
    return {e0, e1};
}

inline double faceTransportAngle(geometrycentral::surface::VertexPositionGeometry& geom, geometrycentral::surface::Halfedge h) {
    using namespace geometrycentral;
    if (!h.isInterior() || !h.twin().isInterior()) return 0.0;
    const Vector3 u = geom.inputVertexPositions[h.tipVertex()] - geom.inputVertexPositions[h.tailVertex()];
    const auto [e1, e2] = faceOrthonormalBasis(geom, h.face());
    const double thetaIJ = std::atan2(dot(u, e2), dot(u, e1));
    const auto [f1, f2] = faceOrthonormalBasis(geom, h.twin().face());
    const double thetaJI = std::atan2(dot(u, f2), dot(u, f1));
    return -thetaIJ + thetaJI;
}

}  // namespace nxr::geometry
