#include "nxr/geometry/intrinsic_surface.h"
#include "nxr/geometry/mesh.h"
#include "nxr/geometry/geodesics.h"
#include "nxr/geometry/direction_fields.h"
#include "nxr/geometry/transport.h"
#include "nxr/geometry/parametrization.h"
#include "nxr/spectral/surface/surface_calculus.h"

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/vertex_position_geometry.h"
#include "geometrycentral/surface/flip_geodesics.h"
#include "geometrycentral/surface/exact_geodesics.h"
#include "geometrycentral/surface/trace_geodesic.h"

#include <Eigen/Dense>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace nxr::geometry::query {

using namespace geometrycentral;
using namespace geometrycentral::surface;

// Each point of a path on the input mesh as a row of `out`: its position and its place (a vertex: one weight of 1; an edge crossing: (1 - t, t); a face
// point: its barycentrics in the face's halfedge order).
static void placeOnMesh(const std::vector<SurfacePoint>& path, VertexPositionGeometry& geom, GeodesicPath& out) {
    const int n = static_cast<int>(path.size());
    out.positions.resize(n, 3);
    out.vertices.resize(n, 3);
    out.weights.setZero(n, 3);
    for (int i = 0; i < n; i++) {
        const SurfacePoint& sp = path[i];
        Vector3 p = sp.interpolate(geom.inputVertexPositions);
        out.positions(i, 0) = p.x; out.positions(i, 1) = p.y; out.positions(i, 2) = p.z;
        switch (sp.type) {
            case SurfacePointType::Vertex: {
                int v = static_cast<int>(sp.vertex.getIndex());
                out.vertices.row(i) << v, v, v;
                out.weights(i, 0) = 1.0;
                break;
            }
            case SurfacePointType::Edge: {
                int a = static_cast<int>(sp.edge.halfedge().tailVertex().getIndex());
                int b = static_cast<int>(sp.edge.halfedge().tipVertex().getIndex());
                out.vertices.row(i) << a, b, a;
                out.weights(i, 0) = 1.0 - sp.tEdge;
                out.weights(i, 1) = sp.tEdge;
                break;
            }
            case SurfacePointType::Face: {
                Halfedge he = sp.face.halfedge();
                // faceCoords follow the face's halfedge order
                int a = static_cast<int>(he.vertex().getIndex());
                int b = static_cast<int>(he.next().vertex().getIndex());
                int c = static_cast<int>(he.next().next().vertex().getIndex());
                out.vertices.row(i) << a, b, c;
                out.weights(i, 0) = sp.faceCoords.x;
                out.weights(i, 1) = sp.faceCoords.y;
                out.weights(i, 2) = sp.faceCoords.z;
                break;
            }
        }
    }
}

// Geodesic path via the flip-out algorithm (Sharp & Crane 2020).
//
// 1. Initialize a coarse path from vStart to vEnd via Dijkstra
//    over mesh edges (gives a sequence of halfedges).
// 2. iterativeShorten() flips edges around each interior vertex
//    of the path until every wedge is locally straight (locally
//    a geodesic).
// 3. getPathPolyline3D() expands the intrinsic edge sequence into
//    a 3D polyline lying on the original mesh.
GeodesicPath tracePathSurface(const SurfaceArrays& surface, int vStart, int vEnd) {
    geometry::IntrinsicSurface gs(surface);
    auto& mesh = gs.inputMesh();
    auto& geom = gs.embedded();

    int nV = surface.nV();
    if (vStart < 0 || vStart >= nV || vEnd < 0 || vEnd >= nV) {
        throw Error(ErrorCode::InvalidInput,
            "tracePath: vertex index out of range (nV=" + std::to_string(nV) + ")");
    }

    GeodesicPath out;
    if (vStart == vEnd) {
        // Degenerate: zero-length path is the single point itself.
        Vector3 p = geom.inputVertexPositions[mesh.vertex(vStart)];
        out.positions.resize(1, 3);
        out.positions << p.x, p.y, p.z;
        out.vertices.setConstant(1, 3, vStart);
        out.weights.setZero(1, 3);
        out.weights(0, 0) = 1.0;
        return out;
    }

    // FlipEdgeNetwork's SignpostIntrinsicTriangulation needs intrinsic
    // edge lengths + corner angles to operate. They're derivable from
    // VertexPositionGeometry but must be `required` before use.
    geom.requireEdgeLengths();
    geom.requireCornerAngles();

    auto network = FlipEdgeNetwork::constructFromDijkstraPath(
        mesh, geom,
        mesh.vertex(vStart),
        mesh.vertex(vEnd));

    if (!network) {
        throw Error(ErrorCode::InvalidInput,
            "tracePath: failed to initialize Dijkstra path",
            "vStart and vEnd may not be in the same connected component");
    }

    network->posGeom = &geom;
    network->iterativeShorten();

    // The intrinsic path traced back onto the INPUT mesh: each point a
    // vertex, an edge crossing or (rarely) a face point.
    auto polylines = network->getPathPolyline();
    if (polylines.empty() || polylines[0].empty()) {
        throw Error(ErrorCode::InternalError,
            "tracePath: flip-out produced an empty path");
    }
    placeOnMesh(polylines[0], geom, out);
    out.length = network->length();
    return out;
}

// A geodesic SHOT from a vertex along a tangent direction (geometry-central's traceGeodesic, "straightest" on the polyhedral surface). The start is the
// vertex as the corner of the face whose wedge holds the direction (the direction projected on that face's plane, written as a barycentric
// displacement), so no tangent-space convention is assumed beyond the face's own plane.
GeodesicPath traceGeodesic(const SurfaceArrays& surface, int vertex, const Eigen::Vector3d& direction, double length) {
    geometry::IntrinsicSurface gs(surface);
    auto& mesh = gs.inputMesh();
    auto& geom = gs.embedded();
    if (vertex < 0 || vertex >= surface.nV())
        throw Error(ErrorCode::InvalidInput, "traceGeodesic: vertex index out of range (nV=" + std::to_string(surface.nV()) + ")");
    if (!(length > 0) || !std::isfinite(length)) throw Error(ErrorCode::InvalidInput, "traceGeodesic: the length is a number above 0");
    if (!(direction.norm() > 0) || !direction.allFinite()) throw Error(ErrorCode::InvalidInput, "traceGeodesic: the direction is a nonzero vector");
    geom.requireVertexPositions();
    const Vertex v = mesh.vertex(vertex);
    auto at = [&](Vertex x) { const Vector3 p = geom.vertexPositions[x]; return Eigen::Vector3d(p.x, p.y, p.z); };
    // the face whose corner at v holds the direction: the displacement d = s (b - a) + t (c - a) with the largest min(s, t) / (|s| + |t|)
    Face best;
    bool found = false;
    Eigen::Vector3d bestDisplacement = Eigen::Vector3d::Zero();
    double bestScore = -std::numeric_limits<double>::infinity();
    for (Halfedge he : v.outgoingHalfedges()) {
        if (!he.isInterior()) continue;
        const Face f = he.face();
        Halfedge h0 = f.halfedge();
        int k = 0;
        while (h0.vertex() != v) { h0 = h0.next(); ++k; }
        const Eigen::Vector3d a = at(v), b = at(h0.next().vertex()), c = at(h0.next().next().vertex());
        Eigen::Matrix<double, 3, 2> E;
        E.col(0) = b - a;
        E.col(1) = c - a;
        const Eigen::Vector2d st = (E.transpose() * E).ldlt().solve(E.transpose() * direction);
        const double score = std::min(st[0], st[1]) / (std::abs(st[0]) + std::abs(st[1]) + 1e-300);
        if (score > bestScore) {
            bestScore = score;
            best = f;
            found = true;
            Eigen::Vector3d inCorners(-st[0] - st[1], st[0], st[1]);   // the corners in the order v, next, next-next
            // rotate into the face's halfedge order (corner k of the face is v)
            bestDisplacement.setZero();
            for (int j = 0; j < 3; ++j) bestDisplacement[(k + j) % 3] = inCorners[j];
        }
    }
    if (!found) throw Error(ErrorCode::InvalidInput, "traceGeodesic: vertex " + std::to_string(vertex) + " is in no face");
    // scaled so the displacement's length in the face's plane is `length`
    Halfedge h0 = best.halfedge();
    const Eigen::Vector3d p0 = at(h0.vertex()), p1 = at(h0.next().vertex()), p2 = at(h0.next().next().vertex());
    const double planar = (bestDisplacement[0] * p0 + bestDisplacement[1] * p1 + bestDisplacement[2] * p2).norm();
    if (!(planar > 0)) throw Error(ErrorCode::InvalidInput, "traceGeodesic: the direction is normal to the surface at vertex " + std::to_string(vertex));
    const Eigen::Vector3d step = bestDisplacement * (length / planar);
    Vector3 startBary{0, 0, 0};
    {
        int k = 0;
        for (Halfedge h = best.halfedge(); h.vertex() != v; h = h.next()) ++k;
        (k == 0 ? startBary.x : k == 1 ? startBary.y : startBary.z) = 1.0;
    }
    TraceOptions options;
    options.includePath = true;
    const TraceGeodesicResult r = geometrycentral::surface::traceGeodesic(geom, best, startBary, Vector3{step[0], step[1], step[2]}, options);
    GeodesicPath out;
    placeOnMesh(r.pathPoints, geom, out);
    out.length = r.length;
    out.hitBoundary = r.hitBoundary;
    return out;
}

Eigen::MatrixXd tracePath(const SurfaceArrays& surface, int vStart, int vEnd) {
    return tracePathSurface(surface, vStart, vEnd).positions;
}

// The exact polyhedral geodesic distance between two vertices: the
// length of the SHORTEST path over the faces (Mitchell-Mount-Papadimitriou,
// geometry-central's GeodesicAlgorithmExact, Kirsanov's implementation),
// propagated from vStart only until vEnd is covered. The flip-out path
// (tracePathSurface) is locally shortest, so its length is >= this.
double exactDistance(const SurfaceArrays& surface, int vStart, int vEnd) {
    geometry::IntrinsicSurface gs(surface);
    auto& mesh = gs.inputMesh();
    auto& geom = gs.embedded();
    int nV = surface.nV();
    if (vStart < 0 || vStart >= nV || vEnd < 0 || vEnd >= nV) {
        throw Error(ErrorCode::InvalidInput,
            "exactDistance: vertex index out of range (nV=" + std::to_string(nV) + ")");
    }
    if (vStart == vEnd) return 0.0;
    GeodesicAlgorithmExact mmp(mesh, geom);
    Vertex a = mesh.vertex(vStart), b = mesh.vertex(vEnd);
    mmp.propagate(a, GEODESIC_INF, std::vector<Vertex>{b});
    double d = mmp.getDistance(b);
    if (!std::isfinite(d) || d >= GEODESIC_INF) {
        throw Error(ErrorCode::InvalidInput,
            "exactDistance: vEnd is not reachable from vStart",
            "vStart and vEnd may not be in the same connected component");
    }
    return d;
}

// Exact distance and log map from a surface point to every vertex: one MMP
// propagation over the input mesh (as exactDistance), read out at all vertices.
ExactFromPoint exactFromPoint(const SurfaceArrays& surface, const ExactSource& source) {
    geometry::IntrinsicSurface gs(surface);
    auto& mesh = gs.inputMesh();
    auto& geom = gs.embedded();
    const int nV = surface.nV();
    const int nF = surface.nF();
    GeodesicAlgorithmExact mmp(mesh, geom);
    if (source.face < 0) {
        if (source.vertex < 0 || source.vertex >= nV) {
            throw Error(ErrorCode::InvalidInput,
                "exactFromPoint: vertex index out of range (nV=" + std::to_string(nV) + ")");
        }
        mmp.propagate(mesh.vertex(source.vertex));
    } else {
        const Eigen::Vector3d& b = source.bary;
        if (source.face >= nF) {
            throw Error(ErrorCode::InvalidInput,
                "exactFromPoint: face index out of range (nF=" + std::to_string(nF) + ")");
        }
        if (b.minCoeff() < 0.0 || std::abs(b.sum() - 1.0) > 1e-9) {
            throw Error(ErrorCode::InvalidInput,
                "exactFromPoint: barycentric coordinates must be non-negative and sum to 1");
        }
        mmp.propagate(SurfacePoint(mesh.face(source.face), Vector3{b[0], b[1], b[2]}));
    }
    ExactFromPoint out;
    out.distance.resize(nV);
    out.log.resize(nV, 2);
    for (int v = 0; v < nV; v++) {
        Vertex vv = mesh.vertex(v);
        out.distance[v] = mmp.getDistance(vv);
        Vector2 l = source.face < 0 ? mmp.getLog(vv) : mmp.getLog(SurfacePoint(vv));
        out.log(v, 0) = l.x;
        out.log(v, 1) = l.y;
    }
    return out;
}

} // namespace nxr::geometry::query