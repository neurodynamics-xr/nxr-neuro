#include "nxr/geometry/intrinsic_surface.h"
#include "nxr/geometry/mesh.h"
#include "nxr/geometry/frames.h"
#include "nxr/geometry/geodesics.h"
#include "nxr/geometry/direction_fields.h"
#include "nxr/geometry/transport.h"

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/vertex_position_geometry.h"
#include "nxr/geometry/heat_distance.h"

#include <iostream>

namespace nxr::geometry {

using namespace geometrycentral;
using namespace geometrycentral::surface;

// ── The heat method: nxr::geometry::heat_distance (L-ME13) on the surface's operator mesh, or the input mesh as it is ──

Eigen::MatrixXd heat(const SurfaceArrays& surface, const std::vector<std::vector<int>>& sourceSets, double tCoef, HeatMesh mesh) {
    // Neumann: the heat method's zero-flux condition (a closed surface has no boundary; on an open one, the condition this function has always used)
    heat_distance::Solver solver(heat_distance::fromSurface(surface, mesh == HeatMesh::Input), tCoef, heat_distance::Boundary::neumann, heat_distance::Mass::lumped);
    std::vector<std::vector<std::int32_t>> sets;
    sets.reserve(sourceSets.size());
    for (const auto& set : sourceSets) {
        for (int idx : set)
            if (idx < 0 || idx >= surface.nV()) throw Error(ErrorCode::InvalidInput, "heat: a source vertex is out of range");
        sets.emplace_back(set.begin(), set.end());
    }
    return solver.distances(sets);
}

Eigen::VectorXd heat(const SurfaceArrays& surface, const std::vector<int>& sourceVertices, double tCoef, HeatMesh mesh) {
    return heat(surface, std::vector<std::vector<int>>{sourceVertices}, tCoef, mesh).col(0);
}

}  // namespace nxr::geometry
