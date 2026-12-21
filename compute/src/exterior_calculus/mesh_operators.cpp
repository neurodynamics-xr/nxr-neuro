#include "nxr/geometry/intrinsic_surface.h"
#include "nxr/geometry/mesh.h"
#include "nxr/geometry/frames.h"
#include "nxr/exterior_calculus/dec.h"
#include "geometrycentral/surface/intrinsic_geometry_interface.h"

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <stdexcept>
#include <string>
#include <vector>
#include <iostream>

namespace nxr::geometry {

using namespace geometrycentral;
using namespace geometrycentral::surface;

// ── Mass-matrix variant dispatch ─────────────────────────────
//
//   MixedVoronoi — diagonal; the recorded mixed Voronoi mass of the mollified INPUT (default).
//   Galerkin     — sparse; the L² integrals of P1 hat functions on the operator mesh as it is.
//   Barycentric  — diagonal; A/3 per vertex on the operator mesh as it is (formerly "Lumped").
// All conserve total area and are symmetric. All are built from the intrinsic surface (nxr/geometry/intrinsic_surface.h).

static Eigen::SparseMatrix<double> diagonalMatrix(const std::vector<double>& d) {
    const int n = static_cast<int>(d.size());
    std::vector<Eigen::Triplet<double>> t;
    t.reserve(d.size());
    for (int i = 0; i < n; ++i) t.emplace_back(i, i, d[static_cast<size_t>(i)]);
    Eigen::SparseMatrix<double> M(n, n);
    M.setFromTriplets(t.begin(), t.end());
    M.makeCompressed();
    return M;
}

Eigen::SparseMatrix<double> vertexMass(const geometry::SurfaceArrays& surface, MassMatrixVariant variant) {
    geometry::IntrinsicSurface gs(surface);
    geometry::IntrinsicSurface& surf = gs;
    switch (variant) {
        case MassMatrixVariant::MixedVoronoi: return diagonalMatrix(surf.massDiagonal());
        case MassMatrixVariant::Barycentric:  return diagonalMatrix(surf.barycentricMass());
        case MassMatrixVariant::Galerkin:     return surf.galerkinMassMatrix();
    }
    throw Error(ErrorCode::InvalidInput, "vertexMass: unknown MassMatrixVariant");
}

// ── Operator Assembly ────────────────────────────────────────

ManifoldOperators assembleManifoldOperators(const geometry::SurfaceArrays& surface,
                                    MassMatrixVariant variant) {
    geometry::IntrinsicSurface gs(surface);
    auto& mesh = gs.inputMesh();

    int nV = surface.nV();
    int nE = static_cast<int>(gs.inputMesh().nEdges());
    int nF = surface.nF();

    Eigen::SparseMatrix<double> cotan = cotanLaplacian(surface);

    Eigen::SparseMatrix<double> mass = vertexMass(surface, variant);
    const double totalArea = (variant == MassMatrixVariant::Galerkin) ? mass.sum() : mass.diagonal().sum();

    // vertexDualAreas reports the per-vertex A/3 dual area regardless of the chosen mass variant — downstream consumers (curvature,
    // gradients, diffusion) want a per-vertex weight even when the L² inner product uses another M.
    const std::vector<double> bary = gs.barycentricMass();
    Eigen::VectorXd vertexDualAreas(nV);
    for (int i = 0; i < nV; ++i) vertexDualAreas(i) = bary[static_cast<size_t>(i)];

    // Vertex normals — extrinsic quantity; sourced from the embedded VertexPositionGeometry. V×3, stored row-major (VertexNormalsMatrix) so the
    // output buffer at the binding edge is a direct memcpy.
    VertexNormalsMatrix vertexNormals = nxr::geometry::vertexNormals(gs);

    const char* variantName =
        variant == MassMatrixVariant::MixedVoronoi ? "mixedVoronoi" :
        variant == MassMatrixVariant::Barycentric  ? "barycentric"  :
        variant == MassMatrixVariant::Galerkin     ? "galerkin"     : "?";
    std::cout << "[mesh_operators] Assembled: "
              << nV << " V, " << nE << " E, " << nF << " F "
              << "(total area = " << totalArea
              << ", mass = " << variantName
              << ", mass nnz = " << mass.nonZeros() << ")" << std::endl;

    return ManifoldOperators(
        cotan,
        std::move(mass),
        variant,
        std::move(vertexDualAreas),
        std::move(vertexNormals),
        totalArea
    );
}

MassMatrixVariant parseMassMatrixVariant(const std::string& name) {
    if (name == "mixedVoronoi") return MassMatrixVariant::MixedVoronoi;
    if (name == "galerkin")     return MassMatrixVariant::Galerkin;
    if (name == "barycentric")  return MassMatrixVariant::Barycentric;
    throw Error(ErrorCode::InvalidInput,
        "Unknown mass-matrix variant '" + name +
        "' — expected 'mixedVoronoi' (the default), 'galerkin' or 'barycentric' ('lumped' is retired).");
}

// ── DEC Operators ────────────────────────────────────────────

Eigen::SparseMatrix<double> cotanLaplacian(const geometry::SurfaceArrays& surface) {
    geometry::IntrinsicSurface gs(surface); return gs.cotanLaplacian(); }

// geometry-central's DEC of the intrinsic triangulation: d0, d1, ⋆1 (the cotan weights), ⋆2 (1/area) and ⋆0 = vertexDualAreas, which the
// geometry::IntrinsicSurface serves as the input's mixed-Voronoi mass. Edge e is `e.halfedge()` (tail → tip); the vertices are the input's.
DecMatrices decMatrices(const geometry::SurfaceArrays& surface) {
    geometry::IntrinsicSurface gs(surface);
    auto& g = gs.geometry();
    g.requireDECOperators();
    DecMatrices dm;
    dm.d0 = g.d0; dm.d1 = g.d1;
    dm.hodge0 = g.hodge0; dm.hodge1 = g.hodge1; dm.hodge2 = g.hodge2; dm.hodge1Inverse = g.hodge1Inverse;
    g.unrequireDECOperators();
    return dm;
}

DECOperators assembleDECOperators(const geometry::SurfaceArrays& surface) {
    const DecMatrices d = decMatrices(surface);
    return DECOperators(d.d0, d.d1, d.hodge0, d.hodge1, d.hodge2, d.hodge1Inverse);
}

Eigen::SparseMatrix<double> bendingOperator(const DECOperators& dec) {
    const Eigen::SparseMatrix<double> stiffness = dec.d0.transpose() * dec.hodge1 * dec.d0;
    Eigen::VectorXd massInverse(dec.hodge0.rows());
    for (Eigen::Index v = 0; v < dec.hodge0.rows(); ++v) {
        const double m = dec.hodge0.coeff(v, v);
        if (!(m > 0)) throw std::invalid_argument("the bending operator needs every vertex's dual area above 0; vertex " + std::to_string(v) + " has " + std::to_string(m));
        massInverse[v] = 1.0 / m;
    }
    return stiffness * massInverse.asDiagonal() * stiffness;
}

// The DEC of the INPUT mesh (geometry-central's, embedded): edges and faces are the input's.
DECOperators embeddedDEC(const geometry::SurfaceArrays& surface) {
    geometry::IntrinsicSurface gs(surface);
    auto& g = gs.embedded();
    g.requireDECOperators();
    return DECOperators(g.d0, g.d1, g.hodge0, g.hodge1, g.hodge2, g.hodge1Inverse);
}

Eigen::SparseMatrix<double> d0(const geometry::SurfaceArrays& surface)            { return decMatrices(surface).d0; }
Eigen::SparseMatrix<double> d1(const geometry::SurfaceArrays& surface)            { return decMatrices(surface).d1; }
Eigen::SparseMatrix<double> hodge0(const geometry::SurfaceArrays& surface)        { return decMatrices(surface).hodge0; }
Eigen::SparseMatrix<double> hodge1(const geometry::SurfaceArrays& surface)        { return decMatrices(surface).hodge1; }
Eigen::SparseMatrix<double> hodge2(const geometry::SurfaceArrays& surface)        { return decMatrices(surface).hodge2; }
Eigen::SparseMatrix<double> hodge1Inverse(const geometry::SurfaceArrays& surface) { return decMatrices(surface).hodge1Inverse; }
Eigen::VectorXd vertexDualAreas(const geometry::SurfaceArrays& surface) {
    geometry::IntrinsicSurface gs(surface);
    const std::vector<double> b = gs.barycentricMass();
    return Eigen::Map<const Eigen::VectorXd>(b.data(), static_cast<Eigen::Index>(b.size()));
}

} // namespace nxr::geometry
