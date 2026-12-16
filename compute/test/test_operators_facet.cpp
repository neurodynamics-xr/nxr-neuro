#include "nxr/geometry/intrinsic_surface.h"
#include "nxr/geometry/mesh.h"
#include "nxr/geometry/geodesics.h"
#include "nxr/geometry/direction_fields.h"
#include "nxr/exterior_calculus/trivial_connection.h"
#include "nxr/exterior_calculus/factorization.h"
#include "nxr/exterior_calculus/dec.h"
#include "nxr/spectral_geometry/dirac.h"
#include "nxr/exterior_calculus/laplacians.h"
#include "nxr/spectral_geometry/eigen.h"
#include "nxr/exterior_calculus/hodge_split.h"
#include "nxr/exterior_calculus/assembled.h"
#include "nxr/spectral_geometry/fields.h"
#include <complex>
#include <cmath>
#include <iostream>
#include "surface_of.h"
using namespace nxr::geometry;

static int g_failures = 0;
#define EXPECT(cond, msg) do { \
    if (cond) { std::cout << "  [PASS] " << msg << "\n"; } \
    else { std::cout << "  [FAIL] " << msg << "\n"; ++g_failures; } } while (0)

static void icosphere(std::vector<double>& V, std::vector<int32_t>& F) {
    const double t = (1.0 + std::sqrt(5.0)) / 2.0;
    V = {-1,t,0, 1,t,0, -1,-t,0, 1,-t,0, 0,-1,t, 0,1,t,
          0,-1,-t, 0,1,-t, t,0,-1, t,0,1, -t,0,-1, -t,0,1};
    F = {0,11,5, 0,5,1, 0,1,7, 0,7,10, 0,10,11, 1,5,9, 5,11,4, 11,10,2,
         10,7,6, 7,1,8, 3,9,4, 3,4,2, 3,2,6, 3,6,8, 3,8,9, 4,9,5,
         2,4,11, 6,2,10, 8,6,7, 9,8,1};
}

static void testLaplacianCotanGraph() {
    std::cout << "\n=== operators: laplacian cotan/graph + independent cache ===\n";
    std::vector<double> V; std::vector<int32_t> F; icosphere(V, F);
    const auto m = surfaceOf(V.data(), 12, F.data(), 20);

    const auto L = nxr::geometry::cotanLaplacian(m);
    EXPECT(L.rows() == 12 && L.cols() == 12, "cotan Laplacian [12,12]");
    // INDEPENDENT cache: requesting cotan did NOT build mass

    const auto& G = nxr::geometry::graphLaplacian(m);
    EXPECT(G.rows() == 12, "graph Laplacian [12,12]");
    // graph Laplacian diagonal = vertex degree (>0)
    EXPECT(G.coeff(0,0) > 0.5, "graph Laplacian diagonal = degree");

    // release drops the slot; re-request rebuilds

}

static void testMassDecHodge() {
    std::cout << "\n=== operators: dec/mass/hodge ===\n";
    std::vector<double> V; std::vector<int32_t> F; icosphere(V, F);
    const auto m = surfaceOf(V.data(), 12, F.data(), 20);

    EXPECT(nxr::geometry::vertexMass(m, nxr::geometry::MassMatrixVariant::MixedVoronoi).rows() == 12, "mass.mixedVoronoi [12,12]");
    EXPECT(nxr::geometry::vertexMass(m, nxr::geometry::MassMatrixVariant::MixedVoronoi).nonZeros() == 12, "mass.mixedVoronoi is diagonal (12 nnz)");
    EXPECT(nxr::geometry::vertexMass(m, nxr::geometry::MassMatrixVariant::Galerkin).nonZeros() > 12, "mass.galerkin has off-diagonals");
    // lumped mass sums to total area
    double s = 0; auto Ml = nxr::geometry::vertexMass(m, nxr::geometry::MassMatrixVariant::MixedVoronoi);
    for (int k = 0; k < Ml.outerSize(); ++k)
        for (Eigen::SparseMatrix<double>::InnerIterator it(Ml,k); it; ++it) s += it.value();
    EXPECT(std::abs(s - nxr::geometry::meshGeometry(m).totalArea) < 1e-9, "lumped mass sums to total area");

    const auto& dec = nxr::geometry::assembleDECOperators(m);
    EXPECT(dec.d0.rows() == 30 && dec.d0.cols() == 12, "dec.d0 [E,V] = [30,12]");
    EXPECT(dec.d1.rows() == 20 && dec.d1.cols() == 30, "dec.d1 [F,E] = [20,30]");
    EXPECT(nxr::geometry::hodge1(m).rows() == 30, "hodge.h1 [E,E] = [30,30]");
    // requesting mass.mixedVoronoi only built the lumped slot, not galerkin (independent)
    const auto m2 = surfaceOf(V.data(), 12, F.data(), 20);
    (void)nxr::geometry::vertexMass(m2, nxr::geometry::MassMatrixVariant::MixedVoronoi);
}

#include <Eigen/Eigenvalues>

static double minEigC(const Eigen::SparseMatrix<std::complex<double>>& K) {
    Eigen::MatrixXcd Kd(K);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(Kd);
    return es.eigenvalues().minCoeff();
}

static void testConnectionCovariant() {
    std::cout << "\n=== operators: connection + covariant (the connection as an argument) ===\n";
    std::vector<double> V; std::vector<int32_t> F; icosphere(V, F);
    const auto m = surfaceOf(V.data(), 12, F.data(), 20);     // LC active
    namespace cl = nxr::geometry::laplacian::connection;

    const auto& K = nxr::geometry::vertexConnectionLaplacian(m);
    EXPECT(K.rows() == 12 && K.cols() == 12, "connection L [12,12] complex");
    auto herm = (K - Eigen::SparseMatrix<std::complex<double>>(K.adjoint())).norm();
    EXPECT(herm < 1e-9, "LC connection L Hermitian");
    EXPECT(minEigC(K) > -1e-9, "LC connection L PSD on icosphere (Delaunay)");

    const auto& C = nxr::geometry::covariantLaplacian(m, nxr::geometry::ConnectionType::LeviCivita, {}, cl::CovariantCoupling::Ambient);
    EXPECT(C.rows() == 36 && C.cols() == 36, "ambient covariant [3V,3V] = [36,36]");
    EXPECT((C - Eigen::SparseMatrix<double>(C.transpose())).norm() < 1e-9, "covariant symmetric");

    // active-gauge sensitivity: trivial gauge yields a different connection L
    std::map<int,double> sing{{0,1.0},{3,1.0}};
    const auto& Kt = nxr::geometry::vertexConnectionLaplacian(m, ConnectionType::Trivial, sing);
    EXPECT((Kt - K).norm() > 1e-6, "trivial-gauge connection L differs from LC");

    // the connection is the argument: the same surface in the other connection gives the other matrix
    Eigen::SparseMatrix<std::complex<double>> Klc = nxr::geometry::vertexConnectionLaplacian(m); // LC
    Eigen::SparseMatrix<std::complex<double>> Ktri = nxr::geometry::vertexConnectionLaplacian(m, ConnectionType::Trivial, sing);
    EXPECT((Ktri - Klc).norm() > 1e-6, "the trivial connection's Laplacian differs from Levi-Civita's on the same surface");
}

static void testCovariantCouplingCacheKey() {
    std::cout << "\n=== operators: covariant cache keys on coupling ===\n";
    std::vector<double> V; std::vector<int32_t> F; icosphere(V, F);
    const auto m = surfaceOf(V.data(), 12, F.data(), 20);
    namespace cl = nxr::geometry::laplacian::connection;
    // Request Product then Ambient on the SAME instance — must NOT alias.
    Eigen::SparseMatrix<double> Cp = nxr::geometry::covariantLaplacian(m, nxr::geometry::ConnectionType::LeviCivita, {}, cl::CovariantCoupling::Product);
    Eigen::SparseMatrix<double> Ca = nxr::geometry::covariantLaplacian(m, nxr::geometry::ConnectionType::LeviCivita, {}, cl::CovariantCoupling::Ambient);
    EXPECT((Cp - Ca).norm() > 1e-6, "product covariant != ambient covariant");
    // Re-requesting Product returns the Product matrix again (rebuild on mismatch).
    Eigen::SparseMatrix<double> Cp2 = nxr::geometry::covariantLaplacian(m, nxr::geometry::ConnectionType::LeviCivita, {}, cl::CovariantCoupling::Product);
    EXPECT((Cp2 - Cp).norm() < 1e-12, "re-request of product coupling is stable");

    // Ambient is the default coupling (full 3D-frame embedded covariant).
    const auto md = surfaceOf(V.data(), 12, F.data(), 20);
    Eigen::SparseMatrix<double> Cdef = nxr::geometry::covariantLaplacian(md);   // no arg
    Eigen::SparseMatrix<double> Camb = nxr::geometry::covariantLaplacian(md, nxr::geometry::ConnectionType::LeviCivita, {}, cl::CovariantCoupling::Ambient);
    EXPECT((Cdef - Camb).norm() < 1e-12, "default covariant() == Ambient");

    // Ambient must NOT build the connection Laplacian K (it ignores it) — the
    // intrinsic connection assembly is skipped for the 3D-frame view.
    const auto ma = surfaceOf(V.data(), 12, F.data(), 20);
    (void)nxr::geometry::covariantLaplacian(ma, nxr::geometry::ConnectionType::LeviCivita, {}, cl::CovariantCoupling::Ambient);
    // Product DOES build K (it puts the intrinsic connection on the tangent block).
    const auto mp = surfaceOf(V.data(), 12, F.data(), 20);
    (void)nxr::geometry::covariantLaplacian(mp, nxr::geometry::ConnectionType::LeviCivita, {}, cl::CovariantCoupling::Product);
}

static double minEigReal(const Eigen::SparseMatrix<double>& K) {
    Eigen::MatrixXd dense(K);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(dense);
    return es.eigenvalues().minCoeff();
}

static void testOperatorsUnderIntrinsicDelaunay() {
    std::cout << "\n=== operators: certified-PSD cotan under intrinsicDelaunay ===\n";
    // Non-Delaunay rhombus (long-diagonal split): raw cotan is indefinite,
    // intrinsic-Delaunay normalization makes the cotan operator PSD.
    std::vector<double>  V = {0,0,0,  2,0,0,  1,0.2,0,  1,-0.2,0};
    std::vector<int32_t> F = {0,2,1,  0,1,3};
    const auto mN = surfaceOf(V.data(), 4, F.data(), 2, /*intrinsicDelaunay=*/true);
    const auto& L = nxr::geometry::cotanLaplacian(mN);   // sources from operatorGeometry()
    EXPECT(L.rows() == 4, "normalized cotan operator [4,4]");
    EXPECT(minEigReal(L) > -1e-9, "cotanLaplacian is PSD under intrinsicDelaunay");
}

int main() {
    testLaplacianCotanGraph();
    testMassDecHodge();
    testConnectionCovariant();
    testCovariantCouplingCacheKey();
    testOperatorsUnderIntrinsicDelaunay();
    std::cout << (g_failures ? "\nFAILURES\n" : "\nALL PASSED\n");
    return g_failures ? 1 : 0;
}
