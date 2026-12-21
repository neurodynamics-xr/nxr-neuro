// Named-operator eigensolve: eigenProblemFor / operatorEigensolve + ℍ-multiplet
// reconstruction + dense verification path.
#include "nxr/geometry/curvature.h"
#include "nxr/geometry/frames.h"
#include "nxr/geometry/geodesics.h"
#include "nxr/geometry/direction_fields.h"
#include "nxr/exterior_calculus/trivial_connection.h"
#include "nxr/geometry/transport.h"
#include "nxr/spectral_geometry/dirac.h"
#include "nxr/exterior_calculus/hodge_split.h"
#include "nxr/exterior_calculus/surface_calculus.h"
#include "nxr/geometry/intrinsic_surface.h"
#include "nxr/geometry/mesh.h"
#include "nxr/exterior_calculus/factorization.h"
#include "nxr/exterior_calculus/dec.h"
#include "nxr/exterior_calculus/laplacians.h"
#include "nxr/spectral_geometry/eigen.h"
#include "nxr/exterior_calculus/assembled.h"
#include "nxr/spectral_geometry/fields.h"
#include "nxr/geometry/parametrization.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/vertex_position_geometry.h"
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

// kron(M, I_b) built independently — the oracle for blockKron.
static Eigen::SparseMatrix<double> kronOracle(const Eigen::SparseMatrix<double>& M, int b) {
    std::vector<Eigen::Triplet<double>> T;
    for (int o = 0; o < M.outerSize(); ++o)
        for (Eigen::SparseMatrix<double>::InnerIterator it(M, o); it; ++it)
            for (int c = 0; c < b; ++c)
                T.emplace_back(b*(int)it.row()+c, b*(int)it.col()+c, it.value());
    Eigen::SparseMatrix<double> K(M.rows()*b, M.cols()*b);
    K.setFromTriplets(T.begin(), T.end());
    return K;
}

static void testBlockKronAndProblem() {
    std::cout << "\n=== eigenProblemFor: assembly ===\n";
    std::vector<double> V; std::vector<int32_t> F; icosphere(V, F);
    const auto m = surfaceOf(V.data(), 12, F.data(), 20);
    const int N = m.nV(), Fn = m.nF();

    // blockKron == kron(M, I_b).
    Eigen::SparseMatrix<double> Mg = nxr::geometry::vertexMass(m, nxr::geometry::MassMatrixVariant::Galerkin);
    EXPECT((nxr::geometry::blockKron(Mg, 4) - kronOracle(Mg, 4)).norm() < 1e-12,
           "blockKron(M,4) == kron(M, I4)");

    // dirac problem: K = dirac(τ), M = M_mixedVoronoi ⊗ I4 (the default mass), block 4.
    Eigen::SparseMatrix<double> Mv = nxr::geometry::vertexMass(m, nxr::geometry::MassMatrixVariant::MixedVoronoi);
    nxr::geometry::EigenProblem p = nxr::geometry::eigenProblemFor(m, {nxr::geometry::EigenOperator::Dirac, 0.5});
    EXPECT(p.blockSize == 4 && p.K.rows() == 4*N && p.M.rows() == 4*N, "dirac problem is [4V×4V], block 4");
    EXPECT((p.K - nxr::geometry::diracFamily(m, 0.5)).norm() < 1e-12, "dirac K == operators().dirac(τ)");
    EXPECT((p.M - kronOracle(Mv, 4)).norm() < 1e-12, "dirac M == M_mixedVoronoi ⊗ I4");

    nxr::geometry::EigenProblem pf = nxr::geometry::eigenProblemFor(m, {nxr::geometry::EigenOperator::DiracFace, 1.0});
    EXPECT(pf.blockSize == 4 && pf.K.rows() == 4*Fn, "diracFace problem is [4F×4F], block 4");

    nxr::geometry::EigenProblem pc = nxr::geometry::eigenProblemFor(m, {nxr::geometry::EigenOperator::LaplacianCotan});
    EXPECT(pc.blockSize == 1 && pc.K.rows() == N, "cotan problem is [V×V], block 1");
}

static void testCotanMatchesDirect() {
    std::cout << "\n=== operatorEigensolve(cotan): the shift ladder vs the dense solve (and the old fixed σ = -1e-8) ===\n";
    std::vector<double> V; std::vector<int32_t> F; icosphere(V, F);
    const auto m = surfaceOf(V.data(), 12, F.data(), 20);

    /* THE DEFAULT (no σ) is the scale-aware shift ladder; the truth is the dense generalized solve */
    nxr::geometry::EigenResult a = nxr::geometry::operatorEigensolve(m, {nxr::geometry::EigenOperator::LaplacianCotan}, 6);
    nxr::geometry::EigenResult d = nxr::geometry::operatorEigensolve(m, {nxr::geometry::EigenOperator::LaplacianCotan}, 6,
                                                nxr::geometry::kShiftLadder, true, false, /*dense=*/true);
    nxr::geometry::EigenResult f = nxr::geometry::eigensolve(nxr::geometry::cotanLaplacian(m),
                                        nxr::geometry::vertexMass(m, nxr::geometry::MassMatrixVariant::MixedVoronoi), 6, -1e-8, true);
    const double eLadder = (a.eigenvalues - d.eigenvalues).cwiseAbs().maxCoeff();
    const double eFixed  = (f.eigenvalues - d.eigenvalues).cwiseAbs().maxCoeff();
    std::cout << "  max |λ − λ_dense|: ladder " << eLadder << " · fixed σ=-1e-8 " << eFixed << "\n";
    EXPECT(eLadder < 1e-9, "named-operator cotan eigenvalues (the shift ladder) match the dense solve");
    /* an explicit σ is still honoured as a fixed shift: the result is the direct shift-invert's, whatever it gives */
    nxr::geometry::EigenResult g = nxr::geometry::operatorEigensolve(m, {nxr::geometry::EigenOperator::LaplacianCotan}, 6, -1e-8);
    EXPECT((g.eigenvalues - f.eigenvalues).cwiseAbs().maxCoeff() < 1e-12, "an explicit sigma is still a fixed shift");
}

// Largest deviation of any 4-consecutive eigenvalue group from constant.
static double maxMultipletSpread(const Eigen::VectorXd& ev) {
    double worst = 0;
    for (int g = 0; 4*g + 3 < ev.size(); ++g) {
        double lo = ev.segment(4*g, 4).minCoeff(), hi = ev.segment(4*g, 4).maxCoeff();
        worst = std::max(worst, (hi - lo) / (1.0 + std::abs(hi)));
    }
    return worst;
}

static void testDiracMultipletsAndDense() {
    std::cout << "\n=== operatorEigensolve(dirac): ℍ-reconstruction vs dense ===\n";
    std::vector<double> V; std::vector<int32_t> F; icosphere(V, F);
    const auto m = surfaceOf(V.data(), 12, F.data(), 20);

    nxr::geometry::EigenProblem p = nxr::geometry::eigenProblemFor(m, {nxr::geometry::EigenOperator::Dirac, 0.5});

    // Reconstructed multiplets: M-orthonormal, exactly 4-fold, ascending.
    nxr::geometry::EigenResult rec = nxr::geometry::operatorEigensolve(
        m, {nxr::geometry::EigenOperator::Dirac, 0.5}, 8,
        -1e-8, /*normalize=*/true, /*reconstructMultiplets=*/true);
    EXPECT(rec.k % 4 == 0 && rec.k >= 8, "reconstructed count is a multiple of 4 (>=8)");
    Eigen::MatrixXd gram = rec.eigenvectors.transpose() * (p.M * rec.eigenvectors);
    EXPECT((gram - Eigen::MatrixXd::Identity(gram.rows(), gram.cols())).cwiseAbs().maxCoeff() < 1e-8,
           "ΦᵀMΦ ≈ I (M-orthonormal reconstructed basis)");
    EXPECT(maxMultipletSpread(rec.eigenvalues) < 1e-9, "reconstructed eigenvalues are exact 4-fold multiplets");

    // Dense exact solve agrees with the reconstructed spectrum on the lowest 8.
    nxr::geometry::EigenResult dns = nxr::geometry::operatorEigensolve(
        m, {nxr::geometry::EigenOperator::Dirac, 0.5}, 8,
        -1e-8, /*normalize=*/true, /*reconstructMultiplets=*/false, /*dense=*/true);
    EXPECT(dns.eigenvalues.size() == 8, "dense returns the lowest 8");
    double maxDiff = (rec.eigenvalues.head(8) - dns.eigenvalues.head(8)).cwiseAbs().maxCoeff();
    EXPECT(maxDiff < 1e-6, "reconstructed eigenvalues match the dense generalized solve");

    // The constant mode is a 4-fold zero.
    EXPECT(std::abs(dns.eigenvalues(0)) < 1e-8 && std::abs(dns.eigenvalues(3)) < 1e-8,
           "dirac(τ) has a 4-fold zero (constant mode)");
}

static void testDiracFaceEigensolve() {
    std::cout << "\n=== operatorEigensolve(diracFace) ===\n";
    std::vector<double> V; std::vector<int32_t> F; icosphere(V, F);
    const auto m = surfaceOf(V.data(), 12, F.data(), 20);

    nxr::geometry::EigenResult rec = nxr::geometry::operatorEigensolve(
        m, {nxr::geometry::EigenOperator::DiracFace, 0.5}, 8,
        -1e-8, true, /*reconstructMultiplets=*/true);
    EXPECT(rec.k % 4 == 0, "diracFace reconstructed count divisible by 4");
    EXPECT(maxMultipletSpread(rec.eigenvalues) < 1e-9, "diracFace exact 4-fold multiplets");

    nxr::geometry::EigenResult dns = nxr::geometry::operatorEigensolve(
        m, {nxr::geometry::EigenOperator::DiracFace, 0.5}, 8, -1e-8, true, false, /*dense=*/true);
    EXPECT((rec.eigenvalues.head(8) - dns.eigenvalues.head(8)).cwiseAbs().maxCoeff() < 1e-6,
           "diracFace reconstructed == dense (lowest 8)");
}

int main() {
    testBlockKronAndProblem();
    testCotanMatchesDirect();
    testDiracMultipletsAndDense();
    testDiracFaceEigensolve();
    std::cout << (g_failures ? "\nFAILURES\n" : "\nALL PASSED\n");
    return g_failures ? 1 : 0;
}
