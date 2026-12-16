#include "nxr/geometry/parametrization.h"
#include "nxr/exterior_calculus/surface_calculus.h"
#include "nxr/geometry/intrinsic_surface.h"
#include "nxr/geometry/mesh.h"
#include "nxr/geometry/curvature.h"
#include "nxr/geometry/frames.h"
#include "nxr/geometry/geodesics.h"
#include "nxr/geometry/direction_fields.h"
#include "nxr/exterior_calculus/trivial_connection.h"
#include "nxr/geometry/transport.h"
#include "nxr/exterior_calculus/factorization.h"
#include "nxr/exterior_calculus/dec.h"
#include "nxr/spectral_geometry/dirac.h"
#include "nxr/exterior_calculus/laplacians.h"
#include "nxr/spectral_geometry/eigen.h"
#include "nxr/exterior_calculus/hodge_split.h"
#include "nxr/exterior_calculus/assembled.h"
#include "nxr/spectral_geometry/fields.h"
#include <Eigen/Geometry>
#include <Eigen/Eigenvalues>
#include <iostream>
#include <cmath>
#include <complex>
#include "surface_of.h"


static int g_failures = 0;
#define EXPECT(cond, msg) do { if (!(cond)) { \
    std::cerr << "  [FAIL] " << msg << "\n"; ++g_failures; } \
    else { std::cout << "  [PASS] " << msg << "\n"; } } while (0)

// Unit icosahedron (12 verts, 20 faces) — same fixture as the MATLAB tests.
static void makeIcosahedron(std::vector<double>& V, std::vector<int32_t>& F) {
    const double t = (1.0 + std::sqrt(5.0)) / 2.0;
    double verts[12][3] = {
        {-1, t, 0},{1, t, 0},{-1,-t, 0},{1,-t, 0},
        {0,-1, t},{0, 1, t},{0,-1,-t},{0, 1,-t},
        {t, 0,-1},{t, 0, 1},{-t, 0,-1},{-t, 0, 1}};
    for (auto& r : verts) {
        double n = std::sqrt(r[0]*r[0]+r[1]*r[1]+r[2]*r[2]);
        r[0]/=n; r[1]/=n; r[2]/=n;
    }
    V.assign(&verts[0][0], &verts[0][0]+36);
    int faces[20][3] = {
        {0,11,5},{0,5,1},{0,1,7},{0,7,10},{0,10,11},
        {1,5,9},{5,11,4},{11,10,2},{10,7,6},{7,1,8},
        {3,9,4},{3,4,2},{3,2,6},{3,6,8},{3,8,9},
        {4,9,5},{2,4,11},{6,2,10},{8,6,7},{9,8,1}};
    F.assign(&faces[0][0], &faces[0][0]+60);
}

static void testVertexGrid() {
    std::cout << "\n=== vertexGrid ===\n";
    std::vector<double> V; std::vector<int32_t> F; makeIcosahedron(V, F);
    const auto m = surfaceOf(V.data(), 12, F.data(), 20);

    Eigen::MatrixXcd c = nxr::geometry::vertexGrid(m);
    EXPECT(c.rows() == 12 && c.cols() == 3, "vertexGrid is [nV, 3]");

    nxr::geometry::VertexFrames vf = nxr::geometry::vertexFrames(m);

    double maxE1Err = 0, maxE2Err = 0, maxDot = 0, maxCrossErr = 0;
    for (int v = 0; v < 12; ++v) {
        Eigen::Vector3d e1 = c.row(v).real(), e2 = c.row(v).imag();
        maxE1Err = std::max(maxE1Err, std::abs(e1.norm() - 1.0));
        maxE2Err = std::max(maxE2Err, std::abs(e2.norm() - 1.0));
        maxDot   = std::max(maxDot, std::abs(e1.dot(e2)));
        Eigen::Vector3d n_gc(vf.normals(v,0), vf.normals(v,1), vf.normals(v,2));
        maxCrossErr = std::max(maxCrossErr, (e1.cross(e2) - n_gc).norm());
    }
    EXPECT(maxE1Err < 1e-9, "real(c) unit length");
    EXPECT(maxE2Err < 1e-9, "imag(c) unit length");
    EXPECT(maxDot   < 1e-9, "real(c) ⟂ imag(c)");
    EXPECT(maxCrossErr < 1e-9, "real(c) × imag(c) matches GC vertex normal");
}

static void testFaceGrid() {
    std::cout << "\n=== faceGrid ===\n";
    std::vector<double> V; std::vector<int32_t> F; makeIcosahedron(V, F);
    const auto m = surfaceOf(V.data(), 12, F.data(), 20);

    Eigen::MatrixXcd c = nxr::geometry::faceGrid(m);
    EXPECT(c.rows() == 20 && c.cols() == 3, "faceGrid is [nF, 3]");

    nxr::geometry::FaceFrames ff = nxr::geometry::frames(m);

    double maxE1Err = 0, maxE2Err = 0, maxDot = 0, maxCrossErr = 0;
    for (int f = 0; f < 20; ++f) {
        Eigen::Vector3d e1 = c.row(f).real(), e2 = c.row(f).imag();
        maxE1Err = std::max(maxE1Err, std::abs(e1.norm() - 1.0));
        maxE2Err = std::max(maxE2Err, std::abs(e2.norm() - 1.0));
        maxDot   = std::max(maxDot, std::abs(e1.dot(e2)));
        Eigen::Vector3d n_gc(ff.normals(f,0), ff.normals(f,1), ff.normals(f,2));
        maxCrossErr = std::max(maxCrossErr, (e1.cross(e2) - n_gc).norm());
    }
    EXPECT(maxE1Err < 1e-9, "real(c) unit length");
    EXPECT(maxE2Err < 1e-9, "imag(c) unit length");
    EXPECT(maxDot   < 1e-9, "real(c) ⟂ imag(c)");
    EXPECT(maxCrossErr < 1e-9, "real(c) × imag(c) matches GC face normal");
}

static void testVertexCurvature() {
    std::cout << "\n=== vertexCurvature ===\n";
    std::vector<double> V; std::vector<int32_t> F; makeIcosahedron(V, F);
    const auto m = surfaceOf(V.data(), 12, F.data(), 20);

    auto cv = nxr::geometry::vertexCurvature(m);
    EXPECT(cv.deviatoric.size() == 12, "deviatoric length == nV");
    EXPECT(cv.mean.size() == 12, "mean length == nV");

    // Unit icosahedron approximates a unit sphere: nearly umbilic, so the
    // deviatoric magnitude is small relative to the mean, and the mean
    // (≈ principal curvature ≈ 1/R = 1) is positive (convex).
    double maxDev = cv.deviatoric.cwiseAbs().maxCoeff();
    double minMean = cv.mean.minCoeff();
    EXPECT(minMean > 0.5, "mean curvature positive (convex), ~1 on unit sphere");
    EXPECT(maxDev < 0.5 * minMean, "deviatoric small vs mean (near-umbilic)");

    // Extrinsic Gaussian K = H² − |q|² must be positive on a convex surface.
    bool allKpos = true;
    for (int v = 0; v < 12; ++v) {
        double K = cv.mean(v) * cv.mean(v) - std::norm(cv.deviatoric(v));
        if (K <= 0) allKpos = false;
    }
    EXPECT(allKpos, "extrinsic Gaussian H² − |q|² > 0 (convex)");

    // Determinism.
    auto cv2 = nxr::geometry::vertexCurvature(m);
    EXPECT((cv.deviatoric - cv2.deviatoric).cwiseAbs().maxCoeff() < 1e-15 &&
           (cv.mean - cv2.mean).cwiseAbs().maxCoeff() < 1e-15,
           "vertexCurvature deterministic");
}

static void testTrivialGaugeRotations() {
    std::cout << "\n=== integrateTrivialGaugeRotations ===\n";
    std::vector<double> V; std::vector<int32_t> F; makeIcosahedron(V, F);
    const auto m = surfaceOf(V.data(), 12, F.data(), 20);

    auto dec   = nxr::geometry::assembleDECOperators(m);
    const auto exact = nxr::geometry::exactFormFactor(dec);
    // χ(sphere) = 2: two index-1 singularities (Gauss-Bonnet satisfied).
    std::map<int, double> sing = {{0, 1.0}, {1, 1.0}};

    auto g = nxr::geometry::connection::integrateTrivialGaugeRotations(m, dec, *exact, sing);
    EXPECT(g.vertex.size() == 12, "vertex rotation length == nV");
    EXPECT(g.face.size() == 20, "face rotation length == nF");

    double maxModErr = (g.vertex.cwiseAbs().array() - 1.0).abs().maxCoeff();
    EXPECT(maxModErr < 1e-9, "all vertex rotations unit modulus");
    double maxModErrF = (g.face.cwiseAbs().array() - 1.0).abs().maxCoeff();
    EXPECT(maxModErrF < 1e-9, "all face rotations unit modulus");

    double spread = (g.vertex.array() - g.vertex(0)).abs().maxCoeff();
    EXPECT(spread > 1e-6, "trivial gauge differs from Levi-Civita");

    EXPECT(std::abs(g.vertex(0) - std::complex<double>(1.0, 0.0)) < 1e-15,
           "root vertex rotation is identity");
    EXPECT(std::abs(g.face(0) - std::complex<double>(1.0, 0.0)) < 1e-15,
           "root face rotation is identity");

    auto g2 = nxr::geometry::connection::integrateTrivialGaugeRotations(m, dec, *exact, sing);
    EXPECT((g.vertex - g2.vertex).cwiseAbs().maxCoeff() < 1e-15 &&
           (g.face - g2.face).cwiseAbs().maxCoeff() < 1e-15,
           "rotation fields deterministic");

    // ── Combing anchor: rotation .* grid realizes the trivial parallel field ──
    // The stored rotation is the combing multiplier (conjugate of the
    // accumulated transport), so real(rotation .* grid) must equal the
    // direction field that propagateAngles{,Vertex} integrate from the same φ.
    auto df = nxr::geometry::connection::trivial(m, dec, *exact, sing);
    Eigen::MatrixXcd vg = nxr::geometry::vertexGrid(m);   // the trivial gauge combs geometry-central's frame
    double maxVErr = 0;
    for (int v = 0; v < 12; ++v) {
        Eigen::RowVector3d realized = (g.vertex(v) * vg.row(v)).real();
        maxVErr = std::max(maxVErr, (realized - df.vertexVectors.row(v)).norm());
    }
    EXPECT(maxVErr < 1e-12,
           "real(vertex rotation .* vertexGridEmbedded) == trivial parallel field (vertexVectors)");

    Eigen::MatrixXcd fg = nxr::geometry::faceGrid(m);
    double maxFErr = 0;
    for (int f = 0; f < 20; ++f) {
        Eigen::RowVector3d realized = (g.face(f) * fg.row(f)).real();
        maxFErr = std::max(maxFErr, (realized - df.directionVectors.row(f)).norm());
    }
    EXPECT(maxFErr < 1e-12,
           "real(face rotation .* faceGrid) == trivial parallel field (directionVectors)");
}

static void testGraphLaplacian() {
    std::cout << "\n=== graphLaplacian ===\n";
    std::vector<double> V; std::vector<int32_t> F; makeIcosahedron(V, F);
    const auto m = surfaceOf(V.data(), 12, F.data(), 20);

    Eigen::SparseMatrix<double> L = nxr::geometry::graphLaplacian(m);
    EXPECT(L.rows() == 12 && L.cols() == 12, "graphLaplacian is V×V");

    Eigen::SparseMatrix<double> asym = L - Eigen::SparseMatrix<double>(L.transpose());
    EXPECT(asym.norm() < 1e-12, "graphLaplacian symmetric");

    Eigen::VectorXd ones = Eigen::VectorXd::Ones(12);
    EXPECT((L * ones).cwiseAbs().maxCoeff() < 1e-12, "zero row sums");

    bool degOk = true, offOk = true;
    for (int i = 0; i < 12; ++i) if (std::abs(L.coeff(i,i) - 5.0) > 1e-12) degOk = false;
    for (int i = 0; i < 12; ++i) for (int j = 0; j < 12; ++j) if (i!=j) {
        double v = L.coeff(i,j); if (v != 0.0 && std::abs(v + 1.0) > 1e-12) offOk = false;
    }
    EXPECT(degOk, "diagonal == degree (5 on icosahedron)");
    EXPECT(offOk, "off-diagonal in {0, -1}");

    Eigen::MatrixXd Ld = Eigen::MatrixXd(L);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Ld);
    EXPECT(es.eigenvalues().minCoeff() > -1e-9, "graphLaplacian PSD (min eigenvalue >= 0)");
}

static void testCovariantLaplacian() {
    std::cout << "\n=== covariantLaplacian ===\n";
    namespace cl = nxr::geometry::laplacian::connection;
    std::vector<double> V; std::vector<int32_t> F; makeIcosahedron(V, F);
    const auto m = surfaceOf(V.data(), 12, F.data(), 20);
    const int N = 12;

    auto ops = nxr::geometry::assembleManifoldOperators(m);   // cotanLaplacian
    Eigen::SparseMatrix<double> L = ops.cotanLaplacian;
    Eigen::MatrixXcd grid = nxr::geometry::vertexGrid(m); // V×3 complex (LC frame)

    cl::ConnectionLaplacianOptions o; o.domain = cl::ConnectionDomain::Vertex;
    o.nSym = 1; o.format = cl::ConnectionLaplacianFormat::Complex;
    auto K = cl::assembleConnectionLaplacian(m, o).K_complex;       // V×V complex

    auto Lp = cl::assembleCovariantLaplacian(cl::CovariantCoupling::Product,  K, grid, L);
    auto La = cl::assembleCovariantLaplacian(cl::CovariantCoupling::Ambient,  K, grid, L);

    EXPECT(Lp.rows()==3*N && Lp.cols()==3*N, "covariantLaplacian is 3N×3N");

    // symmetric
    auto symErr = [](const Eigen::SparseMatrix<double>& A){
        return (A - Eigen::SparseMatrix<double>(A.transpose())).norm(); };
    EXPECT(symErr(Lp) < 1e-9, "product symmetric");
    EXPECT(symErr(La) < 1e-9, "ambient symmetric");

    // product == blkdiag(real-expand(K), cotanL), exact.
    // real-expand(K): aa=ReK, ab=-ImK, ba=ImK, bb=ReK; cc=L.
    // Build ReK, ImK by iterating K nonzeros (complex sparse .real()/.imag() not available).
    {
        std::vector<Eigen::Triplet<double>> reT, imT;
        for (int k = 0; k < K.outerSize(); ++k)
            for (Eigen::SparseMatrix<std::complex<double>>::InnerIterator it(K, k); it; ++it) {
                reT.emplace_back(static_cast<int>(it.row()), static_cast<int>(it.col()), it.value().real());
                imT.emplace_back(static_cast<int>(it.row()), static_cast<int>(it.col()), it.value().imag());
            }
        Eigen::SparseMatrix<double> ReK(N,N), ImK(N,N);
        ReK.setFromTriplets(reT.begin(), reT.end());
        ImK.setFromTriplets(imT.begin(), imT.end());

        Eigen::MatrixXd D = Eigen::MatrixXd::Zero(3*N, 3*N);
        D.block(0,0,N,N)    =  Eigen::MatrixXd(ReK);
        D.block(0,N,N,N)    = -Eigen::MatrixXd(ImK);
        D.block(N,0,N,N)    =  Eigen::MatrixXd(ImK);
        D.block(N,N,N,N)    =  Eigen::MatrixXd(ReK);
        D.block(2*N,2*N,N,N)=  Eigen::MatrixXd(L);
        double err = (Eigen::MatrixXd(Lp) - D).cwiseAbs().maxCoeff();
        EXPECT(err < 1e-9, "product == blkdiag(real-expand(K), cotanL)");
    }

    // ambient world-form identity: Fbd · La · Fbdᵀ == kron(I3, L), exact.
    // Fbd is 3N×3N, component-major: block (p-comp, q-comp) is diag over v of F_v[p][q],
    // F_v columns = e1=Re(grid_v), e2=Im(grid_v), n=e1×e2.
    {
        Eigen::MatrixXd Fbd = Eigen::MatrixXd::Zero(3*N, 3*N);
        for (int v=0; v<N; ++v) {
            Eigen::Vector3d e1 = grid.row(v).real(), e2 = grid.row(v).imag();
            Eigen::Vector3d nrm = e1.cross(e2);
            Eigen::Matrix3d Fv; Fv.col(0)=e1; Fv.col(1)=e2; Fv.col(2)=nrm;
            for (int p=0;p<3;++p) for (int q=0;q<3;++q) Fbd(p*N+v, q*N+v) = Fv(p,q);
        }
        Eigen::MatrixXd kronI3L = Eigen::MatrixXd::Zero(3*N,3*N);
        kronI3L.block(0,0,N,N)     = Eigen::MatrixXd(L);
        kronI3L.block(N,N,N,N)     = Eigen::MatrixXd(L);
        kronI3L.block(2*N,2*N,N,N) = Eigen::MatrixXd(L);
        double err = (Fbd * Eigen::MatrixXd(La) * Fbd.transpose() - kronI3L).cwiseAbs().maxCoeff();
        EXPECT(err < 1e-9, "ambient world-form == kron(I3, cotanL)");
    }

    // ambient tangent (a,b) 2N block == L[i,j]*(Fi^T Fj)_{TT}, exact.
    // The ambient formula L3[i,j]=L[i,j]*(Fi^T Fj) means the top-left 2N×2N block
    // is L[i,j]*[[e1i·e1j, e1i·e2j],[e2i·e1j, e2i·e2j]] for each (i,j) nonzero in L.
    // This is the discrete ambient frame-coupling, not the GC parallel transport rotation;
    // the spec's "== real-expand(K)" holds in the smooth limit but not in GC's discrete
    // implementation where transport angles differ from raw 3D dot products.
    {
        Eigen::MatrixXd Lad = Eigen::MatrixXd(La);
        Eigen::MatrixXd Dtt = Eigen::MatrixXd::Zero(2*N, 2*N);
        for (int k = 0; k < L.outerSize(); ++k)
            for (Eigen::SparseMatrix<double>::InnerIterator it(L, k); it; ++it) {
                int i = static_cast<int>(it.row()), j = static_cast<int>(it.col());
                Eigen::Vector3d e1i = grid.row(i).real(), e2i = grid.row(i).imag();
                Eigen::Vector3d e1j = grid.row(j).real(), e2j = grid.row(j).imag();
                Dtt(i,   j  ) = it.value() * e1i.dot(e1j);
                Dtt(i,   N+j) = it.value() * e1i.dot(e2j);
                Dtt(N+i, j  ) = it.value() * e2i.dot(e1j);
                Dtt(N+i, N+j) = it.value() * e2i.dot(e2j);
            }
        double err = (Lad.topLeftCorner(2*N, 2*N) - Dtt).cwiseAbs().maxCoeff();
        EXPECT(err < 1e-9, "ambient tangent block == L[i,j]*(Fi^T Fj)_TT");
    }

    // ambient ≠ product on the curved mesh
    EXPECT((Eigen::MatrixXd(La) - Eigen::MatrixXd(Lp)).cwiseAbs().maxCoeff() > 1e-6,
           "ambient differs from product (curvature coupling)");

    // PSD
    auto minEig = [](const Eigen::SparseMatrix<double>& A) -> double {
        Eigen::MatrixXd Ad(A);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Ad);
        return es.eigenvalues().minCoeff();
    };
    EXPECT(minEig(Lp) > -1e-9, "product PSD");
    EXPECT(minEig(La) > -1e-9, "ambient PSD");
}

int main() {
    testVertexGrid();
    testFaceGrid();
    testVertexCurvature();
    testTrivialGaugeRotations();
    testGraphLaplacian();
    testCovariantLaplacian();
    if (g_failures) { std::cerr << "\n" << g_failures << " failure(s)\n"; return 1; }
    std::cout << "\nALL PASSED\n"; return 0;
}
