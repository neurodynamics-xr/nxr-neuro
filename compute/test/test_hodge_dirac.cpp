// Hodge–Dirac d+δ on the intrinsic Delaunay mesh: structure, ±μ symmetry, the exact/coexact split against the dense
// pencil, spectrum slicing, the explicit-shift indefinite solve, the ⋆1 floor.
#include "nxr/geometry/curvature.h"
#include "nxr/geometry/parametrization.h"
#include "nxr/exterior_calculus/surface_calculus.h"
#include "nxr/geometry/intrinsic_surface.h"
#include "nxr/geometry/mesh.h"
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
#include "mesh_helpers.h"
#include "nxr/spectral_geometry/registry/operator_registry.h"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <functional>
#include "surface_of.h"
using namespace nxr::geometry;
using nxr::geometry::hodgedirac::HodgeDirac;

static Eigen::MatrixXd dense(const Eigen::SparseMatrix<double>& S) { return Eigen::MatrixXd(S); }

static void testStructure() {
    std::cout << "\n=== hodgedirac::assemble: structure on the unit icosphere (level 2) ===\n";
    std::vector<double> V; std::vector<int32_t> F; icosphere(2, V, F);
    const auto m = surfaceOf(V.data(), (int)V.size() / 3, F.data(), (int)F.size() / 3);
    HodgeDirac h = nxr::geometry::hodgedirac::assemble(m);
    EXPECT(h.nV == 162 && h.nE == 480 && h.nF == 320 && h.K.rows() == 962, "V,E,F = 162,480,320; N = 962");
    EXPECT((h.K - Eigen::SparseMatrix<double>(h.K.transpose())).norm() < 1e-14, "K symmetric");
    EXPECT(h.M.minCoeff() > 0, "M > 0");
    EXPECT((h.d1 * h.d0).norm() < 1e-14, "d1 d0 = 0");
    EXPECT(std::abs(h.star0.sum() - h.star2.cwiseInverse().sum()) < 1e-10, "sum star0 = total area = sum 1/star2");
    EXPECT(std::abs(h.star0.sum() - 4 * M_PI) / (4 * M_PI) < 0.02, "total area ~ 4 pi (inscribed polyhedron)");
    EXPECT((h.d0.transpose() * h.star1.asDiagonal() * h.d0 * Eigen::VectorXd::Ones(h.nV)).norm() < 1e-12, "cotan Laplacian kills constants");
    // K blocks: ⋆1 d0 under the 1-form/0-form block, ⋆2 d1 under 2/1
    Eigen::SparseMatrix<double> A = h.star1.asDiagonal() * h.d0;
    EXPECT((h.K.block(h.nV, 0, h.nE, h.nV) - A).norm() < 1e-14, "K[1-forms, 0-forms] = star1 d0");
    nxr::geometry::hodgedirac::HodgeDirac hc = nxr::geometry::hodgedirac::assemble(m, 10.0);   // floor above every weight
    EXPECT(hc.star1Clamped == hc.nE && hc.star1.minCoeff() >= 10.0, "star1 floor clamps (all edges at floor 10)");
}

static void testSpectrumAndSplit() {
    std::cout << "\n=== dense pencil: +-mu symmetry, zero modes, D^2 = Hodge Laplacians, the split ===\n";
    std::vector<double> V; std::vector<int32_t> F; icosphere(2, V, F);
    const auto m = surfaceOf(V.data(), (int)V.size() / 3, F.data(), (int)F.size() / 3);
    HodgeDirac h = nxr::geometry::hodgedirac::assemble(m);
    Eigen::MatrixXd Kd = dense(h.K), Md = dense(nxr::geometry::hodgedirac::massMatrix(h));
    Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> es(Kd, Md);
    Eigen::VectorXd mu = es.eigenvalues();
    int zeros = 0; std::vector<double> pos, neg;
    for (int i = 0; i < mu.size(); ++i) { if (std::abs(mu(i)) < 1e-8) ++zeros; else if (mu(i) > 0) pos.push_back(mu(i)); else neg.push_back(-mu(i)); }
    std::sort(pos.begin(), pos.end()); std::sort(neg.begin(), neg.end());
    EXPECT(zeros == 2, "2 zero modes on a sphere (constant 0-form, constant 2-form), got " + std::to_string(zeros));
    double sym = 0; if (pos.size() == neg.size()) for (size_t i = 0; i < pos.size(); ++i) sym = std::max(sym, std::abs(pos[i] - neg[i]) / pos[i]);
    EXPECT(pos.size() == neg.size() && sym < 1e-9, "spectrum symmetric +-mu to " + std::to_string(sym));
    EXPECT(std::abs(pos[0] * pos[0] - 2.0) < 0.1, "lowest mu^2 ~ 2 (l(l+1), l=1), got " + std::to_string(pos[0] * pos[0]));

    const int k = 40;
    nxr::geometry::HodgeSolveOptions lim; lim.limit = k;
    nxr::geometry::EigenResult r = nxr::geometry::hodgeDiracEigensolve(h, 2 * k + 8, false, lim);   // the reference holds ABOUT count modes (the single λ cut): ask more, keep the k lowest
    EXPECT(r.k == k && r.kind.size() == k, "40 modes with kinds");
    double dmu = 0; for (int i = 0; i < k; ++i) dmu = std::max(dmu, std::abs(r.eigenvalues(i) - pos[i]) / pos[i]);
    EXPECT(dmu < 1e-8, "split mu == dense pencil mu (lowest 40 positive), max rel diff " + std::to_string(dmu));
    Eigen::MatrixXd X = r.eigenvectors;
    double res = (Kd * X - Md * X * r.eigenvalues.asDiagonal()).cwiseAbs().maxCoeff();
    EXPECT(res < 1e-9, "K x = mu M x residual " + std::to_string(res));
    double orth = (X.transpose() * Md * X - Eigen::MatrixXd::Identity(k, k)).cwiseAbs().maxCoeff();
    EXPECT(orth < 1e-9, "modes M-orthonormal " + std::to_string(orth));
    int nEx = (r.kind.array() == 0).count(), nCo = (r.kind.array() == 2).count();
    EXPECT(nEx > 0 && nCo > 0 && nEx + nCo == k, "both kinds present: exact " + std::to_string(nEx) + ", coexact " + std::to_string(nCo));
    nxr::geometry::EigenResult rs = nxr::geometry::hodgeDiracEigensolve(h, 28, /*bothSigns=*/true, [] { nxr::geometry::HodgeSolveOptions o; o.limit = 10; return o; }());
    double mres = (Kd * rs.eigenvectors - Md * rs.eigenvectors * rs.eigenvalues.asDiagonal()).cwiseAbs().maxCoeff();
    EXPECT(rs.k == 20 && rs.eigenvalues(10) == -rs.eigenvalues(9) && std::is_sorted(rs.eigenvalues.data(), rs.eigenvalues.data() + 20) && mres < 1e-9, "bothSigns: -mu mirror (1-form block negated) is an eigenvector, residual " + std::to_string(mres));
    // the kind from the dense eigenvectors agrees with the split's kind
    Eigen::VectorXd dm(k); Eigen::MatrixXd dX(h.K.rows(), k); int c = 0;
    for (int i = 0; i < mu.size() && c < k; ++i) if (mu(i) > 1e-8) { dm(c) = mu(i); dX.col(c) = es.eigenvectors().col(i); ++c; }
    Eigen::VectorXi dk = nxr::geometry::classifyHodgeModes(h, dX, dm);
    int agree = 0; for (int i = 0; i < k; ++i) agree += (dk(i) == r.kind(i));
    EXPECT(agree >= k - 4, "classifyHodgeModes on the dense eigenvectors matches the split's kinds (" + std::to_string(agree) + "/40; mixed inside degenerate pairs)");
}

static void testSlicingAndShift() {
    std::cout << "\n=== spectrum slicing and the explicit-shift indefinite solve (level 3, 642 vertices) ===\n";
    std::vector<double> V; std::vector<int32_t> F; icosphere(3, V, F);
    const auto m = surfaceOf(V.data(), (int)V.size() / 3, F.data(), (int)F.size() / 3);
    HodgeDirac h = nxr::geometry::hodgedirac::assemble(m);
    Eigen::SparseMatrix<double> L0 = h.d0.transpose() * h.star1.asDiagonal() * h.d0, M0(h.nV, h.nV);
    M0 = h.star0.asDiagonal();
    auto one = nxr::geometry::slicedEigensolve(L0, M0, 150, 400);          // one window
    auto sl  = nxr::geometry::slicedEigensolve(L0, M0, 150, 30);           // 5+ windows
    double d = (one.eigenvalues - sl.eigenvalues).cwiseAbs().maxCoeff();
    EXPECT(sl.k == 150 && d < 1e-7, "sliced (30/window) == single window, 150 modes, max diff " + std::to_string(d));
    double res = (L0 * sl.eigenvectors - M0 * sl.eigenvectors * sl.eigenvalues.asDiagonal()).cwiseAbs().maxCoeff();
    EXPECT(res < 1e-7, "sliced residual " + std::to_string(res));
    double orth = (sl.eigenvectors.transpose() * M0 * sl.eigenvectors - Eigen::MatrixXd::Identity(150, 150)).cwiseAbs().maxCoeff();
    EXPECT(orth < 1e-6, "sliced modes M-orthonormal " + std::to_string(orth));
    // sphere: lambda = l(l+1) with multiplicity 2l+1 -> the first 3 nonconstant are ~2
    EXPECT(std::abs(sl.eigenvalues(1) - 2.0) < 0.05 && std::abs(sl.eigenvalues(3) - 2.0) < 0.05 && std::abs(sl.eigenvalues(4) - 6.0) < 0.2, "lambda_2..4 ~ 2, lambda_5 ~ 6");

    // thousands of modes through the split: ask for 300 positive modes
    nxr::geometry::EigenResult r = nxr::geometry::hodgeDiracEigensolve(h, 620, false, [] { nxr::geometry::HodgeSolveOptions o; o.limit = 300; o.slice = 60; o.normalize = true; return o; }());
    EXPECT(r.k == 300 && std::is_sorted(r.eigenvalues.data(), r.eigenvalues.data() + 300), "300 +mu modes, sorted");
    Eigen::SparseMatrix<double> M = nxr::geometry::hodgedirac::massMatrix(h);
    double res2 = (h.K * r.eigenvectors - M * r.eigenvectors * r.eigenvalues.asDiagonal()).cwiseAbs().maxCoeff();
    EXPECT(res2 < 1e-6, "300-mode residual " + std::to_string(res2));
    {
        Eigen::SparseMatrix<double> s1(h.nE, h.nE), s1i(h.nE, h.nE);
        s1 = h.star1.asDiagonal(); s1i = h.star1.cwiseInverse().asDiagonal();
        Eigen::SparseMatrix<double> Bt = h.star2.asDiagonal() * h.d1, S2 = Bt * s1i * Bt.transpose(), M2(h.nF, h.nF);
        M2 = h.star2.asDiagonal();
        Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> e0(dense(L0), dense(M0)), e2(dense(S2), dense(M2));
        std::vector<double> all;
        for (int i = 0; i < e0.eigenvalues().size(); ++i) if (e0.eigenvalues()(i) > 1e-6) all.push_back(std::sqrt(e0.eigenvalues()(i)));
        for (int i = 0; i < e2.eigenvalues().size(); ++i) if (e2.eigenvalues()(i) > 1e-6) all.push_back(std::sqrt(e2.eigenvalues()(i)));
        std::sort(all.begin(), all.end());
        double dmu = 0; for (int i = 0; i < 300; ++i) dmu = std::max(dmu, std::abs(r.eigenvalues(i) - all[i]));
        EXPECT(dmu < 1e-7, "300 +mu modes == dense ladders' sqrt(lambda) (none lost, none repeated), max diff " + std::to_string(dmu));
        Eigen::MatrixXd G = r.eigenvectors.transpose() * M * r.eigenvectors - Eigen::MatrixXd::Identity(300, 300);
        EXPECT(G.cwiseAbs().maxCoeff() < 1e-8, "300 modes M-orthonormal (no duplicates: no off-diagonal near 1), max |G - I| " + std::to_string(G.cwiseAbs().maxCoeff()));
    }

    // harder: windows of 12 on a sphere whose multiplets (2l+1, split by the icosahedral symmetry) straddle many window edges;
    // every eigenvalue against the dense solve (multiplicities included), M-orthonormal, no duplicate vectors.
    {
        Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> dn(dense(L0), dense(M0));
        for (int slice : {12, 17, 40}) {
            const int cnt = 220;
            auto t = nxr::geometry::slicedEigensolve(L0, M0, cnt, slice);
            double dv = (t.eigenvalues - dn.eigenvalues().head(cnt)).cwiseAbs().maxCoeff();
            Eigen::MatrixXd G = t.eigenvectors.transpose() * M0 * t.eigenvectors - Eigen::MatrixXd::Identity(cnt, cnt);
            double dr = (L0 * t.eigenvectors - M0 * t.eigenvectors * t.eigenvalues.asDiagonal()).cwiseAbs().maxCoeff();
            EXPECT(t.k == cnt && dv < 1e-7, "sliced " + std::to_string(slice) + "/window, 220 modes == dense eigenvalues (multiplets complete), max diff " + std::to_string(dv));
            EXPECT(G.cwiseAbs().maxCoeff() < 1e-8 && dr < 1e-7, "sliced " + std::to_string(slice) + "/window M-orthonormal " + std::to_string(G.cwiseAbs().maxCoeff()) + ", residual " + std::to_string(dr));
        }
    }

    // explicit shift on the indefinite pencil: 8 nearest 3.0, both signs
    nxr::geometry::EigenOperatorSpec spec{nxr::geometry::EigenOperator::HodgeDirac};
    nxr::geometry::EigenResult s = nxr::geometry::operatorEigensolve(m, spec, 8, 0.01, true);
    double rs = (h.K * s.eigenvectors - M * s.eigenvectors * s.eigenvalues.asDiagonal()).cwiseAbs().maxCoeff();
    EXPECT(s.k == 8 && s.kind.size() == 8 && rs < 1e-7, "operatorEigensolve(HodgeDirac, sigma=0.01): 8 pairs, kinds, residual " + std::to_string(rs));
    bool hasZero = false, hasNeg = false;
    for (int i = 0; i < s.k; ++i) { hasZero |= std::abs(s.eigenvalues(i)) < 1e-6; hasNeg |= s.eigenvalues(i) < -1e-6; }
    EXPECT(hasZero && hasNeg, "window around 0 holds the two harmonic zero modes and negative mu");
}

static void testRemoveDCAndRegistry() {
    std::cout << "\n=== removeDC removes the whole null space; the registry says what hodgeDirac is ===\n";
    // two components (two zero modes) and a 4-fold zero (relative Dirac); kinds kept in step
    nxr::geometry::EigenResult r;
    r.k = 7; r.nConverged = 7;
    r.eigenvalues.resize(7); r.eigenvalues << -3e-15, 1e-15, 2e-14, 0.0, 3.0, 5.0, 9.0;
    r.eigenvectors = Eigen::MatrixXd::Identity(7, 7);
    r.kind.resize(7); r.kind << 1, 1, 1, 1, 0, 2, 0;
    int nrem = -1;
    nxr::geometry::EigenResult o = nxr::geometry::removeDC(r, &nrem);
    EXPECT(nrem == 4 && o.k == 3 && o.eigenvalues(0) == 3.0 && o.kind(1) == 2 && o.eigenvectors.cols() == 3, "removeDC drops all 4 null modes, reports 4, keeps kinds");
    int n0 = -1;
    nxr::geometry::EigenResult o2 = nxr::geometry::removeDC(o, &n0);
    EXPECT(n0 == 0 && o2.k == 3, "removeDC on a result with no null mode removes nothing");
    const auto* hd = nxr::geometry::registry::operatorById("hodgeDirac");
    EXPECT(hd && hd->domain == nxr::geometry::registry::Domain::mixed, "registry: hodgeDirac domain is mixed (V+E+F forms)");
}

static void testReferenceMethod() {
    std::cout << "\n=== the reference method (nxr, Rheome) and its named options (level 3, 642 vertices) ===\n";
    std::vector<double> V; std::vector<int32_t> F; icosphere(3, V, F);
    const auto m = surfaceOf(V.data(), (int)V.size() / 3, F.data(), (int)F.size() / 3);
    HodgeDirac h = nxr::geometry::hodgedirac::assemble(m);
    EXPECT(h.star1Clamped == 0, "no *1 floor by default (nxr), clamped " + std::to_string(h.star1Clamped));
    const int count = 100;
    nxr::geometry::EigenResult ref = nxr::geometry::hodgeDiracEigensolve(h, count);
    const int want = count / 2 + 1;
    EXPECT(ref.k >= count - 12 && ref.k <= 2 * want, "about count modes under the single lambda cut: " + std::to_string(ref.k) + " for " + std::to_string(count));
    nxr::geometry::HodgeSolveOptions rel; rel.shift = nxr::geometry::HodgeShift::RelativeLadder; rel.normalize = true;
    nxr::geometry::EigenResult rr = nxr::geometry::hodgeDiracEigensolve(h, count, false, rel);
    nxr::geometry::HodgeSolveOptions sl; sl.slice = 40; sl.normalize = true;
    nxr::geometry::EigenResult rs = nxr::geometry::hodgeDiracEigensolve(h, count, false, sl);
    EXPECT(rr.k == ref.k && rs.k == ref.k, "relative and sliced options keep the same modes (" + std::to_string(rr.k) + ", " + std::to_string(rs.k) + ")");
    // the dense ladders are the truth: every option against them
    Eigen::SparseMatrix<double> s1(h.nE, h.nE), s1i(h.nE, h.nE), M0(h.nV, h.nV), M2(h.nF, h.nF);
    s1 = h.star1.asDiagonal(); s1i = h.star1.cwiseInverse().asDiagonal(); M0 = h.star0.asDiagonal(); M2 = h.star2.asDiagonal();
    Eigen::SparseMatrix<double> L0 = h.d0.transpose() * s1 * h.d0, Bt = h.star2.asDiagonal() * h.d1, S2 = Bt * s1i * Bt.transpose();
    Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> e0(dense(L0), dense(M0)), e2(dense(S2), dense(M2));
    std::vector<double> all;
    for (int i = 0; i < e0.eigenvalues().size(); ++i) if (e0.eigenvalues()(i) > 1e-6) all.push_back(std::sqrt(e0.eigenvalues()(i)));
    for (int i = 0; i < e2.eigenvalues().size(); ++i) if (e2.eigenvalues()(i) > 1e-6) all.push_back(std::sqrt(e2.eigenvalues()(i)));
    std::sort(all.begin(), all.end());
    double d0 = 0, d1 = 0, d2 = 0;
    for (int i = 0; i < ref.k; ++i) d0 = std::max(d0, std::abs(ref.eigenvalues(i) - all[i]));
    for (int i = 0; i < std::min(rr.k, rs.k); ++i) { d1 = std::max(d1, std::abs(rr.eigenvalues(i) - all[i])); d2 = std::max(d2, std::abs(rs.eigenvalues(i) - all[i])); }
    EXPECT(d0 < 1e-9, "reference mu == dense ladders (none lost, none repeated), max diff " + std::to_string(d0));
    EXPECT(d2 < 1e-8, "sliced option mu == dense ladders, max diff " + std::to_string(d2));
    std::cout << "  (relative ladder, one solve, vs dense: max diff " << d1 << ")\n";
    Eigen::SparseMatrix<double> M = nxr::geometry::hodgedirac::massMatrix(h);
    double res = (h.K * ref.eigenvectors - M * ref.eigenvectors * ref.eigenvalues.asDiagonal()).cwiseAbs().maxCoeff();
    double orth = (ref.eigenvectors.transpose() * M * ref.eigenvectors - Eigen::MatrixXd::Identity(ref.k, ref.k)).cwiseAbs().maxCoeff();
    EXPECT(res < 1e-9, "reference residual " + std::to_string(res));
    EXPECT(orth < 1e-8, "reference modes M-orthonormal without whitening " + std::to_string(orth));
}

// A flat n x n grid of the unit square, two triangles per cell; `hole` removes the centre cell's two triangles (a second boundary loop).
static void squareGrid(int n, bool hole, std::vector<double>& V, std::vector<int32_t>& F) {
    V.clear(); F.clear();
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) { V.push_back(double(j) / (n - 1)); V.push_back(double(i) / (n - 1)); V.push_back(0.0); }
    for (int i = 0; i + 1 < n; ++i) for (int j = 0; j + 1 < n; ++j) {
        if (hole && i == (n - 1) / 2 && j == (n - 1) / 2) continue;
        const int a = i * n + j, b = a + 1, c = a + n, d = c + 1;
        F.insert(F.end(), {a, b, d, a, d, c});
    }
}

static bool throwsCode(const std::function<void()>& f, nxr::core::ErrorCode code) {
    try { f(); } catch (const nxr::core::Error& e) { return e.code() == code; }
    return false;
}

static void testTopologyAndGuards() {
    std::cout << "\n=== hodgedirac: topology reported, incomplete splits refused ===\n";
    {
        std::vector<double> V; std::vector<int32_t> F; icosphere(2, V, F);
        const auto m = surfaceOf(V.data(), (int)V.size() / 3, F.data(), (int)F.size() / 3);
        HodgeDirac h = nxr::geometry::hodgedirac::assemble(m);
        EXPECT(h.eulerCharacteristic == 2 && h.boundaryLoops == 0 && h.genus == 0 && h.star1Negative == 0, "sphere: chi 2, no boundary, genus 0, no negative weight");
    }
    {   // a disc (one loop): the split is complete (Neumann exact ladder, Dirichlet coexact ladder); the solve runs
        std::vector<double> V; std::vector<int32_t> F; squareGrid(9, false, V, F);
        const auto m = surfaceOf(V.data(), (int)V.size() / 3, F.data(), (int)F.size() / 3);
        HodgeDirac h = nxr::geometry::hodgedirac::assemble(m);
        EXPECT(h.eulerCharacteristic == 1 && h.boundaryLoops == 1 && h.genus == 0, "disc: chi 1, one loop, genus 0");
        EXPECT(h.star1Negative == 0, "disc of right triangles: no negative weight");
        nxr::geometry::HodgeSolveOptions lim; lim.limit = 10;
        nxr::geometry::EigenResult r = nxr::geometry::hodgeDiracEigensolve(h, 24, false, lim);
        EXPECT(r.k == 10 && (r.kind.array() != 1).all(), "disc: modes solved, none harmonic");
    }
    {   // an annulus (two loops): one harmonic 1-form missing, refused
        std::vector<double> V; std::vector<int32_t> F; squareGrid(9, true, V, F);
        const auto m = surfaceOf(V.data(), (int)V.size() / 3, F.data(), (int)F.size() / 3);
        HodgeDirac h = nxr::geometry::hodgedirac::assemble(m);
        EXPECT(h.eulerCharacteristic == 0 && h.boundaryLoops == 2 && h.genus == 0, "annulus: chi 0, two loops");
        EXPECT(throwsCode([&] { nxr::geometry::hodgeDiracEigensolve(h, 24); }, nxr::core::ErrorCode::ClosedMeshRequired), "annulus: hodgeDiracEigensolve refused");
    }
    {   // one triangle whose angle opposite a boundary edge is obtuse: a genuinely negative weight, refused unless a floor is named
        std::vector<double> V = {0, 0, 0, 2, 0, 0, 1, 0.2, 0}; std::vector<int32_t> F = {0, 1, 2};
        const auto m = surfaceOf(V.data(), 3, F.data(), 1);
        HodgeDirac h = nxr::geometry::hodgedirac::assemble(m);
        EXPECT(h.star1Negative == 1 && h.star1Clamped >= 1, "obtuse boundary angle: one negative weight counted");
        EXPECT(throwsCode([&] { nxr::geometry::hodgedirac::requireComplete(h); }, nxr::core::ErrorCode::GeometryDegenerate), "negative weight refused");
        HodgeDirac hf = nxr::geometry::hodgedirac::assemble(m, 1e-6);
        EXPECT(hf.star1Negative == 1 && hf.star1Floor == 1e-6, "with a named floor: still counted");
        bool ok = true; try { nxr::geometry::hodgedirac::requireComplete(hf); } catch (...) { ok = false; }
        EXPECT(ok, "with a named floor: accepted");
    }
}

// THE COMPLETE SOLVE of a small mesh (HodgeSolveOptions::denseLimit, asked for every mode): a disc gives nV − 1 exact and nF coexact modes, a closed sphere nV − 1 and nF − 1;
// together nE modes (every edge 1-form), and the constant with the exact vertex rows is an M-orthonormal basis of the vertex functions (as many as vertices). The iterative
// solve of the same count stops short (the issue it fixes); its lowest modes agree with the dense ones.
static void testCompleteSolve() {
    std::cout << "\n=== hodgeDiracEigensolve: the complete dense solve of a small mesh ===\n";
    // residualTolerance: the grid's diagonal edges have a cotan weight of 0, raised to the floor (1e-9 of the mean): the coexact ladder's condition is about 1e11, and its
    // residual about eps times that
    auto check = [](const char* what, const std::vector<double>& V, const std::vector<int32_t>& F, bool closed, double residualTolerance) {
        const auto m = surfaceOf(V.data(), (int)V.size() / 3, F.data(), (int)F.size() / 3);
        const HodgeDirac h = nxr::geometry::hodgedirac::assemble(m);
        nxr::geometry::HodgeSolveOptions dense; dense.denseLimit = 3000;
        const int count = h.nV + h.nF;
        const nxr::geometry::EigenResult r = nxr::geometry::hodgeDiracEigensolve(h, count, false, dense);
        const int exact = (int)(r.kind.array() == 0).count(), coexact = (int)(r.kind.array() == 2).count();
        std::printf("  %s: nV %d nE %d nF %d: exact %d coexact %d\n", what, h.nV, h.nE, h.nF, exact, coexact);
        EXPECT(exact == h.nV - 1, std::string(what) + ": every exact mode (nV - 1)");
        EXPECT(coexact == (closed ? h.nF - 1 : h.nF), std::string(what) + ": every coexact mode (the rank of d1)");
        EXPECT(exact + coexact == h.nE, std::string(what) + ": as many modes as edges (the 1-forms are complete)");
        // the field coordinates: the constant at unit star0 norm, then each exact mode's vertex rows psi (the stored rows are psi / sqrt 2)
        Eigen::MatrixXd Psi(h.nV, exact + 1);
        Psi.col(0).setConstant(1.0 / std::sqrt(h.star0.sum()));
        int j = 1;
        for (int c = 0; c < r.k; ++c) if (r.kind(c) == 0) Psi.col(j++) = r.eigenvectors.col(c).head(h.nV) * std::sqrt(2.0);
        const double orth = (Psi.transpose() * h.star0.asDiagonal() * Psi - Eigen::MatrixXd::Identity(h.nV, h.nV)).cwiseAbs().maxCoeff();
        EXPECT(Psi.cols() == h.nV && orth < 1e-8, std::string(what) + ": the constant and the exact vertex rows are an orthonormal basis of the vertex functions " + std::to_string(orth));
        // the 1-form parts: orthonormal in star1 to 1/2, nE of them (relative to the largest entry: an edge whose cotan weight is at its floor carries large 1-form values)
        const Eigen::MatrixXd W = r.eigenvectors.middleRows(h.nV, h.nE);
        const double orth1 = (W.transpose() * h.star1.asDiagonal() * W - 0.5 * Eigen::MatrixXd::Identity(r.k, r.k)).cwiseAbs().maxCoeff();
        // its tolerance follows the case's conditioning as the residual's does: the disc's floored diagonal edges (condition ~1e11) give ~1e-6 on Linux's
        // LAPACK (milestone 0.4.1 CI), below 1e-6 on macOS; a well-conditioned mesh keeps 1e-6
        EXPECT(orth1 < std::max(1e-6, residualTolerance), std::string(what) + ": the 1-form parts orthonormal to 1/2 " + std::to_string(orth1));
        // every mode an eigenvector of the Dirac operator: K x = mu M x (relative residual)
        double residual = 0;
        for (int c = 0; c < r.k; ++c) {
            const Eigen::VectorXd x = r.eigenvectors.col(c), Mx = h.M.cwiseProduct(x);
            residual = std::max(residual, (h.K * x - r.eigenvalues(c) * Mx).norm() / (r.eigenvalues(c) * Mx.norm()));
        }
        EXPECT(residual < residualTolerance, std::string(what) + ": every mode solves K x = mu M x, relative residual " + std::to_string(residual));
        // the iterative solve of the same count: short of complete; its lowest exact modes agree (its coexact ladder may lose low modes to its null rule when the ladder's top is
        // very large, as on this grid's floored diagonal weights: an issue of the reference rule)
        const nxr::geometry::EigenResult it = nxr::geometry::hodgeDiracEigensolve(h, count);
        EXPECT(it.k < r.k, std::string(what) + ": the iterative solve is short of complete");
        std::vector<double> denseExact, iterativeExact;
        for (int c = 0; c < r.k; ++c) if (r.kind(c) == 0) denseExact.push_back(r.eigenvalues(c));
        for (int c = 0; c < it.k; ++c) if (it.kind(c) == 0) iterativeExact.push_back(it.eigenvalues(c));
        double worst = 0;
        for (int c = 0; c < 10; ++c) worst = std::max(worst, std::abs(iterativeExact[c] - denseExact[c]) / denseExact[c]);
        EXPECT(worst < 1e-8, std::string(what) + ": the lowest ten exact mu agree with the iterative solve " + std::to_string(worst));
    };
    { std::vector<double> V; std::vector<int32_t> F; squareGrid(9, false, V, F); check("disc", V, F, false, 1e-4); }
    { std::vector<double> V; std::vector<int32_t> F; icosphere(2, V, F); check("sphere", V, F, true, 1e-8); }
}

int main() {
    testStructure();
    testSpectrumAndSplit();
    testSlicingAndShift();
    testRemoveDCAndRegistry();
    testReferenceMethod();
    testTopologyAndGuards();
    testCompleteSolve();
    std::cout << (g_failures ? "\nFAILURES\n" : "\nALL PASSED\n");
    return g_failures ? 1 : 0;
}
