// Hodge–Dirac d + δ on the intrinsic Delaunay triangulation, and its eigenmodes by the exact/coexact split.
// Reference: nxr-cortical-flow hodgeDirac.ts (+ solve-lb-hodge.py, make-hodge-package.py); ⋆1 floor optional (default off, as nxr; Rheome PR #94 used 1e-6).
#include <Eigen/Eigenvalues>
#include <limits>
#include "nxr/geometry/intrinsic_surface.h"
#include "nxr/geometry/mesh.h"
#include "nxr/geometry/curvature.h"
#include "nxr/geometry/geodesics.h"
#include "nxr/geometry/direction_fields.h"
#include "nxr/exterior_calculus/trivial_connection.h"
#include "nxr/geometry/transport.h"
#include "nxr/exterior_calculus/factorization.h"
#include "nxr/exterior_calculus/dec.h"
#include "nxr/spectral_geometry/dirac.h"
#include "nxr/exterior_calculus/laplacians.h"
#include "nxr/spectral_geometry/eigen.h"
#include "nxr/exterior_calculus/assembled.h"
#include "nxr/spectral_geometry/fields.h"
#include "nxr/signal/graphtransforms.h"
#include "geometrycentral/surface/intrinsic_geometry_interface.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

namespace nxr::geometry::hodgedirac {

namespace gcs = geometrycentral::surface;

// The Hodge–Dirac's triangulation is THE one intrinsic construction (nxr/geometry/intrinsic_surface.h, on geometry-central): the input's edge lengths, mollified
// (`mollify`), the mixed-Voronoi mass of the mollified input (⋆0), flipped to Delaunay (`flipEps`). The surface's own triangulation is used when it is
// the intrinsic one made with these very options; otherwise the same construction is run on the surface's input mesh. d0, d1, ⋆1 and ⋆2 are
// geometry-central's DEC operators of that triangulation.
HodgeDirac assemble(const geometry::SurfaceArrays& surface, double star1Floor, double mollify, double flipEps) {
    geometry::IntrinsicSurface gs(surface);
    std::unique_ptr<geometry::IntrinsicSurface> own;
    geometry::IntrinsicSurface* sp = &gs;
    const geometry::IntrinsicOptions& to = surface.triangulation.options;
    if (!(surface.triangulation.intrinsic() && to.mollify == mollify && to.flipEps == flipEps && to.mass == geometry::MassKind::InputMixedVoronoi)) {
        const geometry::RowMat3& Pm = surface.positions;
        const geometry::FaceMat& Fm = surface.faces;
        std::vector<double> P(static_cast<size_t>(3 * surface.nV()));
        std::vector<int32_t> F(static_cast<size_t>(3 * Fm.rows()));
        for (int i = 0; i < surface.nV(); ++i) for (int k = 0; k < 3; ++k) P[static_cast<size_t>(3 * i + k)] = Pm(i, k);
        for (int f = 0; f < Fm.rows(); ++f) for (int k = 0; k < 3; ++k) F[static_cast<size_t>(3 * f + k)] = Fm(f, k);
        geometry::IntrinsicOptions o;
        o.intrinsic = true; o.mollify = mollify; o.flipEps = flipEps;
        own = std::make_unique<geometry::IntrinsicSurface>(P.data(), surface.nV(), F.data(), static_cast<int>(Fm.rows()), o);
        sp = own.get();
    }
    geometry::IntrinsicSurface& surf = *sp;
    HodgeDirac h;
    h.star1Floor = star1Floor > 0.0 ? star1Floor : 0.0;
    h.record = surf.record();
    h.mollifyEps = h.record.epsilon;
    const std::vector<double> mass = surf.massDiagonal();
    h.star0 = Eigen::Map<const Eigen::VectorXd>(mass.data(), static_cast<Eigen::Index>(mass.size()));

    auto& g = surf.geometry();
    g.requireDECOperators();
    const int nV = surf.nV(), nE = static_cast<int>(g.d0.rows()), nF = static_cast<int>(g.d1.rows());
    h.nV = nV; h.nE = nE; h.nF = nF;
    h.d0 = g.d0; h.d1 = g.d1;
    h.star1 = g.hodge1.diagonal();
    h.star2 = g.hodge2.diagonal();
    g.unrequireDECOperators();
    // ⋆1 (the cotan weights of a Delaunay triangulation) is non-negative, and the pencil's mass carries it (and the 2-form ladder its inverse): an edge whose weight is zero within rounding (exactly cocircular
    // quads, as on a symmetric mesh: -1e-17 or 0) makes the pencil indefinite and the shift-invert factorization fail. With no floor asked for, such an edge is raised to ROUNDING level (1e-9 of the mean weight),
    // counted in `star1Clamped` (stored with the solve); a floor the caller names (Rheome's 1e-6) is applied as before and replaces it.
    // A BOUNDARY edge's weight below −(rounding level) is GENUINELY negative (an obtuse angle opposite it; boundary edges never flip): counted in
    // `star1Negative`, whatever is done with it, so that a mode solve can refuse it (requireComplete). An interior edge was flipped to Delaunay: what is
    // left negative there is within the flip tolerance (`flipEps`), rounding by construction.
    const double tiny = star1RoundingLevel(h.star1);
    for (gcs::Edge ed : surf.mesh().edges())
        if (ed.isBoundary() && h.star1(static_cast<Eigen::Index>(ed.getIndex())) < -tiny) ++h.star1Negative;
    h.star1Clamped = raiseStar1(h.star1, star1Floor);
    auto& mesh = surf.mesh();
    h.eulerCharacteristic = nV - nE + nF;
    h.boundaryLoops = static_cast<int>(mesh.nBoundaryLoops());
    h.genus = (2 - h.eulerCharacteristic - h.boundaryLoops) / 2;
    h.complex = surf.complex();
    h.faces.resize(nF, 3);
    for (int f = 0; f < nF; ++f) for (int k = 0; k < 3; ++k) h.faces(f, k) = h.complex.faces[static_cast<size_t>(3 * f + k)];

    const int N = nV + nE + nF;
    Eigen::SparseMatrix<double> A = h.star1.asDiagonal() * h.d0;      // ⋆1 d0  [E×V]
    Eigen::SparseMatrix<double> B = h.star2.asDiagonal() * h.d1;      // ⋆2 d1  [F×E]
    std::vector<Eigen::Triplet<double>> tk;
    for (int o2 = 0; o2 < A.outerSize(); ++o2)
        for (Eigen::SparseMatrix<double>::InnerIterator it(A, o2); it; ++it) {
            tk.emplace_back(nV + static_cast<int>(it.row()), static_cast<int>(it.col()), it.value());
            tk.emplace_back(static_cast<int>(it.col()), nV + static_cast<int>(it.row()), it.value());
        }
    for (int o2 = 0; o2 < B.outerSize(); ++o2)
        for (Eigen::SparseMatrix<double>::InnerIterator it(B, o2); it; ++it) {
            tk.emplace_back(nV + nE + static_cast<int>(it.row()), nV + static_cast<int>(it.col()), it.value());
            tk.emplace_back(nV + static_cast<int>(it.col()), nV + nE + static_cast<int>(it.row()), it.value());
        }
    h.K.resize(N, N); h.K.setFromTriplets(tk.begin(), tk.end()); h.K.makeCompressed();
    h.M.resize(N);
    h.M << h.star0, h.star1, h.star2;
    return h;
}

double star1RoundingLevel(const Eigen::VectorXd& star1) {
    return star1.size() > 0 ? 1e-9 * star1.cwiseAbs().mean() : 0.0;
}

int raiseStar1(Eigen::VectorXd& star1, double star1Floor) {
    const double lo = star1Floor > 0.0 ? star1Floor : star1RoundingLevel(star1);
    int raised = 0;
    for (Eigen::Index e = 0; e < star1.size(); ++e)
        if (star1(e) < lo) { ++raised; star1(e) = lo; }
    return raised;
}

void requireComplete(const HodgeDirac& h) {
    if (!(h.genus == 0 && h.boundaryLoops <= 1))
        throw Error(ErrorCode::ClosedMeshRequired,
                    "Hodge–Dirac modes: the mesh has genus " + std::to_string(h.genus) + " and " + std::to_string(h.boundaryLoops) +
                    " boundary loops; the exact/coexact split builds no harmonic 1-forms, so its modes are complete only on a closed genus-0 surface or a "
                    "disc (one boundary loop)");
    if (h.star1Negative > 0 && !(h.star1Floor > 0.0))
        throw Error(ErrorCode::GeometryDegenerate,
                    "Hodge–Dirac modes: " + std::to_string(h.star1Negative) + " edges have a negative cotan weight (an obtuse angle opposite a boundary edge, "
                    "which no flip fixes); make the boundary triangles acute, or name a floor (star1Floor) to accept them");
}

Eigen::SparseMatrix<double> massMatrix(const HodgeDirac& h) {
    Eigen::SparseMatrix<double> M(h.M.size(), h.M.size());
    M = h.M.asDiagonal();
    return M;
}


std::pair<Eigen::SparseMatrix<double>, Eigen::SparseMatrix<double>> gainPencil(const HodgeDirac& h, int rank) {
    if (rank < -1 || rank > 2) throw std::invalid_argument("gainPencil: rank " + std::to_string(rank) + " is -1 (the stacked cells) or 0, 1, 2");
    if (h.M.size() != h.K.rows() || (h.M.array() <= 0).any()) throw std::invalid_argument("gainPencil: the mass is not positive on every cell (name a star1 floor)");
    if (rank < 0) return {h.K, massMatrix(h)};
    const int start = rank == 0 ? 0 : rank == 1 ? h.nV : h.nV + h.nE, size = rank == 0 ? h.nV : rank == 1 ? h.nE : h.nF;
    const Eigen::VectorXd inverseMass = h.M.cwiseInverse();
    // the rank's columns of K, then K M⁻¹ K restricted to them: the D² block's stiffness (D² is block-diagonal: no other rank's rows survive)
    const Eigen::SparseMatrix<double> columns = h.K.middleCols(start, size);
    const Eigen::SparseMatrix<double> square = Eigen::SparseMatrix<double>(columns.transpose()) * inverseMass.asDiagonal() * columns;
    Eigen::SparseMatrix<double> mass(size, size);
    mass.reserve(Eigen::VectorXi::Constant(size, 1));
    for (int i = 0; i < size; ++i) mass.insert(i, i) = h.M(start + i);
    return {square, mass};
}

GainSeries gainSeries(const HodgeDirac& h, int rank, int order, double bound) {
    const auto [stiffness, mass] = gainPencil(h, rank);
    if (rank < 0) return GainSeries{spectral::graphtransforms::ChebyshevOperator::symmetric(stiffness, mass, bound, order), rank};
    return GainSeries{spectral::graphtransforms::ChebyshevOperator(stiffness, mass, bound > 0 ? bound * bound : 0.0, order), rank};
}

Eigen::VectorXd gainCoefficients(const GainSeries& s, const spectral::graphtransforms::Gain& gainOfMu) {
    namespace gt = spectral::graphtransforms;
    if (!s.squared()) return gt::chebyshevCoefficients(gainOfMu, s.series.lower(), s.series.lmax(), s.series.order());
    return gt::chebyshevCoefficients([&](double lambda) { return gainOfMu(std::sqrt(std::max(lambda, 0.0))); }, 0.0, s.series.lmax(), s.series.order());
}

Eigen::MatrixXd applyGain(const GainSeries& s, const spectral::graphtransforms::Gain& gainOfMu, const Eigen::MatrixXd& X) {
    if (X.rows() != s.series.rows()) throw std::invalid_argument("applyGain: the cochain has " + std::to_string(X.rows()) + " rows, the series' cells " + std::to_string(s.series.rows()));
    return spectral::graphtransforms::chebyshevSeries([&](const Eigen::MatrixXd& Y) { return s.series.apply(Y); }, gainCoefficients(s, gainOfMu), s.series.lower(),
                                                      s.series.lmax(), X);
}

}  // namespace nxr::geometry::hodgedirac

namespace nxr::geometry {

using nxr::geometry::hodgedirac::HodgeDirac;

Eigen::VectorXi classifyHodgeModes(const HodgeDirac& h, const Eigen::MatrixXd& X, const Eigen::VectorXd& mu, double tol) {
    const int k = static_cast<int>(X.cols());
    Eigen::VectorXi kind(k);
    const double mmax = mu.size() ? mu.cwiseAbs().maxCoeff() : 0.0;
    for (int c = 0; c < k; ++c) {
        double e0 = 0, e2 = 0;
        for (int i = 0; i < h.nV; ++i) e0 += h.M(i) * X(i, c) * X(i, c);
        for (int i = 0; i < h.nF; ++i) e2 += h.M(h.nV + h.nE + i) * X(h.nV + h.nE + i, c) * X(h.nV + h.nE + i, c);
        kind(c) = (std::abs(mu(c)) <= tol * mmax) ? 1 : (e0 >= e2 ? 0 : 2);
    }
    return kind;
}

EigenResult hodgeDiracLadderEigensolve(const Eigen::SparseMatrix<double>& S, const Eigen::SparseMatrix<double>& M, int k, const HodgeSolveOptions& opt,
                        const CancellationToken& cancel, const ProgressObserver& progress) {
    EigenResult r;
    if (opt.slice > 0) {
        r = slicedEigensolve(S, M, k, opt.slice, opt.normalize, cancel, progress);
    } else if (opt.shift == HodgeShift::RelativeLadder) {
        r = eigenSmallest(S, M, k, opt.normalize, cancel, progress);
    } else {
        EigenControls ctl;
        ctl.ncv = opt.ncv; ctl.maxit = opt.maxit; ctl.tol = opt.tol; ctl.requireAll = true;
        r = eigensolve(S, M, k, opt.sigma, opt.normalize, /*removeDC=*/false, cancel, progress, ctl);
    }
    for (Eigen::Index i = 0; i < r.eigenvalues.size(); ++i) r.eigenvalues(i) = std::max(r.eigenvalues(i), 0.0);
    return r;
}

// One ladder solved whole (the complete solve of a small mesh): every eigenpair of (S, M), ascending, M-orthonormal, λ clamped to >= 0.
static EigenResult denseLadder(const Eigen::SparseMatrix<double>& S, const Eigen::SparseMatrix<double>& M) {
    // the library's one dense generalized eigensolve (nxr/signal/graphtransforms.h), the eigenvalues clamped at zero
    spectral::graphtransforms::EigenTransform all;
    try { all = spectral::graphtransforms::denseEigenTransform(S, M, S.rows(), true); }
    catch (const std::runtime_error&) { throw Error(ErrorCode::EigensolveInvalidK, "hodgeDiracLaddersEigensolve: the dense solve of a ladder did not converge"); }
    EigenResult r;
    r.eigenvalues = all.lambda;
    r.eigenvectors = all.phi;
    r.k = static_cast<int>(r.eigenvalues.size());
    r.nConverged = r.k;
    return r;
}

HodgeLadders hodgeDiracLaddersEigensolve(const Eigen::SparseMatrix<double>& L0, const Eigen::SparseMatrix<double>& M0,
                          const Eigen::SparseMatrix<double>& S2, const Eigen::SparseMatrix<double>& M2,
                          int count, const HodgeSolveOptions& opt, const CancellationToken& cancel, const ProgressObserver& progress) {
    if (count < 1) throw Error(ErrorCode::EigensolveInvalidK, "hodgeDiracLaddersEigensolve: count must be >= 1");
    const int nV = static_cast<int>(M0.rows()), nF = static_cast<int>(M2.rows());
    HodgeLadders out;
    out.dense = opt.denseLimit > 0 && nV <= opt.denseLimit && nF <= opt.denseLimit && count >= nV + nF - 2;
    if (out.dense) {                                             // the complete solve of a small mesh: every eigenpair of each ladder
        if (nV < 2 || nF < 1) throw Error(ErrorCode::EigensolveInvalidK, "hodgeDiracLaddersEigensolve: the surface is too small for the solve");
        out.exact = denseLadder(L0, M0);
        out.coexact = denseLadder(S2, M2);
    } else {
        const int want = count / 2 + 1;
        const int k0 = std::min(want + 1, nV - 2), k2 = std::min(want + 1, nF - 2);
        if (k0 < 1 || k2 < 1) throw Error(ErrorCode::EigensolveInvalidK, "hodgeDiracLaddersEigensolve: the surface is too small for the solve");
        out.exact = hodgeDiracLadderEigensolve(L0, M0, k0, opt, cancel, progress);
        out.coexact = hodgeDiracLadderEigensolve(S2, M2, k2, opt, cancel, progress);
    }
    const Eigen::VectorXd& l0 = out.exact.eigenvalues;
    const Eigen::VectorXd& l2 = out.coexact.eigenvalues;
    // the constants (μ = 0) out, per ladder: λ > 1e-6 · max λ of the ladder (the reference rule, on the low part an iterative solve returns). The dense solve holds the
    // whole ladder, whose top can be very large (an edge whose cotan weight is at its floor): there a null eigenvalue is at the solve's backward error, about n · eps · max λ,
    // so the rule is λ > 10 · n · eps · max λ
    const double eps = std::numeric_limits<double>::epsilon();
    const double c0 = (out.dense ? 10.0 * eps * static_cast<double>(nV) : 1e-6) * l0.maxCoeff(), c2 = (out.dense ? 10.0 * eps * static_cast<double>(nF) : 1e-6) * l2.maxCoeff();
    std::vector<int> i0, i2;
    for (int i = 0; i < l0.size(); ++i) if (l0(i) > c0) i0.push_back(i);
    for (int i = 0; i < l2.size(); ++i) if (l2(i) > c2) i2.push_back(i);
    if (i0.empty() || i2.empty()) throw Error(ErrorCode::EigensolveInvalidK, "hodgeDiracLaddersEigensolve: a ladder has no positive mode (the surface is too small for the solve)");
    double m0 = 0, m2 = 0;
    for (int i : i0) m0 = std::max(m0, l0(i));
    for (int i : i2) m2 = std::max(m2, l2(i));
    out.top = out.dense ? std::max(m0, m2) : std::min(m0, m2);   // ONE λ for both ladders: the band is complete (the dense solve: no cut, every mode)
    std::vector<HodgeLadders::Mode> all;
    for (int i : i0) if (l0(i) <= out.top) all.push_back({std::sqrt(l0(i)), 0, i});
    for (int i : i2) if (l2(i) <= out.top) all.push_back({std::sqrt(l2(i)), 2, i});
    double mmax = 0;
    for (const auto& m : all) mmax = std::max(mmax, m.mu);
    if (!out.dense) all.erase(std::remove_if(all.begin(), all.end(), [&](const HodgeLadders::Mode& m) { return !(m.mu > 1e-6 * mmax); }), all.end());   // the dense solve's nulls are out above
    std::stable_sort(all.begin(), all.end(), [](const HodgeLadders::Mode& a, const HodgeLadders::Mode& b) { return a.mu < b.mu; });
    for (const auto& m : all) (m.kind == 0 ? out.nExact : out.nCoexact)++;
    out.modes = std::move(all);
    return out;
}

EigenResult hodgeDiracEigensolve(const HodgeDirac& h, int count, bool bothSigns, const HodgeSolveOptions& opt,
                            const CancellationToken& cancel, const ProgressObserver& progress) {
    if (count < 1) throw Error(ErrorCode::EigensolveInvalidK, "hodgeDiracEigensolve: count must be >= 1");
    hodgedirac::requireComplete(h);
    const int nV = h.nV, nE = h.nE, nF = h.nF, N = nV + nE + nF;
    Eigen::SparseMatrix<double> s1(nE, nE), s1inv(nE, nE);
    s1 = h.star1.asDiagonal();
    s1inv = h.star1.cwiseInverse().asDiagonal();
    // Δ0 = d0ᵀ⋆1 d0 (mass ⋆0);  Δ2 = (⋆2d1) ⋆1⁻¹ (⋆2d1)ᵀ (mass ⋆2)
    Eigen::SparseMatrix<double> L0 = h.d0.transpose() * s1 * h.d0;
    Eigen::SparseMatrix<double> B = h.star2.asDiagonal() * h.d1;
    Eigen::SparseMatrix<double> S2 = B * s1inv * B.transpose();
    Eigen::SparseMatrix<double> M0(nV, nV), M2(nF, nF);
    M0 = h.star0.asDiagonal(); M2 = h.star2.asDiagonal();

    HodgeLadders lad = hodgeDiracLaddersEigensolve(L0, M0, S2, M2, count, opt, cancel, progress);
    const EigenResult& r0 = lad.exact;
    const EigenResult& r2 = lad.coexact;
    std::vector<HodgeLadders::Mode> cand = lad.modes;
    if (opt.limit > 0 && static_cast<int>(cand.size()) > opt.limit) cand.resize(opt.limit);
    const int kp = static_cast<int>(cand.size());
    const int kOut = bothSigns ? 2 * kp : kp;

    EigenResult out;
    out.eigenvectors = Eigen::MatrixXd::Zero(N, kOut);
    out.eigenvalues.resize(kOut);
    out.kind.resize(kOut);
    const double r2h = 1.0 / std::sqrt(2.0);
    for (int c = 0; c < kp; ++c) {
        const double mu = cand[c].mu;
        Eigen::VectorXd x = Eigen::VectorXd::Zero(N);
        if (cand[c].kind == 0) {
            Eigen::VectorXd psi = r0.eigenvectors.col(cand[c].col);
            x.head(nV) = psi * r2h;
            x.segment(nV, nE) = (h.d0 * psi) * (r2h / mu);
        } else {
            Eigen::VectorXd chi = r2.eigenvectors.col(cand[c].col);
            x.tail(nF) = chi * r2h;
            x.segment(nV, nE) = (s1inv * (B.transpose() * chi)) * (r2h / mu);
        }
        // ascending in μ: with bothSigns the −μ mirrors come first (−μ_max … −μ_min), then +μ_min … +μ_max
        const int pc = bothSigns ? kp + c : c;
        out.eigenvectors.col(pc) = x;
        out.eigenvalues(pc) = mu;
        out.kind(pc) = cand[c].kind;
        if (bothSigns) {
            Eigen::VectorXd y = x;
            y.segment(nV, nE) *= -1.0;                     // (ψ, −ω, χ) has eigenvalue −μ
            const int nc = kp - 1 - c;
            out.eigenvectors.col(nc) = y;
            out.eigenvalues(nc) = -mu;
            out.kind(nc) = cand[c].kind;
        }
    }
    out.k = kOut; out.nConverged = kOut;
    return out;
}

}  // namespace nxr::geometry
