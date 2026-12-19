// Named-operator eigensolve: the single source of truth for
// "operator → generalized eigenproblem (K, M, σ)", plus the Dirac ℍ-multiplet
// reconstruction and the small-mesh dense verification path.
// Design: docs/archive/compute/superpowers/specs/2026-06-15-operator-eigensolve-design.md.

#include "nxr/geometry/intrinsic_surface.h"
#include "nxr/geometry/mesh.h"
#include "nxr/geometry/curvature.h"
#include "nxr/geometry/frames.h"
#include "nxr/geometry/geodesics.h"
#include "nxr/geometry/direction_fields.h"
#include "nxr/exterior_calculus/trivial_connection.h"
#include "nxr/geometry/parametrization.h"
#include "nxr/exterior_calculus/factorization.h"
#include "nxr/exterior_calculus/dec.h"
#include "nxr/spectral_geometry/dirac.h"
#include "nxr/exterior_calculus/laplacians.h"
#include "nxr/spectral_geometry/eigen.h"
#include "nxr/exterior_calculus/assembled.h"
#include "nxr/spectral_geometry/fields.h"
#include "nxr/spectral_geometry/registry/operator_registry.h"
#include "nxr/signal/graphtransforms.h"

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <Eigen/Eigenvalues>   // GeneralizedSelfAdjointEigenSolver / SelfAdjointEigenSolver

#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>

namespace nxr::geometry {

// Largest dense generalized eigenproblem we allow (matrix is size×size doubles;
// the solver keeps a handful of copies). 4096 ⇒ ~134 MB per dense copy — fine on
// native, comfortably under the WASM 2 GB cap. Cortical Dirac (4·V) blows past
// this, which is exactly why dense is verification-only.
static constexpr int kDenseSizeCap = 4096;

Eigen::SparseMatrix<double> blockKron(const Eigen::SparseMatrix<double>& M, int b) {
    // Interleaved kron(M, I_b): entry (i,j,v) → (b·i+c, b·j+c, v), c=0..b−1.
    // Matches the Dirac vertex-interleaved 4v+c storage.
    std::vector<Eigen::Triplet<double>> T;
    T.reserve(static_cast<size_t>(M.nonZeros()) * b);
    for (int o = 0; o < M.outerSize(); ++o)
        for (Eigen::SparseMatrix<double>::InnerIterator it(M, o); it; ++it)
            for (int c = 0; c < b; ++c)
                T.emplace_back(b * static_cast<int>(it.row()) + c,
                               b * static_cast<int>(it.col()) + c, it.value());
    Eigen::SparseMatrix<double> K(M.rows() * b, M.cols() * b);
    K.setFromTriplets(T.begin(), T.end());
    return K;
}

namespace {
// The vertex FEM mass the registry names as this operator's natural mass.
// The registry documents the DEFAULT family (massMixedVoronoi); spec.mass remains
// the caller's override within that family (galerkin and barycentric are named options).
Eigen::SparseMatrix<double> naturalVertexMass(const geometry::SurfaceArrays& surface, const char* id,
                                              nxr::geometry::MassMatrixVariant variant) {
    // A real check (an `assert` is compiled out of release builds, and this guard exists for them): a registry entry that
    // disagrees with the construction below is a programming error, so fail loudly instead of silently solving the wrong pencil.
    const auto* v = registry::operatorById(id);
    if (!v || v->natural_mass.rfind("massMixedVoronoi", 0) != 0)
        throw Error(ErrorCode::InvalidInput,
            std::string("eigenProblemFor: registry natural_mass of '") + id + "' disagrees with the vertex-mass family used to build it");
    switch (variant) {
        case nxr::geometry::MassMatrixVariant::MixedVoronoi: return nxr::geometry::vertexMass(surface, nxr::geometry::MassMatrixVariant::MixedVoronoi);
        case nxr::geometry::MassMatrixVariant::Barycentric:  return nxr::geometry::vertexMass(surface, nxr::geometry::MassMatrixVariant::Barycentric);
        case nxr::geometry::MassMatrixVariant::Galerkin:     return nxr::geometry::vertexMass(surface, nxr::geometry::MassMatrixVariant::Galerkin);
    }
    throw Error(ErrorCode::InvalidInput, "eigenProblemFor: unknown mass variant");
}
} // namespace

EigenProblem eigenProblemFor(const geometry::SurfaceArrays& surface, const EigenOperatorSpec& spec) {
    geometry::IntrinsicSurface gs(surface);
    EigenProblem p;
    p.sigma = kShiftLadder;   // no fixed shift on the null space — the ladder (compute.h)
    switch (spec.op) {
        case EigenOperator::LaplacianCotan: {
            p.K = nxr::geometry::cotanLaplacian(surface);
            // Registry documents natural_mass == "massMixedVoronoi" for laplaceBeltrami.
            p.M = naturalVertexMass(surface, "laplaceBeltrami", spec.mass);
            p.blockSize = 1;
            break;
        }
        case EigenOperator::LaplacianGraph: {
            p.K = nxr::geometry::graphLaplacian(surface);
            const int n = surface.nV();
            p.M.resize(n, n);
            if (spec.graphDegreeMass) {     // random-walk form L φ = λ D φ; registry "graphLaplacianDegreeMass"
                Eigen::VectorXd deg(n);
                for (int i = 0; i < n; ++i) deg(i) = p.K.coeff(i, i);   // L = D − A: the diagonal is the degree
                p.M = deg.asDiagonal();
            } else {
                p.M.setIdentity();          // standard eigenproblem; registry natural_mass == "identity" (metric-free)
            }
            p.blockSize = 1;
            break;
        }
        case EigenOperator::Dirac: {
            p.K = nxr::geometry::diracFamily(surface, spec.tau);   // [4V×4V]
            // Registry documents natural_mass == "massMixedVoronoi*I4" for relativeDirac.
            const Eigen::SparseMatrix<double> Mv =
                naturalVertexMass(surface, "relativeDirac", spec.mass);
            p.M = blockKron(Mv, 4);                           // M ⊗ I₄ (vertex-interleaved)
            p.blockSize = 4;
            break;
        }
        case EigenOperator::DiracFace: {
            p.K = nxr::geometry::diracFaceFamily(surface, spec.tau);   // [4F×4F]; throws on open boundary
            // Registry documents natural_mass == "diag(faceArea)*I4" for relativeFaceDirac.
            auto& geom = gs.embedded();
            geom.requireFaceAreas();
            const int Fn = surface.nF();
            std::vector<Eigen::Triplet<double>> T;
            T.reserve(Fn);
            for (auto f : gs.inputMesh().faces())
                T.emplace_back(static_cast<int>(f.getIndex()),
                               static_cast<int>(f.getIndex()), geom.faceAreas[f]);
            Eigen::SparseMatrix<double> Af(Fn, Fn);
            Af.setFromTriplets(T.begin(), T.end());
            p.M = blockKron(Af, 4);                           // diag(faceArea) ⊗ I₄
            p.blockSize = 4;
            break;
        }
        case EigenOperator::HodgeDirac: {
            const auto h = nxr::geometry::hodgedirac::assemble(surface, spec.star1Floor, spec.mollify, spec.flipEps);
            p.K = h.K;
            p.M = nxr::geometry::hodgedirac::massMatrix(h);
            p.blockSize = 1;
            break;
        }
        case EigenOperator::SpinExtrinsic:
        case EigenOperator::SpinIntrinsicHY:
        case EigenOperator::SpinIntrinsicYe:
            throw Error(ErrorCode::InvalidInput,
                "eigenProblemFor: the spin Diracs are solved on vertex spinors by a quotient, not as a (K, M) pencil",
                "use operatorEigensolve(), or nxr::geometry::spin::assemble for the 4F×4F face operator");
    }
    return p;
}

namespace {

// Right-quaternion multiplication maps on a [4n × c] block, component order
// [w,x,y,z] per vertex (rows 4v..4v+3). q·i, q·j, q·k respectively. Used to close
// a Dirac eigenspace under the ℍ-action it commutes with.
Eigen::MatrixXd rightQuat(const Eigen::MatrixXd& U, char unit) {
    const int rows = static_cast<int>(U.rows());
    const int n = rows / 4;
    Eigen::MatrixXd R(rows, U.cols());
    for (int v = 0; v < n; ++v) {
        const auto w = U.row(4 * v + 0);
        const auto x = U.row(4 * v + 1);
        const auto y = U.row(4 * v + 2);
        const auto z = U.row(4 * v + 3);
        switch (unit) {
            case 'i':  // [w,x,y,z] → [-x, w, z, -y]
                R.row(4*v+0) = -x; R.row(4*v+1) =  w; R.row(4*v+2) =  z; R.row(4*v+3) = -y; break;
            case 'j':  // → [-y,-z, w, x]
                R.row(4*v+0) = -y; R.row(4*v+1) = -z; R.row(4*v+2) =  w; R.row(4*v+3) =  x; break;
            case 'k':  // → [-z, y,-x, w]
                R.row(4*v+0) = -z; R.row(4*v+1) =  y; R.row(4*v+2) = -x; R.row(4*v+3) =  w; break;
        }
    }
    return R;
}

// Close each eigenvalue cluster under right-ℍ and return an M-orthonormal basis of
// the true (multiple-of-4) eigenspaces — recovers complete multiplets even when
// Spectra under-converged a degenerate cluster.
} // namespace
EigenResult reconstructDiracMultiplets(const EigenResult& r,
                                       const Eigen::SparseMatrix<double>& M) {
    const int rows = static_cast<int>(r.eigenvectors.rows());
    const int kc   = static_cast<int>(r.eigenvalues.size());
    const double clusterTol = 1e-6;     // relative eigenvalue gap that splits clusters
    const double rankTol    = 1e-9;     // M-Gram eigenvalue floor (relative to max)

    std::vector<double> outVals;
    std::vector<Eigen::MatrixXd> outBlocks;

    int i = 0;
    while (i < kc) {
        int j = i + 1;
        while (j < kc &&
               std::abs(r.eigenvalues(j) - r.eigenvalues(i)) <
                   clusterTol * (1.0 + std::abs(r.eigenvalues(i))))
            ++j;
        const int c = j - i;
        const double lambda = r.eigenvalues.segment(i, c).mean();

        // Orbit O = [S | S·i | S·j | S·k]  ([rows × 4c]).
        Eigen::MatrixXd S = r.eigenvectors.middleCols(i, c);
        Eigen::MatrixXd O(rows, 4 * c);
        O.middleCols(0,     c) = S;
        O.middleCols(c,     c) = rightQuat(S, 'i');
        O.middleCols(2 * c, c) = rightQuat(S, 'j');
        O.middleCols(3 * c, c) = rightQuat(S, 'k');

        // Rank-reveal an M-orthonormal basis of span(O) via the dense M-Gram.
        Eigen::MatrixXd MO = M * O;
        Eigen::MatrixXd G  = O.transpose() * MO;                 // [4c × 4c], SPSD
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(G);
        const Eigen::VectorXd& g = es.eigenvalues();             // ascending
        const double gmax = g(g.size() - 1);
        for (int t = 0; t < g.size(); ++t) {
            if (g(t) <= rankTol * gmax) continue;                // null space of the orbit
            // basis column = O · w / sqrt(λ_G)  ⇒  columnᵀ M column = 1.
            Eigen::VectorXd col = O * es.eigenvectors().col(t) / std::sqrt(g(t));
            outBlocks.push_back(col);
            outVals.push_back(lambda);
        }
        i = j;
    }

    EigenResult out;
    const int kOut = static_cast<int>(outVals.size());
    out.eigenvectors.resize(rows, kOut);
    out.eigenvalues.resize(kOut);
    for (int c = 0; c < kOut; ++c) {
        out.eigenvectors.col(c) = outBlocks[c];
        out.eigenvalues(c)      = outVals[c];
    }
    out.k = kOut;
    out.nConverged = kOut;
    return out;
}

namespace {
// Exact dense generalized eigensolve (small meshes / verification). Returns the
// lowest k pairs; GeneralizedSelfAdjointEigenSolver yields M-orthonormal vectors.
EigenResult denseEigen(const EigenProblem& p, int k) {
    const int n = static_cast<int>(p.K.rows());
    if (n > kDenseSizeCap)
        throw Error(ErrorCode::EigensolveInvalidK,
            "operatorEigensolve: dense solve size " + std::to_string(n) +
            " exceeds cap " + std::to_string(kDenseSizeCap),
            "dense=true is verification-only; use the (default) sparse path on large meshes.");
    if (k < 1 || k > n)
        throw Error(ErrorCode::EigensolveInvalidK,
            "operatorEigensolve(dense): k=" + std::to_string(k) + " out of range [1, " +
            std::to_string(n) + "].");

    // the library's one dense generalized eigensolve (nxr/signal/graphtransforms.h); the pencil's eigenvalues are kept as solved (a Dirac pencil is signed)
    spectral::graphtransforms::EigenTransform all;
    try { all = spectral::graphtransforms::denseEigenTransform(p.K, p.M, kDenseSizeCap, false); }
    catch (const std::runtime_error&) {
        throw Error(ErrorCode::EigensolveNotConverged,
            "operatorEigensolve(dense): GeneralizedSelfAdjointEigenSolver failed.");
    }
    EigenResult r;
    r.eigenvalues  = all.lambda.head(k);                    // ascending
    r.eigenvectors = all.phi.leftCols(k);                   // MᵀMV = I by construction
    r.k = k;
    r.nConverged = k;
    return r;
}

} // namespace

EigenResult operatorEigensolve(const geometry::SurfaceArrays& surface, const EigenOperatorSpec& spec, int k,
                          double sigma, bool normalize, bool reconstructMultiplets,
                          bool dense, const CancellationToken& cancel,
                          const ProgressObserver& progress) {
    using nxr::geometry::spin::Kind;
    if (spec.op == EigenOperator::SpinExtrinsic || spec.op == EigenOperator::SpinIntrinsicHY ||
        spec.op == EigenOperator::SpinIntrinsicYe) {
        if (dense) throw Error(ErrorCode::InvalidInput, "operatorEigensolve: dense is not defined for the spin quotient");
        return spinEigensolve(surface, spec.op == EigenOperator::SpinExtrinsic ? Kind::Extrinsic
                         : spec.op == EigenOperator::SpinIntrinsicHY ? Kind::IntrinsicHY : Kind::IntrinsicYe,
                         k, cancel, progress);
    }
    if (spec.op == EigenOperator::HodgeDirac) {
        const auto h = nxr::geometry::hodgedirac::assemble(surface, spec.star1Floor, spec.mollify, spec.flipEps);
        if (std::isnan(sigma) && !dense)   // default: the k lowest +μ by the exact/coexact split (+ mirror)
        {   // the reference method (nxr, Rheome) holds ABOUT `count` modes; operatorEigensolve's contract is k eigenpairs: the k lowest of it
            HodgeSolveOptions ho;
            ho.limit = k;
            const int per = spec.bothSigns ? 2 : 1;
            EigenResult r = hodgeDiracEigensolve(h, k, spec.bothSigns, ho, cancel, progress);
            for (int count = 2 * k + 8; r.k < per * k && count < 64 * k + 64; count *= 2)   // fewer than k under the single λ cut: ask for more
                r = hodgeDiracEigensolve(h, count, spec.bothSigns, ho, cancel, progress);
            return r;
        }
        EigenProblem hp;
        hp.K = h.K; hp.M = nxr::geometry::hodgedirac::massMatrix(h); hp.blockSize = 1; hp.sigma = sigma;
        EigenResult r = dense ? denseEigen(hp, k)
                              : eigensolve(hp.K, hp.M, k, sigma, normalize, /*removeDC=*/false, cancel, progress);
        r.kind = classifyHodgeModes(h, r.eigenvectors, r.eigenvalues);
        return r;
    }

    EigenProblem p = eigenProblemFor(surface, spec);

    if (dense)
        return denseEigen(p, k);

    const bool doMultiplets = reconstructMultiplets && p.blockSize == 4;
    if (doMultiplets) {
        // Round up so we never truncate a multiplet mid-cluster; reconstruction
        // re-orthonormalizes, so request raw (un-normalized) vectors.
        int kReq = ((k + 3) / 4) * 4;
        const int n = static_cast<int>(p.K.rows());
        if (kReq > n - 1) kReq = n - 1;
        EigenResult raw = eigensolve(p.K, p.M, kReq, sigma, /*normalize=*/false,
                                /*removeDC=*/false, cancel, progress);
        return reconstructDiracMultiplets(raw, p.M);
    }

    return eigensolve(p.K, p.M, k, sigma, normalize, /*removeDC=*/false, cancel, progress);
}

} // namespace nxr::geometry
