// The 1-form commands of the bindings (hodge, whitney, trivial, randomDecomposed1Form) act on the OPERATOR mesh's DEC (assembleDECOperators), the
// intrinsic triangulation's edges, not the input's (embeddedDEC). On a mesh whose intrinsic construction flips edges the two differ, and
// only the operator mesh's DEC satisfies d0' * star1 * d0 == the cotan Laplacian of the operator mesh. A binding that takes the wrong one fails here.
#include "nxr/geometry/surface_arrays.h"
#include "nxr/exterior_calculus/dec.h"
#include "nxr/exterior_calculus/hodge_split.h"
#include "nxr/exterior_calculus/factorization.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <memory>

using namespace nxr;
static int failures = 0;
#define CHECK(c, msg) do { if (c) std::cout << "    ok   " << msg << "\n"; else { std::cout << "    FAIL " << msg << "\n"; ++failures; } } while (0)

#include "synthetic_meshes.h"

static double relDiff(const Eigen::SparseMatrix<double>& a, const Eigen::SparseMatrix<double>& b) {
    Eigen::SparseMatrix<double> d = a - b;
    return d.coeffs().cwiseAbs().maxCoeff() / std::max(1e-300, a.coeffs().cwiseAbs().maxCoeff());
}

int main() {
    std::cout << "test_operator_dec\n";
    const Mesh m = jitterSphere(icosphere(3), 0.35, 7);
    const geometry::SurfaceArrays s = geometry::surfaceArrays(m.V.data(), m.nV(), m.F.data(), m.nF());
    const geometry::DECOperators op  = geometry::assembleDECOperators(s);
    const geometry::DECOperators emb = geometry::embeddedDEC(s);
    const Eigen::SparseMatrix<double> K = geometry::cotanLaplacian(s);

    const Eigen::SparseMatrix<double> Kop  = op.d0.transpose() * op.hodge1 * op.d0;
    const Eigen::SparseMatrix<double> Kemb = emb.d0.transpose() * emb.hodge1 * emb.d0;
    CHECK(relDiff(Kop, K) < 1e-10, "operator mesh DEC: d0' star1 d0 == the cotan Laplacian");
    CHECK(relDiff(Kemb, K) > 1e-6, "the input's DEC differs from the operator mesh's (the intrinsic option flipped edges)");
    CHECK(relDiff(op.d0, emb.d0) > 0.0, "d0 differs between the two");

    // the Hodge decomposition on the operator mesh's DEC splits an edge 1-form exactly
    Eigen::VectorXd omega = Eigen::VectorXd::LinSpaced(op.d0.rows(), -1.0, 1.0);
    const std::unique_ptr<geometry::CholeskyFactor> exact = geometry::exactFormFactor(op);
    const std::unique_ptr<geometry::SquareSolver> coexact = geometry::coexactFormSolver(op);
    const spectral::HodgeResult h = spectral::hodge(s, op, *exact, *coexact, omega);
    CHECK((h.dAlpha + h.deltaBeta + h.gamma - omega).norm() < 1e-8 * omega.norm(), "hodge parts sum to omega");
    CHECK(h.dAlpha.size() == op.d0.rows(), "the 1-form is indexed by the operator mesh's edges");

    // the bending operator L hodge0^-1 L of a path of three vertices (d0 its two edges, hodge1 = I, hodge0 = diag(1, 2, 4)): exact, and refused at a vertex of
    // dual area 0
    {
        Eigen::SparseMatrix<double> path(2, 3), identity(2, 2), mass(3, 3), empty1(0, 2);
        path.insert(0, 0) = -1; path.insert(0, 1) = 1; path.insert(1, 1) = -1; path.insert(1, 2) = 1;
        identity.setIdentity();
        mass.insert(0, 0) = 1; mass.insert(1, 1) = 2; mass.insert(2, 2) = 4;
        const geometry::DECOperators dec(path, empty1, mass, identity, Eigen::SparseMatrix<double>(0, 0), identity);
        const Eigen::MatrixXd bending = Eigen::MatrixXd(geometry::bendingOperator(dec));
        Eigen::MatrixXd expected(3, 3);
        expected << 1.5, -2, 0.5, -2, 3.25, -1.25, 0.5, -1.25, 0.75;
        CHECK(bending == expected, "the bending operator of a path: L hodge0^-1 L exactly");
        Eigen::SparseMatrix<double> flat = mass;
        flat.coeffRef(1, 1) = 0;
        bool refused = false;
        try { geometry::bendingOperator(geometry::DECOperators(path, empty1, flat, identity, Eigen::SparseMatrix<double>(0, 0), identity)); }
        catch (const std::invalid_argument& e) { refused = std::string(e.what()).find("vertex 1 has 0") != std::string::npos; }
        CHECK(refused, "the bending operator refuses a vertex of dual area 0");
    }

    std::cout << (failures ? "FAIL" : "PASS") << " test_operator_dec (" << failures << " failures)\n";
    return failures ? 1 : 0;
}
