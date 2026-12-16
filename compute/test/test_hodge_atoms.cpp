// nxr::spectral::hodgeAtoms on a synthetic sphere basis: the graph Laplacian's eigenvectors of an icosphere (mass 1 a vertex), rows mode-major as the solve's P.
//   exact_atom_has_no_coexact_coefficients; flat_gain_atom_is_the_delta_projection (gains 1: P(:, v) m_v on the exact modes, to 1e-12);
//   atom_synthesis_peaks_at_its_vertex (Pᵀ c is largest at v for a low-pass gain); normal and coexact atoms share the coexact modes; bad input refused.
#include <Eigen/Eigenvalues>
#include <Eigen/Sparse>
#include <iostream>
#include <stdexcept>

#include "mesh_helpers.h"
#include "nxr/spectral_geometry/hodge_atoms.h"

static int failures = 0;
#define EXPECT(cond, msg) do { if (cond) std::cout << "  [PASS] " << msg << "\n"; else { std::cout << "  [FAIL] " << msg << "\n"; ++failures; } } while (0)

int main() {
    using nxr::spectral::AtomType;
    using nxr::spectral::hodgeAtoms;
    std::cout << "test_hodge_atoms\n";
    std::vector<double> X; std::vector<int32_t> F;
    icosphere(2, X, F, 1.0);
    const int V = static_cast<int>(X.size() / 3);
    Eigen::MatrixXd L = Eigen::MatrixXd::Zero(V, V);                                    // the graph Laplacian of the mesh's edges
    for (size_t f = 0; f < F.size(); f += 3)
        for (int a = 0; a < 3; ++a) {
            const int i = F[f + a], j = F[f + (a + 1) % 3];
            L(i, j) = L(j, i) = -1;
        }
    for (int i = 0; i < V; ++i) L(i, i) = -(L.row(i).sum() - L(i, i));
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(L);
    const int K = 60;
    const Eigen::MatrixXd P = es.eigenvectors().leftCols(K).transpose();                // [K x V]
    const Eigen::VectorXd lambda = es.eigenvalues().head(K), mass = Eigen::VectorXd::Ones(V);
    Eigen::VectorXd kind(K);
    for (int k = 0; k < K; ++k) kind(k) = k % 2 ? 2 : 0;                                // a mixed basis: every other mode coexact
    const std::vector<int> at{0, 17, 101};

    const Eigen::MatrixXd ex = hodgeAtoms(P, kind, mass, Eigen::VectorXd::Ones(K), at, AtomType::Exact);
    double coexactMax = 0, deltaErr = 0;
    for (int k = 0; k < K; ++k)
        for (size_t j = 0; j < at.size(); ++j) {
            if (kind(k) == 2) coexactMax = std::max(coexactMax, std::abs(ex(k, j)));
            else deltaErr = std::max(deltaErr, std::abs(ex(k, j) - P(k, at[j]) * mass(at[j])));
        }
    EXPECT(ex.rows() == K && ex.cols() == 3, "the atoms are [K x vertices]");
    EXPECT(coexactMax == 0.0, "exact_atom_has_no_coexact_coefficients");
    EXPECT(deltaErr < 1e-12, "flat_gain_atom_is_the_delta_projection (" << deltaErr << ")");

    const Eigen::VectorXd allExact = Eigen::VectorXd::Zero(K);
    const Eigen::VectorXd lowpass = (-lambda.array() / lambda(K - 1) * 4).exp().matrix();
    const Eigen::MatrixXd c = hodgeAtoms(P, allExact, mass, lowpass, at, AtomType::Exact);
    const Eigen::MatrixXd field = P.transpose() * c;                                     // [V x 3]
    bool peaks = true;
    for (size_t j = 0; j < at.size(); ++j) {
        Eigen::Index where; field.col(j).maxCoeff(&where);
        peaks = peaks && where == at[j];
    }
    EXPECT(peaks, "atom_synthesis_peaks_at_its_vertex");

    const Eigen::MatrixXd nrm = hodgeAtoms(P, kind, mass, lowpass, at, AtomType::Normal), co = hodgeAtoms(P, kind, mass, lowpass, at, AtomType::Coexact);
    double exactMax = 0;
    for (int k = 0; k < K; ++k) if (kind(k) == 0) exactMax = std::max(exactMax, co.row(k).cwiseAbs().maxCoeff());
    EXPECT(nrm == co && exactMax == 0.0 && co.norm() > 0, "normal and coexact atoms share the coexact modes' coefficients");

    bool refused = false;
    try { hodgeAtoms(P, kind, mass, lowpass, {V}, AtomType::Exact); } catch (const std::invalid_argument&) { refused = true; }
    EXPECT(refused, "a vertex outside the surface is refused");
    std::cout << (failures ? "FAILED\n" : "OK\n");
    return failures ? 1 : 0;
}
