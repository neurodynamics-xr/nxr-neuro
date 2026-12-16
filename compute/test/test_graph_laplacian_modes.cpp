// THE GRAPH LAPLACIAN'S EIGENVECTORS ARE THE STORED HODGE-DIRAC MODES' VERTEX ROWS (nothing new is stored for them). On a small weighted graph with a cycle and a pendant
// vertex (5 vertices, 6 edges, one component): every exact mode's 0-form rows, times sqrt 2, are an eigenvector of the weighted graph Laplacian L = Bᵀ ⋆1 B in the metric ⋆0
// (L psi = mu² ⋆0 psi, psiᵀ ⋆0 psi = 1); the cycle modes' 0-form rows are zero; with the constant (left out of the solve, one per component) the exact modes' vertex rows
// complete the vertex space: V = exact + components, and the whole set is ⋆0-orthonormal, as the generalized eigensolve of L gives it.
#include <cmath>
#include <cstdio>
#include <vector>

#include <Eigen/Dense>

#include "check.h"
#include "nxr/spectral_geometry/tile_network.h"

using namespace nxr::spectral;

int main() {
  const std::vector<std::int32_t> edges{0, 1, 1, 2, 2, 0, 2, 3, 3, 4, 1, 3};
  const std::int64_t V = 5, E = 6;
  Eigen::VectorXd star0(V), star1(E);
  star0 << 1.0, 2.0, 0.5, 1.5, 1.0;
  star1 << 1.0, 0.7, 2.0, 1.3, 0.4, 0.9;
  const GraphModes m = graphHodgeDirac(edges, V, star0, star1, 1e-10);
  Eigen::MatrixXd B = Eigen::MatrixXd::Zero(E, V);
  for (std::int64_t e = 0; e < E; ++e) { B(e, edges[2 * e]) -= 1; B(e, edges[2 * e + 1]) += 1; }
  const Eigen::MatrixXd L = B.transpose() * star1.asDiagonal() * B;
  const std::int64_t K = m.mu.size(), exact = K - m.cycles;
  CHECK(m.components == 1 && m.cycles == E - V + 1 && exact + m.components == V);
  double residual = 0, cycleRows = 0;
  Eigen::MatrixXd basis(V, exact + 1);
  basis.col(0) = Eigen::VectorXd::Ones(V) / std::sqrt(star0.sum());          // the constant, ⋆0-normalised (eigenvalue 0)
  for (std::int64_t k = 0, j = 1; k < K; ++k) {
    const Eigen::VectorXd psi = std::sqrt(2.0) * m.forms.block(0, k, V, 1);
    if (m.kind[static_cast<std::size_t>(k)] != 0) { cycleRows = std::max(cycleRows, psi.cwiseAbs().maxCoeff()); continue; }
    residual = std::max(residual, (L * psi - m.mu(k) * m.mu(k) * star0.asDiagonal() * psi).norm() / std::max(1.0, m.mu(k) * m.mu(k)));
    basis.col(j++) = psi;
  }
  const double orthonormal = (basis.transpose() * star0.asDiagonal() * basis - Eigen::MatrixXd::Identity(exact + 1, exact + 1)).cwiseAbs().maxCoeff();
  std::printf("  %lld exact + 1 constant = %lld vertices; L psi = mu^2 *0 psi residual %.2g; cycle modes' vertex rows %.2g; *0-orthonormal to %.2g\n",
              static_cast<long long>(exact), static_cast<long long>(V), residual, cycleRows, orthonormal);
  CHECK(residual < 1e-10 && cycleRows == 0 && orthonormal < 1e-10);
  return nxrtest::finish("test_graph_laplacian_modes");
}
