// normalize (linear_algebra/normalize.h): the M-orthonormalisation U' M U = I of a basis, on synthetic cases with exact answers.
// A diagonal mass M = diag(4, 1) and columns u1 = (1, 0), u2 = (0, 3): their M-norms are 2 and 3, so the result is (1/2, 0) and (0, 1) exactly. A non-orthogonal pair
// (1, 0) and (1, 1) under M = I gives the Cholesky (Gram-Schmidt) basis (1, 0) and (0, 1).
#include <cmath>
#include <iostream>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include "nxr/linear_algebra/normalize.h"

static int failures = 0;
#define EXPECT(cond, msg) do { if (cond) std::cout << "  [PASS] " << msg << "\n"; else { std::cout << "  [FAIL] " << msg << "\n"; ++failures; } } while (0)

int main() {
  {
    Eigen::MatrixXd U(2, 2);
    U << 1, 0, 0, 3;
    Eigen::SparseMatrix<double> M(2, 2);
    M.insert(0, 0) = 4.0;
    M.insert(1, 1) = 1.0;
    const Eigen::MatrixXd V = nxr::geometry::normalize(U, M);
    Eigen::MatrixXd expected(2, 2);
    expected << 0.5, 0, 0, 1;
    EXPECT((V - expected).cwiseAbs().maxCoeff() < 1e-14, "diagonal mass: the columns divided by their M-norms (1/2 and 1)");
  }
  {
    Eigen::MatrixXd U(2, 2);
    U << 1, 1, 0, 1;
    Eigen::SparseMatrix<double> M(2, 2);
    M.setIdentity();
    const Eigen::MatrixXd V = nxr::geometry::normalize(U, M);
    EXPECT((V - Eigen::MatrixXd::Identity(2, 2)).cwiseAbs().maxCoeff() < 1e-14, "identity mass: the Cholesky whitening of (1,0), (1,1) is the identity");
    EXPECT((V.transpose() * V - Eigen::MatrixXd::Identity(2, 2)).cwiseAbs().maxCoeff() < 1e-14, "V' M V = I");
  }
  if (failures) { std::cout << "test_m_orthonormalise: " << failures << " FAILED\n"; return 1; }
  std::cout << "test_m_orthonormalise: all passed\n";
  return 0;
}
