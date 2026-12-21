// nxr::geometry::normalize — M-orthonormalise a basis (U' M U = I): Cholesky whitening, with an eigen-decomposition fallback. Generic linear algebra: arrays and a mass matrix in, an array out.
#include "nxr/linear_algebra/normalize.h"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <iostream>

namespace nxr::geometry {

Eigen::MatrixXd normalize(
    const Eigen::MatrixXd& U,
    const Eigen::SparseMatrix<double>& M
) {
    int k = static_cast<int>(U.cols());

    // Step 1: Gram matrix G = U' * M * U (k x k)
    Eigen::MatrixXd MU = M * U;
    Eigen::MatrixXd G = U.transpose() * MU;
    // Symmetrize for numerical safety
    G = (G + G.transpose()) * 0.5;

    Eigen::MatrixXd U_norm = U;

    // Step 2: Try Cholesky decomposition (fast path)
    Eigen::LLT<Eigen::MatrixXd> llt(G);
    if (llt.info() == Eigen::Success) {
        // G = R'R where R is upper triangular
        // U_new = U * R^{-1}
        Eigen::MatrixXd R = llt.matrixU();
        U_norm = U * R.inverse();
    } else {
        // Step 3: Fallback — eigen-decomposition based sqrt inverse
        std::cout << "[normalize] Cholesky failed, using eigen fallback" << std::endl;

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(G);
        Eigen::VectorXd s = eig.eigenvalues();
        Eigen::MatrixXd Q = eig.eigenvectors();

        double smax = s.maxCoeff();
        if (smax <= 0) {
            std::cerr << "[normalize] WARNING: Gram matrix not positive. Returning unchanged." << std::endl;
            return U;
        }

        // Clamp small/negative eigenvalues (tol = 1e-12 * max)
        double tol = 1e-12 * smax;
        for (int i = 0; i < s.size(); i++) {
            if (s(i) < tol) s(i) = tol;
        }

        // G^{-1/2} = Q * diag(1/sqrt(s)) * Q'
        Eigen::VectorXd invSqrtS = s.array().sqrt().inverse().matrix();
        Eigen::MatrixXd invSqrtG = Q * invSqrtS.asDiagonal() * Q.transpose();

        U_norm = U * invSqrtG;
    }

    // Step 4: Sanity check
    Eigen::MatrixXd check = U_norm.transpose() * (M * U_norm);
    double err = (check - Eigen::MatrixXd::Identity(k, k)).norm();
    if (err > 1e-8 * std::max(1, k)) {
        std::cerr << "[normalize] WARNING: Frobenius error = " << err
                  << " (threshold " << 1e-8 * std::max(1, k) << ")" << std::endl;
    } else {
        std::cout << "[normalize] M-orthonormality verified: ||U'MU - I||_F = "
                  << err << std::endl;
    }

    return U_norm;
}

} // namespace nxr::geometry
