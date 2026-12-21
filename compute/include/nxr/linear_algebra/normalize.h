#pragma once
// M-orthonormalise a basis: U' * M * U = I. Generic linear algebra (moved from spectral_geometry/eigen.h with the same name and namespace).
#include <Eigen/Dense>
#include <Eigen/Sparse>

namespace nxr::geometry {

/**
 * M-orthonormalize an eigenvector basis: U' * M * U = I.
 * Cholesky-whitening fast path with eigen-decomposition fallback.
 * Typically called via `eigensolve(..., normalize=true)`; this standalone
 * entry point is for transforming pre-computed bases (e.g. arriving
 * from MATLAB / Python).
 */
Eigen::MatrixXd normalize(
    const Eigen::MatrixXd& U,
    const Eigen::SparseMatrix<double>& M
);

} // namespace nxr::geometry
