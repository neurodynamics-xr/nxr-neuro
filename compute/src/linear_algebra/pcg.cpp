#include "nxr/linear_algebra/pcg.h"
#include "nxr/core/parallel.h"

#include <cmath>

namespace nxr::optimisation {

using Eigen::VectorXd;

void PcgPreconditioner::build(const Eigen::SparseMatrix<double>& matrix, PcgOptions::Preconditioner kind) {
    kind_ = kind;
    if (kind_ == PcgOptions::Preconditioner::Ldlt) { ldlt_.analyzePattern(matrix); ldlt_.factorize(matrix); }
    else ic_.compute(matrix);
    built_ = true;
}

VectorXd PcgPreconditioner::solve(const VectorXd& r) const {
    return kind_ == PcgOptions::Preconditioner::Ldlt ? VectorXd(ldlt_.solve(r)) : VectorXd(ic_.solve(r));
}

std::int64_t PcgPreconditioner::nonZeros() const {
    if (!built_) return 0;
    return kind_ == PcgOptions::Preconditioner::Ldlt ? static_cast<std::int64_t>(ldlt_.matrixL().nestedExpression().nonZeros()) : static_cast<std::int64_t>(ic_.matrixL().nonZeros());
}

VectorXd pcg(const Eigen::SparseMatrix<double>& A, const VectorXd& b, const VectorXd& x0, const PcgPreconditioner& precond, const PcgOptions& o, PcgInfo* info) {
    VectorXd x = x0.size() == b.size() ? x0 : VectorXd::Zero(b.size());
    const double bn = b.norm();
    PcgInfo pi;
    if (!(bn > 0)) { x.setZero(); pi.residual = 0; }
    else {
        VectorXd r = b - A * x, z = precond.solve(r), p = z;
        double rz = r.dot(z);
        while (r.norm() > o.tolerance * bn && pi.iterations < o.maxIterations) {
            const VectorXd Ap = A * p;
            const double pAp = p.dot(Ap);
            if (!(pAp > 0)) break;
            const double a = rz / pAp;
            x += a * p; r -= a * Ap;
            z = precond.solve(r);
            const double rz2 = r.dot(z);
            p = z + (rz2 / rz) * p; rz = rz2;
            ++pi.iterations;
        }
        pi.residual = r.norm() / bn;
        pi.converged = pi.residual <= o.tolerance;
    }
    if (info) *info = pi;
    return x;
}

std::vector<double> pcgMatrixFree(const PcgMatrixFree& system, const std::vector<double>& b, const PcgOptions& o, PcgInfo* info) {
    const std::int64_t n = static_cast<std::int64_t>(b.size());
    const int threads = core::processThreads();
    std::vector<double> x(b.size(), 0.0), r(b), z(b.size()), d(b.size()), q(b.size());
    PcgInfo pi;
    const double bnorm = std::sqrt(system.dot(b, b));
    if (bnorm == 0) {
        pi.residual = 0;
        if (info) *info = pi;
        return x;
    }
    system.precondition(r, z);
    d = z;
    double rz = system.dot(r, z);
    double rnorm = bnorm;
    int it = 0;
    for (; it < o.maxIterations && rnorm > o.tolerance * bnorm; ++it) {
        system.apply(d, q);
        const double alpha = rz / system.dot(d, q);
        core::forRanges(n, threads, [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t p = begin; p < end; ++p) {
                x[static_cast<std::size_t>(p)] += alpha * d[static_cast<std::size_t>(p)];
                r[static_cast<std::size_t>(p)] -= alpha * q[static_cast<std::size_t>(p)];
            }
        });
        system.precondition(r, z);
        const double rzNew = system.dot(r, z);
        const double beta = rzNew / rz;
        rz = rzNew;
        core::forRanges(n, threads, [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t p = begin; p < end; ++p) d[static_cast<std::size_t>(p)] = z[static_cast<std::size_t>(p)] + beta * d[static_cast<std::size_t>(p)];
        });
        rnorm = std::sqrt(system.dot(r, r));
    }
    pi.iterations = it;
    pi.residual = rnorm / bnorm;
    pi.converged = pi.residual <= o.tolerance;
    if (info) *info = pi;
    return x;
}

}  // namespace nxr::optimisation
