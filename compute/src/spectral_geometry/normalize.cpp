#include "nxr/geometry/mesh.h"
#include "nxr/exterior_calculus/dec.h"
#include "nxr/spectral_geometry/dirac.h"
#include "nxr/exterior_calculus/laplacians.h"
#include "nxr/spectral_geometry/eigen.h"
#include "nxr/spectral_geometry/fields.h"
#include <vector>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <iostream>
#include <cmath>

namespace nxr::geometry {

EigenResult removeDC(const EigenResult& result, int* nRemoved, double relTol) {
    if (nRemoved) *nRemoved = 0;
    if (result.k == 0) return result;

    // The null space: every mode with |λ| <= relTol · max|λ| (one per connected component for a Laplacian; the relative Dirac's
    // constant quaternions are 4-fold). Nothing is removed when no mode is that small (e.g. a window away from zero).
    const double scale = result.eigenvalues.head(result.k).cwiseAbs().maxCoeff();
    std::vector<char> drop(result.k, 0);
    int nDrop = 0;
    for (int i = 0; i < result.k; i++)
        if (std::abs(result.eigenvalues(i)) <= relTol * scale) { drop[i] = 1; ++nDrop; }
    if (nRemoved) *nRemoved = nDrop;
    if (nDrop == 0) return result;

    std::cout << "[removeDC] Removing " << nDrop << " null-space mode(s) (|λ| <= " << relTol << " · max|λ|)" << std::endl;

    EigenResult out;
    out.k = result.k - nDrop;
    out.nConverged = result.nConverged;
    out.eigenvalues.resize(out.k);
    out.eigenvectors.resize(result.eigenvectors.rows(), out.k);
    const bool hasKind = result.kind.size() == result.k;
    if (hasKind) out.kind.resize(out.k);

    int j = 0;
    for (int i = 0; i < result.k; i++) {
        if (drop[i]) continue;
        out.eigenvalues(j) = result.eigenvalues(i);
        out.eigenvectors.col(j) = result.eigenvectors.col(i);
        if (hasKind) out.kind(j) = result.kind(i);
        j++;
    }

    return out;
}

} // namespace nxr::geometry