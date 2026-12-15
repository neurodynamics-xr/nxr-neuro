#include "nxr/spectral/surface/hodge_atoms.h"

#include <stdexcept>
#include <string>

#include "nxr/spectral/shapes.h"
#include "nxr/spectral/surface/graphtransforms.h"

namespace nxr::spectral {

// An atom is the analysis of an impulse: the deltas' coefficients on the modes (graphtransforms::impulses), weighted by the member's gains and by the
// Hodge split's gain, the indicator of the type's mode kind (shapes::kindIndicator).
Eigen::MatrixXd hodgeAtoms(const Eigen::MatrixXd& P, const Eigen::VectorXd& kind, const Eigen::VectorXd& mass, const Eigen::VectorXd& gains,
                           const std::vector<int>& vertices, AtomType type) {
    const Eigen::Index K = P.rows(), V = P.cols();
    if (kind.size() != K || gains.size() != K)
        throw std::invalid_argument("hodgeAtoms: P has " + std::to_string(K) + " modes; kind has " + std::to_string(kind.size()) + " and gains " + std::to_string(gains.size()));
    if (mass.size() != V) throw std::invalid_argument("hodgeAtoms: P has " + std::to_string(V) + " vertices; mass has " + std::to_string(mass.size()));
    for (const int v : vertices)
        if (v < 0 || v >= V) throw std::invalid_argument("hodgeAtoms: vertex " + std::to_string(v) + " outside [0, " + std::to_string(V) + ")");
    for (Eigen::Index k = 0; k < K; ++k)
        if (kind(k) != 0 && kind(k) != 2) throw std::invalid_argument("hodgeAtoms: mode " + std::to_string(k) + " has kind " + std::to_string(kind(k)) + " (0 exact or 2 coexact)");
    const double keep = type == AtomType::Exact ? 0.0 : 2.0;
    Eigen::VectorXd rowGain(K);                                                         // the member's gain on the type's modes, 0 elsewhere
    for (Eigen::Index k = 0; k < K; ++k) rowGain(k) = shapes::kindIndicator(kind(k), keep) * gains(k);
    return rowGain.asDiagonal() * graphtransforms::impulses(P, mass, vertices);
}

}  // namespace nxr::spectral
