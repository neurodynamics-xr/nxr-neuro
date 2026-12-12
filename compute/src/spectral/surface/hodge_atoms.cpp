#include "nxr/spectral/surface/hodge_atoms.h"

#include <stdexcept>
#include <string>

namespace nxr::spectral {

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
    const Eigen::VectorXd rowGain = (kind.array() == keep).select(gains, 0.0);         // the member's gain on the type's modes, 0 elsewhere
    Eigen::VectorXd colMass(static_cast<Eigen::Index>(vertices.size()));
    for (Eigen::Index j = 0; j < colMass.size(); ++j) colMass(j) = mass(vertices[j]);
    return rowGain.asDiagonal() * P(Eigen::all, vertices) * colMass.asDiagonal();     // one gather, scaled on both sides
}

}  // namespace nxr::spectral
