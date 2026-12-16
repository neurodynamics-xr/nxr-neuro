#pragma once
// nxr::spectral — THE VECTOR (HODGE–DIRAC) WAVELET ATOM: a graph filterbank member localized at a vertex, of one current type, written as mode coefficients.
//
//   hodgeAtoms(P, kind, mass, gains, vertices, type)  ->  C [K x J]: column j = gains ⊙ P(:, v_j) · mass(v_j) on the modes of the type's kind, 0 on the others.
//
// The ANALYSIS OF AN IMPULSE (graphtransforms::impulses: the delta at v, a unit density there, on the modes), weighted by one member's gain g(μ²) and by the Hodge split's gain
// (shapes::kindIndicator: the modes of one kind): the scalar graph wavelet's analysis, kept to the modes of one kind.
//   Exact:   the exact modes (kind 0): a tangent current up the gradient of a bump at v (the 1-form parts of the coefficients).
//   Coexact: the coexact modes (kind 2): a tangent current rotating round v (the 1-form parts).
//   Normal:  the coexact modes (kind 2) too: the normal current through the 2-form parts, as currentDipoles and hodgeWeights read it (intrinsic_forms.h:
//            "the normal current in the coexact modes' 2-form parts"). Normal and coexact atoms share their coefficients; which dipoles they make is the reader's
//            choice of part (the normal or the tangential operator of currentDipoles).
// P [K x V] is the solve's vertex potentials, mode-major, as hodgeWeights takes them: an exact mode's 0-form part, a coexact mode's 2-form part at the vertices
// (vertexDensity), so that m_v P(k, v) is the analysis of the 0-form (exact) or the 2-form (coexact) delta at v. Throws std::invalid_argument on sizes that disagree,
// a vertex outside [0, V) or a kind other than 0 or 2.
#include <Eigen/Dense>
#include <vector>

namespace nxr::spectral {

enum class AtomType { Normal, Exact, Coexact };

Eigen::MatrixXd hodgeAtoms(const Eigen::MatrixXd& P, const Eigen::VectorXd& kind, const Eigen::VectorXd& mass, const Eigen::VectorXd& gains,
                           const std::vector<int>& vertices, AtomType type);

}  // namespace nxr::spectral
