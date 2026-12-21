#pragma once
// nxr::spectral — the spectral geometry toolbox's IMPLEMENTATIONS RUN AS STEPS (nxr/core/operation.h, ArrayCallable): arrays and stated parameters in, arrays out,
// as the library entry's signature declares.
//   L-M01 hodgeDiracEigensolve   the lowest Hodge-Dirac modes of a surface (positive mu), on the cells 0+1+2 of its intrinsic triangulation: mu (the line's
//                                points), lambda = mu^2, the kinds, the stacked Hodge stars the modes are orthonormal under, and the modes [N x K]
//   L-B05 modeAnalysis           the analysis onto the stored modes of a field on the cells of one rank r: sqrt(2) Phi_r^T star_r [K x n_r]
//         modeSynthesis          its synthesis: sqrt(2) Phi_r [n_r x K]
//   L-F02 eigenmode_gain         one real gain of lambda applied to a field on the vertices through the stored modes: the constant and the exact modes at unit
//                                mass norm (mode_spectrum.h), S diag(g(lambda)) R f, the gains on the coefficients of every channel at once
//   L-E10 flow_split             the Hodge split of an edge current on the stored modes (flow_readout.h's flowSplit) and its remainder by the two Poisson solves
// THE FACTOR sqrt(2): the solve stores each mode once, at +mu; its mirror at -mu has the same parts of ranks 0 and 2 and the opposite part of rank 1 (eigen.h). A
// field on one rank is the sum over both, so its coefficients on the stored half, scaled by sqrt(2), and the synthesis scaled by sqrt(2) form the projector onto
// the modes of that rank: the exact modes' sqrt(2) Phi_0 = psi (star0-orthonormal) for vertices, the coexact modes' sqrt(2) Phi_2 = chi for faces.
namespace nxr::spectral {

/** bind this toolbox's implementations into the operations library (once; again does nothing) */
void bindSpectralGeometryImplementations();

}  // namespace nxr::spectral
