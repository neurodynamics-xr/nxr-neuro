#pragma once
// nxr::spectral — THE TRANSFORMS AS OPERATORS: the forms of nxr::operators::LinearOperator (nxr/operators/linear_operator.h) that wrap this toolbox's transforms, so that a
// chain of them is one expression, with its adjoint in the spaces' metrics, its declared inverse and its fusion rules. Nothing is computed here that the wrapped
// functions do not compute.
//
//   fourier              the real FFT of a span (r2c, numpy's rfft) or the complex FFT (c2c) of `fourier.h`, with its inverse declared (irfft: a left inverse, since
//                        rfft ∘ irfft drops the imaginary parts of DC and Nyquist; ifft: exact). The frequency
//                        line's metric is Parseval's (the one-sided bins weighted 1, 2, ..., 2, 1, times 1/(n s²) for the norm's scale s), so the transform is an
//                        isometry of the time line and its adjoint IS its inverse. The real transform is linear over the reals only (its dot test compares real parts).
//   filterbankAnalysis   a time filterbank read from the spectrum on its grid (the bins of `timefilterbank::bins`): each member's gains on the bins, one inverse FFT at the
//                        grid's length (`timefilterbank::filterSpectrum`); the coefficients [members x grid] with time fastest. Its declared left inverse is the DUAL
//                        synthesis (`dualGains`), exact on the bins the bank covers.
//   filterbankSynthesis  coefficients back to the spectrum (`timefilterbank::coefficientSpectrum` and the gains): with the bank's own gains (the frame's adjoint, up to the
//                        grid length) or its dual gains (the canonical dual frame).
//   modeAnalysis         the analysis rows Φ̂ᵀ⋆0 of a surface's modes (`spectral::modeAnalysis`): the surface's field to its coefficients on the eigenvalue line;
//   modeSynthesis        Φ̂, the coefficients back to the surface. Under unit_mass normalisation (Φ̂ᵀ⋆0Φ̂ = I) and the surface's metric ⋆0, the synthesis is an isometry, its
//                        adjoint is the analysis, and the two are each other's inverse (analysis ∘ synthesis = I; synthesis ∘ analysis the projector onto the modes).
//   polynomial           g(M⁻¹L) by its Chebyshev series (`graphtransforms::chebyshev`): self-adjoint in the mass M (the space's metric).
//
// FUSION RULES (each exact, applied by nxr::operators::fuse): inverse FFT ∘ FFT of one span is the identity; a filterbank analysis after gains on its bins is the bank with
// its gains multiplied by them (a band filter fused into the bank); mode analysis ∘ synthesis of the same modes is the identity, synthesis ∘ analysis is kept as the
// projector it is (tagged); mode analysis after a kernel (a dense matrix) is one matrix formed at the smallest size by the generic dense rule.
#include <memory>
#include <string>

#include "nxr/operators/linear_operator.h"
#include "nxr/spectral/line/fourier.h"
#include "nxr/spectral/surface/graphtransforms.h"
#include "nxr/spectral/surface/mode_spectrum.h"
#include "nxr/spectral/line/timefilterbank.h"

namespace nxr::spectral {

/** the FFT of the span `timeLine` (its size n samples; real: rfft to n/2 + 1 bins; complex: fft to n bins) onto the frequency line named `frequencyLine`; its inverse declared */
operators::LinearOperator fourier(const operators::Space& timeLine, const std::string& frequencyLine, Norm norm = Norm::Backward);

/** `spectrum`: the bank's bins (complex, the size of `timefilterbank::bins(bank)`); the coefficients are a product space named `coefficients` [members x nfft] */
operators::LinearOperator filterbankAnalysis(std::shared_ptr<const timefilterbank::TimeFilterbank> bank, const operators::Space& spectrum, const std::string& coefficients);
/** dual = true: the canonical dual (the analysis' left inverse); false: the bank's own gains */
operators::LinearOperator filterbankSynthesis(std::shared_ptr<const timefilterbank::TimeFilterbank> bank, const operators::Space& spectrum, const std::string& coefficients,
                                              bool dual);

/** `surface`: the surface's space (its metric ⋆0); `eigenvalueLine`: the coefficients' line. `normalisation` as the rows were made: unit_mass declares the inverses.
 *  `within`: which of the line's modes the coefficients are, in order (the coefficient space's `within`), when they are not all of them */
operators::LinearOperator modeAnalysis(std::shared_ptr<const ModeAnalysis> modes, const operators::Space& surface, const std::string& eigenvalueLine,
                                       ModeNormalisation normalisation, const std::optional<std::string>& within = std::nullopt);
operators::LinearOperator modeSynthesis(std::shared_ptr<const ModeAnalysis> modes, const operators::Space& surface, const std::string& eigenvalueLine,
                                        ModeNormalisation normalisation, const std::optional<std::string>& within = std::nullopt);

/** g(M⁻¹L) of a Chebyshev operator; `space`'s metric is the operator's mass M (none: identity) */
operators::LinearOperator polynomial(std::shared_ptr<const graphtransforms::ChebyshevOperator> chebyshev, graphtransforms::Gain gain, const operators::Space& space);

/** A FILTER on a space: the gains of a band shape ("meyer", with its transition half-width in octaves; "morlet") at the space's `coordinates` (the bins'
 *  frequencies in Hz, the eigenvalues), its band [lo, hi] = [centre 2^(-width/2), centre 2^(width/2)] (width in octaves). A diagonal whose PARAMETERS
 *  (centre, width) are named in its description: an executor binds them as uniforms, so a new centre reruns the pass with nothing rebuilt. */
operators::LinearOperator filter(const operators::Space& space, const Eigen::VectorXd& coordinates, const std::string& shape, double centre, double width,
                                 double halfWidth = 0.5);

}  // namespace nxr::spectral
