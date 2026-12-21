#pragma once
// nxr::spectral — THE FLOW READOUT: the one place where the second-order flow of a weighted cross-spectrum is read through a readout, and split into travel and
// rotation, for every flow (the sensor surface's field coordinates, the source mapping's composed kernel, the connectome's tiles). PURE MATHS: arrays in, arrays out;
// nothing here knows a file, a chunk, a subject or where a readout came from.
//
//   pairFlow                per pair (p, q) of readouts U_p, U_q [components V x columns] the second-order readings of a cross-spectrum C = Y Yᴴ [columns x columns], summed
//                           over the components: power per vertex Re(U_p,v conj(C) U_q,vᵀ); per pair of vertices (tail, tip) the sum U_p,tail conj(C) U_q,tipᵀ = Σ conj(z_tail) z_tip
//                           over the draws (its imaginary part is the phase current; its real part the in-phase sum, which a normalised flow reads); and, when the pairs are
//                           a mesh's edges and its sharp operator is given, the phase current per vertex Im(U_p,v conj(C) (grad U_q)_vᵀ) (3 components), the gradient never
//                           formed (sharp acts on each vertex's own edges). Readouts: the sensor surface's synthesis Psi diag(h_q); a composed source kernel; tile averages.
//                           Order: the cheaper of conj(C) U_qᵀ (dense) and conj(Y) (Yᵀ U_qᵀ) (factored: when Y has fewer than half as many draws as columns), once per band
//   timeCellPairFlow        one chunk's weighted spectrum (an atom's gains applied) back in time through one readout, summed over the cells of a level of the time line:
//                           per cell the power, the pair sums Σ conj(z_tail) z_tip (real and imaginary) and, with a sharp operator, the vertex phase current
//                           Σ Im(conj(z_v) (grad z)_v) = sharp of the edge sums (one band: Im(conj(z_v) z_v) = 0). Cells are anchored at the line's sample 0
//                           (cell c holds the line's samples [c cellSamples, (c + 1) cellSamples)); a cell the chunk's edge cuts is returned with its sample count,
//                           its other part in the neighbouring chunk (the caller adds them). Order (compose first): the readout applied to the atom's bins before the
//                           inverse transform when it has fewer rows (components V) than the spectrum's columns, else the inverse transform on the columns first.
//                           The per-sample products are never held beyond one cell
//   takeWholeCells          the cells of a line streamed chunk by chunk (in line order): a chunk's cells added to the cell carried from the previous chunk; the cells now
//                           whole (cellSamples samples) returned, a cell this chunk's end cuts carried to the next; a cell no chunk completes (the line's ends) never
//                           returned (whole cells only: the reference's N // L segments)
//   flowSplit               an edge current [E x m] split on the STORED Hodge-Dirac edge rows: its coefficients (projectOneForm: inner products, no solve), the travel
//                           potential Σ_exact (c / mu) mode and the rotation stream Σ_coexact (c / mu) mode (the 1/mu gain: the full Poisson split when the basis is
//                           complete), its ⋆1 energy; and, when a remainder split is given, the part beyond the kept modes split by sparse solves (a cortex)
//   OneFormRemainderSplit   the part of a 1-form beyond the kept modes (the remainder, w minus its synthesis from its mode coefficients) split by sparse Poisson solves:
//                           its potential (d0ᵀ ⋆1 d0 alpha = d0ᵀ ⋆1 r: Neumann on an open surface) and its stream (the 2-form potential beta with
//                           d1 ⋆1⁻¹ d1ᵀ ⋆2 beta = d1 r: Dirichlet on an open surface), drawn at the vertices as `coexactStream` draws a mode's
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <cstdint>
#include <vector>

#include "nxr/spectral_geometry/intrinsic_forms.h"

namespace nxr::spectral {

/** The remainder's split, the two sparse systems factored once. `split` takes a 1-form remainder [E] and returns its potential and stream at the vertices. The potential
 *  (Neumann: defined up to a constant) has its mass-weighted mean removed; so has the stream on a closed surface (defined up to a constant there). On an open surface
 *  (an edge with one face) the stream is Dirichlet, zero beyond the rim, and its values are kept as solved: removing a mean would move its rim off zero. */
class OneFormRemainderSplit {
public:
  explicit OneFormRemainderSplit(const IntrinsicComplex& complex);
  struct Parts { Eigen::VectorXd potential, stream; };
  Parts split(const Eigen::VectorXd& remainder) const;
  /** every column of `remainder` [E x m] at once: one solve of each factored system with a matrix of right-hand sides; potential and stream [V x m] */
  void split(const Eigen::MatrixXd& remainder, Eigen::MatrixXd& potential, Eigen::MatrixXd& stream) const;
private:
  const IntrinsicComplex* complex_;
  bool open_ = false;   // an edge with one face: the stream is Dirichlet, its values kept
  Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> vertexLaplacian_, faceLaplacian_;
};

struct PairFlow {
  Eigen::MatrixXd power;                       // [V x bands²] pair p bands + q
  Eigen::MatrixXd pairReal, pairImaginary;     // [P x bands²] Re and Im of Σ conj(z_tail) z_tip; the imaginary part is the phase current (travel tail -> tip gives < 0)
  Eigen::MatrixXd vertexCurrent;               // [3V x bands²] rows 3 v + component; empty when no sharp operator is given
};
/** `weightedColumns` Y [columns x draws] (the cross-spectrum is Y Yᴴ, a sum), `readouts` each [components V x columns] component-major (rows c V + v), `pairs` [P x 2] flat
 *  (tail, tip), `sharpWeights` [3V x P] (sharpOperator, only when the pairs are the complex's edges) or null. Throws std::invalid_argument on sizes that disagree. */
PairFlow pairFlow(const Eigen::MatrixXcd& weightedColumns, const std::vector<Eigen::MatrixXd>& readouts, int components, const std::vector<std::int32_t>& pairs,
                  const Eigen::SparseMatrix<double>* sharpWeights);

struct TimeCellPairFlow {
  std::int64_t firstCell = 0;                  // the line's cell index of column 0
  Eigen::MatrixXd power;                       // [V x cells]
  Eigen::MatrixXd pairReal, pairImaginary;     // [P x cells] Σ_c Σ_t Re, Im of conj(z_tail) z_tip
  Eigen::MatrixXd vertexCurrent;               // [3V x cells], empty without a sharp operator
  std::vector<std::int64_t> samples;           // [cells] the samples of this chunk in each cell
};
/** `weightedSpectrum` [columns x bins] (the bins [firstBin, firstBin + bins) of a transform of `transformSamples`), the chunk's own samples [ownFirst, ownFirst + ownSamples)
 *  of that transform, which are the line's samples [lineFirst, lineFirst + ownSamples); `readout` [components V x columns] component-major; `pairs` [P x 2] flat (tail, tip);
 *  `sharpWeights` [3V x P] or null. Throws std::invalid_argument on sizes that disagree. */
TimeCellPairFlow timeCellPairFlow(const Eigen::MatrixXcd& weightedSpectrum, std::int64_t firstBin, std::int64_t transformSamples, std::int64_t ownFirst, std::int64_t ownSamples,
                                  std::int64_t lineFirst, std::int64_t cellSamples, const Eigen::MatrixXd& readout, int components, const std::vector<std::int32_t>& pairs,
                                  const Eigen::SparseMatrix<double>* sharpWeights);

/** THE SAME FOR SEVERAL READOUTS OF ONE WEIGHTED SPECTRUM (an atom and its bands): one inverse transform of the spectrum's columns, shared by every readout; each
 *  readout applied over its own non-zero columns only (a band's modes), as real x real products on the real and imaginary parts. One result a readout, in order:
 *  equal to timeCellPairFlow with that readout (to rounding), except that pairReal is left EMPTY (the phase current is the imaginary part; nothing reads the real). */
std::vector<TimeCellPairFlow> timeCellPairFlows(const Eigen::MatrixXcd& weightedSpectrum, std::int64_t firstBin, std::int64_t transformSamples, std::int64_t ownFirst,
                                                std::int64_t ownSamples, std::int64_t lineFirst, std::int64_t cellSamples, const std::vector<Eigen::MatrixXd>& readouts,
                                                int components, const std::vector<std::int32_t>& pairs, const Eigen::SparseMatrix<double>* sharpWeights);

/** `carried` the cell carried so far (empty at the start: power with no columns), updated; `part` one chunk's timeCellPairFlow, the chunks in line order.
 *  Returns the whole cells now complete, contiguous from their firstCell (none: no columns). */
TimeCellPairFlow takeWholeCells(TimeCellPairFlow& carried, const TimeCellPairFlow& part, std::int64_t cellSamples);

struct FlowSplit {
  Eigen::MatrixXd coefficients;                          // [M x m] on the stored edge rows (exact: travel; coexact: rotation)
  Eigen::MatrixXd potential, stream;                     // [V x m]
  Eigen::MatrixXd remainderPotential, remainderStream;   // [V x m], empty unless a remainder split is given
  Eigen::VectorXd flowEnergy, remainderEnergy;           // [m] ⋆1 energies; remainderEnergy empty unless a remainder split is given
};
/** `edgeCurrent` [E x m]; `remainderSplit` null when the modes are complete (a sensor surface) or the remainder is not wanted. */
FlowSplit flowSplit(const IntrinsicComplex& complex, const Modes& modes, const Eigen::MatrixXd& edgeCurrent, const OneFormRemainderSplit* remainderSplit);

}  // namespace nxr::spectral
