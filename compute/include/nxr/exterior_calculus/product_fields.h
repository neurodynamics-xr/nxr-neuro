#pragma once
// nxr::geometry::product — A FIELD ON A PRODUCT M x N x R AND THE PRODUCT'S OPERATORS on it, in each of its representations, never forming the dense field.
// PURE MATHS: arrays in, arrays out. M and N are the two PAIRED factors (a cross-spectrum: the same manifold twice); R the REST (frequency bins, atoms, time
// cells, or several of them flattened), carried through unchanged.
//
// ONE FIELD, THREE REPRESENTATIONS (a property of how the values are held, never a different field):
//   dense      values [K_M x K_N] for each rest cell r                       C_r = values[r]
//   factored   draws: left l_s [K_M], right r_s [K_N] (none: right = left, the field is HERMITIAN by construction), a weight w_s and a rest cell each:
//              C_r = sum over s with rest(s) = r of w_s l_s r_s^H  (C(x, y) = sum w_s l_s(x) conj(r_s(y))). What flow stores: the chunk spectra are the draws
//   in modes   either of the two with a BASIS per paired factor, Phi_M [n_M x K_M] (real; none: the cells themselves): C = Phi_M (coefficients) Phi_N^T
//
// THE OPERATORS (proposed rows of the operations library; costs with n cells, K coefficients, D draws, R rest cells, P pairs, E edges):
//   swap                    L-E14  (swap C)(x, y) = C(y, x): factored l <- conj(r), r <- conj(l) (Hermitian: the draws conjugated), O(K D); dense: transposes
//   diagonal                L-M41  the pullback to the diagonal, C(x, x): the power when C is a cross-spectrum. Factored: the readout z = Phi l once, then sum w |z|^2,
//                                  O(n K D); dense in modes: diag(Phi A Phi^T), O(n K^2 R)
//   pairs                   L-M42  C at listed pairs (x, y): factored O(n K D + P D); dense in modes O(n K^2 R + P K R)
//   nearDiagonalPairs       L-M42  the pairs within `rings` edges of the diagonal (a breadth-first search on the edges; both orders, the diagonal included)
//   transverseDerivative    L-D12  the phase current j_e = Im[(d (x) 1) C](e, tail) = Im C(tip, tail) = Im sum w conj(z_tail) z_tip: for u = A e^(i theta),
//                                  A^2 sin(theta_tip - theta_tail) = A^2 d theta to first order (travel from tail to tip gives j < 0). A Hermitian field's diagonal is
//                                  real, so either end of the edge stands for the diagonal. O(n K D + E D)
//   separableGain           L-E15  g(lambda_a, lambda_b) = h_M(lambda_a) h_N(lambda_b) on the coefficients: factored l <- h_M l, r <- h_N r (stays factored), O(K D)
//   gain                    L-E15  any g [K_M x K_N]: the coefficients made dense once (O(K^2 D)), then multiplied
//   productLaplacian        L-E13  (Laplacian_M (x) 1 + 1 (x) Laplacian_N) on the coefficients of an eigenbasis: the gain lambda_a + lambda_b; factored exactly as
//                                  (Lambda l) r^H + l (Lambda r)^H (twice the draws), O(K D)
//   productEigenvalues      L-E13  the product's eigenvalues lambda_a + lambda_b [K_M x K_N] (first fastest) from the factors' stored ones: nothing solved
//   reduceRest                     a level of the rest (an atom's weighting of the bins: C_m = sum over r of g_m(r)^2 C_r, L-ME04 / L-M15): factored, each draw's
//                                  weight times g^2 for every member whose gain at its rest cell is not 0
// std::invalid_argument with the reason for arrays that do not fit.
#include <complex>
#include <cstdint>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Sparse>

namespace nxr::geometry::product {

using MatrixXcd = Eigen::MatrixXcd;

struct ProductField {
  enum class Storage { dense, factored };
  Storage storage = Storage::factored;
  std::int64_t rest = 1;                       // R
  Eigen::MatrixXd leftBasis, rightBasis;       // [n_M x K_M], [n_N x K_N]; empty: the coefficients are the cells' values
  // dense
  std::vector<MatrixXcd> values;               // [R] of [K_M x K_N]
  // factored
  MatrixXcd left, right;                       // [K_M x D], [K_N x D]; right empty: right = left (Hermitian)
  Eigen::VectorXd weights;                     // [D]
  std::vector<std::int64_t> restOf;            // [D] each draw's rest cell

  bool hermitian() const { return storage == Storage::factored && right.size() == 0; }
  Eigen::Index leftCoefficients() const;       // K_M
  Eigen::Index rightCoefficients() const;      // K_N
  Eigen::Index leftCells() const;              // n_M (K_M without a basis)
  Eigen::Index rightCells() const;             // n_N
  Eigen::Index draws() const { return storage == Storage::factored ? left.cols() : 0; }
};

/** a dense field: one [K_M x K_N] slice a rest cell */
ProductField denseField(std::vector<MatrixXcd> values);
/** a factored field: draws `left` [K_M x D], `right` [K_N x D] (empty: Hermitian), `weights` [D] (empty: 1 each), `restOf` [D] (empty: rest cell 0 each), `rest` cells */
ProductField factoredField(MatrixXcd left, MatrixXcd right, Eigen::VectorXd weights, std::vector<std::int64_t> restOf, std::int64_t rest);
/** the same field read through a basis per paired factor (each [cells x coefficients], real; empty: none) */
ProductField withBases(ProductField field, Eigen::MatrixXd leftBasis, Eigen::MatrixXd rightBasis);

/** THE DENSE VALUES on the cells (through the bases), one [n_M x n_N] a rest cell: small fields only (tests, sensors), the caller decides */
std::vector<MatrixXcd> denseValues(const ProductField& field);

ProductField swap(const ProductField& field);
/** whether swap(C) = conj(C) to `tolerance` (relative to the largest value): a factored field without a right part is so by construction */
bool isHermitian(const ProductField& field, double tolerance);

/** [n x R]: C(x, x, r). The paired factors must be the same (same cells, same basis) */
MatrixXcd diagonal(const ProductField& field);
/** [P x R]: C(first, second, r) at `pairs` [P x 2] flat (first, second) */
MatrixXcd pairs(const ProductField& field, const std::vector<std::int32_t>& pairs);
/** the pairs (x, y) of vertices within `rings` edges of each other (both orders; (x, x) included), from `edges` [E x 2] flat over `nVertices`, ascending in x then y */
std::vector<std::int32_t> nearDiagonalPairs(std::int64_t nVertices, const std::vector<std::int32_t>& edges, int rings);
/** [E x R]: the phase current on the oriented edges `edges` [E x 2] flat (tail, tip): Im C(tip, tail) */
Eigen::MatrixXd transverseDerivative(const ProductField& field, const std::vector<std::int32_t>& edges);

/** THE READS OF EVERY PAIR OF BANDS of a Hermitian factored field (rest 1, with a basis): the separable gain h_q on the first factor and h_p on the second (L-E15), read on the
 *  diagonal (L-M41) and as the phase current (L-D12), for every pair (p, q) of the `gains` [Q x K]: power [n x Q^2] (real) and current [E x Q^2], pair (p, q) in column p Q + q.
 *  Each band's readout z_q = Phi diag(h_q) l is made ONCE (Q of them, O(Q n K D)); a pair is then O((n + E) D). Equal to separableGain then diagonal / transverseDerivative, a pair at a time. */
struct BandPairReads {
  Eigen::MatrixXd power;              // [n x Q^2] Re C_pq(x, x)
  Eigen::MatrixXd current;            // [E x Q^2] Im C_pq(tip, tail) on each oriented edge
  Eigen::MatrixXd diagonalImaginary;  // [n x Q^2] Im C_pq(x, x): zero for a pair of one band, not for two
  Eigen::MatrixXd reverseCurrent;     // [E x Q^2] Im C_pq(tail, tip)
  Eigen::MatrixXd pairReal;           // [E x Q^2] Re C_pq(tip, tail)
};
/** THE READS OF EVERY PAIR OF READOUTS of a Hermitian factored field of one rest cell (`field` holds the draws on the COEFFICIENTS, no basis): for readouts U_p [components V x K],
 *  component-major (rows c V + v: a vector-valued read-out is a basis on the cells (component, vertex), the product's cells), the pair (p, q) is the field read through U_q on the first
 *  factor and U_p on the second, summed over the components, on the diagonal (power, diagonalImaginary) and at the listed `pairs` [P x 2] flat (tail, tip): current = Im and pairReal =
 *  Re of C_pq(tip, tail), reverseCurrent = Im C_pq(tail, tip). Column p Q + q. `vertexReads` false leaves diagonalImaginary and reverseCurrent empty. ORDER (compose first): each readout
 *  applied to the draws, O(R c V K D) then O((V + P) c D) a pair, when D < K / 2; else the coefficients' dense cross-spectrum formed once, O(K^2 D), and each pair read through the
 *  readouts, O(R K^2 c V) then O((V + P) c K) a pair: the order of fewer multiplications is taken. The readouts are real, so every product is real arithmetic (the draws' real and
 *  imaginary parts side by side; the dense form's real part Re C and imaginary part Im C apart), and only the parts the reads need are formed: `reads` names them (power and pairReal
 *  read the real part, current and the vertex reads the imaginary part); the reads not named are left empty. */
enum PairRead : unsigned { kPowerRead = 1, kCurrentRead = 2, kPairRealRead = 4, kEveryPairRead = 7 };
BandPairReads readPairs(const ProductField& field, const std::vector<Eigen::MatrixXd>& readouts, int components, const std::vector<std::int32_t>& pairs, bool vertexReads,
                        unsigned reads = kEveryPairRead);
BandPairReads bandPairs(const ProductField& field, const Eigen::MatrixXd& gains, const std::vector<std::int32_t>& edges);
/** THE PHASE CURRENT AT THE VERTICES of every pair from its reads and the sharp operator `sharpWeights` [3n x E] (each edge's weights on a vertex's three components; a vertex reads
 *  only its own edges): sum over edges of sharp(v, e) (Im C(v, tip_e) - Im C(v, tail_e)), which at a vertex that is the tail is Im C(tail, tip) - Im C(tail, tail) and at the tip
 *  Im C(tip, tip) - Im C(tip, tail). [3n x Q^2]. For one band this is the sharp operator applied to `current` (the diagonal is real). */
Eigen::MatrixXd vertexPhaseCurrent(const BandPairReads& reads, const std::vector<std::int32_t>& edges, const Eigen::SparseMatrix<double>& sharpWeights);

ProductField separableGain(const ProductField& field, const Eigen::VectorXd& leftGain, const Eigen::VectorXd& rightGain);
/** any gain [K_M x K_N] on the coefficients: the result is dense (in the coefficients) */
ProductField gain(const ProductField& field, const Eigen::MatrixXd& gains);
/** [K_M x K_N]: lambda_a + lambda_b */
Eigen::MatrixXd productEigenvalues(const Eigen::VectorXd& leftEigenvalues, const Eigen::VectorXd& rightEigenvalues);
/** the product Laplacian on the coefficients in the factors' eigenbases (exact: factored stays factored, with twice the draws and no Hermitian shortcut) */
ProductField productLaplacian(const ProductField& field, const Eigen::VectorXd& leftEigenvalues, const Eigen::VectorXd& rightEigenvalues);

/** a level of the rest: `gains` [members x R]; member m's C is the sum over rest cells r of gains(m, r)^2 C_r. Returns the field on `members` rest cells */
ProductField reduceRest(const ProductField& field, const Eigen::MatrixXd& gains);

}  // namespace nxr::geometry::product
