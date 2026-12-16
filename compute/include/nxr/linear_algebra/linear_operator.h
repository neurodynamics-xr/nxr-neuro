#pragma once
// nxr::operators::LinearOperator — THE OPERATOR TYPE of the compute library: a linear map between two SPACES (a manifold, a cell key, a value type, optionally the
// members of a selection, and the METRIC of the space: a Hodge star or mass, or the identity), that applies itself to a block of fields at once, knows its ADJOINT in
// those metrics, its declared INVERSE (if any), its structure and its cost a column. What an operator IS (its form) and how it is applied are one object; executors
// other than this one (a GPU) read the same description.
//
//   apply(X)            [domain size x columns] -> [codomain size x columns]: every column at once (columns are a chunk's samples, a span's bins, a level's cells)
//   transposeApply(Y)   the Euclidean Aᴴ Y (the conjugate transpose; for a map that is only real-linear, its adjoint for the real inner product Re xᴴy)
//   adjoint(Y)          the METRIC adjoint A* = M_domain⁻¹ Aᴴ M_codomain: <A x, y>_codomain = <x, A* y>_domain. With the stars, d0* = ⋆0⁻¹ d0ᵀ ⋆1 (minus the
//                       divergence). An adjoint is never stored: it is computed from the form and the two metrics.
//   inverse()           only where DECLARED, with its kind: exact, left (B A = I), right (A B = I), regularised (B A is a resolution operator, not I)
//   H(), T()            the adjoint and the plain transpose as operators (views, nothing copied)
//
// FORMS (what an operator is; each has apply, transposeApply and a cost): identity, dense, sparse, diagonal (gains), restriction and embedding (the members of a
// selection), low rank (U Vᴴ), factored inverse (a stored Cholesky factor: a solve), prolongation (a grid's coarse cells to its fine ones; its adjoint in the cells'
// stars is the mass-weighted mean), and the combinators compose, sum, scaled, vertical and horizontal stack, block diagonal and Kronecker (A ⊗ B applied as A X Bᵀ,
// never formed). The forms on transforms (Fourier, filterbank analysis and synthesis, mode analysis and synthesis, Chebyshev polynomials) wrap the signal toolbox's
// code and are made in nxr/spectral_geometry/linear_forms.h; a stored operator row is read into its form by the pipelines' face (nxr/pipelines/face.h, `linear`).
//
// FUSION (fuse): a composition is simplified, exactly, by its forms' rules (a product of gains is one gain; a restriction of a matrix is its rows; restriction then
// embedding of one selection is the identity; dense or sparse products formed when that is cheaper a column; a Kronecker or block-diagonal product factor by factor;
// low rank pushed into its thin factor; the transforms' rules in linear_forms.h). Each rule is tested to give what the unfused chain gives.
//
// CHECKS: dotTest (in the metrics; real parts for a map that is only real-linear), inverseCheck (by kind) and structureCheck (the tags that can be checked), run on
// random synthetic blocks.
//
// PURE MATHS: arrays in, arrays out; no file, no subject.
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <complex>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace nxr::operators {

// shortcut: every block is complex double (a real field is its real part); float32 and real-only blocks are the executors' choice when they are added.
using Block = Eigen::MatrixXcd;
using Sparse = Eigen::SparseMatrix<double>;   // THE sparse type of the compute library (the stored csr / csc layouts are read into it)

enum class ValueType { real, complex };

/** THE METRIC of a space: identity (no metric given), a diagonal (a Hodge star, a lumped mass, the frequency line's Parseval weights), a sparse symmetric
 *  positive definite mass (factored once), or made from others (the block diagonal of stacked spaces, the Kronecker product of a product's factors). */
struct Metric {
  enum class Kind { diagonal, sparse, block_diagonal, kronecker };
  Kind kind = Kind::diagonal;
  Eigen::VectorXd values;                                            // diagonal
  Sparse mass;                                                       // sparse
  std::shared_ptr<const Eigen::SimplicialLDLT<Sparse>> factor;       // sparse: factored once
  std::vector<std::shared_ptr<const Metric>> parts;                  // block diagonal, kronecker (first, second): a null part is the identity
  std::vector<std::int64_t> sizes;                                   // the parts' sizes
  static std::shared_ptr<const Metric> diagonal(Eigen::VectorXd values);
  static std::shared_ptr<const Metric> sparse(Sparse mass);
  static std::shared_ptr<const Metric> blockDiagonal(std::vector<std::shared_ptr<const Metric>> parts, std::vector<std::int64_t> sizes);
  static std::shared_ptr<const Metric> kronecker(std::shared_ptr<const Metric> first, std::int64_t firstSize, std::shared_ptr<const Metric> second, std::int64_t secondSize);
};
using MetricRef = std::shared_ptr<const Metric>;   // null: the identity
/** M x and M⁻¹ x (a null metric: x) */
Block metricApply(const MetricRef& metric, const Block& x);
Block metricSolve(const MetricRef& metric, const Block& x);

/** What an operator acts on. Two spaces are the same when manifold, cells, value type, selection, size and metric agree (a metric by identity, a diagonal by value). */
struct Space {
  std::string manifold;               // the manifold's id or name; a product's factors joined by ","
  std::string cells = "0";            // its cell key (D92): "0" vertices or samples, "1" edges, "2" faces, "0+1+2" the stacked complex; a product's joined by ","
  ValueType value = ValueType::real;
  std::optional<std::string> within;  // the selection whose members the space is (none: all of the manifold's cells)
  std::int64_t size = 0;
  MetricRef metric;                   // null: identity
  bool sameAs(const Space& other) const;
  std::string describe() const;
};

enum class Structure : std::uint32_t {
  square = 1u << 0, self_adjoint = 1u << 1, positive_definite = 1u << 2, diagonal = 1u << 3, sparse = 1u << 4, dense = 1u << 5, low_rank = 1u << 6,
  block_diagonal = 1u << 7, kronecker = 1u << 8, factored = 1u << 9,
  orthogonal = 1u << 10,          // A* A = I in the metrics (an isometry; with A A* = I too when it is square)
  tight_frame = 1u << 11, projector = 1u << 12, algorithm = 1u << 13, polynomial = 1u << 14,
  real_linear_only = 1u << 15,    // linear over the reals only (a real field to a spectrum): the dot test compares real parts
  identity = 1u << 16
};
using Structures = std::uint32_t;
inline Structures operator|(Structure a, Structure b) { return static_cast<Structures>(a) | static_cast<Structures>(b); }
inline Structures operator|(Structures a, Structure b) { return a | static_cast<Structures>(b); }
std::vector<std::string> structureNames(Structures s);

/** never "adjoint": an adjoint is computed, not declared */
enum class InverseKind { exact, left, right, regularised };
const char* inverseKindName(InverseKind k);

/** a column's cost: arithmetic operations, and the bytes alive while it is applied (input, output and every intermediate): the memory plan's input */
struct Cost {
  double operations = 0;
  double bytes = 0;
};

class LinearOperator;

/** WHAT A FORM HOLDS, for an executor other than this one (the serialised description an executor such as WebGPU runs: nxr/session/describe.h): its words
 *  and numbers, its arrays (real, complex, or indices; a matrix column-major as Eigen holds it) and, among its numbers, its own PARAMETERS (a filter's
 *  centre and width), which an executor binds as uniforms. A combinator's operators are its `children()`. Nothing is computed for it. */
struct FormParts {
  std::map<std::string, std::string> words;
  std::map<std::string, double> numbers;
  std::map<std::string, Eigen::MatrixXd> real;
  std::map<std::string, Eigen::MatrixXcd> complex;
  std::map<std::string, std::vector<std::int64_t>> indices;
  std::vector<std::string> parameters;
};

/** WHAT AN OPERATOR IS. A new form implements apply and transposeApply on blocks and its cost; it may give a cheaper metric adjoint, its fusion rules and its explicit
 *  matrix (for the generic dense and sparse rules). */
class Form {
 public:
  virtual ~Form() = default;
  virtual std::string name() const = 0;
  virtual Block apply(const Block& x) const = 0;
  virtual Block transposeApply(const Block& y) const = 0;
  virtual Cost cost(const LinearOperator& self) const = 0;
  /** the metric adjoint when the form knows it exactly and more cheaply than M_d⁻¹ Aᴴ M_c (combinators, self-adjoint forms) */
  virtual std::optional<Block> adjoint(const LinearOperator&, const Block&) const { return std::nullopt; }
  /** this ∘ inner as ONE operator, when a rule of this form applies; nothing otherwise */
  virtual std::optional<LinearOperator> fuseAfter(const LinearOperator& self, const LinearOperator& inner, std::vector<std::string>* record) const;
  /** the operators it is made of (a combinator's), and the same combinator over others (fusion inside it) */
  virtual std::vector<LinearOperator> children() const { return {}; }
  virtual std::optional<LinearOperator> withChildren(const LinearOperator& self, const std::vector<LinearOperator>& children) const;
  /** an explicit matrix, when the form holds one (dense: real or complex; sparse) */
  virtual const Eigen::MatrixXd* realMatrix() const { return nullptr; }
  virtual const Eigen::MatrixXcd* complexMatrix() const { return nullptr; }
  virtual const Sparse* sparseMatrix() const { return nullptr; }
  virtual const Eigen::VectorXcd* diagonalValues() const { return nullptr; }
  /** what it holds, for another executor (FormParts); the default: an explicit matrix or gains when the form holds one, else nothing */
  virtual FormParts parts() const;
};

/** THE OPERATOR: immutable, shared, cheap to copy (a handle to its form). */
class LinearOperator {
 public:
  LinearOperator(std::shared_ptr<const Form> form, Space domain, Space codomain, Structures structure = 0);
  const Space& domain() const { return domain_; }
  const Space& codomain() const { return codomain_; }
  Structures structure() const { return structure_; }
  bool has(Structure s) const { return (structure_ & static_cast<Structures>(s)) != 0; }
  const Form& form() const { return *form_; }
  const std::shared_ptr<const Form>& formPointer() const { return form_; }

  /** [domain size x columns] -> [codomain size x columns]; std::invalid_argument when the rows are not the domain's size */
  Block apply(const Block& x) const;
  Block transposeApply(const Block& y) const;
  Block adjoint(const Block& y) const;
  LinearOperator H() const;
  LinearOperator T() const;

  std::optional<LinearOperator> inverse() const;
  std::optional<InverseKind> inverseKind() const;
  /** the same operator with an inverse declared (a dual frame, a stored pseudo-inverse, a factor): checked by inverseCheck, never guessed */
  LinearOperator withInverse(const LinearOperator& inverse, InverseKind kind) const;
  LinearOperator withStructure(Structures added) const;

  /** a column's operations and bytes */
  Cost cost() const { return form_->cost(*this); }

 private:
  std::shared_ptr<const Form> form_;
  Space domain_, codomain_;
  Structures structure_ = 0;
  std::shared_ptr<const LinearOperator> inverse_;
  std::optional<InverseKind> inverse_kind_;
};

// ── the forms ───────────────────────────────────────────────────────────────────────────────────────────────────────────

LinearOperator identity(const Space& space);
/** a matrix [codomain size x domain size], real or complex */
LinearOperator dense(Eigen::MatrixXd matrix, const Space& domain, const Space& codomain);
LinearOperator dense(Eigen::MatrixXcd matrix, const Space& domain, const Space& codomain);
LinearOperator sparse(Sparse matrix, const Space& domain, const Space& codomain);
/** gains on one space (a filter's gains on the bins, a star, gains on the eigenvalues); an exact inverse declared when no gain is zero */
LinearOperator diagonal(Eigen::VectorXcd gains, const Space& space);
LinearOperator diagonal(const Eigen::VectorXd& gains, const Space& space);
/** the members of a selection (indices into the space, in order) kept: its space is the members (`within` = selection), its metric the full one's restricted.
 *  The embedding (zero elsewhere) is its right inverse */
LinearOperator restriction(const Space& space, const std::vector<std::int64_t>& members, const std::string& selection);
LinearOperator embedding(const Space& space, const std::vector<std::int64_t>& members, const std::string& selection);
/** the same, the selection given by a LABELLING (a code per cell of the space) and the codes chosen: the members are the cells whose code is chosen, in order.
 *  The operator carries the labelling and the codes, so an executor binds the labelling once and the chosen code as a uniform (nxr/session/describe.h) */
LinearOperator restrictionOfCodes(const Space& space, const std::vector<std::int64_t>& labels, const std::vector<std::int64_t>& codes, const std::string& selection);
LinearOperator embeddingOfCodes(const Space& space, const std::vector<std::int64_t>& labels, const std::vector<std::int64_t>& codes, const std::string& selection);
/** U Vᴴ: U [codomain x rank], V [domain x rank] */
LinearOperator lowRank(Eigen::MatrixXcd U, Eigen::MatrixXcd V, const Space& domain, const Space& codomain);
/** A⁻¹ applied by a solve with the Cholesky factor of a symmetric positive definite A (the factor type of nxr/exterior_calculus/factorization.h); its inverse, A, declared exact */
LinearOperator factoredInverse(const Sparse& A, const Space& space);
/** a grid's PROLONGATION P [fine cells x coarse cells] (0/1: each fine cell takes its coarse cell's value; grid::expansionOperator(coarse, fine, "mean")).
 *  The spaces carry the cells' stars (grid::Level::star0); P's metric adjoint is then the mass-weighted mean ⋆0_c⁻¹ Pᵀ ⋆0_f, declared its left inverse.
 *  Refused (std::invalid_argument) when the coarse star is not the sum of its fine cells' (P would not be an isometry) */
LinearOperator prolongation(const Sparse& P, const Space& coarse, const Space& fine);

// ── the combinators (lazy: nothing is formed; fuse() forms what is cheaper formed) ───────────────────────────────────────────

/** outer ∘ inner; refused when inner's codomain is not outer's domain */
LinearOperator compose(const LinearOperator& outer, const LinearOperator& inner);
/** a chain, outermost first */
LinearOperator compose(const std::vector<LinearOperator>& chain);
LinearOperator sum(const LinearOperator& a, const LinearOperator& b);
LinearOperator scaled(std::complex<double> factor, const LinearOperator& a);
/** [A; B; ...]: one domain, the codomains stacked (a block-diagonal metric) */
LinearOperator verticalStack(const std::vector<LinearOperator>& parts);
/** [A B ...]: one codomain, the domains stacked */
LinearOperator horizontalStack(const std::vector<LinearOperator>& parts);
LinearOperator blockDiagonal(const std::vector<LinearOperator>& parts);
/** first ⊗ second on a product whose FIRST factor varies fastest (a column of the block is X [first x second] stored column-major): applied as First X Secondᵀ */
LinearOperator kronecker(const LinearOperator& first, const LinearOperator& second);

/** THE FUSION of an expression: its compositions simplified by the forms' rules, exactly; `record` receives one line a rule applied */
LinearOperator fuse(const LinearOperator& op, std::vector<std::string>* record = nullptr);

// ── the checks (on random synthetic blocks) ────────────────────────────────────────────────────────────────────────────

/** a random block on a space: real parts only on a real space */
Block randomBlock(const Space& space, std::int64_t columns, unsigned seed);
/** the inner product of a space (its metric), summed over the columns: Σ xᴴ M y */
std::complex<double> inner(const Space& space, const Block& x, const Block& y);

struct DotTest {
  std::complex<double> forward, adjoint;   // <A x, y>_codomain, <x, A* y>_domain
  double error = 0;                        // |forward − adjoint| / (‖A x‖ ‖y‖) in the metrics
  bool passed = false;
};
/** the dot test in the metrics; tolerance relative to the norms (real parts for a map that is only real-linear) */
DotTest dotTest(const LinearOperator& op, std::int64_t columns = 3, unsigned seed = 7, double tolerance = 1e-10);

struct InverseCheck {
  InverseKind kind = InverseKind::exact;
  double error = 0;          // exact: max of ‖B A x − x‖/‖x‖ and ‖A B y − y‖/‖y‖; left: ‖B A x − x‖/‖x‖; right: ‖A B y − y‖/‖y‖; regularised: ‖B A x − x‖/‖x‖ (reported only)
  bool passed = false;       // regularised: always true (a resolution is reported, not passed or failed)
};
/** std::invalid_argument when no inverse is declared */
InverseCheck inverseCheck(const LinearOperator& op, std::int64_t columns = 3, unsigned seed = 11, double tolerance = 1e-9);

/** the declared tags that can be checked: self_adjoint (A x = A* x), projector (A A x = A x), orthogonal (A* A x = x); the worst relative error */
struct StructureCheck {
  double error = 0;
  bool passed = true;
  std::vector<std::string> checked;
};
StructureCheck structureCheck(const LinearOperator& op, std::int64_t columns = 3, unsigned seed = 13, double tolerance = 1e-9);

/** the largest relative difference between two operators on random blocks of the domain (a fusion against its unfused chain) */
double difference(const LinearOperator& a, const LinearOperator& b, std::int64_t columns = 3, unsigned seed = 17);

}  // namespace nxr::operators
