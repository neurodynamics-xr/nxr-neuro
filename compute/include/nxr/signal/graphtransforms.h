#pragma once
// nxr::spectral::graphtransforms: the transforms of a field on a self-adjoint operator, and the response a bank designs and a transform applies.
//
// PURE MATHS: arrays and operators in, arrays out; no file I/O, no mesh. The EIGEN route (exact, through the operator's modes: gft and igft, Rheome's graphtransform.eigen) and the CHEBYSHEV route (a
// polynomial of the pencil (L, M), no eigenvectors: chebyshev, Rheome's graphtransform.chebyshev). The banks that design the responses (graphfilterbank.h) include this header.
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <complex>
#include <functional>
#include <memory>
#include <vector>

namespace nxr::spectral::graphtransforms {

using Gain = std::function<double(double)>;   // g(λ), real, for one scalar λ

// ── the transforms ───────────────────────────────────────────────────────────────────────────────────────────────────────

/** EXACT: the operator's modes. Φ is mass-orthonormal (Φᵀ B Φ = I; Parseval depends on it). Empty `mass` = identity. */
struct EigenTransform {
    Eigen::MatrixXd phi;                 // [n × K]
    Eigen::VectorXd lambda;              // [K]
    Eigen::SparseMatrix<double> mass;    // B, [n × n] (0 × 0: identity)
};
/** The eigenspectrum, the spatial equivalent of the FFT (Rheome's graphtransform.eigen: gft and igft).
 *  gft: field → one coefficient per mode, C = Φᵀ B F  [K × nT]; igft: C → field, F = Φ C  [n × nT].
 *  Φ mass-orthonormal ⇒ Parseval: ‖C‖² = Fᵀ B F, and igft(gft(F)) is F's projection onto the K modes (F itself when K = n).
 *  Trailing time/trial columns pass through. Complex fields (e.g. one FFT bin per column) are transformed part by part. */
Eigen::MatrixXd gft(const EigenTransform& t, const Eigen::MatrixXd& F);
Eigen::MatrixXcd gft(const EigenTransform& t, const Eigen::MatrixXcd& F);
Eigen::MatrixXd igft(const EigenTransform& t, const Eigen::MatrixXd& C);
Eigen::MatrixXcd igft(const EigenTransform& t, const Eigen::MatrixXcd& C);

/** THE ANALYSIS OF UNIT IMPULSES on the modes, without forming them: column j is the coefficients of the delta at `vertices[j]`, Φᵀ B δ_v = P(:, v) · m_v,
 *  with `modeRows` = Φᵀ [K × n] (mode-major, one row a mode) and `mass` the diagonal of B [n]. An ATOM of a bank member is this, weighted by the member's gains
 *  (the analysis of an impulse; its synthesis Φ (g ⊙ ·) is the atom on the cells). Throws std::invalid_argument on sizes that disagree or a vertex outside [0, n). */
Eigen::MatrixXd impulses(const Eigen::MatrixXd& modeRows, const Eigen::VectorXd& mass, const std::vector<int>& vertices);

/** THE COMPLETE MODES OF A SMALL OPERATOR by a dense generalized eigensolve of (L, M) (λ clamped at 0): the exact spectral form where no modes are stored and the
 *  operator is small (a test's reference; at most `maxRows` rows, 4096 by default: refused above, naming the size). A stored package is read, never this.
 *  `clampAtZero` (default): λ below 0 is rounding noise of a positive semi-definite pencil and is set to 0; false keeps the eigenvalues as solved (a signed pencil). Ascending order.
 *  The one dense generalized eigensolve of the library (the eigenproblem's verification path calls it). Throws std::runtime_error when the solver does not converge. */
EigenTransform denseEigenTransform(const Eigen::SparseMatrix<double>& L, const Eigen::SparseMatrix<double>& mass, Eigen::Index maxRows = 4096, bool clampAtZero = true);

/** POLYNOMIAL: g(L) as a Chebyshev series in M⁻¹L on [0, λmax] by Clenshaw recursion; no eigenvectors. Factors the mass once. */
class ChebyshevOperator {
public:
    /** L: the stiffness, [n × n]; `mass`: M (0 × 0 = identity; else SPD, factored by Cholesky). lmax ≤ 0: estimated (Lanczos × 1.01).
     *  λmax MUST bound the operator's whole spectrum — a smaller value makes the series diverge; one below 0.99 of a cheap
     *  estimate throws. `order` is the series degree (Rheome default 40). */
    ChebyshevOperator(const Eigen::SparseMatrix<double>& L, const Eigen::SparseMatrix<double>& mass = {}, double lmax = 0, int order = 40);
    /** A SIGNED SPECTRUM (an indefinite L, e.g. the Hodge–Dirac stiffness, spectrum ±μ): the series on [−b, b], b = `bound` (≤ 0: estimated, |λ|max by
     *  Lanczos, power iteration when it fails, × 1.01). The same rules for a bound below the spectrum as above. */
    static ChebyshevOperator symmetric(const Eigen::SparseMatrix<double>& L, const Eigen::SparseMatrix<double>& mass = {}, double bound = 0, int order = 40);
    ~ChebyshevOperator();
    ChebyshevOperator(ChebyshevOperator&&) noexcept;
    ChebyshevOperator& operator=(ChebyshevOperator&&) noexcept;
    int rows() const;
    double lmax() const;     // the interval's upper end
    double lower() const;    // the interval's lower end: 0, or −lmax() for a symmetric operator
    int order() const;
    /** M⁻¹L Y: one application of the operator the series is in (a sparse product and the mass solve) */
    Eigen::MatrixXd apply(const Eigen::MatrixXd& Y) const;
    friend Eigen::MatrixXd chebyshev(const ChebyshevOperator& op, const Gain& g, const Eigen::MatrixXd& X);
private:
    struct Impl; std::unique_ptr<Impl> p_;
};

/** g(M⁻¹L) X (Rheome's graphtransform.chebyshev). The complex overload applies the real operator to the real and imaginary parts apart. */
Eigen::MatrixXd chebyshev(const ChebyshevOperator& op, const Gain& g, const Eigen::MatrixXd& X);
Eigen::MatrixXcd chebyshev(const ChebyshevOperator& op, const Gain& g, const Eigen::MatrixXcd& X);

/** How `estimateLmax` solves: an operator of at most `exactBelow` rows is solved whole (dense); larger ones by Lanczos with at most `maxIterations` restarts to the relative
 *  tolerance `tolerance`. The defaults are the filterbank's (a bound the Chebyshev series must not undershoot); the eigensolver asks for a coarse scale of its shift
 *  ({0, 300, 1e-2}: Lanczos always, a loose tolerance). */
struct LmaxOptions { Eigen::Index exactBelow = 40; int maxIterations = 500; double tolerance = 1e-4; };
/** Largest eigenvalue of the pencil (L, M) by Lanczos (Spectra), as MATLAB's eigs(L, M, 1, 'largestabs'); tolerance 1e-4. 0 on failure. THE one estimate: an empty `mass` is the identity. */
double estimateLmax(const Eigen::SparseMatrix<double>& L, const Eigen::SparseMatrix<double>& mass = {}, const LmaxOptions& options = {});

/** The Chebyshev coefficients of g on [0, lmax] at order+1 Chebyshev nodes (Rheome's graphtransform.chebyshev; c₀ halved). */
Eigen::VectorXd chebyshevCoefficients(const Gain& g, double lmax, int order);
/** The same on [lower, upper] (a signed spectrum): the coefficients of g(· + lower) on [0, upper − lower]. */
Eigen::VectorXd chebyshevCoefficients(const Gain& g, double lower, double upper, int order);
/** THE ONE RECURRENCE (Clenshaw) of a series Σ c_k T_k(x̃) on [lower, upper], x̃ = (2 A − (lower + upper)) / (upper − lower), A applied by `apply` (one sparse
 *  product and the mass solve a step; no modes). Every Chebyshev route (a gain of the pencil, the session's form `chebyshev`) runs it. */
Eigen::MatrixXd chebyshevSeries(const std::function<Eigen::MatrixXd(const Eigen::MatrixXd&)>& apply, const Eigen::VectorXd& coefficients, double lower, double upper,
                                const Eigen::MatrixXd& X);
/** The series Σ c_k T_k(2λ/lmax − 1) at λ (Clenshaw). */
double chebyshevEval(const Eigen::VectorXd& c, double lmax, double lambda);

/** How well the series of degree `order` stands for the gain g on [0, λmax]: the largest |g(λ) − Σ c_k T_k| over `samples` points. A narrow band at a fine level of a
 *  large mesh needs a high order (the gain is nearly a spike on [0, λmax]): the caller checks this before trusting a polynomial band. */
double chebyshevError(const Gain& g, double lmax, int order, int samples = 4096);

}  // namespace nxr::spectral::graphtransforms
