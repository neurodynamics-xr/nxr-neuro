// nxr::spectral — the transforms as operators (nxr/spectral_geometry/linear_forms.h): forms that call fourier.h, wavelet.h's spectrum primitives, mode_spectrum.h and
// graphtransforms.h, and nothing else.
#include "nxr/spectral_geometry/linear_forms.h"

#include <cmath>
#include <stdexcept>
#include <utility>

#include "nxr/signal/wavelet.h"

namespace nxr::spectral {

namespace {

using operators::Block;
using operators::Cost;
using operators::Form;
using operators::FormParts;
using operators::LinearOperator;
using operators::Metric;
using operators::Space;
using operators::Structure;
using operators::Structures;
using operators::ValueType;
using cd = std::complex<double>;
constexpr double kComplexBytes = 16;

void need(bool ok, const std::string& what) {
  if (!ok) throw std::invalid_argument("LinearOperator: " + what);
}

double forwardScale(Norm norm, double n) { return norm == Norm::Backward ? 1.0 : norm == Norm::Ortho ? 1.0 / std::sqrt(n) : 1.0 / n; }
double inverseScale(Norm norm, double n) { return norm == Norm::Backward ? 1.0 / n : norm == Norm::Ortho ? 1.0 / std::sqrt(n) : 1.0; }

// the one-sided bins' weights: each interior bin stands for two (itself and its mirror), DC and (n even) Nyquist for one
Eigen::VectorXd oneSidedWeights(std::int64_t n) {
  Eigen::VectorXd w = Eigen::VectorXd::Constant(n / 2 + 1, 2.0);
  w(0) = 1.0;
  if (n % 2 == 0) w(n / 2) = 1.0;
  return w;
}

struct FourierForm : Form {
  std::int64_t n = 0;
  bool real = true, inverse = false;
  Norm norm = Norm::Backward;
  Eigen::VectorXd weights;   // real: the one-sided weights
  std::string name() const override { return inverse ? "inverse_fourier" : "fourier"; }
  FormParts parts() const override {
    FormParts p;
    p.numbers["n"] = static_cast<double>(n);
    p.words["kind"] = real ? "real" : "complex";
    p.words["norm"] = norm == Norm::Backward ? "backward" : norm == Norm::Ortho ? "ortho" : "forward";
    return p;
  }
  Block apply(const Block& x) const override {
    if (!inverse) return real ? rfft(Eigen::MatrixXd(x.real()), 0, norm) : fft(x, 0, norm);
    return real ? Block(irfft(x, static_cast<std::size_t>(n), 0, norm).cast<cd>()) : ifft(x, 0, norm);
  }
  Block transposeApply(const Block& y) const override {
    const double N = static_cast<double>(n);
    if (!inverse) {
      // rfft as a map of the reals: Fᴴ z = s n irfft(z / w) (Re Σ_k z_k e^{2πikt/n} over the one-sided bins); fft: Fᴴ = s n ifft
      if (!real) return forwardScale(norm, N) * N * ifft(y, 0, Norm::Backward);
      const Block z = weights.cast<cd>().cwiseInverse().asDiagonal() * y;
      return Block((forwardScale(norm, N) * N * irfft(z, static_cast<std::size_t>(n), 0, Norm::Backward)).cast<cd>());
    }
    // irfft as a map of the reals: its adjoint is s w ⊙ rfft(y) (unscaled); ifft: s fft
    if (!real) return inverseScale(norm, N) * fft(y, 0, Norm::Backward);
    return inverseScale(norm, N) * (weights.cast<cd>().asDiagonal() * rfft(Eigen::MatrixXd(y.real()), 0, Norm::Backward));
  }
  Cost cost(const LinearOperator& s) const override {
    const double N = static_cast<double>(n);
    return {5.0 * N * std::log2(std::max(N, 2.0)), kComplexBytes * static_cast<double>(s.domain().size + s.codomain().size)};
  }
  std::optional<LinearOperator> fuseAfter(const LinearOperator& self, const LinearOperator& innerOp, std::vector<std::string>* record) const override {
    const auto* f = dynamic_cast<const FourierForm*>(&innerOp.form());
    if (!inverse || !f || f->inverse || f->n != n || f->real != real || f->norm != norm || !innerOp.codomain().sameAs(self.domain())) return std::nullopt;
    if (record) record->push_back("inverse FFT ∘ FFT of one span -> identity");
    return operators::identity(innerOp.domain());
  }
};

// the filterbank's coefficients: [members x grid], time fastest (member m's grid at rows m nfft .. (m + 1) nfft)
struct FilterbankForm : Form {
  std::shared_ptr<const timefilterbank::TimeFilterbank> bank;
  Eigen::MatrixXd gains;   // [bins x members]: the analysis' gains, or the synthesis' (own or dual)
  bool analysis = true;
  std::string name() const override { return analysis ? "filterbank_analysis" : "filterbank_synthesis"; }
  FormParts parts() const override { FormParts p; p.real["gains"] = gains; p.numbers["grid"] = static_cast<double>(grid()); return p; }
  Eigen::Index grid() const { return static_cast<Eigen::Index>(bank->nfft); }
  // spectrum [bins x C] -> coefficients [members nfft x C], each member's gains then one inverse FFT on the grid (scaled by `scale`)
  Block analyse(const Block& s, double scale) const {
    Block out(gains.cols() * grid(), s.cols());
    for (Eigen::Index m = 0; m < gains.cols(); ++m) out.middleRows(m * grid(), grid()) = scale * timefilterbank::filterSpectrum(*bank, gains.col(m), s);
    return out;
  }
  // coefficients -> spectrum: each member's FFT on the grid times its gains, summed (scaled by `scale`)
  Block synthesise(const Block& W, double scale) const {
    Block out = Block::Zero(gains.rows(), W.cols());
    for (Eigen::Index m = 0; m < gains.cols(); ++m)
      out += gains.col(m).cast<cd>().asDiagonal() * timefilterbank::coefficientSpectrum(*bank, W.middleRows(m * grid(), grid()));
    return scale * out;
  }
  // the analysis W = ifft(g s) (1/nfft DFTᴴ): its Euclidean adjoint is g fft(W) / nfft; the synthesis' is nfft ifft(h s)
  Block apply(const Block& x) const override { return analysis ? analyse(x, 1.0) : synthesise(x, 1.0); }
  Block transposeApply(const Block& y) const override {
    const double N = static_cast<double>(grid());
    return analysis ? synthesise(y, 1.0 / N) : analyse(y, N);
  }
  Cost cost(const LinearOperator& s) const override {
    const double N = static_cast<double>(grid()), M = static_cast<double>(gains.cols());
    return {M * (static_cast<double>(gains.rows()) + 5.0 * N * std::log2(std::max(N, 2.0))), kComplexBytes * static_cast<double>(s.domain().size + s.codomain().size + grid())};
  }
  std::optional<LinearOperator> fuseAfter(const LinearOperator& self, const LinearOperator& innerOp, std::vector<std::string>* record) const override {
    const Eigen::VectorXcd* g = innerOp.form().diagonalValues();
    if (!analysis || !g || !innerOp.codomain().sameAs(self.domain()) || g->imag().cwiseAbs().maxCoeff() != 0.0) return std::nullopt;
    if (record) record->push_back("filterbank analysis ∘ gains on its bins -> the bank with its gains multiplied (a band filter fused into the bank)");
    auto f = std::make_shared<FilterbankForm>(*this);
    f->gains = gains.array().colwise() * g->real().array();
    return LinearOperator(f, innerOp.domain(), self.codomain(), self.structure() & static_cast<Structures>(Structure::algorithm));
  }
};

struct ModeForm : Form {
  std::shared_ptr<const ModeAnalysis> modes;
  bool analysis = true;
  std::string name() const override { return analysis ? "mode_analysis" : "mode_synthesis"; }
  const Eigen::MatrixXd& matrix() const { return analysis ? modes->rows : modes->synthesis; }
  Block apply(const Block& x) const override {
    Block out(matrix().rows(), x.cols());
    out.real() = matrix() * x.real();
    out.imag() = matrix() * x.imag();
    return out;
  }
  Block transposeApply(const Block& y) const override {
    Block out(matrix().cols(), y.cols());
    out.real() = matrix().transpose() * y.real();
    out.imag() = matrix().transpose() * y.imag();
    return out;
  }
  Cost cost(const LinearOperator& s) const override {
    return {static_cast<double>(matrix().size()), kComplexBytes * static_cast<double>(s.domain().size + s.codomain().size)};
  }
  const Eigen::MatrixXd* realMatrix() const override { return &matrix(); }
  std::optional<LinearOperator> fuseAfter(const LinearOperator& self, const LinearOperator& innerOp, std::vector<std::string>* record) const override {
    const auto* f = dynamic_cast<const ModeForm*>(&innerOp.form());
    if (!f || f->modes != modes || f->analysis == analysis || !innerOp.codomain().sameAs(self.domain())) return std::nullopt;
    if (analysis) {
      if (!innerOp.has(Structure::orthogonal)) return std::nullopt;   // only under unit_mass is analysis ∘ synthesis the identity
      if (record) record->push_back("mode analysis ∘ mode synthesis of the same modes -> identity");
      return operators::identity(innerOp.domain());
    }
    // synthesis ∘ analysis: the projector onto the modes, kept as the chain it is (forming it would be [V x V])
    if (!self.has(Structure::orthogonal)) return std::nullopt;
    if (record) record->push_back("mode synthesis ∘ mode analysis -> the projector onto the modes (kept as the chain, tagged)");
    return operators::compose(self, innerOp).withStructure(Structure::projector | Structure::self_adjoint);
  }
};

struct PolynomialForm : Form {
  std::shared_ptr<const graphtransforms::ChebyshevOperator> chebyshev;
  graphtransforms::Gain gain;
  operators::MetricRef mass;
  std::string name() const override { return "polynomial"; }
  FormParts parts() const override { FormParts p; p.words["algorithm"] = "a Chebyshev series of an operator"; return p; }
  Block apply(const Block& x) const override { return graphtransforms::chebyshev(*chebyshev, gain, x); }
  // g(M⁻¹L) is self-adjoint in M: its Euclidean transpose is M g(M⁻¹L) M⁻¹
  Block transposeApply(const Block& y) const override { return operators::metricApply(mass, apply(operators::metricSolve(mass, y))); }
  std::optional<Block> adjoint(const LinearOperator&, const Block& y) const override { return apply(y); }
  Cost cost(const LinearOperator& s) const override {
    // shortcut: the recurrence's work is counted as order x rows (the stiffness' nonzeros are not exposed by the Chebyshev operator)
    return {static_cast<double>(chebyshev->order()) * static_cast<double>(chebyshev->rows()), 3 * kComplexBytes * static_cast<double>(s.domain().size)};
  }
};

// a filter: gains of a band shape at the space's coordinates, its band from its centre and width (the parameters an executor binds as uniforms)
struct FilterForm : Form {
  Eigen::VectorXd coordinates;
  std::string shape;
  double centre = 0, width = 0, halfWidth = 0;
  Eigen::VectorXcd gains;
  std::string name() const override { return "filter"; }
  FormParts parts() const override {
    FormParts p;
    p.real["coordinates"] = coordinates;
    p.words["shape"] = shape;
    p.numbers["centre"] = centre;
    p.numbers["width"] = width;
    p.numbers["half_width"] = halfWidth;
    p.parameters = {"centre", "width"};
    return p;
  }
  Block apply(const Block& x) const override { return gains.asDiagonal() * x; }
  Block transposeApply(const Block& y) const override { return gains.conjugate().asDiagonal() * y; }
  Cost cost(const LinearOperator& s) const override { return {6.0, kComplexBytes * static_cast<double>(2 * s.domain().size)}; }
  const Eigen::VectorXcd* diagonalValues() const override { return &gains; }
};

}  // namespace

LinearOperator fourier(const Space& timeLine, const std::string& frequencyLine, Norm norm) {
  need(timeLine.size > 0, "a Fourier transform of an empty span");
  const std::int64_t n = timeLine.size;
  const double N = static_cast<double>(n);
  const double c = 1.0 / (N * forwardScale(norm, N) * forwardScale(norm, N));   // Parseval: <F x, F y> = <x, y> on the time line
  const bool real = timeLine.value == ValueType::real;
  auto forward = std::make_shared<FourierForm>();
  forward->n = n;
  forward->real = real;
  forward->norm = norm;
  Space frequency;
  frequency.manifold = frequencyLine;
  frequency.cells = timeLine.cells;
  frequency.value = ValueType::complex;
  if (real) {
    forward->weights = oneSidedWeights(n);
    frequency.size = n / 2 + 1;
    frequency.metric = Metric::diagonal(c * forward->weights);
  } else {
    frequency.size = n;
    frequency.metric = Metric::diagonal(Eigen::VectorXd::Constant(n, c));
  }
  auto backward = std::make_shared<FourierForm>(*forward);
  backward->inverse = true;
  // an isometry of the time line when that line has no metric of its own; the inverse is one too for the complex transform (irfft drops the imaginary parts of DC and Nyquist)
  Structures s = static_cast<Structures>(Structure::algorithm), sInverse = s;
  if (!timeLine.metric) s |= static_cast<Structures>(Structure::orthogonal);
  if (!timeLine.metric && !real) sInverse |= static_cast<Structures>(Structure::orthogonal);
  const LinearOperator inv(backward, frequency, timeLine, sInverse);
  // irfft ∘ rfft = I; rfft ∘ irfft drops the imaginary parts of DC and Nyquist, so the real transform's inverse is a LEFT inverse; the complex one's is exact
  return LinearOperator(forward, timeLine, frequency, s).withInverse(inv, real ? operators::InverseKind::left : operators::InverseKind::exact);
}

namespace {
LinearOperator filterbankOperator(std::shared_ptr<const timefilterbank::TimeFilterbank> bank, const Space& spectrum, const std::string& coefficients, bool analysis,
                                  bool dual) {
  need(bank != nullptr, "a filterbank operator has a bank");
  auto f = std::make_shared<FilterbankForm>();
  f->bank = bank;
  f->analysis = analysis;
  f->gains = dual ? timefilterbank::dualGains(*bank) : timefilterbank::gains(*bank);
  need(spectrum.size == f->gains.rows() && spectrum.value == ValueType::complex,
       "a filterbank reads the bank's " + std::to_string(f->gains.rows()) + " complex bins, not " + spectrum.describe());
  Space coefficientSpace;
  coefficientSpace.manifold = coefficients;
  coefficientSpace.cells = "0,0";
  coefficientSpace.value = ValueType::complex;
  coefficientSpace.size = f->gains.cols() * static_cast<std::int64_t>(bank->nfft);
  Structures s = static_cast<Structures>(Structure::algorithm);
  if (analysis && timefilterbank::isframetight(*bank)) s |= static_cast<Structures>(Structure::tight_frame);
  return analysis ? LinearOperator(f, spectrum, coefficientSpace, s) : LinearOperator(f, coefficientSpace, spectrum, s);
}
}  // namespace

LinearOperator filterbankAnalysis(std::shared_ptr<const timefilterbank::TimeFilterbank> bank, const Space& spectrum, const std::string& coefficients) {
  const LinearOperator a = filterbankOperator(bank, spectrum, coefficients, true, false);
  return a.withInverse(filterbankOperator(bank, spectrum, coefficients, false, true), operators::InverseKind::left);
}
LinearOperator filterbankSynthesis(std::shared_ptr<const timefilterbank::TimeFilterbank> bank, const Space& spectrum, const std::string& coefficients, bool dual) {
  return filterbankOperator(std::move(bank), spectrum, coefficients, false, dual);
}

namespace {
std::pair<LinearOperator, LinearOperator> modePair(std::shared_ptr<const ModeAnalysis> modes, const Space& surface, const std::string& eigenvalueLine,
                                                   ModeNormalisation normalisation, const std::optional<std::string>& within) {
  need(modes != nullptr, "a mode operator has modes");
  need(modes->rows.cols() == surface.size && modes->synthesis.rows() == surface.size,
       "the modes are on " + std::to_string(modes->rows.cols()) + " vertices, the surface is " + surface.describe());
  Space line;
  line.manifold = eigenvalueLine;
  line.value = surface.value;
  line.size = modes->rows.rows();
  line.within = within;
  auto a = std::make_shared<ModeForm>();
  a->modes = modes;
  a->analysis = true;
  auto s = std::make_shared<ModeForm>();
  s->modes = modes;
  s->analysis = false;
  // unit_mass in the surface's ⋆0: Φ̂ᵀ⋆0Φ̂ = I, so the synthesis is an isometry and the analysis its adjoint
  const bool orthonormal = normalisation == ModeNormalisation::unit_mass;
  LinearOperator A(a, surface, line, static_cast<Structures>(Structure::dense));
  LinearOperator S(s, line, surface, static_cast<Structures>(Structure::dense));
  if (orthonormal) S = S.withStructure(static_cast<Structures>(Structure::orthogonal));
  if (orthonormal) return {A.withInverse(S, operators::InverseKind::right), S.withInverse(A, operators::InverseKind::left)};
  return {A, S};
}
}  // namespace

LinearOperator modeAnalysis(std::shared_ptr<const ModeAnalysis> modes, const Space& surface, const std::string& eigenvalueLine, ModeNormalisation normalisation,
                            const std::optional<std::string>& within) {
  return modePair(std::move(modes), surface, eigenvalueLine, normalisation, within).first;
}
LinearOperator modeSynthesis(std::shared_ptr<const ModeAnalysis> modes, const Space& surface, const std::string& eigenvalueLine, ModeNormalisation normalisation,
                             const std::optional<std::string>& within) {
  return modePair(std::move(modes), surface, eigenvalueLine, normalisation, within).second;
}

LinearOperator polynomial(std::shared_ptr<const graphtransforms::ChebyshevOperator> chebyshev, graphtransforms::Gain gain, const Space& space) {
  need(chebyshev != nullptr && chebyshev->rows() == space.size, "a Chebyshev operator of the space's size (" + space.describe() + ")");
  auto f = std::make_shared<PolynomialForm>();
  f->chebyshev = std::move(chebyshev);
  f->gain = std::move(gain);
  f->mass = space.metric;
  return LinearOperator(f, space, space, Structure::polynomial | Structure::self_adjoint | Structure::algorithm);
}

LinearOperator filter(const Space& space, const Eigen::VectorXd& coordinates, const std::string& shape, double centre, double width, double halfWidth) {
  need(coordinates.size() == space.size, "a filter's coordinates are its space's: " + std::to_string(coordinates.size()) + " for a space of " + std::to_string(space.size));
  need(centre > 0 && width > 0, "a filter's centre and width (octaves) are above 0");
  need(shape == "meyer" || shape == "morlet", "a filter's shape is meyer or morlet, not " + shape);
  auto f = std::make_shared<FilterForm>();
  f->coordinates = coordinates;
  f->shape = shape;
  f->centre = centre;
  f->width = width;
  f->halfWidth = halfWidth;
  const double lo = centre * std::exp2(-width / 2), hi = centre * std::exp2(width / 2);
  timefilterbank::BandShape band;
  band.family = shape;
  band.lo = lo;
  band.hi = hi;
  if (shape == "meyer") band.halfWidth = halfWidth;
  const auto gain = timefilterbank::bandGain(band);
  f->gains.resize(coordinates.size());
  for (Eigen::Index k = 0; k < coordinates.size(); ++k) f->gains[k] = gain(std::fabs(coordinates[k]));
  return LinearOperator(f, space, space, static_cast<Structures>(Structure::diagonal) | Structure::square);
}

}  // namespace nxr::spectral
