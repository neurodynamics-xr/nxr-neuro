// nxr::spectral::shapes, the gain library, on synthetic points: each family's shapes against their formulas written out here; the by-name evaluation equal to
// the functions; refusals (an unknown shape, a missing or unknown parameter); a bank of one shape (shapeBank) applied through the modes is the shape's filter;
// the atom is the analysis of an impulse (graphtransforms::impulses); the Hodge split's gain (kind indicator times 1/mu).
#include <cmath>
#include <complex>
#include <iostream>
#include <stdexcept>

#include "nxr/signal/shapes.h"
#include "nxr/signal/graphfilterbank.h"
#include "nxr/signal/graphtransforms.h"
#include "nxr/spectral_geometry/graphwavelet.h"

static int failures = 0;
#define EXPECT(cond, msg) do { if (cond) std::cout << "  [PASS] " << msg << "\n"; else { std::cout << "  [FAIL] " << msg << "\n"; ++failures; } } while (0)

namespace g = nxr::spectral::shapes;
using cd = std::complex<double>;

template <class F> bool refuses(F f, const std::string& word) {
  try { f(); } catch (const std::invalid_argument& e) { return std::string(e.what()).find(word) != std::string::npos; }
  return false;
}

int main() {
  std::cout << "test_shapes\n";
  const double pi = 3.14159265358979323846, lam = 2.5, t = 0.3, c = 1.7;
  // diffusion, propagators, Green's functions
  EXPECT(g::heat(lam, t) == std::exp(-(lam * t)) && std::abs(g::resolvent(lam, t) - 1 / (1 + t * lam)) < 1e-16, "heat e^(-t lambda) and the resolvent 1/(1 + t lambda)");
  EXPECT(std::abs(g::wave(lam, t, c) - std::cos(c * std::sqrt(lam) * t)) < 1e-15 && std::abs(g::waveVelocity(lam, t, c) - std::sin(c * std::sqrt(lam) * t) / (c * std::sqrt(lam))) < 1e-15
         && g::waveVelocity(0.0, t, c) == t, "wave cos(t c sqrt(lambda)); its velocity partner sin(t c sqrt(lambda))/(c sqrt(lambda)), t at lambda = 0");
  EXPECT(std::abs(g::dampedWave(lam, t, c, 0.4) - std::exp(-0.4 * t) * std::cos(c * std::sqrt(lam) * t)) < 1e-15 && std::abs(g::kleinGordon(0.0, t, c, 7.0) - std::cos(7.0 * t)) < 1e-15,
         "damped wave; Klein-Gordon: the lambda = 0 mode rings at m");
  EXPECT(std::abs(std::abs(g::schrodinger(lam, t, 1.5)) - 1) < 1e-15, "Schrodinger is unitary");
  EXPECT(g::green(0.0) == 0 && std::abs(g::green(4.0) - 0.25) < 1e-16 && std::abs(g::screened(3.0, 1.0) - 0.25) < 1e-16 && std::abs(g::fractional(4.0, -0.5) - 0.5) < 1e-16
         && g::diracInverse(0.0) == 0 && std::abs(g::diracInverse(-2.0) + 0.5) < 1e-16, "Green 1/lambda (0 on the constant mode), screened, fractional, 1/mu");
  // derivatives
  EXPECT(g::derivative(2.0) == cd(0, 2) && std::abs(g::integral(2.0) - cd(0, -0.5)) < 1e-16 && g::integral(0.0) == cd(0, 0) && std::abs(g::delay(2.0, 0.25) - std::exp(cd(0, -0.5))) < 1e-16,
         "i omega, 1/(i omega), the delay");
  EXPECT(g::quadrature(3.0) == cd(0, -1) && g::quadrature(-3.0) == cd(0, 1) && g::quadrature(0.0) == cd(0, 0) && std::abs(g::leakyIntegrator(2.0, 0.5) - 1.0 / cd(1, 1)) < 1e-16,
         "the quadrature gain -i sign(omega); the leaky integrator");
  // windows
  EXPECT(g::gaussian(3.0, 3.0, 0.5) == 1 && std::abs(g::gaussian(3.5, 3.0, 0.5) - std::exp(-0.5)) < 1e-16 && g::box(3.1, 3.0, 0.4) == 1 && g::box(3.3, 3.0, 0.4) == 0, "gaussian, box");
  EXPECT(g::meyerNu(0.5) == 0.5 && std::abs(g::meyerBand(10.0, 4.0, 24.0, 1.0 / 3.0) - 1.0) < 1e-15 && g::meyerBand(2.0, 8.0, 12.0, 1.0 / 3.0) == 0, "Meyer: nu(1/2) = 1/2, flat inside the band, 0 far below");
  EXPECT(std::abs(g::morletBand(10.0, 8.0, 12.0) - 1) < 1e-15 && std::abs(g::morletBand(12.0, 8.0, 12.0) - 0.5) < 1e-12, "Morlet band: unit peak, half maximum at the band's edge");
  EXPECT(std::abs(g::mexicanHat(7.0, 7.0) - 1) < 1e-15 && g::mexicanHat(0.0, 7.0) == 0 && std::abs(g::mexicanHat(g::mexicanHatReach(7.0, 1e-3), 7.0) - 1e-3) < 1e-12
         && std::abs(g::mexhatScale(lam, t) - lam * t * std::exp(-lam * t)) < 1e-16, "Mexican hat: unit peak at the centre, its reach; the scale form t lambda e^(-t lambda)");
  EXPECT(g::logGabor(0.4, 0.4, 0.55) == 1 && g::logGabor(0.0, 0.4, 0.55) == 0 && g::logGabor(-1.0, 0.4, 0.55) == 0
         && std::abs(g::logGabor(0.4 * 0.55, 0.4, 0.55) - std::exp(-0.5)) < 1e-15 && std::abs(g::logGabor(0.4 / 0.55, 0.4, 0.55) - std::exp(-0.5)) < 1e-15
         && g::gain("log_gabor", Eigen::VectorXd::Constant(1, 0.3), {{"centre", 0.4}, {"kappa", 0.55}})(0) == cd(g::logGabor(0.3, 0.4, 0.55)),
         "log-Gabor: unit peak at the centre, exp(-1/2) one shape factor away on the log axis, 0 at x <= 0, by name");
  EXPECT(g::itersine(0.0) == 1 && g::itersine(1.5) == 0 && std::abs(g::amor(6.0) - 2) < 1e-15 && std::abs(g::bump(5.0) - 2) < 1e-15
         && std::abs(g::morse(std::pow(20.0 / 3.0, 1.0 / 3.0), 20.0, 3.0) - 2) < 1e-12, "itersine, Amor, bump and Morse peaks");
  {   // the unit-energy Gabor atom: its Fourier transform's squared norm over nu > 0 integrates to 1/2 of 2 pi ... checked as the closed form at its centre
    const double s = 0.1, f = 10.0;
    EXPECT(std::abs(g::gaborUnitEnergy(f, s, f) - std::pow(pi * s * s, -0.25) * std::sqrt(2 * pi) * s) < 1e-15 && g::gaborUnitEnergy(-1.0, s, f) == 0, "Gabor unit energy: its peak, 0 at nu <= 0");
  }
  EXPECT(g::kindIndicator(2, 2) == 1 && g::kindIndicator(0, 2) == 0, "the kind indicator");
  // by name
  const Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(9, 0.0, 4.0), y = Eigen::VectorXd::LinSpaced(9, -3.0, 3.0);
  bool same = true;
  for (Eigen::Index i = 0; i < x.size(); ++i) {
    same = same && g::gain("heat", x, {{"t", t}})(i) == cd(g::heat(x(i), t)) && g::gain("meyer_band", x, {{"lo", 1.0}, {"hi", 2.0}, {"half_width", 1.0 / 3.0}})(i) == cd(g::meyerBand(x(i), 1.0, 2.0, 1.0 / 3.0))
           && g::gain("delay", x, {{"tau", 0.2}})(i) == g::delay(x(i), 0.2) && g::gain("matern", x, {{"kappa", 1.0}, {"nu", 0.5}, {"v", 2.0}}, y)(i) == cd(g::matern(x(i), y(i), 1.0, 0.5, 2.0));
  }
  EXPECT(same, "by name: the same numbers as the functions (heat, meyer_band, delay, matern)");
  EXPECT(g::gainShapes().size() >= 37 && g::shape("wave").family == "propagators" && g::shape("quadrature").complex, "the catalogue: every shape with its family");
  EXPECT(refuses([&] { g::gain("nope", x, {}); }, "the shapes:") && refuses([&] { g::gain("heat", x, {}); }, "t") && refuses([&] { g::gain("heat", x, {{"t", 1.0}, {"c", 2.0}}); }, "no parameter c")
         && refuses([&] { g::gainOf("delay", {{"tau", 1.0}}); }, "not a real") && refuses([&] { g::gain("matern", x, {{"kappa", 1.0}, {"nu", 0.5}, {"v", 2.0}}); }, "joint"),
         "refusals: an unknown shape (naming the shapes), a missing or an unknown parameter, a complex shape as a real gain, a joint shape without its frequency");
  {   // a bank of one shape: heat at three times, applied through a small operator's modes, IS e^(-t lambda) on the coefficients
    namespace fb = nxr::spectral::graphfilterbank;
    namespace gt = nxr::spectral::graphtransforms;
    const int n = 6;
    Eigen::SparseMatrix<double> L(n, n), M(n, n);
    for (int i = 0; i < n; ++i) { L.insert(i, i) = 2; L.insert(i, (i + 1) % n) = -1; L.insert(i, (i + n - 1) % n) = -1; M.insert(i, i) = 1.0 + 0.1 * i; }
    const gt::EigenTransform T = gt::denseEigenTransform(L, M);
    const fb::GraphFilterbank bank = fb::shapeBank("heat", {{{"t", 0.1}}, {{"t", 0.5}}, {{"t", 2.0}}});
    Eigen::MatrixXd F = Eigen::MatrixXd::Random(n, 2);
    const auto W = nxr::spectral::gwt(bank, T, F);
    double err = 0;
    const double ts[3] = {0.1, 0.5, 2.0};
    for (int m = 0; m < 3; ++m) {
      const Eigen::VectorXd gk = T.lambda.unaryExpr([&](double l) { return std::exp(-l * ts[m]); });
      err = std::max(err, (W[static_cast<std::size_t>(m)] - T.phi * (gk.asDiagonal() * (T.phi.transpose() * (M * F)))).cwiseAbs().maxCoeff());
    }
    EXPECT(bank.size() == 3 && bank.members[1].shape == "heat" && err < 1e-14 && (nxr::spectral::gwt(bank, 1, T, F) - W[1]).cwiseAbs().maxCoeff() == 0,
           "shapeBank: heat over three times is a bank (the analysis); one member is the filter");
    // the atom: the analysis of an impulse is the delta's coefficients, Phi^T M delta_v
    const Eigen::MatrixXd rows = T.phi.transpose();
    const Eigen::VectorXd mass = Eigen::VectorXd(M.diagonal());
    const Eigen::MatrixXd I = gt::impulses(rows, mass, {2, 4});
    Eigen::MatrixXd D = Eigen::MatrixXd::Zero(n, 2); D(2, 0) = 1; D(4, 1) = 1;
    EXPECT((I - gt::gft(T, D)).cwiseAbs().maxCoeff() < 1e-15 && refuses([&] { gt::impulses(rows, mass, {n}); }, "outside"), "impulses: the analysis of a delta (gft of the impulse), a vertex outside refused");
    EXPECT(refuses([&] { gt::denseEigenTransform(L, M, 4); }, "at most 4"), "denseEigenTransform refuses a large operator");
  }
  std::cout << (failures ? "FAILED" : "all passed") << "\n";
  return failures ? 1 : 0;
}
