// nxr::spectral::shapes — the gain library (include/nxr/signal/shapes.h). Each formula here is the one the banks, the kernels and the kernel sets
// evaluate; the arithmetic of each is the order it had where it was first written (the time and graph filterbanks, the space-time kernels, the
// kernel sets), so the moved callers give the same numbers.
#include "nxr/signal/shapes.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace nxr::spectral::shapes {
namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kEps = 2.220446049250313e-16;
[[noreturn]] void refuse(const std::string& why) { throw std::invalid_argument("gains: " + why); }
double meyerAngle(double x, double e, double h) { return (kPi / 2) * meyerNu((std::log2(x / e) + h) / (2 * h)); }
}  // namespace

double heat(double lambda, double t) { return std::exp(-(lambda * t)); }
double resolvent(double lambda, double t) { return 1.0 / (1.0 + t * lambda); }

double wave(double lambda, double t, double c) { const double om = c * std::sqrt(std::max(lambda, 0.0)); return std::cos(om * t); }
double waveVelocity(double lambda, double t, double c) {
  const double om = c * std::sqrt(std::max(lambda, 0.0));
  return om > 0 ? std::sin(om * t) / om : t;
}
double dampedWave(double lambda, double t, double c, double beta) { return wave(lambda, t, c) * std::exp(-beta * std::abs(t)); }
double kleinGordon(double lambda, double t, double c, double m) { const double om = std::sqrt(c * c * std::max(lambda, 0.0) + m * m); return std::cos(om * t); }
cd schrodinger(double lambda, double t, double hbar) {
  if (hbar == 0) throw std::invalid_argument("schrodinger: hbar must be nonzero");
  return std::exp(cd(0, -lambda * t / hbar));
}

double green(double lambda) { return lambda > 0 ? 1.0 / lambda : 0.0; }
double screened(double lambda, double kappa) { return 1.0 / (lambda + kappa * kappa); }
double fractional(double lambda, double s) { return s == 0 ? 1.0 : (lambda > 0 ? std::pow(lambda, s) : 0.0); }
double diracInverse(double mu) { return mu != 0 ? 1.0 / mu : 0.0; }

cd derivative(double omega) { return cd(0, omega); }
cd integral(double omega) { return omega != 0 ? 1.0 / cd(0, omega) : cd(0, 0); }
cd delay(double omega, double tau) { return std::exp(cd(0, -omega * tau)); }
cd quadrature(double omega) { return cd(0, omega > 0 ? -1.0 : (omega < 0 ? 1.0 : 0.0)); }
cd leakyIntegrator(double omega, double tau) { return 1.0 / cd(1.0, omega * tau); }
double dirac(double mu) { return mu; }

double gaussian(double x, double centre, double sd) { const double u = x - centre; return std::exp(-u * u / (2.0 * sd * sd)); }
double box(double x, double centre, double width) { return std::abs(x - centre) <= width / 2.0 ? 1.0 : 0.0; }
double meyerNu(double x) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  return std::pow(x, 4) * (35 - 84 * x + 70 * x * x - 20 * std::pow(x, 3));
}
double meyerBand(double x, double lo, double hi, double h) {
  if (!(x > 0)) return lo > 0 ? 0.0 : 1.0;
  const double rise = lo > 0 ? std::sin(meyerAngle(x, lo, h)) : 1.0;
  const double fall = std::isfinite(hi) ? std::cos(meyerAngle(x, hi, h)) : 1.0;
  return rise * fall;
}
double morletBand(double x, double lo, double hi) {
  if (!(hi > lo)) throw std::invalid_argument("shapes::morletBand: needs lo < hi");
  const double f0 = (lo + hi) / 2, sigma = (hi - lo) / (2 * std::sqrt(2 * std::log(2.0)));
  const double z = (std::fabs(x) - f0) / sigma;
  return std::exp(-0.5 * z * z);
}
double mexicanHat(double lambda, double centre) {
  if (!(centre > 0)) throw std::invalid_argument("shapes::mexicanHat: the centre is above 0");
  const double x = lambda / centre;
  return x <= 0 ? 0.0 : x * std::exp(1.0 - x);
}
double logGabor(double x, double centre, double kappa) {
  if (!(centre > 0) || !(kappa > 0 && kappa < 1)) throw std::invalid_argument("shapes::logGabor: a centre above 0 and a shape factor in (0, 1)");
  if (!(x > 0)) return 0.0;
  const double u = std::log(x / centre), w = std::log(kappa);
  return std::exp(-u * u / (2 * w * w));
}
double mexicanHatReach(double centre, double floor) {
  if (!(centre > 0) || !(floor > 0 && floor < 1)) throw std::invalid_argument("shapes::mexicanHatReach: a centre above 0 and a floor in (0, 1)");
  double lo = 1.0, hi = 2.0;                                  // x e^(1-x) falls from 1 at x = 1: bracket then bisect
  while (hi * std::exp(1.0 - hi) > floor) { lo = hi; hi *= 2; }
  for (int i = 0; i < 100; ++i) { const double m = 0.5 * (lo + hi); (m * std::exp(1.0 - m) > floor ? lo : hi) = m; }
  return centre * hi;
}
double mexhatScale(double lambda, double t) { const double x = lambda * t; return x * std::exp(-x); }
double gspScaling(double lambda, double lmin) { return (1.2 * std::exp(-1.0)) * std::exp(-std::pow(lambda / (0.4 * lmin), 4)); }
double itersine(double u) { return std::abs(u) <= 1 ? std::sin(0.5 * kPi * std::pow(std::cos(0.5 * kPi * u), 2)) : 0.0; }
double morse(double x, double beta, double gamma) {
  if (!(x > 0)) return 0.0;
  const double loga = std::log(2.0) + (beta / gamma) * (1.0 + std::log(gamma / beta));
  return std::exp(loga + beta * std::log(x) - std::pow(x, gamma));
}
double amor(double x) { return x > 0 ? 2.0 * std::exp(-0.5 * (x - 6) * (x - 6)) : 0.0; }
double bump(double x) {
  const double u = (x - 5.0) / 0.6;
  return std::abs(u) < 1 ? 2.0 * std::exp(1.0 - 1.0 / (1.0 - u * u)) : 0.0;
}
double gaborUnitEnergy(double nu, double s, double f) {
  return nu > 0 ? std::pow(kPi * s * s, -0.25) * std::sqrt(2 * kPi) * s * std::exp(-2 * kPi * kPi * s * s * (nu - f) * (nu - f)) : 0.0;
}
double raisedCosineBand(double x, double f1, double f2, double width) {
  const double bw = f2 - f1;
  if (!(bw > 0)) throw std::invalid_argument("raisedCosineBand: the band must increase");
  width = std::max(0.0, std::min(width, bw / 2));
  double v = (x > f1 && x < f2) ? 1.0 : 0.0;
  if (width > 0) {
    if (x > f1 && x < f1 + width) v = 0.5 * (1 - std::cos(kPi * (x - f1) / width));
    if (x > f2 - width && x < f2) v = 0.5 * (1 + std::cos(kPi * (x - (f2 - width)) / width));
  }
  if (x == f1 || x == f2) v = 0.0;
  return std::max(v, 0.0);
}
double temporalBandpass(double f, double f0, double bw) { const double b = std::max(bw, kEps); return std::exp(-std::pow(std::abs(f) - f0, 2) / (2 * b * b)); }
double kindIndicator(double modeKind, double kind) { return modeKind == kind ? 1.0 : 0.0; }

double gaborPacket(double lambda, double f, double k0, double f0, double sf) {
  const double sk = std::max(k0 / 3, kEps);
  const double k = std::sqrt(std::max(lambda, 0.0));
  const double sl = std::exp(-std::pow(k - k0, 2) / (2 * sk * sk));
  return sl * (std::exp(-std::pow(f - f0, 2) / (2 * sf * sf)) + std::exp(-std::pow(f + f0, 2) / (2 * sf * sf)));
}
double travellingWave(double lambda, double f, double c, double width, int sense) {
  if (sense < -1 || sense > 1) throw std::invalid_argument("travwave: sense is +1, -1 or 0");
  const double w = std::max(width, kEps);
  const double fr = c * std::sqrt(std::max(lambda, 0.0)) / (2 * kPi);
  return std::exp(-std::pow((sense == 0 ? std::abs(f) : f) - (sense == 0 ? fr : sense * fr), 2) / (2 * w * w));
}
cd resonator(double f, double f0, double Q) {
  f0 = std::max(f0, kEps); Q = std::max(Q, kEps);
  return (f0 * f0) / (cd(f0 * f0 - f * f, f * (f0 / Q)));
}
double matern(double lambda, double f, double kappa, double nu, double v) { return std::pow(kappa * kappa + lambda + std::pow(f / v, 2), -nu); }

// ── by name ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
namespace {
using Fn = std::function<cd(double, double, const Parameters&)>;   // (x, y, parameters)
struct Entry { Shape shape; Fn fn; };
double p(const Parameters& ps, const char* name) { return ps.at(name); }
const std::vector<Entry>& table() {
  static const std::vector<Entry> t = {
    {{"heat", "diffusion", "lambda", {"t"}, "exp(-t lambda)"}, [](double x, double, const Parameters& q) { return cd(heat(x, p(q, "t"))); }},
    {{"resolvent", "diffusion", "lambda", {"t"}, "1 / (1 + t lambda)"}, [](double x, double, const Parameters& q) { return cd(resolvent(x, p(q, "t"))); }},
    {{"wave", "propagators", "lambda", {"t", "c"}, "cos(t c sqrt(lambda))"}, [](double x, double, const Parameters& q) { return cd(wave(x, p(q, "t"), p(q, "c"))); }},
    {{"wave_velocity", "propagators", "lambda", {"t", "c"}, "sin(t c sqrt(lambda)) / (c sqrt(lambda)); t at lambda = 0"},
     [](double x, double, const Parameters& q) { return cd(waveVelocity(x, p(q, "t"), p(q, "c"))); }},
    {{"damped_wave", "propagators", "lambda", {"t", "c", "beta"}, "exp(-beta |t|) cos(t c sqrt(lambda))"},
     [](double x, double, const Parameters& q) { return cd(dampedWave(x, p(q, "t"), p(q, "c"), p(q, "beta"))); }},
    {{"klein_gordon", "propagators", "lambda", {"t", "c", "m"}, "cos(t sqrt(c^2 lambda + m^2))"},
     [](double x, double, const Parameters& q) { return cd(kleinGordon(x, p(q, "t"), p(q, "c"), p(q, "m"))); }},
    {{"schrodinger", "propagators", "lambda", {"t", "hbar"}, "exp(-i lambda t / hbar)", true}, [](double x, double, const Parameters& q) { return schrodinger(x, p(q, "t"), p(q, "hbar")); }},
    {{"green", "green", "lambda", {}, "1 / lambda; 0 at lambda <= 0"}, [](double x, double, const Parameters&) { return cd(green(x)); }},
    {{"screened", "green", "lambda", {"kappa"}, "1 / (lambda + kappa^2)"}, [](double x, double, const Parameters& q) { return cd(screened(x, p(q, "kappa"))); }},
    {{"fractional", "green", "lambda", {"s"}, "lambda^s; 0 at lambda <= 0 (1 at s = 0)"}, [](double x, double, const Parameters& q) { return cd(fractional(x, p(q, "s"))); }},
    {{"dirac_inverse", "green", "mu", {}, "1 / mu; 0 at mu = 0"}, [](double x, double, const Parameters&) { return cd(diracInverse(x)); }},
    {{"derivative", "derivatives", "omega", {}, "i omega", true}, [](double x, double, const Parameters&) { return derivative(x); }},
    {{"integral", "derivatives", "omega", {}, "1 / (i omega); 0 at omega = 0", true}, [](double x, double, const Parameters&) { return integral(x); }},
    {{"delay", "derivatives", "omega", {"tau"}, "exp(-i omega tau)", true}, [](double x, double, const Parameters& q) { return delay(x, p(q, "tau")); }},
    {{"quadrature", "derivatives", "omega", {}, "-i sign(omega)", true}, [](double x, double, const Parameters&) { return quadrature(x); }},
    {{"leaky_integrator", "derivatives", "omega", {"tau"}, "1 / (1 + i omega tau)", true}, [](double x, double, const Parameters& q) { return leakyIntegrator(x, p(q, "tau")); }},
    {{"dirac", "derivatives", "mu", {}, "mu"}, [](double x, double, const Parameters&) { return cd(dirac(x)); }},
    {{"gaussian", "windows", "any", {"centre", "sd"}, "exp(-(x - centre)^2 / (2 sd^2))"}, [](double x, double, const Parameters& q) { return cd(gaussian(x, p(q, "centre"), p(q, "sd"))); }},
    {{"box", "windows", "any", {"centre", "width"}, "1 where |x - centre| <= width / 2"}, [](double x, double, const Parameters& q) { return cd(box(x, p(q, "centre"), p(q, "width"))); }},
    {{"meyer_nu", "windows", "any", {}, "x^4 (35 - 84 x + 70 x^2 - 20 x^3) on [0, 1]"}, [](double x, double, const Parameters&) { return cd(meyerNu(x)); }},
    {{"meyer_band", "windows", "any", {"lo", "hi", "half_width"}, "sin(pi/2 nu(rise at lo)) cos(pi/2 nu(fall at hi)), edges +-half_width octaves"},
     [](double x, double, const Parameters& q) { return cd(meyerBand(x, p(q, "lo"), p(q, "hi"), p(q, "half_width"))); }},
    {{"morlet_band", "windows", "any", {"lo", "hi"}, "exp(-z^2 / 2), z = (|x| - (lo + hi)/2) / sigma, FWHM hi - lo"}, [](double x, double, const Parameters& q) { return cd(morletBand(x, p(q, "lo"), p(q, "hi"))); }},
    {{"mexican_hat", "windows", "lambda", {"centre"}, "(lambda / c) exp(1 - lambda / c), unit peak at c"}, [](double x, double, const Parameters& q) { return cd(mexicanHat(x, p(q, "centre"))); }},
    {{"log_gabor", "windows", "wavenumber", {"centre", "kappa"}, "exp(-ln(x / centre)^2 / (2 ln(kappa)^2)), unit peak at centre; 0 at x <= 0"},
     [](double x, double, const Parameters& q) { return cd(logGabor(x, p(q, "centre"), p(q, "kappa"))); }},
    {{"mexhat_scale", "windows", "lambda", {"t"}, "t lambda exp(-t lambda)"}, [](double x, double, const Parameters& q) { return cd(mexhatScale(x, p(q, "t"))); }},
    {{"gsp_scaling", "windows", "lambda", {"lmin"}, "1.2 exp(-1) exp(-(lambda / (0.4 lmin))^4)"}, [](double x, double, const Parameters& q) { return cd(gspScaling(x, p(q, "lmin"))); }},
    {{"itersine", "windows", "any", {}, "sin(pi/2 cos^2(pi u / 2)) on |u| <= 1"}, [](double x, double, const Parameters&) { return cd(itersine(x)); }},
    {{"morse", "windows", "frequency", {"beta", "gamma"}, "2 exp(beta/gamma (1 + ln(gamma/beta))) x^beta exp(-x^gamma) on x > 0"},
     [](double x, double, const Parameters& q) { return cd(morse(x, p(q, "beta"), p(q, "gamma"))); }},
    {{"amor", "windows", "frequency", {}, "2 exp(-(x - 6)^2 / 2) on x > 0"}, [](double x, double, const Parameters&) { return cd(amor(x)); }},
    {{"bump", "windows", "frequency", {}, "2 exp(1 - 1/(1 - u^2)), u = (x - 5)/0.6, |u| < 1"}, [](double x, double, const Parameters&) { return cd(bump(x)); }},
    {{"gabor_unit_energy", "windows", "frequency", {"sigma", "f"}, "(pi sigma^2)^(-1/4) sqrt(2 pi) sigma exp(-2 pi^2 sigma^2 (nu - f)^2) on nu > 0"},
     [](double x, double, const Parameters& q) { return cd(gaborUnitEnergy(x, p(q, "sigma"), p(q, "f"))); }},
    {{"raised_cosine_band", "windows", "frequency", {"f1", "f2", "width"}, "1 on (f1, f2), cos^2 edges width wide"},
     [](double x, double, const Parameters& q) { return cd(raisedCosineBand(x, p(q, "f1"), p(q, "f2"), p(q, "width"))); }},
    {{"temporal_bandpass", "windows", "frequency", {"f0", "bw"}, "exp(-(|f| - f0)^2 / (2 bw^2))"}, [](double x, double, const Parameters& q) { return cd(temporalBandpass(x, p(q, "f0"), p(q, "bw"))); }},
    {{"kind_indicator", "windows", "mode kind", {"kind"}, "1 where the mode's kind is kind (0 exact, 1 harmonic, 2 coexact)"},
     [](double x, double, const Parameters& q) { return cd(kindIndicator(x, p(q, "kind"))); }},
    {{"gabor_packet", "joint", "lambda, frequency", {"k0", "f0", "sf"}, "exp(-(sqrt(lambda) - k0)^2 / (2 (k0/3)^2)) (exp(-(f - f0)^2 / 2 sf^2) + exp(-(f + f0)^2 / 2 sf^2))", false, true},
     [](double x, double y, const Parameters& q) { return cd(gaborPacket(x, y, p(q, "k0"), p(q, "f0"), p(q, "sf"))); }},
    {{"travelling_wave", "joint", "lambda, frequency", {"c", "width", "sense"}, "exp(-(f - sense c sqrt(lambda) / 2 pi)^2 / (2 width^2))", false, true},
     [](double x, double y, const Parameters& q) {
       const double s = p(q, "sense");
       if (s != -1 && s != 0 && s != 1) refuse("travelling_wave: sense is -1, 0 or +1");
       return cd(travellingWave(x, y, p(q, "c"), p(q, "width"), static_cast<int>(s)));
     }},
    {{"resonator", "joint", "frequency", {"f0", "Q"}, "f0^2 / (f0^2 - f^2 + i f f0 / Q)", true}, [](double x, double, const Parameters& q) { return resonator(x, p(q, "f0"), p(q, "Q")); }},
    {{"matern", "joint", "lambda, frequency", {"kappa", "nu", "v"}, "(kappa^2 + lambda + (f / v)^2)^(-nu)", false, true},
     [](double x, double y, const Parameters& q) { return cd(matern(x, y, p(q, "kappa"), p(q, "nu"), p(q, "v"))); }},
  };
  return t;
}
const Entry& entry(const std::string& name) {
  for (const auto& e : table()) if (e.shape.name == name) return e;
  std::string all;
  for (const auto& e : table()) all += (all.empty() ? "" : ", ") + e.shape.name;
  refuse("no shape named '" + name + "' (the shapes: " + all + ")");
}
void checkParameters(const Shape& s, const Parameters& ps) {
  for (const auto& n : s.parameters) if (!ps.count(n)) refuse(s.name + " states the parameter " + n);
  for (const auto& [n, v] : ps) {
    if (std::find(s.parameters.begin(), s.parameters.end(), n) == s.parameters.end()) refuse(s.name + " has no parameter " + n);
    if (std::isnan(v)) refuse(s.name + ": the parameter " + n + " is a number");
  }
}
}  // namespace

const std::vector<Shape>& gainShapes() {
  static const std::vector<Shape> s = [] { std::vector<Shape> v; for (const auto& e : table()) v.push_back(e.shape); return v; }();
  return s;
}
const Shape& shape(const std::string& name) { return entry(name).shape; }

Eigen::VectorXcd gain(const std::string& name, const Eigen::VectorXd& x, const Parameters& parameters, const Eigen::VectorXd& y) {
  const Entry& e = entry(name);
  checkParameters(e.shape, parameters);
  if (e.shape.joint && y.size() != x.size()) refuse(name + " is a joint shape: one frequency y a point x");
  if (!e.shape.joint && y.size() != 0) refuse(name + " is a shape of one coordinate: no y");
  Eigen::VectorXcd g(x.size());
  for (Eigen::Index i = 0; i < x.size(); ++i) g(i) = e.fn(x(i), e.shape.joint ? y(i) : 0.0, parameters);
  return g;
}

std::function<double(double)> gainOf(const std::string& name, const Parameters& parameters) {
  const Entry& e = entry(name);
  checkParameters(e.shape, parameters);
  if (e.shape.complex || e.shape.joint) refuse(name + " is not a real shape of one coordinate");
  const Fn fn = e.fn;
  return [fn, parameters](double x) { return fn(x, 0.0, parameters).real(); };
}

}  // namespace nxr::spectral::shapes
