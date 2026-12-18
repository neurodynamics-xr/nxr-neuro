#pragma once
// nxr::spectral::shapes — THE GAIN LIBRARY: every shape a filter or a filterbank member is made of, written once, as a pure function of one coordinate
// (ω or f on the time line; λ, an eigenvalue of a Laplacian, or μ, an eigenvalue of the Hodge–Dirac operator, on a spatial line; both for a joint shape)
// and named parameters. One convention per name; a variant is a shape of its own. Generic maths (no manifold, no mesh, no io): every filterbank
// (time, graph, joint), every kernel set's profile and every propagator, Green's function and window evaluates its gains here.
//
// FAMILIES
//   diffusion     heat e^(−tλ); resolvent 1/(1 + tλ) (one implicit step)
//   propagators   wave cos(t c √λ); wave_velocity sin(t c √λ)/(c √λ); damped_wave e^(−β|t|) cos(t c √λ); klein_gordon cos(t √(c²λ + m²));
//                 schrodinger e^(−iλt/ħ)
//   green         green 1/λ; screened 1/(λ + κ²); fractional λ^s; dirac_inverse 1/μ (the potential of a Hodge–Dirac coefficient)
//   derivatives   derivative iω; integral 1/(iω); delay e^(−iωτ); quadrature −i sign ω (the analytic signal's imaginary part); leaky_integrator
//                 1/(1 + iωτ); dirac μ
//   windows       gaussian; box; meyer_nu; meyer_band; morlet_band; mexican_hat (unit peak at a centre); mexhat_scale tλe^(−tλ); log_gabor (Gaussian in the log of a wavenumber); gsp_scaling;
//                 itersine; morse; amor; bump; gabor_unit_energy; raised_cosine_band; temporal_bandpass; kind_indicator (a Hodge–Dirac mode's kind)
//   joint         gabor_packet (λ, f); travelling_wave (λ, f); resonator (f); matern (λ, f)
//
// A coordinate at which a shape has no value (1/λ at λ = 0, the constant mode) takes gain 0: that mode has no inverse, and the shape says so here.
// A bank names its members' shapes (graphfilterbank::shapeBank, a kernel set's profile family); filter, analysis and synthesis apply them in the
// spectral form (gains on the stored modes or the stored FFT bins) or the cell form (Chebyshev series, taps): graphwavelet.h, timefilterbank.h.
#include <Eigen/Dense>
#include <complex>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace nxr::spectral::shapes {

using cd = std::complex<double>;

// ── diffusion ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
/** e^(−(λ t)): the heat semigroup at time t (λ in the coordinate's units, t in their inverse). */
double heat(double lambda, double t);
/** 1/(1 + t λ): one implicit (backward Euler) heat step of length t; the heat method's first step. */
double resolvent(double lambda, double t);

// ── propagators (continuum forms, physical units: λ in 1/length², c in length/s, t in s) ─────────────────────────────────────────
/** cos(c √max(λ, 0) · t): each mode at ω = c√λ rad/s. */
double wave(double lambda, double t, double c);
/** sin(c √λ t) / (c √λ): the wave's velocity partner (the response to an initial velocity); t at λ ≤ 0. */
double waveVelocity(double lambda, double t, double c);
/** wave(λ, t, c) · e^(−β|t|): β (1/s) an amplitude decay rate. */
double dampedWave(double lambda, double t, double c, double beta);
/** cos(√(c² max(λ, 0) + m²) · t): m the rest frequency (rad/s). */
double kleinGordon(double lambda, double t, double c, double m);
/** e^(−i λ t / ħ): unitary, each mode turning at λ/ħ rad/s. Throws std::invalid_argument at ħ = 0. */
cd schrodinger(double lambda, double t, double hbar);

// ── Green's functions ──────────────────────────────────────────────────────────────────────────────────────────────────────────
/** 1/λ (λ > 0; 0 otherwise: the constant mode has no inverse). The Poisson solve's gain. */
double green(double lambda);
/** 1/(λ + κ²): the screened Poisson (Helmholtz with a mass). */
double screened(double lambda, double kappa);
/** λ^s (λ > 0; 0 otherwise, 1 at s = 0): a fractional power of the operator (s = −1/2: the Riesz gain). */
double fractional(double lambda, double s);
/** 1/μ (μ ≠ 0; 0 at μ = 0): the potential of a Hodge–Dirac coefficient, Σ c_k ψ_k / μ_k (the gradient potential from the exact modes, the rotational
 *  stream function from the coexact ones: a Dirac mode's 0- or 2-form part divided by its μ). */
double diracInverse(double mu);

// ── derivatives (ω in rad/s, signed) ───────────────────────────────────────────────────────────────────────────────────────────
cd derivative(double omega);                     // iω
cd integral(double omega);                       // 1/(iω); 0 at ω = 0
cd delay(double omega, double tau);              // e^(−iωτ)
cd quadrature(double omega);                     // −i sign ω (0 at ω = 0): the gain whose output is the analytic signal's imaginary part
cd leakyIntegrator(double omega, double tau);    // 1/(1 + iωτ)
double dirac(double mu);                         // μ: the Dirac operator on its own modes

// ── windows ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────
/** exp(−0.5 ((x − centre)/sd)²): unit peak. */
double gaussian(double x, double centre, double sd);
/** 1 where |x − centre| ≤ width/2, else 0. */
double box(double x, double centre, double width);
/** Meyer's auxiliary ν: 0 → 1 on [0, 1], ν(x) + ν(1 − x) = 1, four derivatives flat at the ends. */
double meyerNu(double x);
/** A band with Meyer edges: sin of the rise at `lo`, cos of the fall at `hi`, each over ±halfWidth octaves. lo ≤ 0: no rise; hi = ∞: no fall. */
double meyerBand(double x, double lo, double hi, double halfWidth);
/** A band's Morlet gain: a Gaussian on |x|, unit peak at (lo + hi)/2, full width at half maximum hi − lo. Throws unless lo < hi. */
double morletBand(double x, double lo, double hi);
/** The Mexican hat of a spatial level: (λ/c) e^(1 − λ/c), UNIT peak at λ = c (> 0), 0 at λ ≤ 0; the shape of mexhat_scale with t = 1/c, normalised.
 *  Throws unless c > 0. */
double mexicanHat(double lambda, double centre);
/** The λ above the hat's peak where its gain falls to `floor`: how far modes must reach for the hat within `floor`. */
double mexicanHatReach(double centre, double floor = 1e-3);
/** The log-Gabor band: exp(−ln²(x/centre) / (2 ln²κ)), UNIT peak at x = centre (> 0), a Gaussian in ln x of width ln κ (the band's shape factor κ in (0, 1)); 0 at x ≤ 0. The coordinate
 *  is a wavenumber (cycles per length, a lattice's frequency radius). Throws unless centre > 0 and 0 < κ < 1. */
double logGabor(double x, double centre, double kappa);
/** t λ e^(−t λ) (GSPBox's Mexican hat at scale t; peak e^(−1) at λ = 1/t). */
double mexhatScale(double lambda, double t);
/** GSPBox's scaling function: 1.2 e^(−1) · e^(−(λ / (0.4 λmin))⁴). */
double gspScaling(double lambda, double lmin);
/** sin(π/2 · cos²(π u / 2)) on |u| ≤ 1, else 0: the itersine window. */
double itersine(double u);
/** The Morse wavelet in frequency, peak 2 at x = (β/γ)^(1/γ): 2 · e^(β/γ (1 + ln(γ/β))) x^β e^(−x^γ) on x > 0. */
double morse(double x, double beta, double gamma);
/** The analytic Morlet (Amor) in frequency, peak 2 at x = 6: 2 e^(−(x − 6)²/2) on x > 0. */
double amor(double x);
/** The bump wavelet in frequency, peak 2 at x = 5: 2 e^(1 − 1/(1 − u²)), u = (x − 5)/0.6, on |u| < 1. */
double bump(double x);
/** The Fourier transform of the unit-energy Gabor atom (πσ²)^(−1/4) e^(−t²/2σ²) e^(i2πft) at ν > 0: (πσ²)^(−1/4) √(2π) σ e^(−2π²σ²(ν − f)²); 0 at ν ≤ 0. */
double gaborUnitEnergy(double nu, double sigma, double f);
/** A raised-cosine band (f1, f2) with cos² edges `width` wide (clamped to half the band); 0 outside and at the edges. Throws unless f1 < f2. */
double raisedCosineBand(double f, double f1, double f2, double width);
/** exp(−(|f| − f0)² / 2 bw²): a Gaussian band on |f| (bw at least ε). */
double temporalBandpass(double f, double f0, double bw);
/** 1 when a Hodge–Dirac mode's kind is `kind` (0 exact, 1 harmonic, 2 coexact), else 0: the Hodge split as a gain on the stored modes. */
double kindIndicator(double modeKind, double kind);

// ── joint (λ, f) shapes ───────────────────────────────────────────────────────────────────────────────────────────────────────
/** Gaussian in k = √λ about k0 (width k0/3, at least ε) × the sum of Gaussians in f about ±f0 (width sf). */
double gaborPacket(double lambda, double f, double k0, double f0, double sf);
/** The dispersion ridge exp(−(f − sense·c√λ/2π)² / 2 width²) (sense 0: of |f| about c√λ/2π). Throws unless sense ∈ {−1, 0, +1}. */
double travellingWave(double lambda, double f, double c, double width, int sense);
/** f0² / (f0² − f² + i f f0/Q): a damped resonator at f0 (the same for every mode; f0 and Q at least ε). */
cd resonator(double f, double f0, double Q);
/** (κ² + λ + (f/v)²)^(−ν): the spatiotemporal Whittle–Matérn background. */
double matern(double lambda, double f, double kappa, double nu, double v);

// ── by name (a shape described in data: a definition, a kernel set's profile, a binding) ─────────────────────────────────────────
using Parameters = std::map<std::string, double>;
/** One shape of the library: its name (snake_case, as data names it), its family, its coordinate(s), its parameters in order, its formula, real or complex. */
struct Shape {
  std::string name, family, coordinate;
  std::vector<std::string> parameters;
  std::string formula;
  bool complex = false;
  bool joint = false;              // a function of two coordinates (λ and f)
};
/** Every shape of the library, by family. */
const std::vector<Shape>& gainShapes();
/** The shape named `name`; throws std::invalid_argument naming every shape. */
const Shape& shape(const std::string& name);
/** The gains of the shape `name` at the points `x` (and `y`, the frequency, for a joint shape; empty otherwise), every parameter stated (an unknown or
 *  missing one is refused, named). Real shapes have a zero imaginary part. */
Eigen::VectorXcd gain(const std::string& name, const Eigen::VectorXd& x, const Parameters& parameters, const Eigen::VectorXd& y = {});
/** A real one-coordinate shape as a function of its coordinate (a filterbank member's gain); the name and the parameters are checked once here.
 *  A complex or a joint shape is refused. */
std::function<double(double)> gainOf(const std::string& name, const Parameters& parameters);

}  // namespace nxr::spectral::shapes
