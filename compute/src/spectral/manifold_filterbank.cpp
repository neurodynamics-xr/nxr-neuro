// nxr::spectral::manifoldfilterbank — see include/nxr/spectral/manifold_filterbank.h.
#include "nxr/spectral/manifold_filterbank.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "nxr/spectral/line/timefilterbank.h"
#include "nxr/spectral/linear_forms.h"

namespace nxr::spectral::manifoldfilterbank {

namespace tf = nxr::spectral::timefilterbank;
namespace gt = nxr::spectral::graphtransforms;
namespace ops = nxr::operators;

namespace {
constexpr double kInfinity = std::numeric_limits<double>::infinity();
const double kFullWidth = 2 * std::sqrt(2 * std::log(2.0));   // a Gaussian's full width at half maximum in standard deviations

std::string number(double x) { return std::isfinite(x) ? std::to_string(x) : std::string("infinity"); }

// a Gaussian band (timefilterbank::morletBand) and its support, 8 standard deviations each side
Band gaussianBand(int level, double lo, double hi, double centre, double fullWidth) {
  Band b;
  b.level = level;
  b.lo = lo;
  b.hi = hi;
  const double sigma = fullWidth / kFullWidth;
  b.supportLo = std::max(0.0, centre - 8 * sigma);
  b.supportHi = centre + 8 * sigma;
  b.gain = [centre, fullWidth](double x) { return tf::morletBand(x, centre - fullWidth / 2, centre + fullWidth / 2); };
  return b;
}

// the integral of g^2 over [a, b] by Simpson's rule
double energy(const gt::Gain& g, double a, double b) {
  if (!(b > a)) return 0.0;
  constexpr int n = 4096;
  const double h = (b - a) / n;
  double s = 0;
  for (int i = 0; i <= n; ++i) {
    const double v = g(a + i * h);
    s += (i == 0 || i == n ? 1.0 : (i % 2 ? 4.0 : 2.0)) * v * v;
  }
  return s * h / 3;
}
}  // namespace

Shape shapeOf(const std::string& name) {
  if (name == "meyer") return Shape::meyer;
  if (name == "gaussian") return Shape::gaussian;
  if (name == "gabor") return Shape::gabor;
  throw std::invalid_argument("filterbank: no shape '" + name + "' (meyer | gaussian | gabor)");
}
const char* shapeName(Shape shape) { return shape == Shape::meyer ? "meyer" : shape == Shape::gaussian ? "gaussian" : "gabor"; }
const char* routeName(Route route) { return route == Route::modes ? "modes" : "chebyshev"; }

std::vector<int> FactorBank::bandsAt(int level) const {
  std::vector<int> out;
  for (int b = 0; b < size(); ++b)
    if (bands[static_cast<std::size_t>(b)].level == level) out.push_back(b);
  return out;
}

FactorBank design(const Domain& domain, const Options& options) {
  const std::size_t n = domain.levels.size();
  if (n == 0 || domain.scales.size() != n) throw std::invalid_argument("filterbank: the domain needs one scale a grid level (" + std::to_string(n) + " levels)");
  if (!(domain.top > 0)) throw std::invalid_argument("filterbank: the domain's top must be positive");
  for (std::size_t i = 0; i < n; ++i)
    if (!(domain.scales[i] > 0) || (i && !(domain.scales[i] > domain.scales[i - 1])))
      throw std::invalid_argument("filterbank: the levels' scales must be positive and ascending (level " + std::to_string(domain.levels[i]) + ": " +
                                  number(domain.scales[i]) + ")");
  if (domain.mode != "dyadic" && domain.mode != "uniform") throw std::invalid_argument("filterbank: no mode '" + domain.mode + "' (dyadic | uniform)");
  if (options.voices < 1) throw std::invalid_argument("filterbank: voices must be at least 1");
  if (!(options.halfWidth > 0)) throw std::invalid_argument("filterbank: the half-width must be positive");

  FactorBank bank;
  bank.domain = domain;
  bank.shape = options.shape;
  bank.voices = options.voices;

  if (options.shape == Shape::gabor) {
    const double w = domain.scales.front() / options.voices;
    const auto count = static_cast<std::int64_t>(std::ceil(domain.top / w)) + 1;
    if (count > (1 << 20)) throw std::invalid_argument("filterbank: a gabor bank of " + std::to_string(count) + " bands (bandwidth " + number(w) + "); at most 2^20");
    bank.bandwidth = w;
    for (std::int64_t i = 0; i < count; ++i) {
      const double c = static_cast<double>(i) * w;
      int level = domain.mode == "uniform" ? -1 : domain.levels.back();
      for (std::size_t k = 0; k < n; ++k)
        if (c <= domain.scales[k]) { level = domain.levels[k]; break; }
      bank.bands.push_back(gaussianBand(level, std::max(0.0, c - w / 2), c + w / 2, c, w));
    }
    return bank;
  }

  // the edges: the grid's own level bands; the top band, the finest level's, open-ended above the next coarser level's scale
  std::vector<double> edges;
  std::vector<int> levelOf;   // one a band: edges.size() + 1
  if (domain.mode == "uniform") {
    levelOf.push_back(domain.levels.front());
    if (domain.scales.front() < domain.top * (1 - 1e-12)) { edges.push_back(domain.scales.front()); levelOf.push_back(-1); }
  } else {
    edges.assign(domain.scales.begin(), domain.scales.end() - 1);
    levelOf = domain.levels;
  }
  // voices: a band between two finite edges split at log-spaced edges
  if (options.voices > 1 && edges.size() > 1) {
    std::vector<double> fine{edges.front()};
    std::vector<int> fineLevel{levelOf.front()};
    for (std::size_t k = 1; k < edges.size(); ++k) {
      const double ratio = edges[k] / edges[k - 1];
      const int parts = std::max(1, static_cast<int>(std::lround(options.voices * std::log2(ratio))));
      for (int p = 1; p <= parts; ++p) {
        fine.push_back(p == parts ? edges[k] : edges[k - 1] * std::pow(ratio, static_cast<double>(p) / parts));
        fineLevel.push_back(levelOf[k]);
      }
    }
    fineLevel.push_back(levelOf.back());
    edges = fine;
    levelOf = fineLevel;
  }
  bank.edges = edges;
  const std::size_t bands = edges.size() + 1;

  if (options.shape == Shape::gaussian) {
    for (std::size_t b = 0; b < bands; ++b) {
      const double lo = b ? edges[b - 1] : 0.0;
      const double hi = b < edges.size() ? edges[b] : std::max(domain.top, 2 * lo);   // the top band's Gaussian spans up to the domain's top
      if (b == 0) bank.bands.push_back(gaussianBand(levelOf[b], 0.0, hi, 0.0, 2 * hi));   // the coarsest: centred on 0, half its peak at its edge
      else bank.bands.push_back(gaussianBand(levelOf[b], lo, hi, (lo + hi) / 2, hi - lo));
    }
    return bank;
  }

  // meyer: each edge's half-width the stated one, or half the narrower neighbouring band's span (octaves), so transitions never overlap: a tight frame
  auto span = [&](std::size_t b) { return (b == 0 || b == edges.size()) ? kInfinity : std::log2(edges[b] / edges[b - 1]); };
  for (std::size_t k = 0; k < edges.size(); ++k) bank.halfWidths.push_back(std::min({options.halfWidth, span(k) / 2, span(k + 1) / 2}));
  for (std::size_t b = 0; b < bands; ++b) {
    Band band;
    band.level = levelOf[b];
    band.lo = b ? edges[b - 1] : 0.0;
    band.hi = b < edges.size() ? edges[b] : kInfinity;
    const double rise = b ? bank.halfWidths[b - 1] : 0.0, fall = b < edges.size() ? bank.halfWidths[b] : 0.0;
    band.supportLo = b ? band.lo * std::exp2(-rise) : 0.0;
    band.supportHi = b < edges.size() ? band.hi * std::exp2(fall) : kInfinity;
    const double lo = band.lo, hi = band.hi;
    band.gain = [lo, hi, rise, fall](double x) {
      return (lo > 0 ? tf::meyerBand(x, lo, kInfinity, rise) : 1.0) * (std::isfinite(hi) ? tf::meyerBand(x, 0.0, hi, fall) : 1.0);
    };
    bank.bands.push_back(std::move(band));
  }
  bank.tight = true;
  return bank;
}

std::int64_t Filterbank::size() const {
  std::int64_t s = factors.empty() ? 0 : 1;
  for (const auto& f : factors) s *= f.size();
  return s;
}

std::vector<int> Filterbank::bandsOf(std::int64_t atom) const {
  if (atom < 0 || atom >= size()) throw std::invalid_argument("filterbank: no atom " + std::to_string(atom) + " (" + std::to_string(size()) + " atoms)");
  std::vector<int> out;
  for (const auto& f : factors) { out.push_back(static_cast<int>(atom % f.size())); atom /= f.size(); }
  return out;
}

std::vector<int> Filterbank::levelsOf(std::int64_t atom) const {
  std::vector<int> b = bandsOf(atom);
  for (std::size_t i = 0; i < b.size(); ++i) b[i] = factors[i].bands[static_cast<std::size_t>(b[i])].level;
  return b;
}

std::int64_t Filterbank::atomOf(const std::vector<int>& bands) const {
  if (bands.size() != factors.size()) throw std::invalid_argument("filterbank: an atom names one band in each of the " + std::to_string(factors.size()) + " factors");
  std::int64_t atom = 0, stride = 1;
  for (std::size_t i = 0; i < factors.size(); ++i) {
    if (bands[i] < 0 || bands[i] >= factors[i].size()) throw std::invalid_argument("filterbank: factor " + std::to_string(i) + " has no band " + std::to_string(bands[i]));
    atom += bands[i] * stride;
    stride *= factors[i].size();
  }
  return atom;
}

std::vector<std::int64_t> Filterbank::atomsAt(const std::vector<int>& levels) const {
  if (levels.size() != factors.size()) throw std::invalid_argument("filterbank: name one grid level in each of the " + std::to_string(factors.size()) + " factors");
  std::vector<std::vector<int>> each;
  for (std::size_t i = 0; i < factors.size(); ++i) each.push_back(factors[i].bandsAt(levels[i]));
  std::vector<std::int64_t> out;
  std::vector<std::size_t> at(factors.size(), 0);
  for (const auto& e : each) if (e.empty()) return out;
  while (true) {
    std::vector<int> bands;
    for (std::size_t i = 0; i < factors.size(); ++i) bands.push_back(each[i][at[i]]);
    out.push_back(atomOf(bands));
    std::size_t i = 0;
    while (i < factors.size() && ++at[i] == each[i].size()) at[i++] = 0;
    if (i == factors.size()) break;
  }
  std::sort(out.begin(), out.end());
  return out;
}

Filterbank design(const std::vector<Domain>& domains, const Options& options) {
  if (domains.empty()) throw std::invalid_argument("filterbank: no domain");
  Filterbank bank;
  for (const auto& d : domains) bank.factors.push_back(design(d, options));
  return bank;
}

Eigen::MatrixXd gains(const FactorBank& bank, const Eigen::VectorXd& x) {
  Eigen::MatrixXd G(x.size(), bank.size());
  for (int b = 0; b < bank.size(); ++b)
    for (Eigen::Index i = 0; i < x.size(); ++i) G(i, b) = bank.bands[static_cast<std::size_t>(b)].gain(x(i));
  return G;
}

Eigen::MatrixXd gains(const Filterbank& bank, const std::vector<Eigen::VectorXd>& coordinates) {
  if (coordinates.size() != bank.factors.size()) throw std::invalid_argument("filterbank: one coordinate a factor");
  std::vector<Eigen::MatrixXd> each;
  Eigen::Index points = 1;
  for (std::size_t i = 0; i < coordinates.size(); ++i) { each.push_back(gains(bank.factors[i], coordinates[i])); points *= coordinates[i].size(); }
  Eigen::MatrixXd G(points, bank.size());
  for (std::int64_t a = 0; a < bank.size(); ++a) {
    const std::vector<int> bands = bank.bandsOf(a);
    for (Eigen::Index p = 0; p < points; ++p) {
      double v = 1;
      Eigen::Index rest = p;
      for (std::size_t i = 0; i < each.size(); ++i) { v *= each[i](rest % each[i].rows(), bands[i]); rest /= each[i].rows(); }
      G(p, a) = v;
    }
  }
  return G;
}

std::vector<double> coverage(const FactorBank& bank, double solvedTop) {
  std::vector<double> out;
  for (const auto& b : bank.bands) {
    const double end = std::min(b.supportHi, bank.domain.top);
    const double total = energy(b.gain, b.supportLo, end);
    out.push_back(total > 0 ? energy(b.gain, b.supportLo, std::min(end, solvedTop)) / total : (b.supportLo <= solvedTop ? 1.0 : 0.0));
  }
  return out;
}

Applied apply(const FactorBank& bank, const SolvedModes& solved, const ops::Space& surface, const Eigen::SparseMatrix<double>& stiffness,
              const Eigen::SparseMatrix<double>& mass, const ApplyOptions& options) {
  if (bank.domain.coordinate != "eigenvalue") throw std::invalid_argument("filterbank: apply takes a bank on eigenvalues; a frequency bank is read by the filterbank analysis form");
  if (!solved.modes) throw std::invalid_argument("filterbank: no solved modes");
  if (solved.eigenvalues.size() != static_cast<Eigen::Index>(solved.modes->modes.size()) || solved.eigenvalues.size() == 0)
    throw std::invalid_argument("filterbank: one eigenvalue a kept mode (" + std::to_string(solved.eigenvalues.size()) + " eigenvalues, " +
                                std::to_string(solved.modes->modes.size()) + " modes)");
  if (solved.modes->synthesis.rows() != surface.size) throw std::invalid_argument("filterbank: the modes' surface and the space differ in size");
  Applied out;
  out.solvedTop = solved.eigenvalues.maxCoeff();
  out.complete = solved.eigenvalues.size() >= surface.size;
  const std::vector<double> cover = coverage(bank, out.solvedTop);
  const ops::LinearOperator analysis = modeAnalysis(solved.modes, surface, solved.eigenvalueLine, solved.normalisation);
  const ops::LinearOperator synthesis = modeSynthesis(solved.modes, surface, solved.eigenvalueLine, solved.normalisation);
  std::shared_ptr<const gt::ChebyshevOperator> chebyshev;
  for (int i = 0; i < bank.size(); ++i) {
    const Band& b = bank.bands[static_cast<std::size_t>(i)];
    BandRoute r;
    r.coverage = cover[static_cast<std::size_t>(i)];
    const std::string band = "band " + std::to_string(i) + " (level " + std::to_string(b.level) + ", gain not zero on [" + number(b.supportLo) + ", " + number(b.supportHi) + "])";
    if (out.complete || b.supportHi <= out.solvedTop * (1 + 1e-12)) {
      r.route = Route::modes;
      r.reason = out.complete ? band + ": the modes are complete" : band + ": within the solved modes (largest eigenvalue " + number(out.solvedTop) + ")";
      Eigen::VectorXd g(solved.eigenvalues.size());
      for (Eigen::Index k = 0; k < g.size(); ++k) g(k) = b.gain(solved.eigenvalues(k));
      out.bands.push_back(ops::compose({synthesis, ops::diagonal(g, analysis.codomain()), analysis}));
    } else {
      const std::string beyond = band + " reaches beyond the solved modes' largest eigenvalue " + number(out.solvedTop) + " (coverage " + std::to_string(r.coverage) + ")";
      if (options.beyond == Beyond::refuse) throw std::invalid_argument("filterbank: " + beyond + "; refused (beyond = refuse)");
      if (stiffness.rows() == 0) throw std::invalid_argument("filterbank: " + beyond + "; the Chebyshev fallback needs the stiffness L and the mass M");
      if (!chebyshev) {
        chebyshev = std::make_shared<const gt::ChebyshevOperator>(stiffness, mass, 0.0, options.order);
        out.interval = chebyshev->lmax();
      }
      r.route = Route::chebyshev;
      r.polynomialError = gt::chebyshevError(b.gain, chebyshev->lmax(), options.order);
      r.reason = beyond + "; applied by its Chebyshev series of degree " + std::to_string(options.order) + " on [0, " + number(out.interval) + "], gain error " +
                 std::to_string(r.polynomialError);
      out.bands.push_back(polynomial(chebyshev, b.gain, surface));
    }
    out.routes.push_back(std::move(r));
  }
  return out;
}

}  // namespace nxr::spectral::manifoldfilterbank
