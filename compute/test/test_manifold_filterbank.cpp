// THE FILTERBANK OF A MANIFOLD (nxr/spectral/manifold_filterbank.h), on synthetic domains and an icosphere:
//   1. one band per grid level in each mode (ratio 2, ratio 4, uniform), the top band open-ended above the next coarser level's scale;
//   2. a Meyer bank is a tight frame (sum of g^2 = 1) on [0, 2 top], also where neighbouring levels are closer than two half-widths;
//   3. a line's bank equals the time filterbank's Meyer frame (timefilterbank::timeBank) on the same edges;
//   4. on an icosphere whose modes are truncated at lambda_K: the coverage of each band; a band within the modes applied by them equals the exact result
//      (the full eigensolve of the small mesh); a band beyond, by its Chebyshev series, within its stated gain error; refused when asked;
//   5. a product's bank: the atoms' gains are the Kronecker product of the factors', its synthesis the Kronecker of the factors' syntheses;
//      the atom -> level and level -> atom lookups.
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

#include "check.h"
#include "mesh_helpers.h"
#include "nxr/geometry/dec.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/operators/linear_operator.h"
#include "nxr/spectral/line/timefilterbank.h"
#include "nxr/spectral/manifold_filterbank.h"

namespace mf = nxr::spectral::manifoldfilterbank;
namespace tf = nxr::spectral::timefilterbank;
namespace ops = nxr::operators;

namespace {
// a line of 1024 samples at 250 Hz: level k (0 the finest) stands for 125 / 2^k Hz
mf::Domain line(const std::string& mode, int ratio, int uniformLevel = 5) {
  mf::Domain d;
  d.kind = "line";
  d.coordinate = "frequency";
  d.top = 125.0;
  d.mode = mode;
  if (mode == "uniform") { d.levels = {uniformLevel}; d.scales = {125.0 / std::exp2(uniformLevel)}; return d; }
  for (int k = 10; k >= 0; --k)
    if (k % (ratio == 4 ? 2 : 1) == 0) { d.levels.push_back(k); d.scales.push_back(125.0 / std::exp2(k)); }
  return d;
}
// a surface whose occupied grid cells do not double (Weyl: lambda = 4 pi n / A); the vertex level's scale is the top, 4 pi 162 / A
mf::Domain surface(double area) {
  mf::Domain d;
  d.kind = "surface";
  d.coordinate = "eigenvalue";
  const std::vector<double> occupied{1, 2, 3, 8, 16, 32, 64, 100, 162};
  for (std::size_t j = 0; j < occupied.size(); ++j) { d.levels.push_back(static_cast<int>(j)); d.scales.push_back(4 * M_PI * occupied[j] / area); }
  d.top = d.scales.back();
  return d;
}
Eigen::VectorXd spaced(double a, double b, int n) { return Eigen::VectorXd::LinSpaced(n, a, b); }
double tightness(const mf::FactorBank& bank) {
  const Eigen::MatrixXd G = mf::gains(bank, spaced(0, 2 * bank.domain.top, 20001));
  return (G.array().square().rowwise().sum() - 1).abs().maxCoeff();
}
}  // namespace

int main() {
  // 1. one band per grid level in each mode
  {
    const mf::FactorBank two = mf::design(line("dyadic", 2)), four = mf::design(line("dyadic", 4)), uniform = mf::design(line("uniform", 0));
    CHECK(two.size() == 11 && four.size() == 6);
    for (const auto& bank : {two, four})
      for (int level : bank.domain.levels) CHECK(bank.bandsAt(level).size() == 1);
    CHECK(two.bands.back().level == 0 && std::isinf(two.bands.back().hi) && two.bands.back().lo == 62.5);   // the top band: above the next coarser level
    CHECK(four.bands[1].lo == 125.0 / 1024 && four.bands[1].hi == 125.0 / 256);                           // a ratio-4 band spans two octaves
    CHECK(uniform.size() == 2 && uniform.bands[0].level == 5 && uniform.bands[0].hi == 125.0 / 32 && uniform.bands[1].level == -1);
    const mf::FactorBank all = mf::design(line("uniform", 0, 0));
    CHECK(all.size() == 1 && tightness(all) < 1e-12);                                                     // the level at the top: one all-pass band
    const mf::FactorBank voices = mf::design(line("dyadic", 2), {mf::Shape::meyer, 3});
    CHECK(voices.size() == 1 + 9 * 3 + 1 && voices.bandsAt(4).size() == 3);
    bool refused = false;
    try { mf::Domain bad = line("dyadic", 2); std::swap(bad.scales[0], bad.scales[1]); mf::design(bad); } catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused);
    const mf::FactorBank gabor = mf::design(line("uniform", 0), {mf::Shape::gabor});
    CHECK(gabor.bandwidth == 125.0 / 32 && gabor.size() == 33 && gabor.bands[0].level == 5 && gabor.bands.back().level == -1);
    const mf::FactorBank gaussian = mf::design(line("dyadic", 2), {mf::Shape::gaussian});
    CHECK(gaussian.size() == 11 && !gaussian.tight && std::abs(gaussian.bands[0].gain(0.0) - 1) < 1e-15);
  }

  // 2. Meyer: a tight frame, whatever the spacing of the levels
  {
    for (const auto& d : {line("dyadic", 2), line("dyadic", 4), line("uniform", 0), surface(4 * M_PI)}) {
      const mf::FactorBank bank = mf::design(d);
      CHECK(bank.tight && tightness(bank) < 1e-12);
    }
    const mf::FactorBank close = mf::design(surface(4 * M_PI));
    CHECK(close.halfWidths[1] < 1.0 / 3 && std::abs(close.halfWidths[1] - std::log2(1.5) / 2) < 1e-12);   // levels 2 and 3 cells: 0.58 octave apart
    CHECK(tightness(mf::design(line("dyadic", 2), {mf::Shape::meyer, 4})) < 1e-12);
  }

  // 3. a line's bank is the time filterbank's Meyer frame on the same edges
  {
    const mf::FactorBank bank = mf::design(line("dyadic", 2));
    tf::Design design(tf::Family::Meyer, 1.0, tf::Sides::Analytic);
    for (int k = 10; k >= 1; --k) design.edges.push_back(250.0 / std::exp2(k + 1));
    const tf::TimeFilterbank time = tf::timeBank(design, 1024, 250.0);
    const Eigen::VectorXd f = spaced(0.01, 124.99, 4001);
    CHECK(time.size() == bank.size() && (mf::gains(bank, f) - tf::gains(time, f)).cwiseAbs().maxCoeff() < 1e-12);
  }

  // 4. an icosphere, its modes truncated: coverage, the routes, the Chebyshev fallback
  {
    std::vector<double> Vx;
    std::vector<int32_t> F;
    icosphere(2, Vx, F);
    const auto mesh = nxr::geometry::surfaceArrays(Vx.data(), static_cast<int>(Vx.size() / 3), F.data(), static_cast<int>(F.size() / 3));
    const nxr::geometry::DECOperators dec = nxr::geometry::assembleDECOperators(mesh);
    const Eigen::VectorXd star0 = dec.hodge0.diagonal();
    const Eigen::SparseMatrix<double> L = nxr::geometry::cotanLaplacian(mesh), M = dec.hodge0;
    const Eigen::Index n = star0.size();
    Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> full{Eigen::MatrixXd(L), Eigen::MatrixXd(M)};
    const Eigen::VectorXd lambda = full.eigenvalues().cwiseMax(0.0);
    const Eigen::MatrixXd Phi = full.eigenvectors();   // Phi' M Phi = I
    const mf::FactorBank bank = mf::design(surface(star0.sum()));
    const int K = 60;
    auto solved = [&](int count) {
      mf::SolvedModes s;
      s.modes = std::make_shared<const nxr::spectral::ModeAnalysis>(nxr::spectral::modeAnalysis(Phi.leftCols(count), star0, std::vector<int>(count, 0),
                                                                                                  nxr::spectral::ModeKinds::exact, nxr::spectral::ModeNormalisation::unit_mass));
      s.eigenvalues = lambda.head(count);
      return s;
    };
    ops::Space space;
    space.manifold = "icosphere";
    space.size = n;
    space.metric = ops::Metric::diagonal(star0);
    const mf::Applied applied = mf::apply(bank, solved(K), space, L, M);
    const double lambdaK = lambda(K - 1);
    std::mt19937 rng(3);
    std::normal_distribution<double> normal;
    Eigen::MatrixXd x(n, 2);
    for (Eigen::Index i = 0; i < x.size(); ++i) x(i) = normal(rng);
    auto mNorm = [&](const Eigen::MatrixXd& y) { return std::sqrt((y.transpose() * star0.asDiagonal() * y).trace()); };
    int modes = 0, chebyshev = 0, partial = 0;
    for (int b = 0; b < bank.size(); ++b) {
      const mf::Band& band = bank.bands[static_cast<std::size_t>(b)];
      const mf::BandRoute& r = applied.routes[static_cast<std::size_t>(b)];
      CHECK(r.coverage >= 0 && r.coverage <= 1 + 1e-12);
      if (band.supportHi <= lambdaK) CHECK(r.coverage == 1.0 && r.route == mf::Route::modes);
      if (band.supportLo >= lambdaK) CHECK(r.coverage < 1e-12);
      if (r.coverage > 1e-6 && r.coverage < 1 - 1e-6) ++partial;
      Eigen::VectorXd g(n);
      for (Eigen::Index k = 0; k < n; ++k) g(k) = band.gain(lambda(k));
      const Eigen::MatrixXd exact = Phi * g.asDiagonal() * Phi.transpose() * star0.asDiagonal() * x;
      const Eigen::MatrixXd got = applied.bands[static_cast<std::size_t>(b)].apply(x.cast<std::complex<double>>()).real();
      const double error = mNorm(got - exact) / mNorm(x);
      std::printf("  band %d level %d [%g, %g]: coverage %.6f, %s, error %.2e (gain error %.2e)\n", b, band.level, band.supportLo, band.supportHi, r.coverage,
                  mf::routeName(r.route), error, r.polynomialError);
      if (r.route == mf::Route::modes) { ++modes; CHECK(error < 1e-10); }
      else { ++chebyshev; CHECK(r.polynomialError < 1e-3 && error <= r.polynomialError * 1.01 + 1e-12); }   // ||g(A) - p(A)||_M <= sup |g - p|
    }
    CHECK(modes > 0 && chebyshev > 0 && partial > 0 && !applied.complete && applied.interval >= lambda(n - 1));
    bool refused = false;
    try { mf::apply(bank, solved(K), space, L, M, {mf::Beyond::refuse}); } catch (const std::invalid_argument& e) { refused = std::string(e.what()).find("beyond") != std::string::npos; }
    CHECK(refused);
    const mf::Applied complete = mf::apply(bank, solved(static_cast<int>(n)), space);   // every mode: every band by modes, no stiffness needed
    CHECK(complete.complete);
    for (const auto& r : complete.routes) CHECK(r.route == mf::Route::modes);
  }

  // 5. a product: atoms are pairs of bands; gains and synthesis are Kronecker products of the factors'
  {
    const mf::Filterbank joint = mf::design(std::vector<mf::Domain>{surface(4 * M_PI), line("dyadic", 4)});
    const mf::FactorBank& space = joint.factors[0];
    const mf::FactorBank& time = joint.factors[1];
    CHECK(joint.size() == space.size() * time.size());
    for (int level : space.domain.levels)
      for (int k : time.domain.levels) {
        const auto atoms = joint.atomsAt({level, k});
        CHECK(atoms.size() == 1 && joint.levelsOf(atoms[0]) == (std::vector<int>{level, k}));
      }
    const Eigen::VectorXd lambda = spaced(0, 200, 7), f = spaced(0, 125, 5);
    const Eigen::MatrixXd G = mf::gains(joint, {lambda, f}), Gs = mf::gains(space, lambda), Gt = mf::gains(time, f);
    double worst = 0;
    for (Eigen::Index p2 = 0; p2 < f.size(); ++p2)
      for (Eigen::Index p1 = 0; p1 < lambda.size(); ++p1)
        for (int a2 = 0; a2 < time.size(); ++a2)
          for (int a1 = 0; a1 < space.size(); ++a1)
            worst = std::max(worst, std::abs(G(p1 + lambda.size() * p2, a1 + space.size() * a2) - Gs(p1, a1) * Gt(p2, a2)));
    CHECK(worst < 1e-15);
    // the synthesis on each factor: [points x points * bands], coefficients point-major within a band; the joint's on the product, first factor fastest
    auto synthesis = [](const Eigen::MatrixXd& g) {
      Eigen::MatrixXd S = Eigen::MatrixXd::Zero(g.rows(), g.rows() * g.cols());
      for (Eigen::Index a = 0; a < g.cols(); ++a) S.block(0, a * g.rows(), g.rows(), g.rows()) = g.col(a).asDiagonal();
      return S;
    };
    auto plain = [](const std::string& name, Eigen::Index size) { ops::Space s; s.manifold = name; s.size = size; return s; };
    const Eigen::Index P1 = lambda.size(), P2 = f.size(), A1 = space.size(), A2 = time.size();
    const ops::LinearOperator S1 = ops::dense(synthesis(Gs), plain("space bands", P1 * A1), plain("eigenvalue", P1));
    const ops::LinearOperator S2 = ops::dense(synthesis(Gt), plain("time bands", P2 * A2), plain("frequency", P2));
    const ops::LinearOperator kron = ops::kronecker(S1, S2);
    Eigen::MatrixXd J = Eigen::MatrixXd::Zero(P1 * P2, P1 * A1 * P2 * A2);
    for (Eigen::Index p2 = 0; p2 < P2; ++p2)
      for (Eigen::Index p1 = 0; p1 < P1; ++p1)
        for (Eigen::Index a2 = 0; a2 < A2; ++a2)
          for (Eigen::Index a1 = 0; a1 < A1; ++a1) J(p1 + P1 * p2, (p1 + P1 * a1) + P1 * A1 * (p2 + P2 * a2)) = G(p1 + P1 * p2, a1 + A1 * a2);
    Eigen::MatrixXcd c(P1 * A1 * P2 * A2, 2);
    std::mt19937 rng(9);
    std::normal_distribution<double> normal;
    for (Eigen::Index i = 0; i < c.size(); ++i) c(i) = normal(rng);
    CHECK((kron.apply(c) - J * c).norm() <= 1e-12 * (J * c).norm());
  }
  return nxrtest::finish("test_manifold_filterbank");
}
