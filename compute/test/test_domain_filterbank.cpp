// THE FILTERBANK ON STATED DOMAINS (nxr/signal/domain_filterbank.h): the three filterbanks with their edges from the grid, on synthetic domains and an icosphere:
//   1. one filter per grid level in each mode (ratio 2, ratio 4, uniform), the top filter open-ended above the next coarser level's scale; a line's is
//      the time filterbank's Meyer frame, an eigenvalue factor's the graph filterbank's; a level at the domain's top: one all-pass filter;
//   2. a tight frame (sum of g^2 = 1) on [0, 2 top], also where neighbouring levels are closer than two half-widths (each edge its own half-width);
//   3. on an icosphere whose modes are truncated at lambda_K: each filter's coverage; a filter within the modes applied by them (gwt) equals the exact
//      result (the full eigensolve of the small mesh); a filter beyond, by its Chebyshev series (gwt), within its stated gain error;
//   4. a product's bank is the joint filterbank: its atoms' gains the products of the factors', the atom -> level and level -> atom lookups;
//   5. one grid level gives a one-member bank (a filter) of each kind; gains for chosen filters equal those columns of every filter's.
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

#include "check.h"
#include "mesh_helpers.h"
#include "nxr/exterior_calculus/dec.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/signal/domain_filterbank.h"
#include "nxr/spectral_geometry/graphwavelet.h"

namespace mf = nxr::spectral::domainfilterbank;
namespace fb = nxr::spectral::graphfilterbank;
namespace gt = nxr::spectral::graphtransforms;

namespace {
// the banks on given domains with the half-width the caller states (there is no default): 1/3 octave here
mf::Filterbank bank_on(const std::vector<mf::FilterDomain>& domains, std::optional<double> halfWidth = 1.0 / 3.0) { return mf::filterbank_on(domains, halfWidth); }
// a line of 1024 samples at 250 Hz: level k (0 the finest) stands for 125 / 2^k Hz
mf::FilterDomain line(const std::string& mode, int ratio, int uniformLevel = 5) {
  mf::FilterDomain d;
  d.kind = "line";
  d.coordinate = "frequency";
  d.top = 125.0;
  d.count = 1024;
  d.mode = mode;
  if (mode == "uniform") { d.levels = {uniformLevel}; d.scales = {125.0 / std::exp2(uniformLevel)}; return d; }
  for (int k = 10; k >= 0; --k)
    if (k % (ratio == 4 ? 2 : 1) == 0) { d.levels.push_back(k); d.scales.push_back(125.0 / std::exp2(k)); }
  return d;
}
// a surface whose occupied grid cells do not double (Weyl: lambda = 4 pi n / A); the vertex level's scale is the top, 4 pi 162 / A
mf::FilterDomain surface(double area) {
  mf::FilterDomain d;
  d.kind = "surface";
  d.coordinate = "eigenvalue";
  const std::vector<double> occupied{1, 2, 3, 8, 16, 32, 64, 100, 162};
  for (std::size_t j = 0; j < occupied.size(); ++j) { d.levels.push_back(static_cast<int>(j)); d.scales.push_back(4 * M_PI * occupied[j] / area); }
  d.top = d.scales.back();
  return d;
}
Eigen::VectorXd spaced(double a, double b, int n) { return Eigen::VectorXd::LinSpaced(n, a, b); }
double tightness(const mf::Filterbank& bank) {
  const Eigen::MatrixXd G = mf::filterbank_gains(bank, {spaced(0.01, 2 * bank.domains[0].top, 20001)});
  return (G.array().square().rowwise().sum() - 1).abs().maxCoeff();
}
template <class Call>
bool throwsInvalid(Call call) {
  try { call(); } catch (const std::invalid_argument&) { return true; }
  return false;
}
bool refused(const mf::FilterDomain& d) {
  try { bank_on({d}); } catch (const std::invalid_argument&) { return true; }
  return false;
}
}  // namespace

int main() {
  // 1. one filter per grid level in each mode
  {
    const mf::Filterbank two = bank_on({line("dyadic", 2)}), four = bank_on({line("dyadic", 4)}), uniform = bank_on({line("uniform", 0)});
    CHECK(two.time && !two.graph && two.size() == 11 && four.size() == 6);
    for (const auto* bank : {&two, &four})
      for (int level : bank->domains[0].levels) CHECK(bank->atomsAt({level}).size() == 1);
    CHECK(two.levels[0].back() == 0 && two.time->members.back().lo == 62.5);   // the top filter: above the next coarser level
    CHECK(four.time->members[1].lo == 125.0 / 1024 && four.time->members[1].hi == 125.0 / 256);   // a ratio-4 filter spans two octaves
    CHECK(uniform.size() == 2 && uniform.levels[0] == (std::vector<int>{5, -1}) && uniform.time->members[0].hi == 125.0 / 32);
    const mf::Filterbank atTop = bank_on({line("uniform", 0, 0)});   // the level at the top: one filter, the all-pass
    CHECK(atTop.size() == 1 && atTop.levels[0] == (std::vector<int>{0}));
    mf::FilterDomain bad = line("dyadic", 2);
    std::swap(bad.scales[0], bad.scales[1]);
    CHECK(refused(bad));
    const mf::Filterbank space = bank_on({surface(4 * M_PI)});
    CHECK(space.graph && !space.time && space.size() == 9);
  }

  // 2. a tight frame, whatever the spacing of the levels
  {
    for (const auto& d : {line("dyadic", 2), line("dyadic", 4), line("uniform", 0), surface(4 * M_PI)}) CHECK(tightness(bank_on({d})) < 1e-12);
    const mf::Filterbank close = bank_on({surface(4 * M_PI)});
    CHECK(close.graph->halfWidths[1] < 1.0 / 3 && std::abs(close.graph->halfWidths[1] - std::log2(1.5) / 2) < 1e-12);   // levels 2 and 3 cells: 0.58 octave apart
    CHECK(close.graph->halfWidths[4] == 1.0 / 3);   // 8, 16, 32 cells: an octave each side
  }

  // 3. an icosphere, its modes truncated: coverage; within, the modes; beyond, the Chebyshev series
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
    const mf::Filterbank bank = bank_on({surface(star0.sum())});
    const fb::GraphFilterbank& g = *bank.graph;
    const int K = 60, order = 80;
    const double lambdaK = lambda(K - 1);
    const gt::EigenTransform truncated{Phi.leftCols(K), lambda.head(K), M};
    const gt::ChebyshevOperator chebyshev(L, M, 0.0, order);
    CHECK(chebyshev.lmax() >= lambda(n - 1));
    const std::vector<double> cover = fb::coverage(g, bank.domains[0].top, lambdaK);
    std::mt19937 rng(3);
    std::normal_distribution<double> normal;
    Eigen::MatrixXd x(n, 2);
    for (Eigen::Index i = 0; i < x.size(); ++i) x(i) = normal(rng);
    auto mNorm = [&](const Eigen::MatrixXd& y) { return std::sqrt((y.transpose() * star0.asDiagonal() * y).trace()); };
    int modes = 0, series = 0, partial = 0;
    for (int b = 0; b < g.size(); ++b) {
      const double c = cover[static_cast<std::size_t>(b)];
      CHECK(c >= 0 && c <= 1 + 1e-12);
      if (c > 1e-6 && c < 1 - 1e-6) ++partial;
      Eigen::VectorXd gain(n);
      for (Eigen::Index k = 0; k < n; ++k) gain(k) = g.members[static_cast<std::size_t>(b)].gain(lambda(k));
      const Eigen::MatrixXd exact = Phi * gain.asDiagonal() * Phi.transpose() * star0.asDiagonal() * x;
      const bool within = b < static_cast<int>(g.edges.size()) && g.edges[static_cast<std::size_t>(b)] * std::exp2(g.halfWidths[static_cast<std::size_t>(b)]) <= lambdaK;
      if (within) {
        ++modes;
        CHECK(c == 1.0 && mNorm(nxr::spectral::gwt(g, b, truncated, x) - exact) / mNorm(x) < 1e-10);
      } else {
        ++series;
        const double gainError = gt::chebyshevError(g.members[static_cast<std::size_t>(b)].gain, chebyshev.lmax(), order);
        const double error = mNorm(nxr::spectral::gwt(g, b, chebyshev, x) - exact) / mNorm(x);
        std::printf("  filter %d level %d: coverage %.6f, chebyshev error %.2e (gain error %.2e)\n", b, bank.levels[0][static_cast<std::size_t>(b)], c, error, gainError);
        CHECK(gainError < 1e-3 && error <= gainError * 1.01 + 1e-12);   // ||g(A) - p(A)||_M <= sup |g - p|
      }
    }
    CHECK(modes > 0 && series > 0 && partial > 0 && cover.back() < 1e-12);
  }

  // 4. a product: the joint filterbank; atoms are pairs of filters, their gains the products of the factors'
  {
    const mf::Filterbank joint = bank_on({surface(4 * M_PI), line("dyadic", 4)});
    CHECK(joint.joint && joint.size() == joint.joint->size() && joint.size() == joint.graph->size() * joint.time->size());
    for (int level : joint.domains[0].levels)
      for (int k : joint.domains[1].levels) {
        const auto atoms = joint.atomsAt({level, k});
        CHECK(atoms.size() == 1 && joint.levelsOf(atoms[0]) == (std::vector<int>{level, k}));
        const std::vector<int> f = joint.filtersOf(atoms[0]);
        const auto& ix = joint.joint->index[static_cast<std::size_t>(atoms[0])];
        CHECK(static_cast<std::size_t>(f[0]) == ix.g && static_cast<std::size_t>(f[1]) == ix.t);
      }
    const Eigen::VectorXd lambda = spaced(0, 200, 7), f = spaced(0.5, 124, 5);
    const Eigen::MatrixXd G = mf::filterbank_gains(joint, {lambda, f}), Gs = fb::gains(*joint.graph, lambda), Gt = nxr::spectral::timefilterbank::gains(*joint.time, f);
    double worst = 0;
    for (std::int64_t a = 0; a < joint.size(); ++a) {
      const std::vector<int> b = joint.filtersOf(a);
      for (Eigen::Index p2 = 0; p2 < f.size(); ++p2)
        for (Eigen::Index p1 = 0; p1 < lambda.size(); ++p1)
          worst = std::max(worst, std::abs(G(p1 + lambda.size() * p2, a) - Gs(p1, b[0]) * Gt(p2, b[1])));
    }
    CHECK(worst < 1e-15);
    const mf::Filterbank swapped = bank_on({line("dyadic", 4), surface(4 * M_PI)});   // a line first: the line's points fastest
    const Eigen::MatrixXd H = mf::filterbank_gains(swapped, {f, lambda});
    const std::int64_t a = swapped.atomOf({2, 3});
    CHECK(std::abs(H(1 + f.size() * 4, a) - Gt(1, 2) * Gs(4, 3)) < 1e-15);
    bool twoLines = false;
    try { bank_on({line("dyadic", 2), line("dyadic", 4)}); } catch (const std::invalid_argument&) { twoLines = true; }
    CHECK(twoLines);
  }
  // 5. a filterbank with one member is a filter: one grid level gives the all-pass filter, in each kind; and gains for chosen filters only
  {
    mf::FilterDomain oneLine = line("dyadic", 2), oneSurface = surface(4 * M_PI);
    oneLine.levels = {3}; oneLine.scales = {125.0 / 8};
    oneSurface.levels = {8}; oneSurface.scales = {oneSurface.top};
    const mf::Filterbank t = bank_on({oneLine}), g = bank_on({oneSurface}), j = bank_on({oneSurface, oneLine});
    CHECK(t.size() == 1 && g.size() == 1 && j.size() == 1 && j.joint && j.levelsOf(0) == (std::vector<int>{8, 3}));
    const Eigen::VectorXd f = spaced(0.5, 124.5, 9), lambda = spaced(0, 300, 11);
    CHECK((mf::filterbank_gains(t, {f}).array() - 1).abs().maxCoeff() < 1e-15);   // all-pass over (0, Nyquist)
    CHECK((mf::filterbank_gains(g, {lambda}).array() - 1).abs().maxCoeff() < 1e-15);
    CHECK((mf::filterbank_gains(j, {lambda, f}).array() - 1).abs().maxCoeff() < 1e-15);
    CHECK(tightness(t) < 1e-12 && tightness(g) < 1e-12);
    CHECK(fb::dyadic({}, 1.0 / 3.0).size() == 1);   // the graph filterbank itself (no edges: the half-width is stated, unused)
    const mf::Filterbank joint = bank_on({surface(4 * M_PI), line("dyadic", 4)});
    const Eigen::MatrixXd all = mf::filterbank_gains(joint, {lambda, f}), two = mf::filterbank_gains(joint, {lambda, f}, std::vector<std::int64_t>{5, 0});
    CHECK(two.cols() == 2 && (two.col(0) - all.col(5)).cwiseAbs().maxCoeff() == 0 && (two.col(1) - all.col(0)).cwiseAbs().maxCoeff() == 0);
    const mf::Filterbank space = bank_on({surface(4 * M_PI)});
    const Eigen::MatrixXd spaceAll = mf::filterbank_gains(space, {lambda}), spaceOne = mf::filterbank_gains(space, {lambda}, std::vector<std::int64_t>{3});
    CHECK((spaceOne.col(0) - spaceAll.col(3)).cwiseAbs().maxCoeff() == 0);
    bool outside = false;
    try { mf::filterbank_gains(space, {lambda}, std::vector<std::int64_t>{99}); } catch (const std::invalid_argument&) { outside = true; }
    CHECK(outside);
    // the spectral form's analysis and synthesis: a field's coefficients at the points, analysed by every filter and synthesised by the duals, come back
    // where the bank covers (a tight Meyer frame: everywhere); the joint bank on the product's points the same; one filter wanted is the filter
    for (const auto* b : {&space, &joint}) {
      const std::vector<Eigen::VectorXd> at = b == &space ? std::vector<Eigen::VectorXd>{lambda} : std::vector<Eigen::VectorXd>{lambda, f};
      const Eigen::Index points = b == &space ? lambda.size() : lambda.size() * f.size();
      const Eigen::MatrixXcd C = Eigen::MatrixXcd::Random(points, 3);
      const auto W = mf::filterbank_analysis(*b, at, C);
      CHECK(static_cast<std::int64_t>(W.size()) == b->size() && (mf::filterbank_synthesis(*b, at, W) - C).cwiseAbs().maxCoeff() < 1e-12);
      const auto one = mf::filterbank_analysis(*b, at, C, std::vector<std::int64_t>{1});
      CHECK(one.size() == 1 && (one[0] - W[1]).cwiseAbs().maxCoeff() == 0);
    }
  }
  {   // no default half-width: a bank refuses without one, naming the option
    std::string why;
    try { bank_on({line("dyadic", 2)}, std::nullopt); } catch (const std::invalid_argument& e) { why = e.what(); }
    CHECK(why.find("half-width") != std::string::npos && why.find("no default") != std::string::npos);
    why.clear();
    try { bank_on({surface(4 * M_PI)}, std::nullopt); } catch (const std::invalid_argument& e) { why = e.what(); }
    CHECK(why.find("half-width") != std::string::npos);
  }
  {   // the domain a grid's stated structure gives: a line's Nyquist is the last stated level's scale x size and its count round(measure x 2 x Nyquist); levels ascending by scale
    const auto line_domain = mf::domainOfGridStructure("line", "dyadic", "rows", {{3, 4.0, 2.0}, {2, 2.0, 1.0}, {1, 1.0, 1.0}}, 10.0, std::nullopt);
    CHECK(line_domain.coordinate == "frequency" && line_domain.top == 1.0 && line_domain.count == 20 && line_domain.scales == (std::vector<double>{1.0, 2.0, 4.0}));
    CHECK(line_domain.levels == (std::vector<int>{1, 2, 3}) && line_domain.source == "rows" && line_domain.mode == "dyadic");
    const auto surface_domain = mf::domainOfGridStructure("surface", "uniform", "computed", {{1, 2.0, 1.0}}, std::nullopt, 12.5);
    CHECK(surface_domain.coordinate == "eigenvalue" && surface_domain.top == 12.5 && surface_domain.mode == "uniform" && surface_domain.source == "computed");
    CHECK(throwsInvalid([] { mf::domainOfGridStructure("line", "dyadic", "rows", {{1, 1.0, 1.0}}, std::nullopt, std::nullopt); }));
    CHECK(throwsInvalid([] { mf::domainOfGridStructure("surface", "dyadic", "rows", {{1, 1.0, 1.0}}, std::nullopt, std::nullopt); }));
    CHECK(throwsInvalid([] { mf::domainOfGridStructure("line", "dyadic", "rows", {}, 1.0, std::nullopt); }));
  }
  return nxrtest::finish("test_domain_filterbank");
}
