// nxr::signal source_flow on synthetic data (random kernels and coordinates, an icosphere's complex and its Hodge-Dirac modes):
//   selectVertexRows: a vertex range and a glued-style selection, the bridge rows exactly zero;
//   synthesisFromAnalysis: analysis x synthesis = I for mass-orthonormal coordinates;
//   bandReadouts: the bands add back to the kernel exactly; a band below the last equals the vertex filter Phi g Phiᵀ M W (the reference's band kernel); with every mode kept and the
//     last band's gain zero on them, the last band is the kernel's content outside the modes, zero for a complete basis;
//   (the flow readout through these readouts: test_flow_readout)
#include <cmath>
#include <complex>
#include <iostream>
#include <random>

#include "mesh_helpers.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/spectral_geometry/dirac.h"
#include "nxr/spectral_geometry/eigen.h"
#include "nxr/spectral_geometry/intrinsic_forms.h"
#include "nxr/spectral_geometry/source_flow.h"
#include "nxr/signal/spectral_flow.h"

static int failures = 0;
#define EXPECT(cond, msg) do { if (cond) std::cout << "  [PASS] " << msg << "\n"; else { std::cout << "  [FAIL] " << msg << "\n"; ++failures; } } while (0)

int main() {
  std::cout << "test_source_flow\n";
  namespace ns = nxr::spectral;
  using cd = std::complex<double>;
  std::mt19937 rng(5);
  std::normal_distribution<double> nd(0, 1);
  auto randn = [&](Eigen::Index r, Eigen::Index c) { Eigen::MatrixXd m(r, c); for (Eigen::Index i = 0; i < r; ++i) for (Eigen::Index j = 0; j < c; ++j) m(i, j) = nd(rng); return m; };
  auto crandn = [&](Eigen::Index r, Eigen::Index c) { return Eigen::MatrixXcd(randn(r, c).cast<cd>() + cd(0, 1) * randn(r, c).cast<cd>()); };
  auto relative = [](const Eigen::MatrixXd& a, const Eigen::MatrixXd& b) { return (a - b).cwiseAbs().maxCoeff() / std::max(1e-300, b.cwiseAbs().maxCoeff()); };

  // ── selectVertexRows ──
  {
    const Eigen::MatrixXd kernel = randn(3 * 6, 4);
    const std::vector<std::int64_t> hemisphere = {3, 4, 5}, glued = {0, 2, -1, 5};
    const Eigen::MatrixXd h = ns::selectVertexRows(kernel, hemisphere, 3), g = ns::selectVertexRows(kernel, glued, 3);
    EXPECT(h.rows() == 9 && (h - kernel.bottomRows(9)).cwiseAbs().maxCoeff() == 0, "a hemisphere: its vertex range's rows");
    EXPECT(g.middleRows(6, 3).cwiseAbs().maxCoeff() == 0 && (g.middleRows(3, 3) - kernel.middleRows(6, 3)).cwiseAbs().maxCoeff() == 0, "glued: rows selected, the bridge exactly zero");
    bool refused = false;
    try { ns::selectVertexRows(kernel, {7}, 3); } catch (const std::invalid_argument&) { refused = true; }
    EXPECT(refused, "refused: a source vertex outside the rows");
  }

  // ── an icosphere, its complex and its modes ──
  std::vector<double> Vx; std::vector<int32_t> F;
  icosphere(2, Vx, F, 1.0);
  const int nV = static_cast<int>(Vx.size() / 3), nF = static_cast<int>(F.size() / 3);
  const auto surface = nxr::geometry::surfaceArrays(Vx.data(), nV, F.data(), nF);
  const ns::IntrinsicComplex c = ns::intrinsicComplex(surface);
  const auto h = nxr::geometry::hodgedirac::assemble(surface);
  nxr::geometry::HodgeSolveOptions so; so.limit = 60;
  const ns::Modes md = ns::modesOf(nxr::geometry::hodgeDiracEigensolve(h, 120, false, so), h.nV, h.nE, h.nF);
  // the field coordinates: the constant and the exact modes' vertex parts, each at unit mass norm
  std::vector<int> exact;
  for (Eigen::Index k = 0; k < md.mu.size(); ++k) if (md.kind[static_cast<std::size_t>(k)] == 0) exact.push_back(static_cast<int>(k));
  const Eigen::Index K = static_cast<Eigen::Index>(exact.size()) + 1;
  Eigen::MatrixXd Phi(nV, K);
  Eigen::VectorXd mu(K);
  Phi.col(0).setConstant(1.0 / std::sqrt(c.star0.sum())); mu(0) = 0;
  for (Eigen::Index j = 1; j < K; ++j) { Phi.col(j) = md.P.col(exact[static_cast<std::size_t>(j - 1)]); Phi.col(j) /= std::sqrt(Phi.col(j).cwiseAbs2().dot(c.star0)); mu(j) = md.mu(exact[static_cast<std::size_t>(j - 1)]); }
  const Eigen::MatrixXd analysis = Phi.transpose() * c.star0.asDiagonal();
  EXPECT((analysis * Phi - Eigen::MatrixXd::Identity(K, K)).cwiseAbs().maxCoeff() < 1e-8, "the coordinates are mass-orthonormal");
  EXPECT((ns::synthesisFromAnalysis(analysis, c.star0) - Phi).cwiseAbs().maxCoeff() < 1e-12, "synthesisFromAnalysis gives the synthesis back");

  // ── bandReadouts ──
  {
    const int channels = 7;
    const Eigen::MatrixXd W = randn(3 * nV, channels);                    // a free-orientation kernel, vertex-major
    Eigen::MatrixXd modeOperator(3 * K, channels);                         // (I3 ⊗ Phiᵀ M) W, component-major
    const Eigen::MatrixXd Wc = ns::componentMajor(W, 3);
    for (int comp = 0; comp < 3; ++comp) modeOperator.middleRows(comp * K, K) = analysis * Wc.middleRows(comp * nV, nV);
    Eigen::VectorXd logMu(K);
    for (Eigen::Index j = 0; j < K; ++j) logMu(j) = mu(j) > 0 ? std::log2(mu(j)) : -std::numeric_limits<double>::infinity();
    const Eigen::MatrixXd gains = ns::cosineSquaredPartition(logMu, {std::log2(mu(2)), std::log2(mu(6)), std::log2(mu(K - 1))});
    const std::vector<Eigen::MatrixXd> bands = ns::bandReadouts(modeOperator, Phi, gains, W, 3);
    Eigen::MatrixXd sum = Eigen::MatrixXd::Zero(3 * nV, channels);
    for (const auto& b : bands) sum += b;
    EXPECT(relative(sum, Wc) < 1e-12, "the bands add back to the kernel");
    const Eigen::MatrixXd filter = Phi * gains.row(1).transpose().asDiagonal() * analysis;   // the reference's band kernel Phi g Phiᵀ M W, per component
    EXPECT(relative(bands[1].middleRows(nV, nV), filter * Wc.middleRows(nV, nV)) < 1e-10, "a band = Phi g Phiᵀ M W");
    const Eigen::MatrixXd outside = Wc.middleRows(0, nV) - Phi * analysis * Wc.middleRows(0, nV);
    const Eigen::MatrixXd lastOwn = Phi * gains.row(2).transpose().asDiagonal() * analysis * Wc.middleRows(0, nV);
    EXPECT(relative(bands[2].middleRows(0, nV), lastOwn + outside) < 1e-10, "the last band = its own gain + the content outside the modes");
  }

  // ── sourcePairOperators ──
  {
    const int n = 5;
    const Eigen::MatrixXd kernel = randn(3 * nV, n);
    const Eigen::MatrixXcd w = crandn(n, 9);
    const Eigen::MatrixXcd C = w * w.adjoint();                                    // a cell's cross-spectrum, Hermitian
    const Eigen::Index K = md.mu.size();
    const ns::SourcePairOperators ops = ns::sourcePairOperators(c, md, kernel, analysis, std::int64_t(1) << 30, 1);
    // the source quantities written out: the edge phase current, the source power
    Eigen::VectorXd J(c.nE), p(nV);
    for (int v = 0; v < nV; ++v) { double s = 0; for (int comp = 0; comp < 3; ++comp) { const Eigen::VectorXd k = kernel.row(3 * v + comp).transpose(); s += k.dot(C.real() * k); } p(v) = s; }
    Eigen::VectorXd G(c.nE);
    for (int e = 0; e < c.nE; ++e) {
      const int tail = c.edges[static_cast<std::size_t>(2 * e)], tip = c.edges[static_cast<std::size_t>(2 * e + 1)];
      cd s = 0;
      for (int comp = 0; comp < 3; ++comp) s += (kernel.row(3 * tail + comp).cast<cd>() * C * kernel.row(3 * tip + comp).transpose().cast<cd>())(0, 0);
      J(e) = s.imag(); G(e) = 0.5 * (p(tip) - p(tail));
    }
    const Eigen::MatrixXd projectedJ = ns::projectOneForm(c, md, J), projectedG = ns::projectOneForm(c, md, G);
    Eigen::VectorXd lagged(n * (n - 1) / 2), real(n * (n + 1) / 2);
    for (int i = 0, q = 0, r = 0; i < n; ++i) for (int j = i; j < n; ++j) { real(r++) = C(i, j).real(); if (j > i) lagged(q++) = C(i, j).imag(); }
    EXPECT(ops.current.rows() == K && relative(ops.current * lagged, projectedJ) < 1e-10, "Q: the edge phase current's coefficients");
    EXPECT(relative(ops.standing * real, projectedG) < 1e-10, "R: the standing part's coefficients");
    EXPECT(ops.power.rows() == analysis.rows() && relative(ops.power * real, analysis * p) < 1e-10, "the power operator: the source power analysed");
    // batches and threads: bit-identical
    const std::int64_t small = 8 * (n * (n - 1) / 2 + K + analysis.rows()) * 7;
    const ns::SourcePairOperators many = ns::sourcePairOperators(c, md, kernel, analysis, small, 3);
    const ns::SourcePairOperators one = ns::sourcePairOperators(c, md, kernel, analysis, small, 1);
    EXPECT((many.current - one.current).cwiseAbs().maxCoeff() == 0 && (many.standing - one.standing).cwiseAbs().maxCoeff() == 0 && (many.power - one.power).cwiseAbs().maxCoeff() == 0,
           "in many batches: the same on one thread or three, to the bit");
    EXPECT(relative(many.current, ops.current) < 1e-12 && relative(many.standing, ops.standing) < 1e-12, "in many batches: the same operators");
    // the float 2-form parts (as a package stores them): the same to float precision
    const Eigen::MatrixXf X2f = md.X2.cast<float>();
    const ns::SourcePairOperators single = ns::sourcePairOperators(c, md.P, X2f, md.mu, md.kind, kernel, analysis, std::int64_t(1) << 30, 1);
    EXPECT(relative(single.current, ops.current) < 1e-5 && relative(single.power, ops.power) == 0, "float 2-form parts: the same to float precision");
    // a subset of the sensors (2, 0, 4) reads its pairs' columns; the swapped pair (2, 0) flips Q's sign
    const std::vector<int> pick = {2, 0, 4};
    Eigen::MatrixXd sub(3 * nV, 3);
    for (int a = 0; a < 3; ++a) sub.col(a) = kernel.col(pick[static_cast<std::size_t>(a)]);
    const ns::SourcePairOperators part = ns::sourcePairOperators(c, md, sub, analysis, std::int64_t(1) << 30, 1);
    auto upperIndex = [&](int i, int j) { return i * n - i * (i - 1) / 2 + (j - i); };          // i <= j
    auto laggedIndex = [&](int i, int j) { return i * (n - 1) - i * (i - 1) / 2 + (j - i - 1); }; // i < j
    double worst = 0;
    for (int a = 0, q = 0, r = 0; a < 3; ++a) for (int b = a; b < 3; ++b) {
      const int i = pick[static_cast<std::size_t>(a)], j = pick[static_cast<std::size_t>(b)];
      worst = std::max(worst, (part.standing.col(r) - ops.standing.col(upperIndex(std::min(i, j), std::max(i, j)))).cwiseAbs().maxCoeff());
      ++r;
      if (b > a) { worst = std::max(worst, (part.current.col(q) - (i < j ? 1.0 : -1.0) * ops.current.col(laggedIndex(std::min(i, j), std::max(i, j)))).cwiseAbs().maxCoeff()); ++q; }
    }
    EXPECT(worst < 1e-12 * ops.current.cwiseAbs().maxCoeff(), "a subset of the sensors: its pairs' columns (a swapped pair's Q negated)");
    bool refused = false;
    try { ns::sourcePairOperators(c, md, kernel.topRows(3), analysis, std::int64_t(1) << 30, 1); } catch (const std::invalid_argument&) { refused = true; }
    EXPECT(refused, "refused: a kernel not on the surface's vertices");
  }


  std::cout << (failures ? "FAILED " : "OK ") << failures << "\n";
  return failures ? 1 : 0;
}
