// nxr::signal spectral_flow on synthetic data (generated signals, random coordinates, an icosphere's edges):
//   padReflect (numpy.pad mode reflect) against explicitly reflected samples: a side, both sides, a side longer than the row (reflected again); rfftBinsIn: the bins
//     of a span; the operator applied before the transform equals after it (a chunk's transform with its overlap: spectral.rfft);
//   normaliseBySumOfSquaredGains (on Gaussian atoms): the squared gains sum to one on the support; cosineSquaredPartition: the gains sum to one at every point;
//   pairFlow on the field coordinates: the pairs of an amplitude partition sum to the whole field's values; the whole field's values equal the direct sums over the draws
//     of the cross-spectrum (power |z|², phaseCurrent(z), Im(conj(z) sharp(d0 z))). (The time cells: test_flow_readout.)
#include <cmath>
#include <complex>
#include <iostream>
#include <random>

#include "mesh_helpers.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/spectral/line/fourier.h"
#include "nxr/spectral/surface/intrinsic_forms.h"
#include "nxr/spectral/joint/flow_readout.h"
#include "nxr/spectral/joint/spectral_flow.h"

// Gaussian gains on a frequency line, standard deviations in Hz, 0 at f <= 0: the test's own synthetic atoms (a kernel set's gains are nxr::spectral::kernelGains)
static Eigen::MatrixXd gaussianGains(const Eigen::VectorXd& frequencies, const std::vector<double>& centres, const std::vector<double>& standardDeviations, double gain) {
  Eigen::MatrixXd g = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(centres.size()), frequencies.size());
  for (std::size_t a = 0; a < centres.size(); ++a)
    for (Eigen::Index k = 0; k < frequencies.size(); ++k) {
      const double f = frequencies(k), sd = standardDeviations[a];
      if (f > 0) g(static_cast<Eigen::Index>(a), k) = gain * std::exp(-(f - centres[a]) * (f - centres[a]) / (2.0 * sd * sd));
    }
  return g;
}

static int failures = 0;
#define EXPECT(cond, msg) do { if (cond) std::cout << "  [PASS] " << msg << "\n"; else { std::cout << "  [FAIL] " << msg << "\n"; ++failures; } } while (0)

int main() {
  std::cout << "test_spectral_flow\n";
  namespace ns = nxr::spectral;
  using cd = std::complex<double>;
  std::mt19937 rng(11);
  std::normal_distribution<double> nd(0, 1);
  auto randn = [&](Eigen::Index r, Eigen::Index c) { Eigen::MatrixXd m(r, c); for (Eigen::Index i = 0; i < r; ++i) for (Eigen::Index j = 0; j < c; ++j) m(i, j) = nd(rng); return m; };
  auto crandn = [&](Eigen::Index r, Eigen::Index c) { return Eigen::MatrixXcd(randn(r, c).cast<cd>() + cd(0, 1) * randn(r, c).cast<cd>()); };

  // ── bandSignal: the frequency-domain filter applied on read (the stored bins x the gain, one inverse, the chunk's own samples) ──
  {
    const int N = 64, overlap = 16, own = 32, rows = 3;
    const Eigen::MatrixXd x = randn(rows, N);
    const Eigen::MatrixXcd X = ns::rfft(x, 1).transpose();              // [bins x rows], every bin (N/2 + 1)
    const Eigen::VectorXd ones = Eigen::VectorXd::Ones(N / 2 + 1);
    const Eigen::MatrixXcd back = ns::bandSignal(X, 0, ones, N, overlap, own, false);
    EXPECT((back.real() - x.block(0, overlap, rows, own)).cwiseAbs().maxCoeff() < 1e-12, "a gain of one everywhere gives the chunk's own samples back");
    EXPECT(back.imag().cwiseAbs().maxCoeff() == 0.0, "the filtered signal is real");
    // a cosine on bin 5: its analytic signal is exp(i 2 pi 5 t / N), the bins kept [3, 8) only, gain one there
    Eigen::MatrixXd c(1, N);
    for (int t = 0; t < N; ++t) c(0, t) = std::cos(2 * M_PI * 5 * t / N);
    const Eigen::MatrixXcd C = ns::rfft(c, 1).transpose().middleRows(3, 5);
    const Eigen::MatrixXcd z = ns::bandSignal(C, 3, Eigen::VectorXd::Ones(5), N, overlap, own, true);
    double err = 0;
    for (int t = 0; t < own; ++t) err = std::max(err, std::abs(z(0, t) - std::polar(1.0, 2 * M_PI * 5 * (t + overlap) / N)));
    EXPECT(err < 1e-12, "the analytic signal of a cosine is its complex exponential, from the stored bins of its band alone");
    const Eigen::MatrixXcd zero = ns::bandSignal(C, 3, Eigen::VectorXd::Zero(5), N, overlap, own, true);
    EXPECT(zero.cwiseAbs().maxCoeff() == 0.0, "a gain of zero gives nothing");
    bool refused = false;
    try { (void)ns::bandSignal(C, 3, Eigen::VectorXd::Ones(4), N, overlap, own, true); } catch (const std::invalid_argument&) { refused = true; }
    EXPECT(refused, "a gain not one a stored bin is refused");
  }

  // ── padReflect, rfftBinsIn (a chunk's transform with its overlap, as spectral.rfft makes it) ──
  {
    const int channels = 4, K = 3, own = 16, overlap = 8, N = 32;
    const Eigen::MatrixXd op = randn(K, channels);
    // an interior chunk: nothing to pad; the operator before the transform = after it
    const Eigen::MatrixXd x = randn(channels, overlap + own + overlap);
    EXPECT((ns::padReflect(x, 0, 0) - x).cwiseAbs().maxCoeff() == 0.0, "nothing padded: the samples as they are");
    EXPECT((ns::rfft(op * x, 1) - op.cast<cd>() * ns::rfft(x, 1)).cwiseAbs().maxCoeff() < 1e-10, "the operator before the transform = after it");
    // the recording's start: reflected on the left
    const Eigen::MatrixXd y = randn(channels, own + overlap);
    Eigen::MatrixXd reflected(channels, N);
    for (int j = 0; j < overlap; ++j) reflected.col(j) = y.col(overlap - j);
    reflected.rightCols(own + overlap) = y;
    EXPECT((ns::padReflect(y, overlap, 0) - reflected).cwiseAbs().maxCoeff() == 0.0, "the left side reflected (numpy reflect: the edge sample not repeated)");
    // the recording's end, a part chunk: reflected on the right to one transform length
    const int part = 10;
    const Eigen::MatrixXd w = randn(channels, overlap + part);
    Eigen::MatrixXd endReflected(channels, N);
    endReflected.leftCols(overlap + part) = w;
    for (int j = 0; j < N - overlap - part; ++j) endReflected.col(overlap + part + j) = w.col(overlap + part - 2 - j);
    EXPECT((ns::padReflect(w, 0, N - overlap - part) - endReflected).cwiseAbs().maxCoeff() == 0.0, "the right side reflected");
    // a SHORT row: the side needs more reflection than the samples hold; reflected again (numpy pads `reflect` repeatedly): grown pass by pass here
    const int shortPart = 3;
    const Eigen::MatrixXd u = randn(channels, overlap + shortPart);
    std::vector<Eigen::VectorXd> grown;
    for (int j = 0; j < overlap + shortPart; ++j) grown.push_back(u.col(j));
    while (static_cast<int>(grown.size()) < N) {
      const int n = static_cast<int>(grown.size());
      for (int j = 0; j < n - 1 && static_cast<int>(grown.size()) < N; ++j) grown.push_back(grown[static_cast<std::size_t>(n - 2 - j)]);
    }
    Eigen::MatrixXd shortReflected(channels, N);
    for (int j = 0; j < N; ++j) shortReflected.col(j) = grown[static_cast<std::size_t>(j)];
    EXPECT((ns::padReflect(u, 0, N - overlap - shortPart) - shortReflected).cwiseAbs().maxCoeff() == 0.0, "a short row: reflected again where the samples are too few (numpy reflect)");
    bool refused = false;
    try { ns::padReflect(randn(channels, 1), 0, 3); } catch (const std::invalid_argument&) { refused = true; }
    EXPECT(refused, "refused: one sample cannot be reflected");
    const auto [first, count] = ns::rfftBinsIn(0.0, 60.0, 300.0, 65536);
    EXPECT(first == 0 && count == 13108, "rfftBinsIn: [0, 60) Hz of 2^16 samples at 300 Hz is bins 0 .. 13107");
    const auto [f2, c2] = ns::rfftBinsIn(1.0, 2.0, 32.0, 32);
    EXPECT(f2 == 1 && c2 == 1, "rfftBinsIn: [1, 2) Hz at 1 Hz spacing is bin 1");
  }

  // ── the atoms and the partitions ──
  {
    Eigen::VectorXd f = Eigen::VectorXd::LinSpaced(2000, 0.0, 60.0);
    std::vector<double> centres, sds;
    for (int k = 0; k < 17; ++k) { centres.push_back(4.0 * std::pow(2.0, k / 5.0)); sds.push_back(centres.back() / 12.0); }
    const Eigen::MatrixXd g = gaussianGains(f, centres, sds, 2.0);
    EXPECT(g(0, 0) == 0.0 && std::abs(g.row(5).maxCoeff() - 2.0) < 1e-2, "Gaussian atoms: 0 at 0 Hz, gain 2 at the centre");
    const Eigen::MatrixXd n = ns::normaliseBySumOfSquaredGains(g, 1e-3);
    const Eigen::RowVectorXd s2 = n.cwiseAbs2().colwise().sum();
    double worst = 0; int support = 0;
    for (Eigen::Index k = 0; k < f.size(); ++k) if (s2(k) > 0) { ++support; worst = std::max(worst, std::abs(s2(k) - 1.0)); }
    EXPECT(support > 1000 && worst < 1e-12, "normalised atoms: the squared gains sum to one on the support");
    Eigen::VectorXd x(6);
    x << -std::numeric_limits<double>::infinity(), 0.0, 1.3, 2.0, 2.7, 9.0;
    const Eigen::MatrixXd p = ns::cosineSquaredPartition(x, {1.0, 2.0, 3.0});
    EXPECT((p.colwise().sum().array() - 1.0).abs().maxCoeff() < 1e-12 && p(0, 0) == 1.0 && p(2, 5) == 1.0 && p(1, 3) == 1.0, "cos² partition: the gains sum to one; the constant in the first band; the last the complement");
  }

  // ── pairFlow on the field coordinates: the whole field against the direct sums over the draws; the band pairs of an amplitude partition sum to the whole ──
  std::vector<double> Vx; std::vector<int32_t> F;
  icosphere(1, Vx, F, 1.0);
  const ns::IntrinsicComplex c = ns::intrinsicComplex(nxr::geometry::surfaceArrays(Vx.data(), static_cast<int>(Vx.size() / 3), F.data(), static_cast<int>(F.size() / 3)));
  const int S = c.nV, K = 9, draws = 40;
  const Eigen::MatrixXd Psi = randn(S, K);
  const Eigen::SparseMatrix<double> sharpWeights = ns::sharpOperator(c);
  {
    const Eigen::MatrixXcd Y = crandn(K, draws);
    Eigen::VectorXd mu = Eigen::VectorXd::LinSpaced(K, 0.5, 4.0);
    const Eigen::MatrixXd H = ns::cosineSquaredPartition(mu.array().log() / std::log(2.0), {0.0, 1.0, 2.0});
    std::vector<Eigen::MatrixXd> bandReadouts;
    for (Eigen::Index q = 0; q < H.rows(); ++q) bandReadouts.push_back(Psi * H.row(q).transpose().asDiagonal());
    const ns::PairFlow pairs = ns::pairFlow(Y, bandReadouts, 1, c.edges, &sharpWeights);
    const ns::PairFlow whole = ns::pairFlow(Y, {Psi}, 1, c.edges, &sharpWeights);
    const Eigen::MatrixXcd z = Psi.cast<cd>() * Y;
    const Eigen::VectorXd power = z.cwiseAbs2().rowwise().sum();
    const Eigen::VectorXd current = ns::phaseCurrent(c, z).rowwise().sum();
    Eigen::VectorXd vertex = Eigen::VectorXd::Zero(3 * S);                                    // Σ_draws Im(conj(z_v) (grad z)_v), the gradient sharp(d0 z) of each draw
    const Eigen::MatrixXd gradientReal = ns::sharp(c, Eigen::MatrixXd(c.d0 * z.real())), gradientImaginary = ns::sharp(c, Eigen::MatrixXd(c.d0 * z.imag()));
    for (int r = 0; r < 3 * S; ++r) for (int n = 0; n < draws; ++n) vertex(r) += (std::conj(z(r / 3, n)) * cd(gradientReal(r, n), gradientImaginary(r, n))).imag();
    EXPECT((whole.power.col(0) - power).cwiseAbs().maxCoeff() < 1e-8 * power.maxCoeff(), "whole field: power = Σ |z|² over the draws");
    EXPECT((whole.pairImaginary.col(0) - current).cwiseAbs().maxCoeff() < 1e-8 * current.cwiseAbs().maxCoeff(), "whole field: edge phase current = Σ phaseCurrent(z)");
    EXPECT((whole.vertexCurrent.col(0) - vertex).cwiseAbs().maxCoeff() < 1e-8 * vertex.cwiseAbs().maxCoeff(), "whole field: vertex phase current = Σ Im(conj(z) sharp(d0 z))");
    EXPECT((pairs.power.rowwise().sum() - whole.power.col(0)).cwiseAbs().maxCoeff() < 1e-8 * power.maxCoeff() &&
           (pairs.pairImaginary.rowwise().sum() - whole.pairImaginary.col(0)).cwiseAbs().maxCoeff() < 1e-8 * current.cwiseAbs().maxCoeff() &&
           (pairs.vertexCurrent.rowwise().sum() - whole.vertexCurrent.col(0)).cwiseAbs().maxCoeff() < 1e-8 * vertex.cwiseAbs().maxCoeff(), "the band pairs of an amplitude partition sum to the whole");
  }

  std::cout << (failures ? "FAILED\n" : "all passed\n");
  return failures ? 1 : 0;
}
