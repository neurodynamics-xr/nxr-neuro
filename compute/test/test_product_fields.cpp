// A field on a product and the product's operators (nxr/exterior_calculus/product_fields.h; L-E13, L-E14, L-E15, L-M41, L-M42, L-D12), on synthetic data only:
//   the three representations (dense, factored, in product modes) give the same values, and every operator gives the same answer on each, none forming the
//   dense field (the dense values are formed here only to check);
//   swap: an involution; a factored field without a right part is Hermitian by construction (swap C = conj C), a general one is not;
//   diagonal pullback: the power, real for a Hermitian field;
//   transverse derivative at the diagonal: on a travelling plane wave on a flat patch, j_e = D A^2 sin(d theta_e) exactly, A^2 d theta to first order, and the
//   phase current read from it gives the wave's direction and speed;
//   near-diagonal restriction: the pairs within r rings, read as the dense field's entries;
//   the gain on (lambda_a, lambda_b): a separable gain stays factored and equals the general gain;
//   the product Laplacian from the factors' eigenpairs: its eigenvalues lambda_a + lambda_b equal a direct eigensolve of the product complex's Laplacian, and
//   applied in modes it equals Laplacian_M C + C Laplacian_N^T on the dense field;
//   a level of the rest (an atom's weighting of the bins) reduces the factored and dense fields alike;
//   parity with the flow readout (pairFlow, the node spectral.spectral_flow's computation): power, phase current per edge, every band pair.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>

#include <Eigen/Eigenvalues>

#include "check.h"
#include "synthetic_meshes.h"
#include "nxr/exterior_calculus/dec.h"
#include "nxr/exterior_calculus/product_complex.h"
#include "nxr/exterior_calculus/product_fields.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/spectral_geometry/flow_readout.h"

namespace pr = nxr::geometry::product;
using cd = std::complex<double>;
using Eigen::MatrixXcd;
using Eigen::MatrixXd;
using Eigen::VectorXd;

namespace {

std::mt19937 rng(11);
MatrixXcd randomComplex(Eigen::Index r, Eigen::Index c) {
  MatrixXcd m(r, c);
  for (Eigen::Index k = 0; k < m.size(); ++k) m.data()[k] = cd(gauss(rng), gauss(rng));
  return m;
}
MatrixXd randomReal(Eigen::Index r, Eigen::Index c) {
  MatrixXd m(r, c);
  for (Eigen::Index k = 0; k < m.size(); ++k) m.data()[k] = gauss(rng);
  return m;
}
double worst(const std::vector<MatrixXcd>& a, const std::vector<MatrixXcd>& b) {
  double w = 0;
  for (std::size_t r = 0; r < a.size(); ++r) w = std::max(w, (a[r] - b[r]).cwiseAbs().maxCoeff());
  return w;
}
// the edges of a triangle mesh, each once, oriented from the lower vertex to the higher
std::vector<std::int32_t> edgesOf(const Mesh& m) {
  std::vector<std::pair<int, int>> e;
  for (int f = 0; f < m.nF(); ++f)
    for (int k = 0; k < 3; ++k) {
      const int a = m.F[3 * f + k], b = m.F[3 * f + (k + 1) % 3];
      e.emplace_back(std::min(a, b), std::max(a, b));
    }
  std::sort(e.begin(), e.end());
  e.erase(std::unique(e.begin(), e.end()), e.end());
  std::vector<std::int32_t> out;
  for (const auto& [a, b] : e) { out.push_back(a); out.push_back(b); }
  return out;
}
Mesh flatPatch(int nu, int nv, double size) {
  const auto d = nxr::geometry::domain::triangulated_lattice(nu, nv, 0, 0, size / (nu - 1), size / (nv - 1));
  Mesh m;
  for (std::int64_t k = 0; k < d.n_points(); ++k) { m.V.push_back(d.points[2 * k]); m.V.push_back(d.points[2 * k + 1]); m.V.push_back(0); }
  m.F = d.faces;
  return m;
}
// the symmetric eigenpairs of a factor's 0-form Laplacian star0^-1 K: lambda ascending and the star0-orthonormal eigenvectors
struct Eigenpairs { VectorXd lambda; MatrixXd phi; };
Eigenpairs eigenpairsOf(const pr::CellComplex& c) {
  const MatrixXd K = MatrixXd(pr::laplacian(c, 0));   // star0^-1 d^T star1 d
  const VectorXd s = c.stars[0].cwiseSqrt();
  const MatrixXd S = s.asDiagonal() * K * s.cwiseInverse().asDiagonal();   // star0^(1/2) Laplacian star0^(-1/2): symmetric
  Eigen::SelfAdjointEigenSolver<MatrixXd> es(0.5 * (S + S.transpose()));
  return {es.eigenvalues(), s.cwiseInverse().asDiagonal() * es.eigenvectors()};
}

}  // namespace

int main() {
  // ── the representations agree ──
  const Eigen::Index n = 12, K = 6, D = 9;
  const std::int64_t R = 3;
  const MatrixXd basis = randomReal(n, K);
  std::vector<std::int64_t> restOf;
  for (Eigen::Index s = 0; s < D; ++s) restOf.push_back(s % R);
  const VectorXd weights = VectorXd::LinSpaced(D, 0.5, 2.0);
  const pr::ProductField factored = pr::withBases(pr::factoredField(randomComplex(K, D), MatrixXcd(), weights, restOf, R), basis, basis);
  const std::vector<MatrixXcd> dense = pr::denseValues(factored);
  const pr::ProductField inModes = pr::gain(factored, MatrixXd::Ones(K, K));            // the coefficients formed: the product-modes representation
  std::vector<MatrixXcd> cellsOnly = dense;
  const pr::ProductField denseCells = pr::denseField(cellsOnly);                        // dense on the cells
  CHECK(inModes.storage == pr::ProductField::Storage::dense);
  CHECK(worst(pr::denseValues(inModes), dense) < 1e-10);
  {
    const MatrixXcd a = pr::diagonal(factored), b = pr::diagonal(inModes), c = pr::diagonal(denseCells);
    for (std::int64_t r = 0; r < R; ++r) CHECK((a.col(r) - dense[static_cast<std::size_t>(r)].diagonal()).cwiseAbs().maxCoeff() < 1e-10);
    CHECK((a - b).cwiseAbs().maxCoeff() < 1e-10 && (a - c).cwiseAbs().maxCoeff() < 1e-10);
    CHECK(a.imag().cwiseAbs().maxCoeff() < 1e-12);                                       // the pullback of a Hermitian field is real: the power
  }

  // ── swap ──
  CHECK(pr::isHermitian(factored, 0));
  CHECK(pr::isHermitian(inModes, 1e-12) && pr::isHermitian(denseCells, 1e-12));
  {
    const auto swapped = pr::denseValues(pr::swap(factored));
    double w = 0;
    for (std::size_t r = 0; r < dense.size(); ++r) w = std::max(w, (swapped[r] - dense[r].transpose()).cwiseAbs().maxCoeff() + (swapped[r] - dense[r].conjugate()).cwiseAbs().maxCoeff());
    CHECK(w < 1e-10);                                                                     // swap C = C^T = conj C
    const pr::ProductField general = pr::withBases(pr::factoredField(randomComplex(K, D), randomComplex(4, D), weights, restOf, R), basis, randomReal(7, 4));
    CHECK(!pr::isHermitian(general, 1e-6));
    CHECK(worst(pr::denseValues(pr::swap(pr::swap(general))), pr::denseValues(general)) < 1e-10);   // an involution
    const auto g = pr::denseValues(general), gs = pr::denseValues(pr::swap(general));
    double t = 0;
    for (std::size_t r = 0; r < g.size(); ++r) t = std::max(t, (gs[r] - g[r].transpose()).cwiseAbs().maxCoeff());
    CHECK(t < 1e-10);
    CHECK(worst(pr::denseValues(pr::swap(inModes)), pr::denseValues(pr::swap(factored))) < 1e-10);
  }

  // ── near-diagonal restriction and the pairs read ──
  {
    const std::vector<std::int32_t> line{0, 1, 1, 2, 2, 3, 3, 4};
    CHECK(pr::nearDiagonalPairs(5, line, 0).size() == 2 * 5);
    CHECK(pr::nearDiagonalPairs(5, line, 1).size() == 2 * (5 + 2 * 4));
    CHECK(pr::nearDiagonalPairs(5, line, 4).size() == 2 * 25);
    const Mesh sphere = icosphere(0);
    const std::vector<std::int32_t> band = pr::nearDiagonalPairs(n, edgesOf(sphere), 1);
    const MatrixXcd a = pr::pairs(factored, band), b = pr::pairs(inModes, band), c = pr::pairs(denseCells, band);
    double w = 0;
    for (std::size_t k = 0; k < band.size() / 2; ++k)
      for (std::int64_t r = 0; r < R; ++r) w = std::max(w, std::abs(a(static_cast<Eigen::Index>(k), r) - dense[static_cast<std::size_t>(r)](band[2 * k], band[2 * k + 1])));
    CHECK(w < 1e-10 && (a - b).cwiseAbs().maxCoeff() < 1e-10 && (a - c).cwiseAbs().maxCoeff() < 1e-10);
  }

  // ── gains on (lambda_a, lambda_b) ──
  {
    const VectorXd h = VectorXd::LinSpaced(K, 1.0, 0.1), g = VectorXd::LinSpaced(K, 0.2, 1.5);
    const pr::ProductField separable = pr::separableGain(factored, h, g);
    CHECK(separable.storage == pr::ProductField::Storage::factored);                       // stays factored: draws scaled
    CHECK(worst(pr::denseValues(separable), pr::denseValues(pr::gain(factored, h * g.transpose()))) < 1e-10);
    CHECK(pr::separableGain(factored, h, h).hermitian());                                  // the same gain on both: still Hermitian
    CHECK(worst(pr::denseValues(pr::separableGain(inModes, h, g)), pr::denseValues(separable)) < 1e-10);
  }

  // ── a level of the rest: members' gains on the rest cells ──
  {
    MatrixXd g(2, R);
    g << 1.0, 0.5, 0.0, 0.0, 0.7, 1.2;
    const auto a = pr::denseValues(pr::reduceRest(factored, g)), b = pr::denseValues(pr::reduceRest(inModes, g));
    CHECK(worst(a, b) < 1e-10);
    const MatrixXcd expected = 0.25 * dense[1] + dense[0];
    CHECK((a[0] - expected).cwiseAbs().maxCoeff() < 1e-10);
  }

  // ── the transverse derivative on a travelling plane wave on a flat patch ──
  {
    const Mesh patch = flatPatch(41, 41, 0.1);                          // 10 cm square, 2.5 mm spacing
    const std::vector<std::int32_t> edges = edgesOf(patch);
    const double A = 1.7, f = 10.0, speed = 2.0;                         // 10 Hz at 2 m/s: wavelength 0.2 m
    const Eigen::Vector2d direction = Eigen::Vector2d(std::cos(0.6), std::sin(0.6));
    const Eigen::Vector2d k = (2 * M_PI * f / speed) * direction;
    const int draws = 4;
    MatrixXcd u(patch.nV(), draws);                                       // u_d(x) = A e^(i phi_d) e^(-i k.x): e^(i(omega t - k.x)) travels along +k
    for (int d = 0; d < draws; ++d)
      for (int v = 0; v < patch.nV(); ++v) u(v, d) = A * std::exp(cd(0, 0.9 * d - k.dot(Eigen::Vector2d(patch.V[3 * v], patch.V[3 * v + 1]))));
    const pr::ProductField wave = pr::factoredField(u, MatrixXcd(), VectorXd(), {}, 1);
    const MatrixXd j = pr::transverseDerivative(wave, edges);
    const Eigen::Index E = static_cast<Eigen::Index>(edges.size() / 2);
    double exact = 0, firstOrder = 0, scale = 0;
    MatrixXd dx(E, 2);
    VectorXd dtheta(E);
    for (Eigen::Index e = 0; e < E; ++e) {
      const int t = edges[2 * e], h = edges[2 * e + 1];
      dx.row(e) << patch.V[3 * h] - patch.V[3 * t], patch.V[3 * h + 1] - patch.V[3 * t + 1];
      dtheta(e) = -k.dot(dx.row(e).transpose());                          // theta = -k.x
      exact = std::max(exact, std::abs(j(e, 0) - draws * A * A * std::sin(dtheta(e))));
      firstOrder = std::max(firstOrder, std::abs(j(e, 0) - draws * A * A * dtheta(e)));
      scale = std::max(scale, std::abs(draws * A * A * dtheta(e)));
    }
    CHECK(exact < 1e-10 * scale);                                         // j_e = D A^2 sin(d theta_e): Im(conj(u_tail) u_tip)
    CHECK(firstOrder < 0.01 * scale);                                     // = A^2 d theta to first order (|d theta| <= 0.11 rad here)
    // the phase current as a vector: the least-squares P with j_e = P . dx_e (exact for a constant P): P = D A^2 grad theta = -D A^2 k
    const Eigen::Vector2d P = dx.colPivHouseholderQr().solve(j.col(0));
    const Eigen::Vector2d phaseDirection = -P / P.norm();                  // -P / |P|: the way the phase travels
    const double power = pr::diagonal(wave).real().mean();                // D A^2
    const double phaseSpeed = 2 * M_PI * f * power / P.norm();
    std::printf("plane wave: power %.4f (expected %.4f), direction error %.2e rad, phase speed %.4f m/s (expected %.4f)\n", power, draws * A * A,
                std::acos(std::min(1.0, phaseDirection.dot(direction))), phaseSpeed, speed);
    CHECK(std::abs(power - draws * A * A) < 1e-10);
    CHECK(std::acos(std::min(1.0, phaseDirection.dot(direction))) < 5e-3);
    CHECK(std::abs(phaseSpeed - speed) < 0.01 * speed);
  }

  // ── the product Laplacian from the factors' stored eigenpairs ──
  {
    const Mesh m = icosphere(0);
    const pr::CellComplex sphere = pr::surfaceComplex(nxr::geometry::embeddedDEC(nxr::geometry::surfaceArrays(m.V.data(), m.nV(), m.F.data(), m.nF())));
    const pr::CellComplex path = pr::lineComplex(6, 0.3);
    const Eigenpairs a = eigenpairsOf(sphere), b = eigenpairsOf(path);
    // a direct eigensolve of the product complex's 0-form Laplacian
    const pr::CellComplex product = pr::productComplex(sphere, path);
    const Eigenpairs direct = eigenpairsOf(product);
    std::vector<double> sums;
    const MatrixXd lam = pr::productEigenvalues(a.lambda, b.lambda);
    for (Eigen::Index k = 0; k < lam.size(); ++k) sums.push_back(lam.data()[k]);
    std::sort(sums.begin(), sums.end());
    double w = 0;
    for (std::size_t k = 0; k < sums.size(); ++k) w = std::max(w, std::abs(sums[k] - direct.lambda(static_cast<Eigen::Index>(k))));
    std::printf("product eigenvalues: %zu, largest %.4f, off the direct solve by %.2e\n", sums.size(), sums.back(), w);
    CHECK(w < 1e-9 * sums.back());
    // on a field of M x M in the eigenbasis: the product Laplacian applied to the coefficients = Laplacian_M C + C Laplacian_M^T on the cells
    const pr::ProductField c = pr::withBases(pr::factoredField(randomComplex(12, 5), MatrixXcd(), VectorXd(), {}, 1), a.phi, a.phi);
    const pr::ProductField lc = pr::productLaplacian(c, a.lambda, a.lambda);
    const MatrixXd L = MatrixXd(pr::laplacian(sphere, 0));
    const MatrixXcd C = pr::denseValues(c)[0];
    const MatrixXcd expected = L.cast<cd>() * C + C * L.transpose().cast<cd>();
    CHECK((pr::denseValues(lc)[0] - expected).cwiseAbs().maxCoeff() < 1e-9 * expected.cwiseAbs().maxCoeff());
    CHECK(worst(pr::denseValues(pr::productLaplacian(pr::gain(c, MatrixXd::Ones(12, 12)), a.lambda, a.lambda)), pr::denseValues(lc)) < 1e-9 * expected.cwiseAbs().maxCoeff());
  }

  // ── parity with the flow readout (pairFlow): power and phase current per edge, the whole field and every band pair ──
  {
    const Mesh m = icosphere(1);
    const std::vector<std::int32_t> edges = edgesOf(m);
    const Eigen::Index S = m.nV(), Kc = 10, Dd = 14, Q = 2;
    const MatrixXd Psi = randomReal(S, Kc);
    const MatrixXcd Y = randomComplex(Kc, Dd);
    std::vector<MatrixXd> readouts;
    std::vector<VectorXd> h;
    for (Eigen::Index q = 0; q < Q; ++q) { h.push_back(VectorXd::LinSpaced(Kc, q == 0 ? 1.0 : 0.0, q == 0 ? 0.0 : 1.0)); readouts.push_back(Psi * h.back().asDiagonal()); }
    const nxr::spectral::PairFlow whole = nxr::spectral::pairFlow(Y, {Psi}, 1, edges, nullptr);
    const nxr::spectral::PairFlow bands = nxr::spectral::pairFlow(Y, readouts, 1, edges, nullptr);
    const pr::ProductField C = pr::withBases(pr::factoredField(Y, MatrixXcd(), VectorXd(), {}, 1), Psi, Psi);
    const double top = whole.power.cwiseAbs().maxCoeff();
    double w = (pr::diagonal(C).real() - whole.power).cwiseAbs().maxCoeff() + (pr::transverseDerivative(C, edges) - whole.pairImaginary).cwiseAbs().maxCoeff();
    for (Eigen::Index p = 0; p < Q; ++p)
      for (Eigen::Index q = 0; q < Q; ++q) {   // pair (p, q): conj(z_p) at the tail, z_q at the tip: the gain h_q on the first factor, h_p on the second
        const pr::ProductField band = pr::separableGain(C, h[static_cast<std::size_t>(q)], h[static_cast<std::size_t>(p)]);
        w = std::max(w, (pr::diagonal(band).real().col(0) - bands.power.col(p * Q + q)).cwiseAbs().maxCoeff());
        w = std::max(w, (pr::transverseDerivative(band, edges).col(0) - bands.pairImaginary.col(p * Q + q)).cwiseAbs().maxCoeff());
      }
    const pr::BandPairReads shared = pr::bandPairs(C, [&] { MatrixXd g(Q, Kc); for (Eigen::Index q = 0; q < Q; ++q) g.row(q) = h[static_cast<std::size_t>(q)].transpose(); return g; }(), edges);
    w = std::max(w, (shared.power - bands.power).cwiseAbs().maxCoeff());
    w = std::max(w, (shared.current - bands.pairImaginary).cwiseAbs().maxCoeff());
    {   // the vertex phase current of the band pairs, with a sharp operator whose columns (an edge's) weight only its own two vertices, as the flow readout gives it
      std::vector<Eigen::Triplet<double>> t;
      for (std::size_t e = 0; e < edges.size() / 2; ++e)
        for (int end = 0; end < 2; ++end)
          for (int c = 0; c < 3; ++c) t.emplace_back(3 * edges[2 * e + end] + c, static_cast<int>(e), 0.3 + 0.1 * c + 0.05 * end + 0.01 * static_cast<double>(e % 5));
      Eigen::SparseMatrix<double> sharp(3 * S, static_cast<Eigen::Index>(edges.size() / 2));
      sharp.setFromTriplets(t.begin(), t.end());
      const nxr::spectral::PairFlow withSharp = nxr::spectral::pairFlow(Y, readouts, 1, edges, &sharp);
      const double vertexWorst = (pr::vertexPhaseCurrent(shared, edges, sharp) - withSharp.vertexCurrent).cwiseAbs().maxCoeff();
      std::printf("vertex phase current of the band pairs: largest difference %.2e (largest %.3f)\n", vertexWorst, withSharp.vertexCurrent.cwiseAbs().maxCoeff());
      CHECK(vertexWorst < 1e-10 * withSharp.vertexCurrent.cwiseAbs().maxCoeff());
    }
    std::printf("parity with pairFlow: largest difference %.2e (largest power %.3f)\n", w, top);
    CHECK(w < 1e-10 * top);
  }

  // the reads of a vector-valued readout (three components a vertex, summed), both orders (few draws: the draws read through the readouts; many: the coefficients' dense cross-spectrum):
  // power, the real and imaginary pair sums and the vertex phase current equal the flow readout's
  for (const Eigen::Index Dd : {4, 14}) {
    const Mesh m = icosphere(1);
    const std::vector<std::int32_t> edges = edgesOf(m);
    const Eigen::Index S = m.nV(), Kc = 10;
    const std::vector<MatrixXd> readouts{randomReal(3 * S, Kc), randomReal(3 * S, Kc), randomReal(3 * S, Kc)};
    const MatrixXcd Y = randomComplex(Kc, Dd);
    std::vector<Eigen::Triplet<double>> t;
    for (std::size_t e = 0; e < edges.size() / 2; ++e)
      for (int end = 0; end < 2; ++end)
        for (int c = 0; c < 3; ++c) t.emplace_back(3 * edges[2 * e + end] + c, static_cast<int>(e), 0.2 + 0.1 * c + 0.07 * end + 0.01 * static_cast<double>(e % 3));
    Eigen::SparseMatrix<double> sharp(3 * S, static_cast<Eigen::Index>(edges.size() / 2));
    sharp.setFromTriplets(t.begin(), t.end());
    const nxr::spectral::PairFlow expected = nxr::spectral::pairFlow(Y, readouts, 3, edges, &sharp);
    const pr::ProductField draws = pr::factoredField(Y, MatrixXcd(), VectorXd(), {}, 1);
    const pr::BandPairReads reads = pr::readPairs(draws, readouts, 3, edges, true);
    const double top = expected.power.cwiseAbs().maxCoeff();
    const double worst = std::max({(reads.power - expected.power).cwiseAbs().maxCoeff(), (reads.pairReal - expected.pairReal).cwiseAbs().maxCoeff(),
                                   (reads.current - expected.pairImaginary).cwiseAbs().maxCoeff(), (pr::vertexPhaseCurrent(reads, edges, sharp) - expected.vertexCurrent).cwiseAbs().maxCoeff()});
    std::printf("three-component readouts, %lld draws: largest difference from pairFlow %.2e (largest power %.3f)\n", static_cast<long long>(Dd), worst, top);
    CHECK(worst < 1e-10 * top);
  }

  // the time of the reads at a size like a sensor cap's (V 2,000 vertices, P 6,000 pairs, D 1,000 draws), in each order: printed, not checked (a measurement for the record)
  {
    const Eigen::Index Vt = 2000, Pt = 6000, Dt = 1000;
    std::vector<std::int32_t> pairList(static_cast<std::size_t>(2 * Pt));
    std::uniform_int_distribution<std::int32_t> pick(0, static_cast<std::int32_t>(Vt - 1));
    for (auto& v : pairList) v = pick(rng);
    for (const Eigen::Index Kt : {400, 2048}) {   // 2 D >= K: the coefficients' dense cross-spectrum; 2 D < K: the draws read through the readout
      const std::vector<MatrixXd> readouts{randomReal(Vt, Kt)};
      const pr::ProductField draws = pr::factoredField(randomComplex(Kt, Dt), MatrixXcd(), VectorXd(), {}, 1);
      const auto start = std::chrono::steady_clock::now();
      const pr::BandPairReads reads = pr::readPairs(draws, readouts, 1, pairList, true);
      const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      std::printf("readPairs, V %lld, P %lld, D %lld, K %lld (%s): %.3f s (power sum %.3e)\n", static_cast<long long>(Vt), static_cast<long long>(Pt), static_cast<long long>(Dt),
                  static_cast<long long>(Kt), 2 * Dt < Kt ? "draws through the readout" : "dense coefficients", seconds, reads.power.sum());
    }
  }

  // refusals
  bool refused = false;
  try { pr::diagonal(pr::withBases(pr::factoredField(randomComplex(3, 2), randomComplex(4, 2), VectorXd(), {}, 1), MatrixXd(), MatrixXd())); } catch (const std::invalid_argument&) { refused = true; }
  CHECK(refused);   // two factors of different cells have no diagonal
  refused = false;
  try { pr::factoredField(randomComplex(3, 2), MatrixXcd(), VectorXd::Ones(3), {}, 1); } catch (const std::invalid_argument&) { refused = true; }
  CHECK(refused);
  return nxrtest::finish("test_product_fields");
}
