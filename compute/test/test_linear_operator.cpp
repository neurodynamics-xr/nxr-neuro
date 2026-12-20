// THE OPERATOR TYPE (nxr/linear_algebra/linear_operator.h, nxr/spectral_geometry/linear_forms.h), on random synthetic blocks:
//   1. the dot test in the metrics for EVERY form and combinator (one table, one loop), with each declared inverse and each checkable tag;
//   2. every fusion rule gives what the unfused chain gives, and says so in its record;
//   3. a composition of spaces that do not meet is refused before any data;
//   4. on an icosphere, d0's adjoint in the stars is the codifferential ⋆0⁻¹ d0ᵀ ⋆1 (minus the divergence), and d0* d0 = ⋆0⁻¹ (the cotan Laplacian).
#include <algorithm>
#include <cmath>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "check.h"
#include "mesh_helpers.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/exterior_calculus/dec.h"
#include "nxr/linear_algebra/linear_operator.h"
#include "nxr/spectral_geometry/linear_forms.h"
#include "nxr/signal/wavelet.h"

namespace ops = nxr::operators;
namespace sig = nxr::spectral;
using ops::LinearOperator;
using ops::Space;
using ops::ValueType;

namespace {

std::mt19937 rng(5);
double normal() { return std::normal_distribution<double>(0, 1)(rng); }
Eigen::MatrixXd randomMatrix(int m, int n) {
  Eigen::MatrixXd a(m, n);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) a(i, j) = normal();
  return a;
}
Eigen::MatrixXcd randomComplex(int m, int n) { return randomMatrix(m, n).cast<std::complex<double>>() + std::complex<double>(0, 1) * randomMatrix(m, n).cast<std::complex<double>>(); }
Eigen::VectorXd positive(int n) { return (randomMatrix(n, 1).array().abs() + 0.5).matrix(); }
ops::Sparse randomSparse(int m, int n, double density) {
  std::vector<Eigen::Triplet<double>> t;
  std::uniform_real_distribution<double> u(0, 1);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j)
      if (u(rng) < density) t.emplace_back(i, j, normal());
  ops::Sparse s(m, n);
  s.setFromTriplets(t.begin(), t.end());
  return s;
}
// a symmetric positive definite sparse matrix: a path's Laplacian plus the identity
ops::Sparse spd(int n) {
  std::vector<Eigen::Triplet<double>> t;
  for (int i = 0; i < n; ++i) {
    t.emplace_back(i, i, 3.0 + 0.1 * i);
    if (i + 1 < n) {
      t.emplace_back(i, i + 1, -1.0);
      t.emplace_back(i + 1, i, -1.0);
    }
  }
  ops::Sparse s(n, n);
  s.setFromTriplets(t.begin(), t.end());
  return s;
}
ops::Sparse diagonalSparse(const Eigen::VectorXd& d) { return Eigen::MatrixXd(d.asDiagonal()).sparseView(); }
Space space(const std::string& manifold, std::int64_t size, ValueType value = ValueType::real, ops::MetricRef metric = nullptr) {
  Space s;
  s.manifold = manifold;
  s.size = size;
  s.value = value;
  s.metric = std::move(metric);
  return s;
}

struct Named {
  std::string name;
  LinearOperator op;
};

}  // namespace

int main() {
  // ── the spaces ──
  const Space a5 = space("a", 5, ValueType::real, ops::Metric::diagonal(positive(5)));
  const Space b4 = space("b", 4, ValueType::real, ops::Metric::diagonal(positive(4)));
  const Space c5 = space("c", 5, ValueType::complex, ops::Metric::diagonal(positive(5)));
  const Space c4 = space("d", 4, ValueType::complex);
  const Space s6 = space("s", 6, ValueType::real, ops::Metric::sparse(spd(6)));
  const Space p7 = space("p", 7, ValueType::real, ops::Metric::diagonal(positive(7)));
  const Space m8 = space("m", 8);

  // a grid: 8 fine cells in 3 coarse ones
  const std::vector<int> cellOf = {0, 0, 0, 1, 1, 2, 2, 2};
  ops::Sparse P(8, 3);
  {
    std::vector<Eigen::Triplet<double>> t;
    for (int i = 0; i < 8; ++i) t.emplace_back(i, cellOf[static_cast<std::size_t>(i)], 1.0);
    P.setFromTriplets(t.begin(), t.end());
  }
  const Eigen::VectorXd fineStar = positive(8);
  const Eigen::VectorXd coarseStar = P.transpose() * fineStar;
  const Space fine = space("grid level 2", 8, ValueType::real, ops::Metric::diagonal(fineStar));
  const Space coarse = space("grid level 1", 3, ValueType::real, ops::Metric::diagonal(coarseStar));

  // modes: Q with Qᵀ M Q = I on 12 vertices, 5 modes
  const int V = 12, K = 5;
  const Eigen::VectorXd vertexMass = positive(V);
  Eigen::MatrixXd Q = Eigen::HouseholderQR<Eigen::MatrixXd>(randomMatrix(V, K)).householderQ() * Eigen::MatrixXd::Identity(V, K);
  Q = vertexMass.cwiseSqrt().cwiseInverse().asDiagonal() * Q;
  auto modes = std::make_shared<const sig::ModeAnalysis>(sig::modeAnalysis(Q, vertexMass, std::vector<int>(K, 0), sig::ModeKinds::exact, sig::ModeNormalisation::unit_mass));
  const Space surface = space("surface", V, ValueType::real, ops::Metric::diagonal(vertexMass));

  // a time filterbank (Meyer, analytic) on a 64-sample grid, read from its bins
  const double fs = 100.0;
  sig::timefilterbank::Design meyerDesign(sig::timefilterbank::Family::Meyer, 1.0, sig::timefilterbank::Sides::Analytic);
  meyerDesign.halfWidth = 1.0 / 3.0;
  auto bank = std::make_shared<const sig::timefilterbank::TimeFilterbank>(sig::timefilterbank::timeBank(meyerDesign, 64, fs));
  const LinearOperator rfft64 = sig::fourier(space("time", 64), "frequency");

  // a Chebyshev polynomial of a mass pencil
  const ops::Sparse L = spd(9);
  const ops::Sparse M = diagonalSparse(positive(9));
  auto cheb = std::make_shared<const sig::graphtransforms::ChebyshevOperator>(L, M, 0.0, 20);
  const Space pencil = space("pencil", 9, ValueType::real, ops::Metric::sparse(M));

  const LinearOperator denseReal = ops::dense(randomMatrix(4, 5), a5, b4);
  const LinearOperator sparseOp = ops::sparse(randomSparse(6, 5, 0.5), a5, s6);
  const LinearOperator denseComplex = ops::dense(randomComplex(4, 5), c5, c4);

  std::vector<Named> all = {
      {"identity", ops::identity(a5)},
      {"dense (real)", denseReal},
      {"dense (complex)", denseComplex},
      {"sparse (sparse metric)", sparseOp},
      {"diagonal (real gains)", ops::diagonal(Eigen::VectorXd(positive(5)), a5)},
      {"diagonal (complex gains)", ops::diagonal(Eigen::VectorXcd(randomComplex(5, 1)), c5)},
      {"restriction", ops::restriction(p7, {1, 4, 5}, "three")},
      {"embedding", ops::embedding(p7, {1, 4, 5}, "three")},
      {"restriction (sparse metric)", ops::restriction(s6, {0, 2, 3}, "three of s")},
      {"low rank", ops::lowRank(randomComplex(4, 2), randomComplex(5, 2), c5, c4)},
      {"factored inverse", ops::factoredInverse(spd(8), m8)},
      {"prolongation", ops::prolongation(P, coarse, fine)},
      {"fourier (real, even, backward)", rfft64},
      {"fourier (real, odd, ortho)", sig::fourier(space("time 15", 15), "frequency 15", sig::Norm::Ortho)},
      {"fourier (complex, forward norm)", sig::fourier(space("time c", 8, ValueType::complex), "frequency c", sig::Norm::Forward)},
      {"inverse fourier (real)", *rfft64.inverse()},
      {"filterbank analysis", sig::filterbankAnalysis(bank, rfft64.codomain(), "meyer")},
      {"filterbank synthesis (own gains)", sig::filterbankSynthesis(bank, rfft64.codomain(), "meyer", false)},
      {"filterbank synthesis (dual)", sig::filterbankSynthesis(bank, rfft64.codomain(), "meyer", true)},
      {"mode analysis", sig::modeAnalysis(modes, surface, "eigenvalue", sig::ModeNormalisation::unit_mass)},
      {"mode synthesis", sig::modeSynthesis(modes, surface, "eigenvalue", sig::ModeNormalisation::unit_mass)},
      {"polynomial (Chebyshev)", sig::polynomial(cheb, [](double l) { return std::exp(-0.3 * l); }, pencil)},
      {"composition", ops::compose(ops::dense(randomMatrix(3, 6), s6, space("e", 3)), sparseOp)},
      {"sum", ops::sum(denseReal, ops::dense(randomMatrix(4, 5), a5, b4))},
      {"scaled", ops::scaled({0.5, -2.0}, denseComplex)},
      {"vertical stack", ops::verticalStack({denseReal, sparseOp})},
      {"horizontal stack", ops::horizontalStack({denseReal, ops::dense(randomMatrix(4, 6), s6, b4)})},
      {"block diagonal", ops::blockDiagonal({denseReal, ops::factoredInverse(spd(8), m8)})},
      {"kronecker", ops::kronecker(denseReal, sparseOp)},
      {"adjoint", denseReal.H()},
      {"adjoint of a sparse-metric map", sparseOp.H()},
      {"transpose", denseComplex.T()},
      {"inverse fourier ∘ gains ∘ fourier (a band filter)",
       ops::compose({*rfft64.inverse(), ops::diagonal(Eigen::VectorXd(positive(33)), rfft64.codomain()), rfft64})},
  };

  // 1. the dot test, the declared inverse and the checkable tags of every form and combinator
  double worstDot = 0, worstInverse = 0;
  int inverses = 0;
  for (const Named& n : all) {
    const ops::DotTest t = ops::dotTest(n.op);
    worstDot = std::max(worstDot, t.error);
    if (!t.passed) std::printf("  dot test of %s: error %.3g\n", n.name.c_str(), t.error);
    CHECK(t.passed);
    if (n.op.inverse()) {
      const ops::InverseCheck c = ops::inverseCheck(n.op);
      ++inverses;
      worstInverse = std::max(worstInverse, c.error);
      if (!c.passed) std::printf("  %s inverse of %s: error %.3g\n", ops::inverseKindName(c.kind), n.name.c_str(), c.error);
      CHECK(c.passed);
    }
    const ops::StructureCheck s = ops::structureCheck(n.op);
    if (!s.passed) std::printf("  structure of %s: error %.3g\n", n.name.c_str(), s.error);
    CHECK(s.passed);
  }
  std::printf("  %zu operators: worst dot test %.2g; %d declared inverses: worst %.2g\n", all.size(), worstDot, inverses, worstInverse);
  CHECK(all[12].op.has(ops::Structure::orthogonal) && all[12].op.has(ops::Structure::real_linear_only));
  CHECK(all[16].op.inverse().has_value() && *all[16].op.inverseKind() == ops::InverseKind::left);

  // 2. every fusion rule, against its unfused chain
  auto fused = [](const std::string& what, const LinearOperator& chain, const std::string& form) {
    std::vector<std::string> record;
    const LinearOperator f = ops::fuse(chain, &record);
    const double d = ops::difference(f, chain);
    if (d > 1e-10 || f.form().name() != form || record.empty())
      std::printf("  fusion %s: %s (expected %s), difference %.3g, %zu rule(s)\n", what.c_str(), f.form().name().c_str(), form.c_str(), d, record.size());
    CHECK(d <= 1e-10);
    CHECK_EQ(f.form().name(), form);
    CHECK(!record.empty());
    CHECK(ops::dotTest(f).passed);
  };
  const Eigen::VectorXd g5 = positive(5);
  fused("diagonal ∘ diagonal", ops::compose(ops::diagonal(g5, a5), ops::diagonal(Eigen::VectorXd(positive(5)), a5)), "diagonal");
  const LinearOperator r7 = ops::restriction(p7, {0, 2, 3, 6}, "four");
  const Space four = r7.codomain();
  fused("restriction ∘ restriction", ops::compose(ops::restriction(four, {1, 3}, "two"), r7), "restriction");
  fused("restriction ∘ embedding", ops::compose(r7, ops::embedding(p7, {0, 2, 3, 6}, "four")), "identity");
  fused("embedding ∘ restriction", ops::compose(ops::embedding(p7, {0, 2, 3, 6}, "four"), r7), "diagonal");
  fused("restriction ∘ dense", ops::compose(ops::restriction(b4, {0, 3}, "ends"), denseReal), "dense");
  fused("restriction ∘ sparse", ops::compose(ops::restriction(s6, {1, 2}, "middle"), sparseOp), "sparse");
  fused("dense ∘ dense (cheaper formed)", ops::compose(ops::dense(randomMatrix(2, 50), space("k", 50), space("o", 2)), ops::dense(randomMatrix(50, 3), space("i", 3), space("k", 50))),
        "dense");
  {
    const LinearOperator wide = ops::compose(ops::dense(randomMatrix(50, 2), space("k", 2), space("o", 50)), ops::dense(randomMatrix(2, 50), space("i", 50), space("k", 2)));
    CHECK_EQ(ops::fuse(wide).form().name(), std::string("composition"));   // a rank-2 chain stays a chain: forming it would cost 2500 a column against 200
  }
  {
    const ops::Sparse A = randomSparse(6, 6, 0.2), B = diagonalSparse(positive(6));
    fused("sparse ∘ sparse", ops::compose(ops::sparse(A, space("q", 6), space("r", 6)), ops::sparse(B, space("t", 6), space("q", 6))), "sparse");
  }
  fused("low rank ∘ dense", ops::compose(ops::lowRank(randomComplex(4, 2), randomComplex(5, 2), c5, c4), ops::dense(randomComplex(5, 3), space("x", 3, ValueType::complex), c5)),
        "low_rank");
  fused("kronecker ∘ kronecker",
        ops::compose(ops::kronecker(ops::dense(randomMatrix(3, 4), b4, space("y", 3)), ops::dense(randomMatrix(2, 6), s6, space("z", 2))), ops::kronecker(denseReal, sparseOp)),
        "kronecker");
  fused("block diagonal ∘ block diagonal",
        ops::compose(ops::blockDiagonal({ops::dense(randomMatrix(3, 4), b4, space("y", 3)), ops::diagonal(Eigen::VectorXd(positive(8)), m8)}),
                     ops::blockDiagonal({denseReal, ops::factoredInverse(spd(8), m8)})),
        "block_diagonal");
  {
    const Space t16 = space("time 16", 16);
    const LinearOperator F = sig::fourier(t16, "frequency 16", sig::Norm::Ortho);
    fused("inverse FFT ∘ FFT", ops::compose(*F.inverse(), F), "identity");
  }
  {
    const LinearOperator analysis = sig::filterbankAnalysis(bank, rfft64.codomain(), "meyer");
    fused("filterbank analysis ∘ gains (a band filter in the bank)",
          ops::compose({analysis, ops::diagonal(Eigen::VectorXd(positive(33)), rfft64.codomain()), rfft64}), "composition");
    std::vector<std::string> record;
    const LinearOperator f = ops::fuse(ops::compose(analysis, ops::diagonal(Eigen::VectorXd(positive(33)), rfft64.codomain())), &record);
    CHECK_EQ(f.form().name(), std::string("filterbank_analysis"));
  }
  const LinearOperator A = sig::modeAnalysis(modes, surface, "eigenvalue", sig::ModeNormalisation::unit_mass);
  const LinearOperator S = sig::modeSynthesis(modes, surface, "eigenvalue", sig::ModeNormalisation::unit_mass);
  fused("mode analysis ∘ synthesis", ops::compose(A, S), "identity");
  {
    const LinearOperator projector = ops::fuse(ops::compose(S, A));
    CHECK(projector.has(ops::Structure::projector));
    CHECK(ops::structureCheck(projector).passed);
  }
  fused("mode analysis ∘ a kernel", ops::compose(A, ops::dense(randomMatrix(V, 3), space("channels", 3), surface)), "dense");

  // 3. spaces that do not meet are refused, before any data
  {
    bool refused = false;
    try {
      ops::compose(denseReal, sparseOp);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    CHECK(refused);
  }

  // 4. on an icosphere: d0* = ⋆0⁻¹ d0ᵀ ⋆1 (minus the divergence) and d0* d0 = ⋆0⁻¹ L
  {
    std::vector<double> Vx;
    std::vector<int32_t> F;
    icosphere(2, Vx, F);
    const auto mesh = nxr::geometry::surfaceArrays(Vx.data(), static_cast<int>(Vx.size() / 3), F.data(), static_cast<int>(F.size() / 3));
    const nxr::geometry::DECOperators dec = nxr::geometry::assembleDECOperators(mesh);
    const Eigen::VectorXd star0 = dec.hodge0.diagonal(), star1 = dec.hodge1.diagonal();
    CHECK((star1.array() > 0).all());
    const Space vertices = space("sphere", star0.size(), ValueType::real, ops::Metric::diagonal(star0));
    Space edges = space("sphere", star1.size(), ValueType::real, ops::Metric::diagonal(star1));
    edges.cells = "1";
    const LinearOperator d0 = ops::sparse(dec.d0, vertices, edges);
    CHECK(ops::dotTest(d0).passed);
    const ops::Block y = ops::randomBlock(edges, 2, 3), x = ops::randomBlock(vertices, 2, 4);
    const ops::Block codifferential = (star0.cwiseInverse().asDiagonal() * (dec.d0.transpose() * (star1.asDiagonal() * y.real()))).cast<std::complex<double>>();
    CHECK((d0.adjoint(y) - codifferential).norm() <= 1e-12 * codifferential.norm());
    const ops::Block laplacian = (star0.cwiseInverse().asDiagonal() * (nxr::geometry::cotanLaplacian(mesh) * x.real())).cast<std::complex<double>>();
    CHECK((d0.adjoint(d0.apply(x)) - laplacian).norm() <= 1e-10 * laplacian.norm());
  }

  return nxrtest::finish("test_linear_operator");
}
