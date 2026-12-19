// The product of cell complexes (nxr/exterior_calculus/product_complex.h; L-M40, L-D11, L-H03, L-E13), on synthetic complexes only:
//   counts: the f-vector's polynomial multiplies (a triangle x an edge is a prism, a triangle x a triangle a 4-cell; a surface x a surface has rank 4);
//   d d = 0 on every product (surface x line, surface x circle, surface x surface, surface x points, line x line x line, a torus of circles);
//   homology: the Betti numbers from the product's boundary maps (L-ME19's general route) equal Kunneth's product of the factors', and chi multiplies;
//   stars: star_(p,q) = star_p (x) star_q, positive; the blocks applied without assembling equal the assembled d and star;
//   the Laplacian star^-1 d^T star d + d star^-1 d^T star of the product equals Laplacian_M (x) 1 + 1 (x) Laplacian_N on every block of every degree.
#include <cmath>
#include <cstdio>
#include <random>

#include "check.h"
#include "synthetic_meshes.h"
#include "nxr/core/kunneth.h"
#include "nxr/exterior_calculus/dec.h"
#include "nxr/exterior_calculus/product_complex.h"
#include "nxr/geometry/surface_arrays.h"

namespace pr = nxr::geometry::product;
namespace hm = nxr::geometry::homology;
using Sparse = pr::Sparse;

namespace {

pr::CellComplex surfaceOf(const Mesh& m) {
  const auto s = nxr::geometry::surfaceArrays(m.V.data(), m.nV(), m.F.data(), m.nF());
  return pr::surfaceComplex(nxr::geometry::embeddedDEC(s));
}

Mesh flatPatch(int nu, int nv) {   // a triangulated lattice in the plane z = 0 (a disc)
  const auto d = nxr::geometry::domain::triangulated_lattice(nu, nv, 0, 0, 1.0 / (nu - 1), 1.0 / (nv - 1));
  Mesh m;
  for (std::int64_t k = 0; k < d.n_points(); ++k) { m.V.push_back(d.points[2 * k]); m.V.push_back(d.points[2 * k + 1]); m.V.push_back(0); }
  m.F = d.faces;
  return m;
}

Sparse identity(std::int64_t n) { Sparse I(n, n); I.setIdentity(); return I; }

// A (x) B on the product's layout (first index fastest): the same as kroneckerProduct(B, A)
Sparse kron(const Sparse& A, const Sparse& B) {
  std::vector<Eigen::Triplet<double>> t;
  for (int bc = 0; bc < B.outerSize(); ++bc)
    for (Sparse::InnerIterator b(B, bc); b; ++b)
      for (int ac = 0; ac < A.outerSize(); ++ac)
        for (Sparse::InnerIterator a(A, ac); a; ++a)
          t.emplace_back(static_cast<int>(a.row() + A.rows() * b.row()), static_cast<int>(a.col() + A.cols() * b.col()), a.value() * b.value());
  Sparse K(A.rows() * B.rows(), A.cols() * B.cols());
  K.setFromTriplets(t.begin(), t.end());
  return K;
}

double maxAbs(const Sparse& m) {
  double w = 0;
  for (int c = 0; c < m.outerSize(); ++c)
    for (Sparse::InnerIterator it(m, c); it; ++it) w = std::max(w, std::abs(it.value()));
  return w;
}

hm::Betti padded(hm::Betti b, std::size_t n) { b.resize(n, 0); return b; }

// the checks every product passes
void checkProduct(const char* what, const pr::CellComplex& a, const pr::CellComplex& b) {
  std::printf("%s\n", what);
  const pr::CellComplex p = pr::productComplex(a, b);
  CHECK(p.rank() == a.rank() + b.rank());
  // counts: the polynomial product
  for (int r = 0; r <= p.rank(); ++r) {
    std::int64_t n = 0;
    for (int q = 0; q <= r; ++q)
      if (r - q <= a.rank() && q <= b.rank()) n += a.counts[static_cast<std::size_t>(r - q)] * b.counts[static_cast<std::size_t>(q)];
    CHECK(p.counts[static_cast<std::size_t>(r)] == n);
  }
  CHECK(pr::derivativeSquared(p) == 0.0);   // exact: entries are +-1 and the mixed terms cancel
  // homology by Kunneth (homology.h's bettiOfProduct) and from the product's boundary maps (the general route)
  const hm::Betti fromMaps = pr::bettiOf(p), kunneth = nxr::core::kunneth({pr::bettiOf(a), pr::bettiOf(b)});
  CHECK(fromMaps == padded(kunneth, fromMaps.size()));
  CHECK(hm::eulerCharacteristicOf(fromMaps) == hm::eulerCharacteristicOf(pr::bettiOf(a)) * hm::eulerCharacteristicOf(pr::bettiOf(b)));
  std::printf("  betti");
  for (auto x : fromMaps) std::printf(" %lld", static_cast<long long>(x));
  std::printf("\n");
  if (!a.hasStars() || !b.hasStars()) return;
  // stars positive, the tensor product of the factors'
  for (const auto& s : p.stars) CHECK(s.minCoeff() > 0);
  const pr::ProductCells cells = pr::productCells(a.counts, b.counts);
  std::mt19937 g(5);
  for (int r = 0; r <= p.rank(); ++r) {
    for (const pr::Block& blk : cells.blocks[static_cast<std::size_t>(r)]) {
      // the blocks applied equal the assembled matrices on a cochain living on this block alone
      Eigen::MatrixXd X(a.counts[static_cast<std::size_t>(blk.p)], b.counts[static_cast<std::size_t>(blk.q)]);
      for (Eigen::Index k = 0; k < X.size(); ++k) X.data()[k] = gauss(g);
      Eigen::VectorXd whole = Eigen::VectorXd::Zero(p.counts[static_cast<std::size_t>(r)]);
      whole.segment(blk.offset, blk.size) = Eigen::Map<const Eigen::VectorXd>(X.data(), X.size());
      const Eigen::MatrixXd starred = pr::applyStar(a, b, blk.p, blk.q, X);
      CHECK((p.stars[static_cast<std::size_t>(r)].cwiseProduct(whole).segment(blk.offset, blk.size) - Eigen::Map<const Eigen::VectorXd>(starred.data(), starred.size())).norm() <= 1e-12 * starred.norm());
      if (r == p.rank()) continue;
      const Eigen::VectorXd dw = p.d[static_cast<std::size_t>(r)] * whole;
      for (const pr::Block& to : cells.blocks[static_cast<std::size_t>(r + 1)]) {
        Eigen::MatrixXd expected = Eigen::MatrixXd::Zero(a.counts[static_cast<std::size_t>(to.p)], b.counts[static_cast<std::size_t>(to.q)]);
        if (to.p == blk.p + 1) expected = pr::applyLeftDerivative(a, blk.p, X);
        if (to.q == blk.q + 1) expected = pr::applyRightDerivative(b, blk.p, blk.q, X);
        CHECK((dw.segment(to.offset, to.size) - Eigen::Map<const Eigen::VectorXd>(expected.data(), expected.size())).norm() <= 1e-12 * (1 + expected.norm()));
      }
    }
    // the Laplacian of the product, block by block: Laplacian_M (x) 1 + 1 (x) Laplacian_N, nothing across blocks
    const Sparse L = pr::laplacian(p, r);
    Sparse expected(L.rows(), L.cols());
    std::vector<Eigen::Triplet<double>> t;
    for (const pr::Block& blk : cells.blocks[static_cast<std::size_t>(r)]) {
      const Sparse block = kron(pr::laplacian(a, blk.p), identity(b.counts[static_cast<std::size_t>(blk.q)])) + kron(identity(a.counts[static_cast<std::size_t>(blk.p)]), pr::laplacian(b, blk.q));
      for (int c = 0; c < block.outerSize(); ++c)
        for (Sparse::InnerIterator it(block, c); it; ++it) t.emplace_back(static_cast<int>(blk.offset + it.row()), static_cast<int>(blk.offset + it.col()), it.value());
    }
    expected.setFromTriplets(t.begin(), t.end());
    const double scale = std::max(1.0, maxAbs(expected));
    CHECK(maxAbs(Sparse(L - expected)) <= 1e-9 * scale);
    std::printf("  degree %d: %lld cells, Laplacian off its factors' sum by %.2e\n", r, static_cast<long long>(p.counts[static_cast<std::size_t>(r)]), maxAbs(Sparse(L - expected)) / scale);
  }
}

}  // namespace

int main() {
  const pr::CellComplex sphere = surfaceOf(icosphere(1));       // 42 vertices, 120 edges, 80 faces: (1, 0, 1)
  const pr::CellComplex small = surfaceOf(icosphere(0));        // 12, 30, 20
  pr::CellComplex patch = surfaceOf(flatPatch(5, 4));           // a disc: (1, 0, 0)
  patch.stars.clear();                                          // its right triangles have cotan weight 0 on their diagonals: the counts and homology only
  const pr::CellComplex path = pr::lineComplex(5, 0.25);        // (1, 0)
  const pr::CellComplex circle = pr::lineComplex(6, 0.5, true); // (1, 1)
  const pr::CellComplex points = pr::pointsComplex(3, Eigen::Vector3d(0.5, 1.0, 2.0));   // (3)

  CHECK(pr::bettiOf(sphere) == (hm::Betti{1, 0, 1}));
  CHECK(pr::bettiOf(patch) == (hm::Betti{1, 0, 0}));
  CHECK(pr::bettiOf(circle) == (hm::Betti{1, 1}));

  // the cells of a product: a triangle x an edge is a prism (rank 3), a triangle x a triangle a 4-cell
  {
    const pr::ProductCells c = pr::productCells(sphere.counts, path.counts);
    CHECK(c.rank() == 3);
    CHECK(c.counts[3] == 80 * 4);                                // the prisms: faces x edges
    const pr::ProductCells cc = pr::productCells(small.counts, small.counts);
    CHECK(cc.rank() == 4);
    CHECK(cc.counts[4] == 20 * 20);                              // triangle x triangle
    CHECK(cc.counts[2] == 2 * 12 * 20 + 30 * 30);                // vertex x face, face x vertex, edge x edge (squares)
    CHECK(cc.blocks[2].size() == 3 && cc.blocks[2][1].p == 1 && cc.blocks[2][1].offset == 12 * 20);
  }

  checkProduct("surface x line (space x time; prisms)", sphere, path);
  checkProduct("surface x circle", sphere, circle);
  checkProduct("flat patch x line", patch, path);
  checkProduct("surface x surface (M x M, rank 4)", small, small);
  checkProduct("surface x points (M x a set of frequencies)", small, points);
  checkProduct("circle x circle (a torus)", circle, circle);
  checkProduct("(line x line) x line", pr::productComplex(path, path), path);

  // three factors: M x M x F, the cross-spectrum's manifold, d d = 0 and Kunneth
  {
    const pr::CellComplex mmf = pr::productComplex({small, small, pr::lineComplex(4, 1.0)});
    CHECK(mmf.rank() == 5);
    CHECK(pr::derivativeSquared(mmf) == 0.0);
    CHECK(pr::bettiOf(mmf) == padded(nxr::core::kunneth({{1, 0, 1}, {1, 0, 1}, {1, 0}}), 6));
  }

  // refusals
  bool refused = false;
  try { pr::lineComplex(1, 1.0); } catch (const std::invalid_argument&) { refused = true; }
  CHECK(refused);
  refused = false;
  try { pr::applyLeftDerivative(sphere, 2, Eigen::MatrixXd::Zero(80, 1)); } catch (const std::invalid_argument&) { refused = true; }
  CHECK(refused);
  return nxrtest::finish("test_product_complex");
}
