// nxr::geometry::product — the product of cell complexes (product_complex.h).
#include "nxr/exterior_calculus/product_complex.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace nxr::geometry::product {

namespace {

using Triplet = Eigen::Triplet<double>;

Eigen::VectorXd diagonalOf(const Sparse& m) {
  if (m.rows() != m.cols()) throw std::invalid_argument("a diagonal star is square");
  Eigen::VectorXd out = Eigen::VectorXd::Zero(m.rows());
  for (int c = 0; c < m.outerSize(); ++c)
    for (Sparse::InnerIterator it(m, c); it; ++it)
      if (it.row() == it.col()) out(it.row()) = it.value();
      else if (it.value() != 0) throw std::invalid_argument("a star with an entry off its diagonal: the product's star is the tensor product of DIAGONAL stars");
  return out;
}

// the operator (A on the first index) (x) (B on the second) on values laid out [rows x columns] (first index fastest), as triplets at (rowOffset, columnOffset):
// entry (i' + nA_out j', i + nA_in j) = A(i', i) B(j', j)
void kronInto(std::vector<Triplet>& out, const Sparse& A, const Sparse& B, std::int64_t rowOffset, std::int64_t columnOffset, double sign) {
  const Eigen::Index aRows = A.rows(), aCols = A.cols();
  for (int bc = 0; bc < B.outerSize(); ++bc)
    for (Sparse::InnerIterator b(B, bc); b; ++b) {
      if (b.value() == 0) continue;
      for (int ac = 0; ac < A.outerSize(); ++ac)
        for (Sparse::InnerIterator a(A, ac); a; ++a) {
          if (a.value() == 0) continue;
          out.emplace_back(static_cast<int>(rowOffset + a.row() + aRows * b.row()), static_cast<int>(columnOffset + a.col() + aCols * b.col()), sign * a.value() * b.value());
        }
    }
}

Sparse identity(std::int64_t n) {
  Sparse I(n, n);
  I.setIdentity();
  return I;
}

const Block& blockOf(const ProductCells& cells, int r, int p) {
  for (const auto& b : cells.blocks.at(static_cast<std::size_t>(r)))
    if (b.p == p) return b;
  throw std::logic_error("no block (" + std::to_string(p) + ", " + std::to_string(r - p) + ") in degree " + std::to_string(r));
}

void checkComplex(const CellComplex& c, const char* who) {
  if (c.counts.empty()) throw std::invalid_argument(std::string(who) + ": a complex has at least its vertices");
  if (c.d.size() != c.counts.size() - 1) throw std::invalid_argument(std::string(who) + ": a complex of rank r has r derivatives");
  for (std::size_t k = 0; k < c.d.size(); ++k)
    if (c.d[k].rows() != c.counts[k + 1] || c.d[k].cols() != c.counts[k]) throw std::invalid_argument(std::string(who) + ": d_" + std::to_string(k) + " does not fit the counts");
  if (c.hasStars()) {
    if (c.stars.size() != c.counts.size()) throw std::invalid_argument(std::string(who) + ": a star for every degree, or none");
    for (std::size_t k = 0; k < c.stars.size(); ++k)
      if (c.stars[k].size() != c.counts[k]) throw std::invalid_argument(std::string(who) + ": star_" + std::to_string(k) + " does not fit the counts");
  }
}

}  // namespace

CellComplex pointsComplex(std::int64_t n, const Eigen::VectorXd& weights) {
  if (n < 1) throw std::invalid_argument("pointsComplex: at least one point");
  if (weights.size() != 0 && weights.size() != n) throw std::invalid_argument("pointsComplex: one weight a point");
  CellComplex c;
  c.counts = {n};
  c.stars = {weights.size() == 0 ? Eigen::VectorXd::Ones(n) : weights};
  return c;
}

CellComplex lineComplex(std::int64_t n, double spacing, bool closed) {
  if (n < (closed ? 3 : 2)) throw std::invalid_argument(closed ? "lineComplex: a circle has at least three points" : "lineComplex: a path has at least two points");
  if (!(spacing > 0)) throw std::invalid_argument("lineComplex: the spacing is above 0");
  const std::int64_t edges = closed ? n : n - 1;
  std::vector<Triplet> t;
  for (std::int64_t e = 0; e < edges; ++e) {
    t.emplace_back(static_cast<int>(e), static_cast<int>(e), -1.0);
    t.emplace_back(static_cast<int>(e), static_cast<int>((e + 1) % n), 1.0);
  }
  Sparse d0(edges, n);
  d0.setFromTriplets(t.begin(), t.end());
  CellComplex c;
  c.counts = {n, edges};
  c.d = {d0};
  Eigen::VectorXd star0 = Eigen::VectorXd::Constant(n, spacing);
  if (!closed) star0(0) = star0(n - 1) = 0.5 * spacing;
  c.stars = {star0, Eigen::VectorXd::Constant(edges, 1.0 / spacing)};
  return c;
}

CellComplex surfaceComplex(const DECOperators& dec) {
  CellComplex c;
  c.counts = {dec.d0.cols(), dec.d0.rows(), dec.d1.rows()};
  if (dec.d1.cols() != dec.d0.rows()) throw std::invalid_argument("surfaceComplex: d1 does not take d0's edges");
  c.d = {dec.d0, dec.d1};
  c.stars = {diagonalOf(dec.hodge0), diagonalOf(dec.hodge1), diagonalOf(dec.hodge2)};
  checkComplex(c, "surfaceComplex");
  return c;
}

ProductCells productCells(const std::vector<std::int64_t>& left, const std::vector<std::int64_t>& right) {
  if (left.empty() || right.empty()) throw std::invalid_argument("productCells: each factor has at least its vertices");
  ProductCells cells;
  const int rank = static_cast<int>(left.size() + right.size()) - 2;
  cells.counts.assign(static_cast<std::size_t>(rank + 1), 0);
  cells.blocks.assign(static_cast<std::size_t>(rank + 1), {});
  for (int r = 0; r <= rank; ++r) {
    std::int64_t offset = 0;
    for (int p = 0; p <= r; ++p) {
      const int q = r - p;
      if (p >= static_cast<int>(left.size()) || q >= static_cast<int>(right.size())) continue;
      const std::int64_t size = left[static_cast<std::size_t>(p)] * right[static_cast<std::size_t>(q)];
      cells.blocks[static_cast<std::size_t>(r)].push_back(Block{p, q, offset, size});
      offset += size;
    }
    cells.counts[static_cast<std::size_t>(r)] = offset;
  }
  return cells;
}

CellComplex productComplex(const CellComplex& left, const CellComplex& right) {
  checkComplex(left, "productComplex");
  checkComplex(right, "productComplex");
  const ProductCells cells = productCells(left.counts, right.counts);
  CellComplex out;
  out.counts = cells.counts;
  const int rank = cells.rank();
  for (int r = 0; r < rank; ++r) {
    std::vector<Triplet> t;
    for (const Block& b : cells.blocks[static_cast<std::size_t>(r)]) {
      if (b.p < left.rank()) {   // d_M (x) 1: to (p + 1, q)
        const Block& to = blockOf(cells, r + 1, b.p + 1);
        kronInto(t, left.d[static_cast<std::size_t>(b.p)], identity(right.counts[static_cast<std::size_t>(b.q)]), to.offset, b.offset, 1.0);
      }
      if (b.q < right.rank()) {  // (-1)^p 1 (x) d_N: to (p, q + 1)
        const Block& to = blockOf(cells, r + 1, b.p);
        kronInto(t, identity(left.counts[static_cast<std::size_t>(b.p)]), right.d[static_cast<std::size_t>(b.q)], to.offset, b.offset, b.p % 2 == 0 ? 1.0 : -1.0);
      }
    }
    Sparse d(cells.counts[static_cast<std::size_t>(r + 1)], cells.counts[static_cast<std::size_t>(r)]);
    d.setFromTriplets(t.begin(), t.end());
    out.d.push_back(std::move(d));
  }
  if (left.hasStars() && right.hasStars()) {
    for (int r = 0; r <= rank; ++r) {
      Eigen::VectorXd s(cells.counts[static_cast<std::size_t>(r)]);
      for (const Block& b : cells.blocks[static_cast<std::size_t>(r)]) {
        const Eigen::VectorXd& a = left.stars[static_cast<std::size_t>(b.p)];
        const Eigen::VectorXd& c = right.stars[static_cast<std::size_t>(b.q)];
        for (Eigen::Index j = 0; j < c.size(); ++j) s.segment(b.offset + a.size() * j, a.size()) = a * c(j);
      }
      out.stars.push_back(std::move(s));
    }
  }
  return out;
}

CellComplex productComplex(const std::vector<CellComplex>& factors) {
  if (factors.empty()) throw std::invalid_argument("productComplex: at least one factor");
  CellComplex out = factors.front();
  for (std::size_t k = 1; k < factors.size(); ++k) out = productComplex(out, factors[k]);
  return out;
}

Eigen::MatrixXd applyLeftDerivative(const CellComplex& left, int p, const Eigen::MatrixXd& X) {
  if (p < 0 || p >= left.rank()) throw std::invalid_argument("applyLeftDerivative: no d_" + std::to_string(p) + " on the first factor");
  if (X.rows() != left.counts[static_cast<std::size_t>(p)]) throw std::invalid_argument("applyLeftDerivative: the values' rows are the first factor's p-cells");
  return left.d[static_cast<std::size_t>(p)] * X;
}

Eigen::MatrixXd applyRightDerivative(const CellComplex& right, int p, int q, const Eigen::MatrixXd& X) {
  if (q < 0 || q >= right.rank()) throw std::invalid_argument("applyRightDerivative: no d_" + std::to_string(q) + " on the second factor");
  if (X.cols() != right.counts[static_cast<std::size_t>(q)]) throw std::invalid_argument("applyRightDerivative: the values' columns are the second factor's q-cells");
  const Eigen::MatrixXd out = X * right.d[static_cast<std::size_t>(q)].transpose();
  return p % 2 == 0 ? out : Eigen::MatrixXd(-out);
}

Eigen::MatrixXd applyStar(const CellComplex& left, const CellComplex& right, int p, int q, const Eigen::MatrixXd& X) {
  if (!left.hasStars() || !right.hasStars()) throw std::invalid_argument("applyStar: both factors need their stars");
  const Eigen::VectorXd& a = left.stars.at(static_cast<std::size_t>(p));
  const Eigen::VectorXd& b = right.stars.at(static_cast<std::size_t>(q));
  if (X.rows() != a.size() || X.cols() != b.size()) throw std::invalid_argument("applyStar: the values are [n_p(first) x n_q(second)]");
  return a.asDiagonal() * X * b.asDiagonal();
}

Sparse laplacian(const CellComplex& c, int k) {
  if (!c.hasStars()) throw std::invalid_argument("laplacian: the complex has no stars");
  if (k < 0 || k > c.rank()) throw std::invalid_argument("laplacian: no cochains of degree " + std::to_string(k));
  const std::int64_t n = c.counts[static_cast<std::size_t>(k)];
  Sparse L(n, n);
  const Eigen::VectorXd& sk = c.stars[static_cast<std::size_t>(k)];
  if (k < c.rank()) {
    const Sparse& d = c.d[static_cast<std::size_t>(k)];
    const Eigen::VectorXd inv = sk.cwiseInverse();
    L += Sparse(inv.asDiagonal() * (d.transpose() * c.stars[static_cast<std::size_t>(k + 1)].asDiagonal() * d));
  }
  if (k > 0) {
    const Sparse& d = c.d[static_cast<std::size_t>(k - 1)];
    const Eigen::VectorXd inv = c.stars[static_cast<std::size_t>(k - 1)].cwiseInverse();
    L += Sparse(d * inv.asDiagonal() * d.transpose() * sk.asDiagonal());
  }
  return L;
}

double derivativeSquared(const CellComplex& c) {
  double worst = 0;
  for (std::size_t k = 0; k + 1 < c.d.size(); ++k) {
    const Sparse dd = c.d[k + 1] * c.d[k];
    for (int j = 0; j < dd.outerSize(); ++j)
      for (Sparse::InnerIterator it(dd, j); it; ++it) worst = std::max(worst, std::abs(it.value()));
  }
  return worst;
}

std::vector<homology::BoundaryMap> boundaryMaps(const CellComplex& c) {
  std::vector<homology::BoundaryMap> out;
  for (std::size_t k = 0; k < c.d.size(); ++k) {
    const Sparse t = c.d[k].transpose();   // [n_k x n_(k+1)] column-major: column j the k-cells of the boundary of (k+1)-cell j, rows ascending
    homology::BoundaryMap b;
    b.rows = c.counts[k];
    b.indptr.assign(1, 0);
    for (int j = 0; j < t.outerSize(); ++j) {
      for (Sparse::InnerIterator it(t, j); it; ++it)
        if (it.value() != 0 && std::fmod(std::abs(it.value()), 2.0) != 0) b.indices.push_back(static_cast<std::int32_t>(it.row()));   // over GF(2): odd coefficients
      b.indptr.push_back(static_cast<std::int64_t>(b.indices.size()));
    }
    out.push_back(std::move(b));
  }
  return out;
}

homology::Betti bettiOf(const CellComplex& c) { return homology::bettiFromBoundaries(c.counts, boundaryMaps(c)); }

}  // namespace nxr::geometry::product
