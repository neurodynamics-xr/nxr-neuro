#pragma once
// nxr::geometry::product — THE PRODUCT OF CELL COMPLEXES (operations library L-M40, the product complex; L-D11, its exterior derivative; L-H03, its Hodge star;
// L-E13, its Laplacian). PURE MATHS: arrays in, arrays out.
//
// A cell complex here is its cells' counts by degree, its signed coboundaries d_k [n_(k+1) x n_k] (the exterior derivative on k-cochains) and, when it has a
// metric, its diagonal Hodge stars (the primal-dual volume ratios, positive). The cells of a product M x N are the products s x t of a cell s of M (degree p) and
// a cell t of N (degree q): degree p + q, BIDEGREE (p, q). A vertex x an edge is an edge, an edge x an edge a square, a triangle x an edge a triangular prism, a
// triangle x a triangle a 4-cell: the product is a regular CW complex, of rank rank(M) + rank(N), not a simplicial one.
//
//   indexing     the cells of degree r in blocks (p, q), p ascending; in block (p, q) the cell s x t has index s + n_p(M) t (the FIRST factor fastest, as every
//                product in nxr-neuro); a product of three factors is (M x N) x P
//   orientation  s x t oriented by s's orientation, then t's
//   derivative   d = d_M (x) 1 + (-1)^p 1 (x) d_N on block (p, q) (the Leibniz rule; the sign makes d d = 0)
//   star         star_(p,q) = star_p(M) (x) star_q(N): the dual of s x t is (dual s) x (dual t) under the product metric (the factors orthogonal), so the ratio
//                of volumes is the product of the ratios: exact for circumcentric duals, and the factors' own choice otherwise (a mixed Voronoi mass)
//   Laplacian    star^-1 d^T star d + d star^-1 d^T star; on a product it is Laplacian_M (x) 1 + 1 (x) Laplacian_N on every block (the mixed terms cancel)
//   homology     Kunneth over a field: b_r(M x N) = sum over p + q = r of b_p(M) b_q(N); chi(M x N) = chi(M) chi(N)
//
// The total-degree matrices are ASSEMBLED only for small products (tests, homology): every other use applies the factors' operators block by block
// (applyLeftDerivative, applyRightDerivative, applyStar) on values laid out [n_p(M) x n_q(N)], never forming the product's matrices.
#include <cstdint>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Sparse>

#include "nxr/exterior_calculus/dec.h"
#include "nxr/geometry/homology.h"

namespace nxr::geometry::product {

using Sparse = Eigen::SparseMatrix<double>;

struct CellComplex {
  std::vector<std::int64_t> counts;         // n_0 .. n_rank
  std::vector<Sparse> d;                    // d[k]: [n_(k+1) x n_k] signed, k = 0 .. rank - 1
  std::vector<Eigen::VectorXd> stars;       // stars[k]: [n_k], positive; empty: no metric
  int rank() const { return static_cast<int>(counts.size()) - 1; }
  bool hasStars() const { return !stars.empty(); }
};

/** n points (rank 0); star_0 = `weights` (default every point 1). std::invalid_argument for n < 1 or weights of another size. */
CellComplex pointsComplex(std::int64_t n, const Eigen::VectorXd& weights = Eigen::VectorXd());
/** a line of n points `spacing` apart: a path (n - 1 edges, edge e from point e to e + 1) or, `closed`, a circle (n edges, the last from n - 1 to 0).
 *  star_0 the dual lengths (spacing; half of it at a path's two ends), star_1 = 1 / spacing. std::invalid_argument for n < 2 (a circle: n < 3) or spacing <= 0. */
CellComplex lineComplex(std::int64_t n, double spacing, bool closed = false);
/** a surface from its DEC (d0, d1 and the diagonal stars hodge0, hodge1, hodge2, as embeddedDEC or assembleDECOperators give them) */
CellComplex surfaceComplex(const DECOperators& dec);

/** where block (p, q) of degree r lies among the degree's cells */
struct Block {
  int p = 0, q = 0;
  std::int64_t offset = 0, size = 0;
};
/** the cells of a product by degree, in blocks */
struct ProductCells {
  std::vector<std::int64_t> counts;                 // n_r of the product, r = 0 .. rank(M) + rank(N)
  std::vector<std::vector<Block>> blocks;           // blocks[r]: its (p, q) blocks, p ascending
  int rank() const { return static_cast<int>(counts.size()) - 1; }
};
/** the cells of M x N from the two counts (any rank: a surface x a surface has rank 4) */
ProductCells productCells(const std::vector<std::int64_t>& left, const std::vector<std::int64_t>& right);

/** THE PRODUCT COMPLEX ASSEMBLED (small products only): its counts, d by the Leibniz rule and, when both factors have stars, star_(p,q) = star_p (x) star_q.
 *  Its size is the product's: the caller decides it is small. */
CellComplex productComplex(const CellComplex& left, const CellComplex& right);
/** a product of several factors, (first x second) x third ... (at least one factor) */
CellComplex productComplex(const std::vector<CellComplex>& factors);

/** THE BLOCKS APPLIED, nothing assembled. X holds a cochain of bidegree (p, q) laid out [n_p(M) x n_q(N)] (column-major: the first factor fastest).
 *  (d_M (x) 1) X = d_p(M) X: bidegree (p + 1, q). */
Eigen::MatrixXd applyLeftDerivative(const CellComplex& left, int p, const Eigen::MatrixXd& X);
/** (-1)^p (1 (x) d_N) X = (-1)^p X d_q(N)^T: bidegree (p, q + 1) */
Eigen::MatrixXd applyRightDerivative(const CellComplex& right, int p, int q, const Eigen::MatrixXd& X);
/** (star_p (x) star_q) X = diag(star_p) X diag(star_q) */
Eigen::MatrixXd applyStar(const CellComplex& left, const CellComplex& right, int p, int q, const Eigen::MatrixXd& X);

/** the Laplacian on k-cochains of a complex with stars: star_k^-1 d_k^T star_(k+1) d_k + d_(k-1) star_(k-1)^-1 d_(k-1)^T star_k (positive semi-definite in the star_k
 *  inner product). std::invalid_argument for a complex without stars or k outside 0 .. rank. */
Sparse laplacian(const CellComplex& complex, int k);
/** the largest |entry| of d_(k+1) d_k over every k (0 for a complex) */
double derivativeSquared(const CellComplex& complex);
/** the boundary maps over GF(2) (the pattern of d_(k-1)^T: column j of boundary k - 1 the (k-1)-cells of k-cell j), as homology::bettiFromBoundaries takes them */
std::vector<homology::BoundaryMap> boundaryMaps(const CellComplex& complex);
/** the Betti numbers of a complex from its boundary maps (homology::bettiFromBoundaries) */
homology::Betti bettiOf(const CellComplex& complex);

}  // namespace nxr::geometry::product
