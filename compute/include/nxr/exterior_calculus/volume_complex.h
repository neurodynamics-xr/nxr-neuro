#pragma once
// nxr::geometry::volume — VOLUME CELL COMPLEXES AND THEIR EXTERIOR CALCULUS (operations library L-M43, the volume complex; L-M44, the extruded prism layer;
// L-D13, the exterior derivative d_2; L-H04, the Whitney mass matrices; L-E16, the Laplacian on k-forms of a complex with stars; the stars themselves are
// L-H01's on a new manifold). PURE MATHS: arrays in, arrays out.
//
// A volume complex is a cell complex of rank 3 placed in space: its vertices' positions, its signed coboundaries d_0, d_1, d_2 (a product::CellComplex) and
// each cell's vertices in its ORIENTED order. Its 3-cells are tetrahedra and triangular prisms; its 2-cells triangles and quadrilaterals:
//
//   edge           (tail, tip)
//   triangle       (a, b, c): its boundary runs a -> b -> c -> a
//   quadrilateral  (a, b, c, d): its boundary runs a -> b -> c -> d -> a
//   tetrahedron    (a, b, c, d): the ordered simplex; the builders order it positively in space (b - a, c - a, d - a right-handed)
//   prism          (a, b, c, a', b', c'): a bottom triangle (a, b, c), its top (a', b', c'), the edge a -> a' joining them; oriented as the product of the
//                  triangle (a, b, c) and the edge bottom -> top (the product complex's orientation, L-M40)
//
// The derivative is the signed incidence: d_k [n_(k+1) x n_k], (d_k w)(s) = sum over the k-cells c of the boundary of s of +-w(c), the sign + when the
// orientation s induces on c is c's own. d_(k+1) d_k = 0 on every complex built here.
//
// A PRISM LAYER (L-M44) is the product of a triangulated surface and a path of k edges (product::productComplex, L-M40): its cells, their order and their
// boundaries are the product's (cell s x t of bidegree (p, q) at s + n_p(surface) t within its block), placed by positions that are NOT a product metric (the
// vertex i of level l at inner_i + (l / k)(outer_i - inner_i)). Its stars come from its own cells' shapes, never from the product's star.
//
// THE METRIC, two families, each a named choice (nothing is defaulted):
//   diagonal stars (L-H01)  star_k(c) = |dual c| / |c|, the dual cells made of the pieces of the subdivision of each cell by its flags (v < e < f < P), each
//                           piece carried to the DUAL POINTS of its cells:
//                             circumcentric  an edge's midpoint, a triangle's and a tetrahedron's circumcentre, a quadrilateral's vertex mean, a prism's mean
//                                            of its two triangles' circumcentres (the circumcentre of a right prism)
//                             barycentric    every cell's vertex mean: positive on every complex, but a diagonal star keeps only the part of a dual
//                                            face's flux along its edge, so it is CONSISTENT only where the dual faces are orthogonal to the edges
//                                            (a product of a surface and a line, a right prism layer); on general tetrahedra (Kuhn's) the 0-form
//                                            Laplacian's eigenvalues stay about 30% off under refinement
//                           A piece keeps the orientation it has in the barycentric subdivision, so a circumcentric piece whose dual point falls outside
//                           its cell counts negatively (the signed circumcentric dual); on a well-centred complex every star is positive. The dual of
//                           an edge is measured as its vector area along the edge, the dual of a face as its length along the face's normal.
//                           On triangles d0^T star_1 d0 (circumcentric) is the P1 (cotangent) stiffness; on tetrahedra it is NOT, even on one
//                           tetrahedron (Kuhn's: 1/8, 1/4, 1/8 on the path edges against P1's 1/6 each; 20 times off on an obtuse one): the P1
//                           stiffness is d0^T M_1 d0 with the Whitney mass.
//   Whitney mass matrices   (L-H04, the lowest-order finite elements) M_k(i, j) = integral of <W_i, W_j> over the complex, W the Whitney k-forms (on a prism the
//                           products of the triangle's and the edge's), by quadrature on each cell: exact on tetrahedra and on prisms whose two triangles are
//                           translates (a constant Jacobian); otherwise to the quadrature's order (a triangle rule of degree 4 x three Gauss points).
// CONDUCTIVITY enters the 1-form metric: sigma on the 3-cells, a scalar each or a symmetric tensor each (xx, xy, xz, yy, yz, zz). In the Whitney mass,
// M_1(i, j) = integral of <W_i, sigma W_j> (exact for both). In a diagonal star, star_1,sigma(e) = sum over the pieces of the dual of e of
// <sigma_P a_piece, e_hat> / |e|, a_piece the piece's vector area: exact for a scalar, the component along the edge only for a tensor (an approximation
// that drops the cross-edge coupling; the Whitney mass keeps it).
#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Sparse>

#include "nxr/exterior_calculus/product_complex.h"

namespace nxr::geometry::volume {

using Sparse = Eigen::SparseMatrix<double>;
using Positions = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;

/** a cell complex of rank 2 or 3 placed in space */
struct VolumeComplex {
  product::CellComplex complex;                    // counts n_0 .. n_rank and the signed d_k (its stars empty: the metric is the caller's choice)
  Positions positions;                             // [n_0 x 3]
  std::vector<std::vector<std::int64_t>> pointer;  // pointer[k] [n_k + 1] for k = 1 .. rank (pointer[0] empty): where cell c's vertices start in vertices[k]
  std::vector<std::vector<std::int32_t>> vertices; // vertices[k]: each k-cell's vertices in its oriented order (above)
  int rank() const { return complex.rank(); }
  std::int64_t count(int k) const { return complex.counts.at(static_cast<std::size_t>(k)); }
  /** the vertices of k-cell c, in its oriented order */
  std::vector<std::int32_t> cell(int k, std::int64_t c) const;
};

/** THE TETRAHEDRAL COMPLEX (L-M43) of tetrahedra [m x 4] over positions [n x 3] (vertices in no tetrahedron are kept as isolated vertices). Each tetrahedron is
 *  reordered to be positive in space (a negative one has its last two vertices swapped); edges run from the lower vertex number to the higher, triangles are
 *  ordered ascending (a < b < c). std::invalid_argument for a vertex out of range, a repeated vertex, a tetrahedron of no volume or one listed twice. */
VolumeComplex tetrahedralComplex(const Positions& positions, const std::vector<std::int32_t>& tetrahedra);

/** THE TRIANGULATED SURFACE as a complex of rank 2: faces [m x 3] keep their given orientation, edges run from the lower vertex number to the higher. */
VolumeComplex triangleComplex(const Positions& positions, const std::vector<std::int32_t>& faces);

/** THE PRISM LAYER (L-M44) between two surfaces of one triangulation: `inner` and `outer` [n x 3] the positions of the same vertices, `faces` [m x 3], `layers`
 *  k >= 1 prisms through it. Vertex i of level l (0 inner .. k outer) is number i + n l, at inner_i + (l / k)(outer_i - inner_i). Its cells, order and signed
 *  derivatives are product::productComplex(the surface, a path of k + 1 points). std::invalid_argument for sizes that do not fit or k < 1. */
VolumeComplex prismLayer(const Positions& inner, const Positions& outer, const std::vector<std::int32_t>& faces, int layers);

/** THE UNION of two complexes of rank 3 that share vertices (and the cells on them): `second_vertex` [n_0(second)] gives each vertex of `second` its number in
 *  `first`, or -1 for a vertex of its own (appended after first's, in order). Cells with the same vertices are one cell (first's orientation; second's derivative
 *  entries carried with the sign between the two orientations); the union's cells are first's, then second's own, rank by rank. std::invalid_argument for a
 *  3-cell in both, a shared vertex placed differently (beyond 1e-9 of the extent), or a cell of one shape on another's vertices. */
VolumeComplex unionOf(const VolumeComplex& first, const VolumeComplex& second, const std::vector<std::int32_t>& second_vertex);

/** the faces of a complex of rank 3 that bound one 3-cell only, each with the 3-cell it bounds; with `outward` the vertices of each in the order whose normal
 *  (right-handed) points away from that 3-cell's vertex mean */
struct BoundaryFaces {
  std::vector<std::int64_t> faces;                // the 2-cells on the boundary
  std::vector<std::int64_t> cells;                // the 3-cell each bounds
  std::vector<std::int64_t> pointer;              // [faces + 1]
  std::vector<std::int32_t> vertices;             // each face's vertices, oriented outward
};
BoundaryFaces boundaryFaces(const VolumeComplex& complex);

/** the measure of each k-cell: an edge's length, a face's area (a quadrilateral's: its bilinear patch's, by quadrature), a 3-cell's volume (a prism's: the
 *  integral of its map's Jacobian) */
Eigen::VectorXd cellMeasures(const VolumeComplex& complex, int k);

/** the dual points of the diagonal stars */
enum class Dual { circumcentric, barycentric };
/** the name of a dual ("circumcentric", "barycentric"), and the dual of a name (std::invalid_argument for another) */
const char* dualName(Dual dual);
Dual dualOf(const std::string& name);

/** the conductivity on the 3-cells: empty (no conductivity: the plain metric), one value a cell (a scalar), or six a cell (a symmetric tensor xx, xy, xz, yy,
 *  yz, zz), row-major [n_3 x 6] */
struct Conductivity {
  std::vector<double> values;
  int components = 0;                             // 0 none, 1 scalar, 6 tensor
  static Conductivity none() { return {}; }
  static Conductivity scalar(std::vector<double> v) { return {std::move(v), 1}; }
  static Conductivity tensor(std::vector<double> v) { return {std::move(v), 6}; }
};

/** THE DIAGONAL HODGE STARS star_0 .. star_rank (L-H01 on a volume complex), from the dual points `dual`; star_1 weighted by `conductivity` (rank 3 only).
 *  std::invalid_argument for a conductivity that does not fit the 3-cells, or one given on a complex of rank 2. */
std::vector<Eigen::VectorXd> diagonalStars(const VolumeComplex& complex, Dual dual, const Conductivity& conductivity = Conductivity::none());

/** THE WHITNEY MASS MATRIX M_k (L-H04) [n_k x n_k], symmetric positive definite; M_1 weighted by `conductivity` (k = 1 only, rank 3 only). Rank 3 complexes. */
Sparse whitneyMass(const VolumeComplex& complex, int k, const Conductivity& conductivity = Conductivity::none());

/** the complex with its diagonal stars (product::CellComplex, as product::laplacian takes it) */
product::CellComplex withStars(const VolumeComplex& complex, Dual dual, const Conductivity& conductivity = Conductivity::none());

/** THE LAPLACIAN ON k-FORMS AS A PENCIL (L-E16; k = 0 is L-E01): stiffness K and mass M with K x = lambda M x, given the mass matrices M_0 .. M_rank (diagonal
 *  stars as diagonal matrices, or Whitney masses): K = d_k^T M_(k+1) d_k + M_k d_(k-1) M_(k-1)^-1 d_(k-1)^T M_k, M = M_k. The second term needs M_(k-1)^-1: given
 *  only when M_(k-1) is diagonal (std::invalid_argument otherwise: a Whitney Laplacian on k >= 1 forms is a mixed problem, not this pencil). */
struct Pencil {
  Sparse stiffness, mass;
};
Pencil laplacianPencil(const VolumeComplex& complex, int k, const std::vector<Sparse>& masses);
/** diagonal stars as the masses laplacianPencil takes */
std::vector<Sparse> diagonalMasses(const std::vector<Eigen::VectorXd>& stars);

/** THE CALCULUS OF A TETRAHEDRAL MESH (L-M43, L-D13, L-H04): its complex, the signed derivatives d0, d1, d2 and the metrics metric0 .. metric3 (cells k to k). `metric` is one
 *  of "circumcentric" or "barycentric" (the diagonal stars of that dual, diagonalStars; star_1 weighted by `conductivity` when given) or "whitney" (the Whitney mass matrices,
 *  M_1 weighted by `conductivity`): std::invalid_argument for another, or a conductivity that does not fit the tetrahedra. */
struct TetrahedralCalculus {
  VolumeComplex complex;
  std::vector<Sparse> derivatives;   // d0 (0 to 1), d1 (1 to 2), d2 (2 to 3)
  std::vector<Sparse> metrics;       // metric0 .. metric3
};
TetrahedralCalculus tetrahedralCalculus(const Positions& positions, const std::vector<std::int32_t>& tetrahedra, const std::string& metric, const Conductivity& conductivity = Conductivity::none());

/** a sparse matrix as the arrays of its compressed rows ([rows x columns], CSR): `data` and `indices` [nonzeros], `indptr` [rows + 1] */
struct CompressedRows {
  std::vector<double> data;
  std::vector<std::int64_t> indices, indptr;
};
CompressedRows compressedRows(const Sparse& matrix);

}  // namespace nxr::geometry::volume
