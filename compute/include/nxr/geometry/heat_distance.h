#pragma once
// nxr::geometry::heat_distance — GEODESIC DISTANCE BY THE HEAT METHOD ON ANY CELL COMPLEX (operations library L-ME13; Crane, Weischedel & Wardetzky 2013,
// "Geodesics in heat"). PURE MATHS: arrays in, arrays out; nothing is cached between calls (the caller holds the solver).
//
// The method needs only the complex's exterior calculus and a gradient on its top cells:
//   1. heat        (M + t L) u = delta, t = c h^2 (c the time coefficient, h the mean edge length), L = d0^T star1 d0 the Laplacian of 0-forms, M the
//                  0-form metric (star0, or the Whitney mass), delta the indicator of the sources
//   2. direction   X = -grad u / |grad u| at each point of the top cells' quadrature (a point where grad u is exactly 0 gives X = 0)
//   3. Poisson     L phi = G^T W X (the integrated divergence of X: the adjoint of the gradient G, each point weighted by the measure W it stands for), then
//                  phi shifted so its mean over the sources is 0 (each connected piece holding a source shifted by its own sources; a piece without one is +inf)
//
// THE GRADIENT OF A 0-FORM ON A TOP CELL is the gradient of its Whitney (lowest-order) interpolation, in the cell's own coordinates:
//   triangle     barycentric, constant on the triangle (one point): ambient 3-vectors on a placed triangle, a 2-vector in the triangle's own frame (made from
//                its edge lengths) on an intrinsic triangulation
//   tetrahedron  barycentric, constant (one point)
//   prism        the product of the triangle's and the edge's (lambda_i (1 - z), lambda_i z), mapped by the prism's own vertices (isoparametric): six points
//                (three on the triangle, degree 2, times two Gauss points along the edge)
//   cube         trilinear (the product of three edges'), eight Gauss points (2 x 2 x 2)
// On triangles G^T W G = d0^T star1 d0 with the circumcentric star exactly (the cotangent formula), so step 3 is the least-squares fit of grad phi to X. On
// tetrahedra it is not: G^T W G is the P1 (Whitney) stiffness, and the circumcentric star's d0^T star1 d0 is another operator (on one Kuhn tetrahedron the
// weights 1/8, 1/4, 1/8 on its path edges against P1's 1/6 each; the two sum to the same operator inside a uniform Kuhn lattice). Both are consistent: on a
// Kuhn cube moved at random by up to a quarter of a spacing (17% of its tetrahedra well centred) the circumcentric metric's distances were within 1.4% (mean
// relative error), Whitney's 1.9%; on a prism shell 7.5% against 9.0% (test_heat_distance). A complex whose circumcentric 0-form star is not positive (a
// mesh cut from a lattice) is refused for the circumcentric metric.
//
// THE OPTIONS, each stated by the caller (nothing is defaulted):
//   time coefficient  c > 0 in t = c h^2 (the paper's choice is 1)
//   metric            circumcentric: diagonal stars star0, star1 from circumcentric duals (L-H01); whitney: the Whitney mass matrices M0, M1 (L-H04)
//   boundary          the heat step's boundary condition: neumann (zero flux), dirichlet (u = 0 on the boundary's 0-cells), or average (the mean of the two
//                     solutions, the paper's recommendation on a domain with a boundary); a complex without a boundary gives the same result for all three
//
// COST. Made once: the factors of (M + t L) (one more for the Dirichlet condition) and of L: O(n^1.5) on a surface, more in a volume (a 3-D lattice fills in
// as n^(4/3) under nested dissection). Each call: one batched back-substitution of the heat factor for every source set at once, one sparse product with G,
// a pass over the points, one sparse product with G^T, one batched back-substitution of the Poisson factor. Memory per call: [n0 x S] twice and
// [components Q x S] (S the source sets).
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Sparse>

#include "nxr/geometry/surface_arrays.h"

namespace nxr::geometry::heat_distance {

using Sparse = Eigen::SparseMatrix<double>;

/** the metric of the complex's 0- and 1-forms */
enum class Metric { circumcentric, whitney };
/** the heat step's boundary condition */
enum class Boundary { neumann, dirichlet, average };
/** the 0-form mass in the heat step (M + tL)u = delta: the complex's own (consistent: Whitney's Galerkin mass, or the diagonal star) or lumped (diagonal, its
 *  row sums). For a diagonal metric (circumcentric stars, a surface's lumped area) the two are the same matrix. */
enum class Mass { lumped, consistent };
/** HOW THE SYSTEMS ARE SOLVED: `factor` (the default) factors each once (a sparse Cholesky factor with an approximate-minimum-degree ordering) and back-substitutes every source
 *  set: the setup and the memory grow with the factor's fill (about n^(4/3) on a volume), a source set costs one back-substitution; `iterative` keeps an incomplete Cholesky
 *  preconditioner (the matrix's own sparsity, no fill) and solves each source set by preconditioned conjugate gradients to `tolerance` (the relative residual |r| / |b|), at most
 *  `maxIterations`: the setup and the memory fall by orders on a volume, a source set costs the iterations (which grow with n). A system that has not reached the tolerance
 *  in `maxIterations` is refused (std::runtime_error), never returned. THE DISTANCES DO NOT DIFFER FROM THE FACTORED ONES BY THE TOLERANCE: the residual bounds the error of the heat
 *  solution u in absolute terms, while u falls as exp(-d^2 / 4t) away from the sources and the method normalises its gradient; where u lies below the residual the direction is noise,
 *  and the Poisson step carries that into every distance. Within a quarter of the largest distance the difference is about 1e-6 to 1e-3 of it (tolerance 1e-12) on tetrahedral meshes and
 *  prism shells of 5,000 to 25,000 vertices, but over the whole complex up to 1e-2 to 1e-1 and growing with its size, on a surface too (measured by bench/bench_heat_distance.cpp). */
struct SolveOptions {
  enum class Method { factor, iterative };
  Method method = Method::factor;
  double tolerance = 1e-8;
  int maxIterations = 500;
};
/** "factor", "iterative": std::invalid_argument for another name */
const char* solveMethodName(SolveOptions::Method method);
SolveOptions::Method solveMethodOf(const std::string& name);
/** what the iterative solves did (a factored solver reports zeros) */
struct SolveReport {
  std::int64_t iterations = 0;     // the conjugate-gradient iterations over every system and source set
  double worstResidual = 0;        // the largest final relative residual
};

/** names and their values ("circumcentric", "whitney"; "neumann", "dirichlet", "average"): std::invalid_argument for another name */
const char* metricName(Metric metric);
Metric metricOf(const std::string& name);
const char* boundaryName(Boundary boundary);
Boundary boundaryOf(const std::string& name);
/** "lumped", "consistent": std::invalid_argument for another name */
const char* massName(Mass mass);
Mass massOf(const std::string& name);

/** the gradient of a 0-form at the quadrature points of the top cells */
struct CellGradient {
  Sparse gradient;            // [components Q x n0]: rows components q .. components q + components - 1 are point q's components
  Eigen::VectorXd weights;    // [Q] the measure each point stands for (their sum is the complex's measure)
  int components = 0;         // 2 (a triangle's own frame) or 3 (ambient)
};

/** a complex as the heat method reads it */
struct HeatComplex {
  Sparse stiffness;           // [n0 x n0] L = d0^T star1 d0 (or d0^T M1 d0)
  Sparse mass;                // [n0 x n0] star0 (diagonal) or M0
  CellGradient gradient;
  double meanEdgeLength = 0;  // h in t = c h^2
  std::vector<std::int32_t> boundary;   // the 0-cells on the boundary, ascending (empty: a complex without a boundary)
  std::int64_t vertices() const { return stiffness.rows(); }
};

/** a heat complex from the complex's exterior calculus: d0 [n1 x n0], star0 [n0 x n0] (diagonal or a mass matrix), star1 [n1 x n1] (diagonal or a mass
 *  matrix); L = d0^T star1 d0 is formed once here. std::invalid_argument for sizes that do not fit. */
HeatComplex assemble(const Sparse& d0, const Sparse& star0, const Sparse& star1, CellGradient gradient, double meanEdgeLength,
                     std::vector<std::int32_t> boundary);

/** THE GRADIENT ON THE TOP CELLS of a placed complex: `positions` [n0 x 3], the top cells' vertices in their oriented order (`vertices`, cell c from
 *  pointer[c] to pointer[c + 1]): three a triangle (ambient components, one point), four a tetrahedron (one point), six a prism (a, b, c, a', b', c': six
 *  points). std::invalid_argument for a cell of another size or of no measure. */
CellGradient topCellGradient(const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& positions, const std::vector<std::int64_t>& pointer,
                             const std::vector<std::int32_t>& vertices);

/** a placed VOLUME COMPLEX of rank 2 (triangles) or 3 (tetrahedra and prisms, alone or together) with the metric named: in
 *  nxr/exterior_calculus/volume_heat_distance.h (the volume complex's toolbox). */

/** a SURFACE (its operator mesh, as every operator on it: the intrinsic Delaunay triangulation, or the input with the mesh option `embedded`), the gradient in
 *  each triangle's own frame from the edge lengths; the stiffness the cotangent Laplacian, the mass the surface's own (its arrays' lumped mass, the input mixed
 *  Voronoi area by default; geometry-central's barycentric mass when the arrays carry none). With `inputMesh`, the input mesh as it is (cotangents of the input,
 *  barycentric mass). */
HeatComplex fromSurface(const SurfaceArrays& surface, bool inputMesh);

/** a LATTICE of `counts` points (row-major, the last axis fastest; point (i, j, k) at origin + (i h0, j h1, k h2)), restricted to the cubes `inside` marks
 *  ([(n0-1)(n1-1)(n2-1)] row-major, nonzero kept; empty: every cube). Its 0-cells are the points of the kept cubes, numbered in lattice order: `points` gives
 *  each 0-cell's lattice point. Circumcentric: the dual volumes and dual-face-over-length stars of the kept cubes; whitney: the trilinear (Q1) mass and
 *  stiffness. The boundary: the points with a cube missing round them. std::invalid_argument for fewer than two points on an axis, a spacing not above 0, or
 *  a mask of another size; an empty set of kept cubes. */
struct LatticeComplex {
  HeatComplex complex;
  std::vector<std::int64_t> points;   // [n0] each 0-cell's lattice point
};
LatticeComplex fromLattice(const std::array<std::int64_t, 3>& counts, const std::array<double, 3>& origin, const std::array<double, 3>& spacing,
                           const std::vector<std::uint8_t>& inside, Metric metric);

/** THE SOLVER: the factors made once; `distances` solves every source set in one batched pass */
class Solver {
 public:
  /** `timeCoefficient` c in t = c h^2, `boundary` the heat step's condition (dirichlet: u = 0 on the boundary's 0-cells, so a source there is refused; average: the
   *  mean of the Neumann and Dirichlet solutions, a source on the boundary adding only its Neumann half). std::invalid_argument for a time coefficient not above 0 or not finite,
   *  or a `solve` tolerance not above 0 or iterations below 1; std::runtime_error when a system does not factor (a metric whose mass is not
   *  positive definite). `mass` the heat step's 0-form mass (Mass); the Poisson step reads only the stiffness. `solve`: how the systems are solved (SolveOptions; factored by default). */
  Solver(HeatComplex complex, double timeCoefficient, Boundary boundary, Mass mass, SolveOptions solve = {});
  ~Solver();
  Solver(Solver&&) noexcept;
  Solver& operator=(Solver&&) noexcept;
  Solver(const Solver&) = delete;
  Solver& operator=(const Solver&) = delete;

  /** column j [n0] = the distance from source set j (0-cell indices); +inf on the pieces that hold none of its sources. std::invalid_argument for an empty
   *  set or a source outside 0 .. n0 - 1; std::runtime_error when an iterative solve does not reach its tolerance. `report` receives what the iterative solves did. */
  Eigen::MatrixXd distances(const std::vector<std::vector<std::int32_t>>& sourceSets, SolveReport* report = nullptr) const;

  std::int64_t vertices() const;
  /** t = c h^2 */
  double time() const;
  /** the nonzeros the factors hold (their memory: about 12 bytes each); with `iterative`, the incomplete factors' */
  std::int64_t factorNonZeros() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace nxr::geometry::heat_distance
