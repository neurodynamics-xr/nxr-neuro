#pragma once
// nxr::geometry::volume_conduction: THE VOLUME CONDUCTOR ON A TETRAHEDRAL MESH (operations library L-E09, form conduction_solve, on the complex of L-M43 with the
// 1-form metric of L-H04 weighted by the conductivity; the reads of L-M25 and the Biot-Savart sum of L-M33 on the same mesh). The lattice's conductor
// (lattice_conduction.h) is the same construction on the lattice's cells. PURE MATHS: arrays in, arrays out.
//
// THE MESH: positions [n x 3] (mm), tetrahedra [m x 4], a conductivity per tetrahedron (S/m; 0 where nothing conducts).
// THE QUANTITIES (SI in the values, mm for positions):
//   stiffness K                  [n x n], S: d0^T M1_sigma d0 with M1_sigma the Whitney mass of 1-forms weighted by the conductivity (L-H04), COMPOSED ON EACH
//                                TETRAHEDRON before it is summed (K_T = vol_T sigma_T grad lambda_i . grad lambda_j, the lowest-order finite elements): the same
//                                operator as the product of volume_calculus's d0 and metric1 (whitney), at 16 entries a tetrahedron instead of the
//                                [edges x edges] mass. (The circumcentric diagonal star is a different operator on cut meshes; see the test.)
//   source density               per vertex, A: the right-hand side a source model gives a current dipole Q (A.m) at r0 (`Source`, a named choice; the
//                                session's default is saint_venant: on three- and four-shell spheres at 2 and 3 mm, against the series, its EEG error was
//                                0.07-0.32% for dipoles 3 mm or more inside the innermost surface and 0.25-1.0% at 1-2 mm, against 0.75-4.9% for
//                                partial_integration, at every position in a cell, with the same solve time; multipolar_venant was better only 1-2 mm
//                                from the surface of the three shells; subtraction 0.08-2.6%):
//     partial_integration        d0^T j with j the Whitney 1-form of the dipole, j_e = Q . W_e(r0) in the tetrahedron holding r0: Q . grad lambda_i(r0) at the
//                                four vertices of that tetrahedron (Yan et al. 1991; Weinstein et al. 2000)
//     saint_venant               monopoles q_k at the vertex of that tetrahedron closest to r0 and its neighbours (the vertices of the tetrahedra around it),
//                                fitted to the dipole's moments about r0 up to a stated order: min |T q - m|^2 + relaxation |W q|^2, T_jk = prod_a
//                                (dx_ka / a)^(e_ja) over the moment exponents e_j (each axis below `moments`, mixed or not), m_j = Q_a / a for |e_j| = 1 and 0
//                                otherwise, W = diag(|dx_k| / a)^weighting_exponent, a the reference length (Buchner et al. 1997; Wolters et al. 2007)
//     multipolar_venant          the same monopoles fitted to the multipole expansion to second order: the monopole 0, the dipole Q / a and the five
//                                traceless quadrupole terms 0 (3 dx_a^2 - |dx|^2 and 3 dx_a dx_(a+1)) (Vorwerk, Hanrath, Wolters and Grasedyck 2019)
//     subtraction                phi = u_inf + w with u_inf = Q . (x - r0) / (4 pi sigma_inf |x - r0|^3) the dipole's potential in an unbounded medium of the
//                                conductivity sigma_inf of the tetrahedron holding r0 (L-M30); the correction w solves K w = f with
//                                f_i = sum_T (sigma_inf - sigma_T) (int_T grad u_inf) . grad lambda_i - sum over the conductor's boundary faces of
//                                sigma_inf int_F (n . grad u_inf) lambda_i (Wolters et al. 2007; Drechsler et al. 2009); int_T grad u_inf is exact (the
//                                faces' integrals of (x - r0) / |x - r0|^3: the solid angle and the edges' logarithms), the boundary integral by a collapsed
//                                Gauss rule of `boundary_quadrature` points an axis
//   potential phi                per vertex, V: K phi = d0^T j on the vertices with a conducting tetrahedron (K's diagonal above 0); one of them held at 0, the
//                                conjugate gradients with an incomplete Cholesky preconditioner, then the mean over them removed; NaN at the other vertices
//   volume current J_v           per tetrahedron [m x 3], A/m^2: -sigma grad phi (constant in a tetrahedron); sum_T vol_T J_v = -Q on an insulated conductor;
//                                for the subtraction -sigma (grad w + (int_T grad u_inf) / vol_T), u_inf's mean gradient over the tetrahedron
//   magnetic field B             at points, T: mu_0 / (4 pi) sum_T vol_T J_v,T x (r - c_T) / |r - c_T|^3 (each tetrahedron's current at its centroid)
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Sparse>

namespace nxr::geometry::volume_conduction {

using Triple = std::array<double, 3>;

/** THE TETRAHEDRON HOLDING A POINT: a uniform grid of the tetrahedra's bounding boxes, searched in the point's cell and its 26 neighbours. */
class Locator {
 public:
  Locator(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra);
  struct Found {
    std::int64_t tetrahedron = -1;      // -1 when no usable tetrahedron is near
    std::array<double, 4> barycentric{};
    double least = 0;                   // the least barycentric coordinate before clamping (below 0: the point lies outside, read at the nearest)
    double distance = 0;                // mm, 0 inside: how far outside the tetrahedron the point lies, along the normal of its nearest face plane (a lower bound of the distance)
  };
  /** the tetrahedron of greatest least barycentric coordinate among the usable ones near the point (`usable` [m] 1 or 0; empty: all), its coordinates clamped
   *  to [0, 1] and renormalised */
  Found locate(const Triple& point, const std::vector<std::uint8_t>& usable = {}) const;
  /** the barycentric coordinates of a point in tetrahedron t, and the gradients of the four (1/mm, [4 x 3] row-major) */
  void barycentric(std::int64_t t, const Triple& point, std::array<double, 4>& lambda, std::array<double, 12>* gradients = nullptr) const;

 private:
  const std::vector<double>& positions_;
  const std::vector<std::int32_t>& tetrahedra_;
  Triple low_{}, cell_{};
  std::array<std::int64_t, 3> counts_{};
  std::vector<std::int64_t> start_;
  std::vector<std::int32_t> items_;
};

/** the stiffness d0^T M1_sigma d0 [n x n] (S), composed on each tetrahedron; `conductivity` one value a tetrahedron (S/m) */
Eigen::SparseMatrix<double> stiffness(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& conductivity);

/** the source density d0^T j (A, per vertex) of a current dipole `moment` (A.m) at `position` (mm): the partial-integration source.
 *  std::invalid_argument when no tetrahedron holds the point */
std::vector<double> dipoleSource(const Locator& locator, const std::vector<std::int32_t>& tetrahedra, std::int64_t vertices, const Triple& position, const Triple& moment);

/** THE SOURCE MODELS of a current dipole (see the head of this file) */
enum class Source { partial_integration, saint_venant, multipolar_venant, subtraction };
/** the name of a source model, and the source model of a name (std::invalid_argument for another) */
const char* sourceName(Source source);
Source sourceOf(const std::string& name);

/** the tetrahedra around each vertex (compressed rows: tetrahedra of vertex v at items[start[v] .. start[v + 1]]) */
struct VertexStar {
  std::vector<std::int64_t> start;
  std::vector<std::int32_t> items;
};
VertexStar vertexStar(const std::vector<std::int32_t>& tetrahedra, std::int64_t vertices);

/** the Venant sources' choices; the defaults are the published ones (Wolters et al. 2007; Vorwerk et al. 2019) */
struct VenantOptions {
  double referenceLength = 20;   // a, mm: the moments' and the weights' length scale
  int weightingExponent = 1;     // W = diag(|dx_k| / a)^weightingExponent
  double relaxation = 1e-6;      // the weight of |W q|^2 against the moments' misfit
  int moments = 3;               // saint_venant: each axis's exponent below it (3: orders 0, 1, 2)
  bool mixedMoments = true;      // saint_venant: exponents on several axes at once
  bool restrict = true;          // only the tetrahedra of the dipole's own conductivity around the closest vertex
};
/** the monopoles (A, per vertex) of a Venant source: `multipolar` false is saint_venant, true multipolar_venant. std::invalid_argument when no tetrahedron
 *  holds the point, or for an option out of range */
std::vector<double> venantSource(const Locator& locator, const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra,
                                 const std::vector<double>& conductivity, const VertexStar& star, const Triple& position, const Triple& moment, bool multipolar,
                                 const VenantOptions& options);

/** the subtraction source: the right-hand side of the correction w, the conductivity sigma_inf, and int_T grad u_inf (V.m^2, [m x 3], 0 where the
 *  conductivity is 0) */
struct SubtractionSource {
  std::vector<double> rhs;
  double conductivity = 0;
  std::vector<double> gradientIntegrals;
};
SubtractionSource subtractionSource(const Locator& locator, const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra,
                                    const std::vector<double>& conductivity, const VertexStar& star, const Triple& position, const Triple& moment,
                                    int boundaryQuadrature);
/** THE MAGNETIC FIELD OF THE SUBTRACTION'S UNBOUNDED PART (T, [P x 3] at points in mm): the currents -sigma_T grad u_inf over every conducting tetrahedron,
 *  each -sigma_T mu_0 / (4 pi) times the closed integral of n x u_inf (r - r') / |r - r'|^3 over its faces; summed, only the faces where the conductivity
 *  jumps remain (Geselowitz's surface form, L-M34, of u_inf), each by a collapsed Gauss rule of `quadrature` points an axis (four times as many on a face
 *  closer to the dipole than three of its longest edges). B = this + the correction's currents -sigma grad w (cellCurrentField) + the primary dipole's own (L-M30) */
std::vector<double> unboundedCurrentField(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& conductivity,
                                          const VertexStar& star, const Triple& position, const Triple& moment, double sigma, const std::vector<double>& points,
                                          double permeability, int quadrature);
/** u_inf (V) at points (mm, [P x 3]) of a dipole in an unbounded medium of conductivity `sigma` (L-M30) */
std::vector<double> unboundedPotential(const std::vector<double>& points, const Triple& position, const Triple& moment, double sigma);
/** int_F (x - r0) / |x - r0|^3 dS over the triangle a, b, c (m; the result in m^0: the solid angle along the normal (a, b, c counter-clockwise), the
 *  edges' logarithms in the plane) */
Triple triangleInverseSquareIntegral(const Triple& a, const Triple& b, const Triple& c, const Triple& r0);

struct ConductionSolution {
  std::vector<double> potential;   // per vertex, V (NaN off the conductor)
  int iterations = 0;
  double relativeResidual = 0;
  std::int64_t conductorVertices = 0;
};
/** solve K phi = rhs on the vertices where K's diagonal is above 0 (`stiffness` symmetric, [n x n]), to `tolerance` (relative residual) or `maxIterations`.
 *  std::invalid_argument for sizes that disagree, or a right-hand side not zero off the conductor */
ConductionSolution solveStiffness(const Eigen::SparseMatrix<double>& stiffness, const std::vector<double>& rhs, double tolerance, int maxIterations);

/** the volume current -sigma grad phi of each tetrahedron ([m x 3], A/m^2; 0 where the conductivity is 0); `addedGradientIntegrals` (V.m^2, [m x 3]; empty:
 *  none) is a gradient's integral over each tetrahedron, its mean added to grad phi (the subtraction's u_inf) */
std::vector<double> cellCurrents(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& conductivity,
                                 const std::vector<double>& potential, const std::vector<double>& addedGradientIntegrals = {});

/** THE CONDUCTION OF A CURRENT DIPOLE ON THE MESH, by a source model: the stiffness (conductivity one value a tetrahedron, S/m), the source density of the model, the
 *  potential solving K phi = source (solveStiffness), the volume current of each tetrahedron (cellCurrents); for the subtraction the potential is the correction w plus the
 *  unbounded dipole's u_inf on the conductor's vertices, `current` includes u_inf's gradient and `correction` is -sigma grad w alone (for MagneticField's unbounded currents).
 *  std::invalid_argument for a point no tetrahedron holds, an option out of range, or sizes that disagree. */
struct ConductionOptions {
  Source source = Source::saint_venant;   // the most accurate of the four over the nested-sphere comparison
  VenantOptions venant;                   // saint_venant and multipolar_venant
  int boundaryQuadrature = 4;             // subtraction: Gauss points an axis on each boundary face
  double tolerance = 1e-8;                // the conjugate gradients' relative residual
  int maxIterations = 1000;
};
struct Conduction {
  std::vector<double> sourceDensity;   // per vertex, A
  std::vector<double> potential;       // per vertex, V (NaN off the conductor)
  std::vector<double> current;         // [m x 3], A/m^2
  std::vector<double> correction;      // [m x 3], A/m^2: the subtraction's -sigma grad w; empty for the other sources
  int iterations = 0;
  double relativeResidual = 0;
  std::int64_t conductorVertices = 0;
};
Conduction conduct(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& conductivity, const Triple& position, const Triple& moment,
                   const ConductionOptions& options);

/** a 0-form's values read at points (mm, [P x 3]): linear in the tetrahedron holding each point (Locator::locate; tetrahedra with a NaN value at a vertex are
 *  not used). OUTSIDE THE MESH THE VALUE IS NaN: a point farther than `outsideDistance` (mm; 0: any point outside) from every usable tetrahedron is NaN, one within it is
 *  read at the nearest point of the nearest tetrahedron (a sensor on a faceted scalp). `inside` (optional, [P]) is set to 1 where a value was read, 0 where NaN. */
std::vector<double> readAtPoints(const Locator& locator, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& values, const std::vector<double>& points,
                                 double outsideDistance = 0, std::vector<std::uint8_t>* inside = nullptr);

/** a current's elements, made once for many reads: each tetrahedron's current element vol J (A.m, [E x 3]) and centroid (m, [E x 3]), the ones with current only.
 *  The first elements that are tetrahedra (currentElements) also keep their corners (m, [T x 12]) and longest edge (m, [T]), so a sum can take a near
 *  tetrahedron's field in closed form (fieldOfElements); elements appended after them (the subtraction's interface elements) are points */
struct CurrentElements {
  std::vector<double> element, centre;
  std::vector<double> corners, size;
};
/** int_T (x - r0) / |x - r0|^3 dV over the tetrahedron of `corners` (a, b, c, d; m), in closed form: by the divergence theorem (div (x x_j / |x|^3) = x_j / |x|^3
 *  for x = x' - r0), the sum over its faces of h_f int_f (x - r0) / |x - r0|^3 dS (triangleInverseSquareIntegral), h_f the signed distance from r0 to the face's
 *  plane along its outward normal, constant on the face; exact for r0 anywhere (inside the tetrahedron too: the integrand is integrable) */
Triple tetrahedronInverseSquareIntegral(const double* corners, const Triple& r0);
CurrentElements currentElements(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& current);
/** the subtraction's unbounded part as current elements (A.m at points in m): at each quadrature point of each face where the conductivity jumps, the moment
 *  -(sigma_t - sigma_s) w u_inf n_t of unboundedCurrentField below (whose field is these elements' field, fieldOfElements); made once for many reads, or deposited
 *  on a lattice with the tetrahedra's elements (lattice_conduction::depositElements) */
CurrentElements unboundedCurrentElements(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& conductivity,
                                         const VertexStar& star, const Triple& position, const Triple& moment, double sigma, int quadrature);
/** the magnetic field (T, [P x 3]) at points (mm) of current elements: mu_0 / (4 pi) sum_e I_e x (r - c_e) / |r - c_e|^3, over blocks of elements read once for every
 *  point, threaded, the same result on any number of threads; O(E P). A tetrahedron's element whose centroid lies within `exactWithin` of its longest edges of the
 *  point (0: none) is summed in closed form instead, its uniform current J = I_e / vol: mu_0 / (4 pi) J x int_T (r - x) / |r - x|^3 dV
 *  (tetrahedronInverseSquareIntegral), exact inside the conductor where the point elements' near field is far off */
std::vector<double> fieldOfElements(const CurrentElements& elements, const std::vector<double>& points, double permeability, double exactWithin);
/** the tetrahedra (the first elements, those with corners) whose centroid lies within `radius` (m) of each point (mm, [P x 3]), as compressed rows (point q's
 *  at items[start[q] .. start[q + 1]], in increasing order): a uniform grid of the centroids of cell `radius`, each point searching its cell and the 26 round it */
struct NearLists {
  std::vector<std::int64_t> start;
  std::vector<std::int32_t> items;
};
NearLists nearTetrahedra(const CurrentElements& elements, const std::vector<double>& points, double radius);
/** the magnetic field (T, [P x 3]) at points (mm) of the tetrahedra listed for each point (`near`), each in closed form (as fieldOfElements's near ones) */
std::vector<double> fieldOfListedTetrahedra(const CurrentElements& elements, const std::vector<double>& points, const NearLists& near, double permeability);
/** the magnetic field (T, [P x 3]) at points (mm, [P x 3]) of a current density constant in each tetrahedron (A/m^2, [m x 3]), `permeability` mu_0 (T.m/A); the
 *  tetrahedra within `exactWithin` of their longest edges of a point in closed form (fieldOfElements) */
std::vector<double> cellCurrentField(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& current,
                                     const std::vector<double>& points, double permeability, double exactWithin);

}  // namespace nxr::geometry::volume_conduction
