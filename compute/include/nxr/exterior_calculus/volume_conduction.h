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
//   source density d0^T j        per vertex, A: j the Whitney 1-form of a current dipole Q (A.m) at r0, j_e = Q . W_e(r0) in the tetrahedron holding r0; d0^T j
//                                at vertex i is Q . grad lambda_i(r0) (the finite elements' source of a dipole)
//   potential phi                per vertex, V: K phi = d0^T j on the vertices with a conducting tetrahedron (K's diagonal above 0); one of them held at 0, the
//                                conjugate gradients with an incomplete Cholesky preconditioner, then the mean over them removed; NaN at the other vertices
//   volume current J_v           per tetrahedron [m x 3], A/m^2: -sigma grad phi (constant in a tetrahedron); sum_T vol_T J_v = -Q on an insulated conductor
//   magnetic field B             at points, T: mu_0 / (4 pi) sum_T vol_T J_v,T x (r - c_T) / |r - c_T|^3 (each tetrahedron's current at its centroid)
#include <array>
#include <cstdint>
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

/** the source density d0^T j (A, per vertex) of a current dipole `moment` (A.m) at `position` (mm). std::invalid_argument when no tetrahedron holds the point */
std::vector<double> dipoleSource(const Locator& locator, const std::vector<std::int32_t>& tetrahedra, std::int64_t vertices, const Triple& position, const Triple& moment);

struct ConductionSolution {
  std::vector<double> potential;   // per vertex, V (NaN off the conductor)
  int iterations = 0;
  double relativeResidual = 0;
  std::int64_t conductorVertices = 0;
};
/** solve K phi = rhs on the vertices where K's diagonal is above 0 (`stiffness` symmetric, [n x n]), to `tolerance` (relative residual) or `maxIterations`.
 *  std::invalid_argument for sizes that disagree, or a right-hand side not zero off the conductor */
ConductionSolution solveStiffness(const Eigen::SparseMatrix<double>& stiffness, const std::vector<double>& rhs, double tolerance, int maxIterations);

/** the volume current -sigma grad phi of each tetrahedron ([m x 3], A/m^2; 0 where the conductivity is 0) */
std::vector<double> cellCurrents(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& conductivity,
                                 const std::vector<double>& potential);

/** a 0-form's values read at points (mm, [P x 3]): linear in the tetrahedron holding each point (Locator::locate; tetrahedra with a NaN value at a vertex are
 *  not used), NaN where none is near */
std::vector<double> readAtPoints(const Locator& locator, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& values, const std::vector<double>& points);

/** the magnetic field (T, [P x 3]) at points (mm, [P x 3]) of a current density constant in each tetrahedron (A/m^2, [m x 3]), `permeability` mu_0 (T.m/A) */
std::vector<double> cellCurrentField(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& current,
                                     const std::vector<double>& points, double permeability);

}  // namespace nxr::geometry::volume_conduction
