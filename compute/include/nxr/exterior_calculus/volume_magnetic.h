#pragma once
// nxr::geometry::volume_conduction: THE MAGNETIC FIELD OF A CURRENT ON A TETRAHEDRAL MESH, read at any points (L-M33 on a mesh). The current's elements (a current
// density constant in each tetrahedron), optionally the primary dipole's own element (L-M30's free-space field) and, for the subtraction source, the unbounded
// dipole's currents through the faces where the conductivity jumps (Geselowitz's surface form, L-M34), are summed in one of two ways:
//   DIRECT  the Biot-Savart sum over every element at every point, O(E) a point; the tetrahedra whose centroid lies within `exactWithin` of their longest edges of a
//           point in closed form, the others as point elements;
//   GRID    the elements deposited once on a lattice of `spacing` mm round them and the points (lattice_conduction::depositElements, O(E)), A = mu_0 G * J by the FFT on
//           twice the lattice, B = d1 A on its faces (O(N log N) for N lattice cells), then a trilinear read a point (O(1)); with `exactCells` above 0 the near field of
//           each point (the tetrahedra within that many spacings, in closed form, less the grid's share of them) is corrected. A point beyond the lattice (less than one
//           cell in from its border) has NO value: it is reported undefined, never summed directly. The primary dipole's field is exact either way.
// It takes arrays and gives arrays; it reads no stored object.
#include <array>
#include <cstdint>
#include <vector>

#include "nxr/exterior_calculus/lattice_conduction.h"
#include "nxr/exterior_calculus/volume_conduction.h"

namespace nxr::geometry::volume_conduction {

class MagneticField {
 public:
  /** the elements of `current` ([m x 3], A/m^2, one a tetrahedron) on the mesh; `permeability` mu_0 (T.m/A). std::invalid_argument for sizes that disagree */
  MagneticField(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& current, double permeability);
  /** the primary dipole's own element (`moment` A.m at `position` mm), added to the field */
  void addDipole(const Triple& position, const Triple& moment);
  /** the subtraction's unbounded currents through the interfaces (needs the dipole): `conductivity` one value a tetrahedron (S/m), `quadrature` the Gauss points an axis on
   *  a face. std::invalid_argument when no tetrahedron holds the dipole's position, or no dipole was added */
  void addUnboundedCurrents(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& conductivity, int quadrature);
  /** sum directly (the default, with exactWithin 0: every tetrahedron a point element) */
  void useDirect(double exactWithin);
  /** sum on a lattice, once: it covers the elements' box, the dipole and `also` (mm [P x 3], the points the field will be read at), with `padding` mm more each side */
  void useGrid(double spacing, double padding, const std::vector<double>& also, double exactCells = 0);
  /** B (T, [P x 3]) at `points` (mm, [P x 3]). With the grid, a point outside it is not summed: `defined` (when given) is 0 there and its B 0; without `defined` such a
   *  point throws std::invalid_argument */
  std::vector<double> at(const std::vector<double>& points, std::vector<std::uint8_t>* defined = nullptr) const;

 private:
  CurrentElements elements_;
  double permeability_ = 0;
  double exactWithin_ = 0;
  bool dipole_ = false;
  Triple position_{}, moment_{};
  bool grid_ = false;
  double gridExactCells_ = 0;
  lattice_conduction::Lattice lattice_;
  std::vector<double> flux_;       // B through the lattice's faces, Wb
  Triple low_{}, high_{};          // where the grid is read
};

/** the component of each vector ([P x 3]) along its direction ([P x 3], any length): v . d / |d|. std::invalid_argument for a direction of length 0 or sizes that disagree */
std::vector<double> componentAlongDirections(const std::vector<double>& vectors, const std::vector<double>& directions);

}  // namespace nxr::geometry::volume_conduction
