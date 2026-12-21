#pragma once
// nxr::geometry::volume_field_lines: THE LINES OF A VECTOR FIELD ON A TETRAHEDRAL VOLUME (operations library L-DR04, streamline of a field, on the tetrahedral complex of
// L-M43), and the seeds that start them. PURE MATHS: arrays in, arrays out; the lattice's lines are lattice_conduction.h's `streamlines`.
//
// THE FIELD is a reader: points (mm, [P x 3]) -> vectors [P x 3] and a flag a point (1 where the field is defined there). Two come with the file:
//   CellVectorField  a vector a tetrahedron (the current -sigma grad phi of volume_conduction, A/m^2, which is the Whitney interpolation of the conduction's 1-form on the
//                    edges in 3-D: the potential's gradient is constant in a tetrahedron, L-R03), read at the tetrahedron holding a point (Locator, a uniform grid of boxes);
//                    `vertex` makes it continuous: the volume-weighted mean of the vectors of the tetrahedra around each vertex, linear in the tetrahedron.
//                    `recovered` is second order: at each vertex the vector fitted by least squares as a linear function of position to the vectors of the
//                    tetrahedra round it at their centroids (superconvergent patch recovery, Zienkiewicz and Zhu 1992; the patch grown by one ring where it is
//                    too small or flat; the vertex mean where even that fails), linear in the tetrahedron. Optional `regions` (a value a tetrahedron, e.g. the
//                    conductivity): the tetrahedra of one value form a region, and a vertex on an interface takes one value a side (vertex and recovered).
//   the magnetic field, B(r) = fieldOfElements(...) (volume_conduction.h), is a reader written by its caller (the dipole's own element and the subtraction's interface
//   currents are added there): defined everywhere.
// THE TRACE follows the unit tangent u = v / |v| by the classical fourth-order Runge-Kutta rule with steps of `step` mm along the line (arc length), both ways from a seed,
// the two halves joined at the seed. A way ends: where the field is not defined or is 0 at the step's start (it left the mesh, or the conductor), at `maxLength` mm of
// arc, or, forward only, when it comes back within one step of its seed after at least three steps (the line is CLOSED: the forward way is the whole loop, which
// ends on the seed, and no backward way is traced). A stage of a step that falls outside the field reuses the first stage's tangent, so a line ends within one step of the
// boundary. All lines advance together: each of the four stages of a step is ONE batched read of the field over every line still running (no loop of one point at a time).
// COST: lines x steps x 4 field reads, each O(1) in the cell field (a box search and a barycentric solve) and O(E) in the magnetic field (E current elements); `maxLength / step`
// steps at most, the active lines only. Memory: a few arrays of lines x 3 doubles, and the points of the lines.
#include <array>
#include <cstdint>
#include <functional>
#include <vector>

#include "nxr/exterior_calculus/volume_conduction.h"

namespace nxr::geometry::volume_field_lines {

/** a field's reader: `vectors` [P x 3] and `defined` [P] (1 where the field is defined) are resized and filled */
using Reader = std::function<void(const std::vector<double>& points, std::vector<double>& vectors, std::vector<std::uint8_t>& defined)>;

enum class Interpolation { cell, vertex, recovered };
Interpolation interpolationOf(const std::string& name);   // std::invalid_argument for another than "cell", "vertex" and "recovered"
const char* interpolationName(Interpolation interpolation);

/** a vector a tetrahedron, read in the tetrahedron holding a point; defined where a tetrahedron holds the point (to 1e-9 mm) and the vector there is not 0. The mesh arrays
 *  must outlive it. */
class CellVectorField {
 public:
  CellVectorField(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, std::vector<double> vectors, Interpolation interpolation,
                  const std::vector<double>& regions = {});
  void read(const std::vector<double>& points, std::vector<double>& vectors, std::vector<std::uint8_t>& defined) const;
  Reader reader() const { return [this](const std::vector<double>& p, std::vector<double>& v, std::vector<std::uint8_t>& d) { read(p, v, d); }; }

 private:
  const std::vector<std::int32_t>& tetrahedra_;
  Interpolation interpolation_;
  std::vector<double> cell_;     // [m x 3]
  std::vector<double> vertex_;          // [slots x 3], a value a vertex and region (vertex and recovered)
  std::vector<std::int32_t> corner_;    // [m x 4] the slot each corner of a tetrahedron reads (-1: none)
  volume_conduction::Locator locator_;
};

struct TraceOptions {
  double step = 1;          // mm of arc a step
  double maxLength = 100;   // mm of arc a way from the seed
  bool closing = true;      // forward ways that return to their seed end there, the line closed
  double stopFraction = 0;  // a way ends where |field| falls to this fraction of its seed's or below (0: only where the field is 0 or undefined)
};
struct Lines {
  std::vector<double> positions;       // [N x 3] mm: each line's points in turn, the backward way's farthest point first, the seed, the forward way's (a closed line ends on its seed)
  std::vector<std::int32_t> line;      // [N] the seed each point belongs to
  std::vector<double> magnitude;       // [N] |field| at the point
  std::vector<double> length;          // [S] mm of polyline a line
  std::vector<std::uint8_t> closed;    // [S] 1 where the forward way returned to the seed
  std::vector<std::uint8_t> undefinedEnds;   // [S] how many of the line's two ends (0 to 2) stopped where the reader said the field is undefined (outside the mesh, the conductor or the lattice), not where it is 0
};
/** the lines through `seeds` (mm, [S x 3]); std::invalid_argument for a step or length not above 0, or seeds not [S x 3] */
Lines trace(const Reader& field, const std::vector<double>& seeds, const TraceOptions& options);

struct Seeds {
  std::vector<double> positions;   // [S x 3] mm
  std::vector<double> weight;      // [S] the outflow through the sphere there (the field's component along the outward normal), or 0 on circles
};
/** THE SEEDS ROUND A SOURCE: points of a sphere of `radius` mm round `centre`, chosen so that each carries the same outflow of the field. `candidates` points of equal area
 *  (the Fibonacci spiral) are read; those where the field leaves the sphere (its component along the outward normal above 0) have that component as a weight; `count` seeds
 *  are taken at the evenly spaced quantiles of the cumulative weight (a candidate carrying several quantiles gives one seed). std::invalid_argument when no candidate has
 *  an outflow (the sphere lies outside the field or the field does not leave it). */
Seeds sphereSeeds(const Reader& field, const std::array<double, 3>& centre, double radius, std::int64_t count, std::int64_t candidates);
/** THE SEEDS ROUND AN AXIS: for each height (mm along `axis` from `centre`) and radius (mm from the axis) `around` points evenly round the circle, the first towards the
 *  direction of `axis` crossed with the axis's least component's unit vector. std::invalid_argument for an axis of length 0 or an empty list or `around` below 1 */
Seeds circleSeeds(const std::array<double, 3>& centre, const std::array<double, 3>& axis, const std::vector<double>& radii, const std::vector<double>& heights, std::int64_t around);

}  // namespace nxr::geometry::volume_field_lines
