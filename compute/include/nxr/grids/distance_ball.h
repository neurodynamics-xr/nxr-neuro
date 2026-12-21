#pragma once
// nxr::selection — A DISTANCE SELECTION RESOLVED ON ANY SPACE (L-S05, the distance ball; the distances are L-ME13 or closed form). The Selection system's own
// resolution of `distance`: the elements within a radius of a centre, found by the space's own metric, chosen from the space's KIND (stated by the caller from its
// attributes) and handed its arrays. PURE MATHS: arrays and numbers in, element numbers out.
//   lattice      closed form: the Euclidean distance between lattice points (a line, a regular volume), the first axis fastest
//   surface      the heat method (geometry::heat_distance) on the surface's intrinsic Delaunay triangulation
//   tetrahedra   the heat method on its volume complex, with the metric stated
//   points       no metric: the centre alone
//   product      no solve on the product: d^2 = sum s_i^2 d_i^2 over the factors (within_product_distance), s_i each factor's scale into the radius's unit
// The options a heat solve needs are stated (time coefficient, boundary, mass; metric on tetrahedra), none defaulted; `solve` is the one with a default (factor).
// The ChartKit overload of resolve_distance (selection.h) is the surface's disc for the chart's own solver; this is the general one.
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>

namespace nxr::selection {

/** one space a distance is measured on, from its attributes and arrays */
struct DistanceSpace {
  enum class Kind { lattice, points, surface, tetrahedra };
  Kind kind = Kind::points;
  std::int64_t count = 0;                   // its elements (vertices)
  std::vector<std::int64_t> axis_counts;    // lattice: the points along each axis, the first fastest
  std::vector<double> axis_spacing;         // lattice: the spacing of each axis
  std::vector<double> positions;            // surface, tetrahedra: [count x 3]
  std::vector<std::int32_t> cells;          // surface: triangles [m x 3]; tetrahedra: [m x 4]
  double scale = 1;                         // in a product: the factor's distance unit in the radius's unit (> 0)
};

/** the heat method's options as stated (text and numbers; none is defaulted but `solve`): std::invalid_argument naming the missing one */
struct HeatDistanceOptions {
  std::optional<double> time_coefficient;   // t = c h^2
  std::optional<std::string> boundary;      // neumann, dirichlet or average
  std::optional<std::string> mass;          // lumped or consistent
  std::optional<std::string> metric;        // circumcentric or whitney (tetrahedra only)
  std::optional<std::string> solve;         // factor (default) or iterative
  std::optional<double> tolerance;          // the iterative solve's relative residual
  std::optional<std::int64_t> max_iterations;
};

/** the distance of every element of `space` from its element `centre`, in the space's own unit (+inf where it does not reach) */
Eigen::VectorXd distance_from(const DistanceSpace& space, std::int64_t centre, const HeatDistanceOptions& options);

/** the elements (ascending) of the product of `spaces` (a single one is the space alone, its scale applied) within `radius` of the centre, which is a code of the
 *  product (the first space fastest). std::invalid_argument for a centre outside, a radius below 0, or an option missing. */
std::vector<std::int64_t> resolve_distance(const std::vector<DistanceSpace>& spaces, std::int64_t centre, double radius, const HeatDistanceOptions& options);

}  // namespace nxr::selection
