// A distance selection resolved on any space (nxr/grids/distance_ball.h).
#include "nxr/grids/distance_ball.h"

#include <cmath>
#include <limits>
#include <stdexcept>

#include "nxr/exterior_calculus/volume_complex.h"
#include "nxr/exterior_calculus/volume_heat_distance.h"
#include "nxr/geometry/heat_distance.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/grids/product_distance.h"

namespace nxr::selection {

namespace hd = geometry::heat_distance;

namespace {

[[noreturn]] void refuse(const std::string& why) { throw std::invalid_argument("a distance selection: " + why); }

hd::SolveOptions solve_options(const HeatDistanceOptions& options) {
  hd::SolveOptions o;
  if (!options.solve) {
    if (options.tolerance || options.max_iterations) refuse("`tolerance` and `max_iterations` belong to `solve` = iterative");
    return o;
  }
  o.method = hd::solveMethodOf(*options.solve);
  if (o.method == hd::SolveOptions::Method::iterative) {
    if (!options.tolerance) refuse("the iterative solve's `tolerance` (the relative residual) is stated");
    if (!options.max_iterations) refuse("the iterative solve's `max_iterations` is stated");
    o.tolerance = *options.tolerance;
    o.maxIterations = static_cast<int>(*options.max_iterations);
  } else if (options.tolerance || options.max_iterations) {
    refuse("`tolerance` and `max_iterations` belong to `solve` = iterative");
  }
  return o;
}

Eigen::VectorXd one_source(const hd::Solver& solver, std::int64_t centre) {
  try { return solver.distances({{static_cast<std::int32_t>(centre)}}).col(0); }
  catch (const std::runtime_error& e) { refuse(e.what()); }
}

hd::Solver heat_solver(hd::HeatComplex complex, const HeatDistanceOptions& options) {
  if (!options.time_coefficient) refuse("the heat method's `time_coefficient` (t = c h^2, h the mean edge length) is stated");
  if (!options.boundary) refuse("the heat method's `boundary` (neumann, dirichlet or average) is stated");
  if (!options.mass) refuse("the heat method's `mass` (lumped or consistent) is stated");
  return hd::Solver(std::move(complex), *options.time_coefficient, hd::boundaryOf(*options.boundary), hd::massOf(*options.mass), solve_options(options));
}

}  // namespace

Eigen::VectorXd distance_from(const DistanceSpace& space, std::int64_t centre, const HeatDistanceOptions& options) {
  const std::int64_t n = space.count;
  if (centre < 0 || centre >= n) refuse("the centre " + std::to_string(centre) + " is not one of the " + std::to_string(n) + " elements");
  switch (space.kind) {
    case DistanceSpace::Kind::lattice: {
      if (space.axis_counts.size() != space.axis_spacing.size()) refuse("a lattice states a spacing for every axis");
      Eigen::VectorXd d = Eigen::VectorXd::Zero(n);
      std::vector<std::int64_t> stride;
      std::int64_t s = 1;
      for (const std::int64_t c : space.axis_counts) { stride.push_back(s); s *= c; }
      if (s != n) refuse("the axes count " + std::to_string(s) + " points, not " + std::to_string(n));
      for (std::int64_t e = 0; e < n; ++e) {
        double q = 0;
        for (std::size_t a = 0; a < space.axis_counts.size(); ++a) {
          const double step = static_cast<double>((e / stride[a]) % space.axis_counts[a] - (centre / stride[a]) % space.axis_counts[a]) * space.axis_spacing[a];
          q += step * step;
        }
        d[e] = std::sqrt(q);
      }
      return d;
    }
    case DistanceSpace::Kind::points: {   // no metric: the centre alone
      Eigen::VectorXd d = Eigen::VectorXd::Constant(n, std::numeric_limits<double>::infinity());
      d[centre] = 0;
      return d;
    }
    case DistanceSpace::Kind::surface: {   // the heat method on the operator mesh (the intrinsic Delaunay triangulation)
      if (space.positions.size() != static_cast<std::size_t>(3 * n) || space.cells.empty() || space.cells.size() % 3) refuse("a surface holds positions [n x 3] and triangles [m x 3]");
      const auto arrays = geometry::surfaceArrays(space.positions.data(), static_cast<int>(n), space.cells.data(), static_cast<int>(space.cells.size() / 3));
      return one_source(heat_solver(hd::fromSurface(arrays, false), options), centre);
    }
    case DistanceSpace::Kind::tetrahedra: {   // the heat method on its volume complex, with the metric named
      if (!options.metric) refuse("on a tetrahedral mesh the heat method's `metric` (circumcentric or whitney) is stated");
      if (space.positions.size() != static_cast<std::size_t>(3 * n) || space.cells.empty() || space.cells.size() % 4) refuse("a tetrahedral mesh holds positions [n x 3] and tetrahedra [m x 4]");
      geometry::volume::Positions placed(static_cast<Eigen::Index>(n), 3);
      for (std::size_t k = 0; k < space.positions.size(); ++k) placed(static_cast<Eigen::Index>(k / 3), static_cast<Eigen::Index>(k % 3)) = space.positions[k];
      const auto complex = geometry::volume::tetrahedralComplex(placed, space.cells);
      return one_source(heat_solver(hd::fromVolume(complex, hd::metricOf(*options.metric)), options), centre);
    }
  }
  refuse("an unknown kind of space");
}

std::vector<std::int64_t> resolve_distance(const std::vector<DistanceSpace>& spaces, std::int64_t centre, double radius, const HeatDistanceOptions& options) {
  if (spaces.empty()) refuse("no space");
  std::int64_t total = 1;
  for (const auto& s : spaces) total *= s.count;
  if (centre < 0 || centre >= total) refuse("the centre " + std::to_string(centre) + " is not one of the " + std::to_string(total) + " elements");
  std::vector<Eigen::VectorXd> distances;
  std::vector<double> scales;
  std::int64_t rest = centre;
  for (const auto& s : spaces) {
    distances.push_back(distance_from(s, rest % s.count, options));   // the first space fastest
    rest /= s.count;
    scales.push_back(s.scale);
  }
  return within_product_distance(distances, scales, radius);
}

}  // namespace nxr::selection
