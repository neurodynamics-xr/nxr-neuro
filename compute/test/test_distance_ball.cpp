// A distance selection resolved by the space's kind (grids/distance_ball.h). Synthetic: a lattice in closed form, points, a flat surface against the heat solver
// called directly, a product against the composed formula, the refusals.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "nxr/geometry/heat_distance.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/grids/distance_ball.h"

namespace sl = nxr::selection;
namespace hd = nxr::geometry::heat_distance;

static int failures = 0;
#define EXPECT(cond, msg) do { if (cond) std::cout << "  [PASS] " << msg << "\n"; else { std::cout << "  [FAIL] " << msg << "\n"; ++failures; } } while (0)

static bool refused(const std::vector<sl::DistanceSpace>& spaces, std::int64_t centre, double radius, const sl::HeatDistanceOptions& o) {
  try { sl::resolve_distance(spaces, centre, radius, o); } catch (const std::invalid_argument&) { return true; }
  return false;
}

int main() {
  const sl::HeatDistanceOptions none;
  // a lattice 5 x 4 with spacings 1 and 2: the elements within 2.5 of the point (2, 1), element 2 + 5 * 1 = 7
  sl::DistanceSpace lattice;
  lattice.kind = sl::DistanceSpace::Kind::lattice;
  lattice.count = 20;
  lattice.axis_counts = {5, 4};
  lattice.axis_spacing = {1.0, 2.0};
  const auto ball = sl::resolve_distance({lattice}, 7, 2.5, none);
  std::vector<std::int64_t> brute;
  for (int e = 0; e < 20; ++e) {
    const double dx = (e % 5 - 2) * 1.0, dy = (e / 5 - 1) * 2.0;
    if (std::hypot(dx, dy) <= 2.5) brute.push_back(e);
  }
  EXPECT(ball == brute && ball.size() == 11, "lattice: the closed-form Euclidean ball");
  // points: the centre alone
  sl::DistanceSpace points;
  points.kind = sl::DistanceSpace::Kind::points;
  points.count = 6;
  EXPECT(sl::resolve_distance({points}, 3, 100.0, none) == std::vector<std::int64_t>{3}, "points: no metric, the centre alone");
  // a surface: the flat 9 x 9 patch of unit squares, the heat method as the solver gives it
  const int side = 9;
  sl::DistanceSpace patch;
  patch.kind = sl::DistanceSpace::Kind::surface;
  patch.count = side * side;
  for (int y = 0; y < side; ++y)
    for (int x = 0; x < side; ++x) { patch.positions.push_back(x); patch.positions.push_back(y); patch.positions.push_back(0); }
  for (int y = 0; y + 1 < side; ++y)
    for (int x = 0; x + 1 < side; ++x) {
      const int a = x + side * y, b = a + 1, c = a + side, d = c + 1;
      for (int v : {a, b, d, a, d, c}) patch.cells.push_back(v);
    }
  sl::HeatDistanceOptions heat;
  heat.time_coefficient = 1.0;
  heat.boundary = "average";
  heat.mass = "lumped";
  const int centre = 4 + side * 4;
  const auto arrays = nxr::geometry::surfaceArrays(patch.positions.data(), side * side, patch.cells.data(), static_cast<int>(patch.cells.size() / 3));
  const Eigen::VectorXd direct = hd::Solver(hd::fromSurface(arrays, false), 1.0, hd::Boundary::average, hd::Mass::lumped).distances({{centre}}).col(0);
  const Eigen::VectorXd through = sl::distance_from(patch, centre, heat);
  EXPECT((direct - through).cwiseAbs().maxCoeff() == 0, "surface: the distances are the heat solver's, exactly");
  EXPECT(through[centre + 3] > 2.7 && through[centre + 3] < 3.3 && through[centre] == 0, "surface: three squares away is about 3 (the heat method's error is a few percent)");
  const auto disc = sl::resolve_distance({patch}, centre, 1.5, heat);
  bool every = !disc.empty();
  for (std::int64_t e : disc) every = every && through[e] <= 1.5;
  EXPECT(every && std::binary_search(disc.begin(), disc.end(), centre), "surface: the ball holds the centre and only elements within the radius");
  // a product of the lattice and a line, the line placed by a scale: d^2 = d_lattice^2 + (scale d_line)^2, the first factor fastest
  sl::DistanceSpace line;
  line.kind = sl::DistanceSpace::Kind::lattice;
  line.count = 7;
  line.axis_counts = {7};
  line.axis_spacing = {0.5};
  line.scale = 4.0;
  const std::int64_t product_centre = 7 + 20 * 3;
  const auto product_ball = sl::resolve_distance({lattice, line}, product_centre, 3.0, none);
  std::vector<std::int64_t> product_brute;
  for (int t = 0; t < 7; ++t)
    for (int e = 0; e < 20; ++e) {
      const double dx = (e % 5 - 2) * 1.0, dy = (e / 5 - 1) * 2.0, dt = (t - 3) * 0.5 * 4.0;
      if (std::sqrt(dx * dx + dy * dy + dt * dt) <= 3.0 * (1 + 1e-12)) product_brute.push_back(e + 20 * t);
    }
  EXPECT(product_ball == product_brute && !product_ball.empty(), "product: the composed formula, first factor fastest");
  // refusals
  EXPECT(refused({patch}, centre, 1.0, none), "a surface without the stated heat options is refused");
  EXPECT(refused({lattice}, 20, 1.0, none), "a centre outside is refused");
  sl::HeatDistanceOptions stray = heat;
  stray.tolerance = 1e-8;
  EXPECT(refused({patch}, centre, 1.0, stray), "a tolerance without solve = iterative is refused");
  sl::DistanceSpace tetrahedra = patch;
  tetrahedra.kind = sl::DistanceSpace::Kind::tetrahedra;
  EXPECT(refused({tetrahedra}, centre, 1.0, heat), "tetrahedra without the metric is refused");
  if (failures) { std::cout << failures << " FAILED\n"; return 1; }
  std::cout << "test_distance_ball: ok\n";
  return 0;
}
