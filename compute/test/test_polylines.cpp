// equal_arc_points (geometry/polylines.h): a bent polyline of length 3 read at 4 points lands on its arc-length marks; a single point and a polyline of one
// repeated point are left out; refusals.
#include <iostream>
#include <stdexcept>
#include <vector>

#include "nxr/geometry/polylines.h"

static int failures = 0;
#define EXPECT(cond, msg) do { if (cond) std::cout << "  [PASS] " << msg << "\n"; else { std::cout << "  [FAIL] " << msg << "\n"; ++failures; } } while (0)

int main() {
  // polyline 0: one point; polyline 1: (0,0,0) (1,0,0) (1,2,0), length 3; polyline 2: one point twice
  const std::vector<float> points = {5, 5, 5,   0, 0, 0, 1, 0, 0, 1, 2, 0,   7, 7, 7, 7, 7, 7};
  const std::vector<std::int64_t> offsets = {0, 1, 4, 6};
  std::vector<std::int64_t> kept;
  const std::vector<float> read = nxr::geometry::equal_arc_points(points, offsets, 4, &kept);
  EXPECT((kept == std::vector<std::int64_t>{1}), "only the polyline with a length is kept");
  EXPECT((read == std::vector<float>{0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 2, 0}), "read at arc lengths 0, 1, 2, 3: (0,0,0) (1,0,0) (1,1,0) (1,2,0)");
  auto refused = [](auto f) { try { f(); } catch (const std::invalid_argument&) { return true; } return false; };
  EXPECT(refused([&] { nxr::geometry::equal_arc_points(points, offsets, 1); }) && refused([&] { nxr::geometry::equal_arc_points(points, {0, 9}, 4); }),
         "refused: fewer than 2 points, offsets past the points");
  if (failures) { std::cout << failures << " FAILED\n"; return 1; }
  std::cout << "test_polylines: ok\n";
  return 0;
}
