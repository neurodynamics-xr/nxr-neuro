// stated_extent_points (grids/resolved.h) on a line of 100 points 0.01 apart from 0.5: a span's bounds as points, rounded outward, the point nearest the centre
// always held, a corner within 1e-9 points of a point on it, not clipped.
#include <iostream>
#include <utility>

#include "nxr/grids/resolved.h"

static int failures = 0;
#define EXPECT(cond, msg) do { if (cond) std::cout << "  [PASS] " << msg << "\n"; else { std::cout << "  [FAIL] " << msg << "\n"; ++failures; } } while (0)
using nxr::selection::stated_extent_points;
using Points = std::pair<std::int64_t, std::int64_t>;

int main() {
  nxr::selection::Line line;
  line.count = 100;
  line.origin = 0.5;
  line.spacing = 0.01;
  EXPECT((stated_extent_points(0.52, 0.55, line) == Points{2, 5}), "[0.52, 0.55) on points: points 2 to 4");
  EXPECT((stated_extent_points(0.523, 0.547, line) == Points{2, 5}), "[0.523, 0.547) rounds outward: points 2 to 4");
  EXPECT((stated_extent_points(0.5231, 0.5231, line) == Points{2, 3}), "an instant: the point nearest it");
  EXPECT((stated_extent_points(0.52 + 1e-12, 0.55 - 1e-12, line) == Points{2, 5}), "a corner within 1e-9 points of a point is on it");
  EXPECT((stated_extent_points(0.40, 0.52, line) == Points{-10, 2}), "not clipped: before the line's first point");
  if (failures) { std::cout << failures << " FAILED\n"; return 1; }
  std::cout << "test_stated_extent_points: ok\n";
  return 0;
}
