// nxr::geometry::transformPoints: a rotation and a translation on known points, the [3 x 4] and [4 x 4] forms agree, and the refusals; rotateValues and requireRotation.
#include "nxr/geometry/point_transform.h"

#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <vector>

static int fails = 0;
#define EXPECT(c, m) do { if (!(c)) { ++fails; std::cout << "  [FAIL] " << m << "\n"; } } while (0)
static bool refuses(const std::function<void()>& f) { try { f(); } catch (const std::invalid_argument&) { return true; } return false; }

int main() {
  using nxr::geometry::transformPoints;
  using nxr::geometry::rotateValues;
  using nxr::geometry::requireRotation;
  // a quarter turn about z (x -> y, y -> -x) and the translation (1, 2, 3)
  const std::vector<double> affine3 = {0, -1, 0, 1, 1, 0, 0, 2, 0, 0, 1, 3};
  const std::vector<double> points = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  const auto moved = transformPoints(points, affine3, 3);
  const std::vector<double> want = {1, 3, 3, 0, 2, 3, 1, 2, 4};
  bool same = moved.size() == want.size();
  for (std::size_t i = 0; same && i < want.size(); ++i) same = std::abs(moved[i] - want[i]) < 1e-14;
  EXPECT(same, "a quarter turn about z and a translation move the unit points to the known ones");
  std::vector<double> affine4 = affine3;
  affine4.insert(affine4.end(), {0, 0, 0, 1});
  EXPECT(transformPoints(points, affine4, 4) == moved, "the [4 x 4] form gives the same points as the [3 x 4]");
  EXPECT(transformPoints({}, affine3, 3).empty(), "no point, no point");
  EXPECT(refuses([&] { transformPoints({1, 2}, affine3, 3); }), "points that are not [n x 3] are refused");
  EXPECT(refuses([&] { transformPoints(points, {1, 0, 0, 0, 0, 1, 0, 0}, 2); }), "an affine of two rows is refused");
  std::vector<double> projective = affine4;
  projective[15] = 2;
  EXPECT(refuses([&] { transformPoints(points, projective, 4); }), "a [4 x 4] that is not affine is refused");
  // rotateValues and requireRotation: a quarter turn about z
  const std::array<double, 9> quarter = {0, -1, 0, 1, 0, 0, 0, 0, 1};
  std::vector<double> vector3 = {1, 0, 0, 0, 0, 2};
  rotateValues(vector3, "vector3", 3, quarter);
  EXPECT((vector3 == std::vector<double>{0, 1, 0, 0, 0, 2}), "vector3: (1, 0, 0) to (0, 1, 0), (0, 0, 2) kept");
  std::vector<double> complex3 = {1, 2, 0, 0, 0, 0};
  rotateValues(complex3, "vector3", 6, quarter);
  EXPECT((complex3 == std::vector<double>{0, 0, 1, 2, 0, 0}), "complex vector3: (1 + 2i, 0, 0) to (0, 1 + 2i, 0)");
  std::vector<double> hermitian(18, 0.0);
  hermitian[0] = 1;                                                     // e_x e_x^T
  rotateValues(hermitian, "hermitian3", 18, quarter);
  std::vector<double> turned(18, 0.0);
  turned[8] = 1;                                                        // e_y e_y^T: entry (1, 1), real part
  EXPECT(hermitian == turned, "hermitian3: R T R^T turns e_x e_x^T into e_y e_y^T");
  EXPECT(refuses([&] { rotateValues(vector3, "matrix3", 4, quarter); }) && refuses([&] { rotateValues(vector3, "vector3", 4, quarter); }), "another layout, or no whole cells, refused");
  requireRotation(quarter);
  EXPECT(refuses([] { requireRotation({1, 0, 0, 0, 1, 0, 0, 0, -1}); }) && refuses([] { requireRotation({2, 0, 0, 0, 1, 0, 0, 0, 1}); }), "a reflection and a scaling are not rotations");
  std::cout << (fails ? "FAILED " : "OK ") << fails << "\n";
  return fails ? 1 : 0;
}
