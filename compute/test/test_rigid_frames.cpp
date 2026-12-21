// rigid transforms and landmark frames (geometry/rigid_frames.h): a quarter turn with a shift, its inverse, a rigid fit that recovers a known rotation and
// shift from matched points (Horn), the two landmark frames on landmarks whose frames are known by hand, refusals.
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "nxr/geometry/rigid_frames.h"

namespace {
int failures = 0;
#define EXPECT(c) do { if (!(c)) { std::printf("FAIL %s (%s:%d)\n", #c, __FILE__, __LINE__); ++failures; } } while (0)
template <class F> bool refused(F f) { try { f(); } catch (const std::invalid_argument&) { return true; } return false; }
bool near(double a, double b, double tol = 1e-12) { return std::fabs(a - b) < tol; }
using nxr::geometry::rigid::Matrix4;
using nxr::geometry::rigid::Point;
}  // namespace

int main() {
  namespace rg = nxr::geometry::rigid;
  // a quarter turn about z (x -> y, y -> -x) then the shift (1, 2, 3)
  const Matrix4 turn = {0, -1, 0, 1,  1, 0, 0, 2,  0, 0, 1, 3,  0, 0, 0, 1};
  const Point p = rg::apply(turn, {1, 0, 0});
  EXPECT(near(p[0], 1) && near(p[1], 3) && near(p[2], 3));
  const Point d = rg::rotate(turn, {1, 0, 0});   // a direction: no shift
  EXPECT(near(d[0], 0) && near(d[1], 1) && near(d[2], 0));
  const Matrix4 identity = rg::multiply(rg::invert(turn), turn);
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) EXPECT(near(identity[static_cast<std::size_t>(r * 4 + c)], r == c ? 1.0 : 0.0, 1e-14));
  EXPECT(refused([&] { rg::invert(Matrix4{}); }));

  // a rigid fit recovers the rotation and the shift that took the points there
  const std::vector<Point> from = {{0, 0, 0}, {1, 0, 0}, {0, 2, 0}, {0, 0, 3}, {1, 1, 1}};
  std::vector<Point> to;
  for (const Point& q : from) to.push_back(rg::apply(turn, q));
  const Matrix4 fit = rg::fit_rigid(from, to);
  for (std::size_t i = 0; i < 16; ++i) EXPECT(near(fit[i], turn[i], 1e-9));
  EXPECT(refused([&] { rg::fit_rigid({{0, 0, 0}, {1, 0, 0}}, {{0, 0, 0}, {1, 0, 0}}); }));
  EXPECT(refused([&] { rg::fit_rigid(from, {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}); }));

  // landmarks on the axes: nasion (0, 10, 0), ears (-5, 0, 0) and (5, 0, 0)
  const Point nas = {0, 10, 0}, lpa = {-5, 0, 0}, rpa = {5, 0, 0};
  // Neuromag's head frame: x to the right ear, y to the nasion, z up: the identity here
  const Matrix4 neuromag = rg::neuromag_head_from_landmarks(nas, lpa, rpa);
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) EXPECT(near(neuromag[static_cast<std::size_t>(r * 4 + c)], r == c ? 1.0 : 0.0));
  // Brainstorm's SCS: x to the nasion, y to the left ear, z up: the nasion lies at (10, 0, 0) and the left ear at (0, 5, 0)
  const Matrix4 scs = rg::scs_from_landmarks(nas, lpa, rpa);
  const Point n = rg::apply(scs, nas), l = rg::apply(scs, lpa);
  EXPECT(near(n[0], 10) && near(n[1], 0) && near(n[2], 0));
  EXPECT(near(l[0], 0) && near(l[1], 5) && near(l[2], 0));
  // a shifted head has the same frame: the landmarks all move by (3, -4, 7) and the nasion is still at (10, 0, 0)
  const Point s = {3, -4, 7};
  const auto moved = [&](Point a) { return Point{a[0] + s[0], a[1] + s[1], a[2] + s[2]}; };
  const Point n2 = rg::apply(rg::scs_from_landmarks(moved(nas), moved(lpa), moved(rpa)), moved(nas));
  EXPECT(near(n2[0], 10) && near(n2[1], 0) && near(n2[2], 0));
  EXPECT(refused([&] { rg::scs_from_landmarks(nas, nas, nas); }));
  EXPECT(refused([&] { rg::neuromag_head_from_landmarks(lpa, lpa, lpa); }));

  // spherical angles in degrees: the poles, the equator at azimuth 0 and 90, and a point at polar 60 and azimuth 30 of radius 2
  const Point pole = rg::spherical_to_cartesian(3, 0, 123), x_axis = rg::spherical_to_cartesian(1, 90, 0), y_axis = rg::spherical_to_cartesian(1, 90, 90);
  EXPECT(near(pole[0], 0) && near(pole[1], 0) && near(pole[2], 3));
  EXPECT(near(x_axis[0], 1) && near(x_axis[1], 0) && near(x_axis[2], 0));
  EXPECT(near(y_axis[0], 0) && near(y_axis[1], 1) && near(y_axis[2], 0));
  const Point q = rg::spherical_to_cartesian(2, 60, 30);   // 2 sin 60 cos 30 = 1.5, 2 sin 60 sin 30 = sqrt(3) / 2, 2 cos 60 = 1
  EXPECT(near(q[0], 1.5) && near(q[1], std::sqrt(3.0) / 2) && near(q[2], 1));

  if (failures == 0) std::printf("OK test_rigid_frames\n");
  return failures == 0 ? 0 : 1;
}
