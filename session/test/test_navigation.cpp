// Navigation on synthetic manifolds (nxr/session/navigation.h, nxr::geometry::query::traceGeodesic): an icosphere (the ring's order, stepping and turning,
// the geodesic carry round a loop turning by the curvature it encloses, a traced geodesic on a great circle, a field followed round its axis), a flat sheet
// (the screen preset; edge-on undefined; a boundary), a ring graph manifold (its neighbours, steepest edge, shortest path), a grid level's step.
#include <cmath>
#include <cstdio>
#include <map>
#include <set>

#include "nxr/geometry/geodesics.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/session/navigation.h"

using namespace nxr::session;
using Eigen::Vector3d;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {
struct Mesh { std::vector<double> p; std::vector<std::int32_t> f; };
Mesh icosphere(int subdivisions, double radius = 0.1) {
  const double t = (1.0 + std::sqrt(5.0)) / 2.0;
  Mesh m;
  const double raw[] = {-1, t, 0, 1, t, 0, -1, -t, 0, 1, -t, 0, 0, -1, t, 0, 1, t, 0, -1, -t, 0, 1, -t, t, 0, -1, t, 0, 1, -t, 0, -1, -t, 0, 1};
  for (int i = 0; i < 36; i += 3) { const double l = std::sqrt(raw[i] * raw[i] + raw[i + 1] * raw[i + 1] + raw[i + 2] * raw[i + 2]); for (int k = 0; k < 3; ++k) m.p.push_back(radius * raw[i + k] / l); }
  m.f = {0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8, 3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1};
  for (int s = 0; s < subdivisions; ++s) {
    std::map<std::pair<int, int>, int> mid;
    auto midpoint = [&](int a, int b) {
      const auto key = std::make_pair(std::min(a, b), std::max(a, b));
      if (auto it = mid.find(key); it != mid.end()) return it->second;
      double x[3], l = 0;
      for (int k = 0; k < 3; ++k) { x[k] = m.p[3 * a + k] + m.p[3 * b + k]; l += x[k] * x[k]; }
      for (int k = 0; k < 3; ++k) m.p.push_back(radius * x[k] / std::sqrt(l));
      return mid[key] = static_cast<int>(m.p.size() / 3) - 1;
    };
    std::vector<std::int32_t> f;
    for (std::size_t i = 0; i < m.f.size(); i += 3) {
      const int a = m.f[i], b = m.f[i + 1], c = m.f[i + 2], ab = midpoint(a, b), bc = midpoint(b, c), ca = midpoint(c, a);
      f.insert(f.end(), {a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca});
    }
    m.f = f;
  }
  return m;
}
// a flat sheet in z = 0, n x n vertices over [-1, 1]^2, faces counter-clockwise seen from +z (a disc topologically)
Mesh sheet(int n) {
  Mesh m;
  for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) m.p.insert(m.p.end(), {-1.0 + 2.0 * i / (n - 1), -1.0 + 2.0 * j / (n - 1), 0.0});
  for (int j = 0; j + 1 < n; ++j) for (int i = 0; i + 1 < n; ++i) {
    const int a = j * n + i, b = a + 1, c = a + n, d = c + 1;
    m.f.insert(m.f.end(), {a, b, d, a, d, c});
  }
  return m;
}
std::int64_t nearest(const Mesh& m, const Vector3d& x) {
  std::int64_t best = 0;
  double d = 1e300;
  for (std::size_t v = 0; v < m.p.size() / 3; ++v) {
    const double e = (Vector3d(m.p[3 * v], m.p[3 * v + 1], m.p[3 * v + 2]) - x).norm();
    if (e < d) { d = e; best = static_cast<std::int64_t>(v); }
  }
  return best;
}
// the solid angle of the spherical triangle (a, b, c) (unit vectors; Van Oosterom and Strackee 1983)
double solid_angle(const Vector3d& a, const Vector3d& b, const Vector3d& c) { return 2 * std::atan2(a.dot(b.cross(c)), 1 + a.dot(b) + b.dot(c) + c.dot(a)); }
}  // namespace

int main() {
  // ---- the icosphere: ring order, stepping, turning ----
  const Mesh ico = icosphere(2);
  const SurfaceNavigation nav(ico.p, ico.f);
  for (std::int64_t v = 0; v < nav.vertices(); ++v) {
    const auto& r = nav.ring(v);
    const auto a = nav.ring_angles(v);
    CHECK((r.size() == 5 || r.size() == 6) && !nav.boundary(v));
    for (std::size_t k = 0; k < r.size(); ++k) CHECK(wrapped(a[(k + 1) % a.size()] - a[k]) > 0.3);   // counter-clockwise about the outward normal
  }
  {
    const std::int64_t v = 17;
    const auto& r = nav.ring(v);
    const auto a = nav.ring_angles(v);
    CHECK(nav.along(v, a[2]) == r[2] && nav.along(v, a[2] + 0.2) == r[2]);
    CHECK(std::abs(next_direction(a, a[2], +1) - wrapped(a[3])) < 1e-12 && std::abs(next_direction(a, a[2], -1) - wrapped(a[1])) < 1e-12);   // left, right
    CHECK(std::abs(next_direction(a, a[2] + 0.1, +1) - wrapped(a[3])) < 1e-12);
    CHECK(std::abs(nav.angle(v, nav.direction(v, 1.25)) - 1.25) < 1e-12 && std::abs(nav.direction(v, 0.3).dot(nav.normal(v))) < 1e-12);
  }
  // ---- the geodesic carry round a loop turns the heading by the curvature it encloses (the solid angle of its normals) ----
  {
    const std::int64_t v = 0;
    const auto& r = nav.ring(v);
    double heading = 0.7;
    for (std::size_t k = 0; k < r.size(); ++k) heading = nav.carried(r[k], r[(k + 1) % r.size()], heading);
    double enclosed = 0;
    for (std::size_t k = 0; k < r.size(); ++k) enclosed += solid_angle(nav.normal(v), nav.normal(r[k]), nav.normal(r[(k + 1) % r.size()]));
    const double turned = wrapped(heading - 0.7);
    std::printf("  holonomy round vertex 0's ring: %.6f rad; the enclosed solid angle %.6f rad\n", turned, enclosed);
    CHECK(enclosed > 0.05 && std::abs(turned - enclosed) < 1e-9);
    CHECK(   // a step and back: no turn
std::abs(wrapped(nav.carried(r[0], v, nav.carried(v, r[0], 0.7)) - 0.7)) < 1e-12);
  }
  // ---- a traced geodesic: from a vertex on the equator heading north, it stays on a great circle ----
  {
    const Mesh fine = icosphere(3);
    const SurfaceNavigation f(fine.p, fine.f);
    const std::int64_t v = nearest(fine, Vector3d(0.1, 0, 0));
    const Vector3d start = f.position(v), north = Vector3d(0, 0, 1) - Vector3d(0, 0, 1).dot(f.normal(v)) * f.normal(v);
    const auto arrays = nxr::geometry::surfaceArrays(fine.p.data(), static_cast<int>(fine.p.size() / 3), fine.f.data(), static_cast<int>(fine.f.size() / 3), nxr::geometry::intrinsicOptions(false));
    const auto path = nxr::geometry::query::traceGeodesic(arrays, static_cast<int>(v), north, 0.1);
    const Vector3d axis = start.cross(north).normalized();
    double off = 0;
    for (Eigen::Index i = 0; i < path.positions.rows(); ++i) off = std::max(off, std::abs(path.positions.row(i).dot(axis)));
    std::printf("  traced geodesic: %ld points, length %.5f, largest distance from the great circle's plane %.5f (radius 0.1)\n", static_cast<long>(path.positions.rows()), path.length, off);
    CHECK(path.positions.rows() > 5 && std::abs(path.length - 0.1) < 1e-9 && off < 0.003 && !path.hitBoundary);
    CHECK(path.positions.bottomRows(1)(0, 2) > 0.07);   // about 1 radian north
  }
  // ---- following a field: a rotation about z goes round its axis and closes; at its pole it vanishes ----
  {
    std::vector<double> spin(ico.p.size());
    for (std::size_t v = 0; v < ico.p.size() / 3; ++v) { const Vector3d x(ico.p[3 * v], ico.p[3 * v + 1], ico.p[3 * v + 2]), w = Vector3d(0, 0, 1).cross(x); for (int c = 0; c < 3; ++c) spin[3 * v + c] = w[c]; }
    const auto round = follow_field(nav, nearest(ico, Vector3d(0.1, 0, 0.02)), spin, 1e-3, 500);
    std::printf("  field followed: %zu vertices, %s\n", round.vertices.size(), round.stopped.c_str());
    CHECK(round.stopped.rfind("returned to vertex", 0) == 0 && round.vertices.size() > 8);
    double turned = 0;
    for (std::size_t k = 0; k + 1 < round.vertices.size(); ++k) {
      const Vector3d a = nav.position(round.vertices[k]), b = nav.position(round.vertices[k + 1]);
      turned += wrapped(std::atan2(b[1], b[0]) - std::atan2(a[1], a[0]));
    }
    CHECK(turned > 5.0);   // counter-clockwise about z, nearly a full turn before it closes
    const auto pole = follow_field(nav, nearest(ico, Vector3d(0, 0, 0.1)), spin, 0.03, 10);
    CHECK(pole.stopped.rfind("the field vanishes", 0) == 0 && pole.vertices.size() == 1);
    CHECK(field_forward(nav, std::make_shared<const std::vector<double>>(spin), 0.03)(nearest(ico, Vector3d(0, 0, 0.1))) == std::nullopt);
  }
  // ---- the anatomical preset: anterior (+x) projected; undefined at the frontal pole ----
  {
    const auto fw = anatomical_forward(nav);
    const std::int64_t side = nearest(ico, Vector3d(0, 0.1, 0)), pole = nearest(ico, Vector3d(0.1, 0, 0));
    CHECK(fw(side) && fw(side)->normalized().x() > 0.95 && !fw(pole));
    const auto c = carry(nav, side, pole, 0.0, fw, "anatomical");
    CHECK(c.note.find("anatomical preset is undefined at vertex " + std::to_string(pole)) != std::string::npos);
  }
  // ---- the screen preset on a flat sheet: forward is the screen's up projected; edge-on undefined; a boundary has no neighbour ahead ----
  {
    const int n = 11;
    const Mesh m = sheet(n);
    const SurfaceNavigation flat(m.p, m.f);
    const std::int64_t centre = 5 * n + 5, top = 10 * n + 5, corner = 0;
    CHECK(flat.ring(centre).size() == 6 && !flat.boundary(centre) && flat.boundary(top) && flat.boundary(corner) && flat.ring(corner).size() == 3);
    const auto& tr = flat.ring(top);
    CHECK(tr.front() != tr.back());
    const ScreenDirections down{{1, 0, 0}, {0, 1, 0}, {0, 0, -1}};
    const auto fw = screen_forward(flat, down);
    const Carried h = heading_at(flat, centre, fw, "screen");
    CHECK(h.note.empty() && flat.direction(centre, h.heading).y() > 1 - 1e-12);
    std::int64_t v = centre;
    double heading = h.heading;
    for (int k = 0; k < 5; ++k) { const auto w = flat.along(v, heading); const auto c = carry(flat, v, w, heading, fw, "screen"); v = w; heading = c.heading; CHECK(c.note.empty()); }
    CHECK(v == top && flat.along(top, heading) == -1);                        // up the screen, to the boundary, and no further
    CHECK(flat.along(top, heading + M_PI) == top - n);                        // backward
    const ScreenDirections edge_on{{1, 0, 0}, {0, 0, 1}, {0, 1, 0}};                   // looking along the sheet: its up is the sheet's normal
    const Carried e = heading_at(flat, centre, screen_forward(flat, edge_on), "screen", 0.4);
    CHECK(e.heading == 0.4 && e.note.find("screen preset is undefined at vertex") != std::string::npos);
  }
  // ---- a step at a grid level: to the neighbouring grid cell whose centre lies along the heading ----
  {
    const nxr::grid::SurfaceGrid g(ico.p, ico.f, "sphere");
    const int level = 3;
    const std::int64_t cell = g.cellOf(level, 0), centre = g.centre(level, cell);
    for (const double heading : {0.0, 1.0, 2.5, -2.0}) {
      const auto step = step_at_level(nav, g, level, cell, centre, heading, +1, {}, "geodesic");
      CHECK(step && step->cell != cell && step->vertex == g.centre(level, step->cell));
      const auto nb = g.neighbours(level, cell);
      CHECK(step && std::find(nb.begin(), nb.end(), step->cell) != nb.end());
      if (step) CHECK(std::abs(wrapped(nav.angle(centre, nav.position(step->vertex) - nav.position(centre)) - heading)) < kAhead);
      const auto back = step_at_level(nav, g, level, cell, centre, heading, -1, {}, "geodesic");
      if (step && back) CHECK(std::abs(wrapped(nav.angle(centre, nav.position(back->vertex) - nav.position(centre)) - heading - M_PI)) < kAhead);
    }
    CHECK(neighbour_angles(nav, g, level, cell, centre).size() == g.neighbours(level, cell).size());
  }
  // ---- a ring graph manifold: neighbours, the steepest edge, the shortest path ----
  {
    const int n = 12;
    std::vector<double> p;
    std::vector<std::int32_t> e;
    for (int k = 0; k < n; ++k) { p.insert(p.end(), {std::cos(2 * M_PI * k / n), std::sin(2 * M_PI * k / n), 0.0}); e.insert(e.end(), {k, (k + 1) % n}); }
    const nxr::grid::GraphGrid ring(p, e, "ring");
    const GraphNavigation g(ring);
    CHECK((g.neighbours(0) == std::vector<std::int64_t>{1, 11}));
    CHECK((g.shortest_path(0, 4) == std::vector<std::int64_t>{0, 1, 2, 3, 4}) && (g.shortest_path(0, 8) == std::vector<std::int64_t>{0, 11, 10, 9, 8}));
    std::vector<double> index(n);
    for (int k = 0; k < n; ++k) index[k] = k;
    CHECK(g.steepest(0, index) == 11 && g.steepest(5, index, -1) == 4 && g.steepest(11, index) == -1);
  }
  std::printf(failures ? "FAIL test_navigation (%d)\n" : "PASS test_navigation\n", failures);
  return failures ? 1 : 0;
}
