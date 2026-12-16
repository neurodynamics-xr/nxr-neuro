// nxr::geometry::surface_measures: closest point on a surface, thickness, outside, self-intersections, surface distance (synthetic spheres).
#include "check.h"
#include "synthetic_meshes.h"
#include "nxr/geometry/surface_measures.h"

#include <cmath>
#include <cstdio>

namespace sm = nxr::geometry::surface_measures;

namespace {

Mesh scaled(Mesh m, double r, double dx = 0) {
  for (int i = 0; i < m.nV(); ++i) {
    for (int a = 0; a < 3; ++a) m.V[3 * i + a] *= r;
    m.V[3 * i] += dx;
  }
  return m;
}

// turned about z by `deg`
Mesh turned(Mesh m, double deg) {
  const double c = std::cos(deg * M_PI / 180), s = std::sin(deg * M_PI / 180);
  for (int i = 0; i < m.nV(); ++i) {
    const double x = m.V[3 * i], y = m.V[3 * i + 1];
    m.V[3 * i] = c * x - s * y;
    m.V[3 * i + 1] = s * x + c * y;
  }
  return m;
}

double mean(const std::vector<double>& v) { double s = 0; for (double x : v) s += x; return s / double(v.size()); }

void closest_point_on_a_sphere() {
  const Mesh s = scaled(icosphere(4), 10);
  const auto c = sm::closestPoints(s.V, s.F, {0, 0, 13, 3, 4, 0});   // 3 outside along z; 5 from the centre: 5 inside
  CHECK(std::abs(c.distance[0] - 3) < 0.05);
  CHECK(std::abs(c.distance[1] - 5) < 0.05);
  CHECK(c.normal[2] > 0.99);                          // the outward normal at the top
  CHECK(std::abs(c.point[2] - 10) < 0.05);
}

void concentric_spheres_thickness() {
  const Mesh w = scaled(icosphere(4), 10), p = scaled(icosphere(4), 12.5);
  const auto t = sm::thickness(w.V, p.V, w.F, 5.0);
  CHECK_EQ(t.size(), std::size_t(w.nV()));
  std::printf("  concentric: mean %.4f\n", mean(t));
  CHECK(std::abs(mean(t) - 2.5) < 0.05);
}

void thickness_capped() {
  const Mesh w = scaled(icosphere(3), 10), p = scaled(icosphere(3), 20);
  const auto t = sm::thickness(w.V, p.V, w.F, 5.0);
  CHECK(*std::max_element(t.begin(), t.end()) <= 5.0);
}

// the pial turned 10 degrees: corresponding vertices no longer face each other, the walk finds the closest point anyway
void thickness_turned_pial() {
  const Mesh w = scaled(icosphere(4), 10), p = turned(scaled(icosphere(4), 12.5), 10);
  const auto t = sm::thickness(w.V, p.V, w.F, 5.0);
  std::printf("  turned: mean %.4f\n", mean(t));
  CHECK(std::abs(mean(t) - 2.5) < 0.05);
}

void shifted_sphere_distance() {
  const Mesh a = scaled(icosphere(4), 10), b = scaled(icosphere(4), 10, 0.1);
  const auto d = sm::surfaceDistance(a.V, a.F, b.V, b.F, 20000, 0);
  std::printf("  shifted: assd %.4f hd90 %.4f\n", d.assd, d.hd90);
  CHECK(std::abs(d.assd - 0.05) < 0.02);
  CHECK(d.hd90 < 0.12);
}

void itself_zero() {
  const Mesh a = scaled(icosphere(3), 10);
  const auto d = sm::surfaceDistance(a.V, a.F, a.V, a.F, 5000, 0);
  CHECK(d.assd < 1e-9 && d.hd90 < 1e-9);
}

void crossing_triangles() {
  // two triangles crossing each other, sharing no vertex
  const std::vector<double> V{0, 0, 0, 2, 0, 0, 0, 2, 0, 0.5, 0.5, -1, 0.5, 0.5, 1, 1.5, -1, 0};
  const std::vector<std::int32_t> F{0, 1, 2, 3, 4, 5};
  const auto bad = sm::selfIntersections(V, F);
  CHECK(bad[0] == 1 && bad[1] == 1);
}

void sphere_has_none() {
  const Mesh s = scaled(icosphere(4), 10);
  const auto bad = sm::selfIntersections(s.V, s.F);
  CHECK(std::count(bad.begin(), bad.end(), 1) == 0);
}

// a vertex pushed through the opposite side: its faces cross the far ones
void pushed_in_vertex() {
  Mesh s = scaled(icosphere(3), 10);
  int top = 0;
  for (int i = 1; i < s.nV(); ++i) if (s.V[3 * i + 2] > s.V[3 * top + 2]) top = i;
  s.V[3 * top + 2] = -12;
  const auto bad = sm::selfIntersections(s.V, s.F);
  CHECK(std::count(bad.begin(), bad.end(), 1) > 0);
}

void white_inside_pial() {
  const Mesh w = scaled(icosphere(3), 10), p = scaled(icosphere(3), 12);
  const auto in = sm::outside(w.V, p.V, p.F);
  CHECK(std::count(in.begin(), in.end(), 1) == 0);
  const auto swapped = sm::outside(p.V, w.V, w.F);
  CHECK(std::count(swapped.begin(), swapped.end(), 1) == p.nV());
}

// a closed fan of 10 uneven faces around one vertex, capped by a cone: the point's closest point is that vertex, and only the angle-weighted
// normal (each face by its angle there) gives the right side; the faces' plain mean puts this outside point inside
void outside_at_a_vertex_weighs_angles() {
  const std::vector<double> V{0.552663, 1.446891, 0.894228, 0.040514, 0.603131, 0.792575, 0.0, 0.524774, 0.849102, 0.566533, 0.350137, 0.91667,
                              0.576569, 1.2406, 0.83676, 0.777853, 0.48074, 0.297113, 0.527917, 0.831669, 0.119134, 0.493582, 0.798633, 0.0,
                              0.0, 0.329524, 0.0, -0.062756, 0.486627, 0.280386, -0.147528, 0.386232, 0.238705, 0.010209, -0.751517, -0.152962};
  const std::vector<std::int32_t> F{0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 5, 0, 5, 6, 0, 6, 7, 0, 7, 8, 0, 8, 9, 0, 9, 10, 0, 10, 1,
                                    11, 2, 1, 11, 3, 2, 11, 4, 3, 11, 5, 4, 11, 6, 5, 11, 7, 6, 11, 8, 7, 11, 9, 8, 11, 10, 9, 11, 1, 10};
  const std::vector<double> point{0.594211, 1.450186, 1.004447};   // outside: the surface's winding number there is 0
  const auto c = sm::closestPoints(V, F, point);
  CHECK(std::abs(c.point[0] - V[0]) + std::abs(c.point[1] - V[1]) + std::abs(c.point[2] - V[2]) < 1e-12);   // the vertex
  CHECK(sm::outside(point, V, F)[0] == 1);
}

}  // namespace

int main() {
  closest_point_on_a_sphere();
  concentric_spheres_thickness();
  thickness_capped();
  thickness_turned_pial();
  shifted_sphere_distance();
  itself_zero();
  crossing_triangles();
  sphere_has_none();
  pushed_in_vertex();
  white_inside_pial();
  outside_at_a_vertex_weighs_angles();
  return nxrtest::finish("test_surface_measures");
}
