// nxr::geometry::surface_measures: closest point on a surface, thickness, outside, self-intersections, surface distance (synthetic spheres).
#include "check.h"
#include "synthetic_meshes.h"
#include "nxr/geometry/surface_measures.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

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

// the signed distance on a lattice of an oblique, anisotropic map: negative inside, positive outside, the distance to a sphere of 10, equal for any batch
void signed_distance_grid_of_a_sphere() {
  const Mesh sphere = scaled(icosphere(4), 10);
  const std::array<std::int64_t, 3> counts{11, 12, 13};
  const std::array<double, 16> map = {3.0, 0.0, 0.5, -15.0, 0.0, 2.5, 0.0, -14.0, 0.0, 0.5, 2.0, -12.0, 0.0, 0.0, 0.0, 1.0};
  const auto grid = sm::signedDistanceGrid(sphere.V, sphere.F, counts, map);
  CHECK_EQ(grid.size(), std::size_t(11 * 12 * 13));
  double worst = 0;
  int inside = 0, outside = 0;
  for (std::int64_t i = 0; i < counts[0]; ++i)
    for (std::int64_t j = 0; j < counts[1]; ++j)
      for (std::int64_t k = 0; k < counts[2]; ++k) {
        double mm[3];
        for (int r = 0; r < 3; ++r) mm[r] = map[4 * r] * double(i) + map[4 * r + 1] * double(j) + map[4 * r + 2] * double(k) + map[4 * r + 3];
        const double expected = std::sqrt(mm[0] * mm[0] + mm[1] * mm[1] + mm[2] * mm[2]) - 10.0;
        const double got = grid[static_cast<std::size_t>((i * counts[1] + j) * counts[2] + k)];
        worst = std::max(worst, std::abs(got - expected));
        (expected < 0 ? inside : outside) += 1;
        if (std::abs(expected) > 0.1) CHECK((got < 0) == (expected < 0));
      }
  std::printf("  signed distance grid: %d inside, %d outside, worst error %.4f\n", inside, outside, worst);
  CHECK(inside > 50 && outside > 50 && worst < 0.06);
  CHECK(sm::signedDistanceGrid(sphere.V, sphere.F, counts, map, 1) == grid);   // a batch of one voxel: the planes in other batches, the same values
  CHECK(sm::signedDistanceGrid(sphere.V, sphere.F, counts, map, 300) == grid);
  // refused: an open surface, a map that is not affine
  auto open = sphere.F;
  open.resize(open.size() - 3);
  bool refused_open = false, refused_map = false;
  try { sm::signedDistanceGrid(sphere.V, open, counts, map); } catch (const std::invalid_argument&) { refused_open = true; }
  try { sm::signedDistanceGrid(sphere.V, sphere.F, counts, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1}); } catch (const std::invalid_argument&) { refused_map = true; }
  CHECK(refused_open && refused_map);
}

}  // namespace

// #362: where the angle-weighted normal vanishes the closest point still has a unit normal, so a repair's move along it moves the vertex
void closest_normal_never_zero() {
  // a face with no area (three points on the x axis) whose segment reaches past its neighbour: the point above x = 3 is nearest to it alone
  const std::vector<double> V{0, 0, 0, 2, 0, 0, 4, 0, 0, 1, -1, 0};
  const std::vector<std::int32_t> F{0, 1, 2, 0, 3, 1};
  const auto c = sm::closestPoints(V, F, {3, 0.5, 0.3});
  CHECK_EQ(c.face[0], 0);
  const double l = std::sqrt(c.normal[0] * c.normal[0] + c.normal[1] * c.normal[1] + c.normal[2] * c.normal[2]);
  CHECK(std::abs(l - 1) < 1e-12);
  CHECK(std::abs(std::abs(c.normal[2]) - 1) < 1e-12);   // its neighbour's normal, the only face with an area that shares its corners
  // a fin folded back: one triangle twice with opposite orientations; their normals cancel at every interior point
  const std::vector<double> W{0, 0, 0, 1, 0, 0, 0, 1, 0};
  const std::vector<std::int32_t> G{0, 1, 2, 0, 2, 1};
  const auto d = sm::closestPoints(W, G, {0.2, 0.2, 0.5});
  const double m = std::sqrt(d.normal[0] * d.normal[0] + d.normal[1] * d.normal[1] + d.normal[2] * d.normal[2]);
  CHECK(std::abs(m - 1) < 1e-12);
}

// #429: a crease folded back onto itself (two faces on one edge, one over the other a hair apart): a point above them keeps its side while the
// fold moves by less than the tie, whichever sheet is the nearer
void outside_stable_on_a_folded_crease() {
  std::uint8_t side[2] = {2, 2};
  const double lift[2] = {1e-6, -1e-6};
  for (int k = 0; k < 2; ++k) {
    // face 0 (normal -z) and face 1 folded back over it (normal about +z), its far corner lifted by `lift`
    const std::vector<double> V{0, 0, 0, 0, 1, 0, 1, 0.5, 0, 1, 0.5, lift[k]};
    const std::vector<std::int32_t> F{0, 1, 2, 1, 0, 3};
    side[k] = sm::outside({0.5, 0.5, 0.07}, V, F)[0];
  }
  CHECK_EQ(side[0], side[1]);
}

int main() {
  signed_distance_grid_of_a_sphere();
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
  closest_normal_never_zero();
  outside_stable_on_a_folded_crease();
  return nxrtest::finish("test_surface_measures");
}
