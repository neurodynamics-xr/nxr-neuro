// nxr::geometry::surface_repair: self-intersections removed by local averaging, then a white and pial pair put on the right sides of each other
// (synthetic spheres).
#include "check.h"
#include "synthetic_meshes.h"
#include "nxr/geometry/surface_measures.h"
#include "nxr/geometry/surface_repair.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace sm = nxr::geometry::surface_measures;
namespace sr = nxr::geometry::surface_repair;

namespace {

Mesh scaled(Mesh m, double r) {
  for (double& x : m.V) x *= r;
  return m;
}

std::int64_t count(const std::vector<std::uint8_t>& v) { return std::count(v.begin(), v.end(), 1); }

int highest(const Mesh& s) {
  int top = 0;
  for (int i = 1; i < s.nV(); ++i) if (s.V[3 * i + 2] > s.V[3 * top + 2]) top = i;
  return top;
}

void clean_sphere_unchanged() {
  const Mesh s = scaled(icosphere(3), 10);
  const auto r = sr::removeSelfIntersections(s.V, s.F);
  CHECK(r.positions == s.V);
  CHECK_EQ(r.rounds, 0);
  CHECK_EQ(r.crossingBefore, 0);
  CHECK_EQ(r.moved, 0);
}

// the active overload finds what the full test finds when every face is active, and nothing when none is
void active_faces_only() {
  Mesh s = scaled(icosphere(3), 10);
  s.V[3 * highest(s) + 2] = -12;
  const auto full = sm::selfIntersections(s.V, s.F);
  CHECK(count(full) > 0);
  CHECK(sm::selfIntersections(s.V, s.F, std::vector<std::uint8_t>(s.F.size() / 3, 1)) == full);
  CHECK_EQ(count(sm::selfIntersections(s.V, s.F, std::vector<std::uint8_t>(s.F.size() / 3, 0))), 0);
}

// a vertex pushed through the far side: repaired, and the vertices near the equator (far from both places) never move
void pushed_through_vertex_repaired() {
  Mesh s = scaled(icosphere(3), 10);
  s.V[3 * highest(s) + 2] = -12;
  const auto r = sr::removeSelfIntersections(s.V, s.F);
  CHECK(r.crossingBefore > 0);
  CHECK_EQ(r.crossingAfter, 0);
  CHECK_EQ(count(sm::selfIntersections(r.positions, s.F)), 0);
  CHECK(r.rounds > 0 && r.moved > 0 && r.moved < s.nV() / 2);
  for (int i = 0; i < s.nV(); ++i)
    if (std::abs(s.V[3 * i + 2]) < 3)
      for (int a = 0; a < 3; ++a) CHECK(r.positions[3 * i + a] == s.V[3 * i + a]);
}

// white vertices pushed out through the pial: put back inside it by `gap`, nothing else moves
void white_through_pial_repaired() {
  const Mesh pial = scaled(icosphere(3), 12);
  Mesh white = scaled(icosphere(3), 10);
  const int pushed[] = {0, 5, 17, 40, 99};
  for (int i : pushed)
    for (int a = 0; a < 3; ++a) white.V[3 * i + a] *= 1.3;   // radius 13
  CHECK_EQ(count(sm::outside(white.V, pial.V, pial.F)), 5);
  const double gap = 0.1;
  const auto r = sr::repairWhitePial(white.V, pial.V, white.F, gap);
  CHECK_EQ(count(sm::outside(r.white, pial.V, pial.F)), 0);
  CHECK_EQ(r.whiteOutsideAfter, 0);
  CHECK_EQ(r.pialInsideAfter, 0);
  CHECK(r.pial == pial.V);
  CHECK(!r.passes.empty() && r.passes[0].whiteOutside == 5);
  for (int i = 0; i < white.nV(); ++i) {
    const bool moved = std::find(std::begin(pushed), std::end(pushed), i) != std::end(pushed);
    const double radius = std::sqrt(r.white[3 * i] * r.white[3 * i] + r.white[3 * i + 1] * r.white[3 * i + 1] + r.white[3 * i + 2] * r.white[3 * i + 2]);
    if (moved) CHECK(radius < 12 && radius > 11);
    else for (int a = 0; a < 3; ++a) CHECK(r.white[3 * i + a] == white.V[3 * i + a]);
  }
}

double smallest_area(const std::vector<double>& V, const std::vector<std::int32_t>& F) {
  double least = 1e300;
  for (std::size_t f = 0; f < F.size(); f += 3) {
    double e1[3], e2[3];
    for (int a = 0; a < 3; ++a) { e1[a] = V[3 * F[f + 1] + a] - V[3 * F[f] + a]; e2[a] = V[3 * F[f + 2] + a] - V[3 * F[f] + a]; }
    const double c[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
    least = std::min(least, 0.5 * std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]));
  }
  return least;
}

// a white vertex and its ring pushed out, all within one pial vertex's normal cone: they share that closest point, and moving each along the
// normal by its own signed distance keeps them apart (snapping them to the closest point would collapse their faces to zero area)
void white_patch_kept_apart() {
  const Mesh pial = scaled(icosphere(3), 12);
  Mesh white = scaled(icosphere(3), 10);
  const int centre = 0;
  std::vector<int> patch{centre};
  for (std::size_t f = 0; f < white.F.size(); f += 3)
    for (int k = 0; k < 3; ++k)
      if (white.F[f + k] == centre)
        for (int j = 1; j < 3; ++j) patch.push_back(white.F[f + (k + j) % 3]);
  std::sort(patch.begin(), patch.end());
  patch.erase(std::unique(patch.begin(), patch.end()), patch.end());
  const double* c = &pial.V[3 * centre];
  for (int i : patch)
    for (int a = 0; a < 3; ++a) white.V[3 * i + a] = c[a] * 16.0 / 12.0 + 0.05 * (white.V[3 * i + a] - white.V[3 * centre + a]);
  CHECK(count(sm::outside(white.V, pial.V, pial.F)) == static_cast<std::int64_t>(patch.size()));
  const auto r = sr::repairWhitePial(white.V, pial.V, white.F, 0.1, 100, 1);   // one pass: the move itself, before any later pass
  CHECK(smallest_area(r.white, white.F) > 1e-6);
}

void clean_pair_unchanged() {
  const Mesh white = scaled(icosphere(3), 10), pial = scaled(icosphere(3), 12);
  const auto r = sr::repairWhitePial(white.V, pial.V, white.F, 0.1);
  CHECK(r.white == white.V && r.pial == pial.V);
  CHECK_EQ(r.passes.size(), std::size_t(1));
}

void sizes_refused() {
  const Mesh white = scaled(icosphere(3), 10), pial = scaled(icosphere(2), 12);
  bool refused = false;
  try { sr::repairWhitePial(white.V, pial.V, white.F, 0.1); } catch (const std::invalid_argument&) { refused = true; }
  CHECK(refused);
  // a gap of 0 would leave a moved pial vertex ON the white, which counts as inside: the passes would never settle
  const Mesh same = scaled(icosphere(3), 12);
  bool zeroGap = false;
  try { sr::repairWhitePial(white.V, same.V, white.F, 0.0); } catch (const std::invalid_argument&) { zeroGap = true; }
  CHECK(zeroGap);
}

}  // namespace

int main() {
  clean_sphere_unchanged();
  active_faces_only();
  pushed_through_vertex_repaired();
  white_through_pial_repaired();
  white_patch_kept_apart();
  clean_pair_unchanged();
  sizes_refused();
  return nxrtest::finish("test_surface_repair");
}
