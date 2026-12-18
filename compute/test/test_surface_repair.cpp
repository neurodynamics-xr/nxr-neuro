// nxr::geometry::surface_repair: self-intersections removed by local averaging, then a white and pial pair put on the right sides of each other
// (synthetic spheres).
#include "check.h"
#include "synthetic_meshes.h"
#include "nxr/geometry/surface_measures.h"
#include "nxr/geometry/surface_repair.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>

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

// ---- the smoothing fallback: the golden (test/golden/repair_smoothing_golden.txt, gen_repair_smoothing.py) is the prototype's, on synthetic pairs ----
struct Table {
  std::map<std::string, std::vector<std::vector<double>>> rows;
  bool read(const std::string& path) {
    std::ifstream in(path);
    if (!in) return false;
    std::string name;
    std::size_t r, c;
    while (in >> name >> r >> c) {
      auto& t = rows[name];
      t.assign(r, std::vector<double>(c));
      for (auto& row : t) for (double& v : row) in >> v;
    }
    return true;
  }
  double one(const std::string& name, std::size_t col = 0) const { return rows.at(name).at(0).at(col); }
  std::vector<double> flat(const std::string& name) const {
    std::vector<double> out;
    for (const auto& row : rows.at(name)) out.insert(out.end(), row.begin(), row.end());
    return out;
  }
};

// a noisy pair the passes leave crossing each other with every vertex on its right side: the crossing patches smoothed, the first time that works kept
void smoothing_fallback_golden() {
  Table g;
  CHECK(g.read(std::string(NXR_TEST_GOLDEN_DIR) + "/repair_smoothing_golden.txt"));
  if (g.rows.empty()) return;
  std::vector<std::int32_t> faces;
  for (double v : g.flat("faces")) faces.push_back(static_cast<std::int32_t>(v));
  sr::Smoothing smoothing;
  smoothing.times = g.rows.at("times").at(0);
  smoothing.rings = static_cast<std::int64_t>(g.one("rings"));
  for (int k = 0; k < static_cast<int>(g.one("case_count")); ++k) {
    const std::string at = "_" + std::to_string(k);
    const auto white = g.flat("white" + at), pial = g.flat("pial" + at);
    // without the fallback: the prototype's leftover (between-surface crossings only)
    const auto bare = sr::repairWhitePial(white, pial, faces, g.one("gap"), 100, 4, sr::Smoothing{{}, 2});
    CHECK_EQ(bare.betweenCrossingBefore, static_cast<std::int64_t>(g.one("before" + at, 2)));
    CHECK_EQ(bare.betweenCrossingAfter, static_cast<std::int64_t>(g.one("after_passes" + at, 2)));
    CHECK(bare.betweenCrossingAfter > 0 && bare.whiteCrossingAfter == 0 && bare.pialCrossingAfter == 0 && bare.whiteOutsideAfter == 0 && bare.pialInsideAfter == 0);
    CHECK(bare.smoothingTime == 0 && bare.smoothedVertices == 0);
    // with it
    const auto r = sr::repairWhitePial(white, pial, faces, g.one("gap"), 100, 4, smoothing);
    CHECK(r.smoothingTime == g.one("time" + at));   // the first time (0.001) leaves crossings and is passed over
    CHECK_EQ(r.smoothedVertices, static_cast<std::int64_t>(g.one("patch" + at)));
    CHECK(r.betweenCrossingAfter == 0 && r.whiteCrossingAfter == 0 && r.pialCrossingAfter == 0 && r.whiteOutsideAfter == 0 && r.pialInsideAfter == 0);
    CHECK_EQ(count(sm::selfIntersections(r.white, faces)), std::int64_t(0));
    double sums[2][3] = {{0, 0, 0}, {0, 0, 0}};
    for (std::size_t v = 0; v < r.white.size() / 3; ++v)
      for (std::size_t a = 0; a < 3; ++a) { sums[0][a] += r.white[3 * v + a]; sums[1][a] += r.pial[3 * v + a]; }
    for (std::size_t a = 0; a < 3; ++a) {
      CHECK(std::abs(sums[0][a] - g.one("white_sum" + at, a)) < 1e-6);
      CHECK(std::abs(sums[1][a] - g.one("pial_sum" + at, a)) < 1e-6);
    }
    // only the patch moved: a vertex far from every crossing keeps its place
    std::int64_t moved = 0, same = 0;
    for (std::size_t v = 0; v < white.size() / 3; ++v) {
      bool equal = true;
      for (std::size_t a = 0; a < 3; ++a) equal = equal && r.white[3 * v + a] == white[3 * v + a] && r.pial[3 * v + a] == pial[3 * v + a];
      (equal ? same : moved) += 1;
    }
    CHECK(same > 0 && moved > 0);
  }
}

void smoothing_refused() {
  const Mesh white = scaled(icosphere(3), 10), pial = scaled(icosphere(3), 12);
  const auto refused = [&](const sr::Smoothing& s) {
    try { sr::repairWhitePial(white.V, pial.V, white.F, 0.1, 100, 4, s); } catch (const std::invalid_argument&) { return true; }
    return false;
  };
  CHECK(refused(sr::Smoothing{{1.0, 1.0}, 2}));   // increasing times
  CHECK(refused(sr::Smoothing{{0.0}, 2}));        // above 0
  CHECK(refused(sr::Smoothing{{1.0}, -1}));       // rings 0 or more
  const auto clean = sr::repairWhitePial(white.V, pial.V, white.F, 0.1);   // a clean pair needs no fallback: none runs
  CHECK(clean.smoothingTime == 0 && clean.betweenCrossingBefore == 0 && clean.betweenCrossingAfter == 0);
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
  smoothing_fallback_golden();
  smoothing_refused();
  return nxrtest::finish("test_surface_repair");
}
