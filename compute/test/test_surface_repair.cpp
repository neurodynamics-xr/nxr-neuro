// nxr::geometry::surface_repair: self-intersections removed by local averaging, then a white and pial pair put on the right sides of each other
// (synthetic spheres, and the tight folds of #385).
#include "check.h"
#include "synthetic_meshes.h"
#include "nxr/geometry/surface_measures.h"
#include "nxr/geometry/surface_repair.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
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

// TIGHT FOLDS (issue #385): a sphere of radius 10 with `sulci` narrow slits along its meridians, each a flat-bottomed valley of depth 4 and half width 0.25 in the pial
// (exp(-(d / w)^8), d the distance from the slit's line along the parallel, fading to the poles as sin^2 of the colatitude) and wider by the thickness 0.3 in the
// white, whose crown is 0.3 inside; the gyri between the slits are thin, so each white gyrus has the pial's banks within one edge on both sides. Both surfaces
// then get independent noise of `noise` mean edges (mt19937's raw output). A real cortex's tight sulci in miniature.
struct Pair {
  std::vector<double> white, pial;
  std::vector<int32_t> faces;
};
Pair tightFolds(int level, int sulci, double noise, unsigned seed) {
  const Mesh unit = icosphere(level);
  const double R = 10, depth = 4, half = 0.25, thickness = 0.3;
  Pair p;
  p.faces = unit.F;
  p.white.resize(unit.V.size());
  p.pial.resize(unit.V.size());
  const double period = 2 * M_PI / sulci;
  for (int v = 0; v < unit.nV(); ++v) {
    const double* u = &unit.V[3 * v];
    const double colatitude = std::acos(std::clamp(u[2], -1.0, 1.0)), longitude = std::atan2(u[1], u[0]);
    double offset = std::fmod(longitude + M_PI / sulci, period);
    if (offset < 0) offset += period;
    const double d = R * std::abs(offset - period / 2) * std::sin(colatitude), fade = std::pow(std::sin(colatitude), 2);
    const double rp = R - depth * fade * std::exp(-std::pow(d / half, 8)), rw = R - thickness - depth * fade * std::exp(-std::pow(d / (half + thickness), 8));
    for (int a = 0; a < 3; ++a) { p.pial[3 * v + a] = rp * u[a]; p.white[3 * v + a] = rw * u[a]; }
  }
  Mesh pial{p.pial, p.faces};
  const double edge = meanEdge(pial);
  std::mt19937 g(seed);
  for (double& x : p.pial) x += noise * edge * gauss(g);
  for (double& x : p.white) x += noise * edge * gauss(g);
  return p;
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
  // the kept search, made on the clean sphere and then told which faces moved, finds the same faces
  const Mesh clean = scaled(icosphere(3), 10);
  sm::SelfIntersectionSearch search(clean.V, clean.F);
  CHECK(search.all().empty());
  std::vector<std::int32_t> moved, every(s.F.size() / 3);
  for (std::size_t f = 0; f < every.size(); ++f) {
    every[f] = static_cast<std::int32_t>(f);
    for (int k = 0; k < 3; ++k) if (s.F[3 * f + k] == highest(clean)) { moved.push_back(static_cast<std::int32_t>(f)); break; }
  }
  search.move(s.V, moved);
  std::vector<std::uint8_t> found(every.size(), 0);
  for (std::int32_t f : search.crossing(s.V, moved)) found[static_cast<std::size_t>(f)] = 1;
  CHECK(found == full);
  found.assign(every.size(), 0);
  for (std::int32_t f : search.crossing(s.V, every)) found[static_cast<std::size_t>(f)] = 1;
  CHECK(found == full);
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

// white vertices pushed out through the pial: the white is kept, and the pial regrown from it ends outside it everywhere; away from the bumps it is back on its input
void white_through_pial_repaired() {
  const Mesh pial = scaled(icosphere(3), 12);
  Mesh white = scaled(icosphere(3), 10);
  const int pushed[] = {0, 5, 17, 40, 99};
  for (int i : pushed)
    for (int a = 0; a < 3; ++a) white.V[3 * i + a] *= 1.3;   // radius 13
  CHECK_EQ(count(sm::outside(white.V, pial.V, pial.F)), 5);
  const double gap = 0.1;
  const auto r = sr::repairWhitePial(white.V, pial.V, white.F, gap);
  CHECK_EQ(r.whiteOutsideBefore, 5);
  CHECK_EQ(count(sm::outside(r.white, r.pial, pial.F)), 0);
  CHECK(r.whiteOutsideAfter == 0 && r.pialInsideAfter == 0 && r.betweenCrossingAfter == 0 && r.whiteCrossingAfter == 0 && r.pialCrossingAfter == 0);
  CHECK(r.white == white.V);   // the white has no crossing of its own and flows back onto itself
  CHECK(r.offset > 0 && r.offset <= 2 * gap && r.steps > 0);
  // every pushed vertex lies inside the regrown pial, off it; a pial vertex far from every bump is back on its input
  const auto c = sm::closestPoints(r.pial, pial.F, r.white);
  for (int i : pushed) CHECK(c.distance[static_cast<std::size_t>(i)] > 0);
  std::int64_t back = 0, far = 0;
  for (int i = 0; i < pial.nV(); ++i) {
    double nearest = 1e300;
    for (int j : pushed) {
      double d2 = 0;
      for (int a = 0; a < 3; ++a) d2 += std::pow(pial.V[3 * i + a] - pial.V[3 * j + a], 2);
      nearest = std::min(nearest, std::sqrt(d2));
    }
    if (nearest < 6) continue;
    ++far;
    bool same = true;
    for (int a = 0; a < 3; ++a) same = same && std::abs(r.pial[3 * i + a] - pial.V[3 * i + a]) < 1e-9;
    back += same;
  }
  CHECK(far > 0 && back == far);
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

// a white vertex and its ring pushed out, all within one pial vertex's normal cone: the pial regrown around them, no face collapsed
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
  const auto r = sr::repairWhitePial(white.V, pial.V, white.F, 0.1);
  CHECK(smallest_area(r.white, white.F) > 1e-6 && smallest_area(r.pial, white.F) > 1e-6);
  CHECK(r.whiteOutsideAfter == 0 && r.betweenCrossingAfter == 0 && r.whiteCrossingAfter == 0 && r.pialCrossingAfter == 0);
}

void clean_pair_unchanged() {
  const Mesh white = scaled(icosphere(3), 10), pial = scaled(icosphere(3), 12);
  const auto r = sr::repairWhitePial(white.V, pial.V, white.F, 0.1);
  CHECK(r.white == white.V && r.pial == pial.V);
  CHECK(r.offset == 0 && r.steps == 0);
}

void sizes_refused() {
  const Mesh white = scaled(icosphere(3), 10), pial = scaled(icosphere(2), 12);
  bool refused = false;
  try { sr::repairWhitePial(white.V, pial.V, white.F, 0.1); } catch (const std::invalid_argument&) { refused = true; }
  CHECK(refused);
  // a gap of 0 is refused: the barrier would keep no room between the surfaces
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

// noisy pairs (test/golden/repair_smoothing_golden.txt, made by gen_repair_smoothing.py) that cross each other with every vertex on its right side: repaired fully
void noisy_pairs_golden() {
  Table g;
  CHECK(g.read(std::string(NXR_TEST_GOLDEN_DIR) + "/repair_smoothing_golden.txt"));
  if (g.rows.empty()) return;
  std::vector<std::int32_t> faces;
  for (double v : g.flat("faces")) faces.push_back(static_cast<std::int32_t>(v));
  for (int k = 0; k < static_cast<int>(g.one("case_count")); ++k) {
    const std::string at = "_" + std::to_string(k);
    const auto white = g.flat("white" + at), pial = g.flat("pial" + at);
    const auto r = sr::repairWhitePial(white, pial, faces, g.one("gap"));
    CHECK_EQ(r.betweenCrossingBefore, static_cast<std::int64_t>(g.one("before" + at, 2)));
    CHECK(r.betweenCrossingBefore > 0);
    CHECK(r.betweenCrossingAfter == 0 && r.whiteCrossingAfter == 0 && r.pialCrossingAfter == 0 && r.whiteOutsideAfter == 0 && r.pialInsideAfter == 0);
    CHECK(r.meanMoved > 0 && r.largestMoved >= r.meanMoved);
  }
}

// TIGHT FOLDS (#385): the passes and their smoothing fallback left 4 faces of the white crossing the pial on this pair; the regrown pial leaves none
void tight_folds_repaired() {
  const Pair p = tightFolds(4, 24, 0.10, 2);
  const auto r = sr::repairWhitePial(p.white, p.pial, p.faces, 0.1);
  CHECK(r.betweenCrossingBefore > 0 && r.whiteCrossingBefore > 0);
  CHECK_EQ(r.betweenCrossingAfter, 0);
  CHECK(r.whiteCrossingAfter == 0 && r.pialCrossingAfter == 0 && r.whiteOutsideAfter == 0 && r.pialInsideAfter == 0);
  CHECK_EQ(count(sm::selfIntersections(r.white, p.faces)), 0);
  CHECK_EQ(count(sm::selfIntersections(r.pial, p.faces)), 0);
  std::printf("tight folds: fold time %g on %lld vertices; between %lld -> %lld, offset %.4f, %lld steps, %lld held, moved mean %.4f largest %.4f\n", r.foldTime, (long long)r.foldVertices, (long long)r.betweenCrossingBefore,
              (long long)r.betweenCrossingAfter, r.offset, (long long)r.steps, (long long)r.held, r.meanMoved, r.largestMoved);
}

void smoothing_refused() {
  const Mesh white = scaled(icosphere(3), 10), pial = scaled(icosphere(3), 12);
  const auto refused = [&](const sr::Smoothing& s) {
    try { sr::repairWhitePial(white.V, pial.V, white.F, 0.1, 100, s); } catch (const std::invalid_argument&) { return true; }
    return false;
  };
  CHECK(refused(sr::Smoothing{{1.0, 1.0}, 2}));   // increasing times
  CHECK(refused(sr::Smoothing{{0.0}, 2}));        // above 0
  CHECK(refused(sr::Smoothing{{1.0}, -1}));       // rings 0 or more
  const auto clean = sr::repairWhitePial(white.V, pial.V, white.F, 0.1);   // a clean pair needs no fallback: none runs
  CHECK(clean.smoothingTime == 0 && clean.betweenCrossingBefore == 0 && clean.betweenCrossingAfter == 0);
}


}  // namespace

// THE GAP BETWEEN THE SURFACES ONLY (RepairFlow::gapWithinSurface false), at a gap near the mesh's mean edge: the pairs within one surface no longer hold its vertices
// a gap apart, so at least as many vertices come back onto their inputs and they move less, and still nothing crosses and the white stays inside the pial
void gap_between_surfaces_only() {
  const Pair p = tightFolds(4, 24, 0.10, 2);
  double edge = 0;
  for (std::size_t f = 0; f < p.faces.size(); f += 3) {
    const auto a = static_cast<std::size_t>(p.faces[f]), b = static_cast<std::size_t>(p.faces[f + 1]);
    edge += std::sqrt(std::pow(p.white[3 * a] - p.white[3 * b], 2) + std::pow(p.white[3 * a + 1] - p.white[3 * b + 1], 2) + std::pow(p.white[3 * a + 2] - p.white[3 * b + 2], 2));
  }
  edge /= double(p.faces.size() / 3);
  sr::RepairFlow flow;
  flow.maxSteps = 200;
  const auto within = sr::repairWhitePial(p.white, p.pial, p.faces, 0.8 * edge, 100, {}, flow);
  flow.gapWithinSurface = false;
  const auto between = sr::repairWhitePial(p.white, p.pial, p.faces, 0.8 * edge, 100, {}, flow);
  for (const auto* r : {&within, &between})
    CHECK(r->betweenCrossingAfter == 0 && r->whiteCrossingAfter == 0 && r->pialCrossingAfter == 0 && r->whiteOutsideAfter == 0 && r->pialInsideAfter == 0);
  CHECK(between.reached >= within.reached && between.meanMoved <= within.meanMoved);
  std::printf("gap %.3f between the surfaces only: reached %lld (within each surface too: %lld), mean moved %.4f (%.4f), %lld steps (%lld)\n", 0.8 * edge, (long long)between.reached,
              (long long)within.reached, between.meanMoved, within.meanMoved, (long long)between.steps, (long long)within.steps);
}

int main() {
  clean_sphere_unchanged();
  active_faces_only();
  pushed_through_vertex_repaired();
  white_through_pial_repaired();
  white_patch_kept_apart();
  clean_pair_unchanged();
  sizes_refused();
  noisy_pairs_golden();
  tight_folds_repaired();
  gap_between_surfaces_only();
  smoothing_refused();
  return nxrtest::finish("test_surface_repair");
}
