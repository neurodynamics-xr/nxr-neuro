// nxr::geometry::nested_shells: nested closed surfaces checked and repaired. The golden (test/golden/nested_shells_golden.txt, gen_nested_shells.py) is the
// prototype's orchestration of the single-surface functions on three synthetic shells with planted defects (a poke through the next shell, a thin place, a
// fold); the other tests plant their own on icospheres.
#include "check.h"
#include "synthetic_meshes.h"
#include "nxr/geometry/nested_shells.h"
#include "nxr/geometry/surface_measures.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>

namespace ns = nxr::geometry::nested_shells;
namespace sm = nxr::geometry::surface_measures;

namespace {

ns::Shell sphere(int level, double radius) {
  Mesh m = icosphere(level);
  for (double& x : m.V) x *= radius;
  return {m.V, m.F};
}

// ---- the golden: name rows cols, then the values ----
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
};

void golden_parity() {
  Table g;
  CHECK(g.read(std::string(NXR_TEST_GOLDEN_DIR) + "/nested_shells_golden.txt"));
  if (g.rows.empty()) return;
  const double gap = g.one("gap");
  const auto n = static_cast<std::size_t>(g.one("shell_count"));
  std::vector<ns::Shell> shells(n);
  for (std::size_t i = 0; i < n; ++i) {
    for (const auto& row : g.rows.at("given_positions_" + std::to_string(i))) shells[i].positions.insert(shells[i].positions.end(), row.begin(), row.end());
    for (const auto& row : g.rows.at("faces_" + std::to_string(i))) for (double v : row) shells[i].faces.push_back(static_cast<std::int32_t>(v));
  }
  const std::vector<double> gaps(n - 1, gap);
  const ns::Repaired r = ns::repairShells(shells, gaps);
  // the counts, before and after, exactly as the prototype found them
  CHECK_EQ(static_cast<double>(r.passes.size()), g.one("passes"));
  for (std::size_t i = 0; i < n; ++i) {
    CHECK_EQ(static_cast<double>(r.before.shells[i].selfCrossing), g.one("self_before", i));
    CHECK_EQ(static_cast<double>(r.after.shells[i].selfCrossing), g.one("self_after", i));
  }
  for (std::size_t k = 0; k + 1 < n; ++k)
    for (int after = 0; after < 2; ++after) {
      const ns::PairCheck& p = after ? r.after.pairs[k] : r.before.pairs[k];
      const std::string name = "pair_" + std::to_string(k) + (after ? "_after" : "_before");
      CHECK_EQ(static_cast<double>(p.crossing), g.one(name, 0));
      CHECK_EQ(static_cast<double>(p.innerNotInside), g.one(name, 1));
      CHECK_EQ(static_cast<double>(p.outerNotOutside), g.one(name, 2));
      CHECK_EQ(static_cast<double>(p.withinGap), g.one(name, 3));
      CHECK(std::abs(p.vertexGap - g.one(name, 4)) < 1e-9);   // the prototype's least vertex-to-surface distance
    }
  // the repaired positions: their sums and their displacement from the given, to 1e-8 of the unit
  for (std::size_t i = 0; i < n; ++i) {
    const auto& x = r.shells[i].positions;
    double sum[3] = {0, 0, 0}, mean = 0, mx = 0;
    std::vector<double> d;
    for (std::size_t v = 0; v < x.size() / 3; ++v) {
      double l = 0;
      for (std::size_t a = 0; a < 3; ++a) { sum[a] += x[3 * v + a]; const double e = x[3 * v + a] - shells[i].positions[3 * v + a]; l += e * e; }
      d.push_back(std::sqrt(l));
      mean += d.back();
      mx = std::max(mx, d.back());
    }
    mean /= static_cast<double>(d.size());
    for (std::size_t a = 0; a < 3; ++a) CHECK(std::abs(sum[a] - g.one("repaired_sum_" + std::to_string(i), a)) < 1e-6);
    CHECK(std::abs(mean - g.one("displacement_" + std::to_string(i), 0)) < 1e-8);
    CHECK(std::abs(mx - g.one("displacement_" + std::to_string(i), 2)) < 1e-8);
    std::sort(d.begin(), d.end());
    CHECK(d[static_cast<std::size_t>(0.95 * double(d.size() - 1))] < 1e-12);   // the prototype's p95 is 0: only the defective patches move
  }
  // what the repair guarantees: a vertex lies the gap from the other shell's surface, and nothing crosses
  CHECK(r.settled);
  for (const auto& p : r.after.pairs) CHECK(p.crossing == 0 && p.innerNotInside == 0 && p.outerNotOutside == 0 && p.withinGap == 0 && p.vertexGap >= gap - 1e-6);
  for (const auto& s : r.after.shells) CHECK(s.selfCrossing == 0 && s.closed && s.betti == (std::vector<std::int64_t>{1, 0, 1}));
}

void clean_shells_unchanged() {
  const std::vector<ns::Shell> shells{sphere(3, 10), sphere(3, 13), sphere(3, 17)};
  const ns::Check c = ns::checkShells(shells, {2.0, 2.0});
  for (const auto& s : c.shells) CHECK(s.closed && s.selfCrossing == 0 && s.betti == (std::vector<std::int64_t>{1, 0, 1}) && s.boundaryEdges == 0);
  for (const auto& p : c.pairs) CHECK(p.crossing == 0 && p.innerNotInside == 0 && p.outerNotOutside == 0 && p.withinGap == 0 && p.leastGap > 2.5 && p.leastGap <= p.vertexGap + 1e-12);
  const ns::Repaired r = ns::repairShells(shells, {2.0, 2.0});
  CHECK(r.settled && r.passes.size() == 1);
  for (std::size_t i = 0; i < shells.size(); ++i) CHECK(r.shells[i].positions == shells[i].positions && r.shells[i].faces == shells[i].faces);
}

// the inner shell's vertices pushed through the outer: found, then put back the gap inside it; each shell has its own faces and its own vertex count
void inner_through_outer() {
  std::vector<ns::Shell> shells{sphere(2, 10), sphere(3, 12), sphere(3, 15)};
  const int pushed[] = {0, 7, 20};
  for (int v : pushed) for (int a = 0; a < 3; ++a) shells[0].positions[3 * v + a] *= 1.4;   // radius 14, through the shell at 12
  const ns::Check before = ns::checkShells(shells, {1.0, 1.0});
  CHECK_EQ(before.pairs[0].innerNotInside, std::int64_t(3));
  CHECK(before.pairs[0].leastGap < 0);
  CHECK_EQ(before.pairs[1].withinGap, std::int64_t(0));
  const ns::Repaired r = ns::repairShells(shells, {1.0, 1.0});
  CHECK(r.settled);
  CHECK_EQ(r.after.pairs[0].innerNotInside, std::int64_t(0));
  CHECK_EQ(r.after.pairs[0].withinGap, std::int64_t(0));
  CHECK(r.after.pairs[0].vertexGap >= 1.0 - 1e-6);
  CHECK_EQ(r.after.pairs[0].crossing, std::int64_t(0));
  // only the pushed vertices of the inner shell moved; the others never did
  for (int v = 0; v < static_cast<int>(shells[0].positions.size() / 3); ++v) {
    const bool was = std::find(std::begin(pushed), std::end(pushed), v) != std::end(pushed);
    bool same = true;
    for (int a = 0; a < 3; ++a) same = same && r.shells[0].positions[3 * v + a] == shells[0].positions[3 * v + a];
    CHECK(same != was);
  }
  CHECK(r.shells[2].positions == shells[2].positions);
}

// a neighbouring pair with its own gap: a gap for each pair
void gaps_for_each_pair() {
  const std::vector<ns::Shell> shells{sphere(3, 10), sphere(3, 12), sphere(3, 14)};
  const ns::Check c = ns::checkShells(shells, {1.0, 3.0});   // the first pair is 2 apart (more than 1), the second 2 apart (less than 3)
  CHECK_EQ(c.pairs[0].withinGap, std::int64_t(0));
  CHECK(c.pairs[1].withinGap > 0);
  const ns::Repaired r = ns::repairShells(shells, {1.0, 3.0});
  CHECK(r.after.pairs[1].withinGap == 0 && r.after.pairs[1].vertexGap >= 3.0 - 1e-6);
}

// an open shell, and an isolated vertex: the Betti numbers say it
void topology_reported() {
  ns::Shell open = sphere(2, 10);
  // drop the faces of one vertex: a hole with a boundary of its ring
  std::vector<std::int32_t> kept;
  for (std::size_t f = 0; f < open.faces.size(); f += 3)
    if (open.faces[f] != 0 && open.faces[f + 1] != 0 && open.faces[f + 2] != 0) kept.insert(kept.end(), open.faces.begin() + static_cast<std::ptrdiff_t>(f), open.faces.begin() + static_cast<std::ptrdiff_t>(f) + 3);
  open.faces = kept;
  ns::Check c = ns::checkShells({open, sphere(2, 13)}, {1.0});
  CHECK(!c.shells[0].closed && c.shells[0].boundaryEdges >= 5);
  CHECK((c.shells[0].betti == std::vector<std::int64_t>{2, 0, 0}));   // vertex 0 is now in no face: a piece of its own (b0 counts it), the sheet is open (b2 = 0)
  CHECK(c.shells[1].closed);
  // an isolated vertex added to a closed shell counts in b0
  ns::Shell pointed = sphere(2, 10);
  pointed.positions.insert(pointed.positions.end(), {0.0, 0.0, 0.0});
  c = ns::checkShells({pointed, sphere(2, 13)}, {1.0});
  CHECK(c.shells[0].closed && (c.shells[0].betti == std::vector<std::int64_t>{2, 0, 1}));
  // the repair leaves a hole as it is
  const ns::Repaired r = ns::repairShells({open, sphere(2, 13)}, {1.0});
  CHECK(!r.after.shells[0].closed);
}

// the exact least distance includes edge to edge: two tetrahedra whose nearest points are on two skew edges (1 apart), their vertices to the other's faces further
void edge_to_edge_exact() {
  const std::vector<double> a{-2, 0, 0, 2, 0, 0, 0, -1, -3, 0, 1, -3};     // the top edge along x at z = 0
  const std::vector<double> b{0, -2, 1, 0, 2, 1, -1, 0, 4, 1, 0, 4};       // the bottom edge along y at z = 1
  const std::vector<std::int32_t> tet{0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2};
  const double exact = ns::leastDistance(a, tet, b, tet);
  CHECK(std::abs(exact - 1.0) < 1e-12);
  double vertexOnly = 1e300;
  for (const auto& d : sm::closestPoints(b, tet, a).distance) vertexOnly = std::min(vertexOnly, d);
  for (const auto& d : sm::closestPoints(a, tet, b).distance) vertexOnly = std::min(vertexOnly, d);
  CHECK(vertexOnly > 2.0);   // a vertex-to-surface check alone would say 2.2
  CHECK(ns::leastDistance(a, tet, a, tet) == 0);   // a surface against itself
}

void refusals() {
  const ns::Shell s = sphere(2, 10), t = sphere(2, 13);
  const auto refused = [](auto&& f) { try { f(); } catch (const std::invalid_argument&) { return true; } return false; };
  CHECK(refused([&] { ns::checkShells({s}, {}); }));                       // one shell
  CHECK(refused([&] { ns::checkShells({s, t}, {1.0, 1.0}); }));            // two gaps for one pair
  CHECK(refused([&] { ns::repairShells({s, t}, {0.0}); }));                // a gap above 0
  CHECK(refused([&] { ns::repairShells({s, t}, {1.0}, 100, 0); }));        // at least one pass
  ns::Shell bad = s;
  bad.faces.push_back(100000);
  bad.faces.push_back(0);
  bad.faces.push_back(1);
  CHECK(refused([&] { ns::checkShells({bad, t}, {1.0}); }));               // a face names a vertex the positions lack
}

}  // namespace

int main() {
  golden_parity();
  clean_shells_unchanged();
  inner_through_outer();
  gaps_for_each_pair();
  topology_reported();
  edge_to_edge_exact();
  refusals();
  return nxrtest::finish("test_nested_shells");
}
