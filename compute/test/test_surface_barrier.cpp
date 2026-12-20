// nxr::geometry::surface_barrier: a proposed step limited so that a mesh never crosses itself (known answers on synthetic meshes), and a flow toward
// target positions under that limit.
#include "check.h"
#include "synthetic_meshes.h"
#include "nxr/geometry/surface_barrier.h"
#include "nxr/geometry/surface_measures.h"

#include <chrono>
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>

namespace sb = nxr::geometry::surface_barrier;
namespace sm = nxr::geometry::surface_measures;

namespace {

std::int64_t count(const std::vector<std::uint8_t>& v) { return std::count(v.begin(), v.end(), 1); }

// two meshes as one: the second's faces after the first's vertices
Mesh joined(const Mesh& a, const Mesh& b) {
  Mesh m = a;
  m.V.insert(m.V.end(), b.V.begin(), b.V.end());
  for (const int32_t v : b.F) m.F.push_back(v + a.nV());
  return m;
}

Mesh scaled(Mesh m, double r) {
  for (double& x : m.V) x *= r;
  return m;
}

// a square patch of (k + 1)^2 vertices, spacing `h`, in the plane z = `z`
Mesh patch(int k, double h, double z) {
  Mesh m;
  for (int i = 0; i <= k; ++i)
    for (int j = 0; j <= k; ++j) m.V.insert(m.V.end(), {i * h, j * h, z});
  for (int i = 0; i < k; ++i)
    for (int j = 0; j < k; ++j) {
      const int a = i * (k + 1) + j, b = a + 1, c = a + k + 1, d = c + 1;
      m.F.insert(m.F.end(), {a, c, b, b, c, d});
    }
  return m;
}

// the least distance from every vertex of the mesh to every face it is not a vertex of
double leastVertexFace(const Mesh& m) {
  double least = 1e300;
  for (int v = 0; v < m.nV(); ++v)
    for (int f = 0; f < m.nF(); ++f) {
      const int32_t* q = &m.F[3 * f];
      if (q[0] == v || q[1] == v || q[2] == v) continue;
      const auto at = [&](int i) { return std::array<double, 3>{m.V[3 * i], m.V[3 * i + 1], m.V[3 * i + 2]}; };
      const auto p = at(v), c = sm::closestOnTriangle(p, at(q[0]), at(q[1]), at(q[2]));
      least = std::min(least, std::sqrt((p[0] - c[0]) * (p[0] - c[0]) + (p[1] - c[1]) * (p[1] - c[1]) + (p[2] - c[2]) * (p[2] - c[2])));
    }
  return least;
}

Mesh moved(Mesh m, const std::vector<double>& step) {
  for (std::size_t i = 0; i < m.V.size(); ++i) m.V[i] += step[i];
  return m;
}

// a small triangle falling straight onto a large one: the pair of a point and a face stops at its floor plus the stop's share of the room above it,
// floor = separation + (1 - share)(h - separation): the step allowed is h - (floor + 0.1 (h - floor)), whole and the same for the three points
void point_falls_onto_face() {
  const double h = 0.5, fall = 2.0;
  for (const double separation : {0.0, 0.2}) {
    Mesh big;
    big.V = {-10, -10, 0, 10, -10, 0, 0, 10, 0};
    big.F = {0, 1, 2};
    Mesh small;
    small.V = {-0.3, -0.2, h, 0.3, -0.2, h, 0, 0.3, h};
    small.F = {0, 1, 2};
    const Mesh m = joined(big, small);
    std::vector<double> step(m.V.size(), 0);
    for (int v = 3; v < 6; ++v) step[3 * v + 2] = -fall;
    sb::Options o;
    o.separation = separation;
    o.reach = 10;
    const auto r = sb::limitStep(m.V, m.F, step, o);
    const double floor = separation + 0.1 * (h - separation), stop = floor + 0.1 * (h - floor);
    for (int v = 3; v < 6; ++v) {
      CHECK(std::abs(r.step[3 * v + 2] + (h - stop)) < 1e-12);
      CHECK(r.step[3 * v] == 0 && r.step[3 * v + 1] == 0);
    }
    for (int v = 0; v < 3; ++v) CHECK(r.step[3 * v] == 0 && r.step[3 * v + 1] == 0 && r.step[3 * v + 2] == 0);
    CHECK(r.pairs > 0 && r.held == 0 && r.rounds >= 2);
  }
}

// an edge falling across another, perpendicular: the pair of two edges stops as the point and face do (its distance falls at the full speed)
void edge_falls_onto_edge() {
  const double h = 0.5, fall = 1.0;
  Mesh a;   // its edge on the x axis, its third vertex below
  a.V = {-1, 0, 0, 1, 0, 0, 0, -1, -1};
  a.F = {0, 1, 2};
  Mesh b;   // its edge along y at height h, its third vertex above
  b.V = {0, -1, h, 0, 1, h, 0, 0, h + 1};
  b.F = {0, 1, 2};
  const Mesh m = joined(a, b);
  std::vector<double> step(m.V.size(), 0);
  for (int v = 3; v < 6; ++v) step[3 * v + 2] = -fall;
  sb::Options o;
  o.reach = 10;
  const auto r = sb::limitStep(m.V, m.F, step, o);
  const double floor = 0.1 * h, stop = floor + 0.1 * (h - floor);
  CHECK(std::abs(r.step[3 * 3 + 2] + (h - stop)) < 1e-12);
  CHECK(std::abs(r.step[3 * 4 + 2] + (h - stop)) < 1e-12);
  CHECK(r.step[3 * 5 + 2] == -fall);   // the third vertex comes no nearer than its own floor: it moves its whole step
  CHECK_EQ(count(sm::selfIntersections(moved(m, r.step).V, m.F)), 0);
}

// a white sphere pushed out through its pial: every white vertex stays at least `separation` inside, nothing crosses
void white_pushed_through_pial() {
  const Mesh white = scaled(icosphere(3), 10), pial = scaled(icosphere(3), 12);
  const Mesh m = joined(white, pial);
  std::vector<double> step(m.V.size(), 0);
  for (int v = 0; v < white.nV(); ++v)
    for (int a = 0; a < 3; ++a) step[3 * v + a] = 0.4 * white.V[3 * v + a];   // to radius 14
  sb::Options o;
  o.separation = 0.5;
  const auto r = sb::limitStep(m.V, m.F, step, o);
  const Mesh after = moved(m, r.step);
  CHECK_EQ(count(sm::selfIntersections(after.V, after.F)), 0);
  const std::vector<double> whiteAfter(after.V.begin(), after.V.begin() + white.V.size());
  CHECK_EQ(count(sm::outside(whiteAfter, pial.V, pial.F)), 0);
  const auto c = sm::closestPoints(pial.V, pial.F, whiteAfter);
  CHECK(*std::min_element(c.distance.begin(), c.distance.end()) >= 0.5);
  double furthest = 0;
  for (int v = 0; v < white.nV(); ++v) furthest = std::max(furthest, std::sqrt(whiteAfter[3 * v] * whiteAfter[3 * v] + whiteAfter[3 * v + 1] * whiteAfter[3 * v + 1] + whiteAfter[3 * v + 2] * whiteAfter[3 * v + 2]));
  CHECK(furthest > 11);   // it did move most of the way
  for (std::size_t i = white.V.size(); i < m.V.size(); ++i) CHECK(r.step[i] == 0);
}

// two banks of one pial facing each other across a narrow gap, pushed into each other with noise: no crossing, every vertex at least the separation from the
// other bank's faces (the floor of a pair further apart than the separation is above it)
void banks_pushed_together() {
  const double gap = 1.0, separation = 0.3;
  const Mesh lower = patch(8, 1.0, 0), upper = patch(8, 1.0, gap);
  const Mesh m = joined(lower, upper);
  std::mt19937 g(7);
  std::vector<double> step(m.V.size(), 0);
  for (int v = 0; v < m.nV(); ++v) {
    const double towards = v < lower.nV() ? 1.0 : -1.0;
    for (int a = 0; a < 2; ++a) step[3 * v + a] = 0.3 * gauss(g);
    step[3 * v + 2] = towards * (1.0 + 0.5 * u01(g));
  }
  sb::Options o;
  o.separation = separation;
  const auto r = sb::limitStep(m.V, m.F, step, o);
  const Mesh after = moved(m, r.step);
  CHECK_EQ(count(sm::selfIntersections(after.V, after.F)), 0);
  // between the banks: each vertex of one against the faces of the other
  double least = 1e300;
  for (int v = 0; v < lower.nV(); ++v) {
    const std::vector<double> p(after.V.begin() + 3 * v, after.V.begin() + 3 * v + 3);
    const std::vector<double> top(after.V.begin() + lower.V.size(), after.V.end());
    least = std::min(least, sm::closestPoints(top, upper.F, p).distance[0]);
  }
  CHECK(least >= separation);
  std::printf("banks: %lld pairs, %lld rounds, %lld held, least distance %.4f\n", (long long)r.pairs, (long long)r.rounds, (long long)r.held, least);
}

// three sheets: the lower two, close together, take the SAME random step at each vertex (no motion between them), the top one random steps of its own; the
// middle sheet is stopped by the top one by shares the lower sheet does not share, so the pairs between the lower two must be tested under any shares (a bound
// on their motion that holds only for equal shares would drop them): nothing crosses
void sheets_moving_together() {
  const Mesh lower = patch(8, 1.0, 0), middle = patch(8, 1.0, 0.05), top = patch(8, 1.0, 0.4);
  const Mesh m = joined(joined(lower, middle), top);
  const int k = lower.nV();
  std::mt19937 g(5);
  for (int trial = 0; trial < 4; ++trial) {
    std::vector<double> step(m.V.size(), 0);
    for (int v = 0; v < k; ++v)
      for (int a = 0; a < 3; ++a) {
        const double x = a == 2 ? 0.6 + 0.4 * gauss(g) : 0.3 * gauss(g);
        step[3 * v + a] = x;
        step[3 * (k + v) + a] = x;
      }
    for (int v = 2 * k; v < m.nV(); ++v)
      for (int a = 0; a < 3; ++a) step[3 * v + a] = a == 2 ? -0.4 + 0.4 * gauss(g) : 0.3 * gauss(g);
    const auto r = sb::limitStep(m.V, m.F, step);
    const Mesh after = moved(m, r.step);
    CHECK_EQ(count(sm::selfIntersections(after.V, after.F)), 0);
    CHECK(leastVertexFace(after) > 0);
  }
}

// a jittered sphere given large random steps: the limited step never makes it cross itself
void random_steps_never_cross() {
  Mesh s = scaled(jitterSphere(icosphere(3), 0.2, 3), 10);
  const double edge = meanEdge(s);
  std::mt19937 g(11);
  for (int trial = 0; trial < 3; ++trial) {
    std::vector<double> step(s.V.size());
    for (double& x : step) x = 3 * edge * gauss(g);
    const auto r = sb::limitStep(s.V, s.F, step);
    s = moved(s, r.step);
    CHECK_EQ(count(sm::selfIntersections(s.V, s.F)), 0);
    CHECK(leastVertexFace(s) > 0);
  }
}

// a free mesh flows to its target exactly; a target through another surface is approached and never crossed
void flow_toward_targets() {
  const Mesh white = scaled(icosphere(2), 10), pial = scaled(icosphere(2), 12);
  {
    const Mesh m = joined(white, pial);
    std::vector<double> target = m.V;
    for (std::size_t i = white.V.size(); i < target.size(); ++i) target[i] *= 13.0 / 12.0;   // the pial out to 13
    const auto r = sb::flowToward(m.V, m.F, target);
    CHECK(r.positions == target);
    CHECK_EQ(r.reached, m.nV());
    CHECK(r.largestLeft == 0);
  }
  {
    // the pial starts just outside the white and flows toward a target inside it: it stops outside, nothing crosses
    const Mesh start = joined(white, scaled(icosphere(2), 10.4));
    std::vector<double> target = start.V;
    for (std::size_t i = white.V.size(); i < target.size(); ++i) target[i] *= 8.0 / 10.4;
    sb::Flow flow;
    flow.barrier.separation = 0.1;
    const auto r = sb::flowToward(start.V, start.F, target, flow);
    CHECK_EQ(count(sm::selfIntersections(r.positions, start.F)), 0);
    const std::vector<double> pialAfter(r.positions.begin() + white.V.size(), r.positions.end());
    CHECK_EQ(count(sm::outside(pialAfter, white.V, white.F)), pial.nV());
    CHECK(r.reached == white.nV());   // only the white (its own target) is reached
    CHECK(r.steps > 0 && r.steps < flow.maxSteps);
    // THE STOPPING RULE: it ends by the rule (settled) once a step moves no vertex further than moveTolerance of the mean edge; a coarser tolerance ends it sooner, and
    // a step limit below that leaves it unsettled at exactly that many steps
    CHECK(r.settled);
    sb::Flow coarse = flow;
    coarse.moveTolerance = 0.05;
    const auto c = sb::flowToward(start.V, start.F, target, coarse);
    CHECK(c.settled && c.steps <= r.steps);
    CHECK(c.largestMove <= 0.05 * meanEdge(start) || c.steps == 0);
    sb::Flow capped = flow;
    capped.maxSteps = 2;
    const auto k = sb::flowToward(start.V, start.F, target, capped);
    CHECK(!k.settled && k.steps == 2);
    CHECK(k.gridSeconds > 0 && k.pairSeconds > 0);
    // THE STALL STOP (off by default): the count of vertices at their target stays at the white's from the first step, so it ends after stallSteps steps without
    // improvement, unsettled and stalled; off it never reports a stall
    CHECK(!r.stalled && !k.stalled);
    sb::Flow stall = flow;
    stall.stallSteps = 2;
    const auto s = sb::flowToward(start.V, start.F, target, stall);
    CHECK(s.stalled && !s.settled && s.steps == 2);
    sb::Flow badStall = flow;
    badStall.stallSteps = -1;
    bool refusedStall = false;
    try { sb::flowToward(start.V, start.F, target, badStall); } catch (const std::invalid_argument&) { refusedStall = true; }
    CHECK(refusedStall);
    sb::Flow bad = flow;
    bad.moveTolerance = 0;
    bool refused = false;
    try { sb::flowToward(start.V, start.F, target, bad); } catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused);
  }
}

// two sheets pulled through each other for 300 steps (no separation): each step a pair may close to a tenth of its distance, so without a least distance
// the pair would reach rounding (1e-14 after 13 steps) and cross; they stop at the least distance (a thousandth of the mean edge by default, or the one stated)
void pulled_together_keeps_least() {
  const Mesh lower = patch(6, 1.0, 0), upper = patch(6, 1.0, 0.3);
  const Mesh m = joined(lower, upper);
  std::vector<double> target = m.V;
  for (int v = 0; v < m.nV(); ++v) target[3 * v + 2] = v < lower.nV() ? 0.6 : -0.3;
  for (const double least : {0.0, 0.01}) {
    sb::Flow flow;
    flow.barrier.least = least;
    flow.maxSteps = 300;
    const auto r = sb::flowToward(m.V, m.F, target, flow);
    const Mesh after{r.positions, m.F};
    CHECK_EQ(count(sm::selfIntersections(after.V, after.F)), 0);
    const double kept = leastVertexFace(after), expected = least > 0 ? least : 1e-3 * meanEdge(m);
    CHECK(kept >= 0.9 * expected);
    CHECK(kept < 0.3);
  }
}

// timing only (NXR_BARRIER_TIMING): two concentric level-7 icospheres, one step of each kind
void timing() {
  if (!std::getenv("NXR_BARRIER_TIMING")) return;
  const Mesh inner = scaled(jitterSphere(icosphere(7), 0.2, 3), 100), outer = scaled(jitterSphere(icosphere(7), 0.2, 4), 102);
  const Mesh m = joined(inner, outer);
  std::mt19937 g(1);
  std::vector<double> step(m.V.size());
  const double edge = meanEdge(m);
  for (double& x : step) x = 0.5 * edge * gauss(g);
  std::printf("timing: %d vertices, mean edge %.3f\n", m.nV(), edge);
  // a smooth step: the inner sphere outward toward the outer by half an edge, the outer still, plus a twentieth of an edge of noise
  std::vector<double> smooth(m.V.size(), 0.0);
  for (int v = 0; v < inner.nV(); ++v)
    for (int a = 0; a < 3; ++a) smooth[3 * std::size_t(v) + std::size_t(a)] = 0.5 * edge * m.V[3 * std::size_t(v) + std::size_t(a)] / 100.0 + 0.05 * edge * gauss(g);
  for (int k = 0; k < 2; ++k) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto r = sb::limitStep(m.V, m.F, smooth);
    std::printf("timing: smooth limitStep %.3f s (grid %.3f, pairs %.3f, rounds %.3f), %lld exact distances, %lld pairs, %lld rounds, %lld held\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), r.gridSeconds, r.pairSeconds, r.roundSeconds, (long long)r.exactDistances, (long long)r.pairs, (long long)r.rounds, (long long)r.held);
  }
  for (int k = 0; k < 2; ++k) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto r = sb::limitStep(m.V, m.F, step);
    std::printf("timing: limitStep %.3f s (grid %.3f, pairs %.3f, rounds %.3f), %lld exact distances, %lld pairs, %lld rounds\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), r.gridSeconds, r.pairSeconds, r.roundSeconds, (long long)r.exactDistances, (long long)r.pairs, (long long)r.rounds);
  }
}

// THE SURFACES TOLD APART (Options::surface): a flat patch squeezed in its own plane to half its size while rising toward a second patch above it. With one label for
// all, every pair keeps the separation (0.6, above the patch's half spacing): the squeeze stops near it. With a label a patch, the pairs within the lower patch keep only
// their share of the distance, so the squeeze is allowed whole (its least distance halves, to about 0.35), while the pairs between the patches still keep the separation; nothing crosses
void surfaces_told_apart() {
  const double separation = 0.6;
  const Mesh lower = patch(8, 1.0, 0), upper = patch(8, 1.0, 1.0);
  const Mesh m = joined(lower, upper);
  std::vector<double> step(m.V.size(), 0);
  for (int v = 0; v < lower.nV(); ++v) {
    for (int a = 0; a < 2; ++a) step[3 * std::size_t(v) + std::size_t(a)] = -0.5 * (m.V[3 * std::size_t(v) + std::size_t(a)] - 4.0);
    step[3 * std::size_t(v) + 2] = 0.3;
  }
  const auto inPlane = [&](const Mesh& after) {   // the least distance from a vertex of the lower patch to a face of it it is not a vertex of
    Mesh low;
    low.V.assign(after.V.begin(), after.V.begin() + static_cast<std::ptrdiff_t>(lower.V.size()));
    low.F = lower.F;
    return leastVertexFace(low);
  };
  const auto between = [&](const Mesh& after) {
    double least = 1e300;
    const std::vector<double> top(after.V.begin() + static_cast<std::ptrdiff_t>(lower.V.size()), after.V.end());
    for (int v = 0; v < lower.nV(); ++v) {
      const std::vector<double> p(after.V.begin() + 3 * v, after.V.begin() + 3 * v + 3);
      least = std::min(least, sm::closestPoints(top, upper.F, p).distance[0]);
    }
    return least;
  };
  sb::Options o;
  o.separation = separation;
  const Mesh one = moved(m, sb::limitStep(m.V, m.F, step, o).step);
  o.surface.assign(std::size_t(m.nV()), 0);
  std::fill(o.surface.begin() + lower.nV(), o.surface.end(), 1);
  const auto r = sb::limitStep(m.V, m.F, step, o);
  const Mesh apart = moved(m, r.step);
  CHECK(inPlane(one) >= separation);
  CHECK(inPlane(apart) < 0.4 && inPlane(apart) > 0.3);
  CHECK(between(one) >= separation && between(apart) >= separation);
  CHECK_EQ(count(sm::selfIntersections(apart.V, apart.F)), 0);
  std::printf("surfaces told apart: least within the lower patch %.4f (one surface %.4f), between the patches %.4f\n", inPlane(apart), inPlane(one), between(apart));
  o.surface.pop_back();   // not one label a vertex
  bool refused = false;
  try { sb::limitStep(m.V, m.F, step, o); } catch (const std::invalid_argument&) { refused = true; }
  CHECK(refused);
}

// A PAIR STARTED AT THE SEPARATION (#455): a small triangle above a large one at the separation up to rounding, falling straight onto it. Without the band the floor jumps at
// d0 = separation (from the separation to a tenth of it), so the triangle a hair below kept a fifth of the gap and the one a hair above kept the gap; with the band (default
// 1e-6, relative) both count as at the separation and keep the gap. A pair closer than `resolution` is not brought closer at all (its vertices are held).
void pair_at_the_separation() {
  const double separation = 0.5, fall = 2.0;
  const auto drop = [&](double h, const sb::Options& o) {
    Mesh big;
    big.V = {-10, -10, 0, 10, -10, 0, 0, 10, 0};
    big.F = {0, 1, 2};
    Mesh small;
    small.V = {-0.3, -0.2, h, 0.3, -0.2, h, 0, 0.3, h};
    small.F = {0, 1, 2};
    const Mesh m = joined(big, small);
    std::vector<double> step(m.V.size(), 0);
    for (int v = 3; v < 6; ++v) step[3 * v + 2] = -fall;
    const auto r = sb::limitStep(m.V, m.F, step, o);
    return std::pair{h + r.step[3 * 3 + 2], r.held};   // the triangle's height after the step, and the vertices held
  };
  sb::Options o;
  o.separation = separation;
  o.reach = 10;
  for (const double h : {separation * (1 - 1e-15), separation, separation * (1 + 1e-15)}) {
    const double after = drop(h, o).first;
    CHECK(after >= separation * (1 - o.band) && after <= h);
  }
  sb::Options jump = o;   // band 0: the jump of #455 (below the separation, a tenth of the distance is the floor)
  jump.band = 0;
  CHECK(drop(separation * (1 - 1e-15), jump).first < 0.25 * separation);
  CHECK(drop(separation * (1 + 1e-15), jump).first >= separation);
  sb::Options guarded = o;   // a pair closer than the resolution keeps its distance: its moving vertices are held
  guarded.separation = 0;
  guarded.resolution = 0.02;
  const auto [held_at, held] = drop(0.01, guarded);
  CHECK(held_at == 0.01 && held == 3);
  CHECK(drop(0.01, [&] { sb::Options free = guarded; free.resolution = 0; return free; }()).first < 0.01);
}

void refused() {
  const Mesh s = icosphere(1);
  const auto refuses = [&](const std::vector<double>& step, const sb::Options& o) {
    try { sb::limitStep(s.V, s.F, step, o); } catch (const std::invalid_argument&) { return true; }
    return false;
  };
  const std::vector<double> zero(s.V.size(), 0);
  CHECK(refuses(std::vector<double>(3, 0), sb::Options{}));
  sb::Options o;
  o.share = 1;
  CHECK(refuses(zero, o));
  o = {};
  o.least = -1;
  CHECK(refuses(zero, o));
  o = {};
  o.separation = -1;
  CHECK(refuses(zero, o));
  o = {};
  o.separation = 1;
  o.reach = 1.5;   // not above twice the separation
  CHECK(refuses(zero, o));
  o = {};
  o.band = 1;
  CHECK(refuses(zero, o));
  o = {};
  o.resolution = -1;
  CHECK(refuses(zero, o));
  const auto still = sb::limitStep(s.V, s.F, zero);
  CHECK(still.step == zero && still.held == 0);
}

}  // namespace

int main() {
  point_falls_onto_face();
  edge_falls_onto_edge();
  white_pushed_through_pial();
  banks_pushed_together();
  sheets_moving_together();
  random_steps_never_cross();
  flow_toward_targets();
  pulled_together_keeps_least();
  surfaces_told_apart();
  pair_at_the_separation();
  refused();
  timing();
  return nxrtest::finish("test_surface_barrier");
}
