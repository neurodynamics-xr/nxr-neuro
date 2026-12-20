// nxr::geometry::surface_barrier — see nxr/geometry/surface_barrier.h.
#include "nxr/geometry/surface_barrier.h"

#include "nxr/core/parallel.h"
#include "nxr/geometry/surface_measures.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace nxr::geometry::surface_barrier {

namespace sm = nxr::geometry::surface_measures;

namespace {

using V3 = std::array<double, 3>;

constexpr std::int64_t kMaxCells = std::int64_t(1) << 22;   // the grid's cells at most (a count and a start each)
constexpr std::int64_t kItemUnit = 64;                      // moving items of the pair search a worker takes at a time
constexpr std::int64_t kCellUnit = 64;                      // cells of the pair search a worker takes at a time (when most items move)
constexpr std::int64_t kPairUnit = 256;                     // pairs of a round a worker takes at a time
constexpr double kStopBack = 0.1;                           // a pair stopped short is stopped this share of its room above the floor before it

V3 at(const std::vector<double>& p, std::int32_t i) { return {p[3 * static_cast<std::size_t>(i)], p[3 * static_cast<std::size_t>(i) + 1], p[3 * static_cast<std::size_t>(i) + 2]}; }
double norm(const V3& a) { return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); }

// the mesh's edges (each once, its two vertices in increasing order) and its mean edge
struct Topology {
  std::vector<std::array<std::int32_t, 2>> edges;
  double meanEdge = 0;
};
Topology topology(const std::vector<double>& P, const std::vector<std::int32_t>& F) {
  Topology t;
  t.edges.reserve(F.size());
  for (std::size_t f = 0; f < F.size(); f += 3)
    for (std::size_t k = 0; k < 3; ++k) {
      const std::int32_t a = F[f + k], b = F[f + (k + 1) % 3];
      t.edges.push_back({std::min(a, b), std::max(a, b)});
    }
  std::sort(t.edges.begin(), t.edges.end());
  t.edges.erase(std::unique(t.edges.begin(), t.edges.end()), t.edges.end());
  double sum = 0;
  for (const auto& e : t.edges) {
    const V3 a = at(P, e[0]), b = at(P, e[1]);
    sum += norm({a[0] - b[0], a[1] - b[1], a[2] - b[2]});
  }
  t.meanEdge = t.edges.empty() ? 0 : sum / double(t.edges.size());
  return t;
}

void check(const std::vector<double>& P, const std::vector<std::int32_t>& F, const std::vector<double>& step, const Options& o) {
  if (P.size() % 3 != 0 || F.size() % 3 != 0) throw std::invalid_argument("surface_barrier: positions and faces are [n x 3]");
  if (step.size() != P.size()) throw std::invalid_argument("surface_barrier: the step (or the target) is [n x 3], as the positions");
  const auto n = static_cast<std::int64_t>(P.size() / 3);
  for (const std::int32_t v : F)
    if (v < 0 || v >= n) throw std::invalid_argument("surface_barrier: a face names a vertex the positions do not have");
  for (std::size_t f = 0; f < F.size(); f += 3)
    if (F[f] == F[f + 1] || F[f + 1] == F[f + 2] || F[f] == F[f + 2]) throw std::invalid_argument("surface_barrier: a face repeats a vertex");
  if (!(o.separation >= 0) || !std::isfinite(o.separation)) throw std::invalid_argument("surface_barrier: `separation` is a finite distance of 0 or more");
  if (!(o.share > 0 && o.share < 1)) throw std::invalid_argument("surface_barrier: `share` is between 0 and 1");
  if (!(o.least >= 0) || !std::isfinite(o.least)) throw std::invalid_argument("surface_barrier: `least` is a finite distance of 0 or more");
  if (!(o.reach >= 0) || !std::isfinite(o.reach) || (o.reach > 0 && !(o.reach > 2 * o.separation)))
    throw std::invalid_argument("surface_barrier: `reach` is 0 (its default) or above twice the separation");
  if (!(o.band >= 0 && o.band < 1)) throw std::invalid_argument("surface_barrier: `band` is a share of the separation, 0 or more and below 1");
  if (!(o.resolution >= 0) || !std::isfinite(o.resolution)) throw std::invalid_argument("surface_barrier: `resolution` is a finite distance of 0 or more");
  if (o.maxRounds < 0 || o.maxIterations < 1) throw std::invalid_argument("surface_barrier: `maxRounds` is 0 or more and `maxIterations` 1 or more");
  if (!o.surface.empty() && o.surface.size() != P.size() / 3) throw std::invalid_argument("surface_barrier: `surface` names one surface a vertex (or is empty)");
}

// one pair: kind 0 a point (q[0]) against a face (q[1..3]); kind 1 an edge (q[0], q[1]) against an edge (q[2], q[3])
struct Pair {
  std::array<std::int32_t, 4> q;
  std::uint8_t kind;
  double d0;                       // the pair's distance at the start (fixed: the rounds change the shares, not the start)
};

double distance(std::uint8_t kind, const std::array<V3, 4>& x) {
  if (kind == 0) {
    const V3 c = sm::closestOnTriangle(x[0], x[1], x[2], x[3]);
    return norm({x[0][0] - c[0], x[0][1] - c[1], x[0][2] - c[2]});
  }
  return std::sqrt(sm::segmentDistanceSquared(x[0], x[1], x[2], x[3]));
}

// the earliest time in [0, 1] the pair is known to keep above `floor` up to (1: all the way), by conservative advancement from distance d0
double advance(std::uint8_t kind, const std::array<V3, 4>& x, const std::array<V3, 4>& u, double bound, double d0, double floor, std::int64_t iterations) {
  if (!(bound > 0)) return 1;
  double t = 0, d = d0;
  for (std::int64_t it = 0; it < iterations; ++it) {
    if (!(d > floor)) return t;
    t += (d - floor) / bound;
    if (t >= 1) return 1;
    std::array<V3, 4> y;
    for (int k = 0; k < 4; ++k)
      for (int a = 0; a < 3; ++a) y[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)] = x[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)] + t * u[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)];
    d = distance(kind, y);
  }
  return t;
}

// the bound on how fast the pair's distance can fall: the closest points of the two sides are convex combinations of their vertices, so they move at a convex
// combination of the vertices' steps and their relative speed is at most the largest |u_i - u_j| over a vertex i of one side and j of the other (a point's side is
// itself: the point against a face's three, an edge's two against the other edge's two). Tighter than the mean-removed lengths summed (their triangle inequality)
// and it is zero for a pair whose vertices move alike.
double relativeMotion(std::uint8_t kind, const std::array<V3, 4>& u) {
  const auto between = [&](std::size_t i, std::size_t j) { return norm({u[i][0] - u[j][0], u[i][1] - u[j][1], u[i][2] - u[j][2]}); };
  if (kind == 0) return std::max({between(0, 1), between(0, 2), between(0, 3)});
  return std::max({between(0, 2), between(0, 3), between(1, 2), between(1, 3)});
}

// a pair further apart than `least` keeps at least `least`; a pair already closer keeps at least a millionth of `least` (so a pair started near contact and
// pulled together does not close tenfold a step down to rounding); a pair closer still does not close at all
constexpr double kTouching = 1e-6;
// `separation` is the pair's: the options' between two surfaces (or when no surfaces are told apart), 0 within one surface when they are (Options::surface)
// THE BAND (#455, #462): a pair with separation - width <= d0 <= separation, width = max(band separation, resolution), counts as at the separation and is not
// brought closer (its floor is its distance). Pairs pressed against the gap converge to the separation from above (each step closes a share of the room above
// it, so the room shrinks geometrically down to the rounding), so the floor must leave no room on either side of the separation: then whether such a pair
// counts as above the separation or in the band, decided by the last bits of its distance, does not decide whether it moves. The band is at least the
// resolution wide, so a pair at the separation that rounding takes below it stays in the band. RESOLUTION: a pair closer than it keeps its distance.
double floorOf(double d0, const Options& o, double separation, double reach, double least) {
  const double lower = separation - std::max(separation * o.band, o.resolution);
  double f = d0 > separation ? separation + (1 - o.share) * (d0 - separation) : (separation > 0 && d0 >= lower) ? d0 : (1 - o.share) * d0;
  if (d0 > least) f = std::max(f, least);
  else if (d0 > kTouching * least) f = std::max(f, kTouching * least);
  else f = d0;
  f = std::max(f, std::min(d0, o.resolution));
  return std::min(f, 0.5 * reach);
}

// the separation a pair keeps: the options', unless the surfaces are told apart (Options::surface) and its four vertices lie on one surface (then 0)
double separationOf(const Options& o, const std::array<std::int32_t, 4>& q) {
  if (o.surface.empty()) return o.separation;
  const std::int32_t s = o.surface[static_cast<std::size_t>(q[0])];
  return o.surface[static_cast<std::size_t>(q[1])] == s && o.surface[static_cast<std::size_t>(q[2])] == s && o.surface[static_cast<std::size_t>(q[3])] == s ? 0.0 : o.separation;
}

// the floor every share keeps, and the floor a pair stopped short is stopped at (above it), of a pair at distance d0 (computed where used: not stored in the pair list)
struct Floors { double accept, stop; };
Floors floorsOf(double d0, const Options& o, double separation, double reach, double least) {
  const double accept = floorOf(d0, o, separation, reach, least);
  return {accept, accept + kStopBack * (d0 - accept)};
}

// THE PAIR SEARCH. Each step costs, for m points, edges and faces (about 6 a vertex) and the step's reach r:
//   the grid      O(m) boxes and O(m c) memberships, c the cells a box covers (a box: the item swept by its whole step, inflated by half the floor a pair of it can have, at most r / 4 on each side, so two items
//                 that can come within r / 2 of each other, the largest floor, share a cell); one counting sort, cells of side r
//   the pairs     per MOVING item, the members of its cells of the partner kind (a point the faces, an edge the edges, a face the points), each pair tested once (in
//                 the first cell both boxes share; two moving items from one of them), so the cost follows the moving items, not every cell's members against each other
//                 (when more than half the items move, per cell, its points against its faces and its edges against its later edges, the same pairs):
//                 the box overlap, then the start distance; kept when it can come within its floor under ANY shares of the steps in [0, 1] (its distance less
//                 the largest fall of it, the most of max(|u_i|, |u_j|, |u_i - u_j|) over a vertex i of one side and j of the other); a pair whose four
//                 vertices do not move falls by nothing and is never kept
//   the rounds    each active pair's time on its path (conservative advancement), the shares lowered, only the pairs touching a lowered vertex tested again;
//                 every loop over pairs and items on the process's threads, the grid's counting sort the one serial pass
// Memory: the boxes and cell ranges (96 bytes an item), the memberships (4 bytes each) and the pairs (32 bytes each).
struct Grid {
  std::int32_t n = 0, ne = 0, nf = 0;
  std::vector<std::array<double, 6>> box;
  std::vector<std::uint8_t> moves;   // 1 where an item has a vertex with a step: a pair of two items that do not move is never kept
  std::vector<std::array<std::int64_t, 6>> range;
  std::array<std::int64_t, 3> cells{};
  std::vector<std::int64_t> start;
  std::vector<std::int32_t> member;
  std::int64_t key(std::int64_t i, std::int64_t j, std::int64_t k) const { return (i * cells[1] + j) * cells[2] + k; }
  bool overlap(std::int64_t a, std::int64_t b) const {
    const auto &x = box[static_cast<std::size_t>(a)], &y = box[static_cast<std::size_t>(b)];
    return x[0] <= y[3] && y[0] <= x[3] && x[1] <= y[4] && y[1] <= x[4] && x[2] <= y[5] && y[2] <= x[5];
  }
  std::int64_t firstShared(std::int64_t a, std::int64_t b) const {
    const auto &x = range[static_cast<std::size_t>(a)], &y = range[static_cast<std::size_t>(b)];
    return key(std::max(x[0], y[0]), std::max(x[1], y[1]), std::max(x[2], y[2]));
  }
};

Grid buildGrid(const std::vector<double>& P, const std::vector<std::int32_t>& F, const Topology& top, const std::vector<double>& step, double reach, double separation, double least,
               double share) {
  Grid g;
  g.n = static_cast<std::int32_t>(P.size() / 3);
  g.nf = static_cast<std::int32_t>(F.size() / 3);
  g.ne = static_cast<std::int32_t>(top.edges.size());
  const std::int64_t items = std::int64_t(g.n) + g.ne + g.nf;
  g.box.resize(static_cast<std::size_t>(items));
  g.moves.assign(static_cast<std::size_t>(items), 0);
  // an item's box is inflated by half of the floor any pair of it can have: a kept pair has d0 - sep < fall / share, so its floor is under
  // sep + ((1 - share) / share) fall + least, and fall (the most the pair's distance can fall) is under the sum of the two items' largest steps U; so the item takes
  // (sep + least) / 2 + ((1 - share) / share) U, and the two of a pair together cover the pair's floor. Capped at a quarter of the reach (no floor exceeds half of it).
  // An item that moves little (most of a surface near its target) has a small box: far fewer candidates than the one inflation for every item.
  const double c = (1 - share) / share;
  const double inf = std::numeric_limits<double>::infinity();
  const int threads = nxr::core::processThreads();
  nxr::core::forRanges(items, threads, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t i = begin; i < end; ++i) {
      auto& b = g.box[static_cast<std::size_t>(i)];
      b = {inf, inf, inf, -inf, -inf, -inf};
      double largest = 0;   // the item's largest step
      const auto grow = [&](std::int32_t v) {
        for (std::size_t a = 0; a < 3; ++a) {
          const double x = P[3 * static_cast<std::size_t>(v) + a], y = x + step[3 * static_cast<std::size_t>(v) + a];
          b[a] = std::min({b[a], x, y});
          b[3 + a] = std::max({b[3 + a], x, y});
        }
        largest = std::max(largest, norm(at(step, v)));
      };
      if (i < g.n) grow(static_cast<std::int32_t>(i));
      else if (i < g.n + g.ne) for (const std::int32_t v : top.edges[static_cast<std::size_t>(i - g.n)]) grow(v);
      else for (std::size_t k = 0; k < 3; ++k) grow(F[3 * static_cast<std::size_t>(i - g.n - g.ne) + k]);
      const double half = std::min(0.25 * reach, 0.5 * (separation + least) + c * largest);
      g.moves[static_cast<std::size_t>(i)] = largest > 0;
      for (std::size_t a = 0; a < 3; ++a) { b[a] -= half; b[3 + a] += half; }
    }
  });
  V3 lo{inf, inf, inf}, hi{-inf, -inf, -inf};
  for (const auto& b : g.box)
    for (std::size_t a = 0; a < 3; ++a) { lo[a] = std::min(lo[a], b[a]); hi[a] = std::max(hi[a], b[3 + a]); }
  double h = reach;
  const double volume = (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]);
  h = std::max(h, std::cbrt(volume / double(kMaxCells)));
  for (std::size_t a = 0; a < 3; ++a) g.cells[a] = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::floor((hi[a] - lo[a]) / h)) + 1);
  while (g.cells[0] * g.cells[1] * g.cells[2] > 2 * kMaxCells) {   // the rounding up of each axis can exceed the cap: coarser cells
    h *= 1.25;
    for (std::size_t a = 0; a < 3; ++a) g.cells[a] = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::floor((hi[a] - lo[a]) / h)) + 1);
  }
  const std::int64_t total = g.cells[0] * g.cells[1] * g.cells[2];
  const auto cellOf = [&](double v, std::size_t a) { return std::clamp<std::int64_t>(static_cast<std::int64_t>(std::floor((v - lo[a]) / h)), 0, g.cells[a] - 1); };
  g.range.resize(static_cast<std::size_t>(items));
  nxr::core::forRanges(items, threads, [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t i = begin; i < end; ++i)
      for (std::size_t a = 0; a < 3; ++a) {
        g.range[static_cast<std::size_t>(i)][a] = cellOf(g.box[static_cast<std::size_t>(i)][a], a);
        g.range[static_cast<std::size_t>(i)][3 + a] = cellOf(g.box[static_cast<std::size_t>(i)][3 + a], a);
      }
  });
  // counting sort of the items into the cells, in increasing item order within each cell (points, then edges, then faces)
  g.start.assign(static_cast<std::size_t>(total) + 1, 0);
  for (const auto& r : g.range)
    for (std::int64_t i = r[0]; i <= r[3]; ++i)
      for (std::int64_t j = r[1]; j <= r[4]; ++j)
        for (std::int64_t k = r[2]; k <= r[5]; ++k) ++g.start[static_cast<std::size_t>(g.key(i, j, k)) + 1];
  for (std::int64_t c = 0; c < total; ++c) g.start[static_cast<std::size_t>(c) + 1] += g.start[static_cast<std::size_t>(c)];
  g.member.resize(static_cast<std::size_t>(g.start.back()));
  std::vector<std::int64_t> fill(g.start.begin(), g.start.end() - 1);
  for (std::int64_t it = 0; it < items; ++it) {
    const auto& r = g.range[static_cast<std::size_t>(it)];
    for (std::int64_t i = r[0]; i <= r[3]; ++i)
      for (std::int64_t j = r[1]; j <= r[4]; ++j)
        for (std::int64_t k = r[2]; k <= r[5]; ++k) g.member[static_cast<std::size_t>(fill[static_cast<std::size_t>(g.key(i, j, k))]++)] = static_cast<std::int32_t>(it);
  }
  return g;
}

// the pair a point and a face, or two edges, as vertices
std::array<std::int32_t, 4> pairOf(const Grid& g, const std::vector<std::int32_t>& F, const Topology& top, std::int32_t a, std::int32_t b, std::uint8_t& kind) {
  if (a < g.n) { kind = 0; const std::size_t f = 3 * static_cast<std::size_t>(b - g.n - g.ne); return {a, F[f], F[f + 1], F[f + 2]}; }
  if (b < g.n) { kind = 0; const std::size_t f = 3 * static_cast<std::size_t>(a - g.n - g.ne); return {b, F[f], F[f + 1], F[f + 2]}; }
  kind = 1;
  const auto& ea = top.edges[static_cast<std::size_t>(a - g.n)];
  const auto& eb = top.edges[static_cast<std::size_t>(b - g.n)];
  return {ea[0], ea[1], eb[0], eb[1]};
}
// two items that form a pair: a point and a face it is not a vertex of, or two edges sharing no vertex
bool formPair(const Grid& g, const std::vector<std::int32_t>& F, const Topology& top, std::int32_t a, std::int32_t b) {
  const bool pa = a < g.n, pb = b < g.n, fa = a >= g.n + g.ne, fb = b >= g.n + g.ne;
  if (pa && fb) { const std::size_t f = 3 * static_cast<std::size_t>(b - g.n - g.ne); return F[f] != a && F[f + 1] != a && F[f + 2] != a; }
  if (pb && fa) { const std::size_t f = 3 * static_cast<std::size_t>(a - g.n - g.ne); return F[f] != b && F[f + 1] != b && F[f + 2] != b; }
  if (!pa && !pb && !fa && !fb) {
    const auto& ea = top.edges[static_cast<std::size_t>(a - g.n)];
    const auto& eb = top.edges[static_cast<std::size_t>(b - g.n)];
    return ea[0] != eb[0] && ea[0] != eb[1] && ea[1] != eb[0] && ea[1] != eb[1];
  }
  return false;
}

// a pair kept when, under any shares of the steps, it can come within its floor
struct alignas(64) Count { std::int64_t exact = 0, candidates = 0; };
struct Consider {
  const std::vector<double>& P;
  const std::vector<double>& step;
  const Options& o;
  double reach, least;
  std::vector<Count>& counts;   // each worker's own, so that counting costs no sharing between threads
  void operator()(std::uint8_t kind, const std::array<std::int32_t, 4>& q, std::int64_t worker, std::vector<Pair>& into) const {
    // the closest points' relative displacement is a convex sum of s_i u_i - s_j u_j over a vertex i of one side and j of the other, and for shares in [0, 1]
    // each is at most max(|u_i|, |u_j|, |u_i - u_j|)
    std::array<V3, 4> u;
    for (std::size_t k = 0; k < 4; ++k) u[k] = at(step, q[k]);
    const auto most = [&](std::size_t i, std::size_t j) {
      return std::max({norm(u[i]), norm(u[j]), norm({u[i][0] - u[j][0], u[i][1] - u[j][1], u[i][2] - u[j][2]})});
    };
    const double fall = kind == 0 ? std::max({most(0, 1), most(0, 2), most(0, 3)}) : std::max({most(0, 2), most(0, 3), most(1, 2), most(1, 3)});
    if (!(fall > 0)) return;   // none of its vertices moves
    std::array<V3, 4> x;
    for (std::size_t k = 0; k < 4; ++k) x[k] = at(P, q[k]);
    ++counts[static_cast<std::size_t>(worker)].exact;
    const double d0 = distance(kind, x);
    if (!(d0 > 0)) return;   // touching or crossing at the start: nothing a limit on the step can keep
    if (!(d0 - fall < floorOf(d0, o, separationOf(o, q), reach, least))) return;
    into.push_back({q, kind, d0});
  }
};

// f(i) for i in [0, n) on the process's threads in small work units: each worker takes the next `unit` items from one shared counter until none are left. A surface's
// pairs crowd into a few cells and a few stretches of the pair list, and a fixed share of the items for each worker (contiguous or inUnits) left one worker with most
// of the work; units this small even the load out whatever the crowding, and a unit of tens of items keeps the counter's traffic negligible next to an item's own cost.
template <class Item>
std::vector<Item> inUnits(std::int64_t n, std::int64_t unit, const std::function<void(std::int64_t i, std::int64_t worker, std::vector<Item>& into)>& f) {
  const std::int64_t workers = std::max(1, nxr::core::processThreads());
  std::vector<std::vector<Item>> found(static_cast<std::size_t>(workers));
  std::atomic<std::int64_t> next{0};
  nxr::core::forRanges(workers, static_cast<int>(workers), [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t w = begin; w < end; ++w)
      for (;;) {
        const std::int64_t from = next.fetch_add(unit, std::memory_order_relaxed);
        if (from >= n) break;
        for (std::int64_t i = from, stop = std::min(n, from + unit); i < stop; ++i) f(i, w, found[static_cast<std::size_t>(w)]);
      }
  });
  std::vector<Item> out;
  for (auto& part : found) out.insert(out.end(), part.begin(), part.end());
  return out;
}

// every pair of the grid with a moving item, each in the first cell both boxes share, found from its moving items: each moving item against the members of its own cells
// (a point against the faces, an edge against the edges, a face against the points); a pair of two moving items is taken from one of them (the point of a point and a face,
// the lower of two edges). A pair of two items that do not move is never kept, so the items that do not move are only looked at as partners: the work is that of the moving
// items' cells, not of every cell's members against each other.
// When most items move, each cell's members against each other instead (cellPairs): a pair of two moving items is then visited once, not from both.
std::vector<Pair> cellPairs(const Grid& g, const std::vector<std::int32_t>& F, const Topology& top, const Consider& consider);
std::vector<Pair> allPairs(const Grid& g, const std::vector<std::int32_t>& F, const Topology& top, const Consider& consider) {
  std::vector<std::int32_t> moving;
  for (std::size_t i = 0; i < g.moves.size(); ++i)
    if (g.moves[i]) moving.push_back(static_cast<std::int32_t>(i));
  if (2 * moving.size() > g.moves.size()) return cellPairs(g, F, top, consider);
  const std::int32_t edges = g.n, faces = g.n + g.ne, items = g.n + g.ne + g.nf;
  return inUnits<Pair>(static_cast<std::int64_t>(moving.size()), kItemUnit, [&](std::int64_t k, std::int64_t worker, std::vector<Pair>& mine) {
    const std::int32_t a = moving[static_cast<std::size_t>(k)];
    const bool point = a < edges, edge = !point && a < faces;
    const std::int32_t lo = point ? faces : edge ? edges : 0, hi = point ? items : edge ? faces : edges;   // the partners' kind: the faces, the edges, the points
    const auto& r = g.range[static_cast<std::size_t>(a)];
    const auto first = g.member.begin();
    for (std::int64_t i = r[0]; i <= r[3]; ++i)
      for (std::int64_t j = r[1]; j <= r[4]; ++j)
        for (std::int64_t l = r[2]; l <= r[5]; ++l) {
          const std::int64_t c = g.key(i, j, l);
          const auto s0 = first + g.start[static_cast<std::size_t>(c)], e0 = first + g.start[static_cast<std::size_t>(c) + 1];
          const auto from = std::lower_bound(s0, e0, lo), to = std::lower_bound(from, e0, hi);   // a cell's members are in increasing item order
          for (auto it = from; it != to; ++it) {
            const std::int32_t b = *it;
            if (g.moves[static_cast<std::size_t>(b)] && (edge ? b < a : !point)) continue;   // two moving items: found from the other one
            if (!formPair(g, F, top, a, b) || !g.overlap(a, b) || g.firstShared(a, b) != c) continue;
            std::uint8_t kind = 0;
            const std::array<std::int32_t, 4> q = pairOf(g, F, top, std::min(a, b), std::max(a, b), kind);
            ++consider.counts[static_cast<std::size_t>(worker)].candidates;
            consider(kind, q, worker, mine);
          }
        }
  });
}

// every pair of the grid, each in the first cell both boxes share: per cell, its points against its faces and its edges against its later edges
std::vector<Pair> cellPairs(const Grid& g, const std::vector<std::int32_t>& F, const Topology& top, const Consider& consider) {
  return inUnits<Pair>(static_cast<std::int64_t>(g.start.size()) - 1, kCellUnit, [&](std::int64_t c, std::int64_t worker, std::vector<Pair>& mine) {
    const std::int64_t s0 = g.start[static_cast<std::size_t>(c)], e0 = g.start[static_cast<std::size_t>(c) + 1];
    // the members of a cell are in increasing item order: its points, then its edges, then its faces
    const auto first = g.member.begin();
    const std::int64_t edgesFrom = std::lower_bound(first + s0, first + e0, g.n) - first;
    const std::int64_t facesFrom = std::lower_bound(first + edgesFrom, first + e0, g.n + g.ne) - first;
    const auto test = [&](std::int32_t a, std::int32_t b) {
      if (!(g.moves[static_cast<std::size_t>(a)] | g.moves[static_cast<std::size_t>(b)])) return;
      if (!formPair(g, F, top, a, b) || !g.overlap(a, b) || g.firstShared(a, b) != c) return;
      std::uint8_t kind = 0;
      const std::array<std::int32_t, 4> q = pairOf(g, F, top, a, b, kind);
      ++consider.counts[static_cast<std::size_t>(worker)].candidates;
      consider(kind, q, worker, mine);
    };
    for (std::int64_t i = s0; i < edgesFrom; ++i)          // a point against the faces
      for (std::int64_t j = facesFrom; j < e0; ++j) test(g.member[static_cast<std::size_t>(i)], g.member[static_cast<std::size_t>(j)]);
    for (std::int64_t i = edgesFrom; i < facesFrom; ++i)   // an edge against the later edges
      for (std::int64_t j = i + 1; j < facesFrom; ++j) test(g.member[static_cast<std::size_t>(i)], g.member[static_cast<std::size_t>(j)]);
  });
}

// the rounds: each active pair's time on the shares' path; the shares lowered (each vertex the least its pairs allow); the pairs touching a lowered vertex tested
// again; after `maxRounds` the vertices of unresolved pairs held still. Returns the rounds run.
std::int64_t rounds(const std::vector<double>& P, const std::vector<double>& step, const std::vector<Pair>& pairs, std::vector<double>& s, const Options& o, double reach, double least) {
  const std::size_t n = s.size();
  const int threads = nxr::core::processThreads();
  std::vector<std::uint8_t> active(pairs.size(), 1);
  std::vector<std::uint8_t> changed(n, 0);
  for (std::int64_t round = 0;; ++round) {
    const bool hold = round >= o.maxRounds;
    // (vertex, share) proposed by the unresolved pairs
    const std::vector<std::pair<std::int32_t, double>> lower = inUnits<std::pair<std::int32_t, double>>(
        static_cast<std::int64_t>(pairs.size()), kPairUnit, [&](std::int64_t p, std::int64_t, std::vector<std::pair<std::int32_t, double>>& mine) {
          if (!active[static_cast<std::size_t>(p)]) return;
          const Pair& pr = pairs[static_cast<std::size_t>(p)];
          std::array<V3, 4> x, u;
          for (std::size_t k = 0; k < 4; ++k) {
            x[k] = at(P, pr.q[k]);
            const double share = s[static_cast<std::size_t>(pr.q[k])];
            for (std::size_t a = 0; a < 3; ++a) u[k][a] = share * step[3 * static_cast<std::size_t>(pr.q[k]) + a];
          }
          const double d0 = pr.d0;
          const double bound = relativeMotion(pr.kind, u);
          const Floors floors = floorsOf(d0, o, separationOf(o, pr.q), reach, least);
          const double accepted = advance(pr.kind, x, u, bound, d0, floors.accept, o.maxIterations);
          const double t = accepted >= 1 ? 1.0 : advance(pr.kind, x, u, bound, d0, floors.stop, o.maxIterations);
          if (t < 1)
            for (const std::int32_t v : pr.q) mine.emplace_back(v, hold ? 0.0 : s[static_cast<std::size_t>(v)] * t);
        });
    if (lower.empty()) return round + 1;
    std::fill(changed.begin(), changed.end(), 0);
    for (const auto& [v, value] : lower) {
      const auto w = static_cast<std::size_t>(v);
      if (value < s[w]) { s[w] = value; changed[w] = 1; }
    }
    // the pairs touching a changed vertex are tested again; the others keep their path
    nxr::core::forRanges(static_cast<std::int64_t>(pairs.size()), threads, [&](std::int64_t begin, std::int64_t end) {
      for (std::int64_t p = begin; p < end; ++p) {
        const auto& q = pairs[static_cast<std::size_t>(p)].q;
        active[static_cast<std::size_t>(p)] = changed[static_cast<std::size_t>(q[0])] || changed[static_cast<std::size_t>(q[1])] || changed[static_cast<std::size_t>(q[2])] ||
                                              changed[static_cast<std::size_t>(q[3])];
      }
    });
  }
}

Limited limit(const std::vector<double>& P, const std::vector<std::int32_t>& F, const Topology& top, const std::vector<double>& step, const Options& o) {
  const std::size_t n = P.size() / 3;
  const double reach = o.reach > 0 ? o.reach : 2 * o.separation + top.meanEdge;
  const double least = o.least > 0 ? o.least : 1e-3 * top.meanEdge;
  Limited out;
  out.scale.assign(n, 1.0);
  out.step = step;
  if (n == 0 || F.empty() || !(reach > 0)) return out;
  std::vector<double>& s = out.scale;
  const auto seconds = [](std::chrono::steady_clock::time_point from) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count(); };
  auto t0 = std::chrono::steady_clock::now();
  const Grid grid = buildGrid(P, F, top, step, reach, o.separation, std::max(least, o.resolution), o.share);   // the whole step's boxes hold every share of it (a floor up to the resolution too)
  out.gridSeconds = seconds(t0);
  t0 = std::chrono::steady_clock::now();
  std::vector<Count> counts(static_cast<std::size_t>(std::max(1, nxr::core::processThreads())));
  const std::vector<Pair> pairs = allPairs(grid, F, top, Consider{P, step, o, reach, least, counts});
  out.pairSeconds = seconds(t0);
  for (const Count& c : counts) { out.exactDistances += c.exact; out.candidates += c.candidates; }
  t0 = std::chrono::steady_clock::now();
  out.rounds = rounds(P, step, pairs, s, o, reach, least);
  out.roundSeconds = seconds(t0);
  out.pairs = static_cast<std::int64_t>(pairs.size());
  for (std::size_t v = 0; v < n; ++v) {
    for (std::size_t a = 0; a < 3; ++a) out.step[3 * v + a] = s[v] * step[3 * v + a];
    if (s[v] == 0 && (step[3 * v] != 0 || step[3 * v + 1] != 0 || step[3 * v + 2] != 0)) ++out.held;
  }
  return out;
}

}  // namespace

Limited limitStep(const std::vector<double>& positions, const std::vector<std::int32_t>& faces, const std::vector<double>& step, const Options& options) {
  check(positions, faces, step, options);
  return limit(positions, faces, topology(positions, faces), step, options);
}

Flowed flowToward(const std::vector<double>& positions, const std::vector<std::int32_t>& faces, const std::vector<double>& target, const Flow& flow) {
  check(positions, faces, target, flow.barrier);
  if (!(flow.stepShare > 0) || !std::isfinite(flow.stepShare)) throw std::invalid_argument("flowToward: `stepShare` is above 0");
  if (!(flow.tolerance > 0) || !std::isfinite(flow.tolerance)) throw std::invalid_argument("flowToward: `tolerance` is above 0");
  if (!(flow.moveTolerance > 0) || !std::isfinite(flow.moveTolerance)) throw std::invalid_argument("flowToward: `moveTolerance` is above 0");
  if (flow.maxSteps < 0) throw std::invalid_argument("flowToward: `maxSteps` is 0 or more");
  if (flow.stallSteps < 0) throw std::invalid_argument("flowToward: `stallSteps` is 0 or more (0: off)");
  const Topology top = topology(positions, faces);
  const std::size_t n = positions.size() / 3;
  const double cap = flow.stepShare * top.meanEdge, near = flow.tolerance * top.meanEdge, still = flow.moveTolerance * top.meanEdge;
  Flowed out;
  out.positions = positions;
  std::vector<double>& x = out.positions;
  std::vector<double> step(x.size());
  std::vector<std::uint8_t> whole(n);
  const auto left = [&](std::size_t v) {
    return norm({target[3 * v] - x[3 * v], target[3 * v + 1] - x[3 * v + 1], target[3 * v + 2] - x[3 * v + 2]});
  };
  std::int64_t bestReached = -1, lastBest = 0;
  for (; out.steps < flow.maxSteps; ++out.steps) {
    double largest = 0;
    std::int64_t atInput = 0;
    for (std::size_t v = 0; v < n; ++v) {
      const double l = left(v);
      largest = std::max(largest, l);
      if (l <= near) ++atInput;
      const double factor = l > cap ? cap / l : 1.0;
      whole[v] = l <= cap;
      for (std::size_t a = 0; a < 3; ++a) step[3 * v + a] = factor * (target[3 * v + a] - x[3 * v + a]);
    }
    if (largest <= near) { out.settled = true; break; }
    if (atInput > bestReached) { bestReached = atInput; lastBest = out.steps; }
    else if (flow.stallSteps > 0 && out.steps - lastBest >= flow.stallSteps) { out.stalled = true; break; }
    const Limited allowed = limit(x, faces, top, step, flow.barrier);
    out.held = allowed.held;
    out.gridSeconds += allowed.gridSeconds;
    out.pairSeconds += allowed.pairSeconds;
    out.roundSeconds += allowed.roundSeconds;
    double moved = 0;
    for (std::size_t v = 0; v < n; ++v) {
      if (whole[v] && allowed.scale[v] == 1) {
        for (std::size_t a = 0; a < 3; ++a) x[3 * v + a] = target[3 * v + a];
        moved = std::max(moved, norm({step[3 * v], step[3 * v + 1], step[3 * v + 2]}));
        continue;
      }
      for (std::size_t a = 0; a < 3; ++a) x[3 * v + a] += allowed.step[3 * v + a];
      moved = std::max(moved, allowed.scale[v] * norm({step[3 * v], step[3 * v + 1], step[3 * v + 2]}));
    }
    out.largestMove = moved;
    if (moved <= still) { ++out.steps; out.settled = true; break; }
  }
  out.reached = 0;
  out.largestLeft = 0;
  for (std::size_t v = 0; v < n; ++v) {
    const double l = left(v);
    out.largestLeft = std::max(out.largestLeft, l);
    if (l <= near) ++out.reached;
  }
  return out;
}

}  // namespace nxr::geometry::surface_barrier
