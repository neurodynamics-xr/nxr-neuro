// nxr::geometry::surface_barrier — see nxr/geometry/surface_barrier.h.
#include "nxr/geometry/surface_barrier.h"

#include "nxr/core/parallel.h"
#include "nxr/geometry/surface_measures.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace nxr::geometry::surface_barrier {

namespace sm = nxr::geometry::surface_measures;

namespace {

using V3 = std::array<double, 3>;

constexpr std::int64_t kMaxCells = std::int64_t(1) << 22;   // the grid's cells at most (a count and a start each)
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
  if (o.maxRounds < 0 || o.maxIterations < 1) throw std::invalid_argument("surface_barrier: `maxRounds` is 0 or more and `maxIterations` 1 or more");
}

// one pair: kind 0 a point (q[0]) against a face (q[1..3]); kind 1 an edge (q[0], q[1]) against an edge (q[2], q[3])
struct Pair {
  std::array<std::int32_t, 4> q;
  std::uint8_t kind;
  double floorAccept, floorStop;   // the floor every share keeps; the floor a pair stopped short is stopped at (above it)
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

// the pair's motion less its mean (distances do not change under a common translation) and the bound on how fast its distance can fall
double relativeMotion(std::uint8_t kind, std::array<V3, 4>& u) {
  V3 mean{0, 0, 0};
  for (const V3& m : u)
    for (int a = 0; a < 3; ++a) mean[static_cast<std::size_t>(a)] += 0.25 * m[static_cast<std::size_t>(a)];
  std::array<double, 4> length{};
  for (std::size_t k = 0; k < 4; ++k) {
    for (int a = 0; a < 3; ++a) u[k][static_cast<std::size_t>(a)] -= mean[static_cast<std::size_t>(a)];
    length[k] = norm(u[k]);
  }
  if (kind == 0) return length[0] + std::max({length[1], length[2], length[3]});
  return std::max(length[0], length[1]) + std::max(length[2], length[3]);
}

// a pair further apart than `least` keeps at least `least`; a pair already closer keeps at least a millionth of `least` (so a pair started near contact and
// pulled together does not close tenfold a step down to rounding); a pair closer still does not close at all
constexpr double kTouching = 1e-6;
double floorOf(double d0, const Options& o, double reach, double least) {
  double f = d0 > o.separation ? o.separation + (1 - o.share) * (d0 - o.separation) : (1 - o.share) * d0;
  if (d0 > least) f = std::max(f, least);
  else if (d0 > kTouching * least) f = std::max(f, kTouching * least);
  else f = d0;
  return std::min(f, 0.5 * reach);
}

// the candidate pairs: from a dense grid of the swept boxes (inflated by half the reach) of the points, edges and faces, each pair tested once, in the first
// cell the two boxes share; kept when it could come within its floor under any shares of the steps (its start distance less the largest fall of its distance
// is below the floor)
std::vector<Pair> candidates(const std::vector<double>& P, const std::vector<std::int32_t>& F, const Topology& top, const std::vector<double>& step, const Options& o,
                             double reach, double least) {
  const auto n = static_cast<std::int32_t>(P.size() / 3);
  const auto nf = static_cast<std::int32_t>(F.size() / 3);
  const auto ne = static_cast<std::int32_t>(top.edges.size());
  // the boxes: points, then edges, then faces
  const std::int64_t items = std::int64_t(n) + ne + nf;
  std::vector<std::array<double, 6>> box(static_cast<std::size_t>(items));
  const double half = 0.5 * reach;
  const auto grow = [&](std::array<double, 6>& b, std::int32_t v) {
    for (std::size_t a = 0; a < 3; ++a) {
      const double x = P[3 * static_cast<std::size_t>(v) + a], y = x + step[3 * static_cast<std::size_t>(v) + a];
      b[a] = std::min({b[a], x - half, y - half});
      b[3 + a] = std::max({b[3 + a], x + half, y + half});
    }
  };
  const double inf = std::numeric_limits<double>::infinity();
  for (std::int64_t i = 0; i < items; ++i) {
    auto& b = box[static_cast<std::size_t>(i)];
    b = {inf, inf, inf, -inf, -inf, -inf};
    if (i < n) grow(b, static_cast<std::int32_t>(i));
    else if (i < n + ne) for (const std::int32_t v : top.edges[static_cast<std::size_t>(i - n)]) grow(b, v);
    else for (std::size_t k = 0; k < 3; ++k) grow(b, F[3 * static_cast<std::size_t>(i - n - ne) + k]);
  }
  V3 lo{inf, inf, inf}, hi{-inf, -inf, -inf};
  for (const auto& b : box)
    for (std::size_t a = 0; a < 3; ++a) { lo[a] = std::min(lo[a], b[a]); hi[a] = std::max(hi[a], b[3 + a]); }
  double h = reach;
  const double volume = (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]);
  h = std::max(h, std::cbrt(volume / double(kMaxCells)));
  std::array<std::int64_t, 3> cells{};
  for (std::size_t a = 0; a < 3; ++a) cells[a] = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::floor((hi[a] - lo[a]) / h)) + 1);
  while (cells[0] * cells[1] * cells[2] > 2 * kMaxCells) {   // the rounding up of each axis can exceed the cap: coarser cells
    h *= 1.25;
    for (std::size_t a = 0; a < 3; ++a) cells[a] = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::floor((hi[a] - lo[a]) / h)) + 1);
  }
  const std::int64_t total = cells[0] * cells[1] * cells[2];
  const auto cellOf = [&](double v, std::size_t a) { return std::clamp<std::int64_t>(static_cast<std::int64_t>(std::floor((v - lo[a]) / h)), 0, cells[a] - 1); };
  std::vector<std::array<std::int64_t, 6>> range(static_cast<std::size_t>(items));
  for (std::int64_t i = 0; i < items; ++i)
    for (std::size_t a = 0; a < 3; ++a) {
      range[static_cast<std::size_t>(i)][a] = cellOf(box[static_cast<std::size_t>(i)][a], a);
      range[static_cast<std::size_t>(i)][3 + a] = cellOf(box[static_cast<std::size_t>(i)][3 + a], a);
    }
  const auto key = [&](std::int64_t i, std::int64_t j, std::int64_t k) { return (i * cells[1] + j) * cells[2] + k; };
  // counting sort of the items into the cells
  std::vector<std::int64_t> start(static_cast<std::size_t>(total) + 1, 0);
  for (const auto& r : range)
    for (std::int64_t i = r[0]; i <= r[3]; ++i)
      for (std::int64_t j = r[1]; j <= r[4]; ++j)
        for (std::int64_t k = r[2]; k <= r[5]; ++k) ++start[static_cast<std::size_t>(key(i, j, k)) + 1];
  for (std::int64_t c = 0; c < total; ++c) start[static_cast<std::size_t>(c) + 1] += start[static_cast<std::size_t>(c)];
  std::vector<std::int32_t> member(static_cast<std::size_t>(start.back()));
  {
    std::vector<std::int64_t> fill(start.begin(), start.end() - 1);
    for (std::int64_t it = 0; it < items; ++it) {   // in increasing item order: points, then edges, then faces, within each cell
      const auto& r = range[static_cast<std::size_t>(it)];
      for (std::int64_t i = r[0]; i <= r[3]; ++i)
        for (std::int64_t j = r[1]; j <= r[4]; ++j)
          for (std::int64_t k = r[2]; k <= r[5]; ++k) member[static_cast<std::size_t>(fill[static_cast<std::size_t>(key(i, j, k))]++)] = static_cast<std::int32_t>(it);
    }
  }
  const auto overlap = [&](std::int64_t a, std::int64_t b) {
    const auto &x = box[static_cast<std::size_t>(a)], &y = box[static_cast<std::size_t>(b)];
    return x[0] <= y[3] && y[0] <= x[3] && x[1] <= y[4] && y[1] <= x[4] && x[2] <= y[5] && y[2] <= x[5];
  };
  const auto firstShared = [&](std::int64_t a, std::int64_t b) {
    const auto &x = range[static_cast<std::size_t>(a)], &y = range[static_cast<std::size_t>(b)];
    return key(std::max(x[0], y[0]), std::max(x[1], y[1]), std::max(x[2], y[2]));
  };
  const auto vertexStep = [&](std::int32_t v) { return V3{step[3 * static_cast<std::size_t>(v)], step[3 * static_cast<std::size_t>(v) + 1], step[3 * static_cast<std::size_t>(v) + 2]}; };
  std::vector<Pair> out;
  std::mutex joined;
  nxr::core::forRanges(total, nxr::core::processThreads(), [&](std::int64_t begin, std::int64_t end) {
    std::vector<Pair> mine;
    const auto consider = [&](std::uint8_t kind, const std::array<std::int32_t, 4>& q) {
      std::array<V3, 4> x, u;
      for (std::size_t k = 0; k < 4; ++k) { x[k] = at(P, q[k]); u[k] = vertexStep(q[k]); }
      const double d0 = distance(kind, x);
      if (!(d0 > 0)) return;   // touching or crossing at the start: nothing a limit on the step can keep
      const double floorAccept = floorOf(d0, o, reach, least);
      // the largest fall of the distance for ANY shares of the steps in [0, 1] (the motion less its mean bounds it only for equal shares: two banks moving
      // together may part when one is stopped)
      std::array<double, 4> length{};
      for (std::size_t k = 0; k < 4; ++k) length[k] = norm(u[k]);
      const double fall = kind == 0 ? length[0] + std::max({length[1], length[2], length[3]}) : std::max(length[0], length[1]) + std::max(length[2], length[3]);
      if (!(d0 - fall < floorAccept)) return;
      mine.push_back({q, kind, floorAccept, floorAccept + kStopBack * (d0 - floorAccept)});
    };
    for (std::int64_t c = begin; c < end; ++c) {
      const std::int64_t s = start[static_cast<std::size_t>(c)], e = start[static_cast<std::size_t>(c) + 1];
      for (std::int64_t i = s; i < e; ++i) {
        const std::int32_t a = member[static_cast<std::size_t>(i)];
        if (a < n) {   // a point against every face in the cell
          for (std::int64_t j = s; j < e; ++j) {
            const std::int32_t b = member[static_cast<std::size_t>(j)];
            if (b < n + ne) continue;
            const std::size_t f = 3 * static_cast<std::size_t>(b - n - ne);
            if (F[f] == a || F[f + 1] == a || F[f + 2] == a) continue;
            if (!overlap(a, b) || firstShared(a, b) != c) continue;
            consider(0, {a, F[f], F[f + 1], F[f + 2]});
          }
        } else if (a < n + ne) {   // an edge against every later edge in the cell
          const auto& ea = top.edges[static_cast<std::size_t>(a - n)];
          for (std::int64_t j = i + 1; j < e; ++j) {
            const std::int32_t b = member[static_cast<std::size_t>(j)];
            if (b >= n + ne) break;
            const auto& eb = top.edges[static_cast<std::size_t>(b - n)];
            if (ea[0] == eb[0] || ea[0] == eb[1] || ea[1] == eb[0] || ea[1] == eb[1]) continue;
            if (!overlap(a, b) || firstShared(a, b) != c) continue;
            consider(1, {ea[0], ea[1], eb[0], eb[1]});
          }
        }
      }
    }
    const std::lock_guard<std::mutex> lock(joined);
    out.insert(out.end(), mine.begin(), mine.end());
  });
  return out;
}

Limited limit(const std::vector<double>& P, const std::vector<std::int32_t>& F, const Topology& top, const std::vector<double>& step, const Options& o) {
  const std::size_t n = P.size() / 3;
  const double reach = o.reach > 0 ? o.reach : 2 * o.separation + top.meanEdge;
  const double least = o.least > 0 ? o.least : 1e-3 * top.meanEdge;
  Limited out;
  out.scale.assign(n, 1.0);
  out.step = step;
  if (n == 0 || F.empty() || !(reach > 0)) return out;
  const std::vector<Pair> pairs = candidates(P, F, top, step, o, reach, least);
  out.pairs = static_cast<std::int64_t>(pairs.size());
  std::vector<double>& s = out.scale;
  std::vector<std::uint8_t> active(pairs.size(), 1), changed(n, 0);
  std::vector<double> time(pairs.size(), 1.0);
  const int threads = nxr::core::processThreads();
  for (std::int64_t round = 0;; ++round) {
    // each active pair's time on the shares' path: 1 when it keeps its accepting floor all the way, else the time it is stopped at
    nxr::core::forRanges(static_cast<std::int64_t>(pairs.size()), threads, [&](std::int64_t begin, std::int64_t end) {
      for (std::int64_t p = begin; p < end; ++p) {
        if (!active[static_cast<std::size_t>(p)]) continue;
        const Pair& pr = pairs[static_cast<std::size_t>(p)];
        std::array<V3, 4> x, u;
        for (std::size_t k = 0; k < 4; ++k) {
          x[k] = at(P, pr.q[k]);
          const double share = s[static_cast<std::size_t>(pr.q[k])];
          for (std::size_t a = 0; a < 3; ++a) u[k][a] = share * step[3 * static_cast<std::size_t>(pr.q[k]) + a];
        }
        const double d0 = distance(pr.kind, x);
        const double bound = relativeMotion(pr.kind, u);
        const double accepted = advance(pr.kind, x, u, bound, d0, pr.floorAccept, o.maxIterations);
        time[static_cast<std::size_t>(p)] = accepted >= 1 ? 1.0 : advance(pr.kind, x, u, bound, d0, pr.floorStop, o.maxIterations);
      }
    });
    out.rounds = round + 1;
    std::fill(changed.begin(), changed.end(), 0);
    bool unresolved = false;
    const bool hold = round >= o.maxRounds;
    std::vector<double> next = s;
    for (std::size_t p = 0; p < pairs.size(); ++p) {
      if (!active[p] || time[p] >= 1) continue;
      unresolved = true;
      for (const std::int32_t v : pairs[p].q) {
        const auto w = static_cast<std::size_t>(v);
        const double value = hold ? 0.0 : s[w] * time[p];
        if (value < next[w]) { next[w] = value; changed[w] = 1; }
      }
    }
    if (!unresolved) break;
    s.swap(next);
    // the pairs touching a changed vertex are tested again; the others keep their path
    for (std::size_t p = 0; p < pairs.size(); ++p) {
      const auto& q = pairs[p].q;
      active[p] = changed[static_cast<std::size_t>(q[0])] || changed[static_cast<std::size_t>(q[1])] || changed[static_cast<std::size_t>(q[2])] || changed[static_cast<std::size_t>(q[3])];
    }
  }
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
  if (flow.maxSteps < 0) throw std::invalid_argument("flowToward: `maxSteps` is 0 or more");
  const Topology top = topology(positions, faces);
  const std::size_t n = positions.size() / 3;
  const double cap = flow.stepShare * top.meanEdge, near = flow.tolerance * top.meanEdge;
  Flowed out;
  out.positions = positions;
  std::vector<double>& x = out.positions;
  std::vector<double> step(x.size());
  std::vector<std::uint8_t> whole(n);
  const auto left = [&](std::size_t v) {
    return norm({target[3 * v] - x[3 * v], target[3 * v + 1] - x[3 * v + 1], target[3 * v + 2] - x[3 * v + 2]});
  };
  for (; out.steps < flow.maxSteps; ++out.steps) {
    double largest = 0;
    for (std::size_t v = 0; v < n; ++v) {
      const double l = left(v);
      largest = std::max(largest, l);
      const double factor = l > cap ? cap / l : 1.0;
      whole[v] = l <= cap;
      for (std::size_t a = 0; a < 3; ++a) step[3 * v + a] = factor * (target[3 * v + a] - x[3 * v + a]);
    }
    if (largest <= near) break;
    const Limited allowed = limit(x, faces, top, step, flow.barrier);
    out.held = allowed.held;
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
    if (moved <= near) { ++out.steps; break; }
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
