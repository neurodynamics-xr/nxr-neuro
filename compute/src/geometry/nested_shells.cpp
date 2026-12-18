// nxr::geometry::nested_shells — see nxr/geometry/nested_shells.h.
#include "nxr/geometry/nested_shells.h"

#include "nxr/core/parallel.h"
#include "nxr/geometry/homology.h"
#include "nxr/geometry/surface_measures.h"
#include "nxr/geometry/surface_repair.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace nxr::geometry::nested_shells {

namespace sm = nxr::geometry::surface_measures;
namespace sr = nxr::geometry::surface_repair;

namespace {

using V3 = std::array<double, 3>;

constexpr double kSide = 1e-6;   // a vertex counts as within the gap when it is not `gap` away by more than this (the prototype's tolerance, in the positions' unit)

void checkShell(const Shell& s, const std::string& who) {
  if (s.positions.size() % 3 != 0 || s.faces.size() % 3 != 0) throw std::invalid_argument("nested_shells: " + who + ": positions and faces are [n x 3]");
  if (s.faces.empty()) throw std::invalid_argument("nested_shells: " + who + " has no face");
  const auto n = static_cast<std::int32_t>(s.positions.size() / 3);
  for (std::int32_t f : s.faces)
    if (f < 0 || f >= n) throw std::invalid_argument("nested_shells: " + who + ": a face names a vertex the positions do not have");
}

void checkShells(const std::vector<Shell>& shells, const std::vector<double>& gaps, const char* what) {
  if (shells.size() < 2) throw std::invalid_argument(std::string("nested_shells: ") + what + " takes at least two shells");
  for (std::size_t i = 0; i < shells.size(); ++i) checkShell(shells[i], "shell " + std::to_string(i));
  if (gaps.size() != shells.size() - 1)
    throw std::invalid_argument(std::string("nested_shells: ") + what + " takes one gap for each neighbouring pair (" + std::to_string(shells.size() - 1) + " for " + std::to_string(shells.size()) +
                                " shells), not " + std::to_string(gaps.size()));
  for (const double g : gaps)
    if (!(g > 0) || !std::isfinite(g)) throw std::invalid_argument(std::string("nested_shells: ") + what + ": a gap is a positive distance");
}

std::int64_t ones(const std::vector<std::uint8_t>& v) { return std::count(v.begin(), v.end(), std::uint8_t(1)); }

std::uint64_t edgeKey(std::int32_t a, std::int32_t b) {
  if (a > b) std::swap(a, b);
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32) | static_cast<std::uint32_t>(b);
}

// each distinct edge once, as the key: faces on it counted
std::unordered_map<std::uint64_t, std::int32_t> edgeFaces(const std::vector<std::int32_t>& F) {
  std::unordered_map<std::uint64_t, std::int32_t> edges;
  edges.reserve(F.size());
  for (std::size_t f = 0; f < F.size(); f += 3)
    for (int k = 0; k < 3; ++k) ++edges[edgeKey(F[f + static_cast<std::size_t>(k)], F[f + static_cast<std::size_t>((k + 1) % 3)])];
  return edges;
}

// the signed distance of the points to the surface (positive outside: on the side of the outward normal at the closest point), and the normal there
struct Signed {
  std::vector<double> distance;   // signed
  std::vector<double> normal;     // [m x 3] at the closest point
};
Signed signedTo(const std::vector<double>& points, const Shell& surface) {
  const sm::Closest c = sm::closestPoints(surface.positions, surface.faces, points);
  Signed out;
  out.distance.resize(c.distance.size());
  out.normal = c.normal;
  for (std::size_t q = 0; q < out.distance.size(); ++q) {
    double s = 0;
    for (int x = 0; x < 3; ++x) s += (points[3 * q + static_cast<std::size_t>(x)] - c.point[3 * q + static_cast<std::size_t>(x)]) * c.normal[3 * q + static_cast<std::size_t>(x)];
    out.distance[q] = s > 0 ? c.distance[q] : -c.distance[q];
  }
  return out;
}

// the squared distance between the segments p1-q1 and p2-q2 (Ericson, Real-Time Collision Detection, 5.1.9)
double segmentSegment(const V3& p1, const V3& q1, const V3& p2, const V3& q2) {
  const auto sub = [](const V3& a, const V3& b) { return V3{a[0] - b[0], a[1] - b[1], a[2] - b[2]}; };
  const auto dot = [](const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
  const V3 d1 = sub(q1, p1), d2 = sub(q2, p2), r = sub(p1, p2);
  const double a = dot(d1, d1), e = dot(d2, d2), f = dot(d2, r);
  double s = 0, t = 0;
  constexpr double eps = 1e-300;
  if (a <= eps && e <= eps) {
    // both are points
  } else if (a <= eps) {
    t = std::clamp(f / e, 0.0, 1.0);
  } else {
    const double c = dot(d1, r);
    if (e <= eps) {
      s = std::clamp(-c / a, 0.0, 1.0);
    } else {
      const double b = dot(d1, d2), denom = a * e - b * b;
      s = denom > 0 ? std::clamp((b * f - c * e) / denom, 0.0, 1.0) : 0.0;
      t = (b * s + f) / e;
      if (t < 0) { t = 0; s = std::clamp(-c / a, 0.0, 1.0); }
      else if (t > 1) { t = 1; s = std::clamp((b - c) / a, 0.0, 1.0); }
    }
  }
  const V3 c1{p1[0] + d1[0] * s, p1[1] + d1[1] * s, p1[2] + d1[2] * s}, c2{p2[0] + d2[0] * t, p2[1] + d2[1] * t, p2[2] + d2[2] * t};
  const V3 d = sub(c1, c2);
  return dot(d, d);
}

V3 at(const std::vector<double>& p, std::int32_t i) { return {p[3 * static_cast<std::size_t>(i)], p[3 * static_cast<std::size_t>(i) + 1], p[3 * static_cast<std::size_t>(i) + 2]}; }

struct EdgeList {
  std::vector<std::int32_t> from, to;
};
EdgeList edgesOf(const std::vector<std::int32_t>& F) {
  EdgeList e;
  for (const auto& [key, count] : edgeFaces(F)) {
    (void)count;
    e.from.push_back(static_cast<std::int32_t>(key >> 32));
    e.to.push_back(static_cast<std::int32_t>(key & 0xffffffffu));
  }
  return e;
}

// the least distance from an edge of A to an edge of B, searched within `bound` (the vertex distance already known): B's edges in a uniform grid of their boxes
double leastEdgeEdge(const std::vector<double>& PA, const std::vector<std::int32_t>& FA, const std::vector<double>& PB, const std::vector<std::int32_t>& FB, double bound) {
  const EdgeList ea = edgesOf(FA), eb = edgesOf(FB);
  if (ea.from.empty() || eb.from.empty()) return bound;
  V3 lo{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()}, hi{-lo[0], -lo[1], -lo[2]};
  double length = 0;
  for (std::size_t e = 0; e < eb.from.size(); ++e) {
    const V3 p = at(PB, eb.from[e]), q = at(PB, eb.to[e]);
    for (int x = 0; x < 3; ++x) {
      lo[static_cast<std::size_t>(x)] = std::min({lo[static_cast<std::size_t>(x)], p[static_cast<std::size_t>(x)], q[static_cast<std::size_t>(x)]});
      hi[static_cast<std::size_t>(x)] = std::max({hi[static_cast<std::size_t>(x)], p[static_cast<std::size_t>(x)], q[static_cast<std::size_t>(x)]});
    }
    length += std::sqrt((p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1]) + (p[2] - q[2]) * (p[2] - q[2]));
  }
  const double extent = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
  // cells of twice the mean edge, never finer than a 256th of the extent, and never finer than half the distance searched (a wide search reads few cells)
  const double h = std::max({2 * length / double(eb.from.size()), extent / 256, bound / 2, 1e-12});
  std::array<std::int64_t, 3> n{};
  for (std::size_t x = 0; x < 3; ++x) n[x] = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::floor((hi[x] - lo[x]) / h)) + 1);
  const auto cell = [&](double v, std::size_t x) { return std::clamp<std::int64_t>(static_cast<std::int64_t>(std::floor((v - lo[x]) / h)), 0, n[x] - 1); };
  const auto key = [&](std::int64_t i, std::int64_t j, std::int64_t k) { return (i * n[1] + j) * n[2] + k; };
  std::unordered_map<std::int64_t, std::vector<std::int32_t>> cells;
  for (std::size_t e = 0; e < eb.from.size(); ++e) {
    const V3 p = at(PB, eb.from[e]), q = at(PB, eb.to[e]);
    std::array<std::int64_t, 3> a{}, b{};
    for (std::size_t x = 0; x < 3; ++x) { a[x] = cell(std::min(p[x], q[x]), x); b[x] = cell(std::max(p[x], q[x]), x); }
    for (std::int64_t i = a[0]; i <= b[0]; ++i)
      for (std::int64_t j = a[1]; j <= b[1]; ++j)
        for (std::int64_t k = a[2]; k <= b[2]; ++k) cells[key(i, j, k)].push_back(static_cast<std::int32_t>(e));
  }
  const int threads = nxr::core::processThreads();
  double best = bound * bound;
  std::mutex joined;
  nxr::core::forRanges(static_cast<std::int64_t>(ea.from.size()), threads, [&](std::int64_t begin, std::int64_t end) {
    double mine = bound * bound;
    std::vector<std::int64_t> stamp(eb.from.size(), -1);
    for (std::int64_t e = begin; e < end; ++e) {
      const V3 p = at(PA, ea.from[static_cast<std::size_t>(e)]), q = at(PA, ea.to[static_cast<std::size_t>(e)]);
      std::array<std::int64_t, 3> a{}, b{};
      const double reach = std::sqrt(mine);
      for (std::size_t x = 0; x < 3; ++x) { a[x] = cell(std::min(p[x], q[x]) - reach, x); b[x] = cell(std::max(p[x], q[x]) + reach, x); }
      for (std::int64_t i = a[0]; i <= b[0]; ++i)
        for (std::int64_t j = a[1]; j <= b[1]; ++j)
          for (std::int64_t k = a[2]; k <= b[2]; ++k) {
            const auto it = cells.find(key(i, j, k));
            if (it == cells.end()) continue;
            for (const std::int32_t f : it->second) {
              if (stamp[static_cast<std::size_t>(f)] == e) continue;
              stamp[static_cast<std::size_t>(f)] = e;
              mine = std::min(mine, segmentSegment(p, q, at(PB, eb.from[static_cast<std::size_t>(f)]), at(PB, eb.to[static_cast<std::size_t>(f)])));
            }
          }
    }
    const std::lock_guard<std::mutex> lock(joined);
    best = std::min(best, mine);
  });
  return std::sqrt(best);
}

}  // namespace

double leastDistance(const std::vector<double>& PA, const std::vector<std::int32_t>& FA, const std::vector<double>& PB, const std::vector<std::int32_t>& FB) {
  checkShell({PA, FA}, "the first surface");
  checkShell({PB, FB}, "the second surface");
  const sm::Closest ab = sm::closestPoints(PB, FB, PA), ba = sm::closestPoints(PA, FA, PB);
  double bound = std::numeric_limits<double>::infinity();
  for (const double d : ab.distance) bound = std::min(bound, d);
  for (const double d : ba.distance) bound = std::min(bound, d);
  if (bound == 0) return 0;
  return leastEdgeEdge(PA, FA, PB, FB, bound);
}

Check checkShells(const std::vector<Shell>& shells, const std::vector<double>& gaps) {
  checkShells(shells, gaps, "checkShells");
  Check out;
  for (const Shell& s : shells) {
    ShellCheck c;
    c.vertices = static_cast<std::int64_t>(s.positions.size() / 3);
    c.faces = static_cast<std::int64_t>(s.faces.size() / 3);
    for (const auto& [key, count] : edgeFaces(s.faces)) {
      (void)key;
      if (count == 1) ++c.boundaryEdges;
      else if (count > 2) ++c.nonManifoldEdges;
    }
    c.closed = c.boundaryEdges == 0 && c.nonManifoldEdges == 0;
    c.betti = homology::bettiOfTriangleMesh(s.faces, c.vertices).betti;
    c.selfCrossing = ones(sm::selfIntersections(s.positions, s.faces));
    out.shells.push_back(std::move(c));
  }
  for (std::size_t k = 0; k + 1 < shells.size(); ++k) {
    const Shell &a = shells[k], &b = shells[k + 1];
    const double gap = gaps[k];
    PairCheck p;
    p.gap = gap;
    const Signed sa = signedTo(a.positions, b), sb = signedTo(b.positions, a);   // the inner's vertices to the outer, the outer's to the inner (positive: outside)
    p.vertexGap = std::numeric_limits<double>::infinity();
    for (const double d : sa.distance) {
      if (d > 0) ++p.innerNotInside;
      if (d > -gap + kSide) ++p.withinGap;
      p.vertexGap = std::min(p.vertexGap, -d);
    }
    for (const double d : sb.distance) {
      if (d < 0) ++p.outerNotOutside;
      if (d < gap - kSide) ++p.withinGap;
      p.vertexGap = std::min(p.vertexGap, d);
    }
    // the faces of the two shells together that cross a face and did not cross their own shell
    std::vector<double> U = a.positions;
    U.insert(U.end(), b.positions.begin(), b.positions.end());
    std::vector<std::int32_t> F = a.faces;
    const auto shift = static_cast<std::int32_t>(a.positions.size() / 3);
    for (const std::int32_t v : b.faces) F.push_back(v + shift);
    const auto together = sm::selfIntersections(U, F);
    const auto ownA = sm::selfIntersections(a.positions, a.faces), ownB = sm::selfIntersections(b.positions, b.faces);
    const std::size_t nfa = a.faces.size() / 3;
    for (std::size_t f = 0; f < together.size(); ++f)
      if (together[f] && !(f < nfa ? ownA[f] : ownB[f - nfa])) ++p.crossing;
    if (p.vertexGap < 0) p.leastGap = p.vertexGap;
    else if (p.crossing > 0) p.leastGap = 0;
    else p.leastGap = std::min(p.vertexGap, leastDistance(a.positions, a.faces, b.positions, b.faces));
    out.pairs.push_back(p);
  }
  return out;
}

Repaired repairShells(const std::vector<Shell>& shells, const std::vector<double>& gaps, std::int64_t maxRounds, std::int64_t maxPasses) {
  checkShells(shells, gaps, "repairShells");
  if (maxPasses < 1) throw std::invalid_argument("repairShells: at least one pass");
  Repaired out;
  out.shells = shells;
  out.before = checkShells(shells, gaps);
  const std::size_t n = shells.size();
  for (std::int64_t ps = 0; ps < maxPasses; ++ps) {
    Pass pass;
    std::int64_t moved = 0;
    for (std::size_t i = 0; i < n; ++i) {
      sr::Untangled r = sr::removeSelfIntersections(out.shells[i].positions, out.shells[i].faces, maxRounds);
      pass.selfCrossing.push_back(r.crossingBefore);
      moved += r.crossingBefore;
      out.shells[i].positions = std::move(r.positions);
    }
    for (std::size_t k = 0; k + 1 < n; ++k) {
      Shell &a = out.shells[k], &b = out.shells[k + 1];
      const double gap = gaps[k];
      std::int64_t movedInner = 0, movedOuter = 0;
      const Signed sa = signedTo(a.positions, b);   // the inner's vertices: moved inside by (s + gap) along the outer's normal
      for (std::size_t v = 0; v < sa.distance.size(); ++v)
        if (sa.distance[v] > -gap + kSide) {
          for (std::size_t x = 0; x < 3; ++x) a.positions[3 * v + x] -= (sa.distance[v] + gap) * sa.normal[3 * v + x];
          ++movedInner;
        }
      const Signed sb = signedTo(b.positions, a);   // the outer's, with the inner as just moved
      for (std::size_t v = 0; v < sb.distance.size(); ++v)
        if (sb.distance[v] < gap - kSide) {
          for (std::size_t x = 0; x < 3; ++x) b.positions[3 * v + x] += (gap - sb.distance[v]) * sb.normal[3 * v + x];
          ++movedOuter;
        }
      pass.movedInner.push_back(movedInner);
      pass.movedOuter.push_back(movedOuter);
      moved += movedInner + movedOuter;
    }
    out.passes.push_back(std::move(pass));
    if (moved == 0) {
      out.settled = true;
      break;
    }
  }
  out.after = checkShells(out.shells, gaps);
  return out;
}

}  // namespace nxr::geometry::nested_shells
