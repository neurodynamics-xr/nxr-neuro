// nxr::geometry::surface_repair — see nxr/geometry/surface_repair.h.
#include "nxr/geometry/surface_repair.h"

#include "nxr/geometry/surface_measures.h"

#include <algorithm>
#include <stdexcept>

namespace nxr::geometry::surface_repair {

namespace sm = nxr::geometry::surface_measures;

namespace {

constexpr std::int64_t kMaxRings = 4;   // the widest neighbourhood a persisting crossing is averaged over

void check(const std::vector<double>& positions, const std::vector<std::int32_t>& faces) {
  if (positions.size() % 3 != 0 || faces.size() % 3 != 0) throw std::invalid_argument("surface_repair: positions and faces are [n x 3]");
  if (faces.empty()) throw std::invalid_argument("surface_repair: a surface with no face");
  const auto n = static_cast<std::int32_t>(positions.size() / 3);
  for (std::int32_t f : faces)
    if (f < 0 || f >= n) throw std::invalid_argument("surface_repair: a face names a vertex the positions do not have");
}

// each vertex's neighbours (compressed rows)
struct Neighbours {
  std::vector<std::int64_t> start;
  std::vector<std::int32_t> of;
};
Neighbours neighbours(std::int64_t n, const std::vector<std::int32_t>& F) {
  std::vector<std::vector<std::int32_t>> lists(static_cast<std::size_t>(n));
  for (std::size_t f = 0; f < F.size(); f += 3)
    for (int k = 0; k < 3; ++k) {
      const std::int32_t a = F[f + static_cast<std::size_t>(k)], b = F[f + static_cast<std::size_t>((k + 1) % 3)];
      lists[static_cast<std::size_t>(a)].push_back(b);
      lists[static_cast<std::size_t>(b)].push_back(a);
    }
  Neighbours out;
  out.start.assign(static_cast<std::size_t>(n) + 1, 0);
  for (std::int64_t v = 0; v < n; ++v) {
    auto& l = lists[static_cast<std::size_t>(v)];
    std::sort(l.begin(), l.end());
    l.erase(std::unique(l.begin(), l.end()), l.end());
    out.start[static_cast<std::size_t>(v) + 1] = out.start[static_cast<std::size_t>(v)] + static_cast<std::int64_t>(l.size());
    out.of.insert(out.of.end(), l.begin(), l.end());
  }
  return out;
}

std::int64_t ones(const std::vector<std::uint8_t>& v) { return std::count(v.begin(), v.end(), std::uint8_t(1)); }

// rounds of local averaging over the crossing faces' neighbourhoods
Untangled untangle(std::vector<double> P, const std::vector<std::int32_t>& F, const Neighbours& nb, std::int64_t maxRounds) {
  const std::size_t n = P.size() / 3, nf = F.size() / 3;
  Untangled out;
  std::vector<std::uint8_t> bad = sm::selfIntersections(P, F);
  out.crossingBefore = ones(bad);
  std::vector<std::uint8_t> marked(n), moved(n, 0), active(nf);
  std::vector<std::int64_t> persisted(n, 0), reach(n), nextReach(n);   // rounds a vertex has been on a crossing face, one after another
  std::vector<double> before;
  while (ones(bad) > 0 && out.rounds < maxRounds) {
    std::fill(marked.begin(), marked.end(), 0);
    for (std::size_t f = 0; f < nf; ++f)
      if (bad[f]) for (int k = 0; k < 3; ++k) marked[static_cast<std::size_t>(F[3 * f + static_cast<std::size_t>(k)])] = 1;
    // each crossing place reaches its own rings: 1, one more every 5 rounds it persists, at most kMaxRings
    for (std::size_t v = 0; v < n; ++v) {
      persisted[v] = marked[v] ? persisted[v] + 1 : 0;
      reach[v] = marked[v] ? std::min<std::int64_t>(1 + (persisted[v] - 1) / 5, kMaxRings) : -1;
    }
    for (std::int64_t r = 0; r < kMaxRings; ++r) {
      nextReach = reach;
      for (std::size_t v = 0; v < n; ++v)
        if (reach[v] > 0)
          for (std::int64_t j = nb.start[v]; j < nb.start[v + 1]; ++j) {
            auto& u = nextReach[static_cast<std::size_t>(nb.of[static_cast<std::size_t>(j)])];
            u = std::max(u, reach[v] - 1);
          }
      reach.swap(nextReach);
    }
    for (std::size_t v = 0; v < n; ++v) marked[v] = reach[v] >= 0;
    before = P;   // one umbrella step from the round's old positions
    for (std::size_t v = 0; v < n; ++v) {
      if (!marked[v]) continue;
      const std::int64_t deg = nb.start[v + 1] - nb.start[v];
      if (deg == 0) continue;
      double mean[3] = {0, 0, 0};
      for (std::int64_t j = nb.start[v]; j < nb.start[v + 1]; ++j)
        for (int a = 0; a < 3; ++a) mean[a] += before[3 * static_cast<std::size_t>(nb.of[static_cast<std::size_t>(j)]) + static_cast<std::size_t>(a)];
      for (int a = 0; a < 3; ++a) P[3 * v + static_cast<std::size_t>(a)] = 0.5 * before[3 * v + static_cast<std::size_t>(a)] + 0.5 * mean[a] / double(deg);
      moved[v] = 1;
    }
    // a pair of faces neither of which moved was not crossing (every crossing face's vertices moved) and still is not
    for (std::size_t f = 0; f < nf; ++f)
      active[f] = marked[static_cast<std::size_t>(F[3 * f])] || marked[static_cast<std::size_t>(F[3 * f + 1])] || marked[static_cast<std::size_t>(F[3 * f + 2])];
    bad = sm::selfIntersections(P, F, active);
    ++out.rounds;
  }
  out.crossingAfter = ones(bad);
  out.moved = ones(moved);
  out.positions = std::move(P);
  return out;
}

// the flagged points moved along the surface's normal at their closest point until their signed distance is `offset` (q + (offset - s) n, s the
// signed distance): a point keeps its offset across the normal, so points sharing a closest point (a vertex's or an edge's) are not collapsed
// onto it; returns how many moved
std::int64_t project(std::vector<double>& points, const std::vector<std::uint8_t>& flagged, const std::vector<double>& surface, const std::vector<std::int32_t>& F,
                     double offset) {
  std::vector<double> query;
  std::vector<std::size_t> which;
  for (std::size_t v = 0; v < flagged.size(); ++v)
    if (flagged[v]) {
      which.push_back(v);
      for (int a = 0; a < 3; ++a) query.push_back(points[3 * v + static_cast<std::size_t>(a)]);
    }
  if (which.empty()) return 0;
  const sm::Closest c = sm::closestPoints(surface, F, query);
  for (std::size_t q = 0; q < which.size(); ++q) {
    double signedDistance = 0;
    for (int a = 0; a < 3; ++a)
      signedDistance += (query[3 * q + static_cast<std::size_t>(a)] - c.point[3 * q + static_cast<std::size_t>(a)]) * c.normal[3 * q + static_cast<std::size_t>(a)];
    for (int a = 0; a < 3; ++a)
      points[3 * which[q] + static_cast<std::size_t>(a)] = query[3 * q + static_cast<std::size_t>(a)] + (offset - signedDistance) * c.normal[3 * q + static_cast<std::size_t>(a)];
  }
  return static_cast<std::int64_t>(which.size());
}

std::vector<std::uint8_t> inside(const std::vector<double>& points, const std::vector<double>& surface, const std::vector<std::int32_t>& F) {
  std::vector<std::uint8_t> in = sm::outside(points, surface, F);
  for (auto& x : in) x = x ? 0 : 1;
  return in;
}

}  // namespace

Untangled removeSelfIntersections(const std::vector<double>& positions, const std::vector<std::int32_t>& faces, std::int64_t maxRounds) {
  check(positions, faces);
  return untangle(positions, faces, neighbours(static_cast<std::int64_t>(positions.size() / 3), faces), maxRounds);
}

RepairedPair repairWhitePial(const std::vector<double>& white, const std::vector<double>& pial, const std::vector<std::int32_t>& faces, double gap,
                             std::int64_t maxRounds, std::int64_t maxPasses) {
  check(white, faces);
  check(pial, faces);
  if (white.size() != pial.size()) throw std::invalid_argument("repairWhitePial: the white and the pial have different vertex counts");
  // > 0: a vertex moved to signed distance 0 counts as on the wrong side (outside is s > 0), so a gap of 0 never settles
  if (!(gap > 0)) throw std::invalid_argument("repairWhitePial: `gap` is a positive distance");
  if (maxPasses < 1) throw std::invalid_argument("repairWhitePial: at least one pass");
  const Neighbours nb = neighbours(static_cast<std::int64_t>(white.size() / 3), faces);
  RepairedPair out;
  out.white = white;
  out.pial = pial;
  bool settled = false;
  for (std::int64_t p = 0; p < maxPasses && !settled; ++p) {
    Pass pass;
    Untangled w = untangle(std::move(out.white), faces, nb, maxRounds);
    Untangled q = untangle(std::move(out.pial), faces, nb, maxRounds);
    pass.whiteCrossing = w.crossingBefore;
    pass.pialCrossing = q.crossingBefore;
    out.white = std::move(w.positions);
    out.pial = std::move(q.positions);
    pass.whiteOutside = project(out.white, sm::outside(out.white, out.pial, faces), out.pial, faces, -gap);
    pass.pialInside = project(out.pial, inside(out.pial, out.white, faces), out.white, faces, gap);
    out.passes.push_back(pass);
    settled = pass.whiteCrossing == 0 && pass.pialCrossing == 0 && pass.whiteOutside == 0 && pass.pialInside == 0;
  }
  if (!settled) {   // the last pass moved something: measure what is left
    out.whiteCrossingAfter = ones(sm::selfIntersections(out.white, faces));
    out.pialCrossingAfter = ones(sm::selfIntersections(out.pial, faces));
    out.whiteOutsideAfter = ones(sm::outside(out.white, out.pial, faces));
    out.pialInsideAfter = ones(inside(out.pial, out.white, faces));
  }
  return out;
}

}  // namespace nxr::geometry::surface_repair
