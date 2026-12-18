// nxr::geometry::surface_repair — see nxr/geometry/surface_repair.h.
#include "nxr/geometry/surface_repair.h"

#include "nxr/geometry/surface_measures.h"
#include "nxr/core/parallel.h"

#include <Eigen/Sparse>

#include <algorithm>
#include <cmath>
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

// the points on the wrong side of the surface (`side` +1: outside, signed distance s > 0; -1: inside, s <= 0, the complement of sm::outside) moved along the
// surface's normal at their closest point until their signed distance is `offset` (q + (offset - s) n): a point keeps its offset across the normal, so points
// sharing a closest point (a vertex's or an edge's) are not collapsed onto it. One closest-point query finds the side and the move. Returns how many moved.
std::int64_t pushToSide(std::vector<double>& points, int wrongSide, const std::vector<double>& surface, const std::vector<std::int32_t>& F, double offset) {
  const sm::Closest c = sm::closestPoints(surface, F, points);
  std::int64_t moved = 0;
  for (std::size_t q = 0; q < c.distance.size(); ++q) {
    double signedDistance = 0;
    for (int a = 0; a < 3; ++a) signedDistance += (points[3 * q + static_cast<std::size_t>(a)] - c.point[3 * q + static_cast<std::size_t>(a)]) * c.normal[3 * q + static_cast<std::size_t>(a)];
    if ((signedDistance > 0) != (wrongSide > 0)) continue;
    for (int a = 0; a < 3; ++a) points[3 * q + static_cast<std::size_t>(a)] += (offset - signedDistance) * c.normal[3 * q + static_cast<std::size_t>(a)];
    ++moved;
  }
  return moved;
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

namespace {

// the passes: each surface's self-intersections removed, then the white vertices outside the pial and the pial vertices inside the white moved by their signed
// distance, until one pass finds nothing (`settled`) or `maxPasses` have run
struct Run {
  std::vector<double> white, pial;
  std::vector<Pass> passes;
};
Run runPasses(std::vector<double> white, std::vector<double> pial, const std::vector<std::int32_t>& faces, const Neighbours& nb, double gap, std::int64_t maxRounds,
              std::int64_t maxPasses) {
  Run out;
  out.white = std::move(white);
  out.pial = std::move(pial);
  bool settled = false;
  for (std::int64_t p = 0; p < maxPasses && !settled; ++p) {
    Pass pass;
    Untangled w = untangle(std::move(out.white), faces, nb, maxRounds);
    Untangled q = untangle(std::move(out.pial), faces, nb, maxRounds);
    pass.whiteCrossing = w.crossingBefore;
    pass.pialCrossing = q.crossingBefore;
    out.white = std::move(w.positions);
    out.pial = std::move(q.positions);
    pass.whiteOutside = pushToSide(out.white, +1, out.pial, faces, -gap);
    pass.pialInside = pushToSide(out.pial, -1, out.white, faces, gap);
    out.passes.push_back(pass);
    settled = pass.whiteCrossing == 0 && pass.pialCrossing == 0 && pass.whiteOutside == 0 && pass.pialInside == 0;
  }
  return out;
}

// what is left: the faces crossing their own surface, the faces crossing the other surface, the vertices on the wrong side; and the vertices they touch
struct Left {
  std::int64_t whiteCrossing = 0, pialCrossing = 0, between = 0, whiteOutside = 0, pialInside = 0;
  std::vector<std::uint8_t> vertices;   // the vertices of every crossing face and every vertex on the wrong side
  std::int64_t total() const { return whiteCrossing + pialCrossing + between + whiteOutside + pialInside; }
};
Left measure(const std::vector<double>& white, const std::vector<double>& pial, const std::vector<std::int32_t>& faces) {
  Left left;
  const std::size_t nf = faces.size() / 3, nv = white.size() / 3;
  const std::vector<std::uint8_t> sw = sm::selfIntersections(white, faces), sp = sm::selfIntersections(pial, faces);
  std::vector<double> both = white;
  both.insert(both.end(), pial.begin(), pial.end());
  std::vector<std::int32_t> bothFaces = faces;
  for (const std::int32_t v : faces) bothFaces.push_back(v + static_cast<std::int32_t>(nv));
  const std::vector<std::uint8_t> su = sm::selfIntersections(both, bothFaces);
  left.vertices.assign(nv, 0);
  for (std::size_t f = 0; f < nf; ++f) {
    const bool between = (su[f] && !sw[f]) || (su[nf + f] && !sp[f]);
    left.whiteCrossing += sw[f];
    left.pialCrossing += sp[f];
    left.between += (su[f] && !sw[f]) + (su[nf + f] && !sp[f]);
    if (sw[f] || sp[f] || between)
      for (int k = 0; k < 3; ++k) left.vertices[static_cast<std::size_t>(faces[3 * f + static_cast<std::size_t>(k)])] = 1;
  }
  const std::vector<std::uint8_t> out = sm::outside(white, pial, faces), in = inside(pial, white, faces);
  for (std::size_t v = 0; v < nv; ++v) {
    left.whiteOutside += out[v];
    left.pialInside += in[v];
    if (out[v] || in[v]) left.vertices[v] = 1;
  }
  return left;
}

// the patch's vertices replaced by the solution of (I + t L) x = x0, L = I - D^-1 A, the other vertices held: ((1 + t) D - t A_PP) x_P = D x0_P + t A_PQ x_Q (symmetric, positive definite)
std::vector<double> smoothPatch(const std::vector<double>& x, const Neighbours& nb, const std::vector<std::uint8_t>& patch, double t) {
  const std::size_t n = x.size() / 3;
  std::vector<std::int64_t> index(n, -1);
  std::int64_t m = 0;
  for (std::size_t v = 0; v < n; ++v)
    if (patch[v] && nb.start[v + 1] > nb.start[v]) index[v] = m++;
  std::vector<double> out = x;
  if (m == 0) return out;
  std::vector<Eigen::Triplet<double>> triplets;
  Eigen::MatrixXd rhs(m, 3);
  for (std::size_t v = 0; v < n; ++v) {
    if (index[v] < 0) continue;
    const double degree = static_cast<double>(nb.start[v + 1] - nb.start[v]);
    triplets.emplace_back(index[v], index[v], (1 + t) * degree);
    for (int a = 0; a < 3; ++a) rhs(index[v], a) = degree * x[3 * v + static_cast<std::size_t>(a)];
    for (std::int64_t j = nb.start[v]; j < nb.start[v + 1]; ++j) {
      const auto u = static_cast<std::size_t>(nb.of[static_cast<std::size_t>(j)]);
      if (index[u] >= 0) triplets.emplace_back(index[v], index[u], -t);
      else for (int a = 0; a < 3; ++a) rhs(index[v], a) += t * x[3 * u + static_cast<std::size_t>(a)];
    }
  }
  Eigen::SparseMatrix<double> matrix(m, m);
  matrix.setFromTriplets(triplets.begin(), triplets.end());
  Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver(matrix);
  if (solver.info() != Eigen::Success) throw std::runtime_error("repairWhitePial: the smoothing of a patch could not be factored");
  const Eigen::MatrixXd solved = solver.solve(rhs);
  for (std::size_t v = 0; v < n; ++v)
    if (index[v] >= 0)
      for (int a = 0; a < 3; ++a) out[3 * v + static_cast<std::size_t>(a)] = solved(index[v], a);
  return out;
}

}  // namespace

RepairedPair repairWhitePial(const std::vector<double>& white, const std::vector<double>& pial, const std::vector<std::int32_t>& faces, double gap,
                             std::int64_t maxRounds, std::int64_t maxPasses, const Smoothing& smoothing) {
  check(white, faces);
  check(pial, faces);
  if (white.size() != pial.size()) throw std::invalid_argument("repairWhitePial: the white and the pial have different vertex counts");
  // > 0: a vertex moved to signed distance 0 counts as on the wrong side (outside is s > 0), so a gap of 0 never settles
  if (!(gap > 0)) throw std::invalid_argument("repairWhitePial: `gap` is a positive distance");
  if (maxPasses < 1) throw std::invalid_argument("repairWhitePial: at least one pass");
  if (smoothing.rings < 0) throw std::invalid_argument("repairWhitePial: the smoothing's rings are 0 or more");
  for (std::size_t k = 0; k < smoothing.times.size(); ++k)
    if (!(smoothing.times[k] > 0) || !std::isfinite(smoothing.times[k]) || (k > 0 && !(smoothing.times[k] > smoothing.times[k - 1])))
      throw std::invalid_argument("repairWhitePial: the smoothing's times are above 0 and increasing");
  const Neighbours nb = neighbours(static_cast<std::int64_t>(white.size() / 3), faces);
  RepairedPair out;
  out.betweenCrossingBefore = measure(white, pial, faces).between;
  const Run first = runPasses(white, pial, faces, nb, gap, maxRounds, maxPasses);
  Run kept = first;
  Left left = measure(first.white, first.pial, faces);
  // the fallback: smooth the crossing patches, then the passes again, each time from what the first passes left
  if (left.total() > 0 && !smoothing.times.empty()) {
    std::vector<std::uint8_t> patch = left.vertices;
    for (std::int64_t r = 0; r < smoothing.rings; ++r) {
      std::vector<std::uint8_t> grown = patch;
      for (std::size_t v = 0; v < patch.size(); ++v)
        if (patch[v])
          for (std::int64_t j = nb.start[v]; j < nb.start[v + 1]; ++j) grown[static_cast<std::size_t>(nb.of[static_cast<std::size_t>(j)])] = 1;
      patch.swap(grown);
    }
    const std::int64_t patchSize = ones(patch);
    // each time's run is independent (from what the first passes left): all run at once, then taken in the order of the times, as one after another would
    const std::size_t times = smoothing.times.size();
    std::vector<Run> runs(times);
    std::vector<Left> lefts(times);
    nxr::core::forRanges(static_cast<std::int64_t>(times), static_cast<int>(times), [&](std::int64_t begin, std::int64_t end) {
      for (std::int64_t k = begin; k < end; ++k) {
        const double t = smoothing.times[static_cast<std::size_t>(k)];
        runs[static_cast<std::size_t>(k)] = runPasses(smoothPatch(first.white, nb, patch, t), smoothPatch(first.pial, nb, patch, t), faces, nb, gap, maxRounds, maxPasses);
        lefts[static_cast<std::size_t>(k)] = measure(runs[static_cast<std::size_t>(k)].white, runs[static_cast<std::size_t>(k)].pial, faces);
      }
    });
    for (std::size_t k = 0; k < times; ++k) {
      if (!(lefts[k].total() < left.total())) continue;   // fewer left than what is kept: kept (a tie keeps the earlier)
      out.smoothingTime = smoothing.times[k];
      out.smoothedVertices = patchSize;
      kept = first;
      kept.white = std::move(runs[k].white);
      kept.pial = std::move(runs[k].pial);
      kept.passes.insert(kept.passes.end(), runs[k].passes.begin(), runs[k].passes.end());
      left = std::move(lefts[k]);
      if (left.total() == 0) break;
    }
  }
  out.white = std::move(kept.white);
  out.pial = std::move(kept.pial);
  out.passes = std::move(kept.passes);
  out.whiteCrossingAfter = left.whiteCrossing;
  out.pialCrossingAfter = left.pialCrossing;
  out.betweenCrossingAfter = left.between;
  out.whiteOutsideAfter = left.whiteOutside;
  out.pialInsideAfter = left.pialInside;
  return out;
}

}  // namespace nxr::geometry::surface_repair
