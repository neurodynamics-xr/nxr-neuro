// nxr::geometry::surface_repair — see nxr/geometry/surface_repair.h.
#include "nxr/geometry/surface_repair.h"

#include "nxr/geometry/surface_barrier.h"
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

// rounds of local averaging over the crossing faces' neighbourhoods. A round costs only the crossing places and their patches: the vertices are kept as
// lists, the faces' grid is kept between rounds (the moved faces boxed again) and only the pairs with a moved face are tested again. `startActive`: the only faces
// that can cross at the start (every other pair known not to cross), tested instead of the whole surface; `crossingFaces`: the faces still crossing at the end
Untangled untangle(std::vector<double> P, const std::vector<std::int32_t>& F, const Neighbours& nb, std::int64_t maxRounds,
                   const std::vector<std::int32_t>* startActive = nullptr, std::vector<std::int32_t>* crossingFaces = nullptr) {
  const std::size_t n = P.size() / 3, nf = F.size() / 3;
  // each vertex's faces (compressed rows)
  std::vector<std::int64_t> faceStart(n + 1, 0);
  for (std::int32_t v : F) ++faceStart[static_cast<std::size_t>(v) + 1];
  for (std::size_t v = 0; v < n; ++v) faceStart[v + 1] += faceStart[v];
  std::vector<std::int32_t> facesOf(F.size());
  {
    std::vector<std::int64_t> fill(faceStart.begin(), faceStart.end() - 1);
    for (std::size_t f = 0; f < nf; ++f)
      for (int k = 0; k < 3; ++k) facesOf[static_cast<std::size_t>(fill[static_cast<std::size_t>(F[3 * f + static_cast<std::size_t>(k)])]++)] = static_cast<std::int32_t>(f);
  }
  Untangled out;
  sm::SelfIntersectionSearch search(P, F);
  std::vector<std::int32_t> bad = startActive ? search.crossing(P, *startActive) : search.all();
  out.crossingBefore = static_cast<std::int64_t>(bad.size());
  std::vector<std::uint8_t> crossingVertex(n, 0), moved(n, 0), faceNamed(nf, 0);
  std::vector<std::int64_t> persisted(n, 0), reach(n, -1);   // rounds a vertex has been on a crossing face, one after another
  std::vector<std::int32_t> crossing, previous, marked, sources, activeFaces;
  std::vector<std::int64_t> sourceReach;
  std::vector<double> averaged;
  while (!bad.empty() && out.rounds < maxRounds) {
    // the crossing faces' vertices; a vertex no longer on one starts its count again
    crossing.clear();
    for (std::int32_t f : bad)
      for (int k = 0; k < 3; ++k) {
        const auto v = static_cast<std::size_t>(F[3 * static_cast<std::size_t>(f) + static_cast<std::size_t>(k)]);
        if (!crossingVertex[v]) { crossingVertex[v] = 1; crossing.push_back(static_cast<std::int32_t>(v)); }
      }
    for (std::int32_t v : previous)
      if (!crossingVertex[static_cast<std::size_t>(v)]) persisted[static_cast<std::size_t>(v)] = 0;
    // each crossing place reaches its own rings: 1, one more every 5 rounds it persists, at most kMaxRings
    marked.clear();
    for (std::int32_t v : crossing) {
      const auto u = static_cast<std::size_t>(v);
      ++persisted[u];
      reach[u] = std::min<std::int64_t>(1 + (persisted[u] - 1) / 5, kMaxRings);
      marked.push_back(v);
    }
    for (std::int64_t r = 0; r < kMaxRings; ++r) {
      // from the reaches before this step (every source's, then the neighbours raised to one less)
      sources.clear();
      sourceReach.clear();
      for (std::int32_t v : marked)
        if (reach[static_cast<std::size_t>(v)] > 0) { sources.push_back(v); sourceReach.push_back(reach[static_cast<std::size_t>(v)]); }
      if (sources.empty()) break;
      for (std::size_t s = 0; s < sources.size(); ++s) {
        const auto v = static_cast<std::size_t>(sources[s]);
        for (std::int64_t j = nb.start[v]; j < nb.start[v + 1]; ++j) {
          const auto u = static_cast<std::size_t>(nb.of[static_cast<std::size_t>(j)]);
          if (reach[u] < sourceReach[s] - 1) {
            if (reach[u] < 0) marked.push_back(static_cast<std::int32_t>(u));
            reach[u] = sourceReach[s] - 1;
          }
        }
      }
    }
    // one umbrella step from the round's old positions
    averaged.assign(3 * marked.size(), 0.0);
    for (std::size_t i = 0; i < marked.size(); ++i) {
      const auto v = static_cast<std::size_t>(marked[i]);
      const std::int64_t deg = nb.start[v + 1] - nb.start[v];
      if (deg == 0) continue;
      double mean[3] = {0, 0, 0};
      for (std::int64_t j = nb.start[v]; j < nb.start[v + 1]; ++j)
        for (int a = 0; a < 3; ++a) mean[a] += P[3 * static_cast<std::size_t>(nb.of[static_cast<std::size_t>(j)]) + static_cast<std::size_t>(a)];
      for (int a = 0; a < 3; ++a) averaged[3 * i + static_cast<std::size_t>(a)] = 0.5 * P[3 * v + static_cast<std::size_t>(a)] + 0.5 * mean[a] / double(deg);
    }
    activeFaces.clear();
    for (std::size_t i = 0; i < marked.size(); ++i) {
      const auto v = static_cast<std::size_t>(marked[i]);
      if (nb.start[v + 1] > nb.start[v]) {
        for (int a = 0; a < 3; ++a) P[3 * v + static_cast<std::size_t>(a)] = averaged[3 * i + static_cast<std::size_t>(a)];
        if (!moved[v]) { moved[v] = 1; ++out.moved; }
      }
      for (std::int64_t j = faceStart[v]; j < faceStart[v + 1]; ++j) {
        const auto f = static_cast<std::size_t>(facesOf[static_cast<std::size_t>(j)]);
        if (!faceNamed[f]) { faceNamed[f] = 1; activeFaces.push_back(static_cast<std::int32_t>(f)); }
      }
      reach[v] = -1;
    }
    for (std::int32_t f : activeFaces) faceNamed[static_cast<std::size_t>(f)] = 0;
    for (std::int32_t v : crossing) crossingVertex[static_cast<std::size_t>(v)] = 0;
    previous.swap(crossing);
    // a pair of faces neither of which moved was not crossing (every crossing face's vertices moved) and still is not
    search.move(P, activeFaces);
    bad = search.crossing(P, activeFaces);
    ++out.rounds;
  }
  out.crossingAfter = static_cast<std::int64_t>(bad.size());
  out.positions = std::move(P);
  if (crossingFaces) *crossingFaces = std::move(bad);
  return out;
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

// the white's self-intersections removed: the averaging, then (when it leaves any) the smoothing fallback, each time from what the averaging left
struct UntangledWhite {
  std::vector<double> positions;
  std::int64_t rounds = 0, crossing = 0, smoothedVertices = 0;
  double smoothingTime = 0;
  std::vector<std::int32_t> crossingFaces;   // the faces still crossing at `positions` (the kept run's own search)
};
UntangledWhite untangleWhite(const std::vector<double>& white, const std::vector<std::int32_t>& faces, const Neighbours& nb, std::int64_t maxRounds, const Smoothing& smoothing) {
  UntangledWhite out;
  std::vector<std::int32_t> left;   // the faces the untangling left crossing (its own search's, not a second whole-surface test)
  Untangled first = untangle(white, faces, nb, maxRounds, nullptr, &left);
  out.rounds = first.rounds;
  out.crossing = first.crossingAfter;
  out.positions = std::move(first.positions);
  if (out.crossing == 0 || smoothing.times.empty()) { out.crossingFaces = std::move(left); return out; }
  std::vector<std::uint8_t> patch(white.size() / 3, 0);
  for (const std::int32_t f : left)
    for (std::size_t k = 0; k < 3; ++k) patch[static_cast<std::size_t>(faces[3 * static_cast<std::size_t>(f) + k])] = 1;
  for (std::int64_t r = 0; r < smoothing.rings; ++r) {
    std::vector<std::uint8_t> grown = patch;
    for (std::size_t v = 0; v < patch.size(); ++v)
      if (patch[v])
        for (std::int64_t j = nb.start[v]; j < nb.start[v + 1]; ++j) grown[static_cast<std::size_t>(nb.of[static_cast<std::size_t>(j)])] = 1;
    patch.swap(grown);
  }
  // smoothing moves only the patch, and every crossing face lies in it: a pair of faces with no patch vertex is unchanged and was not crossing, so each run tests at
  // its start only the faces touching the patch (not the whole surface)
  std::vector<std::int32_t> touching;
  for (std::size_t f = 0; f < faces.size() / 3; ++f)
    if (patch[static_cast<std::size_t>(faces[3 * f])] || patch[static_cast<std::size_t>(faces[3 * f + 1])] || patch[static_cast<std::size_t>(faces[3 * f + 2])])
      touching.push_back(static_cast<std::int32_t>(f));
  // each time's run is independent: all at once, then taken in the order of the times
  const std::size_t times = smoothing.times.size();
  std::vector<Untangled> runs(times);
  std::vector<std::vector<std::int32_t>> runLeft(times);
  nxr::core::forRanges(static_cast<std::int64_t>(times), static_cast<int>(times), [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t k = begin; k < end; ++k)
      runs[static_cast<std::size_t>(k)] = untangle(smoothPatch(out.positions, nb, patch, smoothing.times[static_cast<std::size_t>(k)]), faces, nb, maxRounds, &touching,
                                                 &runLeft[static_cast<std::size_t>(k)]);
  });
  for (std::size_t k = 0; k < times; ++k) {
    if (!(runs[k].crossingAfter < out.crossing)) continue;
    out.crossing = runs[k].crossingAfter;
    out.positions = std::move(runs[k].positions);
    left = std::move(runLeft[k]);
    out.rounds = first.rounds + runs[k].rounds;
    out.smoothingTime = smoothing.times[k];
    out.smoothedVertices = ones(patch);
    if (out.crossing == 0) break;
  }
  out.crossingFaces = std::move(left);
  return out;
}

// each vertex's OFFSET DIRECTION: a unit vector on the outer side of every face around it where one exists (so a small move along it takes the vertex off the
// surface without crossing its own fan): from the area-weighted normal, turned toward the face it is least on the outside of, for at most 64 turns, until its
// least dot product with a face's unit normal is at least `kVisible` (or no turn improves it)
constexpr double kVisible = 0.25;
constexpr int kDoublings = 16;   // the white's start: doublings of the last smoothing time over the whole surface before giving up
struct Directions {
  std::vector<double> direction;    // [n x 3]
  std::vector<double> least;        // [n] the least dot product of the direction with a face's unit normal around the vertex (above 0: on the outer side of all)
};
Directions offsetDirections(const std::vector<double>& P, const std::vector<std::int32_t>& F) {
  const std::size_t n = P.size() / 3, nf = F.size() / 3;
  std::vector<double> faceNormal(3 * nf, 0.0), sum(P.size(), 0.0);
  std::vector<std::vector<std::int32_t>> around(n);
  for (std::size_t f = 0; f < nf; ++f) {
    const auto a = static_cast<std::size_t>(F[3 * f]), b = static_cast<std::size_t>(F[3 * f + 1]), c = static_cast<std::size_t>(F[3 * f + 2]);
    double e1[3], e2[3];
    for (std::size_t x = 0; x < 3; ++x) { e1[x] = P[3 * b + x] - P[3 * a + x]; e2[x] = P[3 * c + x] - P[3 * a + x]; }
    const double cr[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};   // twice the area along the normal
    const double l = std::sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
    for (std::size_t x = 0; x < 3; ++x) faceNormal[3 * f + x] = l > 0 ? cr[x] / l : 0.0;
    for (const std::size_t v : {a, b, c}) {
      for (std::size_t x = 0; x < 3; ++x) sum[3 * v + x] += cr[x];
      around[v].push_back(static_cast<std::int32_t>(f));
    }
  }
  Directions out;
  out.direction.assign(P.size(), 0.0);
  out.least.assign(n, -1.0);
  nxr::core::forRanges(static_cast<std::int64_t>(n), nxr::core::processThreads(), [&](std::int64_t begin, std::int64_t end) {
    for (auto v = static_cast<std::size_t>(begin); v < static_cast<std::size_t>(end); ++v) {
      double d[3] = {sum[3 * v], sum[3 * v + 1], sum[3 * v + 2]};
      const auto unit = [](double* x) {
        const double l = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
        if (l > 0) for (int k = 0; k < 3; ++k) x[k] /= l;
        return l > 0;
      };
      if (!unit(d)) continue;
      const auto least = [&](const double* x, std::size_t& which) {
        double m = 2;
        for (const std::int32_t f : around[v]) {
          const double* m3 = &faceNormal[3 * static_cast<std::size_t>(f)];
          const double dot = x[0] * m3[0] + x[1] * m3[1] + x[2] * m3[2];
          if (dot < m) { m = dot; which = static_cast<std::size_t>(f); }
        }
        return m;
      };
      std::size_t worst = 0;
      double best = least(d, worst);
      for (int turn = 0; turn < 64 && best < kVisible; ++turn) {
        double e[3];
        for (std::size_t x = 0; x < 3; ++x) e[x] = d[x] + 0.5 * faceNormal[3 * worst + x];
        if (!unit(e)) break;
        std::size_t w = 0;
        const double m = least(e, w);
        if (!(m > best)) break;
        for (int x = 0; x < 3; ++x) d[x] = e[x];
        best = m;
        worst = w;
      }
      for (std::size_t x = 0; x < 3; ++x) out.direction[3 * v + x] = d[x];
      out.least[v] = best;
    }
  });
  return out;
}

// the two surfaces as one mesh: the pial's faces after the white's vertices
std::vector<std::int32_t> bothFaces(const std::vector<std::int32_t>& faces, std::size_t vertices) {
  std::vector<std::int32_t> out = faces;
  for (const std::int32_t v : faces) out.push_back(v + static_cast<std::int32_t>(vertices));
  return out;
}

}  // namespace

RepairedPair repairWhitePial(const std::vector<double>& white, const std::vector<double>& pial, const std::vector<std::int32_t>& faces, double gap,
                             std::int64_t maxRounds, const Smoothing& smoothing, const RepairFlow& flow) {
  check(white, faces);
  check(pial, faces);
  if (white.size() != pial.size()) throw std::invalid_argument("repairWhitePial: the white and the pial have different vertex counts");
  if (!(gap > 0) || !std::isfinite(gap)) throw std::invalid_argument("repairWhitePial: `gap` is a positive distance");
  if (smoothing.rings < 0) throw std::invalid_argument("repairWhitePial: the smoothing's rings are 0 or more");
  for (std::size_t k = 0; k < smoothing.times.size(); ++k)
    if (!(smoothing.times[k] > 0) || !std::isfinite(smoothing.times[k]) || (k > 0 && !(smoothing.times[k] > smoothing.times[k - 1])))
      throw std::invalid_argument("repairWhitePial: the smoothing's times are above 0 and increasing");
  RepairedPair out;
  const Left given = measure(white, pial, faces);
  out.whiteCrossingBefore = given.whiteCrossing;
  out.pialCrossingBefore = given.pialCrossing;
  out.betweenCrossingBefore = given.between;
  out.whiteOutsideBefore = given.whiteOutside;
  out.pialInsideBefore = given.pialInside;
  if (given.total() == 0) {   // nothing to repair
    out.white = white;
    out.pial = pial;
    out.reached = static_cast<std::int64_t>(white.size() / 3) * 2;
    return out;
  }
  namespace sb = nxr::geometry::surface_barrier;
  sb::Flow barrierFlow;
  barrierFlow.barrier.separation = gap;
  barrierFlow.barrier.share = flow.share;
  barrierFlow.barrier.least = flow.least;
  barrierFlow.barrier.band = flow.band;
  barrierFlow.barrier.resolution = flow.resolution;
  barrierFlow.stepShare = flow.stepShare;
  barrierFlow.tolerance = flow.tolerance;
  barrierFlow.moveTolerance = flow.moveTolerance;
  barrierFlow.maxSteps = flow.maxSteps;
  barrierFlow.stallSteps = flow.stallSteps;
  if (!flow.gapWithinSurface) {   // the white's vertices one surface, the pial's the other
    barrierFlow.barrier.surface.assign(2 * (white.size() / 3), 0);
    std::fill(barrierFlow.barrier.surface.begin() + static_cast<std::ptrdiff_t>(white.size() / 3), barrierFlow.barrier.surface.end(), 1);
  }
  const std::size_t n = white.size() / 3;
  const Neighbours nb = neighbours(static_cast<std::int64_t>(n), faces);
  // 1. the white untangled
  UntangledWhite w = untangleWhite(white, faces, nb, maxRounds, smoothing);
  out.untangleRounds = w.rounds;
  out.smoothingTime = w.smoothingTime;
  out.smoothedVertices = w.smoothedVertices;
  // 2. the pial started on the white's outside: each vertex moved along its offset direction by 2 gap, halved at the vertices of every face that crosses (a pial face
  //    against the pial or the white), at most 20 times
  Directions directions = offsetDirections(w.positions, faces);
  // THE WHITE'S START, crossing-free with every fan open: a white the untangling left crossed, or with a crease folded past a half turn (no direction leaves its fan
  // on the outer side of every face, so the pial cannot start off it), is smoothed over those vertices grown by `smoothing.rings` rings, then twice, four and eight
  // times as many, then over the whole surface, each time of `smoothing.times` tried (all at once), the first leaving no crossing and every fan open kept; over the
  // whole surface, while none does, the last time is doubled (at most `kDoublings` times). From a start that crosses nothing the barrier keeps the white
  // uncrossed all the way back toward its input, so the result is not bounded by what the untangling left.
  {
    std::vector<std::uint8_t> bad(n, 0);
    for (std::size_t v = 0; v < n; ++v) bad[v] = directions.least[v] <= 0;
    if (w.crossing > 0) {
      for (const std::int32_t f : w.crossingFaces)   // the untangling's own crossing faces (no second whole-surface test)
        for (std::size_t k = 0; k < 3; ++k) bad[static_cast<std::size_t>(faces[3 * static_cast<std::size_t>(f) + k])] = 1;
    }
    bool clean = ones(bad) == 0;
    const std::size_t times = smoothing.times.size();
    for (std::int64_t widen = 0; widen < 5 && !clean && times > 0; ++widen) {
      std::vector<std::uint8_t> patch = bad;
      if (widen == 4) std::fill(patch.begin(), patch.end(), 1);   // the whole surface
      else
        for (std::int64_t r = 0; r < (std::max<std::int64_t>(smoothing.rings, 1) << widen); ++r) {
          std::vector<std::uint8_t> grown = patch;
          for (std::size_t v = 0; v < n; ++v)
            if (patch[v])
              for (std::int64_t j = nb.start[v]; j < nb.start[v + 1]; ++j) grown[static_cast<std::size_t>(nb.of[static_cast<std::size_t>(j)])] = 1;
          patch.swap(grown);
        }
      const auto attempt = [&](const std::vector<double>& tried) {
        const std::size_t count = tried.size();
        std::vector<std::vector<double>> smoothed(count);
        std::vector<Directions> opened(count);
        std::vector<std::uint8_t> fits(count, 0);
        nxr::core::forRanges(static_cast<std::int64_t>(count), static_cast<int>(count), [&](std::int64_t begin, std::int64_t end) {
          for (std::int64_t k = begin; k < end; ++k) {
            const auto i = static_cast<std::size_t>(k);
            smoothed[i] = smoothPatch(w.positions, nb, patch, tried[i]);
            opened[i] = offsetDirections(smoothed[i], faces);
            fits[i] = std::none_of(opened[i].least.begin(), opened[i].least.end(), [](double x) { return x <= 0; }) && ones(sm::selfIntersections(smoothed[i], faces)) == 0;
          }
        });
        for (std::size_t i = 0; i < count; ++i) {
          if (!fits[i]) continue;
          w.positions = std::move(smoothed[i]);
          w.crossing = 0;
          directions = std::move(opened[i]);
          out.foldTime = tried[i];
          out.foldVertices = ones(patch);
          return true;
        }
        return false;
      };
      clean = attempt(smoothing.times);
      double longest = *std::max_element(smoothing.times.begin(), smoothing.times.end());
      for (int doubling = 0; widen == 4 && !clean && doubling < kDoublings; ++doubling) clean = attempt({longest *= 2});
    }
  }
  const std::vector<std::int32_t> both = bothFaces(faces, n);
  const std::size_t nf = faces.size() / 3;
  std::vector<std::uint8_t> pialFaces(both.size() / 3, 0);
  std::fill(pialFaces.begin() + static_cast<std::ptrdiff_t>(nf), pialFaces.end(), 1);
  std::vector<double> start(2 * white.size()), offsets(n, 2 * gap);
  std::copy(w.positions.begin(), w.positions.end(), start.begin());
  for (int halving = 0;; ++halving) {
    for (std::size_t v = 0; v < n; ++v)
      for (std::size_t x = 0; x < 3; ++x) start[white.size() + 3 * v + x] = w.positions[3 * v + x] + offsets[v] * directions.direction[3 * v + x];
    const std::vector<std::uint8_t> crossing = sm::selfIntersections(start, both, pialFaces);
    if (ones(crossing) == 0 || halving == 20) break;
    std::vector<std::uint8_t> halve(n, 0);
    for (std::size_t f = 0; f < 2 * nf; ++f)
      if (crossing[f])
        for (std::size_t k = 0; k < 3; ++k) halve[static_cast<std::size_t>(faces[3 * (f % nf) + k])] = 1;
    for (std::size_t v = 0; v < n; ++v)
      if (halve[v]) offsets[v] *= 0.5;
  }
  out.offset = *std::min_element(offsets.begin(), offsets.end());
  // 3. both flowed toward their input under the barrier
  std::vector<double> target(2 * white.size());
  std::copy(white.begin(), white.end(), target.begin());
  std::copy(pial.begin(), pial.end(), target.begin() + static_cast<std::ptrdiff_t>(white.size()));
  sb::Flowed flowed = sb::flowToward(start, both, target, barrierFlow);
  out.steps = flowed.steps;
  out.held = flowed.held;
  out.reached = flowed.reached;
  out.settled = flowed.settled;
  out.stalled = flowed.stalled;
  out.lastLargestMove = flowed.largestMove;
  out.gridSeconds = flowed.gridSeconds;
  out.pairSeconds = flowed.pairSeconds;
  out.roundSeconds = flowed.roundSeconds;
  out.white.assign(flowed.positions.begin(), flowed.positions.begin() + static_cast<std::ptrdiff_t>(white.size()));
  out.pial.assign(flowed.positions.begin() + static_cast<std::ptrdiff_t>(white.size()), flowed.positions.end());
  double sum = 0;
  for (std::size_t v = 0; v < 2 * n; ++v) {
    double d2 = 0;
    for (std::size_t x = 0; x < 3; ++x) d2 += (flowed.positions[3 * v + x] - target[3 * v + x]) * (flowed.positions[3 * v + x] - target[3 * v + x]);
    const double d = std::sqrt(d2);
    sum += d;
    out.largestMoved = std::max(out.largestMoved, d);
  }
  out.meanMoved = sum / double(2 * n);
  const Left left = measure(out.white, out.pial, faces);
  out.whiteCrossingAfter = left.whiteCrossing;
  out.pialCrossingAfter = left.pialCrossing;
  out.betweenCrossingAfter = left.between;
  out.whiteOutsideAfter = left.whiteOutside;
  out.pialInsideAfter = left.pialInside;
  return out;
}

}  // namespace nxr::geometry::surface_repair
