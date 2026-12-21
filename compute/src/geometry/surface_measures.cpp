// nxr::geometry::surface_measures — see nxr/geometry/surface_measures.h.
#include "nxr/geometry/surface_measures.h"

#include "nxr/core/parallel.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace nxr::geometry::surface_measures {

namespace {

using V3 = std::array<double, 3>;

V3 at(const std::vector<double>& p, std::int64_t i) { return {p[static_cast<std::size_t>(3 * i)], p[static_cast<std::size_t>(3 * i + 1)], p[static_cast<std::size_t>(3 * i + 2)]}; }
V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
V3 add(const V3& a, const V3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
V3 scale(const V3& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
double dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V3 cross(const V3& a, const V3& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
double norm(const V3& a) { return std::sqrt(dot(a, a)); }

void check(const std::vector<double>& positions, const std::vector<std::int32_t>& faces) {
  if (positions.size() % 3 != 0 || faces.size() % 3 != 0) throw std::invalid_argument("surface_measures: positions and faces are [n x 3]");
  if (faces.empty()) throw std::invalid_argument("surface_measures: a surface with no face");
  const auto n = static_cast<std::int32_t>(positions.size() / 3);
  for (std::int32_t f : faces)
    if (f < 0 || f >= n) throw std::invalid_argument("surface_measures: a face names a vertex the positions do not have");
}

}  // namespace

// the closest point to p on the triangle (a, b, c) (Ericson, Real-Time Collision Detection, 5.1.5)
V3 closestOnTriangle(const V3& p, const V3& a, const V3& b, const V3& c) {
  const V3 ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
  const double d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) return a;
  const V3 bp = sub(p, b);
  const double d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) return b;
  const double vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) return add(a, scale(ab, d1 / (d1 - d3)));
  const V3 cp = sub(p, c);
  const double d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) return c;
  const double vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) return add(a, scale(ac, d2 / (d2 - d6)));
  const double va = d3 * d6 - d5 * d4;
  if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) return add(b, scale(sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))));
  const double denom = 1 / (va + vb + vc);
  return add(a, add(scale(ab, vb * denom), scale(ac, vc * denom)));
}

// the squared distance between the segments [p1, q1] and [p2, q2] (Ericson, Real-Time Collision Detection, 5.1.9)
double segmentDistanceSquared(const V3& p1, const V3& q1, const V3& p2, const V3& q2) {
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
  const V3 d = sub(add(p1, scale(d1, s)), add(p2, scale(d2, t)));
  return dot(d, d);
}

namespace {

V3 faceNormal(const std::vector<double>& P, const std::vector<std::int32_t>& F, std::int64_t f) {
  const V3 a = at(P, F[static_cast<std::size_t>(3 * f)]), b = at(P, F[static_cast<std::size_t>(3 * f + 1)]), c = at(P, F[static_cast<std::size_t>(3 * f + 2)]);
  const V3 n = cross(sub(b, a), sub(c, a));
  const double l = norm(n);
  return l > 0 ? scale(n, 1 / l) : V3{0, 0, 0};
}

// a uniform grid of the faces' bounding boxes
class FaceGrid {
 public:
  // with `active` [f], only the cells an active face's box covers are filled (what a test of the pairs with an active face reads)
  FaceGrid(const std::vector<double>& P, const std::vector<std::int32_t>& F, const std::vector<std::uint8_t>* active = nullptr) {
    const std::int64_t nf = static_cast<std::int64_t>(F.size() / 3);
    lo_ = {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
    V3 hi{-lo_[0], -lo_[1], -lo_[2]};
    double edges = 0;
    for (std::int64_t f = 0; f < nf; ++f)
      for (int k = 0; k < 3; ++k) {
        const V3 a = at(P, F[static_cast<std::size_t>(3 * f + k)]), b = at(P, F[static_cast<std::size_t>(3 * f + (k + 1) % 3)]);
        edges += norm(sub(a, b));
        for (int x = 0; x < 3; ++x) { lo_[x] = std::min(lo_[x], a[x]); hi[x] = std::max(hi[x], a[x]); }
      }
    const double extent = std::max({hi[0] - lo_[0], hi[1] - lo_[1], hi[2] - lo_[2]});
    h_ = std::max(2 * edges / double(3 * nf), extent / 512);   // never more than 512 cells along the longest axis
    if (!(h_ > 0)) h_ = 1;
    for (int x = 0; x < 3; ++x) n_[x] = std::max<std::int64_t>(1, static_cast<std::int64_t>(std::floor((hi[x] - lo_[x]) / h_)) + 1);
    box_.resize(static_cast<std::size_t>(nf));
    for (std::int64_t f = 0; f < nf; ++f) box_[static_cast<std::size_t>(f)] = boxOf(P, F, f);
    std::unordered_set<std::int64_t> wanted;
    if (active)
      for (std::int64_t f = 0; f < nf; ++f)
        if ((*active)[static_cast<std::size_t>(f)]) {
          const auto& b = box_[static_cast<std::size_t>(f)];
          for (std::int64_t i = b[0]; i <= b[3]; ++i)
            for (std::int64_t j = b[1]; j <= b[4]; ++j)
              for (std::int64_t k = b[2]; k <= b[5]; ++k) wanted.insert(key(i, j, k));
        }
    for (std::int64_t f = 0; f < nf; ++f) {
      const auto& b = box_[static_cast<std::size_t>(f)];
      for (std::int64_t i = b[0]; i <= b[3]; ++i)
        for (std::int64_t j = b[1]; j <= b[4]; ++j)
          for (std::int64_t k = b[2]; k <= b[5]; ++k) {
            const std::int64_t c = key(i, j, k);
            if (!active || wanted.count(c)) cells_[c].push_back(static_cast<std::int32_t>(f));
          }
    }
  }
  // the cells face f's box covers, clamped to the grid
  std::array<std::int64_t, 6> boxOf(const std::vector<double>& P, const std::vector<std::int32_t>& F, std::int64_t f) const {
    std::array<std::int64_t, 6> b{};
    for (int x = 0; x < 3; ++x) {
      double mn = std::numeric_limits<double>::infinity(), mx = -mn;
      for (int k = 0; k < 3; ++k) { const double v = P[static_cast<std::size_t>(3 * F[static_cast<std::size_t>(3 * f + k)] + x)]; mn = std::min(mn, v); mx = std::max(mx, v); }
      b[static_cast<std::size_t>(x)] = cellOf(mn, x);
      b[static_cast<std::size_t>(3 + x)] = cellOf(mx, x);
    }
    return b;
  }
  // face f boxed again at P: taken out of the cells it left, put into the cells it entered (a grid made with every face)
  void move(const std::vector<double>& P, const std::vector<std::int32_t>& F, std::int32_t f) {
    const auto b = boxOf(P, F, f);
    auto& old = box_[static_cast<std::size_t>(f)];
    if (b == old) return;
    auto inside = [](const std::array<std::int64_t, 6>& x, std::int64_t i, std::int64_t j, std::int64_t k) {
      return i >= x[0] && i <= x[3] && j >= x[1] && j <= x[4] && k >= x[2] && k <= x[5];
    };
    for (std::int64_t i = old[0]; i <= old[3]; ++i)
      for (std::int64_t j = old[1]; j <= old[4]; ++j)
        for (std::int64_t k = old[2]; k <= old[5]; ++k) {
          if (inside(b, i, j, k)) continue;
          const auto it = cells_.find(key(i, j, k));
          auto& l = it->second;
          *std::find(l.begin(), l.end(), f) = l.back();
          l.pop_back();
          if (l.empty()) cells_.erase(it);
        }
    for (std::int64_t i = b[0]; i <= b[3]; ++i)
      for (std::int64_t j = b[1]; j <= b[4]; ++j)
        for (std::int64_t k = b[2]; k <= b[5]; ++k)
          if (!inside(old, i, j, k)) cells_[key(i, j, k)].push_back(f);
    old = b;
  }
  std::int64_t cellOf(double v, int x) const { return std::clamp<std::int64_t>(static_cast<std::int64_t>(std::floor((v - lo_[x]) / h_)), 0, n_[x] - 1); }
  std::int64_t key(std::int64_t i, std::int64_t j, std::int64_t k) const { return (i * n_[1] + j) * n_[2] + k; }
  const std::vector<std::int32_t>* cell(std::int64_t i, std::int64_t j, std::int64_t k) const {
    const auto it = cells_.find(key(i, j, k));
    return it == cells_.end() ? nullptr : &it->second;
  }
  double h() const { return h_; }
  const std::array<std::int64_t, 3>& n() const { return n_; }
  const std::array<std::int64_t, 6>& box(std::int64_t f) const { return box_[static_cast<std::size_t>(f)]; }
  const std::unordered_map<std::int64_t, std::vector<std::int32_t>>& cells() const { return cells_; }

 private:
  V3 lo_{};
  double h_ = 1;
  std::array<std::int64_t, 3> n_{1, 1, 1};
  std::vector<std::array<std::int64_t, 6>> box_;
  std::unordered_map<std::int64_t, std::vector<std::int32_t>> cells_;
};

// a sorted vector's q-quantile with linear interpolation (numpy's default)
double quantile(std::vector<double> v, double q) {
  std::sort(v.begin(), v.end());
  const double x = q * double(v.size() - 1);
  const auto i = static_cast<std::size_t>(std::floor(x));
  const std::size_t j = std::min(i + 1, v.size() - 1);
  return v[i] + (v[j] - v[i]) * (x - double(i));
}

std::vector<double> sampleByArea(const std::vector<double>& P, const std::vector<std::int32_t>& F, std::int64_t n, std::mt19937_64& rng) {
  const std::size_t nf = F.size() / 3;
  std::vector<double> cum(nf);
  double total = 0;
  for (std::size_t f = 0; f < nf; ++f) {
    const V3 a = at(P, F[3 * f]), b = at(P, F[3 * f + 1]), c = at(P, F[3 * f + 2]);
    total += 0.5 * norm(cross(sub(b, a), sub(c, a)));
    cum[f] = total;
  }
  auto u01 = [&] { return (double(rng() >> 11) + 0.5) / 9007199254740992.0; };
  std::vector<double> out;
  out.reserve(static_cast<std::size_t>(3 * n));
  for (std::int64_t s = 0; s < n; ++s) {
    const auto f = static_cast<std::size_t>(std::lower_bound(cum.begin(), cum.end(), u01() * total) - cum.begin());
    const std::size_t g = std::min(f, nf - 1);
    const V3 a = at(P, F[3 * g]), b = at(P, F[3 * g + 1]), c = at(P, F[3 * g + 2]);
    const double r1 = std::sqrt(u01()), r2 = u01();
    for (int x = 0; x < 3; ++x) out.push_back((1 - r1) * a[x] + r1 * (1 - r2) * b[x] + r1 * r2 * c[x]);
  }
  return out;
}

// the segment p0 -> p1 crosses the triangle (a, b, c) (Moller-Trumbore with t in [0, 1]); a segment in the triangle's plane does not
bool segmentCrosses(const V3& p0, const V3& p1, const V3& a, const V3& b, const V3& c) {
  const V3 d = sub(p1, p0), e1 = sub(b, a), e2 = sub(c, a), h = cross(d, e2);
  const double det = dot(e1, h);
  if (std::abs(det) <= 1e-12) return false;
  const double inv = 1 / det;
  const V3 s = sub(p0, a);
  const double u = inv * dot(s, h);
  if (u < 0 || u > 1) return false;
  const V3 q = cross(s, e1);
  const double w = inv * dot(d, q);
  if (w < 0 || u + w > 1) return false;
  const double t = inv * dot(e2, q);
  return t >= 0 && t <= 1;
}

}  // namespace

Closest closestPoints(const std::vector<double>& P, const std::vector<std::int32_t>& F, const std::vector<double>& query) {
  check(P, F);
  if (query.size() % 3 != 0) throw std::invalid_argument("closestPoints: the query points are [m x 3]");
  const FaceGrid grid(P, F);
  const auto nf = static_cast<std::int64_t>(F.size() / 3);
  const std::size_t m = query.size() / 3;
  Closest out;
  out.distance.resize(m);
  out.point.resize(3 * m);
  out.face.resize(m);
  out.normal.resize(3 * m);
  out.ambiguous.assign(m, 0);
  const auto& n = grid.n();
  // each query is independent: ranges of queries on the process's threads, each with its own scratch (the results are the serial loop's)
  nxr::core::forRanges(static_cast<std::int64_t>(m), nxr::core::processThreads(), [&](std::int64_t begin, std::int64_t end) {
  std::vector<std::int64_t> stamp(static_cast<std::size_t>(nf), -1);
  struct Seen {
    std::int32_t face;
    double distance;
    V3 point;
  };
  std::vector<Seen> seen;
  const double tie = kClosestTie * grid.h() / 2;   // the grid's cells are twice the mean edge
  for (std::size_t q = static_cast<std::size_t>(begin); q < static_cast<std::size_t>(end); ++q) {
    const V3 p = at(query, static_cast<std::int64_t>(q));
    const std::int64_t c[3] = {grid.cellOf(p[0], 0), grid.cellOf(p[1], 1), grid.cellOf(p[2], 2)};
    double best = std::numeric_limits<double>::infinity();
    V3 bestPoint{};
    std::int32_t bestFace = -1;
    seen.clear();
    const std::int64_t reach = std::max({n[0], n[1], n[2]});
    for (std::int64_t r = 0; r <= reach; ++r) {
      // a cell at index distance r + 1 lies at least r cells away: stop when the best is nearer than that
      for (std::int64_t i = std::max<std::int64_t>(0, c[0] - r); i <= std::min(n[0] - 1, c[0] + r); ++i)
        for (std::int64_t j = std::max<std::int64_t>(0, c[1] - r); j <= std::min(n[1] - 1, c[1] + r); ++j)
          for (std::int64_t k = std::max<std::int64_t>(0, c[2] - r); k <= std::min(n[2] - 1, c[2] + r); ++k) {
            if (std::max({std::abs(i - c[0]), std::abs(j - c[1]), std::abs(k - c[2])}) != r) continue;   // the shell only
            const auto* faces = grid.cell(i, j, k);
            if (!faces) continue;
            for (std::int32_t f : *faces) {
              if (stamp[static_cast<std::size_t>(f)] == static_cast<std::int64_t>(q)) continue;
              stamp[static_cast<std::size_t>(f)] = static_cast<std::int64_t>(q);
              const V3 x = closestOnTriangle(p, at(P, F[static_cast<std::size_t>(3 * f)]), at(P, F[static_cast<std::size_t>(3 * f + 1)]),
                                             at(P, F[static_cast<std::size_t>(3 * f + 2)]));
              const double d = norm(sub(p, x));
              seen.push_back(Seen{f, d, x});
              if (d < best) { best = d; bestPoint = x; bestFace = f; }
            }
          }
      if (best <= double(r) * grid.h()) break;
    }
    // the angle-weighted pseudo-normal (Baerentzen & Aanaes 2005), whose side is exact on a closed surface: at a vertex each face weighs its angle
    // there (a plain mean can point to the wrong side at a saddle); on an edge the two faces weigh alike; inside a face, the face's own
    V3 normal{0, 0, 0};
    for (const auto& [f, d, x] : seen) {
      if (d > best + 1e-9 * (1 + best)) continue;
      double weight = 1.0;
      for (int corner = 0; corner < 3; ++corner) {
        const V3 v = at(P, F[static_cast<std::size_t>(3 * f + corner)]);
        if (norm(sub(bestPoint, v)) > 1e-12 * (1 + norm(v))) continue;
        const V3 e1 = sub(at(P, F[static_cast<std::size_t>(3 * f + (corner + 1) % 3)]), v);
        const V3 e2 = sub(at(P, F[static_cast<std::size_t>(3 * f + (corner + 2) % 3)]), v);
        weight = std::acos(std::clamp(dot(e1, e2) / (norm(e1) * norm(e2)), -1.0, 1.0));
      }
      normal = add(normal, scale(faceNormal(P, F, f), weight));
    }
    double l = norm(normal);
    // WHEN THE PSEUDO-NORMAL VANISHES (the angle-weighted normals cancel, as on a fin folded back onto itself, or the closest face has no area): the
    // closest face's own normal; when that face has no area either, the mean of the unit normals of the faces found that share a vertex with it. A
    // zero normal would leave every caller's move along it (a repair's push off the other surface) doing nothing, pass after pass.
    if (!(l > 0) && bestFace >= 0) {
      normal = faceNormal(P, F, bestFace);
      l = norm(normal);
      if (!(l > 0)) {
        const std::int32_t* corners = &F[static_cast<std::size_t>(3 * bestFace)];
        for (const auto& [f, d, x] : seen) {
          if (f == bestFace) continue;
          bool shares = false;
          for (int a = 0; a < 3 && !shares; ++a)
            for (int b = 0; b < 3 && !shares; ++b) shares = F[static_cast<std::size_t>(3 * f + a)] == corners[b];
          if (shares) normal = add(normal, faceNormal(P, F, f));
        }
        l = norm(normal);
      }
    }
    if (l > 0) normal = scale(normal, 1 / l);
    // AMBIGUOUS (#429): another face within `tie` of the least distance, its closest point elsewhere, puts the point on the other side of its own plane
    // (two sheets a hair apart, as a crease folded back onto itself): which is nearer, and so the side, can turn on a move smaller than the tie
    {
      const double side = dot(sub(p, bestPoint), normal);
      for (const auto& [f, d, x] : seen) {
        if (d > best + tie || norm(sub(x, bestPoint)) <= 1e-9 * (1 + norm(bestPoint))) continue;
        const double other = dot(sub(p, x), faceNormal(P, F, f));
        if ((side > 0) != (other > 0)) { out.ambiguous[q] = 1; break; }
      }
    }
    out.distance[q] = best;
    out.face[q] = bestFace;
    for (int x = 0; x < 3; ++x) { out.point[3 * q + x] = bestPoint[x]; out.normal[3 * q + x] = normal[x]; }
  }
  });
  return out;
}

std::vector<double> thickness(const std::vector<double>& white, const std::vector<double>& pial, const std::vector<std::int32_t>& F, double cap) {
  check(white, F);
  check(pial, F);
  if (white.size() != pial.size()) throw std::invalid_argument("thickness: the white and pial surfaces have different vertex counts");
  const std::size_t nv = white.size() / 3;
  std::vector<std::vector<std::int32_t>> neighbours(nv), around(nv);
  for (std::size_t f = 0; f < F.size() / 3; ++f)
    for (int k = 0; k < 3; ++k) {
      const auto a = static_cast<std::size_t>(F[3 * f + k]);
      around[a].push_back(static_cast<std::int32_t>(f));
      for (int l = 1; l < 3; ++l) neighbours[a].push_back(F[3 * f + (k + l) % 3]);
    }
  for (auto& n : neighbours) { std::sort(n.begin(), n.end()); n.erase(std::unique(n.begin(), n.end()), n.end()); }
  // from each point i (corresponding to vertex i of `to`) the distance to the surface `to`
  auto distance = [&](const std::vector<double>& from, const std::vector<double>& to) {
    std::vector<double> d(nv);
    for (std::size_t i = 0; i < nv; ++i) {
      const V3 p = at(from, static_cast<std::int64_t>(i));
      auto here = static_cast<std::int32_t>(i);
      double dh = norm(sub(at(to, here), p));
      for (int step = 0; step < 64; ++step) {
        std::int32_t next = here;
        for (std::int32_t v : neighbours[static_cast<std::size_t>(here)]) {
          const double dv = norm(sub(at(to, v), p));
          if (dv < dh) { dh = dv; next = v; }
        }
        if (next == here) break;
        here = next;
      }
      double best = std::numeric_limits<double>::infinity();
      auto faces = [&](std::int32_t v) {
        for (std::int32_t f : around[static_cast<std::size_t>(v)])
          best = std::min(best, norm(sub(p, closestOnTriangle(p, at(to, F[static_cast<std::size_t>(3 * f)]), at(to, F[static_cast<std::size_t>(3 * f + 1)]),
                                                               at(to, F[static_cast<std::size_t>(3 * f + 2)])))));
      };
      faces(here);
      for (std::int32_t v : neighbours[static_cast<std::size_t>(here)]) faces(v);
      d[i] = best;
    }
    return d;
  };
  const auto a = distance(white, pial), b = distance(pial, white);
  std::vector<double> t(nv);
  for (std::size_t i = 0; i < nv; ++i) t[i] = std::min(cap, 0.5 * (a[i] + b[i]));
  return t;
}

std::vector<std::uint8_t> outside(const std::vector<double>& points, const std::vector<double>& P, const std::vector<std::int32_t>& F) {
  const Closest c = closestPoints(P, F, points);
  std::vector<std::uint8_t> out(c.distance.size());
  std::vector<std::size_t> ambiguous;
  for (std::size_t q = 0; q < out.size(); ++q) {
    double s = 0;
    for (int x = 0; x < 3; ++x) s += (points[3 * q + x] - c.point[3 * q + x]) * c.normal[3 * q + x];
    out[q] = s > 0 ? 1 : 0;
    if (c.ambiguous[q]) ambiguous.push_back(q);
  }
  // where the closest feature is ambiguous, the side is the generalised winding number's (the faces' solid angles summed, Van Oosterom & Strackee 1983):
  // outside below one half. It is continuous in the positions away from the surface, so sheets folded back onto each other cancel and a hair's move does
  // not flip the side. Its cost is every face a point, paid only by the ambiguous points (few: folded creases)
  const auto nf = static_cast<std::int64_t>(F.size() / 3);
  nxr::core::forRanges(static_cast<std::int64_t>(ambiguous.size()), nxr::core::processThreads(), [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t i = begin; i < end; ++i) {
      const std::size_t q = ambiguous[static_cast<std::size_t>(i)];
      const V3 p = at(points, static_cast<std::int64_t>(q));
      double solid = 0;
      for (std::int64_t f = 0; f < nf; ++f) {
        const V3 a = sub(at(P, F[static_cast<std::size_t>(3 * f)]), p), b = sub(at(P, F[static_cast<std::size_t>(3 * f + 1)]), p), d = sub(at(P, F[static_cast<std::size_t>(3 * f + 2)]), p);
        const double la = norm(a), lb = norm(b), ld = norm(d);
        solid += 2 * std::atan2(dot(a, cross(b, d)), la * lb * ld + dot(a, b) * ld + dot(b, d) * la + dot(d, a) * lb);
      }
      out[q] = solid / (4 * std::acos(-1.0)) < 0.5 ? 1 : 0;
    }
  });
  return out;
}

std::vector<double> signedDistanceGrid(const std::vector<double>& P, const std::vector<std::int32_t>& F, std::array<std::int64_t, 3> n, const std::array<double, 16>& m,
                                       std::int64_t batch) {
  check(P, F);
  if (n[0] < 1 || n[1] < 1 || n[2] < 1) throw std::invalid_argument("signedDistanceGrid: every count is at least 1");
  if (batch < 1) throw std::invalid_argument("signedDistanceGrid: the batch is at least one voxel");
  for (const double x : m) if (!std::isfinite(x)) throw std::invalid_argument("signedDistanceGrid: the voxel-to-mm map is finite numbers");
  if (m[12] != 0 || m[13] != 0 || m[14] != 0 || m[15] != 1) throw std::invalid_argument("signedDistanceGrid: the voxel-to-mm map's last row is 0 0 0 1 (an affine map)");
  // closed: every edge in two faces (a boundary edge leaves the inside undefined)
  {
    std::unordered_map<std::uint64_t, int> uses;
    for (std::size_t f = 0; f < F.size() / 3; ++f)
      for (int k = 0; k < 3; ++k) {
        const auto a = static_cast<std::uint64_t>(std::min(F[3 * f + k], F[3 * f + (k + 1) % 3])), b = static_cast<std::uint64_t>(std::max(F[3 * f + k], F[3 * f + (k + 1) % 3]));
        ++uses[(a << 32) | b];
      }
    for (const auto& [edge, count] : uses)
      if (count == 1) throw std::invalid_argument("signedDistanceGrid: the surface has a boundary edge: the inside of an open surface is undefined");
  }
  const std::int64_t plane = n[1] * n[2];
  const std::int64_t planes_per_batch = std::max<std::int64_t>(1, batch / plane);
  std::vector<double> out(static_cast<std::size_t>(n[0] * plane));
  std::vector<double> query;
  for (std::int64_t first = 0; first < n[0]; first += planes_per_batch) {
    const std::int64_t last = std::min(n[0], first + planes_per_batch);
    query.assign(static_cast<std::size_t>(3 * (last - first) * plane), 0.0);
    std::size_t q = 0;
    for (std::int64_t i = first; i < last; ++i)
      for (std::int64_t j = 0; j < n[1]; ++j)
        for (std::int64_t k = 0; k < n[2]; ++k, q += 3)
          for (int r = 0; r < 3; ++r) query[q + static_cast<std::size_t>(r)] = m[4 * r] * double(i) + m[4 * r + 1] * double(j) + m[4 * r + 2] * double(k) + m[4 * r + 3];
    const Closest c = closestPoints(P, F, query);
    for (std::size_t v = 0; v < c.distance.size(); ++v) {
      double s = 0;
      for (int x = 0; x < 3; ++x) s += (query[3 * v + x] - c.point[3 * v + x]) * c.normal[3 * v + x];
      out[static_cast<std::size_t>(first * plane) + v] = s > 0 || c.distance[v] == 0 ? c.distance[v] : -c.distance[v];
    }
  }
  return out;
}

namespace {
// faces f and g (sharing no vertex) cross: an edge of one through the other, either way
bool facesCross(const std::vector<double>& P, const std::vector<std::int32_t>& F, std::int32_t f, std::int32_t g) {
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b)
      if (F[3 * static_cast<std::size_t>(f) + a] == F[3 * static_cast<std::size_t>(g) + b]) return false;
  V3 x[3], y[3];
  for (int k = 0; k < 3; ++k) { x[k] = at(P, F[3 * static_cast<std::size_t>(f) + k]); y[k] = at(P, F[3 * static_cast<std::size_t>(g) + k]); }
  for (int k = 0; k < 3; ++k)
    if (segmentCrosses(x[k], x[(k + 1) % 3], y[0], y[1], y[2]) || segmentCrosses(y[k], y[(k + 1) % 3], x[0], x[1], x[2])) return true;
  return false;
}

// the cell `key` is the first both boxes share
bool firstShared(const FaceGrid& grid, std::int64_t ci, std::int64_t cj, std::int64_t ck, std::int32_t f, std::int32_t g) {
  const auto& bf = grid.box(f);
  const auto& bg = grid.box(g);
  return ci == std::max(bf[0], bg[0]) && cj == std::max(bf[1], bg[1]) && ck == std::max(bf[2], bg[2]);
}

// every cell's pairs (with an active face, when `active` is given) on the process's threads; each range keeps its crossing faces and sets them at its end
std::vector<std::uint8_t> crossingInCells(const std::vector<double>& P, const std::vector<std::int32_t>& F, const FaceGrid& grid, const std::vector<std::uint8_t>* active) {
  std::vector<std::uint8_t> bad(F.size() / 3, 0);
  std::vector<const std::pair<const std::int64_t, std::vector<std::int32_t>>*> cells;
  cells.reserve(grid.cells().size());
  for (const auto& c : grid.cells()) cells.push_back(&c);
  std::mutex merge;
  nxr::core::forRanges(static_cast<std::int64_t>(cells.size()), nxr::core::processThreads(), [&](std::int64_t begin, std::int64_t end) {
    std::vector<std::int32_t> crossing;
    for (std::int64_t c = begin; c < end; ++c) {
      const std::int64_t key = cells[static_cast<std::size_t>(c)]->first;
      const auto& faces = cells[static_cast<std::size_t>(c)]->second;
      const auto& n = grid.n();
      const std::int64_t ck = key % n[2], cj = (key / n[2]) % n[1], ci = key / (n[1] * n[2]);
      for (std::size_t s = 0; s < faces.size(); ++s)
        for (std::size_t t = s + 1; t < faces.size(); ++t) {
          const std::int32_t f = faces[s], g = faces[t];
          if (active && !(*active)[static_cast<std::size_t>(f)] && !(*active)[static_cast<std::size_t>(g)]) continue;
          // each pair once: in the first cell both boxes share
          if (!firstShared(grid, ci, cj, ck, f, g)) continue;
          if (facesCross(P, F, f, g)) { crossing.push_back(f); crossing.push_back(g); }
        }
    }
    const std::lock_guard<std::mutex> lock(merge);
    for (std::int32_t f : crossing) bad[static_cast<std::size_t>(f)] = 1;
  });
  return bad;
}

std::vector<std::uint8_t> crossingFaces(const std::vector<double>& P, const std::vector<std::int32_t>& F, const std::vector<std::uint8_t>* active) {
  check(P, F);
  const std::size_t nf = F.size() / 3;
  if (active && active->size() != nf) throw std::invalid_argument("selfIntersections: `active` has one entry a face");
  // a pair with an active face is tested in the first cell both boxes share, which lies in the active face's box: a filled cell
  const FaceGrid grid(P, F, active);
  return crossingInCells(P, F, grid, active);
}
}  // namespace

std::vector<std::uint8_t> selfIntersections(const std::vector<double>& P, const std::vector<std::int32_t>& F) { return crossingFaces(P, F, nullptr); }

std::vector<std::uint8_t> selfIntersections(const std::vector<double>& P, const std::vector<std::int32_t>& F, const std::vector<std::uint8_t>& active) {
  return crossingFaces(P, F, &active);
}

struct SelfIntersectionSearch::State {
  std::vector<std::int32_t> faces;
  FaceGrid grid;
  std::vector<double> first;            // the positions the grid was made at (for `all`)
  mutable std::vector<std::uint8_t> named;   // [f], set only during a call, for the faces named in it
  State(const std::vector<double>& P, const std::vector<std::int32_t>& F) : faces(F), grid(P, F), first(P), named(F.size() / 3, 0) {}
};

SelfIntersectionSearch::SelfIntersectionSearch(const std::vector<double>& P, const std::vector<std::int32_t>& F) {
  check(P, F);
  state_ = std::make_unique<State>(P, F);
}
SelfIntersectionSearch::~SelfIntersectionSearch() = default;

std::vector<std::int32_t> SelfIntersectionSearch::all() const {
  const auto bad = crossingInCells(state_->first, state_->faces, state_->grid, nullptr);
  std::vector<std::int32_t> out;
  for (std::size_t f = 0; f < bad.size(); ++f) if (bad[f]) out.push_back(static_cast<std::int32_t>(f));
  return out;
}

void SelfIntersectionSearch::move(const std::vector<double>& P, const std::vector<std::int32_t>& moved) {
  if (P.size() != state_->first.size()) throw std::invalid_argument("SelfIntersectionSearch: the positions are the surface's, [n x 3]");
  for (std::int32_t f : moved) state_->grid.move(P, state_->faces, f);
}

std::vector<std::int32_t> SelfIntersectionSearch::crossing(const std::vector<double>& P, const std::vector<std::int32_t>& active) const {
  if (P.size() != state_->first.size()) throw std::invalid_argument("SelfIntersectionSearch: the positions are the surface's, [n x 3]");
  const auto& F = state_->faces;
  const FaceGrid& grid = state_->grid;
  auto& named = state_->named;
  for (std::int32_t f : active) named[static_cast<std::size_t>(f)] = 1;
  // each named face against the faces of the cells its box covers: a pair in the first cell both boxes share; a pair of two named faces from the lower one
  std::vector<std::int32_t> found;
  std::mutex merge;
  nxr::core::forRanges(static_cast<std::int64_t>(active.size()), nxr::core::processThreads(), [&](std::int64_t begin, std::int64_t end) {
    std::vector<std::int32_t> crossing;
    for (std::int64_t a = begin; a < end; ++a) {
      const std::int32_t f = active[static_cast<std::size_t>(a)];
      const auto b = grid.box(f);
      for (std::int64_t i = b[0]; i <= b[3]; ++i)
        for (std::int64_t j = b[1]; j <= b[4]; ++j)
          for (std::int64_t k = b[2]; k <= b[5]; ++k) {
            const auto* cell = grid.cell(i, j, k);
            if (!cell) continue;
            for (std::int32_t g : *cell) {
              if (g == f || (named[static_cast<std::size_t>(g)] && g < f)) continue;
              if (!firstShared(grid, i, j, k, f, g)) continue;
              if (facesCross(P, F, f, g)) { crossing.push_back(f); crossing.push_back(g); }
            }
          }
    }
    const std::lock_guard<std::mutex> lock(merge);
    found.insert(found.end(), crossing.begin(), crossing.end());
  });
  for (std::int32_t f : active) named[static_cast<std::size_t>(f)] = 0;
  std::sort(found.begin(), found.end());
  found.erase(std::unique(found.begin(), found.end()), found.end());
  return found;
}

SurfaceDistance surfaceDistance(const std::vector<double>& aP, const std::vector<std::int32_t>& aF, const std::vector<double>& bP,
                                const std::vector<std::int32_t>& bF, std::int64_t points, std::uint64_t seed) {
  check(aP, aF);
  check(bP, bF);
  if (points < 1) throw std::invalid_argument("surfaceDistance: at least one point");
  std::mt19937_64 rng(seed);
  const auto ab = closestPoints(bP, bF, sampleByArea(aP, aF, points, rng)).distance;
  const auto ba = closestPoints(aP, aF, sampleByArea(bP, bF, points, rng)).distance;
  double ma = 0, mb = 0;
  for (double d : ab) ma += d;
  for (double d : ba) mb += d;
  SurfaceDistance out;
  out.assd = 0.5 * (ma / double(ab.size()) + mb / double(ba.size()));
  out.hd90 = std::max(quantile(ab, 0.9), quantile(ba, 0.9));
  return out;
}

FacingGaps facingGaps(const std::vector<double>& positions, const std::vector<std::int32_t>& faces, const std::vector<double>& normals, const FacingGapOptions& options) {
  check(positions, faces);
  const std::size_t nv = positions.size() / 3, nf = faces.size() / 3;
  if (normals.size() != positions.size()) throw std::invalid_argument("surface_measures: facing gaps need one unit normal a vertex, [n x 3]");
  if (!(options.reach > 0)) throw std::invalid_argument("surface_measures: the facing gaps' reach is above 0");
  // the edges (both ways, unique) and the faces around each vertex, as compressed rows
  std::vector<std::vector<std::int32_t>> neighbours(nv);
  std::vector<std::int64_t> face_start(nv + 1, 0);
  for (std::size_t f = 0; f < nf; ++f)
    for (int r = 0; r < 3; ++r) {
      const auto a = faces[3 * f + static_cast<std::size_t>(r)], b = faces[3 * f + static_cast<std::size_t>((r + 1) % 3)];
      neighbours[static_cast<std::size_t>(a)].push_back(b);
      neighbours[static_cast<std::size_t>(b)].push_back(a);
      ++face_start[static_cast<std::size_t>(a) + 1];
    }
  for (auto& n : neighbours) {
    std::sort(n.begin(), n.end());
    n.erase(std::unique(n.begin(), n.end()), n.end());
  }
  for (std::size_t v = 0; v < nv; ++v) face_start[v + 1] += face_start[v];
  std::vector<std::int32_t> face_of(static_cast<std::size_t>(face_start[nv]));
  {
    std::vector<std::int64_t> fill(face_start.begin(), face_start.end() - 1);
    for (std::size_t f = 0; f < nf; ++f)
      for (int r = 0; r < 3; ++r) face_of[static_cast<std::size_t>(fill[static_cast<std::size_t>(faces[3 * f + static_cast<std::size_t>(r)])]++)] = static_cast<std::int32_t>(f);
  }
  // the vertices in cells of `reach`
  const double cell = options.reach;
  auto key_of = [&](std::int64_t x, std::int64_t y, std::int64_t z) { return (x * 73856093) ^ (y * 19349663) ^ (z * 83492791); };
  std::unordered_map<std::int64_t, std::vector<std::int32_t>> grid;
  std::vector<std::array<std::int64_t, 3>> cell_of(nv);
  for (std::size_t v = 0; v < nv; ++v) {
    for (int a = 0; a < 3; ++a) cell_of[v][static_cast<std::size_t>(a)] = static_cast<std::int64_t>(std::floor(positions[3 * v + static_cast<std::size_t>(a)] / cell));
    grid[key_of(cell_of[v][0], cell_of[v][1], cell_of[v][2])].push_back(static_cast<std::int32_t>(v));
  }
  const double limit = std::max(options.geodesic_minimum, options.geodesic_factor * options.reach);
  FacingGaps out;
  out.distance.assign(nv, std::numeric_limits<double>::infinity());
  out.point.assign(3 * nv, std::numeric_limits<double>::quiet_NaN());
  out.face.assign(nv, -1);
  const int threads = options.threads > 0 ? core::resolveThreads(options.threads) : core::processThreads();
  core::forRanges(static_cast<std::int64_t>(nv), threads, [&](std::int64_t begin, std::int64_t end) {
    std::vector<double> geodesic(nv, std::numeric_limits<double>::infinity());
    std::vector<std::int32_t> touched;
    std::vector<std::pair<std::int32_t, double>> candidates;
    for (std::int64_t vi = begin; vi < end; ++vi) {
      const auto v = static_cast<std::size_t>(vi);
      const V3 xv = at(positions, vi), nvv = at(normals, vi);
      candidates.clear();
      for (std::int64_t dx = -1; dx <= 1; ++dx)
        for (std::int64_t dy = -1; dy <= 1; ++dy)
          for (std::int64_t dz = -1; dz <= 1; ++dz) {
            const auto it = grid.find(key_of(cell_of[v][0] + dx, cell_of[v][1] + dy, cell_of[v][2] + dz));
            if (it == grid.end()) continue;
            for (const std::int32_t u : it->second) {
              if (static_cast<std::size_t>(u) == v) continue;
              const auto& cu = cell_of[static_cast<std::size_t>(u)];
              if (cu[0] != cell_of[v][0] + dx || cu[1] != cell_of[v][1] + dy || cu[2] != cell_of[v][2] + dz) continue;   // a hash collision
              const V3 d = sub(at(positions, u), xv);
              const double length = norm(d);
              if (length > options.reach) continue;
              const V3 nu = at(normals, u);
              if (dot(nvv, nu) >= options.facing_cosine) continue;
              if (dot(d, nvv) <= options.clearance || -dot(d, nu) <= options.clearance) continue;
              candidates.emplace_back(u, length);
            }
          }
      if (candidates.empty()) continue;
      // the bounded Dijkstra from v
      using Item = std::pair<double, std::int32_t>;
      std::priority_queue<Item, std::vector<Item>, std::greater<Item>> queue;
      geodesic[v] = 0;
      touched.push_back(static_cast<std::int32_t>(v));
      queue.emplace(0.0, static_cast<std::int32_t>(v));
      while (!queue.empty()) {
        const auto [d, a] = queue.top();
        queue.pop();
        if (d > geodesic[static_cast<std::size_t>(a)] || d > limit) continue;
        const V3 xa = at(positions, a);
        for (const std::int32_t b : neighbours[static_cast<std::size_t>(a)]) {
          const double nd = d + norm(sub(at(positions, b), xa));
          if (nd < geodesic[static_cast<std::size_t>(b)] && nd <= limit) {
            if (std::isinf(geodesic[static_cast<std::size_t>(b)])) touched.push_back(b);
            geodesic[static_cast<std::size_t>(b)] = nd;
            queue.emplace(nd, b);
          }
        }
      }
      double best = std::numeric_limits<double>::infinity();
      V3 best_point{0, 0, 0};
      std::int32_t best_face = -1;
      for (const auto& [u, length] : candidates) {
        if (geodesic[static_cast<std::size_t>(u)] <= std::max(options.geodesic_minimum, options.geodesic_factor * length)) continue;
        for (std::int64_t k = face_start[static_cast<std::size_t>(u)]; k < face_start[static_cast<std::size_t>(u) + 1]; ++k) {
          const std::int32_t f = face_of[static_cast<std::size_t>(k)];
          const V3 q = closestOnTriangle(xv, at(positions, faces[3 * static_cast<std::size_t>(f)]), at(positions, faces[3 * static_cast<std::size_t>(f) + 1]),
                                         at(positions, faces[3 * static_cast<std::size_t>(f) + 2]));
          const double dd = norm(sub(q, xv));
          if (dd < best) {
            best = dd;
            best_point = q;
            best_face = f;
          }
        }
      }
      for (const std::int32_t t : touched) geodesic[static_cast<std::size_t>(t)] = std::numeric_limits<double>::infinity();
      touched.clear();
      if (best_face >= 0) {
        out.distance[v] = best;
        for (int a = 0; a < 3; ++a) out.point[3 * v + static_cast<std::size_t>(a)] = best_point[static_cast<std::size_t>(a)];
        out.face[v] = best_face;
      }
    }
  });
  return out;
}

}  // namespace nxr::geometry::surface_measures
