// nxr::geometry::lattice_tetrahedra: the conforming tetrahedral mesh cut from a lattice at nested closed surfaces (lattice_tetrahedra.h).
#include "nxr/geometry/lattice_tetrahedra.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>

#include "nxr/geometry/surface_measures.h"

namespace nxr::geometry::lattice_tetrahedra {

namespace {

constexpr double kPi = 3.14159265358979323846;

// six times the signed volume of (a, b, c, d)
double volume6(const std::vector<double>& p, std::int32_t a, std::int32_t b, std::int32_t c, std::int32_t d) {
  const double* A = &p[3 * static_cast<std::size_t>(a)];
  const double* B = &p[3 * static_cast<std::size_t>(b)];
  const double* C = &p[3 * static_cast<std::size_t>(c)];
  const double* D = &p[3 * static_cast<std::size_t>(d)];
  const double u0 = B[0] - A[0], u1 = B[1] - A[1], u2 = B[2] - A[2];
  const double v0 = C[0] - A[0], v1 = C[1] - A[1], v2 = C[2] - A[2];
  const double w0 = D[0] - A[0], w1 = D[1] - A[1], w2 = D[2] - A[2];
  return u0 * (v1 * w2 - v2 * w1) - u1 * (v0 * w2 - v2 * w0) + u2 * (v0 * w1 - v1 * w0);
}

struct Lattice {
  std::int64_t n0, n1, n2;
  Triple origin, spacing;
  std::int64_t index(std::int64_t i, std::int64_t j, std::int64_t k) const { return (i * n1 + j) * n2 + k; }
  std::int64_t points() const { return n0 * n1 * n2; }
  // the lattice point nearest to x, clamped to the lattice
  std::int64_t nearest(const double* x) const {
    std::int64_t c[3];
    const std::int64_t n[3] = {n0, n1, n2};
    for (int a = 0; a < 3; ++a) c[a] = std::clamp<std::int64_t>(std::llround((x[a] - origin[a]) / spacing[a]), 0, n[a] - 1);
    return index(c[0], c[1], c[2]);
  }
};

// 1 at the lattice points inside the surface: the fill of a lattice shifted by half a spacing, one sub-point a cube (that cube's centre is the point)
std::vector<std::uint8_t> insidePoints(const Lattice& g, const lattice_fill::Mesh& m) {
  const lattice_fill::Counts c{g.n0 + 1, g.n1 + 1, g.n2 + 1};
  const lattice_fill::Triple o{g.origin[0] - g.spacing[0] / 2, g.origin[1] - g.spacing[1] / 2, g.origin[2] - g.spacing[2] / 2};
  const std::vector<double> f = lattice_fill::insideFractions(c, o, g.spacing, m.positions, m.faces, 1);
  std::vector<std::uint8_t> inside(f.size());
  for (std::size_t k = 0; k < f.size(); ++k) inside[k] = f[k] > 0.5 ? 1 : 0;
  return inside;
}

// 1 at the lattice points within `band` of a face's bounding box
std::vector<std::uint8_t> bandPoints(const Lattice& g, const lattice_fill::Mesh& m, double band) {
  std::vector<std::uint8_t> mark(static_cast<std::size_t>(g.points()), 0);
  const std::int64_t n[3] = {g.n0, g.n1, g.n2};
  const std::size_t F = m.faces.size() / 3;
  for (std::size_t f = 0; f < F; ++f) {
    double lo[3], hi[3];
    for (int a = 0; a < 3; ++a) { lo[a] = std::numeric_limits<double>::infinity(); hi[a] = -lo[a]; }
    for (int v = 0; v < 3; ++v) {
      const double* x = &m.positions[3 * static_cast<std::size_t>(m.faces[3 * f + static_cast<std::size_t>(v)])];
      for (int a = 0; a < 3; ++a) { lo[a] = std::min(lo[a], x[a]); hi[a] = std::max(hi[a], x[a]); }
    }
    std::int64_t from[3], to[3];
    bool empty = false;
    for (int a = 0; a < 3; ++a) {
      from[a] = std::max<std::int64_t>(0, static_cast<std::int64_t>(std::ceil((lo[a] - band - g.origin[a]) / g.spacing[a])));
      to[a] = std::min<std::int64_t>(n[a] - 1, static_cast<std::int64_t>(std::floor((hi[a] + band - g.origin[a]) / g.spacing[a])));
      empty = empty || from[a] > to[a];
    }
    if (empty) continue;
    for (std::int64_t i = from[0]; i <= to[0]; ++i)
      for (std::int64_t j = from[1]; j <= to[1]; ++j)
        for (std::int64_t k = from[2]; k <= to[2]; ++k) mark[static_cast<std::size_t>(g.index(i, j, k))] = 1;
  }
  return mark;
}

std::uint64_t edgeKey(std::int32_t a, std::int32_t b) {
  const auto lo = static_cast<std::uint64_t>(std::min(a, b)), hi = static_cast<std::uint64_t>(std::max(a, b));
  return (lo << 32) | hi;
}

}  // namespace

CutMesh cutLattice(const Counts& counts, const Triple& origin, const Triple& spacing, const std::vector<lattice_fill::Mesh>& surfaces, double snap,
                   bool keep_outside) {
  for (int a = 0; a < 3; ++a) {
    if (counts[a] < 2) throw std::invalid_argument("cutLattice: the lattice has fewer than two points along an axis");
    if (!(spacing[a] > 0)) throw std::invalid_argument("cutLattice: a spacing is not above 0");
  }
  if (surfaces.empty()) throw std::invalid_argument("cutLattice: no surface to cut at");
  if (!(snap >= 0 && snap < 0.5)) throw std::invalid_argument("cutLattice: `snap` is a fraction of the spacing in [0, 0.5)");
  const Lattice g{counts[0], counts[1], counts[2], origin, spacing};
  if (g.points() > std::numeric_limits<std::int32_t>::max()) throw std::invalid_argument("cutLattice: more than 2^31 - 1 lattice points");
  const double h = std::min({spacing[0], spacing[1], spacing[2]}), H = std::max({spacing[0], spacing[1], spacing[2]});
  const double band = (std::sqrt(3.0) + 1) * H;                 // every vertex of a cut edge or within the snap distance lies inside it
  const double on_surface = 1e-6 * h, snap_distance = snap * h;
  const double least_volume6 = 1e-9 * h * h * h;                // a snap that leaves a tetrahedron flatter than this is refused
  const std::size_t S = surfaces.size();

  CutMesh out;
  std::vector<double>& P = out.positions;
  P.resize(static_cast<std::size_t>(3 * g.points()));
  for (std::int64_t i = 0; i < g.n0; ++i)
    for (std::int64_t j = 0; j < g.n1; ++j)
      for (std::int64_t k = 0; k < g.n2; ++k) {
        const auto v = static_cast<std::size_t>(g.index(i, j, k));
        P[3 * v] = origin[0] + static_cast<double>(i) * spacing[0];
        P[3 * v + 1] = origin[1] + static_cast<double>(j) * spacing[1];
        P[3 * v + 2] = origin[2] + static_cast<double>(k) * spacing[2];
      }

  // 1. the Kuhn split (with keep_outside false: only the cubes near or inside the last surface)
  std::vector<std::uint8_t> last_inside, last_band;
  if (!keep_outside) {
    last_inside = insidePoints(g, surfaces.back());
    last_band = bandPoints(g, surfaces.back(), band);
  }
  std::vector<std::int32_t>& T = out.tetrahedra;
  std::vector<std::uint8_t> region;   // narrowed to int32 at the end
  {
    std::int64_t kept = 0;
    std::vector<std::uint8_t> keep_cube;
    const std::int64_t cubes = (g.n0 - 1) * (g.n1 - 1) * (g.n2 - 1);
    if (!keep_outside) keep_cube.assign(static_cast<std::size_t>(cubes), 0);
    std::int64_t c = 0;
    for (std::int64_t i = 0; i + 1 < g.n0; ++i)
      for (std::int64_t j = 0; j + 1 < g.n1; ++j)
        for (std::int64_t k = 0; k + 1 < g.n2; ++k, ++c) {
          if (keep_outside) { ++kept; continue; }
          bool any = false;
          for (int b = 0; b < 8 && !any; ++b) {
            const auto v = static_cast<std::size_t>(g.index(i + (b & 1), j + ((b >> 1) & 1), k + ((b >> 2) & 1)));
            any = last_inside[v] || last_band[v];
          }
          if (any) { keep_cube[static_cast<std::size_t>(c)] = 1; ++kept; }
        }
    T.reserve(static_cast<std::size_t>(kept) * 6 * 4 * 11 / 10);
    const int orders[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    c = 0;
    for (std::int64_t i = 0; i + 1 < g.n0; ++i)
      for (std::int64_t j = 0; j + 1 < g.n1; ++j)
        for (std::int64_t k = 0; k + 1 < g.n2; ++k, ++c) {
          if (!keep_outside && !keep_cube[static_cast<std::size_t>(c)]) continue;
          for (const auto& o : orders) {
            std::int64_t at[3] = {i, j, k};
            std::int32_t v[4];
            v[0] = static_cast<std::int32_t>(g.index(at[0], at[1], at[2]));
            for (int s = 0; s < 3; ++s) {
              ++at[o[s]];
              v[s + 1] = static_cast<std::int32_t>(g.index(at[0], at[1], at[2]));
            }
            if (volume6(P, v[0], v[1], v[2], v[3]) < 0) std::swap(v[2], v[3]);
            T.insert(T.end(), v, v + 4);
          }
        }
    region.assign(T.size() / 4, 0);
  }
  last_inside.clear();
  last_inside.shrink_to_fit();
  last_band.clear();
  last_band.shrink_to_fit();

  // 2. each surface in turn
  std::vector<std::uint8_t> locked(P.size() / 3, 0);   // vertices on an earlier surface: never snapped again
  std::vector<double> phi;
  for (std::size_t s = 0; s < S; ++s) {
    const lattice_fill::Mesh& m = surfaces[s];
    const std::vector<std::uint8_t> inside = insidePoints(g, m), near = bandPoints(g, m, band);
    const std::size_t V = P.size() / 3;
    phi.assign(V, 0);
    std::vector<std::int32_t> exact;   // the vertices whose distance is measured
    for (std::size_t v = 0; v < V; ++v) {
      const auto at = static_cast<std::size_t>(v < static_cast<std::size_t>(g.points()) ? static_cast<std::int64_t>(v) : g.nearest(&P[3 * v]));
      if (near[at]) exact.push_back(static_cast<std::int32_t>(v));
      else phi[v] = inside[at] ? -band : band;
    }
    std::vector<double> query(3 * exact.size());
    for (std::size_t q = 0; q < exact.size(); ++q)
      for (int a = 0; a < 3; ++a) query[3 * q + static_cast<std::size_t>(a)] = P[3 * static_cast<std::size_t>(exact[q]) + static_cast<std::size_t>(a)];
    std::vector<std::int32_t> faces(m.faces.begin(), m.faces.end());
    const surface_measures::Closest closest = surface_measures::closestPoints(m.positions, faces, query);
    for (std::size_t q = 0; q < exact.size(); ++q) {
      const auto v = static_cast<std::size_t>(exact[q]);
      double side = 0;
      for (int a = 0; a < 3; ++a) side += (query[3 * q + static_cast<std::size_t>(a)] - closest.point[3 * q + static_cast<std::size_t>(a)]) * closest.normal[3 * q + static_cast<std::size_t>(a)];
      const double d = closest.distance[q];
      phi[v] = d < on_surface ? 0.0 : (side < 0 ? -d : d);
    }

    // SNAP: the candidates' tetrahedra (a CSR over the candidates), then each candidate moved and checked in turn
    if (snap_distance > 0) {
      std::vector<std::int32_t> candidate(V, -1);
      std::vector<std::size_t> which;   // the candidate's row in `exact` (its closest point)
      std::int32_t n_candidates = 0;
      for (std::size_t q = 0; q < exact.size(); ++q) {
        const auto v = static_cast<std::size_t>(exact[q]);
        if (!locked[v] && phi[v] != 0 && std::abs(phi[v]) < snap_distance) { candidate[v] = n_candidates++; which.push_back(q); }
      }
      if (n_candidates > 0) {
        std::vector<std::int64_t> start(static_cast<std::size_t>(n_candidates) + 1, 0);
        const std::size_t M = T.size() / 4;
        for (std::size_t t = 0; t < M; ++t)
          for (int r = 0; r < 4; ++r) {
            const std::int32_t c = candidate[static_cast<std::size_t>(T[4 * t + static_cast<std::size_t>(r)])];
            if (c >= 0) ++start[static_cast<std::size_t>(c) + 1];
          }
        for (std::size_t c = 0; c < static_cast<std::size_t>(n_candidates); ++c) start[c + 1] += start[c];
        std::vector<std::int32_t> around(static_cast<std::size_t>(start.back()));
        std::vector<std::int64_t> fill(start.begin(), start.end() - 1);
        for (std::size_t t = 0; t < M; ++t)
          for (int r = 0; r < 4; ++r) {
            const std::int32_t c = candidate[static_cast<std::size_t>(T[4 * t + static_cast<std::size_t>(r)])];
            if (c >= 0) around[static_cast<std::size_t>(fill[static_cast<std::size_t>(c)]++)] = static_cast<std::int32_t>(t);
          }
        for (std::size_t c = 0; c < static_cast<std::size_t>(n_candidates); ++c) {
          const std::size_t q = which[c];
          const auto v = static_cast<std::size_t>(exact[q]);
          const double old[3] = {P[3 * v], P[3 * v + 1], P[3 * v + 2]};
          for (int a = 0; a < 3; ++a) P[3 * v + static_cast<std::size_t>(a)] = closest.point[3 * q + static_cast<std::size_t>(a)];
          bool fine = true;
          for (std::int64_t r = start[c]; r < start[c + 1] && fine; ++r) {
            const auto t = static_cast<std::size_t>(around[static_cast<std::size_t>(r)]);
            fine = volume6(P, T[4 * t], T[4 * t + 1], T[4 * t + 2], T[4 * t + 3]) > least_volume6;
          }
          if (fine) { phi[v] = 0; ++out.snapped; }
          else { for (int a = 0; a < 3; ++a) P[3 * v + static_cast<std::size_t>(a)] = old[a]; ++out.snaps_refused; }
        }
      }
    }
    for (std::size_t v = 0; v < V; ++v) if (phi[v] == 0) locked[v] = 1;

    // CUT: the edges with ends strictly on opposite sides (one new vertex each, shared by every tetrahedron on it), placed where the exact distance is 0 along
    // the edge (regula falsi from the linear interpolation, every edge's point measured in one batch an iteration), then the tetrahedra split
    std::unordered_map<std::uint64_t, std::int32_t> cuts;
    cuts.reserve(exact.size());
    std::vector<std::int32_t> ends;   // (lower, higher) a cut edge
    {
      const std::size_t M0 = T.size() / 4;
      for (std::size_t t = 0; t < M0; ++t)
        for (int r = 0; r < 4; ++r)
          for (int q = r + 1; q < 4; ++q) {
            const std::int32_t a = T[4 * t + static_cast<std::size_t>(r)], b = T[4 * t + static_cast<std::size_t>(q)];
            if (!((phi[static_cast<std::size_t>(a)] < 0 && phi[static_cast<std::size_t>(b)] > 0) || (phi[static_cast<std::size_t>(a)] > 0 && phi[static_cast<std::size_t>(b)] < 0))) continue;
            if (cuts.emplace(edgeKey(a, b), static_cast<std::int32_t>(ends.size() / 2)).second) { ends.push_back(std::min(a, b)); ends.push_back(std::max(a, b)); }
          }
      const std::size_t C = ends.size() / 2;
      // the bracket [t0, t1] along lower -> higher, phi at its ends
      std::vector<double> t0(C, 0.0), t1(C, 1.0), f0(C), f1(C), at(C);
      for (std::size_t c = 0; c < C; ++c) { f0[c] = phi[static_cast<std::size_t>(ends[2 * c])]; f1[c] = phi[static_cast<std::size_t>(ends[2 * c + 1])]; }
      auto point = [&](std::size_t c, double t, double* out) {
        const double* x = &P[3 * static_cast<std::size_t>(ends[2 * c])];
        const double* y = &P[3 * static_cast<std::size_t>(ends[2 * c + 1])];
        for (int k = 0; k < 3; ++k) out[k] = x[k] + t * (y[k] - x[k]);
      };
      constexpr int kRefinements = 3;
      std::vector<double> query(3 * C);
      for (int iteration = 0; iteration <= kRefinements; ++iteration) {
        for (std::size_t c = 0; c < C; ++c) {
          at[c] = t0[c] + f0[c] * (t1[c] - t0[c]) / (f0[c] - f1[c]);
          point(c, at[c], &query[3 * c]);
        }
        if (iteration == kRefinements || C == 0) break;
        const surface_measures::Closest near_cut = surface_measures::closestPoints(m.positions, faces, query);
        for (std::size_t c = 0; c < C; ++c) {
          double side = 0;
          for (int k = 0; k < 3; ++k) side += (query[3 * c + static_cast<std::size_t>(k)] - near_cut.point[3 * c + static_cast<std::size_t>(k)]) * near_cut.normal[3 * c + static_cast<std::size_t>(k)];
          const double f = side < 0 ? -near_cut.distance[c] : near_cut.distance[c];
          if (f == 0) { t0[c] = t1[c] = at[c]; f0[c] = -1; f1[c] = 1; continue; }   // on the surface: stays there
          if ((f < 0) == (f0[c] < 0)) { t0[c] = at[c]; f0[c] = f; }
          else { t1[c] = at[c]; f1[c] = f; }
        }
      }
      const std::size_t first_new = P.size() / 3;
      if (first_new + C >= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) throw std::invalid_argument("cutLattice: more than 2^31 - 1 vertices");
      P.insert(P.end(), query.begin(), query.end());
      phi.resize(first_new + C, 0.0);
      locked.resize(first_new + C, 1);
      for (auto& [key, c] : cuts) c += static_cast<std::int32_t>(first_new);
      out.cut_vertices += static_cast<std::int64_t>(C);
    }
    auto cut = [&](std::int32_t a, std::int32_t b) -> std::int32_t { return cuts.at(edgeKey(a, b)); };
    const std::size_t M = T.size() / 4;
    std::size_t slot = 0;   // the parent's slot, taken by its first piece
    std::uint8_t parent_region = 0;
    bool first = true;
    auto emit = [&](std::int32_t a, std::int32_t b, std::int32_t c, std::int32_t d, int side) {
      if (volume6(P, a, b, c, d) < 0) std::swap(c, d);
      const std::uint8_t r = static_cast<std::uint8_t>(parent_region + (side > 0 ? 1 : 0));
      if (first) {
        T[4 * slot] = a; T[4 * slot + 1] = b; T[4 * slot + 2] = c; T[4 * slot + 3] = d;
        region[slot] = r;
        first = false;
      } else {
        T.push_back(a); T.push_back(b); T.push_back(c); T.push_back(d);
        region.push_back(r);
      }
    };
    // a prism (bottom p0 p1 p2, top p3 p4 p5, p_i joined to p_(i+3)) in 3 tetrahedra by the lowest-number diagonals (Dompierre et al. 1999)
    auto prism = [&](std::array<std::int32_t, 6> p, int side) {
      int low = 0;
      for (int k = 1; k < 6; ++k) if (p[static_cast<std::size_t>(k)] < p[static_cast<std::size_t>(low)]) low = k;
      // relabel: V1 the lowest, V2 V3 the rest of its triangle in order, V4 V5 V6 their partners
      const int base = low < 3 ? 0 : 3, other = 3 - base, at = low - base;
      std::int32_t V[7];
      V[1] = p[static_cast<std::size_t>(base + at)];
      V[2] = p[static_cast<std::size_t>(base + (at + 1) % 3)];
      V[3] = p[static_cast<std::size_t>(base + (at + 2) % 3)];
      V[4] = p[static_cast<std::size_t>(other + at)];
      V[5] = p[static_cast<std::size_t>(other + (at + 1) % 3)];
      V[6] = p[static_cast<std::size_t>(other + (at + 2) % 3)];
      if (std::min(V[2], V[6]) < std::min(V[3], V[5])) {
        emit(V[1], V[2], V[3], V[6], side);
        emit(V[1], V[2], V[6], V[5], side);
        emit(V[1], V[5], V[6], V[4], side);
      } else {
        emit(V[1], V[2], V[3], V[5], side);
        emit(V[1], V[5], V[3], V[6], side);
        emit(V[1], V[5], V[6], V[4], side);
      }
    };
    // a pyramid (base q0 q1 q2 q3 in order round it, apex z) in 2 tetrahedra by the base's lowest-number diagonal
    auto pyramid = [&](std::int32_t q0, std::int32_t q1, std::int32_t q2, std::int32_t q3, std::int32_t z, int side) {
      const std::int32_t low = std::min({q0, q1, q2, q3});
      if (low == q0 || low == q2) { emit(z, q0, q1, q2, side); emit(z, q0, q2, q3, side); }
      else { emit(z, q1, q2, q3, side); emit(z, q1, q3, q0, side); }
    };
    for (std::size_t t = 0; t < M; ++t) {
      std::int32_t neg[4], pos[4], zero[4];
      int nn = 0, np = 0, nz = 0;
      for (int r = 0; r < 4; ++r) {
        const std::int32_t v = T[4 * t + static_cast<std::size_t>(r)];
        const double f = phi[static_cast<std::size_t>(v)];
        if (f < 0) neg[nn++] = v;
        else if (f > 0) pos[np++] = v;
        else zero[nz++] = v;
      }
      if (nn == 0 || np == 0) {   // one side only (all four on the surface: a flat tetrahedron, taken as inside)
        if (np > 0) ++region[t];
        continue;
      }
      ++out.cut_tetrahedra;
      slot = t;
      parent_region = region[t];
      first = true;
      if (nn == 2 && np == 2) {
        const std::int32_t a1 = neg[0], a2 = neg[1], b1 = pos[0], b2 = pos[1];
        const std::int32_t c11 = cut(a1, b1), c12 = cut(a1, b2), c21 = cut(a2, b1), c22 = cut(a2, b2);
        prism({a1, c11, c12, a2, c21, c22}, -1);
        prism({b1, c11, c21, b2, c12, c22}, +1);
        continue;
      }
      // a lone vertex on one side (the minority), the rest on the other or on the surface
      const bool lone_negative = nn == 1;
      const int lone_side = lone_negative ? -1 : +1, rest_side = -lone_side;
      const std::int32_t a = lone_negative ? neg[0] : pos[0];
      const std::int32_t* rest = lone_negative ? pos : neg;
      const int n_rest = lone_negative ? np : nn;
      if (n_rest == 3) {
        const std::int32_t c1 = cut(a, rest[0]), c2 = cut(a, rest[1]), c3 = cut(a, rest[2]);
        emit(a, c1, c2, c3, lone_side);
        prism({c1, c2, c3, rest[0], rest[1], rest[2]}, rest_side);
      } else if (n_rest == 2) {   // one vertex on the surface
        const std::int32_t c1 = cut(a, rest[0]), c2 = cut(a, rest[1]);
        emit(a, zero[0], c1, c2, lone_side);
        pyramid(rest[0], rest[1], c2, c1, zero[0], rest_side);
      } else {                    // nn == np == 1: two vertices on the surface
        const std::int32_t c = cut(a, rest[0]);
        emit(a, zero[0], zero[1], c, lone_side);
        emit(rest[0], zero[0], zero[1], c, rest_side);
      }
    }
  }

  // 3. the regions; the outside left out on request; unused vertices dropped
  const std::size_t M = T.size() / 4;
  std::vector<std::int32_t> kept_tets;
  std::vector<std::int32_t> kept_region;
  if (keep_outside) {
    kept_region.assign(region.begin(), region.end());
  } else {
    std::size_t w = 0;
    kept_region.reserve(M);
    for (std::size_t t = 0; t < M; ++t) {
      if (region[t] == S) continue;
      for (int r = 0; r < 4; ++r) T[4 * w + static_cast<std::size_t>(r)] = T[4 * t + static_cast<std::size_t>(r)];
      kept_region.push_back(region[t]);
      ++w;
    }
    T.resize(4 * w);
  }
  region.clear();
  region.shrink_to_fit();
  std::vector<std::int32_t> renumber(P.size() / 3, -1);
  for (const std::int32_t v : T) renumber[static_cast<std::size_t>(v)] = 0;
  std::int32_t n = 0;
  std::vector<double> kept_positions;
  for (std::size_t v = 0; v < renumber.size(); ++v)
    if (renumber[v] == 0) {
      renumber[v] = n++;
      kept_positions.insert(kept_positions.end(), P.begin() + static_cast<std::ptrdiff_t>(3 * v), P.begin() + static_cast<std::ptrdiff_t>(3 * v + 3));
    }
  for (auto& v : T) v = renumber[static_cast<std::size_t>(v)];
  out.positions = std::move(kept_positions);
  out.region = std::move(kept_region);
  T.shrink_to_fit();
  return out;
}

DihedralAngles dihedralAngles(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra) {
  const std::size_t M = tetrahedra.size() / 4;
  DihedralAngles out;
  out.least.resize(M);
  out.greatest.resize(M);
  for (std::size_t t = 0; t < M; ++t) {
    double x[4][3];
    for (int r = 0; r < 4; ++r)
      for (int a = 0; a < 3; ++a) x[r][a] = positions[3 * static_cast<std::size_t>(tetrahedra[4 * t + static_cast<std::size_t>(r)]) + static_cast<std::size_t>(a)];
    // the unit normal of the face opposite each vertex, pointing away from that vertex (outward)
    double n[4][3];
    for (int r = 0; r < 4; ++r) {
      const int a = (r + 1) % 4, b = (r + 2) % 4, c = (r + 3) % 4;
      double u[3], v[3];
      for (int k = 0; k < 3; ++k) { u[k] = x[b][k] - x[a][k]; v[k] = x[c][k] - x[a][k]; }
      double w[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
      double towards = 0, length = 0;
      for (int k = 0; k < 3; ++k) { towards += w[k] * (x[r][k] - x[a][k]); length += w[k] * w[k]; }
      length = std::sqrt(length);
      const double sign = towards > 0 ? -1.0 : 1.0;
      for (int k = 0; k < 3; ++k) n[r][k] = length > 0 ? sign * w[k] / length : 0;
    }
    double lo = 180, hi = 0;
    for (int r = 0; r < 4; ++r)
      for (int q = r + 1; q < 4; ++q) {
        const double c = -(n[r][0] * n[q][0] + n[r][1] * n[q][1] + n[r][2] * n[q][2]);
        const double angle = std::acos(std::clamp(c, -1.0, 1.0)) * 180 / kPi;
        lo = std::min(lo, angle);
        hi = std::max(hi, angle);
      }
    out.least[t] = lo;
    out.greatest[t] = hi;
  }
  return out;
}

}  // namespace nxr::geometry::lattice_tetrahedra
