// nxr::geometry::lattice_fill (lattice_fill.h): the fill of a closed surface on a lattice by supersampled scanlines.
#include "nxr/geometry/lattice_fill.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "nxr/core/parallel.h"

namespace nxr::geometry::lattice_fill {

namespace {
const double kNudge = 1e-4 * std::sqrt(2.0);   // of a sub-step: no ray runs through a vertex or an edge

// the crossings of every column (u0, u1) of sub-points with a surface's faces, the columns running along the lattice's LAST axis: CSR (`start` [columns + 1], `crossing`)
struct Columns {
  std::vector<std::int64_t> start;
  std::vector<double> crossing;
};
Columns buildColumns(const Counts& counts, const Triple& origin, const Triple& spacing, const std::vector<double>& positions, const std::vector<std::int64_t>& faces, int s) {
  const std::int64_t m0 = (counts[0] - 1) * s, m1 = (counts[1] - 1) * s, m2 = (counts[2] - 1) * s;
  const double nudge = kNudge;
  const auto at = [&](int a, std::int64_t u) { return origin[a] + (static_cast<double>(u) + 0.5 + nudge * (a + 1)) / s * spacing[a]; };
  const auto range = [&](int a, double lo, double hi, std::int64_t m, std::int64_t& first, std::int64_t& last) {
    first = static_cast<std::int64_t>(std::ceil((lo - origin[a]) / spacing[a] * s - 0.5 - nudge * (a + 1)));
    last = static_cast<std::int64_t>(std::floor((hi - origin[a]) / spacing[a] * s - 0.5 - nudge * (a + 1)));
    first = std::max<std::int64_t>(first, 0);
    last = std::min<std::int64_t>(last, m - 1);
  };
  (void)m2;
  Columns out;
  const std::int64_t columns = m0 * m1;
  std::vector<std::int64_t>& start = out.start;
  std::vector<double>& crossing = out.crossing;
  start.assign(static_cast<std::size_t>(columns + 1), 0);
  for (int pass = 0; pass < 2; ++pass) {
    std::vector<std::int64_t> fill;
    if (pass == 1) {
      for (std::int64_t c = 0; c < columns; ++c) start[c + 1] += start[c];
      crossing.assign(static_cast<std::size_t>(start[columns]), 0.0);
      fill.assign(start.begin(), start.end() - 1);
    }
    for (std::size_t f = 0; f < faces.size(); f += 3) {
      const double* p = &positions[3 * faces[f]];
      const double* q = &positions[3 * faces[f + 1]];
      const double* r = &positions[3 * faces[f + 2]];
      // the triangle projected on the plane of axes 0 and 1; its signed area (twice)
      const double area = (q[0] - p[0]) * (r[1] - p[1]) - (r[0] - p[0]) * (q[1] - p[1]);
      if (area == 0) continue;   // seen edge-on by every ray: no crossing
      std::int64_t a0, b0, a1, b1;
      range(0, std::min({p[0], q[0], r[0]}), std::max({p[0], q[0], r[0]}), m0, a0, b0);
      range(1, std::min({p[1], q[1], r[1]}), std::max({p[1], q[1], r[1]}), m1, a1, b1);
      for (std::int64_t u0 = a0; u0 <= b0; ++u0) {
        const double x = at(0, u0);
        for (std::int64_t u1 = a1; u1 <= b1; ++u1) {
          const double y = at(1, u1);
          // barycentric weights of (x, y) in the projected triangle
          const double wq = ((x - p[0]) * (r[1] - p[1]) - (r[0] - p[0]) * (y - p[1])) / area;
          const double wr = ((q[0] - p[0]) * (y - p[1]) - (x - p[0]) * (q[1] - p[1])) / area;
          const double wp = 1 - wq - wr;
          if (wp < 0 || wq < 0 || wr < 0) continue;
          const std::int64_t column = u0 * m1 + u1;
          if (pass == 0) ++start[column + 1];
          else crossing[static_cast<std::size_t>(fill[column]++)] = wp * p[2] + wq * q[2] + wr * r[2];
        }
      }
    }
  }

  return out;
}
}  // namespace


std::vector<double> insideFractions(const Counts& counts, const Triple& origin, const Triple& spacing, const std::vector<double>& positions,
                                    const std::vector<std::int64_t>& faces, int supersampling) {
  for (int a = 0; a < 3; ++a) {
    if (counts[a] < 2) throw std::invalid_argument("insideFractions: a lattice of at least two points along each axis");
    if (!(spacing[a] > 0)) throw std::invalid_argument("insideFractions: the spacing is above 0 along each axis");
  }
  if (supersampling < 1) throw std::invalid_argument("insideFractions: the supersampling is at least 1");
  if (positions.size() % 3 != 0 || faces.size() % 3 != 0) throw std::invalid_argument("insideFractions: positions [V x 3] and faces [F x 3]");
  const std::int64_t nv = static_cast<std::int64_t>(positions.size() / 3);
  for (const auto f : faces)
    if (f < 0 || f >= nv) throw std::invalid_argument("insideFractions: a face names vertex " + std::to_string(f) + " of " + std::to_string(nv));

  const int s = supersampling;
  const std::int64_t c0 = counts[0] - 1, c1 = counts[1] - 1, c2 = counts[2] - 1;   // cubes along each axis
  const std::int64_t m0 = c0 * s, m1 = c1 * s, m2 = c2 * s;                          // sub-points along each axis
  const double nudge = kNudge;
  // the sub-point coordinate along axis a at sub-index u (0 .. m_a - 1)
  const auto at = [&](int a, std::int64_t u) { return origin[a] + (static_cast<double>(u) + 0.5 + nudge * (a + 1)) / s * spacing[a]; };

  const Columns columns_of = buildColumns(counts, origin, spacing, positions, faces, s);
  const std::vector<std::int64_t>& start = columns_of.start;
  const std::vector<double>& crossing = columns_of.crossing;
  // pass 3: each column's sub-points inside by the parity of the crossings below them, added to their cubes. Columns of one cube row (u0 / s) write
  // only that row's cubes: the rows are independent pieces
  std::vector<double> out(static_cast<std::size_t>(c0 * c1 * c2), 0.0);
  const double each = 1.0 / (static_cast<double>(s) * s * s);
  core::forRanges(c0, core::processThreads(), [&](std::int64_t begin, std::int64_t end) {
    std::vector<double> z;
    for (std::int64_t i = begin; i < end; ++i)
      for (std::int64_t u0 = i * s; u0 < (i + 1) * s; ++u0)
        for (std::int64_t u1 = 0; u1 < m1; ++u1) {
          const std::int64_t column = u0 * m1 + u1;
          z.assign(crossing.begin() + start[column], crossing.begin() + start[column + 1]);
          if (z.empty()) continue;
          std::sort(z.begin(), z.end());
          const std::int64_t j = u1 / s;
          std::size_t below = 0;
          for (std::int64_t u2 = 0; u2 < m2; ++u2) {
            const double h = at(2, u2);
            while (below < z.size() && z[below] < h) ++below;
            if (below % 2 == 1) out[static_cast<std::size_t>((i * c1 + j) * c2 + u2 / s)] += each;
          }
        }
  });
  return out;
}

std::vector<double> cutCellEdgeStar(const Counts& counts, const Triple& origin, const Triple& spacing, const std::vector<Mesh>& surfaces,
                                    const std::vector<double>& conductivity, int supersampling) {
  for (int a = 0; a < 3; ++a) {
    if (counts[a] < 2) throw std::invalid_argument("cutCellEdgeStar: a lattice of at least two points along each axis");
    if (!(spacing[a] > 0)) throw std::invalid_argument("cutCellEdgeStar: the spacing is above 0 along each axis");
  }
  if (supersampling < 2 || supersampling % 2 != 0) throw std::invalid_argument("cutCellEdgeStar: the supersampling is even and at least 2 (a dual face spans half a cube each side of its edge)");
  if (surfaces.empty()) throw std::invalid_argument("cutCellEdgeStar: at least one surface");
  if (conductivity.size() != surfaces.size() + 1) throw std::invalid_argument("cutCellEdgeStar: one conductivity a region, " + std::to_string(surfaces.size() + 1) + " for " + std::to_string(surfaces.size()) + " surfaces");
  for (const double c : conductivity)
    if (!(c >= 0)) throw std::invalid_argument("cutCellEdgeStar: the conductivities are at least 0");
  for (const Mesh& m : surfaces) {
    if (m.positions.size() % 3 != 0 || m.faces.size() % 3 != 0) throw std::invalid_argument("cutCellEdgeStar: positions [V x 3] and faces [F x 3]");
    const std::int64_t nv = static_cast<std::int64_t>(m.positions.size() / 3);
    for (const auto f : m.faces)
      if (f < 0 || f >= nv) throw std::invalid_argument("cutCellEdgeStar: a face names vertex " + std::to_string(f) + " of " + std::to_string(nv));
  }
  const int s = supersampling;
  const std::size_t S = surfaces.size();
  const double kMetre = 1e-3;
  // the edge blocks of the lattice's complex: along axis a, (n_a - 1) x n_b x n_c points' worth, row-major over the block's own counts, blocks in axis order
  Counts dims[3];
  std::int64_t offset[3], total = 0;
  for (int a = 0; a < 3; ++a) {
    dims[a] = counts;
    dims[a][a] -= 1;
    offset[a] = total;
    total += dims[a][0] * dims[a][1] * dims[a][2];
  }
  std::vector<double> star(static_cast<std::size_t>(total), 0.0);
  for (int a = 0; a < 3; ++a) {
    // the frame whose last axis is the edges' own: (u, v, a)
    const int perm[3] = {(a + 1) % 3, (a + 2) % 3, a};
    Counts pc;
    Triple po, ps;
    for (int i = 0; i < 3; ++i) { pc[i] = counts[perm[i]]; po[i] = origin[perm[i]]; ps[i] = spacing[perm[i]]; }
    std::vector<Columns> columns(S);
    for (std::size_t k = 0; k < S; ++k) {
      std::vector<double> moved(surfaces[k].positions.size());
      for (std::size_t v = 0; v < moved.size() / 3; ++v)
        for (int i = 0; i < 3; ++i) moved[3 * v + i] = surfaces[k].positions[3 * v + perm[i]];
      columns[k] = buildColumns(pc, po, ps, moved, surfaces[k].faces, s);
    }
    const std::int64_t m1 = (pc[1] - 1) * s, m2 = (pc[2] - 1) * s, c0 = pc[0] - 1;   // sub-points along v and a; cube rows along u
    const double nudge = kNudge;
    const auto at = [&](std::int64_t u) { return po[2] + (static_cast<double>(u) + 0.5 + nudge * 3) / s * ps[2]; };
    const double dl = ps[2] * kMetre / s, area = ps[0] * kMetre / s * ps[1] * kMetre / s;   // a sub-point's length along the edge, a column's cross-section, m
    const bool airOnly = conductivity.back() == 0;
    // a cube row i's columns write to the point rows i and i + 1 of the edge block: rows of one parity are disjoint pieces
    for (int parity = 0; parity < 2; ++parity) {
      const std::int64_t rows = (c0 - parity + 1) / 2;
      if (rows <= 0) continue;
      core::forRanges(rows, core::processThreads(), [&](std::int64_t begin, std::int64_t end) {
        std::vector<std::vector<double>> z(S);
        std::vector<std::size_t> below(S);
        for (std::int64_t t = begin; t < end; ++t) {
          const std::int64_t i = 2 * t + parity;
          for (std::int64_t u0 = i * s; u0 < (i + 1) * s; ++u0) {
            const std::int64_t pu = (u0 + s / 2) / s;
            for (std::int64_t u1 = 0; u1 < m1; ++u1) {
              const std::int64_t column = u0 * m1 + u1, pv = (u1 + s / 2) / s;
              bool any = false;
              for (std::size_t k = 0; k < S; ++k) {
                z[k].assign(columns[k].crossing.begin() + columns[k].start[column], columns[k].crossing.begin() + columns[k].start[column + 1]);
                std::sort(z[k].begin(), z[k].end());
                below[k] = 0;
                any = any || !z[k].empty();
              }
              if (!any && airOnly) continue;
              double resistance = 0;
              bool blocked = false;
              for (std::int64_t u2 = 0; u2 < m2; ++u2) {
                const double h = at(u2);
                std::size_t region = S;
                for (std::size_t k = 0; k < S; ++k) {
                  while (below[k] < z[k].size() && z[k][below[k]] < h) ++below[k];
                  if (region == S && below[k] % 2 == 1) region = k;
                }
                const double sigma = conductivity[region];
                if (sigma == 0) blocked = true;
                else resistance += dl / sigma;
                if ((u2 + 1) % s == 0) {   // the column's stretch within one cube: one edge's share
                  if (!blocked && resistance > 0) {
                    std::int64_t index[3];
                    index[perm[0]] = pu;
                    index[perm[1]] = pv;
                    index[perm[2]] = u2 / s;
                    star[static_cast<std::size_t>(offset[a] + (index[0] * dims[a][1] + index[1]) * dims[a][2] + index[2])] += area / resistance;
                  }
                  resistance = 0;
                  blocked = false;
                }
              }
            }
          }
        }
      });
    }
  }
  return star;
}

}  // namespace nxr::geometry::lattice_fill
