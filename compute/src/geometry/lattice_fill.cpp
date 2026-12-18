// nxr::geometry::lattice_fill (lattice_fill.h): the fill of a closed surface on a lattice by supersampled scanlines.
#include "nxr/geometry/lattice_fill.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "nxr/core/parallel.h"

namespace nxr::geometry::lattice_fill {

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
  const double nudge = 1e-4 * std::sqrt(2.0);                                         // of a sub-step: no ray runs through a vertex or an edge
  // the sub-point coordinate along axis a at sub-index u (0 .. m_a - 1)
  const auto at = [&](int a, std::int64_t u) { return origin[a] + (static_cast<double>(u) + 0.5 + nudge * (a + 1)) / s * spacing[a]; };
  // the sub-index range whose coordinates lie in [lo, hi]
  const auto range = [&](int a, double lo, double hi, std::int64_t m, std::int64_t& first, std::int64_t& last) {
    first = static_cast<std::int64_t>(std::ceil((lo - origin[a]) / spacing[a] * s - 0.5 - nudge * (a + 1)));
    last = static_cast<std::int64_t>(std::floor((hi - origin[a]) / spacing[a] * s - 0.5 - nudge * (a + 1)));
    first = std::max<std::int64_t>(first, 0);
    last = std::min<std::int64_t>(last, m - 1);
  };

  // pass 1 and 2: the crossings of each column (u0, u1) with the faces, counted, then listed (CSR)
  const std::int64_t columns = m0 * m1;
  std::vector<std::int64_t> start(static_cast<std::size_t>(columns + 1), 0);
  std::vector<double> crossing;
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

}  // namespace nxr::geometry::lattice_fill
