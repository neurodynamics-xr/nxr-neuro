#pragma once
// nxr::geometry::lattice_fill: THE FILL OF A CLOSED SURFACE on a lattice, the dual of "boundary of" (Stokes: the indicator's jump is the surface). For every
// cube of the lattice (the volume's 3-cells, between eight neighbouring points), the fraction of its volume inside a closed triangle surface, found by
// supersampling: `supersampling` sub-points along each axis of a cube (s^3 a cube), each inside or outside by the parity of the surface's crossings
// along a ray in the lattice's last axis (a scanline, one sorted list of crossings for each column of sub-points).
//
// The lattice: `counts` points along its three axes (row-major, the last axis fastest, as nxr::geometry::lattice), axis-aligned, point (i, j, k) at
// origin + (i h0, j h1, k h2), in the surface's length unit. The cubes: (n0 - 1) x (n1 - 1) x (n2 - 1), row-major, cube (i, j, k) between points
// (i..i+1, j..j+1, k..k+1). A sub-point sits at (i + (u + 1/2) / s, ...) h, nudged by a fixed irrational fraction of a sub-step so a ray never runs
// exactly through a vertex or an edge of the surface.
//
//   insideFractions(counts, origin, spacing, positions, faces, s)    [cubes] values in [0, 1]
//
// A surface of several closed pieces is filled by the parity of all their crossings (a point inside two nested pieces is outside both together:
// fill nested surfaces one at a time). An open surface gives no meaningful fraction: the caller closes it first (the checks of nested shells).
// Cost: each face visits the columns under its bounding box; each column sorts its crossings; each sub-point is visited once. No [cubes x faces] array.
#include <array>
#include <cstdint>
#include <vector>

namespace nxr::geometry::lattice_fill {

using Counts = std::array<std::int64_t, 3>;
using Triple = std::array<double, 3>;

/** the fraction of each cube inside the closed surface (`positions` [V x 3], `faces` [F x 3] vertex indices); std::invalid_argument for a lattice of fewer than two
 *  points along an axis, a spacing not above 0, `supersampling` below 1, or a face naming a vertex that does not exist */
std::vector<double> insideFractions(const Counts& counts, const Triple& origin, const Triple& spacing, const std::vector<double>& positions,
                                    const std::vector<std::int64_t>& faces, int supersampling);

/** a closed triangle surface: positions [V x 3] (the lattice's length unit), faces [F x 3] vertex indices */
struct Mesh {
  std::vector<double> positions;
  std::vector<std::int64_t> faces;
};

/** CUT-CELL CONDUCTANCES of the lattice's edges (S, the Hodge star of 1-forms with the conductivity), from nested closed surfaces (innermost first; S surfaces,
 *  S + 1 conductivities in S/m: region 0 inside the first surface, region r between surfaces r - 1 and r, region S outside the last), by the same supersampled
 *  scanlines as the fill. An edge's dual face and the edge's length make a tube (the dual face's area by the edge's length: the four quarter-cubes beside the edge);
 *  the tube holds s x s columns of s sub-points along the edge, each sub-point in the region the parity of the crossings gives it. A column conducts as its
 *  sub-points in SERIES (the current runs along the edge: the tissue lengths it crosses add as resistances, a thin insulating layer stays insulating, a
 *  sub-point of conductivity 0 blocks the column) and the columns conduct in PARALLEL (their conductances add over the area the dual face covers). For one
 *  material it is sigma A / L exactly; for a layer across the edge the harmonic mean of the tissue lengths, for a layer along it the area-weighted mean. The edges
 *  are in the order of the lattice's complex (lattice_conduction.h): the block of each axis in turn, row-major over its own counts. Cost: three scans (one an axis)
 *  of the sub-points, no array over cubes or sub-points; the same output size as the cube-averaged star. `supersampling` is even (the dual face spans half a cube
 *  each side of its edge). Edges at the lattice's border count only the columns inside it. */
std::vector<double> cutCellEdgeStar(const Counts& counts, const Triple& origin, const Triple& spacing, const std::vector<Mesh>& surfaces,
                                    const std::vector<double>& conductivity, int supersampling);

}  // namespace nxr::geometry::lattice_fill
