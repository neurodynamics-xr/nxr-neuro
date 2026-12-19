#pragma once
// nxr::geometry::lattice_tetrahedra: A CONFORMING TETRAHEDRAL MESH CUT FROM A LATTICE AT NESTED CLOSED SURFACES (operations library L-M45, proposed: the
// making of a volume complex, L-M43, whose tetrahedra each lie in one region between the surfaces). No mesh generator is used: the lattice's cubes are split
// into tetrahedra, vertices near a surface are moved onto it, and the tetrahedra the surface still crosses are cut along it.
//
// The lattice: `counts` points along its three axes (row-major, the last axis fastest, as nxr::geometry::lattice), axis-aligned, point (i, j, k) at
// origin + (i h0, j h1, k h2), in the surfaces' length unit.
//
//   1. KUHN SPLIT. Each cube in the 6 tetrahedra around its diagonal from its lowest corner to its highest (corner, corner + e_a, corner + e_a + e_b, corner + 1
//      for the 6 orders (a, b, c) of the axes): the same split in every cube, so the tetrahedra of neighbouring cubes share their faces.
//   2. EACH SURFACE IN TURN, the innermost first:
//      - the signed distance phi at every vertex (negative inside): exact (the closest point and the side of its pseudo-normal, surface_measures, L-ME18) at
//        the vertices within (sqrt 3 + 1) spacings of a face's bounding box; the side alone farther away (the parity of the surface's crossings along a
//        lattice column, lattice_fill, L-M35, read at the nearest lattice point);
//      - SNAP: a vertex with 0 < |phi| < `snap` x the least spacing, not on an earlier surface, moves to its closest point on the surface (phi = 0), unless one of
//        its tetrahedra would then turn over or vanish (each moved vertex checked against its own tetrahedra, one vertex after another);
//      - CUT: an edge whose ends lie strictly on opposite sides gets one new vertex where phi, interpolated linearly along it, is 0 (one vertex an edge, shared
//        by every tetrahedron on it); each tetrahedron so cut is split into the pieces of its two sides (a tetrahedron and a prism, two prisms, a tetrahedron and
//        a pyramid, or two tetrahedra), each prism and pyramid into tetrahedra by the diagonal through the lowest vertex number of each of its quadrilaterals
//        (Dompierre, Labbe, Vallet and Camarero 1999): both sides of a shared quadrilateral take the same diagonal, so the mesh stays conforming;
//      - a vertex with |phi| below 1e-6 spacings counts as on the surface (phi = 0).
//   3. REGIONS. A tetrahedron's region is the number of surfaces it lies outside of: 0 inside the first surface, r between surfaces r - 1 and r, S outside the
//      last (the surfaces nested, each inside the next).
//   With `keep_outside` false, only the cubes with a corner inside the last surface or within the band of its distance are split, and the tetrahedra of region S
//   are left out at the end; vertices no tetrahedron uses are dropped.
// Every tetrahedron is positive in space (its vertices b - a, c - a, d - a right-handed).
// Cost: the Kuhn split and the labels O(cubes); the distances O(band vertices) closest-point searches; the cut O(cut tetrahedra); no array over cubes x faces.
// Memory: 24 bytes a vertex (positions) + 8 (phi of the surface at hand), 16 bytes a tetrahedron + 1 (its region).
#include <array>
#include <cstdint>
#include <vector>

#include "nxr/geometry/lattice_fill.h"

namespace nxr::geometry::lattice_tetrahedra {

using Counts = std::array<std::int64_t, 3>;
using Triple = std::array<double, 3>;

struct CutMesh {
  std::vector<double> positions;          // [n x 3]
  std::vector<std::int32_t> tetrahedra;   // [m x 4], each positive
  std::vector<std::int32_t> region;       // [m] the number of surfaces each lies outside of
  std::int64_t snapped = 0;               // vertices moved onto a surface
  std::int64_t snaps_refused = 0;         // vertices within the snap distance left in place (a tetrahedron would have turned over)
  std::int64_t cut_vertices = 0;          // vertices made on cut edges
  std::int64_t cut_tetrahedra = 0;        // tetrahedra split by a surface
};

/** the mesh of the lattice cut at `surfaces` (closed, nested, innermost first; positions in the lattice's unit, faces [F x 3]); `snap` in [0, 0.5) a fraction of
 *  the least spacing. std::invalid_argument for a lattice of fewer than two points along an axis, a spacing not above 0, no surface, a snap outside [0, 0.5),
 *  or a mesh of more than 2^31 - 1 vertices */
CutMesh cutLattice(const Counts& counts, const Triple& origin, const Triple& spacing, const std::vector<lattice_fill::Mesh>& surfaces, double snap,
                   bool keep_outside);

/** the least and greatest of the six dihedral angles of each tetrahedron (degrees) */
struct DihedralAngles {
  std::vector<double> least, greatest;
};
DihedralAngles dihedralAngles(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra);

}  // namespace nxr::geometry::lattice_tetrahedra
