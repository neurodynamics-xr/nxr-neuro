// nxr::geometry::nested_shells: an ordered list of closed surfaces, each inside the next (the inner skull, the outer skull, the scalp), checked and repaired.
//
// The shells are ordered from the innermost to the outermost and have each its own faces (no shared topology: the white and pial pair of surface_repair.h
// shares its faces, a list of shells does not). Positions are [n x 3] (any unit: the gaps are in it), faces [f x 3] counter-clockwise seen from outside.
// A gap belongs to a neighbouring pair: the inner shell's vertices lie at least `gap` inside the outer, the outer's at least `gap` outside the inner.
//
// repairShells ports repairWhitePial's idea to N shells (surface_repair.h, L-M29): each shell's self-intersections removed by local averaging, then each
// pair's vertices moved along the other shell's normal at their closest point, in passes until one moves nothing. What it guarantees is the gap from every
// VERTEX to the other shell's SURFACE (vertex to face, the side exact once the shells do not cross themselves). The gap between an EDGE and an edge of the
// other shell is NOT guaranteed (two edges can pass closer than their vertices do); checkShells reports it exactly, so a caller sees what remains.
// Holes and handles are not repaired: checkShells reports them (a shell that is not closed, a genus above 0), and the repair leaves them as they are.
// The barrier fit of the prototype (a minimum distance kept by a collision library) is not here.
#pragma once

#include <cstdint>
#include <vector>

namespace nxr::geometry::nested_shells {

struct Shell {
  std::vector<double> positions;      // [n x 3]
  std::vector<std::int32_t> faces;    // [f x 3]
};

/** what is found of one shell: its edges (each by the number of faces it lies in: boundary 1, non-manifold above 2), whether it is closed (neither),
 *  its Betti numbers by rank (b0 pieces, b1 independent cycles, b2 closed sheets; vertices in no face count in b0), and its faces crossing another face of it */
struct ShellCheck {
  std::int64_t vertices = 0, faces = 0;
  std::int64_t boundaryEdges = 0, nonManifoldEdges = 0;
  bool closed = false;
  std::vector<std::int64_t> betti;
  std::int64_t selfCrossing = 0;
};

/** what is found of a neighbouring pair (the inner shell, the outer shell) at one gap:
 *  `crossing` the faces that cross a face of the other shell (a face already crossing its own shell is not counted);
 *  `innerNotInside` the inner's vertices not inside the outer, `outerNotOutside` the outer's vertices not outside the inner (by the signed distance);
 *  `withinGap` the inner's vertices not at least `gap` inside the outer plus the outer's not at least `gap` outside the inner;
 *  `vertexGap` the least signed distance from a vertex of one shell to the surface of the other (negative: a vertex on the wrong side);
 *  `leastGap` the exact least distance between the two surfaces, edge to edge included: `vertexGap` when it is negative, 0 when faces cross, otherwise
 *  the least of `vertexGap` and the distance between an edge of one and an edge of the other */
struct PairCheck {
  std::int64_t crossing = 0, innerNotInside = 0, outerNotOutside = 0, withinGap = 0;
  double gap = 0, vertexGap = 0, leastGap = 0;
};

struct Check {
  std::vector<ShellCheck> shells;
  std::vector<PairCheck> pairs;   // shells.size() - 1
};

/** the checks of the shells at the gaps `gaps` (one for each neighbouring pair, > 0). Throws std::invalid_argument for fewer than two shells, a shell that
 *  is not a triangle surface, or gaps that do not fit. */
Check checkShells(const std::vector<Shell>& shells, const std::vector<double>& gaps);

/** the exact least distance between two surfaces' points: vertices to faces both ways, and every edge to every edge (candidates from a uniform grid of the
 *  edges, searched within the vertex distance already found) */
double leastDistance(const std::vector<double>& positionsA, const std::vector<std::int32_t>& facesA, const std::vector<double>& positionsB,
                     const std::vector<std::int32_t>& facesB);

/** one pass: the faces crossing within each shell (before its averaging), then for each pair the inner's vertices and the outer's moved */
struct Pass {
  std::vector<std::int64_t> selfCrossing;   // each shell
  std::vector<std::int64_t> movedInner, movedOuter;   // each pair
};

struct Repaired {
  std::vector<Shell> shells;       // the same faces, the repaired positions
  std::vector<Pass> passes;
  Check before, after;
  bool settled = false;            // the last pass moved nothing
};

/** the shells repaired in at most `maxPasses` passes (`maxRounds`: the rounds of averaging that remove a shell's self-intersections); `gaps` as in checkShells.
 *  `before` and `after` are the checks of the given and the repaired shells. */
Repaired repairShells(const std::vector<Shell>& shells, const std::vector<double>& gaps, std::int64_t maxRounds = 100, std::int64_t maxPasses = 8);

}  // namespace nxr::geometry::nested_shells
