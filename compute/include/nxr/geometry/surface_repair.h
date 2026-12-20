// nxr::geometry::surface_repair: a triangle surface's self-intersections removed, and a cortex's white and pial surfaces put on the right sides
// of each other.
//
// Positions are [n x 3], faces [f x 3] counter-clockwise seen from outside. Self-intersections are removed by local averaging, as FreeSurfer's
// mris_remove_intersection does (written from its description): each round, the vertices of the crossing faces and their rings move half way
// to their neighbours' mean, and only the faces touching a moved vertex are tested again. Each crossing place reaches its own rings: 1, one more
// for every 5 rounds it persists, at most 4. A vertex away from every crossing never moves.
#pragma once

#include <cstdint>
#include <vector>

namespace nxr::geometry::surface_repair {

struct Untangled {
  std::vector<double> positions;
  std::int64_t rounds = 0;          // rounds of averaging run
  std::int64_t crossingBefore = 0;  // faces crossing another face (sharing no vertex with it), before and after
  std::int64_t crossingAfter = 0;
  std::int64_t moved = 0;           // vertices moved
};

/** the surface with its self-intersections removed, after at most `maxRounds` rounds (`crossingAfter` says what is left) */
Untangled removeSelfIntersections(const std::vector<double>& positions, const std::vector<std::int32_t>& faces, std::int64_t maxRounds = 100);

/** a white and pial pair repaired, and what it was given and left */
struct RepairedPair {
  std::vector<double> white, pial;
  /** faces crossing their own surface, faces crossing a face of the OTHER surface (a face already crossing its own surface is not counted), white vertices
   *  outside the pial and pial vertices inside the white: given, and left */
  std::int64_t whiteCrossingBefore = 0, pialCrossingBefore = 0, betweenCrossingBefore = 0, whiteOutsideBefore = 0, pialInsideBefore = 0;
  std::int64_t whiteCrossingAfter = 0, pialCrossingAfter = 0, betweenCrossingAfter = 0, whiteOutsideAfter = 0, pialInsideAfter = 0;
  std::int64_t untangleRounds = 0;      // rounds of averaging that removed the white's self-intersections
  double smoothingTime = 0;             // the time of the white's smoothing kept (0: none was needed or none kept)
  std::int64_t smoothedVertices = 0;    // the vertices of the patch it acted on
  double foldTime = 0;                  // the time of the white's start smoothing (crossings or folded creases left by the untangling; 0: none needed or none found)
  std::int64_t foldVertices = 0;        // the vertices of the patch it acted on (all of them: the whole surface)
  double offset = 0;                    // the smallest offset of a pial vertex at its start off the white (0: the pair was given repaired and returned as it was)
  std::int64_t steps = 0, held = 0;     // the flow's steps, and the vertices held still in its last one
  bool stalled = false;                 // the flow stopped because the count of vertices on their inputs had not improved over `stallSteps` steps
  bool settled = false;                 // the flow stopped by its rule (the last step moved no vertex further than `moveTolerance`, or every vertex is on its input), not by `maxSteps`
  double lastLargestMove = 0;           // the furthest a vertex moved in the flow's last step (the positions' unit)
  double gridSeconds = 0, pairSeconds = 0, roundSeconds = 0;   // the flow's wall time in the barrier's three phases (the grid, the pair search, the rounds)
  std::int64_t reached = 0;             // vertices of both surfaces back on their input positions (within the flow's tolerance)
  double meanMoved = 0, largestMoved = 0;   // the distance of the vertices of both surfaces from their input positions
};

/** THE WHITE'S SMOOTHING FALLBACK. When the averaging leaves the white crossing itself, its crossing patch (the vertices of the crossing faces grown by `rings` rings
 *  of neighbours) is replaced by the solution of the implicit umbrella smoothing (I + t L) x = x0 over the patch, L = I - D^-1 A (D the degrees, A the adjacency),
 *  the vertices outside the patch held, and averaged again; for each time t of `times` in turn (each from the white the first averaging left), the first that leaves
 *  no crossing kept (none: the one leaving the fewest; a tie, the earlier). `times` are above 0 and increasing; empty: no fallback. */
struct Smoothing {
  std::vector<double> times{1, 2, 4, 8, 16, 32, 64};
  std::int64_t rings = 2;
};

/** the flow that brings the pair back toward its input under the non-crossing barrier (surface_barrier.h: its separation is the repair's `gap`) */
struct RepairFlow {
  double share = 0.9;              // the share of the room above the gap one step may close
  double least = 0;                // the least distance (in the positions' unit) the barrier lets a pair come to; 0: a thousandth of the mean edge
  double band = 1e-6;              // the barrier's band at the gap (relative): a pair within it of the gap (or within the resolution) counts as at the gap and is not brought closer (surface_barrier::Options::band)
  double resolution = 0;           // the barrier's resolution (in the positions' unit): a pair closer than it is not brought closer at all (surface_barrier::Options::resolution)
  double stepShare = 0.5;          // the longest move of a vertex in one step, as a share of the white's mean edge
  double tolerance = 1e-3;         // a share of the mean edge: a vertex this near its input is on it (counted in `reached`)
  double moveTolerance = 1e-3;     // THE STOPPING RULE, a share of the mean edge: the flow ends after the first step in which no vertex moved further than this (or when every vertex is on its input), or after `maxSteps`
  std::int64_t maxSteps = 500;
  std::int64_t stallSteps = 0;     // STALL STOP (0: off): the flow also ends when the count of vertices on their inputs has not improved over this many steps
  bool gapWithinSurface = true;    // true: the gap is kept by every pair, within the white, within the pial and between them; false: between the white and the pial only (a pair
                                   // within one surface still never crosses and keeps `least`). With a gap near the mesh's edge length, the pairs within one surface hold most
                                   // vertices short of their inputs and every step tests them again
};

/** a white and pial pair of one topology (`faces`) put in order with no crossing: a pair with nothing to repair (no face crossing its own surface or the other, no
 *  vertex on the wrong side) is returned as it was. Otherwise the pial is regrown from the white:
 *  1. the white's self-intersections are removed (removeSelfIntersections, at most `maxRounds` rounds; the smoothing fallback `smoothing` when it leaves any);
 *  2. THE WHITE'S START is made crossing-free with every fan open: where the untangling left crossings, or a crease is folded past a half turn (no direction
 *     leaves its fan on the outer side of every face), the white is smoothed over those vertices (the patch grown by `smoothing.rings` rings, then twice, four
 *     and eight times as many, then the whole surface, where the last time is doubled while none is enough, at most 16 times), the first time that opens
 *     every fan and crosses nothing kept, so the flow starts from a white that
 *     crosses nothing and the barrier keeps it so; then the pial starts at the white, each vertex moved by 2 `gap` along a direction on the outer side of every face around it (the area-weighted normal turned
 *     toward the faces it is least outside of), the offset halved at the vertices of every pial face that crosses the pial or the white (at most 20 times);
 *  3. both surfaces flow toward their input positions (surface_barrier::flowToward on the two as one mesh, separation `gap`), so no crossing appears and the white
 *     stays inside the pial: a vertex stops where its input lies across the other surface, or closer than `gap` to it.
 *  `gap` (> 0) is in the positions' unit. */
RepairedPair repairWhitePial(const std::vector<double>& white, const std::vector<double>& pial, const std::vector<std::int32_t>& faces, double gap,
                             std::int64_t maxRounds = 100, const Smoothing& smoothing = {}, const RepairFlow& flow = {});

}  // namespace nxr::geometry::surface_repair
