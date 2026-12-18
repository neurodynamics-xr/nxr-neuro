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

/** one pass of repairWhitePial: the crossing faces of each surface before its averaging, then the white vertices found outside the pial and
 *  the pial vertices found inside the white (each moved) */
struct Pass {
  std::int64_t whiteCrossing = 0, pialCrossing = 0, whiteOutside = 0, pialInside = 0;
};
struct RepairedPair {
  std::vector<double> white, pial;
  std::vector<Pass> passes;   // the passes of the first run, then (when the smoothing fallback ran and its time was kept) the passes of the run after it
  std::int64_t whiteCrossingAfter = 0, pialCrossingAfter = 0, whiteOutsideAfter = 0, pialInsideAfter = 0;
  /** faces that cross a face of the OTHER surface (a face already crossing its own surface is not counted): given, and left. The passes move vertices to the right
   *  side of the other surface by their signed distance; a face can still cross the other surface with every vertex on its right side. */
  std::int64_t betweenCrossingBefore = 0, betweenCrossingAfter = 0;
  double smoothingTime = 0;            // the time of the smoothing kept (0: none was needed or none kept)
  std::int64_t smoothedVertices = 0;   // the vertices of the patch it acted on
};

/** THE SMOOTHING FALLBACK. When the passes leave crossings (a face crossing its own surface or the other, a vertex on the wrong side), the crossing patches are
 *  smoothed and the passes run again: the patch is the vertices of the crossing faces and of the vertices on the wrong side, grown by `rings` rings of neighbours
 *  (the same vertices of both surfaces, which share their faces); each is replaced by the solution of the implicit umbrella smoothing (I + t L) x = x0 over the
 *  patch, L = I - D^-1 A (D the degrees, A the adjacency), the vertices outside the patch held where they are; this for each time t of `times` in turn (from the
 *  surfaces the first passes left, every time), the passes again after each, and the first time that leaves nothing is kept. When none does, the result with
 *  the fewest crossings and wrong sides is kept (the first passes' on a tie: the earlier, the smaller time). `times` are above 0 and increasing; empty: no fallback. */
struct Smoothing {
  std::vector<double> times{1, 2, 4, 8, 16, 32, 64};
  std::int64_t rings = 2;
};

/** a white and pial pair of one topology (`faces`) repaired in passes (at most `maxPasses`, until one moves nothing): each surface's
 *  self-intersections removed; then each white vertex outside the pial moved along the pial's normal at its closest point until it lies `gap`
 *  inside, and each pial vertex inside the white along the white's normal until it lies `gap` outside (by its signed distance, the side exact
 *  once the surface does not cross itself; a vertex keeps its offset across the normal, so neighbours sharing a closest point stay apart).
 *  `gap` (> 0) is in the positions' unit. When crossings remain after the passes, the smoothing fallback `smoothing` runs (above). */
RepairedPair repairWhitePial(const std::vector<double>& white, const std::vector<double>& pial, const std::vector<std::int32_t>& faces, double gap,
                             std::int64_t maxRounds = 100, std::int64_t maxPasses = 4, const Smoothing& smoothing = {});

}  // namespace nxr::geometry::surface_repair
