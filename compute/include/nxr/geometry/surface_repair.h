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
  std::vector<Pass> passes;
  std::int64_t whiteCrossingAfter = 0, pialCrossingAfter = 0, whiteOutsideAfter = 0, pialInsideAfter = 0;
};

/** a white and pial pair of one topology (`faces`) repaired in passes (at most `maxPasses`, until one moves nothing): each surface's
 *  self-intersections removed; then each white vertex outside the pial moved along the pial's normal at its closest point until it lies `gap`
 *  inside, and each pial vertex inside the white along the white's normal until it lies `gap` outside (by its signed distance, the side exact
 *  once the surface does not cross itself; a vertex keeps its offset across the normal, so neighbours sharing a closest point stay apart).
 *  `gap` (> 0) is in the positions' unit. */
RepairedPair repairWhitePial(const std::vector<double>& white, const std::vector<double>& pial, const std::vector<std::int32_t>& faces, double gap,
                             std::int64_t maxRounds = 100, std::int64_t maxPasses = 4);

}  // namespace nxr::geometry::surface_repair
