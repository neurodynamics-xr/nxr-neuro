// nxr::geometry::surface_barrier: a proposed step of a triangle surface's vertices limited so that the surface never crosses itself, and a surface
// flowed toward target positions under that limit.
//
// Positions are [n x 3], faces [f x 3]; several surfaces are one mesh (their positions concatenated, the faces of each after the first offset by the
// vertices before it), so the pairs within one surface and between surfaces are handled alike. The pairs are the point against a face it is not a
// vertex of, and the edge against an edge it shares no vertex with. Along the straight path x + tau s u (tau in [0, 1], u the proposed step, s each
// vertex's share of it), every pair at distance d0 at the start stays at least its FLOOR away:
//   floor = min(reach / 2, separation + (1 - share) (d0 - separation))   when d0 > separation,
//   floor = d0                                                           when separation - w <= d0 <= separation, w = max(band separation, resolution)
//                                                                        (THE BAND: a pair at the separation up to rounding counts as at it and is not
//                                                                        brought closer; no room on either side of the separation, so rounding does not
//                                                                        decide whether a pair pressed against the gap moves),
//   floor = (1 - share) d0                                               otherwise,
// so a pair already closer than `separation` never comes closer than a share of its distance, and no step closes more than `share` of the room
// above `separation`. A pair closer than `resolution` is not brought closer at all (its floor is its distance). A surface that does not cross itself at the start therefore does not cross itself after any number of steps.
//
// The method is conservative advancement (additive continuous collision detection, Li et al. 2021, as in codimensional incremental potential
// contact): the pairs come from one grid of the swept boxes of points, edges and faces (built once a step, cells of the reach, each item's box inflated by
// half the floor a pair of it can have, at most a quarter of the reach), each cell's points against its faces and edges against its edges, in parallel, a pair kept only when it can come within its floor
// under any shares of the step; each pair's time of impact from steps bounded by its distance over the largest relative motion of its four points
// (the largest difference between the steps of a vertex of one side and a vertex of the other). Cost a step: linear in the points, edges and faces, and in the pairs within reach that move. The shares are per vertex: a pair whose
// time is below 1 scales its four vertices' shares by it (each vertex keeps the smallest), and the pairs touching a changed vertex are tested again,
// for at most `maxRounds` rounds; the vertices of a pair still unresolved then are held still (share 0) until every pair is resolved.
#pragma once

#include <cstdint>
#include <vector>

namespace nxr::geometry::surface_barrier {

struct Options {
  double separation = 0;          // the distance (>= 0, in the positions' unit) no pair further apart is brought closer than
  double share = 0.9;             // the share (0 < share < 1) of the room above `separation` one step may close
  double least = 0;               // the least distance (>= 0, in the positions' unit) no pair further apart is brought closer than, whatever its floor: without
                                  // it a pair pulled together step after step closes to a tenth each step and reaches rounding; 0: a thousandth of the mean edge.
                                  // A pair already closer is brought no closer than a millionth of it, and a pair closer still not at all
  double reach = 0;               // the broad phase's reach (> 2 separation): a pair further apart than this all along the step is not tested; 0: 2 separation + the mean edge
  std::int64_t maxRounds = 16;    // rounds of shares before the vertices of unresolved pairs are held still
  std::int64_t maxIterations = 64;   // advancement steps of one pair's time of impact (what it returns when they run out is still safe)
  double band = 1e-6;              // THE BAND AT THE SEPARATION (relative, 0 <= band < 1): a pair with separation - max(band separation, resolution) <= d0 <= separation counts
                                   // as at the separation and is not brought closer (its floor is d0), so rounding decides neither which floor a pair at the separation
                                   // gets nor whether it moves
  double resolution = 0;           // the distance (>= 0, in the positions' unit) below which a pair is not brought closer at all (its floor is its distance): a realisation whose
                                   // positions are rounded more coarsely than double (float32) raises it to a few of its spacings, so rounding a step cannot close a pair
  std::vector<std::int32_t> surface; // THE SURFACES TOLD APART (empty: not): a label a vertex [n]; then `separation` is kept between two surfaces only (a pair whose four vertices
                                     // carry one label keeps the floor of separation 0: it still never crosses, and `least` holds)
};

struct Limited {
  std::vector<double> step;       // [n x 3] the allowed step
  std::vector<double> scale;      // [n] each vertex's share of its proposed step, in [0, 1]
  std::int64_t pairs = 0;         // the pairs tested (those that could come within their floor)
  std::int64_t rounds = 0;        // the rounds run
  std::int64_t held = 0;          // vertices with a proposed step held still
  double gridSeconds = 0, pairSeconds = 0, roundSeconds = 0;   // wall time of the three phases (the grid, the pair search, the rounds)
  std::int64_t candidates = 0;       // pairs whose swept boxes overlap (the pair search's candidates)
  std::int64_t exactDistances = 0;   // exact point-face or edge-edge distances computed by the pair search
};

/** the step allowed of `step` [n x 3] from `positions` [n x 3] on the mesh `faces` [f x 3]: each vertex's step scaled by its share so that no pair comes closer
 *  than its floor (above). Throws std::invalid_argument for sizes that do not match or options out of range. */
Limited limitStep(const std::vector<double>& positions, const std::vector<std::int32_t>& faces, const std::vector<double>& step, const Options& options = {});

struct Flow {
  Options barrier;
  double stepShare = 0.5;          // the longest move of a vertex in one step, as a share of the mean edge at the start (> 0)
  double tolerance = 1e-3;         // a vertex within this share of the mean edge of its target is at it (counted in `reached`)
  double moveTolerance = 1e-3;     // THE STOPPING RULE: the flow stops after the first step in which no vertex moved further than this share of the mean edge (> 0), or when every vertex
                                   // is at its target, or after `maxSteps`, whichever comes first. (Before `moveTolerance` existed `tolerance` served for both: the same default)
  std::int64_t maxSteps = 500;     // the most steps (>= 0) of the flow
  std::int64_t stallSteps = 0;     // STALL STOP (0: off): the flow also stops when the count of vertices at their target (within `tolerance`) has not improved over this many steps (>= 0)
};
struct Flowed {
  std::vector<double> positions;
  std::int64_t steps = 0;
  std::int64_t reached = 0;        // vertices at their target (within the tolerance)
  double largestLeft = 0;          // the largest distance left from a vertex to its target
  std::int64_t held = 0;           // vertices held still in the last step
  double largestMove = 0;          // the furthest any vertex moved in the last step (what the stopping rule reads), in the positions' unit
  bool stalled = false;            // true when the flow stopped because the count of vertices at their target had not improved over `stallSteps` steps
  bool settled = false;            // true when the flow stopped by the rule (every vertex at its target, or the last step's largest move below `moveTolerance`), false when it ran out of `maxSteps`
  double gridSeconds = 0, pairSeconds = 0, roundSeconds = 0;   // wall time of the barrier's three phases, summed over the steps
};

/** `positions` moved toward `target` [n x 3] in steps limited by limitStep: each vertex's step is its distance to the target capped at `stepShare` of the mean
 *  edge; a vertex whose whole remaining step is allowed is put on its target exactly. Pairs keep their floors throughout, so a mesh that does not cross itself
 *  at the start never does. */
Flowed flowToward(const std::vector<double>& positions, const std::vector<std::int32_t>& faces, const std::vector<double>& target, const Flow& flow = {});

}  // namespace nxr::geometry::surface_barrier
