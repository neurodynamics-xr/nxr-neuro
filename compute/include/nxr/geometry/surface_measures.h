// nxr::geometry::surface_measures: measures of triangle surfaces in space: the closest point on a surface, the cortex's thickness, the points
// outside a surface, the signed distance on a lattice, self-intersections and the distance between two surfaces.
//
// Positions are [n x 3] (any unit: the results are in it), faces [f x 3] counter-clockwise seen from outside (the outward normal). Candidates come
// from a uniform grid of the faces' bounding boxes (cells of twice the mean edge), searched in growing shells until no nearer face can remain.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace nxr::geometry::surface_measures {

/** the closest point to `p` on the triangle (a, b, c) */
std::array<double, 3> closestOnTriangle(const std::array<double, 3>& p, const std::array<double, 3>& a, const std::array<double, 3>& b, const std::array<double, 3>& c);
/** the squared distance between the segments [p1, q1] and [p2, q2] */
double segmentDistanceSquared(const std::array<double, 3>& p1, const std::array<double, 3>& q1, const std::array<double, 3>& p2, const std::array<double, 3>& q2);

/** for each query point: the distance to the surface, the closest point [3], its face, and the surface's unit normal there (the angle-weighted
 *  pseudo-normal, whose side is exact on a closed surface: a face's own inside it, the two faces' mean on an edge, at a vertex its faces each
 *  weighted by its angle there). Where that vanishes (normals that cancel, a face with no area), the closest face's unit normal, or when that face
 *  has no area, the mean of the unit normals of the faces sharing a vertex with it; zero only when all of those have no area.
 *  `ambiguous` [m] is 1 where another face within `kClosestTie` of the mean edge length of the least distance, its closest point elsewhere, puts
 *  the point on the other side of its own plane (two sheets a hair apart, as a crease folded back onto itself): there the side can turn on a tiny move. */
constexpr double kClosestTie = 1e-4;
struct Closest {
  std::vector<double> distance;
  std::vector<double> point;
  std::vector<std::int32_t> face;
  std::vector<double> normal;
  std::vector<std::uint8_t> ambiguous;
};
Closest closestPoints(const std::vector<double>& positions, const std::vector<std::int32_t>& faces, const std::vector<double>& query);

/** the cortex's thickness at each vertex of two surfaces of one topology (white and pial share `faces`): the mean of the distance from the white
 *  vertex to the pial and from the pial vertex to the white, capped at `cap`. Each distance is searched from the corresponding vertex (as FreeSurfer
 *  does): a walk to the nearest vertex (at most 64 steps), then the faces around the vertex reached and its neighbours. */
std::vector<double> thickness(const std::vector<double>& white, const std::vector<double>& pial, const std::vector<std::int32_t>& faces, double cap = 5.0);

/** 1 where a point lies outside the surface: on the side of its outward normal at the closest point. Exact on a closed surface that does not
 *  cross itself; near a self-intersection the closest point can lie on a part folded through, and the side is then wrong (surface_repair first).
 *  Where the closest point is ambiguous (Closest::ambiguous: sheets a hair apart, a crease folded back onto itself), the side is the generalised
 *  winding number's (outside below one half), which a move smaller than the tie does not flip. */
std::vector<std::uint8_t> outside(const std::vector<double>& points, const std::vector<double>& positions, const std::vector<std::int32_t>& faces);

/** the SIGNED DISTANCE GRID of a closed surface: at the centre of every voxel of a lattice of `counts` (voxel (i, j, k) at the millimetre position `voxel_to_mm` gives it, a
 *  row-major [4 x 4] affine), the distance to the surface, negative inside and positive outside (the side of the outward pseudo-normal at the closest point, as `outside`;
 *  a voxel on the surface has the distance 0 and is positive). The values are row-major, the last axis fastest. The positions are in millimetres. Memory: the values
 *  (8 bytes a voxel) and one batch of at most `batch` voxels (about 90 bytes a voxel of working arrays); the voxels are read a plane at a time, in batches of whole planes.
 *  Throws std::invalid_argument for a surface with a boundary edge (the inside of an open surface is undefined), a face repeating a vertex or a singular map. */
std::vector<double> signedDistanceGrid(const std::vector<double>& positions, const std::vector<std::int32_t>& faces, std::array<std::int64_t, 3> counts,
                                       const std::array<double, 16>& voxel_to_mm, std::int64_t batch = 1 << 20);

/** 1 for each face that crosses a face it shares no vertex with (an edge of one through the other, either way; coplanar overlaps are not counted) */
std::vector<std::uint8_t> selfIntersections(const std::vector<double>& positions, const std::vector<std::int32_t>& faces);
/** the same, testing only the pairs with a face marked in `active` [f] (a pair of unmarked faces is not tested and not reported) */
std::vector<std::uint8_t> selfIntersections(const std::vector<double>& positions, const std::vector<std::int32_t>& faces, const std::vector<std::uint8_t>& active);

/** the self-intersection test kept between the rounds of a repair that moves few faces: the faces' grid is made once, from the positions given here;
 *  `move` boxes again only the faces named (after their vertices moved), and `crossing` tests only the pairs with a face named. Each round then costs
 *  the moved faces and their cells, never the whole surface. The faces found are those `selfIntersections` finds on the same positions (a pair is
 *  tested in the first cell both boxes share; a box outside the first positions' extent is clamped to the grid's edge cells, which keeps overlaps). */
class SelfIntersectionSearch {
 public:
  SelfIntersectionSearch(const std::vector<double>& positions, const std::vector<std::int32_t>& faces);
  ~SelfIntersectionSearch();
  SelfIntersectionSearch(const SelfIntersectionSearch&) = delete;
  SelfIntersectionSearch& operator=(const SelfIntersectionSearch&) = delete;
  /** every crossing face at the positions given at construction (the whole surface tested once), in increasing order */
  std::vector<std::int32_t> all() const;
  /** the faces `moved` boxed again at `positions` (the faces of every vertex that moved since the last call) */
  void move(const std::vector<double>& positions, const std::vector<std::int32_t>& moved);
  /** the faces of every crossing pair with a face in `active` (distinct faces), at `positions`, in increasing order; pairs of faces not named are not tested */
  std::vector<std::int32_t> crossing(const std::vector<double>& positions, const std::vector<std::int32_t>& active) const;

 private:
  struct State;
  std::unique_ptr<State> state_;
};

/** the distance between two surfaces from `points` points sampled by area on each (seeded): the mean of the two directions' mean distances (ASSD)
 *  and the larger of the two 90th percentiles (HD90) */
struct SurfaceDistance {
  double assd = 0, hd90 = 0;
};
SurfaceDistance surfaceDistance(const std::vector<double>& a_positions, const std::vector<std::int32_t>& a_faces, const std::vector<double>& b_positions,
                                const std::vector<std::int32_t>& b_faces, std::int64_t points = 100000, std::uint64_t seed = 0);

/** THE FACING-BANK GAP of each vertex of a surface (L-ME22, proposed): the least distance from the vertex to a face of a FACING BANK, the sheet of the same surface across
 *  a narrow gap (the two banks of a sulcus). A vertex u faces v when it lies within `reach` of v, their unit normals oppose (n_v . n_u < `facing_cosine`), each lies more
 *  than `clearance` in front of the other along its normal ((x_u - x_v) . n_v and (x_v - x_u) . n_u above it), and the path along the surface between them is longer
 *  than max(`geodesic_minimum`, `geodesic_factor` |x_u - x_v|) (a bounded Dijkstra on the edges up to max(`geodesic_minimum`, `geodesic_factor` `reach`): the facing
 *  sheet is not the vertex's own neighbourhood). The gap is the exact distance to the nearest face incident to a facing vertex, and that face's closest point; a vertex
 *  with no facing vertex has the distance +infinity and the point NaN. `normals` [n x 3] are the unit vertex normals (outward). Lengths in the positions' unit.
 *  Cost: the pairs within `reach` (a uniform grid of cells of `reach`), and one bounded Dijkstra for each vertex with a candidate; threaded over vertices. */
struct FacingGapOptions {
  double reach = 3.5, facing_cosine = -0.25, clearance = 0.05, geodesic_minimum = 3.0, geodesic_factor = 3.0;
  int threads = 0;
};
struct FacingGaps {
  std::vector<double> distance;   // [n]
  std::vector<double> point;      // [n x 3]
  std::vector<std::int32_t> face; // [n], -1 where none
};
FacingGaps facingGaps(const std::vector<double>& positions, const std::vector<std::int32_t>& faces, const std::vector<double>& normals, const FacingGapOptions& options = {});

}  // namespace nxr::geometry::surface_measures
