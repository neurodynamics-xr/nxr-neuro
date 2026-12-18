// nxr::geometry::surface_measures: measures of triangle surfaces in space: the closest point on a surface, the cortex's thickness, the points
// outside a surface, the signed distance on a lattice, self-intersections and the distance between two surfaces.
//
// Positions are [n x 3] (any unit: the results are in it), faces [f x 3] counter-clockwise seen from outside (the outward normal). Candidates come
// from a uniform grid of the faces' bounding boxes (cells of twice the mean edge), searched in growing shells until no nearer face can remain.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace nxr::geometry::surface_measures {

/** the closest point to `p` on the triangle (a, b, c) */
std::array<double, 3> closestOnTriangle(const std::array<double, 3>& p, const std::array<double, 3>& a, const std::array<double, 3>& b, const std::array<double, 3>& c);
/** the squared distance between the segments [p1, q1] and [p2, q2] */
double segmentDistanceSquared(const std::array<double, 3>& p1, const std::array<double, 3>& q1, const std::array<double, 3>& p2, const std::array<double, 3>& q2);

/** for each query point: the distance to the surface, the closest point [3], its face, and the surface's unit normal there (the angle-weighted
 *  pseudo-normal, whose side is exact on a closed surface: a face's own inside it, the two faces' mean on an edge, at a vertex its faces each
 *  weighted by its angle there) */
struct Closest {
  std::vector<double> distance;
  std::vector<double> point;
  std::vector<std::int32_t> face;
  std::vector<double> normal;
};
Closest closestPoints(const std::vector<double>& positions, const std::vector<std::int32_t>& faces, const std::vector<double>& query);

/** the cortex's thickness at each vertex of two surfaces of one topology (white and pial share `faces`): the mean of the distance from the white
 *  vertex to the pial and from the pial vertex to the white, capped at `cap`. Each distance is searched from the corresponding vertex (as FreeSurfer
 *  does): a walk to the nearest vertex (at most 64 steps), then the faces around the vertex reached and its neighbours. */
std::vector<double> thickness(const std::vector<double>& white, const std::vector<double>& pial, const std::vector<std::int32_t>& faces, double cap = 5.0);

/** 1 where a point lies outside the surface: on the side of its outward normal at the closest point. Exact on a closed surface that does not
 *  cross itself; near a self-intersection the closest point can lie on a part folded through, and the side is then wrong (surface_repair first). */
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

/** the distance between two surfaces from `points` points sampled by area on each (seeded): the mean of the two directions' mean distances (ASSD)
 *  and the larger of the two 90th percentiles (HD90) */
struct SurfaceDistance {
  double assd = 0, hd90 = 0;
};
SurfaceDistance surfaceDistance(const std::vector<double>& a_positions, const std::vector<std::int32_t>& a_faces, const std::vector<double>& b_positions,
                                const std::vector<std::int32_t>& b_faces, std::int64_t points = 100000, std::uint64_t seed = 0);

}  // namespace nxr::geometry::surface_measures
