// nxr::geometry::glue — two closed pieces (a cortex's hemispheres) made ONE closed surface by anatomy: each piece's MEDIAL WALL is cut out EXACTLY (its
// vertices and the faces touching them, nothing more) and a BRIDGE of new vertices is grown between the two rims. A line port of the Cortical Flow Studio's
// `glueMesh` and `sourcesOf` (studio/src/studio/glue.ts), the reference: the iteration orders, the tie rules and JavaScript's rounding are kept, so on a wall
// whose exact cut is one simple loop the faces come out identical (test_glue, golden from the Studio's own function). Compiled without fused multiply-add
// (JavaScript has none). Unlike the reference, the cut is never widened: the rim the exact cut leaves is stitched as it is, a vertex it passes twice (a
// pinch) included. A wall in several pieces (a stray label) leaves several rim walks: they are joined into ONE by corridors of cortex faces (the fewest kept
// faces between the longest walk and the nearest other; the faces removed, their vertices kept, on the rim), so every vertex off the wall is still kept.
// Cortex enclosed by the wall (no path of cortex faces joins the walks), or a cortex vertex left on no kept face and off the rim, is refused with the reason.
//
//   glueMesh(P, F, wall)   P [n x 3] row-major, F [f x 3], wall [n] (1 on the medial wall: the Desikan-Killiany atlas' `unassigned`)
//     → positions: every vertex off the wall (ascending original index), then the bridge's R rings of N vertices each
//       faces:     the two cut hemispheres' faces (re-indexed), then the bridge's
//       keep:      each glued vertex's original index; −1 on the bridge (new vertices: not cortex)
//       bridge:    its vertex count, rings, area and longest edge
//       corridorFaces: per hemisphere, the cortex faces the corridors removed (0 when its cut is one walk: the faces then as without corridors, bit for bit)
//       edges:     its edge count
//   Checked: the result is a SPHERE (closed: every edge on exactly two faces; consistently oriented; connected; V − E + F = 2), else refused naming the property.
//   sourcesOf(P, g)        where each glued vertex's values come from: a kept vertex its own; a bridge vertex the inverse-distance blend of its 3 nearest
//                          CUT wall vertices (the Studio carries an estimate over the bridge this way; a forward model is zero there: not cortex)
#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace nxr::geometry::glue {

struct Bridge { std::int64_t vertices = 0, rings = 0; double area = 0, longestEdge = 0; };
struct Glued {
  std::vector<double> positions;           // [total x 3]
  std::vector<std::int32_t> faces;         // [faces x 3]
  std::vector<std::int32_t> keep;          // [total]: the original vertex, −1 on the bridge
  Bridge bridge;
  std::int64_t edges = 0;                  // its edge count (a sphere: V + F − 2)
  std::array<std::int64_t, 2> corridorFaces{};   // per hemisphere (the surface's pieces in order): the cortex faces removed by the corridors joining a wall's pieces' rims
};
Glued glueMesh(const std::vector<double>& P, const std::vector<std::int32_t>& F, const std::vector<std::uint8_t>& wall);
// the medial wall with the cortex it encloses (a cortex vertex or patch no cortex-cortex edge joins to its hemisphere's largest piece), each listed per hemisphere
std::vector<std::uint8_t> absorbEnclosedCortex(const std::vector<std::int32_t>& F, const std::vector<std::uint8_t>& wall, std::size_t n,
                                               std::array<std::vector<std::int32_t>, 2>& absorbed);

struct Sources { int k = 3; std::vector<std::int32_t> idx; std::vector<float> w; };   // [total x k]; idx −1: no source
Sources sourcesOf(const std::vector<double>& P, const Glued& g);

}  // namespace nxr::geometry::glue

namespace nxr::geometry::nearest {

template <class Scalar>
struct Result {
  std::vector<std::int32_t> vertex;   // [q] the nearest vertex of each query point
  std::vector<Scalar> distance;            // [q] its Euclidean distance, in the points' unit
};

/** Points are row-major [n x 3]. std::invalid_argument for a size that is not a multiple of 3, or for no vertex. */
template <class Scalar>
Result<Scalar> nearestVertices(const std::vector<Scalar>& positions, const std::vector<Scalar>& query);

template <class Scalar>
Result<Scalar> nearestVerticesBrute(const std::vector<Scalar>& positions, const std::vector<Scalar>& query);

}  // namespace nxr::geometry::nearest
