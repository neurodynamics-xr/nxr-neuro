// nxr::geometry::domain — THE CELLS A PARAMETRIC MANIFOLD IS MADE ON, on the CPU: a triangulated lattice and an icosahedral subdivision of the unit sphere.
// Pure arrays in, arrays out (no file, no mesh object). A domain is cells and the coordinates of their vertices; a parametric manifold keeps the cells and
// gives its vertices positions by formulas of the coordinates (positions_by_formulas; the library rows L-M26 and L-M27, their implementations in
// nxr/geometry/operation_implementations.h).
//   triangulated lattice      a rectangle of `vertices_u` by `vertices_v` vertices in coordinates u v (vertex (i, j) at origin + (i spacing_u, j spacing_v), i
//                             fastest); every grid square is split by its diagonal from its (i, j) corner to its (i + 1, j + 1) corner into two triangles that
//                             face +z when the positions are (u, v, 0) and the spacings are positive. 2 (vertices_u - 1)(vertices_v - 1) triangles, Euler
//                             characteristic 1 (a disc); periodic along an axis (an option) the last row wraps to the first.
//   icosahedral subdivision   an icosahedron with every triangle split in four `subdivisions` times, every vertex on the unit sphere, in coordinates x y z
//                             (the point on the sphere): 10 * 4^subdivisions + 2 vertices, 20 * 4^subdivisions triangles, Euler characteristic 2, outward-facing
//                             triangles. The vertices keep the order the splitting gives them: the icosahedron's twelve, then each triangle's three edge
//                             midpoints in the order a-b, b-c, c-a.
// std::invalid_argument, with the reason, for a parameter that does not make a domain.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace nxr::geometry::domain {

struct TriangulatedDomain {
  std::vector<std::string> coordinates;   // the names of the coordinates of a vertex, in the order of `points`' columns
  std::vector<double> points;             // [n_points x coordinates.size()], row-major: each vertex's coordinates
  std::vector<std::int32_t> faces;        // [n_faces x 3], row-major, counter-clockwise seen from +z (lattice) or from outside (sphere)
  std::int64_t n_points() const { return coordinates.empty() ? 0 : static_cast<std::int64_t>(points.size() / coordinates.size()); }
  std::int64_t n_faces() const { return static_cast<std::int64_t>(faces.size() / 3); }
};

/** the most `subdivisions` an icosahedral subdivision is made with (10 * 4^9 + 2 = 2,621,442 vertices) */
inline constexpr int kMaxIcosahedralSubdivisions = 9;
/** the most vertices a triangulated lattice is made with */
inline constexpr std::int64_t kMaxLatticeVertices = 100000000;

TriangulatedDomain icosahedral_subdivision(int subdivisions);
/** `periodic_u` / `periodic_v` (L-M26, off by default: an existing caller's cells are unchanged) glue the last vertex row of that axis to the first: the axis then has
 *  `vertices` DISTINCT vertices (at least three), the last square of the axis wraps to vertex 0 (so the period in coordinates is vertices * spacing), and no edge
 *  of that axis's ends is a boundary: periodic in both axes is a closed torus (Euler characteristic 0), in one a cylinder (two boundary loops). */
TriangulatedDomain triangulated_lattice(std::int64_t vertices_u, std::int64_t vertices_v, double origin_u, double origin_v, double spacing_u, double spacing_v, bool periodic_u = false, bool periodic_v = false);

/** THE POSITIONS OF A PARAMETRIC MANIFOLD: three formulas (x, y and z of the coordinate system) of the domain's coordinates, each evaluated once over every
 *  vertex (one column of the domain's points at a time), [n_points x 3] row-major. `domain` names the domain in a refusal ("lattice", "icosahedral").
 *  std::invalid_argument with the reason: not three formulas, a formula that does not parse, one that reads a coordinate the domain lacks, a value that is not finite. */
std::vector<double> positions_by_formulas(const TriangulatedDomain& cells, const std::vector<std::string>& formulas, const std::string& domain);

}  // namespace nxr::geometry::domain
