// nxr::geometry::analytic — SURFACES MADE FROM PARAMETERS, on the CPU: a sphere and a plane. Pure arrays in, arrays out (no file, no mesh object).
//   sphere  an icosahedron with every triangle split in four `subdivisions` times, every vertex on the sphere of the given radius about the origin:
//           10 * 4^subdivisions + 2 vertices, 20 * 4^subdivisions triangles, Euler characteristic 2, outward-facing triangles. The vertices keep the
//           order the splitting gives them: the icosahedron's twelve, then each triangle's three edge midpoints in the order a-b, b-c, c-a.
//   plane   a flat triangulated rectangle in the plane z = 0, centred on the origin: `vertices_x` by `vertices_y` vertices (the first index along x
//           fastest), `width_x` by `width_y` wide; every grid cell is split by its diagonal from its lower-left to its upper-right corner into two
//           triangles facing +z. (vertices_x - 1)(vertices_y - 1) * 2 triangles, Euler characteristic 1 (a disc).
// std::invalid_argument, with the reason, for a parameter that does not make a surface.
#pragma once
#include <cstdint>
#include <vector>

namespace nxr::geometry::analytic {

struct AnalyticSurface {
  std::vector<double> positions;      // [n_vertices x 3], row-major
  std::vector<std::int32_t> faces;    // [n_faces x 3], row-major, counter-clockwise seen from outside (sphere) or from +z (plane)
  std::int64_t n_vertices() const { return static_cast<std::int64_t>(positions.size() / 3); }
  std::int64_t n_faces() const { return static_cast<std::int64_t>(faces.size() / 3); }
};

/** the largest `subdivisions` a sphere is made with (10 * 4^9 + 2 = 2,621,442 vertices) */
inline constexpr int kMaxSphereSubdivisions = 9;

AnalyticSurface sphere(int subdivisions, double radius = 1.0);
AnalyticSurface plane(int vertices_x, int vertices_y, double width_x, double width_y);

}  // namespace nxr::geometry::analytic
