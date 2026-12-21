// wound_outward, mesh_defects, distinct_edges, face_connected_pieces, round_sphere and separate_coincident_vertices (geometry/mesh_checks.h) on small synthetic meshes with exact answers.
#include <array>
#include <cmath>
#include <iostream>
#include <vector>

#include "nxr/geometry/mesh_checks.h"

static int failures = 0;
#define EXPECT(cond, msg) do { if (cond) std::cout << "  [PASS] " << msg << "\n"; else { std::cout << "  [FAIL] " << msg << "\n"; ++failures; } } while (0)
using namespace nxr::geometry;

int main() {
  // a tetrahedron (volume 1/6) wound outward, and the same wound inward; a second, far tetrahedron wound inward; a vertex in no face
  const std::vector<double> positions = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1,   10, 0, 0, 11, 0, 0, 10, 1, 0, 10, 0, 1,   5, 5, 5};
  const std::vector<std::int32_t> outward = {0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3};
  std::vector<std::int32_t> both = {0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2,   4, 5, 6, 4, 7, 5, 4, 6, 7, 5, 7, 6};
  std::vector<std::int64_t> flipped;
  const std::vector<std::int32_t> wound = wound_outward(positions, both, &flipped);
  const std::vector<std::int32_t> expected = {0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3,   4, 6, 5, 4, 5, 7, 4, 7, 6, 5, 6, 7};
  EXPECT(wound == expected && (flipped == std::vector<std::int64_t>{0, 1}), "two inward tetrahedra reversed (components 0 and 1)");
  flipped.clear();
  EXPECT(wound_outward(positions, outward, &flipped) == outward && flipped.empty(), "an outward tetrahedron is left as it is");
  const std::vector<std::int32_t> open = {0, 1, 2};
  EXPECT(wound_outward(positions, open) == open, "an open sheet (volume 0) is left as it is");

  const MeshDefects clean = mesh_defects(positions, outward);
  EXPECT(clean.vertices == 9 && clean.faces == 4 && clean.non_manifold_edges == 0 && clean.boundary_edges == 0 && clean.inconsistent_winding_edges == 0 &&
         clean.duplicate_faces == 0 && clean.degenerate_faces == 0 && clean.isolated_vertices == 5, "a closed tetrahedron: no defect, five vertices in no face");
  // one face reversed: three edges traversed twice in one direction; a duplicate face and a degenerate one added
  const std::vector<std::int32_t> broken = {0, 1, 2, 0, 1, 3, 0, 3, 2, 1, 2, 3, 0, 2, 1, 4, 4, 5};
  const MeshDefects d = mesh_defects(positions, broken);
  std::cout << "    defects: non-manifold " << d.non_manifold_edges << ", boundary " << d.boundary_edges << ", inconsistent " << d.inconsistent_winding_edges
            << ", duplicate " << d.duplicate_faces << ", degenerate " << d.degenerate_faces << ", isolated " << d.isolated_vertices << "\n";
  EXPECT(d.non_manifold_edges == 3 && d.boundary_edges == 1 && d.inconsistent_winding_edges == 3 && d.duplicate_faces == 1 && d.degenerate_faces == 1 &&
         d.isolated_vertices == 3, "reversed, duplicated and degenerate faces counted");

  EXPECT((distinct_edges(outward) == std::vector<std::int32_t>{0, 1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 3}), "a tetrahedron's six edges, lower vertex first, in order");
  EXPECT(face_connected_pieces(both, 9) == 2 && face_connected_pieces(open, 9) == 1 && face_connected_pieces({}, 9) == 0, "pieces: two tetrahedra, one sheet, none");

  // a regular octahedron of radius 2 about (1, 2, 3), wound outward: its round sphere exactly; one face reversed, or a tetrahedron (not round): none
  std::vector<double> octahedron;
  for (int axis = 0; axis < 3; ++axis)
    for (const double sign : {1.0, -1.0}) {
      const double centre[3] = {1, 2, 3};
      for (int c = 0; c < 3; ++c) octahedron.push_back(centre[c] + (c == axis ? 2 * sign : 0.0));
    }
  std::vector<std::int32_t> eight = {0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5};
  const auto sphere = round_sphere(octahedron, eight);
  const auto near = [](double a, double b) { return std::abs(a - b) < 1e-12; };
  EXPECT(sphere && near((*sphere)[0], 2) && near((*sphere)[1], 1) && near((*sphere)[2], 2) && near((*sphere)[3], 3), "an outward octahedron: radius 2 about (1, 2, 3)");
  std::swap(eight[1], eight[2]);
  EXPECT(!round_sphere(octahedron, eight), "one face reversed: no round sphere");
  EXPECT(!round_sphere(std::vector<double>(positions.begin(), positions.begin() + 12), outward), "a tetrahedron (its corners at unequal distances from their mean): none");

  // a square of two faces and a vertex 4 at vertex 0's position in a third face (4, 2, 3): moved to the mean of 2 and 3
  std::vector<double> square = {0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0};
  const std::vector<std::int64_t> moved = separate_coincident_vertices(square, {0, 1, 2, 4, 2, 3});
  EXPECT(moved == std::vector<std::int64_t>{4} && square[12] == 0.5 && square[13] == 1.0 && square[14] == 0.0 && square[0] == 0.0, "a coincident vertex moved to (0.5, 1, 0)");
  std::vector<double> alone = {0, 0, 0, 0, 0, 0};
  EXPECT(separate_coincident_vertices(alone, {}) == std::vector<std::int64_t>{1} && alone[3] == 0.0, "a coincident vertex with no neighbour stays");

  if (failures) { std::cout << failures << " FAILED\n"; return 1; }
  std::cout << "test_mesh_checks: ok\n";
  return 0;
}
