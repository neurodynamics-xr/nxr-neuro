#pragma once
// nxr::geometry — CHECKS AND ORIENTATION OF A TRIANGLE MESH (library L-M46), on arrays: positions [n x 3] row-major, faces [f x 3] (vertex indices).
//
//   wound_outward(positions, faces)     each vertex-connected component whose signed volume (the divergence theorem's, sum of v0 . (v1 x v2) / 6 over its
//                                       faces) is below zero has every face reversed (its second and third vertices swapped); a component whose |volume| is
//                                       below 2^-23 (open, or not watertight) is left as it is. Components are numbered in order of first appearance by
//                                       vertex index (as scipy's connected_components numbers them); `flipped` receives the reversed components' numbers
//   mesh_defects(positions, faces)      counts: non-manifold edges (more than two faces), boundary edges (one face), edges two faces traverse in the same
//                                       direction (inconsistent winding), duplicate faces (the same three vertices), degenerate faces (area <= 1e-14), vertices
//                                       in no face
//   distinct_edges(faces)               the distinct vertex pairs the faces span [e x 2], each from its lower vertex to its higher, in lexicographic order
//   face_connected_pieces(faces, n)     the pieces of the faces joined through shared vertices (a vertex in no face is no piece)
//   round_sphere(positions, faces)      the round sphere the mesh is, {radius, centre x, y, z}: every vertex at one distance from the vertices' mean (within 1e-9
//                                       of it, relative) and every face wound outward from it; empty otherwise (fewer than four vertices, a fold, not round)
//   separate_coincident_vertices(...)   every vertex at exactly the position of an earlier one moved to the mean of its other face neighbours' first positions (the
//                                       neighbours at its own position left out; no such neighbour: it stays); returns the moved vertices, ascending
#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace nxr::geometry {

std::vector<std::int32_t> wound_outward(const std::vector<double>& positions, const std::vector<std::int32_t>& faces, std::vector<std::int64_t>* flipped = nullptr);

struct MeshDefects {
  std::int64_t vertices = 0, faces = 0;
  std::int64_t non_manifold_edges = 0, boundary_edges = 0, inconsistent_winding_edges = 0;
  std::int64_t duplicate_faces = 0, degenerate_faces = 0, isolated_vertices = 0;
};
MeshDefects mesh_defects(const std::vector<double>& positions, const std::vector<std::int32_t>& faces);

std::vector<std::int32_t> distinct_edges(const std::vector<std::int32_t>& faces);

int face_connected_pieces(const std::vector<std::int32_t>& faces, std::int64_t vertices);

std::optional<std::array<double, 4>> round_sphere(const std::vector<double>& positions, const std::vector<std::int32_t>& faces);

std::vector<std::int64_t> separate_coincident_vertices(std::vector<double>& positions, const std::vector<std::int32_t>& faces);

}  // namespace nxr::geometry
