// nxr::geometry::homology: the Betti numbers of a cell complex, from its boundary maps.
//
// The homology of a complex K is read from its boundary maps: the k-th Betti number is n_k - rank(d_k) - rank(d_{k+1}), where n_k counts the k-cells and
// d_k maps the k-cells to the (k-1)-cells of their boundaries. Every rank here is over the field with two elements, GF(2). Why: it is exact (no rounding,
// no tolerance), it needs no orientation (a cell's boundary is a set of cells, no signs, so a complex without a winding has Betti numbers), and for a
// complex whose homology has no 2-torsion it equals the rational Betti numbers. An orientable surface, a graph, a lattice, a voxel set of R^3 (a subset of
// R^3 has no torsion) all agree with the rational numbers. A complex with 2-torsion differs from the rational numbers: the projective plane has
// (1, 1, 1) over GF(2) and (1, 0, 0) over the rationals, a Klein bottle (1, 2, 1) and (1, 1, 0). Odd torsion would change nothing over GF(2).
//
// The general route reduces the boundary matrices by sparse column elimination (cost below). Fast paths answer the common complexes without it, each exact:
//   points                       b0 = n                                                      O(1)
//   path, circle, a product      the Betti numbers of a product are the product of the factors' Betti polynomials (Kunneth, a field): a lattice of
//                                paths has (1, 0, 0, ...), a torus grid of circles (1, 2, 1)   O(factors x ranks^2), nothing computed on cells
//   graph                        b0 = components (union-find), b1 = E - V + b0                O(E alpha(V))
//   triangle mesh                b0 = vertex components, b2 = closed pieces, b1 = b0 + b2 - chi   O(F log F)  (every edge in at most two faces)
//   voxel set                    a binary mask of a lattice as the closed cubes of its voxels  O(N) for N voxels
// A triangle mesh with an edge in more than two faces takes the general route.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace nxr::geometry::homology {

/** the Betti numbers by rank: element k is b_k (the rank of the complex gives the length) */
using Betti = std::vector<std::int64_t>;

/** a boundary map d_k, one column a k-cell: the (k-1)-cells of its boundary (ascending, each once; over GF(2) there are no signs). `rows` counts the (k-1)-cells. */
struct BoundaryMap {
  std::int64_t rows = 0;
  std::vector<std::int64_t> indptr;     // [columns + 1]
  std::vector<std::int32_t> indices;    // the rows of each column, ascending
  std::int64_t columns() const { return indptr.empty() ? 0 : static_cast<std::int64_t>(indptr.size()) - 1; }
};

/** the rank over GF(2) of one boundary map by column elimination (the lowest row of a column its pivot, columns left to right).
 *  Worst case cubic, on a boundary matrix of a mesh near linear (a column meets few others). Throws std::invalid_argument for a row out of range or unsorted. */
std::int64_t rankOverTwo(const BoundaryMap& boundary);

/** the Betti numbers of a complex from its cell counts n_0..n_r and its boundary maps (boundaries[k - 1] is d_k, columns n_k, rows n_{k-1}).
 *  Ranks are reduced from the top: a column of d_{k+1} that reduces to a pivot at row i makes column i of d_k reduce to zero, so it is skipped (clearing).
 *  Throws std::invalid_argument when the maps do not fit the counts. That d_k d_(k+1) = 0 is not checked: the boundaries are taken as given. */
Betti bettiFromBoundaries(const std::vector<std::int64_t>& counts, const std::vector<BoundaryMap>& boundaries);

/** the cells and boundary maps of the simplicial complex whose top simplices are `simplices` (rows of dimension + 1 vertex numbers in [0, nVertices), dimension 1..3:
 *  edges, triangles, tetrahedra), with every face of each. `counts` receives n_0..n_dimension (n_0 = nVertices, vertices in no simplex included). A simplex listed twice is one. */
std::vector<BoundaryMap> simplicialBoundaries(const std::vector<std::int32_t>& simplices, int dimension, std::int64_t nVertices, std::vector<std::int64_t>& counts);

/** how a complex's Betti numbers were found: `method` is one of "points", "graph", "triangle mesh", "general" */
struct Homology {
  Betti betti;
  std::string method;
};

/** n isolated points: (n) */
Betti bettiOfPoints(std::int64_t n);
/** a path of n >= 1 vertices (n - 1 edges): (1, 0). A circle of n >= 1 vertices (n edges): (1, 1). */
Betti bettiOfPath();
Betti bettiOfCircle();
// the product of complexes: the Betti polynomial of the product is the product of the factors' (Kunneth over a field): nxr::core::kunneth (nxr/core/kunneth.h),
// written once for io and compute alike.

/** a graph of nVertices and edges [nEdges x 2] (loops and repeated edges allowed): b0 components, b1 = E - V + b0. */
Betti bettiOfGraph(std::int64_t nVertices, const std::vector<std::int32_t>& edges);

/** a triangle mesh: faces [nFaces x 3] over nVertices (vertices in no face count as points). The fast path (every edge in at most two faces) is
 *  b0 = components of the vertices joined by faces, b2 = the pieces of faces joined across edges that have no boundary edge, b1 = b0 + b2 - chi, chi = V - E + F.
 *  Otherwise the general route. Throws std::invalid_argument for a vertex out of range or a face that repeats a vertex. */
Homology bettiOfTriangleMesh(const std::vector<std::int32_t>& faces, std::int64_t nVertices);

/** a surface whose 1-cells are NAMED (not read from its faces): `edges` [nEdges x 2] the two vertices of each edge (a loop, both ends equal, has no boundary over GF(2)),
 *  and each face's edges as a CSR (`facePointer` [nFaces + 1], `faceEdges` the edges of each face). Two edges may join one pair of vertices and two faces share
 *  all their edges (an intrinsic triangulation, a pillow): the faces alone cannot say, so the complex is built from the maps and its Betti numbers by the general route.
 *  Throws std::invalid_argument for an edge or vertex out of range, a pointer that does not fit, or a face whose edges are not a cycle (each vertex met an even
 *  number of times), which is no boundary. */
Betti bettiOfNamedEdgeSurface(std::int64_t nVertices, const std::vector<std::int32_t>& edges, const std::vector<std::int64_t>& facePointer, const std::vector<std::int32_t>& faceEdges);

/** a voxel set of a lattice of counts (nx, ny, nz): `mask` (row-major, the last axis fastest) non-zero where a voxel is in. The complex is the closed cubes of the voxels
 *  and every face of them, so voxels sharing a corner, an edge or a face are joined (26-connectivity of the set) and the complement's pieces are joined across faces
 *  (6-connectivity; the space outside the lattice is empty). b0 = 26-pieces of the set, b2 = the 6-pieces of the complement that do not reach the outside (the cavities),
 *  b1 = b0 + b2 - chi, chi = (cubes - faces + edges - corners) counted once each. Memory: the mask and one byte a voxel. */
Betti bettiOfVoxelMask(const std::vector<std::uint8_t>& mask, std::array<std::int64_t, 3> counts);

/** the vertices of [0, nVertices) in no face (each one a point of its own: it counts in b0), ascending. Throws std::invalid_argument for a vertex out of range. */
std::vector<std::int32_t> verticesInNoFace(const std::vector<std::int32_t>& faces, std::int64_t nVertices);

/** A MANIFOLD'S TOPOLOGY AS ITS ARRAYS STATE IT (L-ME19, L-M30): what a caller that holds a stored manifold reads from it (its kind and counts, and the arrays its kind
 *  stores), handed to bettiOfTopology, which chooses the method by the kind. No array is read here: the caller reads only the arrays its kind needs (a surface's
 *  faces, and its edges when it stores any; a tetrahedral mesh's volumes; a graph's edges; the boundary operator of an intrinsic triangulation). */
struct TopologyArrays {
  struct Boundary {                                   // the operator of cells 1 to 2 of a surface of named edges, a sparse matrix over faces
    std::vector<std::int64_t> pointer;                // [faces + 1]
    std::vector<std::int32_t> indices;                // the edges of each face
    std::int64_t rows = 0, columns = 0;               // the operator's stated size: faces x edges
  };
  std::string kind;                                   // points | line | volume | surface | graph (a kind with no homology here is refused)
  std::int64_t nVertices = 0;
  bool regularLattice = false;                        // a volume that is a regular lattice: a lattice of paths, one piece when it holds a vertex
  bool intrinsic = false;                             // a surface whose edges are named (two may join one pair of vertices, so its faces cannot say them)
  std::int64_t faceCount = -1;                        // a surface's cells of rank 2, as it states them (-1: not stated)
  std::optional<std::vector<std::int32_t>> faces;     // surface [F x 3]
  std::optional<std::vector<std::int32_t>> edges;     // a surface's named edges, or a graph's [E x 2]
  std::optional<std::vector<std::int32_t>> volumes;   // a tetrahedral mesh [V x 4]
  std::optional<Boundary> boundary;
};
/** the Betti numbers of a manifold from its arrays, the method chosen by its kind: points, a path (a line), a lattice of paths, a triangle mesh (the fast path), a
 *  surface of named edges with its boundary operator (a surface whose stored edges are not exactly its faces' own and that is not stated intrinsic is refused, never
 *  guessed to be intrinsic), a tetrahedral mesh (the general route) and a graph. `who` names the manifold in every refusal ("homology: 'name'"). std::invalid_argument
 *  with the reason: a kind not covered, an array missing, an operator that does not fit, faces that are no simplicial complex. */
Betti bettiOfTopology(const TopologyArrays& topology, const std::string& who);

/** THE MASK OF A SCALAR FIELD ON A LATTICE: voxel k is in when values[k] > threshold (a value that is not a number is never above it); appended to `mask` (one byte a
 *  voxel), so a field read in slabs holds one byte a voxel and nothing more. */
void appendMaskAbove(const double* values, std::int64_t count, double threshold, std::vector<std::uint8_t>& mask);

/** chi = b0 - b1 + b2 - ... */
std::int64_t eulerCharacteristicOf(const Betti& betti);

}  // namespace nxr::geometry::homology
