// nxr::geometry::homology: Betti numbers of cell complexes from their boundary maps, on synthetic complexes with known answers, over GF(2).
#include "check.h"
#include "nxr/core/kunneth.h"
#include "nxr/geometry/homology.h"
#include "synthetic_meshes.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <set>
#include <string>
#include <vector>

namespace hom = nxr::geometry::homology;
using Betti = hom::Betti;

namespace {

// a mesh through the general route (boundary maps and elimination), whatever the fast path would say
Betti general(const std::vector<std::int32_t>& faces, std::int64_t nV) {
  std::vector<std::int64_t> counts;
  const auto boundaries = hom::simplicialBoundaries(faces, 2, nV, counts);
  return hom::bettiFromBoundaries(counts, boundaries);
}

// the mesh's Betti numbers by the fast path and by the general route, which must agree
void expect(const char* name, const std::vector<std::int32_t>& faces, std::int64_t nV, const Betti& want, const char* method = "triangle mesh") {
  const auto fast = hom::bettiOfTriangleMesh(faces, nV);
  if (fast.betti != want || fast.method != method) std::printf("  %s: fast path gave method %s\n", name, fast.method.c_str());
  CHECK(fast.betti == want);
  CHECK(fast.method == method);
  const Betti slow = general(faces, nV);
  if (slow != want) std::printf("  %s: general route differs\n", name);
  CHECK(slow == want);
}

// the faces of a second copy of a mesh, its vertices numbered from `shift`
std::vector<std::int32_t> shifted(const std::vector<std::int32_t>& f, int shift) {
  std::vector<std::int32_t> out = f;
  for (auto& v : out) v += shift;
  return out;
}

void spheres_tori_discs() {
  const Mesh sphere = icosphere(2);
  expect("sphere", sphere.F, sphere.nV(), {1, 0, 1});
  const Mesh torus_mesh = torus(12, 9, 2.0, 0.7);
  expect("torus", torus_mesh.F, torus_mesh.nV(), {1, 2, 1});
  const Mesh double_torus = doubleTorus();
  expect("double torus", double_torus.F, double_torus.nV(), {1, 4, 1});
  const Mesh flat = disc(4, 0.0, 1);
  expect("disc", flat.F, flat.nV(), {1, 0, 0});
}

void two_pieces() {
  const Mesh a = icosphere(1);
  std::vector<std::int32_t> both = a.F;
  const auto second = shifted(a.F, a.nV());
  both.insert(both.end(), second.begin(), second.end());
  expect("two spheres", both, 2 * a.nV(), {2, 0, 2});
  // a vertex in no face is its own piece
  expect("a sphere and a lone vertex", a.F, a.nV() + 1, {2, 0, 1});
  // the vertices in no face are found, ascending (two in the middle and one at the end), and each is a point of its own: b0 counts them
  std::vector<std::int32_t> gapped = a.F;
  for (auto& v : gapped) v += (v >= 3 ? 1 : 0) + (v >= 7 ? 1 : 0);   // vertices 3 and 8 left out
  CHECK(hom::verticesInNoFace(gapped, a.nV() + 3) == (std::vector<std::int32_t>{3, 8, a.nV() + 2}));
  expect("a sphere and three lone vertices", gapped, a.nV() + 3, {4, 0, 1});
  CHECK(hom::eulerCharacteristicOf(hom::bettiOfTriangleMesh(gapped, a.nV() + 3).betti) == 5);
  bool refused = false;
  try { hom::verticesInNoFace(a.F, a.nV() - 1); } catch (const std::invalid_argument&) { refused = true; }
  CHECK(refused);
  // two spheres sharing one vertex: one piece by vertices, two closed sheets (the pinch is no cycle)
  std::vector<std::int32_t> wedge = a.F;
  const auto glued = shifted(a.F, a.nV() - 1);   // its vertex 0 is the first sphere's last vertex
  wedge.insert(wedge.end(), glued.begin(), glued.end());
  const auto pinched = hom::bettiOfTriangleMesh(wedge, 2 * a.nV() - 1);
  CHECK(pinched.betti == (Betti{1, 0, 2}));
  CHECK(general(wedge, 2 * a.nV() - 1) == (Betti{1, 0, 2}));
}

void a_surface_with_two_torsion() {
  // the projective plane, six vertices and ten triangles: over GF(2) (1, 1, 1); over the rationals (1, 0, 0)
  const std::vector<std::int32_t> rp2 = {0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 5, 0, 5, 1, 1, 2, 4, 2, 3, 5, 3, 4, 1, 4, 5, 2, 5, 1, 3};
  expect("projective plane", rp2, 6, {1, 1, 1});
  CHECK(hom::eulerCharacteristicOf({1, 1, 1}) == 1);
}

void more_than_two_faces_on_an_edge() {
  // three triangles on one edge: contractible, taken by the general route
  const std::vector<std::int32_t> book = {0, 1, 2, 0, 1, 3, 0, 1, 4};
  const auto r = hom::bettiOfTriangleMesh(book, 5);
  CHECK(r.betti == (Betti{1, 0, 0}));
  CHECK(r.method == "general");
}

void graphs_points_and_products() {
  // K4: 4 vertices, 6 edges: one piece, three independent cycles
  CHECK(hom::bettiOfGraph(4, {0, 1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 3}) == (Betti{1, 3}));
  // a triangle, a lone vertex, a self-loop on it: pieces 2, cycles 3 - 5 + 2 = 0? triangle 3 edges 3 vertices (1 cycle), loop adds one: two cycles
  CHECK(hom::bettiOfGraph(4, {0, 1, 1, 2, 2, 0, 3, 3}) == (Betti{2, 2}));
  CHECK(hom::bettiOfGraph(5, {}) == (Betti{5, 0}));
  CHECK(hom::bettiOfPoints(7) == (Betti{7}));
  // a lattice of paths: nothing to compute; a torus grid of circles; a cylinder
  CHECK(nxr::core::kunneth({hom::bettiOfPath(), hom::bettiOfPath(), hom::bettiOfPath()}) == (Betti{1, 0, 0, 0}));
  CHECK(nxr::core::kunneth({hom::bettiOfCircle(), hom::bettiOfCircle()}) == (Betti{1, 2, 1}));
  CHECK(nxr::core::kunneth({hom::bettiOfCircle(), hom::bettiOfPath()}) == (Betti{1, 1, 0}));
  CHECK(nxr::core::kunneth({hom::bettiOfPoints(3), hom::bettiOfCircle()}) == (Betti{3, 3}));
  // the general route on a graph agrees with the fast path
  std::vector<std::int64_t> counts;
  const auto d = hom::simplicialBoundaries({0, 1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 3}, 1, 4, counts);
  CHECK(hom::bettiFromBoundaries(counts, d) == (Betti{1, 3}));
}

void tetrahedra() {
  std::vector<std::int64_t> counts;
  auto d = hom::simplicialBoundaries({0, 1, 2, 3}, 3, 4, counts);
  CHECK(counts == (std::vector<std::int64_t>{4, 6, 4, 1}));
  CHECK(hom::bettiFromBoundaries(counts, d) == (Betti{1, 0, 0, 0}));
  d = hom::simplicialBoundaries({0, 1, 2, 3, 1, 2, 3, 4}, 3, 5, counts);   // two tetrahedra glued on a face
  CHECK(counts == (std::vector<std::int64_t>{5, 9, 7, 2}));
  CHECK(hom::bettiFromBoundaries(counts, d) == (Betti{1, 0, 0, 0}));
}

void bad_input_is_refused() {
  bool refused = false;
  try { hom::bettiOfTriangleMesh({0, 1, 5}, 3); } catch (const std::invalid_argument&) { refused = true; }
  CHECK(refused);
  refused = false;
  try { hom::bettiOfTriangleMesh({0, 1, 1}, 3); } catch (const std::invalid_argument&) { refused = true; }
  CHECK(refused);
  refused = false;
  try { hom::bettiFromBoundaries({2, 1}, {}); } catch (const std::invalid_argument&) { refused = true; }
  CHECK(refused);
}

void named_edges() {
  // a pillow: two triangles glued along their three edges (a sphere); only the named edges tell its two faces from one
  const std::vector<std::int32_t> edges{0, 1, 1, 2, 2, 0};
  CHECK(hom::bettiOfNamedEdgeSurface(3, edges, {0, 3, 6}, {0, 1, 2, 0, 1, 2}) == (Betti{1, 0, 1}));
  // the tetrahedron's boundary, its edges and faces named: a sphere
  CHECK(hom::bettiOfNamedEdgeSurface(4, {0, 1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 3}, {0, 3, 6, 9, 12}, {0, 1, 3, 0, 2, 4, 1, 2, 5, 3, 4, 5}) == (Betti{1, 0, 1}));
  // a torus of one vertex: three loops (every edge joins the one pair of vertices), two faces on the same three edges
  CHECK(hom::bettiOfNamedEdgeSurface(1, {0, 0, 0, 0, 0, 0}, {0, 3, 6}, {0, 1, 2, 0, 1, 2}) == (Betti{1, 2, 1}));
  bool refused = false;   // a face whose edges are no cycle
  try { hom::bettiOfNamedEdgeSurface(4, {0, 1, 1, 2, 2, 3}, {0, 3}, {0, 1, 2}); } catch (const std::invalid_argument&) { refused = true; }
  CHECK(refused);
  refused = false;
  try { hom::bettiOfNamedEdgeSurface(3, edges, {0, 3}, {0, 1, 7}); } catch (const std::invalid_argument&) { refused = true; }
  CHECK(refused);
}

// the voxel at (i, j, k) of a mask of counts n
struct Mask {
  std::array<std::int64_t, 3> n;
  std::vector<std::uint8_t> v;
  explicit Mask(std::array<std::int64_t, 3> counts, bool value = false) : n(counts), v(static_cast<std::size_t>(counts[0] * counts[1] * counts[2]), value) {}
  void set(std::int64_t i, std::int64_t j, std::int64_t k, bool value = true) { v[static_cast<std::size_t>((i * n[1] + j) * n[2] + k)] = value; }
  Betti betti() const { return hom::bettiOfVoxelMask(v, n); }
};

void voxel_sets() {
  CHECK(Mask({3, 3, 3}).betti() == (Betti{0, 0, 0}));
  CHECK(Mask({3, 4, 5}, true).betti() == (Betti{1, 0, 0}));
  // a solid torus: a ring of voxels one layer thick around an empty centre
  Mask ring({7, 7, 3});
  for (int i = 1; i <= 5; ++i)
    for (int j = 1; j <= 5; ++j)
      if (!(i >= 2 && i <= 4 && j >= 2 && j <= 4))
        ring.set(i, j, 1);
  CHECK(ring.betti() == (Betti{1, 1, 0}));
  // a hollow ball: a 5-cube with its centre voxel removed
  Mask shell({7, 7, 7});
  for (int i = 1; i <= 5; ++i)
    for (int j = 1; j <= 5; ++j)
      for (int k = 1; k <= 5; ++k) shell.set(i, j, k, !(i >= 2 && i <= 4 && j >= 2 && j <= 4 && k >= 2 && k <= 4));
  CHECK(shell.betti() == (Betti{1, 0, 1}));
  // a tunnel from the cavity to the outside leaves a solid with no cavity and no tunnel through it
  shell.set(3, 3, 1, false);
  shell.set(3, 3, 2, false);
  CHECK(shell.betti() == (Betti{1, 0, 0}));
  // a plate with a hole through it
  Mask plate({5, 5, 2}, true);
  plate.set(2, 2, 0, false);
  plate.set(2, 2, 1, false);
  CHECK(plate.betti() == (Betti{1, 1, 0}));
  // pieces: two apart, two touching at a corner, a chain touching along edges, a diamond ring of four joined along edges (a cycle, no cavity)
  Mask apart({5, 1, 1});
  apart.set(0, 0, 0);
  apart.set(4, 0, 0);
  CHECK(apart.betti() == (Betti{2, 0, 0}));
  Mask corner({2, 2, 2});
  corner.set(0, 0, 0);
  corner.set(1, 1, 1);
  CHECK(corner.betti() == (Betti{1, 0, 0}));
  Mask diamond({3, 3, 1});
  diamond.set(1, 0, 0);
  diamond.set(0, 1, 0);
  diamond.set(2, 1, 0);
  diamond.set(1, 2, 0);
  CHECK(diamond.betti() == (Betti{1, 1, 0}));
  // a 3 x 3 x 3 block with its centre voxel out: the smallest hollow ball
  Mask cut({3, 3, 3});
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k) cut.set(i, j, k, !(i == 1 && j == 1 && k == 1));
  CHECK(cut.betti() == (Betti{1, 0, 1}));
}

// bettiOfTopology: the method chosen by the manifold's kind, from the arrays its caller read
void by_kind() {
  const Mesh sphere = icosphere(2), torus_mesh = torus(8, 6, 3, 1);
  hom::TopologyArrays t;
  t.kind = "surface";
  t.nVertices = sphere.nV();
  t.faces = std::vector<std::int32_t>(sphere.F.begin(), sphere.F.end());
  CHECK(hom::bettiOfTopology(t, "homology: 'sphere'") == (Betti{1, 0, 1}));
  t.nVertices = torus_mesh.nV();
  t.faces = std::vector<std::int32_t>(torus_mesh.F.begin(), torus_mesh.F.end());
  CHECK(hom::bettiOfTopology(t, "homology: 'torus'") == (Betti{1, 2, 1}));
  // stored edges that are the faces' own: accepted; edges that are not, with no `intrinsic`: refused
  std::set<std::pair<std::int32_t, std::int32_t>> pairs;
  for (std::size_t c = 0; c + 2 < t.faces->size(); c += 3)
    for (int k = 0; k < 3; ++k) { const auto a = (*t.faces)[c + k], b = (*t.faces)[c + (k + 1) % 3]; pairs.insert({std::min(a, b), std::max(a, b)}); }
  std::vector<std::int32_t> own;
  for (const auto& [a, b] : pairs) { own.push_back(a); own.push_back(b); }
  t.edges = own;
  CHECK(hom::bettiOfTopology(t, "homology: 'torus'") == (Betti{1, 2, 1}));
  t.edges = std::vector<std::int32_t>{0, 1, 1, 2};
  bool refused = false;
  try { hom::bettiOfTopology(t, "homology: 'torus'"); } catch (const std::invalid_argument&) { refused = true; }
  CHECK(refused);
  // points, a line, a lattice of paths, a graph (a triangle: one piece, one cycle), a tetrahedral mesh (one tetrahedron: a ball)
  hom::TopologyArrays p;
  p.kind = "points";
  p.nVertices = 4;
  CHECK(hom::bettiOfTopology(p, "homology: 'p'") == (Betti{4}));
  p.kind = "line";
  CHECK(hom::bettiOfTopology(p, "homology: 'p'") == (Betti{1, 0}));
  p.kind = "volume";
  p.regularLattice = true;
  CHECK(hom::bettiOfTopology(p, "homology: 'p'") == (Betti{1, 0, 0, 0}));
  p.kind = "graph";
  p.regularLattice = false;
  p.nVertices = 3;
  p.edges = std::vector<std::int32_t>{0, 1, 1, 2, 2, 0};
  CHECK(hom::bettiOfTopology(p, "homology: 'p'") == (Betti{1, 1}));
  p.kind = "volume";
  p.nVertices = 4;
  p.edges.reset();
  p.volumes = std::vector<std::int32_t>{0, 1, 2, 3};
  CHECK(hom::bettiOfTopology(p, "homology: 'p'") == (Betti{1, 0, 0, 0}));
  // a kind not covered, and a missing array, are refused with the manifold's name
  p.kind = "curve";
  refused = false;
  try { hom::bettiOfTopology(p, "homology: 'c'"); } catch (const std::invalid_argument& e) { refused = std::string(e.what()).find("'c'") != std::string::npos; }
  CHECK(refused);
  // the mask above a threshold, appended slab by slab: the voxels 2 and 3 of {0, 1, 5, 7} above 3
  std::vector<std::uint8_t> mask;
  const double slab_a[2] = {0, 1}, slab_b[2] = {5, 7};
  hom::appendMaskAbove(slab_a, 2, 3.0, mask);
  hom::appendMaskAbove(slab_b, 2, 3.0, mask);
  CHECK((mask == std::vector<std::uint8_t>{0, 0, 1, 1}));
}

}  // namespace

int main() {
  spheres_tori_discs();
  two_pieces();
  a_surface_with_two_torsion();
  more_than_two_faces_on_an_edge();
  graphs_points_and_products();
  tetrahedra();
  bad_input_is_refused();
  named_edges();
  voxel_sets();
  by_kind();
  return nxrtest::finish("test_homology");
}
