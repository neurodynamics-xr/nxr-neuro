// nxr::geometry::volume — volume cell complexes and their exterior calculus (volume_complex.h).
#include "nxr/exterior_calculus/volume_complex.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include <Eigen/Dense>

namespace nxr::geometry::volume {

namespace {

using Triplet = Eigen::Triplet<double>;
using Vec3 = Eigen::Vector3d;
using RowSparse = Eigen::SparseMatrix<double, Eigen::RowMajor>;

// a cell's vertices, sorted, as a key (up to six: a prism)
struct Key {
  std::array<std::int32_t, 6> v{-1, -1, -1, -1, -1, -1};
  bool operator==(const Key& o) const { return v == o.v; }
};
struct KeyHash {
  std::size_t operator()(const Key& k) const {
    std::size_t h = 1469598103934665603ULL;
    for (auto x : k.v) h = (h ^ static_cast<std::size_t>(static_cast<std::uint32_t>(x))) * 1099511628211ULL;
    return h;
  }
};
Key keyOf(std::vector<std::int32_t> v) {
  std::sort(v.begin(), v.end());
  Key k;
  for (std::size_t i = 0; i < v.size(); ++i) k.v[i] = v[i];
  return k;
}

Vec3 at(const Positions& p, std::int32_t i) { return p.row(i).transpose(); }

// the parity of the permutation that sorts v (+1 even, -1 odd)
int parity(const std::vector<std::int32_t>& v) {
  int s = 1;
  for (std::size_t i = 0; i < v.size(); ++i)
    for (std::size_t j = i + 1; j < v.size(); ++j)
      if (v[i] > v[j]) s = -s;
  return s;
}

// a k-cell table being built: its cells' vertex lists in order and a lookup by their sorted vertices
struct CellTable {
  std::vector<std::int64_t> pointer{0};
  std::vector<std::int32_t> vertices;
  std::unordered_map<Key, std::int64_t, KeyHash> index;
  std::int64_t size() const { return static_cast<std::int64_t>(pointer.size()) - 1; }
  // the cell on these vertices, added (in this order) when new
  std::int64_t find_or_add(const std::vector<std::int32_t>& v) {
    const Key k = keyOf(v);
    auto it = index.find(k);
    if (it != index.end()) return it->second;
    const std::int64_t id = size();
    index.emplace(k, id);
    vertices.insert(vertices.end(), v.begin(), v.end());
    pointer.push_back(static_cast<std::int64_t>(vertices.size()));
    return id;
  }
};

Sparse fromTriplets(std::int64_t rows, std::int64_t cols, const std::vector<Triplet>& t) {
  Sparse m(rows, cols);
  m.setFromTriplets(t.begin(), t.end());
  m.makeCompressed();
  return m;
}

// the circumcentre of a triangle in space
Vec3 triangleCircumcentre(const Vec3& a, const Vec3& b, const Vec3& c) {
  const Vec3 u = b - a, v = c - a, w = u.cross(v);
  const double w2 = w.squaredNorm();
  if (w2 == 0) return (a + b + c) / 3.0;
  return a + (u.squaredNorm() * v.cross(w) + v.squaredNorm() * w.cross(u)) / (2 * w2);
}
// the circumcentre of a tetrahedron
Vec3 tetrahedronCircumcentre(const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d) {
  Eigen::Matrix3d m;
  m.row(0) = (b - a).transpose();
  m.row(1) = (c - a).transpose();
  m.row(2) = (d - a).transpose();
  const Vec3 r((b - a).squaredNorm() / 2, (c - a).squaredNorm() / 2, (d - a).squaredNorm() / 2);
  return a + m.partialPivLu().solve(r);
}

Vec3 meanOf(const Positions& p, const std::vector<std::int32_t>& v) {
  Vec3 s = Vec3::Zero();
  for (auto i : v) s += at(p, i);
  return s / static_cast<double>(v.size());
}
// the vector area of a closed polygon (its cycle)
Vec3 vectorArea(const Positions& p, const std::vector<std::int32_t>& v) {
  Vec3 s = Vec3::Zero();
  const Vec3 o = at(p, v[0]);
  for (std::size_t i = 1; i + 1 < v.size(); ++i) s += (at(p, v[i]) - o).cross(at(p, v[i + 1]) - o);
  return s / 2;
}

double sgn(double x) { return x > 0 ? 1.0 : x < 0 ? -1.0 : 0.0; }

// ── quadrature: a triangle rule of degree 4 (Dunavant, six points; reference area 1/2) and three Gauss points on [0, 1]
struct TrianglePoint { double xi, eta, w; };
const std::vector<TrianglePoint>& triangleRule() {
  static const std::vector<TrianglePoint> r = [] {
    const double a = 0.445948490915965, wa = 0.223381589678011 / 2, b = 0.091576213509771, wb = 0.109951743655322 / 2;
    return std::vector<TrianglePoint>{{a, a, wa}, {1 - 2 * a, a, wa}, {a, 1 - 2 * a, wa}, {b, b, wb}, {1 - 2 * b, b, wb}, {b, 1 - 2 * b, wb}};
  }();
  return r;
}
const std::array<std::pair<double, double>, 3>& lineRule() {
  static const double h = 0.5 * std::sqrt(0.6);
  static const std::array<std::pair<double, double>, 3> r{{{0.5 - h, 5.0 / 18}, {0.5, 8.0 / 18}, {0.5 + h, 5.0 / 18}}};
  return r;
}

// the Jacobian [dx/dxi, dx/deta, dx/dzeta] of a prism (a, b, c, a', b', c') at reference (xi, eta, zeta)
Eigen::Matrix3d prismJacobian(const std::array<Vec3, 6>& p, double xi, double eta, double zeta) {
  const double l0 = 1 - xi - eta;
  Eigen::Matrix3d J;
  J.col(0) = (1 - zeta) * (p[1] - p[0]) + zeta * (p[4] - p[3]);
  J.col(1) = (1 - zeta) * (p[2] - p[0]) + zeta * (p[5] - p[3]);
  J.col(2) = l0 * (p[3] - p[0]) + xi * (p[4] - p[1]) + eta * (p[5] - p[2]);
  return J;
}
// the area of a quadrilateral (a, b, c, d) as its bilinear patch's, by a 3 x 3 Gauss rule
double quadArea(const std::array<Vec3, 4>& q) {
  double s = 0;
  for (const auto& [u, wu] : lineRule())
    for (const auto& [v, wv] : lineRule()) {
      const Vec3 du = (1 - v) * (q[1] - q[0]) + v * (q[2] - q[3]);
      const Vec3 dv = (1 - u) * (q[3] - q[0]) + u * (q[2] - q[1]);
      s += wu * wv * du.cross(dv).norm();
    }
  return s;
}

void checkPositions(const Positions& p, const char* who) {
  if (!p.allFinite()) throw std::invalid_argument(std::string(who) + ": the positions are finite");
}

// the rows of each derivative, for walking a cell's boundary
struct Incidence {
  std::vector<RowSparse> d;
  explicit Incidence(const product::CellComplex& c) {
    for (const auto& m : c.d) d.emplace_back(m);
  }
  // the k-cells of the boundary of (k+1)-cell s, with their signs
  std::vector<std::pair<std::int64_t, double>> boundary(int k, std::int64_t s) const {
    std::vector<std::pair<std::int64_t, double>> out;
    for (RowSparse::InnerIterator it(d[static_cast<std::size_t>(k)], s); it; ++it)
      if (it.value() != 0) out.emplace_back(it.col(), it.value());
    return out;
  }
};

}  // namespace

std::vector<std::int32_t> VolumeComplex::cell(int k, std::int64_t c) const {
  if (k == 0) return {static_cast<std::int32_t>(c)};
  const auto& p = pointer.at(static_cast<std::size_t>(k));
  const auto& v = vertices.at(static_cast<std::size_t>(k));
  return std::vector<std::int32_t>(v.begin() + p.at(static_cast<std::size_t>(c)), v.begin() + p.at(static_cast<std::size_t>(c) + 1));
}

// ── builders ──────────────────────────────────────────────────────────────────────────────────────────────────────────

VolumeComplex triangleComplex(const Positions& positions, const std::vector<std::int32_t>& faces) {
  checkPositions(positions, "triangleComplex");
  if (faces.size() % 3) throw std::invalid_argument("triangleComplex: faces come in threes");
  const std::int64_t n = positions.rows(), m = static_cast<std::int64_t>(faces.size() / 3);
  CellTable edges, tris;
  std::vector<Triplet> d1;
  for (std::int64_t f = 0; f < m; ++f) {
    std::vector<std::int32_t> v(faces.begin() + 3 * f, faces.begin() + 3 * f + 3);
    for (auto x : v)
      if (x < 0 || x >= n) throw std::invalid_argument("triangleComplex: face " + std::to_string(f) + " has a vertex out of range");
    if (v[0] == v[1] || v[1] == v[2] || v[0] == v[2]) throw std::invalid_argument("triangleComplex: face " + std::to_string(f) + " repeats a vertex");
    const std::int64_t before = tris.size();
    const std::int64_t id = tris.find_or_add(v);
    if (id != before) throw std::invalid_argument("triangleComplex: face " + std::to_string(f) + " is listed twice");
    for (int i = 0; i < 3; ++i) {
      const std::int32_t a = v[static_cast<std::size_t>(i)], b = v[static_cast<std::size_t>((i + 1) % 3)];
      const std::int64_t e = edges.find_or_add({std::min(a, b), std::max(a, b)});
      d1.emplace_back(static_cast<int>(id), static_cast<int>(e), a < b ? 1.0 : -1.0);
    }
  }
  std::vector<Triplet> d0;
  for (std::int64_t e = 0; e < edges.size(); ++e) {
    d0.emplace_back(static_cast<int>(e), edges.vertices[static_cast<std::size_t>(2 * e)], -1.0);
    d0.emplace_back(static_cast<int>(e), edges.vertices[static_cast<std::size_t>(2 * e + 1)], 1.0);
  }
  VolumeComplex out;
  out.positions = positions;
  out.complex.counts = {n, edges.size(), tris.size()};
  out.complex.d = {fromTriplets(edges.size(), n, d0), fromTriplets(tris.size(), edges.size(), d1)};
  out.pointer = {{}, edges.pointer, tris.pointer};
  out.vertices = {{}, edges.vertices, tris.vertices};
  return out;
}

VolumeComplex tetrahedralComplex(const Positions& positions, const std::vector<std::int32_t>& tetrahedra) {
  checkPositions(positions, "tetrahedralComplex");
  if (tetrahedra.size() % 4) throw std::invalid_argument("tetrahedralComplex: tetrahedra come in fours");
  const std::int64_t n = positions.rows(), m = static_cast<std::int64_t>(tetrahedra.size() / 4);
  CellTable edges, tris, tets;
  std::vector<Triplet> d1, d2;
  for (std::int64_t t = 0; t < m; ++t) {
    std::vector<std::int32_t> v(tetrahedra.begin() + 4 * t, tetrahedra.begin() + 4 * t + 4);
    for (auto x : v)
      if (x < 0 || x >= n) throw std::invalid_argument("tetrahedralComplex: tetrahedron " + std::to_string(t) + " has a vertex out of range");
    const Key sorted = keyOf(v);
    if (sorted.v[0] == sorted.v[1] || sorted.v[1] == sorted.v[2] || sorted.v[2] == sorted.v[3])
      throw std::invalid_argument("tetrahedralComplex: tetrahedron " + std::to_string(t) + " repeats a vertex");
    const double det = (at(positions, v[1]) - at(positions, v[0])).cross(at(positions, v[2]) - at(positions, v[0])).dot(at(positions, v[3]) - at(positions, v[0]));
    if (det == 0) throw std::invalid_argument("tetrahedralComplex: tetrahedron " + std::to_string(t) + " has no volume");
    if (det < 0) std::swap(v[2], v[3]);
    const std::int64_t before = tets.size();
    const std::int64_t id = tets.find_or_add(v);
    if (id != before) throw std::invalid_argument("tetrahedralComplex: tetrahedron " + std::to_string(t) + " is listed twice");
    for (int i = 0; i < 4; ++i) {
      std::vector<std::int32_t> facet;
      for (int j = 0; j < 4; ++j)
        if (j != i) facet.push_back(v[static_cast<std::size_t>(j)]);
      const int orientation = parity(facet) * (i % 2 ? -1 : 1);   // the boundary sum (-1)^i [v without v_i], against the ascending facet
      std::sort(facet.begin(), facet.end());
      const std::int64_t f = tris.find_or_add(facet);
      d2.emplace_back(static_cast<int>(id), static_cast<int>(f), static_cast<double>(orientation));
    }
  }
  for (std::int64_t f = 0; f < tris.size(); ++f) {   // (a, b, c) ascending: +(a, b) + (b, c) - (a, c)
    const std::int32_t a = tris.vertices[static_cast<std::size_t>(3 * f)], b = tris.vertices[static_cast<std::size_t>(3 * f + 1)],
                       c = tris.vertices[static_cast<std::size_t>(3 * f + 2)];
    d1.emplace_back(static_cast<int>(f), static_cast<int>(edges.find_or_add({a, b})), 1.0);
    d1.emplace_back(static_cast<int>(f), static_cast<int>(edges.find_or_add({b, c})), 1.0);
    d1.emplace_back(static_cast<int>(f), static_cast<int>(edges.find_or_add({a, c})), -1.0);
  }
  std::vector<Triplet> d0;
  for (std::int64_t e = 0; e < edges.size(); ++e) {
    d0.emplace_back(static_cast<int>(e), edges.vertices[static_cast<std::size_t>(2 * e)], -1.0);
    d0.emplace_back(static_cast<int>(e), edges.vertices[static_cast<std::size_t>(2 * e + 1)], 1.0);
  }
  VolumeComplex out;
  out.positions = positions;
  out.complex.counts = {n, edges.size(), tris.size(), tets.size()};
  out.complex.d = {fromTriplets(edges.size(), n, d0), fromTriplets(tris.size(), edges.size(), d1), fromTriplets(tets.size(), tris.size(), d2)};
  out.pointer = {{}, edges.pointer, tris.pointer, tets.pointer};
  out.vertices = {{}, edges.vertices, tris.vertices, tets.vertices};
  return out;
}

VolumeComplex prismLayer(const Positions& inner, const Positions& outer, const std::vector<std::int32_t>& faces, int layers) {
  if (layers < 1) throw std::invalid_argument("prismLayer: at least one layer");
  if (inner.rows() != outer.rows()) throw std::invalid_argument("prismLayer: the inner and outer surfaces have the same vertices");
  checkPositions(outer, "prismLayer");
  const VolumeComplex surface = triangleComplex(inner, faces);
  const std::int64_t n = inner.rows();
  // the topology is the product's: the surface x a path of layers + 1 points (L-M40)
  const product::CellComplex path = product::lineComplex(layers + 1, 1.0);
  VolumeComplex out;
  out.complex = product::productComplex(surface.complex, path);
  out.complex.stars.clear();   // the product's metric is not the layer's
  out.positions.resize(n * (layers + 1), 3);
  for (int l = 0; l <= layers; ++l) {
    const double s = static_cast<double>(l) / layers;
    out.positions.middleRows(n * l, n) = inner + s * (outer - inner);
  }
  const product::ProductCells cells = product::productCells(surface.complex.counts, path.counts);
  out.pointer.assign(4, {});
  out.vertices.assign(4, {});
  const auto level = [n](std::int32_t x, std::int64_t l) { return static_cast<std::int32_t>(x + n * l); };
  for (int r = 1; r <= 3; ++r) {
    std::vector<std::vector<std::int32_t>> lists(static_cast<std::size_t>(cells.counts[static_cast<std::size_t>(r)]));
    for (const auto& b : cells.blocks[static_cast<std::size_t>(r)]) {
      const std::int64_t np = surface.count(b.p), nq = path.counts[static_cast<std::size_t>(b.q)];
      for (std::int64_t t = 0; t < nq; ++t)
        for (std::int64_t s = 0; s < np; ++s) {
          const auto sv = surface.cell(b.p, s);
          std::vector<std::int32_t> v;
          if (b.q == 0) {
            for (auto x : sv) v.push_back(level(x, t));                                          // a surface cell at level t
          } else if (b.p == 0) {
            v = {level(sv[0], t), level(sv[0], t + 1)};                                          // a vertex x an edge: upward
          } else if (b.p == 1) {
            v = {level(sv[0], t), level(sv[1], t), level(sv[1], t + 1), level(sv[0], t + 1)};   // an edge x an edge: along, then up
          } else {
            v = {level(sv[0], t), level(sv[1], t), level(sv[2], t), level(sv[0], t + 1), level(sv[1], t + 1), level(sv[2], t + 1)};
          }
          lists[static_cast<std::size_t>(b.offset + s + np * t)] = std::move(v);
        }
    }
    auto& p = out.pointer[static_cast<std::size_t>(r)];
    auto& vv = out.vertices[static_cast<std::size_t>(r)];
    p.push_back(0);
    for (const auto& l : lists) {
      vv.insert(vv.end(), l.begin(), l.end());
      p.push_back(static_cast<std::int64_t>(vv.size()));
    }
  }
  return out;
}

namespace {
// the sign between two orientations of one cell (the same vertices): +1 alike, -1 opposite
double orientationBetween(int k, const std::vector<std::int32_t>& a, const std::vector<std::int32_t>& b) {
  if (k == 1) return a[0] == b[0] ? 1.0 : -1.0;
  if (k == 2) {   // cycles: the same direction?
    const std::size_t n = a.size();
    const auto pos = static_cast<std::size_t>(std::find(a.begin(), a.end(), b[0]) - a.begin());
    return a[(pos + 1) % n] == b[1] ? 1.0 : -1.0;
  }
  throw std::invalid_argument("unionOf: two 3-cells on the same vertices");
}
}  // namespace

VolumeComplex unionOf(const VolumeComplex& first, const VolumeComplex& second, const std::vector<std::int32_t>& second_vertex) {
  if (first.rank() != 3 || second.rank() != 3) throw std::invalid_argument("unionOf: two complexes of rank 3");
  const std::int64_t n1 = first.count(0), n2 = second.count(0);
  if (static_cast<std::int64_t>(second_vertex.size()) != n2) throw std::invalid_argument("unionOf: one number a vertex of the second complex");
  std::vector<std::int32_t> vmap(static_cast<std::size_t>(n2));
  std::int64_t added = 0;
  const double extent = std::max((first.positions.colwise().maxCoeff() - first.positions.colwise().minCoeff()).norm(), 1e-300);
  for (std::int64_t i = 0; i < n2; ++i) {
    const std::int32_t to = second_vertex[static_cast<std::size_t>(i)];
    if (to < 0) {
      vmap[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(n1 + added++);
    } else {
      if (to >= n1) throw std::invalid_argument("unionOf: a vertex number out of the first complex");
      if ((first.positions.row(to) - second.positions.row(i)).norm() > 1e-9 * extent)
        throw std::invalid_argument("unionOf: vertex " + std::to_string(i) + " of the second complex is not where its vertex of the first is");
      vmap[static_cast<std::size_t>(i)] = to;
    }
  }
  VolumeComplex out;
  out.positions.resize(n1 + added, 3);
  out.positions.topRows(n1) = first.positions;
  for (std::int64_t i = 0; i < n2; ++i)
    if (vmap[static_cast<std::size_t>(i)] >= n1) out.positions.row(vmap[static_cast<std::size_t>(i)]) = second.positions.row(i);
  out.pointer.assign(4, {});
  out.vertices.assign(4, {});
  out.complex.counts = {n1 + added};
  // for each of second's cells: its number in the union, the sign between the orientations, and whether it is second's own
  std::vector<std::vector<std::int64_t>> where(4);
  std::vector<std::vector<double>> sign(4);
  std::vector<std::vector<char>> own(4);
  for (std::int64_t i = 0; i < n2; ++i) {
    where[0].push_back(vmap[static_cast<std::size_t>(i)]);
    sign[0].push_back(1.0);
    own[0].push_back(vmap[static_cast<std::size_t>(i)] >= n1);
  }
  for (int k = 1; k <= 3; ++k) {
    CellTable table;
    for (std::int64_t c = 0; c < first.count(k); ++c) table.find_or_add(first.cell(k, c));
    for (std::int64_t c = 0; c < second.count(k); ++c) {
      auto v = second.cell(k, c);
      for (auto& x : v) x = vmap[static_cast<std::size_t>(x)];
      const std::int64_t before = table.size();
      const std::int64_t id = table.find_or_add(v);
      where[static_cast<std::size_t>(k)].push_back(id);
      own[static_cast<std::size_t>(k)].push_back(id == before);
      sign[static_cast<std::size_t>(k)].push_back(id == before ? 1.0 : orientationBetween(k, first.cell(k, id), v));
    }
    out.complex.counts.push_back(table.size());
    out.pointer[static_cast<std::size_t>(k)] = table.pointer;
    out.vertices[static_cast<std::size_t>(k)] = table.vertices;
  }
  for (int k = 0; k < 3; ++k) {
    std::vector<Triplet> t;
    const Sparse& a = first.complex.d[static_cast<std::size_t>(k)];
    for (int c = 0; c < a.outerSize(); ++c)
      for (Sparse::InnerIterator it(a, c); it; ++it) t.emplace_back(static_cast<int>(it.row()), static_cast<int>(it.col()), it.value());
    const Sparse& b = second.complex.d[static_cast<std::size_t>(k)];
    const auto K = static_cast<std::size_t>(k);
    for (int c = 0; c < b.outerSize(); ++c)
      for (Sparse::InnerIterator it(b, c); it; ++it) {
        const auto row = static_cast<std::size_t>(it.row()), col = static_cast<std::size_t>(it.col());
        if (!own[K + 1][row]) continue;   // a shared cell's boundary is first's already
        t.emplace_back(static_cast<int>(where[K + 1][row]), static_cast<int>(where[K][col]), it.value() * sign[K + 1][row] * sign[K][col]);
      }
    out.complex.d.push_back(fromTriplets(out.complex.counts[K + 1], out.complex.counts[K], t));
  }
  return out;
}

BoundaryFaces boundaryFaces(const VolumeComplex& complex) {
  if (complex.rank() != 3) throw std::invalid_argument("boundaryFaces: a complex of rank 3");
  const Sparse& d2 = complex.complex.d[2];   // column-major: column f lists the 3-cells of face f
  BoundaryFaces out;
  out.pointer.push_back(0);
  for (int f = 0; f < d2.outerSize(); ++f) {
    std::int64_t cell = -1, n = 0;
    for (Sparse::InnerIterator it(d2, f); it; ++it)
      if (it.value() != 0) { cell = it.row(); ++n; }
    if (n != 1) continue;
    auto v = complex.cell(2, f);
    const Vec3 centre = meanOf(complex.positions, complex.cell(3, cell));
    if (vectorArea(complex.positions, v).dot(meanOf(complex.positions, v) - centre) < 0) std::reverse(v.begin(), v.end());
    out.faces.push_back(f);
    out.cells.push_back(cell);
    out.vertices.insert(out.vertices.end(), v.begin(), v.end());
    out.pointer.push_back(static_cast<std::int64_t>(out.vertices.size()));
  }
  return out;
}

Eigen::VectorXd cellMeasures(const VolumeComplex& complex, int k) {
  if (k < 0 || k > complex.rank()) throw std::invalid_argument("cellMeasures: a degree of the complex");
  const auto& P = complex.positions;
  Eigen::VectorXd m(complex.count(k));
  for (std::int64_t c = 0; c < complex.count(k); ++c) {
    if (k == 0) { m(c) = 1; continue; }
    const auto v = complex.cell(k, c);
    if (k == 1) m(c) = (at(P, v[1]) - at(P, v[0])).norm();
    else if (k == 2 && v.size() == 3) m(c) = vectorArea(P, v).norm();
    else if (k == 2) m(c) = quadArea({at(P, v[0]), at(P, v[1]), at(P, v[2]), at(P, v[3])});
    else if (v.size() == 4) m(c) = std::abs((at(P, v[1]) - at(P, v[0])).cross(at(P, v[2]) - at(P, v[0])).dot(at(P, v[3]) - at(P, v[0]))) / 6;
    else {
      std::array<Vec3, 6> p;
      for (std::size_t i = 0; i < 6; ++i) p[i] = at(P, v[i]);
      double s = 0;
      for (const auto& tp : triangleRule())
        for (const auto& [z, wz] : lineRule()) s += tp.w * wz * std::abs(prismJacobian(p, tp.xi, tp.eta, z).determinant());
      m(c) = s;
    }
  }
  return m;
}

const char* dualName(Dual dual) { return dual == Dual::circumcentric ? "circumcentric" : "barycentric"; }
Dual dualOf(const std::string& name) {
  if (name == "circumcentric") return Dual::circumcentric;
  if (name == "barycentric") return Dual::barycentric;
  throw std::invalid_argument("the dual '" + name + "' is none of circumcentric, barycentric");
}

namespace {
void checkConductivity(const VolumeComplex& complex, const Conductivity& sigma, const char* who) {
  if (sigma.components == 0) return;
  if (complex.rank() != 3) throw std::invalid_argument(std::string(who) + ": a conductivity is on the 3-cells of a complex of rank 3");
  if (sigma.components != 1 && sigma.components != 6) throw std::invalid_argument(std::string(who) + ": a conductivity is a scalar or a symmetric tensor (six values) a cell");
  if (static_cast<std::int64_t>(sigma.values.size()) != complex.count(3) * sigma.components)
    throw std::invalid_argument(std::string(who) + ": the conductivity has " + std::to_string(sigma.values.size()) + " values for " + std::to_string(complex.count(3)) + " cells");
}
Eigen::Matrix3d tensorOf(const Conductivity& sigma, std::int64_t cell) {
  if (sigma.components == 0) return Eigen::Matrix3d::Identity();
  if (sigma.components == 1) return sigma.values[static_cast<std::size_t>(cell)] * Eigen::Matrix3d::Identity();
  const double* s = sigma.values.data() + 6 * cell;
  Eigen::Matrix3d m;
  m << s[0], s[1], s[2], s[1], s[3], s[4], s[2], s[4], s[5];
  return m;
}

// a cell's dual point (circumcentric or barycentric)
Vec3 dualPoint(const Positions& P, int k, const std::vector<std::int32_t>& v, Dual dual) {
  if (dual == Dual::barycentric || k == 1 || (k == 2 && v.size() == 4)) return meanOf(P, v);
  if (k == 2) return triangleCircumcentre(at(P, v[0]), at(P, v[1]), at(P, v[2]));
  if (v.size() == 4) return tetrahedronCircumcentre(at(P, v[0]), at(P, v[1]), at(P, v[2]), at(P, v[3]));
  return (triangleCircumcentre(at(P, v[0]), at(P, v[1]), at(P, v[2])) + triangleCircumcentre(at(P, v[3]), at(P, v[4]), at(P, v[5]))) / 2;
}
}  // namespace

std::vector<Eigen::VectorXd> diagonalStars(const VolumeComplex& complex, Dual dual, const Conductivity& conductivity) {
  checkConductivity(complex, conductivity, "diagonalStars");
  const int rank = complex.rank();
  if (rank != 2 && rank != 3) throw std::invalid_argument("diagonalStars: a complex of rank 2 or 3");
  const auto& P = complex.positions;
  const Incidence inc(complex.complex);
  std::vector<Eigen::VectorXd> stars;
  for (int k = 0; k <= rank; ++k) stars.push_back(Eigen::VectorXd::Zero(complex.count(k)));
  // every cell's dual point and barycentre, once
  std::vector<std::vector<Vec3>> c(static_cast<std::size_t>(rank + 1)), b(static_cast<std::size_t>(rank + 1));
  for (int k = 1; k <= rank; ++k)
    for (std::int64_t s = 0; s < complex.count(k); ++s) {
      const auto v = complex.cell(k, s);
      c[static_cast<std::size_t>(k)].push_back(dualPoint(P, k, v, dual));
      b[static_cast<std::size_t>(k)].push_back(meanOf(P, v));
    }
  const Eigen::VectorXd length = cellMeasures(complex, 1), area = cellMeasures(complex, 2);
  if (rank == 2) {
    for (std::int64_t f = 0; f < complex.count(2); ++f) {
      const Vec3 n = vectorArea(P, complex.cell(2, f)).normalized();
      const Vec3 cf = c[2][static_cast<std::size_t>(f)], bf = b[2][static_cast<std::size_t>(f)];
      for (const auto& [e, unused] : inc.boundary(1, f)) {
        const auto ev = complex.cell(1, e);
        const Vec3 ce = c[1][static_cast<std::size_t>(e)];
        const Vec3 t = (at(P, ev[1]) - at(P, ev[0])).normalized(), m = n.cross(t);
        stars[1](e) += (cf - ce).dot(m) * sgn((bf - ce).dot(m));
        for (auto v : ev) {
          const Vec3 x = at(P, v);
          stars[0](v) += (ce - x).cross(cf - x).dot(n) / 2 * sgn((ce - x).cross(bf - x).dot(n));
        }
      }
      stars[2](f) = 1 / area(f);
    }
    for (std::int64_t e = 0; e < complex.count(1); ++e) stars[1](e) /= length(e);
    return stars;
  }
  const Eigen::VectorXd volume = cellMeasures(complex, 3);
  for (std::int64_t p = 0; p < complex.count(3); ++p) {
    const Vec3 cp = c[3][static_cast<std::size_t>(p)], bp = b[3][static_cast<std::size_t>(p)];
    const Eigen::Matrix3d sigma = tensorOf(conductivity, p);
    for (const auto& [f, unused] : inc.boundary(2, p)) {
      const Vec3 cf = c[2][static_cast<std::size_t>(f)], bf = b[2][static_cast<std::size_t>(f)];
      const Vec3 nf = vectorArea(P, complex.cell(2, f)).normalized();
      stars[2](f) += (cp - cf).dot(nf) * sgn((bp - bf).dot(nf));
      for (const auto& [e, unused2] : inc.boundary(1, f)) {
        const auto ev = complex.cell(1, e);
        const Vec3 ce = c[1][static_cast<std::size_t>(e)];   // the midpoint, in both duals
        const Vec3 t = (at(P, ev[1]) - at(P, ev[0])).normalized();
        const Vec3 nc = (cf - ce).cross(cp - ce) / 2, nb = (bf - ce).cross(bp - ce) / 2;
        stars[1](e) += (sigma * nc).dot(t) * sgn(nb.dot(t));
        for (auto v : ev) {
          const Vec3 x = at(P, v);
          stars[0](v) += (ce - x).cross(cf - x).dot(cp - x) / 6 * sgn((ce - x).cross(bf - x).dot(bp - x));
        }
      }
    }
    stars[3](p) = 1 / volume(p);
  }
  for (std::int64_t e = 0; e < complex.count(1); ++e) stars[1](e) /= length(e);
  for (std::int64_t f = 0; f < complex.count(2); ++f) stars[2](f) /= area(f);
  return stars;
}

namespace {
// one Whitney basis function of a cell at a quadrature point: its global cell and value (a scalar for 0- and 3-forms, a vector proxy for 1- and 2-forms)
struct Local {
  std::int64_t global;
  double scalar = 0;
  Vec3 vector = Vec3::Zero();
};

// the vertices, edges and faces of a 3-cell
struct CellParts {
  std::vector<std::int32_t> vertices;
  std::vector<std::int64_t> edges, faces;
};
CellParts partsOf(const VolumeComplex& complex, const Incidence& inc, std::int64_t p) {
  CellParts out;
  out.vertices = complex.cell(3, p);
  for (const auto& [f, unused] : inc.boundary(2, p)) {
    out.faces.push_back(f);
    for (const auto& [e, unused2] : inc.boundary(1, f))
      if (std::find(out.edges.begin(), out.edges.end(), e) == out.edges.end()) out.edges.push_back(e);
  }
  return out;
}
int localOf(const std::vector<std::int32_t>& vertices, std::int32_t v) {
  return static_cast<int>(std::find(vertices.begin(), vertices.end(), v) - vertices.begin());
}

// the Whitney k-forms of a 3-cell at a point, each oriented as its global cell: lambda the triangle's or tetrahedron's barycentric coordinates and their
// gradients; for a prism mu = (1 - zeta, zeta) and grad zeta
void whitneyAt(const VolumeComplex& complex, const CellParts& parts, int k, bool prism, const std::array<double, 4>& lambda, const std::array<Vec3, 4>& grad,
               const std::array<double, 2>& mu, const Vec3& gradZeta, double volumeDensity, std::vector<Local>& out) {
  out.clear();
  const auto& V = parts.vertices;
  if (k == 0) {
    for (std::size_t i = 0; i < V.size(); ++i) out.push_back({V[i], prism ? lambda[i % 3] * mu[i / 3] : lambda[i], Vec3::Zero()});
    return;
  }
  if (k == 3) {
    out.push_back({-1, volumeDensity, Vec3::Zero()});
    return;
  }
  if (k == 1) {
    for (auto e : parts.edges) {
      const auto ev = complex.cell(1, e);
      const auto i = static_cast<std::size_t>(localOf(V, ev[0])), j = static_cast<std::size_t>(localOf(V, ev[1]));
      Vec3 w;
      if (!prism) w = lambda[i] * grad[j] - lambda[j] * grad[i];
      else if (i % 3 == j % 3) w = (j > i ? 1.0 : -1.0) * lambda[i % 3] * gradZeta;                       // vertical: lambda_i grad zeta, upward
      else w = (lambda[i % 3] * grad[j % 3] - lambda[j % 3] * grad[i % 3]) * mu[i / 3];                  // horizontal, at level i / 3
      out.push_back({e, 0, w});
    }
    return;
  }
  for (auto f : parts.faces) {   // k == 2
    const auto fv = complex.cell(2, f);
    Vec3 w;
    if (!prism) {
      const auto i = static_cast<std::size_t>(localOf(V, fv[0])), j = static_cast<std::size_t>(localOf(V, fv[1])), l = static_cast<std::size_t>(localOf(V, fv[2]));
      w = 2 * (lambda[i] * grad[j].cross(grad[l]) + lambda[j] * grad[l].cross(grad[i]) + lambda[l] * grad[i].cross(grad[j]));
    } else if (fv.size() == 3) {   // a triangle at level a, cycle (i, j, l): 2 mu_a grad lambda_j x grad lambda_l
      const auto i = static_cast<std::size_t>(localOf(V, fv[0])), j = static_cast<std::size_t>(localOf(V, fv[1])), l = static_cast<std::size_t>(localOf(V, fv[2]));
      w = 2 * mu[i / 3] * grad[j % 3].cross(grad[l % 3]);
    } else {                       // a quadrilateral: its bottom edge x -> y in the cycle's direction, then up
      std::size_t x = 0, y = 0;
      for (std::size_t q = 0; q < 4; ++q) {
        const auto a = static_cast<std::size_t>(localOf(V, fv[q])), bb = static_cast<std::size_t>(localOf(V, fv[(q + 1) % 4]));
        if (a < 3 && bb < 3) { x = a; y = bb; }
      }
      w = (lambda[x] * grad[y] - lambda[y] * grad[x]).cross(gradZeta);
    }
    out.push_back({f, 0, w});
  }
}
}  // namespace

Sparse whitneyMass(const VolumeComplex& complex, int k, const Conductivity& conductivity) {
  if (complex.rank() != 3) throw std::invalid_argument("whitneyMass: a complex of rank 3");
  if (k < 0 || k > 3) throw std::invalid_argument("whitneyMass: k in 0 .. 3");
  if (conductivity.components != 0 && k != 1) throw std::invalid_argument("whitneyMass: a conductivity weights the 1-forms only");
  checkConductivity(complex, conductivity, "whitneyMass");
  const auto& P = complex.positions;
  const Incidence inc(complex.complex);
  std::vector<Triplet> t;
  std::vector<Local> basis;
  const double qa = 0.5854101966249685, qb = 0.1381966011250105;   // the tetrahedron's rule of degree 2 (four points, weight 1/24 each)
  for (std::int64_t p = 0; p < complex.count(3); ++p) {
    const CellParts parts = partsOf(complex, inc, p);
    const bool prism = parts.vertices.size() == 6;
    const Eigen::Matrix3d sigma = tensorOf(conductivity, p);
    std::vector<std::pair<std::array<double, 3>, double>> points;
    std::array<Vec3, 6> x{};
    for (std::size_t i = 0; i < parts.vertices.size(); ++i) x[i] = at(P, parts.vertices[i]);
    if (!prism) {
      for (std::size_t q = 0; q < 4; ++q) {
        std::array<double, 4> l{qb, qb, qb, qb};
        l[q] = qa;
        points.push_back({{l[1], l[2], l[3]}, 1.0 / 24});
      }
    } else {
      for (const auto& tp : triangleRule())
        for (const auto& [z, wz] : lineRule()) points.push_back({{tp.xi, tp.eta, z}, tp.w * wz});
    }
    for (const auto& [ref, w] : points) {
      Eigen::Matrix3d J;
      if (!prism) {
        J.col(0) = x[1] - x[0];
        J.col(1) = x[2] - x[0];
        J.col(2) = x[3] - x[0];
      } else {
        J = prismJacobian(x, ref[0], ref[1], ref[2]);
      }
      const Eigen::Matrix3d G = J.inverse().transpose();   // physical gradient = G * reference gradient
      std::array<double, 4> lambda{};
      std::array<Vec3, 4> grad{};
      const std::array<double, 2> mu{1 - ref[2], ref[2]};
      Vec3 gradZeta = Vec3::Zero();
      double density;
      if (!prism) {
        lambda = {1 - ref[0] - ref[1] - ref[2], ref[0], ref[1], ref[2]};
        grad[1] = G.col(0);
        grad[2] = G.col(1);
        grad[3] = G.col(2);
        grad[0] = -(grad[1] + grad[2] + grad[3]);
        density = 6 * grad[1].cross(grad[2]).dot(grad[3]);
      } else {
        lambda = {1 - ref[0] - ref[1], ref[0], ref[1], 0};
        grad[1] = G.col(0);
        grad[2] = G.col(1);
        grad[0] = -(grad[1] + grad[2]);
        gradZeta = G.col(2);
        density = 2 * grad[1].cross(grad[2]).dot(gradZeta);
      }
      const double dV = std::abs(J.determinant()) * w;
      whitneyAt(complex, parts, k, prism, lambda, grad, mu, gradZeta, density, basis);
      for (const auto& a : basis)
        for (const auto& bb : basis) {
          const double value = (k == 0 || k == 3) ? a.scalar * bb.scalar : (k == 1 ? a.vector.dot(sigma * bb.vector) : a.vector.dot(bb.vector));
          const std::int64_t ga = k == 3 ? p : a.global, gb = k == 3 ? p : bb.global;
          t.emplace_back(static_cast<int>(ga), static_cast<int>(gb), value * dV);
        }
    }
  }
  return fromTriplets(complex.count(k), complex.count(k), t);
}

product::CellComplex withStars(const VolumeComplex& complex, Dual dual, const Conductivity& conductivity) {
  product::CellComplex out = complex.complex;
  out.stars = diagonalStars(complex, dual, conductivity);
  return out;
}

std::vector<Sparse> diagonalMasses(const std::vector<Eigen::VectorXd>& stars) {
  std::vector<Sparse> out;
  for (const auto& s : stars) {
    std::vector<Triplet> t;
    for (Eigen::Index i = 0; i < s.size(); ++i) t.emplace_back(static_cast<int>(i), static_cast<int>(i), s(i));
    out.push_back(fromTriplets(s.size(), s.size(), t));
  }
  return out;
}

Pencil laplacianPencil(const VolumeComplex& complex, int k, const std::vector<Sparse>& masses) {
  const int rank = complex.rank();
  if (k < 0 || k > rank) throw std::invalid_argument("laplacianPencil: k in 0 .. the rank");
  if (static_cast<int>(masses.size()) != rank + 1) throw std::invalid_argument("laplacianPencil: a mass matrix for every degree");
  for (int j = 0; j <= rank; ++j)
    if (masses[static_cast<std::size_t>(j)].rows() != complex.count(j) || masses[static_cast<std::size_t>(j)].cols() != complex.count(j))
      throw std::invalid_argument("laplacianPencil: the mass of degree " + std::to_string(j) + " does not fit its cells");
  Pencil out;
  out.mass = masses[static_cast<std::size_t>(k)];
  out.stiffness = Sparse(complex.count(k), complex.count(k));
  if (k < rank) {
    const Sparse& d = complex.complex.d[static_cast<std::size_t>(k)];
    out.stiffness = Sparse(d.transpose() * masses[static_cast<std::size_t>(k + 1)] * d);
  }
  if (k > 0) {
    const Sparse& below = masses[static_cast<std::size_t>(k - 1)];
    Eigen::VectorXd inverse(below.rows());
    for (int i = 0; i < below.outerSize(); ++i) {
      double diag = 0;
      for (Sparse::InnerIterator it(below, i); it; ++it) {
        if (it.row() == i) diag = it.value();
        else if (it.value() != 0)
          throw std::invalid_argument("laplacianPencil: the mass of degree " + std::to_string(k - 1) + " is not diagonal: a Laplacian on " + std::to_string(k) +
                                      "-forms with it is a mixed problem, not this pencil");
      }
      if (diag == 0) throw std::invalid_argument("laplacianPencil: the mass of degree " + std::to_string(k - 1) + " has a zero on its diagonal");
      inverse(i) = 1 / diag;
    }
    const Sparse& d = complex.complex.d[static_cast<std::size_t>(k - 1)];
    const Sparse& Mk = masses[static_cast<std::size_t>(k)];
    const Sparse inner = Sparse(d * inverse.asDiagonal() * d.transpose());
    out.stiffness = Sparse(out.stiffness + Sparse(Mk * inner * Mk));
  }
  return out;
}

TetrahedralCalculus tetrahedralCalculus(const Positions& positions, const std::vector<std::int32_t>& tetrahedra, const std::string& metric, const Conductivity& conductivity) {
  if (metric != "circumcentric" && metric != "barycentric" && metric != "whitney") throw std::invalid_argument("metric is circumcentric, barycentric or whitney, not " + metric);
  TetrahedralCalculus out{tetrahedralComplex(positions, tetrahedra), {}, {}};
  for (int k = 0; k < 3; ++k) out.derivatives.push_back(out.complex.complex.d[static_cast<std::size_t>(k)]);
  if (metric == "whitney") {
    for (int k = 0; k <= 3; ++k) out.metrics.push_back(whitneyMass(out.complex, k, k == 1 ? conductivity : Conductivity::none()));
  } else {
    out.metrics = diagonalMasses(diagonalStars(out.complex, dualOf(metric), conductivity));
  }
  return out;
}

CompressedRows compressedRows(const Sparse& matrix) {
  Eigen::SparseMatrix<double, Eigen::RowMajor> rows = matrix;   // [to cells x from cells], CSR
  rows.makeCompressed();
  const auto nonzeros = static_cast<std::int64_t>(rows.nonZeros());
  CompressedRows out;
  out.data.assign(rows.valuePtr(), rows.valuePtr() + nonzeros);
  out.indices.assign(rows.innerIndexPtr(), rows.innerIndexPtr() + nonzeros);
  out.indptr.assign(rows.outerIndexPtr(), rows.outerIndexPtr() + rows.rows() + 1);
  return out;
}

}  // namespace nxr::geometry::volume
