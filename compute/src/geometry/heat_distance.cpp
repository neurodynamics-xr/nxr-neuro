// nxr::geometry::heat_distance — the heat method on any cell complex (nxr/geometry/heat_distance.h; L-ME13).
#include "nxr/geometry/heat_distance.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>

#include <Eigen/Dense>
#include <Eigen/SparseCholesky>

#include "nxr/core/parallel.h"
#include "nxr/linear_algebra/pcg.h"


namespace nxr::geometry::heat_distance {

namespace {

using Triplets = std::vector<Eigen::Triplet<double>>;
using Mat3 = Eigen::Matrix3d;
using Vec3 = Eigen::Vector3d;

// each point's weight repeated for its components: [components Q]
Eigen::VectorXd componentWeights(const CellGradient& g) {
  Eigen::VectorXd w(g.weights.size() * g.components);
  for (Eigen::Index q = 0; q < g.weights.size(); ++q) w.segment(q * g.components, g.components).setConstant(g.weights[q]);
  return w;
}

Sparse diagonal(const Eigen::VectorXd& values) {
  Sparse m(values.size(), values.size());
  m.reserve(Eigen::VectorXi::Constant(values.size(), 1));
  for (Eigen::Index i = 0; i < values.size(); ++i) m.insert(i, i) = values[i];
  m.makeCompressed();
  return m;
}

// one cell's gradient rows: `grads` [components x corners] the gradients of its corners' shape functions at one point, weight its measure
struct GradientBuilder {
  int components;
  Triplets triplets;
  std::vector<double> weights;
  void add(const std::vector<std::int32_t>& corners, const Eigen::MatrixXd& grads, double weight) {
    const auto q = static_cast<std::int64_t>(weights.size());
    for (std::size_t k = 0; k < corners.size(); ++k)
      for (int c = 0; c < components; ++c) {
        const double g = grads(c, static_cast<Eigen::Index>(k));
        if (g != 0) triplets.emplace_back(static_cast<int>(q * components + c), corners[k], g);
      }
    weights.push_back(weight);
  }
  CellGradient finish(std::int64_t n0) {
    CellGradient out;
    out.components = components;
    out.gradient.resize(static_cast<Eigen::Index>(weights.size()) * components, n0);
    out.gradient.setFromTriplets(triplets.begin(), triplets.end());
    out.weights = Eigen::Map<const Eigen::VectorXd>(weights.data(), static_cast<Eigen::Index>(weights.size()));
    return out;
  }
};

// a triangle placed in space (ambient components) or in its own frame (2 components): the gradients of its barycentric coordinates and its area
void triangleGradient(const Eigen::MatrixXd& corners /* [components x 3] */, Eigen::MatrixXd& grads, double& area) {
  const Eigen::VectorXd e1 = corners.col(1) - corners.col(0), e2 = corners.col(2) - corners.col(0);
  Eigen::MatrixXd J(corners.rows(), 2);
  J << e1, e2;
  const Eigen::Matrix2d gram = J.transpose() * J;
  const double det = gram.determinant();
  if (!(det > 0)) throw std::invalid_argument("heat distance: a triangle of no area");
  area = 0.5 * std::sqrt(det);
  Eigen::Matrix<double, 2, 3> ref;
  ref << -1, 1, 0, -1, 0, 1;
  grads = J * gram.inverse() * ref;   // the tangent gradient of each barycentric coordinate
}

// the cotangent of each corner of a triangle from its edge lengths: cot at corner k (opposite the edge of length l_k) = (l_i^2 + l_j^2 - l_k^2) / (4 area)
std::array<double, 3> cotangents(double la, double lb, double lc, double area) {
  return {(lb * lb + lc * lc - la * la) / (4 * area), (lc * lc + la * la - lb * lb) / (4 * area), (la * la + lb * lb - lc * lc) / (4 * area)};
}

std::vector<std::int32_t> components(const Sparse& stiffness) {   // connected pieces of the 0-cells (union-find over the stiffness' pattern)
  const auto n = static_cast<std::int32_t>(stiffness.rows());
  std::vector<std::int32_t> parent(static_cast<std::size_t>(n));
  std::iota(parent.begin(), parent.end(), 0);
  auto find = [&](std::int32_t x) {
    while (parent[static_cast<std::size_t>(x)] != x) x = parent[static_cast<std::size_t>(x)] = parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(x)])];
    return x;
  };
  for (int k = 0; k < stiffness.outerSize(); ++k)
    for (Sparse::InnerIterator it(stiffness, k); it; ++it)
      if (it.value() != 0) {
        const auto a = find(static_cast<std::int32_t>(it.row())), b = find(static_cast<std::int32_t>(it.col()));
        if (a != b) parent[static_cast<std::size_t>(std::max(a, b))] = std::min(a, b);
      }
  for (std::int32_t i = 0; i < n; ++i) parent[static_cast<std::size_t>(i)] = find(i);
  return parent;
}

}  // namespace

const char* metricName(Metric metric) { return metric == Metric::circumcentric ? "circumcentric" : "whitney"; }
Metric metricOf(const std::string& name) {
  if (name == "circumcentric") return Metric::circumcentric;
  if (name == "whitney") return Metric::whitney;
  throw std::invalid_argument("heat distance: the metric is circumcentric or whitney, not '" + name + "'");
}
const char* boundaryName(Boundary boundary) {
  return boundary == Boundary::neumann ? "neumann" : boundary == Boundary::dirichlet ? "dirichlet" : "average";
}
Boundary boundaryOf(const std::string& name) {
  if (name == "neumann") return Boundary::neumann;
  if (name == "dirichlet") return Boundary::dirichlet;
  if (name == "average") return Boundary::average;
  throw std::invalid_argument("heat distance: the boundary condition is neumann, dirichlet or average, not '" + name + "'");
}

const char* massName(Mass mass) { return mass == Mass::lumped ? "lumped" : "consistent"; }
Mass massOf(const std::string& name) {
  if (name == "lumped") return Mass::lumped;
  if (name == "consistent") return Mass::consistent;
  throw std::invalid_argument("heat distance: the mass is lumped or consistent, not '" + name + "'");
}

HeatComplex assemble(const Sparse& d0, const Sparse& star0, const Sparse& star1, CellGradient gradient, double meanEdgeLength,
                     std::vector<std::int32_t> boundary) {
  const auto n0 = d0.cols(), n1 = d0.rows();
  if (star0.rows() != n0 || star0.cols() != n0 || star1.rows() != n1 || star1.cols() != n1 || gradient.gradient.cols() != n0 ||
      gradient.gradient.rows() != gradient.weights.size() * gradient.components)
    throw std::invalid_argument("heat distance: d0, the stars and the gradient do not fit one complex");
  if (!(meanEdgeLength > 0) || !std::isfinite(meanEdgeLength)) throw std::invalid_argument("heat distance: the mean edge length is not above 0");
  HeatComplex out;
  out.stiffness = Sparse(d0.transpose() * star1 * d0);   // composed once
  out.mass = star0;
  out.gradient = std::move(gradient);
  out.meanEdgeLength = meanEdgeLength;
  std::sort(boundary.begin(), boundary.end());
  boundary.erase(std::unique(boundary.begin(), boundary.end()), boundary.end());
  out.boundary = std::move(boundary);
  return out;
}

// ── the top cells of a placed complex ──────────────────────────────────────────────────────────────────────────────────────
CellGradient topCellGradient(const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& P, const std::vector<std::int64_t>& pointer,
                             const std::vector<std::int32_t>& vertices) {
  if (pointer.empty()) throw std::invalid_argument("heat distance: no top cells");
  const auto top = static_cast<std::int64_t>(pointer.size()) - 1;
  GradientBuilder G{3, {}, {}};
  G.triplets.reserve(static_cast<std::size_t>(top) * 18);
  // the prism's quadrature: three points of the triangle (degree 2), two Gauss points along its edge
  const double triPoint[3][2] = {{1.0 / 6, 1.0 / 6}, {2.0 / 3, 1.0 / 6}, {1.0 / 6, 2.0 / 3}};
  const double gauss[2] = {0.5 - 0.5 / std::sqrt(3.0), 0.5 + 0.5 / std::sqrt(3.0)};
  for (std::int64_t c = 0; c < top; ++c) {
    const std::vector<std::int32_t> v(vertices.begin() + pointer[static_cast<std::size_t>(c)], vertices.begin() + pointer[static_cast<std::size_t>(c) + 1]);
    if (v.size() == 3) {   // triangle: constant gradients in its plane
      Eigen::MatrixXd X(3, 3), grads;
      for (int k = 0; k < 3; ++k) X.col(k) = P.row(v[static_cast<std::size_t>(k)]).transpose();
      double area = 0;
      triangleGradient(X, grads, area);
      G.add(v, grads, area);
    } else if (v.size() == 4) {   // tetrahedron: constant gradients
      Mat3 J;
      for (int k = 0; k < 3; ++k) J.col(k) = (P.row(v[static_cast<std::size_t>(k) + 1]) - P.row(v[0])).transpose();
      const double det = J.determinant();
      if (det == 0) throw std::invalid_argument("heat distance: a tetrahedron of no volume");
      const Mat3 Jinv = J.inverse();   // row k: the gradient of barycentric coordinate k + 1
      Eigen::MatrixXd grads(3, 4);
      for (int k = 0; k < 3; ++k) grads.col(k + 1) = Jinv.row(k).transpose();
      grads.col(0) = -(grads.col(1) + grads.col(2) + grads.col(3));
      G.add(v, grads, std::abs(det) / 6);
    } else if (v.size() == 6) {   // prism (a, b, c, a', b', c'): N_i = lambda_i (1 - z), N_(i+3) = lambda_i z, mapped by its vertices
      const double dlx[3] = {-1, 1, 0}, dly[3] = {-1, 0, 1};
      for (const auto& tp : triPoint)
        for (const double z : gauss) {
          const double lam[3] = {1 - tp[0] - tp[1], tp[0], tp[1]};
          Eigen::Matrix<double, 3, 6> ref;   // d/dx, d/dy, d/dz of the six shape functions
          for (int i = 0; i < 3; ++i) {
            ref.col(i) << dlx[i] * (1 - z), dly[i] * (1 - z), -lam[i];
            ref.col(i + 3) << dlx[i] * z, dly[i] * z, lam[i];
          }
          Mat3 J = Mat3::Zero();   // J(a, b) = d x_a / d ref_b
          for (int k = 0; k < 6; ++k) J += P.row(v[static_cast<std::size_t>(k)]).transpose() * ref.col(k).transpose();
          const double det = J.determinant();
          if (!(std::abs(det) > 0)) throw std::invalid_argument("heat distance: a prism of no volume");
          const Eigen::MatrixXd grads = J.inverse().transpose() * ref;
          G.add(v, grads, std::abs(det) / 6 * 0.5);   // the triangle rule's weight 1/6 (of area 1/2), the Gauss weight 1/2
        }
    } else {
      throw std::invalid_argument("heat distance: a top cell that is not a triangle, a tetrahedron or a prism");
    }
  }
  return G.finish(P.rows());
}

// ── a surface: its operator mesh, each triangle in its own frame ───────────────────────────────────────────────────────────
HeatComplex fromSurface(const SurfaceArrays& surface, bool inputMesh) {
  const IntrinsicTriangulation& T = surface.triangulation;
  const int nV = surface.nV();
  // the operator mesh's faces as (vertex, edge) triples, its edges as (tail, tip), its edge lengths
  std::vector<std::array<std::int32_t, 3>> faceVertices, faceEdges;
  std::vector<std::array<std::int32_t, 2>> edges;
  std::vector<double> length;
  if (T.intrinsic() && !inputMesh) {
    const auto nH = static_cast<std::int64_t>(T.halfedgeVertex.size());
    const std::int64_t nF = static_cast<std::int64_t>(T.faceHalfedge.size()) - T.boundaryLoops;
    edges.resize(static_cast<std::size_t>(nH / 2));
    for (std::int64_t e = 0; e < nH / 2; ++e)
      edges[static_cast<std::size_t>(e)] = {static_cast<std::int32_t>(T.halfedgeVertex[static_cast<std::size_t>(2 * e)]),
                                            static_cast<std::int32_t>(T.halfedgeVertex[static_cast<std::size_t>(2 * e + 1)])};
    length = T.edgeLength;
    faceVertices.resize(static_cast<std::size_t>(nF));
    faceEdges.resize(static_cast<std::size_t>(nF));
    for (std::int64_t f = 0; f < nF; ++f) {
      std::int64_t h = T.faceHalfedge[static_cast<std::size_t>(f)];
      for (int k = 0; k < 3; ++k) {
        faceVertices[static_cast<std::size_t>(f)][static_cast<std::size_t>(k)] = static_cast<std::int32_t>(T.halfedgeVertex[static_cast<std::size_t>(h)]);
        faceEdges[static_cast<std::size_t>(f)][static_cast<std::size_t>(k)] = static_cast<std::int32_t>(h / 2);   // the edge from corner k to corner k + 1
        h = T.halfedgeNext[static_cast<std::size_t>(h)];
      }
    }
  } else {   // the input mesh as it is
    std::map<std::pair<std::int32_t, std::int32_t>, std::int32_t> index;
    faceVertices.resize(static_cast<std::size_t>(surface.nF()));
    faceEdges.resize(static_cast<std::size_t>(surface.nF()));
    for (int f = 0; f < surface.nF(); ++f)
      for (int k = 0; k < 3; ++k) {
        const std::int32_t a = surface.faces(f, k), b = surface.faces(f, (k + 1) % 3);
        faceVertices[static_cast<std::size_t>(f)][static_cast<std::size_t>(k)] = a;
        const auto key = std::make_pair(std::min(a, b), std::max(a, b));
        auto it = index.find(key);
        if (it == index.end()) {
          it = index.emplace(key, static_cast<std::int32_t>(edges.size())).first;
          edges.push_back({key.first, key.second});
          length.push_back((surface.positions.row(a) - surface.positions.row(b)).norm());
        }
        faceEdges[static_cast<std::size_t>(f)][static_cast<std::size_t>(k)] = it->second;
      }
  }
  const auto nE = static_cast<std::int64_t>(edges.size());
  // d0, the cotangent star of 1-forms, the gradient in each triangle's frame (corner 0 at the origin, corner 1 on the first axis)
  Triplets d0t;
  d0t.reserve(static_cast<std::size_t>(2 * nE));
  for (std::int64_t e = 0; e < nE; ++e) {
    d0t.emplace_back(static_cast<int>(e), edges[static_cast<std::size_t>(e)][0], -1.0);
    d0t.emplace_back(static_cast<int>(e), edges[static_cast<std::size_t>(e)][1], 1.0);
  }
  Sparse d0(nE, nV);
  d0.setFromTriplets(d0t.begin(), d0t.end());
  Eigen::VectorXd star1 = Eigen::VectorXd::Zero(nE), barycentric = Eigen::VectorXd::Zero(nV);
  std::vector<int> edgeFaces(static_cast<std::size_t>(nE), 0);
  GradientBuilder G{2, {}, {}};
  G.triplets.reserve(faceVertices.size() * 6);
  for (std::size_t f = 0; f < faceVertices.size(); ++f) {
    const auto& fe = faceEdges[f];
    const double l01 = length[static_cast<std::size_t>(fe[0])], l12 = length[static_cast<std::size_t>(fe[1])], l20 = length[static_cast<std::size_t>(fe[2])];
    const double x = (l01 * l01 + l20 * l20 - l12 * l12) / (2 * l01);
    Eigen::MatrixXd X(2, 3), grads;
    X << 0, l01, x, 0, 0, std::sqrt(std::max(0.0, l20 * l20 - x * x));
    double area = 0;
    triangleGradient(X, grads, area);
    const std::vector<std::int32_t> v(faceVertices[f].begin(), faceVertices[f].end());
    G.add(v, grads, area);
    const auto cot = cotangents(l12, l20, l01, area);   // at corners 0, 1, 2
    star1[fe[0]] += 0.5 * cot[2];   // edge 0-1 is opposite corner 2
    star1[fe[1]] += 0.5 * cot[0];
    star1[fe[2]] += 0.5 * cot[1];
    for (int k = 0; k < 3; ++k) {
      barycentric[v[static_cast<std::size_t>(k)]] += area / 3;
      ++edgeFaces[static_cast<std::size_t>(fe[static_cast<std::size_t>(k)])];
    }
  }
  Eigen::VectorXd mass = barycentric;   // geometry-central's own when the arrays carry no mass, and on the input mesh
  if (!inputMesh && T.mass.size() == static_cast<std::size_t>(nV)) mass = Eigen::Map<const Eigen::VectorXd>(T.mass.data(), nV);
  std::vector<std::int32_t> boundary;
  for (std::int64_t e = 0; e < nE; ++e)
    if (edgeFaces[static_cast<std::size_t>(e)] == 1) {
      boundary.push_back(edges[static_cast<std::size_t>(e)][0]);
      boundary.push_back(edges[static_cast<std::size_t>(e)][1]);
    }
  const double h = std::accumulate(length.begin(), length.end(), 0.0) / static_cast<double>(nE);
  return assemble(d0, diagonal(mass), diagonal(star1), G.finish(nV), h, std::move(boundary));
}

// ── a lattice inside a mask of cubes ───────────────────────────────────────────────────────────────────────────────────────
LatticeComplex fromLattice(const std::array<std::int64_t, 3>& counts, const std::array<double, 3>& origin, const std::array<double, 3>& spacing,
                           const std::vector<std::uint8_t>& inside, Metric metric) {
  (void)origin;   // distances do not depend on where the lattice is placed
  for (int a = 0; a < 3; ++a) {
    if (counts[static_cast<std::size_t>(a)] < 2) throw std::invalid_argument("heat distance: a lattice of fewer than two points on an axis");
    if (!(spacing[static_cast<std::size_t>(a)] > 0)) throw std::invalid_argument("heat distance: a lattice spacing not above 0");
  }
  const std::int64_t n0 = counts[0], n1 = counts[1], n2 = counts[2];
  const std::int64_t c0 = n0 - 1, c1 = n1 - 1, c2 = n2 - 1, cubes = c0 * c1 * c2;
  if (!inside.empty() && static_cast<std::int64_t>(inside.size()) != cubes) throw std::invalid_argument("heat distance: the mask is not one value a cube");
  auto kept = [&](std::int64_t i, std::int64_t j, std::int64_t k) {
    return i >= 0 && j >= 0 && k >= 0 && i < c0 && j < c1 && k < c2 && (inside.empty() || inside[static_cast<std::size_t>((i * c1 + j) * c2 + k)]);
  };
  auto point = [&](std::int64_t i, std::int64_t j, std::int64_t k) { return (i * n1 + j) * n2 + k; };
  // the 0-cells: points of kept cubes, in lattice order
  std::vector<std::int32_t> cell(static_cast<std::size_t>(n0 * n1 * n2), -1);
  std::vector<int> around(static_cast<std::size_t>(n0 * n1 * n2), 0);
  std::int64_t keptCubes = 0;
  for (std::int64_t i = 0; i < c0; ++i)
    for (std::int64_t j = 0; j < c1; ++j)
      for (std::int64_t k = 0; k < c2; ++k)
        if (kept(i, j, k)) {
          ++keptCubes;
          for (int c = 0; c < 8; ++c) ++around[static_cast<std::size_t>(point(i + (c >> 2), j + ((c >> 1) & 1), k + (c & 1)))];
        }
  if (keptCubes == 0) throw std::invalid_argument("heat distance: the mask keeps no cube");
  LatticeComplex out;
  std::vector<std::int32_t> boundary;
  for (std::int64_t p = 0; p < n0 * n1 * n2; ++p)
    if (around[static_cast<std::size_t>(p)] > 0) {
      cell[static_cast<std::size_t>(p)] = static_cast<std::int32_t>(out.points.size());
      if (around[static_cast<std::size_t>(p)] < 8) boundary.push_back(cell[static_cast<std::size_t>(p)]);
      out.points.push_back(p);
    }
  const auto n = static_cast<std::int64_t>(out.points.size());
  const double h[3] = {spacing[0], spacing[1], spacing[2]}, volume = h[0] * h[1] * h[2];
  // the gradient of the trilinear interpolation at the 2 x 2 x 2 Gauss points of each kept cube; the Q1 mass and stiffness from the same points (exact)
  GradientBuilder G{3, {}, {}};
  G.triplets.reserve(static_cast<std::size_t>(keptCubes) * 8 * 24);
  const double gp[2] = {0.5 - 0.5 / std::sqrt(3.0), 0.5 + 0.5 / std::sqrt(3.0)};
  Triplets massQ1;
  if (metric == Metric::whitney) massQ1.reserve(static_cast<std::size_t>(keptCubes) * 8 * 64);
  for (std::int64_t i = 0; i < c0; ++i)
    for (std::int64_t j = 0; j < c1; ++j)
      for (std::int64_t k = 0; k < c2; ++k) {
        if (!kept(i, j, k)) continue;
        std::vector<std::int32_t> corner(8);
        for (int c = 0; c < 8; ++c) corner[static_cast<std::size_t>(c)] = cell[static_cast<std::size_t>(point(i + (c >> 2), j + ((c >> 1) & 1), k + (c & 1)))];
        for (int q = 0; q < 8; ++q) {
          const double x[3] = {gp[q >> 2], gp[(q >> 1) & 1], gp[q & 1]};
          Eigen::MatrixXd grads(3, 8);
          double value[8];
          for (int c = 0; c < 8; ++c) {
            const int b[3] = {c >> 2, (c >> 1) & 1, c & 1};
            double f[3], df[3];
            for (int a = 0; a < 3; ++a) {
              f[a] = b[a] ? x[a] : 1 - x[a];
              df[a] = (b[a] ? 1.0 : -1.0) / h[a];
            }
            grads(0, c) = df[0] * f[1] * f[2];
            grads(1, c) = f[0] * df[1] * f[2];
            grads(2, c) = f[0] * f[1] * df[2];
            value[c] = f[0] * f[1] * f[2];
          }
          G.add(corner, grads, volume / 8);
          if (metric == Metric::whitney)
            for (int a = 0; a < 8; ++a)
              for (int b = 0; b < 8; ++b) massQ1.emplace_back(corner[static_cast<std::size_t>(a)], corner[static_cast<std::size_t>(b)], volume / 8 * value[a] * value[b]);
        }
      }
  CellGradient gradient = G.finish(n);
  if (metric == Metric::whitney) {   // the trilinear stiffness G^T W G and mass, exact by the Gauss points
    HeatComplex& hc = out.complex;
    hc.stiffness = Sparse(gradient.gradient.transpose() * (diagonal(componentWeights(gradient)) * gradient.gradient));
    hc.mass.resize(n, n);
    hc.mass.setFromTriplets(massQ1.begin(), massQ1.end());
    hc.gradient = std::move(gradient);
    hc.meanEdgeLength = (h[0] + h[1] + h[2]) / 3;
    hc.boundary = std::move(boundary);
    return out;
  }
  // circumcentric: d0 over the kept cubes' edges, star1(e) = sum over its kept cubes of (h_b h_c / 4) / h_a, star0(p) = (its kept cubes) volume / 8
  Triplets d0t;
  std::vector<double> star1;
  double lengthSum = 0;
  for (int a = 0; a < 3; ++a) {
    const std::int64_t e0 = a == 0 ? c0 : n0, e1 = a == 1 ? c1 : n1, e2 = a == 2 ? c2 : n2;
    const int b = (a + 1) % 3, c = (a + 2) % 3;
    for (std::int64_t i = 0; i < e0; ++i)
      for (std::int64_t j = 0; j < e1; ++j)
        for (std::int64_t k = 0; k < e2; ++k) {
          // the up to four cubes round the edge: offsets -1 / 0 on the two other axes
          int cubesRound = 0;
          for (int s = 0; s < 4; ++s) {
            std::int64_t at[3] = {i, j, k};
            at[b] -= (s & 1);
            at[c] -= (s >> 1);
            cubesRound += kept(at[0], at[1], at[2]) ? 1 : 0;
          }
          if (!cubesRound) continue;
          const std::int64_t tail = point(i, j, k), tip = point(i + (a == 0), j + (a == 1), k + (a == 2));
          const auto e = static_cast<int>(star1.size());
          d0t.emplace_back(e, cell[static_cast<std::size_t>(tail)], -1.0);
          d0t.emplace_back(e, cell[static_cast<std::size_t>(tip)], 1.0);
          star1.push_back(cubesRound * (h[b] * h[c] / 4) / h[a]);
          lengthSum += h[a];
        }
  }
  Sparse d0(static_cast<Eigen::Index>(star1.size()), n);
  d0.setFromTriplets(d0t.begin(), d0t.end());
  Eigen::VectorXd star0(n);
  for (std::int64_t v = 0; v < n; ++v) star0[v] = around[static_cast<std::size_t>(out.points[static_cast<std::size_t>(v)])] * volume / 8;
  out.complex = assemble(d0, diagonal(star0), diagonal(Eigen::Map<const Eigen::VectorXd>(star1.data(), static_cast<Eigen::Index>(star1.size()))),
                         std::move(gradient), lengthSum / static_cast<double>(star1.size()), std::move(boundary));
  return out;
}

// ── the solver ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
struct Solver::Impl {
  HeatComplex complex;
  double time = 0;
  Boundary boundary = Boundary::neumann;
  Eigen::SimplicialLLT<Sparse> heatNeumann, heatDirichlet;
  Eigen::SimplicialLLT<Sparse> poisson;
  SolveOptions solve;                          // iterative: the matrices and their incomplete factors stand in for the three factors above
  Sparse heatNeumannMatrix, heatDirichletMatrix, poissonMatrix;
  optimisation::PcgPreconditioner heatNeumannIc, heatDirichletIc, poissonIc;
  std::vector<std::int32_t> interior;          // the 0-cells off the boundary (the Dirichlet system's unknowns)
  std::vector<std::int32_t> interiorIndex;     // [n0] its row in the Dirichlet system, -1 on the boundary
  std::vector<std::int32_t> piece;             // [n0] the connected piece of each 0-cell
  Eigen::VectorXd pointWeights;                // [components Q] each component's row weighted by its point's measure
};

const char* solveMethodName(SolveOptions::Method method) { return method == SolveOptions::Method::iterative ? "iterative" : "factor"; }
SolveOptions::Method solveMethodOf(const std::string& name) {
  if (name == "factor") return SolveOptions::Method::factor;
  if (name == "iterative") return SolveOptions::Method::iterative;
  throw std::invalid_argument("heat distance: the solve method '" + name + "' is not factor or iterative");
}

Solver::Solver(HeatComplex complex, double timeCoefficient, Boundary boundary, Mass mass, SolveOptions solve) : impl_(std::make_unique<Impl>()) {
  if (!(timeCoefficient > 0) || !std::isfinite(timeCoefficient)) throw std::invalid_argument("heat distance: the time coefficient is not above 0");
  if (solve.method == SolveOptions::Method::iterative && (!(solve.tolerance > 0) || !std::isfinite(solve.tolerance) || solve.maxIterations < 1))
    throw std::invalid_argument("heat distance: the iterative solve needs a tolerance above 0 and at least one iteration");
  Impl& I = *impl_;
  I.solve = solve;
  const bool iterative = solve.method == SolveOptions::Method::iterative;
  // the factored path factors; the iterative one keeps the matrix and builds its incomplete Cholesky preconditioner (no fill)
  auto prepare = [&](const Sparse& matrix, Eigen::SimplicialLLT<Sparse>& factor, Sparse& kept, optimisation::PcgPreconditioner& ic, const char* what) {
    if (iterative) {
      kept = matrix;
      ic.build(kept, optimisation::PcgOptions::Preconditioner::IncompleteCholesky);
    } else {
      factor.compute(matrix);
      if (factor.info() != Eigen::Success) throw std::runtime_error(what);
    }
  };
  I.complex = std::move(complex);
  I.boundary = boundary;
  I.time = timeCoefficient * I.complex.meanEdgeLength * I.complex.meanEdgeLength;
  if (mass == Mass::lumped) {   // the row sums on the diagonal
    const Eigen::VectorXd rows = I.complex.mass * Eigen::VectorXd::Ones(I.complex.mass.cols());
    I.complex.mass = Sparse(rows.asDiagonal());
  }
  const Sparse A = I.complex.mass + I.time * I.complex.stiffness;
  const auto n = I.complex.vertices();
  const bool dirichlet = boundary != Boundary::neumann && !I.complex.boundary.empty();
  if (boundary != Boundary::dirichlet || !dirichlet) {
    prepare(A, I.heatNeumann, I.heatNeumannMatrix, I.heatNeumannIc, "heat distance: the heat operator M + t L does not factor (its mass is not positive definite on this complex)");
  }
  if (dirichlet) {
    I.interiorIndex.assign(static_cast<std::size_t>(n), -1);
    std::vector<char> onBoundary(static_cast<std::size_t>(n), 0);
    for (auto b : I.complex.boundary) onBoundary[static_cast<std::size_t>(b)] = 1;
    for (std::int32_t v = 0; v < n; ++v)
      if (!onBoundary[static_cast<std::size_t>(v)]) {
        I.interiorIndex[static_cast<std::size_t>(v)] = static_cast<std::int32_t>(I.interior.size());
        I.interior.push_back(v);
      }
    const auto ni = static_cast<Eigen::Index>(I.interior.size());
    Triplets ii;
    for (int k = 0; k < A.outerSize(); ++k)
      for (Sparse::InnerIterator it(A, k); it; ++it) {
        const auto r = I.interiorIndex[static_cast<std::size_t>(it.row())];
        if (r < 0) continue;
        const auto c = I.interiorIndex[static_cast<std::size_t>(it.col())];
        if (c >= 0) ii.emplace_back(r, c, it.value());
      }
    Sparse Aii(ni, ni);
    Aii.setFromTriplets(ii.begin(), ii.end());
    if (ni > 0) {
      prepare(Aii, I.heatDirichlet, I.heatDirichletMatrix, I.heatDirichletIc, "heat distance: the Dirichlet heat operator does not factor");
    }
  }
  // the Poisson step: L + eps I (L is singular on each piece's constants; the divergence has no constant part), eps = 1e-8 as every Laplacian factor of
  // the toolbox (exterior_calculus/factorization.h)
  Sparse identity(n, n);
  identity.setIdentity();
  prepare(I.complex.stiffness + 1e-8 * identity, I.poisson, I.poissonMatrix, I.poissonIc, "heat distance: the Laplacian does not factor");
  I.piece = components(I.complex.stiffness);
  I.pointWeights = componentWeights(I.complex.gradient);
}

Solver::~Solver() = default;
Solver::Solver(Solver&&) noexcept = default;
Solver& Solver::operator=(Solver&&) noexcept = default;
std::int64_t Solver::vertices() const { return impl_->complex.vertices(); }
double Solver::time() const { return impl_->time; }
std::int64_t Solver::factorNonZeros() const {
  const Impl& I = *impl_;
  if (I.solve.method == SolveOptions::Method::iterative) return I.poissonIc.nonZeros() + I.heatNeumannIc.nonZeros() + I.heatDirichletIc.nonZeros();
  std::int64_t nnz = I.poisson.matrixL().nestedExpression().nonZeros();
  if (I.heatNeumann.rows() > 0) nnz += I.heatNeumann.matrixL().nestedExpression().nonZeros();
  if (I.heatDirichlet.rows() > 0) nnz += I.heatDirichlet.matrixL().nestedExpression().nonZeros();
  return nnz;
}

Eigen::MatrixXd Solver::distances(const std::vector<std::vector<std::int32_t>>& sourceSets, SolveReport* report) const {
  const Impl& I = *impl_;
  SolveReport done;
  // every column of `rhs` solved: back-substitution on the factor, or the preconditioned conjugate gradients, the columns apart on the workers (each writes its own column)
  auto solveColumns = [&](const Eigen::SimplicialLLT<Sparse>& factor, const Sparse& matrix, const optimisation::PcgPreconditioner& ic, const Eigen::MatrixXd& rhs) -> Eigen::MatrixXd {
    if (I.solve.method == SolveOptions::Method::factor) return factor.solve(rhs);
    Eigen::MatrixXd x(rhs.rows(), rhs.cols());
    std::vector<optimisation::PcgInfo> info(static_cast<std::size_t>(rhs.cols()));
    optimisation::PcgOptions options;
    options.tolerance = I.solve.tolerance;
    options.maxIterations = I.solve.maxIterations;
    options.preconditioner = optimisation::PcgOptions::Preconditioner::IncompleteCholesky;
    core::forRanges(rhs.cols(), core::processThreads(), [&](std::int64_t begin, std::int64_t end) {
      for (std::int64_t s = begin; s < end; ++s)
        x.col(s) = optimisation::pcg(matrix, rhs.col(s), Eigen::VectorXd(), ic, options, &info[static_cast<std::size_t>(s)]);
    });
    for (const auto& i : info) {
      if (!i.converged)
        throw std::runtime_error("heat distance: the iterative solve did not reach the tolerance " + std::to_string(I.solve.tolerance) + " in " + std::to_string(I.solve.maxIterations) +
                                 " iterations (residual " + std::to_string(i.residual) + ")");
      done.iterations += i.iterations;
      done.worstResidual = std::max(done.worstResidual, i.residual);
    }
    return x;
  };
  const auto n = I.complex.vertices();
  const auto S = static_cast<Eigen::Index>(sourceSets.size());
  Eigen::MatrixXd delta = Eigen::MatrixXd::Zero(n, S);
  for (Eigen::Index s = 0; s < S; ++s) {
    if (sourceSets[static_cast<std::size_t>(s)].empty()) throw std::invalid_argument("heat distance: an empty source set");
    for (auto v : sourceSets[static_cast<std::size_t>(s)]) {
      if (v < 0 || v >= n) throw std::invalid_argument("heat distance: a source outside the complex's 0-cells");
      if (I.boundary == Boundary::dirichlet && !I.interiorIndex.empty() && I.interiorIndex[static_cast<std::size_t>(v)] < 0)
        throw std::invalid_argument("heat distance: a source on the boundary under the Dirichlet condition (its heat solution is 0): use neumann or average");
      delta(v, s) = 1.0;
    }
  }
  // 1. heat: every source set in one batched back-substitution
  const bool dirichlet = I.boundary != Boundary::neumann && !I.interiorIndex.empty();
  Eigen::MatrixXd u;
  if (!dirichlet || I.boundary == Boundary::average) u = solveColumns(I.heatNeumann, I.heatNeumannMatrix, I.heatNeumannIc, delta);
  if (dirichlet) {   // u = 0 on the boundary's 0-cells: the interior solved alone (a source on the boundary contributes nothing: its solution is 0)
    Eigen::MatrixXd ud = Eigen::MatrixXd::Zero(n, S);
    if (!I.interior.empty()) {
      Eigen::MatrixXd rhs(static_cast<Eigen::Index>(I.interior.size()), S);
      for (std::size_t r = 0; r < I.interior.size(); ++r) rhs.row(static_cast<Eigen::Index>(r)) = delta.row(I.interior[r]);
      const Eigen::MatrixXd ui = solveColumns(I.heatDirichlet, I.heatDirichletMatrix, I.heatDirichletIc, rhs);
      for (std::size_t r = 0; r < I.interior.size(); ++r) ud.row(I.interior[r]) = ui.row(static_cast<Eigen::Index>(r));
    }
    u = I.boundary == Boundary::average ? Eigen::MatrixXd(0.5 * (u + ud)) : ud;
  }
  // 2. the unit direction at every point of the top cells, every set at once
  const int c = I.complex.gradient.components;
  Eigen::MatrixXd X = I.complex.gradient.gradient * u;   // [c Q x S]
  const Eigen::Index Q = X.rows() / c;
  for (Eigen::Index s = 0; s < S; ++s)
    for (Eigen::Index q = 0; q < Q; ++q) {
      auto g = X.col(s).segment(q * c, c);
      const double norm = g.norm();
      g = norm > 0 ? Eigen::VectorXd(-g / norm) : Eigen::VectorXd::Zero(c);
    }
  X.array().colwise() *= I.pointWeights.array();
  // 3. the integrated divergence and the Poisson solve
  const Eigen::MatrixXd divergence = I.complex.gradient.gradient.transpose() * X;
  Eigen::MatrixXd phi = solveColumns(I.poisson, I.poissonMatrix, I.poissonIc, divergence);
  // the shift: the mean over each piece's sources is 0; a piece with none is +inf
  const double inf = std::numeric_limits<double>::infinity();
  for (Eigen::Index s = 0; s < S; ++s) {
    std::vector<std::pair<std::int32_t, std::pair<double, int>>> sums;   // piece -> (sum, count)
    for (auto v : sourceSets[static_cast<std::size_t>(s)]) {
      const auto p = I.piece[static_cast<std::size_t>(v)];
      auto it = std::find_if(sums.begin(), sums.end(), [&](const auto& x) { return x.first == p; });
      if (it == sums.end()) sums.push_back({p, {phi(v, s), 1}});
      else {
        it->second.first += phi(v, s);
        ++it->second.second;
      }
    }
    for (Eigen::Index v = 0; v < n; ++v) {
      const auto p = I.piece[static_cast<std::size_t>(v)];
      auto it = std::find_if(sums.begin(), sums.end(), [&](const auto& x) { return x.first == p; });
      phi(v, s) = it == sums.end() ? inf : phi(v, s) - it->second.first / it->second.second;
    }
  }
  if (report) *report = done;
  return phi;
}

}  // namespace nxr::geometry::heat_distance
