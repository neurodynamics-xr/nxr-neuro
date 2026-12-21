#include "nxr/spectral_geometry/intrinsic_forms.h"
#include "nxr/signal/shapes.h"
#include "nxr/exterior_calculus/dec.h"
#include "nxr/spectral_geometry/dirac.h"
#include "geometrycentral/surface/intrinsic_geometry_interface.h"

#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace nxr::spectral {

using Eigen::MatrixXd;
using Eigen::VectorXd;

namespace {
Eigen::Vector3d row3(const MatrixXd& X, int v) { return X.row(v).transpose(); }
// the vertex's tangent basis: e1 the reference neighbour's direction projected on the tangent plane, e2 = n × e1
void basisAt(const IntrinsicComplex& c, int v, Eigen::Vector3d& e1, Eigen::Vector3d& e2) {     // an orthonormal basis of the vertex's tangent plane
    const Eigen::Vector3d n = row3(c.normals, v);
    const Eigen::Vector3d a = std::abs(n.x()) < 0.9 ? Eigen::Vector3d(1, 0, 0) : Eigen::Vector3d(0, 1, 0);
    e1 = (a - a.dot(n) * n).normalized();
    e2 = n.cross(e1);
}
}  // namespace

IntrinsicComplex intrinsicComplex(const nxr::geometry::SurfaceArrays& arrays, double star1Floor) {
    nxr::geometry::IntrinsicSurface surface(arrays);
    const auto K = surface.complex();
    IntrinsicComplex c;
    c.nV = surface.nV(); c.nE = static_cast<int>(K.length.size()); c.nF = static_cast<int>(K.faces.size() / 3);
    c.edges = K.edges;
    // d0, d1, ⋆1 (the cotangent weights) and ⋆2 (1 / area) are the operators module's DEC of the triangulation; ⋆0 its recorded mass
    const nxr::geometry::DecMatrices dec = nxr::geometry::decMatrices(arrays);
    c.d0 = dec.d0; c.d1 = dec.d1;
    c.length = Eigen::Map<const VectorXd>(K.length.data(), c.nE);
    c.star0 = nxr::geometry::vertexMass(arrays, nxr::geometry::MassMatrixVariant::MixedVoronoi).diagonal();
    c.star1 = dec.hodge1.diagonal();
    nxr::geometry::hodgedirac::raiseStar1(c.star1, star1Floor);
    c.star2 = dec.hodge2.diagonal();
    c.angleTail = VectorXd::Constant(c.nE, std::numeric_limits<double>::quiet_NaN());
    c.angleTip = c.angleTail;
    for (int h = 0; h < 3 * c.nF; ++h) {
        const int se = K.faceEdges[static_cast<std::size_t>(h)], e = std::abs(se) - 1;
        (se > 0 ? c.angleTail : c.angleTip)(e) = K.angle[static_cast<std::size_t>(h)];
    }
    c.coneAngle = Eigen::Map<const VectorXd>(K.angleSum.data(), c.nV);
    // a boundary edge has one face: its halfedge runs along the edge (tail -> tip), and the end at its tip has no corner. Its direction there is the
    // last of the tip's fan, at the tip's angle sum (a boundary vertex's angles run from its first boundary edge, 0, to its other one, the angle sum)
    for (int e = 0; e < c.nE; ++e) {
        if (std::isnan(c.angleTip(e))) c.angleTip(e) = c.coneAngle(c.edges[static_cast<std::size_t>(2 * e + 1)]);
        if (std::isnan(c.angleTail(e))) c.angleTail(e) = c.coneAngle(c.edges[static_cast<std::size_t>(2 * e)]);
    }
    c.reference.assign(K.reference.begin(), K.reference.end());
    attachEmbedding(c, surface);
    return c;
}

void attachEmbedding(IntrinsicComplex& c, const double* positions, const std::int32_t* inputFaces, int nFin) {
    // the input as it is (the same vertices; its own signposts: the same reference halfedges, the same cone angles as the intrinsic mesh's)
    nxr::geometry::IntrinsicOptions o;
    o.intrinsic = false;
    nxr::geometry::IntrinsicSurface input(positions, c.nV, inputFaces, nFin, o);
    attachEmbedding(c, input);
}

void attachEmbedding(IntrinsicComplex& c, nxr::geometry::IntrinsicSurface& surface) {
    namespace gcs = geometrycentral::surface;
    auto& E = surface.embedded();
    E.requireVertexNormals();
    E.requireVertexPositions();
    c.positions = MatrixXd(c.nV, 3);
    c.normals = MatrixXd(c.nV, 3);
    for (gcs::Vertex v : surface.inputMesh().vertices()) {
        const auto i = static_cast<Eigen::Index>(v.getIndex());
        c.positions.row(i) << E.vertexPositions[v].x, E.vertexPositions[v].y, E.vertexPositions[v].z;
        c.normals.row(i) << E.vertexNormals[v].x, E.vertexNormals[v].y, E.vertexNormals[v].z;
    }
    const std::vector<double> ang = surface.inputSignpostAngles();
    c.fans.assign(static_cast<std::size_t>(c.nV), {});
    for (gcs::Halfedge he : surface.inputMesh().halfedges()) {
        const int v = static_cast<int>(he.vertex().getIndex()), w = static_cast<int>(he.tipVertex().getIndex());
        const Eigen::Vector3d n = row3(c.normals, v);
        Eigen::Vector3d d = row3(c.positions, w) - row3(c.positions, v);
        d -= d.dot(n) * n;
        c.fans[static_cast<std::size_t>(v)].push_back({ang[he.getIndex()], d.normalized()});
    }
    for (auto& fan : c.fans) std::sort(fan.begin(), fan.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
}


Eigen::Vector3d tangentAt(const IntrinsicComplex& c, int e, bool atTip) {
    const int v = c.edges[static_cast<std::size_t>(2 * e + (atTip ? 1 : 0))];
    const auto& fan = c.fans[static_cast<std::size_t>(v)];
    if (fan.empty()) throw std::invalid_argument("intrinsic: no embedding of the signposts (attachEmbedding)");
    const double theta = atTip ? c.angleTip(e) : c.angleTail(e), cone = c.coneAngle(v);
    // the input edges bracketing theta (cyclically)
    std::size_t i = 0;
    while (i + 1 < fan.size() && fan[i + 1].first <= theta) ++i;
    const auto& lo = fan[i];
    const auto& hi = i + 1 < fan.size() ? fan[i + 1] : fan[0];
    double span = hi.first - lo.first, off = theta - lo.first;
    if (i + 1 >= fan.size()) span += cone;
    // an angle within rounding of an input edge's IS that edge (exact): at a boundary vertex the last input edge sits at the angle sum, and an intrinsic
    // edge there (the boundary edge, at the cone angle) must not wrap round through the exterior, where the boundary vertex's fan has no gap to cross
    if (std::abs(off) <= 1e-9) return atTip ? Eigen::Vector3d(-lo.second) : lo.second;
    const double s = span > 0 ? off / span : 0.0;
    // rotate lo toward hi in the tangent plane by s of the angle between them (the actual angle, not the signpost's)
    const Eigen::Vector3d n = row3(c.normals, v);
    double phi = std::atan2(n.dot(lo.second.cross(hi.second)), lo.second.dot(hi.second));
    if (phi <= 0) phi += 2 * M_PI;                     // counter-clockwise from lo to hi
    const double a = s * phi;
    const Eigen::Vector3d t = std::cos(a) * lo.second + std::sin(a) * n.cross(lo.second);
    return atTip ? Eigen::Vector3d(-t) : t;           // the tip's signpost is the twin's (pointing tip → tail): reversed to point along the edge
}

MatrixXd flat(const IntrinsicComplex& c, const MatrixXd& J) {
    if (J.rows() != 3 * c.nV) throw std::invalid_argument("intrinsic::flat: J has " + std::to_string(J.rows()) + " rows, 3 x " + std::to_string(c.nV) + " expected");
    MatrixXd w(c.nE, J.cols());
    for (int e = 0; e < c.nE; ++e) {
        const int a = c.edges[static_cast<std::size_t>(2 * e)], b = c.edges[static_cast<std::size_t>(2 * e + 1)];
        const Eigen::Vector3d ta = tangentAt(c, e, false), tb = tangentAt(c, e, true);
        w.row(e) = 0.5 * c.length(e) * (ta.transpose() * J.middleRows(3 * a, 3) + tb.transpose() * J.middleRows(3 * b, 3));
    }
    return w;
}

Eigen::SparseMatrix<double> sharpOperator(int nV, const std::int32_t* edges, int nE, const double* length, const std::vector<Eigen::Vector3d>& tangent, const Eigen::MatrixXd& normals) {
  // sharp at vertex v: x_v = A_v⁻¹ Σ_e t_e (w_e / L_e) in the tangent basis, A_v = Σ_e t_e t_eᵀ, then E1 x0 + E2 x1: linear in each w_e, so its weights are a sparse [3V x E]
  if (normals.rows() != nV || normals.cols() != 3 || static_cast<int>(tangent.size()) != 2 * nE) throw std::invalid_argument("sharpOperator: one normal a vertex [V x 3] and one tangent at each end of every edge [2 E]");
  std::vector<Eigen::Matrix2d> normal(static_cast<std::size_t>(nV), Eigen::Matrix2d::Zero());
  std::vector<Eigen::Vector3d> first(static_cast<std::size_t>(nV)), second(static_cast<std::size_t>(nV));
  for (int v = 0; v < nV; ++v) {
    Eigen::Vector3d n = row3(normals, v);
    if (!(n.norm() > 0)) n = Eigen::Vector3d(0, 0, 1);   // a vertex in no face: any plane
    n.normalize();
    const Eigen::Vector3d a = std::abs(n.x()) < 0.9 ? Eigen::Vector3d(1, 0, 0) : Eigen::Vector3d(0, 1, 0);
    first[static_cast<std::size_t>(v)] = (a - a.dot(n) * n).normalized();
    second[static_cast<std::size_t>(v)] = n.cross(first[static_cast<std::size_t>(v)]);
  }
  std::vector<Eigen::Vector2d> direction(static_cast<std::size_t>(2 * nE));
  for (int e = 0; e < nE; ++e) {
    if (!(length[e] > 0)) continue;   // a zero-length edge says nothing about a direction
    for (int end = 0; end < 2; ++end) {
      const std::size_t v = static_cast<std::size_t>(edges[2 * e + end]);
      const Eigen::Vector3d& t = tangent[static_cast<std::size_t>(2 * e + end)];
      const Eigen::Vector2d inPlane(t.dot(first[v]), t.dot(second[v]));
      direction[static_cast<std::size_t>(2 * e + end)] = inPlane;
      normal[v] += inPlane * inPlane.transpose();
    }
  }
  std::vector<Eigen::Triplet<double>> entries;
  entries.reserve(static_cast<std::size_t>(6 * nE * 2));
  for (int e = 0; e < nE; ++e) {
    if (!(length[e] > 0)) continue;
    for (int end = 0; end < 2; ++end) {
      const std::size_t v = static_cast<std::size_t>(edges[2 * e + end]);
      if (std::abs(normal[v].determinant()) < 1e-12) continue;   // the edges at v do not span its plane: no vector there
      const Eigen::Vector2d x = normal[v].ldlt().solve(direction[static_cast<std::size_t>(2 * e + end)]) / length[e];
      const Eigen::Vector3d weight = first[v] * x(0) + second[v] * x(1);
      for (int k = 0; k < 3; ++k) entries.emplace_back(static_cast<int>(3 * v) + k, e, weight(k));
    }
  }
  Eigen::SparseMatrix<double> out(3 * nV, nE);
  out.setFromTriplets(entries.begin(), entries.end());
  return out;
}

Eigen::SparseMatrix<double> sharpOperator(const IntrinsicComplex& c) {
  std::vector<Eigen::Vector3d> tangent(static_cast<std::size_t>(2 * c.nE));
  for (int e = 0; e < c.nE; ++e)
    for (int end = 0; end < 2; ++end) tangent[static_cast<std::size_t>(2 * e + end)] = tangentAt(c, e, end == 1);
  return sharpOperator(c.nV, c.edges.data(), c.nE, c.length.data(), tangent, c.normals);
}

MatrixXd sharp(const IntrinsicComplex& c, const MatrixXd& w) {
    if (w.rows() != c.nE) throw std::invalid_argument("intrinsic::sharp: a 1-form of " + std::to_string(c.nE) + " edges expected");
    return sharpOperator(c) * w;
}

CurrentDipoles currentDipoles(const IntrinsicComplex& c) {
    if (c.normals.rows() != c.nV || c.star0.size() != c.nV) throw std::invalid_argument("currentDipoles: the complex has no embedding (normals) or no vertex mass");
    // the normal part: vertexDensity's weights (each face's flux shared among its vertices, ÷ the area round the vertex), times ⋆0_v n_v
    const Eigen::SparseMatrix<double, Eigen::RowMajor> D1(c.d1);
    std::vector<std::vector<int>> corners(static_cast<std::size_t>(c.nF));
    VectorXd around = VectorXd::Zero(c.nV);
    for (int f = 0; f < c.nF; ++f) {
        auto& vs = corners[static_cast<std::size_t>(f)];
        for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(D1, f); it; ++it)
            for (int end = 0; end < 2; ++end) { const int v = c.edges[static_cast<std::size_t>(2 * it.col() + end)]; bool seen = false; for (int x : vs) seen |= x == v; if (!seen) vs.push_back(v); }
        for (int v : vs) around(v) += 1.0 / c.star2(f);
    }
    std::vector<Eigen::Triplet<double>> entries;
    entries.reserve(static_cast<std::size_t>(9 * c.nF));
    for (int f = 0; f < c.nF; ++f)
        for (int v : corners[static_cast<std::size_t>(f)])
            for (int k = 0; k < 3; ++k) entries.emplace_back(3 * v + k, f, c.star0(v) * c.normals(v, k) / around(v));
    CurrentDipoles out;
    out.normal.resize(3 * c.nV, c.nF);
    out.normal.setFromTriplets(entries.begin(), entries.end());
    VectorXd mass3(3 * c.nV);
    for (int v = 0; v < c.nV; ++v) mass3.segment<3>(3 * v).setConstant(c.star0(v));
    out.tangential = mass3.asDiagonal() * sharpOperator(c);
    return out;
}

MatrixXd area2form(const IntrinsicComplex& c, const MatrixXd& rho) {
    // a face's vertices: from d1 (its edges) and d0 (their ends); a face's area: 1 / ⋆2
    MatrixXd s = MatrixXd::Zero(c.nF, rho.cols());
    const Eigen::SparseMatrix<double, Eigen::RowMajor> D1(c.d1);
    for (int f = 0; f < c.nF; ++f) {
        std::vector<int> vs;
        for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(D1, f); it; ++it)
            for (int end = 0; end < 2; ++end) { const int v = c.edges[static_cast<std::size_t>(2 * it.col() + end)]; bool seen = false; for (int x : vs) seen |= x == v; if (!seen) vs.push_back(v); }
        for (int v : vs) s.row(f) += rho.row(v);
        s.row(f) *= (1.0 / c.star2(f)) / static_cast<double>(vs.size());
    }
    return s;
}

Eigen::SparseMatrix<double> faceToVertexOperator(const IntrinsicComplex& c) {
    // one pass over the faces: each face's distinct vertices (from its edges, a loop edge counted once) get the face, weight 1; then each row is divided by the area round its vertex
    std::vector<Eigen::Triplet<double>> t;
    t.reserve(static_cast<std::size_t>(3 * c.nF));
    VectorXd wsum = VectorXd::Zero(c.nV);
    const Eigen::SparseMatrix<double, Eigen::RowMajor> D1(c.d1);
    for (int f = 0; f < c.nF; ++f) {
        const double area = 1.0 / c.star2(f);
        int vs[6], n = 0;
        for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(D1, f); it; ++it)
            for (int end = 0; end < 2; ++end) { const int v = c.edges[static_cast<std::size_t>(2 * it.col() + end)]; bool seen = false; for (int x = 0; x < n; ++x) seen |= vs[x] == v; if (!seen && n < 6) vs[n++] = v; }
        for (int x = 0; x < n; ++x) { t.emplace_back(vs[x], f, 1.0); wsum(vs[x]) += area; }
    }
    Eigen::SparseMatrix<double> W(c.nV, c.nF);
    W.setFromTriplets(t.begin(), t.end());
    VectorXd inverse = VectorXd::Zero(c.nV);
    for (int v = 0; v < c.nV; ++v) if (wsum(v) > 0) inverse(v) = 1.0 / wsum(v);
    return inverse.asDiagonal() * W;
}

void attachFaceToVertex(IntrinsicComplex& c) { c.faceToVertex = faceToVertexOperator(c); }

MatrixXd vertexDensity(const IntrinsicComplex& c, const MatrixXd& sigma) {
    if (c.faceToVertex.rows() == c.nV && c.faceToVertex.cols() == c.nF) return c.faceToVertex * sigma;   // the kept operator: one sparse product
    return faceToVertexOperator(c) * sigma;
}

VectorXd vertexOutflow(const IntrinsicComplex& c, const VectorXd& u) {
  if (u.size() != c.nE) throw std::invalid_argument("vertexOutflow: u has one value an intrinsic edge");
  return -(c.d0.transpose() * (c.star1.asDiagonal() * u));                    // the outflow of each vertex's region (the divergence times mass, negated)
}

MatrixXd vertexEnergy(const IntrinsicComplex& c, const MatrixXd& w) {
  if (w.rows() != c.nE) throw std::invalid_argument("vertexEnergy: w has one row an intrinsic edge");
  MatrixXd out = MatrixXd::Zero(c.nV, w.cols());
  for (int e = 0; e < c.nE; ++e) {
    const Eigen::RowVectorXd half = 0.5 * c.star1(e) * w.row(e).cwiseAbs2();   // ⋆1_e w_e², half to each end
    out.row(c.edges[2 * static_cast<std::size_t>(e)]) += half;
    out.row(c.edges[2 * static_cast<std::size_t>(e) + 1]) += half;
  }
  return out;
}

VectorXd vertexCirculation(const IntrinsicComplex& c, const VectorXd& w) {
  if (w.size() != c.nE) throw std::invalid_argument("vertexCirculation: w has one value an intrinsic edge");
  const VectorXd curl = c.d1 * w;                                            // each face's circulation
  VectorXd out = VectorXd::Zero(c.nV);
  const Eigen::SparseMatrix<double, Eigen::RowMajor> D1(c.d1);
  for (int f = 0; f < c.nF; ++f) {
    std::vector<int> vs;
    for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(D1, f); it; ++it)
      for (int end = 0; end < 2; ++end) { const int v = c.edges[static_cast<std::size_t>(2 * it.col() + end)]; bool seen = false; for (int x : vs) seen |= x == v; if (!seen) vs.push_back(v); }
    for (int v : vs) out(v) += curl(f) / static_cast<double>(vs.size());
  }
  return out;
}

namespace {
void checkModes(const IntrinsicComplex& c, const Modes& m) {
    if (m.P.rows() != c.nV || m.X2.rows() != c.nF || m.P.cols() != m.mu.size() || m.X2.cols() != m.mu.size() || static_cast<Eigen::Index>(m.kind.size()) != m.mu.size())
        throw std::invalid_argument("the modes do not match the intrinsic complex (" + std::to_string(c.nV) + " vertices, " + std::to_string(c.nF) +
                                    " faces): the modes and the complex must come from the same triangulation");
    if (m.X1.cols() > 0 && (m.X1.rows() != c.nE || m.X1.cols() != m.mu.size()))
        throw std::invalid_argument("the modes' stored 1-form parts are not [" + std::to_string(c.nE) + " edges x " + std::to_string(m.mu.size()) + " modes]: the modes and the complex must come from the same triangulation");
}
}  // namespace

namespace {
constexpr Eigen::Index kBlock = 256;   // modes at a time when a [nE x K] matrix is read or made: the temporaries stay [nE x kBlock]
}

MatrixXd oneFormFromParts(const Eigen::SparseMatrix<double>& d0, const Eigen::SparseMatrix<double>& d1, const VectorXd& star1, const VectorXd& star2, const MatrixXd& zeroFormPart, const MatrixXd& twoFormPart) {
    return d0 * zeroFormPart + star1.cwiseInverse().asDiagonal() * (d1.transpose() * (star2.asDiagonal() * twoFormPart));
}

MatrixXd oneFormParts(const IntrinsicComplex& c, const Modes& m) {
    checkModes(c, m);
    const Eigen::Index K = m.mu.size();
    MatrixXd out(c.nE, K);
    for (Eigen::Index k0 = 0; k0 < K; k0 += kBlock) {
        const Eigen::Index n = std::min(kBlock, K - k0);
        MatrixXd a = MatrixXd::Zero(c.nV, n), b = MatrixXd::Zero(c.nF, n);
        for (Eigen::Index j = 0; j < n; ++j) {
            const Eigen::Index k = k0 + j;
            if (m.kind[static_cast<std::size_t>(k)] == 0) a.col(j) = m.P.col(k) / m.mu(k); else b.col(j) = m.X2.col(k) / m.mu(k);
        }
        out.middleCols(k0, n) = oneFormFromParts(c.d0, c.d1, c.star1, c.star2, a, b);
    }
    return out;
}

MatrixXd projectOneForm(const IntrinsicComplex& c, const Modes& m, const MatrixXd& w) {
    checkModes(c, m); if (w.rows() != c.nE) throw std::invalid_argument("projectOneForm: the 1-form has one row an intrinsic edge (the modes and the complex must come from the same triangulation)");
    const MatrixXd s1w = c.star1.asDiagonal() * w;                       // ⋆1 ω
    MatrixXd out(m.mu.size(), w.cols());
    if (m.hasOneFormParts()) {                                           // the stored parts: c_k = 2 ⟨φ_k, ω⟩⋆1
        for (Eigen::Index k0 = 0; k0 < m.mu.size(); k0 += kBlock) {
            const Eigen::Index n = std::min(kBlock, m.mu.size() - k0);
            out.middleRows(k0, n) = 2.0 * (m.X1.middleCols(k0, n).cast<double>().transpose() * s1w);
        }
        return out;
    }
    const MatrixXd ex = m.P.transpose() * (c.d0.transpose() * s1w);       // ⟨dP_k, ω⟩⋆1
    const MatrixXd co = m.X2.transpose() * (c.star2.asDiagonal() * (c.d1 * w));   // ⟨⋆1⁻¹ d1ᵀ ⋆2 X2_k, ω⟩⋆1 = X2_kᵀ ⋆2 d1 ω
    for (Eigen::Index k = 0; k < m.mu.size(); ++k) out.row(k) = 2.0 * (m.kind[static_cast<std::size_t>(k)] == 0 ? ex.row(k) : co.row(k)) / m.mu(k);
    return out;
}

MatrixXd synthesizeOneForm(const IntrinsicComplex& c, const Modes& m, const MatrixXd& coef) {
    checkModes(c, m); if (coef.rows() != m.mu.size()) throw std::invalid_argument("synthesizeOneForm: one coefficient row a mode");
    if (m.hasOneFormParts()) {                                           // the stored parts: Σ c_k φ_k
        MatrixXd out = MatrixXd::Zero(c.nE, coef.cols());
        for (Eigen::Index k0 = 0; k0 < m.mu.size(); k0 += kBlock) {
            const Eigen::Index n = std::min(kBlock, m.mu.size() - k0);
            out += m.X1.middleCols(k0, n).cast<double>() * coef.middleRows(k0, n);
        }
        return out;
    }
    MatrixXd ce = coef, cc = coef;
    for (Eigen::Index k = 0; k < m.mu.size(); ++k) {
        const bool exact = m.kind[static_cast<std::size_t>(k)] == 0;
        ce.row(k) = exact ? MatrixXd(coef.row(k) / m.mu(k)) : MatrixXd::Zero(1, coef.cols());
        cc.row(k) = exact ? MatrixXd::Zero(1, coef.cols()) : MatrixXd(coef.row(k) / m.mu(k));
    }
    return oneFormFromParts(c.d0, c.d1, c.star1, c.star2, m.P * ce, m.X2 * cc);
}

MatrixXd projectTwoForm(const IntrinsicComplex& c, const Modes& m, const MatrixXd& sigma) {
    checkModes(c, m); if (sigma.rows() != c.nF) throw std::invalid_argument("projectTwoForm: the 2-form has one row an intrinsic face");
    MatrixXd out = 2.0 * (m.X2.transpose() * (c.star2.asDiagonal() * sigma));
    for (Eigen::Index k = 0; k < m.mu.size(); ++k) if (m.kind[static_cast<std::size_t>(k)] == 0) out.row(k).setZero();
    return out;
}

MatrixXd synthesizeTwoForm(const IntrinsicComplex& c, const Modes& m, const MatrixXd& coef) {
    checkModes(c, m); if (coef.rows() != m.mu.size()) throw std::invalid_argument("synthesizeTwoForm: one coefficient row a mode");
    (void)c;
    MatrixXd cc = coef;
    for (Eigen::Index k = 0; k < m.mu.size(); ++k) if (m.kind[static_cast<std::size_t>(k)] == 0) cc.row(k).setZero();
    return m.X2 * cc;
}

double hodgePotentialGain(const Modes& m, Eigen::Index k, int kind) {
    return shapes::kindIndicator(m.kind[static_cast<std::size_t>(k)], kind) * shapes::diracInverse(m.mu(k));
}

MatrixXd exactPotential(const Modes& m, const MatrixXd& coef) {
    if (coef.rows() != m.mu.size()) throw std::invalid_argument("exactPotential: one coefficient row a mode");
    MatrixXd ce = MatrixXd::Zero(coef.rows(), coef.cols());
    for (Eigen::Index k = 0; k < m.mu.size(); ++k) ce.row(k) = hodgePotentialGain(m, k, 0) * coef.row(k);
    return m.P * ce;
}

MatrixXd coexactStream(const IntrinsicComplex& c, const Modes& m, const MatrixXd& coef) {
    checkModes(c, m);
    if (coef.rows() != m.mu.size()) throw std::invalid_argument("coexactStream: one coefficient row a mode");
    MatrixXd cs = MatrixXd::Zero(coef.rows(), coef.cols());
    for (Eigen::Index k = 0; k < m.mu.size(); ++k) cs.row(k) = hodgePotentialGain(m, k, 2) * coef.row(k);
    return vertexDensity(c, m.X2 * cs);
}

MatrixXd streamFunctionAtVertices(int nV, const std::vector<std::int32_t>& faces, const VectorXd& star2, const MatrixXd& twoForm) {
    const Eigen::Index nF = static_cast<Eigen::Index>(faces.size() / 3);
    if (nV < 0 || faces.size() % 3 != 0 || star2.size() != nF || twoForm.rows() != nF)
        throw std::invalid_argument("streamFunctionAtVertices: faces [3 nF], star2 [nF] and the 2-form [nF x m] disagree in nF");
    MatrixXd out = MatrixXd::Zero(nV, twoForm.cols());
    std::vector<int> count(static_cast<std::size_t>(nV), 0);
    for (Eigen::Index f = 0; f < nF; ++f)
        for (int k = 0; k < 3; ++k) {
            const std::int32_t v = faces[static_cast<std::size_t>(3 * f + k)];
            if (v < 0 || v >= nV) throw std::invalid_argument("streamFunctionAtVertices: face " + std::to_string(f) + " names a vertex outside 0.." + std::to_string(nV - 1));
            out.row(v) += star2(f) * twoForm.row(f);
            ++count[static_cast<std::size_t>(v)];
        }
    for (int v = 0; v < nV; ++v) if (count[static_cast<std::size_t>(v)] > 0) out.row(v) /= static_cast<double>(count[static_cast<std::size_t>(v)]);
    return out;
}

Modes modesOf(const nxr::geometry::EigenResult& r, int nV, int nE, int nF) {
    const Eigen::Index K = r.eigenvalues.size();
    if (r.eigenvectors.rows() != static_cast<Eigen::Index>(nV) + nE + nF || r.eigenvectors.cols() != K || r.kind.size() != K)
        throw std::invalid_argument("modesOf: the result's rows are not nV + nE + nF, or it has no kind per mode (a Hodge–Dirac mode solve's result)");
    Modes m;
    m.P = r.eigenvectors.topRows(nV);
    m.X2 = r.eigenvectors.bottomRows(nF);
    m.mu = r.eigenvalues;
    m.kind.resize(static_cast<std::size_t>(K));
    for (Eigen::Index k = 0; k < K; ++k) {
        if (!(r.eigenvalues(k) > 0)) throw std::invalid_argument("modesOf: a mode with mu <= 0 (solve without both signs)");
        if (r.kind(k) != 0 && r.kind(k) != 2) throw std::invalid_argument("modesOf: a harmonic mode (only exact and coexact modes are read)");
        m.kind[static_cast<std::size_t>(k)] = r.kind(k);
    }
    return m;
}

PatternFields patternFields(const IntrinsicComplex& c, const Modes& m, const std::vector<std::pair<int, int>>& rows, const Eigen::VectorXcd& coef) {
  const Eigen::Index K = m.mu.size();
  if (static_cast<Eigen::Index>(rows.size()) != coef.size()) throw std::invalid_argument("patternFields: one coefficient a row");
  Eigen::VectorXcd cs = Eigen::VectorXcd::Zero(K), ca = Eigen::VectorXcd::Zero(K), cn = Eigen::VectorXcd::Zero(K);
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const int k = rows[i].first, part = rows[i].second;
    if (k < 0 || k >= K) throw std::invalid_argument("patternFields: a row's mode is outside the modes");
    const bool coexact = m.kind[static_cast<std::size_t>(k)] == 2;
    if (part == 2) {
      if (!coexact) throw std::invalid_argument("patternFields: a normal (2-form) row of an exact mode");
      cn(k) += coef(static_cast<Eigen::Index>(i));
    } else if (part == 1) {
      (coexact ? cs : ca)(k) += coef(static_cast<Eigen::Index>(i)) / m.mu(k);
    } else {
      throw std::invalid_argument("patternFields: a row's part is 1 (tangent) or 2 (normal)");
    }
  }
  PatternFields out;
  const Eigen::MatrixXcd P = m.P.cast<std::complex<double>>();
  out.S = P * cs;
  out.A = P * ca;
  Eigen::MatrixXd re(K, 2);
  re.col(0) = cn.real();
  re.col(1) = cn.imag();
  const Eigen::MatrixXd r = vertexDensity(c, synthesizeTwoForm(c, m, re));
  out.rho = r.col(0).cast<std::complex<double>>() + std::complex<double>(0, 1) * r.col(1).cast<std::complex<double>>();
  return out;
}

PhaseSplits splitPhases(const IntrinsicComplex& c, const Modes& m, const Eigen::MatrixXd& oneForms, const Eigen::SparseMatrix<double>& sharpWeights) {
  if (oneForms.rows() != c.nE) throw std::invalid_argument("splitPhases: the 1-forms have one row an intrinsic edge");
  if (sharpWeights.rows() != 3 * c.nV || sharpWeights.cols() != c.nE) throw std::invalid_argument("splitPhases: the sharp operator is [3V x nE] (sharpOperator)");
  PhaseSplits out;
  out.coefficients = projectOneForm(c, m, oneForms);
  MatrixXd exactCoefficients = out.coefficients, coexactCoefficients = out.coefficients;
  for (Eigen::Index k = 0; k < m.mu.size(); ++k) (m.kind[static_cast<std::size_t>(k)] == 0 ? coexactCoefficients : exactCoefficients).row(k).setZero();
  out.exact = synthesizeOneForm(c, m, exactCoefficients);
  out.coexact = synthesizeOneForm(c, m, coexactCoefficients);
  out.potential = exactPotential(m, exactCoefficients);
  out.stream = coexactStream(c, m, coexactCoefficients);
  out.propagation = -(sharpWeights * out.exact);
  return out;
}

PhaseSplit splitPhase(const IntrinsicComplex& c, const Modes& m, const Eigen::VectorXd& w) {
  if (w.size() != c.nE) throw std::invalid_argument("splitPhase: w has one value an intrinsic edge");
  const PhaseSplits batch = splitPhases(c, m, w, sharpOperator(c));
  PhaseSplit out;
  out.coef = batch.coefficients.col(0); out.exact = batch.exact.col(0); out.coexact = batch.coexact.col(0);
  out.potential = batch.potential.col(0); out.stream = batch.stream.col(0); out.propagation = batch.propagation;
  return out;
}

MatrixXd phaseCurrent(const IntrinsicComplex& c, const Eigen::MatrixXcd& z) {
  if (z.rows() != c.nV) throw std::invalid_argument("phaseCurrent: z has one row a vertex");
  MatrixXd J(c.nE, z.cols());
  for (int e = 0; e < c.nE; ++e) {
    const Eigen::Index a = c.edges[2 * static_cast<std::size_t>(e)], b = c.edges[2 * static_cast<std::size_t>(e) + 1];
    J.row(e) = (z.row(a).conjugate().cwiseProduct(z.row(b))).imag();
  }
  return J;
}

MatrixXd phaseGradient(const IntrinsicComplex& c, const Eigen::MatrixXcd& x) {
  if (x.rows() != c.nV) throw std::invalid_argument("phaseGradient: x has one row a vertex");
  MatrixXd w(c.nE, x.cols());
  for (int e = 0; e < c.nE; ++e)
    for (Eigen::Index k = 0; k < x.cols(); ++k)
      w(e, k) = std::arg(x(c.edges[2 * static_cast<std::size_t>(e) + 1], k) * std::conj(x(c.edges[2 * static_cast<std::size_t>(e)], k)));
  return w;
}

}  // namespace nxr::spectral
