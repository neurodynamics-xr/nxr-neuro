#include "nxr/geometry/curvature.h"
#include "nxr/exterior_calculus/surface_calculus.h"
#include "nxr/pipelines/eigen.h"
#include "nxr/spectral_geometry/intrinsic_forms.h"
#include "nxr/io/subject_reads.h"
#include "nxr/pipelines/cache.h"
#include "nxr/pipelines/run_shipped.h"

#include <algorithm>
#include <cmath>
#include <array>
#include <chrono>
#include <cstring>
#include <numeric>

#include "nxr/geometry/intrinsic_surface.h"
#include "nxr/geometry/mesh.h"
#include "nxr/geometry/frames.h"
#include "nxr/geometry/geodesics.h"
#include "nxr/geometry/direction_fields.h"
#include "nxr/exterior_calculus/trivial_connection.h"
#include "nxr/geometry/transport.h"
#include "nxr/geometry/parametrization.h"
#include "nxr/exterior_calculus/factorization.h"
#include "nxr/exterior_calculus/dec.h"
#include "nxr/spectral_geometry/dirac.h"
#include "nxr/exterior_calculus/laplacians.h"
#include "nxr/spectral_geometry/eigen.h"
#include "nxr/exterior_calculus/hodge_split.h"
#include "nxr/exterior_calculus/assembled.h"
#include "nxr/spectral_geometry/fields.h"

#ifndef NXR_COMPUTE_VERSION
#define NXR_COMPUTE_VERSION "unknown"
#endif
#ifndef NXR_IO_VERSION
#define NXR_IO_VERSION "0.0.0"
#endif

namespace nxr::pipelines {

using namespace nxr::io;
namespace fs = std::filesystem;

namespace {

}  // namespace

IntrinsicTriangulation intrinsic_triangulation(const std::vector<double>& vertices, const std::vector<std::int32_t>& faces, double mollify, double flip_eps) {
  const int nV = static_cast<int>(vertices.size() / 3), nF = static_cast<int>(faces.size() / 3);
  // THE one Delaunay construction, exactly as the solve builds it (solve_hodge_dirac below): the same arrays, the same assembly, so the solve on this triangulation is the solve's own
  nxr::geometry::DelaunayOptions dopt;
  dopt.mollify = mollify; dopt.flipEps = flip_eps;
  const nxr::geometry::SurfaceArrays surface = nxr::geometry::surfaceArrays(vertices.data(), nV, faces.data(), nF, nxr::geometry::intrinsicOptions(true, dopt));
  const nxr::geometry::hodgedirac::HodgeDirac hd = nxr::geometry::hodgedirac::assemble(surface, 0.0, mollify, flip_eps);
  const auto& cx = hd.complex;
  IntrinsicTriangulation t;
  t.n_vertices = nV;
  t.edges = cx.edges; t.faces = cx.faces; t.face_edges = cx.faceEdges; t.lengths = cx.length;
  t.angle = cx.angle; t.angle_sum = cx.angleSum; t.reference = cx.reference;
  t.mollify = mollify; t.flip_eps = flip_eps;
  t.mollify_epsilon = hd.record.epsilon; t.flips = hd.record.flips;
  t.gauge = Json{{"gauge", hd.record.gauge}, {"gauge_record", Json{{"mollify", hd.record.mollify}, {"epsilon", hd.record.epsilon}, {"flipEps", hd.record.flipEps}, {"mass", hd.record.mass},
                                                                   {"boundary_vertices", hd.record.boundaryVertices}, {"fingerprint", hd.record.fingerprint}}}};
  return t;
}

const std::vector<IntrinsicQuantity>& intrinsic_quantities() {
  static const std::vector<IntrinsicQuantity> q = {{"length", "edge length", "1", true, nullptr}, {"angle_tail", "signpost angle", "1", false, "rad"}, {"angle_tip", "signpost angle", "1", false, "rad"},
                                                   {"angle_sum", "cone angle", "0", false, "rad"}, {"reference", "reference neighbour", "0", false, nullptr}};
  return q;
}
const IntrinsicQuantity* intrinsic_quantity(const std::string& output) {
  for (const auto& x : intrinsic_quantities()) if (output == x.output) return &x;
  return nullptr;
}

HodgeDirac solve_hodge_dirac(const std::vector<double>& vertices, const std::vector<std::int32_t>& faces, int modes, const SolveMethod& method) {
  const auto t0 = std::chrono::steady_clock::now();
  const int nV = static_cast<int>(vertices.size() / 3), nF = static_cast<int>(faces.size() / 3);
  // the Hodge–Dirac's triangulation: THE one Delaunay construction (mollify, the mixed-Voronoi mass of the mollified input recorded, flip to Delaunay) —
  // exactly as nxr and the Studio prepare a surface; `mollify` and `flip_eps` are the named options
  nxr::geometry::DelaunayOptions dopt;
  dopt.mollify = method.mollify; dopt.flipEps = method.flip_eps;
  const nxr::geometry::SurfaceArrays surface = nxr::geometry::surfaceArrays(vertices.data(), nV, faces.data(), nF, nxr::geometry::intrinsicOptions(true, dopt));
  const nxr::geometry::hodgedirac::HodgeDirac hd =
      nxr::geometry::hodgedirac::assemble(surface, method.star1_floor.value_or(0.0), method.mollify, method.flip_eps);
  nxr::geometry::hodgedirac::requireComplete(hd);   // a closed genus-0 surface or a disc, and no unaccepted negative weights: the split is complete
  // THE STORED ORIENTATION MUST BE THE PENCIL'S, checked BEFORE the solve (a cortex's solve takes half an hour): d0 (-1 at the edge's tail, +1 at its tip)
  // and d1 (each face's signed edges). An intrinsic triangulation may hold an edge from a vertex to itself (a loop, after Delaunay flips): its d0 row is zero
  // (the -1 and the +1 fall in one column), which is right for it; any other edge must carry exactly -1 and +1. A failure names the edge, its ends and its row.
  {
    const auto& cx0 = hd.complex;
    if (cx0.edges.size() != 2 * static_cast<std::size_t>(hd.nE) || cx0.faceEdges.size() != 3 * static_cast<std::size_t>(nF)) throw nxr::io::Error(nxr::io::code::invalid_argument, "solve_hodge_dirac: the operator mesh and the pencil disagree in size");
    const Eigen::SparseMatrix<double, Eigen::RowMajor> D0(hd.d0), D1(hd.d1);
    for (int e = 0; e < hd.nE; ++e) {
      const int a = cx0.edges[2 * static_cast<std::size_t>(e)], b = cx0.edges[2 * static_cast<std::size_t>(e) + 1];
      double tail = 0, tip = 0, other = 0;
      std::string row;
      for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(D0, e); it; ++it) {
        row += (row.empty() ? "" : ", ") + std::to_string(it.col()) + ": " + std::to_string(it.value());
        if (it.col() == a) tail += it.value();
        if (it.col() == b && b != a) tip += it.value();
        if (it.col() != a && it.col() != b) other += std::abs(it.value());
      }
      const bool ok = a == b ? (tail == 0.0 && other == 0.0) : (tail == -1.0 && tip == 1.0 && other == 0.0);
      if (!ok) throw nxr::io::Error(nxr::io::code::invalid_argument, "solve_hodge_dirac: d0's orientation is not the operator mesh's at edge " + std::to_string(e) + " (" +
                                    std::to_string(a) + " -> " + std::to_string(b) + "; its d0 row {" + row + "})");
    }
    for (int f = 0; f < nF; ++f) {
      double sum = 0;
      for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(D1, f); it; ++it) {
        double want = 0;
        for (int k = 0; k < 3; ++k) { const int se = cx0.faceEdges[3 * static_cast<std::size_t>(f) + static_cast<std::size_t>(k)]; if (std::abs(se) - 1 == it.col()) want += se > 0 ? 1.0 : -1.0; }
        sum += std::abs(it.value() - want);
      }
      if (sum > 0) throw nxr::io::Error(nxr::io::code::invalid_argument, "solve_hodge_dirac: d1's signs are not the operator mesh's at face " + std::to_string(f));
    }
  }
  const int nE = hd.nE;
  const std::int64_t clamped = hd.star1Clamped;

  // *1 = the cotan weights (nxr: none floored; Rheome: floor 1e-6; here the option `star1_floor`, unset = none), and its inverse
  const Eigen::VectorXd& s1 = hd.star1;
  const Eigen::VectorXd s1_inv = s1.cwiseInverse();

  // the exact ladder: (d0^T *1 d0, *0 = the input's mixed Voronoi mass)
  Eigen::SparseMatrix<double> M0(nV, nV);
  for (int i = 0; i < nV; ++i) M0.insert(i, i) = hd.star0(i);
  M0.makeCompressed();
  const Eigen::SparseMatrix<double> L0 = hd.d0.transpose() * s1.asDiagonal() * hd.d0;
  // the coexact ladder: (*2 d1 *1^-1 d1^T *2, *2)
  Eigen::SparseMatrix<double> star2(nF, nF);
  for (int f = 0; f < nF; ++f) star2.insert(f, f) = hd.star2(f);
  star2.makeCompressed();
  const Eigen::SparseMatrix<double> B2 = star2 * hd.d1;
  const Eigen::SparseMatrix<double> S2 = B2 * s1_inv.asDiagonal() * B2.transpose();

  // both ladders, the constants out, ONE lambda cut, merged by mu: nxr-compute's hodgeDiracLaddersEigensolve (the reference rule)
  const nxr::geometry::HodgeLadders lad = nxr::geometry::hodgeDiracLaddersEigensolve(L0, M0, S2, star2, modes, method.solve);
  const Eigen::MatrixXd& psi = lad.exact.eigenvectors;
  const Eigen::MatrixXd& chi = lad.coexact.eigenvectors;

  const double r2 = std::sqrt(2.0);                                  // divided by, as nxr does (not multiplied by 1/sqrt 2)
  const std::size_t K = lad.modes.size(), V = static_cast<std::size_t>(nV);
  HodgeDirac out;
  out.n_vertices = nV;
  out.gauge = Json{{"gauge", hd.record.gauge}, {"gauge_record", Json{{"mollify", hd.record.mollify}, {"epsilon", hd.record.epsilon}, {"flipEps", hd.record.flipEps}, {"mass", hd.record.mass},
                                                                      {"boundary_vertices", hd.record.boundaryVertices}, {"fingerprint", hd.record.fingerprint}}}};
  out.mu.resize(K);
  out.kind.resize(K);
  out.eigenvectors.assign(V * K, 0.0);
  out.top = lad.top;
  out.dense = lad.dense;
  out.star1_clamped = clamped;
  out.mollify_epsilon = hd.record.epsilon;
  out.flips = hd.record.flips;
  for (std::size_t j = 0; j < K; ++j) {
    const nxr::geometry::HodgeLadders::Mode& md = lad.modes[j];
    out.mu[j] = md.mu;
    out.kind[j] = static_cast<std::uint8_t>(md.kind);
    if (md.kind == 0) {
      ++out.n_exact;
      for (std::size_t v = 0; v < V; ++v) out.eigenvectors[v * K + j] = psi(static_cast<Eigen::Index>(v), md.col) / r2;
    } else {
      ++out.n_coexact;   // its 0-form part is 0 (a coexact mode is a 1-form and a 2-form): its vertex rows stay 0; the stream function is derived from the 2-form part when drawn
    }
  }
  // THE FULL FORMS: the intrinsic complex (the operator mesh the pencil was built on) and each coexact mode's 2-form χ/√2
  {
    const auto& cx = hd.complex;   // the intrinsic complex of geometry-central's triangulation, in the stored layout
    if (static_cast<int>(cx.faces.size()) != 3 * nF || static_cast<int>(cx.length.size()) != nE) throw nxr::io::Error(nxr::io::code::invalid_argument, "solve_hodge_dirac: the operator mesh and the pencil disagree in size");
    out.edges = cx.edges;
    out.lengths = cx.length;
    out.faces = cx.faces;
    out.face_edges = cx.faceEdges;
    out.star0.assign(hd.star0.data(), hd.star0.data() + hd.star0.size());
    out.star1.assign(hd.star1.data(), hd.star1.data() + hd.star1.size());
    out.star2.assign(hd.star2.data(), hd.star2.data() + hd.star2.size());
    out.angle = cx.angle; out.angle_sum = cx.angleSum; out.reference = cx.reference;
    const std::size_t F_ = static_cast<std::size_t>(nF);
    out.forms2.assign(F_ * K, 0.0);
    for (std::size_t j = 0; j < K; ++j) {
      const nxr::geometry::HodgeLadders::Mode& md = lad.modes[j];
      if (md.kind != 2) continue;
      for (std::size_t f = 0; f < F_; ++f) out.forms2[f * K + j] = chi(static_cast<Eigen::Index>(f), md.col) / r2;
    }
    // each mode's 1-form part, one column at a time (no [nE x K] double temporary): the 0-form part of an exact mode, the 2-form part of a coexact one, over mu
    out.forms1.assign(static_cast<std::size_t>(nE) * K, 0.0);
    for (std::size_t j = 0; j < K; ++j) {
      const nxr::geometry::HodgeLadders::Mode& md = lad.modes[j];
      Eigen::MatrixXd zero = Eigen::MatrixXd::Zero(nV, 1), two = Eigen::MatrixXd::Zero(nF, 1);
      if (md.kind == 0) zero.col(0) = psi.col(md.col) / (r2 * md.mu); else two.col(0) = chi.col(md.col) / (r2 * md.mu);
      const Eigen::MatrixXd part = nxr::spectral::oneFormFromParts(hd.d0, hd.d1, hd.star1, hd.star2, zero, two);
      for (int e = 0; e < nE; ++e) out.forms1[static_cast<std::size_t>(e) * K + j] = part(e, 0);
    }
  }
  out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return out;
}

}  // namespace nxr::pipelines
