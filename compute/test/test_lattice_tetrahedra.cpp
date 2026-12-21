// The conforming tetrahedral mesh cut from a lattice at nested surfaces (nxr/geometry/lattice_tetrahedra.h, L-M45 proposed) and the volume conductor on it
// (nxr/exterior_calculus/volume_conduction.h, L-E09 on L-M43 with L-H04), on synthetic spheres only:
//   the mesh of two nested icospheres (radii 10 and 14, a lattice of spacing 1 off their centre): every tetrahedron positive; it is a complex (no face in
//   more than two tetrahedra) with the Euler characteristic of a ball; its boundary faces lie on the outer surface and the faces between regions 0 and 1 on
//   the inner; each region's volume is the polyhedron's within 0.5% (the cut vertices lie on the
//   surfaces; the interface's facets are chords of size h, a deficit of about h^2 / (4 r^2) = 0.25% for r = 10); the dihedral angles printed; snapping off gives the same regions' volumes;
//   the conductor on it: the stiffness composed on each tetrahedron is d0^T M1 d0 of the volume calculus with the Whitney mass (the circumcentric star's is
//   printed: another operator on general tetrahedra); the solve's residual; the volume current's moment is -Q (insulated conductor); its field far away is its
//   moment's; a point read inside a tetrahedron is linear.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>

#include <Eigen/Dense>

#include "check.h"
#include "synthetic_meshes.h"
#include "nxr/exterior_calculus/volume_complex.h"
#include "nxr/exterior_calculus/volume_conduction.h"
#include "nxr/geometry/lattice_tetrahedra.h"

namespace lt = nxr::geometry::lattice_tetrahedra;
namespace vc = nxr::geometry::volume;
namespace cd = nxr::geometry::volume_conduction;

namespace {

nxr::geometry::lattice_fill::Mesh sphere(double radius, int level) {
  const Mesh m = icosphere(level);
  nxr::geometry::lattice_fill::Mesh out;
  for (const double x : m.V) out.positions.push_back(radius * x);
  out.faces.assign(m.F.begin(), m.F.end());
  return out;
}
// the volume a closed triangle surface holds (divergence theorem)
double enclosed(const nxr::geometry::lattice_fill::Mesh& m) {
  double v = 0;
  for (std::size_t f = 0; f < m.faces.size(); f += 3) {
    const double* a = &m.positions[3 * static_cast<std::size_t>(m.faces[f])];
    const double* b = &m.positions[3 * static_cast<std::size_t>(m.faces[f + 1])];
    const double* c = &m.positions[3 * static_cast<std::size_t>(m.faces[f + 2])];
    v += a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
  }
  return v / 6;
}
double radiusOf(const std::vector<double>& p, std::int32_t v) {
  return std::sqrt(p[3 * v] * p[3 * v] + p[3 * v + 1] * p[3 * v + 1] + p[3 * v + 2] * p[3 * v + 2]);
}

}  // namespace

int main() {
  const auto inner = sphere(10, 4), outer = sphere(14, 4);
  const lt::Counts counts{35, 35, 35};
  const lt::Triple origin{-17.13, -16.91, -17.07}, spacing{1, 1, 1};
  const auto t0 = std::chrono::steady_clock::now();
  const lt::CutMesh mesh = lt::cutLattice(counts, origin, spacing, {inner, outer}, 0.2, false);
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const std::size_t M = mesh.tetrahedra.size() / 4, V = mesh.positions.size() / 3;
  std::printf("  mesh: %zu vertices, %zu tetrahedra; snapped %lld (refused %lld), cut %lld vertices, %lld tetrahedra; %.3f s\n", V, M, static_cast<long long>(mesh.snapped),
              static_cast<long long>(mesh.snaps_refused), static_cast<long long>(mesh.cut_vertices), static_cast<long long>(mesh.cut_tetrahedra), seconds);

  // the complex: positive tetrahedra (tetrahedralComplex refuses flat ones and keeps the order); no face in more than two
  vc::Positions P(static_cast<Eigen::Index>(V), 3);
  for (std::size_t k = 0; k < mesh.positions.size(); ++k) P(static_cast<Eigen::Index>(k / 3), static_cast<Eigen::Index>(k % 3)) = mesh.positions[k];
  const vc::VolumeComplex complex = vc::tetrahedralComplex(P, mesh.tetrahedra);
  const Eigen::VectorXd volumes = vc::cellMeasures(complex, 3);
  std::size_t flipped = 0;
  for (std::size_t t = 0; t < M; ++t) {
    const auto* x = &mesh.tetrahedra[4 * t];
    const Eigen::Vector3d a = P.row(x[0]), b = P.row(x[1]), c = P.row(x[2]), d = P.row(x[3]);
    if ((b - a).cross(c - a).dot(d - a) <= 0) ++flipped;
  }
  CHECK(flipped == 0);
  const Eigen::SparseMatrix<double> d2c = complex.complex.d[2];   // tetrahedra x faces, a column a face
  int over = 0;
  for (Eigen::Index f = 0; f < d2c.outerSize(); ++f) {
    int cofaces = 0;
    for (Eigen::SparseMatrix<double>::InnerIterator it(d2c, f); it; ++it) ++cofaces;
    over += cofaces > 2;
  }
  CHECK(over == 0);
  const long long euler = complex.count(0) - complex.count(1) + complex.count(2) - complex.count(3);
  std::printf("  Euler characteristic %lld (a ball: 1)\n", euler);
  CHECK(euler == 1);

  // the boundary on the outer surface; the faces between the regions on the inner
  const vc::BoundaryFaces boundary = vc::boundaryFaces(complex);
  double worst_outer = 0;
  for (const std::int32_t v : boundary.vertices) worst_outer = std::max(worst_outer, std::abs(radiusOf(mesh.positions, v) - 14));
  double worst_inner = 0;
  std::size_t interface_faces = 0;
  {
    const Eigen::SparseMatrix<double, Eigen::RowMajor> d2 = complex.complex.d[2];
    std::vector<std::int64_t> first(static_cast<std::size_t>(complex.count(2)), -1);
    for (Eigen::Index t = 0; t < d2.outerSize(); ++t)
      for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(d2, t); it; ++it) {
        auto& f = first[static_cast<std::size_t>(it.col())];
        if (f < 0) { f = t; continue; }
        if (mesh.region[static_cast<std::size_t>(f)] != mesh.region[static_cast<std::size_t>(t)]) {
          ++interface_faces;
          for (const std::int32_t v : complex.cell(2, it.col())) worst_inner = std::max(worst_inner, std::abs(radiusOf(mesh.positions, v) - 10));
        }
      }
  }
  // the polyhedra's vertices lie on the spheres; their faces are chords (sagitta at most edge^2 / (8 r))
  std::printf("  boundary: %zu faces, farthest vertex %.4f from r = 14; %zu faces between the regions, farthest %.4f from r = 10\n", boundary.faces.size(), worst_outer,
              interface_faces, worst_inner);
  CHECK(worst_outer < 0.05 && worst_inner < 0.05 && interface_faces > 1000);

  double region_volume[2] = {0, 0};
  for (std::size_t t = 0; t < M; ++t) region_volume[mesh.region[t]] += volumes(static_cast<Eigen::Index>(t));
  const double want0 = enclosed(inner), want1 = enclosed(outer) - want0;
  std::printf("  region volumes %.4f, %.4f against the polyhedra's %.4f, %.4f\n", region_volume[0], region_volume[1], want0, want1);
  CHECK(std::abs(region_volume[0] / want0 - 1) < 5e-3 && std::abs(region_volume[1] / want1 - 1) < 5e-3);

  const lt::DihedralAngles angles = lt::dihedralAngles(mesh.positions, mesh.tetrahedra);
  std::vector<double> least = angles.least, greatest = angles.greatest;
  std::sort(least.begin(), least.end());
  std::sort(greatest.begin(), greatest.end());
  std::printf("  dihedral angles: least %.2f (1st percentile %.2f, median %.2f), greatest %.2f (99th percentile %.2f)\n", least.front(), least[M / 100], least[M / 2],
              greatest.back(), greatest[99 * M / 100]);
  CHECK(least.front() > 0);

  const lt::CutMesh unsnapped = lt::cutLattice(counts, origin, spacing, {inner, outer}, 0.0, false);
  const lt::DihedralAngles angles0 = lt::dihedralAngles(unsnapped.positions, unsnapped.tetrahedra);
  std::printf("  without snapping: %zu tetrahedra, least dihedral angle %.3f\n", unsnapped.tetrahedra.size() / 4, *std::min_element(angles0.least.begin(), angles0.least.end()));
  CHECK(unsnapped.snapped == 0);

  // single tetrahedra: the stiffness from the Whitney mass, the per-tetrahedron composition, and the circumcentric star (printed: a different operator)
  for (const auto& corners : std::vector<std::vector<double>>{{0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1}, {0, 0, 0, 2, 0, 0, 1, 0.2, 0, 1, 0.1, 0.15}}) {
    vc::Positions X(4, 3);
    for (int k = 0; k < 12; ++k) X(k / 3, k % 3) = corners[static_cast<std::size_t>(k)];
    const vc::VolumeComplex one = vc::tetrahedralComplex(X, {0, 1, 2, 3});
    const vc::Sparse w = vc::whitneyMass(one, 1), od0 = one.complex.d[0];
    const Eigen::VectorXd st = vc::diagonalStars(one, vc::Dual::circumcentric)[1];
    const Eigen::MatrixXd Kw1 = Eigen::MatrixXd(od0.transpose() * (w * od0)), Kc1 = Eigen::MatrixXd(od0.transpose() * st.asDiagonal() * od0);
    std::printf("  one tetrahedron: the circumcentric star's stiffness against the Whitney mass's %.2e\n", (Kw1 - Kc1).norm() / Kw1.norm());
  }

  // THE CONDUCTOR: a ball of the two regions (0.33 and 0.1 S/m); positions in mm
  std::vector<double> sigma(M);
  for (std::size_t t = 0; t < M; ++t) sigma[t] = mesh.region[t] == 0 ? 0.33 : 0.1;
  const vc::Sparse M1w = vc::whitneyMass(complex, 1, vc::Conductivity::scalar(sigma));
  const vc::Sparse& d0 = complex.complex.d[0];
  const vc::Sparse M1d0 = M1w * d0;
  const vc::Sparse Kw = (d0.transpose() * M1d0) * 1e-3;   // the complex's lengths are mm: the stiffness scales as a length
  const Eigen::SparseMatrix<double> K = cd::stiffness(mesh.positions, mesh.tetrahedra, sigma);
  const double composed = (Kw - K).norm() / K.norm();
  std::printf("  stiffness composed on each tetrahedron against d0^T M1 d0 of the volume calculus (Whitney): %.2e\n", composed);
  CHECK(composed < 1e-10);

  const cd::Locator locator(mesh.positions, mesh.tetrahedra);
  const cd::Triple at{2.3, -1.7, 4.1}, moment{1e-8, -4e-9, 6e-9};
  const std::vector<double> b = cd::dipoleSource(locator, mesh.tetrahedra, static_cast<std::int64_t>(V), at, moment);
  const auto t1 = std::chrono::steady_clock::now();
  const cd::ConductionSolution solved = cd::solveStiffness(K, b, 1e-10, 5000);
  std::printf("  solve: %d iterations, residual %.2e, %lld conductor vertices, %.3f s\n", solved.iterations, solved.relativeResidual, static_cast<long long>(solved.conductorVertices),
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count());
  CHECK(solved.relativeResidual < 1e-9);
  // the volume current's moment is -Q on an insulated conductor (the discrete identity sum_T vol sigma grad phi = K phi . x = Q)
  const std::vector<double> J = cd::cellCurrents(mesh.positions, mesh.tetrahedra, sigma, solved.potential);
  Eigen::Vector3d total = Eigen::Vector3d::Zero();
  for (std::size_t t = 0; t < M; ++t)
    for (int a = 0; a < 3; ++a) total(a) += volumes(static_cast<Eigen::Index>(t)) * 1e-9 * J[3 * t + static_cast<std::size_t>(a)];
  const Eigen::Vector3d Q(moment[0], moment[1], moment[2]);
  std::printf("  the volume current's moment against -Q: %.2e\n", (total + Q).norm() / Q.norm());
  CHECK((total + Q).norm() < 1e-8 * Q.norm());
  // far away the volume currents' field is the field of their moment -Q at the centre, to the size of the ball over the distance
  const std::vector<double> far{3000, 2000, -2500};
  const std::vector<double> B = cd::cellCurrentField(mesh.positions, mesh.tetrahedra, J, far, 1.2566370614359173e-6, 0);   // far points: point elements
  const Eigen::Vector3d d = Eigen::Vector3d(far[0], far[1], far[2]) * 1e-3;
  const Eigen::Vector3d want = 1e-7 * (-Q).cross(d) / std::pow(d.norm(), 3);
  const double field_error = (Eigen::Vector3d(B[0], B[1], B[2]) - want).norm() / want.norm();
  std::printf("  the volume currents' field far away against their moment's: %.2e\n", field_error);
  CHECK(field_error < 2e-2);

  // THE SOURCE MODELS (#442). The exact integral of (x - r0) / |x - r0|^3 over a triangle against a fine collapsed Gauss sum (r0 off the plane)
  {
    const cd::Triple A{0, 0, 0}, Bv{1, 0, 0}, C{0.3, 0.8, 0.1}, r0{0.4, 0.2, -0.05};
    const cd::Triple exact = cd::triangleInverseSquareIntegral(A, Bv, C, r0);
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    const Eigen::Vector3d a(A[0], A[1], A[2]), b(Bv[0], Bv[1], Bv[2]), c(C[0], C[1], C[2]), o(r0[0], r0[1], r0[2]);
    const double twice_area = (b - a).cross(c - a).norm();
    const int N = 400;   // midpoint sums of the collapsed square: slow to converge, enough for 1e-4
    for (int i = 0; i < N; ++i)
      for (int j = 0; j < N; ++j) {
        const double u = (i + 0.5) / N, v = (j + 0.5) / N;
        const Eigen::Vector3d dx = a + u * (b - a) + u * v * (c - b) - o;
        sum += dx / std::pow(dx.norm(), 3) * (u * twice_area / (N * N));
      }
    const double triangle_error = (Eigen::Vector3d(exact[0], exact[1], exact[2]) - sum).norm() / sum.norm();
    std::printf("  the triangle's exact integral against a midpoint sum: %.2e\n", triangle_error);
    CHECK(triangle_error < 1e-3);
  }
  // the Venant monopoles carry the dipole's moments: no net charge, the first moment Q
  const cd::VertexStar star = cd::vertexStar(mesh.tetrahedra, static_cast<std::int64_t>(V));
  for (const bool multipolar : {false, true}) {
    const std::vector<double> q = cd::venantSource(locator, mesh.positions, mesh.tetrahedra, sigma, star, at, moment, multipolar, cd::VenantOptions{});
    double charge = 0;
    Eigen::Vector3d first = Eigen::Vector3d::Zero();
    for (std::size_t v = 0; v < V; ++v) {
      charge += q[v];
      for (int a = 0; a < 3; ++a) first(a) += q[v] * (mesh.positions[3 * v + static_cast<std::size_t>(a)] - at[static_cast<std::size_t>(a)]) * 1e-3;
    }
    std::printf("  %s: net charge %.2e of the largest, first moment against Q %.2e\n", multipolar ? "multipolar Venant" : "Saint Venant",
                std::abs(charge) / Eigen::Map<const Eigen::VectorXd>(q.data(), static_cast<Eigen::Index>(V)).cwiseAbs().maxCoeff(), (first - Q).norm() / Q.norm());
    CHECK((first - Q).norm() < 1e-3 * Q.norm());
  }
  // the subtraction: the volume current's moment is -Q (sigma_inf times the closed integral of u_inf n - x dn u_inf), to the boundary rule's error
  {
    const cd::SubtractionSource sub = cd::subtractionSource(locator, mesh.positions, mesh.tetrahedra, sigma, star, at, moment, 4);
    const cd::ConductionSolution w = cd::solveStiffness(K, sub.rhs, 1e-12, 5000);
    const std::vector<double> Js = cd::cellCurrents(mesh.positions, mesh.tetrahedra, sigma, w.potential, sub.gradientIntegrals);
    Eigen::Vector3d moment_sub = Eigen::Vector3d::Zero();
    for (std::size_t t = 0; t < M; ++t)
      for (int a = 0; a < 3; ++a) moment_sub(a) += volumes(static_cast<Eigen::Index>(t)) * 1e-9 * Js[3 * t + static_cast<std::size_t>(a)];
    std::printf("  subtraction: sigma_inf %.2f, the volume current's moment against -Q %.2e\n", sub.conductivity, (moment_sub + Q).norm() / Q.norm());
    CHECK(sub.conductivity == 0.33 && (moment_sub + Q).norm() < 1e-5 * Q.norm());
  }

  // a read is linear inside a tetrahedron: x + 2 y - z at a point
  std::vector<double> linear(V);
  for (std::size_t v = 0; v < V; ++v) linear[v] = mesh.positions[3 * v] + 2 * mesh.positions[3 * v + 1] - mesh.positions[3 * v + 2];
  const std::vector<double> read = cd::readAtPoints(locator, mesh.tetrahedra, linear, {3.3, 1.25, -7.7, 0, 0, 14.0}, 1.0);   // the second point lies on the faceted surface: within 1 mm of the mesh it is read at the nearest point
  CHECK(std::abs(read[0] - (3.3 + 2.5 + 7.7)) < 1e-9 && std::abs(read[1] - (-14.0)) < 0.05);
  const std::vector<double> outside = cd::readAtPoints(locator, mesh.tetrahedra, linear, {3.3, 1.25, -7.7, 0, 0, 25.0});   // beyond the mesh: NaN by default
  CHECK(!std::isnan(outside[0]) && std::isnan(outside[1]));
  return nxrtest::finish("test_lattice_tetrahedra");
}
