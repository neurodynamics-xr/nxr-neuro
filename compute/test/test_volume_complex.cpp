// Volume cell complexes and their exterior calculus (nxr/exterior_calculus/volume_complex.h; L-M43, L-M44, L-D13, L-H04, L-E16), on synthetic complexes only:
//   d d = 0 at every rank; each 3-cell's derivative points its faces outward (its orientation) and each face's runs round its cycle;
//   Betti numbers from the boundary maps (L-ME19) of a cube, a shell and a solid torus cut from a lattice of Kuhn tetrahedra, equal to the voxel set's; Euler characteristic;
//   a prism layer between two spheres (a shell) and the union of a tetrahedral block with a prism layer round it (a ball);
//   stars positive on the barycentric dual and non-negative on the circumcentric dual of Kuhn tetrahedra (right angles), positive on the layers;
//   the Neumann Laplacian of the unit cube: its lowest eigenvalues pi^2 (three), 2 pi^2 (three), converging at second order by the circumcentric stars and the
//   Whitney masses (the barycentric diagonal star is printed: it is not consistent on Kuhn tetrahedra);
//   the kernel of the 1- and 2-form Laplacians has the dimension of b1, b2 (solid torus, shell);
//   a flat prism layer's stars equal the product's (surface x path, L-H03), both duals;
//   the Whitney masses integrate exactly: 1^T M0 1 = volume, (d0 x)^T M1 (d0 x) = volume, with a scalar and a tensor conductivity, on tetrahedra and twisted prisms.
#include <cmath>
#include <cstdio>
#include <random>

#include <Eigen/Dense>

#include "check.h"
#include "synthetic_meshes.h"
#include "nxr/exterior_calculus/product_complex.h"
#include "nxr/exterior_calculus/volume_complex.h"
#include "nxr/geometry/cell_domains.h"
#include "nxr/geometry/homology.h"

namespace vc = nxr::geometry::volume;
namespace pr = nxr::geometry::product;
namespace hm = nxr::geometry::homology;
using Sparse = vc::Sparse;

namespace {

// the lattice of (N + 1)^3 points on the unit cube, each kept cube (mask, x fastest... here: index (i N + j) N + k, k fastest) cut into its six Kuhn tetrahedra
vc::VolumeComplex kuhn(int N, const std::vector<std::uint8_t>& mask) {
  const int M = N + 1;
  vc::Positions P(M * M * M, 3);
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < M; ++j)
      for (int k = 0; k < M; ++k) P.row((i * M + j) * M + k) << double(i) / N, double(j) / N, double(k) / N;
  std::vector<std::int32_t> tets;
  const int perms[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j)
      for (int k = 0; k < N; ++k) {
        if (!mask[static_cast<std::size_t>((i * N + j) * N + k)]) continue;
        for (const auto& pm : perms) {
          int c[3] = {i, j, k};
          tets.push_back((c[0] * M + c[1]) * M + c[2]);
          for (int s = 0; s < 3; ++s) {
            ++c[pm[s]];
            tets.push_back((c[0] * M + c[1]) * M + c[2]);
          }
        }
      }
  // drop the vertices in no tetrahedron (renumber)
  std::vector<std::int32_t> renumber(static_cast<std::size_t>(P.rows()), -1);
  std::int32_t n = 0;
  for (auto& v : tets) {
    if (renumber[static_cast<std::size_t>(v)] < 0) renumber[static_cast<std::size_t>(v)] = n++;
    v = renumber[static_cast<std::size_t>(v)];
  }
  vc::Positions Q(n, 3);
  for (std::size_t v = 0; v < renumber.size(); ++v)
    if (renumber[v] >= 0) Q.row(renumber[v]) = P.row(static_cast<Eigen::Index>(v));
  return vc::tetrahedralComplex(Q, tets);
}

template <class F>
std::vector<std::uint8_t> maskOf(int N, F inside) {
  std::vector<std::uint8_t> m(static_cast<std::size_t>(N * N * N));
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j)
      for (int k = 0; k < N; ++k) m[static_cast<std::size_t>((i * N + j) * N + k)] = inside((i + 0.5) / N, (j + 0.5) / N, (k + 0.5) / N) ? 1 : 0;
  return m;
}

Eigen::Vector3d at(const vc::Positions& P, std::int32_t i) { return P.row(i).transpose(); }
hm::Betti padded(hm::Betti b, std::size_t n) { b.resize(n, 0); return b; }

// every check of the complex's combinatorics and orientation
void checkComplex(const char* what, const vc::VolumeComplex& c, const hm::Betti& expected) {
  std::printf("%s: counts", what);
  for (auto n : c.complex.counts) std::printf(" %lld", static_cast<long long>(n));
  CHECK(pr::derivativeSquared(c.complex) == 0.0);
  const hm::Betti betti = pr::bettiOf(c.complex);
  std::printf("; betti");
  for (auto b : betti) std::printf(" %lld", static_cast<long long>(b));
  std::printf("\n");
  CHECK(betti == expected);
  std::int64_t chi = 0;
  for (int k = 0; k <= c.rank(); ++k) chi += (k % 2 ? -1 : 1) * c.count(k);
  CHECK(chi == hm::eulerCharacteristicOf(betti));
  // d0: tail -1, tip +1
  const Sparse& d0 = c.complex.d[0];
  Eigen::SparseMatrix<double, Eigen::RowMajor> r0(d0), r1(c.complex.d[1]), r2(c.complex.d[2]);
  bool edges = true, faces = true, cells = true;
  for (std::int64_t e = 0; e < c.count(1); ++e) {
    const auto v = c.cell(1, e);
    edges = edges && r0.coeff(e, v[0]) == -1 && r0.coeff(e, v[1]) == 1;
  }
  // d1: each edge of a face's cycle, +1 when the cycle runs from its tail to its tip
  for (std::int64_t f = 0; f < c.count(2); ++f) {
    const auto v = c.cell(2, f);
    int n = 0;
    for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(r1, f); it; ++it) {
      const auto ev = c.cell(1, it.col());
      for (std::size_t q = 0; q < v.size(); ++q) {
        const auto a = v[q], b = v[(q + 1) % v.size()];
        if (a == ev[0] && b == ev[1]) { faces = faces && it.value() == 1; ++n; }
        if (a == ev[1] && b == ev[0]) { faces = faces && it.value() == -1; ++n; }
      }
    }
    faces = faces && n == static_cast<int>(v.size());
  }
  // d2: each face's oriented normal points out of the 3-cell times the cell's orientation in space; the oriented faces close
  for (std::int64_t p = 0; p < c.count(3); ++p) {
    const auto pv = c.cell(3, p);
    Eigen::Vector3d centre = Eigen::Vector3d::Zero();
    for (auto x : pv) centre += at(c.positions, x);
    centre /= double(pv.size());
    const auto& P = c.positions;
    // a tetrahedron (a, b, c, d) and a prism (a, b, c, a', ...) alike: (b - a) x (c - a) . (vertex 3 - a)
    const double orientation = (at(P, pv[1]) - at(P, pv[0])).cross(at(P, pv[2]) - at(P, pv[0])).dot(at(P, pv[3]) - at(P, pv[0]));
    Eigen::Vector3d closure = Eigen::Vector3d::Zero();
    for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(r2, p); it; ++it) {
      const auto fv = c.cell(2, it.col());
      Eigen::Vector3d area = Eigen::Vector3d::Zero(), mid = Eigen::Vector3d::Zero();
      for (std::size_t q = 1; q + 1 < fv.size(); ++q) area += (at(P, fv[q]) - at(P, fv[0])).cross(at(P, fv[q + 1]) - at(P, fv[0])) / 2;
      for (auto x : fv) mid += at(P, x);
      mid /= double(fv.size());
      cells = cells && it.value() * area.dot(mid - centre) * orientation > 0;
      closure += it.value() * area;
    }
    cells = cells && closure.norm() < 1e-9;
  }
  CHECK(edges);
  CHECK(faces);
  CHECK(cells);
}

// the k lowest eigenvalues of K x = lambda M x (dense; small complexes)
Eigen::VectorXd lowest(const vc::Pencil& p, int k) {
  const Eigen::MatrixXd K(p.stiffness), M(p.mass);
  Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> s(K, M);
  return s.eigenvalues().head(k);
}
int kernel(const vc::Pencil& p) {
  const Eigen::MatrixXd K(p.stiffness), M(p.mass);
  Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> s(K, M);
  const double top = s.eigenvalues().cwiseAbs().maxCoeff();
  int n = 0;
  for (Eigen::Index i = 0; i < s.eigenvalues().size(); ++i) n += std::abs(s.eigenvalues()(i)) < 1e-9 * top;
  return n;
}

void checkStars(const char* what, const vc::VolumeComplex& c, vc::Dual dual, double atLeast) {
  const auto stars = vc::diagonalStars(c, dual);
  double low = 1e300;
  for (const auto& s : stars) low = std::min(low, s.minCoeff());
  std::printf("  %s %s stars: smallest %.3g\n", what, vc::dualName(dual), low);
  CHECK(low >= atLeast);
  CHECK(std::abs(stars[0].sum() - vc::cellMeasures(c, 3).sum()) <= 1e-9 * stars[0].sum());   // the dual volumes tile the complex
}

}  // namespace

int main() {
  const double pi2 = M_PI * M_PI;
  // ── the cube, a shell and a solid torus cut from Kuhn tetrahedra ──
  const int N = 4;
  const auto cube = kuhn(N, std::vector<std::uint8_t>(N * N * N, 1));
  checkComplex("cube", cube, {1, 0, 0, 0});
  checkStars("cube", cube, vc::Dual::barycentric, 1e-12);
  checkStars("cube", cube, vc::Dual::circumcentric, -1e-12);   // Kuhn tetrahedra have right angles: some circumcentric stars are zero
  {
    const int n = 8;
    const auto mask = maskOf(n, [](double x, double y, double z) {
      const double r = std::sqrt((x - .5) * (x - .5) + (y - .5) * (y - .5) + (z - .5) * (z - .5));
      return r > 0.2 && r < 0.45;
    });
    const auto shell = kuhn(n, mask);
    checkComplex("shell", shell, {1, 0, 1, 0});
    CHECK(padded(hm::bettiOfVoxelMask(mask, {n, n, n}), 4) == pr::bettiOf(shell.complex));   // the voxel set's (b0, b1, b2); a set in R^3 has no b3
    const auto masses = vc::diagonalMasses(vc::diagonalStars(shell, vc::Dual::barycentric));
    CHECK(kernel(vc::laplacianPencil(shell, 1, masses)) == 0);
    CHECK(kernel(vc::laplacianPencil(shell, 2, masses)) == 1);
    CHECK(kernel(vc::laplacianPencil(shell, 0, masses)) == 1);
  }
  {
    const int n = 10;
    const auto mask = maskOf(n, [](double x, double y, double z) {
      const double rho = std::sqrt((x - .5) * (x - .5) + (y - .5) * (y - .5)) - 0.3;
      return rho * rho + (z - .5) * (z - .5) < 0.13 * 0.13;
    });
    const auto torus = kuhn(n, mask);
    checkComplex("solid torus", torus, {1, 1, 0, 0});
    CHECK(padded(hm::bettiOfVoxelMask(mask, {n, n, n}), 4) == pr::bettiOf(torus.complex));
    const auto masses = vc::diagonalMasses(vc::diagonalStars(torus, vc::Dual::barycentric));
    CHECK(kernel(vc::laplacianPencil(torus, 1, masses)) == 1);
    CHECK(kernel(vc::laplacianPencil(torus, 2, masses)) == 0);
  }

  // ── the Neumann Laplacian of the unit cube: pi^2 (x3), 2 pi^2 (x3), 3 pi^2 ──
  {
    const double exact[7] = {0, pi2, pi2, pi2, 2 * pi2, 2 * pi2, 2 * pi2};
    // The circumcentric stars and the Whitney masses converge at second order (the error falls by more than 3 when h halves). The barycentric diagonal star is NOT
    // consistent on a mesh whose dual faces are not orthogonal to its edges (it keeps only the part of a dual face's flux along its edge): on Kuhn tetrahedra its
    // eigenvalues stay about 30% off and split by direction at every refinement. It is printed, not checked: a property of that choice, said in the header.
    for (const char* metric : {"circumcentric", "barycentric", "whitney"}) {
      const bool consistent = std::string(metric) != "barycentric";
      double previous = 1e300;
      for (int n : {3, 6}) {
        const auto c = kuhn(n, std::vector<std::uint8_t>(n * n * n, 1));
        std::vector<Sparse> masses;
        if (std::string(metric) == "whitney") {
          for (int k = 0; k <= 3; ++k) masses.push_back(vc::whitneyMass(c, k));
        } else {
          masses = vc::diagonalMasses(vc::diagonalStars(c, vc::dualOf(metric)));
        }
        const Eigen::VectorXd l = lowest(vc::laplacianPencil(c, 0, masses), 7);
        double err = std::abs(l(0));
        for (int i = 1; i < 7; ++i) err = std::max(err, std::abs(l(i) - exact[i]) / exact[i]);
        std::printf("  cube %d^3 %s: lambda_1..6 / pi^2 =", n, metric);
        for (int i = 1; i < 7; ++i) std::printf(" %.4f", l(i) / pi2);
        std::printf("  (largest relative error %.3g)\n", err);
        if (consistent) CHECK(err < previous / 3);
        previous = err;
      }
      if (consistent) CHECK(previous < 0.1);
    }
  }

  // ── a prism layer between two spheres: a shell ──
  {
    const Mesh s = icosphere(2);
    vc::Positions inner(s.nV(), 3), outer(s.nV(), 3);
    for (int i = 0; i < s.nV(); ++i) {
      inner.row(i) << s.V[3 * i], s.V[3 * i + 1], s.V[3 * i + 2];
      outer.row(i) = 1.5 * inner.row(i);
    }
    const auto layer = vc::prismLayer(inner, outer, s.F, 3);
    checkComplex("prism layer between spheres", layer, {1, 0, 1, 0});
    // its cells are the product's: the surface x a path of four points (L-M40)
    const auto surface = vc::triangleComplex(inner, s.F);
    const pr::CellComplex product = pr::productComplex(surface.complex, pr::lineComplex(4, 1.0));
    CHECK(product.counts == layer.complex.counts);
    for (int k = 0; k < 3; ++k) CHECK((Eigen::MatrixXd(product.d[static_cast<std::size_t>(k)]) - Eigen::MatrixXd(layer.complex.d[static_cast<std::size_t>(k)])).norm() == 0);
    checkStars("spherical layer", layer, vc::Dual::barycentric, 1e-12);
    checkStars("spherical layer", layer, vc::Dual::circumcentric, 1e-12);
    // Whitney masses integrate the volume, and the energy of an affine field, exactly up to the quadrature on these twisted (scaled) prisms
    const double volume = vc::cellMeasures(layer, 3).sum();
    std::printf("  layer volume %.6f (the spheres' %.6f)\n", volume, 4.0 / 3 * M_PI * (1.5 * 1.5 * 1.5 - 1));
    const Sparse M0 = vc::whitneyMass(layer, 0), M1 = vc::whitneyMass(layer, 1);
    const Eigen::VectorXd ones = Eigen::VectorXd::Ones(layer.count(0));
    CHECK(std::abs(ones.dot(M0 * ones) - volume) <= 1e-12 * volume);
    const Eigen::VectorXd dx = layer.complex.d[0] * Eigen::VectorXd(layer.positions.col(0));
    CHECK(std::abs(dx.dot(M1 * dx) - volume) <= 1e-9 * volume);
    // the layer's 0-form Laplacian: one constant
    CHECK(kernel(vc::laplacianPencil(layer, 0, vc::diagonalMasses(vc::diagonalStars(layer, vc::Dual::barycentric)))) == 1);
  }

  // ── a flat prism layer: its stars are the product's (surface x path), both duals ──
  {
    const auto d = nxr::geometry::domain::triangulated_lattice(5, 4, 0, 0, 0.25, 1.0 / 3);
    const std::int64_t n = d.n_points();
    vc::Positions inner(n, 3), outer(n, 3);
    for (std::int64_t k = 0; k < n; ++k) {
      inner.row(k) << d.points[2 * k], d.points[2 * k + 1], 0;
      outer.row(k) << d.points[2 * k], d.points[2 * k + 1], 0.6;
    }
    std::vector<std::int32_t> faces(d.faces.begin(), d.faces.end());
    const auto layer = vc::prismLayer(inner, outer, faces, 3);
    checkComplex("flat prism layer", layer, {1, 0, 0, 0});
    const auto surface = vc::triangleComplex(inner, faces);
    for (vc::Dual dual : {vc::Dual::circumcentric, vc::Dual::barycentric}) {
      pr::CellComplex s = surface.complex;
      s.stars = vc::diagonalStars(surface, dual);
      const pr::CellComplex product = pr::productComplex(s, pr::lineComplex(4, 0.2));
      const auto stars = vc::diagonalStars(layer, dual);
      double worst = 0;
      for (int k = 0; k <= 3; ++k)
        worst = std::max(worst, (stars[static_cast<std::size_t>(k)] - product.stars[static_cast<std::size_t>(k)]).cwiseAbs().maxCoeff() / product.stars[static_cast<std::size_t>(k)].cwiseAbs().maxCoeff());
      std::printf("  flat layer %s: largest relative difference from the product's stars %.3g\n", vc::dualName(dual), worst);
      CHECK(worst < 1e-12);
    }
  }

  // ── a tetrahedral block with a prism layer round it: a ball, the union glued on the block's boundary ──
  {
    const auto bounds = vc::boundaryFaces(cube);
    std::vector<std::int32_t> local(static_cast<std::size_t>(cube.count(0)), -1), global;
    std::vector<std::int32_t> faces;
    for (std::size_t f = 0; f < bounds.faces.size(); ++f)
      for (auto i = bounds.pointer[f]; i < bounds.pointer[f + 1]; ++i) {
        const auto v = bounds.vertices[static_cast<std::size_t>(i)];
        if (local[static_cast<std::size_t>(v)] < 0) { local[static_cast<std::size_t>(v)] = static_cast<std::int32_t>(global.size()); global.push_back(v); }
        faces.push_back(local[static_cast<std::size_t>(v)]);
      }
    vc::Positions inner(static_cast<Eigen::Index>(global.size()), 3), outer(static_cast<Eigen::Index>(global.size()), 3);
    const Eigen::RowVector3d centre(0.5, 0.5, 0.5);
    for (std::size_t i = 0; i < global.size(); ++i) {
      inner.row(static_cast<Eigen::Index>(i)) = cube.positions.row(global[i]);
      outer.row(static_cast<Eigen::Index>(i)) = centre + 1.4 * (inner.row(static_cast<Eigen::Index>(i)) - centre);
    }
    const auto layer = vc::prismLayer(inner, outer, faces, 2);
    std::vector<std::int32_t> shared(static_cast<std::size_t>(layer.count(0)), -1);
    for (std::size_t i = 0; i < global.size(); ++i) shared[i] = global[i];
    const auto ball = vc::unionOf(cube, layer, shared);
    checkComplex("tetrahedra + prism layer", ball, {1, 0, 0, 0});
    CHECK(ball.count(3) == cube.count(3) + layer.count(3));
    CHECK(ball.count(0) == cube.count(0) + layer.count(0) - static_cast<std::int64_t>(global.size()));
    checkStars("tetrahedra + prism layer", ball, vc::Dual::barycentric, 1e-12);
    CHECK(kernel(vc::laplacianPencil(ball, 0, vc::diagonalMasses(vc::diagonalStars(ball, vc::Dual::barycentric)))) == 1);
  }

  // ── conductivity: a scalar scales star_1 and M1; a tensor's energy of an affine field is exact in M1 ──
  {
    const auto c = kuhn(3, std::vector<std::uint8_t>(27, 1));
    const std::int64_t m = c.count(3);
    const auto plain = vc::diagonalStars(c, vc::Dual::barycentric);
    const auto twice = vc::diagonalStars(c, vc::Dual::barycentric, vc::Conductivity::scalar(std::vector<double>(static_cast<std::size_t>(m), 2.0)));
    CHECK((twice[1] - 2 * plain[1]).norm() <= 1e-12 * plain[1].norm());
    CHECK((twice[0] - plain[0]).norm() == 0);
    std::vector<double> tensor;
    for (std::int64_t p = 0; p < m; ++p) tensor.insert(tensor.end(), {1, 0, 0, 1, 0, 4});
    const Sparse M1 = vc::whitneyMass(c, 1, vc::Conductivity::tensor(tensor));
    const Eigen::VectorXd dz = c.complex.d[0] * Eigen::VectorXd(c.positions.col(2)), dx = c.complex.d[0] * Eigen::VectorXd(c.positions.col(0));
    CHECK(std::abs(dz.dot(M1 * dz) - 4.0) <= 1e-12);
    CHECK(std::abs(dx.dot(M1 * dx) - 1.0) <= 1e-12);
    const Sparse M1scalar = vc::whitneyMass(c, 1, vc::Conductivity::scalar(std::vector<double>(static_cast<std::size_t>(m), 3.0)));
    CHECK((Eigen::MatrixXd(M1scalar) - 3 * Eigen::MatrixXd(vc::whitneyMass(c, 1))).norm() <= 1e-12 * Eigen::MatrixXd(M1scalar).norm());
    // Whitney masses: M3 = diag(1 / volume); M2 of a constant flux field e_x (the 2-form x dy dz's cochain = d1 of the 1-form ...) checked by d: d0 then d1 of
    // any 0-form is zero, so the 2-form energy of d1 d0 is zero
    const Sparse M3 = vc::whitneyMass(c, 3);
    CHECK((Eigen::VectorXd(M3.diagonal()) - vc::diagonalStars(c, vc::Dual::barycentric)[3]).norm() <= 1e-9 * M3.diagonal().norm());
    // the 1-form x dy (a constant field's flux): the cochain of a 2-form with constant proxy e_z on each face is its flux; its M2 energy is the volume
    const Sparse M2 = vc::whitneyMass(c, 2);
    Eigen::VectorXd flux(c.count(2));
    for (std::int64_t f = 0; f < c.count(2); ++f) {
      const auto fv = c.cell(2, f);
      Eigen::Vector3d area = Eigen::Vector3d::Zero();
      for (std::size_t q = 1; q + 1 < fv.size(); ++q) area += (at(c.positions, fv[q]) - at(c.positions, fv[0])).cross(at(c.positions, fv[q + 1]) - at(c.positions, fv[0])) / 2;
      flux(f) = area.z();
    }
    CHECK(std::abs(flux.dot(M2 * flux) - 1.0) <= 1e-12);
    CHECK((c.complex.d[2] * flux).cwiseAbs().maxCoeff() <= 1e-12);   // a constant field has no divergence
  }

  // ── refusals ──
  {
    bool refused = false;
    try { vc::laplacianPencil(cube, 1, {vc::whitneyMass(cube, 0), vc::whitneyMass(cube, 1), vc::whitneyMass(cube, 2), vc::whitneyMass(cube, 3)}); }
    catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused);
    refused = false;
    try { vc::diagonalStars(cube, vc::Dual::barycentric, vc::Conductivity::scalar({1.0})); }
    catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused);
  }
  return nxrtest::finish("test_volume_complex");
}
