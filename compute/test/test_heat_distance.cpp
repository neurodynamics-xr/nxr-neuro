// Geodesic distance by the heat method on any cell complex (nxr/geometry/heat_distance.h; L-ME13), on synthetic complexes only:
//   the unit sphere (surface): against the exact great-circle distance, and against geometry-central's heat method (the route this one replaces);
//   a folded patch with a boundary, each boundary condition;
//   the unit cube of Kuhn tetrahedra: against the Euclidean distance (open space), both metrics, with its convergence order under refinement;
//   a voxel lattice: the whole box against the Euclidean distance; an L-shaped mask against the exact geodesic (round the reentrant edge);
//   a prism layer between two spheres (a shell): against the exact geodesic of the shell (round the inner sphere);
//   every source set solved at once equals each solved alone; a piece without a source is +inf; the refusals;
//   the time and the factors' memory of each solve (printed).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <string>

#include <Eigen/Dense>

#include "check.h"
#include "synthetic_meshes.h"
#include "nxr/exterior_calculus/volume_complex.h"
#include "nxr/exterior_calculus/volume_heat_distance.h"
#include "nxr/geometry/geodesics.h"
#include "nxr/geometry/heat_distance.h"
#include "nxr/geometry/intrinsic_surface.h"
#include "nxr/geometry/lattice_tetrahedra.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/grids/product_distance.h"

#include "geometrycentral/surface/heat_method_distance.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#ifndef ITERATIVE_TOLERANCE
#define ITERATIVE_TOLERANCE 1e-12
#endif
#ifndef ITERATIVE_AGREEMENT
#define ITERATIVE_AGREEMENT 1e-5
#endif
namespace hd = nxr::geometry::heat_distance;
namespace vc = nxr::geometry::volume;
namespace lt = nxr::geometry::lattice_tetrahedra;
using Clock = std::chrono::steady_clock;

namespace {

double seconds(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }

// the reference: geometry-central's heat method (the route nxr::geometry::heat took before), on the surface's operator mesh or on the input mesh
Eigen::VectorXd geometryCentral(const nxr::geometry::SurfaceArrays& surface, int source, bool inputMesh) {
  namespace gcs = geometrycentral::surface;
  nxr::geometry::IntrinsicSurface gs(surface);
  gcs::HeatMethodDistanceSolver solver(inputMesh ? static_cast<gcs::IntrinsicGeometryInterface&>(gs.embedded()) : gs.geometry(), 1.0);
  gcs::ManifoldSurfaceMesh& mesh = inputMesh ? gs.inputMesh() : gs.mesh();
  const gcs::VertexData<double> d = solver.computeDistance(mesh.vertex(static_cast<size_t>(source)));
  Eigen::VectorXd out(surface.nV());
  for (int i = 0; i < surface.nV(); ++i) out[i] = d[static_cast<size_t>(i)];
  return out;
}

// the unit cube's (N + 1)^3 lattice, each cube cut into its six Kuhn tetrahedra
vc::VolumeComplex kuhnCube(int N) {
  const int M = N + 1;
  vc::Positions P(M * M * M, 3);
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < M; ++j)
      for (int k = 0; k < M; ++k) P.row((i * M + j) * M + k) << double(i) / N, double(j) / N, double(k) / N;
  std::vector<std::int32_t> tets;
  const int perms[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j)
      for (int k = 0; k < N; ++k)
        for (const auto& pm : perms) {
          int c[3] = {i, j, k};
          tets.push_back((c[0] * M + c[1]) * M + c[2]);
          for (int s = 0; s < 3; ++s) {
            ++c[pm[s]];
            tets.push_back((c[0] * M + c[1]) * M + c[2]);
          }
        }
  return vc::tetrahedralComplex(P, tets);
}

// the share of tetrahedra whose circumcentre lies in the closed tetrahedron (barycentric coordinates at least -1e-9): the well-centred ones
double wellCentredShare(const vc::VolumeComplex& complex) {
  const std::vector<std::int32_t>& tv = complex.vertices.at(3);
  const std::size_t M = tv.size() / 4;
  std::size_t inside = 0;
  for (std::size_t t = 0; t < M; ++t) {
    Eigen::Vector3d x[4];
    for (int r = 0; r < 4; ++r) x[r] = complex.positions.row(tv[4 * t + static_cast<std::size_t>(r)]).transpose();
    Eigen::Matrix3d E;
    for (int r = 0; r < 3; ++r) E.row(r) = (x[r + 1] - x[0]).transpose();
    Eigen::Vector3d rhs;
    for (int r = 0; r < 3; ++r) rhs(r) = 0.5 * E.row(r).squaredNorm();
    const Eigen::Vector3d centre = E.fullPivLu().solve(rhs);   // the circumcentre from x0
    const Eigen::Vector3d lambda = E.transpose().fullPivLu().solve(centre);   // its barycentric coordinates 1..3
    inside += (lambda.minCoeff() >= -1e-9 && 1 - lambda.sum() >= -1e-9);
  }
  return M ? double(inside) / double(M) : 0;
}

// the relative error max |d - exact| / exact over the 0-cells with exact in [lo, hi]
template <class Exact>
double relativeError(const Eigen::VectorXd& d, std::int64_t n, Exact exact, double lo, double hi) {
  double e = 0;
  for (std::int64_t v = 0; v < n; ++v) {
    const double x = exact(v);
    if (x >= lo && x <= hi) e = std::max(e, std::abs(d[v] - x) / x);
  }
  return e;
}
// the mean relative error over the same 0-cells
template <class Exact>
double meanRelativeError(const Eigen::VectorXd& d, std::int64_t n, Exact exact, double lo, double hi) {
  double e = 0;
  int m = 0;
  for (std::int64_t v = 0; v < n; ++v) {
    const double x = exact(v);
    if (x >= lo && x <= hi) {
      e += std::abs(d[v] - x) / x;
      ++m;
    }
  }
  return m ? e / m : 0;
}

}  // namespace

int main() {
  // ── 1. the unit sphere: exact great-circle distance; geometry-central's heat method on the same surface ──
  {
    const Mesh s = icosphere(5);
    const auto surface = nxr::geometry::surfaceArrays(s.V.data(), s.nV(), s.F.data(), s.nF());
    const int seed = 0;
    const Eigen::Vector3d p0 = surface.positions.row(seed).transpose();
    auto exact = [&](std::int64_t v) { return std::acos(std::clamp(Eigen::Vector3d(surface.positions.row(v).transpose()).dot(p0), -1.0, 1.0)); };
    auto t0 = Clock::now();
    hd::Solver solver(hd::fromSurface(surface, false), 1.0, hd::Boundary::neumann, hd::Mass::lumped);
    const double made = seconds(t0);
    t0 = Clock::now();
    const Eigen::VectorXd d = solver.distances({{seed}}).col(0);
    const double solved = seconds(t0);
    t0 = Clock::now();
    const Eigen::VectorXd g = geometryCentral(surface, seed, false);
    const double gcTime = seconds(t0);
    const double eNew = relativeError(d, s.nV(), exact, 0.2, 3.0), eGc = relativeError(g, s.nV(), exact, 0.2, 3.0);
    const double diff = (d - g).cwiseAbs().maxCoeff();
    std::printf("sphere (%d vertices): relative error to the great circle %.3e (geometry-central %.3e); max |new - geometry-central| %.3e\n", s.nV(), eNew,
                eGc, diff);
    std::printf("  time: factor %.3f s, one solve %.4f s; geometry-central (factor and solve) %.3f s; factors %lld nonzeros (%.1f MB)\n", made, solved,
                gcTime, static_cast<long long>(solver.factorNonZeros()), solver.factorNonZeros() * 12e-6);
    // the two differ by the Poisson step's regularisation (geometry-central: L + 1e-6 I; here L + 1e-8 I, factorization.h): 1e-6 against the sphere's
    // lowest eigenvalue of L (2 x 4 pi / 10242 = 2.5e-3) is 4e-4 of the lowest modes, about 1e-3 of distances up to pi. The error to the great circle is the same.
    CHECK(eNew < 0.035 && eNew <= eGc);
    CHECK(diff < 2e-3);
    // the input mesh as it is (the option HeatMesh::Input)
    const Eigen::VectorXd gi = geometryCentral(surface, seed, true);
    const Eigen::VectorXd di = nxr::geometry::heat(surface, std::vector<int>{seed}, 1.0, nxr::geometry::HeatMesh::Input);
    std::printf("  input mesh (nxr::geometry::heat, HeatMesh::Input): max |new - geometry-central| %.3e\n", (di - gi).cwiseAbs().maxCoeff());
    const Eigen::VectorXd dh = nxr::geometry::heat(surface, std::vector<int>{seed}, 1.0, nxr::geometry::HeatMesh::Intrinsic);
    CHECK((dh - d).cwiseAbs().maxCoeff() == 0);   // nxr::geometry::heat is this solver
    CHECK((di - gi).cwiseAbs().maxCoeff() < 2e-3);
    // batched: four source sets in one call = each alone
    const std::vector<std::vector<std::int32_t>> sets{{0}, {17}, {100, 2000}, {s.nV() - 1}};
    t0 = Clock::now();
    const Eigen::MatrixXd D = solver.distances(sets);
    const double batched = seconds(t0);
    double worst = 0;
    for (std::size_t k = 0; k < sets.size(); ++k) worst = std::max(worst, (D.col(static_cast<Eigen::Index>(k)) - solver.distances({sets[k]}).col(0)).cwiseAbs().maxCoeff());
    std::printf("  four source sets at once %.4f s; max |batched - alone| %.3e\n", batched, worst);
    CHECK(worst < 1e-12);
  }

  // ── 2. a folded patch with a boundary: each boundary condition; Neumann against geometry-central ──
  {
    const int g = 40;
    std::vector<double> V;
    std::vector<int32_t> F;
    for (int j = 0; j <= g; ++j)
      for (int i = 0; i <= g; ++i) {
        const double x = double(i) / g, y = double(j) / g;
        V.insert(V.end(), {x, y, 0.15 * std::sin(2 * M_PI * x)});
      }
    for (int j = 0; j < g; ++j)
      for (int i = 0; i < g; ++i) {
        const int a = j * (g + 1) + i, b = a + 1, c = a + g + 1, e = c + 1;
        F.insert(F.end(), {a, b, e, a, e, c});
      }
    const auto surface = nxr::geometry::surfaceArrays(V.data(), static_cast<int>(V.size() / 3), F.data(), static_cast<int>(F.size() / 3));
    const int seed = (g / 2) * (g + 1) + g / 2;
    const Eigen::VectorXd gc = geometryCentral(surface, seed, false);
    const hd::HeatComplex complex = hd::fromSurface(surface, false);
    CHECK(complex.boundary.size() == static_cast<std::size_t>(4 * g));
    for (const hd::Boundary b : {hd::Boundary::neumann, hd::Boundary::dirichlet, hd::Boundary::average}) {
      const Eigen::VectorXd d = hd::Solver(complex, 1.0, b, hd::Mass::lumped).distances({{seed}}).col(0);
      // the exact distance along y on the line x = 1/2 (the fold is a function of x only; along x = 1/2 the surface is straight in y)
      double e = 0;
      for (int j = 0; j <= g; ++j)
        if (std::abs(j - g / 2) >= 4) {
          const int v = j * (g + 1) + g / 2;
          e = std::max(e, std::abs(d[v] - std::abs(double(j - g / 2) / g)) / std::abs(double(j - g / 2) / g));
        }
      std::printf("folded patch, %s: max relative error along the straight line %.3e; max |d - geometry-central (Neumann)| %.3e\n", hd::boundaryName(b), e,
                  (d - gc).cwiseAbs().maxCoeff());
      CHECK(e < 0.1);
      if (b == hd::Boundary::neumann) CHECK((d - gc).cwiseAbs().maxCoeff() < 1e-4);
    }
  }

  // ── 3. tetrahedra: the unit cube against the Euclidean distance, both metrics, refinement ──
  {
    // the three: circumcentric stars (diagonal: lumped and consistent are one matrix), Whitney with its consistent mass, Whitney lumped
    struct Variant { hd::Metric metric; hd::Mass mass; };
    const Variant variants[] = {{hd::Metric::circumcentric, hd::Mass::lumped}, {hd::Metric::whitney, hd::Mass::consistent}, {hd::Metric::whitney, hd::Mass::lumped}};
    double previous[3] = {0, 0, 0}, first[3] = {0, 0, 0};
    for (const int N : {6, 12, 24}) {
      const vc::VolumeComplex cube = kuhnCube(N);
      const int M = N + 1, centre = ((N / 2) * M + N / 2) * M + N / 2;
      auto exact = [&](std::int64_t v) { return (cube.positions.row(v) - cube.positions.row(centre)).norm(); };
      for (int m = 0; m < 3; ++m) {
        const Variant& variant = variants[m];
        auto t0 = Clock::now();
        hd::Solver solver(hd::fromVolume(cube, variant.metric), 1.0, hd::Boundary::average, variant.mass);
        const double made = seconds(t0);
        t0 = Clock::now();
        const Eigen::VectorXd d = solver.distances({{centre}}).col(0);
        const double solved = seconds(t0);
        const double e = meanRelativeError(d, cube.count(0), exact, 0.15, 0.45), emax = relativeError(d, cube.count(0), exact, 0.15, 0.45);
        std::printf("Kuhn cube N = %d (%lld vertices), %s, %s mass: relative error to the Euclidean distance mean %.3e, max %.3e%s; factor %.3f s, solve %.4f s, "
                    "%.1f MB\n",
                    N, static_cast<long long>(cube.count(0)), hd::metricName(variant.metric), hd::massName(variant.mass), e, emax,
                    previous[m] > 0 ? (" (order " + std::to_string(std::log2(previous[m] / e)) + ")").c_str() : "", made, solved,
                    solver.factorNonZeros() * 12e-6);
        if (N == 6) first[m] = e;
        if (m == 0 && N == 24) {
          CHECK(e < 0.02);
          CHECK(std::log2(first[m] / e) / 2 > 0.75);   // converging, about first order over the two refinements
        }
        if (m == 1) CHECK(e < 0.06);   // the consistent Whitney mass: stalls near 4% at c = 1 (it needs a larger t)
        if (m == 2 && N == 24) {
          CHECK(e < previous[2]);   // the lumped Whitney mass: the error falls under refinement at c = 1
          CHECK(std::log2(first[m] / e) / 2 > 0.5);
          CHECK(e < 0.03);
        }
        previous[m] = e;
      }
    }
  }

  // ── 3b. (#441) tetrahedra that are not well centred: the Kuhn cube with its inner vertices moved at random by up to a quarter of a spacing, and a ball cut from a
  //    lattice at a sphere (lattice_tetrahedra: Kuhn tetrahedra and the cut pieces), against the Euclidean distance, both metrics (each with its own mass:
  //    circumcentric lumped, Whitney lumped as in 3). The circumcentric star's d0^T star1 d0 is not the P1 stiffness G^T W G the Poisson step's right-hand
  //    side is made with, except where the two agree (the uniform Kuhn lattice's inside) ──
  {
    std::mt19937_64 random(441);
    std::uniform_real_distribution<double> uniform(-0.25, 0.25);
    const int N = 16, M = N + 1, centre = ((N / 2) * M + N / 2) * M + N / 2;
    vc::VolumeComplex cube = kuhnCube(N);
    vc::Positions moved = cube.positions;
    for (int i = 1; i < N; ++i)
      for (int j = 1; j < N; ++j)
        for (int k = 1; k < N; ++k) {
          const int v = (i * M + j) * M + k;
          if (v == centre) continue;
          for (int a = 0; a < 3; ++a) moved(v, a) += uniform(random) / N;
        }
    const vc::VolumeComplex jittered = vc::tetrahedralComplex(moved, cube.vertices.at(3));
    const lt::CutMesh cut = lt::cutLattice({27, 27, 27}, {-1.13, -1.09, -1.11}, {1.0 / 12, 1.0 / 12, 1.0 / 12}, {[] {
                                             const Mesh m = icosphere(4);
                                             nxr::geometry::lattice_fill::Mesh out;
                                             out.positions.assign(m.V.begin(), m.V.end());
                                             out.faces.assign(m.F.begin(), m.F.end());
                                             return out;
                                           }()},
                                           0.2, false);
    vc::Positions ball_positions(static_cast<Eigen::Index>(cut.positions.size() / 3), 3);
    for (Eigen::Index v = 0; v < ball_positions.rows(); ++v) ball_positions.row(v) << cut.positions[3 * v], cut.positions[3 * v + 1], cut.positions[3 * v + 2];
    std::vector<std::int32_t> ball_tetrahedra;
    for (std::size_t t = 0; t < cut.region.size(); ++t)
      if (cut.region[t] == 0) ball_tetrahedra.insert(ball_tetrahedra.end(), cut.tetrahedra.begin() + 4 * static_cast<std::ptrdiff_t>(t), cut.tetrahedra.begin() + 4 * static_cast<std::ptrdiff_t>(t) + 4);
    // the ball's vertices in its tetrahedra only, renumbered
    std::vector<std::int32_t> renumber(static_cast<std::size_t>(ball_positions.rows()), -1);
    std::vector<std::int32_t> kept;
    for (auto& v : ball_tetrahedra) {
      if (renumber[static_cast<std::size_t>(v)] < 0) { renumber[static_cast<std::size_t>(v)] = static_cast<std::int32_t>(kept.size()); kept.push_back(v); }
      v = renumber[static_cast<std::size_t>(v)];
    }
    vc::Positions ball_kept(static_cast<Eigen::Index>(kept.size()), 3);
    for (std::size_t k = 0; k < kept.size(); ++k) ball_kept.row(static_cast<Eigen::Index>(k)) = ball_positions.row(kept[k]);
    const vc::VolumeComplex ball = vc::tetrahedralComplex(ball_kept, ball_tetrahedra);
    std::int32_t ball_centre = 0;
    for (Eigen::Index v = 0; v < ball_kept.rows(); ++v)
      if (ball_kept.row(v).norm() < ball_kept.row(ball_centre).norm()) ball_centre = static_cast<std::int32_t>(v);
    struct Case { const char* name; const vc::VolumeComplex* complex; std::int32_t source; double lo, hi; };
    for (const Case& c : {Case{"Kuhn cube N = 16 moved by up to h/4", &jittered, centre, 0.15, 0.45}, Case{"ball cut from a lattice (h = 1/12)", &ball, ball_centre, 0.2, 0.8}}) {
      const Eigen::Vector3d at = c.complex->positions.row(c.source).transpose();
      auto exact = [&](std::int64_t v) { return (c.complex->positions.row(v).transpose() - at).norm(); };
      double errors[2] = {0, 0};
      for (const hd::Metric metric : {hd::Metric::circumcentric, hd::Metric::whitney}) {
        std::string outcome;
        try {
          const Eigen::VectorXd d = hd::Solver(hd::fromVolume(*c.complex, metric), 1.0, hd::Boundary::average, hd::Mass::lumped).distances({{c.source}}).col(0);
          const double e = meanRelativeError(d, c.complex->count(0), exact, c.lo, c.hi);
          errors[metric == hd::Metric::whitney] = e;
          char line[160];
          std::snprintf(line, sizeof line, "mean relative error %.3e, max %.3e", e, relativeError(d, c.complex->count(0), exact, c.lo, c.hi));
          outcome = line;
        } catch (const std::exception& refused) {
          outcome = std::string("refused: ") + refused.what();
        }
        std::printf("%s (%lld vertices, %.1f%% of the tetrahedra well centred), %s: %s\n", c.name, static_cast<long long>(c.complex->count(0)),
                    100 * wellCentredShare(*c.complex), hd::metricName(metric), outcome.c_str());
      }
      CHECK(errors[1] > 0 && errors[1] < 0.05);
    }
  }

  // ── 4. a voxel lattice: the whole box against the Euclidean distance; an L-shaped mask against its exact geodesic ──
  {
    const int N = 24;
    const std::array<std::int64_t, 3> counts{2 * N + 1, 2 * N + 1, 5};
    const std::array<double, 3> h{1.0 / N, 1.0 / N, 1.0 / N}, origin{0, 0, 0};
    auto at = [&](std::int64_t p) {
      return Eigen::Vector3d(double(p / (counts[1] * counts[2])) * h[0], double((p / counts[2]) % counts[1]) * h[1], double(p % counts[2]) * h[2]);
    };
    // the whole box
    {
      const auto lattice = hd::fromLattice(counts, origin, h, {}, hd::Metric::circumcentric);
      const std::int64_t centre = (N * counts[1] + N) * counts[2] + 2;
      const auto it = std::lower_bound(lattice.points.begin(), lattice.points.end(), centre);
      const auto source = static_cast<std::int32_t>(it - lattice.points.begin());
      const Eigen::VectorXd d = hd::Solver(lattice.complex, 1.0, hd::Boundary::average, hd::Mass::lumped).distances({{source}}).col(0);
      auto exact = [&](std::int64_t v) { return (at(lattice.points[static_cast<std::size_t>(v)]) - at(centre)).norm(); };
      const double e = meanRelativeError(d, lattice.complex.vertices(), exact, 0.2, 0.9);
      std::printf("lattice box (%lld points): mean relative error to the Euclidean distance %.3e (max %.3e)\n",
                  static_cast<long long>(lattice.complex.vertices()), e, relativeError(d, lattice.complex.vertices(), exact, 0.2, 0.9));
      CHECK(e < 0.04);
    }
    // the L: [0, 2] x [0, 2] without [1, 2] x [1, 2] (in units of N cubes), extruded in z
    for (const hd::Metric metric : {hd::Metric::circumcentric, hd::Metric::whitney}) {
      std::vector<std::uint8_t> inside(static_cast<std::size_t>(2 * N * 2 * N * 4));
      for (int i = 0; i < 2 * N; ++i)
        for (int j = 0; j < 2 * N; ++j)
          for (int k = 0; k < 4; ++k) inside[static_cast<std::size_t>((i * 2 * N + j) * 4 + k)] = (i < N || j < N) ? 1 : 0;
      auto t0 = Clock::now();
      const auto lattice = hd::fromLattice(counts, origin, h, inside, metric);
      hd::Solver solver(lattice.complex, 1.0, hd::Boundary::average, hd::Mass::consistent);
      const double made = seconds(t0);
      const std::int64_t sourcePoint = ((7 * N / 4) * counts[1] + N / 4) * counts[2] + 2;   // (1.75, 0.25, z mid) in the arm x > 1
      const auto source = static_cast<std::int32_t>(std::lower_bound(lattice.points.begin(), lattice.points.end(), sourcePoint) - lattice.points.begin());
      CHECK(lattice.points[static_cast<std::size_t>(source)] == sourcePoint);
      t0 = Clock::now();
      const Eigen::VectorXd d = solver.distances({{source}}).col(0);
      const double solved = seconds(t0);
      const Eigen::Vector3d s = at(sourcePoint), corner(1, 1, s.z());
      auto exact = [&](std::int64_t v) {
        const Eigen::Vector3d p = at(lattice.points[static_cast<std::size_t>(v)]);
        const bool hidden = p.x() < 1 && s.y() + (p.y() - s.y()) * (s.x() - 1) / (s.x() - p.x()) > 1;   // the segment crosses x = 1 above y = 1
        if (!hidden) return (p - s).norm();
        const double around = (Eigen::Vector2d(s.x(), s.y()) - Eigen::Vector2d(1, 1)).norm() + (Eigen::Vector2d(p.x(), p.y()) - Eigen::Vector2d(1, 1)).norm();
        return std::hypot(around, p.z() - s.z());   // unfolded round the reentrant edge
      };
      const double e = meanRelativeError(d, lattice.complex.vertices(), exact, 0.3, 3.0);
      // the arm round the corner alone
      double eHidden = 0;
      int nHidden = 0;
      for (std::int64_t v = 0; v < lattice.complex.vertices(); ++v) {
        const Eigen::Vector3d p = at(lattice.points[static_cast<std::size_t>(v)]);
        if (p.x() < 0.9 && p.y() > 1.1) {
          eHidden += std::abs(d[v] - exact(v)) / exact(v);
          ++nHidden;
        }
      }
      std::printf("lattice L (%lld points), %s: mean relative error to the exact geodesic %.3e; behind the corner %.3e (%d points); factor %.3f s, solve "
                  "%.4f s, %.1f MB\n",
                  static_cast<long long>(lattice.complex.vertices()), hd::metricName(metric), e, eHidden / nHidden, nHidden, made, solved,
                  solver.factorNonZeros() * 12e-6);
      CHECK(e < 0.04);
      CHECK(eHidden / nHidden < 0.04);
    }
  }

  // ── 5. a prism layer: a shell between spheres of radius 1 and 1.25, against the shell's exact geodesic ──
  {
    const Mesh s = icosphere(4);
    vc::Positions inner(s.nV(), 3), outer(s.nV(), 3);
    for (int v = 0; v < s.nV(); ++v) {
      inner.row(v) << s.V[3 * v], s.V[3 * v + 1], s.V[3 * v + 2];
      outer.row(v) = 1.25 * inner.row(v);
    }
    const vc::VolumeComplex shell = vc::prismLayer(inner, outer, s.F, 4);
    const std::int32_t seed = 0;   // on the inner sphere
    const Eigen::Vector3d p0 = shell.positions.row(seed).transpose();
    auto exact = [&](std::int64_t v) {
      const Eigen::Vector3d p = shell.positions.row(v).transpose();
      const double rho = std::max(1.0, p.norm()), theta = std::acos(std::clamp(p.dot(p0) / p.norm(), -1.0, 1.0));
      if (rho * std::cos(theta) >= 1) return (p - p0).norm();
      return std::acos(std::min(1.0, 1 / rho)) < theta ? (theta - std::acos(std::min(1.0, 1 / rho))) + std::sqrt(rho * rho - 1) : (p - p0).norm();
    };
    for (const hd::Metric metric : {hd::Metric::circumcentric, hd::Metric::whitney}) {
      auto t0 = Clock::now();
      hd::Solver solver(hd::fromVolume(shell, metric), 1.0, hd::Boundary::neumann, hd::Mass::consistent);   // the source is on the inner sphere (the boundary)
      const double made = seconds(t0);
      t0 = Clock::now();
      const Eigen::VectorXd d = solver.distances({{seed}}).col(0);
      const double solved = seconds(t0);
      const double e = meanRelativeError(d, shell.count(0), exact, 0.4, 3.5);
      std::printf("prism shell (%lld vertices), %s: mean relative error to the exact geodesic %.3e (max %.3e); factor %.3f s, solve %.4f s, %.1f MB\n",
                  static_cast<long long>(shell.count(0)), hd::metricName(metric), e, relativeError(d, shell.count(0), exact, 0.4, 3.5), made, solved,
                  solver.factorNonZeros() * 12e-6);
      CHECK(e < 0.1);   // geodesics hugging the inner sphere converge slowly: 7.5% at 2562 x 5 vertices, 5.4% at 10242 x 9 (inner sphere 9.6%, 6.8%)
    }
  }

  // ── 6. a product ball: a sphere x a time line placed by a speed, against the composed formula (no solve on the product) ──
  {
    const Mesh s = icosphere(3);
    const auto surface = nxr::geometry::surfaceArrays(s.V.data(), s.nV(), s.F.data(), s.nF());
    const int nT = 50, centreVertex = 5, centreSample = 20;
    const double dt = 0.004, speed = 25.0;   // s and mm/s: a sample is 0.1 mm at this speed (the sphere in mm)
    const Eigen::VectorXd onSphere = hd::Solver(hd::fromSurface(surface, false), 1.0, hd::Boundary::neumann, hd::Mass::lumped).distances({{centreVertex}}).col(0);
    Eigen::VectorXd onLine(nT);
    for (int k = 0; k < nT; ++k) onLine[k] = std::abs(k - centreSample) * dt;
    const double radius = 0.6;
    auto t0 = Clock::now();
    const std::vector<std::int64_t> ball = nxr::selection::within_product_distance({onSphere, onLine}, {1.0, speed}, radius);
    const double took = seconds(t0);
    std::vector<std::int64_t> brute;
    for (int k = 0; k < nT; ++k)
      for (int v = 0; v < s.nV(); ++v)
        if (std::hypot(onSphere[v], speed * onLine[k]) <= radius) brute.push_back(v + static_cast<std::int64_t>(s.nV()) * k);
    std::printf("product ball (sphere %d x line %d): %zu members (the composed formula: %zu), %.4f s\n", s.nV(), nT, ball.size(), brute.size(), took);
    CHECK(ball == brute);
    CHECK(!ball.empty() && std::binary_search(ball.begin(), ball.end(), centreVertex + static_cast<std::int64_t>(s.nV()) * centreSample));
    bool refused = false;
    try { nxr::selection::within_product_distance({onSphere, onLine}, {1.0, 0.0}, radius); } catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused);   // a factor not placed (no scale) has no distance in the product's length
  }

  // ── 7. pieces and refusals ──
  {
    const vc::VolumeComplex one = kuhnCube(3);
    vc::Positions P(2 * one.count(0), 3);
    P << one.positions, one.positions.rowwise() + Eigen::RowVector3d(5, 0, 0);
    std::vector<std::int32_t> tets;
    for (int pass = 0; pass < 2; ++pass)
      for (std::int64_t c = 0; c < one.count(3); ++c)
        for (auto v : one.cell(3, c)) tets.push_back(v + static_cast<std::int32_t>(pass * one.count(0)));
    const vc::VolumeComplex two = vc::tetrahedralComplex(P, tets);
    const Eigen::VectorXd d = hd::Solver(hd::fromVolume(two, hd::Metric::circumcentric), 1.0, hd::Boundary::neumann, hd::Mass::lumped).distances({{0}}).col(0);
    bool finite = true, infinite = true;
    for (std::int64_t v = 0; v < one.count(0); ++v) finite = finite && std::isfinite(d[v]);
    for (std::int64_t v = one.count(0); v < two.count(0); ++v) infinite = infinite && std::isinf(d[v]);
    CHECK(finite && infinite);
    bool refused = false;
    try { hd::Solver(hd::fromVolume(one, hd::Metric::circumcentric), 0.0, hd::Boundary::neumann, hd::Mass::lumped); } catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused);
    refused = false;
    try { hd::Solver(hd::fromVolume(one, hd::Metric::circumcentric), 1.0, hd::Boundary::dirichlet, hd::Mass::lumped).distances({{0}}); } catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused);   // a corner is on the boundary: its Dirichlet heat solution is 0
    refused = false;
    try { hd::metricOf("barycentric"); } catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused);
    refused = false;
    try { hd::massOf("row-sum"); } catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused);
    refused = false;
    try { hd::Solver(hd::fromVolume(one, hd::Metric::whitney), 1.0, hd::Boundary::neumann, hd::Mass::consistent).distances({{}}); } catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused);
  }
  // ── 8. the iterative solve (conjugate gradients, incomplete Cholesky) against the factored one, on a surface, a tetrahedral volume and a prism shell, both metrics ──
  {
    hd::SolveOptions iterative;
    iterative.method = hd::SolveOptions::Method::iterative;
    iterative.tolerance = ITERATIVE_TOLERANCE;
    iterative.maxIterations = 2000;
    auto compare = [&](const char* name, const hd::HeatComplex& complex, hd::Boundary boundary, hd::Mass mass, const std::vector<std::vector<std::int32_t>>& sets) {
      hd::Solver factored(complex, 1.0, boundary, mass);
      hd::Solver conjugate(complex, 1.0, boundary, mass, iterative);
      hd::SolveReport report;
      const Eigen::MatrixXd a = factored.distances(sets), b = conjugate.distances(sets, &report);
      double worst = 0, scale = 0;
      for (Eigen::Index k = 0; k < a.size(); ++k)
        if (std::isfinite(a.data()[k])) { worst = std::max(worst, std::abs(a.data()[k] - b.data()[k])); scale = std::max(scale, a.data()[k]); }
      std::printf("iterative %s: max |iterative - factor| %.3e of a largest distance %.3f; %lld iterations over %zu sets, worst residual %.2e; incomplete factors %lld nonzeros against %lld\n",
                  name, worst, scale, static_cast<long long>(report.iterations), sets.size(), report.worstResidual, static_cast<long long>(conjugate.factorNonZeros()),
                  static_cast<long long>(factored.factorNonZeros()));
      CHECK(worst <= ITERATIVE_AGREEMENT * scale);
      CHECK(report.worstResidual <= iterative.tolerance);
    };
    const Mesh s = icosphere(3);
    const auto surface = nxr::geometry::surfaceArrays(s.V.data(), s.nV(), s.F.data(), s.nF());
    compare("sphere (surface, cotangent)", hd::fromSurface(surface, false), hd::Boundary::neumann, hd::Mass::lumped, {{0}, {100, 200}});
    const vc::VolumeComplex cube = kuhnCube(8);
    for (const hd::Metric metric : {hd::Metric::circumcentric, hd::Metric::whitney})
      compare((std::string("Kuhn cube 8 (") + hd::metricName(metric) + ")").c_str(), hd::fromVolume(cube, metric), hd::Boundary::neumann,
              metric == hd::Metric::whitney ? hd::Mass::consistent : hd::Mass::lumped, {{0}, {static_cast<std::int32_t>(cube.count(0) / 2)}});
    const Mesh t = icosphere(2);
    vc::Positions inner(t.nV(), 3), outer(t.nV(), 3);
    for (int v = 0; v < t.nV(); ++v) {
      inner.row(v) << t.V[3 * v], t.V[3 * v + 1], t.V[3 * v + 2];
      outer.row(v) = 1.25 * inner.row(v);
    }
    const vc::VolumeComplex shell = vc::prismLayer(inner, outer, t.F, 3);
    for (const hd::Metric metric : {hd::Metric::circumcentric, hd::Metric::whitney})
      compare((std::string("prism shell (") + hd::metricName(metric) + ")").c_str(), hd::fromVolume(shell, metric), hd::Boundary::neumann, hd::Mass::consistent, {{0}, {5}});
    // a solve that cannot reach its tolerance is refused, never returned; the options are checked
    hd::SolveOptions few = iterative;
    few.maxIterations = 1;
    bool refused = false;
    try { hd::Solver(hd::fromVolume(cube, hd::Metric::circumcentric), 1.0, hd::Boundary::neumann, hd::Mass::lumped, few).distances({{0}}); } catch (const std::runtime_error&) { refused = true; }
    CHECK(refused);
    refused = false;
    few.tolerance = 0;
    try { hd::Solver(hd::fromVolume(cube, hd::Metric::circumcentric), 1.0, hd::Boundary::neumann, hd::Mass::lumped, few); } catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused);
    refused = false;
    try { hd::solveMethodOf("cholmod"); } catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused && hd::solveMethodOf("iterative") == hd::SolveOptions::Method::iterative && std::string(hd::solveMethodName(hd::SolveOptions::Method::factor)) == "factor");
  }
  return nxrtest::finish("test_heat_distance");
}
