// The heat distance's two solves on volume complexes: the factored (default) and the iterative one (nxr::geometry::heat_distance::SolveOptions), per case: the set-up time and
// memory (the nonzeros of the factors, about 12 bytes each), the time of a source set solved alone and of `sets` sets in one call, and the break-even number of source sets
// (the sets at which the iterative total falls below the factored one). Synthetic complexes: Kuhn cubes (six tetrahedra a cube, unit lengths, the circumcentric metric) and a prism
// shell of an icosphere (the Whitney metric, the consistent mass). Not a baseline benchmark: it prints a table. Usage: bench_heat_distance [tolerance] [sets]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "synthetic_meshes.h"
#include "nxr/exterior_calculus/volume_complex.h"
#include "nxr/exterior_calculus/volume_heat_distance.h"
#include "nxr/geometry/heat_distance.h"
#include "nxr/geometry/surface_arrays.h"

namespace hd = nxr::geometry::heat_distance;
namespace vc = nxr::geometry::volume;
using Clock = std::chrono::steady_clock;

namespace {
double seconds(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }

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


void measure(const std::string& name, const hd::HeatComplex& complex, hd::Boundary boundary, hd::Mass mass, double tolerance, int sets) {
  const std::int64_t n = complex.vertices();
  std::vector<std::vector<std::int32_t>> all;
  for (int s = 0; s < sets; ++s) all.push_back({static_cast<std::int32_t>((n / (sets + 1)) * (s + 1))});
  hd::SolveOptions iterative;
  iterative.method = hd::SolveOptions::Method::iterative;
  iterative.tolerance = tolerance;
  iterative.maxIterations = 5000;
  double setup[2], one[2], batch[2], mb[2], worstDifference = 0, nearDifference = 0;
  Eigen::MatrixXd reference;
  for (int k = 0; k < 2; ++k) {
    auto t0 = Clock::now();
    hd::Solver solver(complex, 1.0, boundary, mass, k ? iterative : hd::SolveOptions{});
    setup[k] = seconds(t0);
    mb[k] = static_cast<double>(solver.factorNonZeros()) * 12e-6;
    t0 = Clock::now();
    solver.distances({all[0]});
    one[k] = seconds(t0);
    hd::SolveReport report;
    t0 = Clock::now();
    const Eigen::MatrixXd d = solver.distances(all, &report);
    batch[k] = seconds(t0);
    if (k == 0) reference = d;
    else {
      double scale = 0;
      for (Eigen::Index i = 0; i < d.size(); ++i)
        if (std::isfinite(reference.data()[i])) scale = std::max(scale, reference.data()[i]);
      for (Eigen::Index i = 0; i < d.size(); ++i)
        if (std::isfinite(reference.data()[i])) {
          const double difference = std::abs(reference.data()[i] - d.data()[i]) / scale;
          worstDifference = std::max(worstDifference, difference);
          if (reference.data()[i] <= 0.25 * scale) nearDifference = std::max(nearDifference, difference);   // inside a quarter of the largest distance
        }
      std::printf("  [%s: %lld iterations over %d sets, worst residual %.1e]\n", name.c_str(), static_cast<long long>(report.iterations), sets, report.worstResidual);
    }
  }
  const double perFactor = batch[0] / sets, perIterative = batch[1] / sets;
  const double breakEven = perIterative > perFactor ? (setup[0] - setup[1]) / (perIterative - perFactor) : -1;
  std::printf("%-28s %8lld | factor: set-up %7.2f s, %6.1f MB, a set %.4f s | iterative: set-up %6.2f s, %5.1f MB, a set %.4f s | max difference (of the largest distance) %.1e, within a quarter of it %.1e | break-even %.0f sets\n",
              name.c_str(), static_cast<long long>(n), setup[0], mb[0], perFactor, setup[1], mb[1], perIterative, worstDifference, nearDifference, breakEven);
}
}  // namespace

int main(int argc, char** argv) {
  const double tolerance = argc > 1 ? std::atof(argv[1]) : 1e-10;
  const int sets = argc > 2 ? std::atoi(argv[2]) : 8;
  const bool accuracy = argc > 3 && std::string(argv[3]) == "accuracy";   // the mid-sized cases only (for a sweep over the tolerance)
  for (const int N : {12, 16, 20, 24, 32}) {
    if (accuracy && N != 16 && N != 24) continue;
    const vc::VolumeComplex cube = kuhnCube(N);
    measure("Kuhn cube " + std::to_string(N) + " circumcentric", hd::fromVolume(cube, hd::Metric::circumcentric), hd::Boundary::neumann, hd::Mass::lumped, tolerance, sets);
  }
  {
    const Mesh s = icosphere(5);
    const auto surface = nxr::geometry::surfaceArrays(s.V.data(), s.nV(), s.F.data(), s.nF());
    measure("icosphere(5) surface", hd::fromSurface(surface, false), hd::Boundary::neumann, hd::Mass::lumped, tolerance, sets);
  }
  const vc::VolumeComplex cube = kuhnCube(24);
  measure("Kuhn cube 24 whitney", hd::fromVolume(cube, hd::Metric::whitney), hd::Boundary::neumann, hd::Mass::consistent, tolerance, sets);
  for (const int level : {4, 5}) {
    if (accuracy && level != 4) continue;
    const Mesh s = icosphere(level);
    vc::Positions inner(s.nV(), 3), outer(s.nV(), 3);
    for (int v = 0; v < s.nV(); ++v) {
      inner.row(v) << s.V[3 * v], s.V[3 * v + 1], s.V[3 * v + 2];
      outer.row(v) = 1.25 * inner.row(v);
    }
    const vc::VolumeComplex shell = vc::prismLayer(inner, outer, s.F, 8);
    for (const hd::Metric metric : {hd::Metric::circumcentric, hd::Metric::whitney}) {
      if (accuracy && metric == hd::Metric::circumcentric) continue;
      measure("prism shell icosphere(" + std::to_string(level) + ") " + hd::metricName(metric), hd::fromVolume(shell, metric), hd::Boundary::neumann, hd::Mass::consistent, tolerance, sets);
    }
  }
  return 0;
}
