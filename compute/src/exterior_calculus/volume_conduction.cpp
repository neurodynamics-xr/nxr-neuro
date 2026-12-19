// nxr::geometry::volume_conduction: the volume conductor on a tetrahedral volume complex (volume_conduction.h).
#include "nxr/exterior_calculus/volume_conduction.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "nxr/core/parallel.h"
#include "nxr/linear_algebra/pcg.h"

namespace nxr::geometry::volume_conduction {

namespace {
constexpr double kPi = 3.14159265358979323846;
}

Locator::Locator(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra) : positions_(positions), tetrahedra_(tetrahedra) {
  const std::size_t M = tetrahedra.size() / 4;
  if (M == 0) throw std::invalid_argument("Locator: no tetrahedra");
  Triple high{};
  for (int a = 0; a < 3; ++a) { low_[static_cast<std::size_t>(a)] = std::numeric_limits<double>::infinity(); high[static_cast<std::size_t>(a)] = -low_[static_cast<std::size_t>(a)]; }
  double mean_extent = 0;
  for (std::size_t t = 0; t < M; ++t) {
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (int r = 0; r < 4; ++r)
      for (int a = 0; a < 3; ++a) {
        const double x = positions[3 * static_cast<std::size_t>(tetrahedra[4 * t + static_cast<std::size_t>(r)]) + static_cast<std::size_t>(a)];
        lo[a] = std::min(lo[a], x);
        hi[a] = std::max(hi[a], x);
      }
    for (int a = 0; a < 3; ++a) {
      low_[static_cast<std::size_t>(a)] = std::min(low_[static_cast<std::size_t>(a)], lo[a]);
      high[static_cast<std::size_t>(a)] = std::max(high[static_cast<std::size_t>(a)], hi[a]);
      mean_extent += hi[a] - lo[a];
    }
  }
  mean_extent /= 3.0 * static_cast<double>(M);
  // cells of twice the mean extent of a tetrahedron's box
  for (int a = 0; a < 3; ++a) {
    const auto A = static_cast<std::size_t>(a);
    const double extent = std::max(high[A] - low_[A], 1e-12);
    counts_[A] = std::max<std::int64_t>(1, std::min<std::int64_t>(1024, static_cast<std::int64_t>(extent / (2 * std::max(mean_extent, 1e-12)))));
    cell_[A] = extent / static_cast<double>(counts_[A]) * (1 + 1e-12);
  }
  const std::int64_t cells = counts_[0] * counts_[1] * counts_[2];
  auto range = [&](std::size_t t, std::int64_t from[3], std::int64_t to[3]) {
    for (int a = 0; a < 3; ++a) {
      const auto A = static_cast<std::size_t>(a);
      double lo = 1e300, hi = -1e300;
      for (int r = 0; r < 4; ++r) {
        const double x = positions[3 * static_cast<std::size_t>(tetrahedra[4 * t + static_cast<std::size_t>(r)]) + A];
        lo = std::min(lo, x);
        hi = std::max(hi, x);
      }
      from[a] = std::clamp<std::int64_t>(static_cast<std::int64_t>((lo - low_[A]) / cell_[A]), 0, counts_[A] - 1);
      to[a] = std::clamp<std::int64_t>(static_cast<std::int64_t>((hi - low_[A]) / cell_[A]), 0, counts_[A] - 1);
    }
  };
  start_.assign(static_cast<std::size_t>(cells) + 1, 0);
  for (std::size_t t = 0; t < M; ++t) {
    std::int64_t from[3], to[3];
    range(t, from, to);
    for (std::int64_t i = from[0]; i <= to[0]; ++i)
      for (std::int64_t j = from[1]; j <= to[1]; ++j)
        for (std::int64_t k = from[2]; k <= to[2]; ++k) ++start_[static_cast<std::size_t>((i * counts_[1] + j) * counts_[2] + k) + 1];
  }
  for (std::size_t c = 0; c < static_cast<std::size_t>(cells); ++c) start_[c + 1] += start_[c];
  items_.resize(static_cast<std::size_t>(start_.back()));
  std::vector<std::int64_t> fill(start_.begin(), start_.end() - 1);
  for (std::size_t t = 0; t < M; ++t) {
    std::int64_t from[3], to[3];
    range(t, from, to);
    for (std::int64_t i = from[0]; i <= to[0]; ++i)
      for (std::int64_t j = from[1]; j <= to[1]; ++j)
        for (std::int64_t k = from[2]; k <= to[2]; ++k) items_[static_cast<std::size_t>(fill[static_cast<std::size_t>((i * counts_[1] + j) * counts_[2] + k)]++)] = static_cast<std::int32_t>(t);
  }
}

void Locator::barycentric(std::int64_t t, const Triple& p, std::array<double, 4>& lambda, std::array<double, 12>* gradients) const {
  const double* x[4];
  for (int r = 0; r < 4; ++r) x[r] = &positions_[3 * static_cast<std::size_t>(tetrahedra_[4 * static_cast<std::size_t>(t) + static_cast<std::size_t>(r)])];
  // the matrix of edges from vertex 0, and its inverse: lambda_1..3 = inv (p - x0)
  double e[3][3];
  for (int c = 0; c < 3; ++c)
    for (int a = 0; a < 3; ++a) e[a][c] = x[c + 1][a] - x[0][a];
  const double det = e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]);
  double inv[3][3];
  inv[0][0] = (e[1][1] * e[2][2] - e[1][2] * e[2][1]) / det;
  inv[0][1] = (e[0][2] * e[2][1] - e[0][1] * e[2][2]) / det;
  inv[0][2] = (e[0][1] * e[1][2] - e[0][2] * e[1][1]) / det;
  inv[1][0] = (e[1][2] * e[2][0] - e[1][0] * e[2][2]) / det;
  inv[1][1] = (e[0][0] * e[2][2] - e[0][2] * e[2][0]) / det;
  inv[1][2] = (e[0][2] * e[1][0] - e[0][0] * e[1][2]) / det;
  inv[2][0] = (e[1][0] * e[2][1] - e[1][1] * e[2][0]) / det;
  inv[2][1] = (e[0][1] * e[2][0] - e[0][0] * e[2][1]) / det;
  inv[2][2] = (e[0][0] * e[1][1] - e[0][1] * e[1][0]) / det;
  const double d[3] = {p[0] - x[0][0], p[1] - x[0][1], p[2] - x[0][2]};
  double sum = 0;
  for (int r = 0; r < 3; ++r) {
    lambda[static_cast<std::size_t>(r) + 1] = inv[r][0] * d[0] + inv[r][1] * d[1] + inv[r][2] * d[2];
    sum += lambda[static_cast<std::size_t>(r) + 1];
  }
  lambda[0] = 1 - sum;
  if (gradients) {
    auto& g = *gradients;
    for (int r = 0; r < 3; ++r)
      for (int a = 0; a < 3; ++a) g[static_cast<std::size_t>(3 * (r + 1) + a)] = inv[r][a];
    for (int a = 0; a < 3; ++a) g[static_cast<std::size_t>(a)] = -(inv[0][a] + inv[1][a] + inv[2][a]);
  }
}

Locator::Found Locator::locate(const Triple& p, const std::vector<std::uint8_t>& usable) const {
  std::int64_t c[3];
  for (int a = 0; a < 3; ++a) c[a] = std::clamp<std::int64_t>(static_cast<std::int64_t>(std::floor((p[static_cast<std::size_t>(a)] - low_[static_cast<std::size_t>(a)]) / cell_[static_cast<std::size_t>(a)])), 0, counts_[static_cast<std::size_t>(a)] - 1);
  Found best;
  best.least = -std::numeric_limits<double>::infinity();
  for (std::int64_t i = std::max<std::int64_t>(0, c[0] - 1); i <= std::min(counts_[0] - 1, c[0] + 1); ++i)
    for (std::int64_t j = std::max<std::int64_t>(0, c[1] - 1); j <= std::min(counts_[1] - 1, c[1] + 1); ++j)
      for (std::int64_t k = std::max<std::int64_t>(0, c[2] - 1); k <= std::min(counts_[2] - 1, c[2] + 1); ++k) {
        const auto cell = static_cast<std::size_t>((i * counts_[1] + j) * counts_[2] + k);
        for (std::int64_t q = start_[cell]; q < start_[cell + 1]; ++q) {
          const std::int32_t t = items_[static_cast<std::size_t>(q)];
          if (!usable.empty() && !usable[static_cast<std::size_t>(t)]) continue;
          std::array<double, 4> lambda{};
          barycentric(t, p, lambda);
          const double least = *std::min_element(lambda.begin(), lambda.end());
          if (least > best.least) { best.least = least; best.tetrahedron = t; best.barycentric = lambda; }
        }
      }
  if (best.tetrahedron >= 0 && best.least < 0) {   // just outside: the nearest point of the tetrahedron, approximately (clamped and renormalised)
    double sum = 0;
    for (auto& l : best.barycentric) { l = std::max(l, 0.0); sum += l; }
    for (auto& l : best.barycentric) l /= sum;
  }
  return best;
}

namespace {
// the barycentric gradients (1/m, [4 x 3]) and the volume (m^3) of tetrahedron t
double gradientsOf(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, std::size_t t, double g[4][3]) {
  const double* x[4];
  for (int r = 0; r < 4; ++r) x[r] = &positions[3 * static_cast<std::size_t>(tetrahedra[4 * t + static_cast<std::size_t>(r)])];
  double e[3][3];   // e[a][c]: axis a of the edge from vertex 0 to vertex c + 1, in metres
  for (int c = 0; c < 3; ++c)
    for (int a = 0; a < 3; ++a) e[a][c] = (x[c + 1][a] - x[0][a]) * 1e-3;
  const double det = e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]);
  // the rows of the inverse are the gradients of lambda_1..3
  g[1][0] = (e[1][1] * e[2][2] - e[1][2] * e[2][1]) / det;
  g[1][1] = (e[0][2] * e[2][1] - e[0][1] * e[2][2]) / det;
  g[1][2] = (e[0][1] * e[1][2] - e[0][2] * e[1][1]) / det;
  g[2][0] = (e[1][2] * e[2][0] - e[1][0] * e[2][2]) / det;
  g[2][1] = (e[0][0] * e[2][2] - e[0][2] * e[2][0]) / det;
  g[2][2] = (e[0][2] * e[1][0] - e[0][0] * e[1][2]) / det;
  g[3][0] = (e[1][0] * e[2][1] - e[1][1] * e[2][0]) / det;
  g[3][1] = (e[0][1] * e[2][0] - e[0][0] * e[2][1]) / det;
  g[3][2] = (e[0][0] * e[1][1] - e[0][1] * e[1][0]) / det;
  for (int a = 0; a < 3; ++a) g[0][a] = -(g[1][a] + g[2][a] + g[3][a]);
  return std::abs(det) / 6;
}
}  // namespace

Eigen::SparseMatrix<double> stiffness(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& conductivity) {
  const std::size_t M = tetrahedra.size() / 4;
  const auto n = static_cast<Eigen::Index>(positions.size() / 3);
  if (conductivity.size() != M) throw std::invalid_argument("stiffness: one conductivity a tetrahedron");
  std::vector<Eigen::Triplet<double>> entries;
  entries.reserve(16 * M);
  for (std::size_t t = 0; t < M; ++t) {
    if (!(conductivity[t] > 0)) continue;
    double g[4][3];
    const double w = gradientsOf(positions, tetrahedra, t, g) * conductivity[t];
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j)
        entries.emplace_back(tetrahedra[4 * t + static_cast<std::size_t>(i)], tetrahedra[4 * t + static_cast<std::size_t>(j)], w * (g[i][0] * g[j][0] + g[i][1] * g[j][1] + g[i][2] * g[j][2]));
  }
  Eigen::SparseMatrix<double> K(n, n);
  K.setFromTriplets(entries.begin(), entries.end());
  return K;
}

std::vector<double> dipoleSource(const Locator& locator, const std::vector<std::int32_t>& tetrahedra, std::int64_t vertices, const Triple& position, const Triple& moment) {
  const Locator::Found f = locator.locate(position);
  if (f.tetrahedron < 0 || f.least < -1e-9) throw std::invalid_argument("dipoleSource: no tetrahedron holds the dipole's position");
  std::array<double, 4> lambda{};
  std::array<double, 12> grad{};
  locator.barycentric(f.tetrahedron, position, lambda, &grad);
  std::vector<double> rhs(static_cast<std::size_t>(vertices), 0.0);
  for (int r = 0; r < 4; ++r) {
    double s = 0;
    for (int a = 0; a < 3; ++a) s += moment[static_cast<std::size_t>(a)] * grad[static_cast<std::size_t>(3 * r + a)] * 1e3;   // 1/mm -> 1/m
    rhs[static_cast<std::size_t>(tetrahedra[4 * static_cast<std::size_t>(f.tetrahedron) + static_cast<std::size_t>(r)])] += s;
  }
  return rhs;
}

ConductionSolution solveStiffness(const Eigen::SparseMatrix<double>& K, const std::vector<double>& rhs, double tolerance, int maxIterations) {
  const Eigen::Index n = K.rows();
  if (K.cols() != n || static_cast<Eigen::Index>(rhs.size()) != n) throw std::invalid_argument("solveStiffness: the stiffness is not square or the right-hand side does not fit it");
  const Eigen::VectorXd diagonal = K.diagonal();
  std::vector<Eigen::Index> reduced(static_cast<std::size_t>(n), -1);
  Eigen::Index m = 0, ground = -1;
  for (Eigen::Index i = 0; i < n; ++i) {
    if (diagonal(i) > 0) {
      if (ground < 0) { ground = i; continue; }   // held at 0
      reduced[static_cast<std::size_t>(i)] = m++;
    } else if (rhs[static_cast<std::size_t>(i)] != 0) {
      throw std::invalid_argument("solveStiffness: the right-hand side is not zero off the conductor");
    }
  }
  ConductionSolution out;
  out.conductorVertices = ground < 0 ? 0 : m + 1;
  out.potential.assign(static_cast<std::size_t>(n), std::numeric_limits<double>::quiet_NaN());
  if (ground < 0) return out;
  std::vector<Eigen::Triplet<double>> entries;
  entries.reserve(static_cast<std::size_t>(K.nonZeros()));
  for (Eigen::Index c = 0; c < K.outerSize(); ++c)
    for (Eigen::SparseMatrix<double>::InnerIterator it(K, c); it; ++it) {
      const Eigen::Index r = reduced[static_cast<std::size_t>(it.row())], q = reduced[static_cast<std::size_t>(it.col())];
      if (r >= 0 && q >= 0) entries.emplace_back(r, q, it.value());
    }
  Eigen::SparseMatrix<double> A(m, m);
  A.setFromTriplets(entries.begin(), entries.end());
  entries.clear();
  entries.shrink_to_fit();
  Eigen::VectorXd b(m);
  for (Eigen::Index i = 0; i < n; ++i)
    if (reduced[static_cast<std::size_t>(i)] >= 0) b(reduced[static_cast<std::size_t>(i)]) = rhs[static_cast<std::size_t>(i)];
  optimisation::PcgPreconditioner preconditioner;
  preconditioner.build(A, optimisation::PcgOptions::Preconditioner::IncompleteCholesky);
  optimisation::PcgOptions options;
  options.tolerance = tolerance;
  options.maxIterations = maxIterations;
  options.preconditioner = optimisation::PcgOptions::Preconditioner::IncompleteCholesky;
  optimisation::PcgInfo info;
  const Eigen::VectorXd x = optimisation::pcg(A, b, Eigen::VectorXd(), preconditioner, options, &info);
  out.iterations = info.iterations;
  out.relativeResidual = info.residual;
  double mean = 0;
  for (Eigen::Index i = 0; i < n; ++i) {
    if (i == ground) { out.potential[static_cast<std::size_t>(i)] = 0; continue; }
    const Eigen::Index r = reduced[static_cast<std::size_t>(i)];
    if (r >= 0) { out.potential[static_cast<std::size_t>(i)] = x(r); mean += x(r); }
  }
  mean /= static_cast<double>(out.conductorVertices);
  for (auto& v : out.potential) if (!std::isnan(v)) v -= mean;
  return out;
}

std::vector<double> readAtPoints(const Locator& locator, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& values, const std::vector<double>& points) {
  const std::size_t M = tetrahedra.size() / 4, P = points.size() / 3;
  std::vector<std::uint8_t> usable(M, 1);
  bool any_missing = false;
  for (std::size_t t = 0; t < M; ++t)
    for (int r = 0; r < 4; ++r)
      if (std::isnan(values[static_cast<std::size_t>(tetrahedra[4 * t + static_cast<std::size_t>(r)])])) { usable[t] = 0; any_missing = true; }
  if (!any_missing) usable.clear();
  std::vector<double> out(P, std::numeric_limits<double>::quiet_NaN());
  core::forRanges(static_cast<std::int64_t>(P), core::processThreads(), [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t q = begin; q < end; ++q) {
      const Triple p{points[3 * static_cast<std::size_t>(q)], points[3 * static_cast<std::size_t>(q) + 1], points[3 * static_cast<std::size_t>(q) + 2]};
      const Locator::Found f = locator.locate(p, usable);
      if (f.tetrahedron < 0) continue;
      double v = 0;
      for (int r = 0; r < 4; ++r) v += f.barycentric[static_cast<std::size_t>(r)] * values[static_cast<std::size_t>(tetrahedra[4 * static_cast<std::size_t>(f.tetrahedron) + static_cast<std::size_t>(r)])];
      out[static_cast<std::size_t>(q)] = v;
    }
  });
  return out;
}

std::vector<double> cellCurrents(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& conductivity,
                                 const std::vector<double>& potential) {
  const std::size_t M = tetrahedra.size() / 4;
  std::vector<double> J(3 * M, 0.0);
  for (std::size_t t = 0; t < M; ++t) {
    if (!(conductivity[t] > 0)) continue;
    double g[4][3];
    gradientsOf(positions, tetrahedra, t, g);
    for (int a = 0; a < 3; ++a) {
      double d = 0;
      for (int r = 0; r < 4; ++r) d += potential[static_cast<std::size_t>(tetrahedra[4 * t + static_cast<std::size_t>(r)])] * g[r][a];
      J[3 * t + static_cast<std::size_t>(a)] = -conductivity[t] * d;
    }
  }
  return J;
}

std::vector<double> cellCurrentField(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& current,
                                     const std::vector<double>& points, double permeability) {
  const std::size_t M = tetrahedra.size() / 4, P = points.size() / 3;
  if (current.size() != 3 * M) throw std::invalid_argument("cellCurrentField: a current [m x 3], one a tetrahedron");
  // each tetrahedron's current element vol J (A.m) and centroid (m), once; the ones without current left out
  std::vector<double> element, centre;
  element.reserve(3 * M);
  centre.reserve(3 * M);
  for (std::size_t t = 0; t < M; ++t) {
    if (current[3 * t] == 0 && current[3 * t + 1] == 0 && current[3 * t + 2] == 0) continue;
    double g[4][3];
    const double volume = gradientsOf(positions, tetrahedra, t, g);
    for (int a = 0; a < 3; ++a) {
      double c = 0;
      for (int r = 0; r < 4; ++r) c += positions[3 * static_cast<std::size_t>(tetrahedra[4 * t + static_cast<std::size_t>(r)]) + static_cast<std::size_t>(a)];
      element.push_back(volume * current[3 * t + static_cast<std::size_t>(a)]);
      centre.push_back(c / 4 * 1e-3);
    }
  }
  const std::size_t E = element.size() / 3;
  // blocks of elements, each read once for every point (a block stays in cache); each block's sums added in block order (the same result on any number of threads)
  std::vector<double> B(3 * P, 0.0);
  const double scale = permeability / (4 * kPi);
  constexpr std::int64_t kBlock = 1 << 14;
  const std::int64_t blocks = (static_cast<std::int64_t>(E) + kBlock - 1) / kBlock;
  const int threads = core::processThreads();
  std::vector<std::vector<double>> partial(static_cast<std::size_t>(core::slots(threads)), std::vector<double>(3 * P));
  core::orderedPieces(
      blocks, threads,
      [&](std::int64_t block, int slot) {
        auto& out = partial[static_cast<std::size_t>(slot)];
        const std::size_t from = static_cast<std::size_t>(block * kBlock), to = std::min(E, from + static_cast<std::size_t>(kBlock));
        for (std::size_t q = 0; q < P; ++q) {
          const double r[3] = {points[3 * q] * 1e-3, points[3 * q + 1] * 1e-3, points[3 * q + 2] * 1e-3};
          double b0 = 0, b1 = 0, b2 = 0;
          for (std::size_t e = from; e < to; ++e) {
            const double* I = &element[3 * e];
            const double d0 = r[0] - centre[3 * e], d1 = r[1] - centre[3 * e + 1], d2 = r[2] - centre[3 * e + 2];
            const double d2n = d0 * d0 + d1 * d1 + d2 * d2, inv3 = 1 / (d2n * std::sqrt(d2n));
            b0 += (I[1] * d2 - I[2] * d1) * inv3;
            b1 += (I[2] * d0 - I[0] * d2) * inv3;
            b2 += (I[0] * d1 - I[1] * d0) * inv3;
          }
          out[3 * q] = b0;
          out[3 * q + 1] = b1;
          out[3 * q + 2] = b2;
        }
      },
      [&](std::int64_t, int slot) {
        const auto& in = partial[static_cast<std::size_t>(slot)];
        for (std::size_t k = 0; k < 3 * P; ++k) B[k] += scale * in[k];
      });
  return B;
}

}  // namespace nxr::geometry::volume_conduction
