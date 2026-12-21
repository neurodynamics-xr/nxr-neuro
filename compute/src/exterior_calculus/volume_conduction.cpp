// nxr::geometry::volume_conduction: the volume conductor on a tetrahedral volume complex (volume_conduction.h).
#include "nxr/exterior_calculus/volume_conduction.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <Eigen/Dense>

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

namespace {
// the inverse of the matrix of edges from vertex 0 of tetrahedron t, the edges scaled by `scale`: its rows are the gradients of lambda_1..3; returns the determinant
double edgeInverse(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, std::size_t t, double scale, double inv[3][3]) {
  const double* x[4];
  for (int r = 0; r < 4; ++r) x[r] = &positions[3 * static_cast<std::size_t>(tetrahedra[4 * t + static_cast<std::size_t>(r)])];
  double e[3][3];   // e[a][c]: axis a of the edge from vertex 0 to vertex c + 1
  for (int c = 0; c < 3; ++c)
    for (int a = 0; a < 3; ++a) e[a][c] = (x[c + 1][a] - x[0][a]) * scale;
  const double det = e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]);
  inv[0][0] = (e[1][1] * e[2][2] - e[1][2] * e[2][1]) / det;
  inv[0][1] = (e[0][2] * e[2][1] - e[0][1] * e[2][2]) / det;
  inv[0][2] = (e[0][1] * e[1][2] - e[0][2] * e[1][1]) / det;
  inv[1][0] = (e[1][2] * e[2][0] - e[1][0] * e[2][2]) / det;
  inv[1][1] = (e[0][0] * e[2][2] - e[0][2] * e[2][0]) / det;
  inv[1][2] = (e[0][2] * e[1][0] - e[0][0] * e[1][2]) / det;
  inv[2][0] = (e[1][0] * e[2][1] - e[1][1] * e[2][0]) / det;
  inv[2][1] = (e[0][1] * e[2][0] - e[0][0] * e[2][1]) / det;
  inv[2][2] = (e[0][0] * e[1][1] - e[0][1] * e[1][0]) / det;
  return det;
}
}  // namespace

void Locator::barycentric(std::int64_t t, const Triple& p, std::array<double, 4>& lambda, std::array<double, 12>* gradients) const {
  double inv[3][3];
  edgeInverse(positions_, tetrahedra_, static_cast<std::size_t>(t), 1.0, inv);
  const double* x0 = &positions_[3 * static_cast<std::size_t>(tetrahedra_[4 * static_cast<std::size_t>(t)])];
  const double d[3] = {p[0] - x0[0], p[1] - x0[1], p[2] - x0[2]};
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
    std::array<double, 4> lambda{};
    std::array<double, 12> gradients{};
    barycentric(best.tetrahedron, p, lambda, &gradients);
    const auto face = static_cast<std::size_t>(std::min_element(lambda.begin(), lambda.end()) - lambda.begin());
    const double norm = std::sqrt(gradients[3 * face] * gradients[3 * face] + gradients[3 * face + 1] * gradients[3 * face + 1] + gradients[3 * face + 2] * gradients[3 * face + 2]);
    best.distance = norm > 0 ? -best.least / norm : 0;
    double sum = 0;
    for (auto& l : best.barycentric) { l = std::max(l, 0.0); sum += l; }
    for (auto& l : best.barycentric) l /= sum;
  }
  return best;
}

namespace {
// the barycentric gradients (1/m, [4 x 3]) and the volume (m^3) of tetrahedron t
double gradientsOf(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, std::size_t t, double g[4][3]) {
  double inv[3][3];
  const double det = edgeInverse(positions, tetrahedra, t, 1e-3, inv);   // metres
  for (int r = 0; r < 3; ++r)
    for (int a = 0; a < 3; ++a) g[r + 1][a] = inv[r][a];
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

std::vector<double> readAtPoints(const Locator& locator, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& values, const std::vector<double>& points,
                                 double outsideDistance, std::vector<std::uint8_t>* inside) {
  const std::size_t M = tetrahedra.size() / 4, P = points.size() / 3;
  std::vector<std::uint8_t> usable(M, 1);
  bool any_missing = false;
  for (std::size_t t = 0; t < M; ++t)
    for (int r = 0; r < 4; ++r)
      if (std::isnan(values[static_cast<std::size_t>(tetrahedra[4 * t + static_cast<std::size_t>(r)])])) { usable[t] = 0; any_missing = true; }
  if (!any_missing) usable.clear();
  std::vector<double> out(P, std::numeric_limits<double>::quiet_NaN());
  if (inside) inside->assign(P, 0);
  core::forRanges(static_cast<std::int64_t>(P), core::processThreads(), [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t q = begin; q < end; ++q) {
      const Triple p{points[3 * static_cast<std::size_t>(q)], points[3 * static_cast<std::size_t>(q) + 1], points[3 * static_cast<std::size_t>(q) + 2]};
      const Locator::Found f = locator.locate(p, usable);
      if (f.tetrahedron < 0 || f.distance > outsideDistance + 1e-9) continue;   // outside: NaN (the rounding of a point on a face is below 1e-9 mm)
      if (inside) (*inside)[static_cast<std::size_t>(q)] = 1;
      double v = 0;
      for (int r = 0; r < 4; ++r) v += f.barycentric[static_cast<std::size_t>(r)] * values[static_cast<std::size_t>(tetrahedra[4 * static_cast<std::size_t>(f.tetrahedron) + static_cast<std::size_t>(r)])];
      out[static_cast<std::size_t>(q)] = v;
    }
  });
  return out;
}

std::vector<double> cellCurrents(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& conductivity,
                                 const std::vector<double>& potential, const std::vector<double>& added) {
  const std::size_t M = tetrahedra.size() / 4;
  if (!added.empty() && added.size() != 3 * M) throw std::invalid_argument("cellCurrents: the added gradient integrals are [m x 3], one a tetrahedron");
  std::vector<double> J(3 * M, 0.0);
  for (std::size_t t = 0; t < M; ++t) {
    if (!(conductivity[t] > 0)) continue;
    double g[4][3];
    const double volume = gradientsOf(positions, tetrahedra, t, g);
    for (int a = 0; a < 3; ++a) {
      double d = 0;
      for (int r = 0; r < 4; ++r) d += potential[static_cast<std::size_t>(tetrahedra[4 * t + static_cast<std::size_t>(r)])] * g[r][a];
      if (!added.empty()) d += added[3 * t + static_cast<std::size_t>(a)] / volume;
      J[3 * t + static_cast<std::size_t>(a)] = -conductivity[t] * d;
    }
  }
  return J;
}

// ── the source models
const char* sourceName(Source source) {
  switch (source) {
    case Source::partial_integration: return "partial_integration";
    case Source::saint_venant: return "saint_venant";
    case Source::multipolar_venant: return "multipolar_venant";
    case Source::subtraction: return "subtraction";
  }
  return "";
}
Source sourceOf(const std::string& name) {
  for (const Source s : {Source::partial_integration, Source::saint_venant, Source::multipolar_venant, Source::subtraction})
    if (name == sourceName(s)) return s;
  throw std::invalid_argument("the source model '" + name + "' is none of partial_integration, saint_venant, multipolar_venant, subtraction");
}

VertexStar vertexStar(const std::vector<std::int32_t>& tetrahedra, std::int64_t vertices) {
  VertexStar star;
  star.start.assign(static_cast<std::size_t>(vertices) + 1, 0);
  for (const std::int32_t v : tetrahedra) ++star.start[static_cast<std::size_t>(v) + 1];
  for (std::size_t v = 0; v < static_cast<std::size_t>(vertices); ++v) star.start[v + 1] += star.start[v];
  star.items.resize(tetrahedra.size());
  std::vector<std::int64_t> fill(star.start.begin(), star.start.end() - 1);
  for (std::size_t k = 0; k < tetrahedra.size(); ++k) star.items[static_cast<std::size_t>(fill[static_cast<std::size_t>(tetrahedra[k])]++)] = static_cast<std::int32_t>(k / 4);
  return star;
}

namespace {
const double* point(const std::vector<double>& positions, std::int32_t v) { return &positions[3 * static_cast<std::size_t>(v)]; }
bool sameConductivity(double a, double b) { return std::abs(a - b) <= 1e-9 * std::max(std::abs(a), std::abs(b)); }
}  // namespace

std::vector<double> venantSource(const Locator& locator, const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra,
                                 const std::vector<double>& conductivity, const VertexStar& star, const Triple& position, const Triple& moment, bool multipolar,
                                 const VenantOptions& o) {
  if (!(o.referenceLength > 0)) throw std::invalid_argument("venantSource: the reference length is above 0 (mm)");
  if (o.weightingExponent < 0) throw std::invalid_argument("venantSource: the weighting exponent is 0 or more");
  if (!(o.relaxation >= 0)) throw std::invalid_argument("venantSource: the relaxation is 0 or more");
  if (!multipolar && o.moments < 2) throw std::invalid_argument("venantSource: the moments reach at least order 1 (moments 2 or more)");
  const Locator::Found f = locator.locate(position);
  if (f.tetrahedron < 0 || f.least < -1e-9) throw std::invalid_argument("venantSource: no tetrahedron holds the dipole's position");
  const auto T0 = static_cast<std::size_t>(f.tetrahedron);
  const double sigma0 = conductivity[T0];
  if (!(sigma0 > 0)) throw std::invalid_argument("venantSource: the dipole lies in a tetrahedron that does not conduct");
  // the closest vertex of the dipole's tetrahedron, and the vertices of the tetrahedra around it (of the dipole's conductivity when restricted)
  std::int32_t closest = tetrahedra[4 * T0];
  double best = std::numeric_limits<double>::infinity();
  for (int r = 0; r < 4; ++r) {
    const std::int32_t v = tetrahedra[4 * T0 + static_cast<std::size_t>(r)];
    const double* x = point(positions, v);
    const double d = (x[0] - position[0]) * (x[0] - position[0]) + (x[1] - position[1]) * (x[1] - position[1]) + (x[2] - position[2]) * (x[2] - position[2]);
    if (d < best) { best = d; closest = v; }
  }
  std::vector<std::int32_t> nodes;
  for (std::int64_t q = star.start[static_cast<std::size_t>(closest)]; q < star.start[static_cast<std::size_t>(closest) + 1]; ++q) {
    const auto t = static_cast<std::size_t>(star.items[static_cast<std::size_t>(q)]);
    if (!(conductivity[t] > 0) || (o.restrict && !sameConductivity(conductivity[t], sigma0))) continue;
    for (int r = 0; r < 4; ++r) nodes.push_back(tetrahedra[4 * t + static_cast<std::size_t>(r)]);
  }
  std::sort(nodes.begin(), nodes.end());
  nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
  const auto V = static_cast<Eigen::Index>(nodes.size());
  Eigen::MatrixXd offsets(3, V);   // (x_k - r0) / a
  for (Eigen::Index k = 0; k < V; ++k) {
    const double* x = point(positions, nodes[static_cast<std::size_t>(k)]);
    for (int a = 0; a < 3; ++a) offsets(a, k) = (x[a] - position[static_cast<std::size_t>(a)]) / o.referenceLength;
  }
  const double a_metres = o.referenceLength * 1e-3;
  Eigen::MatrixXd moments;
  Eigen::VectorXd wanted;
  if (multipolar) {   // the multipole expansion to second order: monopole, dipole, the traceless quadrupole
    moments.resize(10, V);
    wanted = Eigen::VectorXd::Zero(10);
    moments.row(0).setOnes();
    for (int a = 0; a < 3; ++a) {
      moments.row(1 + a) = offsets.row(a);
      wanted(1 + a) = moment[static_cast<std::size_t>(a)] / a_metres;
    }
    const Eigen::RowVectorXd squared = offsets.colwise().squaredNorm();
    for (int a = 0; a < 3; ++a) {
      moments.row(4 + a) = 3 * offsets.row(a).cwiseProduct(offsets.row(a)) - squared;
      moments.row(7 + a) = 3 * offsets.row(a).cwiseProduct(offsets.row((a + 1) % 3));
    }
  } else {   // the moments of every exponent below `moments` on each axis (mixed or not)
    std::vector<std::array<int, 3>> exponents;
    for (int i = 0; i < o.moments; ++i)
      for (int j = 0; j < o.moments; ++j)
        for (int k = 0; k < o.moments; ++k)
          if (o.mixedMoments || (i > 0) + (j > 0) + (k > 0) <= 1) exponents.push_back({i, j, k});
    const auto E = static_cast<Eigen::Index>(exponents.size());
    moments.resize(E, V);
    wanted = Eigen::VectorXd::Zero(E);
    for (Eigen::Index e = 0; e < E; ++e) {
      const auto& x = exponents[static_cast<std::size_t>(e)];
      for (Eigen::Index k = 0; k < V; ++k) moments(e, k) = std::pow(offsets(0, k), x[0]) * std::pow(offsets(1, k), x[1]) * std::pow(offsets(2, k), x[2]);
      if (x[0] + x[1] + x[2] == 1) wanted(e) = moment[static_cast<std::size_t>(x[0] == 1 ? 0 : x[1] == 1 ? 1 : 2)] / a_metres;
    }
  }
  Eigen::VectorXd weights(V);
  for (Eigen::Index k = 0; k < V; ++k) weights(k) = std::pow(offsets.col(k).norm(), o.weightingExponent);
  Eigen::MatrixXd system = moments.transpose() * moments;
  system.diagonal() += o.relaxation * weights.cwiseProduct(weights);
  const Eigen::VectorXd charges = system.colPivHouseholderQr().solve(moments.transpose() * wanted);
  std::vector<double> rhs(star.start.size() - 1, 0.0);
  for (Eigen::Index k = 0; k < V; ++k) rhs[static_cast<std::size_t>(nodes[static_cast<std::size_t>(k)])] += charges(k);
  return rhs;
}

Triple triangleInverseSquareIntegral(const Triple& A, const Triple& B, const Triple& C, const Triple& r0) {
  const Eigen::Vector3d x[3] = {{A[0], A[1], A[2]}, {B[0], B[1], B[2]}, {C[0], C[1], C[2]}};
  const Eigen::Vector3d o(r0[0], r0[1], r0[2]);
  Eigen::Vector3d n = (x[1] - x[0]).cross(x[2] - x[0]);
  n.normalize();
  const Eigen::Vector3d a = x[0] - o, b = x[1] - o, c = x[2] - o;
  const double la = a.norm(), lb = b.norm(), lc = c.norm();
  // the signed solid angle (Van Oosterom and Strackee 1983): the integral of n . (x - r0) / |x - r0|^3
  const double angle = 2 * std::atan2(a.dot(b.cross(c)), la * lb * lc + a.dot(b) * lc + a.dot(c) * lb + b.dot(c) * la);
  Eigen::Vector3d out = n * angle;
  // the part in the plane: - the boundary integral of (1 / |x - r0|) times the edge's outward normal in the plane
  const Eigen::Vector3d centre = (x[0] + x[1] + x[2]) / 3;
  const double lengths[3] = {la, lb, lc};
  for (int i = 0; i < 3; ++i) {
    const Eigen::Vector3d& p = x[i];
    const Eigen::Vector3d& q = x[(i + 1) % 3];
    const Eigen::Vector3d e = q - p;
    const double L = e.norm();
    Eigen::Vector3d outward = e.cross(n).normalized();
    if (outward.dot(centre - p) > 0) outward = -outward;
    const double rp = lengths[i], rq = lengths[(i + 1) % 3];
    // log((rp + rq + L) / (rp + rq - L)), with rp + rq - L written without cancellation
    const double sum = rp + rq, gap = (sum * sum - L * L) / (sum + L);
    out -= outward * std::log((sum + L) / gap);
  }
  return {out(0), out(1), out(2)};
}

std::vector<double> unboundedPotential(const std::vector<double>& points, const Triple& r0, const Triple& Q, double sigma) {
  std::vector<double> out(points.size() / 3);
  for (std::size_t p = 0; p < out.size(); ++p) {
    const double d[3] = {(points[3 * p] - r0[0]) * 1e-3, (points[3 * p + 1] - r0[1]) * 1e-3, (points[3 * p + 2] - r0[2]) * 1e-3};
    const double n2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    out[p] = (Q[0] * d[0] + Q[1] * d[1] + Q[2] * d[2]) / (4 * kPi * sigma * n2 * std::sqrt(n2));
  }
  return out;
}

namespace {
// Gauss-Legendre nodes and weights on [0, 1] (Newton on P_n from the Chebyshev guesses)
void gaussLegendre(int n, std::vector<double>& nodes, std::vector<double>& weights) {
  nodes.assign(static_cast<std::size_t>(n), 0);
  weights.assign(static_cast<std::size_t>(n), 0);
  for (int i = 0; i < n; ++i) {
    double x = std::cos(kPi * (i + 0.75) / (n + 0.5)), derivative = 1;
    for (int step = 0; step < 100; ++step) {
      double p0 = 1, p1 = x;
      for (int k = 2; k <= n; ++k) {
        const double p2 = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k;
        p0 = p1;
        p1 = p2;
      }
      if (n == 1) { p1 = x; p0 = 1; }
      derivative = n * (x * p1 - p0) / (x * x - 1);
      const double dx = p1 / derivative;
      x -= dx;
      if (std::abs(dx) < 1e-16) break;
    }
    nodes[static_cast<std::size_t>(i)] = (1 - x) / 2;
    weights[static_cast<std::size_t>(i)] = 1 / ((1 - x * x) * derivative * derivative);   // 2 / ((1 - x^2) P'^2), halved for [0, 1]
  }
}
}  // namespace

namespace {
constexpr int kFaceOf[4][3] = {{1, 2, 3}, {0, 3, 2}, {0, 1, 3}, {0, 2, 1}};   // the face opposite each vertex
// the tetrahedron on the other side of face r (opposite vertex r) of tetrahedron t, or -1
std::int64_t neighbourAcross(const std::vector<std::int32_t>& tetrahedra, const VertexStar& star, std::size_t t, int r) {
  const std::int32_t va = tetrahedra[4 * t + static_cast<std::size_t>(kFaceOf[r][0])], vb = tetrahedra[4 * t + static_cast<std::size_t>(kFaceOf[r][1])],
                     vc = tetrahedra[4 * t + static_cast<std::size_t>(kFaceOf[r][2])];
  for (std::int64_t q = star.start[static_cast<std::size_t>(va)]; q < star.start[static_cast<std::size_t>(va) + 1]; ++q) {
    const auto s = static_cast<std::size_t>(star.items[static_cast<std::size_t>(q)]);
    if (s == t) continue;
    int found = 0;
    for (int k = 0; k < 4; ++k) {
      const std::int32_t w = tetrahedra[4 * s + static_cast<std::size_t>(k)];
      found += (w == vb) + (w == vc);
    }
    if (found == 2) return static_cast<std::int64_t>(s);
  }
  return -1;
}
}  // namespace

SubtractionSource subtractionSource(const Locator& locator, const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra,
                                    const std::vector<double>& conductivity, const VertexStar& star, const Triple& position, const Triple& moment,
                                    int boundaryQuadrature) {
  if (boundaryQuadrature < 1) throw std::invalid_argument("subtractionSource: the boundary quadrature has at least 1 point an axis");
  const Locator::Found f = locator.locate(position);
  if (f.tetrahedron < 0 || f.least < -1e-9) throw std::invalid_argument("subtractionSource: no tetrahedron holds the dipole's position");
  const std::size_t M = tetrahedra.size() / 4;
  SubtractionSource out;
  out.conductivity = conductivity[static_cast<std::size_t>(f.tetrahedron)];
  if (!(out.conductivity > 0)) throw std::invalid_argument("subtractionSource: the dipole lies in a tetrahedron that does not conduct");
  const double sigma = out.conductivity, scale = 1 / (4 * kPi * sigma);
  const Triple r0{position[0] * 1e-3, position[1] * 1e-3, position[2] * 1e-3};
  const auto& kFace = kFaceOf;
  auto metres = [&](std::int32_t v) { const double* x = point(positions, v); return Triple{x[0] * 1e-3, x[1] * 1e-3, x[2] * 1e-3}; };
  // int_T grad u_inf = sum over the faces of n_out int_F u_inf, int_F u_inf = Q . int_F (x - r0) / |x - r0|^3 / (4 pi sigma), exact
  out.gradientIntegrals.assign(3 * M, 0.0);
  // the conductor's boundary faces: (tetrahedron, opposite vertex) with no other conducting tetrahedron on the face
  std::vector<std::uint8_t> boundary(4 * M, 0);
  core::forRanges(static_cast<std::int64_t>(M), core::processThreads(), [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t T = begin; T < end; ++T) {
      const auto t = static_cast<std::size_t>(T);
      if (!(conductivity[t] > 0)) continue;
      Eigen::Vector3d x[4];
      for (int r = 0; r < 4; ++r) { const Triple p = metres(tetrahedra[4 * t + static_cast<std::size_t>(r)]); x[r] = {p[0], p[1], p[2]}; }
      Eigen::Vector3d total = Eigen::Vector3d::Zero();
      for (int r = 0; r < 4; ++r) {
        const Eigen::Vector3d& a = x[kFace[r][0]];
        const Eigen::Vector3d& b = x[kFace[r][1]];
        const Eigen::Vector3d& c = x[kFace[r][2]];
        Eigen::Vector3d normal = (b - a).cross(c - a).normalized();
        if (normal.dot(a - x[r]) < 0) normal = -normal;   // outward: away from the opposite vertex
        const Triple v = triangleInverseSquareIntegral({a(0), a(1), a(2)}, {b(0), b(1), b(2)}, {c(0), c(1), c(2)}, r0);
        total += normal * (scale * (moment[0] * v[0] + moment[1] * v[1] + moment[2] * v[2]));
        // the face on the boundary? no other conducting tetrahedron holds its three vertices
        const std::int64_t other = neighbourAcross(tetrahedra, star, t, r);
        boundary[4 * t + static_cast<std::size_t>(r)] = (other < 0 || !(conductivity[static_cast<std::size_t>(other)] > 0)) ? 1 : 0;
      }
      for (int a = 0; a < 3; ++a) out.gradientIntegrals[3 * t + static_cast<std::size_t>(a)] = total(a);
    }
  });
  // the volume part: sum_T (sigma_inf - sigma_T) (int_T grad u_inf) . grad lambda_i
  out.rhs.assign(star.start.size() - 1, 0.0);
  for (std::size_t t = 0; t < M; ++t) {
    if (!(conductivity[t] > 0) || sameConductivity(conductivity[t], sigma)) continue;
    double g[4][3];
    gradientsOf(positions, tetrahedra, t, g);
    const double* I = &out.gradientIntegrals[3 * t];
    for (int r = 0; r < 4; ++r)
      out.rhs[static_cast<std::size_t>(tetrahedra[4 * t + static_cast<std::size_t>(r)])] += (sigma - conductivity[t]) * (I[0] * g[r][0] + I[1] * g[r][1] + I[2] * g[r][2]);
  }
  // the boundary part: - sigma_inf int_F (n . grad u_inf) lambda_i, a collapsed Gauss rule on each boundary face
  std::vector<double> nodes, weights;
  gaussLegendre(boundaryQuadrature, nodes, weights);
  for (std::size_t t = 0; t < M; ++t)
    for (int r = 0; r < 4; ++r) {
      if (!boundary[4 * t + static_cast<std::size_t>(r)]) continue;
      std::int32_t v[3];
      Eigen::Vector3d x[3];
      for (int k = 0; k < 3; ++k) {
        v[k] = tetrahedra[4 * t + static_cast<std::size_t>(kFace[r][k])];
        const Triple p = metres(v[k]);
        x[k] = {p[0], p[1], p[2]};
      }
      const Triple opposite = metres(tetrahedra[4 * t + static_cast<std::size_t>(r)]);
      Eigen::Vector3d normal = (x[1] - x[0]).cross(x[2] - x[0]);
      const double twice_area = normal.norm();
      normal /= twice_area;
      if (normal.dot(x[0] - Eigen::Vector3d(opposite[0], opposite[1], opposite[2])) < 0) normal = -normal;
      double sums[3] = {0, 0, 0};
      for (std::size_t i = 0; i < nodes.size(); ++i)
        for (std::size_t j = 0; j < nodes.size(); ++j) {
          const double u = nodes[i], w = nodes[j], weight = weights[i] * weights[j] * u * twice_area;
          const Eigen::Vector3d at = x[0] + u * (x[1] - x[0]) + u * w * (x[2] - x[1]);
          const Eigen::Vector3d d = at - Eigen::Vector3d(r0[0], r0[1], r0[2]);
          const double n2 = d.squaredNorm(), n1 = std::sqrt(n2);
          const Eigen::Vector3d Q(moment[0], moment[1], moment[2]);
          const Eigen::Vector3d gradient = scale * (Q / (n2 * n1) - 3 * Q.dot(d) * d / (n2 * n2 * n1));
          const double flux = normal.dot(gradient) * weight;
          sums[0] += flux * (1 - u);
          sums[1] += flux * u * (1 - w);
          sums[2] += flux * u * w;
        }
      for (int k = 0; k < 3; ++k) out.rhs[static_cast<std::size_t>(v[k])] -= sigma * sums[k];
    }
  return out;
}

CurrentElements currentElements(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& current) {
  const std::size_t M = tetrahedra.size() / 4;
  if (current.size() != 3 * M) throw std::invalid_argument("currentElements: a current [m x 3], one a tetrahedron");
  // each tetrahedron's current element vol J (A.m) and centroid (m), once; the ones without current left out
  std::vector<double> element, centre, corners, size;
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
    double longest = 0;
    for (int r = 0; r < 4; ++r) {
      const double* x = &positions[3 * static_cast<std::size_t>(tetrahedra[4 * t + static_cast<std::size_t>(r)])];
      for (int a = 0; a < 3; ++a) corners.push_back(x[a] * 1e-3);
      for (int q = r + 1; q < 4; ++q) {
        const double* y = &positions[3 * static_cast<std::size_t>(tetrahedra[4 * t + static_cast<std::size_t>(q)])];
        longest = std::max(longest, std::sqrt((x[0] - y[0]) * (x[0] - y[0]) + (x[1] - y[1]) * (x[1] - y[1]) + (x[2] - y[2]) * (x[2] - y[2])) * 1e-3);
      }
    }
    size.push_back(longest);
  }
  return {std::move(element), std::move(centre), std::move(corners), std::move(size)};
}

Triple tetrahedronInverseSquareIntegral(const double* corners, const Triple& r0) {
  const Eigen::Vector3d x[4] = {{corners[0], corners[1], corners[2]}, {corners[3], corners[4], corners[5]}, {corners[6], corners[7], corners[8]}, {corners[9], corners[10], corners[11]}};
  const Eigen::Vector3d o(r0[0], r0[1], r0[2]);
  double longest = 0;
  for (int i = 0; i < 4; ++i) for (int j = i + 1; j < 4; ++j) longest = std::max(longest, (x[i] - x[j]).norm());
  Eigen::Vector3d out = Eigen::Vector3d::Zero();
  for (int skip = 0; skip < 4; ++skip) {   // the face opposite each corner
    int f[3], k = 0;
    for (int i = 0; i < 4; ++i) if (i != skip) f[k++] = i;
    Eigen::Vector3d n = (x[f[1]] - x[f[0]]).cross(x[f[2]] - x[f[0]]).normalized();
    if (n.dot(x[skip] - x[f[0]]) > 0) n = -n;   // outward: away from the opposite corner
    const double h = n.dot(x[f[0]] - o);
    if (std::abs(h) <= 1e-12 * longest) continue;   // r0 in the face's plane: the face adds nothing (x . n = 0 on it)
    const Triple K = triangleInverseSquareIntegral({x[f[0]](0), x[f[0]](1), x[f[0]](2)}, {x[f[1]](0), x[f[1]](1), x[f[1]](2)}, {x[f[2]](0), x[f[2]](1), x[f[2]](2)}, r0);
    out += h * Eigen::Vector3d(K[0], K[1], K[2]);
  }
  return {out(0), out(1), out(2)};
}

std::vector<double> fieldOfElements(const CurrentElements& elements, const std::vector<double>& points, double permeability, double exactWithin) {
  const std::vector<double>& element = elements.element;
  const std::vector<double>& centre = elements.centre;
  const std::size_t P = points.size() / 3;
  const std::size_t E = element.size() / 3;
  const std::size_t T = exactWithin > 0 ? elements.size.size() : 0;   // the tetrahedra (the first elements), which may be summed in closed form
  if (elements.corners.size() != 12 * elements.size.size() || elements.size.size() > E) throw std::invalid_argument("fieldOfElements: corners [T x 12] and sizes [T] of the first T elements");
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
            const double d2n = d0 * d0 + d1 * d1 + d2 * d2;
            if (e < T) {
              const double reach = exactWithin * elements.size[e];
              if (d2n < reach * reach) {   // near: the uniform current's field in closed form, J x int_T (r - x) / |r - x|^3 dV = -(I / vol) x int_T (x - r) / |x - r|^3 dV
                const double* c = &elements.corners[12 * e];
                const Eigen::Vector3d a(c[0], c[1], c[2]), b(c[3], c[4], c[5]), cc(c[6], c[7], c[8]), dd(c[9], c[10], c[11]);
                const double volume = std::abs((b - a).dot((cc - a).cross(dd - a))) / 6;
                const Triple V = tetrahedronInverseSquareIntegral(c, {r[0], r[1], r[2]});
                const double s0 = -I[0] / volume, s1 = -I[1] / volume, s2 = -I[2] / volume;
                b0 += s1 * V[2] - s2 * V[1];
                b1 += s2 * V[0] - s0 * V[2];
                b2 += s0 * V[1] - s1 * V[0];
                continue;
              }
            }
            const double inv3 = 1 / (d2n * std::sqrt(d2n));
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

NearLists nearTetrahedra(const CurrentElements& elements, const std::vector<double>& points, double radius) {
  if (!(radius > 0) || points.size() % 3 != 0) throw std::invalid_argument("nearTetrahedra: a radius above 0 and points [P x 3]");
  const std::size_t T = elements.size.size(), P = points.size() / 3;
  NearLists near;
  near.start.assign(P + 1, 0);
  if (T == 0 || P == 0) return near;
  // the centroids bucketed on a grid of cell `radius`
  double low[3] = {1e300, 1e300, 1e300}, high[3] = {-1e300, -1e300, -1e300};
  for (std::size_t e = 0; e < T; ++e)
    for (int a = 0; a < 3; ++a) { low[a] = std::min(low[a], elements.centre[3 * e + a]); high[a] = std::max(high[a], elements.centre[3 * e + a]); }
  std::int64_t counts[3];
  for (int a = 0; a < 3; ++a) counts[a] = static_cast<std::int64_t>(std::floor((high[a] - low[a]) / radius)) + 1;
  const auto cell_of = [&](const double* x, std::int64_t* c) {
    for (int a = 0; a < 3; ++a) c[a] = static_cast<std::int64_t>(std::floor((x[a] - low[a]) / radius));
  };
  const auto index = [&](const std::int64_t* c) { return (c[0] * counts[1] + c[1]) * counts[2] + c[2]; };
  std::vector<std::int64_t> bucket_start(static_cast<std::size_t>(counts[0] * counts[1] * counts[2]) + 1, 0);
  std::vector<std::int64_t> cell_of_element(T);
  for (std::size_t e = 0; e < T; ++e) {
    std::int64_t c[3];
    cell_of(&elements.centre[3 * e], c);
    for (int a = 0; a < 3; ++a) c[a] = std::clamp<std::int64_t>(c[a], 0, counts[a] - 1);
    cell_of_element[e] = index(c);
    ++bucket_start[static_cast<std::size_t>(cell_of_element[e]) + 1];
  }
  for (std::size_t b = 1; b < bucket_start.size(); ++b) bucket_start[b] += bucket_start[b - 1];
  std::vector<std::int32_t> bucket(T);
  {
    std::vector<std::int64_t> fill(bucket_start.begin(), bucket_start.end() - 1);
    for (std::size_t e = 0; e < T; ++e) bucket[static_cast<std::size_t>(fill[static_cast<std::size_t>(cell_of_element[e])]++)] = static_cast<std::int32_t>(e);
  }
  std::vector<std::vector<std::int32_t>> lists(P);
  const double r2 = radius * radius;
  core::forRanges(static_cast<std::int64_t>(P), core::processThreads(), [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t q = begin; q < end; ++q) {
      const double x[3] = {points[3 * static_cast<std::size_t>(q)] * 1e-3, points[3 * static_cast<std::size_t>(q) + 1] * 1e-3, points[3 * static_cast<std::size_t>(q) + 2] * 1e-3};
      std::int64_t c[3];
      cell_of(x, c);
      auto& list = lists[static_cast<std::size_t>(q)];
      for (std::int64_t i = c[0] - 1; i <= c[0] + 1; ++i)
        for (std::int64_t j = c[1] - 1; j <= c[1] + 1; ++j)
          for (std::int64_t k = c[2] - 1; k <= c[2] + 1; ++k) {
            if (i < 0 || j < 0 || k < 0 || i >= counts[0] || j >= counts[1] || k >= counts[2]) continue;
            const std::int64_t at[3] = {i, j, k};
            const std::int64_t b = index(at);
            for (std::int64_t n = bucket_start[static_cast<std::size_t>(b)]; n < bucket_start[static_cast<std::size_t>(b) + 1]; ++n) {
              const std::size_t e = static_cast<std::size_t>(bucket[static_cast<std::size_t>(n)]);
              const double d0 = x[0] - elements.centre[3 * e], d1 = x[1] - elements.centre[3 * e + 1], d2 = x[2] - elements.centre[3 * e + 2];
              if (d0 * d0 + d1 * d1 + d2 * d2 < r2) list.push_back(static_cast<std::int32_t>(e));
            }
          }
      std::sort(list.begin(), list.end());
    }
  });
  for (std::size_t q = 0; q < P; ++q) near.start[q + 1] = near.start[q] + static_cast<std::int64_t>(lists[q].size());
  near.items.reserve(static_cast<std::size_t>(near.start[P]));
  for (const auto& list : lists) near.items.insert(near.items.end(), list.begin(), list.end());
  return near;
}

std::vector<double> fieldOfListedTetrahedra(const CurrentElements& elements, const std::vector<double>& points, const NearLists& near, double permeability) {
  const std::size_t P = points.size() / 3;
  if (near.start.size() != P + 1) throw std::invalid_argument("fieldOfListedTetrahedra: one list a point");
  if (elements.corners.size() != 12 * elements.size.size()) throw std::invalid_argument("fieldOfListedTetrahedra: corners [T x 12] of the tetrahedra");
  for (const std::int32_t e : near.items)
    if (e < 0 || static_cast<std::size_t>(e) >= elements.size.size()) throw std::invalid_argument("fieldOfListedTetrahedra: a listed element is not a tetrahedron");
  std::vector<double> B(3 * P, 0.0);
  const double scale = permeability / (4 * kPi);
  core::forRanges(static_cast<std::int64_t>(P), core::processThreads(), [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t q = begin; q < end; ++q) {
      const Triple r{points[3 * static_cast<std::size_t>(q)] * 1e-3, points[3 * static_cast<std::size_t>(q) + 1] * 1e-3, points[3 * static_cast<std::size_t>(q) + 2] * 1e-3};
      double b0 = 0, b1 = 0, b2 = 0;
      for (std::int64_t k = near.start[static_cast<std::size_t>(q)]; k < near.start[static_cast<std::size_t>(q) + 1]; ++k) {
        const std::size_t e = static_cast<std::size_t>(near.items[static_cast<std::size_t>(k)]);
        const double* c = &elements.corners[12 * e];
        const double* I = &elements.element[3 * e];
        const Eigen::Vector3d a(c[0], c[1], c[2]), b(c[3], c[4], c[5]), cc(c[6], c[7], c[8]), dd(c[9], c[10], c[11]);
        const double volume = std::abs((b - a).dot((cc - a).cross(dd - a))) / 6;
        const Triple V = tetrahedronInverseSquareIntegral(c, r);
        const double s0 = -I[0] / volume, s1 = -I[1] / volume, s2 = -I[2] / volume;
        b0 += s1 * V[2] - s2 * V[1];
        b1 += s2 * V[0] - s0 * V[2];
        b2 += s0 * V[1] - s1 * V[0];
      }
      B[3 * static_cast<std::size_t>(q)] = scale * b0;
      B[3 * static_cast<std::size_t>(q) + 1] = scale * b1;
      B[3 * static_cast<std::size_t>(q) + 2] = scale * b2;
    }
  });
  return B;
}

std::vector<double> cellCurrentField(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& current,
                                     const std::vector<double>& points, double permeability, double exactWithin) {
  if (current.size() != 3 * (tetrahedra.size() / 4)) throw std::invalid_argument("cellCurrentField: a current [m x 3], one a tetrahedron");
  return fieldOfElements(currentElements(positions, tetrahedra, current), points, permeability, exactWithin);
}

CurrentElements unboundedCurrentElements(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& conductivity,
                                         const VertexStar& star, const Triple& position, const Triple& moment, double sigma, int quadrature) {
  if (quadrature < 1) throw std::invalid_argument("unboundedCurrentField: the quadrature has at least 1 point an axis");
  if (!(sigma > 0)) throw std::invalid_argument("unboundedCurrentField: the unbounded conductivity is above 0");
  const std::size_t M = tetrahedra.size() / 4;
  const Eigen::Vector3d r0(position[0] * 1e-3, position[1] * 1e-3, position[2] * 1e-3), Q(moment[0], moment[1], moment[2]);
  // the faces where the conductivity jumps, each once (from the side of the greater conductivity, or the lower index when both conduct): its quadrature points
  // (m), each point's weight times the jump and u_inf there, and the face's normal out of that side
  // each an element: at a quadrature point, the moment -(sigma_t - sigma_s) w u_inf n_t
  std::vector<double> nodes, weights, fine_nodes, fine_weights;
  gaussLegendre(quadrature, nodes, weights);
  gaussLegendre(4 * quadrature, fine_nodes, fine_weights);
  CurrentElements elements;
  for (std::size_t t = 0; t < M; ++t) {
    if (!(conductivity[t] > 0)) continue;
    for (int r = 0; r < 4; ++r) {
      const std::int64_t other = neighbourAcross(tetrahedra, star, t, r);
      const double sigma_other = other < 0 ? 0 : std::max(0.0, conductivity[static_cast<std::size_t>(other)]);
      if (sameConductivity(sigma_other, conductivity[t])) continue;
      if (sigma_other > 0 && static_cast<std::size_t>(other) < t) continue;   // counted from the other side
      const double jump = conductivity[t] - sigma_other;
      Eigen::Vector3d x[3];
      for (int k = 0; k < 3; ++k) {
        const double* p = point(positions, tetrahedra[4 * t + static_cast<std::size_t>(kFaceOf[r][k])]);
        x[k] = Eigen::Vector3d(p[0], p[1], p[2]) * 1e-3;
      }
      const double* q = point(positions, tetrahedra[4 * t + static_cast<std::size_t>(r)]);
      Eigen::Vector3d normal = (x[1] - x[0]).cross(x[2] - x[0]);
      const double twice_area = normal.norm();
      normal /= twice_area;
      if (normal.dot(x[0] - Eigen::Vector3d(q[0], q[1], q[2]) * 1e-3) < 0) normal = -normal;
      const double longest = std::max({(x[1] - x[0]).norm(), (x[2] - x[1]).norm(), (x[0] - x[2]).norm()});
      const double distance = std::min({(x[0] - r0).norm(), (x[1] - r0).norm(), (x[2] - r0).norm(), ((x[0] + x[1] + x[2]) / 3 - r0).norm()});
      const bool fine = distance < 3 * longest;
      const auto& n = fine ? fine_nodes : nodes;
      const auto& w = fine ? fine_weights : weights;
      for (std::size_t i = 0; i < n.size(); ++i)
        for (std::size_t j = 0; j < n.size(); ++j) {
          const double u = n[i], v = n[j], weight = w[i] * w[j] * u * twice_area;
          const Eigen::Vector3d at = x[0] + u * (x[1] - x[0]) + u * v * (x[2] - x[1]);
          const Eigen::Vector3d d = at - r0;
          const double unbounded = Q.dot(d) / (4 * kPi * sigma * std::pow(d.norm(), 3));
          const Eigen::Vector3d element = normal * (-jump * weight * unbounded);
          elements.element.insert(elements.element.end(), {element(0), element(1), element(2)});
          elements.centre.insert(elements.centre.end(), {at(0), at(1), at(2)});
        }
    }
  }
  return elements;
}

std::vector<double> unboundedCurrentField(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& conductivity,
                                          const VertexStar& star, const Triple& position, const Triple& moment, double sigma, const std::vector<double>& points,
                                          double permeability, int quadrature) {
  // B(r) = mu_0 / (4 pi) sum over the elements of (n w (-jump) u_inf) x (r - r') / |r - r'|^3
  return fieldOfElements(unboundedCurrentElements(positions, tetrahedra, conductivity, star, position, moment, sigma, quadrature), points, permeability, 0);   // points: interface elements
}

Conduction conduct(const std::vector<double>& positions, const std::vector<std::int32_t>& tetrahedra, const std::vector<double>& conductivity, const Triple& position, const Triple& moment,
                   const ConductionOptions& options) {
  const auto vertices = static_cast<std::int64_t>(positions.size() / 3);
  const Eigen::SparseMatrix<double> K = stiffness(positions, tetrahedra, conductivity);
  const Locator locator(positions, tetrahedra);
  Conduction out;
  std::vector<double> gradientIntegrals;
  double unboundedConductivity = 0;
  if (options.source == Source::partial_integration) {
    out.sourceDensity = dipoleSource(locator, tetrahedra, vertices, position, moment);
  } else if (options.source == Source::subtraction) {
    SubtractionSource made = subtractionSource(locator, positions, tetrahedra, conductivity, vertexStar(tetrahedra, vertices), position, moment, options.boundaryQuadrature);
    out.sourceDensity = std::move(made.rhs);
    gradientIntegrals = std::move(made.gradientIntegrals);
    unboundedConductivity = made.conductivity;
  } else {
    out.sourceDensity = venantSource(locator, positions, tetrahedra, conductivity, vertexStar(tetrahedra, vertices), position, moment, options.source == Source::multipolar_venant, options.venant);
  }
  ConductionSolution solved = solveStiffness(K, out.sourceDensity, options.tolerance, options.maxIterations);
  out.current = cellCurrents(positions, tetrahedra, conductivity, solved.potential, gradientIntegrals);
  if (options.source == Source::subtraction) {
    out.correction = cellCurrents(positions, tetrahedra, conductivity, solved.potential);
    const std::vector<double> unbounded = unboundedPotential(positions, position, moment, unboundedConductivity);   // phi = u_inf + w on the conductor's vertices
    for (std::size_t v = 0; v < unbounded.size(); ++v)
      if (!std::isnan(solved.potential[v])) solved.potential[v] += unbounded[v];
  }
  out.potential = std::move(solved.potential);
  out.iterations = solved.iterations;
  out.relativeResidual = solved.relativeResidual;
  out.conductorVertices = solved.conductorVertices;
  return out;
}

}  // namespace nxr::geometry::volume_conduction
