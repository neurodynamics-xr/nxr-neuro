#include "nxr/geometry/lattice_pointwise.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include <Eigen/Dense>

#include "nxr/geometry/riesz.h"

namespace nxr::geometry::lattice_pointwise {

SymmetricEigen symmetricEigen(const std::array<std::vector<double>, 6>& h, std::int64_t voxels) {
  if (voxels < 0) throw std::invalid_argument("symmetricEigen: a count of voxels, not " + std::to_string(voxels));
  const std::size_t n = static_cast<std::size_t>(voxels);
  for (const auto& c : h)
    if (c.size() != n) throw std::invalid_argument("symmetricEigen: six components of " + std::to_string(n) + " voxels each");
  SymmetricEigen out;
  out.largest.resize(n);
  out.middle.resize(n);
  out.smallest.resize(n);
  out.direction.resize(3 * n);
  for (std::size_t i = 0; i < n; ++i) {
    Eigen::Matrix3d m;
    m << h[0][i], h[3][i], h[4][i], h[3][i], h[1][i], h[5][i], h[4][i], h[5][i], h[2][i];
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver;
    solver.compute(m);   // ascending: the iterative solver, not computeDirect, whose closed formula loses half the digits where eigenvalues repeat (a sheet's Hessian has two near zero)
    out.smallest[i] = solver.eigenvalues()(0);
    out.middle[i] = solver.eigenvalues()(1);
    out.largest[i] = solver.eigenvalues()(2);
    Eigen::Vector3d d = solver.eigenvectors().col(2);
    for (int a = 0; a < 3; ++a)
      if (std::abs(d(a)) > 1e-12) {
        if (d(a) < 0) d = -d;
        break;
      }
    for (int a = 0; a < 3; ++a) out.direction[3 * i + static_cast<std::size_t>(a)] = d(a);
  }
  return out;
}

LevelArgmax argmaxLevels(const std::vector<double>& score, std::int64_t voxels, const std::vector<double>& values, bool logarithmic) {
  const std::size_t L = values.size();
  if (L == 0) throw std::invalid_argument("argmaxLevels: at least one level");
  if (voxels < 0 || score.size() != static_cast<std::size_t>(voxels) * L) throw std::invalid_argument("argmaxLevels: a score of " + std::to_string(voxels) + " voxels and " + std::to_string(L) + " levels each");
  std::vector<double> axis(L);
  for (std::size_t l = 0; l < L; ++l) {
    if (logarithmic && !(values[l] > 0)) throw std::invalid_argument("argmaxLevels: a logarithmic level axis holds values above 0");
    axis[l] = logarithmic ? std::log(values[l]) : values[l];
  }
  LevelArgmax out;
  const std::size_t n = static_cast<std::size_t>(voxels);
  out.best.resize(n);
  out.level.resize(n);
  out.index.resize(n);
  for (std::size_t v = 0; v < n; ++v) {
    const double* s = &score[v * L];
    std::size_t at = 0;
    for (std::size_t l = 1; l < L; ++l)
      if (s[l] > s[at]) at = l;
    double position = axis[at];
    if (at > 0 && at + 1 < L) {
      const double lo = s[at - 1], hi = s[at + 1], den = lo - 2 * s[at] + hi;
      if (den < 0) {
        const double shift = std::max(-0.5, std::min(0.5, 0.5 * (lo - hi) / den));
        position = axis[at] + shift * (shift < 0 ? axis[at] - axis[at - 1] : axis[at + 1] - axis[at]);
      }
    }
    out.best[v] = s[at];
    out.index[v] = static_cast<std::int32_t>(at);
    out.level[v] = logarithmic ? std::exp(position) : position;
  }
  return out;
}

Monogenic monogenic(const std::vector<double>& even, const std::array<std::vector<double>, 3>& odd, std::int64_t voxels, std::int64_t levels) {
  if (voxels < 0 || levels < 1) throw std::invalid_argument("monogenic: voxels and at least one level");
  const std::size_t n = static_cast<std::size_t>(voxels), L = static_cast<std::size_t>(levels);
  if (even.size() != n * L) throw std::invalid_argument("monogenic: an even part of " + std::to_string(voxels) + " voxels and " + std::to_string(levels) + " levels");
  for (const auto& o : odd)
    if (o.size() != n * L) throw std::invalid_argument("monogenic: three odd parts the size of the even part");
  Eigen::MatrixXd f(voxels, levels), R(3 * voxels, levels);
  Eigen::MatrixXcd fc(voxels, levels), Rc(3 * voxels, levels);
  for (std::size_t v = 0; v < n; ++v)
    for (std::size_t l = 0; l < L; ++l) {
      f(v, l) = even[v * L + l];
      fc(v, l) = even[v * L + l];
      for (std::size_t a = 0; a < 3; ++a) {
        R(3 * v + a, l) = odd[a][v * L + l];
        Rc(3 * v + a, l) = odd[a][v * L + l];
      }
    }
  const Eigen::MatrixXd A = nxr::spectral::amplitude(fc, 1, Rc, 3), P = nxr::spectral::phase(f, R), O = nxr::spectral::orientation(R);
  Monogenic out;
  out.amplitude.resize(n * L);
  out.phase.resize(n * L);
  for (auto& o : out.orientation) o.resize(n * L);
  for (std::size_t v = 0; v < n; ++v)
    for (std::size_t l = 0; l < L; ++l) {
      out.amplitude[v * L + l] = A(v, l);
      out.phase[v * L + l] = P(v, l);
      for (std::size_t a = 0; a < 3; ++a) out.orientation[a][v * L + l] = O(3 * v + a, l);
    }
  return out;
}

}  // namespace nxr::geometry::lattice_pointwise
