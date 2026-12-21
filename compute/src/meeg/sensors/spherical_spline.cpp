// nxr::meeg — the spherical spline (include/nxr/meeg/sensors/spherical_spline.h).
#include "nxr/meeg/sensors/spherical_spline.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "nxr/optimisation/sphere_fit.h"

namespace nxr::meeg {
namespace {

using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// the points about `centre` on the unit sphere, [n x 3]
RowMatrix unitPoints(const std::vector<double>& p, const std::array<double, 3>& centre, const char* what) {
  const Eigen::Index n = static_cast<Eigen::Index>(p.size() / 3);
  RowMatrix u(n, 3);
  for (Eigen::Index i = 0; i < n; ++i) {
    const double x = p[3 * i] - centre[0], y = p[3 * i + 1] - centre[1], z = p[3 * i + 2] - centre[2];
    const double r = std::sqrt(x * x + y * y + z * z);
    if (!(r > 0)) throw std::invalid_argument(std::string("sphericalSplineMatrix: a ") + what + " point is at the centre of the sphere");
    u.row(i) << x / r, y / r, z / r;
  }
  return u;
}

// the kernel g at every cosine in `cosines` (in place): the Legendre series by the three-term recurrence, (n + 1) P_{n+1} = (2n + 1) x P_n - n P_{n-1}
void kernel(RowMatrix& cosines, double stiffness, int terms) {
  std::vector<double> gain(static_cast<std::size_t>(terms) + 1, 0.0);
  for (int n = 1; n <= terms; ++n) gain[static_cast<std::size_t>(n)] = (2.0 * n + 1.0) / (std::pow(static_cast<double>(n), stiffness) * std::pow(n + 1.0, stiffness) * 4.0 * M_PI);
  for (Eigen::Index k = 0; k < cosines.size(); ++k) {
    const double x = std::min(1.0, std::max(-1.0, cosines.data()[k]));
    double previous = 1.0, current = x, sum = gain[1] * current;   // P_0, P_1
    for (int n = 1; n < terms; ++n) {
      const double next = ((2.0 * n + 1.0) * x * current - n * previous) / (n + 1.0);
      previous = current;
      current = next;
      sum += gain[static_cast<std::size_t>(n) + 1] * current;
    }
    cosines.data()[k] = sum;
  }
}

}  // namespace

std::vector<double> sphericalSplineMatrix(const std::vector<double>& sensors, const std::vector<double>& targets, const SphericalSplineOptions& o) {
  if (sensors.size() % 3 != 0 || targets.size() % 3 != 0) throw std::invalid_argument("sphericalSplineMatrix: points are [n x 3]");
  const Eigen::Index S = static_cast<Eigen::Index>(sensors.size() / 3), T = static_cast<Eigen::Index>(targets.size() / 3);
  if (S < 4) throw std::invalid_argument("sphericalSplineMatrix: a spline needs at least 4 sensors");
  if (!(o.stiffness > 0) || o.legendreTerms < 1 || !(o.regularization >= 0)) throw std::invalid_argument("sphericalSplineMatrix: stiffness above 0, at least 1 Legendre term, regularization not below 0");
  for (const auto* v : {&sensors, &targets})
    for (const double x : *v) if (!std::isfinite(x)) throw std::invalid_argument("sphericalSplineMatrix: the points are finite numbers");

  std::array<double, 3> centre{};
  if (o.centre) centre = *o.centre;
  else {
    Eigen::MatrixXd p(S, 3);
    for (Eigen::Index i = 0; i < S; ++i) p.row(i) << sensors[3 * i], sensors[3 * i + 1], sensors[3 * i + 2];
    const auto sphere = nxr::optimisation::fitSphere(p);
    centre = {sphere.centre[0], sphere.centre[1], sphere.centre[2]};
  }
  const RowMatrix from = unitPoints(sensors, centre, "sensor"), to = unitPoints(targets, centre, "target");

  RowMatrix gFrom = from * from.transpose(), gTo = to * from.transpose();
  kernel(gFrom, o.stiffness, o.legendreTerms);
  kernel(gTo, o.stiffness, o.legendreTerms);
  Eigen::MatrixXd system = Eigen::MatrixXd::Zero(S + 1, S + 1);
  system.topLeftCorner(S, S) = gFrom;
  system.topLeftCorner(S, S).diagonal().array() += o.regularization;
  system.topRightCorner(S, 1).setOnes();
  system.bottomLeftCorner(1, S).setOnes();
  // W = [G_to 1] system^-1 (first S columns); the system is symmetric, so system W^T = [G_to 1]^T
  Eigen::MatrixXd rhs(S + 1, T);
  rhs.topRows(S) = gTo.transpose();
  rhs.bottomRows(1).setOnes();
  const Eigen::MatrixXd solved = system.partialPivLu().solve(rhs);   // [S + 1 x T]
  const RowMatrix w = solved.topRows(S).transpose();                  // [T x S]
  return std::vector<double>(w.data(), w.data() + w.size());
}

}  // namespace nxr::meeg
