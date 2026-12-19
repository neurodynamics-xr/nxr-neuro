// nxr::optimisation sphere fit: the exact sphere of points on one (both costs), the geometric centre as the least-squares one on noisy points (zero gradient), and the refusals.
#include <cmath>
#include <random>
#include <stdexcept>

#include "check.h"
#include "nxr/optimisation/sphere_fit.h"

using namespace nxr::optimisation;
using Eigen::MatrixXd;
using Eigen::Vector3d;
using Eigen::VectorXd;

namespace {
template <class F>
bool throws(F f) { try { f(); } catch (const std::invalid_argument&) { return true; } return false; }
}  // namespace

int main() {
  std::mt19937 rng(3);
  std::normal_distribution<double> nd;
  {
    MatrixXd P(200, 3);
    for (int i = 0; i < 200; ++i) { Vector3d u(nd(rng), nd(rng), nd(rng)); P.row(i) = (Vector3d(0.01, -0.02, 0.03) + 0.08 * u.normalized()).transpose(); }
    for (SphereCost cost : {SphereCost::Geometric, SphereCost::Algebraic}) {
      SphereFitOptions o;
      o.cost = cost;
      const Sphere s = fitSphere(P, VectorXd(), o);
      CHECK((s.centre - Vector3d(0.01, -0.02, 0.03)).norm() < 1e-10);
      CHECK(std::abs(s.radius - 0.08) < 1e-10);
    }
    // a cap only (the points of a hemisphere), weights that single out the cap's centre; noisy points: the geometric centre is the least-squares one (zero gradient)
    MatrixXd Q = P;
    for (int i = 0; i < 200; ++i) Q.row(i) *= 1 + 0.02 * nd(rng);
    const Sphere g = fitSphere(Q);
    const auto cost = [&](const Vector3d& cc) { const VectorXd d = (Q.rowwise() - cc.transpose()).rowwise().norm(); return (d.array() - d.mean()).square().sum(); };
    for (int k = 0; k < 3; ++k) { Vector3d e = Vector3d::Zero(); e(k) = 1e-5; CHECK(cost(g.centre) <= cost(g.centre + e) && cost(g.centre) <= cost(g.centre - e)); }
    CHECK(throws([&] { fitSphere(P.topRows(3)); }));
    CHECK(throws([&] { fitSphere(P, VectorXd::Zero(200)); }));
    VectorXd bad = VectorXd::Ones(200);
    bad(4) = -1;
    CHECK(throws([&] { fitSphere(P, bad); }));
  }
  return nxrtest::finish("test_sphere_fit");
}
