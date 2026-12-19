// nxr::optimisation — a sphere fitted to points by least squares (the geometric cost minimised with the Nelder-Mead simplex, fminsearch.h; the algebraic cost in closed form).
// Pure: arrays in, arrays out; Eigen only. Layer 0, in the core library with the minimiser it uses.
#pragma once
#include <Eigen/Dense>

#include "nxr/optimisation/fminsearch.h"

namespace nxr::optimisation {

struct Sphere {
  Eigen::Vector3d centre = Eigen::Vector3d::Zero();
  double radius = 0;
};

// The cost a sphere fit minimises, over the points x_i with weights w_i.
enum class SphereCost {
  Geometric,   // sum w_i (|x_i - c| - R)^2: the distances to the sphere, R the weighted mean distance for the centre c
  Algebraic    // sum w_i (|x_i|^2 - 2 c.x_i - k)^2, R^2 = k + |c|^2: linear, closed form (the start of the geometric fit)
};
struct SphereFitOptions {
  SphereCost cost = SphereCost::Geometric;
  NelderMeadOptions minimiser = []{ NelderMeadOptions o; o.zeroStep = 0.05; return o; }();   // the centre is searched in units of the points' rms spread about their mean
};

// The sphere fitted to the points [n x 3] (weights [n], default all 1; non-negative). std::invalid_argument for fewer than 4 points, a NaN, a negative or
// all-zero weight, or weights of the wrong length.
Sphere fitSphere(const Eigen::MatrixXd& points, const Eigen::VectorXd& weights = Eigen::VectorXd(), const SphereFitOptions& opt = {});

}  // namespace nxr::optimisation
