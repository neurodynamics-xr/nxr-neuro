// nxr::meeg — the overlapping spheres fitted to a head surface (docs/specs/2026-11-10-neuro-forward-inverse.md, section 8).
// Pure: arrays in, arrays out; Eigen only. The least-squares sphere fit is the optimisation toolbox's (nxr/optimisation/sphere_fit.h).
#pragma once
#include <Eigen/Dense>
#include <vector>

#include "nxr/optimisation/sphere_fit.h"

namespace nxr::meeg {

// The overlapping spheres of Huang, Mosher & Leahy (1999): one sphere per sensor, fitted to the head surface points with weights that fall with the distance to the sensor.
// ACCURACY: up to 3.4% from Brainstorm's bst_os (max-norm gain difference on the synthetic parity case); its fit needs a realistic-head (BEM) lead field; to be revisited when a BEM exists.
struct SensorSphereOptions {
  double weightExponent = 4;      // w_i = sum over the sensor's points k of |weight_k| d_ik^(-p): p = 4. Chosen on the reference's output (spheres of 13 synthetic sensors, p from 1 to 8:
                                  // the smallest gain mismatch is at p = 4); the reference's own weighting is not published in a form that reproduces its spheres exactly (spec section 8)
  optimisation::SphereFitOptions fit;
};
// `sensorPoints` [P x 3] with `sensorWeights` [P] and `sensorChannel` [P] (the channel each point belongs to, 0..channels-1); returns one sphere per channel.
// A channel without a point gets the sphere fitted with uniform weights. std::invalid_argument for sizes that disagree or a point on a surface vertex.
std::vector<optimisation::Sphere> sensorSpheres(const Eigen::MatrixXd& surface, const Eigen::MatrixXd& sensorPoints, const Eigen::VectorXd& sensorWeights, const std::vector<int>& sensorChannel,
                                  int channels, const SensorSphereOptions& opt = {});

}  // namespace nxr::meeg
