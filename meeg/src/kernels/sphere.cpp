#include "nxr/meeg/kernels/sphere.h"

#include <cmath>
#include <stdexcept>

namespace nxr::meeg {

using Eigen::MatrixXd;
using Eigen::Vector3d;
using Eigen::VectorXd;

std::vector<optimisation::Sphere> sensorSpheres(const MatrixXd& surface, const MatrixXd& sensorPoints, const VectorXd& sensorWeights, const std::vector<int>& sensorChannel, int channels,
                                  const SensorSphereOptions& opt) {
  const Eigen::Index P = sensorPoints.rows();
  if (sensorPoints.cols() != 3 || sensorWeights.size() != P || static_cast<Eigen::Index>(sensorChannel.size()) != P)
    throw std::invalid_argument("sensorSpheres: points, weights and channels do not match");
  std::vector<optimisation::Sphere> out;
  for (int ch = 0; ch < channels; ++ch) {
    VectorXd w = VectorXd::Zero(surface.rows());
    bool any = false;
    for (Eigen::Index p = 0; p < P; ++p) {
      if (sensorChannel[static_cast<std::size_t>(p)] != ch) continue;
      any = true;
      const VectorXd d = (surface.rowwise() - sensorPoints.row(p)).rowwise().norm();
      if ((d.array() <= 0).any()) throw std::invalid_argument("sensorSpheres: a sensor point lies on a surface vertex");
      w += std::abs(sensorWeights(p)) * d.array().pow(-opt.weightExponent).matrix();
    }
    out.push_back(optimisation::fitSphere(surface, any && w.sum() > 0 ? w : VectorXd(), opt.fit));
  }
  return out;
}

}  // namespace nxr::meeg
