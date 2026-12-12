// nxr::spectral — the flow of a weighted cross-spectrum in a surface's field coordinates (see the header).
#include "nxr/spectral/joint/spectral_flow.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <string>

#include "nxr/spectral/line/fourier.h"

namespace nxr::spectral {

namespace {
[[noreturn]] void bad(const std::string& m) { throw std::invalid_argument(m); }
}  // namespace

Eigen::MatrixXd normaliseBySumOfSquaredGains(const Eigen::MatrixXd& gains, double floor) {
  const Eigen::RowVectorXd sum = gains.cwiseAbs2().colwise().sum();
  const double top = sum.size() ? sum.maxCoeff() : 0.0;
  Eigen::MatrixXd out = Eigen::MatrixXd::Zero(gains.rows(), gains.cols());
  for (Eigen::Index k = 0; k < gains.cols(); ++k)
    if (top > 0 && sum(k) >= floor * top) out.col(k) = gains.col(k) / std::sqrt(sum(k));
  return out;
}

Eigen::MatrixXd cosineSquaredPartition(const Eigen::VectorXd& x, const std::vector<double>& centres) {
  const std::size_t n = centres.size();
  if (n < 2) bad("cosineSquaredPartition: at least two centres");
  for (std::size_t b = 1; b < n; ++b) if (!(centres[b] > centres[b - 1])) bad("cosineSquaredPartition: the centres are not ascending");
  const double halfPi = std::acos(0.0);
  Eigen::MatrixXd g = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), x.size());
  for (Eigen::Index i = 0; i < x.size(); ++i) {
    const double u = x(i);
    if (u <= centres.front()) { g(0, i) = 1.0; continue; }
    if (u >= centres.back()) { g(static_cast<Eigen::Index>(n - 1), i) = 1.0; continue; }
    std::size_t b = 0;
    while (!(u >= centres[b] && u < centres[b + 1])) ++b;                                  // u between centres b and b + 1: member b falls, member b + 1 rises
    const double t = (u - centres[b]) / (centres[b + 1] - centres[b]);
    const double fall = std::cos(halfPi * t), rise = std::sin(halfPi * t);
    g(static_cast<Eigen::Index>(b), i) = fall * fall;
    g(static_cast<Eigen::Index>(b + 1), i) = rise * rise;
  }
  return g;
}

}  // namespace nxr::spectral
