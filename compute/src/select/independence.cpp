// nxr::select — the independence level of an atom (independence.h).
#include "nxr/select/independence.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace nxr::select {

double independent_count(const Eigen::Ref<const Eigen::VectorXd>& gains) {
  if (gains.size() == 0) throw std::invalid_argument("independent_count: no gains");
  double peak = 0;
  for (Eigen::Index i = 0; i < gains.size(); ++i) {
    if (!std::isfinite(gains(i))) throw std::invalid_argument("independent_count: a gain is not finite");
    peak = std::max(peak, std::abs(gains(i)));
  }
  if (!(peak > 0)) throw std::invalid_argument("independent_count: every gain is zero (no peak to normalise to)");
  double sum = 0;
  for (Eigen::Index i = 0; i < gains.size(); ++i) { const double g = gains(i) / peak; sum += g * g; }
  return sum;
}

int independent_level(const Eigen::Ref<const Eigen::VectorXd>& gains, int depth) {
  if (depth < 0) throw std::invalid_argument("independent_level: a depth >= 0");
  const long level = std::lround(std::log2(independent_count(gains)));
  return static_cast<int>(std::clamp<long>(level, 0, depth));
}

}  // namespace nxr::select
