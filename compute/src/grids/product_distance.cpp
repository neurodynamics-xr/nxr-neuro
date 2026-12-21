// A distance ball on a product from its factors' distances (nxr/grids/product_distance.h).
#include "nxr/grids/product_distance.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <stdexcept>

namespace nxr::selection {

std::vector<std::int64_t> within_product_distance(const std::vector<Eigen::VectorXd>& factorDistances, const std::vector<double>& scales, double radius) {
  const std::size_t k = factorDistances.size();
  if (k == 0) throw std::invalid_argument("a product distance: no factor");
  if (scales.size() != k) throw std::invalid_argument("a product distance: one scale a factor");
  if (!(radius >= 0) || !std::isfinite(radius)) throw std::invalid_argument("a product distance: a radius of 0 or more");
  for (double s : scales)
    if (!(s > 0) || !std::isfinite(s)) throw std::invalid_argument("a product distance: a factor's scale is above 0");
  // each factor's elements by their scaled squared distance, ascending: the ones within what is left of r^2 are a prefix
  std::vector<std::vector<std::pair<double, std::int64_t>>> sorted(k);
  std::vector<std::int64_t> stride(k, 1);
  for (std::size_t i = 0; i < k; ++i) {
    const Eigen::VectorXd& d = factorDistances[i];
    for (Eigen::Index e = 0; e < d.size(); ++e) {
      const double q = scales[i] * scales[i] * d[e] * d[e];
      if (q <= radius * radius) sorted[i].emplace_back(q, e);
    }
    std::sort(sorted[i].begin(), sorted[i].end());
    if (i > 0) stride[i] = stride[i - 1] * factorDistances[i - 1].size();
  }
  std::vector<std::int64_t> out;
  const double r2 = radius * radius;
  std::function<void(std::size_t, double, std::int64_t)> walk = [&](std::size_t i, double used, std::int64_t code) {
    for (const auto& [q, e] : sorted[i]) {
      if (used + q > r2 * (1 + 1e-12)) break;
      if (i + 1 == k) out.push_back(code + e * stride[i]);
      else walk(i + 1, used + q, code + e * stride[i]);
    }
  };
  walk(0, 0.0, 0);
  std::sort(out.begin(), out.end());
  return out;
}

}  // namespace nxr::selection
