#include "nxr/signal/factored_cross_spectrum.h"

#include <complex>
#include <stdexcept>
#include <string>

namespace nxr::signal {

std::vector<double> factored_cross_spectrum_cells(const std::vector<double>& left, const std::vector<double>& right, const std::vector<double>& weights, std::int64_t draws,
                                                  std::int64_t bins, std::int64_t left_cells, std::int64_t right_cells, std::int64_t first, std::int64_t last) {
  if (draws < 0 || bins < 1 || left_cells < 1 || right_cells < 1) throw std::invalid_argument("factored cross-spectrum: the counts of draws, bins and cells are positive");
  const bool hermitian = right.empty();
  if (hermitian && right_cells != left_cells) throw std::invalid_argument("factored cross-spectrum: a Hermitian cross-spectrum has as many right cells as left cells");
  if (static_cast<std::int64_t>(left.size()) != 2 * draws * bins * left_cells) throw std::invalid_argument("factored cross-spectrum: the left draws are [draws x bins x cells] complex");
  if (!hermitian && static_cast<std::int64_t>(right.size()) != 2 * draws * bins * right_cells) throw std::invalid_argument("factored cross-spectrum: the right draws are [draws x bins x cells] complex");
  if (!weights.empty() && static_cast<std::int64_t>(weights.size()) != draws) throw std::invalid_argument("factored cross-spectrum: one weight a draw");
  const std::int64_t total = left_cells * right_cells * bins;
  if (first < 0 || last > total || last < first) throw std::invalid_argument("factored cross-spectrum: a region is a range of the product's cells [0, " + std::to_string(total) + ")");
  const std::vector<double>& r = hermitian ? left : right;
  const auto at = [&](const std::vector<double>& a, std::int64_t t, std::int64_t f, std::int64_t cell, std::int64_t cells) {
    const std::size_t i = 2 * static_cast<std::size_t>((t * bins + f) * cells + cell);
    return std::complex<double>(a[i], a[i + 1]);
  };
  std::vector<double> out(static_cast<std::size_t>(2 * (last - first)));
  for (std::int64_t k = first; k < last; ++k) {
    const std::int64_t x = k % left_cells, y = (k / left_cells) % right_cells, f = k / (left_cells * right_cells);
    std::complex<double> v = 0;
    for (std::int64_t t = 0; t < draws; ++t) v += (weights.empty() ? 1.0 : weights[static_cast<std::size_t>(t)]) * at(left, t, f, x, left_cells) * std::conj(at(r, t, f, y, right_cells));
    out[static_cast<std::size_t>(2 * (k - first))] = v.real();
    out[static_cast<std::size_t>(2 * (k - first) + 1)] = v.imag();
  }
  return out;
}

// lane loop-wiring-2: one cross-spectrum a member; each member's draws listed once, so a region's cell sums its own member's draws alone
std::vector<double> factored_cross_spectrum_cells(const std::vector<double>& left, const std::vector<double>& right, const std::vector<double>& weights, std::int64_t draws,
                                                  std::int64_t left_cells, std::int64_t right_cells, const std::vector<std::int64_t>& members, std::int64_t member_count,
                                                  std::int64_t first, std::int64_t last) {
  if (static_cast<std::int64_t>(members.size()) != draws) throw std::invalid_argument("factored cross-spectrum: one member a draw");
  if (member_count < 1) throw std::invalid_argument("factored cross-spectrum: at least one member");
  std::vector<std::vector<std::int64_t>> draws_of(static_cast<std::size_t>(member_count));
  for (std::int64_t t = 0; t < draws; ++t) {
    const std::int64_t r = members[static_cast<std::size_t>(t)];
    if (r < 0 || r >= member_count) throw std::invalid_argument("factored cross-spectrum: the member " + std::to_string(r) + " of a draw is outside the " + std::to_string(member_count) + " members");
    draws_of[static_cast<std::size_t>(r)].push_back(t);
  }
  // the sizes as one bin: the checks of the region and the parts are the one-bin read's
  (void)factored_cross_spectrum_cells(left, right, weights, draws, 1, left_cells, right_cells, 0, 0);
  const std::int64_t total = left_cells * right_cells * member_count;
  if (first < 0 || last > total || last < first) throw std::invalid_argument("factored cross-spectrum: a region is a range of the product's cells [0, " + std::to_string(total) + ")");
  const std::vector<double>& r = right.empty() ? left : right;
  const auto at = [](const std::vector<double>& a, std::int64_t t, std::int64_t cell, std::int64_t cells) {
    const std::size_t i = 2 * static_cast<std::size_t>(t * cells + cell);
    return std::complex<double>(a[i], a[i + 1]);
  };
  std::vector<double> out(static_cast<std::size_t>(2 * (last - first)));
  for (std::int64_t k = first; k < last; ++k) {
    const std::int64_t x = k % left_cells, y = (k / left_cells) % right_cells, member = k / (left_cells * right_cells);
    std::complex<double> v = 0;
    for (const auto t : draws_of[static_cast<std::size_t>(member)]) v += (weights.empty() ? 1.0 : weights[static_cast<std::size_t>(t)]) * at(left, t, x, left_cells) * std::conj(at(r, t, y, right_cells));
    out[static_cast<std::size_t>(2 * (k - first))] = v.real();
    out[static_cast<std::size_t>(2 * (k - first) + 1)] = v.imag();
  }
  return out;
}

}  // namespace nxr::signal
