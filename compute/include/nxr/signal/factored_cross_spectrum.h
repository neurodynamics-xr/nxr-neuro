#pragma once
// nxr::signal — A CROSS-SPECTRUM HELD AS ITS DRAWS, READ BY REGION (library L-M40: the product of two manifolds as a complex; its cells are the pairs).
// One cross-spectrum a bin f, each the sum over the draws t (the chunks)
//     C(x, y, f) = sum_t w_t l_t(x, f) conj(r_t(y, f))
// with the product's cells in the first factor's fastest order: C(x, y, f) is cell x + n y + n m f of [n m F]. The draws are [draws x bins x cells] and
// complex, given as interleaved (real, imaginary) numbers; `right` (m cells) empty means Hermitian (right = left, m = n); `weights` [draws] empty means 1 each.
// A read of a region [first, last) of the cells sums the draws for those cells alone; no dense array is formed. Returns the values interleaved the same way.
// PURE MATHS: numbers in, numbers out. std::invalid_argument for a size that does not match its counts or a region outside the product's cells.
#include <cstdint>
#include <vector>

namespace nxr::signal {

std::vector<double> factored_cross_spectrum_cells(const std::vector<double>& left, const std::vector<double>& right, const std::vector<double>& weights, std::int64_t draws,
                                                  std::int64_t bins, std::int64_t left_cells, std::int64_t right_cells, std::int64_t first, std::int64_t last);

// lane loop-wiring-2: ONE CROSS-SPECTRUM A MEMBER (a selection's members as the rest axis, as the bins are): `members` [draws] the member each draw belongs to
// (0 .. member_count - 1), one bin (bins = 1); C(x, y, r) = sum over the draws t of member r of w_t l_t(x) conj(r_t(y)), cell x + n y + n m r of [n m member_count].
std::vector<double> factored_cross_spectrum_cells(const std::vector<double>& left, const std::vector<double>& right, const std::vector<double>& weights, std::int64_t draws,
                                                  std::int64_t left_cells, std::int64_t right_cells, const std::vector<std::int64_t>& members, std::int64_t member_count,
                                                  std::int64_t first, std::int64_t last);

}  // namespace nxr::signal
