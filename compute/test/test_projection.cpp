// complement_projector, composed_projectors, low_rank_complement and apply_low_rank_projection (linear_algebra/projection.h) on synthetic subspaces with exact
// answers: the projector removing e1 and e1 + e2 from 4 channels is diag(0, 0, 1, 1); a dependent vector adds nothing; unit norm and the zeroing of tiny entries;
// two projectors composed in order; a block projected at the rank it removes equals the dense product P x.
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "nxr/linear_algebra/projection.h"

static int failures = 0;
#define EXPECT(cond, msg) do { if (cond) std::cout << "  [PASS] " << msg << "\n"; else { std::cout << "  [FAIL] " << msg << "\n"; ++failures; } } while (0)
using namespace nxr::core;

namespace {
double largest_difference(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return 1e300;
  double d = 0;
  for (std::size_t i = 0; i < a.size(); ++i) d = std::max(d, std::abs(a[i] - b[i]));
  return d;
}
}  // namespace

int main() {
  const std::vector<double> diag_0011 = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  // the span of e1 and e1 + e2 is that of e1 and e2: the projector onto its complement is diag(0, 0, 1, 1); a third, dependent vector (e1 - e2) adds nothing
  const std::vector<double> p = complement_projector({{1, 0, 0, 0}, {1, 1, 0, 0}, {1, -1, 0, 0}}, 4, false);
  std::cout << "    complement of span(e1, e2): largest difference from diag(0, 0, 1, 1) " << largest_difference(p, diag_0011) << "\n";
  EXPECT(largest_difference(p, diag_0011) < 1e-14, "I - U U^T removes span(e1, e2), the dependent vector dropped");
  EXPECT(complement_projector({{0, 0, 0}}, 3, true).empty() && complement_projector({}, 3, true).empty(), "no vector or only zeros: no projection (empty)");
  // a single vector (3, 4, 0): P = I - v v^T / 25, unit norm or not
  const std::vector<double> q = complement_projector({{3, 4, 0}}, 3, true), q_raw = complement_projector({{3, 4, 0}}, 3, false);
  const std::vector<double> q_exact = {1 - 9 / 25.0, -12 / 25.0, 0, -12 / 25.0, 1 - 16 / 25.0, 0, 0, 0, 1};
  EXPECT(largest_difference(q, q_exact) < 1e-15 && largest_difference(q_raw, q_exact) < 1e-15, "one vector (3, 4, 0): I - v v^T / |v|^2");
  // zeroing: a tiny component of U is set to 0 below the threshold
  const std::vector<double> tiny = complement_projector({{1, 1e-17, 0}}, 3, false, 0.01, 1e-15);
  EXPECT(tiny[1] == 0.0 && tiny[3] == 0.0 && tiny[0] == 0.0 && tiny[4] == 1.0, "U's entries below 1e-15 set to 0");
  EXPECT([&] { try { complement_projector({{1, 0}}, 3, false); } catch (const std::invalid_argument&) { return true; } return false; }(), "refused: a vector of the wrong length");

  // composition in order: first remove e1 (diag(0,1,1)), then a matrix that swaps channels 0 and 1; the product applied to x = (1, 2, 3) is (2, 0, 3)
  const std::vector<double> remove_e1 = {0, 0, 0, 0, 1, 0, 0, 0, 1}, swap01 = {0, 1, 0, 1, 0, 0, 0, 0, 1};
  const std::vector<double> both = composed_projectors({remove_e1, swap01}, 3);
  EXPECT(both == std::vector<double>({0, 1, 0, 0, 0, 0, 0, 0, 1}), "composed in order: swap (remove e1) = rows (0 1 0), (0 0 0), (0 0 1)");
  EXPECT(composed_projectors({}, 3).empty(), "no projector: empty");

  // the factored projection of a block equals P x; a channel P leaves alone is only read
  const std::vector<double> five = complement_projector({{1, 1, 0, 0, 0}, {0, 1, 1, 0, 0}}, 5, true);
  const LowRankComplement factor = low_rank_complement(five, 5);
  EXPECT(factor.rank == 2 && factor.touched.size() == 3 && factor.kept[3] == 1 && factor.kept[4] == 1 && factor.kept[0] == 0, "rank 2; channels 0-2 touched, 3 and 4 left alone");
  const std::int64_t samples = 6;
  std::vector<double> block(5 * samples);
  for (std::size_t i = 0; i < block.size(); ++i) block[i] = std::sin(0.7 * static_cast<double>(i)) + 0.1 * static_cast<double>(i);
  std::vector<double> dense(5 * samples, 0.0);
  for (int r = 0; r < 5; ++r) for (int c = 0; c < 5; ++c) for (int t = 0; t < samples; ++t) dense[r * samples + t] += five[r * 5 + c] * block[c * samples + t];
  const std::vector<std::int64_t> rows = {4, 0, 2};
  std::vector<double> projected(rows.size() * samples), dense_rows;
  apply_low_rank_projection(factor, [&](std::int64_t row, double* destination) { for (int t = 0; t < samples; ++t) destination[t] = block[row * samples + t]; }, rows, samples, projected.data());
  for (const std::int64_t r : rows) for (int t = 0; t < samples; ++t) dense_rows.push_back(dense[r * samples + t]);
  std::cout << "    factored against dense: largest difference " << largest_difference(projected, dense_rows) << "\n";
  EXPECT(largest_difference(projected, dense_rows) < 1e-13, "x - Q (R x) equals P x on the asked rows (4, 0, 2)");
  EXPECT(std::vector<double>(projected.begin(), projected.begin() + samples) == std::vector<double>(block.begin() + 4 * samples, block.begin() + 5 * samples), "a channel left alone is read as it is");

  if (failures) { std::cout << failures << " FAILED\n"; return 1; }
  std::cout << "test_projection: ok\n";
  return 0;
}
