// shift_groups, factor_groups, fold_values, across_values (grids/roll_up.h) and derived_value (grids/measures.h) on small synthetic arrays with exact answers:
// the closed-form groups (a shift, an anchored grid, the whole, a product factor), the folds by sum, max, min and a weighted mean, NaN handling, across subjects,
// the two degenerate-case conventions of the derived formulas, and the refusals.
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "nxr/grids/measures.h"
#include "nxr/grids/roll_up.h"

static int failures = 0;
#define EXPECT(cond, msg) do { if (cond) std::cout << "  [PASS] " << msg << "\n"; else { std::cout << "  [FAIL] " << msg << "\n"; ++failures; } } while (0)
using namespace nxr::selection;

namespace {
const double kNaN = std::numeric_limits<double>::quiet_NaN();
const double kInf = std::numeric_limits<double>::infinity();
bool same(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (!(a[i] == b[i] || (std::isnan(a[i]) && std::isnan(b[i])))) return false;
  return true;
}
bool same_groups(const Elements& e, const std::vector<std::vector<std::int64_t>>& want) {
  if (e.members() != static_cast<std::int64_t>(want.size())) return false;
  for (std::size_t g = 0; g < want.size(); ++g) {
    const std::vector<std::int64_t> got(e.elements.begin() + e.offsets[g], e.elements.begin() + e.offsets[g + 1]);
    if (got != want[g]) return false;
  }
  return true;
}
template <class F> bool refused(F f) { try { f(); } catch (const std::invalid_argument&) { return true; } return false; }
}  // namespace

int main() {
  std::cout << "groups of a closed-form hierarchy\n";
  EXPECT(same_groups(shift_groups(5, 1), {{0, 1}, {2, 3}, {4}}), "5 members by a shift of 1: {0,1} {2,3} {4}");
  EXPECT(same_groups(shift_groups(4, -1), {{0, 1, 2, 3}}), "a negative shift is the whole");
  EXPECT(same_groups(shift_groups(4, 70), {{0, 1, 2, 3}}), "a shift of 62 or more is one group");
  EXPECT(same_groups(shift_groups(5, 2, 3), {{0}, {1, 2, 3, 4}}), "anchored at code 3, tiles of 4: frame 0 ends the first tile");
  EXPECT(shift_groups(0, 2, 3).members() == 1 && shift_groups(0, 2, 0).members() == 0, "no frames: one empty tile when the anchor is inside a tile, none otherwise");
  std::vector<std::int64_t> rolled;
  // radices {4, 2} (first factor fastest): code c = a + 4 b; the first factor rolled by 1: (a >> 1) + 2 b
  EXPECT(same_groups(factor_groups({4, 2}, 0, 1, &rolled), {{0, 1}, {2, 3}, {4, 5}, {6, 7}}) && rolled == std::vector<std::int64_t>({2, 2}), "a product's first factor rolled by 1");
  // radices {2, 3}: c = a + 2 b; the second factor rolled by 1 (radix 3 to 2): a + 2 (b >> 1)
  EXPECT(same_groups(factor_groups({2, 3}, 1, 1, &rolled), {{0, 2}, {1, 3}, {4}, {5}}) && rolled == std::vector<std::int64_t>({2, 2}), "a product's second factor rolled by 1 (radix 3 to 2)");

  std::cout << "folds\n";
  const std::vector<double> x = {1, 2, 3, 4, 10, 20, 30, 40};   // 2 rows x 4 members
  const Elements pairs = shift_groups(4, 1);
  EXPECT(same(fold_values(x, 2, pairs, Merge::sum), {3, 7, 30, 70}), "sum over pairs: 3 7 | 30 70");
  EXPECT(same(fold_values(x, 2, pairs, Merge::max), {2, 4, 20, 40}), "max over pairs");
  EXPECT(same(fold_values(x, 2, pairs, Merge::min), {1, 3, 10, 30}), "min over pairs");
  const std::vector<double> w = {1, 3, 0, 0, 1, 1, 2, 2};
  EXPECT(same(fold_values(x, 2, pairs, Merge::mean, &w), {(1 + 6) / 4.0, kNaN, 15, 35}), "a weighted mean: (1x1 + 2x3) / 4; no weight gives NaN");
  EXPECT(same(fold_values({1, kNaN, 3, 4}, 1, pairs, Merge::sum), {kNaN, 7}) && same(fold_values({1, kNaN, 3, 4}, 1, pairs, Merge::max), {kNaN, 4}), "a NaN makes its group NaN");
  Elements empty_group = shift_groups(0, 2, 3);
  EXPECT(same(fold_values({}, 1, empty_group, Merge::max), {-kInf}) && same(fold_values({}, 1, empty_group, Merge::min), {kInf}) && same(fold_values({}, 1, empty_group, Merge::sum), {0}),
         "an empty group: -inf, +inf, 0");
  EXPECT(refused([&] { fold_values(x, 2, pairs, Merge::none); }) && refused([&] { fold_values(x, 2, pairs, Merge::mean); }) && refused([&] { fold_values({1, 2, 3}, 2, pairs, Merge::sum); }),
         "refused: none, a mean without weights, values that are not rows x members");

  std::cout << "across subjects\n";
  const std::vector<double> a = {1, kNaN, 5}, b = {2, 3, kNaN};
  EXPECT(same(across_values({&a, &b}, Merge::sum), {3, 3, 5}), "sum skips a NaN");
  EXPECT(same(across_values({&a, &b}, Merge::max), {2, kNaN, kNaN}), "max propagates a NaN");
  const std::vector<double> wa = {1, 1, 1}, wb = {3, 1, 1};
  const std::vector<const std::vector<double>*> weights = {&wa, &wb};
  EXPECT(same(across_values({&a, &b}, Merge::mean, &weights), {(1 + 6) / 4.0, 3 / 2.0, 5 / 2.0}), "mean: finite products over finite weights (an absent value keeps its weight)");
  EXPECT(refused([&] { across_values({&a, &x}, Merge::sum); }), "refused: shapes that differ");

  std::cout << "derived formulas, the two conventions\n";
  auto from = [](std::map<std::string, double> m) { return [m](const std::string& k) { return m.at(k); }; };
  const auto stats = from({{"mean", 1}, {"mean_square", 5}, {"abs_max", 4}, {"mean_cube", 1}, {"mean_fourth", 1}});
  EXPECT(derived_value("variance", stats, Degenerate::guarded) == 4 && derived_value("sd", stats, Degenerate::not_finite) == 2, "variance 5 - 1 = 4, sd 2");
  EXPECT(derived_value("crest_factor", stats, Degenerate::guarded) == 4 / std::sqrt(5.0), "crest factor 4 / sqrt(5)");
  const auto silent = from({{"mean", 0}, {"mean_square", 0}, {"abs_max", 0}, {"mean_cube", 0}, {"mean_fourth", 0}});
  EXPECT(derived_value("crest_factor", silent, Degenerate::guarded) == 0 && std::isnan(derived_value("crest_factor", silent, Degenerate::not_finite)), "a silent member: crest factor 0 guarded, NaN as written");
  EXPECT(std::isnan(derived_value("kurtosis", from({{"mean", 1}, {"mean_square", 0.5}, {"mean_cube", 1}, {"mean_fourth", 1}}), Degenerate::guarded)), "no spread (m2 < 0): no kurtosis, guarded");
  const auto zero_current = from({{"phase_current_1", 0}, {"phase_current_2", 0}});
  EXPECT(std::isnan(derived_value("phase_gradient_direction_deg", zero_current, Degenerate::guarded)) && derived_value("phase_gradient_direction_deg", zero_current, Degenerate::not_finite) == 0,
         "a zero phase current: no direction guarded, atan2(0, 0) = 0 as written");
  EXPECT(std::abs(derived_value("phase_gradient_direction_deg", from({{"phase_current_1", 0}, {"phase_current_2", 2}}), Degenerate::guarded) - 90) < 1e-12, "direction of (0, 2): 90 degrees");
  EXPECT(std::isnan(derived_value("phase_gradient_1", from({{"phase_current_1", 3}, {"phase_power", -1}}), Degenerate::guarded)) &&
             derived_value("phase_gradient_1", from({{"phase_current_1", 3}, {"phase_power", -1}}), Degenerate::not_finite) == -3,
         "a negative denominator: NaN guarded, the quotient as written");
  EXPECT(derived_value("crossing_rho2", from({{"crossings", 4}, {"crossing_sum_x", 2}, {"crossing_sum_y", 0}, {"crossing_sum_z", 0}}), Degenerate::guarded) == 0,
         "rho2 of 4 crossings summing to (2, 0, 0): (4 - 4) / 12 = 0");
  EXPECT(refused([&] { derived_value("not_a_measure", stats, Degenerate::guarded); }), "refused: a name with no formula");
  EXPECT(Registry::standard().derive("variance", stats) == 4, "the registry reads the same formula");

  if (failures) { std::cout << failures << " FAILED\n"; return 1; }
  std::cout << "test_roll_up_values: ok\n";
  return 0;
}
