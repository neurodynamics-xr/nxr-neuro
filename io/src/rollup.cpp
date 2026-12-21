// nxr-io — read-time roll-up (rollup.h).
#include "nxr/io/rollup.h"

#include "nxr/io/errors.h"
#include "nxr/io/measures.h"

#include <stdexcept>

#include "nxr/grids/roll_up.h"

namespace nxr::io::rollup {

namespace {
namespace selection = nxr::selection;
// io's merge as compute's: a Mean is folded as a SUM (the weighted numerator: the caller divides by the rolled-up weights)
selection::Merge folded_as(Merge op, const char* what) {
  switch (op) {
    case Merge::Sum: case Merge::Mean: return selection::Merge::sum;
    case Merge::Max: return selection::Merge::max;
    case Merge::Min: return selection::Merge::min;
    case Merge::None: break;
  }
  throw std::invalid_argument(std::string(what) + ": this measure is never merged (a median, a member's own value): it cannot be rolled up");
}
}  // namespace

Merge merge_of(const std::string& m) { return merge_of(measure_merge(m), m); }
Merge merge_of(MergeRule rule, const std::string& m) {
  switch (rule) {
    case MergeRule::sum: return Merge::Sum;
    case MergeRule::max: return Merge::Max;
    case MergeRule::min: return Merge::Min;
    case MergeRule::mean: return Merge::Mean;
    case MergeRule::none: return Merge::None;
    case MergeRule::derived: throw std::invalid_argument("rollup: '" + m + "' is derived (computed at read from its ingredients, which are merged first)");
  }
  return Merge::Sum;
}
const char* merge_name(Merge m) { return m == Merge::Sum ? "sum" : m == Merge::Max ? "max" : m == Merge::Min ? "min" : m == Merge::Mean ? "mean" : "none"; }

// the arguments are checked here (what io's callers hand); the groups and the fold are compute's (nxr/grids/roll_up.h, library L-ME01)
std::vector<double> space(const std::vector<double>& x, std::int64_t rows, std::int64_t leaves, int depth, int level, Merge op, std::int64_t* nodes) {
  const selection::Merge merge = folded_as(op, "rollup space");
  if (depth < 0 || depth > 30) throw std::invalid_argument("rollup space: the depth is 0 to 30");
  if (level > depth) throw std::invalid_argument("rollup space: level " + std::to_string(level) + " is finer than the stored depth " + std::to_string(depth));
  if (level < -1) throw std::invalid_argument("rollup space: the level is -1 (the whole cortex) or more");
  const std::int64_t per = std::int64_t(1) << depth;
  if (leaves <= 0 || leaves % per != 0) throw std::invalid_argument("rollup space: " + std::to_string(leaves) + " leaves are not a whole number of pieces of 2^" + std::to_string(depth));
  if (rows < 0 || static_cast<std::int64_t>(x.size()) != rows * leaves) throw std::invalid_argument("rollup space: x is rows x leaves");
  const selection::Elements groups = selection::shift_groups(leaves, level < 0 ? -1 : depth - level);   // a node of level l holds the leaves code >> (depth - l); -1: the whole
  if (nodes) *nodes = groups.members();
  return selection::fold_values(x, rows, groups, merge);
}

std::vector<double> time(const std::vector<double>& x, std::int64_t rows, std::int64_t frames, int m, Merge op, std::int64_t code0, std::int64_t* tiles) {
  const selection::Merge merge = folded_as(op, "rollup time");
  if (m < 0 || m > 40) throw std::invalid_argument("rollup time: the level is 0 or above");
  if (rows < 0 || frames < 0 || static_cast<std::int64_t>(x.size()) != rows * frames) throw std::invalid_argument("rollup time: x is rows x frames");
  if (code0 < 0) throw std::invalid_argument("rollup time: the tower code of frame 0 is 0 or more");
  const selection::Elements groups = selection::shift_groups(frames, m, code0);                        // tiles of 2^m frames aligned on the tower
  if (tiles) *tiles = groups.members();
  return selection::fold_values(x, rows, groups, merge);
}

std::vector<double> members(const std::vector<double>& x, std::int64_t rows, std::int64_t n, int shift, Merge op, std::int64_t* groups) {
  const selection::Merge merge = folded_as(op, "rollup members");
  if (shift < 0) throw std::invalid_argument("rollup members: the shift is 0 or more");
  if (rows < 0 || n < 0 || static_cast<std::int64_t>(x.size()) != rows * n) throw std::invalid_argument("rollup members: x is rows x members");
  const selection::Elements coarse = selection::shift_groups(n, shift);
  if (groups) *groups = coarse.members();
  return selection::fold_values(x, rows, coarse, merge);
}

std::vector<double> product_factor(const std::vector<double>& x, std::int64_t rows, const std::vector<std::int64_t>& radices, std::size_t factor, int shift, Merge op, std::vector<std::int64_t>* radices_out) {
  const selection::Merge merge = folded_as(op, "rollup product");
  if (factor >= radices.size()) throw std::invalid_argument("rollup product: the factor is outside the radices");
  if (shift < 0) throw std::invalid_argument("rollup product: the shift is 0 or more");
  std::int64_t total = 1;
  for (const std::int64_t r : radices) { if (r < 1) throw std::invalid_argument("rollup product: a radix is 1 or more"); total *= r; }
  if (rows < 0 || static_cast<std::int64_t>(x.size()) != rows * total) throw std::invalid_argument("rollup product: x is rows x the product of the radices");
  const selection::Elements groups = selection::factor_groups(radices, factor, shift, radices_out);
  return selection::fold_values(x, rows, groups, merge);
}

std::vector<double> across(const std::vector<const std::vector<double>*>& subjects, Merge op) {
  const selection::Merge merge = folded_as(op, "rollup across subjects");
  if (subjects.empty() || !subjects[0]) throw std::invalid_argument("rollup across subjects: at least one subject");
  return selection::across_values(subjects, merge);
}

}  // namespace nxr::io::rollup
