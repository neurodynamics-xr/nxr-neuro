// nxr::selection — `roll_up` (measurement/roll_up.h).
#include "nxr/grids/roll_up.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace nxr::selection {

namespace {
using selection::Elements;
constexpr double kInf = std::numeric_limits<double>::infinity();

[[noreturn]] void refuse(const std::string& what) { throw std::invalid_argument("roll_up: " + what); }

// groups of `n` fine members by a shift: member m goes to m >> shift (shift < 0: one group)
Elements shifted(std::int64_t n, int shift) { return shift_groups(n, shift, 0); }

// the groups from each fine member's group number (`group_of` [fine]), elements ascending within a group
Elements grouped(const std::vector<std::int64_t>& group_of, std::int64_t groups) {
  Elements out;
  const std::int64_t n = static_cast<std::int64_t>(group_of.size());
  out.size = n;
  out.offsets.assign(static_cast<std::size_t>(groups) + 1, 0);
  for (const std::int64_t g : group_of) ++out.offsets[static_cast<std::size_t>(g) + 1];
  for (std::size_t g = 0; g < static_cast<std::size_t>(groups); ++g) out.offsets[g + 1] += out.offsets[g];
  out.elements.resize(static_cast<std::size_t>(n));
  std::vector<std::int64_t> at(out.offsets.begin(), out.offsets.end() - 1);
  for (std::int64_t m = 0; m < n; ++m) out.elements[static_cast<std::size_t>(at[static_cast<std::size_t>(group_of[static_cast<std::size_t>(m)])]++)] = m;
  return out;
}

bool is_dyadic(const selection::Selection& g) { return g.grid && g.grid->kind == selection::Grid::Kind::dyadic; }

// the shift a grid's roll-up from level `a` to level `b` is, and the fine member count (b == kWhole: shift -1)
struct Move { std::int64_t fine; int shift; };
Move move_of(const selection::Selection& grid, int a, int b) {
  if (auto why = selection::rollup_refusal(grid)) refuse(*why);
  if (is_dyadic(grid)) {
    if (a < 0 || a > grid.grid->depth) refuse("level " + std::to_string(a) + " is outside the dyadic grid's levels 0 .. " + std::to_string(grid.grid->depth));
    if (b != kWhole && (b < 0 || b >= a)) refuse("a dyadic grid rolls up to a coarser level: " + std::to_string(b) + " is not below " + std::to_string(a) + " (or " + std::to_string(kWhole) + ", the whole)");
    return Move{grid.grid->slots << a, b == kWhole ? -1 : a - b};
  }
  if (grid.tiling) {
    if (b != kWhole && b < a) refuse("a time grid rolls up to a coarser level: " + std::to_string(b) + " is below " + std::to_string(a) + " (tiles of 2^k samples, k larger is coarser)");
    return Move{grid.tiling->count, b == kWhole ? -1 : b - a};
  }
  refuse("only a dyadic surface grid or a dyadic time tiling rolls up by shifts");
}

int whole_shift(const selection::Selection& g) {
  // the shift that sends every member of the factor to member 0
  std::int64_t n = is_dyadic(g) ? (g.grid->slots << g.grid->depth) : (g.tiling ? g.tiling->count : 1);
  int s = 0;
  while ((std::int64_t(1) << s) < n) ++s;
  return s;
}
}  // namespace

Elements coarser_groups(const selection::Selection& grid, int from_level, int to_level) {
  const Move m = move_of(grid, from_level, to_level);
  return shifted(m.fine, m.shift);
}

Elements coarser_groups(const selection::Selection& product, std::size_t factor, int from_level, int to_level) {
  if (product.factors.empty() || factor >= product.factors.size()) refuse("a factor outside the product (" + std::to_string(product.factors.size()) + " factors)");
  if (auto why = selection::rollup_refusal(product, static_cast<int>(factor))) refuse(*why);
  const selection::Selection& f = product.factors[factor];
  int shift;
  if (to_level == kWhole) shift = whole_shift(f);
  else shift = move_of(f, from_level, to_level).shift;
  const std::int64_t fine = selection::count(product);
  std::vector<std::int64_t> radices = selection::rolled_radices(product, static_cast<int>(factor), shift);
  std::int64_t coarse = 1;
  for (std::int64_t r : radices) coarse *= r;
  Elements out;
  out.size = fine;
  std::vector<std::int64_t> to(static_cast<std::size_t>(fine)), n(static_cast<std::size_t>(coarse), 0);
  for (std::int64_t c = 0; c < fine; ++c) {
    to[static_cast<std::size_t>(c)] = selection::coarser_code(product, c, static_cast<int>(factor), shift);
    ++n[static_cast<std::size_t>(to[static_cast<std::size_t>(c)])];
  }
  out.offsets.assign(static_cast<std::size_t>(coarse) + 1, 0);
  for (std::int64_t g = 0; g < coarse; ++g) out.offsets[static_cast<std::size_t>(g) + 1] = out.offsets[static_cast<std::size_t>(g)] + n[static_cast<std::size_t>(g)];
  out.elements.resize(static_cast<std::size_t>(fine));
  std::vector<std::int64_t> at(out.offsets.begin(), out.offsets.end() - 1);
  for (std::int64_t c = 0; c < fine; ++c) out.elements[static_cast<std::size_t>(at[static_cast<std::size_t>(to[static_cast<std::size_t>(c)])]++)] = c;
  return out;
}

namespace {
void check_rollable(const Request& request) {
  const Registry& reg = Registry::standard();
  for (const std::string& name : request.measures) {
    const MeasureSpec* s = reg.find(name);
    if (!s) continue;                                                     // a measure of the caller's own registry
    if (s->merge == Merge::none && s->derived_from.empty()) refuse("'" + name + "' is never rolled up (merge none)");
  }
}

void merge_into(Ingredients& out, std::size_t o, const Ingredients& in, std::size_t i, std::int64_t components) {
  out.count[o] += in.count[i]; out.nonfinite[o] += in.nonfinite[i];
  out.weight[o] += in.weight[i]; out.sum_sq[o] += in.sum_sq[i]; out.sum_cube[o] += in.sum_cube[i]; out.sum_fourth[o] += in.sum_fourth[i];
  out.sum_abs[o] += in.sum_abs[i]; out.sum_sqrt_abs[o] += in.sum_sqrt_abs[i];
  if (in.max[i] > out.max[o]) out.max[o] = in.max[i];
  if (in.min[i] < out.min[o]) out.min[o] = in.min[i];
  if (in.abs_max[i] > out.abs_max[o]) out.abs_max[o] = in.abs_max[i];
  for (std::int64_t c = 0; c < components; ++c) out.sum[o * static_cast<std::size_t>(components) + static_cast<std::size_t>(c)] += in.sum[i * static_cast<std::size_t>(components) + static_cast<std::size_t>(c)];
}
}  // namespace

Ingredients merge(const Ingredients& in, const Elements& groups, const Request& request) {
  check_rollable(request);
  if (!in.held.empty()) refuse("ingredients that hold values for a median cannot be rolled up (a median is never rolled up)");
  Ingredients out(in.rows, groups.members(), in.components, false);
  out.unassigned = in.unassigned;
  for (std::int64_t g = 0; g < groups.members(); ++g)
    for (std::int64_t j = groups.offsets[static_cast<std::size_t>(g)]; j < groups.offsets[static_cast<std::size_t>(g) + 1]; ++j) {
      const std::int64_t m = groups.elements[static_cast<std::size_t>(j)];
      if (m < 0 || m >= in.members) refuse("group " + std::to_string(g) + " holds member " + std::to_string(m) + ", outside the " + std::to_string(in.members) + " fine members");
      for (std::int64_t r = 0; r < in.rows; ++r) merge_into(out, out.at(r, g), in, in.at(r, m), in.components);
    }
  return out;
}

Ingredients roll_up(const Ingredients& fine, const Elements& groups, const Request& request) { return merge(fine, groups, request); }

Ingredients across(const std::vector<const Ingredients*>& subjects, const Request& request) {
  check_rollable(request);
  if (subjects.empty() || !subjects.front()) refuse("across needs at least one subject's ingredients");
  const Ingredients& a = *subjects.front();
  Ingredients out(a.rows, a.members, a.components, false);
  for (const Ingredients* s : subjects) {
    if (!s) refuse("a subject's ingredients are missing");
    if (s->rows != a.rows || s->members != a.members || s->components != a.components)
      refuse("the subjects' ingredients differ in shape (" + std::to_string(s->rows) + " x " + std::to_string(s->members) + " against " + std::to_string(a.rows) + " x " + std::to_string(a.members) + "): they must lie on the same codes");
    if (!s->held.empty()) refuse("ingredients that hold values for a median cannot be rolled up across subjects");
    for (std::int64_t r = 0; r < a.rows; ++r)
      for (std::int64_t m = 0; m < a.members; ++m) merge_into(out, out.at(r, m), *s, s->at(r, m), a.components);
    out.unassigned += s->unassigned;
  }
  return out;
}

MatrixIngredients merge(const MatrixIngredients& in, const Elements& groups) {
  MatrixIngredients out(groups.members());
  for (std::int64_t g = 0; g < groups.members(); ++g)
    for (std::int64_t j = groups.offsets[static_cast<std::size_t>(g)]; j < groups.offsets[static_cast<std::size_t>(g) + 1]; ++j) {
      const std::int64_t m = groups.elements[static_cast<std::size_t>(j)];
      if (m < 0 || m >= in.members()) refuse("group " + std::to_string(g) + " holds member " + std::to_string(m) + ", outside the " + std::to_string(in.members()) + " fine members");
      if (in.count[static_cast<std::size_t>(m)] == 0) continue;                    // a member with no value adds nothing; a group of none stays empty (0 x 0)
      const auto o = static_cast<std::size_t>(g);
      if (out.count[o] == 0) out.sum[o] = in.sum[static_cast<std::size_t>(m)];
      else {
        if (out.sum[o].rows() != in.sum[static_cast<std::size_t>(m)].rows()) refuse("the values of a group have different shapes");
        out.sum[o] += in.sum[static_cast<std::size_t>(m)];
      }
      out.count[o] += in.count[static_cast<std::size_t>(m)];
    }
  return out;
}

Eigen::MatrixXd roll_values(const Registry& registry, const std::string& measure, const Eigen::MatrixXd& values, const Eigen::MatrixXd* weights, const Elements& groups) {
  const MeasureSpec& s = registry.at(measure);
  if (!s.derived_from.empty()) refuse("'" + measure + "' is derived: roll up its ingredients and derive it at read");
  if (s.merge == Merge::none) refuse("'" + measure + "' is never rolled up (merge none)");
  const bool mean = s.merge == Merge::mean;
  if (mean && !weights) refuse("'" + measure + "' is a weighted mean: the values of its weight measure ('" + s.weight + "') are needed");
  if (mean && weights && ((weights->rows() != values.rows() && weights->rows() != 1) || weights->cols() != values.cols())) refuse("the weights must be rows x members (or 1 x members) like the values");
  // row-major copies for the one fold (fold_values); a weight row shared by every row is repeated
  const std::int64_t rows = values.rows(), cols = values.cols();
  std::vector<double> flat(static_cast<std::size_t>(rows * cols)), flat_weights;
  for (std::int64_t r = 0; r < rows; ++r) for (std::int64_t c = 0; c < cols; ++c) flat[static_cast<std::size_t>(r * cols + c)] = values(r, c);
  if (mean) {
    flat_weights.resize(flat.size());
    for (std::int64_t r = 0; r < rows; ++r) for (std::int64_t c = 0; c < cols; ++c) flat_weights[static_cast<std::size_t>(r * cols + c)] = (*weights)(weights->rows() == 1 ? 0 : r, c);
  }
  const std::vector<double> folded = fold_values(flat, rows, groups, s.merge, mean ? &flat_weights : nullptr);
  Eigen::MatrixXd out(rows, groups.members());
  for (std::int64_t r = 0; r < rows; ++r) for (std::int64_t g = 0; g < groups.members(); ++g) out(r, g) = folded[static_cast<std::size_t>(r * groups.members() + g)];
  return out;
}

Elements shift_groups(std::int64_t members, int shift, std::int64_t first_code) {
  if (members < 0 || first_code < 0) refuse("shift groups of a negative member count or first code");
  if (shift < 0) return grouped(std::vector<std::int64_t>(static_cast<std::size_t>(members), 0), 1);
  const int s = std::min(shift, 62);
  const std::int64_t base = first_code >> s, front = first_code - (base << s);
  const std::int64_t groups = (front + members + (std::int64_t(1) << s) - 1) >> s;
  std::vector<std::int64_t> group_of(static_cast<std::size_t>(members));
  for (std::int64_t m = 0; m < members; ++m) group_of[static_cast<std::size_t>(m)] = ((m + first_code) >> s) - base;
  return grouped(group_of, groups);
}

Elements factor_groups(const std::vector<std::int64_t>& radices, std::size_t factor, int shift, std::vector<std::int64_t>* rolled_radices) {
  if (factor >= radices.size()) refuse("the factor is outside the radices");
  if (shift < 0) refuse("the shift is 0 or more");
  std::int64_t total = 1;
  for (const std::int64_t r : radices) { if (r < 1) refuse("a radix is 1 or more"); total *= r; }
  const int s = std::min(shift, 62);
  std::vector<std::int64_t> rolled = radices;
  rolled[factor] = ((radices[factor] - 1) >> s) + 1;
  std::int64_t coarse = 1;
  for (const std::int64_t r : rolled) coarse *= r;
  std::vector<std::int64_t> group_of(static_cast<std::size_t>(total));
  for (std::int64_t c = 0; c < total; ++c) {
    std::int64_t rest = c, place = 1, to = 0;                              // unpack c (first factor fastest), roll the factor, repack with the rolled radices
    for (std::size_t k = 0; k < radices.size(); ++k) {
      std::int64_t member = rest % radices[k];
      rest /= radices[k];
      if (k == factor) member >>= s;
      to += member * place;
      place *= rolled[k];
    }
    group_of[static_cast<std::size_t>(c)] = to;
  }
  if (rolled_radices) *rolled_radices = rolled;
  return grouped(group_of, coarse);
}

std::vector<double> fold_values(const std::vector<double>& values, std::int64_t rows, const Elements& groups, Merge op, const std::vector<double>* weights) {
  if (op == Merge::none) refuse("this measure is never merged (a median, a member's own value): it cannot be rolled up");
  if (op == Merge::mean && !weights) refuse("a weighted mean needs the weights");
  if (rows < 0 || (rows > 0 && values.size() % static_cast<std::size_t>(rows) != 0) || (rows == 0 && !values.empty())) refuse("the values are rows x fine members");
  const std::int64_t fine = rows > 0 ? static_cast<std::int64_t>(values.size()) / rows : groups.size, coarse = groups.members();
  if (weights && weights->size() != values.size()) refuse("the weights must be rows x members like the values");
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double neutral = op == Merge::max ? -kInf : op == Merge::min ? kInf : 0.0;
  std::vector<double> out(static_cast<std::size_t>(rows * coarse));
  for (std::int64_t r = 0; r < rows; ++r)
    for (std::int64_t g = 0; g < coarse; ++g) {
      double acc = neutral, summed_weight = 0.0;
      for (std::int64_t j = groups.offsets[static_cast<std::size_t>(g)]; j < groups.offsets[static_cast<std::size_t>(g) + 1]; ++j) {
        const std::int64_t m = groups.elements[static_cast<std::size_t>(j)];
        if (m < 0 || m >= fine) refuse("group " + std::to_string(g) + " holds member " + std::to_string(m) + ", outside the " + std::to_string(fine) + " fine members");
        const std::size_t at = static_cast<std::size_t>(r * fine + m);
        const double v = values[at];
        if (op == Merge::sum) acc += v;
        else if (op == Merge::mean) {
          const double weighted = v * (*weights)[at];                          // a product, then a sum: two statements, never one fused step
          acc += weighted;
          summed_weight += (*weights)[at];
        } else if (std::isnan(acc) || std::isnan(v)) acc = nan;               // max and min propagate a NaN
        else acc = op == Merge::max ? std::max(acc, v) : std::min(acc, v);
      }
      out[static_cast<std::size_t>(r * coarse + g)] = op == Merge::mean ? (summed_weight > 0 ? acc / summed_weight : nan) : acc;
    }
  return out;
}

std::vector<double> across_values(const std::vector<const std::vector<double>*>& subjects, Merge op, const std::vector<const std::vector<double>*>* weights) {
  if (op == Merge::none) refuse("this measure is never merged (a median, a member's own value): it cannot be rolled up across subjects");
  if (op == Merge::mean && (!weights || weights->size() != subjects.size())) refuse("a weighted mean across subjects needs one array of weights per subject");
  if (subjects.empty() || !subjects[0]) refuse("across subjects: at least one subject");
  const std::size_t n = subjects[0]->size();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> acc(n, op == Merge::max ? -kInf : op == Merge::min ? kInf : 0.0), summed_weight(op == Merge::mean ? n : 0, 0.0);
  for (std::size_t s = 0; s < subjects.size(); ++s) {
    const std::vector<double>* x = subjects[s];
    if (!x || x->size() != n) refuse("across subjects: the subjects' arrays differ in shape");
    const std::vector<double>* w = op == Merge::mean ? (*weights)[s] : nullptr;
    if (op == Merge::mean && (!w || w->size() != n)) refuse("across subjects: the weights differ in shape from the values");
    for (std::size_t i = 0; i < n; ++i) {
      const double v = (*x)[i];
      if (op == Merge::sum) { if (!std::isnan(v)) acc[i] += v; }
      else if (op == Merge::mean) {
        const double weighted = v * (*w)[i];
        if (!std::isnan(weighted)) acc[i] += weighted;                         // an absent member adds nothing to the numerator,
        if (!std::isnan((*w)[i])) summed_weight[i] += (*w)[i];                 // and its weight, when it has one, still counts
      } else if (std::isnan(acc[i]) || std::isnan(v)) acc[i] = nan;
      else acc[i] = op == Merge::max ? std::max(acc[i], v) : std::min(acc[i], v);
    }
  }
  if (op == Merge::mean) for (std::size_t i = 0; i < n; ++i) acc[i] = summed_weight[i] > 0 ? acc[i] / summed_weight[i] : nan;
  return acc;
}

}  // namespace nxr::selection
