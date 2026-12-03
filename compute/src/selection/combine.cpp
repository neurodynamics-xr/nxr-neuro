// nxr::selection (compute) — union, intersection and difference of two selections (combine.h).
#include "nxr/selection/combine.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nxr::selection {

namespace {

enum class Operation { union_of, intersection_of, difference_of };
const char* operation_name(Operation o) { return o == Operation::union_of ? "union_of" : o == Operation::intersection_of ? "intersection_of" : "difference_of"; }

using Interval = std::pair<double, double>;     // [start, stop)

bool is_line_span(const Selection& s) { return s.type == Type::span && s.extents.size() == 1 && s.extents[0].axis == 0; }
bool is_listed_spans(const Selection& s) {
  return s.type == Type::set && !s.tiling && !s.grid && s.factors.empty() && s.member_of.empty() && s.level < 0 &&
         std::all_of(s.members.begin(), s.members.end(), is_line_span);
}
bool is_elements_operand(const Selection& s) { return s.type == Type::indices || s.type == Type::point; }
bool is_line_operand(const Selection& s) { return is_line_span(s) || (s.type == Type::set && s.tiling) || is_listed_spans(s); }

std::string describe(const Selection& s) {
  std::string d = type_name(s.type);
  if (s.type == Type::span && s.extents.size() > 1) d += " on several axes (a box)";
  if (s.type == Type::set) {
    if (!s.factors.empty()) d += " (a product)";
    else if (!s.member_of.empty()) d += " (per element)";
    else if (s.grid) d += " (a grid)";
    else if (s.level >= 0 || has_levels(s)) d += " (a grid with levels)";
    else if (!s.tiling && !is_listed_spans(s)) d += " (of members that are not spans on one line)";
  }
  return d;
}

[[noreturn]] void refuse(Operation o, const Selection& a, const Selection& b) {
  throw std::invalid_argument(std::string(operation_name(o)) + ": a " + describe(a) + " and a " + describe(b) +
                              " cannot be combined; only elements (indices, point) with elements, and spans on one line (a span, listed spans, a tiling) with the same, in one unit. "
                              "Resolve the selections to one kind first (resolve_intervals, resolve_elements; a distance needs resolve_distance)");
}

std::vector<std::int32_t> elements_of_operand(const Selection& s) {
  if (s.type == Type::point) {
    if (!s.center || *s.center > std::numeric_limits<std::int32_t>::max()) throw std::invalid_argument("combine: a point beyond the 32-bit element numbers");
    return {static_cast<std::int32_t>(*s.center)};
  }
  return s.indices;
}

std::vector<Interval> normalised(std::vector<Interval> v) {
  std::sort(v.begin(), v.end());
  std::vector<Interval> out;
  for (const Interval& i : v) {
    if (!out.empty() && i.first <= out.back().second) out.back().second = std::max(out.back().second, i.second);
    else out.push_back(i);
  }
  return out;
}

std::vector<Interval> intervals_of_operand(const Selection& s, std::string& unit) {
  std::vector<Selection> parts;
  if (is_line_span(s)) parts.push_back(s);
  else if (s.tiling) {
    parts.reserve(static_cast<std::size_t>(s.tiling->count));
    for (std::int64_t k = 0; k < s.tiling->count; ++k) parts.push_back(member(s, k));
  } else parts = s.members;
  unit = s.unit;
  std::vector<Interval> out;
  for (const Selection& m : parts) {
    const Extent& e = m.extents[0];
    if (!(e.stop > e.start)) throw std::invalid_argument("combine: an instant (start == stop) has no length to combine; select it with point or indices");
    if (unit.empty()) unit = m.unit;
    else if (!m.unit.empty() && m.unit != unit) throw std::invalid_argument("combine: the spans are in two units (" + unit + ", " + m.unit + ")");
    out.push_back({e.start, e.stop});
  }
  return normalised(std::move(out));
}

std::vector<Interval> combine_intervals(Operation o, const std::vector<Interval>& a, const std::vector<Interval>& b) {
  if (o == Operation::union_of) {
    std::vector<Interval> all = a;
    all.insert(all.end(), b.begin(), b.end());
    return normalised(std::move(all));
  }
  std::vector<Interval> out;
  if (o == Operation::intersection_of) {
    std::size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
      const double start = std::max(a[i].first, b[j].first), stop = std::min(a[i].second, b[j].second);
      if (start < stop) out.push_back({start, stop});
      (a[i].second < b[j].second) ? ++i : ++j;
    }
    return out;
  }
  std::size_t j = 0;                                                // difference: every interval of a minus the intervals of b
  for (const Interval& x : a) {
    double cursor = x.first;
    while (j < b.size() && b[j].second <= cursor) ++j;
    std::size_t k = j;
    while (k < b.size() && b[k].first < x.second) {
      if (b[k].first > cursor) out.push_back({cursor, b[k].first});
      cursor = std::max(cursor, b[k].second);
      ++k;
    }
    if (cursor < x.second) out.push_back({cursor, x.second});
  }
  return out;
}

Selection combine(Operation o, const Selection& a, const Selection& b) {
  if (is_elements_operand(a) && is_elements_operand(b)) {
    const std::vector<std::int32_t> x = elements_of_operand(a), y = elements_of_operand(b);
    std::vector<std::int32_t> out;
    if (o == Operation::union_of) std::set_union(x.begin(), x.end(), y.begin(), y.end(), std::back_inserter(out));
    else if (o == Operation::intersection_of) std::set_intersection(x.begin(), x.end(), y.begin(), y.end(), std::back_inserter(out));
    else std::set_difference(x.begin(), x.end(), y.begin(), y.end(), std::back_inserter(out));
    return indices(std::move(out));
  }
  if (is_line_operand(a) && is_line_operand(b)) {
    std::string unit_a, unit_b;
    const std::vector<Interval> x = intervals_of_operand(a, unit_a), y = intervals_of_operand(b, unit_b);
    if (!unit_a.empty() && !unit_b.empty() && unit_a != unit_b) throw std::invalid_argument(std::string(operation_name(o)) + ": the spans are in two units (" + unit_a + ", " + unit_b + ")");
    const std::string unit = unit_a.empty() ? unit_b : unit_a;
    std::vector<SpanRow> rows;
    for (const Interval& i : combine_intervals(o, x, y)) rows.push_back(SpanRow{i.first, i.second, std::nullopt});
    return set_of_spans(std::move(rows), unit);
  }
  refuse(o, a, b);
}

}  // namespace

Selection union_of(const Selection& a, const Selection& b) { return combine(Operation::union_of, a, b); }
Selection intersection_of(const Selection& a, const Selection& b) { return combine(Operation::intersection_of, a, b); }
Selection difference_of(const Selection& a, const Selection& b) { return combine(Operation::difference_of, a, b); }

}  // namespace nxr::selection
