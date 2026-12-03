// union_of, intersection_of, difference_of (selection/combine.h) on synthetic selections: elements (indices, point) as masks, spans on one line as interval algebra,
// the complement as a difference from the whole, and every refusal with its reason.
#include <cmath>
#include <iostream>
#include <string>

#include "nxr/selection/combine.h"

static int failures = 0;
#define EXPECT(cond, msg) do { if (cond) std::cout << "  [PASS] " << msg << "\n"; else { std::cout << "  [FAIL] " << msg << "\n"; ++failures; } } while (0)
using namespace nxr::selection;

namespace {
template <class F> bool throws(F f, const std::string& part) {
  try { f(); } catch (const std::invalid_argument& e) { return std::string(e.what()).find(part) != std::string::npos; }
  return false;
}
// the intervals of a set of spans, as "a-b a-b"
std::string show(const Selection& s) {
  std::string out;
  for (const Selection& m : s.members) {
    if (!out.empty()) out += " ";
    out += std::to_string(static_cast<int>(m.extents[0].start)) + "-" + std::to_string(static_cast<int>(m.extents[0].stop));
  }
  return out;
}
Selection spans(std::vector<std::pair<double, double>> v, const std::string& unit = "s") {
  std::vector<SpanRow> rows;
  for (auto& p : v) rows.push_back(SpanRow{p.first, p.second, std::nullopt});
  return set_of_spans(rows, unit);
}
}  // namespace

int main() {
  // elements: a mask over 0..9
  const Selection a = indices({1, 2, 3, 4, 5}), b = indices({4, 5, 6, 7});
  EXPECT(union_of(a, b).indices == (std::vector<std::int32_t>{1, 2, 3, 4, 5, 6, 7}), "union of indices");
  EXPECT(intersection_of(a, b).indices == (std::vector<std::int32_t>{4, 5}), "intersection of indices");
  EXPECT(difference_of(a, b).indices == (std::vector<std::int32_t>{1, 2, 3}), "difference of indices");
  EXPECT(difference_of(b, a).indices == (std::vector<std::int32_t>{6, 7}), "the difference is not symmetric");
  EXPECT(intersection_of(indices({1, 2}), indices({3})).indices.empty() && intersection_of(indices({1, 2}), indices({3})).type == Type::indices, "an empty intersection is an empty indices selection");
  EXPECT(union_of(point(3), a).indices == (std::vector<std::int32_t>{1, 2, 3, 4, 5}), "a point is one element");
  const Selection whole = indices({0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
  EXPECT(difference_of(whole, a).indices == (std::vector<std::int32_t>{0, 6, 7, 8, 9}), "the complement is the difference from the whole manifold");

  // spans on one line
  EXPECT(show(union_of(span({Extent{0, 0, 10}}, std::nullopt, "s"), span({Extent{0, 5, 20}}, std::nullopt, "s"))) == "0-20", "overlapping spans join");
  EXPECT(show(union_of(span({Extent{0, 0, 10}}, std::nullopt, "s"), span({Extent{0, 10, 20}}, std::nullopt, "s"))) == "0-20", "touching spans join");
  EXPECT(show(union_of(span({Extent{0, 0, 10}}, std::nullopt, "s"), span({Extent{0, 12, 20}}, std::nullopt, "s"))) == "0-10 12-20", "separate spans stay two members, in order");
  const Selection x = spans({{0, 10}, {20, 30}, {40, 50}}), y = spans({{5, 25}, {45, 60}});
  EXPECT(show(union_of(x, y)) == "0-30 40-60", "union of two sets of spans");
  EXPECT(show(intersection_of(x, y)) == "5-10 20-25 45-50", "intersection of two sets of spans");
  EXPECT(show(difference_of(x, y)) == "0-5 25-30 40-45", "difference of two sets of spans");
  EXPECT(show(difference_of(y, x)) == "10-20 50-60", "the reverse difference");
  EXPECT(show(difference_of(span({Extent{0, 0, 100}}, std::nullopt, "s"), x)) == "10-20 30-40 50-100", "the complement of events within the whole line");
  EXPECT(show(difference_of(x, spans({{0, 100}}))) == "" && difference_of(x, spans({{0, 100}})).type == Type::set, "a difference that removes everything is an empty set of spans");
  EXPECT(show(difference_of(spans({{0, 100}}), spans({{10, 20}, {15, 30}}))) == "0-10 30-100", "a subtrahend's overlapping spans are merged first");
  EXPECT(difference_of(x, y).unit == "s", "the result keeps the unit");
  const Selection tiles = tiled(Tiling{0, 10, 10, 4}, "s");                       // 0-10 10-20 20-30 30-40
  EXPECT(show(intersection_of(tiles, spans({{5, 35}}))) == "5-35", "a tiling is its members' intervals");
  EXPECT(show(difference_of(tiles, spans({{10, 20}}))) == "0-10 20-40", "a tiling minus one tile");

  // refusals
  EXPECT(throws([&] { union_of(a, x); }, "cannot be combined"), "indices with spans are refused");
  EXPECT(throws([&] { union_of(a, distance(3, 1.0, "mm")); }, "resolve_distance"), "a distance is refused with what to do");
  EXPECT(throws([&] { union_of(x, spans({{0, 1}}, "Hz")); }, "two units"), "spans in two units are refused");
  EXPECT(throws([&] { union_of(span({Extent{0, 5, 5}}, std::nullopt, "s"), x); }, "instant"), "an instant is refused");
  EXPECT(throws([&] { union_of(span({Extent{0, 0, 1}, Extent{1, 0, 1}}), x); }, "box"), "a box is refused");
  EXPECT(throws([&] { union_of(elements_grid(4), a); }, "grid"), "a grid is refused");
  EXPECT(throws([&] { intersection_of(set_of_members({0, 1, 1, 0}), a); }, "per element"), "a set per element is refused");

  std::cout << (failures ? "FAIL" : "PASS") << " test_selection_combine\n";
  return failures ? 1 : 0;
}
