// THE FORM `reduce` with the rules `minimum` and `maximum` (L-ME01; nxr/session/describe.h): a field reduced over ALL the cells of its manifold, one value a
// channel, on a manifold of one point; run by nxr::selection::roll_values (the measures registry's merge rules). Synthetic fields only.
//   golden        torch's amin and amax over the cells (session/test/golden/gen_reduce.py, reduce_golden.txt): points and a lattice, 1, 2, 3 and 8 channels, a
//                 single cell; the engine's float32 values equal the float32-rounded extremes (the values are float32, so the extremes are exact)
//   NaN           a NaN among the cells gives NaN in its channel, the other channels unharmed
//   the document  states `rule`
//   refusals      on attributes: no or an unknown rule, a to manifold that is not one point, a complex field
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>

#include "golden_cases.h"
#include "nxr/io/classes/classes.h"
#include "nxr/session/describe.h"

namespace cl = nxr::io::classes;
using nxr::io::Json;
using namespace nxr::session;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {
bool refused_with(const std::function<void()>& f, const std::string& words) {
  try {
    f();
  } catch (const std::exception& e) {
    const bool found = std::string(e.what()).find(words) != std::string::npos;
    if (!found) std::printf("  refused, but not as expected (wanted \"%s\"): %s\n", words.c_str(), e.what());
    return found;
  }
  std::printf("  not refused (wanted \"%s\")\n", words.c_str());
  return false;
}
std::vector<float> values_of(const std::shared_ptr<cl::Field>& f) {
  const auto bytes = f->array("values")->read();
  std::vector<float> v(bytes.size() / sizeof(float));
  std::memcpy(v.data(), bytes.data(), bytes.size());
  return v;
}
std::shared_ptr<cl::Manifold> one_point() { return cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 0}, {1, 3}), "one point"); }
}  // namespace

int main() {
  const golden::Cases golden = golden::Cases::read(std::string(NXR_SESSION_GOLDEN_DIR) + "/reduce_golden.txt");
  const auto result_on = one_point();
  for (const auto& name : golden.order) {
    const auto& shape = golden.at(name, "shape");
    const std::int64_t channels = golden.whole(name, "channels");
    std::int64_t cells = 1;
    for (const double d : shape) cells *= static_cast<std::int64_t>(d);
    std::shared_ptr<cl::Manifold> on;
    if (shape.size() == 3) on = cl::Manifold::volume({static_cast<std::int64_t>(shape[0]), static_cast<std::int64_t>(shape[1]), static_cast<std::int64_t>(shape[2])}, {}, {"i", "j", "k"}, "grid");
    else on = cl::Manifold::points(cl::memory_source(std::vector<double>(static_cast<std::size_t>(3 * cells), 1.0), {cells, 3}), "cloud");
    const auto& x = golden.at(name, "x");
    const auto field = cl::Field::made(on, cl::memory_source(std::vector<float>(x.begin(), x.end()), {cells, channels}), "x", channels == 1 ? "scalar" : "vector3", "1");
    for (const std::string rule : {"minimum", "maximum"}) {
      const auto op = cl::Operator::function("reduce", on, result_on, {{"rule", rule}}, {}, rule);
      CHECK(op->property("library") == "L-ME01" && op->form() == "reduce");
      const std::string out = "r " + name + " " + rule;   // one output id a case and rule: an id names one object (#440), and the cases differ in their channels
      const Composition composition{{field}, {{op, {{"x", field->id()}}, out, "r"}}, {out}};
      const Json fits = check_fits(composition);
      CHECK(fits.back()["channels"] == channels && fits.back()["manifold"]["id"] == result_on->id());
      CHECK(describe(composition).document["operators"][0]["params"]["rule"] == rule);
      const auto held = std::dynamic_pointer_cast<cl::Field>(execute(composition).at(out));
      CHECK(held != nullptr);
      if (!held) continue;
      const auto got = values_of(held);
      const auto& want = golden.at(name, rule);
      CHECK(got.size() == want.size());
      for (std::size_t k = 0; k < want.size() && k < got.size(); ++k) CHECK(got[k] == static_cast<float>(want[k]));
    }
  }

  // NaN in one channel's cells: that channel NaN, the other as it is
  {
    const auto on = cl::Manifold::points(cl::memory_source(std::vector<double>(9, 1.0), {3, 3}), "cloud");
    const auto field = cl::Field::made(on, cl::memory_source(std::vector<float>{1, 5, std::nanf(""), 4, 3, 6}, {3, 2}), "x", "vector2", "1");
    const auto op = cl::Operator::function("reduce", on, result_on, {{"rule", "maximum"}}, {}, "most");
    const auto held = std::dynamic_pointer_cast<cl::Field>(execute(Composition{{field}, {{op, {{"x", field->id()}}, "r nan", "r"}}, {"r nan"}}).at("r nan"));
    const auto got = values_of(held);
    CHECK(got.size() == 2 && std::isnan(got[0]) && got[1] == 6.0f);
  }

  // A ONE-CELL FIELD BROADCAST over the cells of add and multiply (#372): rescaling to [0, 1] by the extremes, shift by the (negated) minimum, a reduction made once
  {
    const auto on = cl::Manifold::points(cl::memory_source(std::vector<double>(12, 1.0), {4, 3}), "cloud");
    const auto field = cl::Field::made(on, cl::memory_source(std::vector<float>{1, 5, 3, 2, 2, 9, 4, 4}, {4, 2}), "x", "vector2", "1");
    const auto lowest = cl::Operator::function("reduce", on, result_on, {{"rule", "minimum"}}, {}, "lowest");
    const auto negate = cl::Operator::function("multiply", result_on, result_on, {{"c", -1.0}}, {}, "negate");
    const auto shift = cl::Operator::function("add", on, on, {}, {}, "shift");
    const Composition full{{field}, {{lowest, {{"x", field->id()}}, "low", "low"}, {negate, {{"x", "low"}}, "neg", "neg"}, {shift, {{"x", field->id()}, {"y", "neg"}}, "shifted", "shifted"}}, {"shifted"}};
    const Json fits = check_fits(full);
    CHECK(fits.back()["channels"] == 2 && fits.back()["manifold"]["id"] == on->id());
    const auto held = std::dynamic_pointer_cast<cl::Field>(execute(full).at("shifted"));
    CHECK(held != nullptr);
    if (held) {
      const auto got = values_of(held);
      const std::vector<float> want{0, 3, 2, 0, 1, 7, 3, 2};   // x minus each channel's minimum (1 and 2)
      CHECK(got.size() == want.size());
      for (std::size_t k = 0; k < want.size() && k < got.size(); ++k) CHECK(got[k] == want[k]);
    }
    // a one-cell field of one channel scales every value of every channel
    const auto scale = cl::Field::made(result_on, cl::memory_source(std::vector<float>{0.5f}, {1}), "scale", "scalar", "1");
    const auto times = cl::Operator::function("multiply", on, on, {}, {}, "times");
    const auto scaled = std::dynamic_pointer_cast<cl::Field>(execute(Composition{{field, scale}, {{times, {{"x", field->id()}, {"y", scale->id()}}, "scaled", "scaled"}}, {"scaled"}}).at("scaled"));
    CHECK(scaled != nullptr);
    if (scaled) {
      const auto got = values_of(scaled);
      const std::vector<float> want{0.5f, 2.5f, 1.5f, 1.0f, 1.0f, 4.5f, 2.0f, 2.0f};
      CHECK(got.size() == want.size());
      for (std::size_t k = 0; k < want.size() && k < got.size(); ++k) CHECK(got[k] == want[k]);
    }
    // x of ONE cell and two channels times a one-cell, one-channel value: the value scales both channels (not read as two elements)
    {
      const auto single = cl::Field::made(result_on, cl::memory_source(std::vector<float>{3, 4}, {1, 2}), "single", "vector2", "1");
      const auto once = cl::Operator::function("multiply", result_on, result_on, {}, {}, "once");
      const auto got = std::dynamic_pointer_cast<cl::Field>(execute(Composition{{single, scale}, {{once, {{"x", single->id()}, {"y", scale->id()}}, "s", "s"}}, {"s"}}).at("s"));
      CHECK(got != nullptr);
      if (got) CHECK((values_of(got) == std::vector<float>{1.5f, 2.0f}));
    }
    // a field of two cells is no broadcast
    const auto two = cl::Manifold::points(cl::memory_source(std::vector<double>(6, 1.0), {2, 3}), "two points");
    const auto pair = cl::Field::made(two, cl::memory_source(std::vector<float>{1, 2, 3, 4}, {2, 2}), "pair", "vector2", "1");
    CHECK(refused_with([&] { check_fits(Composition{{field, pair}, {{times, {{"x", field->id()}, {"y", pair->id()}}, "bad", ""}}, {"bad"}}); }, "y is not x's shape"));
  }

  // refusals, on attributes
  {
    const auto on = cl::Manifold::points(cl::memory_source(std::vector<double>(9, 1.0), {3, 3}), "cloud");
    const auto line = cl::Manifold::line(1, 1.0, "s", 0.0, "clock");
    const auto two_points = cl::Manifold::points(cl::memory_source(std::vector<double>(6, 1.0), {2, 3}), "two points");
    const auto field = cl::Field::made(on, cl::memory_source(std::vector<float>{1, 2, 3}, {3}), "x", "scalar", "1");
    auto fits = [&](const Json& params, const std::shared_ptr<cl::Manifold>& to) {
      const auto op = cl::Operator::function("reduce", on, to, params, {}, "reduce");
      return [=] { check_fits(Composition{{field}, {{op, {{"x", field->id()}}, "r", ""}}, {"r"}}); };
    };
    CHECK(refused_with(fits(Json::object(), result_on), "params.rule is 'minimum' or 'maximum'"));
    CHECK(refused_with(fits({{"rule", "median"}}, result_on), "params.rule is 'minimum' or 'maximum'"));
    CHECK(refused_with(fits({{"rule", "minimum"}}, two_points), "its to manifold is one point"));
    CHECK(refused_with(fits({{"rule", "minimum"}}, on), "its to manifold is one point"));
    const auto spectrum = cl::Field::made(on, cl::memory_source(std::vector<float>{1, 0, 2, 0, 3, 0}, {3, 2}), "spectrum", "complex", "1");
    const auto op = cl::Operator::function("reduce", on, result_on, {{"rule", "maximum"}}, {}, "reduce");
    CHECK(refused_with([&] { check_fits(Composition{{spectrum}, {{op, {{"x", spectrum->id()}}, "r", ""}}, {"r"}}); }, "a complex field has no order"));
  }

  if (failures) std::printf("FAIL test_form_reduce (%d)\n", failures);
  else std::printf("PASS test_form_reduce\n");
  return failures ? 1 : 0;
}
