// A POINTWISE FORMULA THAT READS FIELDS (issue #372; L-P11, the form `expression`; nxr/session/describe.h): the variables of an expression may name input fields of
// its step (the step's `inputs` roles, a role being the variable's name) besides the manifold's coordinates. A field on the expression's manifold is read at each cell;
// a field of one cell (a reduction's output, one value a channel) is broadcast to every cell. One channel each. Synthetic only.
//   min-max rescaling  reduce (minimum), reduce (maximum), then the expression (value - low) / (high - low): on a cloud of points and on a lattice, the C++
//                      engine's values equal the formula evaluated by hand
//   mixed              coordinates and fields in one formula; two formulas (two components) reading one field
//   the document       states each input field's role and id in the operator's `inputs`
//   refusals           on attributes: a role that is also a coordinate, a field of several channels, a field on another manifold of more than one cell, an input no
//                      formula reads, a variable that is neither a coordinate nor an input, an input given the role `positions`
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>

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
std::shared_ptr<cl::Field> field_on(const std::shared_ptr<cl::Manifold>& on, std::vector<float> values, const std::string& name, std::int64_t channels = 1) {
  const auto cells = static_cast<std::int64_t>(values.size()) / channels;
  return cl::Field::made(on, cl::memory_source(std::move(values), {cells, channels}), name, channels == 1 ? "scalar" : "vector" + std::to_string(channels), "1");
}
// the fields rescaled to [0, 1]: reduce to the minimum and to the maximum, then the formula
void rescale(const std::shared_ptr<cl::Manifold>& on, const std::shared_ptr<cl::Field>& field, const std::vector<float>& want) {
  const auto one = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 0}, {1, 3}), "one point");
  const auto least = cl::Operator::function("reduce", on, one, {{"rule", "minimum"}}, {}, "least");
  const auto most = cl::Operator::function("reduce", on, one, {{"rule", "maximum"}}, {}, "most");
  const auto unit = cl::Operator::function("expression", on, on, {{"expression", "(value - low) / (high - low)"}, {"unit", "1"}}, {}, "rescale");
  const Composition composition{{field},
                                {{least, {{"x", field->id()}}, "low", "low"}, {most, {{"x", field->id()}}, "high", "high"}, {unit, {{"value", field->id()}, {"low", "low"}, {"high", "high"}}, "scaled", "scaled"}},
                                {"scaled"}};
  const Json fits = check_fits(composition);
  CHECK(fits.back()["manifold"]["id"] == on->id() && fits.back()["channels"] == 1);
  const Json document = describe(composition).document;
  const Json& step = document["operators"][2];
  CHECK(step["form"] == "expression" && step["inputs"]["value"] == field->id() && step["inputs"]["low"] == "low" && step["inputs"]["high"] == "high");
  const auto held = std::dynamic_pointer_cast<cl::Field>(execute(composition).at("scaled"));
  CHECK(held != nullptr);
  if (!held) return;
  const auto got = values_of(held);
  CHECK(got.size() == want.size());
  double worst = 0;
  for (std::size_t k = 0; k < want.size() && k < got.size(); ++k) worst = std::max(worst, static_cast<double>(std::abs(got[k] - want[k])));
  std::printf("  rescaled on %s: worst difference %g\n", on->name().c_str(), worst);
  CHECK(worst < 1e-6);
}
}  // namespace

int main() {
  // min-max rescaling on points: values 2 5 3 9 4 -> (v - 2) / 7
  const auto cloud = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0, 4, 0, 0}, {5, 3}), "cloud");
  const std::vector<float> intensity{2, 5, 3, 9, 4};
  std::vector<float> want;
  for (const float v : intensity) want.push_back((v - 2.0f) / 7.0f);
  rescale(cloud, field_on(cloud, intensity, "intensity"), want);

  // and on a lattice (4 x 3 x 2 voxels)
  const auto grid = cl::Manifold::volume({4, 3, 2}, {}, {"i", "j", "k"}, "grid");
  std::vector<float> volume_values(24), volume_want;
  for (std::size_t k = 0; k < 24; ++k) volume_values[k] = static_cast<float>((k * 7) % 11) - 3.0f;   // -3 .. 7
  const float low = *std::min_element(volume_values.begin(), volume_values.end()), high = *std::max_element(volume_values.begin(), volume_values.end());
  for (const float v : volume_values) volume_want.push_back((v - low) / (high - low));
  rescale(grid, field_on(grid, volume_values, "volume intensity"), volume_want);

  // coordinates and fields together, a one-cell field broadcast; two formulas (two components) reading one field
  {
    const auto one = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 0}, {1, 3}), "one point");
    const auto scale = field_on(one, {10.0f}, "scale");
    const auto bump = field_on(cloud, intensity, "bump");
    const auto mixed = cl::Operator::function("expression", cloud, cloud, {{"expression", "x * scale + bump"}}, {}, "mixed");
    const auto held = std::dynamic_pointer_cast<cl::Field>(execute(Composition{{scale, bump}, {{mixed, {{"scale", scale->id()}, {"bump", bump->id()}}, "m", "m"}}, {"m"}}).at("m"));
    const auto got = values_of(held);
    for (std::size_t k = 0; k < 5; ++k) CHECK(got.at(k) == static_cast<float>(10.0 * static_cast<double>(k) + intensity[k]));
    const auto twice = cl::Operator::function("expression", cloud, cloud, {{"expression", Json::array({"bump * 2", "bump * 3"})}, {"value_type", "vector"}}, {}, "two components");
    const auto pair = std::dynamic_pointer_cast<cl::Field>(execute(Composition{{bump}, {{twice, {{"bump", bump->id()}}, "p", "p"}}, {"p"}}).at("p"));
    const auto both = values_of(pair);
    CHECK(both.size() == 10);
    for (std::size_t k = 0; k < 5 && both.size() == 10; ++k) CHECK(both[2 * k] == 2 * intensity[k] && both[2 * k + 1] == 3 * intensity[k]);
  }

  // refusals, on attributes
  {
    const auto bump = field_on(cloud, intensity, "bump");
    const auto other = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 0, 1, 1, 1}, {2, 3}), "two points");
    const auto stranger = field_on(other, {1.0f, 2.0f}, "stranger");
    const auto pairs = field_on(cloud, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, "pairs", 2);
    const auto edges_of = [&](const std::string& formula, const std::map<std::string, std::string>& reads, const std::vector<std::shared_ptr<cl::Field>>& given) {
      const auto op = cl::Operator::function("expression", cloud, cloud, {{"expression", formula}}, {}, "formula");
      return [=] { check_fits(Composition{given, {{op, reads, "r", ""}}, {"r"}}); };
    };
    CHECK(refused_with(edges_of("x + bump", {{"x", bump->id()}}, {bump}), "both a coordinate its manifold offers"));
    CHECK(refused_with(edges_of("bump", {{"bump", pairs->id()}}, {pairs}), "2 channels"));
    CHECK(refused_with(edges_of("bump", {{"bump", stranger->id()}}, {stranger}), "neither the manifold the expression is on nor one of one cell"));
    CHECK(refused_with(edges_of("x", {{"bump", bump->id()}}, {bump}), "read by no formula"));
    CHECK(refused_with(edges_of("x + bump + other", {{"bump", bump->id()}}, {bump}), "reads 'other'"));
    CHECK(refused_with(edges_of("bump", {{"positions", bump->id()}}, {bump}), "names the manifold's positions array"));
    CHECK(refused_with(edges_of("bump", {{"bump", "nothing"}}, {bump}), "not a field given or made before it"));
  }

  if (failures) std::printf("FAIL test_expression_reads_fields (%d)\n", failures);
  else std::printf("PASS test_expression_reads_fields\n");
  return failures ? 1 : 0;
}
