// THE FORM `channel_map` (L-O02: a dense map on the channel factor, the identity on the cells; nxr/session/describe.h): at every cell y = W x + bias (+ an
// added field), then the rectifier when stated, in one pass. Synthetic fields only.
//   golden        torch's linear layer (session/test/golden/gen_channel_map.py, channel_map_golden.txt): 2 -> 3 channels with a bias, 3 -> 5 with a bias, a
//                 residual and the rectifier, 4 -> 1 without a bias, 1 -> 8 with the rectifier; the engine's float32 values agree within 1e-5 (1 + |y|)
//   the document  states `relu` (false unless said)
//   refusals      on attributes, naming the operator: weights that are not [out, in] for the field's channels, a bias or an added field of another shape, a flag
//                 that is no flag, a to manifold that is not the field's own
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
std::shared_ptr<const cl::ArraySource> floats(const std::vector<double>& v, std::vector<std::int64_t> shape) {
  return cl::memory_source(std::vector<float>(v.begin(), v.end()), std::move(shape));
}
std::shared_ptr<cl::Manifold> cloud(std::int64_t count, const std::string& name) {
  std::vector<double> positions(static_cast<std::size_t>(3 * count));
  for (std::size_t k = 0; k < positions.size(); ++k) positions[k] = static_cast<double>(k % 7);
  return cl::Manifold::points(cl::memory_source(positions, {count, 3}), name);
}
}  // namespace

int main() {
  const golden::Cases golden = golden::Cases::read(std::string(NXR_SESSION_GOLDEN_DIR) + "/channel_map_golden.txt");
  for (const auto& name : golden.order) {
    const std::int64_t cells = golden.whole(name, "cells"), cin = static_cast<std::int64_t>(golden.at(name, "channels")[0]), cout = static_cast<std::int64_t>(golden.at(name, "channels")[1]);
    const bool relu = golden.whole(name, "relu") != 0, bias_given = golden.whole(name, "bias_given") != 0, add_given = golden.whole(name, "add_given") != 0;
    const auto on = cloud(cells, "cloud");
    const auto x = cl::Field::made(on, floats(golden.at(name, "x"), {cells, cin}), "x", cin == 1 ? "scalar" : cin == 2 ? "vector2" : "vector3", "1");
    std::map<std::string, std::shared_ptr<const cl::ArraySource>> arrays{{"weights", floats(golden.at(name, "weights"), {cout, cin})}};
    if (bias_given) arrays["bias"] = floats(golden.at(name, "bias"), {cout});
    const auto op = cl::Operator::function("channel_map", on, on, relu ? Json{{"relu", true}} : Json::object(), arrays, name);
    CHECK(op->property("library") == "L-O02" && op->form() == "channel_map");
    std::vector<std::shared_ptr<cl::Field>> fields{x};
    std::map<std::string, std::string> reads{{"x", x->id()}};
    if (add_given) {
      const auto added = cl::Field::made(on, floats(golden.at(name, "add"), {cells, cout}), "added", "scalar", "1");
      fields.push_back(added);
      reads["add"] = added->id();
    }
    const Composition composition{fields, {{op, reads, "y", "y"}}, {"y"}};
    const Json fits = check_fits(composition);
    CHECK(fits.back()["channels"] == cout && fits.back()["manifold"]["id"] == on->id());
    CHECK(describe(composition).document["operators"][0]["params"]["relu"] == relu);
    const auto held = std::dynamic_pointer_cast<cl::Field>(execute(composition).at("y"));
    CHECK(held != nullptr);
    if (!held) continue;
    const auto bytes = held->array("values")->read();
    const auto& y = golden.at(name, "y");
    CHECK(bytes.size() == y.size() * sizeof(float));
    double worst = 0;
    for (std::size_t k = 0; k < y.size() && (k + 1) * sizeof(float) <= bytes.size(); ++k) {
      float v;
      std::memcpy(&v, bytes.data() + k * sizeof(float), sizeof(float));
      worst = std::max(worst, std::abs(v - y[k]) / (1.0 + std::abs(y[k])));
    }
    if (!(worst < 1e-5)) std::printf("  %s: worst relative difference %g\n", name.c_str(), worst);
    CHECK(worst < 1e-5);
  }

  // refusals, on attributes
  {
    const auto on = cloud(4, "cloud"), elsewhere = cloud(4, "elsewhere");
    const auto x = cl::Field::made(on, floats(std::vector<double>(8, 1.0), {4, 2}), "x", "vector2", "1");
    auto fits = [&](const std::shared_ptr<cl::Operator>& op, std::vector<std::shared_ptr<cl::Field>> more = {}) {
      std::vector<std::shared_ptr<cl::Field>> given{x};
      std::map<std::string, std::string> reads{{"x", x->id()}};
      for (const auto& f : more) given.push_back(f), reads["add"] = f->id();
      return [=] { check_fits(Composition{given, {{op, reads, "y", ""}}, {"y"}}); };
    };
    auto make = [&](const Json& params, std::map<std::string, std::shared_ptr<const cl::ArraySource>> arrays, std::shared_ptr<cl::Manifold> to = nullptr) {
      return cl::Operator::function("channel_map", on, to ? to : on, params, std::move(arrays), "map");
    };
    const auto weights = floats(std::vector<double>(6, 1.0), {3, 2});
    CHECK(refused_with(fits(make({{"relu", "no"}}, {{"weights", weights}})), "params.relu is true or false"));
    CHECK(refused_with(fits(make({}, {{"weights", floats(std::vector<double>(9, 1.0), {3, 3})}})), "weights [3, 3] are not [out, 2]"));
    CHECK(refused_with(fits(make({}, {{"weights", weights}, {"bias", floats({1, 2}, {2})}})), "the bias [2] is not one a channel (3)"));
    CHECK(refused_with(fits(make({}, {{"weights", weights}}), {cl::Field::made(on, floats(std::vector<double>(8, 1.0), {4, 2}), "wrong", "vector2", "1")}), "the added field"));
    CHECK(refused_with(fits(make({}, {{"weights", weights}}, elsewhere)), "its to manifold is"));
  }

  if (failures) std::printf("FAIL test_form_channel_map (%d)\n", failures);
  else std::printf("PASS test_form_channel_map\n");
  return failures ? 1 : 0;
}
