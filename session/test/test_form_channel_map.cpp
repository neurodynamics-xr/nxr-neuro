// THE FORM `channel_map` (L-O02: a dense map on the channel factor, the identity on the cells; nxr/session/describe.h): at every cell y = W x + bias (+ an
// added field), then the rectifier when stated, in one pass. Synthetic fields only.
//   golden        torch's linear layer (session/test/golden/gen_channel_map.py, channel_map_golden.txt): 2 -> 3 channels with a bias, 3 -> 5 with a bias, a
//                 residual and the rectifier, 4 -> 1 without a bias, 1 -> 8 with the rectifier; the engine's float32 values agree within 1e-5 (1 + |y|)
//   the document  states `relu` (false unless said)
//   refusals      on attributes, naming the operator: weights that are not [out, in] for the field's channels, a bias or an added field of another shape, a flag
//                 that is no flag, a to manifold that is not the field's own
#include <algorithm>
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
    CHECK(op->property("linear") == Json(!relu && !bias_given));   // linear only without a bias (affine) and without the rectifier (not linear): #374
    std::vector<std::shared_ptr<cl::Field>> fields{x};
    std::map<std::string, std::string> reads{{"x", x->id()}};
    if (add_given) {
      const auto added = cl::Field::made(on, floats(golden.at(name, "add"), {cells, cout}), "added", "scalar", "1");
      fields.push_back(added);
      reads["add"] = added->id();
    }
    const std::string out = "y " + name;   // one output id a case: an id names one object (#440), and the cases differ in their channels
    const Composition composition{fields, {{op, reads, out, "y"}}, {out}};
    const Json fits = check_fits(composition);
    CHECK(fits.back()["channels"] == cout && fits.back()["manifold"]["id"] == on->id());
    CHECK(describe(composition).document["operators"][0]["params"]["relu"] == relu);
    const auto held = std::dynamic_pointer_cast<cl::Field>(execute(composition).at(out));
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

  // THE PLAN: a sum of channel maps over k inputs (a = W1 x1 + b1; b = W2 x2 + a; t = b + e; c = max(W3 x3 + t, 0); then c times a weight a cell) runs as ONE
  // step: one product over the stacked inputs, the added field and the rectifier in its epilogue, the multiply fused after it; its values are those of the
  // unfused chain (the same composition with every intermediate held, so nothing is fused) and of the sum computed here
  {
    const std::int64_t n = 300, out = 4;
    const std::vector<std::int64_t> widths{3, 5, 2};
    const auto on = cloud(n, "cloud");
    auto values = [](std::int64_t count, double seed) {
      std::vector<double> v(static_cast<std::size_t>(count));
      for (std::size_t k = 0; k < v.size(); ++k) v[k] = std::sin(seed * static_cast<double>(k + 1)) * 0.9;
      return v;
    };
    std::vector<std::vector<double>> xs, ws;
    std::vector<std::shared_ptr<cl::Field>> fields;
    for (std::size_t i = 0; i < widths.size(); ++i) {
      xs.push_back(values(n * widths[i], 0.37 + 0.11 * static_cast<double>(i)));
      ws.push_back(values(out * widths[i], 1.3 + 0.7 * static_cast<double>(i)));
      fields.push_back(cl::Field::made(on, floats(xs.back(), {n, widths[i]}), "x" + std::to_string(i), "scalar", "1"));
    }
    const auto bias = values(out, 2.9), extra = values(n * out, 0.23), weight = values(n, 0.71);
    const auto e = cl::Field::made(on, floats(extra, {n, out}), "e", "scalar", "1");
    fields.push_back(e);
    const auto map = [&](std::size_t i, bool relu, bool with_bias) {
      std::map<std::string, std::shared_ptr<const cl::ArraySource>> arrays{{"weights", floats(ws[i], {out, widths[i]})}};
      if (with_bias) arrays["bias"] = floats(bias, {out});
      return cl::Operator::function("channel_map", on, on, Json{{"relu", relu}}, arrays, "part " + std::to_string(i));
    };
    const auto plus = cl::Operator::function("add", on, on, Json::object(), {}, "sum");
    const auto scale = cl::Operator::function("multiply", on, on, Json{{"over", "cells"}}, {{"y", floats(weight, {n})}}, "weight a cell");
    Composition sum{fields,
                    {{map(0, false, true), {{"x", fields[0]->id()}}, "a", ""},
                     {map(1, false, false), {{"x", fields[1]->id()}, {"add", "a"}}, "b", ""},
                     {plus, {{"x", "b"}, {"y", e->id()}}, "t", ""},
                     {map(2, true, false), {{"x", fields[2]->id()}, {"add", "t"}}, "c", ""},
                     {scale, {{"x", "c"}}, "weighted", ""}},
                    {"weighted"}};
    Json record;
    const auto fused = execute(sum, &record);
    CHECK(record["steps"].size() == 1);
    if (record["steps"].size() == 1) {
      const Json& step = record["steps"][0];
      CHECK(step["form"] == "channel_map" && step["parts"] == 3 && step["absorbed"] == 3 && step["epilogue"] == Json::array({"multiply"}));
    }
    Composition unfused = sum;
    unfused.held = {"a", "b", "t", "c", "weighted"};
    Json unfused_record;
    const auto chain = execute(unfused, &unfused_record);
    CHECK(unfused_record["steps"].size() == 5);
    const auto read = [](const std::shared_ptr<cl::Instance>& held) {
      const auto bytes = std::dynamic_pointer_cast<cl::Field>(held)->array("values")->read();
      std::vector<float> v(bytes.size() / sizeof(float));
      std::memcpy(v.data(), bytes.data(), bytes.size());
      return v;
    };
    const auto got = read(fused.at("weighted")), want_chain = read(chain.at("weighted"));
    double worst = 0, worst_chain = 0;
    for (std::int64_t c = 0; c < n; ++c)
      for (std::int64_t o = 0; o < out; ++o) {
        double y = bias[static_cast<std::size_t>(o)] + extra[static_cast<std::size_t>(c * out + o)];
        for (std::size_t i = 0; i < widths.size(); ++i)
          for (std::int64_t m = 0; m < widths[i]; ++m)
            y += ws[i][static_cast<std::size_t>(o * widths[i] + m)] * xs[i][static_cast<std::size_t>(c * widths[i] + m)];
        y = std::max(y, 0.0) * weight[static_cast<std::size_t>(c)];
        const std::size_t k = static_cast<std::size_t>(c * out + o);
        worst = std::max(worst, std::abs(got[k] - y) / (1 + std::abs(y)));
        worst_chain = std::max(worst_chain, static_cast<double>(std::abs(got[k] - want_chain[k])) / (1 + std::abs(y)));
      }
    if (!(worst < 1e-5 && worst_chain < 1e-5)) std::printf("  sum of channel maps: worst %g against the sum, %g against the unfused chain\n", worst, worst_chain);
    CHECK(worst < 1e-5 && worst_chain < 1e-5);
  }

  // THE PLAN, GATHER: a graph convolution, rel = W1 x; s = the neighbours' sum of rel; y = W2 x + s: two steps (the second sums the neighbours of rel in its
  // epilogue, the neighbours' sum never made), the values of the unfused chain
  {
    const std::int64_t n = 50, cin = 3, out = 2;
    const auto on = cloud(n, "cloud");
    std::vector<double> xv(static_cast<std::size_t>(n * cin)), w1(static_cast<std::size_t>(out * cin)), w2(static_cast<std::size_t>(out * cin));
    for (std::size_t k = 0; k < xv.size(); ++k) xv[k] = std::cos(0.3 * static_cast<double>(k));
    for (std::size_t k = 0; k < w1.size(); ++k) w1[k] = std::sin(1.1 * static_cast<double>(k) + 0.2), w2[k] = std::cos(0.7 * static_cast<double>(k));
    std::vector<std::int32_t> table(static_cast<std::size_t>(n * 3), -1);
    for (std::int64_t c = 0; c < n; ++c) {
      table[static_cast<std::size_t>(3 * c)] = static_cast<std::int32_t>((c + 1) % n);
      table[static_cast<std::size_t>(3 * c + 1)] = static_cast<std::int32_t>((c + n - 1) % n);
      if (c % 2 == 0) table[static_cast<std::size_t>(3 * c + 2)] = static_cast<std::int32_t>((c + 7) % n);
    }
    const auto x = cl::Field::made(on, floats(xv, {n, cin}), "x", "scalar", "1");
    const auto rel = cl::Operator::function("channel_map", on, on, Json::object(), {{"weights", floats(w1, {out, cin})}}, "rel");
    const auto root = cl::Operator::function("channel_map", on, on, Json{{"relu", true}}, {{"weights", floats(w2, {out, cin})}}, "root");
    const auto neighbours = cl::Operator::function("neighbour_sum", on, on, Json::object(), {{"table", cl::memory_source(table, {n, 3})}}, "neighbours");
    Composition graph{{x}, {{rel, {{"x", x->id()}}, "r", ""}, {neighbours, {{"x", "r"}}, "s", ""}, {root, {{"x", x->id()}, {"add", "s"}}, "y", ""}}, {"y"}};
    Json record, unfused_record;
    const auto fused = execute(graph, &record);
    Composition unfused = graph;
    unfused.held = {"r", "s", "y"};
    const auto chain = execute(unfused, &unfused_record);
    CHECK(record["steps"].size() == 2 && unfused_record["steps"].size() == 3);
    if (record["steps"].size() == 2) CHECK(record["steps"][1]["gathered"] == 1 && record["steps"][1]["form"] == "channel_map");
    const auto read = [](const std::shared_ptr<cl::Instance>& held) {
      const auto bytes = std::dynamic_pointer_cast<cl::Field>(held)->array("values")->read();
      std::vector<float> v(bytes.size() / sizeof(float));
      std::memcpy(v.data(), bytes.data(), bytes.size());
      return v;
    };
    const auto got = read(fused.at("y")), want = read(chain.at("y"));
    double worst = 0;
    for (std::size_t k = 0; k < got.size(); ++k) worst = std::max(worst, static_cast<double>(std::abs(got[k] - want[k])) / (1 + std::abs(want[k])));
    if (!(worst < 1e-5)) std::printf("  gathered neighbours' sum: worst %g against the unfused chain\n", worst);
    CHECK(got.size() == want.size() && worst < 1e-5);
  }

  // THE VALUE TYPE `features` (#373): a channel map to more than three channels types its output features, the document and the made field alike; to at most three it keeps the
  // input's type; a features field is refused with up to three channels
  {
    const auto on = cloud(6, "cloud");
    const auto x = cl::Field::made(on, floats(std::vector<double>(6, 1.0), {6, 1}), "x", "scalar", "1");
    for (const std::int64_t out : {2, 3, 4, 8}) {
      const auto op = cl::Operator::function("channel_map", on, on, Json{{"relu", false}}, {{"weights", floats(std::vector<double>(static_cast<std::size_t>(out), 0.5), {out, 1})}}, "to " + std::to_string(out));
      const std::string held_as = "features_y" + std::to_string(out);   // an id of its own: the memory store keeps one row an id
      const Composition composition{{x}, {{op, {{"x", x->id()}}, held_as, held_as}}, {held_as}};
      const Json fits = check_fits(composition);
      const Json want = out > 3 ? Json("features") : Json("scalar");
      CHECK(fits.back()["value_type"] == want);
      const auto made = std::dynamic_pointer_cast<cl::Field>(execute(composition).at(held_as));
      CHECK(made && made->property("value_type") == want && made->property("n_components") == out);
    }
    CHECK(refused_with([&] { cl::Field::made(on, floats(std::vector<double>(18, 1.0), {6, 3}), "three", "features", "1"); }, "features are more than three channels"));
    const auto five = cl::Field::made(on, floats(std::vector<double>(30, 1.0), {6, 5}), "five", "features", "1");
    CHECK(five->property("value_type") == "features" && five->property("n_components") == 5);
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
