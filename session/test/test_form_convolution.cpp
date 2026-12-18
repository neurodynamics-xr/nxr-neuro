// THE FORM `convolution` (L-F02's cell form on a lattice; nxr/session/describe.h): Cin -> Cout channels, a cubic kernel, a stride, zero padding, or transposed,
// with an epilogue (a bias, an added field, the rectifier) fused in the same pass. Synthetic volumes only.
//   golden        torch's conv3d / conv_transpose3d on random volumes (session/test/golden/gen_convolution.py, convolution_golden.txt): 2 -> 3 channels on 6 x 5 x 4
//                 with stride 1 (a residual add and the rectifier), stride 2, a pointwise kernel, an even kernel, and the transposed forms 3 -> 2 channels. The
//                 engine's float32 values agree within 1e-5 (1 + |y|); the reference is float64.
//   the grid      convolution_grid gives torch's shape and PLACES the output where its windows are centred: forward, output voxel o at the input's voxel index
//                 stride o + (kernel - 1) / 2 - pad; transposed, the input's index (o + pad - (kernel - 1) / 2) / stride
//   the document  states every parameter (stride, pad, transpose, relu), the kernel having no default
//   refusals      on attributes, naming the operator: the kernel, a flag that is no flag, weights, bias and added field of another shape, a to volume placed
//                 or sized otherwise, a lattice smaller than the kernel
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
std::vector<float> floats_of(const std::vector<double>& v) { return std::vector<float>(v.begin(), v.end()); }
std::shared_ptr<const cl::ArraySource> source(const std::vector<double>& v, std::vector<std::int64_t> shape) { return cl::memory_source(floats_of(v), std::move(shape)); }
std::string value_type_of(std::int64_t channels) { return channels == 1 ? "scalar" : "vector" + std::to_string(channels); }
}  // namespace

int main() {
  const golden::Cases golden = golden::Cases::read(std::string(NXR_SESSION_GOLDEN_DIR) + "/convolution_golden.txt");
  const std::vector<double> to_mm = {2, 0, 0, -5, 0, 2, 0, 3, 0, 0, 2, 1, 0, 0, 0, 1};   // 2 mm voxels, not at the origin

  for (const auto& name : golden.order) {
    const std::int64_t D = static_cast<std::int64_t>(golden.at(name, "input_shape")[0]), H = static_cast<std::int64_t>(golden.at(name, "input_shape")[1]),
                       W = static_cast<std::int64_t>(golden.at(name, "input_shape")[2]);
    const std::int64_t cin = static_cast<std::int64_t>(golden.at(name, "channels")[0]), cout = static_cast<std::int64_t>(golden.at(name, "channels")[1]);
    const std::int64_t kernel = golden.whole(name, "kernel"), stride = golden.whole(name, "stride"), pad = golden.whole(name, "pad");
    const bool transpose = golden.whole(name, "transpose") != 0, relu = golden.whole(name, "relu") != 0, bias_given = golden.whole(name, "bias_given") != 0,
               add_given = golden.whole(name, "add_given") != 0;
    const auto input = cl::Manifold::volume({D, H, W}, to_mm, {"i", "j", "k"}, "input", Json{{"name", "scs"}});
    const auto output = convolution_grid(input, kernel, stride, pad, transpose, "output");
    const auto& want_shape = golden.at(name, "output_shape");
    CHECK(output->property("shape") == (Json::array({want_shape[0], want_shape[1], want_shape[2]})));
    CHECK(output->property("coordinate_system") == input->property("coordinate_system") && output->property("axes") == input->property("axes"));
    const auto x = cl::Field::made(input, source(golden.at(name, "x"), {D * H * W, cin}), "x", value_type_of(cin), "1");
    Json params{{"kernel", kernel}};   // the others are stated only where they are not the default: the document states all
    if (stride != 1) params["stride"] = stride;
    if (pad != 0) params["pad"] = pad;
    if (transpose) params["transpose"] = true;
    if (relu) params["relu"] = true;
    std::map<std::string, std::shared_ptr<const cl::ArraySource>> arrays{{"weights", source(golden.at(name, "weights"), {transpose ? cin : cout, transpose ? cout : cin, kernel, kernel, kernel})}};
    if (bias_given) arrays["bias"] = source(golden.at(name, "bias"), {cout});
    const auto op = cl::Operator::function("convolution", input, output, params, arrays, name);
    CHECK(op->property("library") == "L-F02" && op->form() == "convolution");
    std::vector<std::shared_ptr<cl::Field>> fields{x};
    std::map<std::string, std::string> reads{{"x", x->id()}};
    if (add_given) {
      const std::int64_t cells = static_cast<std::int64_t>(want_shape[0] * want_shape[1] * want_shape[2]);
      const auto added = cl::Field::made(output, source(golden.at(name, "add"), {cells, cout}), "added", value_type_of(cout), "1");
      fields.push_back(added);
      reads["add"] = added->id();
    }
    const Composition composition{fields, {{op, reads, "y", "y"}}, {"y"}};
    const Json fits = check_fits(composition);
    CHECK(fits.back()["channels"] == cout && fits.back()["manifold"]["id"] == output->id());
    const Json document = describe(composition).document;
    const Json stated = document["operators"][0]["params"];
    CHECK(stated["kernel"] == kernel && stated["stride"] == stride && stated["pad"] == pad && stated["transpose"] == transpose && stated["relu"] == relu);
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

  // the placement of the output: an input voxel i is at 2 i - 5 mm (x), and the output voxel o at the input's index a o + b
  {
    const auto input = cl::Manifold::volume({6, 5, 4}, to_mm, {"i", "j", "k"}, "input");
    const auto down = convolution_grid(input, 3, 2, 1, false);   // o -> 2 o + 1 - 1 = 2 o: spacing 4 mm, the same origin
    const Json d = down->property("voxel_to_mm");
    CHECK(d[0][0] == 4.0 && d[0][3] == -5.0 && d[1][3] == 3.0 && d[2][3] == 1.0 && d[3][3] == 1.0);
    const auto even = convolution_grid(input, 2, 2, 0, false);   // o -> 2 o + 0.5: half a voxel in
    CHECK(even->property("voxel_to_mm")[0][3] == -4.0 && even->property("voxel_to_mm")[0][0] == 4.0);
    const auto up = convolution_grid(input, 2, 2, 0, true);   // the input's index (o - 0.5) / 2: spacing 1 mm, the first voxel a quarter of an input voxel before
    CHECK(up->property("voxel_to_mm")[0][0] == 1.0 && std::abs(up->property("voxel_to_mm")[0][3].get<double>() - (-5.5)) < 1e-12);
    CHECK(up->property("shape") == (Json::array({12, 10, 8})));
  }

  // refusals, on attributes
  {
    const auto input = cl::Manifold::volume({4, 4, 4}, to_mm, {"i", "j", "k"}, "input");
    const auto same = convolution_grid(input, 3, 1, 1, false, "same");
    const auto x = cl::Field::made(input, source(std::vector<double>(64 * 2, 1.0), {64, 2}), "x", "vector2", "1");
    auto weights = [](std::int64_t o, std::int64_t i, std::int64_t k) { return source(std::vector<double>(static_cast<std::size_t>(o * i * k * k * k), 0.5), {o, i, k, k, k}); };
    auto make = [&](const Json& params, std::map<std::string, std::shared_ptr<const cl::ArraySource>> arrays, std::shared_ptr<cl::Manifold> to = nullptr) {
      return cl::Operator::function("convolution", input, to ? to : same, params, std::move(arrays), "conv");
    };
    auto fits = [&](const std::shared_ptr<cl::Operator>& op, std::map<std::string, std::string> reads = {}) {
      reads.emplace("x", x->id());
      std::vector<std::shared_ptr<cl::Field>> given{x};
      return [=] { check_fits(Composition{given, {{op, reads, "y", ""}}, {"y"}}); };
    };
    CHECK(refused_with(fits(make(Json::object(), {{"weights", weights(3, 2, 3)}})), "params.kernel is a whole number of at least 1"));
    CHECK(refused_with(fits(make({{"kernel", 3}, {"stride", 0}}, {{"weights", weights(3, 2, 3)}})), "params.stride is a whole number of at least 1"));
    CHECK(refused_with(fits(make({{"kernel", 3}, {"pad", 1}, {"relu", "yes"}}, {{"weights", weights(3, 2, 3)}})), "params.relu is true or false"));
    CHECK(refused_with(fits(make({{"kernel", 3}, {"pad", 1}}, {{"weights", weights(3, 3, 3)}})), "weights [3, 3, 3, 3, 3] are not [out, 2, 3, 3, 3]"));
    CHECK(refused_with(fits(make({{"kernel", 3}, {"pad", 1}}, {{"weights", weights(3, 2, 3)}, {"bias", source({1, 2}, {2})}})), "the bias [2] is not one a channel (3)"));
    const auto wrong_place = cl::Manifold::volume({4, 4, 4}, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, {"i", "j", "k"}, "elsewhere");
    CHECK(refused_with(fits(make({{"kernel", 3}, {"pad", 1}}, {{"weights", weights(3, 2, 3)}}, wrong_place)), "is not placed where the output of this kernel, stride and padding lies"));
    const auto shrunk = cl::Manifold::volume({3, 3, 3}, to_mm, {"i", "j", "k"}, "shrunk");
    CHECK(refused_with(fits(make({{"kernel", 3}, {"pad", 1}}, {{"weights", weights(3, 2, 3)}}, shrunk)), "makes the lattice [4, 4, 4], its to manifold is [3, 3, 3]"));
    const auto added = cl::Field::made(same, source(std::vector<double>(64 * 2, 1.0), {64, 2}), "added", "vector2", "1");
    CHECK(refused_with([&] { check_fits(Composition{{x, added}, {{make({{"kernel", 3}, {"pad", 1}}, {{"weights", weights(3, 2, 3)}}), {{"x", x->id()}, {"add", added->id()}}, "y", ""}}, {"y"}}); },
                       "the added field"));
    const auto tiny = cl::Manifold::volume({2, 2, 2}, to_mm, {"i", "j", "k"}, "tiny");
    CHECK(refused_with([&] { convolution_grid(tiny, 5, 1, 0, false); }, "smaller than a kernel of 5"));
    CHECK(refused_with([&] { convolution_grid(nullptr, 3, 1, 1, false); }, "the input is a volume"));
  }

  if (failures) std::printf("FAIL test_form_convolution (%d)\n", failures);
  else std::printf("PASS test_form_convolution\n");
  return failures ? 1 : 0;
}
