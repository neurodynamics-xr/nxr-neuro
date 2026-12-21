// THE FORM `sample_at_points` (L-M25; nxr/session/describe.h): a volume's values read trilinear, corners aligned, at the positions of a points manifold, at a field
// of positions, or at the voxels of another lattice through a stated affine map. Synthetic volumes only.
//   golden        torch's grid_sample (align_corners, mode bilinear) on random volumes (session/test/golden/gen_sample_at_points.py,
//                 sample_at_points_golden.txt): `clamp` is padding_mode border, `zero` is padding_mode zeros (the positions are placed where the two agree: a
//                 position outside [0, n - 1] on any axis reads 0 here, and torch's zeros differ only within one voxel of an edge). One set of positions is read
//                 four ways, each within 1e-5 (1 + |y|): as a field of normalised coordinates, of voxel indices, of millimetres through the volume's voxel-to-mm
//                 transform, and as the positions of the to manifold itself (millimetres, no field); and the patch read at another lattice's voxels.
//   the document  states every parameter (`outside`, `coordinates`, the volume's `voxel_to_mm` for millimetres, `affine` for a lattice)
//   refusals      on attributes: no `outside`, no or an unknown `coordinates`, positions that are not three numbers a point or lie on another manifold, an affine
//                 of the wrong size or not an affine, a to manifold that is neither points, a surface nor a lattice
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
std::string value_type_of(std::int64_t channels) { return channels == 1 ? "scalar" : "vector" + std::to_string(channels); }

// the worst of |engine - golden| / (1 + |golden|) over a held field's values
double worst_difference(const std::shared_ptr<cl::Field>& held, const std::vector<double>& want) {
  if (!held) return 1e9;
  const auto bytes = held->array("values")->read();
  if (bytes.size() != want.size() * sizeof(float)) return 1e9;
  double worst = 0;
  for (std::size_t k = 0; k < want.size(); ++k) {
    float v;
    std::memcpy(&v, bytes.data() + k * sizeof(float), sizeof(float));
    worst = std::max(worst, std::abs(v - want[k]) / (1.0 + std::abs(want[k])));
  }
  return worst;
}
}  // namespace

int main() {
  const golden::Cases golden = golden::Cases::read(std::string(NXR_SESSION_GOLDEN_DIR) + "/sample_at_points_golden.txt");
  const std::vector<double> to_mm = {2, 0, 0, -5, 0, 3, 0, 3, 0, 0, 4, 1, 0, 0, 0, 1};   // 2 x 3 x 4 mm voxels, not at the origin

  for (const auto& name : golden.order) {
    const auto& shape = golden.at(name, "input_shape");
    const std::int64_t D = static_cast<std::int64_t>(shape[0]), H = static_cast<std::int64_t>(shape[1]), W = static_cast<std::int64_t>(shape[2]);
    const std::int64_t channels = golden.whole(name, "channels");
    const std::string outside = golden.whole(name, "outside") != 0 ? "zero" : "clamp";
    const auto volume = cl::Manifold::volume({D, H, W}, to_mm, {"i", "j", "k"}, "volume", Json{{"name", "scs"}});
    const auto x = cl::Field::made(volume, floats(golden.at(name, "x"), {D * H * W, channels}), "x", value_type_of(channels), "1");
    const auto& want = golden.at(name, "y");

    if (golden.by_case.at(name).count("points")) {
      const auto& grid = golden.at(name, "points");   // [V, 3] = x y z, x along the last axis
      const std::int64_t count = static_cast<std::int64_t>(grid.size() / 3);
      std::vector<double> voxel(grid.size()), millimetres(grid.size());
      const std::int64_t n[3] = {D, H, W};
      for (std::int64_t q = 0; q < count; ++q) {
        for (int a = 0; a < 3; ++a) voxel[static_cast<std::size_t>(3 * q + a)] = (grid[static_cast<std::size_t>(3 * q + (2 - a))] + 1.0) / 2.0 * static_cast<double>(n[a] - 1);
        for (int r = 0; r < 3; ++r)
          millimetres[static_cast<std::size_t>(3 * q + r)] = to_mm[static_cast<std::size_t>(4 * r)] * voxel[static_cast<std::size_t>(3 * q)] +
                                                             to_mm[static_cast<std::size_t>(4 * r + 1)] * voxel[static_cast<std::size_t>(3 * q + 1)] +
                                                             to_mm[static_cast<std::size_t>(4 * r + 2)] * voxel[static_cast<std::size_t>(3 * q + 2)] + to_mm[static_cast<std::size_t>(4 * r + 3)];
      }
      const auto points = cl::Manifold::points(cl::memory_source(millimetres, {count, 3}), "points");
      const auto run = [&](const std::string& coordinates, const std::vector<double>* given) {
        Json params{{"outside", outside}};
        std::vector<std::shared_ptr<cl::Field>> fields{x};
        std::map<std::string, std::string> reads{{"x", x->id()}};
        if (given) {
          params["coordinates"] = coordinates;
          const auto where = cl::Field::made(points, floats(*given, {count, 3}), "where", "vector3", coordinates == "mm" ? "mm" : "1");
          fields.push_back(where);
          reads["points"] = where->id();
        }
        const auto op = cl::Operator::function("sample_at_points", volume, points, params, {}, name);
        CHECK(op->property("library") == "L-M25" && op->form() == "sample_at_points");
        // one output id a run: an id names one object (#440), and the cases differ in their channels
        const std::string out = "y " + name + " " + (given ? coordinates : std::string("own positions"));
        const Composition composition{fields, {{op, reads, out, "y"}}, {out}};
        const Json fits = check_fits(composition);
        CHECK(fits.back()["channels"] == channels && fits.back()["manifold"]["id"] == points->id());
        const Json stated = describe(composition).document["operators"][0]["params"];
        CHECK(stated["outside"] == outside && stated["coordinates"] == (given ? coordinates : "mm"));
        CHECK(stated.contains("voxel_to_mm") == (!given || coordinates == "mm"));
        return worst_difference(std::dynamic_pointer_cast<cl::Field>(execute(composition).at(out)), want);
      };
      const double a = run("normalised", &grid), b = run("voxel", &voxel), c = run("mm", &millimetres), d = run("mm", nullptr);
      if (!(a < 1e-5 && b < 1e-5 && c < 1e-5 && d < 1e-5)) std::printf("  %s: worst differences normalised %g, voxel %g, mm %g, own positions %g\n", name.c_str(), a, b, c, d);
      CHECK(a < 1e-5 && b < 1e-5 && c < 1e-5 && d < 1e-5);
    } else {   // the patch read: the to lattice's voxels at the source voxels the affine gives, zero outside
      const auto& target = golden.at(name, "target_shape");
      const std::int64_t Dt = static_cast<std::int64_t>(target[0]), Ht = static_cast<std::int64_t>(target[1]), Wt = static_cast<std::int64_t>(target[2]);
      const auto patch = cl::Manifold::volume({Dt, Ht, Wt}, {}, {"i", "j", "k"}, "patch");
      Json affine = Json::array();
      for (const double v : golden.at(name, "affine")) affine.push_back(v);
      const auto op = cl::Operator::function("sample_at_points", volume, patch, {{"outside", outside}, {"affine", affine}}, {}, name);
      const std::string out = "y " + name;   // one output id a case (#440)
      const Composition composition{{x}, {{op, {{"x", x->id()}}, out, "y"}}, {out}};
      CHECK(check_fits(composition).back()["manifold"]["id"] == patch->id());
      CHECK(describe(composition).document["operators"][0]["params"]["affine"] == affine);
      const double worst = worst_difference(std::dynamic_pointer_cast<cl::Field>(execute(composition).at(out)), want);
      if (!(worst < 1e-5)) std::printf("  %s: worst difference %g\n", name.c_str(), worst);
      CHECK(worst < 1e-5);
    }
  }

  // refusals, on attributes
  {
    const auto volume = cl::Manifold::volume({3, 3, 3}, to_mm, {"i", "j", "k"}, "volume");
    const auto points = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 1, 0, 1, 0}, {2, 3}), "points");
    const auto other = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 1, 0, 1, 0}, {2, 3}), "other points");
    const auto line = cl::Manifold::line(5, 1.0, "s", 0.0, "clock");
    const auto x = cl::Field::made(volume, cl::memory_source(std::vector<float>(27, 1.0f), {27}), "x", "scalar", "1");
    const auto where = cl::Field::made(points, cl::memory_source(std::vector<float>(6, 1.0f), {2, 3}), "where", "vector3", "1");
    const auto two = cl::Field::made(points, cl::memory_source(std::vector<float>(4, 1.0f), {2, 2}), "two", "vector2", "1");
    const auto elsewhere = cl::Field::made(other, cl::memory_source(std::vector<float>(6, 1.0f), {2, 3}), "elsewhere", "vector3", "1");
    auto fits = [&](const std::shared_ptr<cl::Manifold>& to, const Json& params, const std::shared_ptr<cl::Field>& at = nullptr) {
      const auto op = cl::Operator::function("sample_at_points", volume, to, params, {}, "read");
      std::vector<std::shared_ptr<cl::Field>> given{x};
      std::map<std::string, std::string> reads{{"x", x->id()}};
      if (at) given.push_back(at), reads["points"] = at->id();
      return [=] { check_fits(Composition{given, {{op, reads, "y", ""}}, {"y"}}); };
    };
    CHECK(refused_with(fits(points, {{"coordinates", "mm"}}), "params.outside is 'clamp'"));
    CHECK(refused_with(fits(points, {{"outside", "wrap"}, {"coordinates", "mm"}}), "params.outside is 'clamp'"));
    CHECK(refused_with(fits(points, {{"outside", "clamp"}, {"coordinates", "pixels"}}, where), "params.coordinates is 'mm'"));
    CHECK(refused_with(fits(points, {{"outside", "clamp"}}, where), "params.coordinates is 'mm'"));
    CHECK(refused_with(fits(points, {{"outside", "clamp"}, {"coordinates", "voxel"}}), "the positions of its to manifold are in millimetres"));
    CHECK(refused_with(fits(points, {{"outside", "clamp"}, {"coordinates", "voxel"}}, two), "three coordinates a point"));
    CHECK(refused_with(fits(points, {{"outside", "clamp"}, {"coordinates", "voxel"}}, elsewhere), "does not lie on its to manifold"));
    CHECK(refused_with(fits(points, {{"outside", "clamp"}, {"coordinates", "voxel"}, {"affine", Json::array()}}, where), "params.affine is for a read onto a lattice"));
    CHECK(refused_with(fits(volume, {{"outside", "zero"}}), "params.affine is the 16 numbers"));
    CHECK(refused_with(fits(volume, {{"outside", "zero"}, {"affine", Json::array({1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1})}}), "last row is 0 0 0 1"));
    CHECK(refused_with(fits(volume, {{"outside", "zero"}, {"coordinates", "mm"}, {"affine", Json::array({1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1})}}), "states no params.coordinates"));
    CHECK(refused_with(fits(line, {{"outside", "clamp"}, {"coordinates", "mm"}}), "not at a line"));
  }

  if (failures) std::printf("FAIL test_form_sample_at_points (%d)\n", failures);
  else std::printf("PASS test_form_sample_at_points\n");
  return failures ? 1 : 0;
}
