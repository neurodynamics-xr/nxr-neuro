// THE FORM `barrier_flow` (L-M29; nxr/session/describe.h): the start positions of a surface's vertices flowed toward targets under the non-crossing barrier, as a
// described composition the C++ engine runs (nxr::geometry::surface_barrier::flowToward). Synthetic surfaces only.
//   the engine     two nested spheres as one surface (the inner's targets outside the outer's, the outer's inside the inner's: their inputs cross), the separation
//                  kept between the two only (the array `surface`): the engine's double result equals flowToward's on the same start, faces, targets and options;
//                  nothing crosses; float32 fields run in float32 and agree to its rounding
//   the document   states every option (band 1e-6, resolution 0, ...) and the surface's faces as an array; the record holds the flow's measures
//   refusals       on attributes: no separation, a field of one channel, a label array of another length, an unknown role, a band of 1
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>

#include "nxr/geometry/cell_domains.h"
#include "nxr/geometry/surface_barrier.h"
#include "nxr/geometry/surface_measures.h"
#include "nxr/geometry/surface_repair.h"
#include "nxr/io/classes/classes.h"
#include "nxr/session/describe.h"

namespace cl = nxr::io::classes;
namespace sb = nxr::geometry::surface_barrier;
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
std::vector<double> doubles_of(const std::shared_ptr<cl::Field>& f) {
  const auto a = f->array("values");
  const auto bytes = a->read();
  std::vector<double> v(static_cast<std::size_t>(a->size()));
  if (a->dtype() == "float32") {
    std::vector<float> g(v.size());
    std::memcpy(g.data(), bytes.data(), bytes.size());
    v.assign(g.begin(), g.end());
  } else {
    std::memcpy(v.data(), bytes.data(), bytes.size());
  }
  return v;
}
}  // namespace

int main() {
  // two spheres of one subdivision as one surface: the inner (radius 1) and the outer (radius 1.25); the outer's targets at 1.2, the inner's at 1.05 bulging to 1.35
  // at its north pole (1.05 + 0.3 z^2 for z > 0): its northern targets lie outside the outer's, so those vertices stop short and the others reach theirs
  const auto sphere = nxr::geometry::domain::icosahedral_subdivision(2);
  const std::int64_t n = static_cast<std::int64_t>(sphere.points.size() / 3), f = static_cast<std::int64_t>(sphere.faces.size() / 3);
  std::vector<double> start, target;
  std::vector<std::int32_t> faces = sphere.faces, labels(static_cast<std::size_t>(2 * n), 0);
  for (int surface = 0; surface < 2; ++surface)
    for (std::size_t v = 0; v < sphere.points.size() / 3; ++v) {
      const double z = sphere.points[3 * v + 2], from = surface == 0 ? 1.0 : 1.25, to = surface == 0 ? 1.05 + 0.3 * std::pow(std::max(z, 0.0), 2) : 1.2;
      for (int a = 0; a < 3; ++a) { start.push_back(from * sphere.points[3 * v + a]); target.push_back(to * sphere.points[3 * v + a]); }
    }
  for (const std::int32_t v : sphere.faces) faces.push_back(v + static_cast<std::int32_t>(n));
  std::fill(labels.begin() + n, labels.end(), 1);
  const auto both = cl::Manifold::surface(cl::memory_source(std::vector<double>(start), {2 * n, 3}), cl::memory_source(std::vector<std::int32_t>(faces), {2 * f, 3}), "two spheres");
  const double separation = 0.05;
  sb::Flow flow;
  flow.barrier.separation = separation;
  flow.barrier.surface = labels;
  flow.maxSteps = 60;
  // float64 fields: the result is held in float64 (precision follows the input), so the engine keeps the stated resolution (0) and flowToward's positions as
  // they are; float32 fields: held in float32, so it raises the resolution to 32 float32 spacings at the coordinates' largest magnitude (1.35 here: 2^-23 each)
  const sb::Flowed want = sb::flowToward(start, faces, target, flow);
  const double float32_resolution = 32 * std::ldexp(1.0, -23);

  const auto run = [&](bool single, Json params, std::map<std::string, std::shared_ptr<const cl::ArraySource>> arrays, Json* record = nullptr) {
    const auto as = [&](const std::vector<double>& v, const std::string& name) {
      return single ? cl::Field::made(both, cl::memory_source(std::vector<float>(v.begin(), v.end()), {2 * n, 3}), name, "vector3", "1")
                    : cl::Field::made(both, cl::memory_source(std::vector<double>(v), {2 * n, 3}), name, "vector3", "1");
    };
    const auto x = as(start, "start"), t = as(target, "target");
    const auto op = cl::Operator::function("barrier_flow", both, both, std::move(params), std::move(arrays), "flow");
    const Composition c{{x, t}, {{op, {{"x", x->id()}, {"target", t->id()}}, "flowed", "flowed"}}, {"flowed"}};
    return std::pair{c, op};
  };
  const Json params{{"separation", separation}, {"max_steps", 60}};
  const std::map<std::string, std::shared_ptr<const cl::ArraySource>> told{{"surface", cl::memory_source(std::vector<std::int32_t>(labels), {2 * n})}};
  {
    const auto [c, op] = run(false, params, told);
    CHECK(op->property("library") == "L-M29" && op->form() == "barrier_flow");
    const Json fits = check_fits(c);
    CHECK(fits.back()["channels"] == 3 && fits.back()["manifold"]["id"] == both->id());
    const Json doc = describe(c).document;
    const Json& p = doc["operators"][0]["params"];
    CHECK(p["band"] == 1e-6 && p["resolution"] == 0.0 && p["share"] == 0.9 && p["max_rounds"] == 16 && p["stall_steps"] == 0 && p["separation"] == separation);
    CHECK(doc["operators"][0]["inputs"]["faces"] == both->id() + "/faces");
    Json record;
    const auto held = std::dynamic_pointer_cast<cl::Field>(execute(c, &record).at("flowed"));
    CHECK(held != nullptr);
    if (held) {
      const auto got = doubles_of(held);
      // a float64 run holds the made field in float64: flowToward's double result exactly, at the stated resolution
      CHECK(held->array("values")->dtype() == "float64" && doc["fields"].back()["data_type"] == "float64");
      double worst = 0;
      for (std::size_t k = 0; k < got.size(); ++k) worst = std::max(worst, std::abs(got[k] - want.positions[k]));
      CHECK(worst == 0);
      CHECK(record["barrier_flows"].size() == 1 && record["barrier_flows"][0]["steps"] == want.steps && record["barrier_flows"][0]["reached"] == want.reached &&
            record["barrier_flows"][0]["resolution"] == 0.0);
      const auto crossing = nxr::geometry::surface_measures::selfIntersections(want.positions, faces);
      CHECK(std::count(crossing.begin(), crossing.end(), 1) == 0);
      CHECK(want.reached > n && want.reached < 2 * n);   // most vertices reach their targets, the bulge's stop short
      std::printf("barrier_flow on the C++ engine: %lld vertices, %lld steps, %lld reached, no crossing\n", (long long)(2 * n), (long long)want.steps, (long long)want.reached);
    }
  }
  {   // float32 fields: the engine's float32 values; the flow is the same up to the rounding of its start and targets
    const auto [c, op] = run(true, params, told);
    Json record;
    const auto held = std::dynamic_pointer_cast<cl::Field>(execute(c, &record).at("flowed"));
    CHECK(held != nullptr);
    if (held) {
      CHECK(held->array("values")->dtype() == "float32" && describe(c).document["fields"].back()["data_type"] == "float32");
      CHECK(record["barrier_flows"][0]["resolution"] == float32_resolution);
      const auto got = doubles_of(held);
      const auto crossing = nxr::geometry::surface_measures::selfIntersections(got, faces);
      CHECK(std::count(crossing.begin(), crossing.end(), 1) == 0);
    }
  }
  // refusals, on attributes
  CHECK(refused_with([&] { check_fits(run(false, Json{{"max_steps", 60}}, told).first); }, "separation has no default"));
  CHECK(refused_with([&] { check_fits(run(false, Json{{"separation", separation}, {"band", 1.0}}, told).first); }, "params.band"));
  CHECK(refused_with([&] {
    check_fits(run(false, params, {{"surface", cl::memory_source(std::vector<std::int32_t>(static_cast<std::size_t>(n), 0), {n})}}).first);
  }, "a label a vertex"));
  CHECK(refused_with([&] {
    const auto scalar = cl::Field::made(both, cl::memory_source(std::vector<double>(static_cast<std::size_t>(2 * n), 0.0), {2 * n}), "one channel", "scalar", "1");
    const auto t = cl::Field::made(both, cl::memory_source(std::vector<double>(target), {2 * n, 3}), "target", "vector3", "1");
    const auto op = cl::Operator::function("barrier_flow", both, both, params, {}, "flow");
    check_fits(Composition{{scalar, t}, {{op, {{"x", scalar->id()}, {"target", t->id()}}, "flowed", "flowed"}}, {"flowed"}});
  }, "three coordinates a vertex"));
  CHECK(refused_with([&] {
    const auto x = cl::Field::made(both, cl::memory_source(std::vector<double>(start), {2 * n, 3}), "start", "vector3", "1");
    const auto op = cl::Operator::function("barrier_flow", both, both, params, {}, "flow");
    check_fits(Composition{{x}, {{op, {{"x", x->id()}, {"target", x->id()}, {"speed", x->id()}}, "flowed", "flowed"}}, {"flowed"}});
  }, "it reads no 'speed'"));

  // THE TIGHT-FOLD PAIR (compute/test/test_surface_repair.cpp's, its noise from a linear congruential stream: the charts' browser check makes the same pair), its
  // repair's start (max_steps 0), the flow back to the inputs as the form: nothing crosses, the white's and the pial's own faces and between them
  for (const bool within : {false, true}) {
    const auto unit = nxr::geometry::domain::icosahedral_subdivision(4);
    const std::size_t m = unit.points.size() / 3;
    std::vector<double> white(3 * m), pial(3 * m);
    const double R = 10, depth = 4, half = 0.25, thickness = 0.3, period = 2 * M_PI / 24;
    for (std::size_t v = 0; v < m; ++v) {
      const double* u = &unit.points[3 * v];
      const double colatitude = std::acos(std::clamp(u[2], -1.0, 1.0)), longitude = std::atan2(u[1], u[0]);
      double offset = std::fmod(longitude + M_PI / 24, period);
      if (offset < 0) offset += period;
      const double d = R * std::abs(offset - period / 2) * std::sin(colatitude), fade = std::pow(std::sin(colatitude), 2);
      const double rp = R - depth * fade * std::exp(-std::pow(d / half, 8)), rw = R - thickness - depth * fade * std::exp(-std::pow(d / (half + thickness), 8));
      for (int a = 0; a < 3; ++a) { pial[3 * v + a] = rp * u[a]; white[3 * v + a] = rw * u[a]; }
    }
    double edge = 0;
    for (std::size_t f = 0; f < unit.faces.size(); f += 3)
      for (int k = 0; k < 3; ++k) {
        const auto a = static_cast<std::size_t>(unit.faces[f + k]), b = static_cast<std::size_t>(unit.faces[f + (k + 1) % 3]);
        edge += std::hypot(pial[3 * a] - pial[3 * b], pial[3 * a + 1] - pial[3 * b + 1], pial[3 * a + 2] - pial[3 * b + 2]);
      }
    edge /= double(unit.faces.size());   // every edge twice over the faces: the mean of the unique edges
    std::uint32_t state = 2;
    const auto uniform = [&] { state = state * 1664525u + 1013904223u; return (state + 0.5) / 4294967296.0; };
    const auto gauss = [&] { const double a = uniform(), b = uniform(); return std::sqrt(-2 * std::log(a)) * std::cos(2 * M_PI * b); };
    for (double& x : pial) x += 0.1 * edge * gauss();
    for (double& x : white) x += 0.1 * edge * gauss();
    nxr::geometry::surface_repair::RepairFlow none;
    none.maxSteps = 0;
    none.gapWithinSurface = within;
    const auto begun = nxr::geometry::surface_repair::repairWhitePial(white, pial, unit.faces, 0.1, 100, {}, none);
    std::vector<double> begin = begun.white, inputs = white;
    begin.insert(begin.end(), begun.pial.begin(), begun.pial.end());
    inputs.insert(inputs.end(), pial.begin(), pial.end());
    std::vector<std::int32_t> pair = unit.faces, sides(2 * m, 0);
    for (const std::int32_t v : unit.faces) pair.push_back(v + static_cast<std::int32_t>(m));
    std::fill(sides.begin() + static_cast<std::ptrdiff_t>(m), sides.end(), 1);
    const auto mesh = cl::Manifold::surface(cl::memory_source(std::vector<double>(begin), {static_cast<std::int64_t>(2 * m), 3}),
                                            cl::memory_source(std::vector<std::int32_t>(pair), {static_cast<std::int64_t>(pair.size() / 3), 3}), "white and pial");
    const auto x = cl::Field::made(mesh, cl::memory_source(std::vector<double>(begin), {static_cast<std::int64_t>(2 * m), 3}), "start", "vector3", "1");
    const auto t = cl::Field::made(mesh, cl::memory_source(std::vector<double>(inputs), {static_cast<std::int64_t>(2 * m), 3}), "inputs", "vector3", "1");
    std::map<std::string, std::shared_ptr<const cl::ArraySource>> labelled;
    if (!within) labelled["surface"] = cl::memory_source(std::vector<std::int32_t>(sides), {static_cast<std::int64_t>(2 * m)});
    const auto op = cl::Operator::function("barrier_flow", mesh, mesh, Json{{"separation", 0.1}}, labelled, "flow back");
    const Composition c{{x, t}, {{op, {{"x", x->id()}, {"target", t->id()}}, "flowed", "flowed"}}, {"flowed"}};
    Json record;
    const auto got = doubles_of(std::dynamic_pointer_cast<cl::Field>(execute(c, &record).at("flowed")));
    const auto start_crossing = nxr::geometry::surface_measures::selfIntersections(begin, pair);
    const auto crossing = nxr::geometry::surface_measures::selfIntersections(got, pair);
    const auto crossed = std::count(crossing.begin(), crossing.end(), 1);
    CHECK(std::count(start_crossing.begin(), start_crossing.end(), 1) == 0);
    CHECK(crossed == 0);
    std::printf("tight folds (gap %s): %zu vertices, %lld faces crossing at the start, %lld after; record %s\n", within ? "within each surface too" : "between the surfaces only",
                2 * m, (long long)std::count(start_crossing.begin(), start_crossing.end(), 1), (long long)crossed, record["barrier_flows"][0].dump().c_str());
  }

  if (failures == 0) std::printf("PASS test_form_barrier_flow\n");
  else std::printf("FAIL test_form_barrier_flow (%d check(s) failed)\n", failures);
  return failures == 0 ? 0 : 1;
}
