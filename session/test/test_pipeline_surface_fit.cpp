// THE GENERATIVE SURFACE FIT RUN BY THE SESSION (pipelines/definitions/anatomy/surface_fit.yaml, nodes realised in session/src/pipeline.cpp, the fit run as its library row, compute/src/geometry/surface_operation_implementations.cpp).
// Synthetic: two hemispheres, each a bumpy closed white inside a bumpy pial (one topology), in a 56 x 40 x 40 volume of 1 mm voxels whose values are the model's own image (the
// indicators through the point spread, a linear bias, three levels); the surfaces stored in metres (the subject coordinate system's unit), the volume's transform in millimetres.
//   1. run by the session from starts displaced along the normals: the white fit, the pial re-grown 2 mm out from it, both fitted again, kept from crossing; the final surfaces lie
//      near the truth (mean distance to it), the facing gaps are stored on the pials, the time of the run is printed;
//   2. run again: every node found by its derivation (L-C07, L-M36, L-M29, L-ME22), nothing computed;
//   3. refused before anything runs: a parameter the definition lacks; no length unit for surfaces whose frame states none; a strategy the regrowth does not know;
//   4. a stored derived surface answers `positions` (the made one's, from where the store keeps them) and the session's `thickness` reads the stored fits of the white and the pial (#418);
//   5. surface_noncrossing's `gap_within_surface` is a stated option (true and false are two derivations) and a non-boolean is refused (#409).
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <map>

#include "check.h"
#include "nxr/geometry/lattice_spectrum.h"
#include "nxr/geometry/nonuniform_fourier.h"
#include "nxr/geometry/surface_fit.h"
#include "nxr/geometry/surface_measures.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/task/commands.h"
#include "nxr/session/pipeline.h"
#include "nxr/session/session.h"

namespace fs = std::filesystem;
namespace cl = nxr::io::classes;
namespace ls = nxr::geometry::lattice_spectrum;
namespace nu = nxr::geometry::nonuniform_fourier;
namespace sf = nxr::geometry::surface_fit;
namespace sm = nxr::geometry::surface_measures;
using nxr::io::Json;
namespace task = nxr::io::task;
using cd = std::complex<double>;

namespace {
constexpr double kPi = 3.14159265358979323846;

void icosphere(int level, std::vector<double>& V, std::vector<std::int32_t>& F) {
  const double t = (1 + std::sqrt(5.0)) / 2;
  V = {-1, t, 0, 1, t, 0, -1, -t, 0, 1, -t, 0, 0, -1, t, 0, 1, t, 0, -1, -t, 0, 1, -t, t, 0, -1, t, 0, 1, -t, 0, -1, -t, 0, 1};
  F = {0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8,
       3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1};
  auto normalise = [&](std::size_t v) {
    const double L = std::sqrt(V[3 * v] * V[3 * v] + V[3 * v + 1] * V[3 * v + 1] + V[3 * v + 2] * V[3 * v + 2]);
    for (int x = 0; x < 3; ++x) V[3 * v + static_cast<std::size_t>(x)] /= L;
  };
  for (std::size_t v = 0; v < 12; ++v) normalise(v);
  for (int l = 0; l < level; ++l) {
    std::map<std::pair<int, int>, int> mid;
    auto m = [&](int a, int b) {
      const auto key = std::make_pair(std::min(a, b), std::max(a, b));
      const auto it = mid.find(key);
      if (it != mid.end()) return it->second;
      for (int x = 0; x < 3; ++x) V.push_back(V[3 * static_cast<std::size_t>(a) + static_cast<std::size_t>(x)] + V[3 * static_cast<std::size_t>(b) + static_cast<std::size_t>(x)]);
      normalise(V.size() / 3 - 1);
      return mid[key] = static_cast<int>(V.size() / 3 - 1);
    };
    std::vector<std::int32_t> G;
    for (std::size_t f = 0; f < F.size() / 3; ++f) {
      const int a = F[3 * f], b = F[3 * f + 1], c = F[3 * f + 2];
      const int ab = m(a, b), bc = m(b, c), ca = m(c, a);
      G.insert(G.end(), {a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca});
    }
    F = G;
  }
}

std::vector<double> bumpy(const std::vector<double>& U, double radius, double amplitude, const double centre[3]) {
  std::vector<double> out(U.size());
  for (std::size_t v = 0; v < U.size() / 3; ++v) {
    const double x = U[3 * v], y = U[3 * v + 1], z = U[3 * v + 2];
    const double r = radius * (1 + amplitude * (x * y + 0.5 * z * z - 0.3 * x));
    for (int a = 0; a < 3; ++a) out[3 * v + static_cast<std::size_t>(a)] = centre[a] + r * U[3 * v + static_cast<std::size_t>(a)];
  }
  return out;
}

// the indicator image of several closed surfaces (mm, the lattice's frame: point j at origin + j), through the point spread
std::vector<double> indicator_image(const ls::Counts& counts, const double origin[3], const std::vector<std::vector<double>>& surfaces, const std::vector<std::int32_t>& F, double sigma) {
  nu::Plan plan;
  plan.counts = counts;
  plan.spacing = {1, 1, 1};
  plan.origin = {origin[0], origin[1], origin[2]};
  std::vector<double> points, weights;
  double vol = 0;
  const double bary[3][3] = {{2. / 3, 1. / 6, 1. / 6}, {1. / 6, 2. / 3, 1. / 6}, {1. / 6, 1. / 6, 2. / 3}};
  for (const auto& V : surfaces)
    for (int r = 0; r < 3; ++r)
      for (std::size_t f = 0; f < F.size() / 3; ++f) {
        const double* a = &V[3 * static_cast<std::size_t>(F[3 * f])];
        const double* b = &V[3 * static_cast<std::size_t>(F[3 * f + 1])];
        const double* c = &V[3 * static_cast<std::size_t>(F[3 * f + 2])];
        const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, w[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        const double an[3] = {0.5 * (u[1] * w[2] - u[2] * w[1]), 0.5 * (u[2] * w[0] - u[0] * w[2]), 0.5 * (u[0] * w[1] - u[1] * w[0])};
        for (int x = 0; x < 3; ++x) points.push_back(bary[r][0] * a[x] + bary[r][1] * b[x] + bary[r][2] * c[x]);
        for (int x = 0; x < 3; ++x) weights.push_back(an[x] / 3);
        if (r == 0) vol += (a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6;
      }
  const auto J = nu::spectrum(plan, points, weights, 3);
  std::vector<cd> chi(J[0].size(), cd(0, 0));
  ls::GainFactor heat;
  heat.kind = "shape";
  heat.member.shape = "heat";
  heat.member.parameters = {{"t", sigma * sigma / 2}};
  for (int a = 0; a < 3; ++a) {
    ls::GainFactor riesz, power;
    riesz.kind = "riesz";
    riesz.axis = a;
    power.kind = "power";
    power.exponent = -1;
    const auto part = ls::applyGain(J[static_cast<std::size_t>(a)], counts, {1, 1, 1}, {riesz, power, heat});
    for (std::size_t b = 0; b < chi.size(); ++b) chi[b] += part[b] / (2 * kPi);
  }
  chi[0] = vol;
  return ls::inverse(chi, counts);
}

std::vector<double> doubles(const std::shared_ptr<cl::Instance>& object, const char* array) {
  std::shared_ptr<const cl::ArraySource> a;
  if (const auto f = std::dynamic_pointer_cast<cl::Field>(object)) a = f->array(array);
  else a = std::dynamic_pointer_cast<cl::Manifold>(object)->array(array);
  const auto bytes = a->read();
  std::vector<double> out(static_cast<std::size_t>(a->size()));
  if (a->dtype() == "float64") std::memcpy(out.data(), bytes.data(), bytes.size());
  else for (std::size_t k = 0; k < out.size(); ++k) { float v; std::memcpy(&v, bytes.data() + 4 * k, 4); out[k] = v; }
  return out;
}

double mean_distance(const std::vector<double>& truth, const std::vector<std::int32_t>& F, const std::vector<double>& query) {
  const auto c = sm::closestPoints(truth, F, query);
  double s = 0;
  for (const double d : c.distance) s += d;
  return s / static_cast<double>(c.distance.size());
}
}  // namespace

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_pipeline_surface_fit_" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};

  std::vector<double> U;
  std::vector<std::int32_t> F;
  icosphere(3, U, F);
  const ls::Counts counts{56, 40, 40};
  const double origin[3] = {-27.5, -19.5, -19.5};
  const double left[3] = {-12.2, 0.3, -0.4}, right[3] = {12.1, -0.2, 0.5};
  const std::vector<std::vector<double>> whites{bumpy(U, 6.0, 0.08, left), bumpy(U, 6.2, 0.06, right)}, pials{bumpy(U, 8.5, 0.08, left), bumpy(U, 8.6, 0.06, right)};
  const auto XP = indicator_image(counts, origin, pials, F, 0.5), XW = indicator_image(counts, origin, whites, F, 0.5);
  std::vector<double> image(XP.size());
  for (std::int64_t i = 0; i < counts[0]; ++i)
    for (std::int64_t j = 0; j < counts[1]; ++j)
      for (std::int64_t k = 0; k < counts[2]; ++k) {
        const auto at = static_cast<std::size_t>((i * counts[1] + j) * counts[2] + k);
        const double B = 1.0 + 0.05 * (-1 + 2.0 * static_cast<double>(i) / 55) - 0.03 * (-1 + 2.0 * static_cast<double>(j) / 39);
        image[at] = 100 * B * (0.20 + 0.42 * XP[at] + 0.38 * XW[at]);
      }
  // the starts: each surface moved along its normals by a smooth field
  auto displaced = [&](const std::vector<double>& V, double phase) {
    std::vector<double> n, area;
    sf::normalsAndAreas(V, F, n, area);
    std::vector<double> out(V);
    for (std::size_t v = 0; v < V.size() / 3; ++v) {
      const double d = 0.42 * std::sin(1.3 * U[3 * v] + 0.7 * U[3 * v + 1] + phase) * std::cos(0.9 * U[3 * v + 2] - phase);
      for (int x = 0; x < 3; ++x) out[3 * v + static_cast<std::size_t>(x)] += d * n[3 * v + static_cast<std::size_t>(x)];
    }
    return out;
  };

  const std::string folder = (root / "demo").string(), by = "test_pipeline_surface_fit";
  task::create_dataset({.dataset = folder, .created_by = by});
  task::create_subject({.dataset = folder, .name = "S1", .created_by = by});
  {
    task::AddVolumeRequest v;
    v.dataset = folder; v.subject = "S1"; v.name = "t1 lattice"; v.created_by = by; v.shape = {counts[0], counts[1], counts[2]};
    v.voxel_to_mm_values = {1, 0, 0, origin[0], 0, 1, 0, origin[1], 0, 0, 1, origin[2], 0, 0, 0, 1};
    task::add_volume(v);
    task::AddFieldRequest f;
    f.dataset = folder; f.subject = "S1"; f.name = "t1"; f.manifold = "t1 lattice"; f.unit = "a.u."; f.created_by = by;
    std::vector<std::uint8_t> bytes(image.size() * sizeof(double));
    std::memcpy(bytes.data(), image.data(), bytes.size());
    f.values = task::ArrayInput::memory("t1.npy", "float64", {static_cast<std::int64_t>(image.size())}, std::move(bytes));
    task::add_field(f);
    const std::vector<std::pair<std::string, std::vector<double>>> starts{
        {"lh_white", displaced(whites[0], 0.3)}, {"lh_pial", displaced(pials[0], 1.1)}, {"rh_white", displaced(whites[1], 0.7)}, {"rh_pial", displaced(pials[1], 1.9)}};
    for (const auto& [name, mm] : starts) {
      std::vector<double> metres(mm);
      for (double& x : metres) x *= 1e-3;   // the subject coordinate system's unit
      task::AddSurfaceRequest s;
      s.dataset = folder; s.subject = "S1"; s.name = name; s.created_by = by;
      std::vector<std::uint8_t> vb(metres.size() * sizeof(double)), fb(F.size() * sizeof(std::int32_t));
      std::memcpy(vb.data(), metres.data(), vb.size());
      std::memcpy(fb.data(), F.data(), fb.size());
      s.vertices = task::ArrayInput::memory(name + "_v.npy", "float64", {static_cast<std::int64_t>(metres.size() / 3), 3}, std::move(vb));
      s.faces = task::ArrayInput::memory(name + "_f.npy", "int32", {static_cast<std::int64_t>(F.size() / 3), 3}, std::move(fb));
      task::add_surface(s);
    }
  }

  const Json given{{"image", "t1"}, {"white_left", "lh_white"}, {"pial_left", "lh_pial"}, {"white_right", "rh_white"}, {"pial_right", "rh_pial"},
                   {"iterations_white", 20}, {"iterations_pial", 20}, {"iterations_mask", 20}, {"smoothing_times", Json::array({4.0, 2.0, 1.0})}, {"huber", 0.0}, {"bend_white", 0.0}, {"surface_unit", "m"}};
  const auto t0 = std::chrono::steady_clock::now();
  const nxr::session::PipelineRun first = nxr::session::run_pipeline(cl::Dataset::open(folder)->subject("S1"), "surface_fit", given);
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("  computed %zu steps, found %zu, in %.2f s\n", first.computed.size(), first.found.size(), seconds);
  CHECK(first.found.empty() && first.computed.size() == 11);
  {
    const auto again = cl::Dataset::open(folder)->subject("S1");
    const std::vector<std::pair<const char*, const std::vector<double>*>> checks{
        {"white_left_fit", &whites[0]}, {"pial_left_fit", &pials[0]}, {"white_right_fit", &whites[1]}, {"pial_right_fit", &pials[1]}};
    for (const auto& [output, truth] : checks) {
      CHECK(again->manifold(first.names.at(output)) != nullptr);   // kept under its name
      std::vector<double> mm = doubles(first.outputs.at(output), "positions");   // the made surface
      for (double& x : mm) x *= 1e3;
      const double d = mean_distance(*truth, F, mm);
      std::printf("  %s: mean distance to the truth %.4f mm\n", output, d);
      CHECK(d < 0.05);
    }
    const auto gap = doubles(first.outputs.at("gap_left"), "values");   // the made field
    CHECK(gap.size() == U.size() / 3);
    CHECK(again->field(first.names.at("gap_left")) != nullptr);
  }
  const nxr::session::PipelineRun second = nxr::session::run_pipeline(cl::Dataset::open(folder)->subject("S1"), "surface_fit", given);
  CHECK(second.computed.empty() && second.found.size() == 8);   // the steps that make what it gives back; the intermediates are recipes, not visited
  {   // 4. the stored derived surfaces answer `positions`, and the session's thickness reads them
    const auto again = cl::Dataset::open(folder)->subject("S1");
    for (const char* output : {"white_left_fit", "pial_left_fit"}) {
      const auto stored = again->manifold(first.names.at(output));
      CHECK(stored != nullptr);
      CHECK(doubles(stored, "positions") == doubles(first.outputs.at(output), "positions"));
      // #397: a surface kept in the object store reads its faces from its record and its positions through its placement
      CHECK(stored->array("faces")->shape() == std::dynamic_pointer_cast<cl::Manifold>(first.outputs.at(output))->array("faces")->shape());   // (the made one's)
    }
    // #398: surfaces stored from arrays state the length unit of their coordinate system (metres here), read from the package: no caller states it again
    for (const char* input : {"lh_white", "lh_pial", "rh_white", "rh_pial"}) {
      const auto frame = again->manifold(input)->property("coordinate_system");
      CHECK(frame.is_object() && frame["unit"] == "m");
    }
    nxr::session::Session session;
    CHECK(session.run("open_subject", {{"dataset", folder}, {"subject", "S1"}}).applied());
    const auto op = session.run("thickness", {{"white", first.outputs.at("white_left_fit")->id()}, {"pial", first.outputs.at("pial_left_fit")->id()}, {"cap", 8.0}});
    if (!op.applied()) std::printf("  refused: %s\n", op.result.c_str());
    CHECK(op.applied());
    // 5. surface_noncrossing's `gap_within_surface` (#409): the definition states false (the gap between the white and the pial only); true keeps it within each surface
    //    too. Each is a stated option of the make (another value, another derivation), both leave no face crossing, and a value that is not true or false is refused.
    const Json pair{{"white", first.outputs.at("white_left_fit")->id()}, {"pial", first.outputs.at("pial_left_fit")->id()}, {"method", "repair"}, {"gap", 0.01}};
    Json within = pair, between = pair, wrong = pair;
    within["gap_within_surface"] = true;
    between["gap_within_surface"] = false;
    wrong["gap_within_surface"] = 1;
    const auto kept = session.run("surface_noncrossing", within), apart = session.run("surface_noncrossing", between), refusal = session.run("surface_noncrossing", wrong);
    if (!kept.applied()) std::printf("  refused: %s\n", kept.result.c_str());
    if (!apart.applied()) std::printf("  refused: %s\n", apart.result.c_str());
    CHECK(kept.applied() && apart.applied() && kept.arguments["made"]["white"] != apart.arguments["made"]["white"]);
    CHECK(!refusal.applied() && refusal.result.find("true or false") != std::string::npos);
  }
  auto refused = [](auto&& f) { try { f(); } catch (const std::exception& e) { std::printf("  refused: %s\n", e.what()); return true; } return false; };
  Json bad = given;
  bad["no_such"] = 1;
  CHECK(refused([&] { nxr::session::run_pipeline(cl::Dataset::open(folder)->subject("S1"), "surface_fit", bad); }));
  bad = given;
  bad["surface_unit"] = "mm";   // the stored surfaces' frame states its unit (metres): a parameter that disagrees is refused, and none is needed (#398)
  CHECK(refused([&] { nxr::session::run_pipeline(cl::Dataset::open(folder)->subject("S1"), "surface_fit", bad); }));
  bad = given;
  bad["regrow_strategy"] = "sideways";
  CHECK(refused([&] { nxr::session::run_pipeline(cl::Dataset::open(folder)->subject("S1"), "surface_fit", bad); }));
  return nxrtest::finish("test_pipeline_surface_fit");
}
