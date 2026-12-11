// The grid of a stored manifold (nxr/session/grid_of.h) on a synthetic dataset made through the task commands: a sensor surface (an icosphere), its
// channels (points, one more than its vertices), a time line, their products; the grid of each, cached while the instance is held.
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <stdexcept>

#include "nxr/io/classes/classes.h"
#include "nxr/io/task/commands.h"
#include "nxr/session/grid_of.h"

namespace fs = std::filesystem;
namespace cl = nxr::io::classes;
namespace task = nxr::io::task;
using namespace nxr::session;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)
template <class F> bool refused(F f, const std::string& part) {
  try { f(); } catch (const std::exception& e) { if (std::string(e.what()).find(part) != std::string::npos) return true; std::printf("  refused with: %s\n", e.what()); }
  return false;
}

namespace {
struct Mesh { std::vector<double> p; std::vector<std::int32_t> f; };
Mesh icosphere(int subdivisions) {
  const double t = (1.0 + std::sqrt(5.0)) / 2.0;
  Mesh m;
  const double raw[] = {-1, t, 0, 1, t, 0, -1, -t, 0, 1, -t, 0, 0, -1, t, 0, 1, t, 0, -1, -t, 0, 1, -t, t, 0, -1, t, 0, 1, -t, 0, -1, -t, 0, 1};
  for (int i = 0; i < 36; i += 3) { const double l = std::sqrt(raw[i] * raw[i] + raw[i + 1] * raw[i + 1] + raw[i + 2] * raw[i + 2]); for (int k = 0; k < 3; ++k) m.p.push_back(0.1 * raw[i + k] / l); }
  m.f = {0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8, 3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1};
  for (int s = 0; s < subdivisions; ++s) {
    std::map<std::pair<int, int>, int> mid;
    auto midpoint = [&](int a, int b) {
      const auto key = std::make_pair(std::min(a, b), std::max(a, b));
      if (auto it = mid.find(key); it != mid.end()) return it->second;
      double x[3], l = 0;
      for (int k = 0; k < 3; ++k) { x[k] = m.p[3 * a + k] + m.p[3 * b + k]; l += x[k] * x[k]; }
      for (int k = 0; k < 3; ++k) m.p.push_back(0.1 * x[k] / std::sqrt(l));
      return mid[key] = static_cast<int>(m.p.size() / 3) - 1;
    };
    std::vector<std::int32_t> f;
    for (std::size_t i = 0; i < m.f.size(); i += 3) {
      const int a = m.f[i], b = m.f[i + 1], c = m.f[i + 2], ab = midpoint(a, b), bc = midpoint(b, c), ca = midpoint(c, a);
      f.insert(f.end(), {a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca});
    }
    m.f = f;
  }
  return m;
}
template <class T>
task::ArrayInput memory(const std::string& name, const std::string& dtype, std::vector<std::int64_t> shape, const std::vector<T>& v) {
  std::vector<std::uint8_t> bytes(v.size() * sizeof(T));
  std::memcpy(bytes.data(), v.data(), bytes.size());
  return task::ArrayInput::memory(name, dtype, std::move(shape), std::move(bytes));
}

// a dataset: the sensor surface (icosphere, 162 vertices, radius 0.1 m), 163 channels, a 1000-sample line at 1 kHz, channels x clock, surface x clock, one sensor
std::string make_dataset(const fs::path& root, const Mesh& mesh) {
  const std::string ds = (root / "demo").string(), by = "test_session";
  task::create_dataset({.dataset = ds, .created_by = by});
  task::create_subject({.dataset = ds, .name = "S1", .created_by = by});
  const std::int64_t V = static_cast<std::int64_t>(mesh.p.size() / 3);
  { task::AddSurfaceRequest r; r.dataset = ds; r.subject = "S1"; r.name = "helmet"; r.created_by = by;
    r.vertices = memory("v.npy", "float64", {V, 3}, mesh.p); r.faces = memory("f.npy", "int32", {static_cast<std::int64_t>(mesh.f.size() / 3), 3}, mesh.f); task::add_surface(r); }
  { std::vector<double> pos(static_cast<std::size_t>(3 * (V + 1)), 0.0);
    std::copy(mesh.p.begin(), mesh.p.end(), pos.begin());
    task::AddPointsRequest r; r.dataset = ds; r.subject = "S1"; r.name = "channels"; r.created_by = by; r.positions = memory("p.npy", "float64", {V + 1, 3}, pos); task::add_points(r); }
  { task::AddPointsRequest r; r.dataset = ds; r.subject = "S1"; r.name = "one sensor"; r.created_by = by; r.positions = memory("o.npy", "float64", {1, 3}, std::vector<double>{0, 0, 0.1}); task::add_points(r); }
  { task::AddLineRequest r; r.dataset = ds; r.subject = "S1"; r.name = "clock"; r.n = 1000; r.spacing = 0.001; r.origin = 2.0; r.unit = "s"; r.created_by = by; task::add_line(r); }
  { task::AddProductRequest r; r.dataset = ds; r.subject = "S1"; r.name = "channels x clock"; r.factors = {"channels", "clock"}; r.created_by = by; task::add_product(r); }
  { task::AddProductRequest r; r.dataset = ds; r.subject = "S1"; r.name = "helmet x clock"; r.factors = {"helmet", "clock"}; r.created_by = by; task::add_product(r); }
  { task::AddProductRequest r; r.dataset = ds; r.subject = "S1"; r.name = "one sensor x clock"; r.factors = {"one sensor", "clock"}; r.created_by = by; task::add_product(r); }
  return ds;
}
}  // namespace

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_session_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const Mesh mesh = icosphere(2);
  const std::int64_t V = static_cast<std::int64_t>(mesh.p.size() / 3);
  const std::string ds = make_dataset(root, mesh);
  auto s = cl::Dataset::open(ds)->subject("S1");

  // ---- the grid of each stored manifold ----
  {
    // the instances held (the classes keep one instance per id while it is held, and the grid is cached for as long)
    const auto clock_m = s->manifold("clock"), helmet_m = s->manifold("helmet"), channels_m = s->manifold("channels");
    const auto clock = grid_of(s->manifold("clock"));
    const auto line = std::dynamic_pointer_cast<const nxr::grid::LineGrid>(clock.factor);
    CHECK(line && line->count() == 1000 && std::abs(line->spacing() - 0.001) < 1e-15 && line->origin() == 2.0 && line->unit() == "s" && line->levels().back() == 10);
    CHECK(grid_of(s->manifold("clock")).factor == clock.factor);                          // cached while the instance is held: the same grid
    CHECK(grid_of(s->manifold("clock"), {2, "lambda", 4, "frequency"}).factor != clock.factor);   // another grid type, another grid

    const auto helmet = std::dynamic_pointer_cast<const nxr::grid::SurfaceGrid>(grid_of(s->manifold("helmet")).factor);
    const nxr::grid::SurfaceGrid direct(mesh.p, mesh.f);
    CHECK(helmet && helmet->elements() == V && std::abs(helmet->lambdaMax() - direct.lambdaMax()) < 1e-9 * direct.lambdaMax() && helmet->levels() == direct.levels());
    CHECK(helmet->cellsOf(2) == direct.cellsOf(2));

    CHECK(refused([&] { grid_of(s->manifold("channels")); }, "through a surface"));
    std::vector<std::int64_t> map(static_cast<std::size_t>(V));
    for (std::int64_t v = 0; v < V; ++v) map[v] = v;
    const Through through{s->manifold("helmet"), map};
    const auto joint = grid_of(s->manifold("channels x clock"), {}, through).product;
    CHECK(joint && joint->space().kind() == nxr::grid::FactorGrid::Kind::space && joint->time().kind() == nxr::grid::FactorGrid::Kind::time);
    const auto ch = std::dynamic_pointer_cast<const nxr::grid::ChannelGrid>(joint->spacePtr());
    CHECK(ch && ch->channels() == V + 1 && ch->surfacePtr() == helmet);                     // through the same surface grid
    CHECK(joint->cells(2, 15 > 10 ? 10 : 15) == ch->cells(2));

    const auto sc = grid_of(s->manifold("helmet x clock")).product;
    CHECK(sc && sc->spacePtr() == helmet && sc->timePtr() == clock.factor);                // a product's grid is its factors' grids
    const auto one = grid_of(s->manifold("one sensor x clock")).product;
    CHECK(one && one->space().kind() == nxr::grid::FactorGrid::Kind::point && one->neighbours({0, 0, 3, 5}).size() == 2);
  }

  std::printf(failures ? "FAIL test_session (%d)\n" : "PASS test_session\n", failures);
  return failures ? 1 : 0;
}
