// The grid of a stored manifold (nxr/session/grid_of.h) on a synthetic dataset made through the task commands: a sensor surface (an icosphere), its
// channels (points, one more than its vertices), a time line, their products; the grid of each, cached while the instance is held.
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <set>
#include <stdexcept>

#include "nxr/io/classes/classes.h"
#include "nxr/io/task/commands.h"
#include "nxr/io/array_reader.h"
#include "nxr/io/writer.h"
#include "nxr/session/grid_of.h"
#include "nxr/session/session.h"
#include <fstream>
#include <sstream>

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
  {   // a vector field on the surface: the rotation about z (vanishes at the poles), for the field preset
    std::vector<double> spin(mesh.p.size());
    for (std::size_t v = 0; v < mesh.p.size() / 3; ++v) { spin[3 * v] = -mesh.p[3 * v + 1]; spin[3 * v + 1] = mesh.p[3 * v]; spin[3 * v + 2] = 0; }
    task::AddFieldRequest r; r.dataset = ds; r.subject = "S1"; r.name = "spin"; r.manifold = "helmet"; r.value_type = "vector3"; r.created_by = by;
    r.values = memory("s.npy", "float64", {V, 3}, spin); task::add_field(r);
  }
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
    CHECK((clock.factor->levels({"dyadic", 4, 0, 0}).size() == 6));                       // every mode from the one grid

    const auto helmet = std::dynamic_pointer_cast<const nxr::grid::SurfaceGrid>(grid_of(s->manifold("helmet")).factor);
    const nxr::grid::SurfaceGrid direct(mesh.p, mesh.f);
    CHECK(helmet && helmet->elements() == V && std::abs(helmet->lambdaMax() - direct.lambdaMax()) < 1e-9 * direct.lambdaMax() && helmet->levels() == direct.levels());
    CHECK(helmet->cellsOf(2) == direct.cellsOf(2));

    CHECK(refused([&] { grid_of(s->manifold("channels")); }, "through a surface"));
    std::vector<std::int64_t> map(static_cast<std::size_t>(V));
    for (std::int64_t v = 0; v < V; ++v) map[v] = v;
    const Through through{s->manifold("helmet"), map};
    const auto joint = grid_of(s->manifold("channels x clock"), through).product;
    CHECK(joint && joint->space().kind() == nxr::grid::FactorGrid::Kind::space && joint->time().kind() == nxr::grid::FactorGrid::Kind::time);
    const auto ch = std::dynamic_pointer_cast<const nxr::grid::ChannelGrid>(joint->spacePtr());
    CHECK(ch && ch->channels() == V + 1 && ch->surfacePtr() == helmet);                     // through the same surface grid
    CHECK(joint->cells(2, 15 > 10 ? 10 : 15) == ch->cells(2));

    const auto sc = grid_of(s->manifold("helmet x clock")).product;
    CHECK(sc && sc->spacePtr() == helmet && sc->timePtr() == clock.factor);                // a product's grid is its factors' grids
    const auto one = grid_of(s->manifold("one sensor x clock")).product;
    CHECK(one && one->space().kind() == nxr::grid::FactorGrid::Kind::point && one->neighbours({0, 0, 3, 5}).size() == 2);
  }

  // ---- the session: sequences of operations and the states they leave (the prototype's notebook, section 2) ----
  {
    Session ss("copy-1");
    std::vector<std::string> seen;
    auto unsubscribe = ss.subscribe([&](const Operation& op) { seen.push_back(op.name); });
    auto applied = [&](const Operation& op) { if (!op.applied()) std::printf("  refused: %s %s\n", op.name.c_str(), op.result.c_str()); return op.applied(); };
    auto refusal = [&](const Operation& op, const std::string& part) { if (op.result.find(part) == std::string::npos) std::printf("  result: %s %s\n", op.name.c_str(), op.result.c_str()); return op.result.find(part) != std::string::npos; };
    CHECK(refusal(ss.run("address_coarser", {{"part", "space"}}), "no address yet"));
    CHECK(applied(ss.run("open_subject", {{"dataset", ds}, {"subject", "S1"}})));
    CHECK(refusal(ss.run("open_subject", {{"dataset", ds}, {"subject", "S1"}}), "open already"));
    const auto helmet_m = s->manifold("helmet");
    const auto sphere = std::dynamic_pointer_cast<const nxr::grid::SurfaceGrid>(grid_of(helmet_m).factor);
    // make two selections (the elements travel once, under the made id), combine them, select one
    auto make = [&](const std::vector<std::int64_t>& cells, const std::string& name) {
      auto op = ss.propose("make_selection", {{"manifold", helmet_m->id()}, {"name", name}});
      ss.put_array(op.arguments["id"].get<std::string>(), cells);
      return ss.apply(op);
    };
    std::vector<std::int64_t> front, upper;
    for (std::int64_t v = 0; v < V; ++v) {
      if (sphere->cellOf(2, v) == sphere->cellOf(2, 0)) front.push_back(v);
      if (mesh.p[3 * v + 2] > 0) upper.push_back(v);
    }
    const auto a = make(front, "front tile"), b = make(upper, "upper half");
    CHECK(applied(a) && applied(b) && a.arrays.size() == 1 && a.arguments["id"].get<std::string>().size() == 36);
    const std::string first = a.arguments["id"], second = b.arguments["id"];
    const auto u = ss.run("combine_selections", {{"how", "union"}, {"first", first}, {"second", second}});
    const auto i = ss.run("combine_selections", {{"how", "intersection"}, {"first", first}, {"second", second}});
    CHECK(applied(u) && applied(i));
    CHECK(applied(ss.run("select", {{"id", first}})));
    CHECK(refusal(ss.run("combine_selections", {{"how", "union"}, {"first", first}, {"second", "not-an-id"}}), "both selections must be in play"));
    CHECK(refusal(make({V + 5}, "outside"), "is not one of"));
    const std::string uid = u.arguments["id"], iid = i.arguments["id"];
    std::set<std::int64_t> want_u(front.begin(), front.end()), want_i;
    want_u.insert(upper.begin(), upper.end());
    for (const auto v : front) if (mesh.p[3 * v + 2] > 0) want_i.insert(v);
    const auto vu = *ss.value(uid), vi = *ss.value(iid);
    CHECK(std::set<std::int64_t>(vu.indices.begin(), vu.indices.end()) == want_u && std::set<std::int64_t>(vi.indices.begin(), vi.indices.end()) == want_i);
    CHECK(ss.object(uid)->name() == "front tile ∪ upper half" && !ss.object(uid)->stored());
    CHECK(ss.state().made.size() == 4 && ss.state().selections.size() == 4 && ss.state().active_selection == std::optional<std::string>(first) && ss.undo_depth() == 5);

    // the address: a joint cell of helmet x clock, moved coarser, finer, to a neighbour, to a level; the clock
    const auto hc = s->manifold("helmet x clock");
    CHECK(applied(ss.run("seek", {{"time", 2.0}})));   // the clock's line starts at 2 s (its origin): the time is absolute
    CHECK(applied(ss.run("set_address", {{"manifold", hc->id()}, {"vertex", 10}, {"space_level", 3}, {"time_level", 6}})));
    const auto j = ss.grid(hc->id());
    auto at = [&] { return *ss.state().address; };
    CHECK(at().space_cell == sphere->cellOf(3, 10) && at().time_cell == 0 && at().vertex == 10 && at().subject == s->id());
    CHECK(applied(ss.run("address_coarser", {{"part", "space"}})) && at().space_level == 2 && at().space_cell == sphere->cellOf(2, 10));
    CHECK(applied(ss.run("address_finer", {{"part", "space"}})) && at().space_level == 3 && at().space_cell == sphere->cellOf(3, 10));
    CHECK(applied(ss.run("address_finer", {{"part", "time"}})) && at().time_level == 5);
    CHECK(applied(ss.run("address_coarser", {{"part", "time"}})) && at().time_level == 6);
    const auto nb = nxr::grid::neighbours(sphere->level(3), at().space_cell);
    CHECK(applied(ss.run("address_move", {{"part", "space"}, {"cell", nb[0]}})) && at().space_cell == nb[0] && at().vertex == sphere->centre(3, nb[0]));
    CHECK(applied(ss.run("address_move", {{"part", "time"}, {"cell", at().time_cell + 1}})) && at().time_cell == 1 && at().sample == 64);
    CHECK(refusal(ss.run("address_move", {{"part", "time"}, {"cell", at().time_cell + 5}}), "is not a neighbour"));
    CHECK(applied(ss.run("address_level", {{"part", "time"}, {"level", 9}})) && at().time_level == 9 && at().time_cell == 0);
    CHECK(refusal(ss.run("address_level", {{"part", "time"}, {"level", 11}}), "no time level 11"));
    CHECK(applied(ss.run("address_level", {{"part", "space"}, {"level", 0}})) && at().space_cell == sphere->cellOf(0, at().vertex));   // to the coarsest
    CHECK(refusal(ss.run("address_coarser", {{"part", "space"}}), "coarsest"));
    CHECK(applied(ss.run("address_level", {{"part", "space"}, {"level", 3}})));
    const auto cell = ss.cell();
    CHECK(cell.space_level == 3 && cell.time_level == 9 && j->code(cell) == cell.space_cell + j->space().cells(3) * cell.time_cell);
    // the grid's mode, switched: the address keeps its anchors and moves to the nearest level of the mode; not undoable; refusals change nothing
    {
      const auto undo = ss.undo_depth();
      CHECK(applied(ss.run("set_grid_mode", {{"kind", "dyadic"}, {"ratio", 4}})) && ss.grid_mode().ratio == 4 && ss.undo_depth() == undo);
      CHECK(at().time_level == 8 && at().time_cell == j->time().cellOf(8, at().sample) && j->space().has(at().space_level, ss.grid_mode()));
      CHECK(at().space_cell == j->space().cellOf(at().space_level, at().vertex) && ss.state_json()["grid_mode"]["ratio"] == 4);
      CHECK(refusal(ss.run("address_level", {{"part", "time"}, {"level", 9}}), "no time level 9"));
      CHECK(refusal(ss.run("set_grid_mode", {{"kind", "dyadic"}, {"ratio", 3}}), "power of two") && ss.grid_mode().ratio == 4);
      CHECK(refusal(ss.run("set_grid_mode", {{"kind", "uniform"}, {"grid_cell_vertices", 8}}), "grid_cell_samples") && ss.grid_mode().kind == "dyadic");
      CHECK(applied(ss.run("set_grid_mode", {{"kind", "uniform"}, {"grid_cell_vertices", 8}, {"grid_cell_samples", 100}})) && at().time_level == 7 && j->space().levels(ss.grid_mode()).size() == 1);
      CHECK(refusal(ss.run("address_coarser", {{"part", "time"}}), "coarsest"));
      CHECK(applied(ss.run("set_grid_mode", {})) && ss.grid_mode() == nxr::grid::GridMode{} && applied(ss.run("address_level", {{"part", "time"}, {"level", 9}})));
      CHECK(applied(ss.run("address_level", {{"part", "space"}, {"level", 3}})));
    }
    CHECK(applied(ss.run("seek", {{"time", 2.75}})) && at().sample == 750 && at().time_cell == 1 && ss.state().clock.time == 2.75);
    // the clock's time is absolute, never clamped to a line: outside the address's line the address has no time cell (stated in the note)
    const auto outside = ss.run("seek", {{"time", 9.0}});
    CHECK(applied(outside) && ss.state().clock.time == 9.0 && at().time_cell == -1 && at().sample == 7000 && outside.note.find("outside the address's line") != std::string::npos);
    CHECK(ss.state_json()["address"]["time_cell"].is_null() && refusal(ss.run("address_move", {{"part", "time"}, {"cell", 0}}), "no time cell"));
    CHECK(refused([&] { ss.cell(); }, "no time cell") && applied(ss.run("address_level", {{"part", "time"}, {"level", 8}})) && at().time_cell == -1);
    CHECK(ss.extent() == std::make_pair(2.0, 3.0));                                                 // the lines in play: the address's
    {   // a second line, made with its own origin: the extent is the union; the address's cell is read from its line by origin and spacing
      const auto late = nxr::io::classes::Manifold::line(100, 0.01, "s", 5.0, "late");
      ss.put_made(late);
      CHECK(ss.extent() == std::make_pair(2.0, 6.0));
      CHECK(applied(ss.run("set_address", {{"manifold", late->id()}, {"vertex", 0}, {"time_level", 2}})) && at().sample == 400 && at().time_cell == -1);   // 9 s: past its end
      CHECK(applied(ss.run("seek", {{"time", 5.5}})) && at().sample == 50 && at().time_cell == 50 >> 2);
      CHECK(applied(ss.run("seek", {{"time", 0.5}})) && at().time_cell == -1 && at().sample == -450);          // before its origin
      // a cell picked on a time ruler is the address's time cell: the address moves to the cell holding its centre, the cursor stays; null: back to the cursor's
      CHECK(applied(ss.run("set_cell_span", {{"span", {5.2, 5.6}}})) && at().sample == 40 && ss.state().clock.time == 0.5 && !ss.state_json()["clock"].contains("cell_span"));
      CHECK(applied(ss.run("set_cell_span", {{"span", nullptr}})) && at().time_cell == -1 && at().sample == -450);
      CHECK(applied(ss.run("set_cell_span", {{"span", {5.2, 5.6}}})) && applied(ss.run("seek", {{"time", 5.3}})) && at().sample == 30);   // the next seek moves it with the cursor
      CHECK(applied(ss.run("seek", {{"time", 2.5}})) && at().time_cell == -1);
      CHECK(applied(ss.run("set_address", {{"manifold", hc->id()}, {"vertex", 10}, {"space_level", 3}, {"time_level", 9}})) && at().sample == 500 && at().time_cell == j->time().cellOf(9, 500));
    }
    CHECK(applied(ss.run("set_rate", {{"rate", 2.0}})) && refusal(ss.run("set_rate", {{"rate", 0}}), "above 0"));
    CHECK(applied(ss.run("set_span", {{"span", {0.25, 0.5}}})) && ss.state().clock.span == std::make_pair(0.25, 0.5));
    CHECK(applied(ss.run("play")) && ss.state().clock.playing && applied(ss.run("pause", {{"time", 2.5}})) && !ss.state().clock.playing && ss.state().clock.time == 2.5);
    CHECK(applied(ss.run("set_loop", {{"on", true}})) && ss.state().clock.loop);
    CHECK(ss.undo_depth() == 5);                                                            // the address and the clock are not undoable
    CHECK(refusal(ss.run("close_subject", {{"subject", "S1"}}), "the address is on it"));

    // store: written WITH its id, adopted by its subject (the same instance), not undoable
    CHECK(applied(ss.run("store", {{"id", uid}})));
    const auto& held = ss.state().subjects.at(0).subject;                                  // the session's subject instance adopted it
    CHECK(ss.object(uid)->stored() && held->selection(uid) == ss.object(uid) && held->selection(uid)->name() == "front_tile_or_upper_half");
    CHECK(std::find(ss.state().made.begin(), ss.state().made.end(), uid) == ss.state().made.end());
    CHECK(refusal(ss.run("store", {{"id", uid}}), "not a made, unstored object"));
    {   // a reader of the dataset finds it under the made id
      auto again = cl::Dataset::open(ds)->subject("S1")->selection(uid);
      CHECK(again->name() == "front_tile_or_upper_half" && again->property("n_elements") == static_cast<std::int64_t>(want_u.size()));
    }

    // undo, undo: the selection made active and the intersection go; redo brings the intersection back; the stored one stays stored
    CHECK(applied(ss.run("undo")) && !ss.state().active_selection);
    CHECK(applied(ss.run("undo")) && ss.state().selections.size() == 3 && !ss.state().objects.count(iid));
    CHECK(ss.state().made.size() == 2 && ss.redo_depth() == 2);
    CHECK(applied(ss.run("redo")) && ss.state().objects.count(iid) && ss.state().made.size() == 3);
    CHECK(applied(ss.run("undo")) && applied(ss.run("undo")) && applied(ss.run("undo")) && applied(ss.run("undo")));   // back to the start
    CHECK(refusal(ss.run("undo"), "nothing to undo") && ss.state().selections.empty() && ss.state().made.empty());

    // the log: every operation numbered in order, refusals with their reason; the subscribers told of each
    const auto& log = ss.log();
    for (std::size_t k = 0; k < log.size(); ++k) CHECK(log[k].sequence == static_cast<std::int64_t>(k + 1) && log[k].origin == "copy-1" && !log[k].result.empty());
    CHECK(seen.size() == log.size());
    unsubscribe();
    ss.run("play");
    CHECK(seen.size() + 1 == log.size());

    // the degenerate grids: a line alone (one point in space), one sensor's recording
    CHECK(applied(ss.run("set_address", {{"manifold", s->manifold("clock")->id()}, {"space_level", 0}, {"time_level", 3}, {"vertex", 0}})) && at().space_cell == 0);
    CHECK(refusal(ss.run("address_move", {{"part", "space"}, {"cell", 1}}), "is not a neighbour"));
    CHECK(applied(ss.run("set_address", {{"manifold", s->manifold("one sensor x clock")->id()}})) && applied(ss.run("address_coarser", {{"part", "time"}})) && at().time_level == 4);
    CHECK(refusal(ss.run("set_address", {{"manifold", s->manifold("channels x clock")->id()}}), "through a surface"));
    std::vector<std::int64_t> map(static_cast<std::size_t>(V));
    for (std::int64_t v = 0; v < V; ++v) map[v] = v;
    ss.grid(s->manifold("channels x clock")->id(), Through{helmet_m, map});
    CHECK(applied(ss.run("set_address", {{"manifold", s->manifold("channels x clock")->id()}, {"space_level", 2}, {"time_level", 3}, {"vertex", 0}})));

    // NAVIGATION: the heading at the anchor and its preset, turning and stepping at the vertex level and at a grid level, the presets' fallbacks noted
    {
      const auto hc = s->manifold("helmet x clock");
      auto nearest = [&](double x, double y, double z) {
        std::int64_t best = 0; double d = 1e300;
        for (std::int64_t v = 0; v < V; ++v) { const double e = std::pow(mesh.p[3 * v] - x, 2) + std::pow(mesh.p[3 * v + 1] - y, 2) + std::pow(mesh.p[3 * v + 2] - z, 2); if (e < d) { d = e; best = v; } }
        return best;
      };
      auto p = [&](std::int64_t v, int c) { return mesh.p[3 * v + c]; };
      const int finest = sphere->vertexLevel();
      const std::int64_t side = nearest(0, 0.1, 0), pole = nearest(0, 0, 0.1);
      const auto undo = ss.undo_depth();
      const auto first = ss.run("set_address", {{"manifold", hc->id()}, {"vertex", side}, {"space_level", finest}, {"time_level", 3}});
      CHECK(applied(first) && at().preset == "screen" && first.note.empty());   // the starting preset, no screen directions given: the move was resolved, its heading is the next operation's
      // THE SCREEN'S DIRECTIONS ARE GIVEN BY THE MOVE (the host's camera is not the session's): a move names right, up and view; a zero vector is refused
      CHECK(refusal(ss.run("step_forward", {{"right", {1, 0, 0}}, {"up", {0, 0, 0}}, {"view", {0, -1, 0}}}), "nonzero"));
      CHECK(refusal(ss.run("step_forward", {{"right", {1, 0, 0}}, {"up", {0, 0, 1}}}), "`view`"));
      const Json looking{{"right", {-1, 0, 0}}, {"up", {0, 0, 1}}, {"view", {0, -1, 0}}};   // looking at the +y side, z up
      auto given = [](Json args, const Json& directions) { for (auto it = directions.begin(); it != directions.end(); ++it) args[it.key()] = it.value(); return args; };
      const auto screen = ss.run("set_navigation_preset", given({{"preset", "screen"}}, looking));
      CHECK(applied(screen) && screen.note.empty() && at().preset_threshold == nxr::session::kScreenEdgeOn);
      const nxr::session::SurfaceNavigation nav(mesh.p, mesh.f);
      CHECK(nav.direction(side, at().heading).z() > 0.95);                                   // up the screen
      const auto stepped = ss.run("step_forward", looking);
      CHECK(applied(stepped) && stepped.note.empty() && p(at().vertex, 2) > p(side, 2) && at().space_cell == sphere->cellOf(finest, at().vertex));
      const std::int64_t ahead = at().vertex;
      CHECK(applied(ss.run("step_backward", looking)) && p(at().vertex, 2) < p(ahead, 2));
      const double h = at().heading;
      CHECK(applied(ss.run("turn_left")) && at().heading != h);
      const double left = at().heading;   // now on an edge's direction: left then right comes back to it
      CHECK(applied(ss.run("turn_left")) && applied(ss.run("turn_right")) && std::abs(at().heading - left) < 1e-12);
      CHECK(applied(ss.run("set_heading", {{"angle", 0.25}})) && at().heading == 0.25 && refusal(ss.run("set_heading", {}), "`angle`"));
      {   // A SCREEN-PRESET MOVE CROSSES COPIES RESOLVED: copy-2 is sent the operations resolved from a view looking the other way (up is -z), and reaches the same state from the sent operations
        Session other("copy-2");
        CHECK(applied(other.run("open_subject", {{"dataset", ds}, {"subject", "S1"}})));
        const Json other_view{{"right", {1, 0, 0}}, {"up", {0, 0, -1}}, {"view", {0, 1, 0}}};
        const auto a0 = at();
        CHECK(applied(other.run("set_address", {{"manifold", hc->id()}, {"vertex", a0.vertex}, {"space_level", a0.space_level}, {"time_level", a0.time_level}, {"time_cell", a0.time_cell}})));
        CHECK(applied(other.run("set_heading", {{"angle", a0.heading}})));
        auto same = [&] { return ss.state_json()["address"] == other.state_json()["address"]; };
        CHECK(same());
        for (const char* name : {"step_forward", "step_forward", "step_backward", "set_navigation_preset"}) {
          const auto sent = ss.resolve(ss.propose(name, given({{"preset", "screen"}}, looking)));
          for (const auto& op : sent) CHECK(std::string(name) == "set_navigation_preset" || (!op.arguments.contains("up") && !op.arguments.contains("right") && !op.arguments.contains("view")));   // a move is sent without the screen directions (a change of preset keeps them)
          CHECK(!sent.empty() && sent.back().name == "set_heading" && sent.back().note.find(std::string("resolved from ") + name) == 0);
          if (std::string(name) != "set_navigation_preset") CHECK(sent.size() == 2 && sent[0].name == "set_address");
          for (const auto& op : sent) { const auto done = ss.apply(op); CHECK(applied(done) && applied(other.apply(done))); }   // the sequencer's echo
          CHECK(same());
        }
        auto echo = [&](std::size_t from) { bool ok = true; for (std::size_t k = from; k < ss.log().size(); ++k) ok = applied(other.apply(ss.log()[k])) && ok; return ok; };
        const auto before_level = ss.log().size();
        CHECK(applied(ss.run("address_level", given({{"part", "space"}, {"level", 3}}, looking))) && echo(before_level) && same());
        const auto before3 = ss.log().size();
        CHECK(applied(ss.run("step_forward", looking)) && ss.log().size() == before3 + 2 && ss.log()[before3].name == "set_address" && ss.log()[before3 + 1].name == "set_heading");   // the log holds the resolved operations
        CHECK(echo(before3) && same());
        const auto before_finest = ss.log().size();
        CHECK(applied(ss.run("address_level", given({{"part", "space"}, {"level", finest}}, looking))) && echo(before_finest) && same());
        const auto before_turn = ss.log().size();
        CHECK(applied(ss.run("turn_left")) && echo(before_turn) && same());   // reads no preset: sent as it is
        CHECK(ss.log().back().name == "turn_left");
        // the directions would have mattered: given the other view, the screen preset reads another heading
        CHECK(applied(other.run("set_navigation_preset", given({{"preset", "screen"}}, other_view))) && !same());
        CHECK(applied(ss.run("address_level", {{"part", "space"}, {"level", a0.space_level}})) && applied(ss.run("set_address", {{"manifold", hc->id()}, {"vertex", a0.vertex}})) && applied(ss.run("set_heading", {{"angle", a0.heading}})));   // back where it was
      }
      // anatomical: anterior (+x); walking forward reaches the frontal pole, where it is undefined: the heading carried by the geodesic rule, and said
      CHECK(applied(ss.run("set_navigation_preset", {{"preset", "anatomical"}})) && nav.direction(side, at().heading).x() > 0.95);
      std::string said;
      for (int k = 0; k < 12 && said.empty(); ++k) { const auto op = ss.run("step_forward"); CHECK(applied(op)); said = op.note; }
      CHECK(said.find("anatomical preset is undefined at vertex") != std::string::npos);
      // the field preset: the stored rotation about z; the heading along it; following it goes round the axis and closes; at the pole it vanishes
      CHECK(refusal(ss.run("set_navigation_preset", {{"preset", "field"}}), "`field`"));
      CHECK(refusal(ss.run("set_navigation_preset", {{"preset", "sideways"}}), "screen, anatomical, geodesic or field"));
      CHECK(applied(ss.run("set_address", {{"manifold", hc->id()}, {"vertex", nearest(0.1, 0, 0.01)}})));
      const std::string spin = s->field("spin")->id();
      CHECK(applied(ss.run("set_navigation_preset", {{"preset", "field"}, {"field", spin}})) && at().preset_field == spin && at().preset_threshold > 0);
      CHECK(nav.direction(at().vertex, at().heading).y() > 0.9);                                 // along the rotation at +x: +y
      for (int k = 0; k < 4; ++k) CHECK(applied(ss.run("step_forward")) && std::abs(p(at().vertex, 2)) < 0.03);
      const Json round = ss.trace_field(500);
      CHECK(round["stopped"].get<std::string>().rfind("returned to vertex", 0) == 0 && round["vertices"].size() > 8);
      const auto at_pole = ss.run("set_address", {{"manifold", hc->id()}, {"vertex", pole}});
      CHECK(applied(at_pole) && at_pole.note.find("field preset is undefined at vertex " + std::to_string(pole)) != std::string::npos);
      CHECK(ss.trace_field(10)["stopped"].get<std::string>().rfind("the field vanishes", 0) == 0);
      // geodesic: a traced geodesic from the anchor; a step at a grid level
      CHECK(applied(ss.run("set_navigation_preset", {{"preset", "geodesic"}})) && applied(ss.run("set_address", {{"manifold", hc->id()}, {"vertex", side}})));
      const Json path = ss.trace_geodesic(0.05);
      CHECK(path["positions"].size() > 2 && std::abs(path["length"].get<double>() - 0.05) < 1e-9 && !path["hit_boundary"].get<bool>());
      CHECK(applied(ss.run("address_level", {{"part", "space"}, {"level", 3}})));
      const auto before = at().space_cell;
      const auto nb3 = nxr::grid::neighbours(sphere->level(3), before);
      CHECK(applied(ss.run("step_forward")) && at().space_cell != before && std::find(nb3.begin(), nb3.end(), at().space_cell) != nb3.end() && at().vertex == sphere->centre(3, at().space_cell));
      CHECK(applied(ss.run("turn_left")) && applied(ss.run("step_backward")));
      CHECK(ss.undo_depth() == undo);                                                             // navigation is not undoable
      // a line: forward and backward along time, no turns, no presets
      CHECK(applied(ss.run("set_address", {{"manifold", s->manifold("clock")->id()}, {"space_level", 0}, {"time_level", 3}, {"vertex", 0}, {"time_cell", 0}})));
      const auto cell0 = at().time_cell;
      CHECK(applied(ss.run("step_forward")) && at().time_cell == cell0 + 1 && at().sample == (cell0 + 1) << 3);
      CHECK(applied(ss.run("step_backward")) && at().time_cell == cell0 && refusal(ss.run("step_backward"), "the time line ends"));
      CHECK(refusal(ss.run("turn_left"), "no turns") && refusal(ss.run("set_navigation_preset", {{"preset", "geodesic"}}), "apply to surfaces"));
      CHECK(refused([&] { ss.trace_geodesic(0.01); }, "on a surface") && refused([&] { ss.trace_field(3); }, "field preset"));
    }

    // THE DISPLAY LAYERS: added, checked, looked, slotted, shown or hidden, updated, moved, removed; one undo step a gesture; the active display layer
    // independent of the active selection
    {
      const std::string spin = s->field("spin")->id(), helmet = helmet_m->id();
      const auto f = ss.run("add_display_layer", {{"shows", {{"kind", "field"}, {"object", spin}}}});
      CHECK(applied(f) && ss.state().display_layers.size() == 1 && ss.state().active_display_layer == f.arguments["id"].get<std::string>());
      const std::string fid = f.arguments["id"];
      auto layer = [&](const std::string& id) -> const DisplayLayer& { for (const auto& l : ss.state().display_layers) if (l.id == id) return l; throw std::runtime_error("no " + id); };
      CHECK((layer(fid).slots == Json{{"scalar", "abs"}, {"vector", "v"}}) && layer(fid).name == "spin" && layer(fid).looks.empty());   // a vector field: |v| as colour, v as arrows
      CHECK(refusal(ss.run("add_display_layer", {{"id", fid}, {"shows", {{"kind", "address"}}}}), "a display layer already"));
      CHECK(refusal(ss.run("add_display_layer", {{"shows", {{"kind", "field"}, {"object", helmet}}}}), "is no field"));
      CHECK(refusal(ss.run("add_display_layer", {{"shows", {{"kind", "address"}, {"object", spin}}}}), "shows no object"));
      CHECK(refusal(ss.run("add_display_layer", {{"shows", {{"kind", "vortex"}}}}), "none of"));
      const auto g = ss.run("add_display_layer", {{"shows", {{"kind", "grid"}, {"manifold", helmet}, {"level", 2}}}, {"index", 0}});
      const std::string gid = g.arguments["id"];
      CHECK(applied(g) && ss.state().display_layers.front().id == gid && layer(gid).looks[""]["neighbours"] == true && layer(gid).looks[""]["ink"] == "#000000");
      // a look: its keys merged over the defaults, checked against the schema
      CHECK(applied(ss.run("set_look", {{"id", fid}, {"form", "v"}, {"look", {{"mm", 6}, {"contours", {{"on", true}}}}}})));
      const Json look = layer(fid).looks["v"];
      CHECK(look["mm"] == 6 && look["contours"]["on"] == true && look["contours"]["count"] == 10 && look["by"] == "amplitude" && look["cmap"].is_null() && look["gate"]["rest"] == "faint");
      CHECK(refusal(ss.run("set_look", {{"id", fid}, {"form", "v"}, {"look", {{"glow", 1}}}}), "not one of its keys"));
      CHECK(refusal(ss.run("set_look", {{"id", fid}, {"form", "v"}, {"look", {{"opacity", 2}}}}), "above 1"));
      CHECK(refusal(ss.run("set_look", {{"id", fid}, {"form", "v"}, {"look", {{"anchor", "side"}}}}), "none of"));
      CHECK(refusal(ss.run("set_look", {{"id", fid}, {"form", "f"}, {"look", {{"mm", 1}}}}), "no form of a vector3"));
      CHECK(refusal(ss.run("set_look", {{"id", gid}, {"look", {{"ink", "red"}}}}), "#rrggbb"));
      CHECK(layer(fid).looks["v"] == look);
      // slots
      CHECK(applied(ss.run("set_slot", {{"id", fid}, {"slot", "scalar"}, {"form", "curl"}})) && layer(fid).slots["scalar"] == "curl");
      CHECK(refusal(ss.run("set_slot", {{"id", fid}, {"slot", "scalar"}, {"form", "v"}}), "vector slot"));
      CHECK(refusal(ss.run("set_slot", {{"id", gid}, {"slot", "scalar"}, {"form", "f"}}), "only a field"));
      // shown or hidden, updated, moved
      CHECK(applied(ss.run("set_visible", {{"id", gid}, {"visible", false}})) && !layer(gid).visible);
      CHECK(applied(ss.run("update_display_layer", {{"id", fid}, {"name", "flow"}, {"opacity", 0.5}, {"mask", uid}})) && layer(fid).mask == uid && layer(fid).opacity == 0.5);
      CHECK(refusal(ss.run("update_display_layer", {{"id", fid}, {"shows", {{"kind", "selection"}, {"object", uid}}}}), "kind does not change"));
      CHECK(refusal(ss.run("update_display_layer", {{"id", fid}, {"visible", true}}), "not changed by"));
      CHECK(applied(ss.run("move_display_layer", {{"id", fid}, {"index", 0}})) && ss.state().display_layers[0].id == fid);
      CHECK(refusal(ss.run("move_display_layer", {{"id", fid}, {"index", 2}}), "a place in"));
      // ONE UNDO STEP PER GESTURE: a drag's three set_look are one step; after an undo the same gesture id is a new step
      const auto depth = ss.undo_depth();
      for (int mm : {7, 8, 9}) {
        auto op = ss.propose("set_look", {{"id", fid}, {"form", "v"}, {"look", {{"mm", mm}}}});
        op.gesture = "drag-1";
        CHECK(applied(ss.apply(op)));
      }
      CHECK(ss.undo_depth() == depth + 1 && layer(fid).looks["v"]["mm"] == 9 && ss.log().back().gesture == "drag-1");
      CHECK(applied(ss.run("undo")) && layer(fid).looks["v"]["mm"] == 6);
      CHECK(applied(ss.run("redo")) && layer(fid).looks["v"]["mm"] == 9);
      // AN UNDO OPENS ITS OWN GESTURE: an operation carrying it changes the restored present in place, the redo kept (a joined step); another is a new
      // step and drops the redo; `steps` counts new steps only
      {
        const auto look = [&](int mm, const std::string& g) { auto op = ss.propose("set_look", {{"id", fid}, {"form", "v"}, {"look", {{"mm", mm}}}}); op.gesture = g; return ss.apply(op); };
        const auto steps = ss.state_json()["steps"].get<std::int64_t>();
        const auto d = ss.undo_depth();
        auto u = ss.propose("undo"); u.gesture = "after-undo";
        CHECK(applied(ss.apply(u)) && layer(fid).looks["v"]["mm"] == 6 && ss.redo_depth() == 1);
        CHECK(applied(look(5, "after-undo")) && layer(fid).looks["v"]["mm"] == 5 && ss.redo_depth() == 1 && ss.undo_depth() == d - 1);
        CHECK(ss.state_json()["steps"] == steps);
        CHECK(applied(ss.run("redo")) && layer(fid).looks["v"]["mm"] == 9);
        CHECK(applied(ss.run("undo")) && applied(look(4, "a-new-drag")) && ss.redo_depth() == 0 && ss.undo_depth() == d && ss.state_json()["steps"] == steps + 1);
        CHECK(applied(ss.run("undo")) && applied(ss.run("redo")) && layer(fid).looks["v"]["mm"] == 4);
      }
      // THE HISTORY'S LIMIT: past it a new step drops the oldest (the steps still counted); lowering it drops at once; 0: no limit
      {
        CHECK(ss.history_limit() == 200);
        const auto steps = ss.state_json()["steps"].get<std::int64_t>();
        ss.set_history_limit(2);
        CHECK(ss.undo_depth() == 2);
        for (int mm : {11, 12, 13}) {
          auto op = ss.propose("set_look", {{"id", fid}, {"form", "v"}, {"look", {{"mm", mm}}}});
          op.gesture = "limit-" + std::to_string(mm);
          CHECK(applied(ss.apply(op)) && ss.undo_depth() == 2);
        }
        CHECK(ss.state_json()["steps"] == steps + 3);
        CHECK(applied(ss.run("undo")) && applied(ss.run("undo")) && layer(fid).looks["v"]["mm"] == 11 && refusal(ss.run("undo"), "nothing to undo"));
        CHECK(applied(ss.run("redo")) && applied(ss.run("redo")) && layer(fid).looks["v"]["mm"] == 13);
        ss.set_history_limit(0);
        for (int mm : {14, 15, 16}) CHECK(applied(ss.run("set_look", {{"id", fid}, {"form", "v"}, {"look", {{"mm", mm}}}})));
        CHECK(ss.undo_depth() == 5);
        ss.set_history_limit(200);
      }
      // the active display layer and the active selection are independent; setting the active display layer is no undo step
      const auto x = make(front, "front again");
      CHECK(applied(x) && applied(ss.run("select", {{"id", x.arguments["id"]}})));
      const auto d2 = ss.undo_depth();
      CHECK(applied(ss.run("set_active_display_layer", {{"id", gid}})) && ss.state().active_display_layer == gid && ss.state().active_selection == x.arguments["id"].get<std::string>());
      CHECK(ss.undo_depth() == d2 && applied(ss.run("select", {{"id", nullptr}})) && ss.state().active_display_layer == gid);
      CHECK(applied(ss.run("set_look", {{"id", fid}, {"form", "abs"}, {"look", {{"cmap", "cividis"}}}})));
      CHECK(refusal(ss.run("set_look", {{"id", fid}, {"form", "abs"}, {"look", {{"cmap", ""}}}}), "empty"));   // a colormap is a name, never empty
      // removed: the active one falls to the bottom display layer; undo brings it back, active again
      CHECK(applied(ss.run("remove_display_layer", {{"id", gid}})) && ss.state().display_layers.size() == 1 && ss.state().active_display_layer == fid);
      CHECK(applied(ss.run("undo")) && ss.state().display_layers.size() == 2 && ss.state().active_display_layer == gid && !layer(gid).visible);
      CHECK(refusal(ss.run("remove_display_layer", {{"id", "nothing"}}), "no display layer"));
    }

    // the state and the operations as the schema defines them ($defs.session_state, $defs.session_operation)
    std::ifstream f(NXR_TYPES_SCHEMA_FILE);
    std::stringstream text;
    text << f.rdbuf();
    const Json schema = Json::parse(text.str());
    const Json st = ss.state_json(), want = schema["$defs"]["session_state"]["properties"];
    CHECK(st.size() == want.size());
    for (auto it = want.begin(); it != want.end(); ++it) CHECK(st.contains(it.key()));
    CHECK(st["address"].size() == schema["$defs"]["session_state"]["properties"]["address"]["oneOf"][1]["properties"].size());
    CHECK(!st.contains("camera") && st["display_layers"].size() == 2);   // no camera in the state
    for (const auto& l : st["display_layers"]) {   // every required key; the optional ones (provenance) only when set
      CHECK(l.size() >= schema["$defs"]["display_layer"]["required"].size() && l.size() <= schema["$defs"]["display_layer"]["properties"].size());
      for (const auto& k : schema["$defs"]["display_layer"]["required"]) CHECK(l.contains(k.get<std::string>()));
    }
    const auto names = schema["$defs"]["session_operation"]["properties"]["name"]["enum"];
    for (const auto& op : log) {
      CHECK(op.to_json().size() == schema["$defs"]["session_operation"]["properties"].size());
      CHECK(std::find(names.begin(), names.end(), Json(op.name)) != names.end());
    }
    CHECK(refusal(ss.run("no such"), "no operation"));
  }

  // ---- A DISPLAY LAYER's PROVENANCE: what made it, what it was derived from, its group (the Studio's madeBy, derivedFrom, groups) ----
  {
    auto applied = [&](const Operation& op) { if (!op.applied()) std::printf("  refused: %s %s\n", op.name.c_str(), op.result.c_str()); return op.applied(); };
    auto refusal = [&](const Operation& op, const std::string& part) { if (op.result.find(part) == std::string::npos) std::printf("  result: %s %s\n", op.name.c_str(), op.result.c_str()); return op.result.find(part) != std::string::npos; };
    Session p("copy-p");
    const std::string grp = p.run("add_display_layer", {{"shows", {{"kind", "group"}}}, {"name", "atoms"}}).arguments["id"];
    const std::string src = p.run("add_display_layer", {{"shows", {{"kind", "address"}}}}).arguments["id"];
    const auto made = p.run("add_display_layer", {{"shows", {{"kind", "heading"}}}, {"made_by", "Feather"}, {"derived_from", {src}}, {"group", grp}});
    CHECK(applied(made));
    const std::string mid = made.arguments["id"];
    const Json j = p.state().display_layers.back().to_json();
    CHECK(j["made_by"] == "Feather" && j["derived_from"] == Json::array({src}) && j["group"] == grp && p.state().display_layers.front().looks.contains(""));
    CHECK(!p.state().display_layers[1].to_json().contains("made_by"));   // none given: no key (a stored object as it is)
    CHECK(refusal(p.run("add_display_layer", {{"shows", {{"kind", "address"}}}, {"group", src}}), "no group display layer"));
    CHECK(refusal(p.run("add_display_layer", {{"shows", {{"kind", "address"}}}, {"derived_from", {"nobody"}}}), "no display layer"));
    CHECK(applied(p.run("update_display_layer", {{"id", mid}, {"made_by", nullptr}, {"group", nullptr}})) && !p.state().display_layers.back().made_by && !p.state().display_layers.back().group);
    CHECK(applied(p.run("update_display_layer", {{"id", mid}, {"group", grp}})));
    CHECK(applied(p.run("remove_display_layer", {{"id", grp}})) && !p.state().display_layers.back().group);   // a removed group's members: the top level
    CHECK(applied(p.run("remove_display_layer", {{"id", src}})) && p.state().display_layers.back().derived_from.empty());
  }

  // ---- THE GRID BELONGS TO THE MANIFOLD: stored with it by the writer, its record in the manifold's row, reused by another session ----
  {
    auto applied = [&](const Operation& op) { if (!op.applied()) std::printf("  refused: %s %s\n", op.name.c_str(), op.result.c_str()); return op.applied(); };
    Session a("copy-a");
    CHECK(applied(a.run("open_subject", {{"dataset", ds}, {"subject", "S1"}})));
    auto sa = cl::Dataset::open(ds)->subject("S1");
    const auto helmet_a = sa->manifold("helmet");
    const Json grid = helmet_a->property("grid_record");   // made when the surface was added: no selection, no lookup by name
    CHECK(grid.is_object() && grid["version"] == nxr::grid::kTreeVersion && grid["pieces"].size() == 1 && grid["occupied"].size() == grid["depth"].get<std::size_t>() + 1);
    CHECK(!grid.contains("codes") && grid["measure"].is_number());   // the arrays' paths stay the store's
    const auto names = helmet_a->array_names();
    CHECK(std::find(names.begin(), names.end(), "grid_codes") != names.end() && std::find(names.begin(), names.end(), "grid_order") != names.end());
    CHECK(applied(a.run("store_grid_tree", {{"manifold", helmet_a->id()}})));               // it has its grid: nothing added
    const Json record = a.cell_record(sa->manifold("helmet x clock")->id());
    CHECK(record["grid_tree"] == helmet_a->id() && record["grid_mode"]["ratio"] == 2);
    CHECK(a.cell_record(sa->manifold("clock")->id())["grid_tree"].is_null());               // a line: its own order, no tree stored
    CHECK(nxr::session::store_tree(helmet_a) == helmet_a->id());
    // another session, another instance: the stored tree is READ, its codes the only array opened (no geometry), the same order
    auto sb = cl::Dataset::open(ds)->subject("S1");
    const auto helmet_b = sb->manifold("helmet");
    const auto opened_before = nxr::io::arrays_opened();
    const auto gb = std::dynamic_pointer_cast<const nxr::grid::SurfaceGrid>(grid_of(helmet_b).factor);
    const auto opened_for_grid = nxr::io::arrays_opened() - opened_before;
    if (opened_for_grid != 1) std::printf("  arrays opened for a stored tree's grid: %llu\n", static_cast<unsigned long long>(opened_for_grid));
    CHECK(opened_for_grid == 1 && gb && !gb->geometryRead());
    CHECK(gb && gb->storedTree() == helmet_a->id() && gb->order().order == std::dynamic_pointer_cast<const nxr::grid::SurfaceGrid>(grid_of(helmet_a).factor)->order().order);
    CHECK(gb->occupied(2) == std::dynamic_pointer_cast<const nxr::grid::SurfaceGrid>(grid_of(helmet_a).factor)->occupied(2) && !gb->geometryRead());
    {   // the method's tree, made again from the geometry, is the stored one (the check every open used to make, here once)
      const nxr::grid::SurfaceGrid again(gb->positions(), gb->faces(), "helmet");
      CHECK(gb->geometryRead() && again.tree().codes == gb->tree().codes && again.order().order == gb->order().order);
      CHECK(std::abs(again.area() - gb->area()) < 1e-9 * gb->area() && gb->cellsOf(3).size() == static_cast<std::size_t>(V));
    }
    // the grid's structure and the manifold's extent from the rows alone: no array opened
    {
      auto sc = cl::Dataset::open(ds)->subject("S1");
      const auto helmet_c = sc->manifold("helmet"), product_c = sc->manifold("helmet x clock");
      const auto before = nxr::io::arrays_opened();
      const Json st = nxr::session::structure_of(helmet_c), st4 = nxr::session::structure_of(helmet_c, {"dyadic", 4, 0, 0}), stp = nxr::session::structure_of(product_c);
      const Json measure = helmet_c->property("measure"), box = helmet_c->property("bounding_box"), line_measure = sc->manifold("clock")->property("measure");
      CHECK(nxr::io::arrays_opened() == before);
      CHECK(st["source"] == "rows" && stp["factors"].size() == 2 && stp["factors"][1]["source"] == "rows" && std::abs(line_measure.get<double>() - 1.0) < 1e-12);
      const auto full = std::dynamic_pointer_cast<const nxr::grid::SurfaceGrid>(grid_of(helmet_a).factor);
      CHECK(measure.is_number() && std::abs(measure.get<double>() - full->area()) < 1e-9 * full->area() && std::abs(st["lambda_max"].get<double>() - full->lambdaMax()) < 1e-9 * full->lambdaMax());
      CHECK(st["levels"].size() == full->levels().size() && st4["levels"].size() == full->levels({"dyadic", 4, 0, 0}).size());
      for (const auto& l : st["levels"]) {
        const int j = l["level"].get<int>();
        CHECK(l["grid_cells"] == full->occupied(j) && std::abs(l["scale"].get<double>() - full->scale(j)) < 1e-9 * full->scale(j));
      }
      double lo = 1e9, hi = -1e9;
      for (std::size_t i = 0; i < mesh.p.size(); i += 3) { lo = std::min(lo, mesh.p[i]); hi = std::max(hi, mesh.p[i]); }
      CHECK(box["min"][0] == lo && box["max"][0] == hi);
    }
    // a write in another element order is refused
    task::AddSelectionRequest bad;
    bad.dataset = ds; bad.subject = "S1"; bad.name = "in grid order"; bad.manifold = "helmet"; bad.type = "indices"; bad.created_by = "test_session";
    bad.indices = memory("i.npy", "int32", {1}, std::vector<std::int32_t>{0});
    bad.producer = Json{{"element_order", "grid"}}.dump();
    CHECK(refused([&] { task::add_selection(bad); }, "stored order"));
    // a manifold stored before grids were stored with it (no maker installed): its structure computed, and says so; the writer's step adds its grid
    const nxr::io::GridMaker maker = nxr::io::grid_maker();
    nxr::io::set_grid_maker({});
    const std::string other = make_dataset(root / "other", mesh), third = make_dataset(root / "third", mesh);
    nxr::io::set_grid_maker(maker);
    {
      const auto old = cl::Dataset::open(third)->subject("S1")->manifold("helmet");
      CHECK(old->property("grid_record").is_null());
      CHECK(nxr::session::structure_of(old)["source"].get<std::string>().find("the tree from the geometry") != std::string::npos);
      CHECK(nxr::session::store_tree(old) == old->id());
      const auto again = cl::Dataset::open(third)->subject("S1")->manifold("helmet");
      const auto before = nxr::io::arrays_opened();
      CHECK(nxr::session::structure_of(again)["source"] == "rows" && nxr::io::arrays_opened() == before && again->property("grid_record")["version"] == nxr::grid::kTreeVersion);
      CHECK(refused([&] { nxr::io::task::add_grid({third, "S1", "helmet", nxr::io::ManifoldGrid{}, "test_session"}); }, "has its grid"));
    }
    // a stored grid the method does not make: READ as stored (one grid cell at depth 0), never recomputed on open
    {
      nxr::io::ManifoldGrid g;
      g.codes.assign(static_cast<std::size_t>(V), 0);
      for (std::int64_t v = 0; v < V; ++v) g.order.push_back(static_cast<std::int32_t>(v));
      g.record = Json{{"method", nxr::grid::kTreeMethod}, {"version", nxr::grid::kTreeVersion}, {"depth", 0}, {"slots", 2}, {"pieces", Json::array({Json::array({0, V})})}, {"occupied", Json::array({1})}};
      task::add_grid({other, "S1", "helmet", g, "test_session"});
      const auto read_as_stored = std::dynamic_pointer_cast<const nxr::grid::SurfaceGrid>(grid_of(cl::Dataset::open(other)->subject("S1")->manifold("helmet")).factor);
      CHECK(read_as_stored && read_as_stored->depth() == 0 && read_as_stored->occupied(0) == 1);
    }
  }

  std::printf(failures ? "FAIL test_session (%d)\n" : "PASS test_session\n", failures);
  return failures ? 1 : 0;
}
