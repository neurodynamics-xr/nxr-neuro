// The grid of a stored manifold (nxr/session/grid_of.h) on a synthetic dataset made through the task commands: a sensor surface (an icosphere), its
// channels (points, one more than its vertices), a time line, their products; the grid of each, cached while the instance is held.
#include <unistd.h>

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
    CHECK(applied(ss.run("set_address", {{"manifold", hc->id()}, {"vertex", 10}, {"space_level", 3}, {"time_level", 6}})));
    const auto j = ss.grid(hc->id());
    auto at = [&] { return *ss.state().address; };
    CHECK(at().space_cell == sphere->cellOf(3, 10) && at().time_cell == 0 && at().vertex == 10 && at().subject == s->id());
    CHECK(applied(ss.run("address_coarser", {{"part", "space"}})) && at().space_level == 2 && at().space_cell == sphere->cellOf(2, 10));
    CHECK(applied(ss.run("address_finer", {{"part", "space"}})) && at().space_level == 3 && at().space_cell == sphere->cellOf(3, 10));
    CHECK(applied(ss.run("address_finer", {{"part", "time"}})) && at().time_level == 5);
    CHECK(applied(ss.run("address_coarser", {{"part", "time"}})) && at().time_level == 6);
    const auto nb = nxr::select::neighbours(sphere->level(3), at().space_cell);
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
    CHECK(applied(ss.run("seek", {{"time", 0.75}})) && at().sample == 750 && at().time_cell == 1 && ss.state().clock.time == 0.75);
    CHECK(applied(ss.run("seek", {{"time", 9.0}})) && ss.state().clock.time == 1.0);               // clamped to the line
    CHECK(applied(ss.run("set_rate", {{"rate", 2.0}})) && refusal(ss.run("set_rate", {{"rate", 0}}), "above 0"));
    CHECK(applied(ss.run("set_span", {{"span", {0.25, 0.5}}})) && ss.state().clock.span == std::make_pair(0.25, 0.5));
    CHECK(applied(ss.run("play")) && ss.state().clock.playing && applied(ss.run("pause", {{"time", 0.5}})) && !ss.state().clock.playing && ss.state().clock.time == 0.5);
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

    // the state and the operations as the schema defines them ($defs.session_state, $defs.session_operation)
    std::ifstream f(NXR_TYPES_SCHEMA_FILE);
    std::stringstream text;
    text << f.rdbuf();
    const Json schema = Json::parse(text.str());
    const Json st = ss.state_json(), want = schema["$defs"]["session_state"]["properties"];
    CHECK(st.size() == want.size());
    for (auto it = want.begin(); it != want.end(); ++it) CHECK(st.contains(it.key()));
    CHECK(st["address"].size() == schema["$defs"]["session_state"]["properties"]["address"]["oneOf"][1]["properties"].size());
    const auto names = schema["$defs"]["session_operation"]["properties"]["name"]["enum"];
    for (const auto& op : log) {
      CHECK(op.to_json().size() == schema["$defs"]["session_operation"]["properties"].size());
      CHECK(std::find(names.begin(), names.end(), Json(op.name)) != names.end());
    }
    CHECK(refusal(ss.run("no such"), "no operation"));
  }

  // ---- THE STORED TREE: stored once (explicitly, or when a result per cell first needs it), reused by another session, a mismatch refused ----
  {
    auto applied = [&](const Operation& op) { if (!op.applied()) std::printf("  refused: %s %s\n", op.name.c_str(), op.result.c_str()); return op.applied(); };
    Session a("copy-a");
    CHECK(applied(a.run("open_subject", {{"dataset", ds}, {"subject", "S1"}})));
    auto sa = cl::Dataset::open(ds)->subject("S1");
    const auto helmet_a = sa->manifold("helmet");
    CHECK(applied(a.run("store_grid_tree", {{"manifold", helmet_a->id()}})));
    const auto tree = sa->selection(nxr::session::tree_name("helmet"));
    CHECK(tree && sa->selection(nxr::session::order_name("helmet")));
    const Json record = a.cell_record(sa->manifold("helmet x clock")->id());
    CHECK(record["grid_tree"] == tree->id() && record["grid_mode"]["ratio"] == 2);
    CHECK(a.cell_record(sa->manifold("clock")->id())["grid_tree"].is_null());               // a line: its own order, no tree stored
    CHECK(nxr::session::store_tree(helmet_a) == tree->id());                                // found, not stored twice
    const Json producer = tree->property("params")["producer"];
    CHECK(producer["element_order"] == "stored" && producer["grid_tree"]["version"] == nxr::grid::kTreeVersion && producer["grid_tree"]["pieces"].size() == 1);
    // another session, another instance: the stored tree is read and checked, the same order
    auto sb = cl::Dataset::open(ds)->subject("S1");
    const auto helmet_b = sb->manifold("helmet");
    const auto gb = std::dynamic_pointer_cast<const nxr::grid::SurfaceGrid>(grid_of(helmet_b).factor);
    CHECK(gb && gb->storedTree() == tree->id() && gb->order().order == std::dynamic_pointer_cast<const nxr::grid::SurfaceGrid>(grid_of(helmet_a).factor)->order().order);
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
    // a stored tree the method does not make (same version): refused when the grid is made
    const std::string other = make_dataset(root / "other", mesh);
    std::vector<std::int32_t> codes(static_cast<std::size_t>(V), 0), order(static_cast<std::size_t>(V));
    for (std::int64_t v = 0; v < V; ++v) order[v] = static_cast<std::int32_t>(v);
    for (const auto& [name, type] : {std::pair<std::string, std::string>{nxr::session::tree_name("helmet"), "partition"}, {nxr::session::order_name("helmet"), "indices"}}) {
      task::AddSelectionRequest r;
      r.dataset = other; r.subject = "S1"; r.name = name; r.manifold = "helmet"; r.type = type; r.created_by = "test_session";
      (type == "partition" ? r.members : r.indices) = memory("x.npy", "int32", {V}, type == "partition" ? codes : order);
      r.producer = Json{{"grid_tree", Json{{"method", nxr::grid::kTreeMethod}, {"version", nxr::grid::kTreeVersion}, {"depth", 0}, {"slots", 2}}}, {"element_order", "stored"}}.dump();
      task::add_selection(r);
    }
    CHECK(refused([&] { grid_of(cl::Dataset::open(other)->subject("S1")->manifold("helmet")); }, "differs from the stored one"));
    {  // no stored tree: the structure is computed from the arrays, and says so
      const Json st = nxr::session::structure_of(cl::Dataset::open(make_dataset(root / "third", mesh))->subject("S1")->manifold("helmet"));
      CHECK(st["source"].get<std::string>().find("the tree from the geometry") != std::string::npos);
    }
  }

  std::printf(failures ? "FAIL test_session (%d)\n" : "PASS test_session\n", failures);
  return failures ? 1 : 0;
}
