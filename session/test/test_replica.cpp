// THE REPLICA PROTOCOL (nxr/session/replica.h) between native copies over the in-process loopback, on a synthetic dataset: a sequencer and a follower reach
// the same state through a scripted sequence (made selections with their arrays, a combination, a refusal, a store, one undo step a gesture, a local camera),
// the follower drops off and rejoins mid-session (its proposal made meanwhile applied once), a new copy joins late (hello, state, the arrays by request), and
// a field's values read by grid cell are the bytes a direct read gives (a field on a surface; a time-resolved one).
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>

#include "nxr/io/classes/classes.h"
#include "nxr/io/task/commands.h"
#include "nxr/session/replica.h"

namespace fs = std::filesystem;
namespace cl = nxr::io::classes;
namespace task = nxr::io::task;
using namespace nxr::session;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {
template <class T>
task::ArrayInput memory(const std::string& name, const std::string& dtype, std::vector<std::int64_t> shape, const std::vector<T>& v) {
  std::vector<std::uint8_t> bytes(v.size() * sizeof(T));
  std::memcpy(bytes.data(), v.data(), bytes.size());
  return task::ArrayInput::memory(name, dtype, std::move(shape), std::move(bytes));
}
// an octahedron subdivided twice onto the sphere (66 vertices), a 64-sample line, a field on the surface [V x 2], a time-resolved field [V x 64]
std::string make_dataset(const fs::path& root, std::int64_t& V) {
  std::vector<double> p{1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1};
  std::vector<std::int32_t> f{0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5};
  for (int s = 0; s < 2; ++s) {
    std::map<std::pair<int, int>, int> mid;
    auto midpoint = [&](int a, int b) {
      const auto key = std::make_pair(std::min(a, b), std::max(a, b));
      if (auto it = mid.find(key); it != mid.end()) return it->second;
      double x[3], l = 0;
      for (int k = 0; k < 3; ++k) { x[k] = p[3 * a + k] + p[3 * b + k]; l += x[k] * x[k]; }
      for (int k = 0; k < 3; ++k) p.push_back(x[k] / std::sqrt(l));
      return mid[key] = static_cast<int>(p.size() / 3) - 1;
    };
    std::vector<std::int32_t> g;
    for (std::size_t i = 0; i < f.size(); i += 3) {
      const int a = f[i], b = f[i + 1], c = f[i + 2], ab = midpoint(a, b), bc = midpoint(b, c), ca = midpoint(c, a);
      g.insert(g.end(), {a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca});
    }
    f = g;
  }
  V = static_cast<std::int64_t>(p.size() / 3);
  const std::string ds = (root / "demo").string(), by = "test_replica";
  task::create_dataset({.dataset = ds, .created_by = by});
  task::create_subject({.dataset = ds, .name = "S1", .created_by = by});
  { task::AddSurfaceRequest r; r.dataset = ds; r.subject = "S1"; r.name = "helmet"; r.created_by = by;
    r.vertices = memory("v.npy", "float64", {V, 3}, p); r.faces = memory("f.npy", "int32", {static_cast<std::int64_t>(f.size() / 3), 3}, f); task::add_surface(r); }
  { task::AddLineRequest r; r.dataset = ds; r.subject = "S1"; r.name = "clock"; r.n = 64; r.spacing = 0.01; r.unit = "s"; r.created_by = by; task::add_line(r); }
  { std::vector<double> v(static_cast<std::size_t>(2 * V));
    for (std::size_t k = 0; k < v.size(); ++k) v[k] = 0.5 * static_cast<double>(k) - 3;
    task::AddFieldRequest r; r.dataset = ds; r.subject = "S1"; r.name = "pair"; r.manifold = "helmet"; r.value_type = "vector2"; r.created_by = by;
    r.values = memory("pair.npy", "float64", {V, 2}, v); task::add_field(r); }
  { std::vector<float> v(static_cast<std::size_t>(64 * V));
    for (std::size_t k = 0; k < v.size(); ++k) v[k] = static_cast<float>(k % 997) * 0.25f;
    task::AddFieldRequest r; r.dataset = ds; r.subject = "S1"; r.name = "recording"; r.manifold = "helmet"; r.time = "clock"; r.created_by = by;
    r.values = memory("rec.npy", "float32", {V, 64}, v); task::add_field(r); }
  return ds;
}
Json shared(const Session& s) { Json j = s.state_json(); j.erase("origin"); return j; }
Json logged(const Session& s) {
  Json l = Json::array();
  for (const auto& op : s.log()) l.push_back(Json{{"sequence", op.sequence}, {"name", op.name}, {"origin", op.origin}, {"arguments", op.arguments}, {"result", op.result}});
  return l;
}
// the values of `field` at joint cells read directly (whole, then gathered in the grid's order): what a region reply must hold
std::vector<std::uint8_t> direct(Session& s, const std::shared_ptr<cl::Field>& field, int sl, int tl, const std::vector<std::pair<std::int64_t, std::int64_t>>& cells) {
  const auto src = field->array("values");
  const auto shape = src->shape();
  const auto all = src->read();
  const auto joint = s.grid(std::get<std::shared_ptr<cl::Manifold>>(field->relation("manifold"))->id());
  const bool split = shape.size() == 2 && shape[1] == 64 && field->time_line();
  const auto line = split ? s.grid(field->time_line()->id()) : joint;
  const auto& space = joint->space();
  const auto& time = split ? line->time() : joint->time();
  const std::size_t es = src->dtype() == "float32" ? 4 : 8, row = split ? es : es * static_cast<std::size_t>(shape[1]);
  std::vector<std::uint8_t> out;
  for (const auto& [sc, tc] : cells) {
    const auto [sb, se] = space.range(sl, sc);
    const auto [tb, te] = time.range(tl, tc);
    for (auto q = tb; q < te; ++q)
      for (auto p = sb; p < se; ++p) {
        const std::int64_t v = space.order().at(p), t = time.order().at(q);
        const std::int64_t at = split ? v * shape[1] + t : v + space.elements() * t;
        out.insert(out.end(), all.begin() + at * static_cast<std::ptrdiff_t>(row), all.begin() + (at + 1) * static_cast<std::ptrdiff_t>(row));
      }
  }
  return out;
}
}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() / ("nxr_test_replica_" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root);
  std::int64_t V = 0;
  const std::string ds = make_dataset(root, V);
  const auto subject = cl::Dataset::open(ds)->subject("S1");
  const std::string helmet = subject->manifold("helmet")->id(), clock = subject->manifold("clock")->id();

  Session kernel, stage;
  Replica orders(kernel, Replica::Role::sequencer), follows(stage, Replica::Role::follower);
  auto link = std::make_unique<Loopback>();
  orders.connect(link->a);
  follows.connect(link->b);
  link->pump();

  // the kernel opens the subject: echoed, the stage opens it too
  CHECK(kernel.run("open_subject", {{"dataset", ds}, {"subject", "S1"}}).applied());
  link->pump();
  CHECK(stage.state().subjects.size() == 1);

  // a selection made by the stage: its elements travel once, under its id, before the proposal; numbered and applied by both
  Operation front = stage.propose("make_selection", {{"manifold", helmet}, {"name", "front"}});
  stage.put_array(front.arguments["id"], {5, 1, 2, 1, 9});
  CHECK(stage.apply(front).result == "proposed");
  CHECK(stage.state().selections.empty());   // applied when echoed, not before
  link->pump();
  const std::string fid = front.arguments["id"];
  CHECK(kernel.value(fid) && stage.value(fid) && kernel.value(fid)->indices == stage.value(fid)->indices && stage.value(fid)->indices.size() == 4);
  // one made by the kernel: its elements sent to the stage before the echo
  Operation back = kernel.propose("make_selection", {{"manifold", helmet}, {"name", "back"}});
  kernel.put_array(back.arguments["id"], {2, 3, 40});
  CHECK(kernel.apply(back).applied());
  link->pump();
  const std::string bid = back.arguments["id"];
  CHECK(stage.value(bid) && stage.value(bid)->indices == kernel.value(bid)->indices);
  // a combination (no array: computed by each copy), a selection made active
  const Operation both = stage.run("combine_selections", {{"how", "union"}, {"first", fid}, {"second", bid}});
  CHECK(both.result == "proposed");
  link->pump();
  CHECK(kernel.state().selections.size() == 3 && stage.state().selections == kernel.state().selections);
  stage.run("select", {{"id", fid}});
  // a refusal: numbered and logged alike, the state unchanged
  stage.run("select", {{"id", "no such selection"}});
  link->pump();
  CHECK(!kernel.log().back().applied() && kernel.log().back().result == stage.log().back().result && stage.log().back().sequence == kernel.log().back().sequence);
  // the store: written once, by the sequencer; the follower adopts it
  stage.run("store", {{"id", fid}, {"name", "front"}});
  link->pump();
  CHECK(kernel.object(fid)->stored() && stage.object(fid)->stored());
  CHECK(cl::Dataset::open(ds)->subject("S1")->selection(fid)->name() == "front");
  // one undo step a gesture (a drag of two opacity changes), undone by the kernel
  const Operation layer = stage.run("add_display_layer", {{"shows", {{"kind", "grid"}, {"manifold", helmet}, {"level", 1}}}});
  link->pump();
  const std::string lid = layer.arguments["id"];
  for (const double o : {0.8, 0.4}) {
    Operation drag = stage.propose("update_display_layer", {{"id", lid}, {"opacity", o}});
    drag.gesture = "drag-1";
    stage.apply(drag);
  }
  link->pump();
  CHECK(stage.state().display_layers.back().opacity == 0.4);
  const auto depth = kernel.undo_depth();
  kernel.run("undo");
  link->pump();
  CHECK(kernel.undo_depth() == depth - 1 && stage.state().display_layers.back().opacity == 1 && kernel.state().display_layers.back().opacity == 1);
  // the camera is local: applied by the stage only, never sent
  const auto numbered = kernel.sequence();
  CHECK(stage.run("set_camera", {{"right", {1, 0, 0}}, {"up", {0, 0, 1}}, {"view", {0, 1, 0}}}).applied());
  link->pump();
  CHECK(stage.camera() && !kernel.camera() && kernel.sequence() == numbered);
  CHECK(shared(stage) == shared(kernel) && logged(stage) == logged(kernel));

  // ── the stage drops off; the kernel goes on; the stage's proposal waits; it rejoins: hello, the operations it missed, its proposal applied once ──
  link->close();
  CHECK(!follows.connected());
  CHECK(stage.run("seek", {{"time", 0.25}}).result == "proposed");
  kernel.run("set_address", {{"manifold", helmet}, {"vertex", 3}});
  Operation late = kernel.propose("make_selection", {{"manifold", helmet}, {"name", "late"}});
  kernel.put_array(late.arguments["id"], {7, 8});
  kernel.apply(late);
  link = std::make_unique<Loopback>();
  orders.connect(link->a);
  follows.connect(link->b);
  link->pump();
  CHECK(kernel.state().clock.time == 0.25);
  CHECK(stage.value(late.arguments["id"]) && shared(stage) == shared(kernel) && logged(stage) == logged(kernel));
  // the same proposal sent twice (a resend after a lost echo) is applied once
  {
    Message twice;
    twice.structured = Json{{"kind", "propose"}, {"id", "0190a000-0000-7000-8000-000000000001"}, {"copy", stage.origin()},
                            {"operation", stage.propose("seek", {{"time", 0.5}}).to_json()}};
    link->b->send(twice);
    link->b->send(twice);
    link->pump();
    std::size_t seeks = 0;
    for (const auto& op : kernel.log()) seeks += op.name == "seek" && op.arguments.value("time", 0.0) == 0.5;
    CHECK(seeks == 1 && shared(stage) == shared(kernel));
  }

  // ── a new copy joins late: every operation it missed (the made selections' elements asked for by read), then the state checked ──
  Session third;
  Replica joins(third, Replica::Role::follower);
  Loopback link3;
  orders.connect(link3.a);
  joins.connect(link3.b);
  link3.pump();
  CHECK(shared(third) == shared(kernel) && logged(third) == logged(kernel) && third.value(bid) && third.value(bid)->indices == kernel.value(bid)->indices);
  // an operation now reaches both followers
  kernel.run("set_rate", {{"rate", 2.0}});
  link->pump();
  link3.pump();
  CHECK(stage.state().clock.rate == 2 && third.state().clock.rate == 2);

  // ── made manifolds, fields and products stored by the sequencer: their properties and arrays sent once under their id; every copy stores them alike ──
  const auto held = std::dynamic_pointer_cast<cl::Manifold>(kernel.object(helmet));
  const auto made_line = cl::Manifold::line(8, 0.5, "s", 0, "made line");
  const auto made_product = cl::product({held, made_line});
  std::vector<double> pv(static_cast<std::size_t>(8 * V));
  for (std::size_t k = 0; k < pv.size(); ++k) pv[k] = 0.125 * static_cast<double>(k);
  const auto on_product = cl::Field::made(made_product, cl::memory_source(pv, {8 * V}), "made on product");
  kernel.put_made(on_product);
  CHECK(kernel.run("store", {{"id", on_product->id()}, {"name", "made on product"}}).applied());
  const auto tetra = cl::Manifold::surface(cl::memory_source(std::vector<double>{0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1}, {4, 3}),
                                           cl::memory_source(std::vector<std::int32_t>{0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3}, {4, 3}), "made tetra");
  const auto on_tetra = cl::Field::made(tetra, cl::memory_source(std::vector<float>{1, 2, 3, 4}, {4}), "made on tetra");
  kernel.put_made(on_tetra);
  CHECK(kernel.run("store", {{"id", on_tetra->id()}}).applied());
  link->pump();
  link3.pump();
  CHECK(stage.object(on_product->id()) && stage.object(on_product->id())->stored() && stage.object(made_product->id()) && stage.object(made_product->id())->stored());
  CHECK(third.object(on_tetra->id()) && third.object(on_tetra->id())->stored());
  CHECK(shared(stage) == shared(kernel) && shared(third) == shared(kernel) && follows.diverged().empty() && joins.diverged().empty());
  if (!follows.diverged().empty()) std::printf("  diverged: %s\n", follows.diverged().c_str());

  // ── a copy that reads NO dataset (a browser): it joins late; the rows of what came into play come in the state, the arrays it grids by request ──
  Session far;
  Replica remote(far, Replica::Role::follower, false);
  Loopback link4;
  orders.connect(link4.a);
  remote.connect(link4.b);
  link4.pump();
  CHECK(far.state().subjects.size() == 1 && far.state().subjects[0].subject->remote());
  CHECK(shared(far) == shared(kernel) && logged(far) == logged(kernel) && remote.diverged().empty());
  if (!remote.diverged().empty()) std::printf("  diverged: %s\n", remote.diverged().c_str());
  if (shared(far) != shared(kernel)) std::printf("  far: %s\n  kernel: %s\n", shared(far).dump().c_str(), shared(kernel).dump().c_str());
  // a made field stored while it is joined: made from its description and arrays, adopted from the rows in the echo; its values the ones made
  std::vector<double> qv(static_cast<std::size_t>(V));
  for (std::size_t k = 0; k < qv.size(); ++k) qv[k] = 1.0 / (1.0 + static_cast<double>(k));
  const auto on_helmet = cl::Field::made(held, cl::memory_source(qv, {V}), "made on helmet");
  kernel.put_made(on_helmet);
  kernel.run("store", {{"id", on_helmet->id()}});
  kernel.run("set_address", {{"manifold", helmet}, {"vertex", 11}});
  link->pump();
  link3.pump();
  link4.pump();
  const auto far_field = std::dynamic_pointer_cast<cl::Field>(far.object(on_helmet->id()));
  CHECK(far_field && far_field->stored() && far_field->array("values")->read() == on_helmet->array("values")->read());
  CHECK(shared(far) == shared(kernel) && shared(stage) == shared(kernel) && remote.diverged().empty() && follows.diverged().empty());
  // a stored field described, not read: its values come by grid cell through the sequencer
  {
    CHECK(!far.object(subject->field("pair")->id()));   // not in play yet: nothing of it on this copy
    CHECK(kernel.run("add_display_layer", {{"shows", {{"kind", "field"}, {"object", subject->field("pair")->id()}}}}).applied());   // into play: its rows come
    link->pump();
    link3.pump();
    link4.pump();
    const auto pair_far = std::dynamic_pointer_cast<cl::Field>(far.object(subject->field("pair")->id()));
    CHECK(pair_far && pair_far->array("values")->shape() == subject->field("pair")->array("values")->shape());
    const auto j = kernel.grid(helmet);
    const int lv = j->space().levels().size() > 1 ? j->space().levels()[1] : j->space().levels()[0];
    std::vector<std::pair<std::int64_t, std::int64_t>> cs{{0, 0}, {1, 0}};
    std::optional<Message> got;
    remote.read_cells(pair_far->id(), lv, 0, cs, [&](const Message& m) { got = m; });
    link4.pump();
    CHECK(got && got->structured["kind"] == "array" && got->buffers[0] == direct(kernel, subject->field("pair"), lv, 0, cs));
  }

  // ── grid cells: a field's values at the cells of a level, read by the sequencer, the bytes of a direct read ──
  const auto pair = subject->field("pair");
  const auto joint = kernel.grid(helmet);
  const int level = joint->space().levels().size() > 1 ? joint->space().levels()[1] : joint->space().levels()[0];
  std::vector<std::pair<std::int64_t, std::int64_t>> cells;
  for (std::int64_t c = 0; c < std::min<std::int64_t>(3, joint->space().cells(level)); ++c) cells.emplace_back(c, 0);
  std::optional<Message> reply;
  follows.read_cells(pair->id(), level, 0, cells, [&](const Message& m) { reply = m; });
  link->pump();
  CHECK(reply && reply->structured["kind"] == "array" && reply->buffers.size() == 1);
  if (reply) {
    CHECK(!reply->buffers[0].empty() && reply->buffers[0] == direct(kernel, pair, level, 0, cells));
    CHECK(reply->structured["dtype"] == "float64" && reply->structured["shape"][1] == 2 && reply->structured["counts"].size() == cells.size());
  }
  // a time-resolved field [vertices x samples]: its time cells from its time line's grid
  const auto rec = subject->field("recording");
  const auto times = kernel.grid(clock)->time().levels();
  const int tlevel = times[times.size() / 2];
  std::vector<std::pair<std::int64_t, std::int64_t>> tcells{{0, 0}, {1, 1}};
  reply.reset();
  follows.read_cells(rec->id(), level, tlevel, tcells, [&](const Message& m) { reply = m; });
  link->pump();
  CHECK(reply && reply->structured["kind"] == "array");
  if (reply && reply->structured["kind"] == "array") CHECK(reply->buffers[0] == direct(kernel, rec, level, tlevel, tcells));
  else if (reply) std::printf("  refused: %s\n", reply->structured.dump().c_str());
  // a read of a stored array's region, and a refused read
  reply.reset();
  follows.read(pair->id(), "values", {2, 0}, {4, 2}, [&](const Message& m) { reply = m; });
  link->pump();
  CHECK(reply && reply->buffers.size() == 1 && reply->buffers[0] == pair->array("values")->read({2, 0}, {4, 2}));
  // THE TIME CHUNK under the playhead (Session::chunk, attributes only), read by its index through the sequencer, then served again from its resident chunks
  {
    const Json at = stage.chunk(rec->id());
    CHECK(at["axis"] == 1 && at["index"] == 0 && at["start"] == Json::array({0, 0}) && at["stop"][0] == V);
    const std::int64_t width = at["chunk_samples"], chunks = at["chunks"];
    CHECK(chunks == (64 + width - 1) / width && at["stop"][1] == std::min<std::int64_t>(64, width));
    const auto last = stage.chunk(rec->id(), "values", chunks - 1);
    CHECK(last["stop"][1] == 64 && last["start"][1] == (chunks - 1) * width);
    bool refused = false;
    try { stage.chunk(rec->id(), "values", chunks); } catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused);
    for (const bool again : {false, true}) {
      reply.reset();
      follows.read_chunk(rec->id(), "values", chunks - 1, [&](const Message& m) { reply = m; });
      link->pump();
      CHECK(reply && reply->structured["kind"] == "array" && reply->structured["resident"] == again && reply->structured["start"] == last["start"]);
      if (reply && reply->structured["kind"] == "array")
        CHECK(reply->buffers[0] == rec->array("values")->read(last["start"].get<std::vector<std::int64_t>>(), last["stop"].get<std::vector<std::int64_t>>()));
    }
    orders.set_resident_chunks(0);   // none kept: read from the store again
    reply.reset();
    follows.read_chunk(rec->id(), "values", chunks - 1, [&](const Message& m) { reply = m; });
    link->pump();
    CHECK(reply && reply->structured["resident"] == false);
    orders.set_resident_chunks(4);
    CHECK(kernel.run("seek", {{"time", 5.0}}).applied());   // past the line's 0.64 s: no chunk
    link->pump();
    CHECK(stage.chunk(rec->id())["index"].is_null());
    CHECK(kernel.run("seek", {{"time", 0.0}}).applied());
    link->pump();
  }
  reply.reset();
  follows.read_cells("no such field", level, 0, cells, [&](const Message& m) { reply = m; });
  link->pump();
  CHECK(reply && reply->structured["kind"] == "refused");

  // ── a FOLLOWER's made objects (the Stage's own surface, a layer's field on it): proposed with their properties and arrays, sent once under their id; the
  // sequencer adopts them under the proposer's id, the echo applies everywhere; the sequencer then stores the follower's manifold ──
  {
    const auto page_surface = cl::Manifold::surface(cl::memory_source(std::vector<double>{0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 2}, {4, 3}),
                                                    cl::memory_source(std::vector<std::int32_t>{0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3}, {4, 3}), "page surface");
    const auto page_field = cl::Field::made(page_surface, cl::memory_source(std::vector<float>{4, 3, 2, 1}, {4}), "page layer");
    stage.put_made(page_surface);
    stage.put_made(page_field);
    const Operation shown = stage.run("add_display_layer", {{"shows", {{"kind", "field"}, {"object", page_field->id()}}}});
    CHECK(shown.result == "proposed" && shown.arrays == std::vector<std::string>({page_surface->id(), page_field->id()}));
    link->pump(); link3.pump(); link4.pump(); link->pump();
    const auto at_kernel = std::dynamic_pointer_cast<cl::Field>(kernel.object(page_field->id()));
    CHECK(at_kernel && at_kernel != page_field && !at_kernel->stored() && at_kernel->array("values")->read() == page_field->array("values")->read());
    CHECK(kernel.log().back().name == "add_display_layer" && kernel.log().back().applied());
    for (Session* copy : {&third, &far}) {   // the other copies: made from what the sequencer relayed, under the same ids
      const auto f = std::dynamic_pointer_cast<cl::Field>(copy->object(page_field->id()));
      CHECK(f && f->array("values")->read() == page_field->array("values")->read() && copy->object(page_surface->id()));
    }
    CHECK(stage.object(page_field->id()) == page_field);   // the proposer keeps its own
    // the follower's surface is in play on the sequencer: an address on it, proposed by the follower
    CHECK(stage.run("set_address", {{"manifold", page_surface->id()}, {"vertex", 2}}).result == "proposed");
    link->pump(); link3.pump(); link4.pump();
    CHECK(kernel.log().back().applied() && kernel.state().address && kernel.state().address->manifold == page_surface->id());
    // the sequencer stores it (into the open subject): written once under the follower's id, adopted by every copy
    CHECK(kernel.run("store", {{"id", page_surface->id()}, {"name", "page surface"}}).applied());
    link->pump(); link3.pump(); link4.pump();
    const auto written = cl::Dataset::open(ds)->subject("S1")->manifold(page_surface->id());
    CHECK(written && written->name() == "page_surface" && written->array("positions")->read() == page_surface->array("positions")->read());
    CHECK(stage.object(page_surface->id())->stored() && third.object(page_surface->id())->stored() && far.object(page_surface->id())->stored());
    CHECK(shared(stage) == shared(kernel) && shared(third) == shared(kernel) && shared(far) == shared(kernel));
    CHECK(follows.diverged().empty() && joins.diverged().empty() && remote.diverged().empty() && orders.refusals().empty() && follows.refusals().empty());
    if (!follows.diverged().empty()) std::printf("  diverged: %s\n", follows.diverged().c_str());
    if (!remote.diverged().empty()) std::printf("  far diverged: %s\n", remote.diverged().c_str());
    if (!joins.diverged().empty()) std::printf("  third diverged: %s\n", joins.diverged().c_str());
  }

  // ── the SEQUENCER's made objects named by its own operation (a display layer over a surface it made): sent with their properties and arrays, once under
  // their id, before the echo; every copy applies the layer over the same object ──
  {
    const auto made_surface = cl::Manifold::surface(cl::memory_source(std::vector<double>{0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0, 3}, {4, 3}),
                                                    cl::memory_source(std::vector<std::int32_t>{0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3}, {4, 3}), "kernel surface");
    kernel.put_made(made_surface);
    const Operation shown = kernel.run("add_display_layer", {{"shows", {{"kind", "surface"}, {"manifold", made_surface->id()}}}});
    CHECK(shown.applied() && shown.arrays == std::vector<std::string>({made_surface->id()}));
    link->pump(); link3.pump(); link4.pump();
    for (Session* copy : {&stage, &third, &far}) {
      const auto m = std::dynamic_pointer_cast<cl::Manifold>(copy->object(made_surface->id()));
      CHECK(m && !m->stored() && m->array("positions")->read() == made_surface->array("positions")->read());
      CHECK(copy->log().back().name == "add_display_layer" && copy->log().back().applied());
    }
    CHECK(shared(stage) == shared(kernel) && shared(third) == shared(kernel) && shared(far) == shared(kernel));
  }

  // ── the sequencer reads what a copy made and holds (a result an executor computed there): asked of the copies that joined, answered by the holder ──
  const auto result_line = cl::Manifold::line(6, 1.0, "", 0, "result cells");
  const auto result = cl::Field::made(result_line, cl::memory_source(std::vector<float>{1.5f, -2, 3, 0.25f, 7, -1}, {6}), "a result");
  stage.put_made(result);
  reply.reset();
  orders.read(result->id(), "values", {1}, {4}, [&](const Message& m) { reply = m; });
  link3.pump(); link4.pump(); link->pump();   // the copies that do not hold it refuse first; the holder's array answers
  CHECK(reply && reply->structured["kind"] == "array" && reply->structured["dtype"] == "float32" && reply->buffers.size() == 1);
  if (reply && !reply->buffers.empty()) CHECK(reply->buffers[0] == result->array("values")->read({1}, {4}));
  reply.reset();
  orders.read("held by no copy", "values", {}, {}, [&](const Message& m) { reply = m; });   // every copy refuses: the last refusal answers
  link->pump(); link3.pump();
  CHECK(!reply);
  link4.pump();
  CHECK(reply && reply->structured["kind"] == "refused");
  CHECK(orders.refusals().empty() && follows.refusals().empty());

  CHECK(follows.diverged().empty() && joins.diverged().empty());
  if (!follows.diverged().empty()) std::printf("  diverged: %s\n", follows.diverged().c_str());
  // ── a surface shown on a copy that reads no dataset: it comes into play by its rows, NOTHING fetched; the page reads its positions once and HOLDS them on
  //    a device (the GPU source): read back by region from there, counted in the device memory plan ──
  {
    Session k2, page;
    Replica seq(k2, Replica::Role::sequencer), fol(page, Replica::Role::follower, false);
    Loopback l;
    seq.connect(l.a);
    fol.connect(l.b);
    l.pump();
    CHECK(k2.run("open_subject", {{"dataset", ds}, {"subject", "S1"}}).applied());
    CHECK(k2.run("add_display_layer", {{"shows", {{"kind", "surface"}, {"manifold", helmet}}}}).applied());
    std::size_t delivered = l.pump();
    const auto m = std::dynamic_pointer_cast<cl::Manifold>(page.object(helmet));
    CHECK(m && m->property("kind") == "surface" && m->property("n_vertices") == V);   // from its row
    CHECK(m && !m->array("positions")->in_memory() && !m->array("faces")->in_memory());   // nothing fetched
    CHECK(delivered == 2);   // the echoes of the two operations, no read and no array
    CHECK(m && m->properties().is_object());   // every property answered from the rows (a manifold's names as described)
    const auto stored = subject->manifold("helmet")->array("positions");
    std::optional<Message> got;
    fol.read(helmet, "positions", {}, {}, [&](const Message& r) { got = r; });   // the drawer's one read
    l.pump();
    CHECK(got && got->structured["kind"] == "array" && got->buffers[0] == stored->read());
    auto bytes = std::make_shared<std::vector<std::uint8_t>>(got ? got->buffers[0] : std::vector<std::uint8_t>());
    int readbacks = 0;
    cl::DeviceBuffer buffer{bytes, "webgpu", "test", "C", [&, bytes](const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) {
                              ++readbacks;
                              const std::size_t row = 3 * sizeof(double);
                              return std::vector<std::uint8_t>(bytes->begin() + start[0] * row, bytes->begin() + stop[0] * row);
                            }};
    bool refused = false;
    try { fol.hold(helmet, "positions", cl::device_source(buffer, "float32", stored->shape())); } catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused);   // not the dtype described
    page.set_device_budget("webgpu", 8);
    refused = false;
    try { fol.hold(helmet, "positions", cl::device_source(buffer, "float64", stored->shape())); } catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused);   // over the device's budget
    page.set_device_budget("webgpu", std::nullopt);
    fol.hold(helmet, "positions", cl::device_source(buffer, "float64", stored->shape()));
    const auto held = m->array("positions");
    CHECK(held->device() == "webgpu" && !held->in_memory());
    CHECK(held->read({1, 0}, {3, 3}) == stored->read({1, 0}, {3, 3}) && readbacks == 1);
    CHECK(page.device_plan()["webgpu"]["objects"][helmet] == stored->bytes());
    CHECK(fol.refusals().empty() && fol.diverged().empty());
  }

  fs::remove_all(root);
  std::printf(failures ? "test_replica: %d FAILED\n" : "test_replica: ok\n", failures);
  return failures ? 1 : 0;
}
