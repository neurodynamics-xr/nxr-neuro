// AN OPERATOR OF A DECLARED FORM, STORED (nxr/session/session.h `store`; io's object store, `keep object`) and the C++ engine's record
// (nxr/session/describe.h `execute`). Synthetic only:
//   1. a convolution (weights and bias), a channel map and a neighbour sum (an int32 table) made as functions and run; then stored by the session
//      under their ids: each adopted (stored, its arrays now the store's), and read back from a fresh open by name with its form, its numbers and
//      its arrays by role; the same composition over the read-back operators gives the same values
//   2. the engine's record: one entry a planned step with its form, the total seconds, and the peak bytes it held (values in the inputs' precision); a chain whose intermediates are read
//      once holds at most two of them at a time (each freed after its last reader), not all of them
#include <unistd.h>

#include <algorithm>
#include <set>
#include <cmath>
#include <cstring>
#include <filesystem>

#include "check.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/task/commands.h"
#include "nxr/session/describe.h"
#include "nxr/io/classes/object_properties.h"
#include "nxr/io/object_store.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
namespace ss = nxr::session;
namespace fs = std::filesystem;
using nxr::io::Json;

namespace {
std::shared_ptr<const cl::ArraySource> floats(std::size_t n, double scale, std::vector<std::int64_t> shape) {
  std::vector<float> v(n);
  for (std::size_t k = 0; k < n; ++k) v[k] = static_cast<float>(scale * std::sin(0.37 * static_cast<double>(k) + 0.1));
  return cl::memory_source(std::move(v), std::move(shape));
}
std::vector<float> values_of(const std::shared_ptr<cl::Instance>& made) {
  const auto f = std::dynamic_pointer_cast<cl::Field>(made);
  const auto bytes = f->array("values")->read();
  std::vector<float> out(bytes.size() / sizeof(float));
  std::memcpy(out.data(), bytes.data(), bytes.size());
  return out;
}
std::vector<std::uint8_t> bytes_of(const std::shared_ptr<const cl::ArraySource>& a) { return a->read(); }
}  // namespace

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_stored_function_operator_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const std::string ds = (root / "scratch").string();
  nxr::io::task::create_dataset({.dataset = ds, .created_by = "test_stored_function_operator"});
  nxr::io::task::create_subject({.dataset = ds, .name = "S1", .created_by = "test_stored_function_operator"});

  // 1. made: a volume and its convolution's output volume, points with a neighbour table
  const auto volume = cl::Manifold::volume({4, 5, 6}, {2, 0, 0, -3, 0, 2, 0, 1, 0, 0, 2, 5, 0, 0, 0, 1}, {"i", "j", "k"}, "lattice");
  const auto out_volume = ss::convolution_grid(volume, 3, 1, 1, false, "lattice convolved");
  const auto convolution = cl::Operator::function("convolution", volume, out_volume, Json{{"kernel", 3}, {"pad", 1}, {"relu", true}},
                                                  {{"weights", floats(2 * 1 * 27, 0.3, {2, 1, 3, 3, 3})}, {"bias", floats(2, 0.1, {2})}}, "convolution");
  const auto mix = cl::Operator::function("channel_map", out_volume, out_volume, Json::object(),
                                          {{"weights", floats(3 * 2, 0.5, {3, 2})}, {"bias", floats(3, 0.2, {3})}}, "channel map");
  std::vector<double> positions(3 * 5);
  for (std::size_t k = 0; k < positions.size(); ++k) positions[k] = static_cast<double>(k);
  const auto points = cl::Manifold::points(cl::memory_source(positions, {5, 3}), "points", Json{{"name", "scs"}, {"unit", "m"}});
  const auto neighbours = cl::Operator::function("neighbour_sum", points, points, Json::object(),
                                                 {{"table", cl::memory_source(std::vector<std::int32_t>{1, -1, 0, 2, 1, 3, 2, 4, 3, -1}, {5, 2})}}, "neighbours");
  const auto image = cl::Field::made(volume, floats(4 * 5 * 6, 1.0, {120}), "image", "scalar", "1");
  const auto on_points = cl::Field::made(points, floats(5 * 2, 1.0, {5, 2}), "on points", "vector2", "1");

  const auto run = [&](const std::shared_ptr<cl::Operator>& c, const std::shared_ptr<cl::Operator>& m, const std::shared_ptr<cl::Operator>& n,
                       const std::shared_ptr<cl::Field>& x, const std::shared_ptr<cl::Field>& p, Json* record = nullptr) {
    ss::Composition comp;
    comp.fields = {x, p};
    comp.steps = {{c, {{"x", x->id()}}, "convolved", ""}, {m, {{"x", "convolved"}}, "mixed", ""}, {n, {{"x", p->id()}}, "summed", ""}};
    comp.held = {"mixed", "summed"};
    return ss::execute(comp, record);
  };
  const auto made_run = run(convolution, mix, neighbours, image, on_points);
  const auto mixed = values_of(made_run.at("mixed")), summed = values_of(made_run.at("summed"));
  CHECK(mixed.size() == 4 * 5 * 6 * 3 && summed.size() == 10);

  ss::Session session;
  CHECK(session.run("open_subject", {{"dataset", ds}, {"subject", "S1"}}).applied());
  for (const auto& op : {convolution, mix, neighbours}) {
    session.put_made(op);
    const auto stored = session.run("store", {{"id", op->id()}, {"name", op->name()}});
    CHECK(stored.applied());
    if (!stored.applied()) std::printf("  %s\n", stored.result.c_str());
    CHECK(op->stored());
  }
  CHECK(!convolution->array("weights")->in_memory() && bytes_of(convolution->array("weights")) == bytes_of(floats(54, 0.3, {2, 1, 3, 3, 3})));
  CHECK(convolution->form() == "convolution" && convolution->property("library") == "L-F02");

  {   // the volumes the convolution reads and writes, as the package's own store holds them (what another process reads, with no memory store): volumes,
      // kept with their placement (a store's manifold of rank 3 with no placement reads as a tetrahedral mesh)
    const auto store = nxr::io::ObjectStore::open(fs::path(ds) / "S1.nxr.zarr" / "store.sqlite", true);
    for (const auto& v : {volume, out_volume}) {
      const Json kind = nxr::io::classes::properties_of(store.database(), v->id()).value("kind", Json());
      if (kind != "volume") std::printf("  %s kept as %s\n", v->name().c_str(), kind.dump().c_str());
      CHECK(kind == "volume");
    }
  }
  // read back from a fresh open, by name: the form, the numbers and the arrays by role
  auto again = cl::Dataset::open(ds)->subject("S1");
  const auto conv_back = again->operator_("convolution");
  const auto mix_back = again->operator_("channel map");
  const auto neighbours_back = again->operator_("neighbours");
  CHECK(conv_back->id() == convolution->id() && conv_back->form() == "convolution" && mix_back->form() == "channel_map" && neighbours_back->form() == "neighbour_sum");
  {   // the subject's listing holds the operators only the object store holds, each once
    std::set<std::string> listed;
    std::size_t entries = 0;
    for (const auto& o : again->operators()) listed.insert(o->id()), ++entries;
    CHECK(listed.count(convolution->id()) && listed.count(mix->id()) && listed.count(neighbours->id()) && entries == listed.size());
  }
  CHECK(conv_back->row().value("params_json", Json()) == (Json{{"kernel", 3}, {"pad", 1}, {"relu", true}}));
  {
    auto roles = conv_back->array_names();
    std::sort(roles.begin(), roles.end());
    CHECK(roles == (std::vector<std::string>{"bias", "weights"}));
  }
  CHECK(bytes_of(conv_back->array("weights")) == bytes_of(floats(54, 0.3, {2, 1, 3, 3, 3})) && bytes_of(conv_back->array("bias")) == bytes_of(floats(2, 0.1, {2})));
  CHECK(neighbours_back->array("table")->dtype() == "int32" && neighbours_back->array("table")->shape() == (std::vector<std::int64_t>{5, 2}));
  const auto volume_back = again->manifold(volume->id()), points_back = again->manifold(points->id());
  const auto image_back = cl::Field::made(volume_back, floats(4 * 5 * 6, 1.0, {120}), "image", "scalar", "1");
  const auto on_points_back = cl::Field::made(points_back, floats(5 * 2, 1.0, {5, 2}), "on points", "vector2", "1");
  Json record;
  const auto stored_run = run(conv_back, mix_back, neighbours_back, image_back, on_points_back, &record);
  CHECK(values_of(stored_run.at("mixed")) == mixed && values_of(stored_run.at("summed")) == summed);

  // 2. the record: one entry a step, in order, with its form; the peak bytes held
  CHECK(record["steps"].size() == 3 && record["steps"][0]["form"] == "convolution" && record["steps"][1]["form"] == "channel_map" && record["seconds"].get<double>() >= 0);
  CHECK(record["peak_bytes"].get<std::int64_t>() > 0 && record["value_bytes"] == 4);   // precision follows the input: float32 fields, float32 values
  {   // a chain of eight additions of one field: each intermediate is read once and freed after its reader, so at most the input, one intermediate and the
      // step's output (with the array) are held at once, never all eight
    const auto line = cl::Manifold::line(100000, 1.0, "s", 0.0, "line");
    const auto x = cl::Field::made(line, floats(100000, 1.0, {100000}), "x", "scalar", "1");
    ss::Composition chain;
    chain.fields = {x};
    std::string previous = x->id();
    for (int k = 0; k < 8; ++k) {
      const auto plus = cl::Operator::function("add", line, line, Json{{"c", 1.0}}, {}, "plus one");
      const std::string out = "step " + std::to_string(k);
      chain.steps.push_back({plus, {{"x", previous}}, out, ""});
      previous = out;
    }
    chain.held = {previous};
    Json measured;
    const auto out = ss::execute(chain, &measured);
    const auto last = values_of(out.at(previous));
    const auto first = bytes_of(x->array("values"));
    float x0;
    std::memcpy(&x0, first.data(), sizeof x0);
    CHECK(std::abs(last[0] - (x0 + 8.0f)) < 1e-5f);
    // a float32 input: the description states float32 for the made field, and it is held so
    CHECK(std::dynamic_pointer_cast<cl::Field>(out.at(previous))->array("values")->dtype() == "float32");
    for (const auto& f : ss::describe(chain).document.at("fields")) CHECK(f.at("data_type") == "float32");
    CHECK(measured["peak_bytes"].get<std::int64_t>() <= 100000 * 4);   // the eight additions fused into one step, in place over the input: one field
    CHECK(measured["steps"].size() == 1 && measured["steps"][0]["epilogue"].size() == 7);
    // a float64 input: the values are held in double
    const auto x64 = cl::Field::made(line, cl::memory_source(std::vector<double>(100000, 0.25), {100000}), "x64", "scalar", "1");
    ss::Composition doubled;
    doubled.fields = {x64};
    doubled.steps.push_back({cl::Operator::function("add", line, line, Json{{"c", 1.0}}, {}, "plus one"), {{"x", x64->id()}}, "y64", ""});
    doubled.held = {"y64"};
    Json measured64;
    const auto out64 = ss::execute(doubled, &measured64);
    CHECK(measured64["value_bytes"] == 8);
    // PRECISION FOLLOWS THE INPUT (#461): the description states float64 for the made field and the held field keeps the double values exactly (1 + 1e-12 is
    // not a float32 number); before, every held field was rounded to float32
    const auto y64 = std::dynamic_pointer_cast<cl::Field>(out64.at("y64"));
    CHECK(y64->array("values")->dtype() == "float64");
    for (const auto& f : ss::describe(doubled).document.at("fields")) CHECK(f.at("data_type") == "float64");
    const auto x_fine = cl::Field::made(line, cl::memory_source(std::vector<double>(100000, 1e-12), {100000}), "x fine", "scalar", "1");
    ss::Composition fine;
    fine.fields = {x_fine};
    fine.steps.push_back({cl::Operator::function("add", line, line, Json{{"c", 1.0}}, {}, "plus one"), {{"x", x_fine->id()}}, "y fine", ""});
    fine.held = {"y fine"};
    const auto held_fine = std::dynamic_pointer_cast<cl::Field>(ss::execute(fine).at("y fine"));
    const auto fine_bytes = held_fine->array("values")->read();
    std::vector<double> fine_values(fine_bytes.size() / sizeof(double));
    std::memcpy(fine_values.data(), fine_bytes.data(), fine_bytes.size());
    CHECK(held_fine->array("values")->dtype() == "float64" && fine_values.size() == 100000 && fine_values[0] == 1.0 + 1e-12 && fine_values[99999] == 1.0 + 1e-12);
  }
  return nxrtest::finish("test_stored_function_operator");
}
