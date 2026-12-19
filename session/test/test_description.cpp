// THE ONE OPERATOR CLASS and THE ONE DESCRIPTION (nxr/io/classes/classes.h Operator::function; nxr/session/describe.h; nxr/session/session.h `run`).
// Synthetic only:
//   1. an Operator of a declared form carries its declaration's attributes (a rectifier: maximum, L-P02, not linear); a form no operation declares and a
//      manifold whose kind does not fit are refused;
//   2. two dense Operators compose into one (their product); a nonlinear one does not compose; describe composes consecutive dense steps first and
//      records it;
//   3. a network of declared forms (a convolution with a residual add, a rectifier, a sample at points, a neighbour sum) is checked on attributes, and a
//      wrong shape is refused naming the operator;
//   4. a stored dense Operator and the same one made describe identically except `stored`;
//   5. the document's keys are the schema's ($defs.description);
//   6. `run`: recorded without running where there is no engine (it is run by the copy that holds the buffers), admitted on its bytes, its held outputs put back as made objects.
#include <unistd.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include "check.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/task/commands.h"
#include "nxr/session/describe.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
namespace ss = nxr::session;
namespace fs = std::filesystem;
using nxr::io::Json;

namespace {
template <class F>
std::string refusal(F f) {
  try { f(); } catch (const std::exception& e) { return e.what(); }
  return "";
}
bool says(const std::string& message, const std::string& part) {
  const bool ok = message.find(part) != std::string::npos;
  if (!ok) std::printf("  expected '%s' in: %s\n", part.c_str(), message.c_str());
  return ok;
}
std::shared_ptr<const cl::ArraySource> floats(std::vector<std::int64_t> shape, float value = 0.0f) {
  std::int64_t n = 1;
  for (auto d : shape) n *= d;
  return cl::memory_source(std::vector<float>(static_cast<std::size_t>(n), value), shape);
}
}  // namespace

int main() {
  const auto points = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, -1}, {4, 3}), "points", Json{{"name", "scs"}, {"unit", "m"}});

  // 1. a declared form, made with its declaration's attributes; refusals
  const auto relu = cl::Operator::function("maximum", points, points, {{"c", 0.0}}, {}, "relu");
  CHECK(relu->form() == "maximum" && relu->property("library") == "L-P02" && relu->property("linear") == false && !relu->stored());
  CHECK(relu->row().value("from_manifold_id", std::string()) == points->id());
  CHECK(says(refusal([&] { cl::Operator::function("softmax", points, points); }), "softmax"));
  const auto line = cl::Manifold::line(8, 1.0, "s", 0.0, "clock");
  CHECK(says(refusal([&] { cl::Operator::function("sample_at_points", line, points); }), "sample_at_points"));

  // 2. composition: two dense Operators over channels as one; a nonlinear one refused
  const auto first = cl::Operator::function("dense", points, points, {{"over", "channels"}}, {{"values", cl::memory_source(std::vector<double>{1, 0, 0, 0, 1, 0}, {2, 3})}}, "pick");
  const auto second = cl::Operator::function("dense", points, points, {{"over", "channels"}}, {{"values", cl::memory_source(std::vector<double>{2, 3}, {1, 2})}}, "weigh");
  CHECK(first->property("library") == "L-O01" && first->property("linear") == true);
  const auto both = ss::compose(second, first, "both");
  CHECK(both->form() == "dense" && both->array("values")->shape() == std::vector<std::int64_t>({1, 3}));
  {
    const auto bytes = both->array("values")->read();
    std::vector<double> v(3);
    std::memcpy(v.data(), bytes.data(), 24);
    CHECK(v[0] == 2 && v[1] == 3 && v[2] == 0);
  }
  CHECK(says(refusal([&] { ss::compose(relu, first); }), "not linear"));
  const auto x = cl::Field::made(points, floats({4, 3}), "x");
  {
    const ss::Composition c{{x}, {{first, {{"x", x->id()}}, "y", ""}, {second, {{"x", "y"}}, "z", ""}}, {"z"}};
    const Json d = ss::describe(c).document;
    CHECK(d["kind"] == "description" && d["version"] == 1 && d["operators"].size() == 1 && d["composed"].size() == 1);
    CHECK(d["composed"][0]["of"] == Json::array({first->id(), second->id()}) && d["operators"][0]["output"] == "z");
    // a held intermediate is not composed away
    const ss::Composition keep{{x}, {{first, {{"x", x->id()}}, "y", ""}, {second, {{"x", "y"}}, "z", ""}}, {"y", "z"}};
    CHECK(ss::describe(keep).document["operators"].size() == 2);
  }

  // 3. a network of declared forms, checked on attributes
  const auto grid = cl::Manifold::volume({4, 4, 4}, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, {"i", "j", "k"}, "grid");
  const auto image = cl::Field::made(grid, floats({64, 2}), "image");
  const auto conv = cl::Operator::function("convolution", grid, grid, {{"kernel", 3}, {"pad", 1}}, {{"weights", floats({2, 2, 3, 3, 3})}}, "conv");
  const auto residual = cl::Operator::function("add", grid, grid, {}, {}, "residual");
  const auto rectify = cl::Operator::function("maximum", grid, grid, {{"c", 0.0}}, {}, "rectify");
  const auto where = cl::Field::made(points, cl::memory_source(std::vector<float>{1, 1, 1, 2, 2, 2, 3, 3, 3, 1, 2, 3}, {4, 3}), "where");
  const auto sample = cl::Operator::function("sample_at_points", grid, points, {{"coordinates", "voxel"}, {"outside", "clamp"}}, {}, "sample");
  std::vector<std::int32_t> table{1, 2, 0, 3, 3, 1, 2, 0};
  const auto neighbours = cl::Operator::function("neighbour_sum", points, points, {}, {{"table", cl::memory_source(table, {4, 2})}}, "neighbours");
  CHECK(conv->property("library") == "L-F02" && sample->property("library") == "L-M25" && neighbours->property("library") == "L-E12");
  const ss::Composition network{{image, where},
                                {{conv, {{"x", image->id()}}, "c1", ""},
                                 {residual, {{"x", "c1"}, {"y", image->id()}}, "r1", ""},
                                 {rectify, {{"x", "r1"}}, "a1", ""},
                                 {sample, {{"x", "a1"}, {"points", where->id()}}, "s1", ""},
                                 {neighbours, {{"x", "s1"}}, "n1", ""}},
                                {"n1"}};
  const Json fields = ss::check_fits(network);
  CHECK(fields.size() == 7 && fields.back()["channels"] == 2 && fields.back()["manifold"]["id"] == points->id());
  const Json described = ss::describe(network).document;
  CHECK(described["operators"].size() == 5 && described["arrays"].size() == 2 && described["held"] == Json::array({"n1"}));
  {
    const auto wide = cl::Operator::function("convolution", grid, grid, {{"kernel", 3}, {"pad", 1}}, {{"weights", floats({2, 3, 3, 3, 3})}}, "wide");
    const ss::Composition wrong{{image}, {{wide, {{"x", image->id()}}, "c1", ""}}, {"c1"}};
    CHECK(says(refusal([&] { ss::check_fits(wrong); }), "operator '" + wide->id() + "' (convolution, L-F02): weights [2, 3, 3, 3, 3]"));
    const ss::Composition off{{x}, {{conv, {{"x", x->id()}}, "c1", ""}}, {"c1"}};
    CHECK(says(refusal([&] { ss::check_fits(off); }), "not on its from manifold"));
  }

  // 4. a stored dense Operator and the same one made describe identically except `stored`
  {
    const char* tmp = std::getenv("TMPDIR");
    const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_description_" + std::to_string(::getpid()));
    fs::remove_all(root);
    struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
    const std::string ds = (root / "scratch").string();
    nxr::io::task::create_dataset({.dataset = ds, .created_by = "test_description"});
    nxr::io::task::create_subject({.dataset = ds, .name = "S1", .created_by = "test_description"});
    const auto sensors = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 1, 0, 1, 0}, {2, 3}), "sensors", Json{{"name", "scs"}, {"unit", "m"}});
    const auto lead = cl::Operator::made(points, sensors, cl::memory_source(std::vector<double>{1, 2, 3, 4, 5, 6, 7, 8}, {2, 4}), "lead");
    CHECK(lead->form() == "dense" && lead->property("library") == "L-O01");
    const auto source = cl::Field::made(points, floats({4}), "source");
    const ss::Composition c{{source}, {{lead, {{"x", source->id()}}, "y", ""}}, {"y"}};
    Json made = ss::describe(c).document;
    ss::Session session;
    CHECK(session.run("open_subject", {{"dataset", ds}, {"subject", "S1"}}).applied());
    session.put_made(lead);
    const auto stored = session.run("store", {{"id", lead->id()}});
    CHECK(stored.applied());
    if (!stored.applied()) std::printf("  %s\n", stored.result.c_str());
    const auto again = cl::Dataset::open(ds)->subject("S1")->operator_(lead->id());
    CHECK(again && again->stored() && again->form() == "dense");
    Json read = ss::describe(ss::Composition{{source}, {{again, {{"x", source->id()}}, "y", ""}}, {"y"}}).document;
    CHECK(made["operators"][0]["stored"] == false && read["operators"][0]["stored"] == true);
    made["operators"][0].erase("stored");
    read["operators"][0].erase("stored");
    CHECK(made == read);
    if (made != read) std::printf("  made: %s\n  read: %s\n", made.dump().c_str(), read.dump().c_str());
  }

  // 5. the schema's keys
  {
    std::ifstream in(NXR_TYPES_SCHEMA_FILE);
    const Json defs = Json::parse(in)["$defs"];
    CHECK(defs.contains("description") && !defs.contains("compute_graph") && !defs.contains("linear_description"));
    if (defs.contains("description")) {
      const Json& d = defs["description"];
      for (const auto& k : d["required"]) CHECK(described.contains(k.get<std::string>()));
      for (auto it = described.begin(); it != described.end(); ++it) CHECK(d["properties"].contains(it.key()));
      for (const auto& n : described["operators"])
        for (auto it = n.begin(); it != n.end(); ++it) CHECK(d["properties"]["operators"]["items"]["properties"].contains(it.key()));
    }
  }

  // 6. run: by the copy that holds the buffers, admitted on its bytes, its held outputs put back
  {
    ss::Session session;
    const ss::Composition c{{x}, {{relu, {{"x", x->id()}}, "y", ""}}, {"y"}};
    const Json d = ss::describe(c).document;
    const auto none = session.run("run", {{"description", d}, {"device", "webgpu"}});
    CHECK(none.applied() && says(none.note, "holds its buffers") && session.object("y") == nullptr);   // recorded; run by the copy with the engine
    session.set_engine("webgpu", [&](const Json& doc) {
      const auto y = cl::Field::made(points, floats({4, 3}, 1.0f), "y", "scalar", "", doc["held"][0].get<std::string>());
      return std::vector<std::shared_ptr<cl::Field>>{y};
    });
    session.set_device_budget("webgpu", 8);
    CHECK(!session.run("run", {{"description", d}, {"device", "webgpu"}}).applied());   // over budget: refused before the engine runs
    session.set_device_budget("webgpu", 1 << 20);
    const auto ran = session.run("run", {{"description", d}, {"device", "webgpu"}});
    CHECK(ran.applied());
    if (!ran.applied()) std::printf("  %s\n", ran.result.c_str());
    CHECK(session.object("y") != nullptr);
  }
  return nxrtest::finish("test_description");
}
