// A STORED COMPOSITION READ BY THE CORE (nxr/session/stored_composition.h): a definition kept as a field of a model package is read, made into a composition
// with the run's bindings, and run by name, with the placement arithmetic of a registration (the 4 x 4 products) in the core. Synthetic only.
//   definition   a rectifier whose floor is a binding, over a stored field; read_definition returns what was stored
//   bindings     registered_bindings for a known registration: the moving volume's voxels to the patch's, and the placement's weights and bias, against hand arithmetic
//   run          run_stored_composition (and the session operation `run_stored_composition`, whose held outputs are made under derived ids) gives the rectified values
//   refusals     a run without its binding, a transition of the wrong size, a composition that is not stored
#include <unistd.h>

#include <cmath>
#include <filesystem>

#include "check.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/task/commands.h"
#include "nxr/session/session.h"
#include "nxr/session/stored_composition.h"

namespace cl = nxr::io::classes;
namespace ss = nxr::session;
namespace fs = std::filesystem;
using nxr::io::Json;

static bool near(double a, double b) { return std::fabs(a - b) < 1e-5; }

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_stored_composition_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const std::string work = (root / "work").string();
  nxr::io::task::create_dataset({.dataset = work, .created_by = "test_stored_composition"});
  nxr::io::task::create_subject({.dataset = work, .name = "tiny", .kind = "model", .created_by = "test_stored_composition"});

  ss::Session session;
  CHECK(session.run("open_subject", {{"dataset", work}, {"subject", "tiny"}}).applied());
  const auto store = [&](const std::shared_ptr<cl::Instance>& made, const std::string& name) {
    session.put_made(made);
    const auto r = session.run("store", {{"id", made->id()}, {"name", name}});
    CHECK(r.applied());
    if (!r.applied()) std::printf("  store %s: %s\n", name.c_str(), r.result.c_str());
  };
  auto points = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0}, {4, 3}), "pts", Json{{"name", "scs"}, {"unit", "m"}});
  store(points, "pts");
  store(cl::Field::made(points, cl::memory_source(std::vector<float>{-1, 2, -3, 4}, {4}), "x", "scalar", ""), "x");
  auto patch = cl::Manifold::volume({2, 2, 2}, {1, 0, 0, 5, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, {"i", "j", "k"}, "patch");
  store(patch, "patch");

  const Json definition = Json::parse(R"({"kind":"composition","version":1,"inputs":[],
    "operators":{"relu":{"form":"maximum","name":"relu","from":{"stored":"pts"},"to":{"stored":"pts"},"params":{"c":{"$bind":"floor"}},"arrays":{}}},
    "steps":[{"operator":"relu","inputs":{"x":"field:x"},"output":"y"}],"held":["y"],
    "constants":{"patch":"patch","normalised_to_voxel":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}})");
  const std::string text = definition.dump();
  std::vector<std::int32_t> codes(text.begin(), text.end());
  auto where = cl::Manifold::volume({static_cast<std::int64_t>(codes.size()), 1, 1}, {}, {"i", "j", "k"}, "composition text");
  store(where, "composition text");
  store(cl::Field::made(where, cl::memory_source(codes, {static_cast<std::int64_t>(codes.size())}), "composition", "integer", ""), "composition");

  const auto package = session.subject("tiny");
  CHECK(ss::read_definition(package, "composition") == definition);
  {   // a composition that is not stored is refused
    bool refused = false;
    try { ss::read_definition(package, "nothing"); } catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused);
  }

  // the moving volume's voxels are 2, 3, 4 mm; the registration translates by (1, 2, 3) mm: the template's point p is the moving volume's point p + (1, 2, 3)
  auto moving_lattice = cl::Manifold::volume({2, 2, 2}, {2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 4, 0, 0, 0, 0, 1}, {"i", "j", "k"}, "moving");
  const std::vector<double> transition = {1, 0, 0, 1, 0, 1, 0, 2, 0, 0, 1, 3};
  const auto bindings = ss::registered_bindings(package, definition, moving_lattice, transition);
  const Json& affine = bindings.at("affine");   // inverse(moving to mm) . transition . (patch to mm): voxel -> voxel
  const double expected_affine[16] = {0.5, 0, 0, 3, 0, 1.0 / 3, 0, 2.0 / 3, 0, 0, 0.25, 0.75, 0, 0, 0, 1};
  CHECK(affine.size() == 16);
  for (std::size_t k = 0; k < 16 && affine.size() == 16; ++k) CHECK(near(affine[k].get<double>(), expected_affine[k]));
  const Json& weights = bindings.at("placement_weights");
  const Json& bias = bindings.at("placement_bias");   // transition . patch to mm . normalised to voxel: the rotation is the identity, the translation (6, 2, 3)
  CHECK(near(weights[0][0].get<double>(), 1) && near(weights[1][1].get<double>(), 1) && near(weights[2][2].get<double>(), 1) && near(weights[0][1].get<double>(), 0));
  CHECK(near(bias[0].get<double>(), 6) && near(bias[1].get<double>(), 2) && near(bias[2].get<double>(), 3));

  // the composition from the definition, run: the rectifier with the floor given by the run
  const auto composition = ss::stored_composition(package, definition, {}, {{"floor", 0.0}});
  const auto out = ss::execute(composition);
  const auto y = std::dynamic_pointer_cast<cl::Field>(out.at("y"));
  CHECK(y != nullptr);
  if (y) {
    const auto bytes = y->array("values")->read();
    std::vector<float> v(4);
    std::memcpy(v.data(), bytes.data(), 16);
    CHECK(v[0] == 0 && v[1] == 2 && v[2] == 0 && v[3] == 4);
  }
  {   // a run without its binding is refused naming it
    std::string why;
    try { ss::stored_composition(package, definition, {}, {}); } catch (const std::invalid_argument& e) { why = e.what(); }
    CHECK(why.find("floor") != std::string::npos);
  }
  {
    std::string why;
    try { ss::registered_bindings(package, definition, moving_lattice, {1, 2, 3}); } catch (const std::invalid_argument& e) { why = e.what(); }
    CHECK(!why.empty());
  }

  {   // THE SESSION OPERATION: a second composition with a constant floor, run by name with a made registration; its held output is made under a derived id
    Json constant = definition;
    constant["operators"]["relu"]["params"] = Json{{"c", 0.0}};
    const std::string text2 = constant.dump();
    std::vector<std::int32_t> codes2(text2.begin(), text2.end());
    auto where2 = cl::Manifold::volume({static_cast<std::int64_t>(codes2.size()), 1, 1}, {}, {"i", "j", "k"}, "constant text");
    store(where2, "constant text");
    store(cl::Field::made(where2, cl::memory_source(codes2, {static_cast<std::int64_t>(codes2.size())}), "constant composition", "integer", ""), "constant composition");
    const auto image = cl::Field::made(moving_lattice, cl::memory_source(std::vector<float>(8, 1.0f), {8}), "image", "scalar", "");
    session.put_made(image);
    const auto template_lattice = cl::Manifold::volume({2, 2, 2}, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, {"i", "j", "k"}, "template");
    const auto registration = cl::Operator::transition(template_lattice, moving_lattice, cl::memory_source(std::vector<double>(transition), {3, 4}), Json::object(), Json::object(), "registration");
    session.put_made(registration);
    const auto ran = session.run("run_stored_composition", {{"subject", "tiny"}, {"composition", "constant composition"}, {"inputs", {{"image", image->id()}}}, {"moving", "image"},
                                                          {"transition", registration->id()}, {"outputs", Json::array({"y"})}});
    CHECK(ran.applied());
    if (!ran.applied()) std::printf("  run_stored_composition: %s\n", ran.result.c_str());
    if (ran.applied()) {
      const auto y = std::dynamic_pointer_cast<cl::Field>(session.object(ran.arguments.at("made").at("y").get<std::string>()));
      CHECK(y != nullptr);
      if (y) {
        const auto bytes = y->array("values")->read();
        std::vector<float> v(4);
        std::memcpy(v.data(), bytes.data(), 16);
        CHECK(v[0] == 0 && v[1] == 2 && v[2] == 0 && v[3] == 4);
      }
    }
    const auto again = session.run("run_stored_composition", {{"subject", "tiny"}, {"composition", "nothing"}, {"inputs", {{"image", image->id()}}}, {"moving", "image"},
                                                            {"transition", registration->id()}, {"outputs", Json::array({"y2"})}});
    CHECK(!again.applied());   // no such composition: refused with its reason
    {   // DESCRIBED, NOT RUN: one entry for an engine that is not the C++ engine: the document, and the values of the fields read (the package's `x`), by id
      const auto d = ss::describe_stored_composition(package, "constant composition", {{"image", image}}, "image", transition);
      CHECK(d.description.document.at("operators").size() == 1);
      CHECK(d.description.document.at("operators")[0].at("form") == "maximum");
      const auto x = package->field("x");
      CHECK(d.inputs.size() == 1 && d.inputs.count(x->id()) == 1);
      if (d.inputs.count(x->id())) CHECK(d.inputs.at(x->id())->shape() == std::vector<std::int64_t>{4});
      // the description a run would execute: the same composition, without a registration when none is named
      const auto bare = ss::describe_stored_composition(package, "constant composition", {}, "", {});
      CHECK(bare.description.document.at("operators").size() == 1);
      bool refused = false;   // a moving input the run does not give is refused naming it
      try { ss::describe_stored_composition(package, "constant composition", {}, "image", transition); } catch (const std::invalid_argument&) { refused = true; }
      CHECK(refused);
    }
  }
  return 0;
}
