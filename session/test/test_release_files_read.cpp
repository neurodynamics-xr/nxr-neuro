// THE FILES A COLD DESCRIPTION READS FROM A RELEASED MODEL (issue #438): a model package holding 200 dense operators of [64, 64] float32 values and a stored
// composition chaining them is released and opened by reference; reading the composition's definition and every array its operators name (what an engine reads once)
// is counted in files the store opens (nxr::io::files_read). Each small array is its own Zarr array today (a zarr.json and one chunk), so the count grows
// with the arrays: two files an array. The test states that count; a release that groups the small arrays into a few files lowers the bound. Synthetic only.
#include <unistd.h>

#include <cstdio>
#include <filesystem>

#include "check.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/store.h"
#include "nxr/io/task/commands.h"
#include "nxr/io/templates.h"
#include "nxr/session/session.h"
#include "nxr/session/stored_composition.h"

namespace cl = nxr::io::classes;
namespace ss = nxr::session;
namespace fs = std::filesystem;
using nxr::io::Json;

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_release_files_read_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const std::string work = (root / "work").string();
  nxr::io::task::create_dataset({.dataset = work, .created_by = "test_release_files_read"});
  const auto made = nxr::io::task::create_subject({.dataset = work, .name = "many", .kind = "model", .created_by = "test_release_files_read"});
  const fs::path package = fs::path(work) / made.result.value("path", "");

  constexpr int kOperators = 200, kPoints = 64;
  {
    ss::Session session;
    CHECK(session.run("open_subject", {{"dataset", work}, {"subject", "many"}}).applied());
    const auto store = [&](const std::shared_ptr<cl::Instance>& object, const std::string& name) {
      session.put_made(object);
      const auto r = session.run("store", {{"id", object->id()}, {"name", name}});
      CHECK(r.applied());
      if (!r.applied()) std::printf("  store %s: %s\n", name.c_str(), r.result.c_str());
    };
    std::vector<double> positions(kPoints * 3, 0.0);
    for (int p = 0; p < kPoints; ++p) positions[3 * p] = p;
    const auto points = cl::Manifold::points(cl::memory_source(positions, {kPoints, 3}), "units", Json{{"name", "scs"}, {"unit", "m"}});
    store(points, "units");
    Json operators = Json::object(), steps = Json::array();
    std::string previous = "input:x";
    for (int k = 0; k < kOperators; ++k) {
      std::vector<float> weights(kPoints * kPoints, 0.0f);
      for (int i = 0; i < kPoints; ++i) weights[i * kPoints + i] = 1.0f + 0.001f * static_cast<float>(k);
      const std::string name = "layer " + std::to_string(k);
      store(cl::Operator::function("dense", points, points, {{"over", "channels"}}, {{"values", cl::memory_source(weights, {kPoints, kPoints})}}, name), name);
      operators["op" + std::to_string(k)] = Json{{"stored", name}};
      const std::string output = "y" + std::to_string(k);
      steps.push_back(Json{{"operator", "op" + std::to_string(k)}, {"inputs", Json{{"x", previous}}}, {"output", output}});
      previous = "step:" + output;
    }
    const Json definition = {{"kind", "composition"}, {"version", 1}, {"inputs", Json::array({"x"})}, {"operators", operators}, {"steps", steps}, {"held", Json::array({"y" + std::to_string(kOperators - 1)})}};
    const std::string text = definition.dump();
    std::vector<std::int32_t> codes(text.begin(), text.end());
    auto where = cl::Manifold::volume({static_cast<std::int64_t>(codes.size()), 1, 1}, {}, {"i", "j", "k"}, "composition text");
    store(where, "composition text");
    store(cl::Field::made(where, cl::memory_source(codes, {static_cast<std::int64_t>(codes.size())}), "composition", "integer", ""), "composition");
    CHECK(session.run("close_subject", {{"subject", "many"}}).applied());
  }

  const nxr::io::OriginRecord synthetic{"a synthetic model", "a restricted licence", "the test authors", false};
  nxr::io::complete_origins(package, {{nxr::io::kObjectsOrigin, synthetic}, {"units", synthetic}, {"composition text", synthetic}, {"composition", synthetic}}, false);
  const fs::path shelf = root / "shelf";
  const auto released = nxr::io::task::release_template({package.string(), "many", "1", "test_release_files_read", shelf.string()});
  const std::string hash = released.result.value("content_hash", "");
  CHECK(!hash.empty());

  ss::Session session;
  const Json release = {{"name", "many"}, {"version", "1"}, {"content_hash", hash}, {"templates", Json::array({shelf.string()})}};
  const auto opened = session.run("open_subject", {{"release", release}});
  CHECK(opened.applied());
  if (!opened.applied()) { std::printf("  %s\n", opened.result.c_str()); return nxrtest::finish("test_release_files_read"); }
  const auto subject = session.subject("many");

  // every operator of the stored composition and its array, read once (what describe_stored_composition hands an engine; describing the stored dense operators
  // themselves is held up by #465: their stored rows lose the parameters they were made with)
  const auto before = nxr::io::files_read();
  const auto definition = ss::read_definition(subject, "composition");
  std::size_t arrays = 0;
  for (const auto& [key, spec] : definition.at("operators").items()) {
    (void)key;
    subject->operator_(spec.at("stored").get<std::string>())->array("values")->read();
    ++arrays;
  }
  const auto files = nxr::io::files_read() - before;
  std::printf("  %zu stored arrays read: %llu files read\n", arrays, static_cast<unsigned long long>(files));
  CHECK(arrays >= static_cast<std::size_t>(kOperators));
  // today: a zarr.json and a chunk an array, plus the definition's own
  CHECK(files <= 2 * arrays + 8);
  return nxrtest::finish("test_release_files_read");
}
