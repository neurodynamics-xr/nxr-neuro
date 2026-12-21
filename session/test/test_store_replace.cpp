// THE STORE'S `replace` AND A SURFACE'S `producer` (nxr/session/session.h, `store` of a made object), synthetic only: two surfaces of one topology (a white and
// a pial: concentric icospheres) and a field on the pial (a thickness), stored, then made again and stored over them.
//   producer   a surface stored with `producer` (a JSON object as text) keeps it in its producer record beside the writer's own keys; a key of the record's own
//              refused, nothing written
//   taken      without `replace`, a name the subject holds is refused and nothing is written
//   replace    the field stored with `replace` first (its old node deleted, then its manifold stored with `replace`: the old pial, used by nothing now, deleted),
//              then the white; a fresh open reads the new objects under the old names; a node other stored nodes use is refused, naming them, and kept
#include <unistd.h>

#include <cstdio>
#include <filesystem>

#include "check.h"
#include "mesh_helpers.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/task/commands.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
namespace fs = std::filesystem;
using nxr::io::Json;
using nxr::session::Session;

namespace {
std::shared_ptr<cl::Manifold> sphere(double radius, const std::string& name) {
  std::vector<double> V;
  std::vector<std::int32_t> F;
  icosphere(2, V, F);
  for (double& x : V) x *= radius;
  const auto n = static_cast<std::int64_t>(V.size() / 3), m = static_cast<std::int64_t>(F.size() / 3);
  return cl::Manifold::surface(cl::memory_source(std::move(V), {n, 3}), cl::memory_source(std::move(F), {m, 3}), name, nullptr, Json(), Json{{"name", "scs"}, {"unit", "mm"}});
}
std::shared_ptr<cl::Field> constant(const std::shared_ptr<cl::Manifold>& on, float value) {
  const auto n = on->cells(0).value();
  return cl::Field::made(on, cl::memory_source(std::vector<float>(static_cast<std::size_t>(n), value), {n}), "thickness", "scalar", "mm");
}
}  // namespace

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_store_replace_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const std::string ds = (root / "scratch").string();
  nxr::io::task::create_dataset({.dataset = ds, .created_by = "test_store_replace"});
  nxr::io::task::create_subject({.dataset = ds, .name = "S1", .created_by = "test_store_replace"});

  Session session;
  CHECK(session.run("open_subject", {{"dataset", ds}, {"subject", "S1"}}).applied());
  const Json producer{{"model", {{"name", "a model"}, {"version", "1"}, {"hash", "abc"}}}, {"parameters", {{"gap", 0.1}}}, {"made", "2026-01-01T00:00:00Z"}};

  // producer, and a key of the record's own refused
  auto white = sphere(10, "white"), pial = sphere(12.5, "pial");
  for (const auto& m : {white, pial}) session.put_made(m);
  const auto own_key = session.run("store", {{"id", white->id()}, {"name", "white"}, {"producer", Json{{"mesh_health", 1}}.dump()}});
  CHECK(!own_key.applied() && !white->stored());
  CHECK(session.run("store", {{"id", white->id()}, {"name", "white"}, {"producer", producer.dump()}}).applied() && white->stored());
  CHECK(session.run("store", {{"id", pial->id()}, {"name", "pial"}, {"producer", producer.dump()}}).applied());
  auto thickness = constant(pial, 2.5f);
  session.put_made(thickness);
  CHECK(session.run("store", {{"id", thickness->id()}, {"name", "thickness"}, {"producer", producer.dump()}}).applied());
  {
    const Json record = cl::Dataset::open(ds)->subject("S1")->manifold("white")->property("producer");
    CHECK(record.is_object() && record.value("model", Json()) == producer["model"] && record.contains("mesh_health"));
  }

  // taken: the same names again, without replace, refused; nothing written
  auto white2 = sphere(10.5, "white"), pial2 = sphere(13, "pial");
  for (const auto& m : {white2, pial2}) session.put_made(m);
  const auto taken = session.run("store", {{"id", white2->id()}, {"name", "white"}});
  CHECK(!taken.applied() && !white2->stored());

  // a node others use, replaced: refused, naming them; the old pial kept
  const auto used = session.run("store", {{"id", pial2->id()}, {"name", "pial"}, {"replace", true}});
  CHECK(!used.applied() && used.result.find("thickness") != std::string::npos && !pial2->stored());
  if (used.applied()) std::printf("  replacing a used node was applied\n");

  // replace: the field first (its manifold with it), then the white
  auto thickness2 = constant(pial2, 3.0f);
  session.put_made(thickness2);
  const auto field_done = session.run("store", {{"id", thickness2->id()}, {"name", "thickness"}, {"replace", true}});
  if (!field_done.applied()) std::printf("  %s\n", field_done.result.c_str());
  CHECK(field_done.applied() && thickness2->stored() && pial2->stored());
  const auto white_done = session.run("store", {{"id", white2->id()}, {"name", "white"}, {"replace", true}, {"producer", producer.dump()}});
  if (!white_done.applied()) std::printf("  %s\n", white_done.result.c_str());
  CHECK(white_done.applied() && white2->stored());
  {
    auto fresh = cl::Dataset::open(ds)->subject("S1");
    CHECK(fresh->manifold("white")->id() == white2->id() && fresh->manifold("pial")->id() == pial2->id() && fresh->field("thickness")->id() == thickness2->id());
    int surfaces = 0;
    for (const auto& m : fresh->manifolds()) if (m->kind() == std::optional<std::string>("surface")) ++surfaces;
    CHECK(surfaces == 2);   // the old white and pial are gone
  }
  return nxrtest::finish("test_store_replace");
}
