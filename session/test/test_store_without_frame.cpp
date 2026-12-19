// STORING A MADE SURFACE OR POINTS THAT STATE NO COORDINATE SYSTEM (#413), synthetic only: a made surface (an icosphere) and made points stating no frame are refused, with the
// reason and nothing written, never given the subject's reference frame (whose unit may not be the positions'); a made surface that states its frame keeps exactly that one.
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

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_store_without_frame_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const std::string ds = (root / "scratch").string();
  nxr::io::task::create_dataset({.dataset = ds, .created_by = "test_store_without_frame"});
  nxr::io::task::create_subject({.dataset = ds, .name = "S1", .created_by = "test_store_without_frame"});
  Session session;
  CHECK(session.run("open_subject", {{"dataset", ds}, {"subject", "S1"}}).applied());

  std::vector<double> V;
  std::vector<std::int32_t> F;
  icosphere(1, V, F, 10.0);   // positions in millimetres
  const auto n = static_cast<std::int64_t>(V.size() / 3), m = static_cast<std::int64_t>(F.size() / 3);
  const auto bare = cl::Manifold::surface(cl::memory_source(std::vector<double>(V), {n, 3}), cl::memory_source(std::vector<std::int32_t>(F), {m, 3}), "bare");
  const auto framed = cl::Manifold::surface(cl::memory_source(std::vector<double>(V), {n, 3}), cl::memory_source(std::vector<std::int32_t>(F), {m, 3}), "framed", nullptr, Json(),
                                            Json{{"name", "scs"}, {"unit", "mm"}});
  const auto points = cl::Manifold::points(cl::memory_source(std::vector<double>(V), {n, 3}), "bare points");
  CHECK(bare->property("coordinate_system").is_null() && points->property("coordinate_system").is_null());
  for (const auto& object : {bare, framed}) session.put_made(object);
  session.put_made(points);
  // stated with no frame: refused with the reason, nothing written (the store gives a surface no frame of its own)
  for (const auto& [object, name] : {std::pair{bare, "bare"}, {points, "bare points"}}) {
    const auto op = session.run("store", {{"id", object->id()}, {"name", name}});
    std::printf("  refused: %s\n", op.result.c_str());
    CHECK(!op.applied() && op.result.find("states no coordinate system") != std::string::npos && !object->stored());
  }
  CHECK(cl::Dataset::open(ds)->subject("S1")->manifolds().empty());
  // one that states its frame keeps exactly that one
  CHECK(session.run("store", {{"id", framed->id()}, {"name", "framed"}}).applied());
  const Json given = cl::Dataset::open(ds)->subject("S1")->manifold("framed")->property("coordinate_system");
  CHECK(given.is_object() && given.value("name", std::string()) == "scs" && given.value("unit", std::string()) == "mm");
  return nxrtest::finish("test_store_without_frame");
}
