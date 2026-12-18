// A made volume and a made field on it are stored by the session (`store`), as a line, a surface, points or a product are: the volume first, under its own id, with its
// shape, axes and voxel-to-mm transform; a fresh open of the subject finds both with the same ids, the transform and the values. Synthetic only.
#include <unistd.h>

#include <cstring>
#include <filesystem>

#include "check.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/task/commands.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
namespace ss = nxr::session;
namespace fs = std::filesystem;
using nxr::io::Json;

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_store_volume_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const std::string ds = (root / "scratch").string();
  nxr::io::task::create_dataset({.dataset = ds, .created_by = "test_store_volume"});
  nxr::io::task::create_subject({.dataset = ds, .name = "S1", .created_by = "test_store_volume"});

  const std::vector<double> to_mm = {2, 0, 0, -10, 0, 3, 0, -20, 0, 0, 4, 5, 0, 0, 0, 1};
  auto volume = cl::Manifold::volume({4, 3, 2}, to_mm, {"i", "j", "k"}, "grid", Json{{"name", "scs"}});
  std::vector<double> values(24);
  for (std::size_t k = 0; k < values.size(); ++k) values[k] = 0.5 * static_cast<double>(k);
  auto intensity = cl::Field::made(volume, cl::memory_source(values, {24}), "intensity", "scalar", "1");
  CHECK(!volume->stored() && !intensity->stored());

  ss::Session session;
  CHECK(session.run("open_subject", {{"dataset", ds}, {"subject", "S1"}}).applied());
  session.put_made(intensity);
  const auto stored = session.run("store", {{"id", intensity->id()}, {"name", "intensity"}});
  CHECK(stored.applied());
  if (!stored.applied()) std::printf("  %s\n", stored.result.c_str());
  CHECK(volume->stored() && intensity->stored());   // the field stored its manifold first

  auto again = cl::Dataset::open(ds)->subject("S1");
  auto volume_back = again->manifold(volume->id());
  CHECK(volume_back && volume_back->kind() == std::optional<std::string>("volume") && volume_back->property("n_vertices") == 24);
  CHECK(volume_back->property("shape") == volume->property("shape") && volume_back->property("axes") == volume->property("axes"));
  CHECK(volume_back->property("voxel_to_mm") == volume->property("voxel_to_mm"));
  {   // a stored volume's factors are the made volume's: from its attributes alone, with the same ids
    const auto stored_lines = volume_back->factor_manifolds(), made_lines = volume->factor_manifolds();
    CHECK(stored_lines.size() == 3 && made_lines.size() == 3);
    for (std::size_t a = 0; a < 3 && stored_lines.size() == 3; ++a)
      CHECK(stored_lines[a]->id() == made_lines[a]->id() && stored_lines[a]->property("n_vertices") == made_lines[a]->property("n_vertices") &&
            stored_lines[a]->property("spacing") == made_lines[a]->property("spacing"));
    CHECK(volume_back->property("factors") == volume->property("factors"));
  }
  CHECK(volume_back->property("n_edges") == volume->property("n_edges") && volume_back->property("n_volumes") == volume->property("n_volumes"));
  auto field_back = again->field(intensity->id());
  CHECK(field_back && field_back->name() == "intensity" && field_back->array("values")->shape() == (std::vector<std::int64_t>{24}));
  const auto raw = field_back->array("values")->read({5}, {8});
  double v[3];
  std::memcpy(v, raw.data(), sizeof v);
  CHECK(v[0] == values[5] && v[1] == values[6] && v[2] == values[7]);

  {   // a made volume alone is stored too, and a second one under another name
    auto lone = cl::Manifold::volume({2, 2, 2}, {}, {"x", "y", "z"}, "lone");
    session.put_made(lone);
    CHECK(session.run("store", {{"id", lone->id()}}).applied() && lone->stored());
    CHECK(cl::Dataset::open(ds)->subject("S1")->manifold(lone->id())->property("axes") == Json::array({"x", "y", "z"}));
  }
  return nxrtest::finish("test_store_volume");
}
