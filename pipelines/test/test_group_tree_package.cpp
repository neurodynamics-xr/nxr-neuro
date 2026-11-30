// The GROUP TREE carried onto a subject PACKAGE (`select_dyadic_surface` rule transfer in a catalogue dataset), on a synthetic two-hemisphere brain (never a real dataset).
//
// In a catalogue the template is its own package, so the transfer copies the group tree's ladder and level dictionaries into the subject's database. The subject's own grid
// (`select_dyadic_surface` rule subject) holds dictionaries named `<surface> tiles` and `<surface> tiles L<k>` too, so the copies are named as the transferred grid is
// (`<surface> group tiles`, `<surface> group tiles L<k>`) and the two grids coexist in either order:
//   - S1: its own grid first, then the transfer; a rerun of the transfer is a cache hit
//   - S2: the transfer first, then its own grid
#include <unistd.h>

#include <cstdlib>
#include <filesystem>

#include "brain_helpers.h"
#include "check.h"
#include "make_grids.h"
#include "nxr/io/catalogue.h"
#include "nxr/io/migrate.h"
#include "nxr/io/task/task.h"
#include "run_definition.h"

using namespace nxr::io;
using namespace nxr::pipelines;
namespace fs = std::filesystem;
namespace tk = nxr::io::task;

namespace {
void transfer(DatasetWriter& ds, SubjectWriter& sub) {
  nxr::pipelines::run_shipped(ds, sub, "select_dyadic_surface", Json{{"surface", "cortex"}, {"rule", "transfer"}}, false);
}
}  // namespace

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_group_tree_package_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const Brain b = brain(3, false);
  {
    DatasetWriter ds = create_dataset(root, "demo");
    {
      SubjectWriter tpl = SubjectWriter::create(ds, "default_template", [] { SubjectOptions o; o.kind = "template"; return o; }());
      tpl.compose([&] { SurfaceOptions so; so.name = "cortex"; so.sphere = b.Sph; add_surface(tpl, so, b.P, b.F); });
      nxr::pipelines::run_shipped(ds, tpl, "select_dyadic_surface", Json{{"surface", "cortex"}, {"rule", "group"}, {"finest", "parts 8"}}, false);
    }
    for (const char* name : {"S1", "S2"}) {
      SubjectWriter sub = SubjectWriter::create(ds, name);
      sub.compose([&] { SurfaceOptions so; so.name = "cortex"; so.sphere = b.Sph; add_surface(sub, so, b.P, b.F); });
      nxrtest::run_definition(ds, sub, "surface_frames", Json{{"surface", "cortex"}});
    }
    ds.close();
  }
  SplitOptions sp;
  sp.registered_by = "test";
  split_dataset(root / "demo", sp);
  CHECK(is_catalogue_dataset(root / "demo"));

  // S1: its own grid, then the group tree carried onto it
  {
    DatasetWriter ds = open_subject_package(root / "demo", "S1");
    CHECK(ds.is_package());
    SubjectWriter sub = SubjectWriter::open(ds, "S1");
    CHECK(!nxrtest::make_tiles(ds, sub, "parts 4", std::string("cortex")).empty());
    transfer(ds, sub);
    const auto ts = tk::Subject::of(sub);
    const auto own = ts.find({.cls = tk::Cls::selection, .name = "cortex tiles", .type = "ladder"});
    const auto carried = ts.find({.cls = tk::Cls::selection, .name = "cortex tiles transfer", .type = "ladder"});
    CHECK(own.has_value() && own->n_members.value_or(0) == 3);                      // its own levels 0..2
    CHECK(carried.has_value() && carried->n_members.value_or(0) == 4);              // the template's levels 0..3
    transfer(ds, sub);                                                               // a rerun: a cache hit
    CHECK(ts.find({.cls = tk::Cls::selection, .name = "cortex tiles transfer", .type = "ladder"})->id == carried->id);
    ds.close();
  }
  // S2: the group tree first, then its own grid
  {
    DatasetWriter ds = open_subject_package(root / "demo", "S2");
    SubjectWriter sub = SubjectWriter::open(ds, "S2");
    transfer(ds, sub);
    CHECK(!nxrtest::make_tiles(ds, sub, "parts 4", std::string("cortex")).empty());
    const auto ts = tk::Subject::of(sub);
    CHECK(ts.find({.cls = tk::Cls::selection, .name = "cortex tiles transfer", .type = "ladder"}).has_value());
    CHECK(ts.find({.cls = tk::Cls::selection, .name = "cortex tiles", .type = "ladder"}).has_value());
    ds.close();
  }
  return nxrtest::finish("test_group_tree_package");
}
