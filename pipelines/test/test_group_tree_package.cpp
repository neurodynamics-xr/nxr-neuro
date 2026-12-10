// The GROUP TREE carried onto a subject PACKAGE (`select_dyadic_surface` rule transfer in a catalogue dataset), on a synthetic two-hemisphere brain (never a real dataset).
//
// In a catalogue the template is its own package, so the transfer copies the group tree's ladder and level dictionaries into the subject's database. The subject's own grid
// (`select_dyadic_surface` rule subject) holds dictionaries named `<surface> tiles` and `<surface> tiles L<k>` too, so the copies are named as the transferred grid is
// (`<surface> group tiles`, `<surface> group tiles L<k>`) and the two grids coexist in either order:
//   - S1: its own grid first, then the transfer; a rerun of the transfer is a cache hit
//   - S2: the transfer first, then its own grid
//   - S3, S4: a cortex named otherwise than the template's (`cortex_low`, the template's `cortex`): the transfer refused without `template_surface` (naming it), carried with
//     `template_surface: cortex` (recorded on the grid and its levels), and `roll_up` of the two finds the template's group tree on `cortex` through that record
//   - S1 again: `surface_frames` carries the template's anatomical frame to the subject's package, the template opened through the catalogue
#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <functional>

#include "brain_helpers.h"
#include "check.h"
#include "make_grids.h"
#include "nxr/io/catalogue.h"
#include "nxr/io/migrate.h"
#include "nxr/io/task/task.h"
#include "nxr/pipelines/face.h"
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
      nxrtest::run_definition(ds, tpl, "surface_frames", Json{{"surface", "cortex"}});   // the template's anatomical frame, carried to the subjects below
    }
    for (const char* name : {"S1", "S2"}) {
      SubjectWriter sub = SubjectWriter::create(ds, name);
      sub.compose([&] { SurfaceOptions so; so.name = "cortex"; so.sphere = b.Sph; add_surface(sub, so, b.P, b.F); });
      nxrtest::run_definition(ds, sub, "surface_frames", Json{{"surface", "cortex"}});
    }
    for (const char* name : {"S3", "S4"}) {                                          // a cortex named otherwise than the template's, a map on it
      SubjectWriter sub = SubjectWriter::create(ds, name);
      sub.compose([&] {
        SurfaceOptions so; so.name = "cortex_low"; so.sphere = b.Sph;
        const std::string mid = add_surface(sub, so, b.P, b.F).id;
        std::vector<float> v(static_cast<std::size_t>(b.n));
        for (int i = 0; i < b.n; ++i) v[static_cast<std::size_t>(i)] = 1.0f + static_cast<float>(b.P[3 * static_cast<std::size_t>(i) + 2]);
        FieldSpec f; f.name = "map"; f.path = "source/map"; f.kind = "map"; f.manifold_id = mid; f.data = view(v, {static_cast<std::int64_t>(b.n)});
        f.cols.set("unit", "1");
        sub.field(std::move(f));
      });
      nxrtest::run_definition(ds, sub, "surface_frames", Json{{"surface", "cortex_low"}});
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
  // S1: the anatomical frame carried from the template, a package of its own: opened through the catalogue (format 56), read only
  {
    DatasetWriter ds = open_subject_package(root / "demo", "S1");
    SubjectWriter sub = SubjectWriter::open(ds, "S1");
    nxrtest::run_definition(ds, sub, "surface_frames", Json{{"surface", "cortex"}, {"template", "default_template"}, {"template_surface", "cortex"}}, true);
    const auto angle = tk::Subject::of(sub).find({.cls = tk::Cls::field, .name = "cortex_anatomical_angle"});
    CHECK(angle.has_value() && angle->producer.dump().find("template:default_template") != std::string::npos);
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
  // S3, S4: the subject's cortex `cortex_low`, the template's `cortex`
  for (const char* name : {"S3", "S4"}) {
    DatasetWriter ds = open_subject_package(root / "demo", name);
    SubjectWriter sub = SubjectWriter::open(ds, name);
    std::string why;
    try { nxr::pipelines::run_shipped(ds, sub, "select_dyadic_surface", Json{{"surface", "cortex_low"}, {"rule", "transfer"}}, false); } catch (const std::exception& e) { why = e.what(); }
    CHECK(why.find("no surface 'cortex_low'") != std::string::npos && why.find("template_surface") != std::string::npos);   // the template's surface of the subject's name: none, refused naming the option
    std::string other_rule;
    try { nxr::pipelines::run_shipped(ds, sub, "select_dyadic_surface", Json{{"surface", "cortex_low"}, {"rule", "subject"}, {"template_surface", "cortex"}}, false); } catch (const std::exception& e) { other_rule = e.what(); }
    CHECK(other_rule.find("takes none") != std::string::npos);                       // template_surface belongs to the rule transfer
    nxr::pipelines::run_shipped(ds, sub, "select_dyadic_surface", Json{{"surface", "cortex_low"}, {"rule", "transfer"}, {"template_surface", "cortex"}}, false);
    const auto ts = tk::Subject::of(sub);
    const auto carried = ts.find({.cls = tk::Cls::selection, .name = "cortex_low tiles transfer", .type = "ladder"});
    CHECK(carried.has_value() && carried->n_members.value_or(0) == 4);              // the template's levels 0..3
    CHECK(carried.has_value() && carried->params.value("template_surface", std::string()) == "cortex");
    const auto finest = ts.find({.cls = tk::Cls::selection, .name = "cortex_low group tiles L3"});
    CHECK(finest.has_value() && finest->params.value("template_surface", std::string()) == "cortex" && finest->params.value("tree", std::string()) == "group");
    nxr::pipelines::run_shipped(ds, sub, "measure", Json{{"field", "map"}, {"over", "cortex_low group tiles L3"}, {"measures", Json::array({"count"})}, {"weight", "none"}}, false);
    ds.close();
  }
  {   // the roll-up of S3 and S4 into the template: over ITS group tree's level 3 on `cortex` (the surface the members' grid records), not on `cortex_low` (the template has none)
    face::GroupRunRequest rq;
    rq.pipeline = "roll_up";
    rq.subjects = {"S3", "S4"};
    rq.parameters = Json{{"measure", "count"}, {"over", "cortex_low group tiles L3"}};
    std::string why;
    Json report;
    try { report = face::run_group(root / "demo", rq); } catch (const std::exception& e) { why = e.what(); }
    if (!why.empty()) std::cout << "  roll_up refused: " << why << "\n";
    CHECK(why.empty() && report.contains("stored") && report["stored"].is_array() && !report["stored"].empty());
    if (why.empty()) std::cout << "  roll_up stored: " << report["stored"].dump().substr(0, 300) << "\n";
  }
  return nxrtest::finish("test_group_tree_package");
}
