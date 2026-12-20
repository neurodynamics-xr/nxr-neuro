// THE ORIGIN OF A DERIVED ITEM: a run on inputs that carry ORIGIN records (a template's surfaces) gives every item it makes an origin record (its source naming the pipeline and
// its inputs, the inputs' licence and attribution, redistributable only when every input is), so a template package with derived items (its glued surface, its eigenmodes)
// is released with every item's terms. A run on inputs with no record writes none. Synthetic two-hemisphere brain, never a real dataset.
#include <unistd.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>

#include "brain_helpers.h"
#include "check.h"
#include "hemispheres.h"
#include "nxr/io/subject_api.h"
#include "nxr/io/classes/object_file.h"
#include "nxr/io/subject_package.h"
#include "nxr/pipelines/definition.h"
#include "nxr/pipelines/runner.h"
#include "run_definition.h"

using namespace nxr::io;
namespace fs = std::filesystem;

namespace {
bool has(const std::string& s, const std::string& x) { return s.find(x) != std::string::npos; }

// a template package holding the two-hemisphere cortex with its Desikan-Killiany medial wall (the glue's input); with `terms`, every item given that origin
DatasetWriter make_package(const fs::path& folder, const Brain& b, const std::optional<OriginRecord>& terms) {
  CreatePackageOptions po;
  po.home_dataset = "templates";
  po.subject.kind = "template";
  DatasetWriter w = create_package(folder, "T", po);
  {
    SubjectWriter sub = SubjectWriter::open(w, "T");
    std::vector<std::int32_t> dk(static_cast<std::size_t>(b.n), 1);
    for (int i = 0; i < b.n; ++i) if (std::abs(b.P[static_cast<std::size_t>(3 * i + 1)]) < 0.6) dk[static_cast<std::size_t>(i)] = 0;
    sub.compose([&] {
      SurfaceOptions so; so.name = "cortex"; so.sphere = b.Sph;
      so.atlases.push_back(AtlasMember{"Desikan-Killiany", dk, {"unassigned", "cortex"}, {{{0, 0, 0}}, {{200, 200, 200}}}});
      so.atlases.push_back(nxrtest::structures_of(b.P, b.F));   // the hemispheres, as Brainstorm's Structures (the glue reads them)
      add_surface(sub, so, b.P, b.F);
    });
  }
  if (terms) {
    SubjectWriter sub = SubjectWriter::open(w, "T");
    for (const auto& it : items_without_origin(sub)) set_origin(sub, it.table, it.id, *terms);
  }
  return w;
}
}  // namespace

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_derived_origin_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const Brain b = brain(3, false);

  // inputs WITH origin records: every item the run makes carries the inputs' terms
  {
    const OriginRecord terms{"a synthetic brain", "Licence A", "A. Author", true};
    DatasetWriter w = make_package(root / "with.nxr.zarr", b, terms);
    SubjectWriter sub = SubjectWriter::open(w, "T");
    CHECK(items_without_origin(sub).empty());
    nxrtest::run_definition(w, sub, "glue", Json{{"surface", "cortex"}});
    CHECK(items_without_origin(sub).empty());                                 // the glued surface, its map and its bridge: none left without
    const auto glued = find_manifold(sub, "cortex_glued");
    CHECK(glued.has_value());
    const auto o = origin_of(sub, "manifold", text(*glued, "id"));
    CHECK(o && has(o->source, "pipeline glue") && has(o->source, "cortex") && o->licence == "Licence A" && o->attribution == "A. Author" && o->redistributable);
  }

  // an input that is NOT redistributable makes the derived items not redistributable
  {
    const OriginRecord terms{"a synthetic brain", "Licence B", "B. Author", false};
    DatasetWriter w = make_package(root / "closed.nxr.zarr", b, terms);
    SubjectWriter sub = SubjectWriter::open(w, "T");
    nxrtest::run_definition(w, sub, "glue", Json{{"surface", "cortex"}});
    const auto glued = find_manifold(sub, "cortex_glued");
    const auto o = origin_of(sub, "manifold", text(*glued, "id"));
    CHECK(o && !o->redistributable && o->licence == "Licence B");
  }

  // inputs with NO record (a subject's own data): nothing is written
  {
    DatasetWriter w = make_package(root / "without.nxr.zarr", b, std::nullopt);
    SubjectWriter sub = SubjectWriter::open(w, "T");
    nxrtest::run_definition(w, sub, "glue", Json{{"surface", "cortex"}});
    const auto glued = find_manifold(sub, "cortex_glued");
    CHECK(glued.has_value() && !origin_of(sub, "manifold", text(*glued, "id")).has_value());
    CHECK(!items_without_origin(sub).empty());                                // nothing given a record
  }
  // THE STORE OPTION file:<path> (the earlier runner): a declared field written by save_object to an object file on the package's surface, nothing of it in the subject;
  // a selection, the default and an output on no object are refused before anything is read
  {
    const fs::path package = root / "file.nxr.zarr";
    {
      DatasetWriter made = make_package(package, b, std::nullopt);
      made.close();
    }
    // closed: what it wrote is kept in its object store (the rows an object file is written from)
    DatasetWriter w = open_package_writer(package);
    SubjectWriter sub = SubjectWriter::open(w, "T");
    namespace px = nxr::pipelines::expression;
    const fs::path file = root / "angle.field.zarr";
    auto run_with = [&](const std::string& store) {
      px::RunOptions o;
      o.store.assign(store);
      return px::run(w, sub, px::load("surface_frames"), Json{{"surface", "cortex"}}, o);
    };
    const auto report = run_with("angle=file:" + file.string());
    bool in_file = false;
    for (const auto& r : report)
      for (const auto& e : r.value("stored", Json::array())) in_file = in_file || (e.value("output", std::string()) == "angle" && e.value("file", std::string()) == file.string());
    CHECK(in_file && fs::exists(file / "zarr.json"));
    CHECK(!find_field(sub, FieldQuery{"cortex_anatomical_angle"}).has_value());          // not into the subject
    CHECK(find_field(sub, FieldQuery{"cortex_anatomical_second"}).has_value());          // the others as before
    const auto back = std::dynamic_pointer_cast<nxr::io::classes::Field>(nxr::io::classes::open_object(file));
    CHECK(back && back->array("values") && back->array("values")->shape().at(0) == b.n);
    auto refused = [&](const std::string& store) { try { run_with(store); } catch (const std::exception& e) { std::printf("  refused: %s\n", e.what()); return true; } return false; };
    CHECK(refused("reliable=file:" + (root / "r.selection.zarr").string()));   // a selection
    CHECK(refused("default=file:" + (root / "d.field.zarr").string()));        // one object a file
  }
  return nxrtest::finish("test_derived_origin");
}
