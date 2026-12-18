// A MODEL PACKAGE (docs/vocabulary.md, `model`): a package of kind `model` is made, given its origin records, RELEASED and FROZEN as a template is, FOUND BY NAME, VERSION
// AND HASH through NXR_TEMPLATE_PATH, refused with a wrong hash, refused a writer after its release, and OPENED WHERE IT STANDS as a dataset of one subject (never copied,
// never imported again). Synthetic data only.
#include <unistd.h>

#include <cstdlib>
#include <filesystem>

#include "check.h"
#include "nxr/io/array_writer.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/templates.h"

using namespace nxr::io;
namespace fs = std::filesystem;
namespace cl = nxr::io::classes;

namespace {
std::string code_of(const std::function<void()>& f) {
  try { f(); } catch (const Error& e) { return e.code(); }
  return "";
}
std::string what_of(const std::function<void()>& f) {
  try { f(); } catch (const std::exception& e) { return e.what(); }
  return "";
}
bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

// A model package: a few points and a field of numbers on them (what a model's operators and definition are, in miniature).
fs::path make_model(const fs::path& at, const std::string& name) {
  CreatePackageOptions po;
  po.home_dataset = "models-work";
  po.subject.kind = "model";
  DatasetWriter w = create_package(at, name, po);
  {
    SubjectWriter sub = SubjectWriter::open(w, name);
    static const std::vector<double> v = {1, 0, 0, 0, 1, 0, 0, 0, 1, -1, 0, 0};
    static const std::vector<std::int32_t> f = {0, 1, 2, 0, 2, 3};
    ManifoldSpec m;
    m.name = "points"; m.path = "source/points"; m.type = "surface"; m.n_vertices = 4;
    m.topology = {"simplicial", 2, 1, std::string("ccw-outward"), {{2, "source/points/faces"}}};
    GeometrySpec g; g.form = "stored"; g.cs_key = "scs"; g.positions_path = "source/points/vertices";
    m.geometry = g;
    m.populate = [&sub](Store&, const std::string&) { sub.write_array("source/points/vertices", view(v, {4, 3})); sub.write_array("source/points/faces", view(f, {2, 3})); };
    const std::string manifold = sub.manifold(m);
    static const std::vector<double> numbers = {1.5, 2.5, 3.5, 4.5};
    FieldSpec fs; fs.name = "weights"; fs.path = "source/weights"; fs.kind = "map"; fs.manifold_id = manifold; fs.data = view(numbers, {4});
    sub.field(fs);
    sub.complete();
  }
  for (const auto& it : package_items(w.db()))
    set_origin(w.db(), it.table, it.id, OriginRecord{"a synthetic model", "a restricted licence", "the test authors", false});
  return at;
}
}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() / ("nxr_io_test_model_package_" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root);
  ::unsetenv(kTemplatePathEnv);
  const fs::path shelf = root / "shelf";

  // the kind is allowed in the package's schema, and the package is a model
  const fs::path work = make_model(root / "work" / "tiny.nxr.zarr", "tiny");
  CHECK_EQ(SubjectPackage::open(work).record().kind, std::string("model"));

  // a model states the origin of its operators too (they live in the object store, with no row to carry one): the release is refused without it
  CHECK(has(what_of([&] { release_package(work, ReleaseOptions{"tiny", "1", "test", shelf}); }), "object store"));
  CHECK(has(what_of([&] { complete_origins(work, {{"stray", OriginRecord{"s", "l", "a", false}}}, false); }), "names no item"));
  CHECK(complete_origins(work, {{kObjectsOrigin, OriginRecord{"a synthetic model's weights", "a restricted licence", "the test authors", false}}}, false).written);
  const std::string hash = SubjectPackage::open(work).content_hash();
  CHECK(SubjectPackage::open(work).record().description["origin_of_objects"].value("licence", "") == "a restricted licence");

  // RELEASE: a frozen copy, the same content hash, kind model
  const ReleaseReport rel = release_package(work, ReleaseOptions{"tiny", "1", "test", shelf});
  CHECK_EQ(rel.folder.filename().string(), std::string("tiny@1.nxr.zarr"));
  CHECK_EQ(rel.content_hash, hash);
  const PackageRecord record = SubjectPackage::open(rel.folder).record();
  CHECK(record.kind == "model" && record.release.value("version", "") == "1" && SubjectPackage::open(rel.folder).verify().ok);
  CHECK_EQ(code_of([&] { open_package_writer(rel.folder); }), std::string(code::not_writable));   // frozen: no writer opens it again

  // FOUND by name, version and hash through NXR_TEMPLATE_PATH (the environment only: the search path says where, the reference says which)
  ::setenv(kTemplatePathEnv, shelf.string().c_str(), 1);
  TemplateSearch search;
  search.settings_file = root / "no-settings.json";
  TemplateRef ref = parse_template_ref("tiny@1");
  ref.content_hash = hash;
  const ResolvedTemplate found = resolve_template(ref, search);
  CHECK(found.record.kind == "model" && found.folder == fs::weakly_canonical(shelf / "tiny@1.nxr.zarr"));
  TemplateRef wrong = ref;
  wrong.content_hash = std::string(64, 'b');
  const std::string why = what_of([&] { resolve_template(wrong, search); });
  CHECK(has(why, hash) && has(why, wrong.content_hash) && has(why, "not found"));
  const auto listed = list_templates(search);
  CHECK(listed.size() == 1 && listed[0].kind == "model" && listed[0].name == "tiny");

  // OPENED WHERE IT STANDS: the package's one subject through the classes, no copy
  {
    const auto dataset = cl::Dataset::open(found.folder);
    const auto subjects = dataset->subjects();
    CHECK_EQ(subjects.size(), std::size_t(1));
    const auto subject = dataset->subject("tiny");
    CHECK_EQ(subject->name(), std::string("tiny"));
    CHECK_EQ(subject->field("weights")->name(), std::string("weights"));
    CHECK(has(what_of([&] { dataset->subject("other"); }), "no subject"));
  }
  ::unsetenv(kTemplatePathEnv);
  fs::remove_all(root);
  return 0;
}
