// An object's attributes from the store (nxr/io/classes/object_properties.h) equal what the class layer reads from schema 56 for the same package:
// points, a line, a field on points, a field on a product of points and a line. Synthetic only.
#include <unistd.h>

#include <cstring>
#include <filesystem>

#include "check.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/classes/object_properties.h"
#include "nxr/io/store_from_56.h"
#include "nxr/io/subject_package.h"
#include "nxr/io/task/commands.h"

using namespace nxr::io;
using namespace nxr::io::classes;
namespace fs = std::filesystem;

namespace {
task::ArrayInput f64(const std::string& name, std::vector<std::int64_t> shape, const std::vector<double>& v) {
  std::vector<std::uint8_t> bytes(v.size() * sizeof(double));
  std::memcpy(bytes.data(), v.data(), bytes.size());
  return task::ArrayInput::memory(name, "float64", std::move(shape), std::move(bytes));
}
}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() / ("nxr_io_object_properties_" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root);
  const std::string ds = (root / "demo").string(), by = "test_object_properties";
  task::create_dataset({.dataset = ds, .created_by = by});
  task::create_subject({.dataset = ds, .name = "S1", .created_by = by});
  { task::AddPointsRequest r; r.dataset = ds; r.subject = "S1"; r.name = "sensors"; r.created_by = by;
    r.positions = f64("positions.npy", {4, 3}, {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1}); task::add_points(r); }
  { task::AddLineRequest r; r.dataset = ds; r.subject = "S1"; r.name = "clock"; r.n = 10; r.spacing = 0.01; r.unit = "s"; r.created_by = by; task::add_line(r); }
  { task::AddProductRequest r; r.dataset = ds; r.subject = "S1"; r.name = "sensors x clock"; r.factors = {"sensors", "clock"}; r.created_by = by; task::add_product(r); }
  { task::AddFieldRequest r; r.dataset = ds; r.subject = "S1"; r.name = "gain"; r.manifold = "sensors"; r.unit = "1"; r.created_by = by;
    r.values = f64("gain.npy", {4}, {1, 2, 3, 4}); task::add_field(r); }
  { task::AddFieldRequest r; r.dataset = ds; r.subject = "S1"; r.name = "recording"; r.manifold = "sensors x clock"; r.unit = "T"; r.created_by = by;
    r.values = f64("recording.npy", {40}, std::vector<double>(40, 1.0)); task::add_field(r); }

  auto subject = Dataset::open(ds)->subject("S1");
  fs::path pkg;
  for (const auto& e : fs::directory_iterator(ds)) if (e.path().extension() == ".zarr") pkg = e.path();
  Database db = Database::open_plain(pkg / kPackageDatabaseFile, false);
  const Mapped56 mapped = map_package_56(db, pkg, "state");
  ObjectStore store = ObjectStore::create(root / "store.sqlite");
  store.add_subject(mapped.subject_id, "S1");
  for (const auto& r : mapped.records) store.keep(r);
  const Lookup lookup = [&](const std::string& id) { return store.object(id); };
  const auto kept = [&](const std::string& old_id) { return *store.object(mapped.ids.at(old_id)); };

  for (const char* name : {"sensors", "clock"}) {
    const auto m = subject->manifold(name);
    const Json now = properties_of(kept(m->id()), lookup);
    for (const char* key : {"kind", "n_vertices", "n_edges", "n_faces", "n_volumes"}) {
      const bool same = now[key] == m->property(key);
      if (!same) std::fprintf(stderr, "%s.%s: store %s, schema 56 %s\n", name, key, now[key].dump().c_str(), m->property(key).dump().c_str());
      CHECK(same);
    }
  }
  for (const char* name : {"gain", "recording"}) {
    const auto f = subject->field(name);
    const Json now = properties_of(kept(f->id()), lookup);
    for (const char* key : {"value_type", "n_components", "unit", "data_type", "cell"}) {
      const bool same = now[key] == f->property(key);
      if (!same) std::fprintf(stderr, "%s.%s: store %s, schema 56 %s\n", name, key, now[key].dump().c_str(), f->property(key).dump().c_str());
      CHECK(same);
    }
  }
  // the recording's factors: the sensors, then the clock (the product is not an object)
  const Json rec = properties_of(kept(subject->field("recording")->id()), lookup);
  CHECK(rec["factors"] == Json::array({mapped.ids.at(subject->manifold("sensors")->id()), mapped.ids.at(subject->manifold("clock")->id())}));
  // the array row says what the file holds: a field on a product schema 56 wrote flat stays flat, and the converter is told
  CHECK(kept(subject->field("recording")->id()).arrays[0]["shape"] == Json::array({40}));
  bool told = false;
  for (const auto& n : mapped.notes) told = told || n.find("recording") != std::string::npos;
  CHECK(told);
  store.close();
  db.close();
  fs::remove_all(root);
  return nxrtest::finish("test_object_properties");
}
