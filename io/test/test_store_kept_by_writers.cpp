// The writers keep the object store current: every write through the commands keeps its objects in the package's store (store.sqlite) as it goes,
// mapping only the rows it wrote, and the store then holds exactly what a fresh full conversion of the package gives: the same objects, the same names
// and the same grids. Written in several steps (a field on a manifold kept earlier, a partition and then its measurement), then deleted from (a
// field, a measurement): a deleted node loses its names in the store (its object stays: the store is immutable). Synthetic only.
#include <unistd.h>

#include <cstring>
#include <filesystem>
#include <set>

#include "check.h"
#include "nxr/io/database.h"
#include "nxr/io/object_store.h"
#include "nxr/io/store_from_56.h"
#include "nxr/io/subject_package.h"
#include "nxr/io/task/commands.h"

using namespace nxr::io;
namespace fs = std::filesystem;

namespace {
task::ArrayInput i64(const std::string& name, std::vector<std::int64_t> shape, const std::vector<std::int64_t>& v) {
  std::vector<std::uint8_t> bytes(v.size() * sizeof(std::int64_t));
  std::memcpy(bytes.data(), v.data(), bytes.size());
  return task::ArrayInput::memory(name, "int64", std::move(shape), std::move(bytes));
}
task::ArrayInput f64(const std::string& name, std::vector<std::int64_t> shape, const std::vector<double>& v) {
  std::vector<std::uint8_t> bytes(v.size() * sizeof(double));
  std::memcpy(bytes.data(), v.data(), bytes.size());
  return task::ArrayInput::memory(name, "float64", std::move(shape), std::move(bytes));
}
std::set<std::string> rows(const Database& db, const std::string& sql) {
  std::set<std::string> out;
  for (const auto& r : db.all(sql)) {
    std::string line;
    for (const auto& [k, v] : r) line += k + "=" + (std::holds_alternative<std::string>(v) ? std::get<std::string>(v) : std::holds_alternative<std::int64_t>(v) ? std::to_string(std::get<std::int64_t>(v)) : std::string("-")) + ";";
    out.insert(line);
  }
  return out;
}
}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() / ("nxr_io_store_kept_by_writers_" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root);
  const std::string ds = (root / "demo").string(), by = "test_store_kept_by_writers";
  task::create_dataset({.dataset = ds, .created_by = by});
  task::create_subject({.dataset = ds, .name = "S1", .created_by = by});
  fs::path pkg;
  for (const auto& e : fs::directory_iterator(ds)) if (e.path().extension() == ".zarr") pkg = e.path();
  CHECK(fs::is_regular_file(pkg / "store.sqlite"));   // a new package has its store from the start

  { task::AddPointsRequest r; r.dataset = ds; r.subject = "S1"; r.name = "sensors"; r.created_by = by;
    r.positions = f64("positions.npy", {4, 3}, {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1}); task::add_points(r); }
  { task::AddLineRequest r; r.dataset = ds; r.subject = "S1"; r.name = "clock"; r.n = 10; r.spacing = 0.01; r.unit = "s"; r.created_by = by; task::add_line(r); }
  { task::AddFieldRequest r; r.dataset = ds; r.subject = "S1"; r.name = "gain"; r.manifold = "sensors"; r.unit = "1"; r.created_by = by;
    r.values = f64("gain.npy", {4}, {1, 2, 3, 4}); task::add_field(r); }
  { task::AddSelectionRequest r; r.dataset = ds; r.subject = "S1"; r.name = "sides"; r.manifold = "sensors"; r.type = "partition"; r.created_by = by;
    r.members = i64("sides.npy", {4}, {0, 0, 1, 1}); r.entries = {"left", "right"}; task::add_selection(r); }
  { task::AddMeasurementsRequest r; r.dataset = ds; r.subject = "S1"; r.selection = "sides"; r.created_by = by;   // on a partition kept earlier
    r.measure_arrays = {{"power", f64("power.npy", {2}, {3, 7})}}; task::add_measurements(r); }
  { task::AddProductRequest r; r.dataset = ds; r.subject = "S1"; r.name = "sensors x clock"; r.factors = {"sensors", "clock"}; r.created_by = by; task::add_product(r); }
  { task::AddFieldRequest r; r.dataset = ds; r.subject = "S1"; r.name = "recording"; r.manifold = "sensors x clock"; r.unit = "T"; r.created_by = by;
    r.values = f64("recording.npy", {40}, std::vector<double>(40, 1.0)); task::add_field(r); }
  { task::AddSelectionRequest r; r.dataset = ds; r.subject = "S1"; r.name = "events"; r.manifold = "clock"; r.type = "spans"; r.created_by = by;
    r.spans = f64("events.npy", {2, 3}, {0.01, 0.03, 1, 0.05, 0.08, 2}); task::add_selection(r); }
  { task::AddOperatorRequest r; r.dataset = ds; r.subject = "S1"; r.name = "mix"; r.kind = "projector"; r.from_manifold = "sensors"; r.to_manifold = "sensors";
    r.created_by = by; r.values = f64("mix.npy", {4, 4}, std::vector<double>(16, 0.25)); task::add_operator(r); }
  task::delete_subject({.dataset = ds, .subject = "S1", .node = std::string("field:gain"), .created_by = by});
  task::delete_subject({.dataset = ds, .subject = "S1", .node = std::string("measurement:sides:power"), .created_by = by});

  // a fresh full conversion of the same package, into another store
  {
    Database db = Database::open_plain(pkg / kPackageDatabaseFile, false, true);
    const Mapped56 full = map_package_56(db, pkg);
    ObjectStore fresh = ObjectStore::create(root / "fresh.sqlite");
    keep_mapped(fresh, full, db);
    fresh.close();
  }
  Database kept = Database::open_plain(pkg / "store.sqlite", false, true);
  Database fresh = Database::open_plain(root / "fresh.sqlite", false, true);
  const auto same = [&](const std::string& sql) {
    const auto a = rows(kept, sql), b = rows(fresh, sql);
    CHECK(!b.empty());
    CHECK(a == b);
    if (a != b) {
      for (const auto& x : a) if (!b.count(x)) std::fprintf(stderr, "  only kept: %s\n", x.c_str());
      for (const auto& x : b) if (!a.count(x)) std::fprintf(stderr, "  only fresh: %s\n", x.c_str());
    }
  };
  const std::string live = "(SELECT object_id FROM ref UNION SELECT object_id FROM from_56 WHERE object_id IS NOT NULL)";
  same("SELECT id, class FROM object WHERE id IN " + live);
  same("SELECT subject_id, acquisition_id, name, object_id FROM ref");
  same("SELECT row_id, object_id FROM from_56");
  same("SELECT manifold_id, kind, depth FROM grid UNION ALL SELECT 'none', '', 0");
  same("SELECT object_id, position, manifold_id, degree FROM factor WHERE object_id IN " + live);
  same("SELECT object_id, part, path FROM array WHERE object_id IN " + live);
  CHECK(!kept.one("SELECT 1 FROM ref WHERE name = 'gain'").has_value());   // the deleted field's name is gone
  fs::remove_all(root);
  return nxrtest::finish("test_store_kept_by_writers");
}
