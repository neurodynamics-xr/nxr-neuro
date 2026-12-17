// A schema-56 statistic is a FIELD in the object store, on the product of the manifolds its axes are, with what its row said of how it was made in its
// import_source's `made_as`; and manifolds of equal content are one object carrying every name. Two statistics on two points manifolds with identical
// positions (and one shared manifold) give one axis manifold and two fields; a statistic whose array does not match its axes is left out with a note;
// the writers keep the store current: a statistic written is a field after the close, a statistic deleted loses its name. Synthetic only.
#include <unistd.h>

#include <cstring>
#include <filesystem>

#include "check.h"
#include "nxr/io/database.h"
#include "nxr/io/object_store.h"
#include "nxr/io/store_from_56.h"
#include "nxr/io/subject_package.h"
#include "nxr/io/task/commands.h"

using namespace nxr::io;
namespace fs = std::filesystem;

namespace {
task::ArrayInput f64(const std::string& name, std::vector<std::int64_t> shape, const std::vector<double>& v) {
  std::vector<std::uint8_t> bytes(v.size() * sizeof(double));
  std::memcpy(bytes.data(), v.data(), bytes.size());
  return task::ArrayInput::memory(name, "float64", std::move(shape), std::move(bytes));
}
}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() / ("nxr_io_store_statistics_" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root);
  const std::string ds = (root / "demo").string(), by = "test_store_statistics";
  task::create_dataset({.dataset = ds, .created_by = by});
  task::create_subject({.dataset = ds, .name = "S1", .created_by = by});
  fs::path pkg;
  for (const auto& e : fs::directory_iterator(ds)) if (e.path().extension() == ".zarr") pkg = e.path();

  const auto points = [&](const std::string& name, const std::vector<double>& xyz) {
    task::AddPointsRequest r; r.dataset = ds; r.subject = "S1"; r.name = name; r.created_by = by;
    r.positions = f64(name + ".npy", {static_cast<std::int64_t>(xyz.size() / 3), 3}, xyz); task::add_points(r);
  };
  points("chunks a", {0, 0, 0, 1, 0, 0, 2, 0, 0});   // two time axes with the same points
  points("chunks b", {0, 0, 0, 1, 0, 0, 2, 0, 0});
  points("sensors", {0, 0, 0, 0, 1, 0});
  { task::AddFieldRequest r; r.dataset = ds; r.subject = "S1"; r.name = "gain"; r.manifold = "sensors"; r.unit = "1"; r.created_by = by;
    r.values = f64("gain.npy", {2}, {1, 2}); task::add_field(r); }
  const auto statistic = [&](const std::string& name, const std::string& time, bool of_gain) {
    task::AddStatisticRequest r; r.dataset = ds; r.subject = "S1"; r.name = name; r.measure = "power"; r.method = "mean"; r.unit = "T^2"; r.created_by = by;
    r.axes = {"chunk:" + time, "channel:sensors"};
    if (of_gain) r.of_field = "gain";
    r.values = f64(name + ".npy", {3, 2}, {1, 2, 3, 4, 5, 6}); task::add_statistic(r);
  };
  statistic("power a", "chunks a", true);
  statistic("power b", "chunks b", false);
  statistic("power c", "chunks a", false);
  { task::AddStatisticRequest r; r.dataset = ds; r.subject = "S1"; r.name = "sensors"; r.measure = "power"; r.method = "mean"; r.created_by = by;   // named as a manifold
    r.axes = {"channel:sensors"}; r.values = f64("named.npy", {2}, {1, 2}); task::add_statistic(r); }

  // the writers kept the store: the two time axes are one object, the statistics are fields
  std::string subject_id;
  {
    ObjectStore kept = ObjectStore::open(pkg / "store.sqlite", true);
    subject_id = text(*kept.database().one("SELECT id FROM subject LIMIT 1"), "id");
    const RefScope scope{subject_id, ""};
    CHECK(kept.resolve(scope, "chunks a") && kept.resolve(scope, "chunks a") == kept.resolve(scope, "chunks b"));
    CHECK(kept.resolve(scope, "chunks a positions") == kept.resolve(scope, "chunks b positions"));
    const auto a = kept.resolve(scope, "power a");
    CHECK(a && kept.object(*a)->cls == "field");
    if (a) {
      const Json src = Json::parse(text(*kept.database().one("SELECT import_source FROM object WHERE id = ?", {V(*a)}), "import_source"));
      CHECK(src["made_as"]["measure"] == "power" && src["made_as"]["method"] == "mean" && src["made_as"]["of_field"] == *kept.resolve(scope, "gain"));
    }
  }
  task::delete_subject({.dataset = ds, .subject = "S1", .node = std::string("statistic:power b"), .created_by = by});
  {
    ObjectStore kept = ObjectStore::open(pkg / "store.sqlite", true);
    CHECK(!kept.resolve(RefScope{subject_id, ""}, "power b").has_value());   // the deleted statistic's name is gone
    CHECK(kept.resolve(RefScope{subject_id, ""}, "power a").has_value());
    CHECK(kept.object(*kept.resolve(RefScope{subject_id, ""}, "sensors"))->cls == "manifold" && kept.resolve(RefScope{subject_id, ""}, "sensors (statistic)"));
  }
  {   // a statistic whose array does not match its axes (here its axis claims 2 chunks on a manifold of 3)
    Database db = Database::open_plain(pkg / kPackageDatabaseFile, false);
    db.execute("UPDATE statistic SET axes_json = json_set(axes_json, '$[0].size', 2) WHERE name = 'power c'");
  }

  // a full conversion
  Database db = Database::open_plain(pkg / kPackageDatabaseFile, false, true);
  const Mapped56 m = map_package_56(db, pkg);
  const auto named = [&](const std::string& name) -> std::string {
    for (const auto& [scope, n, id] : m.refs) if (n == name) return id;
    return "";
  };
  const auto record = [&](const std::string& id) -> const ObjectRecord* {
    for (const auto& r : m.records) if (r.id() == id) return &r;
    return nullptr;
  };
  const std::string time = named("chunks a"), sensors = named("sensors");
  CHECK(!time.empty() && time == named("chunks b") && time != sensors);
  CHECK(!named("chunks a positions").empty() && named("chunks a positions") == named("chunks b positions"));
  std::size_t manifolds = 0;
  for (const auto& r : m.records) manifolds += r.cls == "manifold" && r.source && r.source->path.rfind("coordinate system", 0) != 0;
  CHECK_EQ(manifolds, std::size_t(2));   // one time axis, the sensors
  const ObjectRecord* a = record(named("power a"));
  CHECK(a && a->cls == "field" && a->factors.size() == 2 && a->factors[0]["manifold_id"] == time && a->factors[1]["manifold_id"] == sensors &&
        a->arrays[0]["shape"] == Json::array({3, 2}) && a->type["unit"] == "T^2");
  CHECK(a && a->source->made_as["measure"] == "power" && a->source->made_as["method"] == "mean" && a->source->made_as["of_field"] == named("gain"));
  const ObjectRecord* renamed = record(named("sensors (statistic)"));   // the manifold keeps its name
  CHECK(renamed && renamed->cls == "field" && renamed->factors.size() == 1 && renamed->factors[0]["manifold_id"] == sensors);
  CHECK(named("power b").empty());   // deleted above
  CHECK(named("power c").empty());
  bool noted = false;
  for (const auto& n : m.notes) noted = noted || (n.rfind("power c:", 0) == 0 && n.find("left out") != std::string::npos);
  CHECK(noted);
  db.close();
  fs::remove_all(root);
  return nxrtest::finish("test_store_statistics");
}
