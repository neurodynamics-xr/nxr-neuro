// A schema-56 statistic is a FIELD in the object store, on the product of the manifolds its axes are, with what its row said of how it was made in its
// import_source's `made_as`; and manifolds of equal content are one object carrying every name. Two statistics on two points manifolds with identical
// positions (and one shared manifold) give one axis manifold and two fields; a statistic whose array does not match its axes is left out with a note;
// the writers keep the store current: a statistic written is a field after the close, a statistic deleted loses its name. Synthetic only.
#include <unistd.h>

#include <cstring>
#include <filesystem>
#include <map>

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
task::ArrayInput i32(const std::string& name, const std::vector<std::int32_t>& v) {
  std::vector<std::uint8_t> bytes(v.size() * sizeof(std::int32_t));
  std::memcpy(bytes.data(), v.data(), bytes.size());
  return task::ArrayInput::memory(name, "int32", {static_cast<std::int64_t>(v.size())}, std::move(bytes));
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

  // EVERY AXIS A SPACE: statistics written on stand-in manifolds, then their axes rewritten as schema 56 stated them
  { task::AddLineRequest r; r.dataset = ds; r.subject = "S1"; r.name = "freq"; r.n = 8; r.spacing = 0.5; r.unit = "Hz"; r.dimension = "frequency"; r.created_by = by;
    task::add_line(r); }
  { task::AddSelectionRequest r; r.dataset = ds; r.subject = "S1"; r.name = "picked"; r.manifold = "sensors"; r.type = "indices"; r.created_by = by;
    r.indices = i32("picked.npy", {0, 1}); task::add_selection(r); }
  points("three", {0, 0, 1, 0, 0, 2, 0, 0, 3});
  points("four", {0, 1, 1, 0, 1, 2, 0, 1, 3, 0, 1, 4});
  points("five", {0, 2, 1, 0, 2, 2, 0, 2, 3, 0, 2, 4, 0, 2, 5});
  const auto stat = [&](const std::string& name, std::vector<std::int64_t> shape, std::vector<std::string> axes) {
    std::int64_t n = 1;
    for (const auto x : shape) n *= x;
    task::AddStatisticRequest r; r.dataset = ds; r.subject = "S1"; r.name = name; r.measure = "power"; r.method = "mean"; r.created_by = by;
    r.axes = std::move(axes); r.values = f64(name + ".npy", shape, std::vector<double>(static_cast<std::size_t>(n), 1.0)); task::add_statistic(r);
  };
  stat("on pick", {2}, {"channel:sensors"});
  stat("range a", {3}, {"frequency:three"});
  stat("range b", {3}, {"frequency:three"});
  stat("listed a", {4}, {"frequency:four"});
  stat("listed b", {4}, {"frequency:four"});
  stat("channels", {2, 3}, {"channel:sensors", "measure:three"});
  stat("draws", {5}, {"draw:five"});
  stat("lost", {2}, {"atom:sensors"});
  {
    Database db = Database::open_plain(pkg / kPackageDatabaseFile, false);
    const auto id56 = [&](const std::string& table, const std::string& name) { return text(*db.one("SELECT id FROM " + table + " WHERE name = ?", {V(name)}), "id"); };
    const std::map<std::string, Json> axes{
        {"on pick", Json::array({{{"name", "channel"}, {"size", 2}, {"selection_id", id56("selection", "picked")}}})},
        {"range a", Json::array({{{"name", "frequency"}, {"size", 3}, {"unit", "Hz"}, {"manifold_id", id56("manifold", "freq")}, {"members", {2, 3, 4}}}})},
        {"range b", Json::array({{{"name", "frequency"}, {"size", 3}, {"unit", "Hz"}, {"manifold_id", id56("manifold", "freq")}, {"members", {2, 3, 4}}}})},
        {"listed a", Json::array({{{"name", "frequency"}, {"size", 4}, {"unit", "Hz"}, {"values", {1.0, 1.5, 2.0, 2.5}}}})},
        {"listed b", Json::array({{{"name", "frequency"}, {"size", 4}, {"unit", "Hz"}, {"values", {1.0, 1.5, 2.0, 2.5}}}})},
        {"channels", Json::array({{{"name", "channel"}, {"size", 2}, {"manifold_id", id56("manifold", "sensors")}}, {{"name", "measure"}, {"size", 3}, {"values", {"a", "b", "c"}}}})},
        {"draws", Json::array({{{"name", "draw"}, {"size", 5}}})},
        {"lost", Json::array({{{"name", "atom"}, {"size", 2}, {"manifold_id", "00000000-0000-7000-8000-000000000000"}}})}};
    for (const auto& [name, a] : axes) db.execute("UPDATE statistic SET axes_json = ? WHERE name = ?", {V(a.dump()), V(name)});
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
  CHECK_EQ(manifolds, std::size_t(8));   // one time axis, the sensors, freq and the stand-ins three, four, five; the listed line and the index line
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

  const auto field_on = [&](const std::string& name, std::size_t k = 0) -> const ObjectRecord* {   // the space a statistic's k-th factor is
    const ObjectRecord* f = record(named(name));
    return f && f->factors.size() > k ? record(f->factors[k]["manifold_id"].get<std::string>()) : nullptr;
  };
  // a selection axis: a stored pick's members (restriction to the selection)
  const ObjectRecord* members = field_on("on pick");
  CHECK(members && members->derivation && members->output == "members" && members->derivation->inputs.at("selection") == std::vector<std::string>{named("picked")} &&
        members->type["n0"] == 2);
  // a stated range: one Selection of the line's points 2..4, the field on its members; two statistics with that range share both
  const ObjectRecord* range = field_on("range a");
  CHECK(range && range == field_on("range b") && range->type["n0"] == 3 && range->type["n1"] == 2);
  const ObjectRecord* chosen = range && range->derivation ? record(range->derivation->inputs.at("selection").at(0)) : nullptr;
  CHECK(chosen && chosen->cls == "selection" && chosen->derivation->inputs.at("on") == std::vector<std::string>{named("freq")} &&
        chosen->derivation->parameters["first"] == 2 && chosen->derivation->parameters["count"] == 3);
  // listed regular values: one line, shared, named by the axis
  const ObjectRecord* listed = field_on("listed a");
  CHECK(listed && listed == field_on("listed b") && listed->type["n0"] == 4 && listed->source && listed->source->path.rfind("line ", 0) == 0 &&
        named("listed a/frequency") == listed->id());
  // the last axis of named values: the channels
  const ObjectRecord* channels = record(named("channels"));
  CHECK(channels && channels->factors.size() == 1 && channels->factors[0]["manifold_id"] == sensors && channels->type["n_components"] == 3 &&
        channels->source->made_as["components"] == Json::array({"a", "b", "c"}));
  // an index: a line of as many points, origin 0, spacing 1
  const ObjectRecord* draws = field_on("draws");
  CHECK(draws && draws->type["n0"] == 5 && draws->type["n1"] == 4 && named("draws/draw") == draws->id());
  // a manifold the package does not hold: left out, with its note
  bool lost = false;
  for (const auto& n : m.notes) lost = lost || (n.rfind("lost:", 0) == 0 && n.find("not in the package") != std::string::npos);
  CHECK(named("lost").empty() && lost);
  db.close();
  fs::remove_all(root);
  return nxrtest::finish("test_store_statistics");
}
