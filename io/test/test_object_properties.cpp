// An object's attributes from the store (nxr/io/classes/object_properties.h) equal what the class layer reads from schema 56 for the same package:
// points, a line, a field on points, a field on a product of points and a line. Synthetic only.
#include <unistd.h>

#include <cstdlib>
#include <cstring>
#include <map>
#include <chrono>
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
  { task::AddSelectionRequest r; r.dataset = ds; r.subject = "S1"; r.name = "front"; r.manifold = "sensors"; r.type = "indices"; r.created_by = by;
    r.indices = i64("front.npy", {2}, {0, 1}); task::add_selection(r); }
  { task::AddSelectionRequest r; r.dataset = ds; r.subject = "S1"; r.name = "sides"; r.manifold = "sensors"; r.type = "partition"; r.created_by = by;
    r.members = i64("sides.npy", {4}, {0, 0, 1, 1}); r.entries = {"left", "right"}; task::add_selection(r); }
  { task::AddSelectionRequest r; r.dataset = ds; r.subject = "S1"; r.name = "events"; r.manifold = "clock"; r.type = "spans"; r.created_by = by;
    r.spans = f64("events.npy", {2, 3}, {0.01, 0.03, 1, 0.05, 0.08, 2}); task::add_selection(r); }
  { task::AddMeasurementsRequest r; r.dataset = ds; r.subject = "S1"; r.selection = "sides"; r.created_by = by;
    r.measure_arrays = {{"power", f64("power.npy", {2}, {3, 7})}}; task::add_measurements(r); }
  { task::AddOperatorRequest r; r.dataset = ds; r.subject = "S1"; r.name = "mix"; r.kind = "projector"; r.from_manifold = "sensors"; r.to_manifold = "sensors";
    r.created_by = by; r.values = f64("mix.npy", {4, 4}, std::vector<double>(16, 0.25)); task::add_operator(r); }
  { task::AddOperatorRequest r; r.dataset = ds; r.subject = "S1"; r.name = "pick"; r.kind = "registration"; r.from_manifold = "sensors"; r.to_manifold = "sensors";
    r.created_by = by; r.data = f64("data.npy", {2}, {1, 1}); r.indices = i64("indices.npy", {2}, {0, 3});
    r.indptr = i64("indptr.npy", {5}, {0, 1, 1, 1, 2}); task::add_operator(r); }

  auto subject = Dataset::open(ds)->subject("S1");
  fs::path pkg;
  for (const auto& e : fs::directory_iterator(ds)) if (e.path().extension() == ".zarr") pkg = e.path();
  Database db = Database::open_plain(pkg / kPackageDatabaseFile, false);
  const Mapped56 mapped = map_package_56(db, pkg);
  ObjectStore store = ObjectStore::create(root / "store.sqlite");
  store.add_subject(mapped.subject_id, "S1");
  for (const auto& r : mapped.records) store.keep(r);
  const auto kept = [&](const std::string& old_id) { return *store.object(mapped.ids.at(old_id)); };

  for (const char* name : {"sensors", "clock"}) {
    const auto m = subject->manifold(name);
    const Json now = properties_of(store.database(), mapped.ids.at(m->id()));
    for (const char* key : {"kind", "n_vertices", "n_edges", "n_faces", "n_volumes", "origin", "spacing", "rate", "names"}) {
      const bool same = now[key] == m->property(key);
      if (!same) std::fprintf(stderr, "%s.%s: store %s, schema 56 %s\n", name, key, now[key].dump().c_str(), m->property(key).dump().c_str());
      CHECK(same);
    }
  }
  for (const char* name : {"gain", "recording"}) {
    const auto f = subject->field(name);
    const Json now = properties_of(store.database(), mapped.ids.at(f->id()));
    for (const char* key : {"value_type", "n_components", "unit", "data_type", "cell", "rate", "n_samples", "n_channels"}) {
      const bool same = now[key] == f->property(key);
      if (!same) std::fprintf(stderr, "%s.%s: store %s, schema 56 %s\n", name, key, now[key].dump().c_str(), f->property(key).dump().c_str());
      CHECK(same);
    }
  }
  // a selection: a stored pick; a partition is an integer field whose values lie in its lookup table (a selection of its codes is their threshold)
  {
    const auto sel = subject->selection("front");
    const Json now = properties_of(store.database(), mapped.ids.at(sel->id()));
    CHECK(now["kind"] == "cells" && now["cell"] == "0" && now["n_elements"] == 2);
    CHECK(now["n_elements"] == sel->property("n_elements") && now["cell"] == sel->property("cell"));
    CHECK(now["manifold"] == mapped.ids.at(subject->manifold("sensors")->id()));
    const Json sides = properties_of(store.database(), mapped.ids.at(subject->selection("sides")->id()));
    CHECK(sides["class"] == "field" && sides["value_structure"].is_null() && !sides["values_in"].is_null());
    CHECK(sides["names"] == Json::array({"left", "right"}));   // a labelling's code names: its lookup table's point labels
    const auto regions = properties_of(store.database(), sides["values_in"].get<std::string>());
    CHECK(regions["kind"] == "points" && regions["n_vertices"] == 2);
    CHECK(store.object(sides["values_in"].get<std::string>())->labels.size() == 2);
    // events found from data: a selection kept by its [start, stop, code] rows (cut around centres)
    const Json events = properties_of(store.database(), mapped.ids.at(subject->selection("events")->id()));
    CHECK(events["kind"] == "centres" && events["n_centres"] == 2);
    // a result per part is a field on the parts (here the lookup table): one value a code
    std::optional<std::string> power;
    for (const auto& [scope, name, id] : mapped.refs) if (name == "sides/power") power = id;
    CHECK(power.has_value());
    if (power) {
      const auto kept = store.object(*power);
      CHECK(kept->cls == "field" && kept->factors.size() == 1 && kept->factors[0]["manifold_id"] == sides["values_in"]);
    }
  }
  // operators: the matrix's layout and size and the two ends, as schema 56 reads them; the kind names the library row
  for (const char* name : {"mix", "pick"}) {
    const auto op = subject->operator_(name);
    const Json now = properties_of(store.database(), mapped.ids.at(op->id()));
    // the store's key, schema 56's (an operator's in and out ends were its from and to)
    for (const auto& [key, key56] : std::vector<std::pair<const char*, const char*>>{
             {"kind", "kind"}, {"layout", "layout"}, {"data_type", "data_type"}, {"in_cell", "from_cell"}, {"out_cell", "to_cell"}, {"nnz", "nnz"}}) {
      const bool same = now[key] == op->property(key56);
      if (!same) std::fprintf(stderr, "%s.%s: store %s, schema 56 %s\n", name, key, now[key].dump().c_str(), op->property(key56).dump().c_str());
      CHECK(same);
    }
    CHECK(now["linearity"] == "linear" && now["in_manifold"] == mapped.ids.at(subject->manifold("sensors")->id()));
  }
  CHECK(properties_of(store.database(), mapped.ids.at(subject->operator_("mix")->id()))["n_rows"] == 4);
  CHECK(properties_of(store.database(), mapped.ids.at(subject->operator_("mix")->id()))["linear"] == true);
  CHECK(properties_of(store.database(), mapped.ids.at(subject->field("recording")->id()))["shape"] == Json::array({40}));
  CHECK(properties_of(store.database(), mapped.ids.at(subject->operator_("mix")->id()))["library_id"] == "L-E11");
  // #387: the declaration's name is `library_name`; `name` stays the name the operator was stored under
  CHECK(!properties_of(store.database(), mapped.ids.at(subject->operator_("mix")->id())).contains("name"));
  CHECK(properties_of(store.database(), mapped.ids.at(subject->operator_("mix")->id()))["library_name"].is_string());
  CHECK(subject->operator_("mix")->property("name") == "mix");
  CHECK(properties_of(store.database(), mapped.ids.at(subject->operator_("pick")->id()))["toolbox"] == "anatomy");   // its declaration's (L-M19)

  // the recording's factors: the sensors, then the clock (the product is not an object)
  const Json rec = properties_of(store.database(), mapped.ids.at(subject->field("recording")->id()));
  CHECK(rec["factors"] == Json::array({mapped.ids.at(subject->manifold("sensors")->id()), mapped.ids.at(subject->manifold("clock")->id())}));
  // the array row says what the file holds: a field on a product schema 56 wrote flat stays flat, and the converter is told
  CHECK(kept(subject->field("recording")->id()).arrays[0]["shape"] == Json::array({40}));
  bool told = false;
  for (const auto& n : mapped.notes) told = told || n.find("recording") != std::string::npos;
  CHECK(told);
  store.close();
  db.close();

  // on the real-data fixture, when one is named (NXR_FIXTURE_DATASET): one subject's package mapped read-only, every object kept and its attributes read
  if (const char* fixture = std::getenv("NXR_FIXTURE_DATASET")) {
    fs::path first;
    for (const auto& e : fs::directory_iterator(fixture))
      if (e.path().extension() == ".zarr" && e.path().filename().string()[0] != '@' && (first.empty() || e.path() < first)) first = e.path();
    if (!first.empty()) {
      Database real = Database::open_plain(first / kPackageDatabaseFile, false, true);
      const auto t0 = std::chrono::steady_clock::now();
      const Mapped56 m = map_package_56(real, first);
      const auto t1 = std::chrono::steady_clock::now();
      ObjectStore s = ObjectStore::create(root / "fixture.sqlite");
      s.add_subject(m.subject_id, "fixture");
      std::map<std::string, int> by_class;
      for (const auto& r : m.records) {
        s.keep(r);
        ++by_class[r.cls];
      }
      const auto t2 = std::chrono::steady_clock::now();
      std::fprintf(stderr, "fixture: mapped in %.2f s, kept in %.2f s\n", std::chrono::duration<double>(t1 - t0).count(), std::chrono::duration<double>(t2 - t1).count());
      if (fs::exists(first / "store.sqlite")) {   // what a writer pays: one field's row mapped against the package's kept store
        const ObjectStore kept = ObjectStore::open(first / "store.sqlite", true);
        const auto one = real.one("SELECT id FROM field WHERE status = 'complete' ORDER BY created_utc DESC LIMIT 1");
        const auto t3 = std::chrono::steady_clock::now();
        const Mapped56 incremental = map_rows_56(real, first, {text(*one, "id")}, kept);
        const auto t4 = std::chrono::steady_clock::now();
        CHECK_EQ(incremental.records.size(), std::size_t(1));
        CHECK(kept.object(incremental.records[0].id()).has_value());   // the same object the conversion kept
        std::fprintf(stderr, "fixture: one row mapped against the kept store in %.1f ms\n", 1000 * std::chrono::duration<double>(t4 - t3).count());
        // every object's attributes, computed from its rows (properties_of)
        std::size_t read = 0, timed = 0;
        const auto t5 = std::chrono::steady_clock::now();
        for (const auto& r : kept.database().all("SELECT id FROM object WHERE class IN ('manifold', 'field', 'selection', 'operator')")) {
          const Json p = properties_of(kept.database(), text(r, "id"));
          ++read;
          if (p.contains("rate") && !p.at("rate").is_null()) ++timed;   // operators and selections have no rate
        }
        const auto t6 = std::chrono::steady_clock::now();
        CHECK(timed > 0);   // the recordings and their time lines
        std::fprintf(stderr, "fixture: attributes of %zu objects in %.0f ms (%zu with a rate)\n", read, 1000 * std::chrono::duration<double>(t6 - t5).count(), timed);
      }
      int read = 0;
      for (const auto& r : m.records) read += properties_of(s.database(), r.id()).contains("class");
      CHECK_EQ(read, static_cast<int>(m.records.size()));
      std::fprintf(stderr, "fixture: %zu records (", m.records.size());
      for (const auto& [c, n] : by_class) std::fprintf(stderr, "%s %d ", c.c_str(), n);
      std::fprintf(stderr, "), %zu schema-56 rows mapped, %zu notes\n", m.ids.size(), m.notes.size());
      for (const auto& n : m.notes) std::fprintf(stderr, "  note: %s\n", n.c_str());
      s.close();
      real.close();
    }
  }
  fs::remove_all(root);
  return nxrtest::finish("test_object_properties");
}
