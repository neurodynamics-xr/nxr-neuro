// A unit that fails after replacing a node leaves the subject as it was: the replaced node's rows AND arrays, and every node it did not touch (issue 475).
// A write whose rows the object store cannot keep (a complete row whose array is missing) is refused at its commit, naming the row; the store stays in
// use, the other objects still read, and a unit refused at its commit puts back the arrays its replace moved aside (issue 476)
// and removes the arrays of the nodes it made (issue 477), and those named only by a measurement row's array_path (issue 478).
#include <unistd.h>

#include <filesystem>

#include "check.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/subject_package.h"
#include "nxr/io/task/task.h"

using namespace nxr::io;
using namespace nxr::io::task;
namespace fs = std::filesystem;

namespace {
std::string code_of(const std::function<void()>& f, std::string* what = nullptr) {
  try { f(); } catch (const Error& e) { if (what) *what = e.what(); return e.code(); }
  return "";
}
}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() / ("nxr_io_test_unit_rollback_" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root);
  CreatePackageOptions opt;
  opt.home_dataset = "demo";
  std::string sensors;
  {
    DatasetWriter w = create_package(root / "S.nxr.zarr", "S", opt);
    SubjectWriter sub = SubjectWriter::open(w, "S");
    ManifoldSpec m;
    m.name = "sensors";
    m.path = "sensor/sensors";
    m.type = "points";
    m.n_vertices = 3;
    m.topology = {"none", 0, 3, std::nullopt, {}};
    sensors = sub.manifold(m);
    sub.complete();
  }
  DatasetWriter w = open_package_writer(root / "S.nxr.zarr");
  SubjectWriter sub = SubjectWriter::open(w, "S");
  Subject t = Subject::of(sub);
  const By by{"unit rollback test", Json::object()};
  FieldOut rest, spectra;
  std::string lags_id, rest_path, spectra_path, spectra_id;
  {   // a recording on sensors x time, and a field on a product of its own (sensors x sensors x a parameter line)
    Unit u = t.unit(by);
    LineOut time;
    time.name = "rest_time"; time.alt = "rest_time_alt"; time.n = 8; time.spacing = 0.01; time.unit = "s"; time.dimension = "time"; time.folder = "time"; time.cs_key = "clock";
    const std::string time_id = u.line(time);
    LineOut lags;
    lags.name = "lags"; lags.alt = "lags_alt"; lags.n = 2; lags.unit = "1"; lags.dimension = "lag"; lags.folder = "line"; lags.cs_key = "lags";
    lags_id = u.line(lags);
    rest.name = "rest"; rest.output = "recording"; rest.kind = "recording"; rest.manifold_id = u.product(ProductOut{{sensors, time_id}, std::nullopt});
    rest.data.shape = {3, 8}; rest.data.f32.assign(24, 1.5f);
    u.field(rest);
    rest_path = u.path_of(rest);
    spectra.name = "spectra"; spectra.output = "spectra"; spectra.kind = "map"; spectra.manifold_id = u.product(ProductOut{{sensors, sensors, lags_id}, std::nullopt});
    spectra.data.shape = {3, 3, 2}; spectra.data.f32.assign(18, 2.5f);
    spectra_id = u.field(spectra);
    spectra_path = u.path_of(spectra);
    u.commit();
  }
  const auto readable = [&](const std::string& path) { return sub.store().exists(path + "/zarr.json"); };
  CHECK(readable(rest_path));
  CHECK(readable(spectra_path));
  {   // replace the field (its product goes with it), then store it on the removed product's id (a stale id): refused, the unit rolls back
    Unit u = t.unit(by);
    u.replace(Cls::field, spectra_path, true, "the spectra");
    FieldOut stale = spectra;
    CHECK(code_of([&] { u.field(stale); }) != std::string());
  }
  CHECK(t.at_path(Cls::field, spectra_path).has_value());
  CHECK(readable(spectra_path));
  CHECK(readable(rest_path));
  {
    Unit u = t.unit(by);
    u.write_measurements(Json::array());
    u.commit();
  }
  CHECK(!fs::exists(root / "S.nxr.zarr" / "store.sqlite.stale"));
  {
    auto d = classes::Dataset::open(root / "S.nxr.zarr");
    auto s = d->subject("S");
    CHECK(s->field("rest")->array("values")->shape() == (std::vector<std::int64_t>{3, 8}));
  }
  {   // replace the field (its product goes with it), then a store that is refused: the unit rolls back
    Unit u = t.unit(by);
    u.replace(Cls::field, spectra_path, true, "the spectra");
    FieldOut wrong = spectra;
    wrong.manifold_id = u.product(ProductOut{{sensors, sensors, lags_id}, std::nullopt});
    wrong.data.shape = {5};
    CHECK_EQ(code_of([&] { u.field(wrong); }), std::string(code::invalid_argument));
  }   // destroyed without commit: rolled back
  const auto after = t.at_path(Cls::field, spectra_path);
  CHECK(after.has_value() && after->id == spectra_id);   // the replaced field's row is back
  CHECK(readable(spectra_path));                          // and its array
  CHECK(readable(rest_path));                                   // the recording was not touched
  {   // the next unit in the same process reads and replaces as usual
    Unit u = t.unit(by);
    u.replace(Cls::field, spectra_path, true, "the spectra");
    spectra.manifold_id = u.product(ProductOut{{sensors, sensors, lags_id}, std::nullopt});
    u.field(spectra);
    u.commit();
  }
  CHECK(readable(spectra_path));
  CHECK(readable(rest_path));
  const fs::path stale = root / "S.nxr.zarr" / "store.sqlite.stale";
  {   // a unit whose commit is refused after its composition completed: replace the spectra, then lose the new array before the commit
    Unit u = t.unit(by);
    u.replace(Cls::field, spectra_path, true, "the spectra");
    FieldOut again = spectra;
    again.manifold_id = u.product(ProductOut{{sensors, sensors, lags_id}, std::nullopt});
    u.field(again);
    sub.store().erase_prefix(u.path_of(again));
    std::string what;
    CHECK_EQ(code_of([&] { u.commit(); }, &what), std::string(code::invalid_argument));
    CHECK(what.find("refused") != std::string::npos);
  }
  CHECK(readable(spectra_path));                          // the moved-aside arrays are back
  CHECK(t.at_path(Cls::field, spectra_path).has_value());
  CHECK(!fs::exists(stale));
  std::string extra_id, extra_path;
  {   // one bad row outside a unit: a field whose array is gone, written again
    Unit u = t.unit(by);
    FieldOut extra = rest;
    extra.name = "extra"; extra.output = "extra";
    extra_id = u.field(extra);
    extra_path = u.path_of(extra);
    u.commit();
  }
  sub.store().erase_prefix(extra_path);
  std::string what;
  CHECK_EQ(code_of([&] { w.db().tx([&] { w.db().execute("UPDATE field SET modified_utc = modified_utc WHERE id = ?", {extra_id}); }); }, &what), std::string(code::invalid_argument));
  CHECK(what.find(extra_id) != std::string::npos);        // the failing row is named
  CHECK(!fs::exists(stale));                              // the store is not set aside
  CHECK(fs::exists(root / "S.nxr.zarr" / "store.sqlite"));
  {   // and the next write is kept as usual
    Unit u = t.unit(by);
    u.write_measurements(Json::array());
    u.commit();
  }
  CHECK(!fs::exists(stale));
  std::string made_path;
  {   // a unit that makes a new field, then a second one whose array is lost before the commit: refused, and the new field's array goes too (issue 477)
    Unit u = t.unit(by);
    FieldOut made = rest;
    made.name = "made"; made.output = "made";
    u.field(made);
    made_path = u.path_of(made);
    FieldOut lost = rest;
    lost.name = "lost"; lost.output = "lost";
    u.field(lost);
    sub.store().erase_prefix(u.path_of(lost));
    CHECK(readable(made_path));
    CHECK_EQ(code_of([&] { u.commit(); }), std::string(code::invalid_argument));
  }
  CHECK(!t.at_path(Cls::field, made_path).has_value());   // no row
  CHECK(!sub.store().exists_prefix(made_path));            // and no array left behind
  CHECK(!fs::exists(stale));
  {   // a unit that stores a measurement with an array (a node of no path of its own: only the row names it), then is refused at its commit: no array is left (issue 478)
    std::string measured_prefix;
    {
      Unit u = t.unit(by);
      SelectionOut part;
      part.name = "halves"; part.output = "halves"; part.type = "partition"; part.manifold_id = sensors;
      part.member_of = {0, 1, 1};
      const std::string part_id = u.selection(part);
      u.commit();
      MeasurementOut mo;
      mo.output = "measured"; mo.selection_id = part_id; mo.of_field_id = ""; mo.path = "measurements/rollback_halves";
      MeasurementOut::Measure x;
      x.measure = "size"; x.unit = "1"; x.values.shape = {2}; x.values.f64 = {1.0, 2.0};
      mo.measures.push_back(x);
      Unit v = t.unit(by);
      CHECK_EQ(v.measurements(mo), std::int64_t(1));
      measured_prefix = "measurements/rollback_halves/size";
      CHECK(sub.store().exists_prefix(measured_prefix));   // written
      FieldOut lost = rest;
      lost.name = "lost_again"; lost.output = "lost_again";
      v.field(lost);
      sub.store().erase_prefix(v.path_of(lost));
      CHECK_EQ(code_of([&] { v.commit(); }), std::string(code::invalid_argument));
    }
    CHECK(!sub.store().exists_prefix(measured_prefix));                  // no array left behind
    CHECK(!w.db().one("SELECT 1 FROM selection_measurement WHERE array_path LIKE ?", {Value(measured_prefix + "%")}).has_value());   // and no row names it
  }
  {   // the other objects still read through the store
    auto d = classes::Dataset::open(root / "S.nxr.zarr");
    auto s = d->subject("S");
    CHECK(s->field("rest")->array("values")->shape() == (std::vector<std::int64_t>{3, 8}));
    CHECK(s->field("spectra")->array("values")->shape() == (std::vector<std::int64_t>{3, 3, 2}));
  }
  fs::remove_all(root);
  return nxrtest::finish("unit_rollback");
}
