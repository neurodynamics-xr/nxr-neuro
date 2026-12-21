// The classes, step 1 (nxr/io/classes/classes.h) on a synthetic catalogue dataset made through the task commands: every class's properties and relations, one
// instance per id, a manifold and a selection made by a product (`made_by`, `product`, `factor`), and the refusals.
#include <unistd.h>

#include <cstring>
#include <filesystem>

#include "check.h"
#include "nxr/convert/synthetic.h"
#include "nxr/io/catalogue.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/selection_store.h"
#include "nxr/io/task/commands.h"

using namespace nxr::io;
using namespace nxr::io::classes;
namespace fs = std::filesystem;

namespace {
template <class F> std::string code_of(F f) { try { f(); } catch (const Error& e) { return e.code(); } return ""; }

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
template <class T> std::shared_ptr<T> as(const Related& r) { auto p = std::get_if<std::shared_ptr<T>>(&r); return p ? *p : nullptr; }
}  // namespace

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_classes_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const std::string ds = (root / "demo").string(), by = "test_classes";

  // a catalogue dataset: one subject, a sensor manifold of points, a time line, their product, fields, a partition, an operator
  task::create_dataset({.dataset = ds, .created_by = by});
  task::create_subject({.dataset = ds, .name = "S1", .created_by = by});
  { task::AddPointsRequest r; r.dataset = ds; r.subject = "S1"; r.name = "sensors"; r.created_by = by;
    r.positions = f64("positions.npy", {4, 3}, {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1}); task::add_points(r); }
  { task::AddLineRequest r; r.dataset = ds; r.subject = "S1"; r.name = "clock"; r.n = 10; r.spacing = 0.01; r.unit = "s"; r.created_by = by; task::add_line(r); }
  { task::AddProductRequest r; r.dataset = ds; r.subject = "S1"; r.name = "sensors x clock"; r.factors = {"sensors", "clock"}; r.created_by = by; task::add_product(r); }
  { task::AddFieldRequest r; r.dataset = ds; r.subject = "S1"; r.name = "gain"; r.manifold = "sensors"; r.unit = "1"; r.created_by = by;
    r.values = f64("gain.npy", {4}, {1, 2, 3, 4}); task::add_field(r); }
  { task::AddFieldRequest r; r.dataset = ds; r.subject = "S1"; r.name = "scaled"; r.manifold = "sensors"; r.derived_from = "gain"; r.created_by = by;
    r.values = f64("scaled.npy", {4}, {2, 4, 6, 8}); task::add_field(r); }
  { task::AddSelectionRequest r; r.dataset = ds; r.subject = "S1"; r.name = "halves"; r.manifold = "sensors"; r.type = "partition"; r.created_by = by;
    r.members = i32("members.npy", {0, 0, 1, 1}); r.entries = {"front", "back"}; task::add_selection(r); }
  { task::AddOperatorRequest r; r.dataset = ds; r.subject = "S1"; r.name = "mix"; r.from_manifold = "sensors"; r.to_manifold = "sensors"; r.created_by = by;
    r.values = f64("mix.npy", {4, 4}, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}); task::add_operator(r); }
  // a product of two selections (an elements grid of the sensors and the partition), written as the selection store writes one
  std::string halves_id, grid_id;
  {
    DatasetWriter w = open_subject_package(ds, "S1");
    SubjectWriter sub = SubjectWriter::open(w, "S1");
    const std::string sensors_id = text(*sub.db().one("SELECT id FROM manifold WHERE name = 'sensors'"), "id");
    halves_id = text(*sub.db().one("SELECT id FROM selection WHERE name = 'halves'"), "id");
    sub.compose([&] {
      selection::Description e;
      e.type = selection::Type::set;
      e.grid = selection::Grid{selection::Grid::Kind::elements, 4};
      selection::Placement ep;
      ep.name = "each sensor"; ep.manifold_id = sensors_id;
      grid_id = selection::save(sub, e, ep).id;
      selection::Description pd;
      pd.type = selection::Type::set;
      pd.factors.resize(2);
      pd.radices = {4, 2};
      selection::Placement pp;
      pp.name = "each sensor x halves"; pp.manifold_id = sensors_id;
      pp.factor_ids = {grid_id, halves_id};
      selection::save(sub, pd, pp);
    });
    w.close();
  }

  // ---- Dataset ----
  auto d = Dataset::open(ds);
  CHECK_EQ(d->property("name").get<std::string>(), std::string("demo"));
  CHECK(d->properties().contains("source_tool") && d->property("id").is_string());
  CHECK(std::holds_alternative<Json>(d->relation("datastore")));   // a row with no class
  CHECK_EQ(d->subjects().size(), std::size_t(1));
  auto s = d->subject("S1");
  CHECK(s == d->subject(s->id()) && s == d->subjects()[0]);     // one instance per id, by name or id
  CHECK_EQ(code_of([&] { d->subject("nobody"); }), std::string(code::not_found));
  CHECK_EQ(code_of([&] { Dataset::open(root / "nowhere"); }), std::string(code::not_found));

  // ---- Subject ----
  CHECK_EQ(s->property("kind").get<std::string>(), std::string("subject"));
  CHECK(as<Dataset>(s->relation("dataset")) == d);
  CHECK(std::holds_alternative<std::monostate>(s->relation("template")));
  CHECK_EQ(s->manifolds().size(), std::size_t(3));
  CHECK_EQ(code_of([&] { s->property("no such"); }), std::string(code::not_found));
  CHECK_EQ(code_of([&] { s->relation("no such"); }), std::string(code::not_found));

  // ---- Manifold ----
  auto sensors = s->manifold("sensors");
  CHECK(sensors == s->manifold(sensors->id()));                  // the same instance by name and by id
  CHECK(sensors->kind() == std::optional<std::string>("points") && sensors->property("kind") == "points");
  CHECK_EQ(sensors->property("n_vertices").get<std::int64_t>(), 4);
  CHECK(sensors->cells(0) == std::optional<std::int64_t>(4));
  CHECK_EQ(code_of([&] { sensors->cells(4); }), std::string(code::invalid_argument));
  CHECK(as<Subject>(sensors->relation("subject")) == s);
  CHECK(!sensors->made_by());
  CHECK_EQ(code_of([&] { factor(sensors); }), std::string(code::invalid_argument));
  auto clock = s->manifold("clock");
  CHECK(clock->property("form") == "closed_form" && clock->property("spacing") == 0.01 && clock->property("unit") == "s");
  CHECK(clock->property("topology_kind").is_string() && clock->property("rank") == 1);
  auto both = s->manifold("sensors x clock");
  CHECK(!both->kind() && both->property("kind").is_null());      // a product is how it was made, never a kind
  const auto made = both->made_by();
  CHECK(made && made->operation == "product" && made->of.size() == 2 && made->of[0] == sensors && made->of[1] == clock);
  CHECK(product({sensors, clock}) == both);
  CHECK((both->property("factors") == Json::array({sensors->id(), clock->id()})) && both->properties().contains("factors"));   // the factors are an attribute
  CHECK(sensors->property("factors").is_null() && clock->properties()["factors"].is_null());
  CHECK((factor(both) == std::vector<std::shared_ptr<Manifold>>{sensors, clock}));
  auto reversed = product({clock, sensors});   // the order is the product's: none is stored in this order, so a MADE product
  CHECK(!reversed->stored() && reversed != both && reversed->made_by()->of[0] == clock && reversed->property("n_vertices") == 40);
  CHECK(sensors->array("positions")->shape() == (std::vector<std::int64_t>{4, 3}) && !sensors->array("positions")->in_memory());   // a store source
  CHECK_EQ(code_of([&] { product({sensors}); }), std::string(code::invalid_argument));

  // ---- Field ----
  auto gain = s->field("gain");
  auto scaled = s->field("scaled");
  CHECK(as<Manifold>(gain->relation("manifold")) == sensors);
  CHECK(as<Field>(scaled->relation("derived_from")) == gain);
  CHECK(std::holds_alternative<std::monostate>(gain->relation("of_field")));
  CHECK(gain->property("value_type") == "scalar" && gain->property("layout") == "dense" && gain->property("unit") == "1");
  CHECK(gain->properties().contains("chunk_shape") && !gain->properties().contains("chunk_shape_json"));
  CHECK(s->field(gain->id()) == gain);
  {   // the parsed cell key and its count are properties: no array is read
    const auto cells = gain->property("cells");
    CHECK(cells["key"] == "0" && cells["stacked"] == false && cells["parts"].size() == 1 && cells["parts"][0]["rank"] == 0 && cells["parts"][0]["dual"] == false);
    CHECK(gain->property("n_values") == 4 && s->selection("halves")->property("cell_parts")["key"] == "0");
    auto mixer = s->operator_("mix");
    CHECK(mixer->property("from_cells")["key"] == "0" && mixer->property("n_to_values") == 4 && mixer->properties().contains("n_from_values"));
  }
  {   // a stored field's values through its store source, by region
    const auto src = gain->array("values");
    const auto bytes = src->read({1}, {3});
    double v[2];
    std::memcpy(v, bytes.data(), sizeof v);
    CHECK(src->dtype() == "float64" && v[0] == 2 && v[1] == 3);
    CHECK_EQ(code_of([&] { gain->array("faces"); }), std::string(code::not_found));
  }
  {   // MADE objects: a line, a field on a stored manifold (its subject the manifold's), a memory source read in place
    auto made_line = Manifold::line(8, 0.5, "s", 1.0, "made");
    CHECK(!made_line->stored() && made_line->property("measure") == 4.0 && made_line->property("bounding_box")["max"][0] == 4.5);
    std::vector<float> values{1, 2, 3, 4};
    const float* buffer = values.data();
    auto made = Field::made(sensors, memory_source(std::move(values), {4}), "made");
    CHECK(made->holder() == s && as<Manifold>(made->relation("manifold")) == sensors && made->array("values")->data() == buffer);
    CHECK(made->property("data_type") == "float32" && made->array_names() == std::vector<std::string>{"values"});
    CHECK_EQ(code_of([&] { Field::made(sensors, memory_source(std::vector<double>(3), {3})); }), std::string(code::invalid_argument));
    CHECK_EQ(code_of([&] { Manifold::line(0, 1.0); }), std::string(code::invalid_argument));
  }

  // ---- Selection ----
  auto halves = s->selection("halves");
  CHECK(as<Manifold>(halves->relation("manifold")) == sensors);
  CHECK(std::holds_alternative<Json>(halves->relation("dictionary")));   // a dictionary: a row with no class
  CHECK(!halves->made_by());
  auto joint = s->selection("each sensor x halves");
  const auto jm = joint->made_by();
  CHECK(jm && jm->of.size() == 2 && jm->of[0] == s->selection(grid_id) && jm->of[1] == halves && !jm->levels[0]);
  CHECK(product({s->selection(grid_id), halves}) == joint);
  CHECK((factor(joint) == std::vector<std::shared_ptr<Selection>>{s->selection(grid_id), halves}));
  CHECK_EQ(code_of([&] { factor(halves); }), std::string(code::invalid_argument));

  // ---- Operator ----
  auto mix = s->operator_("mix");
  CHECK(as<Manifold>(mix->relation("from_manifold")) == sensors && as<Manifold>(mix->relation("to_manifold")) == sensors);
  CHECK(mix->property("n_rows") == 4 && mix->property("layout") == "dense");
  CHECK_EQ(s->operators().size(), std::size_t(1));

  // ---- an id given by the maker is kept (an object made before it is stored keeps its id); one in use is refused; none given: a new one, as before ----
  {
    const std::string sid = "0190a0b0-0000-7000-8000-00000000c0de", fid = "0190a0b0-0000-7000-8000-00000000f1e1", oid = "0190a0b0-0000-7000-8000-0000000000ef";
    { task::AddSelectionRequest r; r.dataset = ds; r.subject = "S1"; r.name = "picked"; r.manifold = "sensors"; r.type = "indices"; r.created_by = by; r.id = sid;
      r.indices = i32("picked.npy", {1, 3}); CHECK_EQ(task::add_selection(r).result["id"].get<std::string>(), sid); }
    { task::AddFieldRequest r; r.dataset = ds; r.subject = "S1"; r.name = "kept"; r.manifold = "sensors"; r.created_by = by; r.id = fid;
      r.values = f64("kept.npy", {4}, {1, 1, 1, 1}); CHECK_EQ(task::add_field(r).result["id"].get<std::string>(), fid); }
    { task::AddOperatorRequest r; r.dataset = ds; r.subject = "S1"; r.name = "same"; r.from_manifold = "sensors"; r.to_manifold = "sensors"; r.created_by = by; r.id = oid;
      r.values = f64("same.npy", {4, 4}, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}); CHECK_EQ(task::add_operator(r).result["id"].get<std::string>(), oid); }
    bool refused = false;
    { task::AddSelectionRequest r; r.dataset = ds; r.subject = "S1"; r.name = "again"; r.manifold = "sensors"; r.type = "indices"; r.created_by = by; r.id = sid;
      r.indices = i32("again.npy", {0}); try { task::add_selection(r); } catch (const task::Refused&) { refused = true; } }
    CHECK(refused);
    std::string fresh;
    { task::AddSelectionRequest r; r.dataset = ds; r.subject = "S1"; r.name = "fresh"; r.manifold = "sensors"; r.type = "indices"; r.created_by = by;
      r.indices = i32("fresh.npy", {2}); fresh = task::add_selection(r).result["id"].get<std::string>(); }
    CHECK(fresh.size() == 36 && fresh[14] == '7' && fresh != sid);   // no id given: a new UUIDv7, as before
    auto s2 = Dataset::open(ds)->subject("S1");
    CHECK(s2->selection(sid)->name() == "picked" && s2->field(fid)->name() == "kept" && s2->operator_(oid)->name() == "same");
  }

  // an instance keeps its subject (and the subject its dataset) after the caller lets go of them; the map holds instances weakly
  auto kept = sensors;
  d.reset(); s.reset();
  CHECK(as<Subject>(kept->relation("subject")) != nullptr && kept->holder()->dataset_instance() != nullptr);

  // a recording's channels carry their names and units as attributes: the units are the `unit` family of the channels' labels set, read from rows
  {
    task::create_subject({.dataset = ds, .name = "S2", .created_by = by});
    {
      DatasetWriter w = open_subject_package(ds, "S2");
      SubjectWriter sub = SubjectWriter::open(w, "S2");
      nxr::convert::SyntheticRecording o;
      o.n_channels = 3; o.duration = 1;
      nxr::convert::create_synthetic(w, sub, o);
    }
    std::shared_ptr<Field> rec;
    for (const auto& f : Dataset::open(ds)->subject("S2")->fields()) if (f->property("n_channels") == 3) rec = f;
    CHECK(rec != nullptr);
    if (rec) {
      const auto channels = rec->channels();
      CHECK(channels->property("names").size() == 3);
      CHECK((channels->property("units") == Json::array({"V", "V", "V"})) && channels->properties().contains("units"));   // EEG in volts, one a channel
      CHECK(sensors->property("units").is_null());   // no labels stored: none
    }
  }
  return nxrtest::finish("test_classes");
}
