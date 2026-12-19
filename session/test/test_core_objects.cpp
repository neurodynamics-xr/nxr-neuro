// THE OTHER CLASSES MADE FROM THEIR PROPERTIES (nxr/io/classes/classes.h; nxr/session/objects.h), synthetic only:
//   1. made points, a complex field, a selection of cells, a labelling and spans; the selection algebra (union, intersection, difference, toggle) and its refusals;
//   2. a made operator (dense and CSR): its LinearOperator, applied to a field (a made field on its target);
//   3. made measurements of a labelling's members (given out of order);
//   4. all stored by the session under their ids, adopted, and read back from a fresh open with the same ids and values;
//   5. a recording's rate, samples and channels from the rows only (no array opened);
//   6. the stored eigenmodes as one object (`run eigensolve` on an icosphere): properties from rows only; the synthesis and analysis as the mode form, which
//      matches the stored eigenvectors' exact 0-form parts at unit vertex mass, with the constant first.
#include <unistd.h>

#include <cmath>
#include <complex>
#include <cstring>
#include <filesystem>

#include "check.h"
#include "mesh_helpers.h"
#include "run_definition.h"
#include "nxr/io/array_reader.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/task/commands.h"
#include "nxr/io/task/handle.h"
#include "nxr/io/writer.h"
#include "nxr/session/objects.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
namespace ss = nxr::session;
namespace fs = std::filesystem;
using nxr::io::Json;

namespace {
template <class T>
std::vector<T> values_of(const cl::ArraySource& a) {
  const auto b = a.read();
  std::vector<T> v(b.size() / sizeof(T));
  std::memcpy(v.data(), b.data(), b.size());
  return v;
}
template <class F>
bool refused(F&& f) {
  try { f(); } catch (const nxr::io::Error&) { return true; } catch (const std::invalid_argument&) { return true; }
  return false;
}
}  // namespace

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_core_objects_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const std::string ds = (root / "scratch").string();
  nxr::io::task::create_dataset({.dataset = ds, .created_by = "test_core_objects"});
  nxr::io::task::create_subject({.dataset = ds, .name = "S1", .created_by = "test_core_objects"});

  std::vector<double> V;
  std::vector<std::int32_t> F;
  icosphere(2, V, F);
  const auto nv = static_cast<std::int64_t>(V.size() / 3), nf = static_cast<std::int64_t>(F.size() / 3);
  auto sphere = cl::Manifold::surface(cl::memory_source(V, {nv, 3}), cl::memory_source(F, {nf, 3}), "sphere", nullptr, Json(), Json{{"name", "scs"}, {"unit", "m"}});

  // 1. made points, a complex field, cells, a labelling, spans; the algebra
  auto sensors = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, -1}, {4, 3}), "sensors", Json{{"name", "scs"}, {"unit", "m"}});
  CHECK(!sensors->stored() && sensors->kind() == std::optional<std::string>("points") && sensors->property("n_vertices") == 4 && sensors->cells(0) == 4);
  CHECK(refused([] { cl::Manifold::points(cl::memory_source(std::vector<double>(8), {4, 2})); }));
  // the frame's axes: filled for a known name (SCS is ALS), kept as given for any, none for an unknown name without them
  CHECK(sensors->property("coordinate_system")["axes"] == "ALS");
  const auto given_axes = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, -1}, {4, 3}), "own axes", Json{{"name", "device"}, {"unit", "m"}, {"axes", "RAS"}});
  CHECK(given_axes->property("coordinate_system")["axes"] == "RAS" && given_axes->properties()["coordinate_system"]["axes"] == "RAS");
  const auto no_axes = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, -1}, {4, 3}), "no axes", Json{{"name", "device"}, {"unit", "m"}});
  CHECK(!no_axes->property("coordinate_system").contains("axes") || no_axes->property("coordinate_system")["axes"].is_null());
  std::vector<std::complex<float>> z(4);
  for (std::size_t k = 0; k < 4; ++k) z[k] = {static_cast<float>(k), -0.5f * static_cast<float>(k)};
  const void* zdata = z.data();
  auto zfield = cl::Field::made(sensors, cl::memory_source(std::shared_ptr<const void>(), zdata, "complex64", {4}), "phase");
  CHECK(zfield->property("value_type") == "complex" && zfield->array("values")->dtype() == "complex64" && zfield->array("values")->data() == zdata);
  auto front = cl::Selection::cells(sphere, cl::memory_source(std::vector<std::int64_t>{3, 1, 2}, {3}), 0, "front");
  auto back = cl::Selection::cells(sphere, cl::memory_source(std::vector<std::int64_t>{2, 5}, {2}), 0, "back");
  CHECK(!front->stored() && front->property("type") == "indices" && std::get<std::shared_ptr<cl::Manifold>>(front->relation("manifold")) == sphere);
  CHECK(refused([&] { cl::Selection::cells(sphere, cl::memory_source(std::vector<std::int64_t>{nv}, {1})); }));
  CHECK(refused([&] { cl::Selection::cells(sphere, cl::memory_source(std::vector<std::int64_t>{1, 1}, {2})); }));
  CHECK(values_of<std::int64_t>(*ss::union_of(front, back)->array("values")) == (std::vector<std::int64_t>{1, 2, 3, 5}));
  CHECK(values_of<std::int64_t>(*ss::intersection_of(front, back)->array("values")) == (std::vector<std::int64_t>{2}));
  CHECK(values_of<std::int64_t>(*ss::difference_of(front, back)->array("values")) == (std::vector<std::int64_t>{1, 3}));
  auto flipped = ss::toggle(front, back, "flipped");
  CHECK(flipped->name() == "flipped" && values_of<std::int64_t>(*flipped->array("values")) == (std::vector<std::int64_t>{1, 3, 5}));
  std::vector<std::int32_t> codes(static_cast<std::size_t>(nv), -1);
  for (std::int64_t v = 0; v < nv; ++v) codes[static_cast<std::size_t>(v)] = static_cast<std::int32_t>(v % 3);
  auto lobes = cl::Field::labelling(sphere, cl::memory_source(codes, {nv}), {"a", "b", "c"}, 0, "lobes");
  CHECK(lobes->property("value_type") == "integer" && lobes->property("names") == Json({"a", "b", "c"}));
  CHECK(lobes->parts()->property("n_vertices") == 3 && lobes->parts()->property("names") == Json({"a", "b", "c"}));
  CHECK(refused([&] { cl::Field::labelling(sphere, cl::memory_source(codes, {nv}), {"a", "b"}); }));
  auto clock = cl::Manifold::line(1000, 0.004, "s", 0.0, "clock");
  auto early = cl::Selection::spans(clock, cl::memory_source(std::vector<double>{0, 1, 2, 3}, {2, 2}), {}, "early");
  auto late = cl::Selection::spans(clock, cl::memory_source(std::vector<double>{0.5, 2.5}, {1, 2}), {}, "late");
  CHECK(values_of<double>(*ss::union_of(early, late)->array("values")) == (std::vector<double>{0, 3}));
  CHECK(values_of<double>(*ss::toggle(early, late)->array("values")) == (std::vector<double>{0, 0.5, 1, 2, 2.5, 3}));
  CHECK(refused([&] { cl::Selection::spans(sphere, cl::memory_source(std::vector<double>{0, 1}, {1, 2})); }));

  // 2. made operators: dense and CSR, their LinearOperator and their application
  std::vector<double> lead(static_cast<std::size_t>(4 * nv));
  for (std::size_t k = 0; k < lead.size(); ++k) lead[k] = std::sin(0.37 * static_cast<double>(k));
  auto forward = cl::Operator::made(sphere, sensors, cl::memory_source(lead, {4, nv}), "forward");
  CHECK(!forward->stored() && forward->property("n_rows") == 4 && forward->property("n_cols") == nv);
  CHECK(refused([&] { cl::Operator::made(sensors, sphere, cl::memory_source(lead, {4, nv})); }));
  std::vector<double> x(static_cast<std::size_t>(nv));
  for (std::int64_t v = 0; v < nv; ++v) x[static_cast<std::size_t>(v)] = std::cos(0.1 * static_cast<double>(v));
  auto source = cl::Field::made(sphere, cl::memory_source(x, {nv}), "source");
  // the value types are the store's (vector3, never "vector"): a made field and a stored one take the same names
  auto arrows = cl::Field::made(sphere, cl::memory_source(std::vector<double>(static_cast<std::size_t>(3 * nv), 1.0), {nv, 3}), "arrows", "vector3");
  CHECK(arrows->property("value_type") == "vector3" && arrows->property("n_components") == 3);
  CHECK(refused([&] { cl::Field::made(sphere, cl::memory_source(std::vector<double>(static_cast<std::size_t>(3 * nv), 1.0), {nv, 3}), "arrows", "vector"); }));
  auto measured = ss::apply(*forward, *source, "measured");
  CHECK(!measured->stored() && std::get<std::shared_ptr<cl::Manifold>>(measured->relation("manifold")) == sensors);
  {
    const auto y = values_of<double>(*measured->array("values"));
    double worst = 0;
    for (std::int64_t i = 0; i < 4; ++i) {
      double want = 0;
      for (std::int64_t v = 0; v < nv; ++v) want += lead[static_cast<std::size_t>(i * nv + v)] * x[static_cast<std::size_t>(v)];
      worst = std::max(worst, std::abs(want - y[static_cast<std::size_t>(i)]));
    }
    CHECK(y.size() == 4 && worst < 1e-12);
  }
  CHECK(refused([&] { ss::apply(*forward, *zfield); }));   // the field lies on the target, not the source
  auto pick = cl::Operator::csr(sphere, sensors, cl::memory_source(std::vector<double>{1, 2, 3, 4}, {4}), cl::memory_source(std::vector<std::int32_t>{0, 1, 2, 3}, {4}),
                                cl::memory_source(std::vector<std::int32_t>{0, 1, 2, 3, 4}, {5}), "pick");
  const auto picked = values_of<double>(*ss::apply(*pick, *source)->array("values"));
  CHECK(picked.size() == 4 && picked[3] == 4 * x[3] && ss::linear(*pick).codomain().size == 4);

  // 3. a measurement of the labelling's parts: a field on its lookup table, one value a part
  auto area = cl::Field::made(lobes->parts(), cl::memory_source(std::vector<double>{10, 20, 30}, {3}), "lobes/test_area", "scalar", "m2");
  CHECK(!area->stored() && area->property("factors") == Json::array({lobes->parts()->id()}));
  CHECK(refused([&] { cl::Field::made(lobes->parts(), cl::memory_source(std::vector<double>{1}, {1})); }));

  // 4. stored under their ids and read back
  ss::Session session;
  CHECK(session.run("open_subject", {{"dataset", ds}, {"subject", "S1"}}).applied());
  for (const std::shared_ptr<cl::Instance>& made : std::vector<std::shared_ptr<cl::Instance>>{zfield, arrows, front, lobes, early, forward, pick, area}) {
    session.put_made(made);
    const auto r = session.run("store", {{"id", made->id()}});
    CHECK(r.applied());
    if (!r.applied()) std::printf("  %s: %s\n", made->name().c_str(), r.result.c_str());
  }
  // 5. measurements shown by a display layer (the lookup language: the labelling's codes -> the measured values -> the colormap); a field is no measurements
  {
    const auto shown = session.run("add_display_layer", {{"shows", {{"kind", "measurement"}, {"object", area->id()}}}, {"params", {{"tool", "measure"}}}});
    CHECK(shown.applied());
    const auto layer = session.state().display_layers.back();   // a copy: state() returns the state by value
    CHECK(layer.name == area->name() && layer.looks[""]["range"]["mode"] == "auto" && layer.looks[""]["cmap"].is_null());
    CHECK(session.run("set_look", {{"id", layer.id}, {"look", {{"range", {{"mode", "fixed"}, {"lo", 10}, {"hi", 30}}}}}}).applied());
    CHECK(session.state().display_layers.back().looks[""]["range"]["hi"] == 30);
    CHECK(session.run("update_display_layer", {{"id", layer.id}, {"params", {{"tool", "measure"}, {"vertices", 13}}}}).applied());
    CHECK(session.state().display_layers.back().params["vertices"] == 13);
    CHECK(!session.run("update_display_layer", {{"id", layer.id}, {"params", 3}}).applied());
    CHECK(!session.run("add_display_layer", {{"shows", {{"kind", "measurement"}, {"object", zfield->id()}}}}).applied());
  }
  // 6. a display layer whose object is PENDING (the copy computing it adds the layer first): any form until made, then its type's
  {
    CHECK(session.run("add_display_layer", {{"id", "p1"}, {"shows", {{"kind", "field"}, {"object", nullptr}}}, {"made_by", "paint"}, {"slots", {{"scalar", "curl"}, {"vector", "v"}}}}).applied());
    CHECK(session.run("set_look", {{"id", "p1"}, {"form", "curl"}, {"look", {{"mm", 2}}}}).applied());
    CHECK(session.run("set_look", {{"id", "p1"}, {"form", "f"}, {"look", {{"mm", 3}}}}).applied());
    CHECK(!session.run("set_slot", {{"id", "p1"}, {"slot", "vector"}, {"form", "curl"}}).applied());   // a scalar form, in any type
    CHECK(session.run("update_display_layer", {{"id", "p1"}, {"shows", {{"kind", "field"}, {"object", zfield->id()}}}}).applied());   // made: complex
    const auto l = session.state().display_layers.back();
    CHECK(l.slots["scalar"] == "curl" && l.slots["vector"] == "v" && l.looks.contains("curl") && !l.looks.contains("f"));
    CHECK(!session.run("add_display_layer", {{"shows", {{"kind", "grid"}, {"object", nullptr}}}}).applied());   // a grid still takes its manifold
  }
  CHECK(sensors->stored() && sphere->stored() && zfield->stored() && front->stored() && lobes->stored() && early->stored() && forward->stored() && area->stored());
  CHECK(!front->array("values")->in_memory() && !area->array("values")->in_memory());
  auto again = cl::Dataset::open(ds)->subject("S1");
  CHECK(again->manifold(sensors->id())->kind() == std::optional<std::string>("points") && again->manifold(sensors->id())->cells(0) == 4);
  {
    const auto zback = again->field(zfield->id())->array("values");
    CHECK(zback->dtype() == "complex64" && zback->shape() == (std::vector<std::int64_t>{4}) && values_of<std::complex<float>>(*zback) == z);
    CHECK(values_of<std::complex<float>>(*zback).size() == 4 && zback->read({1}, {3}).size() == 16);   // a region of complex values
  }
  CHECK(again->selection(front->id())->array("values")->shape() == (std::vector<std::int64_t>{3}));
  CHECK(again->field(lobes->id())->property("value_type") == "integer" && again->field(lobes->id())->property("names") == Json({"a", "b", "c"}));
  CHECK(values_of<double>(*again->selection(early->id())->array("values")) == (std::vector<double>{0, 1, -1, 2, 3, -1}));
  {   // the stored operator: the same LinearOperator as the made one
    const auto stored_forward = again->operator_(forward->id());
    const Eigen::MatrixXcd probe = Eigen::MatrixXcd::Random(nv, 2);
    CHECK((ss::linear(*stored_forward).apply(probe) - ss::linear(*forward).apply(probe)).cwiseAbs().maxCoeff() < 1e-12);
  }
  {
    const auto measures = again->field("lobes/test_area");
    CHECK(measures->id() == area->id() && values_of<double>(*measures->array("values")) == (std::vector<double>{10, 20, 30}));
    CHECK(measures->property("unit") == "m2" && measures->property("factors") == Json::array({again->field(lobes->id())->parts()->id()}));
    if (measures->property("factors") != Json::array({again->field(lobes->id())->parts()->id()}))
      std::printf("  unit %s factors %s parts %s\n", measures->property("unit").dump().c_str(), measures->property("factors").dump().c_str(), again->field(lobes->id())->parts()->id().c_str());
  }

  // 5. a recording's rate, samples and channels from rows only
  auto rec_clock = cl::Manifold::line(64, 1.0 / 128, "s", 0.0, "rec clock");
  auto rec = cl::Field::made(cl::product({sensors, rec_clock}), cl::memory_source(std::vector<float>(4 * 64, 1.0f), {4 * 64}), "rec");
  session.put_made(rec);
  CHECK(session.run("store", {{"id", rec->id()}}).applied());
  {
    auto opened = cl::Dataset::open(ds)->subject("S1")->field(rec->id());
    const std::uint64_t before = nxr::io::arrays_opened();
    CHECK(opened->property("rate") == 128.0 && opened->property("n_samples") == 64 && opened->property("n_channels") == 4);
    CHECK(opened->channels()->id() == sensors->id() && opened->time_line()->id() == rec_clock->id());
    CHECK(nxr::io::arrays_opened() == before);
    CHECK(again->field(zfield->id())->property("rate").is_null());
  }

  // 6. the stored eigenmodes as one object
  {
    nxr::io::task::Lease lease = nxr::io::task::open_writing(ds, std::string("S1"));
    nxr::io::SubjectWriter sub = nxr::io::SubjectWriter::open(*lease, "S1");
    CHECK(!nxrtest::run_definition(*lease, sub, "eigensolve", Json{{"surface", sphere->name()}, {"modes", 24}}).empty());
  }
  auto fresh = cl::Dataset::open(ds)->subject("S1");
  const std::uint64_t before = nxr::io::arrays_opened();
  const auto modes = fresh->manifold(sphere->id())->eigenmodes();
  const Json p = modes->properties();
  CHECK(p["modes"] == modes->line()->property("n_vertices") && p["n_vertices"] == nv && modes->surface()->id() == sphere->id() && modes->eigenvalues()->name() == modes->stem() + "_eigenvalues");
  CHECK(nxr::io::arrays_opened() == before);   // rows only
  {   // its spectral basis, from the rows: the stored eigenmodes (no array opened)
    const Json basis = fresh->manifold(sphere->id())->property("basis");
    CHECK(basis["form"] == "stored" && basis["modes"] == "hodge_dirac" && basis["eigenvectors"] == modes->eigenvectors()->id() &&
          basis["eigenvalue_line"] == modes->line()->id() && basis["count"] == p["modes"] && basis["transform"] == "L-B05");
    CHECK(basis["largest_eigenvalue"].is_number());   // #402: the largest solved eigenvalue, from the rows (the eigensolve's record)
    CHECK(fresh->manifold(sensors->id())->property("basis") == (Json{{"form", "none"}}));
    CHECK(nxr::io::arrays_opened() == before);
  }
  CHECK(refused([&] { fresh->manifold(sensors->id())->eigenmodes(); }));
  CHECK(modes->largest_eigenvalue() > 1);
  CHECK(std::abs(fresh->manifold(sphere->id())->property("basis")["largest_eigenvalue"].get<double>() - modes->largest_eigenvalue()) <= 1e-9 * modes->largest_eigenvalue());   // the same as the line's positions give (#402)
  const auto syn = ss::linear(*modes->synthesis()), ana = ss::linear(*modes->analysis());
  {   // the basis is read once for these modes: a second form opens no array
    const std::uint64_t opened = nxr::io::arrays_opened();
    ss::linear(*modes->analysis());
    CHECK(nxr::io::arrays_opened() == opened);
  }
  CHECK(ana.codomain().within == std::optional<std::string>("constant + " + modes->kinds()->name() + " exact") && syn.domain().within == ana.codomain().within);
  const Eigen::Index K = syn.domain().size;
  const Eigen::MatrixXcd I = ana.apply(syn.apply(Eigen::MatrixXcd::Identity(K, K)));
  CHECK(K > 1 && syn.codomain().size == nv && (I - Eigen::MatrixXcd::Identity(K, K)).cwiseAbs().maxCoeff() < 1e-8);
  {   // the first exact mode: the stored eigenvector's vertex rows, scaled to unit mass (the constant comes first)
    const auto kinds = values_of<std::int32_t>(*modes->kinds()->array("values"));
    std::int64_t first = -1;
    for (std::size_t k = 0; k < kinds.size() && first < 0; ++k) if (kinds[k] == 0) first = static_cast<std::int64_t>(k);
    const auto ev = modes->eigenvectors()->array("values");
    const auto cols = ev->shape()[1];
    const auto rows = ev->read({0, 0}, {nv, cols});
    const bool f32 = ev->dtype() == "float32";
    Eigen::VectorXd phi(nv);
    for (std::int64_t v = 0; v < nv; ++v) {
      const std::size_t at = static_cast<std::size_t>(v * cols + first);
      if (f32) { float f; std::memcpy(&f, rows.data() + 4 * at, 4); phi(v) = f; } else std::memcpy(&phi(v), rows.data() + 8 * at, 8);
    }
    Eigen::MatrixXcd e = Eigen::MatrixXcd::Zero(K, 1);
    e(1, 0) = 1;
    const Eigen::VectorXd col = syn.apply(e).col(0).real();
    const double scale = col.dot(phi) / phi.dot(phi);
    CHECK(first >= 0 && (col - scale * phi).cwiseAbs().maxCoeff() < 1e-6 * col.cwiseAbs().maxCoeff());
    e.setZero();
    e(0, 0) = 1;
    const Eigen::VectorXd constant = syn.apply(e).col(0).real();
    CHECK(constant.maxCoeff() - constant.minCoeff() < 1e-12);
  }
  return nxrtest::finish("test_core_objects");
}
