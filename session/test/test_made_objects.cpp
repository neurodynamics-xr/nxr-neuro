// OBJECTS MADE FROM THEIR PROPERTIES (nxr/io/classes/classes.h, the runtime constructors; nxr/session/session.h, `store` of a made object), synthetic only:
//   1. a made line, surface (an icosphere) and product: their properties, no row, `stored()` false; their arrays through the one interface (`array`): a made
//      surface's memory sources read in place (no copy, its own dtype), a region read;
//   2. their grid's structure and filterbank from the properties: nothing read from a store for the line and the product of the made line (`arrays_opened`);
//   3. stored by the session under their ids (the product with its factors, a field on the product with its manifold), adopted (the same instances, `stored()`
//      true, their arrays now store sources) and read back from a fresh open with the same ids and properties;
//   4. the stored equivalents give the same grid structure and the same filterbank gains as the made ones.
#include <unistd.h>

#include <cmath>
#include <cstring>
#include <filesystem>

#include "check.h"
#include "mesh_helpers.h"
#include "nxr/io/array_reader.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/task/commands.h"
#include "nxr/session/grid_of.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
namespace ss = nxr::session;
namespace fs = std::filesystem;
using nxr::io::Json;

namespace {
Json without_ids(Json p) {   // the properties that do not depend on where the object lies (stored rows add paths, dates, authors)
  Json out = Json::object();
  for (const char* k : {"name", "kind", "n_vertices", "n_faces", "rank", "form", "origin", "spacing", "unit", "measure"}) out[k] = p.value(k, Json());
  return out;
}
double max_difference(const Eigen::MatrixXd& a, const Eigen::MatrixXd& b) { return a.rows() == b.rows() && a.cols() == b.cols() ? (a - b).cwiseAbs().maxCoeff() : 1e300; }
}  // namespace

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_made_objects_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const std::string ds = (root / "scratch").string();
  nxr::io::task::create_dataset({.dataset = ds, .created_by = "test_made_objects"});
  nxr::io::task::create_subject({.dataset = ds, .name = "S1", .created_by = "test_made_objects"});

  // 1. made: a line, a surface (float32 positions kept float32, no copy), their product, a field on the product
  auto line = cl::Manifold::line(1024, 1.0 / 250, "s", 0.0, "clock");
  CHECK(!line->stored() && line->id().size() == 36 && line->id()[14] == '7' && !line->holder());
  CHECK(line->kind() == std::optional<std::string>("line") && line->property("spacing") == 1.0 / 250 && line->property("n_vertices") == 1024);
  CHECK(std::abs(line->property("measure").get<double>() - 1024.0 / 250) < 1e-12 && line->array_names().empty());
  std::vector<double> V;
  std::vector<std::int32_t> F;
  icosphere(3, V, F);
  std::vector<float> V32(V.begin(), V.end());
  const auto nv = static_cast<std::int64_t>(V.size() / 3), nf = static_cast<std::int64_t>(F.size() / 3);
  const float* buffer = V32.data();
  auto sphere = cl::Manifold::surface(cl::memory_source(std::move(V32), {nv, 3}), cl::memory_source(std::move(F), {nf, 3}), "sphere", nullptr, Json(), Json{{"name", "scs"}, {"unit", "m"}});
  CHECK(sphere->kind() == std::optional<std::string>("surface") && sphere->cells(0) == nv && sphere->cells(2) == nf);
  CHECK(std::abs(sphere->property("measure").get<double>() - 4 * M_PI) < 0.1);   // a subdivided icosahedron's area, a little under the sphere's
  const auto positions = sphere->array("positions");
  CHECK(positions->in_memory() && positions->data() == buffer && positions->dtype() == "float32" && positions->shape() == (std::vector<std::int64_t>{nv, 3}));
  {
    const auto bytes = positions->read({1, 0}, {2, 3});   // one row
    float row[3];
    std::memcpy(row, bytes.data(), sizeof row);
    CHECK(bytes.size() == 12 && row[0] == buffer[3] && row[2] == buffer[5]);
  }
  {   // its coordinate system: none unless given (a made object states none of its own, and a store refuses one that states none); given, it is the property a stored one reads; a malformed one refused
    CHECK(sphere->property("coordinate_system") == (Json{{"name", "scs"}, {"unit", "m"}, {"axes", "ALS"}}));   // the known axes of a known frame are filled
    std::vector<double> W;
    std::vector<std::int32_t> G;
    icosphere(3, W, G);   // F was moved into the sphere
    const Json frame{{"name", "scs"}, {"unit", "mm"}};
    auto framed = cl::Manifold::surface(cl::memory_source(W, {nv, 3}), cl::memory_source(G, {nf, 3}), "framed", nullptr, Json(), frame);
    CHECK(framed->property("coordinate_system") == (Json{{"name", "scs"}, {"unit", "mm"}, {"axes", "ALS"}}));
    auto sensors = cl::Manifold::points(cl::memory_source(std::vector<double>(W.begin(), W.begin() + 9), {3, 3}), "sensors", framed->property("coordinate_system"));
    CHECK(sensors->property("coordinate_system") == framed->property("coordinate_system"));   // inherited from the manifold it is made over
    for (const Json& bad : {Json{{"unit", "mm"}}, Json{{"name", "scs"}, {"unit", "s"}}, Json("scs")}) {
      bool refused_frame = false;
      try { cl::Manifold::surface(cl::memory_source(W, {nv, 3}), cl::memory_source(G, {nf, 3}), "bad", nullptr, Json(), bad); } catch (const nxr::io::Error&) { refused_frame = true; }
      CHECK(refused_frame);
    }
  }
  auto sphere_time = cl::product({sphere, line});
  CHECK(!sphere_time->stored() && !sphere_time->kind() && sphere_time->made_by()->of == (std::vector<std::shared_ptr<cl::Manifold>>{sphere, line}));
  CHECK(sphere_time->property("n_vertices") == nv * 1024 && cl::factor(sphere_time)[1] == line);
  std::vector<double> values(static_cast<std::size_t>(nv * 1024));
  for (std::size_t i = 0; i < values.size(); ++i) values[i] = std::sin(0.001 * static_cast<double>(i));
  auto wave = cl::Field::made(sphere_time, cl::memory_source(values, {nv * 1024}), "wave");
  CHECK(!wave->stored() && std::get<std::shared_ptr<cl::Manifold>>(wave->relation("manifold")) == sphere_time && wave->property("data_type") == "float64");
  bool refused = false;
  try { cl::Field::made(line, cl::memory_source(std::vector<double>(7), {7})); } catch (const nxr::io::Error&) { refused = true; }
  CHECK(refused);   // 7 values on a line of 1024 points

  // 2. their grid's structure and filterbank from the properties; the line and a product of made lines read nothing from any store
  const std::uint64_t opened = nxr::io::arrays_opened();
  const Json line_structure = ss::structure_of(line);
  const nxr::spectral::domainfilterbank::Filterbank line_bank = ss::filterbank_of(line, {}, 1.0 / 3.0);
  const Json sphere_structure = ss::structure_of(sphere);   // its tree from the mesh in memory
  const nxr::spectral::domainfilterbank::Filterbank joint = ss::filterbank_of(sphere_time, {}, 1.0 / 3.0);
  CHECK(nxr::io::arrays_opened() == opened);
  CHECK(line_structure["source"] == "rows" && line_bank.time && line_bank.size() == static_cast<std::int64_t>(line_structure["levels"].size()));
  CHECK(joint.joint && joint.size() == joint.graph->size() * joint.time->size());

  // 3. stored by the session under their ids: the field first stores its manifold, the product its factors
  ss::Session session;
  CHECK(session.run("open_subject", {{"dataset", ds}, {"subject", "S1"}}).applied());
  session.put_made(wave);
  const auto stored = session.run("store", {{"id", wave->id()}, {"name", "wave"}});
  CHECK(stored.applied());
  if (!stored.applied()) std::printf("  %s\n", stored.result.c_str());
  CHECK(wave->stored() && sphere_time->stored() && sphere->stored() && line->stored());
  CHECK(!wave->array("values")->in_memory() && !sphere->array("positions")->in_memory());   // the sources switched to the store
  {   // a made product of a stored factor: stored only into the factor's own subject, and only when it is open in the session
    const std::string other = (root / "other").string();
    nxr::io::task::create_dataset({.dataset = other, .created_by = "test_made_objects"});
    nxr::io::task::create_subject({.dataset = other, .name = "S2", .created_by = "test_made_objects"});
    auto other_clock = cl::Manifold::line(16, 0.5, "s", 0.0, "other clock");
    auto elsewhere = cl::product({other_clock, sphere});
    ss::Session second;
    CHECK(second.run("open_subject", {{"dataset", other}, {"subject", "S2"}}).applied());
    second.put_made(elsewhere);
    CHECK(!second.run("store", {{"id", elsewhere->id()}}).applied() && !elsewhere->stored() && !other_clock->stored());   // its stored factor lies in S1: nothing written
  }
  {
    const auto back = wave->array("values")->read({5}, {8});
    double v[3];
    std::memcpy(v, back.data(), sizeof v);
    CHECK(v[0] == values[5] && v[2] == values[7]);
  }
  auto again = cl::Dataset::open(ds)->subject("S1");
  auto line_back = again->manifold(line->id());
  auto sphere_back = again->manifold(sphere->id());
  auto product_back = again->manifold(sphere_time->id());
  CHECK(again->field(wave->id())->name() == "wave");
  CHECK(without_ids(line_back->properties()) == without_ids(line->properties()));
  CHECK(sphere_back->cells(0) == nv && std::abs(sphere_back->property("measure").get<double>() - sphere->property("measure").get<double>()) < 1e-9);
  CHECK(product_back->made_by() && product_back->made_by()->of[0] == sphere_back && product_back->made_by()->of[1] == line_back);
  CHECK(sphere_back->array("positions")->shape() == (std::vector<std::int64_t>{nv, 3}));   // (io's add surface stores positions as float64, as before)

  {   // 3b. THE OPEN SUBJECT as the session holds it (by name or id: the same instance, its objects the session's); a made surface stored with `add surface`'s
      // options (primary, its two hemispheres, its registration sphere, its parcellations) and a made field with its description, all through `store`
    const auto held = session.subject("S1");
    CHECK(held && session.subject(held->id()) == held && !session.subject("nobody"));
    CHECK(held->manifold(sphere->id()) == sphere);   // the instance the store adopted: one object a thing
    std::vector<double> W;
    std::vector<std::int32_t> G;
    icosphere(2, W, G);   // two hemispheres: the icosphere and its copy moved along x, the copy's faces on its own vertices
    const auto half = static_cast<std::int32_t>(W.size() / 3);
    for (std::size_t k = 0, end = W.size(); k < end; k += 3) W.insert(W.end(), {W[k] + 3.0, W[k + 1], W[k + 2]});
    for (std::size_t k = 0, end = G.size(); k < end; ++k) G.push_back(G[k] + half);
    const std::vector<double> S = W;
    const std::vector<std::int32_t> H = G;
    const auto n = static_cast<std::int64_t>(W.size() / 3), m = static_cast<std::int64_t>(G.size() / 3);
    auto cortex = cl::Manifold::surface(cl::memory_source(W, {n, 3}), cl::memory_source(G, {m, 3}), "cortex", nullptr, Json(), Json{{"name", "scs"}, {"unit", "mm"}});
    auto registration = cl::Manifold::surface(cl::memory_source(S, {n, 3}), cl::memory_source(H, {m, 3}), "cortex sphere");
    std::vector<std::int64_t> codes(static_cast<std::size_t>(n));
    for (std::int64_t k = 0; k < n; ++k) codes[static_cast<std::size_t>(k)] = k < n / 2 ? 1 : 2;
    const Json atlases = Json::array({Json{{"family", "Structures"}, {"levels", {"unassigned", "L", "R"}}, {"colours", {{0, 0, 0}, {200, 0, 0}, {0, 0, 200}}}}});
    session.put_made(cortex);
    session.put_made(registration);
    session.put_array("cortex codes", codes);
    bool refused_sphere = !session.run("store", {{"id", cortex->id()}, {"sphere", line->id()}}).applied();   // not a surface of its vertices: nothing written
    CHECK(refused_sphere && !cortex->stored());
    const auto done = session.run("store", {{"id", cortex->id()}, {"primary", true}, {"left_vertices", n / 2}, {"sphere", registration->id()},
                                            {"atlas_codes", "cortex codes"}, {"atlases", atlases}});
    CHECK(done.applied() && cortex->stored() && held->manifold("cortex") == cortex);
    if (!done.applied()) std::printf("  %s\n", done.result.c_str());
    auto thickness = cl::Field::made(cortex, cl::memory_source(std::vector<float>(static_cast<std::size_t>(n), 2.5f), {n}), "thickness", "scalar", "mm");
    session.put_made(thickness);
    CHECK(session.run("store", {{"id", thickness->id()}, {"description", "a constant"}}).applied() && thickness->stored());
    auto fresh = cl::Dataset::open(ds)->subject("S1");
    CHECK(fresh->manifold("cortex")->property("is_primary") == 1 && fresh->manifold("cortex_sphere") && fresh->manifold("cortex_1") && fresh->manifold("cortex_2"));
    CHECK(fresh->field(thickness->id())->property("description") == "a constant");
  }

  // 4. the stored equivalents: the same structure and the same filterbank gains
  CHECK(ss::structure_of(line_back)["levels"] == line_structure["levels"]);
  CHECK(ss::structure_of(sphere_back)["levels"] == sphere_structure["levels"]);
  const Eigen::VectorXd lambda = Eigen::VectorXd::LinSpaced(50, 0, 2 * joint.domains[0].top), f = Eigen::VectorXd::LinSpaced(40, 0, 125);
  const nxr::spectral::domainfilterbank::Filterbank joint_back = ss::filterbank_of(product_back, {}, 1.0 / 3.0);
  CHECK(max_difference(nxr::spectral::domainfilterbank::filterbank_gains(joint, {lambda, f}), nxr::spectral::domainfilterbank::filterbank_gains(joint_back, {lambda, f})) == 0);
  CHECK(max_difference(nxr::spectral::domainfilterbank::filterbank_gains(line_bank, {f}), nxr::spectral::domainfilterbank::filterbank_gains(ss::filterbank_of(line_back, {}, 1.0 / 3.0), {f})) == 0);
  // gains for chosen filters: the corresponding columns of every filter's
  const Eigen::MatrixXd all = nxr::spectral::domainfilterbank::filterbank_gains(joint, {lambda, f}), some = nxr::spectral::domainfilterbank::filterbank_gains(joint, {lambda, f}, std::vector<std::int64_t>{7, 2});
  CHECK(some.cols() == 2 && max_difference(some.col(0), all.col(7)) == 0 && max_difference(some.col(1), all.col(2)) == 0);

  // 5. a made surface GIVEN its grid tree (made elsewhere by the same method): its grid is read from it, the same cells at every level; another
  //    method's or version's tree is refused when the grid is made; a tree of the wrong length when the surface is made
  {
    std::vector<double> W;
    std::vector<std::int32_t> G;
    icosphere(3, W, G);
    const auto n = static_cast<std::int64_t>(W.size() / 3), m = static_cast<std::int64_t>(G.size() / 3);
    const auto made_grid = std::dynamic_pointer_cast<const nxr::grid::TreeGrid>(ss::grid_of(cl::Manifold::surface(cl::memory_source(W, {n, 3}), cl::memory_source(G, {m, 3}))).factor);
    const auto t = made_grid->tree();
    const Json record{{"method", nxr::grid::kTreeMethod}, {"version", nxr::grid::kTreeVersion}, {"depth", t.depth}, {"slots", t.slots}};
    const auto given = cl::Manifold::surface(cl::memory_source(W, {n, 3}), cl::memory_source(G, {m, 3}), "given", cl::memory_source(t.codes, {n}), record);
    const auto given_grid = std::dynamic_pointer_cast<const nxr::grid::TreeGrid>(ss::grid_of(given).factor);
    CHECK(given_grid && given_grid->depth() == t.depth && given_grid->levels() == made_grid->levels());
    for (const int j : made_grid->levels()) CHECK(given_grid->cellsOf(j) == made_grid->cellsOf(j));
    Json old = record;
    old["version"] = nxr::grid::kTreeVersion + 1;
    bool refused = false;
    try { ss::grid_of(cl::Manifold::surface(cl::memory_source(W, {n, 3}), cl::memory_source(G, {m, 3}), "old", cl::memory_source(t.codes, {n}), old)); }
    catch (const std::invalid_argument&) { refused = true; }
    CHECK(refused);
    refused = false;
    try { cl::Manifold::surface(cl::memory_source(W, {n, 3}), cl::memory_source(G, {m, 3}), "short", cl::memory_source(std::vector<std::int32_t>(3), {3}), record); }
    catch (const nxr::io::Error&) { refused = true; }
    CHECK(refused);
  }
  // 6. MADE OBJECTS LEAVE WITH THEIR HISTORY: each version of a painted field is a made field shown by one display layer; a version no state, undo or redo
  //    step names is released (the copy forgets it, its bytes freed with the last holder): a gesture's replaced version at once, a dropped redo, a step the
  //    limit dropped; the made manifold stays
  {
    ss::Session s;
    const auto stage = cl::Manifold::line(4, 1.0, "", 0, "stage");
    s.put_made(stage);
    const auto version = [&](double v) { auto f = cl::Field::made(stage, cl::memory_source(std::vector<double>(4, v), {4}), "paint"); s.put_made(f); return f->id(); };
    const auto show = [&](const std::string& field, const std::string& gesture) {
      auto op = s.propose("update_display_layer", {{"id", "paint"}, {"shows", {{"kind", "field"}, {"object", field}}}});
      op.gesture = gesture;
      return s.apply(op).applied();
    };
    const auto v1 = version(1);
    CHECK(s.run("add_display_layer", {{"id", "paint"}, {"shows", {{"kind", "field"}, {"object", v1}}}, {"slots", {{"scalar", "f"}}}}).applied());
    CHECK(s.state().display_layers.back().slots["scalar"] == "f");   // a made field's value type is the model's "scalar": its one form f
    const auto v2 = version(2), v3 = version(3);
    CHECK(show(v2, "stroke") && show(v3, "stroke"));               // one stroke: v2 replaced in place by v3, named by no step
    CHECK(s.object(v1) && !s.object(v2) && s.object(v3));
    CHECK(s.run("undo").applied() && s.redo_depth() == 1);
    const auto v4 = version(4);
    CHECK(show(v4, "another"));                                    // a new step drops the redo that named v3
    CHECK(s.object(v1) && !s.object(v3) && s.object(v4) && s.object(stage->id()));
    s.set_history_limit(1);
    CHECK(s.object(v1) && s.object(v4));                           // v1 is the kept step's
    const auto v5 = version(5);
    CHECK(show(v5, "third"));                                      // the limit drops the step that alone named v1
    CHECK(!s.object(v1) && s.object(v4) && s.object(v5) && s.object(stage->id()));
  }
  return nxrtest::finish("test_made_objects");
}
