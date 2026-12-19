// WHAT A SPACE IS, HOW IT IS MESHED AND ITS SPECTRAL BASIS, read from attributes (io/classes.h, Manifold::kind's note: `cell_type`, `bidegree`, `basis`,
// a product's `n_components`; a round sphere's `sphere`). Synthetic objects only; no property reads an array.
//   line, volume        cubical; Fourier modes, open, one axis or three
//   triangulated patch  simplicial; no basis (no stored eigenmodes)
//   icosahedral sphere  simplicial; spherical harmonics with its radius and centre (the parametric make finds it round); an ellipsoid has none
//   products            with a time line: patch x time prismatic, volume x time cubical, sensors x time cubical in as many pieces as sensors, M x M a
//                       simplex product; the bidegree the factors' ranks; the basis the factors'
//   no array read       every property of a surface, points and their products with a line read through counting sources: no read
//   above rank 3        volume x line: cells by bidegree (3, 1), f-vector, Euler characteristic 1; a field on the tesseract cells; a tetrahedron x line
//   placement           a time line placed in millimetres by a speed: c dt = h makes the box x time regular; units checked
//   distance selection  make_selection's distance on a sphere (the heat method) and on sphere x time placed by a speed (the factors' distances composed,
//                       no solve on the product); refused without a placement or without the heat method's options
//   stored              a stored round sphere keeps its sphere (in its producer record): a fresh open reads the same basis
#include <unistd.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>

#include "nxr/geometry/heat_distance.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/grids/product_distance.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/task/commands.h"
#include "nxr/session/describe.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
namespace fs = std::filesystem;
using Json = nxr::io::Json;
using namespace nxr::session;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {
// a memory source that counts the reads made of it (and the times its memory is handed out)
class Counting : public cl::ArraySource {
 public:
  Counting(std::shared_ptr<const cl::ArraySource> inner, std::atomic<int>& reads) : inner_(std::move(inner)), reads_(reads) {}
  std::vector<std::int64_t> shape() const override { return inner_->shape(); }
  std::string dtype() const override { return inner_->dtype(); }
  std::vector<std::uint8_t> read(const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) const override {
    ++reads_;
    return inner_->read(start, stop);
  }
  const void* data() const override { ++reads_; return inner_->data(); }
  bool in_memory() const override { return true; }
 private:
  std::shared_ptr<const cl::ArraySource> inner_;
  std::atomic<int>& reads_;
};

std::shared_ptr<cl::Manifold> made_surface(Session& s, const Json& arguments) {
  const Operation op = s.run("parametric", arguments);
  CHECK(op.applied());
  if (!op.applied()) { std::printf("  %s\n", op.result.c_str()); return nullptr; }
  return std::dynamic_pointer_cast<cl::Manifold>(s.object(op.arguments["made"]["surface"].get<std::string>()));
}
Json icosahedral(const std::string& x, const std::string& y, const std::string& z) {
  return {{"domain", {{"icosahedral", {{"subdivisions", 2}}}}}, {"positions", Json::array({x, y, z})}, {"coordinate_system", {{"name", "scs"}, {"unit", "m"}}}};
}
Json fourier(int axes) { return Json{{"form", "closed_form"}, {"modes", "fourier"}, {"boundary", "open"}, {"axes", axes}, {"transform", "L-B01"}}; }
const Json none{{"form", "none"}};
bool near(const Json& a, double b) { return a.is_number() && std::abs(a.get<double>() - b) < 1e-9; }
}  // namespace

int main() {
  Session s;
  const auto time = cl::Manifold::line(200, 0.005, "s", 0, "time", "time");
  const auto frequency = cl::Manifold::line(61, 1.0, "Hz", 0, "frequency", "frequency");
  const auto volume = cl::Manifold::volume({4, 5, 6});
  const auto patch = made_surface(s, {{"domain", {{"lattice", {{"vertices", {4, 3}}}}}}, {"positions", {"u", "v", "0"}}, {"name", "patch"}});
  const auto sphere = made_surface(s, icosahedral("2*x", "2*y", "2*z"));
  const auto moved = made_surface(s, icosahedral("2*x + 1", "2*y", "2*z - 3"));
  const auto ellipsoid = made_surface(s, icosahedral("3*x", "y", "z"));
  const auto sensors = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1}, {4, 3}), "sensors");
  if (!patch || !sphere || !moved || !ellipsoid) { std::printf("test_space_attributes: %d failure(s)\n", failures + 1); return 1; }

  // ── one manifold each ──
  CHECK(time->property("cell_type") == "cubical" && time->property("bidegree") == Json::array({1}) && time->property("basis") == fourier(1));
  CHECK(volume->property("cell_type") == "cubical" && volume->property("bidegree") == Json::array({3}) && volume->property("basis") == fourier(3));
  CHECK(patch->property("cell_type") == "simplicial" && patch->property("bidegree") == Json::array({2}) && patch->property("basis") == none);
  CHECK(patch->property("sphere").is_null());
  CHECK(sensors->property("cell_type") == "points" && sensors->property("bidegree") == Json::array({0}) && sensors->property("basis") == none);
  {
    const Json b = sphere->property("basis");
    CHECK(sphere->property("cell_type") == "simplicial" && b["form"] == "closed_form" && b["modes"] == "spherical_harmonics" && near(b["radius"], 2) &&
          near(b["centre"][0], 0) && near(b["centre"][1], 0) && near(b["centre"][2], 0) && b["transform"] == "L-M02");
    const Json c = moved->property("sphere");
    CHECK(c.is_object() && near(c["radius"], 2) && near(c["centre"][0], 1) && near(c["centre"][1], 0) && near(c["centre"][2], -3));
    CHECK(ellipsoid->property("sphere").is_null() && ellipsoid->property("basis") == none);   // not round: no closed form
  }

  // ── products with a time line, and others ──
  {
    const auto surface_time = cl::product({patch, time});
    CHECK(surface_time->property("cell_type") == "prismatic" && surface_time->property("bidegree") == Json::array({2, 1}));
    CHECK(surface_time->property("basis") == (Json{{"form", "product"}, {"factors", Json::array({none, fourier(1)})}}));
    const auto sphere_time = cl::product({sphere, time});
    CHECK(sphere_time->property("cell_type") == "prismatic" && sphere_time->property("basis")["factors"][0]["modes"] == "spherical_harmonics");
    const auto volume_time = cl::product({volume, time});
    CHECK(volume_time->property("cell_type") == "cubical" && volume_time->property("bidegree") == Json::array({3, 1}) &&
          volume_time->property("basis")["factors"] == Json::array({fourier(3), fourier(1)}));
    const auto time_frequency = cl::product({frequency, time});
    CHECK(time_frequency->property("cell_type") == "cubical" && time_frequency->property("bidegree") == Json::array({1, 1}));
    const auto sensors_time = cl::product({sensors, time});   // as many separate lines as sensors
    CHECK(sensors_time->property("cell_type") == "cubical" && sensors_time->property("bidegree") == Json::array({0, 1}) && sensors_time->property("n_components") == 4);
    CHECK(sensors_time->property("basis")["factors"] == Json::array({none, fourier(1)}));
    const auto pairs = cl::product({patch, patch});
    CHECK(pairs->property("cell_type") == "simplex_product" && pairs->property("bidegree") == Json::array({2, 2}) && pairs->property("n_components") == 1);
    const auto pairs_frequency = cl::product({sphere, sphere, frequency});
    CHECK(pairs_frequency->property("cell_type") == "simplex_product" && pairs_frequency->property("bidegree") == Json::array({2, 2, 1}));
    CHECK(cl::product({sensors, sensors})->property("cell_type") == "points");
    CHECK(cl::product({sensors, patch})->property("cell_type") == "simplicial" && cl::product({sensors, patch})->property("n_components") == 4);
    // the signature: the simplex dimensions of the top cell (a simplotope), and the cell type derived from it
    CHECK(time->property("signature") == Json::array({1}));
    CHECK(patch->property("signature") == Json::array({2}));
    CHECK(volume->property("signature") == Json::array({1, 1, 1}));
    CHECK(sensors->property("signature") == Json::array({0}));
    CHECK(surface_time->property("signature") == Json::array({2, 1}));
    CHECK(volume_time->property("signature") == Json::array({1, 1, 1, 1}));
    CHECK(pairs->property("signature") == Json::array({2, 2}));
    CHECK(sensors_time->property("signature") == Json::array({1}));
    CHECK(cl::product({sensors, sensors})->property("signature") == Json::array({0}));
    const auto mixed_mesh = std::make_shared<cl::Manifold>(
        Json{{"id", "mixed-1"}, {"name", "mixed"}, {"type", "tetrahedral"}, {"n_vertices", 6}},
        Json{{"kind", "tetrahedral"}, {"topology_kind", "volume_mesh"}, {"rank", 3}, {"n_components", 1}, {"factors_", Json::array()}}, nullptr);
    CHECK(mixed_mesh->property("signature").is_null() && mixed_mesh->property("cell_type") == "mixed");
    CHECK(cl::product({mixed_mesh, time})->property("signature").is_null() && cl::product({mixed_mesh, time})->property("cell_type") == "mixed");
  }

  // ── the factors' units: a product keeps no conversion between its factors; a speed's unit is checked against these ──
  {
    const auto placed = made_surface(s, {{"domain", {{"lattice", {{"vertices", {3, 3}}}}}}, {"positions", {"u", "v", "0"}}, {"name", "placed patch"},
                                         {"coordinate_system", {{"name", "head frame"}, {"unit", "mm"}}}});
    CHECK(placed && cl::product({placed, time})->property("factor_units") == Json::array({"mm", "s"}));
    CHECK(cl::product({volume, time})->property("factor_units") == Json::array({"mm", "s"}));
    CHECK(cl::product({sensors, time})->property("factor_units") == Json::array({Json(), "s"}));   // sensors with no coordinate system: not recorded
    CHECK(cl::product({frequency, time})->property("factor_units") == Json::array({"Hz", "s"}));
    CHECK(time->property("factor_units") == Json::array({"s"}));
  }

  // ── above rank 3: a product's cells by bidegree, its f-vector and Euler characteristic from its factors' counts ──
  {
    const auto box = cl::Manifold::volume({3, 4, 5});   // 60 vertices, 133 edges, 98 squares, 24 cubes
    const auto clock = cl::Manifold::line(6, 0.001, "s", 0, "clock", "time");   // 6 samples, 5 steps
    const auto spacetime = cl::product({box, clock});
    CHECK(spacetime->property("rank") == 4 && spacetime->property("bidegree") == Json::array({3, 1}));
    CHECK(spacetime->cells(std::vector<int>{3, 1}) == 24 * 5 && spacetime->cells(std::vector<int>{3, 0}) == 24 * 6 && spacetime->cells(std::vector<int>{0, 1}) == 60 * 5);
    CHECK(spacetime->cells(4) == 120 && spacetime->cells(1) == 133 * 6 + 60 * 5);   // the tesseract cells: cubes x steps
    const Json f = spacetime->property("f_vector");
    CHECK(f["by_rank"] == Json::array({360, 133 * 6 + 60 * 5, 98 * 6 + 133 * 5, 24 * 6 + 98 * 5, 120}) && f["by_bidegree"].size() == 8);
    CHECK(spacetime->property("euler_characteristic") == 1);   // a box x an interval
    std::vector<double> ones(120, 1.0);
    const auto density = cl::Field::made(spacetime, cl::memory_source(std::move(ones), {120}), "density", "scalar", "", "", 0, {3, 1});
    CHECK(density->property("cells")["key"] == "3,1" && density->property("n_values") == 120);
    bool refused = false;
    try { cl::Field::made(spacetime, cl::memory_source(std::vector<double>(120, 1.0), {120}), "bad", "scalar", "", "", 4); } catch (const std::exception&) { refused = true; }
    CHECK(refused);   // rank 4 by its total: name the bidegree
    refused = false;
    try { spacetime->cells(std::vector<int>{4, 0}); } catch (const std::exception&) { refused = true; }
    CHECK(refused);   // a rank outside its factor's
    // a simplicial factor of rank 3 (one tetrahedron: 4, 6, 4, 1), synthetic
    const auto tetrahedron = std::make_shared<cl::Manifold>(
        Json{{"id", "tetrahedron-1"}, {"name", "tetrahedron"}, {"type", "tetrahedral"}, {"n_vertices", 4}, {"n_edges", 6}, {"n_faces", 4}, {"n_volumes", 1}},
        Json{{"kind", "tetrahedral"}, {"topology_kind", "simplicial"}, {"rank", 3}, {"n_components", 1}, {"form", "stored"}, {"factors_", Json::array()}}, nullptr);
    const auto prisms = cl::product({tetrahedron, clock});
    CHECK(tetrahedron->property("signature") == Json::array({3}) && prisms->property("signature") == Json::array({3, 1}));
    CHECK(prisms->property("cell_type") == "prismatic" && prisms->cells(4) == 5 && prisms->property("euler_characteristic") == 1);
    CHECK(prisms->property("f_vector")["by_rank"] == Json::array({24, 6 * 6 + 4 * 5, 4 * 6 + 6 * 5, 1 * 6 + 4 * 5, 5}));
  }

  // ── a placement: a factor's space placed in a length space with a scale; with c dt = h the box x time is a regular (hypercube) complex ──
  {
    const auto box = cl::Manifold::volume({3, 4, 5});   // 1 mm voxels (the identity transform)
    const auto clock = cl::Manifold::line(6, 0.001, "s", 0, "clock", "time");   // 1 ms
    const auto spacetime = cl::product({box, clock});
    const auto speed = cl::Operator::placement(clock, box, Json::array({{{"scale", 1.0}, {"unit", "m/s"}, {"offset", 0.0}}}), "one metre a second");
    CHECK(speed->property("placement")["axes"][0]["unit"] == "m/s" && speed->property("placement")["from_unit"] == "s" && speed->property("placement")["to_unit"] == "mm");
    const Json placed = cl::regular_cells(*spacetime, {speed});
    CHECK(placed["regular"] == true && placed["edges"].size() == 4 && near(placed["edges"][3]["length"], 1e-3) && placed["edges"][3]["unit"] == "m");
    const auto slower = cl::Operator::placement(clock, box, Json::array({{{"scale", 30.0}, {"unit", "mm/s"}}}));   // EEG paper speed
    CHECK(cl::regular_cells(*spacetime, {slower})["regular"] == false && near(cl::regular_cells(*spacetime, {slower})["edges"][3]["length"], 3e-5));
    CHECK(cl::regular_cells(*spacetime, {})["regular"] == false);   // no speed: a time step is no length
    bool refused = false;
    try { cl::Operator::placement(clock, box, Json::array({{{"scale", 1.0}, {"unit", "m/Hz"}}})); } catch (const std::exception&) { refused = true; }
    CHECK(refused);   // the unit does not relate seconds to millimetres
    refused = false;
    try { cl::Operator::placement(clock, box, Json::array({{{"scale", 1.0}, {"unit", "m/s"}}, {{"scale", 1.0}, {"unit", "m/s"}}})); } catch (const std::exception&) { refused = true; }
    CHECK(refused);   // a line has one coordinate
    const auto paper = cl::Manifold::line(1000, 1.0, "px", 0, "screen", "screen");   // a chart's time axis: a speed in pixels a second
    CHECK(cl::Operator::placement(clock, paper, Json::array({{{"scale", 120.0}, {"unit", "px/s"}}}))->property("placement")["to_unit"] == "px");
  }

  // ── a distance selection: the heat method on a surface; on a product, the factors' distances composed by the placement's scale ──
  {
    const auto ball = made_surface(s, {{"domain", {{"icosahedral", {{"subdivisions", 3}}}}}, {"positions", {"10*x", "10*y", "10*z"}}, {"name", "ball"},
                                       {"coordinate_system", {{"name", "head frame"}, {"unit", "mm"}}}});
    if (ball) {
      const auto clock = cl::Manifold::line(40, 0.005, "s", 0, "clock", "time");
      const auto spacetime = cl::product({ball, clock});
      const auto speed = cl::Operator::placement(clock, ball, Json::array({{{"scale", 200.0}, {"unit", "mm/s"}}}), "a speed");   // a sample is 1 mm
      s.put_made(spacetime);
      s.put_made(speed);
      const std::int64_t nV = ball->property("n_vertices").get<std::int64_t>();
      const Json heat{{"time_coefficient", 1.0}, {"boundary", "neumann"}, {"mass", "lumped"}};
      // the expected members: the heat distance on the sphere (its operator mesh) and |k - k0| dt on the line, composed
      const std::vector<double> P = [&] { const auto b = ball->array("positions")->read(); std::vector<double> v(b.size() / 8); std::memcpy(v.data(), b.data(), b.size()); return v; }();
      const auto fb = ball->array("faces");
      std::vector<std::int32_t> F(static_cast<std::size_t>(fb->size()));
      { const auto b = fb->read(); for (std::size_t k = 0; k < F.size(); ++k) { if (fb->dtype() == "int64") { std::int64_t v; std::memcpy(&v, b.data() + 8 * k, 8); F[k] = static_cast<std::int32_t>(v); } else std::memcpy(&F[k], b.data() + 4 * k, 4); } }
      namespace hd = nxr::geometry::heat_distance;
      const Eigen::VectorXd onBall = hd::Solver(hd::fromSurface(nxr::geometry::surfaceArrays(P.data(), static_cast<int>(nV), F.data(), static_cast<int>(F.size() / 3)), false),
                                                1.0, hd::Boundary::neumann, hd::Mass::lumped).distances({{7}}).col(0);
      Eigen::VectorXd onClock(40);
      for (int k = 0; k < 40; ++k) onClock[k] = std::abs(k - 20) * 0.005;
      const auto expected = nxr::selection::within_product_distance({onBall, onClock}, {1e-3, 0.2}, 4e-3);   // mm and a speed of 0.2 m/s, a radius of 4 mm
      Json distance = heat;
      distance.update(Json{{"centre", 7 + nV * 20}, {"radius", 4.0}, {"unit", "mm"}, {"placements", {speed->id()}}});
      const Operation made = s.run("make_selection", {{"manifold", spacetime->id()}, {"name", "a ball in space and time"}, {"distance", distance}});
      CHECK(made.applied());
      if (!made.applied()) std::printf("  %s\n", made.result.c_str());
      if (made.applied()) {
        const auto selected = std::dynamic_pointer_cast<cl::Selection>(s.object(made.arguments["id"].get<std::string>()));
        const auto values = selected->array("values");
        std::vector<std::int64_t> members(static_cast<std::size_t>(values->size()));
        const auto b = values->read();
        std::memcpy(members.data(), b.data(), b.size());
        CHECK(members == expected && !members.empty());
        std::printf("  distance selection on sphere x time: %zu members (the composed formula %zu)\n", members.size(), expected.size());
      }
      Json unplaced = distance;
      unplaced.erase("placements");
      const Operation refused = s.run("make_selection", {{"manifold", spacetime->id()}, {"distance", unplaced}});
      CHECK(!refused.applied() && refused.result.find("place it") != std::string::npos);   // a time step is no length without a speed: the box is the answer
      Json bare{{"centre", 7}, {"radius", 4.0}, {"unit", "mm"}};
      CHECK(!s.run("make_selection", {{"manifold", ball->id()}, {"distance", bare}}).applied());   // the heat method's options are stated
      bare.update(heat);
      const Operation onSurface = s.run("make_selection", {{"manifold", ball->id()}, {"distance", bare}});
      CHECK(onSurface.applied());
      if (onSurface.applied()) {
        std::int64_t within = 0;
        for (Eigen::Index v = 0; v < onBall.size(); ++v) within += onBall[v] <= 4.0;
        CHECK(std::dynamic_pointer_cast<cl::Selection>(s.object(onSurface.arguments["id"].get<std::string>()))->array("values")->size() == within);
      }
      // the iterative solve (conjugate gradients, incomplete Cholesky): the same ball; its tolerance and iterations are stated, an unknown method refused
      Json iterative = bare;
      iterative.update(Json{{"solve", "iterative"}, {"tolerance", 1e-12}, {"max_iterations", 2000}});
      const Operation byIteration = s.run("make_selection", {{"manifold", ball->id()}, {"distance", iterative}});
      CHECK(byIteration.applied());
      if (byIteration.applied() && onSurface.applied()) {
        const auto sizeOf = [&](const Operation& o) { return std::dynamic_pointer_cast<cl::Selection>(s.object(o.arguments["id"].get<std::string>()))->array("values")->size(); };
        CHECK(sizeOf(byIteration) == sizeOf(onSurface));
      }
      Json unstated = bare;
      unstated["solve"] = "iterative";
      CHECK(!s.run("make_selection", {{"manifold", ball->id()}, {"distance", unstated}}).applied());   // the iterative solve states its tolerance and iterations
      unstated["solve"] = "cholmod";
      CHECK(!s.run("make_selection", {{"manifold", ball->id()}, {"distance", unstated}}).applied());
    }
  }

  // ── nothing read: every property of a surface, points and their products with a line, through counting sources ──
  {
    std::atomic<int> reads{0};
    const std::vector<double> p{0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0};
    auto positions = std::make_shared<Counting>(cl::memory_source(std::vector<double>(p), {4, 3}), reads);
    auto faces = std::make_shared<Counting>(cl::memory_source(std::vector<std::int32_t>{0, 1, 2, 1, 3, 2}, {2, 3}), reads);
    const auto counted = cl::Manifold::surface(positions, faces, "counted", nullptr, Json(), Json(), "", nullptr, Json{{"radius", 1.0}, {"centre", {0.0, 0.0, 0.0}}});
    const auto points = cl::Manifold::points(std::make_shared<Counting>(cl::memory_source(std::vector<double>(p), {4, 3}), reads), "counted points");
    const int made = reads;
    for (const auto& m : {counted, points, cl::product({counted, time}), cl::product({points, time}), cl::product({counted, counted, frequency})}) {
      const Json all = m->properties();
      CHECK(all.contains("cell_type") && all.contains("signature") && all.contains("bidegree") && all.contains("basis") && all.contains("sphere") && all.contains("factor_units"));
    }
    CHECK(counted->property("basis")["modes"] == "spherical_harmonics");   // the sphere it was given
    CHECK(reads == made);
    std::printf("  no array read: %d reads when made, %d while every property was read\n", made, static_cast<int>(reads) - made);
  }

  // ── stored: the round sphere's record kept with it; a fresh open reads the same basis ──
  {
    const char* tmp = std::getenv("TMPDIR");
    const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_space_attributes_" + std::to_string(::getpid()));
    fs::remove_all(root);
    struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
    const std::string ds = (root / "scratch").string();
    nxr::io::task::create_dataset({.dataset = ds, .created_by = "test_space_attributes"});
    nxr::io::task::create_subject({.dataset = ds, .name = "S1", .created_by = "test_space_attributes"});
    CHECK(s.run("open_subject", {{"dataset", ds}, {"subject", "S1"}}).applied());
    const Operation stored = s.run("store", {{"id", sphere->id()}});
    CHECK(stored.applied());
    if (!stored.applied()) std::printf("  %s\n", stored.result.c_str());
    const auto fresh = cl::Dataset::open(ds)->subject("S1")->manifold(sphere->id());
    CHECK(fresh->property("basis") == sphere->property("basis") && fresh->property("cell_type") == "simplicial");
  }

  // ── rank 4 end to end through the session (a volume x a line: its tesseract cells, bidegree (3, 1)): a made selection, a field, planned and run, a labelling ──
  {
    const auto box = cl::Manifold::volume({3, 4, 5});
    const auto clock = cl::Manifold::line(6, 0.001, "s", 0, "clock", "time");
    const auto spacetime = cl::product({box, clock});   // 24 x 5 = 120 tesseract cells
    Session s;
    s.put_made(spacetime);
    // make_selection takes a bidegree: its elements are checked against the cells of that bidegree and the selection is kept as one of them
    const Operation proposed = s.propose("make_selection", {{"manifold", spacetime->id()}, {"name", "tesseracts"}, {"bidegree", Json::array({3, 1})}});
    s.put_array(proposed.arguments["id"], std::vector<std::int64_t>{0, 5, 119});
    CHECK(s.apply(proposed).applied());
    const auto picked = std::dynamic_pointer_cast<cl::Selection>(s.object(proposed.arguments["id"].get<std::string>()));
    CHECK(picked && picked->property("cell") == "3,1" && picked->property("n_elements") == 3 && picked->property("degree") == 4);
    const Operation past = s.propose("make_selection", {{"manifold", spacetime->id()}, {"bidegree", Json::array({3, 1})}});
    s.put_array(past.arguments["id"], std::vector<std::int64_t>{120});
    CHECK(!s.apply(past).applied());   // 120 cells of that bidegree: 0 .. 119
    const Operation wrong = s.propose("make_selection", {{"manifold", spacetime->id()}, {"bidegree", Json::array({3})}});
    s.put_array(wrong.arguments["id"], std::vector<std::int64_t>{0});
    CHECK(!s.apply(wrong).applied());   // one rank a factor
    // a field on those cells, a gain then a threshold: planned from attributes (the rank is the bidegree's sum), run, the outputs on the same cells
    std::vector<float> ramp(120);
    for (std::size_t k = 0; k < ramp.size(); ++k) ramp[k] = static_cast<float>(k);
    const auto density = cl::Field::made(spacetime, cl::memory_source(std::move(ramp), {120}), "density", "scalar", "", "", 0, {3, 1});
    const auto plus = cl::Operator::function("add", spacetime, spacetime, {{"c", 1.0}}, {}, "plus one");
    const auto above = cl::Operator::function("threshold", spacetime, spacetime, {{"low", 100.0}}, {}, "above 100");
    const Composition c{{density}, {{plus, {{"x", density->id()}}, "p", "plus one"}, {above, {{"x", "p"}}, "t", "above"}}, {"p", "t"}};
    const Json fits = check_fits(c);
    CHECK(fits.size() == 3);
    CHECK(fits[0]["rank"] == 4);
    CHECK(fits[0]["bidegree"] == Json::array({3, 1}) && fits[1]["bidegree"] == Json::array({3, 1}) && fits[2]["bidegree"] == Json::array({3, 1}));   // the input, then each step's output
    const Json document = describe(c).document;
    CHECK(document["fields"][0]["bidegree"] == Json::array({3, 1}) && document["fields"][0]["manifold"]["bidegrees"]["3,1"] == 120);
    const auto out = execute(c);
    const auto p = std::dynamic_pointer_cast<cl::Field>(out.at("p"));
    const auto t = std::dynamic_pointer_cast<cl::Selection>(out.at("t"));
    CHECK(p && p->property("cells")["key"] == "3,1" && p->property("n_values") == 120 && p->array("values")->shape()[0] == 120);
    CHECK(t && t->property("cell") == "3,1" && t->property("n_elements") == 21);   // plus one makes 1 .. 120; low 100 keeps 100 .. 120
    // a labelling of those cells, and a selection algebra that keeps the bidegree
    std::vector<std::int32_t> codes(120, 0);
    codes[7] = 1;
    const auto regions = cl::Field::labelling(spacetime, cl::memory_source(std::move(codes), {120}), {"quiet", "burst"}, 0, "regions", "", {3, 1});
    s.put_made(regions);
    CHECK(s.object(regions->id()) && regions->property("cells")["key"] == "3,1");
    const Operation other = s.propose("make_selection", {{"manifold", spacetime->id()}, {"name", "more"}, {"bidegree", Json::array({3, 1})}});
    s.put_array(other.arguments["id"], std::vector<std::int64_t>{5, 6});
    CHECK(s.apply(other).applied());
    const auto both = s.run("combine_selections", {{"how", "union"}, {"first", proposed.arguments["id"]}, {"second", other.arguments["id"]}});
    CHECK(both.applied());
    const auto merged = std::dynamic_pointer_cast<cl::Selection>(s.object(both.arguments["id"].get<std::string>()));
    CHECK(merged && merged->property("cell") == "3,1" && merged->property("n_elements") == 4);
  }

  std::printf("test_space_attributes: %d failure(s)\n", failures);
  return failures == 0 ? 0 : 1;
}
