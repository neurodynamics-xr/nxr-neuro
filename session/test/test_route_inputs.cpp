// WHAT A STEP READS ABOUT A READ OBJECT, AND HOW IT IS TOLD (lane route-inputs; compute/include/nxr/core/operation.h, the block "lane route-inputs" of
// OperationObject): each capability of the generic route proven on synthetic objects, exactly, through the operations it unblocks.
//   (1) NAMES: a read labelling's names of its codes stated as `<role>_names` (OperationObject::names). Six channels, their type labelling (MEG GRAD, MEG MAG,
//       EEG) and quality labelling (good, bad): good_channels_of_type MEG picks 0, 1, 2, 5; good_channels of EEG picks 4; a field with no names is refused
//       at plan. Names GIVEN BY AN IMPLEMENTATION (`labels` {"&names"}, a text array): the 10-05 montage on a sphere gives its points' names labelling; read
//       again in the same composition, its names are stated when that step runs: montage_labels gives 21 points of the 10-20 system, 56 more of the 10-10, 268 more.
//   (2, 3; lane route-inputs-2) KEEPS AND ANSWERS, A SELECTOR BY PRESENCE: homology of 5 points is (5), always a list ("betti[]"), Euler 5, kept on the points;
//       asked again it is answered from the kept rows (nothing runs: a points manifold whose arrays are gone answers); a product of 3 points and 2 points, neither
//       kept, runs on each factor first and answers (1, 0, 2, 0, 1) from their rows by Kunneth; homology naming neither `manifold` nor `field` is refused with both names.
//   (transition; lane route-inputs-2) A READ TRANSITION'S ATTRIBUTES: surface_fit told a transition from another volume refuses it as not starting from the
//       image's voxels; one from the image's volume passes that check (its from manifold stated) and is refused as ending in a system of no length unit.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "nxr/geometry/cell_domains.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/uuid.h"
#include "nxr/session/describe.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
using nxr::io::Json;
using namespace nxr::session;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {

std::vector<std::int64_t> integers_of(const std::shared_ptr<cl::Instance>& object, const std::string& array = "values") {
  const auto node = std::dynamic_pointer_cast<cl::Node>(object);
  const auto source = node->array(array);
  const auto bytes = source->read(std::vector<std::int64_t>(source->shape().size(), 0), source->shape());
  std::vector<std::int64_t> out;
  if (source->dtype() == "int32") {
    std::vector<std::int32_t> v(bytes.size() / 4);
    std::memcpy(v.data(), bytes.data(), bytes.size());
    out.assign(v.begin(), v.end());
  } else {
    out.resize(bytes.size() / 8);
    std::memcpy(out.data(), bytes.data(), bytes.size());
  }
  return out;
}

std::shared_ptr<cl::Field> labelling(const std::shared_ptr<cl::Manifold>& on, std::vector<std::int32_t> codes, std::vector<std::string> names, const std::string& name) {
  const auto n = static_cast<std::int64_t>(codes.size());
  return cl::Field::labelling(on, cl::memory_source(std::move(codes), {n}), std::move(names), 0, name);
}

// (1) names of a read labelling, and names given by an implementation
void names() {
  std::printf("(1) names: a read labelling's names stated as <role>_names; names given by an implementation\n");
  const auto channels = cl::Manifold::points(cl::memory_source(std::vector<double>(18, 0.0), {6, 3}), "six channels", Json{{"name", "device"}, {"unit", "m"}});
  const auto type = labelling(channels, {0, 0, 1, 1, 2, 0}, {"MEG GRAD", "MEG MAG", "EEG"}, "type");
  const auto quality = labelling(channels, {0, 0, 0, 1, 0, 0}, {"good", "bad"}, "quality");
  // a field that is no labelling states no names (a labelling made with none names its codes by their numbers: io's rule)
  const auto unnamed = cl::Field::made(channels, cl::memory_source(std::vector<double>{0, 0, 0, 1, 0, 0}, {6}), "quality as numbers", "scalar", "");
  Session session;
  for (const auto& o : std::vector<std::shared_ptr<cl::Instance>>{channels, type, quality, unnamed}) session.put_made(o);
  const Operation meg = session.run("good_channels_of_type", {{"type", type->id()}, {"quality", quality->id()}, {"sensor_type", "MEG"}});
  CHECK(meg.applied());
  if (!meg.applied()) std::printf("  %s\n", meg.result.c_str());
  else {
    const auto pick = integers_of(session.object(meg.arguments["made"]["pick"].get<std::string>()));
    std::printf("  good MEG channels:");
    for (const auto k : pick) std::printf(" %lld", static_cast<long long>(k));
    std::printf("\n");
    CHECK((pick == std::vector<std::int64_t>{0, 1, 2, 5}));
  }
  const Operation eeg = session.run("good_channels", {{"type", type->id()}, {"quality", quality->id()}, {"channel_types", Json::array({"EEG"})}});
  CHECK(eeg.applied());
  if (!eeg.applied()) std::printf("  %s\n", eeg.result.c_str());
  else CHECK((integers_of(session.object(eeg.arguments["made"]["channels"].get<std::string>())) == std::vector<std::int64_t>{4}));
  const Operation refused = session.run("good_channels_of_type", {{"type", type->id()}, {"quality", unnamed->id()}, {"sensor_type", "MEG"}});
  CHECK(!refused.applied() && refused.result.find("names of its 'quality', which states none") != std::string::npos);
  std::printf("  refused: %s\n", refused.result.c_str());

  // the 10-05 montage on a sphere of radius 0.1 m gives its points' names (texts of its implementation); montage_labels reads them in the same composition
  const double radius = 0.1;
  auto domain = nxr::geometry::domain::icosahedral_subdivision(3);
  std::vector<double> positions = domain.points;
  for (auto& x : positions) x *= radius;
  const auto vertices = static_cast<std::int64_t>(positions.size() / 3), triangles = static_cast<std::int64_t>(domain.faces.size() / 3);
  const auto scalp = cl::Manifold::surface(cl::memory_source(positions, {vertices, 3}), cl::memory_source(std::vector<std::int32_t>(domain.faces.begin(), domain.faces.end()), {triangles, 3}),
                                           "scalp", nullptr, Json(), Json{{"name", "head"}, {"unit", "m"}});
  const auto landmarks = cl::Manifold::points(cl::memory_source(std::vector<double>{0, radius, 0, 0, -radius, 0, -radius, 0, 0, radius, 0, 0}, {4, 3}), "landmarks",
                                              Json{{"name", "head"}, {"unit", "m"}});
  Composition c;
  c.objects = {scalp, landmarks};
  Step place;
  place.operation = "L-M23";
  place.function = "tenFivePositions";
  place.inputs = {{"surface", scalp->id()}, {"landmarks", landmarks->id()}};
  const std::string names_id = nxr::io::uuid7();
  place.outputs = {{"names", names_id}};
  Step systems;
  systems.operation = "L-S05";
  systems.function = "montageSystems";
  systems.inputs = {{"names", names_id}};
  const std::string system_id = nxr::io::uuid7();
  systems.outputs = {{"system", system_id}};
  c.steps = {place, systems};
  c.held = {names_id, system_id};
  const Json description = describe(c).document;
  bool left_to_the_run = false;
  for (const auto& entry : description.at("operations"))
    if (entry.at("function") == "montageSystems") left_to_the_run = entry.value("names_at_run", Json::array()) == Json::array({"names"});
  CHECK(left_to_the_run);
  try {
    const auto held = execute(c);
    const auto point_names = held.at(names_id)->property("names");
    const auto codes = integers_of(held.at(system_id));
    std::int64_t counts[3] = {0, 0, 0};
    for (const auto k : codes) if (k >= 0 && k < 3) ++counts[k];
    std::printf("  %zu named points (first %s); systems: %lld 10-20, %lld 10-10 only, %lld 10-05 only; the system's names %s\n", point_names.size(),
                point_names.empty() ? "" : point_names[0].get<std::string>().c_str(), static_cast<long long>(counts[0]), static_cast<long long>(counts[1]),
                static_cast<long long>(counts[2]), held.at(system_id)->property("names").dump().c_str());
    CHECK(point_names.size() == 345 && codes.size() == 345 && counts[0] == 21 && counts[1] == 56 && counts[2] == 268);
    CHECK(held.at(system_id)->property("names") == Json::array({"10-20", "10-10", "10-05"}));
  } catch (const std::exception& e) {
    std::printf("  failed: %s\n", e.what());
    CHECK(false);
  }
}

// an octahedron of `radius` about the origin (6 vertices, 8 faces outward), in the frame given
std::shared_ptr<cl::Manifold> octahedron(double radius, const Json& frame, const std::string& name) {
  std::vector<double> p{radius, 0, 0, -radius, 0, 0, 0, radius, 0, 0, -radius, 0, 0, 0, radius, 0, 0, -radius};
  std::vector<std::int32_t> f{0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5};
  return cl::Manifold::surface(cl::memory_source(std::move(p), {6, 3}), cl::memory_source(std::move(f), {8, 3}), name, nullptr, Json(), frame);
}
std::vector<double> reals_of(const std::shared_ptr<cl::Instance>& object, const std::string& array = "values") {
  const auto node = std::dynamic_pointer_cast<cl::Node>(object);
  const auto source = node->array(array);
  const auto bytes = source->read(std::vector<std::int64_t>(source->shape().size(), 0), source->shape());
  std::vector<double> v(bytes.size() / sizeof(double));
  std::memcpy(v.data(), bytes.data(), bytes.size());
  return v;
}

// (4) a read surface's frame unit stated to the implementation: the white and pial steps work in millimetres and give back in the surface's unit
void frame_unit() {
  std::printf("(4) frame unit: a surface in metres read in millimetres and given back in metres\n");
  const Json metres{{"name", "head"}, {"unit", "m"}};
  const auto white = octahedron(0.010, metres, "white"), pial = octahedron(0.011, metres, "pial");
  const auto unitless = octahedron(10.0, Json{{"name", "head"}}, "no unit"), inner = octahedron(9.0, Json{{"name", "head"}}, "inner no unit");
  Session session;
  for (const auto& o : std::vector<std::shared_ptr<cl::Instance>>{white, pial, unitless, inner}) session.put_made(o);
  // L-M36: re-grown 2 mm along the normals (radial on the octahedron by its symmetry): every vertex at 0.012 m, in the pial's frame, metres
  const Operation regrown = session.run("surface_regrow", {{"white", white->id()}, {"pial", pial->id()}, {"strategy", "white_first_regrow"}, {"offset", 2.0}});
  CHECK(regrown.applied());
  if (!regrown.applied()) std::printf("  %s\n", regrown.result.c_str());
  else {
    const auto made = std::dynamic_pointer_cast<cl::Manifold>(session.object(regrown.arguments["made"]["pial"].get<std::string>()));
    const auto p = reals_of(made, "positions");
    double worst = 0;
    for (std::size_t v = 0; v < 6; ++v) worst = std::max(worst, std::abs(std::sqrt(p[3 * v] * p[3 * v] + p[3 * v + 1] * p[3 * v + 1] + p[3 * v + 2] * p[3 * v + 2]) - 0.012));
    std::printf("  regrown: every vertex 0.012 m from the centre to %.1e m; its frame %s\n", worst, made->property("coordinate_system").dump().c_str());
    CHECK(p.size() == 18 && worst < 1e-15 && made->property("coordinate_system").value("unit", std::string()) == "m");
  }
  // L-M29 crossings: an octahedron crosses nothing of its own, and its partner inside it nothing either (counts 0, exact)
  const Operation crossings = session.run("surface_crossings", {{"surface", pial->id()}, {"partner", white->id()}});
  CHECK(crossings.applied());
  if (!crossings.applied()) std::printf("  %s\n", crossings.result.c_str());
  else {
    const Json& made = crossings.arguments["made"];
    CHECK(made.contains("partner_crossing") && made.contains("partner_count"));
    CHECK(reals_of(session.object(made["self_count"].get<std::string>())) == std::vector<double>{0});
    CHECK(reals_of(session.object(made["partner_count"].get<std::string>())) == std::vector<double>{0});
    CHECK(reals_of(session.object(made["self"].get<std::string>())).size() == 8);
  }
  const Operation alone = session.run("surface_crossings", {{"surface", pial->id()}});
  CHECK(alone.applied() && !alone.arguments["made"].contains("partner_crossing"));
  // a frame with no unit: refused unless `surface_unit` gives one; a unit that disagrees with the frame's is refused
  const Operation unstated = session.run("surface_regrow", {{"white", inner->id()}, {"pial", unitless->id()}, {"strategy", "joint"}});
  CHECK(!unstated.applied() && unstated.result.find("states no length unit") != std::string::npos);
  std::printf("  refused: %s\n", unstated.result.c_str());
  const Operation given = session.run("surface_regrow", {{"white", inner->id()}, {"pial", unitless->id()}, {"strategy", "joint"}, {"surface_unit", "mm"}});
  CHECK(given.applied());
  if (given.applied()) CHECK(reals_of(session.object(given.arguments["made"]["pial"].get<std::string>()), "positions")[0] == 10.0);
  const Operation disagree = session.run("surface_regrow", {{"white", white->id()}, {"pial", pial->id()}, {"strategy", "joint"}, {"surface_unit", "mm"}});
  CHECK(!disagree.applied() && disagree.result.find("states its unit 'm'") != std::string::npos);
  std::printf("  refused: %s\n", disagree.result.c_str());
}


// (2, 3) lane route-inputs-2: a step keeps an attribute on what it reads and answers from it; a face's implementation chosen by the arguments it names
void keeps_and_answers() {
  std::printf("keeps and answers (lane route-inputs-2)\n");
  Session session;
  const auto sphere = [](const std::string& name) {
    auto cells = nxr::geometry::domain::icosahedral_subdivision(1);
    const auto V = static_cast<std::int64_t>(cells.points.size() / 3), F = static_cast<std::int64_t>(cells.faces.size() / 3);
    return cl::Manifold::surface(cl::memory_source(std::vector<double>(cells.points), {V, 3}), cl::memory_source(std::vector<std::int32_t>(cells.faces), {F, 3}), name, nullptr,
                                 Json(), Json{{"name", "scs"}, {"unit", "m"}});
  };
  const auto first_sphere = sphere("first sphere");
  session.put_made(first_sphere);
  CHECK(first_sphere->property("betti").is_null());
  const Operation first = session.run("homology", {{"manifold", first_sphere->id()}});
  CHECK(first.applied() && Json::parse(first.note) == Json({{"betti", {1, 0, 1}}, {"euler_characteristic", 2}}));
  if (!first.applied()) std::printf("  %s\n", first.result.c_str());
  CHECK(first_sphere->property("betti") == Json::array({1, 0, 1}));   // kept on the read manifold
  // io states the attribute of five points from their kind: answered from it, a list of one value ("betti[]" when run; the attribute as io states it here)
  std::vector<double> positions(15, 0.0);
  const auto five = cl::Manifold::points(cl::memory_source(std::move(positions), {5, 3}), "five points", Json());
  session.put_made(five);
  const Operation points = session.run("homology", {{"manifold", five->id()}});
  CHECK(points.applied() && Json::parse(points.note)["betti"] == Json::array({5}));
  // a product of two spheres, neither kept: each factor first, then the product's from their rows (Kunneth)
  const auto a = sphere("sphere a"), b = sphere("sphere b");
  session.put_made(a);
  session.put_made(b);
  const auto by = cl::product({a, b});
  session.put_made(by);
  const Operation product = session.run("homology", {{"manifold", by->id()}});
  CHECK(product.applied() && Json::parse(product.note)["betti"] == Json::array({1, 0, 2, 0, 1}) && Json::parse(product.note)["euler_characteristic"] == 4);
  if (!product.applied()) std::printf("  %s\n", product.result.c_str());
  CHECK(a->property("betti") == Json::array({1, 0, 1}) && b->property("betti") == Json::array({1, 0, 1}));
  const Operation neither = session.run("homology", {{"threshold", 0.5}});
  CHECK(!neither.applied() && neither.result.find("`manifold` or `field`") != std::string::npos);
  std::printf("  sphere (1, 0, 1) kept; 5 points (5) from io's attribute; sphere x sphere (1, 0, 2, 0, 1) from the factors' rows; refused: %s\n", neither.result.c_str());
}

// (transition) lane route-inputs-2: a read transition's attributes stated to the implementation (kind, the manifold it starts from, its systems and unit)
void transition_attributes() {
  std::printf("transition attributes (lane route-inputs-2)\n");
  Session session;
  auto cells = nxr::geometry::domain::icosahedral_subdivision(1);
  const auto V = static_cast<std::int64_t>(cells.points.size() / 3), F = static_cast<std::int64_t>(cells.faces.size() / 3);
  const auto surface = [&](const std::string& name) {
    return cl::Manifold::surface(cl::memory_source(std::vector<double>(cells.points), {V, 3}), cl::memory_source(std::vector<std::int32_t>(cells.faces), {F, 3}), name, nullptr,
                                 Json(), Json{{"name", "scs"}, {"unit", "mm"}});
  };
  const auto white = surface("white"), pial = surface("pial");
  const auto lattice = cl::Manifold::volume({4, 4, 4}, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, {"i", "j", "k"}, "image lattice");
  const auto other = cl::Manifold::volume({4, 4, 4}, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}, {"i", "j", "k"}, "other lattice");
  const auto image = cl::Field::made(lattice, cl::memory_source(std::vector<double>(64, 1.0), {64}), "image", "scalar", "a.u.");
  const auto affine = [] { return cl::memory_source(std::vector<double>{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0}, {3, 4}); };
  const auto from_image = cl::Operator::transition(lattice, other, affine(), Json::object(), Json::object(), "from the image");
  const auto from_other = cl::Operator::transition(other, lattice, affine(), Json::object(), Json::object(), "from another volume");
  for (const auto& o : std::vector<std::shared_ptr<cl::Instance>>{white, pial, lattice, other, image, from_image, from_other}) session.put_made(o);
  const Json base{{"image", image->id()}, {"whites", {white->id()}}, {"pials", {pial->id()}}};
  Json wrong = base, right = base;
  wrong["transition"] = from_other->id();
  right["transition"] = from_image->id();
  const Operation not_from = session.run("surface_fit", wrong), no_unit = session.run("surface_fit", right);
  CHECK(!not_from.applied() && not_from.result.find("does not start from the voxels of the image's volume 'image lattice'") != std::string::npos);
  CHECK(!no_unit.applied() && no_unit.result.find("states no length unit") != std::string::npos);
  std::printf("  refused: %s\n  refused: %s\n", not_from.result.c_str(), no_unit.result.c_str());
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  names();
  frame_unit();
  keeps_and_answers();
  transition_attributes();
  if (failures == 0) std::printf("PASS test_route_inputs\n");
  else std::printf("FAIL test_route_inputs (%d)\n", failures);
  return failures == 0 ? 0 : 1;
}
