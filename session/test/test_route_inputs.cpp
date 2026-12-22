// WHAT A STEP READS ABOUT A READ OBJECT, AND HOW IT IS TOLD (lane route-inputs; compute/include/nxr/core/operation.h, the block "lane route-inputs" of
// OperationObject): each capability of the generic route proven on synthetic objects, exactly, through the operations it unblocks.
//   (1) NAMES: a read labelling's names of its codes stated as `<role>_names` (OperationObject::names). Six channels, their type labelling (MEG GRAD, MEG MAG,
//       EEG) and quality labelling (good, bad): good_channels_of_type MEG picks 0, 1, 2, 5; good_channels of EEG picks 4; a field with no names is refused
//       at plan. Names GIVEN BY AN IMPLEMENTATION (`labels` {"&names"}, a text array): the 10-05 montage on a sphere gives its points' names labelling; read
//       again in the same composition, its names are stated when that step runs: montage_labels gives 21 points of the 10-20 system, 56 more of the 10-10, 268 more.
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

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  names();
  if (failures == 0) std::printf("PASS test_route_inputs\n");
  else std::printf("FAIL test_route_inputs (%d)\n", failures);
  return failures == 0 ? 0 : 1;
}
