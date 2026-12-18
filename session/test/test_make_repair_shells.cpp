// THE MAKES `repair_shells` and `check_shells` (L-M29, nxr::geometry::nested_shells; session/src/makes.h): nested closed surfaces, each with its own faces, checked
// into a record and repaired into new surfaces and a record. Synthetic only: concentric spheres of different subdivisions.
//   check_shells   a clean list: every shell closed with Betti numbers 1 0 1, no crossing, the least gap exact; a planted one: an open shell, a vertex through the next shell
//   repair_shells  the inner shell's pushed vertices put back inside by the gap, the made surfaces with their own faces and homology rows, every other vertex unmoved,
//                  the record's totals before and after; a gap for each pair
//   ids            derived from the shells and the options: the same make again is held and has the same ids; another gap, other ids; the same in another session
//   refusals       one shell, a gap not stated or not above 0 or not one for each pair, a manifold that is no surface, options below 1
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "nxr/geometry/cell_domains.h"
#include "nxr/io/classes/classes.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
using Json = nxr::io::Json;
using namespace nxr::session;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {
struct Sphere {
  std::vector<double> positions;
  std::vector<std::int32_t> faces;
};
Sphere sphere(int subdivisions, double radius) {
  auto cells = nxr::geometry::domain::icosahedral_subdivision(subdivisions);
  Sphere s{std::move(cells.points), std::move(cells.faces)};
  for (double& x : s.positions) x *= radius;
  return s;
}
std::shared_ptr<cl::Manifold> surface_of(const Sphere& s, const std::string& name) {
  const auto V = static_cast<std::int64_t>(s.positions.size() / 3), F = static_cast<std::int64_t>(s.faces.size() / 3);
  return cl::Manifold::surface(cl::memory_source(std::vector<double>(s.positions), {V, 3}), cl::memory_source(std::vector<std::int32_t>(s.faces), {F, 3}), name, nullptr, Json(),
                               Json{{"name", "scs"}, {"unit", "mm"}});
}
template <class T>
std::vector<T> values_of(const cl::ArraySource& s) {
  const auto b = s.read();
  std::vector<T> v(b.size() / sizeof(T));
  std::memcpy(v.data(), b.data(), b.size());
  return v;
}
double scalar_of(Session& session, const Json& made, const std::string& role) {
  const auto f = std::dynamic_pointer_cast<cl::Field>(session.object(made.at(role).get<std::string>()));
  return f ? values_of<double>(*f->array("values")).at(0) : -1e300;
}
}  // namespace

int main() {
  const Sphere inner_sphere = sphere(2, 10), middle_sphere = sphere(3, 12.5), outer_sphere = sphere(3, 15);
  const auto inner = surface_of(inner_sphere, "inner skull"), middle = surface_of(middle_sphere, "outer skull"), outer = surface_of(outer_sphere, "scalp");
  Session session;
  for (const auto& m : {inner, middle, outer}) session.put_made(m);
  const Json ids = Json::array({inner->id(), middle->id(), outer->id()});

  // CHECK_SHELLS on a clean list
  const Operation clean = session.run("check_shells", {{"shells", ids}, {"gap", 1.0}});
  CHECK(clean.applied());
  if (!clean.applied()) { std::printf("  %s\n", clean.result.c_str()); return 1; }
  const Json made = clean.arguments["made"];
  for (int i = 0; i < 3; ++i) {
    const std::string at = "shell_" + std::to_string(i) + "_";
    CHECK(scalar_of(session, made, at + "closed") == 1 && scalar_of(session, made, at + "b0") == 1 && scalar_of(session, made, at + "b1") == 0 && scalar_of(session, made, at + "b2") == 1);
    CHECK(scalar_of(session, made, at + "self_crossing") == 0 && scalar_of(session, made, at + "boundary_edges") == 0 && scalar_of(session, made, at + "nonmanifold_edges") == 0);
  }
  for (int k = 0; k < 2; ++k) {
    const std::string at = "pair_" + std::to_string(k) + "_";
    for (const char* count : {"crossing", "inner_not_inside", "outer_not_outside", "within_gap"}) CHECK(scalar_of(session, made, at + count) == 0);
    CHECK(scalar_of(session, made, at + "least_gap") > 2.0 && scalar_of(session, made, at + "least_gap") <= scalar_of(session, made, at + "vertex_gap") + 1e-12);
  }
  CHECK(session.run("check_shells", {{"shells", ids}, {"gap", 1.0}}).arguments["made"] == made);   // held: the same ids
  const auto record = std::dynamic_pointer_cast<cl::Manifold>(session.object(made["record"].get<std::string>()));
  CHECK(record && record->property("n_vertices") == 1);

  // an open shell is found: no closed flag, a boundary, no closed sheet
  Sphere open = middle_sphere;
  std::vector<std::int32_t> kept;
  for (std::size_t f = 0; f < open.faces.size(); f += 3)
    if (open.faces[f] != 7 && open.faces[f + 1] != 7 && open.faces[f + 2] != 7) kept.insert(kept.end(), open.faces.begin() + static_cast<std::ptrdiff_t>(f), open.faces.begin() + static_cast<std::ptrdiff_t>(f) + 3);
  open.faces = kept;
  const auto holed = surface_of(open, "holed skull");
  session.put_made(holed);
  const Operation found = session.run("check_shells", {{"shells", Json::array({inner->id(), holed->id(), outer->id()})}, {"gap", 1.0}});
  CHECK(found.applied());
  if (found.applied()) {
    CHECK(scalar_of(session, found.arguments["made"], "shell_1_closed") == 0 && scalar_of(session, found.arguments["made"], "shell_1_boundary_edges") >= 5);
    CHECK(scalar_of(session, found.arguments["made"], "shell_1_b2") == 0 && scalar_of(session, found.arguments["made"], "shell_0_closed") == 1);
  }

  // REPAIR_SHELLS: three vertices of the inner shell pushed through the next
  Sphere through = inner_sphere;
  const std::size_t pushed[] = {0, 5, 17};
  for (const auto v : pushed)
    for (int a = 0; a < 3; ++a) through.positions[3 * v + a] *= 1.5;   // radius 15, through the shell at 12.5
  const auto tangled = surface_of(through, "tangled inner skull");
  session.put_made(tangled);
  const Json tangled_ids = Json::array({tangled->id(), middle->id(), outer->id()});
  const Json arguments{{"shells", tangled_ids}, {"gap", 1.0}};
  const Operation checked = session.run("check_shells", arguments);
  CHECK(checked.applied() && scalar_of(session, checked.arguments["made"], "pair_0_inner_not_inside") == 3 && scalar_of(session, checked.arguments["made"], "pair_0_least_gap") < 0);
  const Operation repaired = session.run("repair_shells", arguments);
  CHECK(repaired.applied());
  if (repaired.applied()) {
    const Json m = repaired.arguments["made"];
    CHECK(scalar_of(session, m, "nesting_violations_before") >= 3 && scalar_of(session, m, "nesting_violations_after") == 0 && scalar_of(session, m, "within_gap_after") == 0);
    CHECK(scalar_of(session, m, "crossing_after") == 0 && scalar_of(session, m, "self_crossing_after") == 0 && scalar_of(session, m, "settled") == 1);
    CHECK(scalar_of(session, m, "least_gap_after") > 0.9 && scalar_of(session, m, "least_gap_before") < 0 && scalar_of(session, m, "passes") >= 2);
    const auto fixed_inner = std::dynamic_pointer_cast<cl::Manifold>(session.object(m["shell_0"].get<std::string>()));
    const auto fixed_outer = std::dynamic_pointer_cast<cl::Manifold>(session.object(m["shell_2"].get<std::string>()));
    CHECK(fixed_inner && fixed_inner->name() == "tangled inner skull repaired" && fixed_inner->property("coordinate_system")["unit"] == "mm");
    CHECK(fixed_inner->property("betti") == Json::array({1, 0, 1}));
    CHECK(values_of<std::int32_t>(*fixed_inner->array("faces")) == inner_sphere.faces && values_of<std::int32_t>(*fixed_outer->array("faces")) == outer_sphere.faces);   // each its own faces
    const auto positions = values_of<double>(*fixed_inner->array("positions"));
    for (std::size_t v = 0; v < inner_sphere.positions.size() / 3; ++v) {
      const bool moved = std::find(std::begin(pushed), std::end(pushed), v) != std::end(pushed);
      const bool same = std::equal(positions.begin() + 3 * v, positions.begin() + 3 * v + 3, through.positions.begin() + 3 * v);
      CHECK(same != moved);
    }
    CHECK(values_of<double>(*fixed_outer->array("positions")) == outer_sphere.positions);
    CHECK(values_of<double>(*tangled->array("positions")) == through.positions);   // the input is untouched
    // the repaired list measured: the made shells pass the check
    const Operation after = session.run("check_shells", {{"shells", Json::array({m["shell_0"], m["shell_1"], m["shell_2"]})}, {"gap", 1.0}});
    CHECK(after.applied() && scalar_of(session, after.arguments["made"], "pair_0_within_gap") == 0 && scalar_of(session, after.arguments["made"], "pair_0_least_gap") > 0.9);
    // the same make again: held; another gap or another list, other ids; the same recipe in another session, the same ids
    CHECK(session.run("repair_shells", arguments).arguments["made"] == m);
    Json other = arguments;
    other["gap"] = 1.5;
    const Operation different = session.run("repair_shells", other);
    CHECK(different.applied() && different.arguments["made"]["shell_0"] != m["shell_0"]);
    Session second;
    for (const auto& s : {tangled, middle, outer}) second.put_made(s);
    CHECK(second.run("repair_shells", arguments).arguments["made"] == m);
  }

  // a gap for each pair: the second pair is 2.5 apart, so a gap of 3 moves it and a gap of 1 for the first does not
  const Operation each = session.run("repair_shells", {{"shells", ids}, {"gap", Json::array({1.0, 3.0})}});
  CHECK(each.applied() && scalar_of(session, each.arguments["made"], "within_gap_before") > 0 && scalar_of(session, each.arguments["made"], "within_gap_after") == 0);

  // refusals, with their reasons
  const auto refusal = [&](const std::string& name, Json args, const std::string& words) {
    const Operation r = session.run(name, args);
    const bool found = !r.applied() && r.result.find(words) != std::string::npos;
    if (!found) std::printf("  wanted a refusal with \"%s\", got: %s\n", words.c_str(), r.result.c_str());
    return found;
  };
  CHECK(refusal("repair_shells", {{"shells", Json::array({inner->id()})}, {"gap", 1.0}}, "at least two"));
  CHECK(refusal("repair_shells", {{"shells", ids}}, "`gap` is a number"));
  CHECK(refusal("repair_shells", {{"shells", ids}, {"gap", 0.0}}, "above 0"));
  CHECK(refusal("repair_shells", {{"shells", ids}, {"gap", Json::array({1.0})}}, "one gap for each neighbouring pair"));
  CHECK(refusal("repair_shells", {{"shells", ids}, {"gap", 1.0}, {"max_passes", 0}}, "at least 1"));
  CHECK(refusal("check_shells", {{"shells", ids}, {"gap", "wide"}}, "finite number"));
  const auto line = cl::Manifold::line(4, 1.0, "mm", 0, "a line", "x");
  session.put_made(line);
  CHECK(refusal("check_shells", {{"shells", Json::array({inner->id(), line->id()})}, {"gap", 1.0}}, "not a surface manifold"));

  if (failures == 0) std::printf("PASS test_make_repair_shells\n");
  return failures == 0 ? 0 : 1;
}
