// THE MAKE `thickness` (L-ME18 composite, nxr::geometry::surface_measures::thickness; session/src/makes.h): the cortex's thickness at each vertex of a white and a pial surface of one
// topology, a field on the pial's vertices. Synthetic only: concentric spheres.
//   concentric   a white sphere of radius 10 inside a pial sphere of radius 12: the thickness is the 2 between them (within 0.1: a sphere's faces fall a little inside
//                it), in the pial's unit, on the pial's vertices; a cap below the 2 gives the cap everywhere
//   the function the made values equal nxr::geometry::surface_measures::thickness's on the same positions, exactly
//   a dent       a white vertex pulled in to radius 8: its thickness is the mean of its 4 to the pial and the distance back, and the vertices away from it are still 2
//   ids          derived from the inputs and the cap: the same make again is held and has the same id; another cap, another id
//   refusals     two surfaces of another topology, a cap not stated or not above 0, a manifold that is no surface
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "nxr/geometry/cell_domains.h"
#include "nxr/geometry/surface_measures.h"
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
std::vector<double> thickness_of(Session& session, const Json& made) {
  const auto f = std::dynamic_pointer_cast<cl::Field>(session.object(made["thickness"].get<std::string>()));
  const auto b = f->array("values")->read();
  std::vector<double> v(b.size() / sizeof(double));
  std::memcpy(v.data(), b.data(), b.size());
  return v;
}
}  // namespace

int main() {
  const Sphere white_sphere = sphere(3, 10), pial_sphere = sphere(3, 12);
  const auto white = surface_of(white_sphere, "white"), pial = surface_of(pial_sphere, "pial");
  Session session;
  session.put_made(white);
  session.put_made(pial);

  const Json inputs{{"white", white->id()}, {"pial", pial->id()}, {"cap", 5.0}};
  const Operation op = session.run("thickness", inputs);
  CHECK(op.applied());
  if (!op.applied()) { std::printf("  %s\n", op.result.c_str()); return 1; }
  const Json made = op.arguments["made"];
  const auto field = std::dynamic_pointer_cast<cl::Field>(session.object(made["thickness"].get<std::string>()));
  CHECK(field && std::get<std::shared_ptr<cl::Manifold>>(field->relation("manifold"))->id() == pial->id());
  CHECK(field->property("unit") == "mm" && field->property("value_type") == "scalar" && field->array("values")->dtype() == "float64");
  const auto t = thickness_of(session, made);
  const std::size_t V = pial_sphere.positions.size() / 3;
  CHECK(t.size() == V);
  double worst = 0;
  for (const double x : t) worst = std::max(worst, std::abs(x - 2.0));
  std::printf("  concentric spheres: worst |thickness - 2| %.4f mm\n", worst);
  CHECK(worst < 0.1);
  CHECK(t == nxr::geometry::surface_measures::thickness(white_sphere.positions, pial_sphere.positions, white_sphere.faces, 5.0));   // the function's own values

  // a cap below the 2 between the spheres is the thickness everywhere
  const Operation capped = session.run("thickness", {{"white", white->id()}, {"pial", pial->id()}, {"cap", 1.5}});
  CHECK(capped.applied() && capped.arguments["made"]["thickness"] != made["thickness"]);
  if (capped.applied()) for (const double x : thickness_of(session, capped.arguments["made"])) CHECK(x == 1.5);

  // a dent: one white vertex pulled in to radius 8
  Sphere dented = white_sphere;
  const std::size_t at = 7;
  for (int a = 0; a < 3; ++a) dented.positions[3 * at + a] *= 0.8;
  const auto dent = surface_of(dented, "dented white");
  session.put_made(dent);
  const Operation pulled = session.run("thickness", {{"white", dent->id()}, {"pial", pial->id()}, {"cap", 5.0}});
  CHECK(pulled.applied());
  if (pulled.applied()) {
    const auto d = thickness_of(session, pulled.arguments["made"]);
    std::printf("  dent: thickness %.3f at the pulled vertex\n", d[at]);
    CHECK(d[at] > 2.5 && d[at] < 3.6);
    std::size_t near_two = 0;
    for (const double x : d) near_two += std::abs(x - 2.0) < 0.1;
    CHECK(near_two >= V * 95 / 100);
    CHECK(d == nxr::geometry::surface_measures::thickness(dented.positions, pial_sphere.positions, white_sphere.faces, 5.0));
  }

  // ids: held on a repeat; the same recipe in another session, the same id
  CHECK(session.run("thickness", inputs).arguments["made"] == made);
  {
    Session second;
    second.put_made(white);
    second.put_made(pial);
    CHECK(second.run("thickness", inputs).arguments["made"] == made);
  }

  // refusals, with their reasons
  const auto refusal = [&](Json args, const std::string& words) {
    const Operation r = session.run("thickness", args);
    const bool found = !r.applied() && r.result.find(words) != std::string::npos;
    if (!found) std::printf("  wanted a refusal with \"%s\", got: %s\n", words.c_str(), r.result.c_str());
    return found;
  };
  const auto coarse = surface_of(sphere(2, 10), "coarse white");
  session.put_made(coarse);
  CHECK(refusal({{"white", coarse->id()}, {"pial", pial->id()}, {"cap", 5.0}}, "not of one topology"));
  CHECK(refusal({{"white", white->id()}, {"pial", pial->id()}}, "`cap` is a number to state"));
  CHECK(refusal({{"white", white->id()}, {"pial", pial->id()}, {"cap", 0.0}}, "above 0"));
  const auto line = cl::Manifold::line(4, 1.0, "mm", 0, "a line", "x");
  session.put_made(line);
  CHECK(refusal({{"white", pial->id()}, {"pial", line->id()}, {"cap", 5.0}}, "surface manifold"));

  if (failures == 0) std::printf("PASS test_make_thickness\n");
  return failures == 0 ? 0 : 1;
}
