// THE MAKE `repair_white_pial` (L-M29, nxr::geometry::surface_repair::repairWhitePial; session/src/makes.h): a white and a pial surface of one topology made two
// repaired surfaces and a record of the counts. Synthetic only: a pair of concentric spheres.
//   clean pair   nothing moves: the made surfaces hold the inputs' positions and faces, the counts are zero, no flow; the inputs are untouched; the frame is carried
//   a white      five vertices of the white pushed out through the pial: five found outside before, none after; the white is kept and the pial regrown outside it
//   ids          derived from the inputs and the options: the same make again is held and has the same ids; another gap, other ids
//   noisy pair   a pair crossing itself and each other everywhere: nothing crosses after, the options stated in the derivation (other options, other ids)
//   refusals     two surfaces of another topology, a gap not stated or not above 0, options out of range, smoothing times not increasing, a manifold that is no surface
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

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
double scalar_of(Session& session, const std::string& id) {
  const auto f = std::dynamic_pointer_cast<cl::Field>(session.object(id));
  return f ? values_of<double>(*f->array("values")).at(0) : -1;
}
double radius_at(const std::vector<double>& p, std::size_t v) { return std::sqrt(p[3 * v] * p[3 * v] + p[3 * v + 1] * p[3 * v + 1] + p[3 * v + 2] * p[3 * v + 2]); }
}  // namespace

int main() {
  const Sphere pial_sphere = sphere(3, 12), white_sphere = sphere(3, 10);
  const auto pial = surface_of(pial_sphere, "pial"), white = surface_of(white_sphere, "white");
  Session session;
  session.put_made(white);
  session.put_made(pial);

  // a clean pair: nothing moves
  const Json inputs{{"white", white->id()}, {"pial", pial->id()}, {"gap", 0.1}};
  const Operation clean = session.run("repair_white_pial", inputs);
  CHECK(clean.applied());
  if (!clean.applied()) { std::printf("  %s\n", clean.result.c_str()); return 1; }
  const Json made = clean.arguments["made"];
  const auto out_white = std::dynamic_pointer_cast<cl::Manifold>(session.object(made["white"].get<std::string>()));
  const auto out_pial = std::dynamic_pointer_cast<cl::Manifold>(session.object(made["pial"].get<std::string>()));
  CHECK(out_white && out_pial && out_white->kind() == std::optional<std::string>("surface"));
  CHECK(values_of<double>(*out_white->array("positions")) == white_sphere.positions && values_of<double>(*out_pial->array("positions")) == pial_sphere.positions);
  CHECK(values_of<std::int32_t>(*out_white->array("faces")) == white_sphere.faces);
  CHECK(out_white->name() == "white repaired" && out_white->property("coordinate_system")["unit"] == "mm");
  CHECK(out_white->property("betti") == Json::array({1, 0, 1}) && out_pial->property("betti") == Json::array({1, 0, 1}));   // two spheres' homology rows
  CHECK(out_white->id() != white->id() && values_of<double>(*white->array("positions")) == white_sphere.positions);   // the input is untouched
  for (const char* count : {"white_crossing_before", "pial_crossing_before", "white_outside_before", "pial_inside_before", "white_crossing_after", "pial_crossing_after",
                            "white_outside_after", "pial_inside_after"})
    CHECK(scalar_of(session, made[count].get<std::string>()) == 0);
  CHECK(scalar_of(session, made["steps"].get<std::string>()) == 0 && scalar_of(session, made["offset"].get<std::string>()) == 0);
  const auto record = std::dynamic_pointer_cast<cl::Manifold>(session.object(made["record"].get<std::string>()));
  CHECK(record && record->property("n_vertices") == 1);

  // the same make again: held, the same ids; another gap, other ids; the same recipe in another session, the same ids
  CHECK(session.run("repair_white_pial", inputs).arguments["made"] == made);
  Json other = inputs;
  other["gap"] = 0.2;
  const Operation different = session.run("repair_white_pial", other);
  CHECK(different.applied() && different.arguments["made"]["white"] != made["white"]);
  {
    Session second;
    second.put_made(white);
    second.put_made(pial);
    CHECK(second.run("repair_white_pial", inputs).arguments["made"] == made);
  }

  // five white vertices pushed out through the pial
  Sphere through = white_sphere;
  const std::size_t pushed[] = {0, 5, 17, 40, 99};
  for (const auto v : pushed)
    for (int a = 0; a < 3; ++a) through.positions[3 * v + a] *= 1.3;   // radius 13, outside the pial's 12
  const auto tangled = surface_of(through, "tangled white");
  session.put_made(tangled);
  const Operation repaired = session.run("repair_white_pial", {{"white", tangled->id()}, {"pial", pial->id()}, {"gap", 0.1}});
  CHECK(repaired.applied());
  if (repaired.applied()) {
    const Json m = repaired.arguments["made"];
    CHECK(scalar_of(session, m["white_outside_before"].get<std::string>()) == 5 && scalar_of(session, m["white_outside_after"].get<std::string>()) == 0);
    CHECK(scalar_of(session, m["pial_inside_after"].get<std::string>()) == 0 && scalar_of(session, m["white_crossing_after"].get<std::string>()) == 0);
    CHECK(scalar_of(session, m["steps"].get<std::string>()) >= 1 && scalar_of(session, m["white_pial_crossing_after"].get<std::string>()) == 0);
    const auto kept = values_of<double>(*std::dynamic_pointer_cast<cl::Manifold>(session.object(m["white"].get<std::string>()))->array("positions"));
    CHECK(kept == through.positions);   // the white crosses nothing of its own: it is kept, and the pial regrown outside it
    const auto regrown = values_of<double>(*std::dynamic_pointer_cast<cl::Manifold>(session.object(m["pial"].get<std::string>()))->array("positions"));
    for (const auto v : pushed) CHECK(radius_at(regrown, v) > radius_at(kept, v));
    // max_steps 0: the repair's start (the white kept, the pial regrown outside it), the flow not run
    const Operation start = session.run("repair_white_pial", {{"white", tangled->id()}, {"pial", pial->id()}, {"gap", 0.1}, {"max_steps", 0}});
    CHECK(start.applied());
    if (start.applied()) {
      const Json s = start.arguments["made"];
      CHECK(scalar_of(session, s["steps"].get<std::string>()) == 0 && s["pial"] != m["pial"]);
      const auto begun = values_of<double>(*std::dynamic_pointer_cast<cl::Manifold>(session.object(s["pial"].get<std::string>()))->array("positions"));
      for (const auto v : pushed) CHECK(radius_at(begun, v) > radius_at(kept, v));
    }
  }

  // a noisy pair crossing itself and each other: nothing crosses after; the options, with their defaults, are in the derivation
  {
    std::mt19937 gen(5);
    Sphere noisy_white = white_sphere, noisy_pial = pial_sphere;
    std::normal_distribution<double> noise(0.0, 1.2);
    for (double& x : noisy_white.positions) x += noise(gen);
    for (double& x : noisy_pial.positions) x += noise(gen);
    const auto nw = surface_of(noisy_white, "noisy white"), np = surface_of(noisy_pial, "noisy pial");
    session.put_made(nw);
    session.put_made(np);
    const Operation bare = session.run("repair_white_pial", {{"white", nw->id()}, {"pial", np->id()}, {"gap", 0.1}, {"smoothing_times", Json::array()}});
    const Operation smooth = session.run("repair_white_pial", {{"white", nw->id()}, {"pial", np->id()}, {"gap", 0.1}});
    CHECK(bare.applied() && smooth.applied() && bare.arguments["made"]["white"] != smooth.arguments["made"]["white"]);   // other options, other ids
    if (bare.applied() && smooth.applied()) {
      const Json m = smooth.arguments["made"];
      CHECK(scalar_of(session, m["white_pial_crossing_before"].get<std::string>()) > 400 && scalar_of(session, m["white_crossing_before"].get<std::string>()) > 0);
      for (const char* count : {"white_pial_crossing_after", "white_crossing_after", "pial_crossing_after"}) {
        const double left = scalar_of(session, m[count].get<std::string>());
        if (left != 0) std::printf("  the noisy pair's %s is %g\n", count, left);
        CHECK(left == 0);
      }
      // a vertex a tenth of an edge off the other surface, not moving, may be counted on the wrong side by the closest-feature side test where the noisy white's creases
      // fold back on themselves without crossing anything (its side flips between steps of 1e-6 in the white): no face crosses, and the flow starts with every white vertex
      // inside the pial and never crosses, so at most one such vertex is allowed each way (with the band at the gap, #455, the pairs regrown at the gap keep it and one
      // white vertex on such a crease is counted outside)
      CHECK(scalar_of(session, m["pial_inside_after"].get<std::string>()) <= 1 && scalar_of(session, m["white_outside_after"].get<std::string>()) <= 1);
      CHECK(scalar_of(session, m["steps"].get<std::string>()) >= 1 && scalar_of(session, m["mean_moved"].get<std::string>()) > 0);
      const Operation again = session.run("repair_white_pial", {{"white", nw->id()}, {"pial", np->id()}, {"gap", 0.1}, {"smoothing_times", Json::array({1, 2, 4, 8, 16, 32, 64})}, {"smoothing_rings", 2},
                                                                 {"share", 0.9}, {"least", 0.0}, {"band", 1e-6}, {"resolution", 0.0}, {"step_share", 0.5}, {"tolerance", 1e-3}, {"move_tolerance", 1e-3}, {"max_steps", 500}, {"stall_steps", 0}, {"gap_within_surface", true}});
      CHECK(again.applied() && again.arguments["made"] == m);   // the defaults stated are the defaults: the same ids
    }
  }

  // refusals, with their reasons
  const auto refusal = [&](Json args, const std::string& words) {
    const Operation r = session.run("repair_white_pial", args);
    const bool found = !r.applied() && r.result.find(words) != std::string::npos;
    if (!found) std::printf("  wanted a refusal with \"%s\", got: %s\n", words.c_str(), r.result.c_str());
    return found;
  };
  const auto coarse = surface_of(sphere(2, 10), "coarse white");
  session.put_made(coarse);
  CHECK(refusal({{"white", coarse->id()}, {"pial", pial->id()}, {"gap", 0.1}}, "not of one topology"));
  CHECK(refusal({{"white", white->id()}, {"pial", pial->id()}}, "`gap` is a number to state"));
  CHECK(refusal({{"white", white->id()}, {"pial", pial->id()}, {"gap", 0.0}}, "above 0"));
  CHECK(refusal({{"white", white->id()}, {"pial", pial->id()}, {"gap", 0.1}, {"max_steps", -1}}, "0 or more"));
  CHECK(refusal({{"white", white->id()}, {"pial", pial->id()}, {"gap", 0.1}, {"stall_steps", -1}}, "0 or more"));
  CHECK(refusal({{"white", white->id()}, {"pial", pial->id()}, {"gap", 0.1}, {"gap_within_surface", 1}}, "true (the gap kept within each surface too) or false"));
  CHECK(refusal({{"white", white->id()}, {"pial", pial->id()}, {"gap", 0.1}, {"share", 1.0}}, "between 0 and 1"));
  CHECK(refusal({{"white", white->id()}, {"pial", pial->id()}, {"gap", 0.1}, {"step_share", 0.0}}, "above 0"));
  CHECK(refusal({{"white", white->id()}, {"pial", pial->id()}, {"gap", 0.1}, {"least", -1.0}}, "0 or more"));
  CHECK(refusal({{"white", white->id()}, {"pial", pial->id()}, {"gap", "wide"}}, "finite number"));
  CHECK(refusal({{"white", white->id()}, {"pial", pial->id()}, {"gap", 0.1}, {"smoothing_times", Json::array({2.0, 1.0})}}, "above 0 and increasing"));
  CHECK(refusal({{"white", white->id()}, {"pial", pial->id()}, {"gap", 0.1}, {"smoothing_times", 4.0}}, "list of times"));
  CHECK(refusal({{"white", white->id()}, {"pial", pial->id()}, {"gap", 0.1}, {"smoothing_rings", -1}}, "0 or more"));
  const auto line = cl::Manifold::line(4, 1.0, "mm", 0, "a line", "x");
  session.put_made(line);
  CHECK(refusal({{"white", line->id()}, {"pial", pial->id()}, {"gap", 0.1}}, "surface manifold"));

  if (failures == 0) std::printf("PASS test_make_repair_white_pial\n");
  return failures == 0 ? 0 : 1;
}
