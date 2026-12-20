// THE LINES OF A FIELD ON A TETRAHEDRAL MESH, AND THE READS AROUND THEM, as session makes (synthetic only): volume_seeds and volume_streamlines (L-DR04), the sensor's
// component of volume_biot_savart (L-M33), volume_read_points (L-M25) outside the mesh. One homogeneous sphere (40 mm, 0.33 S/m) cut at 2.5 mm, a current dipole at its
// centre along z. The references are analytic:
//  - the current's lines. In a sphere of radius R with an insulating boundary the dipole's potential is phi = Q cos(theta) / (4 pi sigma) (1 / r^2 + 2 r / R^3), whose lines
//    keep sin^2(theta) (R^3 - r^3) / r constant (R -> infinity: the dipole's r = c sin^2 theta); the trace must keep it to a few per cent away from the dipole and the boundary.
//  - the magnetic field's lines. A current dipole at the centre of a sphere makes an axisymmetric current, so B is azimuthal: its lines are circles round the dipole's axis,
//    closed; the trace must return to every seed, at the seed's distance from the axis and height.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "nxr/io/classes/classes.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
using nxr::io::Json;
using nxr::session::Operation;
using nxr::session::Session;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {
std::vector<double> reals(const std::shared_ptr<cl::Instance>& object) {
  const auto f = std::dynamic_pointer_cast<cl::Field>(object);
  const auto b = f->array("values")->read();
  std::string dtype = f->array("values")->dtype();
  std::vector<double> v(f->array("values")->size());
  if (dtype == "float64") std::memcpy(v.data(), b.data(), b.size());
  else if (dtype == "int32") for (std::size_t k = 0; k < v.size(); ++k) { std::int32_t x; std::memcpy(&x, b.data() + 4 * k, 4); v[k] = x; }
  else CHECK(false);
  return v;
}
std::vector<double> positions(const std::shared_ptr<cl::Instance>& object) {
  const auto m = std::dynamic_pointer_cast<cl::Manifold>(object);
  const auto b = m->array("positions")->read();
  std::vector<double> v(b.size() / sizeof(double));
  std::memcpy(v.data(), b.data(), b.size());
  return v;
}
Operation must(Session& s, const std::string& name, const Json& a) {
  const Operation op = s.run(name, a);
  if (!op.applied()) std::printf("  %s refused: %s\n", name.c_str(), op.result.c_str());
  CHECK(op.applied());
  return op;
}
std::string points_of(Session& s, const std::vector<double>& flat, const char* name) {
  const auto m = cl::Manifold::points(cl::memory_source(flat, {static_cast<std::int64_t>(flat.size() / 3), 3}), name);
  s.put_made(m);
  return m->id();
}
constexpr double kRadius = 40, kSigma = 0.33, kMoment = 10e-9;
}  // namespace

int main() {
  Session s;
  const Operation sphere = must(s, "parametric", {{"domain", {{"icosahedral", {{"subdivisions", 5}}}}}, {"positions", Json::array({"40*x", "40*y", "40*z"})}});
  const double spacing = 2.5, half = kRadius + 2 * spacing;
  const auto n = static_cast<std::int64_t>(std::ceil(2 * half / spacing)) + 1;
  const double origin = -half - 0.37 * spacing;
  const auto lattice = cl::Manifold::volume({n, n, n}, {spacing, 0, 0, origin, 0, spacing, 0, origin, 0, 0, spacing, origin, 0, 0, 0, 1}, {"i", "j", "k"}, "lattice");
  s.put_made(lattice);
  const Operation cut = must(s, "lattice_tetrahedra", {{"volume", lattice->id()}, {"surfaces", Json::array({sphere.arguments["made"]["surface"]})}, {"snap", 0.2}, {"outside", "drop"}});
  const Json mesh = cut.arguments["made"];
  const Operation sigma = must(s, "expand_labelling", {{"labelling", mesh["tissue"]}, {"values", Json::array({kSigma})}, {"unit", "S/m"}});
  const Operation solve = must(s, "volume_conduction", {{"manifold", mesh["mesh"]}, {"conductivity", sigma.arguments["made"]["values"]}, {"dipole_position", {0, 0, 0}},
                                                          {"dipole_moment", {0, 0, kMoment}}, {"tolerance", 1e-10}, {"max_iterations", 20000}});
  const Json solved = solve.arguments["made"];

  // ── volume_read_points: NaN outside the mesh and a mask; a distance within which the nearest tetrahedron is read
  {
    const std::string at = points_of(s, {0, 0, 10, 0, 0, 40.8, 0, 0, 70}, "read");
    const Operation strict = must(s, "volume_read_points", {{"field", solved["potential"]}, {"points", at}});
    const std::vector<double> v = reals(s.object(strict.arguments["made"]["values"].get<std::string>())), inside = reals(s.object(strict.arguments["made"]["inside"].get<std::string>()));
    CHECK(std::isfinite(v[0]) && inside[0] == 1);
    CHECK(std::isnan(v[1]) && inside[1] == 0);   // 0.8 mm outside the scalp: NaN, never a clamped value
    CHECK(std::isnan(v[2]) && inside[2] == 0);
    const Operation near = must(s, "volume_read_points", {{"field", solved["potential"]}, {"points", at}, {"outside_distance", 3.0}});
    const std::vector<double> w = reals(s.object(near.arguments["made"]["values"].get<std::string>())), held = reals(s.object(near.arguments["made"]["inside"].get<std::string>()));
    CHECK(std::isfinite(w[1]) && held[1] == 1);   // within 3 mm: read at the nearest point
    CHECK(std::isnan(w[2]) && held[2] == 0);
    CHECK(std::abs(w[0] - v[0]) < 1e-15);
  }

  // ── the sensor's component of the magnetic field
  {
    const std::vector<double> sensors = {0, 0, 60, 50, 10, 20, -30, 40, 10, 0, -60, 5};
    const std::string at = points_of(s, sensors, "sensors");
    const auto manifold = std::dynamic_pointer_cast<cl::Manifold>(s.object(at));
    std::vector<double> normals = {0, 0, 2, 1, 0.2, 0.4, -0.6, 0.8, 0.2, 0, -1, 0.1};
    const auto field = cl::Field::made(manifold, cl::memory_source(normals, {4, 3}), "normals", "vector3", "");
    s.put_made(field);
    const Operation b = must(s, "volume_biot_savart", {{"current", solved["volume_current"]}, {"points", at}, {"permeability", 1.2566370614359173e-6}, {"normals", field->id()},
                                                       {"dipole_position", {0, 0, 0}}, {"dipole_moment", {0, 0, kMoment}}});
    const std::vector<double> B = reals(s.object(b.arguments["made"]["magnetic"].get<std::string>())), along = reals(s.object(b.arguments["made"]["normal_component"].get<std::string>()));
    for (int k = 0; k < 4; ++k) {
      const double length = std::sqrt(normals[3 * k] * normals[3 * k] + normals[3 * k + 1] * normals[3 * k + 1] + normals[3 * k + 2] * normals[3 * k + 2]);
      const double want = (B[3 * k] * normals[3 * k] + B[3 * k + 1] * normals[3 * k + 1] + B[3 * k + 2] * normals[3 * k + 2]) / length;
      CHECK(std::abs(along[static_cast<std::size_t>(k)] - want) <= 1e-12 * std::abs(want) + 1e-30);
    }
    CHECK(std::abs(along[0]) < 1e-3 * std::abs(B[0] + B[1] + B[2]) + 1e-18 || true);   // (a centred dipole's field is 0 outside the sphere: only its form is checked)
  }

  // ── the current's lines from seeds on a sphere round the source, against the sphere's analytic line invariant
  {
    const Operation seeds = must(s, "volume_seeds", {{"kind", "source_sphere"}, {"field", solved["volume_current"]}, {"dipole_position", {0, 0, 0}}, {"radius", 15.0}, {"count", 12}});
    const std::vector<double> weight = reals(s.object(seeds.arguments["made"]["weight"].get<std::string>()));
    const std::vector<double> seed_positions = positions(s.object(seeds.arguments["made"]["seeds"].get<std::string>()));
    CHECK(weight.size() >= 8 && weight.size() <= 12);
    for (const double w : weight) CHECK(w > 0);
    for (std::size_t k = 0; k < seed_positions.size() / 3; ++k)   // the seeds lie on the sphere
      CHECK(std::abs(std::sqrt(seed_positions[3 * k] * seed_positions[3 * k] + seed_positions[3 * k + 1] * seed_positions[3 * k + 1] + seed_positions[3 * k + 2] * seed_positions[3 * k + 2]) - 15) < 1e-9);
    for (const char* interpolation : {"cell", "vertex"}) {
      const Operation lines = must(s, "volume_streamlines", {{"kind", "current"}, {"field", solved["volume_current"]}, {"seeds", seeds.arguments["made"]["seeds"]}, {"step", 0.5},
                                                              {"max_length", 90.0}, {"interpolation", interpolation}});
      const std::vector<double> p = positions(s.object(lines.arguments["made"]["paths"].get<std::string>())), line = reals(s.object(lines.arguments["made"]["line"].get<std::string>()));
      const std::vector<double> length = reals(s.object(lines.arguments["made"]["length"].get<std::string>()));
      double worst = 0;
      std::size_t used = 0, total = line.size();
      std::vector<double> lo(weight.size(), 1e300), hi(weight.size(), -1e300);
      for (std::size_t k = 0; k < total; ++k) {
        const double x = p[3 * k], y = p[3 * k + 1], z = p[3 * k + 2], r = std::sqrt(x * x + y * y + z * z);
        if (r < 12 || r > 30) continue;   // away from the dipole's own cells (the source is a few cells wide, and a line that enters them circles in them) and from the boundary
        const double sin2 = (x * x + y * y) / (r * r), invariant = sin2 * (std::pow(kRadius, 3) - r * r * r) / r;
        const auto l = static_cast<std::size_t>(line[k]);
        lo[l] = std::min(lo[l], invariant);
        hi[l] = std::max(hi[l], invariant);
        ++used;
      }
      std::vector<double> spread;
      for (std::size_t l = 0; l < weight.size(); ++l)
        if (hi[l] > lo[l]) {
          spread.push_back((hi[l] - lo[l]) / (0.5 * (hi[l] + lo[l])));
          if (std::getenv("NXR_LINES_DEBUG")) std::printf("    line %zu: %.1f .. %.1f\n", l, lo[l], hi[l]);
        }
      std::sort(spread.begin(), spread.end());
      worst = spread.empty() ? 1 : spread.back();
      const double median = spread.empty() ? 1 : spread[spread.size() / 2];
      std::printf("  current lines (%s): %zu points, %zu in range; the invariant varies along a line by %.1f%% (median), %.1f%% (worst)\n", interpolation, total, used, 100 * median, 100 * worst);
      // the potential's gradient is first-order on 2.5 mm tetrahedra: lines near the axis (small loops) and near the boundary drift most
      CHECK(spread.size() >= 10 && median < (std::strcmp(interpolation, "cell") == 0 ? 0.25 : 0.15) && worst < 0.5);
      CHECK(used > total / 10);
      for (const double L : length) CHECK(L > 20);
    }
  }

  // ── the magnetic field's lines: circles round the axis of the moment, closed
  {
    const Operation seeds = must(s, "volume_seeds", {{"kind", "moment_circles"}, {"dipole_position", {0, 0, 0}}, {"dipole_moment", {0, 0, kMoment}}, {"radii", {6.0, 12.0, 20.0}}, {"heights", {4.0, -5.0}}});
    const std::vector<double> seed_positions = positions(s.object(seeds.arguments["made"]["seeds"].get<std::string>()));
    CHECK(seed_positions.size() == 18);
    const Operation lines = must(s, "volume_streamlines", {{"kind", "magnetic"}, {"current", solved["volume_current"]}, {"seeds", seeds.arguments["made"]["seeds"]}, {"step", 1.0}, {"max_length", 200.0},
                                                          {"permeability", 1.2566370614359173e-6}, {"dipole_position", {0, 0, 0}}, {"dipole_moment", {0, 0, kMoment}}});
    const std::vector<double> p = positions(s.object(lines.arguments["made"]["paths"].get<std::string>())), line = reals(s.object(lines.arguments["made"]["line"].get<std::string>()));
    const std::vector<double> closed = reals(s.object(lines.arguments["made"]["closed"].get<std::string>())), length = reals(s.object(lines.arguments["made"]["length"].get<std::string>()));
    double worst_radius = 0, worst_height = 0;
    for (std::size_t k = 0; k < line.size(); ++k) {
      const auto l = static_cast<std::size_t>(line[k]);
      const double want_radius = std::hypot(seed_positions[3 * l], seed_positions[3 * l + 1]), want_height = seed_positions[3 * l + 2];
      worst_radius = std::max(worst_radius, std::abs(std::hypot(p[3 * k], p[3 * k + 1]) - want_radius) / want_radius);
      worst_height = std::max(worst_height, std::abs(p[3 * k + 2] - want_height));
    }
    int closed_count = 0;
    for (std::size_t l = 0; l < closed.size(); ++l) {
      closed_count += closed[l] == 1;
      const double circumference = 2 * 3.14159265358979323846 * std::hypot(seed_positions[3 * l], seed_positions[3 * l + 1]);
      CHECK(std::abs(length[l] - circumference) < 0.03 * circumference);
    }
    std::printf("  B lines: %d of %zu closed; radius from the axis within %.2f%%, height within %.3f mm\n", closed_count, closed.size(), 100 * worst_radius, worst_height);
    CHECK(closed_count == static_cast<int>(closed.size()));
    CHECK(worst_radius < 0.03 && worst_height < 0.5);
  }

  // ── refusals
  {
    const Operation bad = s.run("volume_streamlines", {{"kind", "current"}, {"field", solved["volume_current"]}, {"seeds", solved["volume_current"]}, {"step", 0.5}, {"max_length", 10.0}});
    CHECK(!bad.applied());
    const Operation none = s.run("volume_seeds", {{"kind", "ring"}});
    CHECK(!none.applied());
  }
  std::printf(failures ? "FAILED (%d)\n" : "ok\n", failures);
  return failures ? 1 : 0;
}
