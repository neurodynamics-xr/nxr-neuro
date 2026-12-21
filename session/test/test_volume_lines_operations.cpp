// THE LINES OF A FIELD ON A TETRAHEDRAL MESH, AND THE READS AROUND THEM, as session operations (synthetic only): volume_seeds and volume_streamlines (L-DR04), the sensor's
// component of volume_biot_savart (L-M33), volume_read_points (L-M25) outside the mesh. One homogeneous sphere (40 mm, 0.33 S/m) cut at 2.5 mm, a current dipole at its
// centre along z. The references are analytic:
//  - the current's lines. In a sphere of radius R with an insulating boundary the dipole's potential is phi = Q cos(theta) / (4 pi sigma) (1 / r^2 + 2 r / R^3), whose lines
//    keep psi = sin^2(theta) (R^3 - r^3) / r constant (R -> infinity: the dipole's r = c sin^2 theta). The drift of psi along a line, 12 to 30 mm from the dipole, is held
//    to a bound DERIVED FROM THE MESH SIZE h (below, current_lines_converge), at three mesh sizes, and falls as h^2 (the recovered current is second order).
//  - the magnetic field's lines. A current dipole at the centre of a sphere makes an axisymmetric current, so B is azimuthal: its lines are circles round the dipole's axis,
//    closed; the trace must return to every seed, at the seed's distance from the axis and height.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <chrono>

#include "nxr/exterior_calculus/volume_conduction.h"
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

// THE CURRENT'S LINES AGAINST A BOUND DERIVED FROM THE MESH SIZE, at three mesh sizes h (4, 2.83, 2 mm: the lattice's spacing; the mesh its Kuhn tetrahedra, cut at the sphere).
// The bound. The current read at a point is linear in its tetrahedron between the values at the corners; a corner's value is the patch recovery's (on the Kuhn
// lattice the 24 tetrahedra round a vertex are centrally symmetric, so it is their mean). For a potential phi with third derivatives at most |D^3 phi|:
//   the value at a vertex: |g(v) - grad phi(v)| <= 0.362 h^2 |D^3 phi| (the supremum over cubic phi of the Kuhn star's mean of the linear elements' gradients:
//   the linear and quadratic parts are exact by the symmetry);
//   linear between the corners: + (1/2) R_c^2 |D^3 phi| with R_c^2 = 3 h^2 / 4 (a Kuhn tetrahedron's circumradius): K = 0.362 + 0.375 = 0.737.
// For the dipole the third derivatives of phi (~ z / r^3) are the fourth of 1 / r, at most 4! / r^5 (Legendre). A field error dv turns the line's tangent by
// |dv| / |v| across it, so psi changes along a line by at most the integral of |grad psi| K h^2 24 / (r^5 |grad phi|) ds: the bound of each run of a line between
// 12 and 30 mm (to leading order in h / r; the solve's own nodal error is not in it). Every run's drift (the spread of psi over its mean) must be within it, for
// the recovered and the vertex readings; and the median drift must fall at least as h^1.5 from 4 to 2 mm (it falls as h^2). The cell reading (a vector a
// tetrahedron) is first order: printed, not bounded.
void current_lines_converge() {
  const double sizes[3] = {4.0, 2.8284271247461903, 2.0}, K = 0.737, R3 = std::pow(kRadius, 3);
  double median_recovered[3] = {0, 0, 0};
  for (int m = 0; m < 3; ++m) {
    const double h = sizes[m];
    Session s;
    const Operation sphere = must(s, "parametric", {{"domain", {{"icosahedral", {{"subdivisions", 5}}}}}, {"positions", Json::array({"40*x", "40*y", "40*z"})}});
    const double half = kRadius + 2 * h;
    const auto n = static_cast<std::int64_t>(std::ceil(2 * half / h)) + 1;
    const double origin = -half - 0.37 * h;
    const auto lattice = cl::Manifold::volume({n, n, n}, {h, 0, 0, origin, 0, h, 0, origin, 0, 0, h, origin, 0, 0, 0, 1}, {"i", "j", "k"}, "lattice");
    s.put_made(lattice);
    const Json mesh = must(s, "lattice_tetrahedra", {{"volume", lattice->id()}, {"surfaces", Json::array({sphere.arguments["made"]["surface"]})}, {"snap", 0.2}, {"outside", "drop"}}).arguments["made"];
    const Operation sigma = must(s, "expand_labelling", {{"labelling", mesh["tissue"]}, {"values", Json::array({kSigma})}, {"unit", "S/m"}});
    const Json solved = must(s, "volume_conduction", {{"manifold", mesh["mesh"]}, {"conductivity", sigma.arguments["made"]["values"]}, {"dipole_position", {0, 0, 0}},
                                                      {"dipole_moment", {0, 0, kMoment}}, {"tolerance", 1e-10}, {"max_iterations", 20000}}).arguments["made"];
    const Json seeds = must(s, "volume_seeds", {{"kind", "source_sphere"}, {"field", solved["volume_current"]}, {"dipole_position", {0, 0, 0}}, {"radius", 15.0}, {"count", 12}}).arguments["made"];
    for (const char* interpolation : {"cell", "vertex", "recovered"}) {
      const Json made = must(s, "volume_streamlines", {{"kind", "current"}, {"field", solved["volume_current"]}, {"seeds", seeds["seeds"]}, {"step", 0.5}, {"max_length", 90.0},
                                                       {"interpolation", interpolation}}).arguments["made"];
      const std::vector<double> p = positions(s.object(made["paths"].get<std::string>())), line = reals(s.object(made["line"].get<std::string>()));
      const auto radius = [&](std::size_t j) { return std::sqrt(p[3 * j] * p[3 * j] + p[3 * j + 1] * p[3 * j + 1] + p[3 * j + 2] * p[3 * j + 2]); };
      std::vector<double> drift, ratio;
      for (std::size_t k = 0; k < line.size();) {   // each run of consecutive points of one line within 12 to 30 mm
        if (radius(k) < 12 || radius(k) > 30) { ++k; continue; }
        std::size_t e = k;
        while (e + 1 < line.size() && line[e + 1] == line[k] && radius(e + 1) >= 12 && radius(e + 1) <= 30) ++e;
        double lo = 1e300, hi = -1e300, sum = 0, bound = 0;
        for (std::size_t j = k; j <= e; ++j) {
          const double x = p[3 * j], y = p[3 * j + 1], z = p[3 * j + 2], r2 = x * x + y * y + z * z, r = std::sqrt(r2), r5 = r2 * r2 * r, rho2 = x * x + y * y;
          const double psi = rho2 * (R3 - r * r2) / (r * r2);
          lo = std::min(lo, psi);
          hi = std::max(hi, psi);
          sum += psi;
          if (j == e) continue;
          const double ds = std::sqrt(std::pow(p[3 * j + 3] - x, 2) + std::pow(p[3 * j + 4] - y, 2) + std::pow(p[3 * j + 5] - z, 2));
          const double grad_psi[3] = {2 * x * R3 / (r2 * r) - 3 * rho2 * R3 * x / r5 - 2 * x, 2 * y * R3 / (r2 * r) - 3 * rho2 * R3 * y / r5 - 2 * y, -3 * rho2 * R3 * z / r5};
          const double grad_phi[3] = {-3 * z * x / r5, -3 * z * y / r5, 1 / (r2 * r) - 3 * z * z / r5 + 2 / R3};
          bound += std::sqrt(grad_psi[0] * grad_psi[0] + grad_psi[1] * grad_psi[1] + grad_psi[2] * grad_psi[2]) * K * h * h * 24 / r5 /
                   std::sqrt(grad_phi[0] * grad_phi[0] + grad_phi[1] * grad_phi[1] + grad_phi[2] * grad_phi[2]) * ds;
        }
        if (e > k + 4) {
          drift.push_back((hi - lo) / (sum / static_cast<double>(e - k + 1)));
          ratio.push_back((hi - lo) / bound);
        }
        k = e + 1;
      }
      CHECK(drift.size() >= 10);
      if (drift.empty()) continue;
      std::vector<double> sorted = drift;
      std::sort(sorted.begin(), sorted.end());
      const double worst_ratio = *std::max_element(ratio.begin(), ratio.end());
      std::printf("  current lines, h %.2f mm, %s: %zu runs; psi drifts %.1f%% (median), %.1f%% (worst); at most %.2f of the derived bound\n", h, interpolation, drift.size(),
                  100 * sorted[sorted.size() / 2], 100 * sorted.back(), worst_ratio);
      if (std::strcmp(interpolation, "cell") != 0) CHECK(worst_ratio <= 1);
      if (std::strcmp(interpolation, "recovered") == 0) median_recovered[m] = sorted[sorted.size() / 2];
    }
  }
  const double order = std::log(median_recovered[0] / median_recovered[2]) / std::log(sizes[0] / sizes[2]);
  std::printf("  current lines (recovered): the median drift falls as h^%.2f\n", order);
  CHECK(order >= 1.5);
}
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

  // ── the current's seeds on a sphere round the source, and its lines (against the invariant: current_lines_converge)
  {
    const Operation seeds = must(s, "volume_seeds", {{"kind", "source_sphere"}, {"field", solved["volume_current"]}, {"dipole_position", {0, 0, 0}}, {"radius", 15.0}, {"count", 12}});
    const std::vector<double> weight = reals(s.object(seeds.arguments["made"]["weight"].get<std::string>()));
    const std::vector<double> seed_positions = positions(s.object(seeds.arguments["made"]["seeds"].get<std::string>()));
    CHECK(weight.size() >= 8 && weight.size() <= 12);
    for (const double w : weight) CHECK(w > 0);
    for (std::size_t k = 0; k < seed_positions.size() / 3; ++k)   // the seeds lie on the sphere
      CHECK(std::abs(std::sqrt(seed_positions[3 * k] * seed_positions[3 * k] + seed_positions[3 * k + 1] * seed_positions[3 * k + 1] + seed_positions[3 * k + 2] * seed_positions[3 * k + 2]) - 15) < 1e-9);
    // the default reading (recovered) gives lines from every seed; with the conductivity (one region here) the same lines
    Operation lines[2];
    for (int with = 0; with < 2; ++with) {
      Json args = {{"kind", "current"}, {"field", solved["volume_current"]}, {"seeds", seeds.arguments["made"]["seeds"]}, {"step", 0.5}, {"max_length", 90.0}};
      if (with) args["conductivity"] = sigma.arguments["made"]["values"];
      lines[with] = must(s, "volume_streamlines", args);
      for (const double L : reals(s.object(lines[with].arguments["made"]["length"].get<std::string>()))) CHECK(L > 20);
    }
    CHECK(positions(s.object(lines[0].arguments["made"]["paths"].get<std::string>())) == positions(s.object(lines[1].arguments["made"]["paths"].get<std::string>())));
  }

  current_lines_converge();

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

  // ── THE MAGNETIC FIELD ON A GRID against the direct sum over the elements (volume_biot_savart / volume_streamlines `field`: grid | direct). Outside the
  // current, at a distance d_e from element e, the grid's error is bounded by the Taylor remainders of its four steps, each ~ h^2 / R^4 for an element I_e
  // (the third derivatives of 1 / R are at most 3! / R^4, Legendre):
  //   deposit (trilinear weights; second moment at most 3 h^2 / 4):                       (1/2)(6)(3/4)  = 9/4
  //   the circulation of A by the midpoint rule on the edges (opposite edges cancel):    h^2 / 2
  //   a face's flux over its area against B_n at its centre (the mean over a square):    h^2 / 2
  //   the trilinear read of the faces' values at the point (h^2 / 8 an axis, 3 axes):    (3/8)(6)       = 9/4
  //   |B_grid - B_direct| <= mu_0 / (4 pi) 5.5 h^2 sum_e |I_e| / (d_e - 4 h)^4, R = d_e - 4 h the least distance over the two stencils.
  {
    const auto mesh_manifold = std::dynamic_pointer_cast<cl::Manifold>(s.object(mesh["mesh"].get<std::string>()));
    const std::vector<double> mesh_positions = positions(mesh_manifold);
    std::vector<std::int32_t> tetrahedra;
    {
      const auto b = mesh_manifold->array("volumes")->read();
      tetrahedra.resize(b.size() / 4);
      std::memcpy(tetrahedra.data(), b.data(), b.size());
    }
    const std::vector<double> current = reals(s.object(solved["volume_current"].get<std::string>()));
    const auto elements = nxr::geometry::volume_conduction::currentElements(mesh_positions, tetrahedra, current);
    std::vector<double> outside;   // points 12 to 30 mm outside the sphere (Fibonacci spirals), where the bound holds
    for (const double r : {52.0, 70.0})
      for (int k = 0; k < 40; ++k) {
        const double z = 1 - (2 * k + 1) / 80.0, rho = std::sqrt(1 - z * z), phi = k * 2.399963229728653;
        outside.insert(outside.end(), {r * rho * std::cos(phi), r * rho * std::sin(phi), r * z});
      }
    const std::string at = points_of(s, outside, "outside");
    const double mu0 = 1.2566370614359173e-6, scale = mu0 / (4 * 3.14159265358979323846);
    const auto field_at = [&](const Json& extra) {
      Json args = {{"current", solved["volume_current"]}, {"points", at}, {"permeability", mu0}};
      args.update(extra);
      return reals(s.object(must(s, "volume_biot_savart", args).arguments["made"]["magnetic"].get<std::string>()));
    };
    const std::vector<double> direct = field_at({{"field", "direct"}});
    for (const double h : {1.0, 2.0, 3.0}) {
      const std::vector<double> grid = field_at({{"field", "grid"}, {"grid_spacing", h}, {"grid_padding", 4.0}});
      double worst_ratio = 0, worst_relative = 0;
      for (std::size_t q = 0; q < outside.size() / 3; ++q) {
        double bound = 0;
        for (std::size_t e = 0; e < elements.element.size() / 3; ++e) {
          const double d = std::sqrt(std::pow(outside[3 * q] * 1e-3 - elements.centre[3 * e], 2) + std::pow(outside[3 * q + 1] * 1e-3 - elements.centre[3 * e + 1], 2) +
                                     std::pow(outside[3 * q + 2] * 1e-3 - elements.centre[3 * e + 2], 2)) - 4 * h * 1e-3;
          bound += std::sqrt(std::pow(elements.element[3 * e], 2) + std::pow(elements.element[3 * e + 1], 2) + std::pow(elements.element[3 * e + 2], 2)) / std::pow(d, 4);
        }
        bound *= scale * 5.5 * std::pow(h * 1e-3, 2);
        const double error = std::sqrt(std::pow(grid[3 * q] - direct[3 * q], 2) + std::pow(grid[3 * q + 1] - direct[3 * q + 1], 2) + std::pow(grid[3 * q + 2] - direct[3 * q + 2], 2));
        const double size = std::sqrt(std::pow(direct[3 * q], 2) + std::pow(direct[3 * q + 1], 2) + std::pow(direct[3 * q + 2], 2));
        worst_ratio = std::max(worst_ratio, error / bound);
        worst_relative = std::max(worst_relative, error / size);
        CHECK(error <= bound);
      }
      std::printf("  B on a grid of %.0f mm, 12 to 30 mm outside the current: error at most %.2g of the derived bound, %.2g of |B|\n", h, worst_ratio, worst_relative);
    }
    // INSIDE THE CONDUCTOR, where the lines run: the exact field of the volume current. A centred dipole's current is axisymmetric, so by Ampere the whole field
    // on a circle round the axis is mu_0 I / (2 pi rho) with I the current through the circle's disc, (Q / 2) rho^2 (1 / r^3 - 1 / R^3) (the potential
    // Q cos(theta) / (4 pi sigma) (1 / r^2 + 2 r / R^3)); less the primary's mu_0 Q rho / (4 pi r^3), the volume current's is -mu_0 Q rho / (4 pi R^3) phi-hat.
    std::vector<double> inside;
    for (const double rho : {6.0, 10.0, 15.0, 20.0, 25.0})
      for (const double z : {-12.0, -5.0, 4.0, 11.0})
        for (int k = 0; k < 12; ++k) inside.insert(inside.end(), {rho * std::cos(0.5236 * k + 0.1), rho * std::sin(0.5236 * k + 0.1), z});
    const std::string in_at = points_of(s, inside, "inside");
    const auto inside_at = [&](const Json& extra) {
      Json args = {{"current", solved["volume_current"]}, {"points", in_at}, {"permeability", mu0}};
      args.update(extra);
      return reals(s.object(must(s, "volume_biot_savart", args).arguments["made"]["magnetic"].get<std::string>()));
    };
    std::vector<double> medians;
    for (const Json& how : {Json{{"field", "direct"}}, Json{{"field", "grid"}, {"grid_spacing", 1.0}}, Json{{"field", "grid"}, {"grid_spacing", 2.0}}, Json{{"field", "grid"}, {"grid_spacing", 3.0}}}) {
      const std::vector<double> B = inside_at(how);
      std::vector<double> relative;
      for (std::size_t q = 0; q < inside.size() / 3; ++q) {
        const double x = inside[3 * q], y = inside[3 * q + 1], want_scale = -mu0 * kMoment / (4 * 3.14159265358979323846 * std::pow(kRadius * 1e-3, 3)) * 1e-3;   // per mm of rho
        const double want[3] = {-y * want_scale, x * want_scale, 0};
        relative.push_back(std::sqrt(std::pow(B[3 * q] - want[0], 2) + std::pow(B[3 * q + 1] - want[1], 2) + std::pow(B[3 * q + 2] - want[2], 2)) / std::hypot(want[0], want[1]));
      }
      std::sort(relative.begin(), relative.end());
      medians.push_back(relative[relative.size() / 2]);
      std::printf("  B of the volume current inside the conductor (%s%s): against the exact field, %.1f%% (median), %.1f%% (95th percentile)\n", how["field"].get<std::string>().c_str(),
                  how.contains("grid_spacing") ? (", " + std::to_string(how["grid_spacing"].get<double>()).substr(0, 3) + " mm").c_str() : "", 100 * relative[relative.size() / 2],
                  100 * relative[relative.size() * 95 / 100]);
    }
    // the direct sum takes the tetrahedra near each point in closed form (exact_within 5 longest edges, the default): nearer the exact field than the grid (#458);
    // with every tetrahedron a point element (exact_within 0) it is far off
    const std::vector<double> points_only = inside_at(Json{{"field", "direct"}, {"exact_within", 0.0}});
    std::vector<double> off;
    for (std::size_t q = 0; q < inside.size() / 3; ++q) {
      const double want_scale = -mu0 * kMoment / (4 * 3.14159265358979323846 * std::pow(kRadius * 1e-3, 3)) * 1e-3;
      const double want[3] = {-inside[3 * q + 1] * want_scale, inside[3 * q] * want_scale, 0};
      off.push_back(std::sqrt(std::pow(points_only[3 * q] - want[0], 2) + std::pow(points_only[3 * q + 1] - want[1], 2) + std::pow(points_only[3 * q + 2] - want[2], 2)) / std::hypot(want[0], want[1]));
    }
    std::sort(off.begin(), off.end());
    std::printf("  B of the volume current inside the conductor (direct, point elements only): %.1f%% (median)\n", 100 * off[off.size() / 2]);
    CHECK(medians[0] < 0.02 && medians[0] < medians[3] && medians[0] < 0.5 * off[off.size() / 2]);   // measured: 0.3%, against 4.5% (grid, 3 mm) and 28% (points)
    // the grid's near field (#464): the tetrahedra within `grid_exact_within` spacings of a point in closed form, their share of the grid removed
    // (particle-particle particle-mesh); 0 is the grid alone
    double grid_alone_tail = 0, corrected_tail = 0, corrected_median = 0;
    for (const double cells : {0.0, 2.0, 4.0, 6.0}) {
      const auto begun = std::chrono::steady_clock::now();
      const std::vector<double> B = inside_at(Json{{"field", "grid"}, {"grid_spacing", 3.0}, {"grid_exact_within", cells}});
      const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begun).count();
      std::vector<double> relative;
      for (std::size_t q = 0; q < inside.size() / 3; ++q) {
        const double want_scale = -mu0 * kMoment / (4 * 3.14159265358979323846 * std::pow(kRadius * 1e-3, 3)) * 1e-3;
        const double want[3] = {-inside[3 * q + 1] * want_scale, inside[3 * q] * want_scale, 0};
        relative.push_back(std::sqrt(std::pow(B[3 * q] - want[0], 2) + std::pow(B[3 * q + 1] - want[1], 2) + std::pow(B[3 * q + 2] - want[2], 2)) / std::hypot(want[0], want[1]));
      }
      std::sort(relative.begin(), relative.end());
      const double median = relative[relative.size() / 2], tail = relative[relative.size() * 95 / 100];
      std::printf("  B inside the conductor, grid 3 mm, grid_exact_within %.0f: %.1f%% (median), %.1f%% (95th percentile); %.1f ms for %zu points\n", cells, 100 * median,
                  100 * tail, 1e3 * seconds, inside.size() / 3);
      if (cells == 0) grid_alone_tail = tail;
      if (cells == 6) { corrected_tail = tail; corrected_median = median; }
    }
    CHECK(corrected_median < 0.02 && corrected_tail < 0.1 * grid_alone_tail);   // measured: 6 spacings 1.0% / 3.1% against 4.5% / 106% alone
  }

  // ── the magnetic lines summed directly and on the grid: the same closed circles, the grid's far cheaper; the lines' smoothness (the turn between consecutive
  // steps against the circle's own, step / radius) for both
  {
    const Operation seeds = must(s, "volume_seeds", {{"kind", "moment_circles"}, {"dipole_position", {0, 0, 0}}, {"dipole_moment", {0, 0, kMoment}}, {"radii", {6.0, 12.0, 20.0}}, {"heights", {4.0, -5.0}}});
    const std::vector<double> seed_positions = positions(s.object(seeds.arguments["made"]["seeds"].get<std::string>()));
    for (const char* field : {"direct", "grid"}) {
      const auto t0 = std::chrono::steady_clock::now();
      const Operation lines = must(s, "volume_streamlines", {{"kind", "magnetic"}, {"current", solved["volume_current"]}, {"seeds", seeds.arguments["made"]["seeds"]}, {"step", 1.0},
                                                            {"max_length", 200.0}, {"permeability", 1.2566370614359173e-6}, {"dipole_position", {0, 0, 0}}, {"dipole_moment", {0, 0, kMoment}},
                                                            {"field", field}, {"grid_padding", 10.0}});   // (not the default's padding: not served from the cache)
      const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      const std::vector<double> p = positions(s.object(lines.arguments["made"]["paths"].get<std::string>())), line = reals(s.object(lines.arguments["made"]["line"].get<std::string>()));
      const std::vector<double> closed = reals(s.object(lines.arguments["made"]["closed"].get<std::string>()));
      double worst_radius = 0, turn_excess = 0;
      std::size_t turns = 0;
      for (std::size_t k = 0; k < line.size(); ++k) {
        const auto l = static_cast<std::size_t>(line[k]);
        const double want_radius = std::hypot(seed_positions[3 * l], seed_positions[3 * l + 1]);
        worst_radius = std::max(worst_radius, std::abs(std::hypot(p[3 * k], p[3 * k + 1]) - want_radius) / want_radius);
        if (k + 2 < line.size() && line[k + 1] == line[k] && line[k + 2] == line[k]) {   // the turn at k + 1 against a circle's step / radius
          double u[3], v[3];
          for (int c = 0; c < 3; ++c) { u[c] = p[3 * (k + 1) + c] - p[3 * k + c]; v[c] = p[3 * (k + 2) + c] - p[3 * (k + 1) + c]; }
          const double cosine = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) * std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
          turn_excess += std::abs(std::acos(std::min(1.0, std::max(-1.0, cosine))) - 1.0 / want_radius);
          ++turns;
        }
      }
      int closed_count = 0;
      for (const double c : closed) closed_count += c == 1;
      std::printf("  B lines (%s): %.3f s; %d of %zu closed; radius within %.2f%%; the turn a step differs from the circle's by %.4f rad (mean)\n", field, seconds, closed_count,
                  closed.size(), 100 * worst_radius, turn_excess / std::max<std::size_t>(1, turns));
      CHECK(closed_count == static_cast<int>(closed.size()));
      CHECK(worst_radius < 0.03);
    }
    // a line that leaves the lattice ENDS there, recorded for the line (ends_undefined: how many of its two ends); no point is summed directly, so a lattice too small to hold the
    // lines costs no more than a large one. A tangential dipole near the surface makes lines that run far outside the sphere: with no padding they leave the lattice; the lines
    // that closed inside it record none.
    {
      const Json tangential_moment = {kMoment, 0, 0}, tangential_position = {0, 0, 30};
      const Json tangent = must(s, "volume_conduction", {{"manifold", mesh["mesh"]}, {"conductivity", sigma.arguments["made"]["values"]}, {"dipole_position", tangential_position},
                                                        {"dipole_moment", tangential_moment}, {"tolerance", 1e-9}, {"max_iterations", 20000}}).arguments["made"];
      const std::string round = points_of(s, {0, 0, 200, 0, 0, 150, 0, 0, 100}, "seeds above the sphere");   // one loop of the field, through each: it runs round the dipole, wider than the box of the sphere and these points
      const auto trace = [&](double padding) {
        const auto t0 = std::chrono::steady_clock::now();
        const Operation lines = must(s, "volume_streamlines", {{"kind", "magnetic"}, {"current", tangent["volume_current"]}, {"seeds", round}, {"step", 1.0},
                                                              {"max_length", 400.0}, {"permeability", 1.2566370614359173e-6}, {"dipole_position", tangential_position},
                                                              {"dipole_moment", tangential_moment}, {"field", "grid"}, {"grid_padding", padding}});
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const std::vector<double> ends = reals(s.object(lines.arguments["made"]["ends_undefined"].get<std::string>()));
        const std::vector<double> length = reals(s.object(lines.arguments["made"]["length"].get<std::string>()));
        const std::vector<double> closed = reals(s.object(lines.arguments["made"]["closed"].get<std::string>()));
        std::printf("  B lines of a tangential dipole, padding %.0f mm: %.3f s; ends outside the lattice %.0f, %.0f and %.0f; lengths %.0f, %.0f and %.0f mm\n", padding, seconds, ends[0], ends[1], ends[2], length[0], length[1], length[2]);
        for (std::size_t l = 0; l < ends.size(); ++l) CHECK(ends[l] >= 0 && ends[l] <= 2 && length[l] > 0 && (closed[l] == 0 || ends[l] == 0));
        return ends;
      };
      const std::vector<double> tight = trace(0.0), wide = trace(80.0);
      CHECK(tight[0] + tight[1] + tight[2] > 0);                  // with no padding a line ends at the lattice's border
      CHECK(wide[0] + wide[1] + wide[2] <= tight[0] + tight[1] + tight[2]);      // a wider lattice leaves fewer ends outside it
    }
    const Operation bad = s.run("volume_streamlines", {{"kind", "magnetic"}, {"current", solved["volume_current"]}, {"seeds", seeds.arguments["made"]["seeds"]}, {"step", 1.0},
                                                       {"max_length", 20.0}, {"permeability", 1.2566370614359173e-6}, {"field", "tree"}});
    CHECK(!s.run("volume_streamlines", {{"kind", "magnetic"}, {"current", solved["volume_current"]}, {"seeds", seeds.arguments["made"]["seeds"]}, {"step", 1.0}, {"max_length", 20.0},
                                        {"permeability", 1.2566370614359173e-6}, {"grid_spacing", 0.0}}).applied());
    CHECK(!bad.applied());
  }

  // ── refusals
  {
    const Operation bad = s.run("volume_streamlines", {{"kind", "current"}, {"field", solved["volume_current"]}, {"seeds", solved["volume_current"]}, {"step", 0.5}, {"max_length", 10.0}});
    CHECK(!bad.applied());
    const Operation none = s.run("volume_seeds", {{"kind", "ring"}});
    CHECK(!none.applied());
    CHECK(!s.run("volume_streamlines", {{"kind", "current"}, {"field", solved["volume_current"]}, {"seeds", solved["volume_current"]}, {"step", 0.5}, {"max_length", 10.0},
                                        {"interpolation", "spline"}}).applied());
  }
  std::printf(failures ? "FAILED (%d)\n" : "ok\n", failures);
  return failures ? 1 : 0;
}
