// THE ANALYTIC SURFACES (L-M26, session/src/makes.h `analytic_surface`): a surface manifold made from parameters on the CPU, by the session's operation.
//   sphere  10 * 4^k + 2 vertices, 20 * 4^k triangles, Euler characteristic 2, every vertex at the radius, triangles facing outward
//   plane   nx * ny vertices, 2 (nx - 1)(ny - 1) triangles, Euler characteristic 1, flat at z = 0, centred, the widths given, triangles facing +z
//   the same parameters make the same id (in this copy, in another, however a whole number is written); other parameters another; bad ones are refused
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <utility>

#include "nxr/io/classes/classes.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
using namespace nxr::session;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {
template <class T>
std::vector<T> values_of(const cl::ArraySource& s) {
  const auto b = s.read();
  std::vector<T> v(b.size() / sizeof(T));
  std::memcpy(v.data(), b.data(), b.size());
  return v;
}
struct Counted {
  std::int64_t vertices = 0, edges = 0, faces = 0;
  std::int64_t euler() const { return vertices - edges + faces; }
};
// the counts read from the faces themselves, edges once each
Counted counted(const std::vector<double>& p, const std::vector<std::int32_t>& f) {
  std::set<std::pair<std::int32_t, std::int32_t>> edges;
  for (std::size_t t = 0; t < f.size(); t += 3)
    for (int k = 0; k < 3; ++k) edges.insert({std::min(f[t + k], f[t + (k + 1) % 3]), std::max(f[t + k], f[t + (k + 1) % 3])});
  return {static_cast<std::int64_t>(p.size() / 3), static_cast<std::int64_t>(edges.size()), static_cast<std::int64_t>(f.size() / 3)};
}
std::shared_ptr<cl::Manifold> surface_of(Session& s, const Operation& op) {
  return std::dynamic_pointer_cast<cl::Manifold>(s.object(op.arguments["made"]["surface"].get<std::string>()));
}
}  // namespace

int main() {
  Session s;
  // ── a sphere: the counts, the Euler characteristic 2, the radius, outward triangles ──
  for (int k = 0; k <= 3; ++k) {
    const double radius = 1.0 + 0.5 * k;
    const Operation op = s.run("analytic_surface", {{"shape", "sphere"}, {"subdivisions", k}, {"radius", radius}});
    CHECK(op.applied());
    if (!op.applied()) { std::printf("  %s\n", op.result.c_str()); continue; }
    const auto m = surface_of(s, op);
    CHECK(m && m->kind() == std::optional<std::string>("surface"));
    if (!m) continue;
    const std::int64_t V = 10 * (std::int64_t{1} << (2 * k)) + 2;
    CHECK(m->property("n_vertices") == V && m->property("n_faces") == 20 * (std::int64_t{1} << (2 * k)));   // from the row's attributes
    const auto p = values_of<double>(*m->array("positions"));
    const auto f = values_of<std::int32_t>(*m->array("faces"));
    const Counted c = counted(p, f);
    CHECK(c.vertices == V && c.faces == 20 * (std::int64_t{1} << (2 * k)) && c.euler() == 2);
    double worst = 0, inward = 0;
    for (std::size_t v = 0; v < p.size(); v += 3) worst = std::max(worst, std::abs(std::sqrt(p[v] * p[v] + p[v + 1] * p[v + 1] + p[v + 2] * p[v + 2]) - radius));
    for (std::size_t t = 0; t < f.size(); t += 3) {   // the triangle's normal against its centre: outward when positive
      const double* a = &p[3 * f[t]];
      const double* b = &p[3 * f[t + 1]];
      const double* d = &p[3 * f[t + 2]];
      const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, w[3] = {d[0] - a[0], d[1] - a[1], d[2] - a[2]};
      const double n[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
      if (n[0] * (a[0] + b[0] + d[0]) + n[1] * (a[1] + b[1] + d[1]) + n[2] * (a[2] + b[2] + d[2]) <= 0) inward += 1;
    }
    CHECK(worst < 1e-12 * radius && inward == 0);
  }

  // ── a plane: the counts, the Euler characteristic 1 (a disc), flat, centred, the widths, +z ──
  {
    const Operation op = s.run("analytic_surface", {{"shape", "plane"}, {"vertices_x", 5}, {"vertices_y", 4}, {"width_x", 2.0}, {"width_y", 3.0}, {"name", "sheet"}});
    CHECK(op.applied());
    const auto m = surface_of(s, op);
    CHECK(m && m->name() == "sheet" && m->property("n_vertices") == 20 && m->property("n_faces") == 2 * 4 * 3);
    if (m) {
      const auto p = values_of<double>(*m->array("positions"));
      const auto f = values_of<std::int32_t>(*m->array("faces"));
      const Counted c = counted(p, f);
      CHECK(c.vertices == 20 && c.faces == 24 && c.euler() == 1);
      double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
      for (std::size_t v = 0; v < p.size(); v += 3)
        for (int k = 0; k < 3; ++k) { lo[k] = std::min(lo[k], p[v + k]); hi[k] = std::max(hi[k], p[v + k]); }
      CHECK(lo[0] == -1.0 && hi[0] == 1.0 && lo[1] == -1.5 && hi[1] == 1.5 && lo[2] == 0 && hi[2] == 0);
      int down = 0;
      for (std::size_t t = 0; t < f.size(); t += 3) {
        const double* a = &p[3 * f[t]];
        const double* b = &p[3 * f[t + 1]];
        const double* d = &p[3 * f[t + 2]];
        if ((b[0] - a[0]) * (d[1] - a[1]) - (b[1] - a[1]) * (d[0] - a[0]) <= 0) ++down;
      }
      CHECK(down == 0);
    }
  }

  // ── the same parameters, the same id: in this copy (held, nothing made again), in another copy, written as 1 or 1.0; other parameters, another id ──
  {
    const Operation first = s.run("analytic_surface", {{"shape", "sphere"}, {"subdivisions", 2}, {"radius", 1}});
    const Operation again = s.run("analytic_surface", {{"shape", "sphere"}, {"subdivisions", 2}, {"radius", 1.0}});
    Session other("another-copy");
    const Operation elsewhere = other.run("analytic_surface", {{"shape", "sphere"}, {"subdivisions", 2}});   // the radius defaults to 1
    const Operation larger = s.run("analytic_surface", {{"shape", "sphere"}, {"subdivisions", 3}});
    CHECK(first.applied() && again.applied() && elsewhere.applied() && larger.applied());
    const std::string id = first.arguments["made"]["surface"].get<std::string>();
    CHECK(again.arguments["made"]["surface"] == id && elsewhere.arguments["made"]["surface"] == id && larger.arguments["made"]["surface"] != id);
    CHECK(s.object(id) == surface_of(s, again) && surface_of(other, elsewhere)->id() == id);
  }

  // ── what is not a surface is refused, with the reason ──
  auto refused = [&](const Json& arguments, const std::string& part) {
    Operation op = s.run("analytic_surface", arguments);
    const bool ok = op.result.rfind("refused", 0) == 0 && op.result.find(part) != std::string::npos;
    if (!ok) std::printf("  result: %s\n", op.result.c_str());
    return ok;
  };
  CHECK(refused({{"shape", "torus"}}, "sphere or plane"));
  CHECK(refused({{"shape", "sphere"}, {"subdivisions", -1}}, "subdivisions"));
  CHECK(refused({{"shape", "sphere"}, {"subdivisions", 12}}, "subdivisions"));
  CHECK(refused({{"shape", "sphere"}, {"subdivisions", 1.5}}, "whole number"));
  CHECK(refused({{"shape", "sphere"}, {"subdivisions", 1}, {"radius", -2.0}}, "radius"));
  CHECK(refused({{"shape", "plane"}, {"vertices_x", 1}, {"vertices_y", 4}, {"width_x", 1.0}, {"width_y", 1.0}}, "two vertices"));
  CHECK(refused({{"shape", "plane"}, {"vertices_x", 3}, {"vertices_y", 4}, {"width_x", 0.0}, {"width_y", 1.0}}, "widths"));
  CHECK(refused({{"shape", "plane"}, {"vertices_x", 3}, {"vertices_y", 4}, {"width_x", 1.0}}, "width_y"));

  std::printf(failures ? "FAILED: %d\n" : "analytic surfaces: all passed\n", failures);
  return failures ? 1 : 0;
}
