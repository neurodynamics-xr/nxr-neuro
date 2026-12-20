// THE PARAMETRIC MANIFOLD (session/src/makes.h `parametric`; L-M26 triangulated lattice, L-M27 icosahedral subdivision): the cells of a domain with positions
// given by formulas of the domain's coordinates, evaluated once on the CPU, made by the session's operation. No shape has a row of its own: a sphere, a plane
// and a paraboloid are each one call.
//   sphere      the icosahedral domain, positions radius * x, radius * y, radius * z: 10 * 4^k + 2 vertices, 20 * 4^k triangles, Euler characteristic 2, every
//               vertex at the radius, triangles facing outward
//   plane       the triangulated lattice, positions u, v, 0: nu * nv vertices, 2 (nu - 1)(nv - 1) triangles, Euler characteristic 1, flat, the extent the
//               origin and spacing give, triangles facing +z
//   the same domain and formulas make the same id (in this copy, in another, however the formulas are spaced); others another; bad ones are refused
//   a 1-form is d0 of a formula on the vertices of a parametric surface, composed through the one way to compute; d1 of it is zero (d d = 0)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <utility>

#include "nxr/io/classes/classes.h"
#include "nxr/session/describe.h"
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
// a field's real values as doubles, float32 or float64
std::vector<double> reals_of(const cl::ArraySource& s) {
  if (s.dtype() == "float64") return values_of<double>(s);
  const auto f = values_of<float>(s);
  return std::vector<double>(f.begin(), f.end());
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
bool refused_periodic(Session& s, const Json& arguments, const std::string& part) {
  const Operation op = s.run("parametric", arguments);
  const bool ok = op.result.rfind("refused", 0) == 0 && op.result.find(part) != std::string::npos;
  if (!ok) std::printf("  wanted '%s', result: %s\n", part.c_str(), op.result.c_str());
  return ok;
}
Json sphere_arguments(int subdivisions, const std::string& radius) {
  return {{"domain", {{"icosahedral", {{"subdivisions", subdivisions}}}}}, {"positions", Json::array({radius + "*x", radius + "*y", radius + "*z"})}};
}
}  // namespace

int main() {
  Session s;
  // ── a sphere: the counts, the Euler characteristic 2, the radius, outward triangles ──
  for (int k = 0; k <= 3; ++k) {
    const double radius = 1.0 + 0.5 * k;
    const Operation op = s.run("parametric", sphere_arguments(k, std::to_string(radius)));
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
    CHECK(m->property("betti") == Json::array({1, 0, 1}) && m->property("euler_characteristic") == 2);   // its homology rows, found when it was made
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

  // ── a plane: the lattice with positions u, v, 0: the counts, the Euler characteristic 1 (a disc), flat, the extent, +z ──
  {
    const Operation op = s.run("parametric", {{"domain", {{"lattice", {{"vertices", {5, 4}}, {"origin", {-1.0, -1.5}}, {"spacing", {0.5, 1.0}}}}}}, {"positions", {"u", "v", "0"}},
                                              {"name", "sheet"}, {"coordinate_system", {{"name", "sheet frame"}, {"unit", "mm"}}}});
    CHECK(op.applied());
    if (!op.applied()) std::printf("  %s\n", op.result.c_str());
    const auto m = surface_of(s, op);
    CHECK(m && m->name() == "sheet" && m->property("n_vertices") == 20 && m->property("n_faces") == 2 * 4 * 3);
    if (m) {
      CHECK(m->property("coordinate_system")["name"] == "sheet frame");
      const auto p = values_of<double>(*m->array("positions"));
      const auto f = values_of<std::int32_t>(*m->array("faces"));
      const Counted c = counted(p, f);
      CHECK(c.vertices == 20 && c.faces == 24 && c.euler() == 1);
      CHECK(m->property("betti") == Json::array({1, 0, 0}) && m->property("euler_characteristic") == 1);   // a disc
      double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
      for (std::size_t v = 0; v < p.size(); v += 3)
        for (int k = 0; k < 3; ++k) { lo[k] = std::min(lo[k], p[v + k]); hi[k] = std::max(hi[k], p[v + k]); }
      CHECK(lo[0] == -1.0 && hi[0] == 1.0 && lo[1] == -1.5 && hi[1] == 1.5 && lo[2] == 0 && hi[2] == 0);
      CHECK(p[3 * 1] == -0.5 && p[3 * 5 + 1] == -0.5);   // vertex 1 is the second along u; vertex 5 the first of the second row along v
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

  // ── any formulas: a paraboloid z = u^2 + v^2 on the same lattice (defaults: origin [0, 0], spacing [1, 1]) ──
  {
    const Operation op = s.run("parametric", {{"domain", {{"lattice", {{"vertices", {3, 3}}}}}}, {"positions", {"u", "v", "u^2 + v^2"}}});
    CHECK(op.applied());
    const auto p = values_of<double>(*surface_of(s, op)->array("positions"));
    CHECK(p.size() == 27 && p[3 * 8 + 0] == 2 && p[3 * 8 + 1] == 2 && p[3 * 8 + 2] == 8 && p[3 * 4 + 2] == 2);
  }

  // ── the same domain and formulas, the same id: in this copy (held, nothing made again), in another copy, however the formulas are spaced; others, another id ──
  {
    const Operation first = s.run("parametric", sphere_arguments(2, "50"));
    const Operation again = s.run("parametric", sphere_arguments(2, "50"));
    Session other("another-copy");
    Json spaced = sphere_arguments(2, "50");
    spaced["positions"] = Json::array({"50 * x", "50  * y", "50 *z"});
    spaced["name"] = "another name";
    const Operation elsewhere = other.run("parametric", spaced);
    const Operation larger = s.run("parametric", sphere_arguments(3, "50"));
    const Operation wider = s.run("parametric", sphere_arguments(2, "51"));
    const Operation lattice = s.run("parametric", {{"domain", {{"lattice", {{"vertices", {3, 3}}}}}}, {"positions", {"u", "v", "0"}}});
    const Operation lattice_again = s.run("parametric", {{"domain", {{"lattice", {{"vertices", {3, 3}}, {"origin", {0, 0}}, {"spacing", {1, 1}}}}}}, {"positions", {"u", "v", "0"}}});
    CHECK(first.applied() && again.applied() && elsewhere.applied() && larger.applied() && wider.applied() && lattice.applied() && lattice_again.applied());
    const std::string id = first.arguments["made"]["surface"].get<std::string>();
    CHECK(again.arguments["made"]["surface"] == id && elsewhere.arguments["made"]["surface"] == id);
    CHECK(larger.arguments["made"]["surface"] != id && wider.arguments["made"]["surface"] != id);
    CHECK(lattice.arguments["made"]["surface"] == lattice_again.arguments["made"]["surface"] && lattice.arguments["made"]["surface"] != id);   // the defaults, stated or not
    CHECK(s.object(id) == surface_of(s, again) && surface_of(other, elsewhere)->id() == id);
  }

  // ── a periodic lattice (#419): both axes a torus with no boundary edge, one axis a cylinder with two boundary loops; not stated, the id is the unglued lattice's ──
  {
    const auto boundary_edges = [](const std::vector<std::int32_t>& f) {   // edges in one face only
      std::map<std::pair<std::int32_t, std::int32_t>, int> uses;
      for (std::size_t t = 0; t < f.size(); t += 3)
        for (int k = 0; k < 3; ++k) ++uses[{std::min(f[t + k], f[t + (k + 1) % 3]), std::max(f[t + k], f[t + (k + 1) % 3])}];
      std::int64_t n = 0;
      for (const auto& e : uses) n += e.second == 1;
      return n;
    };
    const double tau = 6.283185307179586;
    const Operation torus = s.run("parametric", {{"domain", {{"lattice", {{"vertices", {8, 6}}, {"spacing", {tau / 8, tau / 6}}, {"periodic", {true, true}}}}}},
                                                 {"positions", {"(3 + cos(v)) * cos(u)", "(3 + cos(v)) * sin(u)", "sin(v)"}}});
    const Operation cylinder = s.run("parametric", {{"domain", {{"lattice", {{"vertices", {8, 6}}, {"spacing", {tau / 8, 1.0}}, {"periodic", {true, false}}}}}},
                                                    {"positions", {"cos(u)", "sin(u)", "v"}}});
    const Operation flat = s.run("parametric", {{"domain", {{"lattice", {{"vertices", {8, 6}}, {"periodic", {false, false}}}}}}, {"positions", {"u", "v", "0"}}});
    const Operation plain = s.run("parametric", {{"domain", {{"lattice", {{"vertices", {8, 6}}}}}}, {"positions", {"u", "v", "0"}}});
    CHECK(torus.applied() && cylinder.applied() && flat.applied() && plain.applied());
    if (torus.applied() && cylinder.applied() && flat.applied() && plain.applied()) {
      const auto t = surface_of(s, torus), c = surface_of(s, cylinder);
      const auto tp = values_of<double>(*t->array("positions")), cp = values_of<double>(*c->array("positions"));
      const auto tf = values_of<std::int32_t>(*t->array("faces")), cf = values_of<std::int32_t>(*c->array("faces"));
      CHECK(t->property("n_vertices") == 48 && t->property("n_faces") == 96 && boundary_edges(tf) == 0 && counted(tp, tf).euler() == 0);
      CHECK(t->property("betti") == Json::array({1, 2, 1}));
      CHECK(c->property("n_vertices") == 48 && c->property("n_faces") == 80 && boundary_edges(cf) == 2 * 8 && counted(cp, cf).euler() == 0);   // two loops of eight edges
      CHECK(c->property("betti") == Json::array({1, 1, 0}));
      CHECK(flat.arguments["made"]["surface"] == plain.arguments["made"]["surface"]);   // all-false is the default: the same id
      CHECK(torus.arguments["made"]["surface"] != cylinder.arguments["made"]["surface"]);
      double outward = 0;   // every face still faces out of the torus's tube
      for (std::size_t q = 0; q < tf.size(); q += 3) {
        const double* a = &tp[3 * tf[q]];
        const double* b = &tp[3 * tf[q + 1]];
        const double* d = &tp[3 * tf[q + 2]];
        const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, w[3] = {d[0] - a[0], d[1] - a[1], d[2] - a[2]};
        const double n[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
        const double cx = (a[0] + b[0] + d[0]) / 3, cy = (a[1] + b[1] + d[1]) / 3, rho = std::sqrt(cx * cx + cy * cy);
        outward += (n[0] * (cx - 3 * cx / rho) + n[1] * (cy - 3 * cy / rho) + n[2] * ((a[2] + b[2] + d[2]) / 3)) <= 0;
      }
      CHECK(outward == 0);
    }
    CHECK(refused_periodic(s, {{"domain", {{"lattice", {{"vertices", {2, 6}}, {"periodic", {true, false}}}}}}, {"positions", {"u", "v", "0"}}}, "at least three vertices"));
    CHECK(refused_periodic(s, {{"domain", {{"lattice", {{"vertices", {4, 6}}, {"periodic", {true}}}}}}, {"positions", {"u", "v", "0"}}}, "two booleans"));
  }

  // ── what makes no manifold is refused, with the reason ──
  auto refused = [&](const Json& arguments, const std::string& part) {
    Operation op = s.run("parametric", arguments);
    const bool ok = op.result.rfind("refused", 0) == 0 && op.result.find(part) != std::string::npos;
    if (!ok) std::printf("  wanted '%s', result: %s\n", part.c_str(), op.result.c_str());
    return ok;
  };
  const Json lattice33 = {{"lattice", {{"vertices", {3, 3}}}}}, ico1 = {{"icosahedral", {{"subdivisions", 1}}}};
  CHECK(refused({{"domain", lattice33}, {"positions", {"x", "v", "0"}}}, "reads 'x', which the lattice domain does not offer (it offers [\"u\",\"v\"])"));   // a coordinate the domain lacks
  CHECK(refused({{"domain", ico1}, {"positions", {"u", "y", "z"}}}, "reads 'u', which the icosahedral domain does not offer"));
  CHECK(refused({{"domain", lattice33}, {"positions", {"u", "v"}}}, "three formulas"));
  CHECK(refused({{"domain", lattice33}, {"positions", {"u", "v", "0", "1"}}}, "4 given"));
  CHECK(refused({{"domain", lattice33}}, "three formulas"));
  CHECK(refused({{"domain", lattice33}, {"positions", {"u", "v", "sin(u"}}}, "expected ')'"));
  CHECK(refused({{"domain", lattice33}, {"positions", {"u", "v", "1/(u - u)"}}}, "not finite"));
  CHECK(refused({{"positions", {"u", "v", "0"}}}, "`domain`"));
  CHECK(refused({{"domain", {{"torus", {{"vertices", {3, 3}}}}}}, {"positions", {"u", "v", "0"}}}, "lattice or icosahedral, not 'torus'"));
  CHECK(refused({{"domain", {{"lattice", {{"vertices", {3, 3}}}}, {"icosahedral", {{"subdivisions", 1}}}}}, {"positions", {"u", "v", "0"}}}, "`domain`"));
  CHECK(refused({{"domain", {{"icosahedral", {{"subdivisions", -1}}}}}, {"positions", {"x", "y", "z"}}}, "subdivisions"));
  CHECK(refused({{"domain", {{"icosahedral", {{"subdivisions", 12}}}}}, {"positions", {"x", "y", "z"}}}, "subdivisions"));
  CHECK(refused({{"domain", {{"icosahedral", {{"subdivisions", 1.5}}}}}, {"positions", {"x", "y", "z"}}}, "whole number"));
  CHECK(refused({{"domain", {{"lattice", {{"vertices", {1, 4}}}}}}, {"positions", {"u", "v", "0"}}}, "two vertices"));
  CHECK(refused({{"domain", {{"lattice", {{"vertices", {3, 4}}, {"spacing", {0.0, 1.0}}}}}}, {"positions", {"u", "v", "0"}}}, "spacings"));
  CHECK(refused({{"domain", {{"lattice", {{"vertices", {3, 4}}, {"origin", {1.0}}}}}}, {"positions", {"u", "v", "0"}}}, "two numbers"));
  CHECK(refused({{"domain", {{"lattice", {{"vertices", {3}}}}}}, {"positions", {"u", "v", "0"}}}, "`vertices`"));
  CHECK(refused({{"domain", lattice33}, {"positions", {"u", "v", "0"}}, {"coordinate_system", {{"unit", "mm"}}}}, "coordinate system"));

  // ── a 1-form as d0 of a formula on the vertices of a parametric surface; d1 of it is zero ──
  {
    const Operation made = s.run("parametric", sphere_arguments(3, "50"));
    const auto ball = surface_of(s, made);
    const Operation dec = s.run("exterior_calculus", {{"surface", ball->id()}});
    CHECK(made.applied() && dec.applied());
    if (!dec.applied()) std::printf("  %s\n", dec.result.c_str());
    if (made.applied() && dec.applied()) {
      const auto& ids = dec.arguments["made"];
      const auto mesh = std::dynamic_pointer_cast<cl::Manifold>(s.object(ids["triangulation"]));
      const auto d0 = std::dynamic_pointer_cast<cl::Operator>(s.object(ids["d0"])), d1 = std::dynamic_pointer_cast<cl::Operator>(s.object(ids["d1"]));
      const std::int64_t V = *mesh->cells(0), E = *mesh->cells(1), F = *mesh->cells(2);
      CHECK(V == 642 && E == 1920 && F == 1280);
      const auto potential = cl::Operator::function("expression", mesh, mesh, {{"expression", "x*y + sin(z/10)"}, {"unit", "nA*m"}}, {}, "potential");
      const Composition c{{}, {{potential, {}, "potential", "potential"}, {d0, {{"x", "potential"}}, "gradient", "gradient"}, {d1, {{"x", "gradient"}}, "curl", "curl"}}, {"gradient", "curl"}};
      const Json fits = check_fits(c);
      CHECK(fits.size() == 3 && fits[0]["rank"] == 0 && fits[0]["unit"] == "nA*m" && fits[1]["rank"] == 1 && fits[2]["rank"] == 2);   // a 0-form, its 1-form, its 2-form
      const auto held = execute(c);
      const auto gradient = std::dynamic_pointer_cast<cl::Field>(held.at("gradient")), curl = std::dynamic_pointer_cast<cl::Field>(held.at("curl"));
      CHECK(gradient && curl && gradient->property("cells")["parts"][0]["rank"] == 1 && curl->property("cells")["parts"][0]["rank"] == 2);
      const auto g = reals_of(*gradient->array("values")), k = reals_of(*curl->array("values"));   // in the made fields' precision (that of their input)
      const auto positions = values_of<double>(*mesh->array("positions"));
      const auto ends = values_of<std::int32_t>(*mesh->array("edges"));
      auto potential_at = [&](std::int32_t v) { return positions[3 * v] * positions[3 * v + 1] + std::sin(positions[3 * v + 2] / 10); };
      double worst = 0, scale = 0, worst_curl = 0;
      for (std::int64_t e = 0; e < E; ++e) {   // each edge: the potential at its tip minus at its tail
        const double expected = potential_at(ends[2 * e + 1]) - potential_at(ends[2 * e]);
        worst = std::max(worst, std::abs(g[e] - expected));
        scale = std::max(scale, std::abs(expected));
      }
      for (const double v : k) worst_curl = std::max(worst_curl, std::abs(v));
      CHECK(g.size() == static_cast<std::size_t>(E) && k.size() == static_cast<std::size_t>(F) && worst < 1e-5 * scale && worst_curl < 1e-5 * scale);
      std::printf("a 1-form as d0 of a formula on a parametric sphere (%lld edges): the difference of the formula's values within %.2g of %.3g; its d1 within %.2g\n",
                  static_cast<long long>(E), worst, scale, worst_curl);
    }
  }

  std::printf(failures ? "FAILED: %d\n" : "parametric manifolds: all passed\n", failures);
  return failures ? 1 : 0;
}
