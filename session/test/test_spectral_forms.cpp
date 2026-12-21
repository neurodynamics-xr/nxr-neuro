// THE SPECTRAL FORMS ON THE C++ ENGINE (nxr/session/describe.h): a spectrum is the same object in another basis, so every step here is an ordinary Operator of the
// operations library, checked by check_fits, written by describe and run by the C++ engine. Analytic cases only (a unit sphere from its formula, solved by the session):
//   stacked cells   a field on the stacked cells 0+1+2 of a triangulation (a mixed form) is described as one block (its blocks' counts added); the stored eigenvectors
//                   Operator (a dense map from the line of modes to the cells 0+1+2) runs on the engine, and a coefficient field with a single 1 gives that mode's stored
//                   column exactly; a mixed form read by an operator of one rank is refused
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "nxr/io/classes/classes.h"
#include "nxr/session/describe.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
using nxr::io::Json;
using namespace nxr::session;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {
bool refused_with(const std::function<void()>& f, const std::string& words) {
  try {
    f();
  } catch (const std::exception& e) {
    const bool found = std::string(e.what()).find(words) != std::string::npos;
    if (!found) std::printf("  refused, but not as expected (wanted \"%s\"): %s\n", words.c_str(), e.what());
    return found;
  }
  std::printf("  not refused (wanted \"%s\")\n", words.c_str());
  return false;
}
// an array's values as double, whatever its real type
std::vector<double> doubles_of(const cl::ArraySource& a) {
  const auto bytes = a.read();
  std::vector<double> v(static_cast<std::size_t>(a.size()));
  if (a.dtype() == "float64") std::memcpy(v.data(), bytes.data(), bytes.size());
  else for (std::size_t k = 0; k < v.size(); ++k) { float x; std::memcpy(&x, bytes.data() + k * sizeof(float), sizeof(float)); v[k] = x; }
  return v;
}
template <class T>
std::shared_ptr<T> object_of(Session& s, const Json& id) { return std::dynamic_pointer_cast<T>(s.object(id.get<std::string>())); }
std::shared_ptr<cl::Field> held_field(const std::map<std::string, std::shared_ptr<cl::Instance>>& out, const std::string& id) { return std::dynamic_pointer_cast<cl::Field>(out.at(id)); }
double largest_difference(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return INFINITY;
  double d = 0;
  for (std::size_t k = 0; k < a.size(); ++k) d = std::max(d, std::abs(a[k] - b[k]));
  return d;
}
}  // namespace

int main() {
  // ── the unit sphere from its formula (icosahedral subdivisions 3: 642 vertices), its Hodge-Dirac modes and its calculus, made by the session ──
  Session s;
  const Operation sphere = s.run("parametric", {{"domain", {{"icosahedral", {{"subdivisions", 3}}}}}, {"positions", Json::array({"x", "y", "z"})}, {"name", "sphere"}});
  CHECK(sphere.applied());
  if (!sphere.applied()) { std::printf("  %s\n", sphere.result.c_str()); return 1; }
  const Operation solve = s.run("eigensolve", {{"surface", sphere.arguments["made"]["surface"]}, {"modes", 40}});
  CHECK(solve.applied());
  if (!solve.applied()) { std::printf("  %s\n", solve.result.c_str()); return 1; }
  const Json solved = solve.arguments["made"];
  const auto line = object_of<cl::Manifold>(s, solved["line"]);
  const auto triangulation = object_of<cl::Manifold>(s, solved["triangulation"]);
  const auto eigenvectors = object_of<cl::Operator>(s, solved["eigenvectors"]);
  const std::int64_t V = *triangulation->cells(0), E = *triangulation->cells(1), F = *triangulation->cells(2), N = V + E + F;
  const std::int64_t K = eigenvectors->array("values")->shape()[1];
  const std::vector<double> stored = doubles_of(*eigenvectors->array("values"));   // [N x K], row-major
  std::printf("the sphere: %lld vertices, %lld edges, %lld faces; %lld modes\n", static_cast<long long>(V), static_cast<long long>(E), static_cast<long long>(F),
              static_cast<long long>(K));

  // ── 1. STACKED CELLS: the stored eigenvectors Operator synthesises a coefficient field on the line of modes into a mixed form on the cells 0+1+2 ──
  {
    CHECK(eigenvectors->form() == "dense" && eigenvectors->property("to_cells").value("key", std::string()) == "0+1+2");
    for (const std::int64_t mode : {std::int64_t{0}, std::int64_t{7}, K - 1}) {
      std::vector<double> one(static_cast<std::size_t>(K), 0.0);
      one[static_cast<std::size_t>(mode)] = 1.0;
      const auto coefficients = cl::Field::made(line, cl::memory_source(std::move(one), {K}), "a single mode");
      Composition c{{coefficients}, {Step{eigenvectors, {{"x", coefficients->id()}}, "mixed", "mixed form"}}, {"mixed"}};
      const Json fits = check_fits(c);
      CHECK(fits.back().value("rank", 0) == -1 && fits.back().value("ranks", Json()) == Json::array({0, 1, 2}));
      const Description d = describe(c);
      CHECK(d.document.at("fields").back().value("ranks", Json()) == Json::array({0, 1, 2}));
      const auto out = execute(c);
      const auto mixed = held_field(out, "mixed");
      CHECK(mixed && mixed->property("cells").value("key", std::string()) == "0+1+2" && mixed->array("values")->shape()[0] == N);
      if (!mixed) continue;
      std::vector<double> column(static_cast<std::size_t>(N));
      for (std::int64_t r = 0; r < N; ++r) column[static_cast<std::size_t>(r)] = stored[static_cast<std::size_t>(r * K + mode)];
      const double difference = largest_difference(doubles_of(*mixed->array("values")), column);
      std::printf("  mode %lld: the synthesis of its single 1 against its stored column: largest difference %.3g over %lld rows\n", static_cast<long long>(mode), difference,
                  static_cast<long long>(N));
      CHECK(difference == 0.0);
    }
    // a mixed form is one block: a stacked input field is described with its blocks' counts added
    const auto mixed = cl::Field::stacked(triangulation, cl::memory_source(std::vector<double>(static_cast<std::size_t>(N), 1.0), {N}), {0, 1, 2}, "ones");
    CHECK(mixed->property("cells").value("stacked", false));
    CHECK(refused_with([&] { cl::Field::stacked(triangulation, cl::memory_source(std::vector<double>(static_cast<std::size_t>(N - 1), 1.0), {N - 1}), {0, 1, 2}); }, "the values have"));
    CHECK(refused_with([&] { cl::Field::stacked(triangulation, cl::memory_source(std::vector<double>(static_cast<std::size_t>(V), 1.0), {V}), {0}); }, "two ranks or more"));
    // an operator of one rank does not read a mixed form
    const Operation calculus = s.run("exterior_calculus", {{"surface", solved["triangulation"]}});
    CHECK(calculus.applied());
    if (calculus.applied()) {
      const auto d0 = object_of<cl::Operator>(s, calculus.arguments["made"]["d0"]);
      // the calculus of the triangulation is on its own operator mesh: the mixed form is made on d0's from manifold, so the refusal is the rank's
      const auto mesh = std::get<std::shared_ptr<cl::Manifold>>(d0->relation("from_manifold"));
      const std::int64_t mesh_cells = *mesh->cells(0) + *mesh->cells(1) + *mesh->cells(2);
      const auto on_mesh = cl::Field::stacked(mesh, cl::memory_source(std::vector<double>(static_cast<std::size_t>(mesh_cells), 1.0), {mesh_cells}), {0, 1, 2}, "ones");
      Composition wrong{{on_mesh}, {Step{d0, {{"x", on_mesh->id()}}, "out", ""}}, {"out"}};
      CHECK(refused_with([&] { check_fits(wrong); }, "the field lies on cells of rank [0,1,2]"));
    }
  }

  std::printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
  return failures ? 1 : 0;
}
