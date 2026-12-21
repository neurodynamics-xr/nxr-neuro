// THE GENERIC ROUTE RUNS WHAT ONLY PER-OPERATION SESSION CODE RAN BEFORE (nxr/session/describe.h, session/src/dispatch.cpp): each operation below is declared
// once in the operations library (its signature and an ArrayCallable in compute) and runs as a step of a composition, with no session code of its own.
// Synthetic only, each against a closed form, and against the older per-operation route where one still runs:
//   (a) a LIST ROLE on a LATTICE: L-E09 conductionOnLattice, its conductivity from the list `inside` (the inside fractions of two nested octahedra): the
//       total current is conserved (max |d0^T J| below 1e-8 of max |d0^T J_p|), the solve's answer is kept, the potential equals the older route's exactly;
//       a list whose length does not fit the conductivities is refused, a list with a gap is refused
//   (b) a TETRAHEDRAL MESH: L-H04 calculusOfTetrahedra on one tetrahedron: d0 [6 x 4], d1 [4 x 6], d2 [1 x 4], d1 d0 = 0 and d2 d1 = 0 exactly
//   (c) A MADE LINE WHOSE COUNT IS KNOWN ONLY WHEN THE STEP RUNS: L-ME06 powerOnModes of the cross-spectrum of the constant field on a sphere's modes: the
//       constant mode holds the whole power, 1^T M 1 (the area), the others none; a later step (L-C04 noise_field) planned on the made line before its count is
//       known runs on it
//   (d) AN ANSWER, NO OBJECT: L-M23 sphereThroughPoints on points of a sphere of radius 3 about (1, -2, 0.5): the radius and centre back (algebraic, exact)
//   (e) THE SPACE-TIME VIEWS by their faces' names, and what they ask of the route: a field on the product of a surface and a line (L-DR01 restrictToGeodesicPath:
//       its path is made points, its restricted field lies on the product of the MADE path and the read line, which the run makes from them; the units follow
//       their templates: arc length in the positions' unit, the speed in that unit over the line's, a phase in rad); L-P04 seedRowOf (the power's unit from the
//       draws', "a.u.^2"); L-R02 sharpOnNamedEdges; L-M21 logMapChart (a made field of two channels in the surface's unit)
// The made ids are derived (the same step, the same ids, in two copies).
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "nxr/core/operation.h"
#include "nxr/exterior_calculus/lattice_conduction.h"
#include "nxr/geometry/lattice_fill.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/uuid.h"
#include "nxr/session/describe.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
namespace lcd = nxr::geometry::lattice_conduction;
using nxr::io::Json;
using namespace nxr::session;

namespace nxr::session::dispatch {
const operators::OperationSignature& signature_of(const Step& step);
io::Json made_ids(const operators::OperationSignature& signature, const Step& step);
}  // namespace nxr::session::dispatch

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {
bool refused_with(const std::function<void()>& f, const std::string& words) {
  try {
    f();
  } catch (const std::exception& e) {
    const bool found = std::string(e.what()).find(words) != std::string::npos;
    std::printf("  refused: %s\n", e.what());
    if (!found) std::printf("  (wanted \"%s\")\n", words.c_str());
    return found;
  }
  std::printf("  not refused (wanted \"%s\")\n", words.c_str());
  return false;
}
template <class T>
std::vector<T> values_of(const std::shared_ptr<cl::Instance>& object, const std::string& array = "values") {
  const auto node = std::dynamic_pointer_cast<cl::Node>(object);
  const auto source = node->array(array);
  const auto bytes = source->read(std::vector<std::int64_t>(source->shape().size(), 0), source->shape());
  std::vector<T> v(bytes.size() / sizeof(T));
  std::memcpy(v.data(), bytes.data(), bytes.size());
  return v;
}
std::vector<std::int64_t> integers_of(const std::shared_ptr<cl::Instance>& object, const std::string& array) {
  const auto node = std::dynamic_pointer_cast<cl::Node>(object);
  const auto source = node->array(array);
  if (source->dtype() == "int32") {
    const auto v = values_of<std::int32_t>(object, array);
    return {v.begin(), v.end()};
  }
  return values_of<std::int64_t>(object, array);
}
// a CSR operator's matrix, dense [rows x columns]
std::vector<std::vector<double>> dense_of(const std::shared_ptr<cl::Instance>& op, std::int64_t columns) {
  const auto data = values_of<double>(op, "data");
  const auto indices = integers_of(op, "indices"), indptr = integers_of(op, "indptr");
  std::vector<std::vector<double>> m(indptr.size() - 1, std::vector<double>(static_cast<std::size_t>(columns), 0.0));
  for (std::size_t r = 0; r + 1 < indptr.size(); ++r)
    for (auto k = indptr[r]; k < indptr[r + 1]; ++k) m[r][static_cast<std::size_t>(indices[static_cast<std::size_t>(k)])] += data[static_cast<std::size_t>(k)];
  return m;
}
double largest_of_product(const std::vector<std::vector<double>>& a, const std::vector<std::vector<double>>& b) {
  double worst = 0;
  for (const auto& row : a)
    for (std::size_t c = 0; c < b[0].size(); ++c) {
      double sum = 0;
      for (std::size_t k = 0; k < row.size(); ++k) sum += row[k] * b[k][c];
      worst = std::max(worst, std::abs(sum));
    }
  return worst;
}
// a regular octahedron of `radius` about the origin (6 vertices, 8 faces outward)
void octahedron(double radius, std::vector<double>& positions, std::vector<std::int64_t>& faces) {
  positions = {radius, 0, 0, -radius, 0, 0, 0, radius, 0, 0, -radius, 0, 0, 0, radius, 0, 0, -radius};
  faces = {0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5};
}

// (a) the conduction on a lattice with a list of inside fractions
void conduction() {
  std::printf("(a) L-E09 conductionOnLattice, a list of inside fractions\n");
  const std::int64_t n = 15;
  const double spacing = 2, origin = -14.3;
  const auto volume = cl::Manifold::volume({n, n, n}, {spacing, 0, 0, origin, 0, spacing, 0, origin, 0, 0, spacing, origin, 0, 0, 0, 1}, {"i", "j", "k"}, "lattice");
  const lcd::Lattice g{{n, n, n}, {origin, origin, origin}, {spacing, spacing, spacing}};
  std::vector<std::shared_ptr<cl::Field>> inside;
  for (const double radius : {8.0, 12.0}) {
    std::vector<double> positions;
    std::vector<std::int64_t> faces;
    octahedron(radius, positions, faces);
    std::vector<double> fractions = nxr::geometry::lattice_fill::insideFractions(g.counts, g.origin, g.spacing, positions, faces, 2);
    const auto cubes = static_cast<std::int64_t>(fractions.size());
    inside.push_back(cl::Field::made(volume, cl::memory_source(std::move(fractions), {cubes}), "inside", "scalar", "1", "", 3));
  }
  const Json params{{"conductivity", {0.33, 0.01, 0.0}}, {"dipole_position", {1.0, -2.0, 1.5}}, {"dipole_moment", {2e-9, -1e-9, 3e-9}}, {"tolerance", 1e-10},
                    {"max_iterations", 5000}, {"mixing", "arithmetic"}};
  Step solve;
  solve.operation = "L-E09";
  solve.function = "conductionOnLattice";
  solve.inputs = {{"volume", volume->id()}, {"inside_0", inside[0]->id()}, {"inside_1", inside[1]->id()}};
  solve.params = params;
  const std::string current = nxr::io::uuid7(), primary = nxr::io::uuid7(), density = nxr::io::uuid7(), potential = nxr::io::uuid7();
  solve.outputs = {{"current", current}, {"primary", primary}, {"source_density", density}, {"potential", potential}};
  const Composition c{{inside[0], inside[1]}, {solve}, {current, primary, density, potential}, {volume}};
  Json record;
  const auto out = execute(c, &record);
  const auto total = values_of<double>(out.at(current)), sources = values_of<double>(out.at(density));
  const auto leak = lcd::coboundary0(g, total);
  double leak_max = 0, source_max = 0;
  for (std::size_t p = 0; p < leak.size(); ++p) {
    leak_max = std::max(leak_max, std::abs(leak[p]));
    source_max = std::max(source_max, std::abs(sources[p]));
  }
  const Json answer = record.at("stages").at(0).value("answer", Json());
  std::printf("  conservation: max |d0^T J| %.3e against max |d0^T J_p| %.3e; the solve: %s\n", leak_max, source_max, answer.dump().c_str());
  CHECK(source_max > 0 && leak_max < 1e-8 * source_max);
  CHECK(answer.contains("solve") && answer["solve"].value("relative_residual", 1.0) < 1e-10 && answer["solve"].value("iterations", 0.0) > 0);
  CHECK(std::dynamic_pointer_cast<cl::Field>(out.at(current))->property("unit") == "A");
  // the older per-operation route, the same inputs: the same potential, exactly
  Session s;
  s.put_made(volume);
  for (const auto& f : inside) s.put_made(f);
  Json older = params;
  older["volume"] = volume->id();
  older["inside"] = {inside[0]->id(), inside[1]->id()};
  const Operation run = s.run("lattice_conduction", older);
  CHECK(run.applied());
  if (run.applied()) {
    const auto theirs = values_of<double>(s.object(run.arguments["made"]["potential"].get<std::string>()));
    const auto ours = values_of<double>(out.at(potential));
    CHECK(theirs == ours);
    std::printf("  the potential against the older route: %s (%zu values)\n", theirs == ours ? "equal" : "DIFFERENT", ours.size());
  }
  // refusals: a list whose length does not fit the conductivities; a list with a gap
  Step wrong = solve;
  wrong.params["conductivity"] = {0.33, 0.0};
  wrong.outputs.clear();
  CHECK(refused_with([&] { execute(Composition{{inside[0], inside[1]}, {wrong}, {}, {volume}}); }, "`conductivity` is one number a region"));
  Step gap = solve;
  gap.inputs = {{"volume", volume->id()}, {"inside_0", inside[0]->id()}, {"inside_2", inside[1]->id()}};
  gap.outputs.clear();
  CHECK(refused_with([&] { check_fits(Composition{{inside[0], inside[1]}, {gap}, {}, {volume}}); }, "after a gap"));
}

// (b) the calculus of one tetrahedron
void tetrahedron() {
  std::printf("(b) L-H04 calculusOfTetrahedra, one tetrahedron\n");
  const auto mesh = cl::Manifold::tetrahedral(cl::memory_source(std::vector<double>{0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1}, {4, 3}),
                                              cl::memory_source(std::vector<std::int64_t>{0, 1, 2, 3}, {1, 4}), "tetrahedron");
  CHECK(mesh->cells(0) == 4 && mesh->cells(1) == 6 && mesh->cells(2) == 4 && mesh->cells(3) == 1);
  Step calculus;
  calculus.operation = "L-H04";
  calculus.inputs = {{"manifold", mesh->id()}};
  calculus.params = Json{{"metric", "circumcentric"}};
  const std::string d0 = nxr::io::uuid7(), d1 = nxr::io::uuid7(), d2 = nxr::io::uuid7(), metric1 = nxr::io::uuid7();
  calculus.outputs = {{"d0", d0}, {"d1", d1}, {"d2", d2}, {"metric1", metric1}};
  const auto out = execute(Composition{{}, {calculus}, {d0, d1, d2, metric1}, {mesh}});
  const auto D0 = dense_of(out.at(d0), 4), D1 = dense_of(out.at(d1), 6), D2 = dense_of(out.at(d2), 4);
  CHECK(D0.size() == 6 && D1.size() == 4 && D2.size() == 1);
  const double d1d0 = largest_of_product(D1, D0), d2d1 = largest_of_product(D2, D1);
  std::printf("  d0 [%zu x 4], d1 [%zu x 6], d2 [%zu x 4]; max |d1 d0| %g, max |d2 d1| %g\n", D0.size(), D1.size(), D2.size(), d1d0, d2d1);
  CHECK(d1d0 == 0 && d2d1 == 0);
  CHECK(out.at(metric1)->name() == "tetrahedron_circumcentric_1");
}

// (c) the power of the constant field on a sphere's modes: a made line whose count only the run knows, and a step planned on it
void mode_power() {
  std::printf("(c) L-ME06 powerOnModes, a made line of a count known when the step runs\n");
  const std::string sphere = nxr::io::uuid7(), triangulation = nxr::io::uuid7(), line = nxr::io::uuid7(), eigenvalues = nxr::io::uuid7(), kinds = nxr::io::uuid7(),
                    eigenvectors = nxr::io::uuid7(), hodge0 = nxr::io::uuid7();
  Step make_sphere;
  make_sphere.operation = "L-M27";
  make_sphere.params = Json{{"subdivisions", 2}};
  make_sphere.outputs = {{"surface", sphere}};
  Step calculus;
  calculus.operation = "L-M06";
  calculus.inputs = {{"surface", sphere}};
  calculus.outputs = {{"triangulation", triangulation}, {"hodge0", hodge0}};
  Step solve;
  solve.operation = "L-M01";
  solve.inputs = {{"surface", sphere}, {"triangulation", triangulation}};
  solve.params = Json{{"modes", 40}, {"keep", 30}, {"precision", "float64"}};
  solve.outputs = {{"line", line}, {"eigenvalues", eigenvalues}, {"kinds", kinds}, {"eigenvectors", eigenvectors}};
  const auto made = execute(Composition{{}, {make_sphere, calculus, solve}, {triangulation, line, eigenvalues, kinds, eigenvectors, hodge0}, {}});
  const auto surface = std::dynamic_pointer_cast<cl::Manifold>(made.at(triangulation));
  const std::int64_t V = *surface->cells(0);
  // the constant field as one draw (complex), and the identity from the surface to itself as the interpolation
  const auto ones = std::make_shared<std::vector<std::complex<double>>>(static_cast<std::size_t>(V), std::complex<double>(1.0, 0.0));
  const auto draws = cl::Field::made(surface, cl::memory_source(ones, ones->data(), "complex128", {V}), "one", "complex", "", "", 0);
  std::vector<double> identity(static_cast<std::size_t>(V * V), 0.0);
  for (std::int64_t v = 0; v < V; ++v) identity[static_cast<std::size_t>(v * V + v)] = 1;
  const auto interpolation = cl::Operator::made(surface, surface, cl::memory_source(std::move(identity), {V, V}), "identity");
  Step spectrum;
  spectrum.operation = "L-M40";
  spectrum.inputs = {{"draws", draws->id()}};
  const std::string c = nxr::io::uuid7();
  spectrum.outputs = {{"spectrum", c}};
  const auto cross = execute(Composition{{draws}, {spectrum}, {c}, {}});
  Step power;
  power.operation = "L-ME06";
  power.function = "powerOnModes";
  power.inputs = {{"spectrum", c}, {"interpolation", interpolation->id()}, {"eigenvalues", eigenvalues}, {"kinds", kinds}, {"eigenvectors", eigenvectors}, {"mass", hodge0}};
  const std::string modes = nxr::io::uuid7(), p = nxr::io::uuid7(), noise = nxr::io::uuid7();
  power.outputs = {{"modes", modes}, {"power", p}};
  Step later;   // planned on the made line before its count is known: checked when it runs
  later.operation = "L-C04";
  later.function = "noise_field";
  later.inputs = {{"manifold", modes}};
  later.params = Json{{"seed", 7}, {"distribution", "uniform"}};
  later.outputs = {{"noise", noise}};
  const Composition chain{{std::dynamic_pointer_cast<cl::Field>(cross.at(c)), std::dynamic_pointer_cast<cl::Field>(made.at(eigenvalues)), std::dynamic_pointer_cast<cl::Field>(made.at(kinds))},
                          {power, later},
                          {modes, p, noise},
                          {made.at(eigenvectors), made.at(hodge0), interpolation, made.at(line)}};
  const Json fits = check_fits(chain);
  bool unknown_count = false;
  for (const auto& o : fits)
    if (o.value("id", std::string()) == modes) unknown_count = o.at("count").is_null();
  CHECK(unknown_count);   // the line's count is not known when planned
  const auto out = execute(chain);
  const auto powers = values_of<double>(out.at(p));
  const auto mass = values_of<double>(made.at(hodge0), "data");
  double area = 0;
  for (const double m : mass) area += m;
  double others = 0;
  for (std::size_t k = 1; k < powers.size(); ++k) others = std::max(others, std::abs(powers[k]));
  const auto line_made = std::dynamic_pointer_cast<cl::Manifold>(out.at(modes));
  std::printf("  %zu kept modes (the constant and the exact modes); power of the constant %.15g against 1^T M 1 %.15g; largest other %.3e; noise values %zu\n", powers.size(), powers[0], area,
              others, values_of<double>(out.at(noise)).size());
  CHECK(powers.size() > 1 && *line_made->cells(0) == static_cast<std::int64_t>(powers.size()));
  CHECK(std::abs(powers[0] - area) <= 1e-10 * area && others <= 1e-10 * area);
  CHECK(values_of<double>(out.at(noise)).size() == powers.size());
}

// (d) the sphere through points: an answer, no object; and the same step's ids in two copies
void sphere_fit() {
  std::printf("(d) L-M23 sphereThroughPoints, an answer\n");
  std::vector<double> at;
  const int n = 40;
  for (int k = 0; k < n; ++k) {
    const double z = 1 - 2 * (k + 0.5) / n, r = std::sqrt(1 - z * z), phi = k * 2.399963229728653;
    at.insert(at.end(), {1 + 3 * r * std::cos(phi), -2 + 3 * r * std::sin(phi), 0.5 + 3 * z});
  }
  const auto points = cl::Manifold::points(cl::memory_source(at, {n, 3}), "points");
  Step fit;
  fit.operation = "L-M23";
  fit.function = "sphereThroughPoints";
  fit.inputs = {{"points", points->id()}};
  fit.params = Json{{"cost", "algebraic"}};
  Json record;
  const auto out = execute(Composition{{}, {fit}, {}, {points}}, &record);
  const Json answer = record.at("stages").at(0).value("answer", Json());
  std::printf("  answer: %s\n", answer.dump().c_str());
  CHECK(out.empty());
  CHECK(std::abs(answer.value("radius", 0.0) - 3) < 1e-9);
  const Json centre = answer.value("centre", Json::array());
  CHECK(centre.size() == 3 && std::abs(centre[0].get<double>() - 1) < 1e-9 && std::abs(centre[1].get<double>() + 2) < 1e-9 && std::abs(centre[2].get<double>() - 0.5) < 1e-9);
  CHECK(answer.value("rms_distance", 1.0) < 1e-9);
}

// (e) the views on a flat patch of 11 x 5 vertices, a field f(s, t) = x - v t on it (linear: the restriction along the row is exact, the speed is v)
void views() {
  std::printf("(e) the space-time views by their faces' names\n");
  const std::int64_t NX = 11, NY = 5, NT = 6, n = NX * NY;
  const double dt = 0.5, speed = 3.0;
  std::vector<double> positions;
  for (std::int64_t y = 0; y < NY; ++y)
    for (std::int64_t x = 0; x < NX; ++x) positions.insert(positions.end(), {double(x), double(y), 0.0});
  std::vector<std::int32_t> faces;
  const auto at = [&](std::int64_t x, std::int64_t y) { return static_cast<std::int32_t>(y * NX + x); };
  for (std::int64_t y = 0; y + 1 < NY; ++y)
    for (std::int64_t x = 0; x + 1 < NX; ++x) faces.insert(faces.end(), {at(x, y), at(x + 1, y), at(x + 1, y + 1), at(x, y), at(x + 1, y + 1), at(x, y + 1)});
  const auto F = static_cast<std::int64_t>(faces.size() / 3);
  const auto patch = cl::Manifold::surface(cl::memory_source(std::vector<double>(positions), {n, 3}), cl::memory_source(std::vector<std::int32_t>(faces), {F, 3}), "patch", nullptr, Json(),
                                           Json{{"name", "patch"}, {"unit", "mm"}});
  const auto time = cl::Manifold::line(NT, dt, "s", 0, "time", "time");
  const auto on_time = cl::product({patch, time});
  std::vector<double> wave(static_cast<std::size_t>(n * NT));
  for (std::int64_t t = 0; t < NT; ++t)
    for (std::int64_t v = 0; v < n; ++v) wave[static_cast<std::size_t>(v + n * t)] = positions[3 * v] - speed * t * dt;
  const auto field = cl::Field::made(on_time, cl::memory_source(std::move(wave), {n * NT}), "wave", "scalar", "a.u.");
  Session session;
  for (const auto& o : std::vector<std::shared_ptr<cl::Instance>>{patch, time, on_time, field}) session.put_made(o);

  const Operation along = session.run("restrict_to_path", {{"field", field->id()}, {"from", at(0, 2)}, {"to", at(NX - 1, 2)}, {"spacing", 0.5}});
  CHECK(along.applied());
  if (!along.applied()) { std::printf("  %s\n", along.result.c_str()); return; }
  const auto made = [&](const char* role) { return session.object(along.arguments["made"][role].get<std::string>()); };
  const auto arclength = values_of<double>(made("arclength")), restricted = values_of<double>(made("restricted"));
  const auto N = static_cast<std::int64_t>(arclength.size());
  double worst = 0;
  for (std::int64_t t = 0; t < NT; ++t)
    for (std::int64_t i = 0; i < N; ++i) worst = std::max(worst, std::abs(restricted[static_cast<std::size_t>(i + N * t)] - (arclength[static_cast<std::size_t>(i)] - speed * t * dt)));
  const auto speed_field = std::dynamic_pointer_cast<cl::Field>(made("speed"));
  std::printf("  restricted field differs from x - v t by %.2e; speed %.12g\n", worst, values_of<double>(speed_field)[0]);
  CHECK(N == 2 * (NX - 1) + 1 && worst < 1e-12 && std::abs(values_of<double>(speed_field)[0] - speed) < 1e-9);
  CHECK(speed_field->property("unit") == "mm/s");
  CHECK(std::dynamic_pointer_cast<cl::Field>(made("arclength"))->property("unit") == "mm");
  CHECK(std::dynamic_pointer_cast<cl::Field>(made("restricted"))->property("unit") == "a.u.");
  // the restricted field lies on the product of the MADE path and the read line
  const auto product = std::get<std::shared_ptr<cl::Manifold>>(std::dynamic_pointer_cast<cl::Field>(made("restricted"))->relation("manifold"));
  const auto factors = cl::factor(product);
  CHECK(factors.size() == 2 && factors[0]->id() == along.arguments["made"]["path"].get<std::string>() && factors[1]->id() == time->id());
  // a complex field's phase is in rad; the same inputs, the same ids
  std::vector<std::complex<double>> phasor(static_cast<std::size_t>(n * NT));
  for (std::int64_t t = 0; t < NT; ++t)
    for (std::int64_t v = 0; v < n; ++v) phasor[static_cast<std::size_t>(v + n * t)] = std::exp(std::complex<double>(0, 0.4 * (positions[3 * v] - speed * t * dt)));
  const auto buffer = std::make_shared<std::vector<std::complex<double>>>(std::move(phasor));
  const auto complex_field = cl::Field::made(on_time, cl::memory_source(buffer, buffer->data(), "complex128", {n * NT}), "phasor", "complex", "a.u.");
  session.put_made(complex_field);
  const Operation phased = session.run("restrict_to_path", {{"field", complex_field->id()}, {"from", at(0, 2)}, {"to", at(NX - 1, 2)}, {"spacing", 0.5}, {"part", "phase"}});
  CHECK(phased.applied() && std::dynamic_pointer_cast<cl::Field>(session.object(phased.arguments["made"]["restricted"].get<std::string>()))->property("unit") == "rad");
  CHECK(session.run("restrict_to_path", {{"field", field->id()}, {"from", at(0, 2)}, {"to", at(NX - 1, 2)}, {"spacing", 0.5}}).arguments["made"] == along.arguments["made"]);

  // the seed's row from draws: one draw, so the coherence is 1 and the power the squared amplitude, in the draws' unit squared
  std::vector<std::complex<double>> draw(static_cast<std::size_t>(n));
  for (std::int64_t v = 0; v < n; ++v) draw[static_cast<std::size_t>(v)] = 2.0 * std::exp(std::complex<double>(0, 0.1 * positions[3 * v]));
  const auto drawn = std::make_shared<std::vector<std::complex<double>>>(std::move(draw));
  const auto draws = cl::Field::made(patch, cl::memory_source(drawn, drawn->data(), "complex128", {n}), "draws", "complex", "a.u.");
  session.put_made(draws);
  const Operation row = session.run("seed_row", {{"draws", draws->id()}, {"seed", 0}, {"frequency", 2.0}});
  CHECK(row.applied());
  if (row.applied()) {
    const auto lag = values_of<double>(session.object(row.arguments["made"]["lag"].get<std::string>()));
    const auto power = std::dynamic_pointer_cast<cl::Field>(session.object(row.arguments["made"]["power"].get<std::string>()));
    CHECK(power->property("unit") == "a.u.^2" && std::abs(values_of<double>(power)[3] - 4.0) < 1e-12);
    CHECK(std::abs(lag[3] - 0.1 * positions[3 * 3] / (2 * M_PI * 2.0)) < 1e-12);   // arg C(x, seed) / (2 pi f), the phase 0.1 x ahead
  }

  // the chart: two channels, in the surface's unit
  const Operation chart = session.run("log_map", {{"surface", patch->id()}, {"centre", at(5, 2)}, {"mesh", "embedded"}});
  CHECK(chart.applied());
  if (chart.applied()) {
    const auto f = std::dynamic_pointer_cast<cl::Field>(session.object(chart.arguments["made"]["chart"].get<std::string>()));
    CHECK(f->property("value_type") == "vector2" && f->property("unit") == "mm" && f->array("values")->shape() == std::vector<std::int64_t>({n, 2}));
  }
}

// the made ids: derived from the row, the reads and the stated parameters (the same step, the same ids; another parameter, other ids)
void derived_ids() {
  std::printf("made ids derived\n");
  Step a;
  a.operation = "L-C04";
  a.function = "noise_field";
  a.inputs = {{"manifold", "m"}};
  a.params = Json{{"seed", 3}, {"distribution", "normal"}};
  Step b = a;
  b.params["mean"] = 0;   // stated as its fallback: the same step
  Step c2 = a;
  c2.params["seed"] = 4;
  const auto& signature = dispatch::signature_of(a);
  CHECK(dispatch::made_ids(signature, a) == dispatch::made_ids(signature, b));
  CHECK(dispatch::made_ids(signature, a) != dispatch::made_ids(signature, c2));
}
}  // namespace

int main() {
  conduction();
  tetrahedron();
  mode_power();
  sphere_fit();
  views();
  derived_ids();
  if (failures == 0) std::printf("PASS test_generic_route\n");
  else std::printf("FAIL test_generic_route (%d)\n", failures);
  return failures == 0 ? 0 : 1;
}
