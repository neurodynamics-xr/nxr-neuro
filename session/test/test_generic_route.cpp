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
//   (g) THE SPACE-TIME VIEWS by their faces' names, and what they ask of the route: a field on the product of a surface and a line (L-DR01 restrictToGeodesicPath:
//       its path is made points, its restricted field lies on the product of the MADE path and the read line, which the run makes from them; the units follow
//       their templates: arc length in the positions' unit, the speed in that unit over the line's, a phase in rad); L-P04 seedRowOf (the power's unit from the
//       draws', "a.u.^2"); L-R02 sharpOnNamedEdges; L-M21 logMapChart (a made field of two channels in the surface's unit)
//   (h) A MADE FIELD ON THE CELLS OF A READ FIELD AND A UNIT NAMED BY A READ FIELD'S UNIT: L-M15 expandByLabelling of the codes 0, 1, 2, -1 with the values 10, 20, 30: 10, 20,
//       30 and NaN (exact), on the cells of the codes, in the unit stated; the older face name runs the same implementation
//   (i) THE 10-05 MONTAGE BY ITS FACES' NAMES, L-M23 inionFromLandmarks and tenFivePositions, on a sphere of radius 0.1 m (icosahedral, 3 subdivisions): the inion by the
//       convention lies at the back of the head (0, -R, 0) within the mesh's facet depth, the montage has 345 points, every one on the scalp within that depth, Cz at the
//       top (0, 0, R); a scalp and landmarks in two named coordinate systems are refused
//   (k) THE STRUCTURAL CONNECTOME BY ITS FACES' NAMES (L-ME11, L-M19): two fibers of two points over a surface of four vertices: their ends (a made points manifold),
//       the nearest vertex of each end (a labelling) and its distance, the gate at 100 millimetres (keeps the first fiber: the second's last end lies 0.5 away),
//       the vertex matrix of counts (entries (0,1) and (1,0) of the kept fiber), its weights without smoothing, the pruning, the components (0 and 1 joined: 2, 1, 1;
//       the biggest marked), and the counts over two regions (one-hot memberships): 2 at the first region's diagonal
//   (l) L-M07 pointSetMesh by its face's name: 60 points on a spherical cap (a spiral), every point a vertex of the made surface, its faces exactly the toolbox's
//       own (one boundary loop, Euler characteristic 1)
// The made ids are derived (the same step, the same ids, in two copies).
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "nxr/core/operation.h"
#include "nxr/exterior_calculus/lattice_conduction.h"
#include "nxr/geometry/cell_domains.h"
#include "nxr/geometry/lattice_fill.h"
#include "nxr/geometry/point_set_mesh.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/classes/made_objects.h"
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

// (e) A FIELD KEPT AS ITS PARTS, MADE BY AN EARLIER STEP OF THE SAME COMPOSITION: L-M40 cross_spectrum then L-E14 product_swap then L-M41 diagonal_pullback,
// each reading the parts the step before gave. Draws z_d(x) = a_d e^{i k x} on a line of 7 points: C(x, x) = sum_d |a_d|^2, real (Hermitian: no right draws
// given, the optional part absent when the step runs); with right draws r = i z the pullback is complex: C(x, x) = sum z conj(i z) = -i sum_d |a_d|^2 (the swap keeps the diagonal)
void made_parts() {
  std::printf("(e) made parts read by a later step\n");
  const std::int64_t n = 7, D = 3;
  const auto line = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 1, 2, 3, 4, 5, 6}, {n}), "seven");
  std::vector<std::complex<double>> z(static_cast<std::size_t>(n * D)), r(z.size());
  double total = 0;
  for (std::int64_t d = 0; d < D; ++d) total += (1.0 + d) * (1.0 + d);
  for (std::int64_t x = 0; x < n; ++x)
    for (std::int64_t d = 0; d < D; ++d) {
      z[static_cast<std::size_t>(x * D + d)] = (1.0 + d) * std::exp(std::complex<double>(0, 0.4 * x + d));
      r[static_cast<std::size_t>(x * D + d)] = std::complex<double>(0, 1) * z[static_cast<std::size_t>(x * D + d)];
    }
  const auto field_of = [&](std::vector<std::complex<double>> v, const char* name) {
    auto held = std::make_shared<std::vector<std::complex<double>>>(std::move(v));
    return cl::Field::made(line, cl::memory_source(held, held->data(), "complex128", {n, D}), name, "complex", "", "", 0);
  };
  const auto draws = field_of(z, "draws"), right = field_of(r, "right");
  const auto chain = [&](bool with_right) {
    Step cross, swap, pull;
    cross.operation = "L-M40";
    cross.function = "cross_spectrum";
    cross.inputs = {{"draws", draws->id()}};
    if (with_right) cross.inputs["right_draws"] = right->id();
    const std::string c = nxr::io::uuid7(), swapped = nxr::io::uuid7(), power = nxr::io::uuid7();
    cross.outputs = {{"spectrum", c}};
    swap.operation = "L-E14";
    swap.inputs = {{"spectrum", c}};
    swap.outputs = {{"swapped", swapped}};
    pull.operation = "L-M41";
    pull.inputs = {{"spectrum", swapped}};
    pull.outputs = {{"power", power}};
    const auto out = execute(Composition{{draws, right}, {cross, swap, pull}, {power}, {}});
    return std::dynamic_pointer_cast<cl::Field>(out.at(power));
  };
  const auto hermitian = chain(false);
  const auto real = values_of<double>(hermitian);
  double worst = 0;
  for (const double v : real) worst = std::max(worst, std::abs(v - total));
  std::printf("  Hermitian: %zu values, %s, worst difference from sum |a|^2 %.2e\n", real.size(), hermitian->property("value_type").dump().c_str(), worst);
  CHECK(real.size() == static_cast<std::size_t>(n) && worst < 1e-12 && hermitian->property("value_type") == "scalar");
  // with right draws: the swap keeps the diagonal, C(x, x) = sum z conj(i z) = -i sum |a|^2
  const auto general = chain(true);
  const auto complex = values_of<std::complex<double>>(general);
  double worst_complex = 0;
  for (const auto& v : complex) worst_complex = std::max(worst_complex, std::abs(v - std::complex<double>(0, -total)));
  std::printf("  general: %zu values, %s, worst difference from -i sum |a|^2 %.2e\n", complex.size(), general->property("value_type").dump().c_str(), worst_complex);
  CHECK(complex.size() == static_cast<std::size_t>(n) && worst_complex < 1e-12 && general->property("value_type") == "complex");
}

// (f) A PRODUCT OF MANIFOLDS MADE IN THE COMPOSITION, as a give: L-M40 cross_spectrum then L-M04 standing_patterns, whose members' energies lie on parts x events, two
// manifolds the same step makes. One draw z = a v with v real and a = e^{0.3 i}: C = v v^T (real), its leading pattern v / |v| (largest entry positive), eigenvalue |v|^2, share 1;
// the standing part's energy off the diagonal |v|^4 - sum v_x^4, the travelling part's 0; one member. The product's id is the one io derives from its factors' ids.
void made_product() {
  std::printf("(f) a product of made manifolds as a give\n");
  const std::vector<double> v{1.0, -2.0, 0.5, 3.0, -1.5};
  const auto n = static_cast<std::int64_t>(v.size());
  const auto line = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 1, 2, 3, 4}, {n}), "five");
  auto held = std::make_shared<std::vector<std::complex<double>>>();
  for (const double x : v) held->push_back(std::polar(1.0, 0.3) * x);
  const auto draws = cl::Field::made(line, cl::memory_source(held, held->data(), "complex128", {n, 1}), "one draw", "complex", "", "", 0);
  Step cross, standing;
  cross.operation = "L-M40";
  cross.function = "cross_spectrum";
  cross.inputs = {{"draws", draws->id()}};
  const std::string c = nxr::io::uuid7();
  cross.outputs = {{"spectrum", c}};
  standing.operation = "L-M04";
  standing.function = "standing_patterns";
  standing.inputs = {{"spectrum", c}};
  standing.params = Json{{"count", 1}};
  std::map<std::string, std::string> ids;
  for (const char* role : {"patterns", "eigenvalues", "shares", "energies", "parts", "events", "event_energies"}) ids[role] = nxr::io::uuid7();
  for (const auto& [role, id] : ids) standing.outputs[role] = id;
  const auto out = execute(Composition{{draws}, {cross, standing}, {ids["patterns"], ids["eigenvalues"], ids["shares"], ids["energies"], ids["parts"], ids["events"], ids["event_energies"]}, {}});
  double norm2 = 0, fourth = 0, largest = 0;
  for (const double x : v) norm2 += x * x, fourth += x * x * x * x, largest = std::abs(x) > std::abs(largest) ? x : largest;
  const auto pattern = values_of<double>(out.at(ids["patterns"]));
  double worst = 0;
  for (std::int64_t x = 0; x < n; ++x) worst = std::max(worst, std::abs(pattern[static_cast<std::size_t>(x)] - (largest < 0 ? -1 : 1) * v[static_cast<std::size_t>(x)] / std::sqrt(norm2)));
  const double eigenvalue = values_of<double>(out.at(ids["eigenvalues"]))[0], share = values_of<double>(out.at(ids["shares"]))[0];
  const auto energies = values_of<double>(out.at(ids["energies"])), by_member = values_of<double>(out.at(ids["event_energies"]));
  const auto field = std::dynamic_pointer_cast<cl::Field>(out.at(ids["event_energies"]));
  const cl::Related related = field->relation("manifold");
  const auto on = std::get_if<std::shared_ptr<cl::Manifold>>(&related);
  const std::string expected_id = cl::product_id({ids["parts"], ids["events"]});
  std::printf("  pattern worst %.2e, eigenvalue %.12g (|v|^2 %.12g), share %.12g, energies %.12g %.3g (expected %.12g 0), member energies %zu, on the product %s\n", worst, eigenvalue, norm2,
              share, energies[0], energies[1], norm2 * norm2 - fourth, by_member.size(), on && *on && (*on)->id() == expected_id ? "derived from its factors" : "OTHER");
  CHECK(worst < 1e-12 && std::abs(eigenvalue - norm2) < 1e-12 * norm2 && std::abs(share - 1) < 1e-12);
  CHECK(std::abs(energies[0] - (norm2 * norm2 - fourth)) < 1e-10 * norm2 * norm2 && std::abs(energies[1]) < 1e-12 * norm2 * norm2);
  CHECK(by_member.size() == 2 && std::abs(by_member[0] - energies[0]) < 1e-10 * norm2 * norm2 && std::abs(by_member[1]) < 1e-12 * norm2 * norm2);
  CHECK(on && *on && (*on)->id() == expected_id);
}

// (g) the views on a flat patch of 11 x 5 vertices, a field f(s, t) = x - v t on it (linear: the restriction along the row is exact, the speed is v)
void views() {
  std::printf("(g) the space-time views by their faces' names\n");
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
// (e) a value for each cell from the code of its part
void expand_by_code() {
  std::printf("(h) L-M15 expandByLabelling: a made field on the cells of a read field\n");
  const auto points = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1}, {4, 3}), "four points", Json{{"name", "x"}});
  const auto codes = cl::Field::made(points, cl::memory_source(std::vector<double>{0, 1, 2, -1}, {4}), "codes", "scalar", "");
  Session session;
  session.put_made(points);
  session.put_made(codes);
  const Operation run = session.run("expand_labelling", {{"labelling", codes->id()}, {"values", Json::array({10, 20, 30})}, {"unit", "K"}});
  CHECK(run.applied());
  if (!run.applied()) {
    std::printf("  %s\n", run.result.c_str());
    return;
  }
  const auto made = std::dynamic_pointer_cast<cl::Field>(session.object(run.arguments["made"]["values"].get<std::string>()));
  const auto v = values_of<double>(made);
  CHECK(v.size() == 4 && v[0] == 10 && v[1] == 20 && v[2] == 30 && std::isnan(v[3]));
  CHECK(made->property("unit") == "K" && std::get<std::shared_ptr<cl::Manifold>>(made->relation("manifold"))->id() == points->id());
  const Operation refused = session.run("expand_labelling", {{"labelling", codes->id()}, {"unit", "K"}});
  CHECK(!refused.applied() && refused.result.find("the parameter `values`") != std::string::npos);
}

// (i) the 10-05 montage on a sphere: the inion by the stated convention, then the 345 positions
void montage() {
  std::printf("(i) L-M23 inionFromLandmarks and tenFivePositions on a sphere\n");
  const double radius = 0.1;
  auto domain = nxr::geometry::domain::icosahedral_subdivision(3);
  std::vector<double> positions = domain.points;
  for (auto& x : positions) x *= radius;
  const std::int64_t vertices = static_cast<std::int64_t>(positions.size() / 3), triangles = static_cast<std::int64_t>(domain.faces.size() / 3);
  const auto scalp = cl::Manifold::surface(cl::memory_source(positions, {vertices, 3}), cl::memory_source(std::vector<std::int32_t>(domain.faces.begin(), domain.faces.end()), {triangles, 3}),
                                           "scalp", nullptr, Json(), Json{{"name", "head"}, {"unit", "m"}});
  const auto landmarks = cl::Manifold::points(cl::memory_source(std::vector<double>{0, radius, 0, -radius, 0, 0, radius, 0, 0}, {3, 3}), "landmarks", Json{{"name", "head"}, {"unit", "m"}});
  Session session;
  session.put_made(scalp);
  session.put_made(landmarks);
  const Operation found = session.run("inion_from_landmarks", {{"surface", scalp->id()}, {"landmarks", landmarks->id()}});
  CHECK(found.applied());
  if (!found.applied()) {
    std::printf("  %s\n", found.result.c_str());
    return;
  }
  const auto four = std::dynamic_pointer_cast<cl::Manifold>(session.object(found.arguments["made"]["landmarks_with_inion"].get<std::string>()));
  const auto at = values_of<double>(four, "positions");
  const double depth = radius * (1 - std::cos(0.35));   // the facets of this mesh lie inside the sphere by far less than this
  std::printf("  inion (%.5f, %.5f, %.5f) m; order nasion, inion, LPA, RPA: %zu numbers\n", at.size() == 12 ? at[3] : 0, at.size() == 12 ? at[4] : 0, at.size() == 12 ? at[5] : 0, at.size());
  CHECK(at.size() == 12 && std::abs(at[3]) < depth && std::abs(at[4] + radius) < depth && std::abs(at[5]) < depth);
  CHECK(at[0] == 0 && at[1] == radius && at[6] == -radius && at[9] == radius);
  const Operation placed = session.run("eeg_montage_1005", {{"surface", scalp->id()}, {"landmarks", four->id()}});
  CHECK(placed.applied());
  if (!placed.applied()) {
    std::printf("  %s\n", placed.result.c_str());
    return;
  }
  const auto montage_points = std::dynamic_pointer_cast<cl::Manifold>(session.object(placed.arguments["made"]["positions"].get<std::string>()));
  const auto p = values_of<double>(montage_points, "positions");
  double worst = 0, top = 1;
  for (std::size_t k = 0; k + 2 < p.size(); k += 3) {
    const double r = std::sqrt(p[k] * p[k] + p[k + 1] * p[k + 1] + p[k + 2] * p[k + 2]);
    worst = std::max(worst, std::abs(r - radius));
    top = std::min(top, std::sqrt(p[k] * p[k] + p[k + 1] * p[k + 1]));   // the point nearest the vertical axis
  }
  std::printf("  %zu positions; farthest from the sphere %.2e m (facet depth bound %.2e); nearest to the vertical axis %.2e m\n", p.size() / 3, worst, depth, top);
  CHECK(p.size() == 345 * 3 && worst <= depth && top < depth);
  // a scalp and landmarks that name two systems
  const auto elsewhere = cl::Manifold::points(cl::memory_source(std::vector<double>{0, radius, 0, -radius, 0, 0, radius, 0, 0}, {3, 3}), "landmarks elsewhere", Json{{"name", "mri"}, {"unit", "m"}});
  session.put_made(elsewhere);
  const Operation refused = session.run("inion_from_landmarks", {{"surface", scalp->id()}, {"landmarks", elsewhere->id()}});
  CHECK(!refused.applied() && refused.result.find("one system") != std::string::npos);
  if (refused.applied()) std::printf("  not refused\n");
}

// (j) L-B05 modeAnalysisOfComponents (face spectral.mode_analysis): the exact modes' analysis rows composed with a source operator of three values a vertex. The
// source reads the x component of a vertex field (row 3v of the identity), so component 0's block is the analysis rows R and the other blocks are 0 (exact); the
// constant's row applied to the constant field is sqrt(area) (unit mass norm: R_0 = M 1 / sqrt(area))
void mode_analysis_components() {
  std::printf("(j) L-B05 modeAnalysisOfComponents on a sphere's modes\n");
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
  std::vector<double> pick(static_cast<std::size_t>(3 * V * V), 0.0);
  for (std::int64_t v = 0; v < V; ++v) pick[static_cast<std::size_t>(3 * v * V + v)] = 1;
  const auto components = cl::Manifold::points(cl::memory_source(std::vector<double>(static_cast<std::size_t>(3 * V), 0.0), {3 * V}), "three values a vertex");
  const auto source = cl::Operator::made(surface, components, cl::memory_source(std::move(pick), {3 * V, V}), "x component");
  Step analysis;
  analysis.operation = "L-B05";
  analysis.function = "modeAnalysisOfComponents";
  analysis.params = Json{{"modes", "exact_and_constant"}, {"normalisation", "unit_mass"}};
  analysis.inputs = {{"eigenvectors", eigenvectors}, {"eigenvalues", eigenvalues}, {"kinds", kinds}, {"mass", hodge0}, {"source", source->id()}};
  const std::string modes = nxr::io::uuid7(), rows = nxr::io::uuid7();
  analysis.outputs = {{"modes", modes}, {"analysis", rows}};
  const auto out = execute(Composition{{}, {analysis}, {modes, rows}, {made.at(eigenvectors), made.at(eigenvalues), made.at(kinds), made.at(hodge0), source}});
  const auto values = values_of<double>(out.at(rows));
  const auto mass = values_of<double>(made.at(hodge0), "data");
  double area = 0;
  for (const double m : mass) area += m;
  const std::int64_t total = static_cast<std::int64_t>(values.size()) / V;
  const std::int64_t per_component = total / 3;
  double constant_applied = 0, other_components = 0;
  for (std::int64_t v = 0; v < V; ++v) constant_applied += values[static_cast<std::size_t>(v)];
  for (std::int64_t r = per_component; r < total; ++r)
    for (std::int64_t v = 0; v < V; ++v) other_components = std::max(other_components, std::abs(values[static_cast<std::size_t>(r * V + v)]));
  std::printf("  %lld rows (3 x %lld modes); constant row on the constant field %.15g against sqrt(area) %.15g; largest y, z entry %.3e\n", static_cast<long long>(total),
              static_cast<long long>(per_component), constant_applied, std::sqrt(area), other_components);
  CHECK(total == 3 * per_component && per_component > 1);
  CHECK(std::abs(constant_applied - std::sqrt(area)) <= 1e-10 * std::sqrt(area) && other_components == 0);
  CHECK(*std::dynamic_pointer_cast<cl::Manifold>(out.at(modes))->cells(0) == total);
}

// (k) the structural connectome, each step by its face's name, each made object read by the next
void connectome() {
  std::printf("(k) L-ME11 / L-M19: the structural connectome by faces' names\n");
  const auto surface = cl::Manifold::surface(cl::memory_source(std::vector<double>{0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0}, {4, 3}), cl::memory_source(std::vector<std::int64_t>{0, 1, 2, 1, 3, 2}, {2, 3}), "cortex");
  const auto fibre_points = cl::Manifold::points(cl::memory_source(std::vector<double>{0.05, 0, 0, 0.95, 0.02, 0, 0.02, 0.98, 0, 1, 1, 0.5}, {4, 3}), "fibre points");
  const auto fibers = cl::Field::made(fibre_points, cl::memory_source(std::vector<double>{0.05, 0, 0, 0.95, 0.02, 0, 0.02, 0.98, 0, 1, 1, 0.5}, {4, 3}), "fibers", "vector3", "");
  const auto label = cl::Field::labelling(surface, cl::memory_source(std::vector<std::int32_t>{0, 0, 1, 1}, {4}), {"first", "second"}, 0, "regions");
  Session session;
  for (const auto& object : std::vector<std::shared_ptr<cl::Instance>>{surface, fibre_points, fibers, label}) session.put_made(object);
  const auto made = [&](const Operation& run, const char* role) {
    if (!run.applied()) std::printf("  %s\n", run.result.c_str());
    CHECK(run.applied());
    return run.applied() ? run.arguments["made"][role].get<std::string>() : std::string();
  };
  const auto ends = made(session.run("fiber_ends", {{"fibers", fibers->id()}, {"points_per_fiber", 2}}), "ends");
  if (ends.empty()) return;
  const auto lengths = made(session.run("fiber_lengths", {{"fibers", fibers->id()}, {"points_per_fiber", 2}}), "lengths");
  if (!lengths.empty()) {
    const auto l = values_of<double>(session.object(lengths));
    CHECK(l.size() == 2 && std::abs(l[0] - std::sqrt(0.9 * 0.9 + 0.02 * 0.02)) < 1e-12 && std::abs(l[1] - std::sqrt(0.98 * 0.98 + 0.02 * 0.02 + 0.5 * 0.5)) < 1e-12);
  }
  const auto nearest = session.run("nearest_vertex", {{"points", ends}, {"positions", surface->id()}});
  const auto vertex = made(nearest, "vertex"), distance = made(nearest, "distance");
  const auto gate = session.run("end_gate", {{"distance", distance}, {"max_end_distance_mm", 100}});
  const auto keep = made(gate, "keep");
  if (vertex.empty() || keep.empty()) return;
  const auto codes = integers_of(session.object(vertex), "values");
  CHECK(codes == std::vector<std::int64_t>({0, 2, 1, 3}));   // block order: the first ends (vertices 0 and 2), then the last ends (1 and 3)
  CHECK(integers_of(session.object(keep), "values") == std::vector<std::int64_t>({1, 0}));
  const auto vertex_counts = session.run("end_connectome", {{"end_vertex", vertex}, {"keep", keep}, {"surface", surface->id()}});
  const auto counts = made(vertex_counts, "fiber_counts");
  CHECK(dense_of(session.object(counts), 4) == std::vector<std::vector<double>>({{0, 1, 0, 0}, {1, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}}));
  const auto weights = made(session.run("connection_weights", {{"fiber_counts", counts}, {"smooth_hops", 0}}), "connection_weights");
  CHECK(dense_of(session.object(weights), 4) == dense_of(session.object(counts), 4));
  const auto pruned = made(session.run("prune_below", {{"connection_weights", weights}}), "pruned");
  const auto components = session.run("largest_component", {{"connection_weights", pruned}});
  const auto component = made(components, "component"), largest = made(components, "largest");
  if (component.empty()) return;
  CHECK(integers_of(session.object(component), "values") == std::vector<std::int64_t>({0, 0, 1, 2}));
  CHECK(integers_of(session.object(largest), "values") == std::vector<std::int64_t>({1, 1, 0, 0}));
  const auto smooth = session.run("smooth_memberships", {{"surface", surface->id()}, {"label", label->id()}, {"hops", 0}});
  const auto memberships = made(smooth, "memberships");
  if (memberships.empty()) return;
  const auto partition = made(session.run("partition_counts", {{"end_vertex", vertex}, {"keep", keep}, {"memberships", memberships}}), "counts");
  CHECK(dense_of(session.object(partition), 2) == std::vector<std::vector<double>>({{2, 0}, {0, 0}}));
}

// (l) the triangles of a point set on a cap
void point_set_mesh() {
  std::printf("(l) L-M07 pointSetMesh: a cap's points as the vertices of a made surface\n");
  std::vector<double> at;
  const int n = 60;
  for (int k = 0; k < n; ++k) {
    const double z = 1 - 0.5 * (k + 0.5) / n, r = std::sqrt(1 - z * z), phi = k * 2.399963229728653;
    at.insert(at.end(), {r * std::cos(phi), r * std::sin(phi), z});
  }
  const auto points = cl::Manifold::points(cl::memory_source(at, {n, 3}), "cap");
  Session session;
  session.put_made(points);
  const Operation run = session.run("point_set_mesh", {{"points", points->id()}, {"cut", 2.0}, {"pole", Json::array({0, 0, 1})}, {"orientation", "outward"}, {"repair_passes", 20}});
  CHECK(run.applied());
  if (!run.applied()) {
    std::printf("  %s\n", run.result.c_str());
    return;
  }
  const auto made = std::dynamic_pointer_cast<cl::Manifold>(session.object(run.arguments["made"]["surface"].get<std::string>()));
  const auto direct = nxr::geometry::pointset::pointSetMesh(at);
  const auto faces = integers_of(made, "faces");
  CHECK(faces.size() == direct.faces.size() && std::equal(faces.begin(), faces.end(), direct.faces.begin()));
  CHECK(direct.boundary_loops == 1 && direct.euler_characteristic == 1);
  CHECK(values_of<double>(made, "positions") == at);
}

// (m) A TABLE OF MEMBERS x FEATURES, a field on the product of two manifolds (the first factor fastest), through a made line and made products: L-M04
// principal_components of four members (-3, 0), (-1, 0), (1, 0), (3, 0): the first component (1, 0) on the made components x features product, the scores the
// members' x on members x components, the singular value sqrt(20) on the made components line; the mean (0, 0) on the features
void principal_components() {
  std::printf("(m) principal components of a table on members x features\n");
  const auto members = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 1, 2, 3}, {4}), "members");
  const auto features = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 1}, {2}), "features");
  const auto product = cl::product({members, features});
  auto held = std::make_shared<std::vector<double>>(std::vector<double>{-3, -1, 1, 3, 0, 0, 0, 0});
  const auto table = cl::Field::made(product, cl::memory_source(held, held->data(), "float64", {8}), "table", "scalar", "", "", 0);
  Step step;
  step.operation = "L-M04";
  step.function = "principal_components";
  step.inputs = {{"members", members->id()}, {"features", features->id()}, {"table", table->id()}};
  step.params = Json{{"scale", "none"}};
  std::map<std::string, std::string> ids;
  for (const char* role : {"component_axis", "components", "scores", "singular_values", "explained_variance", "explained_variance_ratio", "mean", "divisor"}) ids[role] = nxr::io::uuid7();
  for (const auto& [role, id] : ids) step.outputs[role] = id;
  const auto out = execute(Composition{{table}, {step}, {ids["components"], ids["scores"], ids["singular_values"], ids["mean"], ids["component_axis"]}, {members, features}});
  const auto components = values_of<double>(out.at(ids["components"])), scores = values_of<double>(out.at(ids["scores"])), singular = values_of<double>(out.at(ids["singular_values"]));
  const auto axis = std::dynamic_pointer_cast<cl::Manifold>(out.at(ids["component_axis"]));
  const auto on = std::get<std::shared_ptr<cl::Manifold>>(std::dynamic_pointer_cast<cl::Field>(out.at(ids["components"]))->relation("manifold"));
  std::printf("  %zu component values, %zu scores, singular value %.12g (sqrt 20 = %.12g), components on %s\n", components.size(), scores.size(), singular[0], std::sqrt(20.0),
              on->id() == cl::product_id({axis->id(), features->id()}) ? "the derived product" : "OTHER");
  CHECK(std::abs(components[0] - 1) < 1e-12 && std::abs(singular[0] - std::sqrt(20.0)) < 1e-12 && scores.size() >= 4);
  CHECK(std::abs(scores[0] + 3) < 1e-12 && std::abs(scores[3] - 3) < 1e-12);
  CHECK(on->id() == cl::product_id({axis->id(), features->id()}));
  CHECK(std::abs(values_of<double>(out.at(ids["mean"]))[0]) < 1e-12);
}
}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  conduction();
  tetrahedron();
  mode_power();
  sphere_fit();
  made_parts();
  made_product();
  views();
  derived_ids();
  expand_by_code();
  montage();
  mode_analysis_components();
  connectome();
  point_set_mesh();
  principal_components();
  if (failures == 0) std::printf("PASS test_generic_route\n");
  else std::printf("FAIL test_generic_route (%d)\n", failures);
  return failures == 0 ? 0 : 1;
}
