// ONE COMPOSITION FROM THE LIBRARY, END TO END (nxr/session/describe.h): every step is an operation of the operations library named by its id, the session checks
// it on attributes (check_fits), describes it (describe) and the C++ engine runs it. Steps give objects of any class; later steps read them by id. Synthetic only:
//   the sphere     L-M27 icosahedral_subdivision (3 subdivisions: 642 vertices) -> L-M06 assembleDECOperators (its intrinsic triangulation, d0, d1, the stars,
//                  the Laplacian) -> L-M01 hodgeDiracEigensolve (the line of modes, eigenvalues, kinds, the stacked stars, the eigenvectors Operator line -> cells
//                  0+1+2) -> an expression z on the triangulation -> L-B05 modeAnalysis, L-M13 gain (heat), L-B05 modeSynthesis, applied to z as ONE operator
//                  (composed first: a low-rank pair, fewer numbers than the product). Checks: the eigenvalues are 2 (6 times), 6 (10), 12 (14) on the unit
//                  sphere; the result against exp(-2 t) z, and against the heat projector written from the stored eigenvectors; a wrong connection refused
//                  naming its operator; each array listed once by id
//   the lattice    an expression (a plane wave) on a lattice -> L-B01 forward (its half spectrum on the lattice's frequencies: one bin) -> L-B01 inverse (back)
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <functional>
#include <set>
#include <string>
#include <vector>

#include "nxr/io/classes/classes.h"
#include "nxr/io/uuid.h"
#include "nxr/session/describe.h"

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
    std::printf("  refused: %s\n", e.what());
    if (!found) std::printf("  (wanted \"%s\")\n", words.c_str());
    return found;
  }
  std::printf("  not refused (wanted \"%s\")\n", words.c_str());
  return false;
}
template <class T>
std::vector<T> values_of(const cl::ArraySource& a) {
  const auto bytes = a.read(std::vector<std::int64_t>(a.shape().size(), 0), a.shape());
  std::vector<T> v(bytes.size() / sizeof(T));
  std::memcpy(v.data(), bytes.data(), bytes.size());
  return v;
}
template <class T>
std::shared_ptr<T> held_as(const std::map<std::string, std::shared_ptr<cl::Instance>>& out, const std::string& id) {
  const auto it = out.find(id);
  return it == out.end() ? nullptr : std::dynamic_pointer_cast<T>(it->second);
}
}  // namespace

int main() {
  const std::string sphere = nxr::io::uuid7(), triangulation = nxr::io::uuid7(), line = nxr::io::uuid7(), eigenvalues = nxr::io::uuid7(), kinds = nxr::io::uuid7(),
                    stars = nxr::io::uuid7(), eigenvectors = nxr::io::uuid7(), analysis = nxr::io::uuid7(), synthesis = nxr::io::uuid7(), gain = nxr::io::uuid7(),
                    hodge0 = nxr::io::uuid7();
  const double t = 0.1;
  const int modes = 30;
  Step make_sphere;
  make_sphere.operation = "L-M27";
  make_sphere.params = Json{{"subdivisions", 3}};
  make_sphere.outputs = {{"surface", sphere}};
  make_sphere.name = "unit sphere";
  Step calculus;
  calculus.operation = "L-M06";
  calculus.inputs = {{"surface", sphere}};
  calculus.outputs = {{"triangulation", triangulation}, {"hodge0", hodge0}};
  Step solve;
  solve.operation = "L-M01";
  solve.inputs = {{"surface", sphere}, {"triangulation", triangulation}};
  solve.params = Json{{"modes", 2 * modes}, {"keep", modes}, {"precision", "float64"}};
  solve.outputs = {{"line", line}, {"eigenvalues", eigenvalues}, {"kinds", kinds}, {"stars", stars}, {"eigenvectors", eigenvectors}};
  Step height;
  height.form = "expression";
  height.on = triangulation;
  height.params = Json{{"expression", "z"}};
  height.output = "z";
  Step analyse;
  analyse.operation = "L-B05";
  analyse.function = "modeAnalysis";
  analyse.inputs = {{"modes", eigenvectors}, {"stars", stars}};
  analyse.params = Json{{"rank", 0}};
  analyse.outputs = {{"analysis", analysis}};
  Step synthesise;
  synthesise.operation = "L-B05";
  synthesise.function = "modeSynthesis";
  synthesise.inputs = {{"modes", eigenvectors}};
  synthesise.params = Json{{"rank", 0}};
  synthesise.outputs = {{"synthesis", synthesis}};
  Step heat;
  heat.operation = "L-M13";
  heat.inputs = {{"coordinates", eigenvalues}};
  heat.params = Json{{"shape", "heat"}, {"parameters", Json{{"t", t}}}};
  heat.outputs = {{"gain", gain}};
  Step apply_analysis, apply_gain, apply_synthesis;
  apply_analysis.operator_id = analysis;
  apply_analysis.inputs = {{"x", "z"}};
  apply_analysis.output = "coefficients";
  apply_gain.operator_id = gain;
  apply_gain.inputs = {{"x", "coefficients"}};
  apply_gain.output = "smoothed coefficients";
  apply_synthesis.operator_id = synthesis;
  apply_synthesis.inputs = {{"x", "smoothed coefficients"}};
  apply_synthesis.output = "smoothed";
  const Composition c{{}, {make_sphere, calculus, solve, height, analyse, synthesise, heat, apply_analysis, apply_gain, apply_synthesis},
                      {"smoothed", "z", eigenvalues, kinds, eigenvectors, stars, hodge0, triangulation}, {}};

  // ── CHECKED ON ATTRIBUTES: every object's attributes known before anything runs ──
  const Json fits = check_fits(c);
  std::map<std::string, Json> fit;
  for (const auto& o : fits) fit[o.at("id").get<std::string>()] = o;
  CHECK(fit.count(sphere) && fit[sphere]["class"] == "manifold" && fit[sphere]["count"] == 642 && fit[sphere]["cells"] == Json::array({642, 1920, 1280, nullptr}));
  CHECK(fit.count(eigenvectors) && fit[eigenvectors]["n_rows"] == 642 + 1920 + 1280 && fit[eigenvectors]["n_cols"] == modes &&
        fit[eigenvectors]["to_cells"] == Json::array({0, 1, 2}));
  CHECK(fit.count(analysis) && fit[analysis]["n_rows"] == modes && fit[analysis]["n_cols"] == 642);
  CHECK(fit.count("smoothed") && fit["smoothed"]["manifold"]["id"] == triangulation && fit["smoothed"]["rank"] == 0 && fit["smoothed"]["channels"] == 1);
  std::printf("check_fits: %zu objects; the eigenvectors [%s x %s] from the line of modes to the cells 0+1+2\n", fits.size(), fit[eigenvectors]["n_rows"].dump().c_str(),
              fit[eigenvectors]["n_cols"].dump().c_str());

  // ── DESCRIBED: each array once by id; the six implementations; the analysis, gain and synthesis planned as one operator ──
  const Json d = describe(c).document;
  std::set<std::string> array_ids;
  for (const auto& a : d.at("arrays")) CHECK(array_ids.insert(a.at("id").get<std::string>()).second);
  CHECK(d.at("operations").size() == 6);
  CHECK(d.at("composed").size() == 1 && d.at("composed")[0].at("of") == Json::array({analysis, gain, synthesis}));
  std::printf("describe: %zu arrays, each once; %zu implementations; composed %s\n", array_ids.size(), d.at("operations").size(), d.at("composed").dump().c_str());

  // ── A WRONG CONNECTION: the analysis onto the triangulation's modes applied to a field on the sphere (another manifold), refused naming the operator ──
  {
    Step on_sphere;
    on_sphere.form = "expression";
    on_sphere.on = sphere;
    on_sphere.params = Json{{"expression", "z"}};
    on_sphere.output = "z on the sphere";
    Step wrong;
    wrong.operator_id = analysis;
    wrong.inputs = {{"x", "z on the sphere"}};
    wrong.output = "wrong";
    const Composition bad{{}, {make_sphere, calculus, solve, analyse, on_sphere, wrong}, {"wrong"}, {}};
    CHECK(refused_with([&] { check_fits(bad); }, "operator '" + analysis + "'"));
  }

  // ── RUN on the C++ engine ──
  Json record;
  const auto out = execute(c, &record);
  const auto lambda = held_as<cl::Field>(out, eigenvalues);
  const auto smoothed = held_as<cl::Field>(out, "smoothed");
  const auto z = held_as<cl::Field>(out, "z");
  const auto vectors = held_as<cl::Operator>(out, eigenvectors);
  const auto star_field = held_as<cl::Field>(out, stars);
  CHECK(lambda && smoothed && z && vectors && star_field && held_as<cl::Field>(out, kinds) && held_as<cl::Operator>(out, hodge0) && held_as<cl::Manifold>(out, triangulation));
  if (!lambda || !smoothed || !z || !vectors || !star_field) return 1;
  // the field steps after the implementations ran as ONE operator: the analysis, gain and synthesis composed into a low-rank pair [642 x 30] [30 x 642]
  const Json& last_stage = record.at("stages").back();
  CHECK(last_stage.contains("run") && last_stage["run"]["operators"] == 1 && last_stage["run"]["steps"][0]["form"] == "low_rank");
  std::printf("the analysis, gain and synthesis: %s operator run, as %s\n", last_stage["run"]["operators"].dump().c_str(), last_stage["run"]["steps"][0]["form"].dump().c_str());

  // the eigenvalues lambda = mu^2 of the unit sphere: l (l + 1), l = 1, 2, 3, each 2 (2 l + 1) times (exact and coexact)
  const auto values = values_of<double>(*lambda->array("values"));
  CHECK(static_cast<int>(values.size()) == modes);
  const auto worst_error = [](const std::vector<double>& v, int first, int last, double expected) {
    double worst = 0;
    for (int k = first; k < last && k < static_cast<int>(v.size()); ++k) worst = std::max(worst, std::abs(v[static_cast<std::size_t>(k)] - expected) / expected);
    return worst;
  };
  const double error_1 = worst_error(values, 0, 6, 2.0), error_2 = worst_error(values, 6, 16, 6.0), error_3 = worst_error(values, 16, 30, 12.0);
  std::printf("the eigenvalues: %.6f .. %.6f (6), %.6f .. %.6f (10), %.6f .. %.6f (14); largest relative error l = 1: %.3g, l = 2: %.3g, l = 3: %.3g\n", values[0], values[5],
              values[6], values[15], values[16], values[29], error_1, error_2, error_3);
  // THE DISCRETISATION: at 642 vertices the triangulation's eigenvalues differ from the sphere's by its O(h^2) error (about 2% at l = 3); one subdivision more (h
  // halved) divides it by about four, which shows it is the mesh's and not the composition's
  const double worst = std::max({error_1, error_2, error_3});
  CHECK(worst < 2e-2);
  {
    Step finer = make_sphere;
    finer.params = Json{{"subdivisions", 4}};
    finer.outputs = {{"surface", nxr::io::uuid7()}};
    Step finer_calculus = calculus;
    finer_calculus.inputs = {{"surface", finer.outputs["surface"]}};
    finer_calculus.outputs = {{"triangulation", nxr::io::uuid7()}};
    Step finer_solve = solve;
    finer_solve.inputs = {{"surface", finer.outputs["surface"]}, {"triangulation", finer_calculus.outputs["triangulation"]}};
    finer_solve.outputs = {{"eigenvalues", nxr::io::uuid7()}};
    const auto finer_out = execute(Composition{{}, {finer, finer_calculus, finer_solve}, {finer_solve.outputs["eigenvalues"]}, {}});
    const auto finer_values = values_of<double>(*held_as<cl::Field>(finer_out, finer_solve.outputs["eigenvalues"])->array("values"));
    const double finer_worst = std::max({worst_error(finer_values, 0, 6, 2.0), worst_error(finer_values, 6, 16, 6.0), worst_error(finer_values, 16, 30, 12.0)});
    std::printf("  one subdivision more (2562 vertices): largest relative error %.3g (%.2f times smaller)\n", finer_worst, worst / finer_worst);
    CHECK(finer_worst < worst / 3);
  }

  // the heat gain: against the projector written from the stored eigenvectors (sum over the exact modes of exp(-t lambda) psi psi^T star0 z, psi = sqrt(2) times the
  // vertex rows), and against exp(-2 t) z (z is the l = 1 harmonic on the unit sphere)
  const std::int64_t V = 642;
  const auto zs = values_of<double>(*z->array("values")), result = values_of<double>(*smoothed->array("values")), phi = values_of<double>(*vectors->array("values")),
             star = values_of<double>(*star_field->array("values"));
  std::vector<double> projector(static_cast<std::size_t>(V), 0.0);
  for (int k = 0; k < modes; ++k) {
    double coefficient = 0;
    for (std::int64_t v = 0; v < V; ++v) coefficient += 2.0 * phi[static_cast<std::size_t>(v * modes + k)] * star[static_cast<std::size_t>(v)] * zs[static_cast<std::size_t>(v)];
    for (std::int64_t v = 0; v < V; ++v) projector[static_cast<std::size_t>(v)] += std::exp(-t * values[static_cast<std::size_t>(k)]) * coefficient * phi[static_cast<std::size_t>(v * modes + k)];
  }
  double against_projector = 0, against_exact = 0;
  for (std::int64_t v = 0; v < V; ++v) {
    against_projector = std::max(against_projector, std::abs(result[static_cast<std::size_t>(v)] - projector[static_cast<std::size_t>(v)]));
    against_exact = std::max(against_exact, std::abs(result[static_cast<std::size_t>(v)] - std::exp(-2.0 * t) * zs[static_cast<std::size_t>(v)]));
  }
  std::printf("the heat gain (t = %.2f): largest difference %.3g from the projector on the stored modes, %.3g from exp(-2 t) z\n", t, against_projector, against_exact);
  CHECK(against_projector < 1e-10);
  CHECK(against_exact < 2e-4);   // the mesh's: z is not exactly a mode of the triangulation and its eigenvalue is not exactly 2 (above)

  // ── THE LATTICE: a plane wave, its Fourier transform (one bin), and back ──
  {
    const auto volume = cl::Manifold::volume({1, 16, 16}, {}, {"i", "j", "k"}, "lattice");
    const std::string frequencies = nxr::io::uuid7(), spectrum = nxr::io::uuid7(), back = nxr::io::uuid7();
    Step wave;
    wave.form = "expression";
    wave.on = volume->id();
    wave.params = Json{{"expression", "cos(2 * pi * (3 * j + 2 * k) / 16)"}};
    wave.output = "wave";
    Step forward;
    forward.operation = "L-B01";
    forward.function = "forward";
    forward.inputs = {{"x", "wave"}};
    forward.outputs = {{"frequencies", frequencies}, {"spectrum", spectrum}};
    Step inverse;
    inverse.operation = "L-B01";
    inverse.function = "inverse";
    inverse.inputs = {{"spectrum", spectrum}, {"volume", volume->id()}};
    inverse.outputs = {{"values", back}};
    const Composition lattice{{}, {wave, forward, inverse}, {"wave", frequencies, spectrum, back}, {volume}};
    const Json lattice_fits = check_fits(lattice);
    CHECK(lattice_fits.size() == 5 && lattice_fits[1]["count"] == 16 * 9);   // wave, frequencies, spectrum, the frequency radius (the signature gives it too), back
    const auto run = execute(lattice);
    const auto bins = held_as<cl::Field>(run, spectrum);
    const auto points = held_as<cl::Manifold>(run, frequencies);
    const auto wave_field = held_as<cl::Field>(run, "wave"), back_field = held_as<cl::Field>(run, back);
    CHECK(bins && points && wave_field && back_field);
    if (bins && points && wave_field && back_field) {
      const auto spectrum_values = values_of<std::complex<double>>(*bins->array("values"));
      const auto positions = values_of<double>(*points->array("positions"));
      std::size_t nonzero = 0, at = 0;
      for (std::size_t b = 0; b < spectrum_values.size(); ++b)
        if (std::abs(spectrum_values[b]) > 1e-9) { ++nonzero; at = b; }
      std::printf("the lattice spectrum: %zu nonzero bin of %zu, at (%g, %g, %g) cycles a voxel, value %.12g%+.3gi\n", nonzero, spectrum_values.size(), positions[3 * at],
                  positions[3 * at + 1], positions[3 * at + 2], spectrum_values[at].real(), spectrum_values[at].imag());
      CHECK(nonzero == 1 && positions[3 * at] == 0 && positions[3 * at + 1] == 3.0 / 16 && positions[3 * at + 2] == 2.0 / 16 && std::abs(spectrum_values[at] - 128.0) < 1e-9);
      const auto a = values_of<double>(*wave_field->array("values")), b = values_of<double>(*back_field->array("values"));
      double round_trip = a.size() == b.size() ? 0 : INFINITY;
      for (std::size_t k = 0; k < a.size() && a.size() == b.size(); ++k) round_trip = std::max(round_trip, std::abs(a[k] - b[k]));
      std::printf("forward then inverse: largest difference %.3g over %zu voxels\n", round_trip, a.size());
      CHECK(round_trip < 1e-12);
    }
  }

  std::printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
  return failures ? 1 : 0;
}
