// THE ROUTE'S PRODUCTS (lane route-products): what the generic route gives and reads on graphs, products and statistics, each by a face's name through the session,
// each against a closed form. Synthetic only.
//   (a) A GRAPH MANIFOLD (io's Manifold::graph) read by a step: L-M01 graphHodgeDirac (face graph_hodge_dirac_eigensolve) on a path of three vertices (unit weights:
//       the Laplacian's eigenvalues 0, 1, 3: two exact modes, mu = 1 and sqrt 3, no cycle) and on a triangle (0, 3, 3: one cycle mode at mu = 0, then two exact
//       modes at sqrt 3): the made line at mu, the eigenvalues mu^2; each mode's mixed form has unit norm; the same step gives the same ids in two copies
//   (b) MADE MANIFOLDS IO DERIVES (kinds slice and factor) and a record read from an attribute when planned: L-M14 sliceOfVolume as the first step of a
//       composition, its made restriction applied by the next step to a field on the volume: the values are the volume's at the fixed index (direct indexing,
//       exact); the slice and its lines have io's ids (Manifold::slice's); a step that names another id for the slice is refused when planned
//   (c) L-T01 filterGainOnLine (face filter_gain): a notch's gain on a given frequency line (its spacing and origin stated by the plan): the same numbers as the
//       compute function on the same design (the rate the spacing times the transform's length), no gain at the notch; a design reaching past the overlap is refused
//   (d) lane route-products-2. A CROSS-SPECTRUM ON A PRODUCT read with its frequency line's points as an array, and STATISTICS GIVEN ON PRODUCTS of made members:
//       L-ME06 speedSpectrumOfModes (face speed_spectrum) on a cross-spectrum on modes x modes x frequency: the same numbers as speedspectrum::compute on the
//       same bins above 0 Hz (exact equality); each statistic lies on the product of the made members (first factor fastest); a field whose third factor
//       is no line is refused when planned (it offers no coordinates)
//   (e) lane route-products-2. L-ME06 quadraturePlanesOfBands (face source_planes) on a cross-spectrum on M x M x bands through a dense map: band 0 is a a^H with
//       a = (1, -i) (C(0, 1) = i): quadrature fraction 1/sqrt 2, rank 1, energy 1 a cell, one pair of sigma 1 and share 1 (orthonormal patterns, Im C = sigma (p q^T -
//       q p^T)), its second slot NaN; band 1 is real: fraction 0, no pair (NaN slots)
//   (f) lane route-products-2. L-M16 mapDrawsOfPieces (face apply_to_spectra): a recording's spectrum (recording_spectrum, one draw a piece) mapped by a dense
//       [3 x 2] map: every draw is the map times the stored draw (to float rounding), the mapped field lies on map.to x map.to x frequency and keeps the
//       partition, so the shared filterbank analysis runs over it; L-M41 diagonalOfPieces (face spectrum_power) of the mapped spectrum: each target's power a bin,
//       summed over the pieces, equals the sum over the draws of |O x|^2 (to float rounding)
//   (g) lane route-products-2. STORED TIME CELLS AS A FIELD ON A PRODUCT (elements x tiles x groups, the measures its channels): L-ME26 signFlipOfCells (face
//       sign_flip_consistency): two groups, cells of 1 and 2 tiles, the tile line starting 1 tile from 0 (the 2-tile cells aligned at even tiles: the first and
//       last tiles left out); the same numbers as statistics::signFlipConsistency on the cells rolled up by hand, the signs drawn in the groups' order
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "nxr/io/classes/classes.h"
#include "nxr/signal/filters.h"
#include "nxr/signal/graphfilterbank.h"
#include "nxr/signal/speedspectrum.h"
#include "nxr/signal/timefilterbank.h"
#include "nxr/statistics/sign_flip.h"
#include "nxr/session/describe.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
using nxr::io::Json;
using namespace nxr::session;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {
template <class T>
std::vector<T> values_of(const std::shared_ptr<cl::Instance>& object, const std::string& array = "values") {
  const auto node = std::dynamic_pointer_cast<cl::Node>(object);
  const auto source = node->array(array);
  const auto bytes = source->read(std::vector<std::int64_t>(source->shape().size(), 0), source->shape());
  std::vector<T> v(bytes.size() / sizeof(T));
  std::memcpy(v.data(), bytes.data(), bytes.size());
  return v;
}
std::vector<std::int64_t> integers_of(const std::shared_ptr<cl::Instance>& object, const std::string& array = "values") {
  const auto node = std::dynamic_pointer_cast<cl::Node>(object);
  if (node->array(array)->dtype() == "int32") {
    const auto v = values_of<std::int32_t>(object, array);
    return {v.begin(), v.end()};
  }
  return values_of<std::int64_t>(object, array);
}
std::string made_of(const Operation& run, const char* role) {
  if (!run.applied()) std::printf("  %s\n", run.result.c_str());
  CHECK(run.applied());
  return run.applied() && run.arguments["made"].contains(role) ? run.arguments["made"][role].get<std::string>() : std::string();
}

// (a) the Hodge-Dirac modes of a graph read by a step
void graph_modes() {
  std::printf("(a) L-M01 graphHodgeDirac on a graph manifold (io's Manifold::graph)\n");
  struct Case {
    const char* name;
    std::vector<double> positions;
    std::vector<std::int32_t> edges;
    std::vector<double> mu;
    std::vector<std::int64_t> kinds;
  };
  const double root3 = std::sqrt(3.0);
  const std::vector<Case> cases{{"path", {0, 0, 0, 1, 0, 0, 2, 0, 0}, {0, 1, 1, 2}, {1, root3}, {0, 0}},
                                {"triangle", {0, 0, 0, 1, 0, 0, 0, 1, 0}, {0, 1, 1, 2, 2, 0}, {0, root3, root3}, {1, 0, 0}}};
  for (const auto& c : cases) {
    const std::int64_t n = static_cast<std::int64_t>(c.positions.size() / 3), m = static_cast<std::int64_t>(c.edges.size() / 2);
    const auto graph = cl::Manifold::graph(cl::memory_source(c.positions, {n, 3}), cl::memory_source(c.edges, {m, 2}), c.name);
    const auto area = cl::Field::made(graph, cl::memory_source(std::vector<double>(static_cast<std::size_t>(n), 1.0), {n}), "area", "scalar", "");
    const auto conductance = cl::Field::made(graph, cl::memory_source(std::vector<double>(static_cast<std::size_t>(m), 1.0), {m}), "conductance", "scalar", "", "", 1);
    const Json arguments{{"graph", graph->id()}, {"area", area->id()}, {"conductance", conductance->id()}, {"null_tolerance", 1e-9}};
    Session session, other;
    for (Session* s : {&session, &other})
      for (const auto& o : std::vector<std::shared_ptr<cl::Instance>>{graph, area, conductance}) s->put_made(o);
    const Operation run = session.run("graph_hodge_dirac_eigensolve", arguments);
    const std::string line = made_of(run, "line"), eigenvalues = made_of(run, "eigenvalues"), kinds = made_of(run, "kinds"), eigenvectors = made_of(run, "eigenvectors");
    if (line.empty() || eigenvalues.empty() || kinds.empty() || eigenvectors.empty()) continue;
    const auto mu = values_of<double>(session.object(line), "positions"), lambda = values_of<double>(session.object(eigenvalues));   // the line at mu, the eigenvalues mu^2
    CHECK(mu.size() == c.mu.size() && lambda.size() == c.mu.size());
    for (std::size_t k = 0; k < mu.size() && k < c.mu.size() && k < lambda.size(); ++k) CHECK(std::abs(mu[k] - c.mu[k]) < 1e-9 && std::abs(lambda[k] - c.mu[k] * c.mu[k]) < 1e-9);
    CHECK(integers_of(session.object(kinds)) == c.kinds);
    const auto forms = values_of<double>(session.object(eigenvectors));
    const std::size_t rows = static_cast<std::size_t>(n + m), modes = c.mu.size();
    CHECK(forms.size() == rows * modes);
    for (std::size_t k = 0; k < modes && forms.size() == rows * modes; ++k) {
      double norm = 0;
      for (std::size_t r = 0; r < rows; ++r) norm += forms[r * modes + k] * forms[r * modes + k];
      CHECK(std::abs(norm - 1) < 1e-9);
    }
    const Operation again = other.run("graph_hodge_dirac_eigensolve", arguments);
    CHECK(again.applied() && again.arguments["made"] == run.arguments["made"]);
  }
}
// (b) a volume's slice made by a step, its restriction applied by the next
void io_derived_slice() {
  std::printf("(b) L-M14 sliceOfVolume: io's slice, its lines and the restriction, applied in the same composition\n");
  const auto volume = cl::Manifold::volume({3, 2, 4}, {}, {"i", "j", "k"}, "box");
  std::vector<double> values(24);
  for (std::size_t c = 0; c < 24; ++c) values[c] = static_cast<double>(c);   // flat index (i 2 + j) 4 + k
  const auto field = cl::Field::made(volume, cl::memory_source(values, {24}), "index", "scalar", "");
  const auto io_slice = cl::Manifold::slice(volume, "j", 1);   // io's own: the same ids the step must take
  Step slice;
  slice.operation = "L-M14";
  slice.function = "sliceOfVolume";
  slice.inputs = {{"volume", volume->id()}};
  slice.params = Json{{"axis", "j"}, {"index", 1}};
  slice.outputs = {{"operator", "restriction at j=1"}};
  Step apply;
  apply.operator_id = "restriction at j=1";
  apply.inputs = {{"x", field->id()}};
  apply.output = "at j=1";
  apply.name = "at j=1";
  Composition c{{field}, {slice, apply}, {"at j=1", io_slice->id()}, {volume}};
  try {
    const auto held = execute(c);
    const auto out = std::dynamic_pointer_cast<cl::Field>(held.at("at j=1"));
    CHECK(out && std::get<std::shared_ptr<cl::Manifold>>(out->relation("manifold"))->id() == io_slice->id());
    if (out) {
      const auto got = values_of<double>(out);
      bool all = got.size() == 12;
      for (std::int64_t i = 0; i < 3 && all; ++i)
        for (std::int64_t k = 0; k < 4; ++k) all = all && got[static_cast<std::size_t>(i * 4 + k)] == values[static_cast<std::size_t>((i * 2 + 1) * 4 + k)];
      CHECK(all);
    }
    CHECK(held.count(io_slice->id()) == 1);
  } catch (const std::exception& e) {
    std::printf("  refused: %s\n", e.what());
    CHECK(false);
  }
  // the lines are the volume's, by io's ids, through the face
  Session session;
  session.put_made(volume);
  const Operation run = session.run("slice", {{"volume", volume->id()}, {"axis", "j"}, {"index", 1}});
  CHECK(made_of(run, "manifold") == io_slice->id() && made_of(run, "first_line") == volume->id() + "#k" && made_of(run, "second_line") == volume->id() + "#i");
  // another id for io's slice is refused when planned
  Step named = slice;
  named.outputs["manifold"] = "a slice of my own";
  bool refused = false;
  try {
    (void)check_fits(Composition{{field}, {named}, {}, {volume}});
  } catch (const std::invalid_argument& e) {
    refused = std::string(e.what()).find("is io's manifold " + io_slice->id()) != std::string::npos;
    if (!refused) std::printf("  refused, but: %s\n", e.what());
  }
  CHECK(refused);
}
// (c) a filter's gain on a frequency line
void filter_gain_on_line() {
  std::printf("(c) L-T01 filterGainOnLine: a notch's gain on a frequency line\n");
  namespace flt = nxr::spectral::filters;
  const std::int64_t transform = 65536;
  const double spacing = 1000.0 / static_cast<double>(transform), origin = 50 - 2 * spacing;
  const auto line = cl::Manifold::line(5, spacing, "Hz", origin, "bins", "frequency");
  Session session;
  session.put_made(line);
  const Operation run = session.run("filter_gain", {{"line", line->id()}, {"kind", "notch"}, {"frequencies", {50}}, {"transform_samples", transform}, {"overlap_samples", 20000}});
  const std::string gain = made_of(run, "gain");
  if (!gain.empty()) {
    flt::FilterOptions o = flt::brainstormFilterOptions(1000);
    o.kind = flt::Kind::Notch;
    o.frequencies = {50};
    const auto want = flt::gainOnLine(flt::design(o), 1000, origin, spacing, 5);
    const auto got = values_of<double>(session.object(gain));
    CHECK(got == want);
    CHECK(got.size() == 5 && std::abs(got[2]) < 1e-9 && got[0] > got[1] && got[1] > got[2] && got[4] > got[3] && got[3] > got[2]);   // falling into the notch from both sides
  }
  const Operation short_overlap = session.run("filter_gain", {{"line", line->id()}, {"kind", "notch"}, {"frequencies", {50}}, {"transform_samples", transform}, {"overlap_samples", 100}});
  CHECK(!short_overlap.applied() && short_overlap.result.find("more than the overlap of 100") != std::string::npos);
}
// (d) a cross-spectrum on a product, its frequency line as an array, statistics on products
void speed_spectrum_on_products() {
  std::printf("(d) L-ME06 speedSpectrumOfModes: a cross-spectrum on modes x modes x frequency, statistics on products of made members\n");
  namespace tb = nxr::spectral::timefilterbank;
  namespace gb = nxr::spectral::graphfilterbank;
  namespace ss = nxr::spectral::speedspectrum;
  const std::int64_t modes = 4, transform = 64, bins = transform / 2 + 1;
  const double rate = 128, spacing = rate / static_cast<double>(transform);
  const std::vector<double> mu{0.5, 1, 2, 3};
  const std::vector<std::int32_t> kind_codes{0, 2, 0, 2};
  const auto mode_line = cl::Manifold::line(modes, 1, "", 0, "modes", "mode");
  const auto frequency = cl::Manifold::line(bins, spacing, "Hz", 0, "bins", "frequency");
  const auto on = cl::product({mode_line, mode_line, frequency});
  // a Hermitian cross-spectrum a bin: two travelling patterns, a(f) a(f)^H + b(f) b(f)^H, first factor fastest
  auto values = std::make_shared<std::vector<std::complex<double>>>(static_cast<std::size_t>(modes * modes * bins));
  ss::ModeSpectra want_spectra;
  std::vector<double> above;
  for (std::int64_t f = 0; f < bins; ++f) {
    Eigen::MatrixXd real_part(modes, modes), imaginary_part(modes, modes);
    for (std::int64_t j = 0; j < modes; ++j)
      for (std::int64_t i = 0; i < modes; ++i) {
        std::complex<double> v = 0;
        for (int pattern = 0; pattern < 2; ++pattern) {
          const auto a = [&](std::int64_t k) { return std::polar(1.0 + 0.1 * static_cast<double>(k + pattern), 0.3 * static_cast<double>(k * (pattern + 1)) + 0.05 * static_cast<double>(f)); };
          v += a(i) * std::conj(a(j));
        }
        (*values)[static_cast<std::size_t>((f * modes + j) * modes + i)] = v;
        real_part(i, j) = v.real();
        imaginary_part(i, j) = v.imag();
      }
    if (f == 0) continue;
    above.push_back(static_cast<double>(f) * spacing);
    want_spectra.S.push_back(real_part);
    want_spectra.Sq.push_back(imaginary_part);
  }
  want_spectra.frequencies = Eigen::Map<const Eigen::VectorXd>(above.data(), static_cast<Eigen::Index>(above.size()));
  const auto spectra = cl::Field::made(on, cl::memory_source(values, values->data(), "complex128", {modes * modes * bins}), "spectra", "complex", "V^2");
  const auto wavenumbers = cl::Field::made(mode_line, cl::memory_source(mu, {modes}), "wavenumbers", "scalar", "rad/mm");
  const auto kinds = cl::Field::labelling(mode_line, cl::memory_source(kind_codes, {modes}), {"exact", "harmonic", "coexact"}, 0, "kinds");
  Session session;
  for (const auto& o : std::vector<std::shared_ptr<cl::Instance>>{spectra, wavenumbers, kinds}) session.put_made(o);
  const Json arguments{{"spectra", spectra->id()}, {"wavenumbers", wavenumbers->id()}, {"mode_kinds", kinds->id()}, {"graph_family", "mexhat"}, {"family", "morlet"},
                       {"gain", 1.0}, {"sides", "analytic"}, {"centres", {8, 16, 32}}, {"speed_bins", 10}, {"transform_samples", transform}};
  const Operation run = session.run("speed_spectrum", arguments);
  const std::string energy = made_of(run, "energy"), histogram = made_of(run, "histogram"), quadrature = made_of(run, "quadrature"), graph_members = made_of(run, "graph_members"),
                    time_members = made_of(run, "time_members"), made_kinds = made_of(run, "kinds"), speeds = made_of(run, "speeds");
  if (energy.empty() || histogram.empty() || quadrature.empty()) return;
  // the compute function on the same design, the same bins
  tb::Design design(tb::Family::Morlet, 1.0, tb::Sides::Analytic);
  design.centres = {8, 16, 32};
  const Eigen::VectorXd modes_mu = Eigen::Map<const Eigen::VectorXd>(mu.data(), modes);
  const gb::GraphFilterbank graph = gb::design(gb::Family::MexHat, gb::Range::fromSpectrum(modes_mu.array().square().matrix()), gb::DesignOptions{});
  ss::Options options;
  options.speedBins = 10;
  const ss::Result want = ss::compute(graph, tb::timeBank(design, static_cast<std::size_t>(transform), rate), modes_mu, {0, 2, 0, 2}, want_spectra, options);
  const std::int64_t parts = static_cast<std::int64_t>(want.parts.size()), graph_count = want.graphCentres.size(), time_count = want.timeCentres.size();
  CHECK(parts == 2);
  CHECK(values_of<double>(session.object(made_kinds), "positions") == std::vector<double>({0, 2}));
  CHECK(values_of<double>(session.object(graph_members), "positions") == std::vector<double>(want.graphCentres.data(), want.graphCentres.data() + graph_count));
  CHECK(values_of<double>(session.object(time_members), "positions") == std::vector<double>(want.timeCentres.data(), want.timeCentres.data() + time_count));
  const auto got_energy = values_of<double>(session.object(energy)), got_histogram = values_of<double>(session.object(histogram)), got_quadrature = values_of<double>(session.object(quadrature));
  CHECK(got_energy.size() == static_cast<std::size_t>(parts * graph_count * time_count) && got_histogram.size() == static_cast<std::size_t>(parts * graph_count * 10));
  bool equal = got_energy.size() == static_cast<std::size_t>(parts * graph_count * time_count) && got_histogram.size() == static_cast<std::size_t>(parts * graph_count * 10);
  for (std::int64_t k = 0; k < parts && equal; ++k)
    for (std::int64_t g = 0; g < graph_count; ++g) {
      for (std::int64_t t = 0; t < time_count; ++t) {
        const std::size_t at = static_cast<std::size_t>((k * graph_count + g) * time_count + t);
        const double q = want.parts[static_cast<std::size_t>(k)].quadrature(g, t);   // NaN where the tile holds nothing
        equal = equal && got_energy[at] == want.parts[static_cast<std::size_t>(k)].tileEnergy(g, t) && (got_quadrature[at] == q || (std::isnan(q) && std::isnan(got_quadrature[at])));
        if (!equal) std::printf("  differs at kind %lld graph %lld time %lld: energy %.17g / %.17g, quadrature %.17g / %.17g\n", static_cast<long long>(k), static_cast<long long>(g),
                                static_cast<long long>(t), got_energy[at], want.parts[static_cast<std::size_t>(k)].tileEnergy(g, t), got_quadrature[at], q);
      }
      for (std::int64_t c = 0; c < 10; ++c) equal = equal && got_histogram[static_cast<std::size_t>((k * graph_count + g) * 10 + c)] == want.parts[static_cast<std::size_t>(k)].histogram(g, c);
    }
  CHECK(equal);
  // each statistic on the product of the made members, the first factor fastest
  const auto energy_field = std::dynamic_pointer_cast<cl::Field>(session.object(energy));
  const auto energy_on = std::get<std::shared_ptr<cl::Manifold>>(energy_field->relation("manifold"));
  const auto factors = cl::factor(energy_on);
  CHECK(factors.size() == 3 && factors[0]->id() == time_members && factors[1]->id() == graph_members && factors[2]->id() == made_kinds);
  const auto histogram_on = std::get<std::shared_ptr<cl::Manifold>>(std::dynamic_pointer_cast<cl::Field>(session.object(histogram))->relation("manifold"));
  CHECK(cl::factor(histogram_on).size() == 3 && cl::factor(histogram_on)[0]->id() == speeds);
  CHECK(energy_field->property("unit") == Json("V^2"));
  // a field whose third factor is no line offers no coordinates: refused when planned
  const auto points = cl::Manifold::points(cl::memory_source(std::vector<double>(static_cast<std::size_t>(3 * bins), 0.0), {bins, 3}), "spread");
  const auto elsewhere = cl::Field::made(cl::product({mode_line, mode_line, points}), cl::memory_source(values, values->data(), "complex128", {modes * modes * bins}), "elsewhere", "complex", "");
  session.put_made(elsewhere);
  Json other = arguments;
  other["spectra"] = elsewhere->id();
  const Operation refused = session.run("speed_spectrum", other);
  CHECK(!refused.applied() && refused.result.find("offers no coordinates") != std::string::npos);
  if (refused.applied() || refused.result.find("offers no coordinates") == std::string::npos) std::printf("  %s\n", refused.result.c_str());
}
// (e) the quadrature planes of a map's bands
void quadrature_planes_of_bands() {
  std::printf("(e) L-ME06 quadraturePlanesOfBands: quadrature planes of a cross-spectrum's bands through a map\n");
  const auto sensors = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 0, 1, 0, 0}, {2, 3}), "two sensors");
  const auto sources = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 1, 1, 0, 1}, {2, 3}), "two sources");
  const auto bands = cl::Manifold::points(cl::memory_source(std::vector<double>{10, 20}, {2}), "bands");
  const auto on = cl::product({sensors, sensors, bands});
  using C = std::complex<double>;
  // first factor fastest: C(i, j, b) at i + 2 j + 4 b
  auto values = std::make_shared<std::vector<C>>(std::vector<C>{C(1, 0), C(0, -1), C(0, 1), C(1, 0), C(2, 0), C(1, 0), C(1, 0), C(2, 0)});
  const auto spectrum = cl::Field::made(on, cl::memory_source(values, values->data(), "complex128", {8}), "band spectrum", "complex", "");
  const auto kernel = cl::Operator::made(sensors, sources, cl::memory_source(std::vector<double>{1, 0, 0, 1}, {2, 2}), "identity map");
  Session session;
  for (const auto& o : std::vector<std::shared_ptr<cl::Instance>>{spectrum, kernel}) session.put_made(o);
  const Operation run = session.run("source_planes", {{"spectrum", spectrum->id()}, {"kernel", kernel->id()}, {"pairs", 2}});
  const std::string energy = made_of(run, "energy"), fraction = made_of(run, "fraction"), rank = made_of(run, "rank"), cumulative = made_of(run, "cumulative_share"),
                    pairs = made_of(run, "pairs"), measures = made_of(run, "pair_measures");
  if (energy.empty() || pairs.empty() || measures.empty()) return;
  const auto near = [](double a, double b) { return std::abs(a - b) < 1e-12; };
  const auto got_fraction = values_of<double>(session.object(fraction)), got_rank = values_of<double>(session.object(rank)), got_energy = values_of<double>(session.object(energy)),
             got_cumulative = values_of<double>(session.object(cumulative)), got_pairs = values_of<double>(session.object(pairs)), got_measures = values_of<double>(session.object(measures));
  CHECK(got_fraction.size() == 2 && near(got_fraction[0], 1 / std::sqrt(2.0)) && near(got_fraction[1], 0));
  CHECK(got_rank.size() == 2 && got_rank[0] == 1);
  CHECK(got_energy.size() == 4 && near(got_energy[0], 1) && near(got_energy[1], 1) && near(got_energy[2], 0) && near(got_energy[3], 0));
  CHECK(got_cumulative.size() == 2 && near(got_cumulative[0], 1));
  // band 0, slot 0: sigma 1, share 1; slot 1 and band 1: NaN
  CHECK(got_measures.size() == 20 && near(got_measures[0], 1) && near(got_measures[1], 1) && std::isnan(got_measures[5]) && std::isnan(got_measures[10]) && std::isnan(got_measures[15]));
  // the pair's patterns: [band][slot][cell][p, q]; Im C(i, j) = sigma (p_i q_j - q_i p_j), orthonormal
  CHECK(got_pairs.size() == 2 * 2 * 2 * 2);
  if (got_pairs.size() == 16) {
    const double p0 = got_pairs[0], q0 = got_pairs[1], p1 = got_pairs[2], q1 = got_pairs[3];
    CHECK(near(p0 * q1 - q0 * p1, 1) && near(p0 * p0 + p1 * p1, 1) && near(q0 * q0 + q1 * q1, 1) && near(p0 * q0 + p1 * q1, 0));
    CHECK(std::isnan(got_pairs[4]) && std::isnan(got_pairs[8]));
  }
  const auto pairs_on = std::get<std::shared_ptr<cl::Manifold>>(std::dynamic_pointer_cast<cl::Field>(session.object(pairs))->relation("manifold"));
  const auto factors = cl::factor(pairs_on);
  CHECK(factors.size() == 3 && factors[0]->id() == sources->id() && factors[2]->id() == bands->id());
}
// (f) a map applied to a cross-spectrum held as its draws, over its pieces
void map_of_spectrum_draws() {
  std::printf("(f) L-M16 mapDrawsOfPieces: a recording's spectrum through a map, over its pieces\n");
  const std::int64_t samples = 1000, channels = 2, chunk = 256, overlap = 128, transform = 512, rows = 3;
  const double rate = 250, pi = 3.141592653589793;
  const auto line = cl::Manifold::line(samples, 1 / rate, "s", 0, "time", "time");
  const auto sensors = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 0, 1, 0, 0}, {channels, 3}), "two sensors");
  const auto targets = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 1, 1, 0, 1, 2, 0, 1}, {rows, 3}), "three targets");
  std::vector<double> both(static_cast<std::size_t>(samples * channels));
  for (std::int64_t t = 0; t < samples; ++t) {
    both[static_cast<std::size_t>(t * channels)] = 2 * std::cos(2 * pi * 10 * static_cast<double>(t) / rate);
    both[static_cast<std::size_t>(t * channels + 1)] = std::sin(2 * pi * 40 * static_cast<double>(t) / rate);
  }
  const auto recording = cl::Field::made(cl::product({sensors, line}), cl::memory_source(both, {samples * channels}), "recording", "scalar", "V");
  const std::vector<double> map_values{1, 0, 0, 1, 0.5, -2};   // [3 x 2] row-major
  const auto map = cl::Operator::made(sensors, targets, cl::memory_source(map_values, {rows, channels}), "a map");
  Session session;
  for (const auto& o : std::vector<std::shared_ptr<cl::Instance>>{recording, map}) session.put_made(o);
  const Operation spectrum_run = session.run("recording_spectrum", {{"field", recording->id()}, {"samples_a_chunk", chunk}, {"overlap_samples", overlap}, {"transform_samples", transform}});
  const std::string spectrum_id = made_of(spectrum_run, "spectrum");
  if (spectrum_id.empty()) return;
  const Operation mapped_run = session.run("apply_to_spectra", {{"spectrum", spectrum_id}, {"map", map->id()}});
  const std::string mapped_id = made_of(mapped_run, "mapped");
  if (mapped_id.empty()) return;
  const auto spectrum = std::dynamic_pointer_cast<cl::Field>(session.object(spectrum_id)), mapped = std::dynamic_pointer_cast<cl::Field>(session.object(mapped_id));
  const auto stored = spectrum->array("values")->parts().at(0).second, made = mapped->array("values")->parts().at(0).second;
  const std::int64_t pieces = stored->shape()[0], bins = stored->shape()[1];
  CHECK(made->shape() == std::vector<std::int64_t>({pieces, bins, rows}));
  const auto read_all = [](const std::shared_ptr<const cl::ArraySource>& a) {
    const auto bytes = a->read(std::vector<std::int64_t>(a->shape().size(), 0), a->shape());
    std::vector<std::complex<float>> v(bytes.size() / sizeof(std::complex<float>));
    std::memcpy(v.data(), bytes.data(), bytes.size());
    return v;
  };
  const auto in = read_all(stored), out = read_all(made);
  double worst = 0, scale = 0;
  for (std::int64_t d = 0; d < pieces * bins && out.size() == static_cast<std::size_t>(pieces * bins * rows); ++d)
    for (std::int64_t r = 0; r < rows; ++r) {
      std::complex<double> want = 0;
      for (std::int64_t c = 0; c < channels; ++c) want += map_values[static_cast<std::size_t>(r * channels + c)] * std::complex<double>(in[static_cast<std::size_t>(d * channels + c)]);
      worst = std::max(worst, std::abs(std::complex<double>(out[static_cast<std::size_t>(d * rows + r)]) - want));
      scale = std::max(scale, std::abs(want));
    }
  CHECK(scale > 0 && worst <= 1e-6 * scale);
  const auto factors = cl::factor(std::get<std::shared_ptr<cl::Manifold>>(mapped->relation("manifold")));
  const auto spectrum_factors = cl::factor(std::get<std::shared_ptr<cl::Manifold>>(spectrum->relation("manifold")));
  CHECK(factors.size() == 3 && factors[0]->id() == targets->id() && factors[1]->id() == targets->id() && factors[2]->id() == spectrum_factors.at(2)->id());
  const auto kept = cl::partition_of(*mapped->array("values")), made_over = cl::partition_of(*spectrum->array("values"));
  CHECK(kept && made_over && kept->id() == made_over->id());
  // the shared filterbank analysis runs over the mapped spectrum's pieces
  const Operation analysis = session.run("filterbank_analysis", {{"spectrum", mapped_id}, {"bands", Json::array({Json::array({8.0, 12.0})})}, {"shape", "morlet"}, {"decimation", 2}});
  CHECK(!made_of(analysis, "envelope").empty());
  // the diagonal summed over the pieces: the power of each target a bin
  const Operation power_run = session.run("spectrum_power", {{"spectrum", mapped_id}});
  const std::string power_id = made_of(power_run, "power");
  if (power_id.empty()) return;
  const auto power = values_of<double>(session.object(power_id));
  CHECK(power.size() == static_cast<std::size_t>(bins * rows));
  double worst_power = 0, largest = 0;
  for (std::int64_t f = 0; f < bins && power.size() == static_cast<std::size_t>(bins * rows); ++f)
    for (std::int64_t r = 0; r < rows; ++r) {
      double want = 0;
      for (std::int64_t d = 0; d < pieces; ++d) {
        std::complex<double> z = 0;
        for (std::int64_t c = 0; c < channels; ++c) z += map_values[static_cast<std::size_t>(r * channels + c)] * std::complex<double>(in[static_cast<std::size_t>((d * bins + f) * channels + c)]);
        want += std::norm(z);
      }
      worst_power = std::max(worst_power, std::abs(power[static_cast<std::size_t>(f * rows + r)] - want));
      largest = std::max(largest, want);
    }
  CHECK(largest > 0 && worst_power <= 1e-5 * largest);
  const auto power_factors = cl::factor(std::get<std::shared_ptr<cl::Manifold>>(std::dynamic_pointer_cast<cl::Field>(session.object(power_id))->relation("manifold")));
  CHECK(power_factors.size() == 2 && power_factors[0]->id() == targets->id() && power_factors[1]->id() == spectrum_factors.at(2)->id());
}
// (g) stored time cells as a field on a product, their sign-flip consistency
void sign_flip_of_stored_cells() {
  std::printf("(g) L-ME26 signFlipOfCells: stored time cells on elements x tiles x groups\n");
  const std::int64_t elements = 3, tiles = 9, groups = 2, channels = 2, patterns = 50;
  const auto element_points = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 0, 0, 1, 0, 0, 2, 0, 0}, {elements, 3}), "elements");
  const auto tile_line = cl::Manifold::line(tiles, 0.5, "s", 0.5, "tiles", "time");   // tile 1 to tile 9 of a grid of 0.5 s tiles from 0
  const auto group_points = cl::Manifold::points(cl::memory_source(std::vector<double>{0, 1}, {groups}), "groups");
  std::vector<double> values(static_cast<std::size_t>(groups * tiles * elements * channels));
  for (std::size_t k = 0; k < values.size(); ++k) values[k] = std::sin(1.3 * static_cast<double>(k) + 0.2) + (k % 5 == 0 ? 0.8 : -0.1);
  const auto cells = cl::Field::made(cl::product({element_points, tile_line, group_points}), cl::memory_source(values, {groups * tiles * elements, channels}), "cells", "scalar", "");
  const auto levels = cl::Field::made(group_points, cl::memory_source(std::vector<std::int32_t>{0, 1}, {groups}), "cell levels", "scalar", "");
  Session session;
  for (const auto& o : std::vector<std::shared_ptr<cl::Instance>>{cells, levels}) session.put_made(o);
  const Operation run = session.run("sign_flip_consistency", {{"cells", cells->id()}, {"cell_levels", levels->id()}, {"channels", {1}}, {"patterns", patterns}, {"seed", 7}, {"cells_per_flip", 1}});
  const std::string consistency = made_of(run, "consistency"), summary = made_of(run, "summary");
  if (consistency.empty() || summary.empty()) return;
  // by hand: group 0 every tile a cell (9 cells); group 1 pairs of tiles aligned at even tiles from 0: tiles 2-3, 4-5, 6-7, 8-9 (the line holds 1 to 9)
  nxr::statistics::NumpyGenerator generator(7);
  const auto got = values_of<double>(session.object(consistency)), got_summary = values_of<double>(session.object(summary));
  CHECK(got.size() == static_cast<std::size_t>(groups * elements * 3) && got_summary.size() == static_cast<std::size_t>(groups * 7));
  bool equal = got.size() == static_cast<std::size_t>(groups * elements * 3) && got_summary.size() == static_cast<std::size_t>(groups * 7);
  for (std::int64_t g = 0; g < groups && equal; ++g) {
    const std::int64_t width = g == 0 ? 1 : 2, count = g == 0 ? 9 : 4, skip = g == 0 ? 0 : 1;   // skip: line tiles before the first whole cell
    Eigen::MatrixXd rolled = Eigen::MatrixXd::Zero(count, elements);
    for (std::int64_t c = 0; c < count; ++c)
      for (std::int64_t w = 0; w < width; ++w)
        for (std::int64_t e = 0; e < elements; ++e) rolled(c, e) += values[static_cast<std::size_t>(((g * tiles + skip + c * width + w) * elements + e) * channels + 1)];
    const auto test = nxr::statistics::signFlipConsistency(rolled, 1, patterns, nxr::statistics::drawSigns(generator, patterns, count, 1), 1);
    for (std::int64_t e = 0; e < elements; ++e) {
      const std::size_t at = static_cast<std::size_t>((g * elements + e) * 3);
      equal = equal && got[at] == test.consistency(e) && got[at + 1] == test.p(e) && got[at + 2] == test.familywiseP(e);
    }
    equal = equal && got_summary[static_cast<std::size_t>(g * 7)] == test.threshold && got_summary[static_cast<std::size_t>(g * 7 + 5)] == static_cast<double>(count);
  }
  CHECK(equal);
  // three channels from two refused: one or three
  const Operation refused = session.run("sign_flip_consistency", {{"cells", cells->id()}, {"cell_levels", levels->id()}, {"channels", {0, 1}}, {"patterns", patterns}, {"seed", 7}, {"cells_per_flip", 1}});
  CHECK(!refused.applied() && refused.result.find("one channel") != std::string::npos);
}
}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  graph_modes();
  io_derived_slice();
  filter_gain_on_line();
  speed_spectrum_on_products();
  quadrature_planes_of_bands();
  map_of_spectrum_draws();
  sign_flip_of_stored_cells();
  if (failures == 0) std::printf("PASS test_route_products\n");
  else std::printf("FAIL test_route_products (%d)\n", failures);
  return failures == 0 ? 0 : 1;
}
