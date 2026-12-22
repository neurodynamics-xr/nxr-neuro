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
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "nxr/io/classes/classes.h"
#include "nxr/signal/filters.h"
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
}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  graph_modes();
  io_derived_slice();
  filter_gain_on_line();
  if (failures == 0) std::printf("PASS test_route_products\n");
  else std::printf("FAIL test_route_products (%d)\n", failures);
  return failures == 0 ? 0 : 1;
}
