// THE ROUTE'S PRODUCTS (lane route-products): what the generic route gives and reads on graphs, products and statistics, each by a face's name through the session,
// each against a closed form. Synthetic only.
//   (a) A GRAPH MANIFOLD (io's Manifold::graph) read by a step: L-M01 graphHodgeDirac (face graph_hodge_dirac_eigensolve) on a path of three vertices (unit weights:
//       the Laplacian's eigenvalues 0, 1, 3: two exact modes, mu = 1 and sqrt 3, no cycle) and on a triangle (0, 3, 3: one cycle mode at mu = 0, then two exact
//       modes at sqrt 3): the made line at mu, the eigenvalues mu^2; each mode's mixed form has unit norm; the same step gives the same ids in two copies
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "nxr/io/classes/classes.h"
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
}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  graph_modes();
  if (failures == 0) std::printf("PASS test_route_products\n");
  else std::printf("FAIL test_route_products (%d)\n", failures);
  return failures == 0 ? 0 : 1;
}
