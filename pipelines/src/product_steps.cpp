// nxr-pipelines — THE STEPS OF A FIELD ON A PRODUCT M x M AS REGISTERED NODES: a cross-spectrum held as its draws and what is read from it without forming it. Each is a node the SESSION runs
// (session/src/pipeline.cpp realises it through the library row's callable, session/src/product_operations.cpp); the runner of a recording has no use for them, so `run` says so.
//
//   geometry.product_cross_spectrum   draws [, right_draws] -> spectrum     L-M40   a field on M x M held as its draws (Hermitian without `right_draws`)
//   geometry.product_swap             spectrum -> swapped                    L-E14   (swap C)(x, y) = C(y, x)
//   geometry.product_diagonal         spectrum -> power                      L-M41   the pullback to the diagonal, C(x, x)
//   geometry.product_phase_current    spectrum -> current                    L-D12   Im C(tip, tail) on the factor's named edges
//   geometry.product_near_diagonal    spectrum -> pairs, values              L-M42   C at the pairs within `rings` edges of the diagonal
//   geometry.product_gain             spectrum, left_gain, right_gain -> gained   L-E15   a separable gain on the cells
//   geometry.product_laplacian        spectrum, eigenvalues -> laplacian     L-E13   the gain lambda_a + lambda_b
//   geometry.product_complex          factors.0, factors.1, ... -> degrees, cells, betti, residual   L-M40   the cells, Betti numbers and d d residual of the product of a LIST of manifolds
//                                     (a list port: `factors` takes any number of manifolds, wired `factors.0`, `factors.1`, ...)
#include <algorithm>

#include "nxr/pipelines/registry.h"

namespace nxr::pipelines::expression {

using nxr::io::Json;

namespace {

struct Node {
  const char* name;
  std::vector<std::string> inputs, optional, outputs;
  Json parameters;
  const char* description;
  std::vector<std::string> many = {};        // the inputs that take a list of values, wired `<port>.0`, `<port>.1`, ...
  std::vector<std::string> manifolds = {};   // the outputs that are manifolds (the others are fields)
};

StepSpec step_of(const Node& n) {
  StepSpec s;
  s.name = n.name;
  s.kind = "setup";
  s.inputs = n.inputs;
  s.optional = n.optional;
  s.outputs = n.outputs;
  s.many = n.many;
  s.parameters = n.parameters;
  s.matches = "nxr::geometry::product (compute: nxr/exterior_calculus/product_fields.h); the session's implementation (session/src/product_operations.cpp)";
  s.description = n.description;
  s.traits = nxr::expression::node_traits(nxr::expression::TimeBehaviour::pointwise, nxr::expression::Precision::float64, nxr::expression::OutputPrecision::float64,
                                          "draws and values in double: precision follows the stored field");
  const std::vector<std::string> outputs = n.outputs, manifolds = n.manifolds;
  s.plan = [outputs, manifolds](const Values&, const Json&, const PlanContext&) {
    Values out;
    for (const auto& o : outputs) {
      Value v;
      v.cls = std::find(manifolds.begin(), manifolds.end(), o) != manifolds.end() ? "manifold" : "field";
      out[o] = v;
    }
    return out;
  };
  s.run = [name = std::string(n.name)](const std::any&, const Arrays&, ExecContext&) -> Arrays {
    throw std::invalid_argument(name + ": a node the session runs on a field on a product (nxr::session::run_pipeline); the recording runner has no use for it");
  };
  return s;
}

}  // namespace

void add_product_steps(std::vector<StepSpec>& r) {
  const std::vector<Node> nodes = {
      {"geometry.product_cross_spectrum", {"draws", "right_draws"}, {"right_draws"}, {"spectrum"}, Json::object(), "a field on M x M held as its draws: C(x, y) = sum of l(x) conj(r(y)); Hermitian by construction when `right_draws` is absent"},
      {"geometry.product_swap", {"spectrum"}, {}, {"swapped"}, Json::object(), "the swap of the two factors, (swap C)(x, y) = C(y, x)"},
      {"geometry.product_diagonal", {"spectrum"}, {}, {"power"}, Json::object(), "the pullback to the diagonal, C(x, x): the power of a cross-spectrum"},
      {"geometry.product_phase_current", {"spectrum"}, {}, {"current"}, Json::object(), "the phase current Im C(tip, tail) on the factor's named edges"},
      {"geometry.product_near_diagonal", {"spectrum"}, {}, {"pairs", "values"}, Json{{"rings", nullptr}}, "C at the pairs of cells within `rings` edges of each other (both orders, the diagonal included)"},
      {"geometry.product_gain", {"spectrum", "left_gain", "right_gain"}, {}, {"gained"}, Json::object(), "a separable gain h_left(x) h_right(y) on the cells (modes) of a spectrum"},
      {"geometry.product_laplacian", {"spectrum", "eigenvalues"}, {}, {"laplacian"}, Json::object(), "the product Laplacian on a spectrum on a line of eigenmodes: the gain lambda_a + lambda_b"},
      {"geometry.product_complex", {"factors"}, {}, {"degrees", "cells", "betti", "residual"}, Json::object(),
       "the product of a LIST of manifolds (points, lines, surfaces; any number, wired factors.0, factors.1, ...), assembled for small products: its cells and Betti numbers a degree (fields on the manifold `degrees`) and the largest entry of d d a degree",
       {"factors"}, {"degrees"}},
  };
  for (const auto& n : nodes) r.push_back(step_of(n));
}

}  // namespace nxr::pipelines::expression
